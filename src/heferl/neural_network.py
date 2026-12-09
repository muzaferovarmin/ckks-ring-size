"""Configurable feed-forward networks with explicit HE trust boundaries.

Workers evaluate affine operations and optional polynomial activations and
derivatives. Exact activations use a trusted reset service.
``LocalCiphertext`` is deliberately a development
backend: it preserves the protocol and lets networks be trained and tested
without an OpenFHE deployment. The FHE adapter and Ray actors implement
encrypted forward and backward operations.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class LayerSpec:
    units: int
    activation: str = "linear"

    def __post_init__(self):
        if not isinstance(self.units, int) or self.units <= 0:
            raise ValueError("layer units must be a positive integer")
        if self.activation not in ACTIVATIONS:
            raise ValueError(f"unsupported activation {self.activation!r}")


@dataclass(frozen=True)
class NetworkSpec:
    input_dim: int
    layers: tuple[LayerSpec, ...]
    initialization_scale: float = 1.0
    loss: str = "mse"

    def __post_init__(self):
        if not isinstance(self.input_dim, int) or self.input_dim <= 0:
            raise ValueError("input_dim must be a positive integer")
        if not self.layers:
            raise ValueError("a network needs at least one layer")
        if not np.isfinite(self.initialization_scale) or self.initialization_scale <= 0:
            raise ValueError('initialization_scale must be positive and finite')
        if self.layers[-1].activation != "linear":
            raise ValueError("the output layer must be linear; losses apply softmax/sigmoid to its logits")
        if self.loss not in LOSSES:
            raise ValueError(f"unsupported loss {self.loss!r}")
        if self.loss == "softmax_xent" and self.layers[-1].units < 2:
            raise ValueError("softmax_xent requires at least two output units")
        if self.loss == "sigmoid_xent" and self.layers[-1].units != 1:
            raise ValueError("sigmoid_xent requires exactly one output unit")
        if self.polynomial_mode and any(layer.activation not in POLYNOMIAL_COEFFICIENTS
                                        and layer.activation != 'linear' for layer in self.layers):
            raise ValueError("polynomial networks require polynomial or linear layers throughout")
        if self.polynomial_mode and self.loss != "mse":
            raise ValueError("polynomial networks train fully encrypted and support only the mse loss")

    @property
    def polynomial_mode(self):
        return any(layer.activation in POLYNOMIAL_COEFFICIENTS for layer in self.layers)

    @property
    def polynomial_depth(self):
        # Conservative scalar/rescale budget including mask, normalization,
        # backward propagation, derivative products and gradient products.
        forward = len(self.layers) + sum(
            len(POLYNOMIAL_COEFFICIENTS[layer.activation]) + 1
            for layer in self.layers if layer.activation in POLYNOMIAL_COEFFICIENTS)
        return forward + 3 + 2 * (len(self.layers) - 1)

    @classmethod
    def from_dict(cls, config: dict) -> "NetworkSpec":
        try:
            return cls(int(config["input_dim"]), tuple(
                LayerSpec(int(layer["units"]), layer.get("activation", "linear").lower())
                for layer in config["layers"]), float(config.get('initialization_scale', 1.0)),
                config.get('loss', 'mse'))
        except (KeyError, TypeError) as exc:
            raise ValueError("network config requires input_dim and layers") from exc


def _relu(x): return np.maximum(x, 0.0)
def _relu_prime(x): return (x > 0.0).astype(float)
def _tanh_prime(x):
    y = np.tanh(x)
    return 1.0 - y * y
def _sigmoid(x): return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))
def _sigmoid_prime(x):
    y = _sigmoid(x)
    return y * (1.0 - y)


ACTIVATIONS: dict[str, tuple[Callable, Callable]] = {
    "linear": (lambda x: x, lambda x: np.ones_like(x)),
    "relu": (_relu, _relu_prime),
    "tanh": (np.tanh, _tanh_prime),
    "sigmoid": (_sigmoid, _sigmoid_prime),
}

# Fixed least-squares odd fits on [-2, 2]. These are polynomial models;
# outside that interval they do not inherit tanh's boundedness.
def tanh_polynomial(degree, bound=2.0):
    if degree not in (3, 5) or not np.isfinite(bound) or bound <= 0:
        raise ValueError("tanh polynomial requires degree 3/5 and a positive finite bound")
    x = np.linspace(-bound, bound, 4097)
    powers = np.arange(1, degree + 1, 2)
    coefficients = np.linalg.lstsq(x[:, None] ** powers, np.tanh(x), rcond=None)[0]
    return coefficients


POLYNOMIAL_COEFFICIENTS = {
    'taylor_tanh3': (1.0, -1.0 / 3),
    'poly_tanh3': (0.8663692055806972, -0.1056344783865428),
    'poly_tanh5': (0.9581209613496882, -0.2126259982633847, 0.024061351870331565),
}
for _degree in (3, 5):
    _coefficients = POLYNOMIAL_COEFFICIENTS[f'poly_tanh{_degree}']
    def _poly(x, coefficients=_coefficients):
        return sum(c * x ** (2 * i + 1) for i, c in enumerate(coefficients))
    def _prime(x, coefficients=_coefficients):
        return sum((2 * i + 1) * c * x ** (2 * i) for i, c in enumerate(coefficients))
    ACTIVATIONS[f"poly_tanh{_degree}"] = (_poly, _prime)
ACTIVATIONS["taylor_tanh3"] = (lambda x: x - x ** 3 / 3,
                                  lambda x: 1 - x * x)


def _softmax(z):
    shifted = z - z.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def _mse(z, y, total):
    error = z - y
    return float(np.sum(error ** 2)), 2.0 * error / (total * z.shape[1])


def _softmax_xent(z, y, total):
    shifted = z - z.max(axis=1, keepdims=True)
    log_probability = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    return float(-np.sum(y * log_probability)), (np.exp(log_probability) - y) / total


def _sigmoid_xent(z, y, total):
    return float(np.sum(np.logaddexp(0.0, z) - y * z)), (_sigmoid(z) - y) / total


# Each loss maps logits, targets and the epoch sample count to the unnormalized
# loss sum and dL/dz. Cross-entropy gradients keep the MSE shape, p - y.
LOSSES: dict[str, Callable] = {
    "mse": _mse,
    "softmax_xent": _softmax_xent,
    "sigmoid_xent": _sigmoid_xent,
}


def loss_terms(loss, logits, targets, total_samples):
    """Return (loss sum, output delta) for a batch drawn from total_samples rows."""
    return LOSSES[loss](np.asarray(logits, dtype=float), np.asarray(targets, dtype=float), total_samples)


def loss_denominator(loss, samples, units):
    """MSE averages over every output element; cross-entropy over samples."""
    return samples * units if loss == "mse" else samples


def output_scores(loss, logits):
    """Class probabilities for cross-entropy; raw one-hot regression scores for MSE."""
    logits = np.asarray(logits, dtype=float)
    if loss == "softmax_xent":
        return _softmax(logits)
    if loss == "sigmoid_xent":
        return _sigmoid(logits)
    return logits


def encode_targets(labels, loss, n_classes):
    """Turn integer class labels into the target matrix a loss expects."""
    labels = np.asarray(labels).astype(int).reshape(-1)
    if loss == "sigmoid_xent":
        if n_classes != 2:
            raise ValueError("sigmoid_xent needs a binary task")
        return labels[:, None].astype(float)
    return np.eye(n_classes)[labels]


@dataclass
class LocalCiphertext:
    """Development-only encrypted-value stand-in; never use as HE security."""
    payload: np.ndarray


class LocalWorker:
    """Untrusted side of the protocol: only performs affine layers."""
    def encrypt_input(self, values: np.ndarray) -> LocalCiphertext:
        return LocalCiphertext(np.asarray(values, dtype=float).copy())

    def affine(self, values: LocalCiphertext, weights: np.ndarray,
               bias: np.ndarray) -> LocalCiphertext:
        return LocalCiphertext(values.payload @ weights + bias)


class LocalTrustedReset:
    """Trusted side: decrypt/activate/re-encrypt in the production design."""
    def __init__(self):
        self.reset_count = 0

    def activate(self, preactivation: LocalCiphertext, activation: str):
        self.reset_count += 1
        function, derivative = ACTIVATIONS[activation]
        z = preactivation.payload
        return LocalCiphertext(function(z)), derivative(z)


class NeuralNetwork:
    """A dense regression network whose execution follows the HE layer protocol."""
    def __init__(self, spec: NetworkSpec, *, seed: int | None = None,
                 worker=None, trusted_reset=None):
        self.spec = spec
        self.worker = worker or LocalWorker()
        self.trusted_reset = trusted_reset or LocalTrustedReset()
        rng = np.random.default_rng(seed)
        previous = spec.input_dim
        self.weights, self.biases = [], []
        for layer in spec.layers:
            # He-style scaling is a sensible default for small ReLU networks.
            self.weights.append(rng.normal(0, np.sqrt(2 / previous), (previous, layer.units))
                                * spec.initialization_scale)
            self.biases.append(np.zeros(layer.units))
            previous = layer.units

    def _check_X(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.spec.input_dim:
            raise ValueError(f"X must have shape (samples, {self.spec.input_dim})")
        if not len(X) or not np.isfinite(X).all():
            raise ValueError("X must contain finite, nonempty samples")
        return X

    def forward(self, X, *, retain_cache=False):
        current = self.worker.encrypt_input(self._check_X(X))
        activations = [current.payload]
        derivatives = []
        for layer, weights, bias in zip(self.spec.layers, self.weights, self.biases):
            current = self.worker.affine(current, weights, bias)
            current, derivative = self.trusted_reset.activate(current, layer.activation)
            activations.append(current.payload)
            derivatives.append(derivative)
        if retain_cache:
            return current.payload, (activations, derivatives)
        return current.payload

    def predict(self, X):
        return self.forward(X)

    def predict_proba(self, X):
        return output_scores(self.spec.loss, self.predict(X))

    def predict_class(self, X):
        scores = self.predict(X)
        if self.spec.loss == "sigmoid_xent":
            return (scores[:, 0] > 0).astype(int)
        return np.argmax(scores, axis=1)

    def train(self, X, y, *, epochs=100, learning_rate=0.01, optimizer=None):
        X = self._check_X(X)
        y = np.asarray(y, dtype=float)
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        if y.ndim != 2 or len(y) != len(X):
            raise ValueError("X and y must contain the same number of samples")
        if self.spec.layers[-1].units != y.shape[1]:
            raise ValueError("output layer units must match target width")
        if epochs < 1 or learning_rate <= 0:
            raise ValueError("epochs and learning_rate must be positive")
        losses = []
        for _ in range(epochs):
            original = self.begin_step(optimizer)
            prediction, (activations, derivatives) = self.forward(X, retain_cache=True)
            if self.spec.loss == "mse":
                # Kept verbatim so regression trajectories stay bit-identical.
                error = prediction - y
                losses.append(float(np.mean(error ** 2)))
                delta = 2.0 * error / error.size * derivatives[-1]
            else:
                loss_sum, delta = loss_terms(self.spec.loss, prediction, y, len(X))
                losses.append(loss_sum / loss_denominator(self.spec.loss, len(X), y.shape[1]))
                delta = delta * derivatives[-1]
            grad_w, grad_b = [None] * len(self.weights), [None] * len(self.biases)
            for index in range(len(self.weights) - 1, -1, -1):
                grad_w[index] = activations[index].T @ delta
                grad_b[index] = delta.sum(axis=0)
                if index:
                    # In HE this matrix operation runs on a worker; applying
                    # the derivative is supplied by the trusted reset.
                    delta = (delta @ self.weights[index].T) * derivatives[index - 1]
            self.finish_step(list(zip(grad_w, grad_b)), original, optimizer, learning_rate)
        return losses

    def parameter_vector(self):
        """Flatten weights and biases in layer order for the trusted optimizer."""
        return np.concatenate([a.ravel() for pair in zip(self.weights, self.biases) for a in pair])

    def set_parameters(self, values):
        offset = 0
        for pair in zip(self.weights, self.biases):
            for array in pair:
                array[:] = values[offset:offset + array.size].reshape(array.shape)
                offset += array.size

    def begin_step(self, optimizer):
        """Preserve the update origin and install the optimizer's evaluation point."""
        original = self.parameter_vector()
        if optimizer is not None and hasattr(optimizer, 'evaluation_point'):
            values, _ = optimizer.evaluation_point(original, 0.0)
            self.set_parameters(np.asarray(values))
        return original

    def finish_step(self, gradients, original, optimizer, learning_rate):
        """Apply one full-epoch update, including every layer's bias parameters."""
        gradient = np.concatenate([a.ravel() for pair in gradients for a in pair])
        if not np.isfinite(gradient).all():
            raise ValueError('Nonfinite NN gradient; check polynomial range and learning rate')
        if optimizer is None:
            updated = original - learning_rate * gradient
        else:
            # All NN biases are included in the vector; the scalar slot is unused.
            updated, _ = optimizer.step(original, 0.0, gradient, 0.0)
        if not np.isfinite(updated).all():
            raise ValueError('Nonfinite NN parameters')
        self.set_parameters(np.asarray(updated))


class FHEWorkerAdapter:
    """OpenFHE implementation of a dense worker affine operation.

    A tensor is represented as one CKKS ciphertext per feature/unit, with a
    batch of samples packed across its slots.  Weights and biases are either
    plaintext arrays or, with encrypted weights, nested ciphertext lists
    ``[feature][unit]`` and ``[unit]`` broadcast across all slots.
    """
    def __init__(self, crypto_context):
        self.cc = crypto_context

    def affine(self, inputs, weights, bias):
        if hasattr(self.cc, 'nn_affine_ct') and not _plain(weights):
            return self.cc.nn_affine_ct(inputs, weights, bias)
        if hasattr(self.cc, 'nn_affine') and _plain(weights):
            return self.cc.nn_affine(inputs, weights, bias)
        outputs = []
        for unit in range(len(weights[0])):
            value = None
            for feature, ciphertext in enumerate(inputs):
                term = self.cc.EvalMult(ciphertext, _operand(weights[feature][unit]))
                value = term if value is None else self.cc.EvalAdd(value, term)
            outputs.append(self.cc.EvalAdd(value, _operand(bias[unit])))
        return outputs

    def weight_gradients(self, inputs, delta, slots):
        """Return encrypted sums of ``delta_u * input_j`` for every weight."""
        return [[self.cc.EvalSum(self.cc.EvalMult(delta[unit], inputs[feature]), slots)
                 for unit in range(len(delta))]
                for feature in range(len(inputs))]

    def propagate(self, delta, weights):
        if hasattr(self.cc, 'nn_propagate_ct') and not _plain(weights):
            return self.cc.nn_propagate_ct(delta, weights)
        if hasattr(self.cc, 'nn_propagate') and _plain(weights):
            return self.cc.nn_propagate(delta, weights)
        return [sum_ciphertexts(self.cc, [
            self.cc.EvalMult(delta[unit], _operand(weights[feature][unit]))
            for unit in range(len(delta))])
                for feature in range(len(weights))]

    def polynomial_activation(self, inputs, activation):
        """Evaluate an odd polynomial and its actual derivative on ciphertexts."""
        if activation == 'linear':
            return inputs, None
        coefficients = POLYNOMIAL_COEFFICIENTS[activation]
        outputs, derivatives = [], []
        for value in inputs:
            square = self.cc.EvalMult(value, value)
            def horner(numbers):
                result = self.cc.EvalAdd(self.cc.EvalMult(square, float(numbers[-1])),
                                         float(numbers[-2]))
                for coefficient in reversed(numbers[:-2]):
                    result = self.cc.EvalAdd(self.cc.EvalMult(result, square), float(coefficient))
                return result
            outputs.append(self.cc.EvalMult(value, horner(coefficients)))
            derivatives.append(horner(tuple((2 * i + 1) * c for i, c in enumerate(coefficients))))
        return outputs, derivatives

    def pack_scalars(self, values, slots):
        """Pack slot-summed gradient ciphertexts into distinct result slots."""
        packed = []
        for start in range(0, len(values), slots):
            total = None
            for index, value in enumerate(values[start:start + slots]):
                mask = [0.0] * slots
                mask[index] = 1.0
                term = self.cc.EvalMult(value, self.cc.MakeCKKSPackedPlaintext(mask))
                total = term if total is None else self.cc.EvalAdd(total, term)
            packed.append(total)
        return packed

    def _block_mask(self, masks, slots, block, j, value=1.0):
        if j not in masks:
            mask = [0.0] * slots
            mask[j * block:(j + 1) * block] = [value] * block
            masks[j] = self.cc.MakeCKKSPackedPlaintext(mask)
        return masks[j]

    def _rotate_sum(self, value, slots, block):
        step = block
        while step < slots:
            value = self.cc.EvalAdd(value, self.cc.EvalRotate(value, step))
            step <<= 1
        return value

    def pack_blocks(self, totals, slots, block):
        """Partial slot-sum and block packing of unreduced totals (design A).

        Same arithmetic as the native ``nn_finish_packed``; decode with unpack_blocks.
        A context with ``nn_finish_packed`` runs it on the GPU instead.
        """
        per = check_block(block, slots)
        masks, packed = {}, []
        for index, value in enumerate(totals):
            term = self.cc.EvalMult(self._rotate_sum(value, slots, block),
                                    self._block_mask(masks, slots, block, index % per))
            if index % per == 0:
                packed.append(term)
            else:
                packed[-1] = self.cc.EvalAdd(packed[-1], term)
        return packed

    def pack_pairs(self, totals, slots, block, bias_from):
        """CPU reference of the native ``nn_finish_paired``; decode with decode_packed(paired=True).

        Values 2r and 2r + 1 share one fold: with x = t (weight) or (1 + i) t (bias, so that
        Re x = Re t - Im t), c = x_p + i x_q + conj(x_p - i x_q) = 2 Re x_p + 2i Re x_q, and a
        block mask of 0.5 removes the 2. One conjugation per pair replaces a second fold.
        The GPU multiplies by i exactly (by X^(N/2), no level); this reference uses a
        plaintext product, which costs one level. Needs complex slots and the conjugation key.
        """
        per = check_block(block, slots)
        cc = self.cc
        conjugation = 2 * cc.GetRingDimension() - 1
        keys = cc.GetEvalAutomorphismKeyMap(totals[0].GetKeyTag())
        unit_i = cc.MakeCKKSPackedPlaintext([1j] * slots)
        conj = lambda value: cc.EvalAutomorphism(value, conjugation, keys)
        xs = [cc.EvalAdd(value, cc.EvalMult(value, unit_i)) if k >= bias_from else value
              for k, value in enumerate(totals)]
        masks, packed = {}, []
        for r, p in enumerate(range(0, len(xs), 2)):
            if p + 1 < len(xs):
                y = cc.EvalMult(xs[p + 1], unit_i)
                combined = cc.EvalAdd(cc.EvalAdd(xs[p], y), conj(cc.EvalSub(xs[p], y)))
            else:
                combined = cc.EvalAdd(xs[p], conj(xs[p]))
            term = cc.EvalMult(self._rotate_sum(combined, slots, block),
                               self._block_mask(masks, slots, block, r % per, 0.5))
            if r % per == 0:
                packed.append(term)
            else:
                packed[-1] = cc.EvalAdd(packed[-1], term)
        return packed

    def expand_weights_paired(self, packed, slots, block, count, flags):
        """Complex slots: expand weights packed two per slot (w_p - i w_q) to broadcasts.

        Flagged entries (biases) come out as b(1 + 1i). The GPU multiplies by i exactly; this
        reference uses plaintext products and so spends levels the GPU does not.
        """
        per = check_block(block, slots)
        pairs = (count + 1) // 2
        if count < 1 or len(packed) != math.ceil(pairs / per) or len(flags) != count:
            raise ValueError('Packed weight count does not match the block size')
        cc = self.cc
        conjugation = 2 * cc.GetRingDimension() - 1
        keys = cc.GetEvalAutomorphismKeyMap(packed[0].GetKeyTag())
        unit_i = cc.MakeCKKSPackedPlaintext([1j] * slots)
        masks, out = {}, []

        def emit(value, index):
            out.append(cc.EvalAdd(value, cc.EvalMult(value, unit_i)) if flags[index] else value)
        for r in range(pairs):
            x = self._rotate_sum(cc.EvalMult(packed[r // per], self._block_mask(masks, slots, block, r % per, 0.5)),
                                 slots, block)
            mirrored = cc.EvalAutomorphism(x, conjugation, keys)
            emit(cc.EvalAdd(x, mirrored), 2 * r)
            if 2 * r + 1 < count:
                emit(cc.EvalMult(cc.EvalSub(x, mirrored), unit_i), 2 * r + 1)
        return out

    def expand_weights(self, packed, slots, block, count):
        """Turn block-packed weight ciphertexts into ``count`` broadcast ciphertexts (design B)."""
        per = check_block(block, slots)
        if count < 1 or len(packed) != math.ceil(count / per):
            raise ValueError('Packed weight count does not match the block size')
        masks = {}
        return [self._rotate_sum(self.cc.EvalMult(packed[index // per],
                                                  self._block_mask(masks, slots, block, index % per)),
                                 slots, block)
                for index in range(count)]

    def polynomial_batch(self, inputs, targets, spec, weights, biases,
                         samples, total_samples, slots, accumulate=None):
        """Fully encrypted MSE forward/backward pass, with zero padded deltas.

        The optional native accumulator defers slot reductions until epoch end.
        No value or activation derivative is decrypted here.
        """
        if not 0 < samples <= slots or total_samples < samples:
            raise ValueError('Invalid polynomial batch sample count')
        if len(inputs) != spec.input_dim or len(targets) != spec.layers[-1].units:
            raise ValueError('Polynomial batch dimensions differ from network')
        current, activations, derivatives = inputs, [inputs], []
        for index, layer in enumerate(spec.layers):
            current = self.affine(current, weights[index], biases[index])
            if index < len(spec.layers) - 1:
                current, derivative = self.polynomial_activation(current, layer.activation)
                activations.append(current)
                derivatives.append(derivative)
        mask = self.cc.MakeCKKSPackedPlaintext([1.0] * samples + [0.0] * (slots - samples))
        error = [self.cc.EvalMult(self.cc.EvalSub(prediction, target), mask)
                 for prediction, target in zip(current, targets)]
        # The trusted side decrypts on one tower, which holds only |value| < 2^(q0 - scale bits - 1)
        # (512 at 50/40 bits). The summed squared error exceeds that on a few hundred samples and
        # wraps around, so the loss travels as a per-sample mean and is rescaled after decryption.
        loss = self.cc.EvalMult(
            sum_ciphertexts(self.cc, [self.cc.EvalMult(value, value) for value in error]),
            1.0 / total_samples)
        # Training normalizes the decrypted aggregate once per epoch.
        # Premature 1/N scaling can bury small gradients in CKKS rounding error.
        delta = error
        gradients = [None] * len(weights)
        for index in range(len(weights) - 1, -1, -1):
            if accumulate is not None:
                accumulate(index, activations[index], delta)
            else:
                gradients[index] = [v for row in self.weight_gradients(activations[index], delta, slots)
                                    for v in row] + [self.cc.EvalSum(v, slots) for v in delta]
            if index:
                delta = self.propagate(delta, weights[index])
                derivative = derivatives[index - 1]
                if derivative is not None:
                    delta = [self.cc.EvalMult(v, d) for v, d in zip(delta, derivative)]
        return loss, gradients


def check_block(block, slots):
    """Validate a pack block size and return the values per ciphertext, slots // block."""
    if not isinstance(block, (int, np.integer)) or block < 1 or block > slots or block & (block - 1):
        raise ValueError(f'pack block must be a power of two in 1..{slots}, got {block!r}')
    return slots // int(block)


def pack_block_vector(values, slots, block):
    """Coordinator side of design B: value i fills block i of one ciphertext's slots."""
    per = check_block(block, slots)
    values = np.asarray(values)
    if len(values) > per:
        raise ValueError(f'at most {per} values fit one ciphertext with block {block}')
    padded = np.zeros(slots, dtype=values.dtype)
    padded[:len(values) * block] = np.repeat(values, block)
    return padded


def unpack_blocks(arrays, count, block):
    """Coordinator decode of design A: add the ``block`` partial sums of every block.

    ``arrays`` are the decrypted packed ciphertexts in order, each holding at least
    as many whole blocks as it carries values. Returns the first ``count`` values.
    """
    values = []
    for array in arrays:
        array = np.asarray(array, dtype=float)
        whole = len(array) // block * block
        values.append(array[:whole].reshape(-1, block).sum(axis=1))
    flat = np.concatenate(values) if values else np.zeros(0)
    if len(flat) < count:
        raise ValueError(f'packed gradients hold {len(flat)} values, expected {count}')
    return flat[:count]


def packed_slot_counts(count, slots, block):
    """Slots to decrypt per packed ciphertext: only the blocks that carry values."""
    per = check_block(block, slots)
    return [min(per, count - start) * block for start in range(0, count, per)]


def bias_flags(spec):
    """One flag per parameter in parameter_vector order: True for biases."""
    flags, previous = [], spec.input_dim
    for layer in spec.layers:
        flags += [False] * (previous * layer.units) + [True] * layer.units
        previous = layer.units
    return flags


def nest_parameters(spec, values):
    """Split flat parameter-order values into per-layer ``[feature][unit]`` and ``[unit]`` lists."""
    weights, biases, offset, previous = [], [], 0, spec.input_dim
    for layer in spec.layers:
        weights.append([list(values[offset + row * layer.units:offset + (row + 1) * layer.units])
                        for row in range(previous)])
        offset += previous * layer.units
        biases.append(list(values[offset:offset + layer.units]))
        offset += layer.units
        previous = layer.units
    if offset != len(values):
        raise ValueError('parameter count differs from network')
    return weights, biases


def _operand(value):
    """Plaintext numbers become Python floats; ciphertext weights pass through."""
    return float(value) if isinstance(value, (int, float, np.number)) else value


def _plain(weights):
    """Weights are all numbers or all ciphertexts; only numbers go to the native layer ops."""
    return isinstance(weights[0][0], (int, float, np.number))


def sum_ciphertexts(cc, ciphertexts):
    if not ciphertexts:
        raise ValueError("cannot sum an empty ciphertext list")
    result = ciphertexts[0]
    for ciphertext in ciphertexts[1:]:
        result = cc.EvalAdd(result, ciphertext)
    return result


MIN_DECRYPT_HEADROOM_BITS = 8


class FHETrustedReset:
    """Trusted decrypt/activate/re-encrypt side of the NN protocol."""
    def __init__(self, crypto_context, secret_key, public_key, slots, complex_slots=False):
        from .fhe_profile import PipelineProfiler
        self.profiler = PipelineProfiler(False)
        self.cc, self.secret_key, self.public_key = crypto_context, secret_key, public_key
        self.slots = slots
        # Complex slots hold two real samples each: sample k in the real part of slot k and
        # sample slots + k in its imaginary part. The context must use CKKSDataType.COMPLEX.
        self.complex_slots = complex_slots
        self.sample_capacity = slots * (2 if complex_slots else 1)
        self.reset_count = 0
        self._q0_bits = math.log2(crypto_context.GetModulusCKKS())

    def _compact(self, ciphertext):
        # One-tower decryption avoids OpenFHE's multiprecision CRT interpolation.
        # It is exact while the scaled message fits in q0 with this margin.
        # A fresh ciphertext has depth + 2 towers (verified with OpenFHE-python),
        # so level depth + 1 and above means a single tower is left.
        one_tower = ciphertext.GetLevel() >= self.cc.GetMultiplicativeDepth() + 1
        reduced = ciphertext if one_tower else self.cc.Compress(ciphertext, 1)
        if self._q0_bits - math.log2(reduced.GetScalingFactor()) >= MIN_DECRYPT_HEADROOM_BITS:
            return reduced
        if one_tower:
            raise ValueError("One-tower ciphertext has too little headroom to decrypt")
        return ciphertext

    def _decrypt_slots(self, ciphertext, count):
        """The first ``count`` slots as complex numbers (complex_slots only)."""
        with self.profiler.step('trusted_decrypt'):
            plaintext = self.cc.Decrypt(self.secret_key, self._compact(ciphertext))
        with self.profiler.step('trusted_decode'):
            values = np.asarray(plaintext.GetCKKSPackedValue()[:count], dtype=complex)
            if len(values) != count or not np.isfinite(values).all():
                raise ValueError('Nonfinite or incomplete decrypted NN values; check CKKS depth')
            return values

    def _decrypt(self, ciphertext, samples, conj=False):
        """``samples`` real samples; conj reads a ciphertext that stores conjugated slots."""
        if self.complex_slots:
            slots = self._decrypt_slots(ciphertext, self.slots)
            imag = -slots.imag if conj else slots.imag
            values = np.concatenate([slots.real, imag])[:samples]
            if len(values) != samples:
                raise ValueError('Too many samples for the packed ciphertext')
            return values
        with self.profiler.step('trusted_decrypt'):
            plaintext = self.cc.Decrypt(self.secret_key, self._compact(ciphertext))
        with self.profiler.step('trusted_decode'):
            values = np.asarray(plaintext.GetRealPackedValue()[:samples], dtype=float)
            if len(values) != samples or not np.isfinite(values).all():
                raise ValueError('Nonfinite or incomplete decrypted NN values; check CKKS depth')
            return values

    def _encrypt(self, values, step_prefix="trusted", conj=False, **metadata):
        """Encrypt real samples; conj stores the slots conjugated (backward deltas)."""
        step_encode = f"{step_prefix}_encode" if step_prefix else "trusted_encode"
        step_encrypt = f"{step_prefix}_encrypt" if step_prefix else "trusted_encrypt"
        samples = len(values)
        if samples > self.sample_capacity:
            raise ValueError('Too many samples for the packed ciphertext')
        with self.profiler.step(step_encode, samples=samples, slots=self.slots, **metadata):
            padded = np.zeros(self.sample_capacity)
            padded[:samples] = values
            if self.complex_slots:
                imag = -padded[self.slots:] if conj else padded[self.slots:]
                packed = (padded[:self.slots] + 1j * imag).tolist()
            else:
                packed = padded.tolist()
            plaintext = self.cc.MakeCKKSPackedPlaintext(packed)
        with self.profiler.step(step_encrypt, samples=samples, slots=self.slots, **metadata):
            return self.cc.Encrypt(self.public_key, plaintext)

    def activate(self, preactivations, activation, samples):
        function, derivative = ACTIVATIONS[activation]
        values = [self._decrypt(ciphertext, samples) for ciphertext in preactivations]
        self.reset_count += 1
        with self.profiler.step('trusted_transform'):
            activated = [function(value) for value in values]
            derivatives = [derivative(value) for value in values]
        return [self._encrypt(value) for value in activated], derivatives

    def encrypt_vector(self, values, step_prefix="trusted", conj=False, **metadata):
        return self._encrypt(np.asarray(values, dtype=float), step_prefix=step_prefix,
                             conj=conj, **metadata)

    def encrypt_unit(self):
        """A ciphertext of 1 in every real sample slot: with complex slots, 1 + 1i."""
        return self._encrypt(np.ones(self.sample_capacity), step_prefix=None)

    def decrypt_scalar(self, ciphertext, samples):
        return float(self._decrypt(ciphertext, samples)[0])

    def reset_delta(self, preactivation_delta, derivatives, samples):
        """Apply trusted activation derivative and return fresh ciphertexts."""
        self.reset_count += 1
        # Backward deltas are stored conjugated so that feature * delta has the gradient as
        # its real part; the derivative is real, so the state is kept.
        values = [self._decrypt(value, samples, conj=True) for value in preactivation_delta]
        with self.profiler.step('trusted_transform'):
            reset = [value * derivative for value, derivative in zip(values, derivatives)]
        return [self._encrypt(value, conj=True) for value in reset]


@dataclass
class FHEPackedBatch:
    """One persistent encrypted input batch and its trusted-side targets."""
    inputs: list
    targets: np.ndarray
    encrypted_targets: list | None = None


@dataclass
class FHEPackedDataset:
    """Encrypted-once training input, split according to the CKKS slot count.

    This is the in-process counterpart of the bucket/Ray input archives.
    Inputs persist across epochs; intermediate tensors are recomputed.
    """
    batches: list[FHEPackedBatch]
    samples: int


class FHENeuralNetwork(NeuralNetwork):
    """First CKKS network prototype using the project's OpenFHE configuration.

    Batches contain at most ``cfg.chunk_size`` samples. Each epoch aggregates
    encrypted gradients over all batches before one trusted optimizer step.
    """
    def __init__(self, spec, crypto_context, keys, slots, *, seed=None, complex_slots=False):
        super().__init__(spec, seed=seed)
        self.worker = FHEWorkerAdapter(crypto_context)
        self.trusted_reset = FHETrustedReset(
            crypto_context, keys.secretKey, keys.publicKey, slots, complex_slots=complex_slots)
        self.slots = slots
        # Encrypted weights: the worker receives fresh ciphertexts each epoch, never floats.
        self.encrypted_weights = False

    def encrypt_parameters(self, block=0):
        """Fresh full-level ciphertexts in parameter_vector order.

        block 0 gives one broadcast ciphertext per parameter. Otherwise slots // block
        parameters share a ciphertext, each filling one block (design B); the worker
        expands them with ``expand_weights`` / ``nn_expand_weights``.
        """
        cc, public_key = self.worker.cc, self.trusted_reset.public_key
        values = self.parameter_vector()
        if self.trusted_reset.complex_slots and block:
            # Paired: weights 2r and 2r + 1 share one slot as w_p - i w_q (see expand_weights_paired);
            # the worker turns flagged biases into b(1 + 1i) after unpacking.
            per = check_block(block, self.slots)
            padded = np.pad(values, (0, len(values) % 2))
            pairs = padded[0::2] - 1j * padded[1::2]
            return [cc.Encrypt(public_key, cc.MakeCKKSPackedPlaintext(
                        pack_block_vector(pairs[start:start + per], self.slots, block).tolist()))
                    for start in range(0, len(pairs), per)]
        if self.trusted_reset.complex_slots:
            # A real bias added to a complex slot would only reach the real part (one sample of
            # the pair), so the bias is encrypted as b(1 + 1i). Weights multiply both halves as is.
            values = values.astype(complex)
            offset = 0
            for weight, bias in zip(self.weights, self.biases):
                offset += weight.size
                values[offset:offset + bias.size] *= 1 + 1j
                offset += bias.size
        if not block:
            return [cc.Encrypt(public_key, cc.MakeCKKSPackedPlaintext([value.item()] * self.slots))
                    for value in values]
        per = check_block(block, self.slots)
        return [cc.Encrypt(public_key, cc.MakeCKKSPackedPlaintext(
                    pack_block_vector(values[start:start + per], self.slots, block).tolist()))
                for start in range(0, len(values), per)]

    @classmethod
    def create(cls, spec, cfg, *, seed=None):
        """Create using the existing server CKKS/key setup."""
        from .fhe_server import cached_crypto_context
        # Packing the reduce costs one mask level; expanding packed weights costs one on
        # the weights, which pulls the fresh layer-0 inputs down by one as well.
        packed = getattr(cfg, 'nn_pack_gradients', False) or getattr(cfg, 'nn_pack_block', 0)
        expanded = getattr(cfg, 'nn_weight_block', 0)
        required_depth = spec.polynomial_depth + int(bool(packed)) + int(bool(expanded))
        if spec.polynomial_mode and cfg.compute_depth_per_round + cfg.depth_buffer < required_depth:
            raise ValueError(f'Polynomial NN requires FHE_COMPUTE_DEPTH >= {required_depth} '
                             '(including depth buffer); increase ring dimension if required for security')
        complex_slots = bool(getattr(cfg, 'ckks_complex', False))
        if complex_slots and spec.polynomial_mode:
            raise ValueError('Complex CKKS slots are supported for trusted-reset networks only')
        cc, keys = cached_crypto_context(cfg)
        return cls(spec, cc, keys, cfg.chunk_size, seed=seed, complex_slots=complex_slots)

    @property
    def profiler(self):
        return getattr(self, '_profiler', None)

    @profiler.setter
    def profiler(self, value):
        self._profiler = value
        if hasattr(self, 'trusted_reset') and self.trusted_reset is not None:
            self.trusted_reset.profiler = value

    def _encrypt_inputs(self, X, batch_index=None):
        cts = []
        for feature in range(X.shape[1]):
            meta = {'feature': feature}
            if batch_index is not None:
                meta['batch'] = batch_index
            cts.append(self.trusted_reset.encrypt_vector(
                X[:, feature], step_prefix='crypto', **meta))
        return cts

    def _forward_encrypted(self, current, samples, *, retain_cache=False):
        activations, derivatives = [current], []
        for index, (layer, weights, bias) in enumerate(zip(self.spec.layers, self.weights, self.biases)):
            current = self.worker.affine(current, weights, bias)
            if index == len(self.weights) - 1:
                break  # Linear prediction is decrypted directly; no refresh needed.
            if self.spec.polynomial_mode:
                current, derivative = self.worker.polynomial_activation(current, layer.activation)
            else:
                current, derivative = self.trusted_reset.activate(current, layer.activation, samples)
            activations.append(current)
            derivatives.append(derivative)
        prediction = np.column_stack([
            self.trusted_reset._decrypt(ciphertext, samples) for ciphertext in current])
        if retain_cache:
            return prediction, (activations, derivatives)
        return prediction

    def forward(self, X, *, retain_cache=False):
        X = self._check_X(X)
        if len(X) > self.slots:
            raise ValueError(f"forward accepts at most {self.slots} samples; use predict() for batches")
        return self._forward_encrypted(self._encrypt_inputs(X), len(X), retain_cache=retain_cache)

    def _check_targets(self, X, y):
        y = np.asarray(y, dtype=float)
        if y.ndim == 1:
            y = y[:, None]
        if y.ndim != 2 or y.shape != (len(X), self.spec.layers[-1].units):
            raise ValueError("y must have one target column per output unit")
        if not np.isfinite(y).all():
            raise ValueError('targets must be finite')
        return y

    def pack_dataset(self, X, y, *, batch_size=None, progress=None):
        """Encrypt input batches once for reuse by every training epoch."""
        X = self._check_X(X)
        y = self._check_targets(X, y)
        batch_size = self.slots if batch_size is None else batch_size
        if not isinstance(batch_size, int) or not 0 < batch_size <= self.slots:
            raise ValueError(f"batch_size must be in 1..{self.slots}")
        batches = []
        total_batches = int(np.ceil(len(X) / batch_size))
        for batch_index, start in enumerate(range(0, len(X), batch_size), start=1):
            stop = min(start + batch_size, len(X))
            target = y[start:stop].copy()
            batches.append(FHEPackedBatch(self._encrypt_inputs(X[start:stop], batch_index=batch_index - 1), target,
                self._encrypt_inputs(target, batch_index=batch_index - 1) if self.spec.polynomial_mode else None))
            if progress:
                progress("encrypt", batch_index, total_batches)
        return FHEPackedDataset(batches, len(X))

    def _batch_gradients(self, batch, total_samples):
        samples = len(batch.targets)
        if self.spec.polynomial_mode:
            if batch.encrypted_targets is None:
                raise ValueError('Polynomial training requires encrypted targets')
            weights, biases = (self._encrypted_parameters if self.encrypted_weights
                               else (self.weights, self.biases))
            return self.worker.polynomial_batch(batch.inputs, batch.encrypted_targets,
                self.spec, weights, biases, samples, total_samples, self.slots)
        if self.encrypted_weights:
            raise ValueError('Encrypted weights require a polynomial network')
        prediction, (activations, derivatives) = self._forward_encrypted(
            batch.inputs, samples, retain_cache=True)
        if self.spec.loss == "mse":
            error = prediction - batch.targets
            loss = float(np.mean(error ** 2))
            output_delta = 2 * error / (total_samples * error.shape[1])
        else:
            loss_sum, output_delta = loss_terms(self.spec.loss, prediction, batch.targets, total_samples)
            loss = loss_sum / loss_denominator(self.spec.loss, samples, prediction.shape[1])
        delta = [self.trusted_reset.encrypt_vector(output_delta[:, unit])
                 for unit in range(output_delta.shape[1])]
        gradients = [None] * len(self.weights)
        for index in range(len(self.weights) - 1, -1, -1):
            gradient_cts = self.worker.weight_gradients(
                activations[index], delta, self.slots)
            gradients[index] = [value for row in gradient_cts for value in row] + [
                self.worker.cc.EvalSum(value, self.slots) for value in delta]
            if index:
                previous = self.worker.propagate(delta, self.weights[index])
                delta = self.trusted_reset.reset_delta(
                    previous, derivatives[index - 1], samples)
        return loss, gradients

    def decode_gradients(self, sums):
        gradients = []
        for weights, packed in zip(self.weights, sums):
            decoded = np.array([self.trusted_reset.decrypt_scalar(value, 1) for value in packed])
            gradients.append((decoded[:weights.size].reshape(weights.shape), decoded[weights.size:]))
        return gradients

    def decode_packed(self, packed, count, block=1, bias_from=None, paired=False):
        """Decrypt one layer's packed gradient ciphertexts into ``count`` values.

        block 1 is the pack_scalars layout, one value per slot; larger blocks add the
        partial sums of each block after decryption (unpack_blocks).

        With complex slots a weight gradient is the real part of its sum (feature times
        conjugated delta). From ``bias_from`` on, the values are bias totals of conjugated
        deltas, whose gradient is real - imaginary.

        ``paired`` (complex slots, native ``nn_finish_paired``): pair r = values 2r and 2r + 1
        sits where value r would, value 2r in the real and 2r + 1 in the imaginary part, both
        already final (the GPU applied the bias rule).
        """
        if paired:
            if not self.trusted_reset.complex_slots:
                raise ValueError('Paired gradients need complex slots')
            pairs = (count + 1) // 2
            sizes = packed_slot_counts(pairs, self.slots, block)
            if len(packed) != len(sizes):
                raise RuntimeError('Invalid packed NN gradient count')
            slots = [self.trusted_reset._decrypt_slots(value, size)
                     for value, size in zip(packed, sizes)]
            flat = np.empty(2 * pairs)
            flat[0::2] = unpack_blocks([s.real for s in slots], pairs, block)
            flat[1::2] = unpack_blocks([s.imag for s in slots], pairs, block)
            return flat[:count]
        sizes = packed_slot_counts(count, self.slots, block)
        if len(packed) != len(sizes):
            raise RuntimeError('Invalid packed NN gradient count')
        if self.trusted_reset.complex_slots:
            slots = [self.trusted_reset._decrypt_slots(value, size)
                     for value, size in zip(packed, sizes)]
            real = unpack_blocks([s.real for s in slots], count, block)
            imag = unpack_blocks([s.imag for s in slots], count, block)
            if bias_from is not None:
                real[bias_from:] -= imag[bias_from:]
            return real
        return unpack_blocks([self.trusted_reset._decrypt(value, size)
                              for value, size in zip(packed, sizes)], count, block)

    def train_packed(self, dataset, *, epochs=100, learning_rate=0.01, progress=None, optimizer=None):
        if not isinstance(dataset, FHEPackedDataset) or not dataset.batches:
            raise ValueError("dataset must contain at least one packed batch")
        if epochs < 1 or learning_rate <= 0:
            raise ValueError("epochs and learning_rate must be positive")
        losses = []
        for epoch in range(epochs):
            original = self.begin_step(optimizer)
            if self.encrypted_weights:
                self._encrypted_parameters = nest_parameters(self.spec, self.encrypt_parameters())
            total_loss = 0.0
            sums = None
            for batch_index, batch in enumerate(dataset.batches, start=1):
                loss, gradients = self._batch_gradients(batch, dataset.samples)
                if self.spec.polynomial_mode:
                    total_loss = loss if batch_index == 1 else self.worker.cc.EvalAdd(total_loss, loss)
                else:
                    total_loss += loss * len(batch.targets)
                sums = gradients if sums is None else [[self.worker.cc.EvalAdd(a, b)
                    for a, b in zip(left, right)] for left, right in zip(sums, gradients)]
                if progress:
                    progress("train", batch_index, len(dataset.batches), epoch + 1, epochs)
            if self.spec.polynomial_mode:
                total_loss = self.trusted_reset.decrypt_scalar(
                    self.worker.cc.EvalSum(total_loss, self.slots), 1) * dataset.samples / self.spec.layers[-1].units
            losses.append(total_loss / dataset.samples)
            decoded = self.decode_gradients(sums)
            if self.spec.polynomial_mode:
                factor = 2.0 / (dataset.samples * self.spec.layers[-1].units)
                decoded = [(weight * factor, bias * factor) for weight, bias in decoded]
            self.finish_step(decoded, original, optimizer, learning_rate)
        return losses

    def train(self, X, y, *, epochs=100, learning_rate=0.01, batch_size=None,
              progress=None, optimizer=None):
        return self.train_packed(
            self.pack_dataset(X, y, batch_size=batch_size, progress=progress),
            epochs=epochs, learning_rate=learning_rate, progress=progress, optimizer=optimizer)

    def predict(self, X):
        X = self._check_X(X)
        predictions = []
        for start in range(0, len(X), self.slots):
            stop = min(start + self.slots, len(X))
            predictions.append(self.forward(X[start:stop]))
        return np.vstack(predictions)
