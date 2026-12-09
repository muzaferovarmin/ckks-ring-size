"""
FHE Federated Learning — Server (bucket-backed, row-level pruning + repack)
===========================================================================

MULTI-FEATURE LINEAR MODEL: y = w_0*x_0 + w_1*x_1 + ... + w_D*x_D + b

Workers train on encrypted data, server aggregates encrypted gradients before decrypting the sum.
Pruning happens server-side; data is re-packed and redistributed.
Secret keys stay on the trusted host. Optional trusted CPU reset children
receive key material only through private pipes, never Ray or GPU workers.

OPTIMIZER: selected by FHE_OPTIMIZER (plaintext state, server-side).

Encrypted models and gradients travel in one binary archive per transfer.
Optional plaintext weights and bias travel as JSON.
Gradient archives download concurrently; deserialization and encrypted
aggregation run sequentially on the main thread.
"""
import hashlib
import math
import os
import time
import tempfile
import json
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor, as_completed, Future, wait, FIRST_COMPLETED
from contextlib import nullcontext

import numpy as np
import ray

from openfhe import (
    CCParamsCKKSRNS, CKKSDataType,
    GenCryptoContext,
    PKESchemeFeature,
    BINARY,
    SecurityLevel,
    SerializeToFile,
    DeserializeCryptoContext,
    DeserializePublicKey,
    DeserializePrivateKey,
)

from .fhe_common import (
    CFG,
    encrypt_fresh,
    bundle_prefix,
    round_prefix,
    loadWeatherData,
    paired_gradients,
)
from .storage import (
    get_fs,
    put_json,
    get_json,
    serialize_to_bucket,
    serialize_ciphertext_batch,
    deserialize_ciphertext_batch,
    download_file,
    new_tmp_path,
    upload_file,
    serialize_ciphertext_vector,
    load_ciphertext_vector,
    deserialize_ciphertext_vector_bytes,
    serialize_ciphertext_vector_bytes,
    delete_file,
)
from .fhe_prune import RepackPruner
from .fhe_worker import FHEWorker
from .fhe_profile import PipelineProfiler
from .optimizers import AdamState, OptimizerState, make_optimizer
from .neural_network import (NetworkSpec, FHENeuralNetwork, check_block, loss_denominator,
                             loss_terms)
from .trusted_reset import output_operation
from .fhe_nn_worker import FHENeuralWorker
from .fides_backend import accumulate_rotations, gpu_actor, worker_options

_RESIDENT_NN_SESSIONS = {}


def clear_resident_nn_sessions():
    """Release persistent NN actors and their native GPU contexts."""
    while _RESIDENT_NN_SESSIONS:
        _, workers = _RESIDENT_NN_SESSIONS.popitem()
        for worker in workers:
            ray.kill(worker)


# ============================================================
# 1. DATA
# ============================================================


def load_data(cfg):
    """Load and preprocess data. Use all features for multi-feature linear model.

    Returns
    -------
    X : np.ndarray  — normalized feature matrix (n, D)
    y : np.ndarray  — normalized 1-D training target vector
    stats : dict    — normalization stats + raw arrays for baselines
    X_test_poly, y_test — held-out data (plaintext evaluation only)
    """
    X_train_poly, X_test_poly, y_train, y_test, X_validation_poly, y_validation = loadWeatherData(cfg, return_validation=True)

    X_train_poly = np.asarray(X_train_poly)
    y_train = np.asarray(y_train)

    print(f"[server] X_train_poly shape: {X_train_poly.shape}, y_train shape: {y_train.shape}")

    # Ensure 2-D feature matrix
    if X_train_poly.ndim == 1:
        X_train_poly = X_train_poly.reshape(-1, 1)
        print("[server] NOTE: X_train_poly was 1-D; reshaped to 2-D (n, 1)")

    n_samples, n_features = X_train_poly.shape
    X_raw = X_train_poly.astype(float, copy=False)
    y_raw = y_train.astype(float, copy=False)

    # Normalize each feature independently
    X_means = X_raw.mean(axis=0)        # Shape (D,)
    X_stds = X_raw.std(axis=0)          # Shape (D,)
    X_stds[X_stds == 0] = 1.0

    y_mean = y_raw.mean()
    y_std = y_raw.std()
    y_std = y_std if y_std > 0 else 1.0

    X = (X_raw - X_means) / X_stds
    y = (y_raw - y_mean) / y_std

    print(f"[server] Using all {n_features} features "
          f"(n={len(X)}, chunks={math.ceil(len(X) / cfg.chunk_size)})")

    stats = {
        "X_means": X_means,    # Arrays, not scalars
        "X_stds": X_stds,      # Arrays, not scalars
        "y_mean": y_mean,
        "y_std": y_std,
        "n": len(X),
        "n_features": n_features,
        "X_validation": X_validation_poly, "y_validation": y_validation,
    }
    return X, y, stats, X_test_poly, y_test


# ============================================================
# 2. CRYPTO CONTEXT
# ============================================================


def setup_crypto_context(cfg):
    if cfg.chunk_size > cfg.ring_dim // 2:
        raise ValueError(
            f"chunk_size={cfg.chunk_size} exceeds ring_dim/2="
            f"{cfg.ring_dim // 2} available CKKS slots. "
            f"Either lower FHE_CHUNK_SIZE or raise FHE_RING_DIM.")

    depth = cfg.compute_depth_per_round + cfg.depth_buffer

    parameters = CCParamsCKKSRNS()
    parameters.SetMultiplicativeDepth(depth)
    parameters.SetScalingModSize(cfg.scaling_mod_size)
    parameters.SetRingDim(cfg.ring_dim)
    parameters.SetBatchSize(cfg.chunk_size)
    parameters.SetFirstModSize(getattr(cfg, "first_mod_size", 30))
    parameters.SetSecurityLevel(SecurityLevel.HEStd_128_classic)
    if getattr(cfg, "ckks_complex", False):
        # The default REAL data type drops the imaginary part when encoding.
        parameters.SetCKKSDataType(CKKSDataType.COMPLEX)
    cc = GenCryptoContext(parameters)
    cc.Enable(PKESchemeFeature.PKE)
    cc.Enable(PKESchemeFeature.KEYSWITCH)
    cc.Enable(PKESchemeFeature.LEVELEDSHE)
    cc.Enable(PKESchemeFeature.ADVANCEDSHE)
    keys = cc.KeyGen()
    cc.EvalMultKeyGen(keys.secretKey)
    cc.EvalSumKeyGen(keys.secretKey)
    if getattr(cfg, "worker_backend", "openfhe") == "fideslib":
        cc.EvalRotateKeyGen(keys.secretKey, [1 << i for i in range(cfg.chunk_size.bit_length() - 1)])
        if getattr(cfg, "fides_accumulate", False):
            # The powers of two above already exist; Accumulate also rotates by 3, 12, 48, ...
            cc.EvalRotateKeyGen(keys.secretKey, [
                i for i in accumulate_rotations(cfg.chunk_size) if i & (i - 1)])
        if getattr(cfg, "ckks_complex", False):
            # Conjugation key for the paired GPU reduce; the insert merges with the rotation keys.
            cc.InsertEvalAutomorphismKey(
                cc.EvalAutomorphismKeyGen(keys.secretKey, [2 * cc.GetRingDimension() - 1]),
                keys.publicKey.GetKeyTag())
        if cfg.chunk_size == 16384 and getattr(cfg, 'training_mode', 'linear') != 'nn':
            cc.EvalRotateKeyGen(keys.secretKey, [
                3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15,
                80, 96, 112, 144, 160, 176, 192, 208, 224, 240,
                288, 320, 352, 384, 416, 448, 480,
            ])

    print(f"[server] CKKS context ready: depth={depth}, "
          f"ring_dim={cc.GetRingDimension()}, batch={cfg.chunk_size}")
    return cc, keys


def _cache_id(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def crypto_cache_id(cfg):
    """Everything setup_crypto_context reads, so equal ids mean interchangeable contexts."""
    return _cache_id(dict(
        version=1, ring_dim=cfg.ring_dim, slots=cfg.chunk_size,
        depth=cfg.compute_depth_per_round + cfg.depth_buffer, scaling=cfg.scaling_mod_size,
        first=getattr(cfg, "first_mod_size", 30),
        backend=getattr(cfg, "worker_backend", "openfhe"),
        mode=getattr(cfg, "training_mode", "linear"),
        # Accumulate adds rotation keys; keys cached without them would fail on the GPU.
        accumulate=bool(getattr(cfg, "fides_accumulate", False)),
        complex_slots=bool(getattr(cfg, "ckks_complex", False)),
        # Complex slots on the GPU add the conjugation key; only those ids change.
        **({"conjugate": True} if getattr(cfg, "ckks_complex", False)
           and getattr(cfg, "worker_backend", "openfhe") == "fideslib" else {})))


def _eval_keys_loaded(getter, tag):
    try:
        return len(getter(tag)) > 0
    except Exception:  # OpenFHE throws when no keys exist for the tag
        return False


_KEY_FILES = ("cc.bin", "pubkey.bin", "secret.key", "evalmult.bin", "evalautomorphism.bin")


def cached_crypto_context(cfg):
    """setup_crypto_context, reusing the keys of an earlier run with the same parameters.

    Cached inputs are only valid under the keys that encrypted them, so the keys are cached
    too. The directory holds the secret key and stays on the trusted host (mode 0700/0600).
    """
    if not getattr(cfg, "nn_input_cache", False):
        return setup_crypto_context(cfg)
    root = Path(cfg.nn_key_cache) / crypto_cache_id(cfg)
    if (root / "complete").exists():
        cc, ok = DeserializeCryptoContext(str(root / "cc.bin"), BINARY)
        public_key, ok_public = DeserializePublicKey(str(root / "pubkey.bin"), BINARY)
        secret_key, ok_secret = DeserializePrivateKey(str(root / "secret.key"), BINARY)
        if not (ok and ok_public and ok_secret):
            raise RuntimeError(f"cached keys in {root} are unreadable; delete the directory")
        # OpenFHE keeps eval keys in a process-wide map by key tag and refuses duplicates,
        # so load each file only if this process has not registered that tag yet.
        tag = public_key.GetKeyTag()
        for getter, loader, name in (
                (cc.GetEvalMultKeyVector, cc.DeserializeEvalMultKey, "evalmult.bin"),
                (cc.GetEvalAutomorphismKeyMap, cc.DeserializeEvalAutomorphismKey, "evalautomorphism.bin")):
            if not _eval_keys_loaded(getter, tag) and not loader(str(root / name), BINARY):
                raise RuntimeError(f"cached keys in {root} are unreadable; delete the directory")
        print(f"[server] CKKS context and keys reused from {root}")
        return cc, SimpleNamespace(publicKey=public_key, secretKey=secret_key)
    cc, keys = setup_crypto_context(cfg)
    staging = root.with_name(f"{root.name}.tmp-{os.getpid()}")
    staging.mkdir(parents=True, mode=0o700)
    root.parent.chmod(0o700)
    written = (SerializeToFile(str(staging / "cc.bin"), cc, BINARY)
               and SerializeToFile(str(staging / "pubkey.bin"), keys.publicKey, BINARY)
               and SerializeToFile(str(staging / "secret.key"), keys.secretKey, BINARY)
               and cc.SerializeEvalMultKey(str(staging / "evalmult.bin"), BINARY)
               and cc.SerializeEvalAutomorphismKey(str(staging / "evalautomorphism.bin"), BINARY))
    if not written:
        raise RuntimeError(f"could not cache keys in {staging}")
    for name in _KEY_FILES:
        (staging / name).chmod(0o600)
    (staging / "complete").touch()
    try:
        staging.rename(root)
    except OSError:
        # Another run cached the same parameters first; keep using this run's own keys.
        pass
    else:
        print(f"[server] CKKS context and keys cached in {root}")
    return cc, keys


def encrypt_nn_inputs(model, X, y, cfg, fs, profiler, progress, batch_size, with_targets=False):
    """Encrypt the training batches, or reuse an earlier run's identical ciphertexts.

    Returns one (key, start, stop) per batch. With nn_input_cache the batches live under
    nn-input-cache/<id>, where the id covers the keys, the exact training arrays and the
    batch size; manifest.json is written last and marks the set complete.
    """
    count = math.ceil(len(X) / batch_size)
    spans = [(start, min(start + batch_size, len(X))) for start in range(0, len(X), batch_size)]
    if not getattr(cfg, "nn_input_cache", False):
        root, cached = f"{cfg.run_id}/nn/input", False
    else:
        data = hashlib.sha256()
        for array in ((X, y) if with_targets else (X,)):
            array = np.ascontiguousarray(array, dtype=np.float64)
            data.update(repr(array.shape).encode())
            data.update(array.tobytes())
        root = "nn-input-cache/" + _cache_id(dict(
            version=1, crypto=crypto_cache_id(cfg), batch_size=batch_size, targets=with_targets,
            key_tag=model.trusted_reset.public_key.GetKeyTag(), data=data.hexdigest()))
        try:
            cached = get_json(fs, cfg.bucket, f"{root}/manifest.json").get("batches") == count
        except (FileNotFoundError, OSError, ValueError):
            cached = False
    keys = [f"{root}/batch_{index}.zip" for index in range(count)]
    if cached:
        print(f"[server] reusing {count} encrypted input batches from {root}")
        profiler.add("nn_input_cache_hit", 0.0, batches=count)
        return [(key, start, stop) for key, (start, stop) in zip(keys, spans)]
    for index, (key, (start, stop)) in enumerate(zip(keys, spans)):
        with profiler.step("nn_encrypt_input", batch=index):
            encrypted = model._encrypt_inputs(X[start:stop], batch_index=index)
            if with_targets:
                encrypted += model._encrypt_inputs(y[start:stop], batch_index=index)
            serialize_ciphertext_vector(fs, encrypted, cfg.bucket, key, profiler=profiler, batch_index=index)
        progress("encrypt", index + 1, count)
    if getattr(cfg, "nn_input_cache", False):
        put_json(fs, cfg.bucket, f"{root}/manifest.json", {"batches": count, "batch_size": batch_size})
    return [(key, start, stop) for key, (start, stop) in zip(keys, spans)]


# ============================================================
# 3. PUBLIC WORKER BUNDLE
# ============================================================


def serialize_public_bundle(cc, keys, fs, cfg):
    prefix = bundle_prefix(cfg)

    serialize_to_bucket(fs, cc, cfg.bucket, f"{prefix}/cc.bin")
    serialize_to_bucket(fs, keys.publicKey, cfg.bucket, f"{prefix}/pubkey.bin")

    tmp = new_tmp_path()
    try:
        cc.SerializeEvalMultKey(tmp, BINARY)
        upload_file(fs, tmp, cfg.bucket, f"{prefix}/evalmult.bin")
    finally:
        os.remove(tmp)

    tmp = new_tmp_path()
    try:
        cc.SerializeEvalAutomorphismKey(tmp, BINARY)
        upload_file(fs, tmp, cfg.bucket, f"{prefix}/evalautomorphism.bin")
    finally:
        os.remove(tmp)

    print(f"[server] Public worker bundle written to {prefix}")


# ============================================================
# 4. OPTIMIZERS AND STOPPING
# ============================================================




def make_nn_optimizer(cfg, model):
    """NN rate is explicit; all optimizer moments remain on the trusted head."""
    from dataclasses import replace
    return make_optimizer(replace(cfg, optimizer_lr=(cfg.optimizer_lr
        if cfg.optimizer_lr is not None else cfg.nn_learning_rate)), model.parameter_vector().size)


class R2Monitor:
    """Evaluate a fixed held-out split, in original target units.

    Patience counts consecutive scheduled checks, not rounds. An undefined or
    nonfinite score resets patience and can never trigger a target stop.
    """
    def __init__(self, cfg, X_test, y_test, stats):
        self.cfg = cfg
        self.enabled = cfg.r2_enabled or cfg.r2_target is not None
        self.X = (np.asarray(X_test) - stats["X_means"]) / stats["X_stds"]
        self.y = np.asarray(y_test)
        self.y_mean, self.y_std = stats["y_mean"], stats["y_std"]
        self.ss_tot = float(np.sum((self.y - self.y.mean()) ** 2))
        self.hits = 0

    def check(self, completed_rounds, weights, bias):
        if not self.enabled or completed_rounds % self.cfg.r2_interval:
            return None, False
        prediction = (self.X @ np.asarray(weights) + bias) * self.y_std + self.y_mean
        with np.errstate(over="ignore", invalid="ignore"):
            score = (float(1 - np.sum((self.y - prediction) ** 2) / self.ss_tot)
                     if self.ss_tot > 0 else float("nan"))
        hit = (self.cfg.r2_target is not None and np.isfinite(score)
               and score >= self.cfg.r2_target)
        self.hits = self.hits + 1 if hit else 0
        return score, self.hits >= self.cfg.r2_patience


def stopping_reason(cfg, stable_rounds, r2_reached):
    if cfg.stop_criterion in ("r2", "either") and r2_reached:
        return "R² target reached"
    if cfg.stop_criterion in ("convergence", "either") and stable_rounds >= cfg.convergence_patience:
        return "parameter convergence"
    return None


# ============================================================
# 5. MODEL
# ============================================================


def init_model(cc, keys, cfg, n_features):
    """Initialize model weights: one per feature + bias."""
    if not cfg.encrypt_weights:
        return [0.0] * n_features, 0.0
    w_list = [encrypt_fresh(cc, keys.publicKey, [0.0] * cfg.chunk_size)
              for _ in range(n_features)]
    b = encrypt_fresh(cc, keys.publicKey, [0.0] * cfg.chunk_size)
    return w_list, b


def model_values(cc, keys, cfg, weights, bias):
    """Return plaintext parameters for server-side updates and evaluation."""
    if not cfg.encrypt_weights:
        return list(weights), float(bias)
    values = []
    for ct in [*weights, bias]:
        pt = cc.Decrypt(keys.secretKey, ct)
        pt.SetLength(1)
        values.append(pt.GetRealPackedValue()[0])
    return values[:-1], values[-1]


def write_model(w_list, b, fs, cfg, round_idx):
    """Publish the encrypted archive or plaintext JSON model."""
    if cfg.encrypt_weights:
        serialize_ciphertext_batch(
            fs, w_list, b, cfg.bucket, f"{round_prefix(cfg, round_idx)}/model.zip")
    else:
        put_json(fs, cfg.bucket, f"{round_prefix(cfg, round_idx)}/model.json",
                 {"version": 1, "weights": list(w_list), "bias": float(b)})


# ============================================================
# 6. AGGREGATION  (parallelized GCS downloads)
# ============================================================


def aggregate_worker_gradients(cc, fs, cfg, round_idx, worker_results, n_features,
                               max_download_workers=16, profiler=None):
    """Fetch all active workers concurrently, then deserialize and sum in order.

    Any missing or invalid result aborts the round: averaging a partial sum
    by the full dataset size would produce an incorrect gradient.
    """
    active_wids = [r["worker_id"] for r in worker_results if r["chunks_used"] > 0]
    if not active_wids:
        raise RuntimeError("No gradients: all workers are idle")
    if len(set(active_wids)) != len(active_wids):
        raise ValueError("Duplicate worker results")
    prefix = round_prefix(cfg, round_idx)
    total_w, total_b = None, None
    with tempfile.TemporaryDirectory(prefix="fhe-gradients-") as root:
        paths = {wid: os.path.join(root, f"worker_{i}.zip")
                 for i, wid in enumerate(active_wids)}
        t0 = time.perf_counter()
        context = profiler.step("download_gradient_archives", round=round_idx,
                                workers=len(active_wids)) if profiler else nullcontext()
        with context, ThreadPoolExecutor(max_workers=min(max_download_workers, len(active_wids))) as pool:
            futures = [pool.submit(download_file, fs, cfg.bucket,
                                   f"{prefix}/grad_worker_{wid}.zip", paths[wid])
                       for wid in active_wids]
            for future in as_completed(futures):
                future.result()
        print(f"[server]   gradient download: {time.perf_counter() - t0:.2f}s "
              f"({len(active_wids)} archives)")
        for wid in active_wids:
            context = profiler.step("deserialize_gradient_archive", round=round_idx,
                                    worker=wid) if profiler else nullcontext()
            with context:
                weights, bias = deserialize_ciphertext_batch(paths[wid], n_features)
            context = profiler.step("aggregate_worker_gradient", round=round_idx,
                                    worker=wid) if profiler else nullcontext()
            with context:
                if total_w is None:
                    total_w, total_b = weights, bias
                else:
                    total_w = [cc.EvalAdd(a, b) for a, b in zip(total_w, weights)]
                    total_b = cc.EvalAdd(total_b, bias)
    return total_w, total_b


# ============================================================
# 7. ONE FEDERATED ROUND
# ============================================================


def run_round(cc, keys, fs, w_list, b, cfg, total_n, round_idx, workers, optimizer,
              profiler=None, precomputed_worker_results=None, diagnostics=None, dispatch=None,
              l2_penalty=0.0):
    """Run one federated round using the selected server-side optimizer."""
    n_features = len(w_list)
    t0 = time.perf_counter()
    # Nesterov workers evaluate the lookahead model, but update the base model.
    base_values = None
    if getattr(optimizer, "name", None) == "nesterov":
        base_values = model_values(cc, keys, cfg, w_list, b)
        look_w, look_b = optimizer.evaluation_point(*base_values)
        if cfg.encrypt_weights:
            eval_w = [encrypt_fresh(cc, keys.publicKey, [v] * cfg.chunk_size) for v in look_w]
            eval_b = encrypt_fresh(cc, keys.publicKey, [look_b] * cfg.chunk_size)
        else:
            eval_w, eval_b = look_w, look_b
        with profiler.step("write_model", round=round_idx) if profiler else nullcontext():
            write_model(eval_w, eval_b, fs, cfg, round_idx)
    else:
        with profiler.step("write_model", round=round_idx) if profiler else nullcontext():
            write_model(w_list, b, fs, cfg, round_idx)
    t_write = time.perf_counter() - t0

    t0 = time.perf_counter()
    with profiler.step("dispatch_and_wait_workers", round=round_idx) if profiler else nullcontext():
        if precomputed_worker_results is None:
            worker_results = (dispatch("compute_round", round_idx) if dispatch else
                              ray.get([w.compute_round.remote(round_idx) for w in workers]))
        else:
            worker_results = precomputed_worker_results
    if profiler:
        for result in worker_results:
            profiler.extend(result.get("profile", []))
    t_workers = time.perf_counter() - t0
    print(f"[server] all workers completed round {round_idx}  [{t_workers:.1f}s]")

    t0 = time.perf_counter()
    grad_w_list, grad_b_ct = aggregate_worker_gradients(
        cc, fs, cfg, round_idx, worker_results, n_features, profiler=profiler)
    t_agg = time.perf_counter() - t0

    # ============================================================
    # Decrypt all gradients
    # ============================================================
    t0 = time.perf_counter()
    with profiler.step("decrypt_and_read_gradients", round=round_idx) if profiler else nullcontext():
        pt_grad_w = [cc.Decrypt(keys.secretKey, gw) for gw in grad_w_list]
        pt_grad_b = cc.Decrypt(keys.secretKey, grad_b_ct)

        for j in range(n_features):
            pt_grad_w[j].SetLength(cfg.chunk_size)
        pt_grad_b.SetLength(cfg.chunk_size)

    # ============================================================
    # Average the gradient over samples.
    # NOTE: no lr here — the optimizer owns the learning rate.
    # ============================================================
    with profiler.step("average_gradients", round=round_idx) if profiler else nullcontext():
        grad_vals_w = [pt_grad_w[j].GetRealPackedValue()[0] / total_n
                       for j in range(n_features)]
        grad_val_b = pt_grad_b.GetRealPackedValue()[0] / total_n

    # ============================================================
    # Read current model parameters
    # ============================================================
    with profiler.step("decrypt_current_model", round=round_idx) if profiler else nullcontext():
        w_vals, b_old_val = base_values if base_values is not None else model_values(cc, keys, cfg, w_list, b)
    eval_weights = look_w if base_values is not None else w_vals
    grad_vals_w = (np.asarray(grad_vals_w) + l2_penalty * np.asarray(eval_weights)).tolist()
    if diagnostics is not None:
        diagnostics.update(gradient=[*grad_vals_w, grad_val_b], workers=worker_results)
    t_decrypt = time.perf_counter() - t0

    # ============================================================
    # Server-side optimizer update
    # ============================================================
    t0 = time.perf_counter()
    with profiler.step("optimizer_update", round=round_idx) if profiler else nullcontext():
        w_new_vals, b_new_val = optimizer.step(w_vals, b_old_val,
                                          grad_vals_w, grad_val_b)
    t_optimizer = time.perf_counter() - t0
    if not np.all(np.isfinite([*w_new_vals, b_new_val])):
        raise RuntimeError("Optimizer produced nonfinite parameters; reduce the learning rate.")

    # ============================================================
    # Compute relative changes (for convergence check)
    # ============================================================
    w_rels = [abs(w_new_vals[j] - w_vals[j]) / max(abs(w_vals[j]), 1.0)
              for j in range(n_features)]
    b_rel = abs(b_new_val - b_old_val) / max(abs(b_old_val), 1.0)

    # ============================================================
    # Fresh encryption (resets CKKS level budget)
    # ============================================================
    t0 = time.perf_counter()
    with profiler.step("encrypt_next_model", round=round_idx) if profiler else nullcontext():
        if cfg.encrypt_weights:
            w_new_list = [encrypt_fresh(cc, keys.publicKey, [v] * cfg.chunk_size)
                          for v in w_new_vals]
            b_new = encrypt_fresh(cc, keys.publicKey, [b_new_val] * cfg.chunk_size)
        else:
            w_new_list, b_new = w_new_vals, b_new_val
    t_encrypt = time.perf_counter() - t0

    print(f"[server]   breakdown: write={t_write:.2f}s aggregate(dl+add)={t_agg:.2f}s "
          f"decrypt={t_decrypt:.2f}s optimizer={t_optimizer:.3f}s encrypt={t_encrypt:.2f}s")

    return (w_new_list, b_new,
            w_new_vals, b_new_val,
            w_rels, b_rel)


# ============================================================
# 8. BASELINES
# ============================================================


def plaintext_gradient_descent(X, y, cfg, label="Plaintext GD"):
    """Plaintext GD: linear model y = X @ w + b"""
    n, D = X.shape
    w = np.zeros(D)
    b = 0.0
    scale = cfg.lr / n
    stable = 0

    for round_idx in range(cfg.max_rounds):
        y_pred = X @ w + b
        error = y_pred - y

        w_new = w - scale * (X.T @ error)
        b_new = b - scale * np.sum(error)

        if np.allclose(w_new, w, rtol=cfg.convergence_tolerance) and \
           np.abs(b_new - b) / max(np.abs(b), 1.0) < cfg.convergence_tolerance:
            stable += 1
        else:
            stable = 0

        w, b = w_new, b_new
        if stable >= cfg.convergence_patience:
            print(f"[server] {label} converged after {round_idx + 1} rounds")
            break
    else:
        print(f"[server] {label} reached max_rounds={cfg.max_rounds}")

    return w, b


def plaintext_optimizer(X, y, cfg, label="Plaintext optimizer", name=None):
    """Plaintext baseline using the selected optimizer on normalized data."""
    n, D = X.shape
    w = np.zeros(D)
    b = 0.0

    optimizer = make_optimizer(cfg, D, name)

    stable = 0

    for round_idx in range(cfg.max_rounds):
        eval_w, eval_b = (optimizer.evaluation_point(w, b)
                          if hasattr(optimizer, "evaluation_point") else (w, b))
        y_pred = X @ eval_w + eval_b
        error = y_pred - y

        # Mean gradients (same convention as the FHE server path)
        grad_w = (X.T @ error) / n
        grad_b = np.sum(error) / n

        w_new, b_new = optimizer.step(list(w), float(b), list(grad_w), float(grad_b))
        w_new = np.asarray(w_new)

        if np.all(np.abs(w_new - w) / np.maximum(np.abs(w), 1.0) < cfg.convergence_tolerance) and \
           np.abs(b_new - b) / max(np.abs(b), 1.0) < cfg.convergence_tolerance:
            stable += 1
        else:
            stable = 0

        w, b = w_new, b_new
        if stable >= cfg.convergence_patience:
            print(f"[server] {label} converged after {round_idx + 1} rounds")
            break
    else:
        print(f"[server] {label} reached max_rounds={cfg.max_rounds}")

    return w, b


def plaintext_adam(X, y, cfg, label="Plaintext ADAM"):
    """Backward-compatible Adam baseline."""
    return plaintext_optimizer(X, y, cfg, label, name="adam")


def denormalize(w_norm, b_norm, stats):
    """Denormalize multi-feature weights and bias."""
    X_means = stats["X_means"]  # Shape (D,)
    X_stds = stats["X_stds"]    # Shape (D,)
    y_mean = stats["y_mean"]
    y_std = stats["y_std"]

    # For each feature: w_j_real = y_std * w_j_norm / x_j_std
    w_real = y_std * w_norm / X_stds

    # Bias: b_real = y_mean + y_std * (b_norm - sum(w_norm_j * mean_j / std_j))
    b_real = y_mean + y_std * (b_norm - np.dot(w_norm, X_means / X_stds))

    return w_real, b_real


# ============================================================
# 9. MAIN
# ============================================================


def _nn_actor(cfg):
    contexts = getattr(cfg, "nn_gpu_contexts", 1)
    if contexts > 1:
        # Several FIDES contexts in one actor need Ray to run calls on threads.
        # gpu_actor() already returns an options wrapper, so merge in one call.
        return FHENeuralWorker.options(**worker_options(cfg), max_concurrency=contexts)
    return gpu_actor(FHENeuralWorker, cfg)


def _run_resident_neural_network(model, X, y, cfg, batch_size, progress,
                                 epoch_callback=None, gradient_callback=None):
    """Train small dense networks with resident FIDES windows.

    Polynomial networks keep the entire batch pass encrypted on the GPU.
    Exact networks retain trusted activation boundaries.
    """
    if getattr(cfg, "worker_backend", "openfhe") != "fideslib":
        raise RuntimeError("resident NN training requires worker_backend=fideslib")
    X = model._check_X(X)
    y = model._check_targets(X, y)
    capacity = model.trusted_reset.sample_capacity
    if not len(X) or not 0 < batch_size <= capacity:
        raise ValueError("training requires samples and a valid batch size")
    if model.trusted_reset.complex_slots:
        if model.spec.polynomial_mode:
            raise ValueError("Complex CKKS slots support trusted-reset networks only")
        if not (getattr(cfg, "nn_pack_gradients", False) or getattr(cfg, "nn_pack_block", 0)):
            raise ValueError("Complex CKKS slots need packed gradients (FHE_NN_PACK_BLOCK > 0)")
    # Fail before any GPU work on a block size the native worker would reject.
    for block in (getattr(cfg, "nn_pack_block", 0), getattr(cfg, "nn_weight_block", 0)):
        if block:
            check_block(block, model.slots)
    optimizer = make_nn_optimizer(cfg, model)
    fs = get_fs()
    cc = model.worker.cc
    profiler = getattr(model, "profiler", None) or PipelineProfiler(cfg.profile_enabled)
    model.profiler = profiler
    serialize_public_bundle(cc, type("Keys", (), {
        "publicKey": model.trusted_reset.public_key,
        "secretKey": model.trusted_reset.secret_key})(), fs, cfg)
    if not ray.is_initialized():
        address = os.getenv("RAY_ADDRESS")
        ray.init(address=address or None, ignore_reinit_error=True,
                 runtime_env={"env_vars": {name: os.environ[name] for name in (
                     "FHE_STORAGE_BACKEND", "FHE_DATA_DIR", "TMPDIR", "PYTHONUNBUFFERED"
                 ) if name in os.environ}},
                 **({} if address else {"resources": {"fhe_worker": cfg.num_workers}}))
    session_key = (
        cfg.bucket,
        bundle_prefix(cfg),
        cfg.num_workers,
        cfg.fides_executable,
        getattr(cfg, "nn_gpu_contexts", 1),
        model.trusted_reset.public_key.GetKeyTag(),
    )
    if getattr(cfg, "nn_persistent_session", True):
        workers = _RESIDENT_NN_SESSIONS.get(session_key)
        if workers is None:
            workers = [_nn_actor(cfg).remote(index, cfg)
                       for index in range(cfg.num_workers)]
            _RESIDENT_NN_SESSIONS[session_key] = workers
    else:
        workers = [_nn_actor(cfg).remote(index, cfg)
                   for index in range(cfg.num_workers)]
    records = []
    polynomial = model.spec.polynomial_mode
    spec_config = {'input_dim': model.spec.input_dim, 'loss': model.spec.loss,
                   'initialization_scale': model.spec.initialization_scale, 'layers': [
        {'units': layer.units, 'activation': layer.activation} for layer in model.spec.layers]}
    for index, (key, start, stop) in enumerate(encrypt_nn_inputs(
            model, X, y, cfg, fs, profiler, progress, batch_size, with_targets=polynomial)):
        records.append({"input": key, "targets": y[start:stop],
                        "samples": stop - start, "index": index})

    def ray_buffers(values):
        # Ray packs bytes with msgpack under the GIL (15 s per w128 epoch); numpy views go
        # out of band and are copied into the object store without it.
        return [np.frombuffer(value, dtype=np.uint8) for value in values]

    def reset_request(operation, values, samples, phase, aux=None, denominator=1.0):
        started = time.perf_counter()
        response = yield trusted.submit(operation, values, samples, aux, denominator)
        profiler.add(phase, time.perf_counter() - started)
        for step, seconds in response.get("timings", {}).items():
            profiler.add("trusted_native_" + step, seconds, scope_kind="trusted_child_work")
        return response

    def process_batch(worker, record, epoch, batch_index):
        window = (f"b{batch_index}" if cfg.nn_dataset_residency == "full"
                  else f"e{epoch}-b{batch_index}")
        if polynomial:
            yield worker.resident_polynomial_batch.remote(window, spec_config, record['samples'], len(X))
            return 0.0  # Encrypted loss is reduced and decrypted at epoch end.
        tensor_id = None
        derivatives = {}
        for layer_index, layer in enumerate(model.spec.layers):
            output_id = f"z{layer_index}"
            response = yield worker.resident_affine.remote(
                window, tensor_id, output_id, layer_index)
            if layer_index == len(model.spec.layers) - 1:
                reset = yield from reset_request(
                    output_operation(model.spec.loss), response["values"], record["samples"],
                    "nn_trusted_output", record["targets"].T,
                    loss_denominator(model.spec.loss, len(X), record["targets"].shape[1]))
                loss = reset["loss"]
                tensor_id = "delta-final"
            else:
                reset = yield from reset_request(
                    layer.activation, response["values"], record["samples"], "nn_trusted_activation")
                derivatives[layer_index] = reset["derivatives"]
                tensor_id = output_id
            yield worker.resident_import.remote(window, tensor_id, ray_buffers(reset["values"]))
        for layer_index in range(len(model.weights) - 1, -1, -1):
            input_id = None if layer_index == 0 else f"z{layer_index - 1}"
            delta_id = "delta-final" if layer_index == len(model.weights) - 1 else f"delta{layer_index}"
            previous_id = f"delta{layer_index - 1}"
            response = yield worker.resident_backward.remote(
                window, input_id, delta_id, previous_id if layer_index else None, layer_index)
            if layer_index:
                reset = yield from reset_request(
                    "delta", response["previous"], record["samples"], "nn_trusted_delta",
                    derivatives[layer_index - 1])
                yield worker.resident_import.remote(window, previous_id, ray_buffers(reset["values"]))
        return loss
    persistent_windows = {}
    trusted = None
    try:
        from .trusted_reset import NativeTrustedReset, PythonTrustedReset
        model.trusted_reset.profiler = profiler
        executable = os.getenv("FHE_NN_TRUSTED_EXECUTABLE")
        with profiler.step("trusted_service_setup"):
            threads = os.getenv("FHE_NN_TRUSTED_THREADS")
            trusted = None if polynomial else (NativeTrustedReset(model.trusted_reset, executable,
                       int(os.getenv("FHE_NN_TRUSTED_PROCESSES", "1")),
                       int(threads) if threads else None) if executable
                       else PythonTrustedReset(model.trusted_reset, profiler))
            if hasattr(trusted, "threads"):
                profiler.trusted_threads = trusted.threads
        losses = []
        for epoch in range(cfg.nn_epochs):
            epoch_start = time.perf_counter()
            ray.get([worker.begin_epoch.remote() for worker in workers])
            original = model.begin_step(optimizer)
            loss_sum = 0.0
            # Sliding window: each worker keeps window_batches // workers batches in flight (at
            # least one) and starts the next load and batch as soon as one finishes, so a slow
            # batch no longer holds back the whole group and loads overlap with training.
            full = cfg.nn_dataset_residency == "full"
            per_worker = max(1, cfg.nn_window_batches // len(workers))
            queues = [[record for record in records if record["index"] % len(workers) == w]
                      for w in range(len(workers))]
            inflight = [0] * len(workers)
            live = {}  # window -> worker, released when the batch ends or on failure

            def run_record(worker, record, w):
                window = f"b{record['index']}" if full else f"e{epoch}-b{record['index']}"
                if not full:
                    live[window] = worker
                yield worker.load_resident_window.remote(
                    window, record["input"], model.spec.input_dim +
                    (model.spec.layers[-1].units if polynomial else 0))
                # The first loads overlap with encrypting the weights. One reference can sit in the
                # driver's pending map once, so only the first record per worker yields it.
                if w not in weights_awaited:
                    weights_awaited.add(w)
                    yield weights_loaded[w]
                else:
                    ray.get(weights_loaded[w])
                if full:
                    persistent_windows[record["index"]] = (worker, window)
                loss = yield from process_batch(worker, record, epoch, record["index"])
                if not full:
                    yield worker.release_resident_window.remote(window)
                    live.pop(window, None)
                return loss
            pending, weights_loaded, weights_awaited = {}, {}, set()
            finished = 0

            def start_ready():
                for w, queue in enumerate(queues):
                    while queue and inflight[w] < per_worker:
                        task = run_record(workers[w], queue.pop(0), w)
                        pending[next(task)] = (task, w)
                        inflight[w] += 1
            try:
                start_ready()
                # The workers only ever hold ciphertext weights, fresh from the coordinator each
                # epoch. The first window loads are already queued, so they run on the GPU hosts
                # while the coordinator encrypts; load_weights follows them in each actor's queue
                # and every batch waits for it before its first affine.
                # shortcut: serial encryption on the coordinator; parallelise if it dominates epochs.
                weight_block = getattr(cfg, "nn_weight_block", 0)
                parameter_count = model.parameter_vector().size
                with profiler.step("nn_weight_encrypt", epoch=epoch + 1,
                                   parameters=parameter_count, block=weight_block):
                    payloads = serialize_ciphertext_vector_bytes(model.encrypt_parameters(weight_block))
                started = time.perf_counter()
                reference = ray.put(payloads)
                for w, worker in enumerate(workers):
                    weights_loaded[w] = worker.load_weights.remote(
                        reference, weight_block, parameter_count, spec_config)
                profiler.add("nn_weight_upload", time.perf_counter() - started, epoch=epoch + 1,
                             bytes=sum(len(payload) for payload in payloads) * len(workers))
                while pending:
                    ready = [ref for ref in pending if isinstance(ref, Future) and ref.done()]
                    if not ready:
                        remote = [ref for ref in pending if not isinstance(ref, Future)]
                        if remote:
                            ready, _ = ray.wait(remote, num_returns=1, timeout=0.01)
                        else:
                            ready = list(wait(pending, return_when=FIRST_COMPLETED).done)
                    if not ready:
                        continue
                    task, w = pending.pop(ready[0])
                    try:
                        value = ready[0].result() if isinstance(ready[0], Future) else ray.get(ready[0])
                        pending[task.send(value)] = (task, w)
                        continue
                    except StopIteration as completed:
                        loss = completed.value
                    loss_sum += loss
                    inflight[w] -= 1
                    finished += 1
                    progress("train", finished, len(records), epoch + 1, cfg.nn_epochs)
                    start_ready()
            finally:
                if live:
                    ray.get([worker.release_resident_window.remote(window)
                             for window, worker in live.items()])
            decoded = []
            pack_block = getattr(cfg, "nn_pack_block", 0)
            packed_gradients = cfg.nn_pack_gradients or bool(pack_block)
            paired = packed_gradients and paired_gradients(cfg)

            def reduce(worker, layer, weights):
                if not packed_gradients:
                    return worker.finish_layer.remote(layer)
                # Paired: values from weights.size on are biases (real - imaginary).
                return worker.finish_layer_packed.remote(layer, *((weights.size,) if paired else ()))
            # Workers without batches have no native accumulator; the rest reduce concurrently.
            # Every layer is queued up front, so the GPUs reduce the next layer while this
            # thread decodes the previous one.
            layer_refs = [[reduce(worker, layer, weights) for worker in workers[:len(records)]]
                          for layer, weights in enumerate(model.weights)]
            for layer, weights in enumerate(model.weights):
                totals = None
                for ref in layer_refs[layer]:
                    packed = deserialize_ciphertext_vector_bytes(ray.get(ref))
                    totals = packed if totals is None else [cc.EvalAdd(a, b) for a, b in zip(totals, packed)]
                if packed_gradients:
                    count = weights.size + len(model.biases[layer])
                    with profiler.step("nn_packed_decode", layer=layer, block=pack_block or 1,
                                       ciphertexts=len(totals), paired=paired):
                        flat = model.decode_packed(totals, count, pack_block or 1, weights.size,
                                                   paired=paired)
                    decoded.append((flat[:weights.size], flat[weights.size:]))
                else:
                    decoded.append((
                        np.array([model.trusted_reset.decrypt_scalar(value, 1)
                                  for value in totals[:weights.size]]),
                        np.array([model.trusted_reset.decrypt_scalar(value, 1)
                                  for value in totals[weights.size:]])))
            if polynomial:
                factor = 2.0 / y.size
                decoded = [(weight * factor, bias * factor) for weight, bias in decoded]
            if gradient_callback is not None:
                gradient_callback(decoded)
            model.finish_step(decoded, original, optimizer, cfg.nn_learning_rate)
            if polynomial:
                loss_sum = 0.0
                for worker in workers[:min(len(workers), len(records))]:
                    payload = ray.get(worker.finish_loss.remote())
                    value = deserialize_ciphertext_vector_bytes([payload])[0]
                    # polynomial_batch scales the loss by 1/len(y) to keep it inside the decrypt headroom.
                    loss_sum += model.trusted_reset.decrypt_scalar(value, 1) * len(y)
            losses.append(loss_sum / loss_denominator(model.spec.loss, len(y), y.shape[1]))
            profiler.add("nn_epoch", time.perf_counter() - epoch_start, epoch=epoch + 1)
            print(f"[server] NN epoch {epoch + 1}: loss={losses[-1]:.8f}, seconds={time.perf_counter() - epoch_start:.3f}", flush=True)
            if epoch_callback is not None and epoch_callback(model, epoch + 1, losses[-1]):
                break
        return losses
    finally:
        if trusted is not None:
            trusted.close()
        for worker in workers:
            profiler.extend(ray.get(worker.profile.remote()))
        for worker, window in persistent_windows.values():
            ray.get(worker.release_resident_window.remote(window))
        if not cfg.nn_persistent_session:
            for worker in workers:
                ray.kill(worker)


def run_distributed_neural_network(model, X, y, cfg, batch_size, progress):
    """Synchronous data-parallel NN epochs over untrusted Ray actors."""
    if model.spec.polynomial_mode and not (
            cfg.worker_backend == 'fideslib' and cfg.nn_resident
            and cfg.nn_dataset_residency != 'streaming'):
        raise ValueError('Distributed polynomial NN requires resident fideslib windows')
    if (getattr(cfg, "nn_resident", True)
            and getattr(cfg, "nn_dataset_residency", "windowed") != "streaming"
            and getattr(cfg, "worker_backend", "openfhe") == "fideslib"):
        return _run_resident_neural_network(model, X, y, cfg, batch_size, progress)
    X = model._check_X(X)
    y = model._check_targets(X, y)
    if not len(X) or not 0 < batch_size <= model.slots or cfg.num_workers < 1:
        raise ValueError("training requires samples, workers, and a batch size within the slot count")
    optimizer = make_nn_optimizer(cfg, model)
    fs = get_fs()
    cc = model.worker.cc
    profiler = getattr(model, "profiler", None) or PipelineProfiler(cfg.profile_enabled)
    model.profiler = profiler
    # Workers load only public material. The secret key stays in model.trusted_reset.
    serialize_public_bundle(cc, type("Keys", (), {
        "publicKey": model.trusted_reset.public_key,
        "secretKey": model.trusted_reset.secret_key})(), fs, cfg)
    if not ray.is_initialized():
        address = os.getenv("RAY_ADDRESS")
        ray.init(address=address or None, ignore_reinit_error=True,
                 runtime_env={"env_vars": {name: os.environ[name] for name in (
                     "FHE_STORAGE_BACKEND", "FHE_DATA_DIR", "TMPDIR", "PYTHONUNBUFFERED"
                 ) if name in os.environ}},
                 **({} if address else {"resources": {"fhe_worker": cfg.num_workers}}))
    workers = [_nn_actor(cfg).remote(index, cfg)
               for index in range(cfg.num_workers)]
    records = []
    for key, start, stop in encrypt_nn_inputs(model, X, y, cfg, fs, profiler, progress, batch_size):
        records.append({"input": key, "targets": y[start:stop], "samples": stop - start})

    losses = []
    wave_size = len(workers)
    for epoch in range(cfg.nn_epochs):
        original = model.begin_step(optimizer)
        delta_keys, loss_sum = [], 0.0
        epoch_label = f"{epoch + 1}/{cfg.nn_epochs}"
        derivatives, current = {}, [record["input"] for record in records]
        for layer_index, layer in enumerate(model.spec.layers):
            print(f"[server] NN epoch {epoch_label}: forward layer "
                  f"{layer_index + 1}/{len(model.spec.layers)} on {len(records)} batches")
            output_keys = [f"{cfg.run_id}/nn/e{epoch}/b{batch}/z{layer_index}.zip"
                           for batch in range(len(records))]
            next_keys = []
            for start in range(0, len(records), wave_size):
                batch_range = range(start, min(start + wave_size, len(records)))
                ray.get([workers[batch % len(workers)].affine.remote(
                    current[batch], output_keys[batch], model.weights[layer_index].shape[0],
                    model.weights[layer_index], model.biases[layer_index]) for batch in batch_range])
                for batch in batch_range:
                    record = records[batch]
                    z = load_ciphertext_vector(fs, cfg.bucket, output_keys[batch], layer.units)
                    delete_file(fs, cfg.bucket, output_keys[batch])
                    if layer_index == len(model.weights) - 1:
                        values = np.column_stack([model.trusted_reset._decrypt(ct, record["samples"]) for ct in z])
                        batch_loss, output_delta = loss_terms(model.spec.loss, values, record["targets"], len(y))
                        loss_sum += batch_loss
                        key = f"{cfg.run_id}/nn/e{epoch}/b{batch}/delta{layer_index}.zip"
                        serialize_ciphertext_vector(fs, [model.trusted_reset.encrypt_vector(
                            output_delta[:, unit]) for unit in range(layer.units)], cfg.bucket, key)
                        delta_keys.append(key)
                        continue
                    activated, derivative = model.trusted_reset.activate(z, layer.activation, record["samples"])
                    key = f"{cfg.run_id}/nn/e{epoch}/b{batch}/h{layer_index}.zip"
                    serialize_ciphertext_vector(fs, activated, cfg.bucket, key)
                    next_keys.append(key)
                    derivatives[batch, layer_index] = derivative
                interval = max(1, math.ceil(len(records) / 10))
                if batch_range.stop == len(records) or batch_range.stop % interval < wave_size:
                    print(f"[server] NN epoch {epoch_label}: layer {layer_index + 1} "
                          f"trusted processing batch {batch_range.stop}/{len(records)}")
            current = next_keys
        losses.append(loss_sum / loss_denominator(model.spec.loss, len(y), y.shape[1]))
        print(f"[server] NN epoch {epoch_label}: loss={losses[-1]:.8f}; backward pass starting")
        gradients = [None] * len(model.weights)
        for layer_index in range(len(model.weights) - 1, -1, -1):
            input_keys = [record["input"] if layer_index == 0 else
                          f"{cfg.run_id}/nn/e{epoch}/b{batch}/h{layer_index-1}.zip"
                          for batch, record in enumerate(records)]
            grad_keys = [f"{cfg.run_id}/nn/e{epoch}/b{batch}/g{layer_index}.zip" for batch in range(len(records))]
            previous_keys = ([f"{cfg.run_id}/nn/e{epoch}/b{batch}/p{layer_index-1}.zip"
                              for batch in range(len(records))] if layer_index else [None] * len(records))
            print(f"[server] NN epoch {epoch_label}: backward layer "
                  f"{layer_index + 1}/{len(model.weights)} on {len(records)} batches")
            grad_w = np.zeros_like(model.weights[layer_index]); grad_b = np.zeros_like(model.biases[layer_index])
            encrypted_sum = None
            for start in range(0, len(records), wave_size):
                batch_range = range(start, min(start + wave_size, len(records)))
                ray.get([workers[batch % len(workers)].backward.remote(
                    input_keys[batch], delta_keys[batch], grad_keys[batch], previous_keys[batch],
                    model.weights[layer_index].shape[0], model.weights[layer_index].shape[1],
                    model.weights[layer_index], model.slots) for batch in batch_range])
                for batch in batch_range:
                    record = records[batch]
                    packed = load_ciphertext_vector(fs, cfg.bucket, grad_keys[batch], grad_w.size + grad_b.size)
                    delete_file(fs, cfg.bucket, grad_keys[batch])
                    encrypted_sum = packed if encrypted_sum is None else [
                        cc.EvalAdd(a, b) for a, b in zip(encrypted_sum, packed)]
                    delete_file(fs, cfg.bucket, delta_keys[batch])
                    if layer_index:
                        delete_file(fs, cfg.bucket, input_keys[batch])
                        previous = load_ciphertext_vector(fs, cfg.bucket, previous_keys[batch], len(derivatives[batch, layer_index-1]))
                        delete_file(fs, cfg.bucket, previous_keys[batch])
                        reset = model.trusted_reset.reset_delta(previous, derivatives[batch, layer_index-1], record["samples"])
                        del derivatives[batch, layer_index-1]
                        key = f"{cfg.run_id}/nn/e{epoch}/b{batch}/delta{layer_index-1}.zip"
                        serialize_ciphertext_vector(fs, reset, cfg.bucket, key)
                        delta_keys[batch] = key
                interval = max(1, math.ceil(len(records) / 10))
                if batch_range.stop == len(records) or batch_range.stop % interval < wave_size:
                    print(f"[server] NN epoch {epoch_label}: layer {layer_index + 1} "
                          f"gradient aggregation batch {batch_range.stop}/{len(records)}")
            decoded = np.array([model.trusted_reset.decrypt_scalar(value, 1) for value in encrypted_sum])
            gradients[layer_index] = (decoded[:grad_w.size].reshape(grad_w.shape), decoded[grad_w.size:])
            if layer_index:
                delta_keys = list(delta_keys)
        model.finish_step(gradients, original, optimizer, cfg.nn_learning_rate)
        print(f"[server] NN epoch {epoch_label}: model update complete")
        progress("train", len(records), len(records), epoch + 1, cfg.nn_epochs)
    return losses


def run_neural_network_pipeline(cfg):
    profiler = PipelineProfiler(cfg.profile_enabled)
    try:
        with profiler.step("nn_pipeline"):
            return _run_neural_network_pipeline(cfg, profiler)
    finally:
        path = cfg.nn_model_path + ".profile.json"
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path + ".tmp", "w", encoding="utf-8") as handle:
            json.dump({"run_id": cfg.run_id, "residency": cfg.nn_dataset_residency,
                       "trusted_backend": ('epoch_end_only' if getattr(profiler, 'polynomial_mode', False)
                           else 'native' if os.getenv('FHE_NN_TRUSTED_EXECUTABLE') else 'python'),
                       "trusted_processes": (0 if getattr(profiler, 'polynomial_mode', False)
                           else int(os.getenv('FHE_NN_TRUSTED_PROCESSES', '1'))),
                       "trusted_threads_per_process": getattr(profiler, 'trusted_threads', None),
                       "gpu_contexts": getattr(cfg, "nn_gpu_contexts", 1),
                       "export_limbs": getattr(cfg, "nn_export_limbs", 0),
                       "window_batches": cfg.nn_window_batches,
                       "compute_depth": cfg.compute_depth_per_round + cfg.depth_buffer,
                       "ring_dim": cfg.ring_dim,
                       "worker_backend": cfg.worker_backend, "epochs": cfg.nn_epochs,
                       "batch_size": cfg.nn_batch_size or cfg.chunk_size,
                       "events": profiler.events}, handle, indent=2)
        os.replace(path + ".tmp", path)


def _run_neural_network_pipeline(cfg, profiler):
    """NN mode of the existing server pipeline.

    It intentionally shares H8 preprocessing, normalization, and CKKS setup
    with linear mode. The different portion is the layerwise encrypted
    execution implemented by ``FHENeuralNetwork``.
    """
    with open(cfg.nn_config, encoding="utf-8") as handle:
        spec = NetworkSpec.from_dict(json.load(handle))
    profiler.polynomial_mode = spec.polynomial_mode
    if spec.layers[-1].units != 1:
        raise ValueError("H8 server mode requires one output unit; use the Python API for multi-output data")

    with profiler.step("nn_preprocess"):
        X, y, stats, X_test_poly, y_test = load_data(cfg)
    if spec.input_dim != X.shape[1]:
        raise ValueError(
            f"NN config input_dim={spec.input_dim} does not match H8 "
            f"preprocessed feature count={X.shape[1]}")

    print(f"[server] NN mode: {len(X)} rows, {X.shape[1]} inputs, "
          f"layers={[layer.units for layer in spec.layers]}")
    with profiler.step("nn_crypto_setup"):
        model = FHENeuralNetwork.create(spec, cfg, seed=cfg.nn_seed)
    model.profiler = profiler
    batch_size = cfg.nn_batch_size or cfg.sample_capacity
    batches = math.ceil(len(X) / batch_size)
    print(f"[server] NN encrypting {batches} input batches once "
          f"({batches * X.shape[1]} feature ciphertexts"
          f"{f', {batches * spec.layers[-1].units} target ciphertexts' if spec.polynomial_mode else ''})")

    def report_nn_progress(phase, current, total, epoch=None, epochs=None):
        # Ten reports per phase gives feedback without making encrypted work
        # noticeably noisier or slower.
        interval = max(1, math.ceil(total / 10))
        if current == 1 or current == total or current % interval == 0:
            if phase == "encrypt":
                print(f"[server] NN encryption batch {current}/{total}", flush=True)
            else:
                print(f"[server] NN epoch {epoch}/{epochs}, batch {current}/{total}", flush=True)

    if cfg.nn_distributed:
        losses = run_distributed_neural_network(model, X, y, cfg, batch_size, report_nn_progress)
    else:
        losses = model.train(X, y, epochs=cfg.nn_epochs,
                             learning_rate=cfg.nn_learning_rate,
                             batch_size=batch_size, progress=report_nn_progress,
                             optimizer=make_nn_optimizer(cfg, model))

    # load_data returns the held-out polynomial features in original feature
    # scale. Bring them into the same normalized coordinates as training.
    X_test = (np.asarray(X_test_poly, dtype=float) - stats["X_means"]) / stats["X_stds"]
    with profiler.step("nn_evaluate"):
        prediction_normalized = model.predict(X_test).reshape(-1)
    prediction = prediction_normalized * stats["y_std"] + stats["y_mean"]
    target = np.asarray(y_test, dtype=float).reshape(-1)
    rmse = float(np.sqrt(np.mean((prediction - target) ** 2)))
    ss_tot = np.sum((target - target.mean()) ** 2)
    r2 = float(1 - np.sum((prediction - target) ** 2) / ss_tot) if ss_tot else float("nan")
    result = {
        "mode": "nn",
        "epochs": cfg.nn_epochs,
        "optimizer": cfg.optimizer,
        "learning_rate": cfg.optimizer_lr if cfg.optimizer_lr is not None else cfg.nn_learning_rate,
        "final_loss": losses[-1],
        "losses": losses,
        "trusted_resets": model.trusted_reset.reset_count,
        "activation_mode": 'polynomial' if spec.polynomial_mode else 'exact',
        "test_rmse": rmse,
        "test_r2": r2,
    }
    model_artifact = {
        "version": 1,
        "kind": "heferl-dense-regression",
        "network": {
            "input_dim": spec.input_dim,
            "initialization_scale": spec.initialization_scale,
            "layers": [{"units": layer.units, "activation": layer.activation}
                       for layer in spec.layers],
        },
        # Parameters operate in the normalized feature/target coordinate
        # system used by the FHE training pass.  Keep stats beside them so a
        # trusted consumer can reproduce input/output transformations.
        "weights": [weight.tolist() for weight in model.weights],
        "biases": [bias.tolist() for bias in model.biases],
        "normalization": {
            "x_mean": stats["X_means"].tolist(),
            "x_std": stats["X_stds"].tolist(),
            "y_mean": float(stats["y_mean"]),
            "y_std": float(stats["y_std"]),
        },
        "metrics": result,
    }
    model_dir = os.path.dirname(cfg.nn_model_path)
    if model_dir:
        os.makedirs(model_dir, exist_ok=True)
    temporary_path = f"{cfg.nn_model_path}.tmp"
    with open(temporary_path, "w", encoding="utf-8") as handle:
        json.dump(model_artifact, handle, indent=2)
        handle.write("\n")
    os.replace(temporary_path, cfg.nn_model_path)
    result["model_path"] = cfg.nn_model_path
    model_artifact["metrics"] = result
    # Write the result's artifact path too; the first atomic write above keeps
    # partial models from being observed if a run is interrupted.
    with open(temporary_path, "w", encoding="utf-8") as handle:
        json.dump(model_artifact, handle, indent=2)
        handle.write("\n")
    os.replace(temporary_path, cfg.nn_model_path)
    print(f"[server] NN plaintext model saved to {cfg.nn_model_path}")
    print("[server] NN FINAL RESULTS " + json.dumps(result, sort_keys=True))
    return result


def main(cfg=CFG):
    if cfg.training_mode == "nn":
        return run_neural_network_pipeline(cfg)

    profiler = PipelineProfiler(cfg.profile_enabled)
    with profiler.step("create_storage_client"):
        fs = get_fs()

    print(f"[server] model weights and bias: {'encrypted' if cfg.encrypt_weights else 'plaintext'}")
    print(f"[server] bucket='{cfg.bucket}', run_id='{cfg.run_id}'")
    if cfg.prune_enabled:
        print(f"[server] pruning ON: every {cfg.prune_interval} round(s) "
              f"after warmup {cfg.prune_warmup_rounds}, "
              f"drop {cfg.prune_fraction:.0%} of rows, "
              f"floor {cfg.prune_min_rows} rows, "
              f"repack-only-on-chunk-reduction="
              f"{cfg.prune_only_on_chunk_reduction}")
    else:
        print("[server] pruning OFF")

    with profiler.step("load_and_preprocess_data"):
        X, y, stats, X_test_poly, y_test = load_data(cfg)
    with profiler.step("setup_crypto_context"):
        cc, keys = setup_crypto_context(cfg)
    with profiler.step("publish_public_bundle"):
        serialize_public_bundle(cc, keys, fs, cfg)

    n_features = X.shape[1]
    w_list, b = init_model(cc, keys, cfg, n_features)

    ray_address = os.getenv("RAY_ADDRESS")
    if ray_address:
        ray.init(address=ray_address, ignore_reinit_error=True)
        print(f"[server] connected to Ray cluster at {ray_address}")
    else:
        ray.init(ignore_reinit_error=True, resources={"fhe_worker": cfg.num_workers})
        print("[server] started local Ray runtime")

    with profiler.step("start_workers"):
        workers = [FHEWorker.remote(i, cfg) for i in range(cfg.num_workers)]
        worker_ready = ray.get([w.ready.remote() for w in workers])
    if cfg.verbose:
        print(
            f"[server] {len(worker_ready)} workers ready; "
            "starting round-robin encryption and CKKS dispatch",
            flush=True,
        )
    for result in worker_ready:
        profiler.extend(result.get("profile", []))

    # Publish the initial model before streaming data to workers.
    write_model(w_list, b, fs, cfg, 0)
    ray.get([
        w.begin_stream_round.remote(0, 1, n_features)
        for w in workers
    ])

    # Pruner owns data packing + distribution. The first data version is
    # streamed chunk-by-chunk while the workers process it.
    pruner = RepackPruner(cfg, fs, cc, keys.publicKey, X, y)
    with profiler.step("initial_encrypt_and_distribute_data"):
        pruner.distribute(stream_workers=workers)
    initial_worker_results = ray.get([
        w.finish_stream_round.remote() for w in workers
    ])

    optimizer = make_optimizer(cfg, n_features)
    print(f"[server] optimizer={cfg.optimizer}, lr={optimizer.lr}")
    r2_monitor = R2Monitor(cfg, stats["X_validation"], stats["y_validation"], stats)
    if r2_monitor.enabled:
        print(f"[server] held-out R² checks: interval={cfg.r2_interval}, "
              f"target={cfg.r2_target}, patience={cfg.r2_patience}, "
              f"stop_criterion={cfg.stop_criterion}")

    stable_rounds = 0
    stop_reason = None
    round_times = []

    for round_idx in range(cfg.max_rounds):
        total_n = pruner.total_active_rows()

        print()
        print("=" * 60)
        print(f"[server] ROUND {round_idx + 1}/{cfg.max_rounds}  "
              f"(rows={total_n}, chunks={pruner.num_chunks()}, "
              f"data_v{pruner.data_version})")
        print("=" * 60)

        t0 = time.perf_counter()
        (w_list, b,
         w_vals, b_val,
         w_rels, b_rel) = run_round(
            cc, keys, fs, w_list, b, cfg, total_n, round_idx, workers, optimizer,
            profiler,
            initial_worker_results if round_idx == 0 else None,
        )
        round_times.append(time.perf_counter() - t0)

        # ====================================================
        # Convergence
        # ====================================================
        round_converged = (
            all(wr < cfg.convergence_tolerance for wr in w_rels)
            and b_rel < cfg.convergence_tolerance
        )
        stable_rounds = stable_rounds + 1 if round_converged else 0

        w_str = ", ".join([f"w_{j}={w_vals[j]:.8f}" for j in range(n_features)])
        print(f"[server] {w_str}, b={b_val:.8f}")

        w_rel_str = ", ".join([f"Δw_{j}={w_rels[j]:.3e}" for j in range(n_features)])
        print(f"[server] {w_rel_str}, Δb={b_rel:.3e}")
        print(f"[server] {'stable' if round_converged else 'not stable'} "
              f"({stable_rounds}/{cfg.convergence_patience})  "
              f"[{round_times[-1]:.1f}s]")

        score, r2_reached = r2_monitor.check(round_idx + 1, w_vals, b_val)
        if score is not None:
            print(f"[server] held-out R²={score:.6f} "
                  f"(target={cfg.r2_target}, hits={r2_monitor.hits}/{cfg.r2_patience})")
        stop_reason = stopping_reason(cfg, stable_rounds, r2_reached)
        if stop_reason:
            print(f"\n[server] Stopped after {round_idx + 1} rounds: {stop_reason}.")
            break

        # ====================================================
        # Pruning: plaintext scoring uses the just-decrypted model.
        # ====================================================
        if pruner.is_scoring_round(round_idx):
            with profiler.step("score_rows", round=round_idx):
                pruner.ingest_scores(w_vals, b_val, round_idx)
            with profiler.step("maybe_prune_and_redistribute", round=round_idx):
                pruned = pruner.maybe_prune(round_idx)
            if pruned:
                stable_rounds = 0  # loss surface changed — restart patience
                # Feature dimensions are unchanged: keep optimizer state.


    if stop_reason is None:
        print(f"\n[server] Reached max_rounds={cfg.max_rounds} without meeting the stop criterion.")

    # ========================================================
    # FINAL RESULTS
    # ========================================================

    w_vals_final, b_val_final = model_values(cc, keys, cfg, w_list, b)
    w_vals_final = np.asarray(w_vals_final)

    w_real, b_real = denormalize(w_vals_final, b_val_final, stats)

    print()
    print("=" * 60)
    print("[server] FINAL RESULTS")
    print("=" * 60)

    w_str_real = " + ".join([f"{w_real[j]:.4f}*x_{j}" for j in range(n_features)])
    print(f"[server] FHE federated ({pruner.total_active_rows()}/{stats['n']} "
          f"rows retained): y ≈ {w_str_real} + {b_real:.4f}")

    # Baseline 1: selected plaintext optimizer, full data (matches FHE optimizer)
    w_selected, b_selected = plaintext_optimizer(X, y, cfg, f"Plaintext {cfg.optimizer.upper()} (full)")
    w_selected_real, b_selected_real = denormalize(w_selected, b_selected, stats)
    w_str_selected = " + ".join([f"{w_selected_real[j]:.4f}*x_{j}" for j in range(n_features)])
    print(f"[server] Plaintext {cfg.optimizer.upper()} (full): y ≈ {w_str_selected} + {b_selected_real:.4f}")

    # Baseline 2: plaintext GD, full data (for reference)
    w_gd, b_gd = plaintext_gradient_descent(X, y, cfg, "Plaintext GD (full)")
    w_gd_real, b_gd_real = denormalize(w_gd, b_gd, stats)
    w_str_gd = " + ".join([f"{w_gd_real[j]:.4f}*x_{j}" for j in range(n_features)])
    print(f"[server] Plaintext GD (full): y ≈ {w_str_gd} + {b_gd_real:.4f}")

    # Baseline 3: selected plaintext optimizer on surviving rows (apples-to-apples)
    if pruner.total_active_rows() < stats["n"]:
        Xp, yp = pruner.surviving_arrays()
        w_p, b_p = plaintext_optimizer(
            Xp, yp, cfg, f"Plaintext {cfg.optimizer.upper()} (pruned)")
        w_p_real, b_p_real = denormalize(w_p, b_p, stats)
        w_str_p = " + ".join([f"{w_p_real[j]:.4f}*x_{j}" for j in range(n_features)])
        print(f"[server] Plaintext {cfg.optimizer.upper()} (pruned, {len(Xp)} rows): "
              f"y ≈ {w_str_p} + {b_p_real:.4f}")

    # Baseline 4: closed form.  Solve in normalized coordinates and then
    # denormalize, avoiding retention of an additional full raw training copy.
    if n_features == 1:
        # Univariate: use polyfit for single feature
        c = np.polyfit(X.ravel(), y, 1)
        w_c_real, b_c_real = denormalize(np.asarray([c[0]]), c[1], stats)
        print(f"[server] Closed-form (univariate): y ≈ {w_c_real[0]:.4f} * x + {b_c_real:.4f}")
    else:
        # Multivariate: use least squares
        A = np.column_stack([X, np.ones(len(X))])
        c, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
        w_c_real, b_c_real = denormalize(c[:-1], c[-1], stats)
        w_str_c = " + ".join([f"{w_c_real[j]:.4f}*x_{j}" for j in range(n_features)])
        print(f"[server] Closed-form (multivariate): y ≈ {w_str_c} + {b_c_real:.4f}")

        # ========================================================
    # TEST-SET EVALUATION
    # ========================================================

    print()
    print("=" * 60)
    print("[server] TEST-SET ACCURACY")
    print("=" * 60)

    X_test = np.asarray(X_test_poly, dtype=float)
    y_test_arr = np.asarray(y_test, dtype=float).reshape(-1)

    if X_test.ndim == 1:
        X_test = X_test.reshape(-1, 1)

    if X_test.shape[1] != n_features:
        raise ValueError(
            f"Test feature mismatch: model expects {n_features} features, "
            f"but X_test has {X_test.shape[1]}"
        )

    def evaluate_model(name, w, b):
        """Evaluate a denormalized linear model on the held-out test set."""
        w = np.asarray(w, dtype=float)

        y_pred = X_test @ w + float(b)
        residuals = y_test_arr - y_pred

        mae = np.mean(np.abs(residuals))
        mse = np.mean(residuals ** 2)
        rmse = np.sqrt(mse)

        ss_res = np.sum(residuals ** 2)
        ss_tot = np.sum((y_test_arr - np.mean(y_test_arr)) ** 2)
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

        # Avoid division by zero for MAPE
        nonzero = np.abs(y_test_arr) > 1e-12
        if np.any(nonzero):
            mape = np.mean(
                np.abs(
                    (y_test_arr[nonzero] - y_pred[nonzero])
                    / y_test_arr[nonzero]
                )
            ) * 100.0
        else:
            mape = float("nan")

        print(f"\n[server] {name}")
        print(f"         MAE  = {mae:.6f}")
        print(f"         RMSE = {rmse:.6f}")
        print(f"         R²   = {r2:.6f}")
        print(f"         MAPE = {mape:.3f}%")

        return {
            "name": name,
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "mape": mape,
        }

    test_results = []

    # 1. FHE federated model
    test_results.append(
        evaluate_model(
            "FHE Federated",
            w_real,
            b_real,
        )
    )

    # 2. Selected plaintext optimizer — full training data
    test_results.append(
        evaluate_model(
            f"Plaintext {cfg.optimizer.upper()} (full)",
            w_selected_real,
            b_selected_real,
        )
    )

    # 3. Plaintext gradient descent — full training data
    test_results.append(
        evaluate_model(
            "Plaintext GD (full)",
            w_gd_real,
            b_gd_real,
        )
    )

    # 4. Selected plaintext optimizer — pruned training data
    if pruner.total_active_rows() < stats["n"]:
        test_results.append(
            evaluate_model(
                f"Plaintext {cfg.optimizer.upper()} (pruned)",
                w_p_real,
                b_p_real,
            )
        )

    # 5. Closed-form least-squares model
    if n_features == 1:
        test_results.append(
            evaluate_model(
                "Closed-form",
                w_c_real,
                b_c_real,
            )
        )
    else:
        test_results.append(
            evaluate_model(
                "Closed-form",
                w_c_real,
                b_c_real,
            )
        )

    # ========================================================
    # COMPACT COMPARISON TABLE
    # ========================================================

    print()
    print("-" * 86)
    print(
        f"{'Model':<30}"
        f"{'MAE':>13}"
        f"{'RMSE':>13}"
        f"{'R²':>13}"
        f"{'MAPE':>13}"
    )
    print("-" * 86)

    for result in test_results:
        print(
            f"{result['name']:<30}"
            f"{result['mae']:>13.6f}"
            f"{result['rmse']:>13.6f}"
            f"{result['r2']:>13.6f}"
            f"{result['mape']:>12.3f}%"
        )

    print("-" * 86)
    print(f"[server] Test samples: {len(y_test_arr)}")

    if len(round_times) > 1:
        print(f"\n[server] round time: first={round_times[0]:.1f}s, "
              f"last={round_times[-1]:.1f}s")



    

    print("\n[server] Training complete.")
    if cfg.profile_enabled:
        profile_key = cfg.profile_key or f"{cfg.run_id}/profile.json"
        # Keep this as the final event so the artifact includes the entire run.
        profiler.add("pipeline_total", sum(round_times), rounds=len(round_times))
        put_json(fs, cfg.bucket, profile_key, {"version": 1, "events": profiler.events})
        print(f"[server] profile written to {cfg.bucket}/{profile_key} "
              f"({len(profiler.events)} timing events)")


if __name__ == "__main__":
    start_time = time.perf_counter()
    main()
    elapsed_time = time.perf_counter() - start_time
    print(f"Execution time: {elapsed_time:.4f} seconds")
