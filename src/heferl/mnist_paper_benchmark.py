"""Reproduce the E2DM paper's packed MNIST CNN benchmark with OpenFHE.

The paper evaluates 64 MNIST images at once with a 7x7/stride-3 convolution,
four channels, square activations, and 256->64->10 fully connected layers.

Examples:
    python -m heferl.mnist_paper_benchmark download --data-dir data/mnist
    python -m heferl.mnist_paper_benchmark plaintext --data-dir data/mnist
    python -m heferl.mnist_paper_benchmark fhe --data-dir data/mnist
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import struct
import time
import urllib.request

import numpy as np

from .fhe_common import Config
from .fhe_server import setup_crypto_context


MNIST_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}
PAPER_BATCH = 64
IMAGE_SIZE = 28
KERNEL_SIZE = 7
STRIDE = 3
CHANNELS = 4
CONV_SIDE = (IMAGE_SIZE - KERNEL_SIZE) // STRIDE + 1
CONV_FEATURES = CONV_SIDE * CONV_SIDE * CHANNELS


def _download(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in FILES.values():
        target = data_dir / name
        if target.exists():
            continue
        url = MNIST_URL + name
        temporary = target.with_suffix(target.suffix + ".tmp")
        request = urllib.request.Request(url, headers={"User-Agent": "HEFERL-MNIST-benchmark/1"})
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as output:
            output.write(response.read())
        temporary.replace(target)
        print(f"Downloaded {target}", flush=True)


def _read_idx(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as source:
        magic, count = struct.unpack(">II", source.read(8))
        if magic != 2051:
            raise ValueError(f"{path} is not an IDX image file")
        rows, columns = struct.unpack(">II", source.read(8))
        values = np.frombuffer(source.read(), dtype=np.uint8)
    expected = count * rows * columns
    if values.size != expected:
        raise ValueError(f"{path} contains {values.size} bytes; expected {expected}")
    return values.reshape(count, rows, columns)


def _read_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as source:
        magic, count = struct.unpack(">II", source.read(8))
        if magic != 2049:
            raise ValueError(f"{path} is not an IDX label file")
        values = np.frombuffer(source.read(), dtype=np.uint8)
    if values.size != count:
        raise ValueError(f"{path} contains {values.size} labels; expected {count}")
    return values


def load_mnist(data_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    _download(data_dir)
    return (
        _read_idx(data_dir / FILES["train_images"]),
        _read_labels(data_dir / FILES["train_labels"]),
        _read_idx(data_dir / FILES["test_images"]),
        _read_labels(data_dir / FILES["test_labels"]),
    )


def _weights(seed: int = 2018) -> dict[str, np.ndarray]:
    """Create a deterministic model when the paper's private Keras weights are unavailable."""
    rng = np.random.default_rng(seed)
    return {
        "kernel": rng.normal(0, 0.05, (CHANNELS, KERNEL_SIZE, KERNEL_SIZE)),
        "conv_bias": np.zeros(CHANNELS),
        "fc1": rng.normal(0, 0.05, (CONV_FEATURES, 64)),
        "fc1_bias": np.zeros(64),
        "fc2": rng.normal(0, 0.05, (64, 10)),
        "fc2_bias": np.zeros(10),
    }


def _features(images: np.ndarray) -> np.ndarray:
    images = np.asarray(images, dtype=np.float64) / 255.0
    if images.ndim != 3 or images.shape[1:] != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError("images must have shape (n, 28, 28)")
    return np.stack([
        images[:, STRIDE * row:STRIDE * row + KERNEL_SIZE,
               STRIDE * col:STRIDE * col + KERNEL_SIZE]
        for row in range(CONV_SIDE) for col in range(CONV_SIDE)
    ], axis=1)


def _plaintext(images: np.ndarray, weights: dict[str, np.ndarray]) -> np.ndarray:
    patches = _features(images)
    convolution = np.einsum("npij,kij->npk", patches, weights["kernel"]) + weights["conv_bias"]
    convolution = convolution.reshape(len(images), CONV_FEATURES)
    squared = convolution * convolution
    hidden = squared @ weights["fc1"] + weights["fc1_bias"]
    squared_hidden = hidden * hidden
    return squared_hidden @ weights["fc2"] + weights["fc2_bias"]


def _encrypt(cc, public_key, values: np.ndarray):
    return cc.Encrypt(public_key, cc.MakeCKKSPackedPlaintext(values.tolist()))


def _sum_scaled(cc, values, coefficients):
    result = None
    for value, coefficient in zip(values, coefficients):
        term = cc.EvalMult(value, float(coefficient))
        result = term if result is None else cc.EvalAdd(result, term)
    return result


def _fhe_inference(images: np.ndarray, weights: dict[str, np.ndarray], cc, keys):
    patches = _features(images)
    encrypted_patches = [
        _encrypt(cc, keys.publicKey, patches[:, patch, row, col])
        for patch in range(CONV_SIDE * CONV_SIDE)
        for row in range(KERNEL_SIZE)
        for col in range(KERNEL_SIZE)
    ]
    convolution = []
    cursor = 0
    for patch in range(CONV_SIDE * CONV_SIDE):
        patch_values = encrypted_patches[cursor:cursor + KERNEL_SIZE * KERNEL_SIZE]
        cursor += KERNEL_SIZE * KERNEL_SIZE
        for channel in range(CHANNELS):
            convolution.append(_sum_scaled(
                cc, patch_values, weights["kernel"][channel].reshape(-1)
            ))
    squared = [cc.EvalMult(value, value) for value in convolution]
    hidden = [
        _sum_scaled(cc, squared, weights["fc1"][:, unit]) for unit in range(64)
    ]
    squared_hidden = [cc.EvalMult(value, value) for value in hidden]
    return [_sum_scaled(cc, squared_hidden, weights["fc2"][:, unit])
            for unit in range(10)]


def _decode(cc, keys, ciphertexts, samples: int) -> np.ndarray:
    decoded = []
    for ciphertext in ciphertexts:
        plaintext = cc.Decrypt(keys.secretKey, ciphertext)
        decoded.append(plaintext.GetRealPackedValue()[:samples])
    return np.asarray(decoded).T


def run(data_dir: Path, mode: str, output: Path, seed: int = 2018) -> dict:
    _, _, test_images, test_labels = load_mnist(data_dir)
    images = test_images[:PAPER_BATCH]
    labels = test_labels[:PAPER_BATCH]
    weights = _weights(seed)
    plaintext_start = time.perf_counter()
    expected = _plaintext(images, weights)
    plaintext_seconds = time.perf_counter() - plaintext_start
    result = {
        "paper": "Secure Outsourced Matrix Computation and Application to Neural Networks",
        "dataset": "MNIST",
        "dataset_batch": PAPER_BATCH,
        "architecture": {
            "input": "28x28", "kernel": "7x7", "stride": STRIDE,
            "channels": CHANNELS, "conv_side": CONV_SIDE,
            "layers": ["square", "256->64", "square", "64->10"],
        },
        "model": {"seed": seed, "weights_source": "deterministic benchmark weights"},
        "plaintext_seconds": plaintext_seconds,
        "plaintext_accuracy": float(np.mean(np.argmax(expected, axis=1) == labels)),
    }
    if mode == "fhe":
        cfg = Config(worker_backend="openfhe", training_mode="nn", chunk_size=PAPER_BATCH,
                     ring_dim=16384, compute_depth_per_round=5, depth_buffer=0,
                     scaling_mod_size=30, first_mod_size=40)
        setup_start = time.perf_counter()
        cc, keys = setup_crypto_context(cfg)
        setup_seconds = time.perf_counter() - setup_start
        started = time.perf_counter()
        ciphertexts = _fhe_inference(images, weights, cc, keys)
        evaluation_seconds = time.perf_counter() - started
        decrypt_start = time.perf_counter()
        actual = _decode(cc, keys, ciphertexts, PAPER_BATCH)
        decrypt_seconds = time.perf_counter() - decrypt_start
        result.update({
            "crypto": {"ring_dim": 16384, "slots": PAPER_BATCH, "depth": 5,
                       "scaling_mod_size": 30, "first_mod_size": 40},
            "keygen_seconds": setup_seconds,
            "evaluation_seconds": evaluation_seconds,
            "decryption_seconds": decrypt_seconds,
            "max_abs_error": float(np.max(np.abs(actual - expected))),
            "fhe_accuracy": float(np.mean(np.argmax(actual, axis=1) == labels)),
            "amortized_evaluation_seconds": evaluation_seconds / PAPER_BATCH,
        })
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("download", "plaintext", "fhe"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/mnist-paper.json"))
    parser.add_argument("--seed", type=int, default=2018)
    args = parser.parse_args()
    if args.command == "download":
        _download(args.data_dir)
    else:
        run(args.data_dir, args.command, args.output, args.seed)


if __name__ == "__main__":
    main()
