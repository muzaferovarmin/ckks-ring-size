"""
GCS or local filesystem helpers. Multi-feature chunk layout aware.
"""

import math
import hashlib
import json
import os
import tempfile
import uuid
import shutil
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from functools import lru_cache
from pathlib import Path

import gcsfs

from openfhe import (
    BINARY,
    DeserializeCryptoContext,
    DeserializePublicKey,
    DeserializeCiphertext,
)

from .fides_backend import serialize_to_file as SerializeToFile


from .fides_backend import serialize_to_file as SerializeToFile


class LocalFilesystem:
    """The small filesystem interface used by the shared FHE serializers."""

    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def put(self, source, key):
        target = self.root / key
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)

    def get(self, key, target):
        shutil.copyfile(self.root / key, target)

    def open(self, key, mode="r"):
        target = self.root / key
        if any(flag in mode for flag in "wax+"):
            target.parent.mkdir(parents=True, exist_ok=True)
        return target.open(mode)


def get_fs():
    backend = os.getenv("FHE_STORAGE_BACKEND", "gcs")
    if backend == "local":
        fs = LocalFilesystem(os.getenv("FHE_DATA_DIR", "/tmp/fhe-data"))
    elif backend == "gcs":
        fs = _gcs_fs()
    else:
        raise ValueError(f"Unknown FHE_STORAGE_BACKEND: {backend!r}")
    if os.getenv("FHE_MEASURE_TRANSFERS") == "1":
        from .experiment_metrics import MeasuredFilesystem
        fs = MeasuredFilesystem(fs)
    return fs


@lru_cache(maxsize=1)
def _gcs_fs():
    """Reuse the GCS client and its connections within this process."""
    token = os.getenv("FHE_GCS_TOKEN")
    return gcsfs.GCSFileSystem(token=token) if token else gcsfs.GCSFileSystem()


def serialize_ciphertext_batch(fs, weights, bias, bucket, key):
    """Upload one archive of native OpenFHE binary ciphertexts.

    Store entries without compression to avoid compression CPU overhead.
    Serialize one ciphertext at a time to bound extra memory usage.
    """
    with tempfile.TemporaryDirectory(prefix="fhe-batch-") as root:
        archive_path = os.path.join(root, "batch.zip")
        ciphertext_path = os.path.join(root, "ciphertext.bin")
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_STORED) as archive:
            archive.writestr("meta.json", json.dumps({"version": 1, "count": len(weights)}))
            for index in range(len(weights) + 1):
                obj = weights[index] if index < len(weights) else bias
                name = f"w_{index}.bin" if index < len(weights) else "b.bin"
                if not SerializeToFile(ciphertext_path, obj, BINARY):
                    raise RuntimeError(f"serialization failed for {key}/{name}")
                archive.write(ciphertext_path, name)
        upload_file(fs, archive_path, bucket, key)


def deserialize_ciphertext_batch(archive_path, expected_count):
    """Read a downloaded batch; call on the thread owning the FHE context."""
    with zipfile.ZipFile(archive_path) as archive, tempfile.TemporaryDirectory(
        prefix="fhe-ciphertext-"
    ) as root:
        metadata = json.loads(archive.read("meta.json"))
        if metadata != {"version": 1, "count": expected_count}:
            raise ValueError(f"Unexpected ciphertext batch metadata: {metadata}")
        names = [f"w_{j}.bin" for j in range(expected_count)] + ["b.bin"]
        if sorted(archive.namelist()) != sorted(["meta.json", *names]):
            raise ValueError("Unexpected ciphertext batch entries")
        objects = []
        path = os.path.join(root, "ciphertext.bin")
        for name in names:
            with archive.open(name) as source, open(path, "wb") as target:
                shutil.copyfileobj(source, target)
            obj, ok = DeserializeCiphertext(path, BINARY)
            if not ok:
                raise RuntimeError(f"deserialization failed for {name}")
            objects.append(obj)
    return objects[:-1], objects[-1]


def serialize_ciphertext_vector(fs, ciphertexts, bucket, key, profiler=None, batch_index=None):
    """Store an ordered ciphertext tensor (one archive, no bias sentinel)."""
    with tempfile.TemporaryDirectory(prefix="fhe-vector-") as root:
        archive_path = os.path.join(root, "vector.zip")
        ciphertext_path = os.path.join(root, "ciphertext.bin")
        meta = {"ciphertexts": len(ciphertexts)}
        if batch_index is not None:
            meta["batch"] = batch_index
        step_ser = profiler.step("nn_encrypt_serialize", **meta) if profiler else nullcontext()
        with step_ser:
            with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_STORED) as archive:
                archive.writestr("meta.json", json.dumps({"version": 1, "count": len(ciphertexts)}))
                for index, ciphertext in enumerate(ciphertexts):
                    if not SerializeToFile(ciphertext_path, ciphertext, BINARY):
                        raise RuntimeError(f"serialization failed for {key}/v_{index}")
                    archive.write(ciphertext_path, f"v_{index}.bin")
        size_bytes = os.path.getsize(archive_path) if os.path.exists(archive_path) else 0
        io_meta = {"bytes": size_bytes}
        if batch_index is not None:
            io_meta["batch"] = batch_index
        step_io = profiler.step("nn_encrypt_io", **io_meta) if profiler else nullcontext()
        with step_io:
            upload_file(fs, archive_path, bucket, key)


@contextmanager
def ciphertext_vector_files(fs, bucket, key, expected_count):
    """Validate and stage a vector for native loading; keep files alive until joined."""
    with tempfile.TemporaryDirectory(prefix="fhe-native-vector-") as root:
        archive_path = os.path.join(root, "vector.zip")
        download_file(fs, bucket, key, archive_path)
        with zipfile.ZipFile(archive_path) as archive:
            names = [f"v_{i}.bin" for i in range(expected_count)]
            if (json.loads(archive.read("meta.json")) != {"version": 1, "count": expected_count}
                    or sorted(archive.namelist()) != sorted(["meta.json", *names])):
                raise ValueError("Unexpected ciphertext vector metadata or entries")
            paths = []
            for name in names:
                path = os.path.join(root, name)
                with archive.open(name) as source, open(path, "wb") as target:
                    shutil.copyfileobj(source, target)
                paths.append(path)
        yield paths


def load_ciphertext_vector(fs, bucket, key, expected_count):
    with tempfile.TemporaryDirectory(prefix="fhe-vector-download-") as root:
        archive_path = os.path.join(root, "vector.zip")
        download_file(fs, bucket, key, archive_path)
        with zipfile.ZipFile(archive_path) as archive:
            metadata = json.loads(archive.read("meta.json"))
            if metadata != {"version": 1, "count": expected_count}:
                raise ValueError(f"Unexpected ciphertext vector metadata: {metadata}")
            names = [f"v_{i}.bin" for i in range(expected_count)]
            if sorted(archive.namelist()) != sorted(["meta.json", *names]):
                raise ValueError("Unexpected ciphertext vector entries")
            path = os.path.join(root, "ciphertext.bin")
            result = []
            for name in names:
                with archive.open(name) as source, open(path, "wb") as target:
                    shutil.copyfileobj(source, target)
                ciphertext, ok = DeserializeCiphertext(path, BINARY)
                if not ok:
                    raise RuntimeError(f"deserialization failed for {name}")
                result.append(ciphertext)
    return result


def deserialize_ciphertext_bytes(payload):
    """Deserialize one OpenFHE ciphertext returned over a native protocol."""
    from openfhe import BINARY, DeserializeCiphertextString
    # The binding takes bytes only; trusted children return bytearrays to avoid copies.
    return DeserializeCiphertextString(payload if isinstance(payload, bytes) else bytes(payload), BINARY)


def deserialize_ciphertext_vector_bytes(payloads):
    """Deserialize an ordered ciphertext vector returned by a worker."""
    return [deserialize_ciphertext_bytes(payload) for payload in payloads]


def serialize_ciphertext_bytes(ciphertext):
    """Serialize one OpenFHE ciphertext for a native/Ray boundary."""
    from openfhe import BINARY, Serialize
    return Serialize(ciphertext, BINARY)


def serialize_ciphertext_vector_bytes(ciphertexts):
    """Serialize an ordered ciphertext vector for a native/Ray boundary."""
    return [serialize_ciphertext_bytes(ciphertext) for ciphertext in ciphertexts]


def load_ciphertext_batch(fs, bucket, key, expected_count):
    with tempfile.TemporaryDirectory(prefix="fhe-download-") as root:
        path = os.path.join(root, "batch.zip")
        download_file(fs, bucket, key, path)
        return deserialize_ciphertext_batch(path, expected_count)


def new_tmp_path():
    return os.path.join(tempfile.gettempdir(), f"fhe_{uuid.uuid4().hex}.bin")


# ------------------------------------------------------------
# Raw file / object transfer
# ------------------------------------------------------------


def upload_file(fs, local_path, bucket, key):
    fs.put(local_path, f"{bucket}/{key}")


def download_file(fs, bucket, key, local_path):
    fs.get(f"{bucket}/{key}", local_path)


def delete_file(fs, bucket, key):
    """Delete a consumed ciphertext artifact from either supported backend."""
    from .experiment_metrics import MeasuredFilesystem
    if isinstance(fs, MeasuredFilesystem):
        fs = fs.fs
    target = f"{bucket}/{key}"
    if isinstance(fs, LocalFilesystem):
        path = fs.root / target
        if path.exists():
            path.unlink()
        return
    fs.rm(target)


def serialize_to_bucket(fs, obj, bucket, key):
    tmp = new_tmp_path()
    try:
        if not SerializeToFile(tmp, obj, BINARY):
            raise RuntimeError(f"serialization failed for {key}")
        upload_file(fs, tmp, bucket, key)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def deserialize_from_bucket(fs, deser_fn, bucket, key):
    tmp = new_tmp_path()
    try:
        download_file(fs, bucket, key, tmp)
        obj, ok = deser_fn(tmp, BINARY)
        if not ok:
            raise RuntimeError(f"deserialization failed for {key}")
        return obj
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


# ------------------------------------------------------------
# JSON
# ------------------------------------------------------------


def put_json(fs, bucket, key, obj):
    with fs.open(f"{bucket}/{key}", "w") as f:
        json.dump(obj, f)


def get_json(fs, bucket, key):
    with fs.open(f"{bucket}/{key}", "r") as f:
        return json.load(f)


# ------------------------------------------------------------
# Worker bundle
# ------------------------------------------------------------


def load_bundle_from_bucket(fs, bucket, prefix):
    cc = deserialize_from_bucket(fs, DeserializeCryptoContext,
                                 bucket, f"{prefix}/cc.bin")
    pubkey = deserialize_from_bucket(fs, DeserializePublicKey,
                                     bucket, f"{prefix}/pubkey.bin")

    for key, loader in (("evalmult.bin", cc.DeserializeEvalMultKey),
                        ("evalautomorphism.bin",
                         cc.DeserializeEvalAutomorphismKey)):
        tmp = new_tmp_path()
        try:
            download_file(fs, bucket, f"{prefix}/{key}", tmp)
            if not loader(tmp, BINARY):
                raise RuntimeError(f"failed loading {key}")
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)

    return cc, pubkey


# ------------------------------------------------------------
# Multi-feature chunk I/O
# ------------------------------------------------------------


def save_chunks_to_bucket(fs, bucket, wprefix, chunk_cts, num_features=None,
                          chunk_sizes=None, archive_key=None):
    """
    Store ALL encrypted chunks belonging to one worker in ONE archive.

    Archive layout:
        meta.json
        chunk_0_x_0.bin
        chunk_0_x_1.bin
        ...
        chunk_0_y.bin
        chunk_1_x_0.bin
        ...
        chunk_1_y.bin
    """
    # Repack can pass a generator plus known sizes.  This avoids retaining an
    # entire worker shard of ciphertexts while its archive is written.
    if chunk_sizes is None:
        chunk_cts = list(chunk_cts)
        chunk_sizes = [int(chunk["n"]) for chunk in chunk_cts]
        if num_features is None:
            if not chunk_cts:
                raise ValueError("num_features is required for an empty chunk archive")
            num_features = len(chunk_cts[0]["x"])
    else:
        chunk_sizes = [int(n) for n in chunk_sizes]
        if num_features is None:
            raise ValueError("num_features is required when saving a chunk stream")
    

    metadata = {
        "version": 1,
        "chunk_sizes": chunk_sizes,
        "num_features": num_features,
    }

    with tempfile.TemporaryDirectory(prefix="fhe-worker-data-") as root:
        archive_path = os.path.join(root, "data.zip")
        ciphertext_path = os.path.join(root, "ciphertext.bin")

        with zipfile.ZipFile(
            archive_path,
            "w",
            compression=zipfile.ZIP_STORED,
        ) as archive:

            archive.writestr(
                "meta.json",
                json.dumps(metadata),
            )

            for k, chunk in enumerate(chunk_cts):

                # Features
                for j, ct in enumerate(chunk["x"]):
                    if not SerializeToFile(ciphertext_path, ct, BINARY):
                        raise RuntimeError(
                            f"serialization failed for "
                            f"{wprefix}/chunk_{k}_x_{j}"
                        )

                    archive.write(
                        ciphertext_path,
                        f"chunk_{k}_x_{j}.bin",
                    )

                # Target
                if not SerializeToFile(
                    ciphertext_path,
                    chunk["y"],
                    BINARY,
                ):
                    raise RuntimeError(
                        f"serialization failed for "
                        f"{wprefix}/chunk_{k}_y"
                    )

                archive.write(
                    ciphertext_path,
                    f"chunk_{k}_y.bin",
                )

        # ONE GCS upload
        upload_file(
            fs,
            archive_path,
            bucket,
            archive_key or f"{wprefix}/data.zip",
        )

    return chunk_sizes


def save_chunk_to_bucket(fs, bucket, wprefix, chunk_index, chunk, num_features):
    """Upload one encrypted chunk for streaming worker execution."""
    return save_chunks_to_bucket(
        fs, bucket, wprefix, [chunk], num_features=num_features,
        chunk_sizes=[int(chunk["n"])],
        archive_key=f"{wprefix}/stream/chunk_{chunk_index}.zip",
    )


class ChunkArchiveBuilder:
    """Build one worker archive incrementally while chunks are streamed."""

    def __init__(self, fs, bucket, wprefix, chunk_sizes, num_features):
        self.fs = fs
        self.bucket = bucket
        self.wprefix = wprefix
        self.chunk_sizes = [int(size) for size in chunk_sizes]
        self.num_features = int(num_features)
        self.root = tempfile.TemporaryDirectory(prefix="fhe-worker-data-")
        self.archive_path = os.path.join(self.root.name, "data.zip")
        self.ciphertext_path = os.path.join(self.root.name, "ciphertext.bin")
        self.archive = zipfile.ZipFile(
            self.archive_path, "w", compression=zipfile.ZIP_STORED)
        self.archive.writestr("meta.json", json.dumps({
            "version": 1,
            "chunk_sizes": self.chunk_sizes,
            "num_features": self.num_features,
        }))

    def add(self, chunk_index, chunk):
        for feature_index, ciphertext in enumerate(chunk["x"]):
            self._write_ciphertext(
                ciphertext, f"chunk_{chunk_index}_x_{feature_index}.bin")
        self._write_ciphertext(chunk["y"], f"chunk_{chunk_index}_y.bin")

    def _write_ciphertext(self, ciphertext, name):
        if not SerializeToFile(self.ciphertext_path, ciphertext, BINARY):
            raise RuntimeError(
                f"serialization failed for {self.wprefix}/{name}")
        self.archive.write(self.ciphertext_path, name)

    def close(self):
        try:
            self.archive.close()
            upload_file(
                self.fs,
                self.archive_path,
                self.bucket,
                f"{self.wprefix}/data.zip",
            )
        finally:
            self.root.cleanup()


def download_chunk_archive(fs, bucket, wprefix, local_path=None):
    """Download a worker data archive without deserializing its ciphertexts.

    The returned file is deliberately suitable for keeping on the worker's
    local disk.  Keeping the archive, rather than a list of OpenFHE objects,
    makes worker RAM proportional to one chunk instead of the whole shard.
    The caller owns ``local_path`` and must remove it when superseded.
    """
    if local_path is None:
        local_path = new_tmp_path() + ".zip"
    download_file(fs, bucket, f"{wprefix}/data.zip", local_path)
    return _chunk_archive_metadata(local_path)


def download_cached_chunk_archive(fs, bucket, wprefix, cache_dir):
    """Reuse an immutable worker archive from local disk across actor runs."""
    key = f"{bucket}/{wprefix}/data.zip"
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / (hashlib.sha256(key.encode()).hexdigest() + ".zip")
    if not target.exists():
        with tempfile.NamedTemporaryFile(dir=cache, suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
        try:
            download_file(fs, bucket, f"{wprefix}/data.zip", temporary)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
    return _chunk_archive_metadata(target)


def _chunk_archive_metadata(path):
    with zipfile.ZipFile(path, "r") as archive:
        metadata = json.loads(archive.read("meta.json"))
    if metadata.get("version") != 1:
        raise ValueError(f"Unsupported worker data version: {metadata}")
    chunk_sizes = [int(n) for n in metadata["chunk_sizes"]]
    num_features = int(metadata["num_features"])
    if num_features < 1 or any(n < 1 for n in chunk_sizes):
        raise ValueError(f"Invalid worker data metadata: {metadata}")
    return str(path), chunk_sizes, num_features


def iter_chunk_files_from_archive(archive_path, chunk_sizes, num_features, workers=1):
    """Yield one chunk's paths, valid until the iterator advances or closes."""
    temp_root = os.getenv("FHE_CHUNK_TEMP_DIR")
    with tempfile.TemporaryDirectory(prefix="fhe-chunk-", dir=temp_root) as root, \
            zipfile.ZipFile(archive_path, "r") as archive:
        expected = {"meta.json"}
        for k in range(len(chunk_sizes)):
            expected.add(f"chunk_{k}_y.bin")
            expected.update(f"chunk_{k}_x_{j}.bin" for j in range(num_features))
        if set(archive.namelist()) != expected:
            raise ValueError("Unexpected worker data archive entries")
        if not chunk_sizes:
            return
        if workers <= 1:
            for k, chunk_n in enumerate(chunk_sizes):
                yield _extract_archive_chunk(archive_path, root, k, chunk_n, num_features)
            return

    # Each task opens its own ZipFile, writes to a unique directory, and only
    # extracts one chunk; the bounded futures overlap disk work with GPU loads.
    with tempfile.TemporaryDirectory(prefix="fhe-chunk-", dir=temp_root) as root, \
            ThreadPoolExecutor(max_workers=min(workers, len(chunk_sizes))) as pool:
        futures = {}
        next_chunk = 0
        for _ in range(min(workers, len(chunk_sizes))):
            futures[next_chunk] = pool.submit(
                _extract_archive_chunk, archive_path, root, next_chunk,
                chunk_sizes[next_chunk], num_features)
            next_chunk += 1
        for index, chunk_n in enumerate(chunk_sizes):
            chunk = futures.pop(index).result()
            if next_chunk < len(chunk_sizes):
                futures[next_chunk] = pool.submit(
                    _extract_archive_chunk, archive_path, root, next_chunk,
                    chunk_sizes[next_chunk], num_features)
                next_chunk += 1
            yield chunk


def _extract_archive_chunk(archive_path, root, chunk, chunk_n, num_features):
    chunk_dir = os.path.join(root, str(chunk))
    os.mkdir(chunk_dir)
    paths = []
    names = [f"chunk_{chunk}_x_{j}.bin" for j in range(num_features)]
    names.append(f"chunk_{chunk}_y.bin")
    with zipfile.ZipFile(archive_path, "r") as archive:
        for index, name in enumerate(names):
            path = os.path.join(chunk_dir, f"ciphertext_{index}.bin")
            with archive.open(name) as source, open(path, "wb") as target:
                shutil.copyfileobj(source, target)
            paths.append(path)
    return paths[:-1], paths[-1], chunk_n


def iter_chunks_from_archive(archive_path, chunk_sizes, num_features):
    """Deserialize and yield one ``(features, target, rows)`` chunk at a time."""
    iterator = iter_chunk_files_from_archive(archive_path, chunk_sizes, num_features)
    try:
        for features, target, rows in iterator:
            values = []
            for path in [*features, target]:
                ct, ok = DeserializeCiphertext(path, BINARY)
                if not ok:
                    raise RuntimeError(f"deserialization failed for {path}")
                values.append(ct)
            yield values[:-1], values[-1], rows
    finally:
        iterator.close()


def load_chunks_from_bucket(fs, bucket, wprefix):
    """
    Download ONE worker data archive and deserialize all chunks.

    Returns:
        ctX_chunks
        ctY_list
        chunk_sizes
        num_features
    """

    with tempfile.TemporaryDirectory(prefix="fhe-worker-download-") as root:
        archive_path, chunk_sizes, num_features = download_chunk_archive(
            fs, bucket, wprefix, os.path.join(root, "data.zip"))
        chunks = list(iter_chunks_from_archive(archive_path, chunk_sizes, num_features))
        ctX_chunks = [features for features, _, _ in chunks]
        ctY_list = [target for _, target, _ in chunks]

    return (
        ctX_chunks,
        ctY_list,
        chunk_sizes,
        num_features,
    )


def load_plaintext_model(fs, bucket, key, expected_count):
    """Load finite scalar model parameters; data and gradients remain encrypted."""
    model = get_json(fs, bucket, key)
    if (not isinstance(model, dict)
            or set(model) != {"version", "weights", "bias"}
            or model["version"] != 1
            or not isinstance(model["weights"], list)
            or len(model["weights"]) != expected_count):
        raise ValueError("Unexpected plaintext model metadata")
    values = [*model["weights"], model["bias"]]
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
        raise ValueError("Plaintext model parameters must be finite numbers")
    return [float(v) for v in model["weights"]], float(model["bias"])
