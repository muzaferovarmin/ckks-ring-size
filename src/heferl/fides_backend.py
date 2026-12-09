"""Public-key-only FIDESLIB GPU worker isolated from Python OpenFHE."""
from collections import deque
import os
from pathlib import Path
import select
import shutil
import subprocess
import tempfile
import threading
import uuid
import weakref
from datetime import datetime, timezone


def worker_options(cfg, num_cpus=1):
    if getattr(cfg, "worker_backend", "openfhe") != "fideslib":
        return {}
    options = {"num_gpus": 1}
    if num_cpus != 1:
        options["num_cpus"] = num_cpus
    return options


def serialize_to_file(path, obj, mode):
    if isinstance(obj, GPUCiphertext):
        obj.context._request("save", obj.handle, str(path))
        return True
    from openfhe import SerializeToFile
    return SerializeToFile(path, obj, mode)


def io_parent():
    """Parent for the per-operation payload directory; keys never go here."""
    configured = os.getenv("FHE_FIDES_TMPDIR")
    if configured:
        return configured
    shm = "/dev/shm"
    try:
        if (os.path.isdir(shm) and os.access(shm, os.W_OK)
                and shutil.disk_usage(shm).free >= 256 * 1024 * 1024):
            return shm
    except OSError:
        pass
    return None


class GPUCiphertext:
    def __init__(self, context, handle):
        self.context, self.handle = context, int(handle)
        self._finalizer = weakref.finalize(self, context._drop, self.handle)


class FidesContext:
    """Keep intermediates on the GPU; serialize only archive inputs and outputs."""

    def __init__(self, cc, public_key, slots, executable=None, accumulate=False, lazy_relin=False):
        executable = executable or os.getenv(
            "FHE_FIDESLIB_EXECUTABLE", "heferl-fides-worker")
        self._lock = threading.Lock()
        self._dropped = deque()
        from openfhe import BINARY, SerializeToFile

        resolved = shutil.which(executable)
        if resolved is None and executable == "heferl-fides-worker":
            bundled = Path.home() / ".local" / "heferl-fides" / "bin" / executable
            if bundled.is_file() and os.access(bundled, os.X_OK):
                resolved = str(bundled)
        if resolved is None:
            raise RuntimeError(f"FIDESLIB worker executable missing: {executable}")
        self.cpu, self.public_key, self.slots = cc, public_key, slots
        self.root = tempfile.TemporaryDirectory(prefix="heferl-fides-")
        self.io = tempfile.TemporaryDirectory(prefix="heferl-fides-io-", dir=io_parent())
        self.process = None
        try:
            base = Path(self.root.name)
            for name, obj in (("cc.bin", cc), ("pubkey.bin", public_key)):
                if not SerializeToFile(str(base / name), obj, BINARY):
                    raise RuntimeError(f"Failed to serialize public {name}")
            for name, writer in (("evalmult.bin", cc.SerializeEvalMultKey),
                                 ("evalautomorphism.bin", cc.SerializeEvalAutomorphismKey)):
                if not writer(str(base / name), BINARY):
                    raise RuntimeError(f"Failed to serialize public {name}")
            self.process = subprocess.Popen(
                [resolved, str(base), str(slots), *(["accumulate"] if accumulate else []), *(["lazy"] if lazy_relin else [])],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, text=True, bufsize=1)
            self.device = self._response()
            print(f"[fideslib] worker ready: {self.device}", flush=True)
        except BaseException:
            self.close()
            raise

    def _response(self):
        ready, _, _ = select.select([self.process.stdout], [], [], 120)
        if not ready:
            self.process.kill()
            raise RuntimeError("FIDESLIB worker timed out after 120 seconds")
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError(f"FIDESLIB worker exited ({self.process.poll()}); inspect stderr")
        if not line.startswith("OK"):
            raise RuntimeError(f"FIDESLIB: {line.strip()}")
        return line[2:].strip()

    def _exchange(self, operation, *args):
        def quote(value):
            return '"' + str(value).replace("\\", "\\\\").replace('"', '\\"') + '"'

        self.process.stdin.write(" ".join([operation, *(quote(a) for a in args)]) + "\n")
        self.process.stdin.flush()
        return self._response()

    def _request(self, operation, *args):
        with self._lock:
            if self.process is None or self.process.poll() is not None:
                raise RuntimeError("FIDESLIB worker is closed")
            # Handles released by finalizers are dropped here, never from the
            # finalizer: it can fire on any thread, even inside this method.
            self._send_drops()
            return self._exchange(operation, *args)

    def _send_drops(self):
        while self._dropped:
            self._exchange("drop", self._dropped.popleft())

    def _drop(self, handle):
        self._dropped.append(handle)

    def flush_drops(self):
        """Release queued handles now instead of with the next request."""
        with self._lock:
            if self.process is not None and self.process.poll() is None:
                self._send_drops()

    def prepare(self, value):
        if isinstance(value, GPUCiphertext):
            if value.context is not self:
                raise ValueError("Ciphertext belongs to another GPU context")
            return value
        from openfhe import BINARY, SerializeToFile
        path = str(Path(self.root.name) / "input.bin")
        if not SerializeToFile(path, value, BINARY):
            raise RuntimeError("Ciphertext serialization failed")
        return GPUCiphertext(self, self._request("load", path))

    def load_file(self, path, profiler, **metadata):
        handle, deserialize_seconds, gpu_load_seconds = self._request(
            "load_timed", str(path)).split()
        profiler.add("native_deserialize_ciphertext", float(deserialize_seconds), **metadata)
        profiler.add("gpu_load_ciphertext", float(gpu_load_seconds), **metadata)
        return GPUCiphertext(self, handle)

    def _io_path(self, stem):
        return Path(self.io.name) / f"{stem}-{uuid.uuid4().hex}.bin"

    def export(self, value, limbs=None):
        """Return an OpenFHE-compatible serialized ciphertext from a GPU handle.

        limbs reduces a copy to that many RNS limbs; only use it for
        ciphertexts that will just be decrypted.
        """
        if limbs is not None and limbs < 1:
            raise ValueError("limbs must be at least 1")
        value = self.prepare(value)
        path = self._io_path(f"export-{value.handle}")
        try:
            if limbs is None:
                self._request("save", value.handle, str(path))
            else:
                self._request("save_reduced", value.handle, str(path), int(limbs))
            return path.read_bytes()
        finally:
            path.unlink(missing_ok=True)

    def import_bytes(self, payload, profiler=None, **metadata):
        """Load a serialized ciphertext without using the object store."""
        path = self._io_path("import")
        path.write_bytes(payload)
        try:
            if profiler is None:
                return GPUCiphertext(self, self._request("load", str(path)))
            return self.load_file(path, profiler, **metadata)
        finally:
            path.unlink(missing_ok=True)

    def export_many(self, values, limbs=None):
        return [self.export(value, limbs) for value in values]

    def import_many(self, payloads, profiler=None, **metadata):
        """Load all payloads with one prefetched request."""
        if not payloads:
            return []
        paths = []
        try:
            for payload in payloads:
                path = self._io_path("import")
                paths.append(path)
                path.write_bytes(payload)
            response = self._request(
                "load_prefetched", len(paths), *(str(p) for p in paths)).split()
            return self._prefetched(response, len(paths), profiler, **metadata)
        finally:
            for path in paths:
                path.unlink(missing_ok=True)

    def synchronize(self):
        self._request("sync")

    def load_files_prefetched(self, paths, profiler, **metadata):
        response = self._request("load_prefetched", len(paths), *paths).split()
        return self._prefetched(response, len(paths), profiler, **metadata)

    def _prefetched(self, response, count, profiler, **metadata):
        if len(response) != count + 2:
            raise RuntimeError("Invalid prefetched ciphertext response")
        if profiler is not None:
            # CPU work overlaps GPU work: these are component work totals, not
            # additive wall-clock phases of prepare_gpu_chunk.
            profiler.add("native_prefetch_deserialize_work", float(response[0]), **metadata)
            profiler.add("gpu_load_ciphertext", float(response[1]), **metadata)
        return [GPUCiphertext(self, handle) for handle in response[2:]]

    def gradient_begin(self, weights, bias):
        weights = self.prepare_many(weights)
        bias = self.prepare(bias)
        self._request("gradient_begin", len(weights),
                      *(value.handle for value in weights), bias.handle)

    def nn_begin(self):
        self._request("nn_begin")

    def nn_accumulate(self, layer, features, delta):
        self._request("nn_accumulate", layer, len(features), len(delta),
                      *(v.handle for v in features), *(v.handle for v in delta))

    def nn_finish(self, layer):
        return [GPUCiphertext(self, handle)
                for handle in self._request("nn_finish", layer).split()]

    def nn_finish_packed(self, layer, block, bias_from=None):
        """Partial slot-sum and block packing in one request; see unpack_blocks for the layout.

        bias_from set (complex slots): two values per fold, see decode_packed(paired=True).
        """
        if bias_from is None:
            response = self._request("nn_finish_packed", layer, int(block))
        else:
            response = self._request("nn_finish_paired", layer, int(block), int(bias_from))
        return [GPUCiphertext(self, handle) for handle in response.split()]

    def cpu_seconds(self):
        """User plus system CPU time of the native worker process (Linux /proc), or None."""
        process = getattr(self, "process", None)
        try:
            with open(f"/proc/{process.pid}/stat") as stat:
                fields = stat.read().rsplit(")", 1)[1].split()
        except (AttributeError, OSError):  # profiling only: no process or no /proc
            return None
        return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")

    def nn_expand_weights(self, packed, block, count, bias_flags=None):
        """Expand block-packed weight ciphertexts to ``count`` all-slot broadcasts.

        bias_flags (complex slots): the weights are paired two per slot, and flagged entries
        become b(1 + 1i).
        """
        packed = self.prepare_many(packed)
        if bias_flags is None:
            handles = self._request("nn_expand_weights", int(block), int(count), len(packed),
                                    *(v.handle for v in packed))
        else:
            if len(bias_flags) != count:
                raise ValueError("one bias flag per weight")
            handles = self._request("nn_expand_weights_paired", int(block), int(count), len(packed),
                                    *(int(bool(flag)) for flag in bias_flags), *(v.handle for v in packed))
        return [GPUCiphertext(self, handle) for handle in handles.split()]

    def nn_affine(self, inputs, weights, bias):
        """One request per layer; plaintext weights are ``[feature][unit]``."""
        inputs = self.prepare_many(inputs)
        handles = self._request("nn_affine", len(inputs), len(bias), *(v.handle for v in inputs),
                                *(float(w) for row in weights for w in row), *(float(b) for b in bias))
        return [GPUCiphertext(self, handle) for handle in handles.split()]

    def nn_propagate(self, delta, weights):
        """Previous-layer deltas for plaintext ``[feature][unit]`` weights, in one request."""
        delta = self.prepare_many(delta)
        handles = self._request("nn_propagate", len(delta), len(weights), *(v.handle for v in delta),
                                *(float(w) for row in weights for w in row))
        return [GPUCiphertext(self, handle) for handle in handles.split()]

    def nn_affine_ct(self, inputs, weights, bias):
        """Affine layer with ciphertext weights ``[feature][unit]`` and biases ``[unit]``."""
        inputs = self.prepare_many(inputs)
        flat = self.prepare_many([w for row in weights for w in row])
        bias = self.prepare_many(bias)
        handles = self._request("nn_affine_ct", len(inputs), len(bias), *(v.handle for v in inputs),
                                *(v.handle for v in flat), *(v.handle for v in bias))
        return [GPUCiphertext(self, handle) for handle in handles.split()]

    def nn_propagate_ct(self, delta, weights):
        """Previous-layer deltas for ciphertext ``[feature][unit]`` weights."""
        delta = self.prepare_many(delta)
        flat = self.prepare_many([w for row in weights for w in row])
        handles = self._request("nn_propagate_ct", len(delta), len(weights), *(v.handle for v in delta),
                                *(v.handle for v in flat))
        return [GPUCiphertext(self, handle) for handle in handles.split()]

    def gradient_accumulate(self, features, target, rows):
        features = self.prepare_many(features)
        target = self.prepare(target)
        self._request("gradient_accumulate", len(features),
                      *(value.handle for value in features), target.handle, rows)

    def gradient_finish(self):
        handles = self._request("gradient_finish").split()
        if not handles:
            raise RuntimeError("FIDESLIB gradient is empty")
        values = [GPUCiphertext(self, handle) for handle in handles]
        return values[:-1], values[-1]

    def prepare_many(self, values):
        return [self.prepare(value) for value in values]

    def MakeCKKSPackedPlaintext(self, values):
        return tuple(float(value) for value in values)

    def Encrypt(self, public_key, values):
        return self.prepare(self.cpu.Encrypt(public_key, self.cpu.MakeCKKSPackedPlaintext(list(values))))

    def _binary(self, operation, left, right):
        left = self.prepare(left)
        if isinstance(right, (int, float)):
            command, operand = operation + "scalar", float(right)
        elif isinstance(right, tuple):
            if operation != "mult":
                raise ValueError("Only plaintext multiplication is supported")
            return GPUCiphertext(self, self._request("multplain", left.handle, len(right), *right))
        else:
            right = self.prepare(right)
            command, operand = operation, right.handle
        return GPUCiphertext(self, self._request(command, left.handle, operand))

    def EvalAdd(self, left, right):
        return self._binary("add", left, right)

    def EvalSub(self, left, right):
        return self._binary("sub", left, right)

    def EvalMult(self, left, right):
        return self._binary("mult", left, right)

    def EvalSum(self, value, slots):
        if slots != self.slots:
            raise ValueError("GPU EvalSum requires the configured chunk_size")
        value = self.prepare(value)
        return GPUCiphertext(self, self._request("sum", value.handle))

    def levels_remaining(self, value):
        value = self.prepare(value)
        return int(self._request("levels_remaining", value.handle))

    def close(self):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.stdin.close()
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            self.process.stdout.close()
            self.process = None
        self.root.cleanup()
        io = getattr(self, "io", None)
        if io is not None:
            io.cleanup()


def accumulate_rotations(slots, b_step=4):
    """Rotations FIDESlib's Accumulate uses for a full slot sum.

    Mirrors FIDESlib::CKKS::GetAccumulateRotationIndices(b_step, 1, slots), which
    worker.cpp calls with b_step 4.
    """
    indices, step = [], 1
    while step < slots:
        indices += [i for i in range(step, b_step * step, step) if i < slots]
        step *= b_step
    return indices


def worker_context(cc, public_key, cfg):
    if getattr(cfg, "worker_backend", "openfhe") == "fideslib":
        return FidesContext(cc, public_key, cfg.chunk_size, cfg.fides_executable,
                            accumulate=getattr(cfg, "fides_accumulate", False),
                            lazy_relin=getattr(cfg, "fides_lazy_relin", False))
    return cc


def gpu_actor(actor, cfg):
    options = worker_options(cfg)
    return actor.options(**options) if options else actor


def check_gpu_capacity(ray, cfg):
    if getattr(cfg, "worker_backend", "openfhe") == "fideslib":
        count = ray.cluster_resources().get("GPU", 0)
        if count < cfg.num_workers:
            raise RuntimeError(f"FIDESLIB needs {cfg.num_workers} Ray GPUs, cluster has {count}")


def gpu_usage(gpu_id):
    """Sample the assigned worker GPU on its Ray node."""
    result = subprocess.run(
        ['nvidia-smi', '--id=' + str(gpu_id),
         '--query-gpu=utilization.gpu,memory.used,memory.total,name',
         '--format=csv,noheader,nounits'],
        check=True, capture_output=True, text=True, timeout=5)
    utilization, used, total, name = (part.strip() for part in result.stdout.strip().split(',', 3))
    return dict(gpu_id=str(gpu_id), gpu_name=name,
                gpu_utilization_percent=int(utilization),
                gpu_memory_used_mib=int(used), gpu_memory_total_mib=int(total),
                gpu_sampled_at=datetime.now(timezone.utc).isoformat())
