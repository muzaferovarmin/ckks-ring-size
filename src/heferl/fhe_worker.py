"""
FHE Federated Learning — Worker (bucket-backed, prune-aware Ray actor).

Data now lives under versioned prefixes {run_id}/data_v{N}/worker_{id}/.
The worker checks the manifest at the start of every round and reloads
its chunks only when data_version changes — i.e., only after the server 
has pruned + repacked.

Multi-feature linear model: y ≈ sum_j w_j * x_j + b

No scoring work happens on workers: scoring is plaintext server-side.
The worker never sees the secret key and never decrypts anything.
"""

import os
from contextlib import closing
import tempfile
import time
import ray

from .fides_backend import FidesContext, worker_context
from .fhe_profile import PipelineProfiler
from .experiment_metrics import process_info, storage_measurements
from .storage import serialize_ciphertext_vector

from .fhe_common import (
    CFG,
    compute_chunk_gradient,
    reduce_gradient,
    bundle_prefix,
    data_prefix,
    round_prefix,
    manifest_key,
)
from .storage import (
    get_fs,
    get_json,
    load_bundle_from_bucket,
    download_file,
    download_chunk_archive,
    download_cached_chunk_archive,
    iter_chunks_from_archive,
    iter_chunk_files_from_archive,
    load_ciphertext_batch,
    load_plaintext_model,
    serialize_ciphertext_batch,
)


@ray.remote(resources={"fhe_worker": 1})
class FHEWorker:
    def __init__(self, worker_id: int, cfg=CFG, public_bundle=None):
        self.worker_id = worker_id
        self.cfg = cfg
        self.fs = get_fs()
        self.profiler = PipelineProfiler(cfg.profile_enabled, f"worker:{worker_id}")

        print(f"[worker {self.worker_id}] starting")

        # ----------------------------------------------------
        # Public FHE material — loaded ONCE.
        # ----------------------------------------------------
        with self.profiler.step("load_public_bundle"):
            self.cc, self.pubkey = public_bundle or load_bundle_from_bucket(
                self.fs, self.cfg.bucket, bundle_prefix(self.cfg))
        self.cc = worker_context(self.cc, self.pubkey, self.cfg)
        print(f"[worker {self.worker_id}] crypto context loaded")

        # ----------------------------------------------------
        # Dataset state — populated by _sync_data().
        # 
        # CPU training streams the archive; GPU training retains dataset handles.
        # ----------------------------------------------------
        self.data_version = -1
        self.data_archive_path = None
        self.chunk_sizes = []
        self.num_features = 0
        self.gpu_chunks = None

        # Initial data is streamed by the server after workers start.

    # --------------------------------------------------------

    def _sync_data(self):
        """Reload chunks iff the manifest's data_version advanced."""
        with self.profiler.step("read_manifest"):
            manifest = get_json(self.fs, self.cfg.bucket, manifest_key(self.cfg))
        version = manifest["data_version"]
        if version == self.data_version:
            return

        self.gpu_chunks = None

        wprefix = data_prefix(self.cfg, version, self.worker_id)
        old_archive = self.data_archive_path
        cache_dir = os.getenv("FHE_ARCHIVE_CACHE_DIR")
        with self.profiler.step("load_data_archive", data_version=version,
                                cache=bool(cache_dir)):
            loader = download_cached_chunk_archive if cache_dir else download_chunk_archive
            args = (self.fs, self.cfg.bucket, wprefix, cache_dir) if cache_dir else (
                self.fs, self.cfg.bucket, wprefix)
            self.data_archive_path, self.chunk_sizes, self.num_features = loader(*args)
        if old_archive and not cache_dir and os.path.exists(old_archive):
            os.remove(old_archive)
        
        if isinstance(self.cc, FidesContext) and self.cfg.gpu_preload:
            print(f"[worker {self.worker_id}] preloading {len(self.chunk_sizes)} GPU chunks", flush=True)
            with self.profiler.step("preload_gpu_dataset", data_version=version):
                with closing(self._chunks()) as chunks:
                    self.gpu_chunks = list(chunks)
                with self.profiler.step("synchronize_gpu_preload"):
                    self.cc.synchronize()
            print(f"[worker {self.worker_id}] GPU dataset ready", flush=True)
        self.data_version = version

        print(f"[worker {self.worker_id}] synced to data_v{version}: "
            f"{len(self.chunk_sizes)} chunk(s), sizes {self.chunk_sizes}, "
            f"features={self.num_features}")

    # --------------------------------------------------------

    def ready(self):
        report = {
            "worker_id": self.worker_id,
            "data_version": self.data_version,
            "chunks": len(self.chunk_sizes),
            **self._report(),
        }
        if isinstance(self.cc, FidesContext):
            report.update(gpu_node_id=ray.get_runtime_context().get_node_id(),
                          gpu_id=ray.get_gpu_ids()[0])
        return report

    def train_noninteractive(self, rounds, learning_rate, l2_penalty, total_n,
                             run_round=1):
        """Keep the encrypted model on the GPU until training finishes."""
        if not isinstance(self.cc, FidesContext):
            raise RuntimeError("Non-interactive training requires a FIDESLIB worker")
        if rounds != 1:
            raise RuntimeError("FIDESLIB training without refresh is limited to one round")
        self._sync_data()
        if sum(self.chunk_sizes) != total_n:
            raise RuntimeError("Worker does not hold the complete training set")
        with self.profiler.step("load_training_model", round=run_round):
            weights, bias = load_ciphertext_batch(
                self.fs, self.cfg.bucket, f"{round_prefix(self.cfg, 0)}/model.zip",
                self.num_features)
        with self.profiler.step("prepare_training_model", round=run_round):
            weights = self.cc.prepare_many(weights)
            bias = self.cc.prepare(bias)
        for round_idx in range(rounds):
            with self.profiler.step("noninteractive_round", round=run_round):
                remaining = min(self.cc.levels_remaining(value) for value in [*weights, bias])
                if remaining < 4:
                    raise RuntimeError(
                        f"Encrypted GD needs 4 CKKS levels; only {remaining} remain")

                self.cc.gradient_begin(weights, bias)
                with closing(self._chunks(run_round=run_round)) as chunks:
                    for chunk_index in range(1, len(self.chunk_sizes) + 1):
                        chunk_total_started = time.perf_counter()
                        progress = dict(round=run_round,
                                        chunks_computed=chunk_index - 1,
                                        chunks_total=len(self.chunk_sizes),
                                        current_chunk=chunk_index,
                                        chunk_state="loading")
                        print("HEFERL_PROGRESS " + " ".join(
                            f"{key}={value}" for key, value in progress.items()),
                            flush=True)
                        features, target, chunk_n = next(chunks)
                        self.cc.synchronize()
                        progress["chunk_state"] = "computing"
                        print("HEFERL_PROGRESS " + " ".join(
                            f"{key}={value}" for key, value in progress.items()), flush=True)
                        chunk_started = time.perf_counter()
                        with self.profiler.step(
                                "compute_chunk_gradient", round=run_round,
                                chunk=chunk_index - 1, rows=int(chunk_n)):
                            self.cc.gradient_accumulate(features, target, int(chunk_n))
                        progress.update(chunks_computed=chunk_index,
                                        chunk_state="complete",
                                        chunk_seconds=round(
                                            time.perf_counter() - chunk_started, 3),
                                        chunk_total_seconds=round(
                                            time.perf_counter() - chunk_total_started, 3))
                        self.profiler.add("chunk_total", time.perf_counter() - chunk_total_started,
                                          round=run_round, chunk=chunk_index - 1)
                        print("HEFERL_PROGRESS " + " ".join(
                            f"{key}={value}" for key, value in progress.items()),
                            flush=True)
                with self.profiler.step("finish_gradient", round=run_round):
                    total_w, total_b = self.cc.gradient_finish()
                with self.profiler.step("update_training_model", round=run_round):
                    step = learning_rate / total_n
                    weights = [self.cc.EvalSub(
                        self.cc.EvalMult(value, 1 - learning_rate * l2_penalty)
                        if l2_penalty else value,
                        self.cc.EvalMult(gradient, step))
                        for value, gradient in zip(weights, total_w)]
                    bias = self.cc.EvalSub(bias, self.cc.EvalMult(total_b, step))

        key = f"{self.cfg.run_id}/noninteractive_model.zip"
        with self.profiler.step("write_training_model", round=run_round):
            serialize_ciphertext_batch(self.fs, weights, bias, self.cfg.bucket, key)
        return {"model_key": key, "rounds": rounds, **self._report()}

    # --------------------------------------------------------

    def compute_round(self, round_idx: int):
        if isinstance(self.cc, FidesContext):
            raise RuntimeError("FIDESLIB uses worker-owned non-interactive training")
        with self.profiler.step("sync_data", round=round_idx):
            self._sync_data()

        rprefix = round_prefix(self.cfg, round_idx)
        print(f"[worker {self.worker_id}] round {round_idx} "
            f"(data_v{self.data_version}, "
            f"{len(self.chunk_sizes)} chunk(s))")

        if not self.chunk_sizes:
            return {"worker_id": self.worker_id, "round_idx": round_idx,
                    "chunks_used": 0, **self._report()}

        with self.profiler.step("load_model", round=round_idx):
            if self.cfg.encrypt_weights:
                w_cts, b_ct = load_ciphertext_batch(
                    self.fs, self.cfg.bucket, f"{rprefix}/model.zip", self.num_features)
            else:
                w_cts, b_ct = load_plaintext_model(
                    self.fs, self.cfg.bucket, f"{rprefix}/model.json", self.num_features)

        # Aggregate gradients across all chunks
        total_grad_w = None
        total_grad_b = None

        for i, (ctX_chunk_feats, ctY, chunk_n) in enumerate(
                self._chunks()):
            print(f"[worker {self.worker_id}] chunk {i} ({chunk_n} rows)")

            # ctX_chunk_feats is a list of D feature ciphertexts
            with self.profiler.step("compute_chunk_gradient", round=round_idx,
                                    chunk=i, rows=int(chunk_n)):
                # Slot sums are deferred to once per round; see reduce_gradient below.
                grad_w_list, grad_b = compute_chunk_gradient(
                    self.cc, ctX_chunk_feats, ctY, w_cts, b_ct,
                    int(chunk_n), self.cfg.chunk_size, self.cfg.encrypt_weights,
                    reduce=False)

            if total_grad_w is None:
                total_grad_w = grad_w_list
                total_grad_b = grad_b
            else:
                # Element-wise add across feature dimensions
                with self.profiler.step("aggregate_chunk_gradient", round=round_idx,
                                        chunk=i):
                    total_grad_w = [self.cc.EvalAdd(tg, g)
                                for tg, g in zip(total_grad_w, grad_w_list)]
                    total_grad_b = self.cc.EvalAdd(total_grad_b, grad_b)

            # Release this chunk's ciphertexts before loading the next one.
            del ctX_chunk_feats, ctY, grad_w_list, grad_b

        chunks_used = len(self.chunk_sizes)

        if total_grad_w is None:
            print(f"[worker {self.worker_id}] no chunks this version — idle")
            return {"worker_id": self.worker_id, "round_idx": round_idx,
                    "chunks_used": 0, **self._report()}

        with self.profiler.step("reduce_gradient", round=round_idx):
            total_grad_w, total_grad_b = reduce_gradient(
                self.cc, total_grad_w, total_grad_b, self.cfg.chunk_size)

        with self.profiler.step("write_gradient", round=round_idx):
            serialize_ciphertext_batch(
                self.fs, total_grad_w, total_grad_b, self.cfg.bucket,
                f"{rprefix}/grad_worker_{self.worker_id}.zip")

        print(f"[worker {self.worker_id}] round {round_idx} done")
        return {"worker_id": self.worker_id, "round_idx": round_idx,
                "chunks_used": chunks_used, **self._report()}

    def begin_stream_round(self, round_idx: int, data_version: int, n_features: int):
        """Load a model before the server starts streaming encrypted chunks."""
        if isinstance(self.cc, FidesContext):
            raise RuntimeError("FIDESLIB requires preencrypted data")
        rprefix = round_prefix(self.cfg, round_idx)
        if self.cfg.encrypt_weights:
            self.stream_w_cts, self.stream_b_ct = load_ciphertext_batch(
                self.fs, self.cfg.bucket, f"{rprefix}/model.zip", n_features
            )
        else:
            self.stream_w_cts, self.stream_b_ct = load_plaintext_model(
                self.fs, self.cfg.bucket, f"{rprefix}/model.json", n_features
            )
        self.stream_round_idx = round_idx
        self.stream_grad_w = None
        self.stream_grad_b = None
        self.stream_data_version = data_version
        self.stream_n_features = n_features
        self.stream_chunks = 0

    def process_stream_chunk(self, chunk_index: int, chunk_n: int):
        """Process one encrypted chunk uploaded by the server."""
        if not hasattr(self, "stream_round_idx"):
            raise RuntimeError("begin_stream_round must be called first")
        started = time.perf_counter()
        if self.cfg.verbose:
            print(
                f"[worker {self.worker_id}] chunk {chunk_index} received "
                f"({chunk_n} rows); downloading",
                flush=True,
            )

        rprefix = round_prefix(self.cfg, self.stream_round_idx)
        key = (
            f"{self.cfg.run_id}/data_v{self.stream_data_version}/worker_{self.worker_id}/"
            f"stream/chunk_{chunk_index}.zip"
        )
        with tempfile.TemporaryDirectory(prefix="fhe-stream-") as root:
            archive_path = os.path.join(root, "chunk.zip")
            download_file(self.fs, self.cfg.bucket, key, archive_path)
            chunks = iter_chunks_from_archive(
                archive_path, [chunk_n], self.stream_n_features
            )
            ctX_chunk_feats, ctY, _ = next(chunks)

        if self.cfg.verbose:
            print(
                f"[worker {self.worker_id}] chunk {chunk_index} downloaded; "
                "CKKS compute starting",
                flush=True,
            )
        grad_w_list, grad_b = compute_chunk_gradient(
            self.cc, ctX_chunk_feats, ctY, self.stream_w_cts,
            self.stream_b_ct, int(chunk_n), self.cfg.chunk_size,
            self.cfg.encrypt_weights, reduce=False,
        )
        if self.stream_grad_w is None:
            self.stream_grad_w = grad_w_list
            self.stream_grad_b = grad_b
        else:
            self.stream_grad_w = [
                self.cc.EvalAdd(total, current)
                for total, current in zip(self.stream_grad_w, grad_w_list)
            ]
            self.stream_grad_b = self.cc.EvalAdd(self.stream_grad_b, grad_b)
        self.stream_chunks += 1
        if self.cfg.verbose:
            print(
                f"[worker {self.worker_id}] chunk {chunk_index} CKKS complete "
                f"in {time.perf_counter() - started:.2f}s",
                flush=True,
            )

    def finish_stream_round(self):
        if self.stream_grad_w is None:
            return {
                "worker_id": self.worker_id,
                "round_idx": self.stream_round_idx,
                "chunks_used": 0,
                **self._report(),
            }
        rprefix = round_prefix(self.cfg, self.stream_round_idx)
        self.stream_grad_w, self.stream_grad_b = reduce_gradient(
            self.cc, self.stream_grad_w, self.stream_grad_b, self.cfg.chunk_size)
        serialize_ciphertext_batch(
            self.fs, self.stream_grad_w, self.stream_grad_b, self.cfg.bucket,
            f"{rprefix}/grad_worker_{self.worker_id}.zip",
        )
        return {
            "worker_id": self.worker_id,
            "round_idx": self.stream_round_idx,
            "chunks_used": self.stream_chunks,
            **self._report(),
        }

    def _report(self):
        return dict(profile=self.profiler.drain(), storage=storage_measurements(self.fs), process=process_info())

    def _chunks(self, run_round=None):
        if self.gpu_chunks is not None:
            yield from self.gpu_chunks
            return
        gpu = isinstance(self.cc, FidesContext)
        factory = iter_chunk_files_from_archive if gpu else iter_chunks_from_archive
        args = (self.data_archive_path, self.chunk_sizes, self.num_features)
        if gpu:
            args += (min(16, max(1, int(os.getenv("FHE_PRELOAD_THREADS", "1")))),)
        with closing(factory(*args)) as iterator:
            for i in range(len(self.chunk_sizes)):
                metadata = dict(chunk=i)
                if run_round is not None:
                    metadata["round"] = run_round
                with self.profiler.step("extract_data_chunk" if gpu else "deserialize_data_chunk", **metadata):
                    chunk = next(iterator)
                if gpu:
                    features, target, rows = chunk
                    with self.profiler.step("prepare_gpu_chunk", **metadata):
                        if (int(os.getenv("FHE_PRELOAD_THREADS", "1")) > 1
                                and os.getenv("FHE_GPU_LOAD_PREFETCH", "1") != "0"):
                            loaded = self.cc.load_files_prefetched(
                                [*features, target], self.profiler, **metadata)
                            features, target = loaded[:-1], loaded[-1]
                        else:
                            features = [self.cc.load_file(path, self.profiler, **metadata) for path in features]
                            target = self.cc.load_file(target, self.profiler, **metadata)
                    chunk = features, target, rows
                yield chunk

    def compute_statistics(self, block_size=None):
        """Upload encrypted upper-triangle Gram entries followed by RHS.

        ``block_size`` bounds live ciphertext results. Each block replays the
        actor-local encrypted archive, trading I/O/CPU for predictable memory.
        """
        self._sync_data()
        p = self.num_features + 1
        entries = [("gram", row, col) for row in range(p) for col in range(row, p)]
        entries += [("rhs", row, None) for row in range(p)]
        legacy_archive = block_size is None
        block_size = len(entries) if block_size is None else int(block_size)
        if block_size <= 0:
            raise ValueError("statistics block_size must be positive")
        if not self.chunk_sizes:
            return dict(worker_id=self.worker_id, chunks_used=0, keys=[], ciphertexts=0, **self._report())
        keys = []
        for block_index, start in enumerate(range(0, len(entries), block_size)):
            block = entries[start:start + block_size]
            totals = None
            for features, target, chunk_n in self._chunks():
                with self.profiler.step("compute_chunk_statistics", rows=chunk_n, block=block_index):
                    mask = self.cc.MakeCKKSPackedPlaintext(
                        [1.0] * int(chunk_n) + [0.0] * (self.cfg.chunk_size - int(chunk_n)))
                    values = []
                    for kind, row, col in block:
                        if kind == "rhs":
                            ct = (self.cc.EvalMult(target, mask) if row == p - 1 else
                                  self.cc.EvalMult(self.cc.EvalMult(features[row], target), mask))
                        elif row == p - 1 and col == p - 1:
                            ct = self.cc.Encrypt(self.pubkey, mask)
                        elif col == p - 1:
                            ct = self.cc.EvalMult(features[row], mask)
                        else:
                            ct = self.cc.EvalMult(self.cc.EvalMult(features[row], features[col]), mask)
                        values.append(self.cc.EvalSum(ct, self.cfg.chunk_size))
                    totals = values if totals is None else [
                        self.cc.EvalAdd(a, b) for a, b in zip(totals, values)]
            key = (f"{self.cfg.run_id}/statistics/worker_{self.worker_id}/"
                   f"block_{block_index}.zip")
            if legacy_archive:
                key = f"{self.cfg.run_id}/statistics/worker_{self.worker_id}.zip"
            serialize_ciphertext_vector(self.fs, totals, self.cfg.bucket, key)
            keys.append(key)
            del totals
        return dict(
            worker_id=self.worker_id, **self._report(),
            chunks_used=len(self.chunk_sizes),
            key=keys[0] if len(keys) == 1 else None,
            keys=keys,
            ciphertexts=len(entries),
            block_size=block_size,
        )

    def close(self):
        if isinstance(self.cc, FidesContext):
            self.cc.close()
        self.gpu_chunks = None
        if (not os.getenv("FHE_ARCHIVE_CACHE_DIR") and self.data_archive_path
                and os.path.exists(self.data_archive_path)):
            os.remove(self.data_archive_path)
        return dict(worker_id=self.worker_id, **self._report())
