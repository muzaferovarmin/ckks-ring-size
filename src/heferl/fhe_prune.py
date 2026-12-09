"""
RepackPruner — multi-feature linear-model version.

Owns:
    - plaintext row scoring on the server
    - pruning
    - re-packing surviving rows into ciphertext chunks
    - re-encryption
    - redistribution under {run_id}/data_v{N}/
    - manifest publication

The server uses the linear model:

    y = w_0*x_0 + w_1*x_1 + ... + w_D*x_D + b

X is stored internally as a 2-D array of shape (n, D), where D >= 1.
y is stored as a 1-D array of shape (n,).
"""

import math
import time

import numpy as np
import ray

from .fhe_common import data_prefix, manifest_key, encrypt_fresh
from .storage import (
    ChunkArchiveBuilder,
    save_chunk_to_bucket,
    put_json,
)


class RepackPruner:
    def __init__(self, cfg, fs, cc, pubkey, X, y):
        """
        Parameters
        ----------
        cfg:
            FHE configuration object.

        fs:
            Google-storage filesystem/client.

        cc:
            OpenFHE crypto context.

        pubkey:
            Public encryption key.

        X:
            Normalized feature matrix.

            Expected shape:
                (n, D) where D >= 1

            A 1-D input of shape (n,) is converted internally to (n, 1).

        y:
            Normalized target vector of shape (n,).
        """

        self.cfg = cfg
        self.fs = fs
        self.cc = cc
        self.pubkey = pubkey

        # --------------------------------------------------------
        # Normalize input shapes
        # --------------------------------------------------------

        self.X = np.asarray(X, dtype=float)
        self.y = np.asarray(y, dtype=float)

        # Accept X=(n,) and convert it to X=(n,1).
        if self.X.ndim == 1:
            self.X = self.X.reshape(-1, 1)

        if self.X.ndim != 2:
            raise ValueError(
                f"RepackPruner expected X to be 1-D or 2-D, "
                f"got shape {self.X.shape}"
            )

        # Now accepts multi-feature (n, D) where D >= 1
        # (no validation that D == 1)

        if self.y.ndim != 1:
            self.y = self.y.reshape(-1)

        if len(self.X) != len(self.y):
            raise ValueError(
                f"X/y row-count mismatch: "
                f"X has {len(self.X)} rows, "
                f"y has {len(self.y)} rows"
            )

        self.D = self.X.shape[1]

        # --------------------------------------------------------
        # Row bookkeeping
        # --------------------------------------------------------

        # Original row IDs that are still active.
        self.active = np.arange(len(self.y), dtype=np.int64)

        # EMA pruning score for every original row.
        #
        # Higher residual = more useful / harder-to-fit row.
        # Lower residual = easier / less useful row.
        self.scores = np.zeros(len(self.y), dtype=float)

        # Dataset version starts at zero.
        # distribute() increments this to data_v1.
        self.data_version = 0

    # ============================================================
    # ACTIVE DATA
    # ============================================================

    def total_active_rows(self):
        """Return the number of currently surviving rows."""
        return len(self.active)

    # --------------------------------------------------------

    def num_chunks(self):
        """Return the number of ciphertext chunks needed."""
        return math.ceil(
            len(self.active) / self.cfg.chunk_size
        )

    # --------------------------------------------------------

    def surviving_arrays(self):
        """
        Return the currently surviving X and y arrays.

        Returns
        -------
        Xa:
            Shape (n_active, D)

        ya:
            Shape (n_active,)
        """
        return self.X[self.active], self.y[self.active]

    # ============================================================
    # PACKING + DISTRIBUTION
    # ============================================================

    def distribute(self, stream_workers=None, progress=None):
        """
        Re-pack surviving rows into ciphertext chunks.

        The rows are split into chunks of cfg.chunk_size and assigned
        round-robin across workers.

        Each chunk contains:

            x[0..D-1]  -> encrypted feature columns (one per feature)
            y          -> encrypted target

        Short final chunks are padded with zeros.

        A new data_version is published in the manifest.
        """

        self.data_version += 1

        cfg = self.cfg

        n = len(self.active)

        # --------------------------------------------------------
        # Divide chunks among workers
        # --------------------------------------------------------

        per_worker = {
            w: []
            for w in range(cfg.num_workers)
        }

        n_chunks = math.ceil(
            n / cfg.chunk_size
        )

        for k in range(n_chunks):
            lo = k * cfg.chunk_size
            hi = min(
                (k + 1) * cfg.chunk_size,
                n,
            )

            per_worker[k % cfg.num_workers].append(
                (lo, hi)
            )

        # --------------------------------------------------------
        # Encrypt, upload, and process chunks in worker round-robin order.
        # --------------------------------------------------------

        manifest_workers = {
            str(wid): [hi - lo for lo, hi in ranges]
            for wid, ranges in per_worker.items()
        }
        builders = {
            wid: ChunkArchiveBuilder(
                self.fs, cfg.bucket, data_prefix(cfg, self.data_version, wid),
                manifest_workers[str(wid)], self.D)
            for wid in per_worker
        }

        pad = cfg.chunk_size
        try:
            for chunk_index in range(n_chunks):
                wid = chunk_index % cfg.num_workers
                lo, hi = per_worker[wid][chunk_index // cfg.num_workers]
                cn = hi - lo
                if cfg.verbose:
                    print(
                        f"[pruner] chunk {chunk_index + 1}/{n_chunks} "
                        f"worker={wid} rows={cn} encrypting",
                        flush=True,
                    )
                row_ids = self.active[lo:hi]
                encrypt_started = time.perf_counter()
                x_cts = []
                for j in range(self.D):
                    values = np.zeros(pad, dtype=float)
                    values[:cn] = self.X[row_ids, j]
                    x_cts.append(
                        encrypt_fresh(self.cc, self.pubkey, values.tolist()))
                target = np.zeros(pad, dtype=float)
                target[:cn] = self.y[row_ids]
                chunk = {
                    "x": x_cts,
                    "y": encrypt_fresh(
                        self.cc, self.pubkey, target.tolist()),
                    "n": cn,
                }
                if progress:
                    progress(chunks_encrypted=chunk_index + 1)
                if cfg.verbose:
                    print(
                        f"[pruner] chunk {chunk_index + 1}/{n_chunks} "
                        f"worker={wid} encrypted in "
                        f"{time.perf_counter() - encrypt_started:.2f}s; uploading",
                        flush=True,
                    )
                wprefix = data_prefix(cfg, self.data_version, wid)
                builders[wid].add(chunk_index // cfg.num_workers, chunk)
                if stream_workers is not None:
                    upload_started = time.perf_counter()
                    save_chunk_to_bucket(
                        self.fs, cfg.bucket, wprefix,
                        chunk_index // cfg.num_workers, chunk, self.D)
                    if progress:
                        progress(chunks_uploaded=chunk_index + 1)
                    if cfg.verbose:
                        print(
                            f"[pruner] chunk {chunk_index + 1}/{n_chunks} "
                            f"worker={wid} uploaded in "
                            f"{time.perf_counter() - upload_started:.2f}s; "
                            "dispatching CKKS",
                            flush=True,
                        )
                    compute_started = time.perf_counter()
                    ray_result = stream_workers[wid].process_stream_chunk.remote(
                        chunk_index // cfg.num_workers, cn)
                    ray.get(ray_result)
                    if progress:
                        progress(chunks_computed=chunk_index + 1)
                    if cfg.verbose:
                        print(
                            f"[pruner] chunk {chunk_index + 1}/{n_chunks} "
                            f"worker={wid} CKKS complete in "
                            f"{time.perf_counter() - compute_started:.2f}s",
                            flush=True,
                        )
                del x_cts, chunk
        finally:
            for builder in builders.values():
                builder.close()
        if progress and stream_workers is None:
            progress(chunks_uploaded=n_chunks)
        for wid, sizes in manifest_workers.items():
            print(f"[pruner] worker {wid}: {len(sizes)} chunk(s) {sizes}")

        # --------------------------------------------------------
        # Publish manifest
        # --------------------------------------------------------
        #
        # IMPORTANT:
        # Publish only after every worker data.zip has been uploaded.
        # The manifest therefore acts as the commit point for this
        # data version.
        # --------------------------------------------------------

        put_json(
            self.fs,
            cfg.bucket,
            manifest_key(cfg),
            {
                "data_version": self.data_version,
                "num_features": self.D,
                "workers": manifest_workers,
                "active_rows": int(n),
            },
        )

        print(
            f"[pruner] published data_v{self.data_version} "
            f"({n} rows, {n_chunks} chunk(s), D={self.D})"
        )

    # ============================================================
    # SCORING
    # ============================================================

    def is_scoring_round(self, round_idx):
        """
        Return whether row scoring should happen this round.

        The server currently scores every round while pruning is
        enabled. The actual pruning schedule is controlled by
        maybe_prune().
        """

        return (
            self.cfg.prune_enabled
            and round_idx >= 0
        )

    # --------------------------------------------------------

    def ingest_scores(
        self,
        w_vals,
        b_val,
        round_idx,
    ):
        """
        Compute plaintext residual magnitude for every surviving row.

        The model is:

            prediction = X @ w + b

        Score:

            residual = |prediction - y|

        The score is updated using an exponential moving average:

            score_new =
                alpha * score_old
                + (1-alpha) * residual

        Higher scores correspond to rows with larger model error.
        Those rows are retained during pruning.

        Parameters
        ----------
        w_vals:
            Current plaintext weight coefficients, shape (D,).

        b_val:
            Current plaintext bias (scalar).

        round_idx:
            Current training round. Included for logging/debugging
            consistency.
        """

        # Score in bounded batches; advanced indexing of all active rows can
        # otherwise allocate another full feature matrix during every round.
        a = self.cfg.prune_score_ema
        score_batch = max(1, self.cfg.chunk_size)
        weights = np.asarray(w_vals, dtype=float)
        for lo in range(0, len(self.active), score_batch):
            row_ids = self.active[lo:lo + score_batch]
            resid = np.abs(self.X[row_ids] @ weights + b_val - self.y[row_ids])
            self.scores[row_ids] = a * self.scores[row_ids] + (1.0 - a) * resid

    # ============================================================
    # PRUNING
    # ============================================================

    def maybe_prune(self, round_idx):
        """
        Decide whether this round should prune rows.

        Pruning happens when:

            1. pruning is enabled
            2. warmup has completed
            3. prune_interval has elapsed
            4. the minimum-row floor is not reached
            5. optionally, pruning would reduce chunk count

        The lowest-residual rows are removed.

        Returns
        -------
        bool
            True if pruning occurred.
            False otherwise.
        """

        cfg = self.cfg

        # --------------------------------------------------------
        # Pruning enabled?
        # --------------------------------------------------------

        if not cfg.prune_enabled:
            return False

        # --------------------------------------------------------
        # Warmup
        # --------------------------------------------------------

        if round_idx < cfg.prune_warmup_rounds:
            return False

        # --------------------------------------------------------
        # Pruning interval
        # --------------------------------------------------------

        if (
            round_idx
            + 1
            - cfg.prune_warmup_rounds
        ) % cfg.prune_interval != 0:
            return False

        # --------------------------------------------------------
        # Current population
        # --------------------------------------------------------

        n = len(self.active)

        # Number of rows requested for removal.
        n_drop = int(
            n * cfg.prune_fraction
        )

        # Number of rows requested to survive.
        n_keep = max(
            n - n_drop,
            cfg.prune_min_rows,
        )

        # Nothing to prune.
        if n_keep >= n:
            print(
                "[pruner] at floor — no prune"
            )
            return False

        # --------------------------------------------------------
        # Check chunk reduction
        # --------------------------------------------------------

        old_chunks = self.num_chunks()

        new_chunks = math.ceil(
            n_keep / cfg.chunk_size
        )

        if (
            cfg.prune_only_on_chunk_reduction
            and new_chunks >= old_chunks
        ):
            print(
                f"[pruner] skipping prune: "
                f"{n}->{n_keep} rows would not reduce "
                f"chunk count "
                f"({old_chunks})"
            )
            return False

        # --------------------------------------------------------
        # Select survivors
        # --------------------------------------------------------
        #
        # scores:
        #     low  = well fitted
        #     high = poorly fitted
        #
        # We want to DROP the lowest scores.
        #
        # argsort gives ascending order:
        #
        #     [lowest ... highest]
        #
        # Keeping:
        #
        #     order[n - n_keep:]
        #
        # therefore retains the highest-scoring rows.
        # --------------------------------------------------------

        order = np.argsort(
            self.scores[self.active]
        )

        surviving_positions = (
            order[n - n_keep:]
        )

        self.active = np.sort(
            self.active[
                surviving_positions
            ]
        )

        # --------------------------------------------------------
        # Log pruning result
        # --------------------------------------------------------

        print(
            f"[pruner] pruned "
            f"{n}->{n_keep} rows "
            f"({old_chunks}->{new_chunks} chunk(s)); "
            f"repacking..."
        )

        # --------------------------------------------------------
        # Re-encrypt and redistribute
        # --------------------------------------------------------

        self.distribute()

        return True
