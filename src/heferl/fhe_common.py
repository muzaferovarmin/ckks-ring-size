"""
Shared code between the server and workers — multi-feature version.

Model: y ≈ sum_j w[j] * x[j] + b   (linear over the polynomial-expanded
feature matrix produced by loadWeatherData, so quadratic in the raw H8
features).

Packing layout (per worker, per data version):
    {run_id}/data_v{N}/worker_{i}/meta.json          {"chunk_sizes": [...], "num_features": D}
    {run_id}/data_v{N}/worker_{i}/chunk_{k}_x_{j}.bin   feature j of chunk k (rows in slots)
    {run_id}/data_v{N}/worker_{i}/chunk_{k}_y.bin       targets of chunk k

Model layout (per round):
    {run_id}/round_{r}/model.zip  (encrypted weights, default)
    {run_id}/round_{r}/model.json (plaintext weights)

Gradient layout (per round, per worker):
    {run_id}/round_{r}/grad_worker_{i}.zip
"""

import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.impute import SimpleImputer


def _env_int(name, default):
    return int(os.getenv(name, default))


def _env_float(name, default):
    return float(os.getenv(name, default))


def _env_bool(name, default):
    return os.getenv(name, str(default)) in ("1", "true", "True", "yes")


@dataclass
class Config:
    csv_path: str = os.getenv("FHE_CSV_PATH", "data/H8_W.csv")
    target_col: str = os.getenv("FHE_TARGET_COL", "From Grid (W)")
    dataset: str = os.getenv("FHE_DATASET", "h8").lower()
    # Comma-separated columns which must never be model features.  Consumption
    # and production define the target, so retaining them would leak it.
    feature_drop_cols: str = os.getenv(
        "FHE_FEATURE_DROP_COLS",
        "Consumption(W),Production(W),From grid(Wh),From Grid (Wh),"
        "Consumption(Wh),Production(Wh)",
    )
    data_split: str = field(default_factory=lambda: os.getenv("FHE_DATA_SPLIT", "chronological"))
    first_mod_size: int = field(default_factory=lambda: _env_int("FHE_FIRST_MOD_SIZE", 30))
    poly_degree: int = _env_int("FHE_POLY_DEGREE", 1)

    # Training engine. ``linear`` preserves the established federated/Ray
    # gradient pipeline; ``nn`` selects the packed neural-network pipeline.
    training_mode: str = field(default_factory=lambda: os.getenv(
        "FHE_TRAINING_MODE", "linear").lower())
    nn_config: str = field(default_factory=lambda: os.getenv(
        "FHE_NN_CONFIG", "network.json"))
    nn_epochs: int = field(default_factory=lambda: _env_int("FHE_NN_EPOCHS", 10))
    nn_learning_rate: float = field(default_factory=lambda: _env_float(
        "FHE_NN_LEARNING_RATE", 0.01))
    # Zero selects chunk_size, i.e. all available CKKS slots.
    nn_batch_size: int = field(default_factory=lambda: _env_int("FHE_NN_BATCH_SIZE", 0))
    nn_seed: int = field(default_factory=lambda: _env_int("FHE_NN_SEED", 0))
    nn_model_path: str = field(default_factory=lambda: os.getenv(
        "FHE_NN_MODEL_PATH", "artifacts/nn-model.json"))
    nn_distributed: bool = field(default_factory=lambda: _env_bool("FHE_NN_DISTRIBUTED", False))
    nn_resident: bool = field(default_factory=lambda: _env_bool("FHE_NN_RESIDENT", True))
    nn_dataset_residency: str = field(default_factory=lambda: os.getenv(
        "FHE_NN_DATASET_RESIDENCY", "windowed").lower())
    nn_window_batches: int = field(default_factory=lambda: _env_int("FHE_NN_WINDOW_BATCHES", 2))
    nn_gpu_contexts: int = field(default_factory=lambda: _env_int("FHE_NN_GPU_CONTEXTS", 1))
    nn_export_limbs: int = field(default_factory=lambda: _env_int("FHE_NN_EXPORT_LIMBS", 1))
    nn_activation_transport: str = field(default_factory=lambda: os.getenv(
        "FHE_NN_ACTIVATION_TRANSPORT", "native_protocol").lower())
    nn_persistent_session: bool = field(default_factory=lambda: _env_bool(
        "FHE_NN_PERSISTENT_SESSION", True))
    nn_pack_gradients: bool = field(default_factory=lambda: _env_bool(
        "FHE_NN_PACK_GRADIENTS", False))
    # Block size B of the native end-of-epoch reduce (docs/BLOCK_PACKING_PLAN.md, design A):
    # a power of two in 1..chunk_size. Zero keeps the Python pack_scalars path. Implies packing.
    nn_pack_block: int = field(default_factory=lambda: _env_int("FHE_NN_PACK_BLOCK", 64))
    # Complex slots on the GPU: the reduce folds two gradient values per ciphertext, one in the
    # real and one in the imaginary part (one conjugation per pair). See paired_gradients.
    nn_pair_gradients: bool = field(default_factory=lambda: _env_bool("FHE_NN_PAIR_GRADIENTS", True))
    # Block size of the encrypted-weight upload (design B). Zero uploads one broadcast
    # ciphertext per parameter; otherwise chunk_size / B parameters share one ciphertext.
    nn_weight_block: int = field(default_factory=lambda: _env_int("FHE_NN_WEIGHT_BLOCK", 64))
    nn_bundle_run_id: str | None = field(default_factory=lambda: (
        os.getenv("FHE_NN_BUNDLE_RUN_ID") or None))
    # Reuse keys and encrypted NN inputs across runs with the same crypto parameters and data.
    # The keys, including the secret key, are cached on the trusted host only.
    nn_input_cache: bool = field(default_factory=lambda: _env_bool("FHE_NN_INPUT_CACHE", False))
    nn_key_cache: str = field(default_factory=lambda: os.getenv(
        "FHE_NN_KEY_CACHE", ".local-secrets/nn-keys"))

    # --------------------------------------------------------
    # Federated setup
    # --------------------------------------------------------
    encrypt_weights: bool = _env_bool("FHE_ENCRYPT_WEIGHTS", 1)
    worker_backend: str = field(default_factory=lambda: os.getenv("FHE_WORKER_BACKEND", "openfhe").lower())
    fides_executable: str = field(default_factory=lambda: os.getenv("FHE_FIDESLIB_EXECUTABLE", "heferl-fides-worker"))
    # GPU slot sums with FIDESlib's hoisted Accumulate; needs the extra keys from setup_crypto_context.
    # Complex CKKS slots: two real samples per slot (real and imaginary part).
    ckks_complex: bool = field(default_factory=lambda: _env_bool("FHE_CKKS_COMPLEX", False))
    fides_accumulate: bool = field(default_factory=lambda: _env_bool("FHE_FIDES_ACCUMULATE", True))
    # Gradient products are added as raw tensor terms and key-switched once per total.
    fides_lazy_relin: bool = field(default_factory=lambda: _env_bool("FHE_FIDES_LAZY_RELIN", True))
    gpu_preload: bool = field(default_factory=lambda: _env_bool("FHE_GPU_PRELOAD", True))
    num_workers: int = _env_int("FHE_NUM_WORKERS", 3)
    chunk_size: int = _env_int("FHE_CHUNK_SIZE", 4096)  # MUST be <= ring_dim / 2

    lr: float = _env_float("FHE_LR", 0.1)
    max_rounds: int = _env_int("FHE_MAX_ROUNDS", 50)

    convergence_tolerance: float = _env_float("FHE_CONVERGENCE_TOLERANCE", 1e-6)
    convergence_patience: int = _env_int("FHE_CONVERGENCE_PATIENCE", 3)

    # --------------------------------------------------------
    # CKKS
    # --------------------------------------------------------
    # depth needed: w*x (1) -> mask*error (2) -> error*x (3)
    compute_depth_per_round: int = _env_int("FHE_COMPUTE_DEPTH", 4)
    depth_buffer: int = _env_int("FHE_DEPTH_BUFFER", 0)
    scaling_mod_size: int = _env_int("FHE_SCALING_MOD_SIZE", 25)
    ring_dim: int = _env_int("FHE_RING_DIM", 8192)

    # --------------------------------------------------------
    # Bucket (GCS via gcsfs + Workload Identity)
    # --------------------------------------------------------
    bucket: str = os.getenv("FHE_BUCKET", "fhe-run")
    run_id: str = os.getenv("FHE_RUN_ID", "run-001")
    data_run_id: str | None = None

    # Timing trace.  Set FHE_PROFILE=0 to avoid collecting events.  The
    # completed run is stored next to the other run artifacts by the server.
    profile_enabled: bool = _env_bool("FHE_PROFILE", True)
    profile_key: str | None = field(default_factory=lambda: os.getenv("FHE_PROFILE_KEY"))
    verbose: bool = _env_bool("FHE_VERBOSE", False)

    # --------------------------------------------------------
    # Pruning (repack strategy) — unchanged semantics.
    # --------------------------------------------------------
    prune_enabled: bool = _env_bool("FHE_PRUNE_ENABLED", 1)
    prune_interval: int = _env_int("FHE_PRUNE_INTERVAL", 5)
    prune_warmup_rounds: int = _env_int("FHE_PRUNE_WARMUP", 5)
    prune_fraction: float = _env_float("FHE_PRUNE_FRACTION", 0.25)
    prune_min_rows: int = _env_int("FHE_PRUNE_MIN_ROWS", 2048)
    prune_score_ema: float = _env_float("FHE_PRUNE_EMA", 0.5)
    prune_only_on_chunk_reduction: bool = _env_bool(
        "FHE_PRUNE_ONLY_ON_CHUNK_REDUCTION", 1)
    # Server optimizer; preserve the historical lowercase Adam rate as fallback.
    adam_lr: float = field(default_factory=lambda: _env_float(
        "FHE_ADAM_LR", os.getenv("adam_lr", "0.05")))
    optimizer: str = field(default_factory=lambda: os.getenv("FHE_OPTIMIZER", "adam").lower())
    optimizer_lr: float | None = field(default_factory=lambda: (
        float(os.environ["FHE_OPTIMIZER_LR"]) if "FHE_OPTIMIZER_LR" in os.environ else None))
    momentum: float = field(default_factory=lambda: _env_float("FHE_MOMENTUM", 0.9))
    rmsprop_decay: float = field(default_factory=lambda: _env_float("FHE_RMSPROP_DECAY", 0.9))
    adam_beta1: float = field(default_factory=lambda: _env_float("FHE_ADAM_BETA1", 0.9))
    adam_beta2: float = field(default_factory=lambda: _env_float("FHE_ADAM_BETA2", 0.999))
    adam_eps: float = field(default_factory=lambda: _env_float("FHE_OPTIMIZER_EPS", 1e-8))

    r2_enabled: bool = field(default_factory=lambda: _env_bool("FHE_R2_ENABLED", False))
    r2_target: float | None = field(default_factory=lambda: (
        float(os.environ["FHE_R2_TARGET"]) if "FHE_R2_TARGET" in os.environ else None))
    r2_interval: int = field(default_factory=lambda: _env_int("FHE_R2_INTERVAL", 1))
    r2_patience: int = field(default_factory=lambda: _env_int("FHE_R2_PATIENCE", 1))
    stop_criterion: str = field(default_factory=lambda: os.getenv("FHE_STOP_CRITERION", "either").lower())

    @property
    def sample_capacity(self):
        """Real samples per ciphertext: two per slot with complex CKKS slots."""
        return self.chunk_size * (2 if self.ckks_complex else 1)

    def __post_init__(self):
        if self.worker_backend not in ("openfhe", "fideslib"):
            raise ValueError("FHE_WORKER_BACKEND must be openfhe or fideslib")
        if self.worker_backend == "fideslib" and (self.chunk_size <= 0 or self.chunk_size & (self.chunk_size - 1)):
            raise ValueError("FIDESLIB requires a power-of-two FHE_CHUNK_SIZE")
        if self.data_split not in ("chronological", "random"):
            raise ValueError("FHE_DATA_SPLIT must be chronological or random")
        if self.dataset != "h8":
            raise ValueError("FHE_DATASET currently supports only 'h8'")
        if self.training_mode not in ("linear", "nn"):
            raise ValueError("FHE_TRAINING_MODE must be linear or nn")
        if self.nn_epochs <= 0:
            raise ValueError("FHE_NN_EPOCHS must be a positive integer")
        if not np.isfinite(self.nn_learning_rate) or self.nn_learning_rate <= 0:
            raise ValueError("FHE_NN_LEARNING_RATE must be finite and positive")
        if self.nn_batch_size < 0 or self.nn_batch_size > self.sample_capacity:
            raise ValueError("FHE_NN_BATCH_SIZE must be 0 or no larger than FHE_CHUNK_SIZE")
        if self.nn_dataset_residency not in ("full", "windowed", "streaming"):
            raise ValueError("FHE_NN_DATASET_RESIDENCY must be full, windowed, or streaming")
        if self.nn_window_batches < 1:
            raise ValueError("FHE_NN_WINDOW_BATCHES must be positive")
        if self.nn_gpu_contexts < 1:
            raise ValueError("FHE_NN_GPU_CONTEXTS must be positive")
        if self.nn_export_limbs < 0:
            raise ValueError("FHE_NN_EXPORT_LIMBS must be 0 (full export) or positive")
        if self.nn_activation_transport not in ("native_protocol", "archive"):
            raise ValueError("FHE_NN_ACTIVATION_TRANSPORT must be native_protocol or archive")
        if self.optimizer not in ("adam", "gd", "momentum", "nesterov", "adagrad", "rmsprop"):
            raise ValueError("FHE_OPTIMIZER must be adam, gd, momentum, nesterov, adagrad, or rmsprop")
        for name, value in (("FHE_LR", self.lr), ("FHE_ADAM_LR", self.adam_lr),
                            ("FHE_OPTIMIZER_EPS", self.adam_eps),
                            ("FHE_CONVERGENCE_TOLERANCE", self.convergence_tolerance)):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.optimizer_lr is not None and (not np.isfinite(self.optimizer_lr) or self.optimizer_lr <= 0):
            raise ValueError("FHE_OPTIMIZER_LR must be finite and positive")
        for name, value in (("FHE_MOMENTUM", self.momentum), ("FHE_RMSPROP_DECAY", self.rmsprop_decay),
                            ("FHE_ADAM_BETA1", self.adam_beta1), ("FHE_ADAM_BETA2", self.adam_beta2)):
            if not np.isfinite(value) or not 0 <= value < 1:
                raise ValueError(f"{name} must be in [0, 1)")
        for name, value in (("FHE_MAX_ROUNDS", self.max_rounds),
                            ("FHE_CONVERGENCE_PATIENCE", self.convergence_patience),
                            ("FHE_R2_INTERVAL", self.r2_interval), ("FHE_R2_PATIENCE", self.r2_patience)):
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.r2_target is not None and (not np.isfinite(self.r2_target) or self.r2_target > 1):
            raise ValueError("FHE_R2_TARGET must be finite and <= 1 (negative R² is valid)")
        if self.stop_criterion not in ("convergence", "r2", "either"):
            raise ValueError("FHE_STOP_CRITERION must be convergence, r2, or either")
        if self.stop_criterion == "r2" and self.r2_target is None:
            raise ValueError("FHE_STOP_CRITERION=r2 requires FHE_R2_TARGET")


CFG = Config()


def paired_gradients(cfg):
    """Whether the GPU reduce packs two gradient values per complex slot.

    Needs complex slots (the imaginary half is otherwise unused), the FIDES worker (it
    multiplies by i exactly, without a level) and block packing.
    """
    return (getattr(cfg, "nn_pair_gradients", False) and getattr(cfg, "ckks_complex", False)
            and getattr(cfg, "worker_backend", "openfhe") == "fideslib"
            and getattr(cfg, "nn_pack_block", 0) > 0)


# ============================================================
# DATA LOADING / PREPROCESSING
# ============================================================


def loadWeatherData(cfg=CFG, *, return_validation=False):
    """Load H8 watt data, derive grid import, engineer features, poly-expand.

    ``From Grid (W)`` is deliberately calculated as
    ``Consumption(W) - Production(W)`` instead of read from the input.  Both
    operands are then removed from X to prevent target leakage.  Any Wh grid
    column is also removed; it is an energy integration of the same signal and
    is linearly correlated with the desired watt target.

    Returns numpy arrays:
        X_train_poly, X_test_poly, y_train, y_test
    """
    # H8 headers use a space after each comma; trim it so columns such as
    # ``Production(W)`` have stable names rather than `` Production(W)``.
    df = pd.read_csv(cfg.csv_path, skipinitialspace=True)
    required = {"date", "Consumption(W)", "Production(W)"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            f"H8 input {cfg.csv_path!r} is missing required columns: "
            f"{', '.join(sorted(missing))}")

    timestamp = pd.to_datetime(df["date"], errors="coerce", utc=True)
    if timestamp.isna().any():
        raise ValueError("H8 column 'date' contains invalid timestamps")
    if timestamp.duplicated().any():
        raise ValueError("H8 contains duplicate timestamps")
    df = df.assign(date=timestamp).sort_values("date").reset_index(drop=True)
    timestamp = df["date"]
    df["Hour"] = timestamp.dt.hour
    df["Month"] = timestamp.dt.month
    df["DayOfWeek"] = timestamp.dt.dayofweek

    consumption = pd.to_numeric(df["Consumption(W)"], errors="coerce")
    production = pd.to_numeric(df["Production(W)"], errors="coerce")
    df[cfg.target_col] = consumption - production
    valid_target = np.isfinite(df[cfg.target_col])
    if not valid_target.any():
        raise ValueError("H8 target has no finite Consumption(W) - Production(W) values")
    df = df.loc[valid_target].copy()

    configured_drops = [c.strip() for c in cfg.feature_drop_cols.split(",") if c.strip()]
    cols_to_drop = ["date", cfg.target_col, *configured_drops]
    X = df.drop(columns=[c for c in cols_to_drop if c in df.columns])
    # Reject unexpected non-numeric columns rather than silently category-code
    # them, which makes preprocessing reproducible across independent runs.
    non_numeric = X.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric:
        raise ValueError(f"H8 feature columns must be numeric: {non_numeric}")
    y = df[cfg.target_col].to_numpy(dtype=float)

    ids = np.arange(len(y))
    if cfg.data_split == "random":
        ids = np.random.default_rng(42).permutation(ids)
    train, validation, test = np.split(ids, [int(.7 * len(ids)), int(.85 * len(ids))])
    if min(map(len, (train, validation, test))) == 0:
        raise ValueError("Dataset needs nonempty train/validation/test splits")
    imputer = SimpleImputer(strategy="mean", keep_empty_features=True)
    X_train = imputer.fit_transform(X.iloc[train])
    X_validation = imputer.transform(X.iloc[validation])
    X_test = imputer.transform(X.iloc[test])
    y_train, y_validation, y_test = y[train], y[validation], y[test]
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    poly = PolynomialFeatures(degree=cfg.poly_degree, include_bias=False)
    X_train_poly = poly.fit_transform(X_train_scaled)
    X_validation_poly = poly.transform(scaler.transform(X_validation))
    X_test_poly = poly.transform(scaler.transform(X_test))

    print(f"[data] rows: train={len(X_train_poly)}, test={len(X_test_poly)}, "
          f"features: {X_train.shape[1]} raw -> {X_train_poly.shape[1]} poly")
    result = (X_train_poly, X_test_poly, y_train, y_test)
    return (*result, X_validation_poly, y_validation) if return_validation else result


def normalize_for_training(X_train_poly, X_test_poly, y_train, y_test):
    """Standardize the poly features (interaction/square terms are NOT
    standard-normal after expansion) and the target. GD under CKKS
    needs well-conditioned data.

    Returns (Xn_train, Xn_test, yn_train, stats).
    """
    x_mean = X_train_poly.mean(axis=0)
    x_std = X_train_poly.std(axis=0)
    x_std[x_std == 0] = 1.0
    y_mean = float(y_train.mean())
    y_std = float(y_train.std()) or 1.0

    Xn_train = (X_train_poly - x_mean) / x_std
    Xn_test = (X_test_poly - x_mean) / x_std
    yn_train = (y_train - y_mean) / y_std

    stats = {
        "x_mean": x_mean, "x_std": x_std,
        "y_mean": y_mean, "y_std": y_std,
        "n": len(Xn_train),
        "y_test": y_test,
    }
    return Xn_train, Xn_test, yn_train, stats


# ============================================================
# FHE HELPERS
# ============================================================


def encrypt_fresh(cc, pubkey, value_list):
    """Encrypt a plaintext vector as a brand-new ciphertext at full depth."""
    pt = cc.MakeCKKSPackedPlaintext(value_list)
    return cc.Encrypt(pubkey, pt)


def compute_chunk_gradient(cc, ctX_feats, ctY, w_cts, b_ct, chunk_n, chunk_size,
                           encrypt_weights=True, reduce=True):
    """Encrypted gradient of MSE for one chunk of rows.

    ctX_feats : list of D ciphertexts — feature j across the chunk's rows
    ctY       : ciphertext of targets
    w_cts     : list of D weight ciphertexts (scalar broadcast in slots)
    b_ct      : bias ciphertext
    encrypt_weights=False accepts float weights and bias instead.

    Returns (grad_w_list[D], grad_b), each a ciphertext whose slot 0
    holds the summed gradient contribution. With reduce=False the slot sums
    are left out: EvalSum is linear, so callers add the chunks first and run
    reduce_gradient once per round.
    """
    # pred = b + sum_j w_j * x_j
    if encrypt_weights:
        pred = b_ct
        for ctX, w_ct in zip(ctX_feats, w_cts):
            pred = cc.EvalAdd(pred, cc.EvalMult(w_ct, ctX))
    else:
        pred = cc.EvalMult(ctX_feats[0], float(w_cts[0]))
        for ctX, weight in zip(ctX_feats[1:], w_cts[1:]):
            pred = cc.EvalAdd(pred, cc.EvalMult(ctX, float(weight)))
        pred = cc.EvalAdd(pred, float(b_ct))

    error = cc.EvalSub(pred, ctY)

    # Zero out padding slots so the broadcast bias does not contribute
    # to the bias gradient there in either model mode.
    mask = [1.0] * chunk_n + [0.0] * (chunk_size - chunk_n)
    error = cc.EvalMult(error, cc.MakeCKKSPackedPlaintext(mask))

    grad_w = [cc.EvalMult(error, ctX) for ctX in ctX_feats]
    if not reduce:
        return grad_w, error
    return reduce_gradient(cc, grad_w, error, chunk_size)


def reduce_gradient(cc, grad_w, grad_b, chunk_size):
    """Slot-sum unreduced gradient totals from compute_chunk_gradient(reduce=False)."""
    return [cc.EvalSum(value, chunk_size) for value in grad_w], cc.EvalSum(grad_b, chunk_size)


# ============================================================
# BUCKET PATH HELPERS — single source of truth for layout.
# ============================================================


def bundle_prefix(cfg):
    return f"{getattr(cfg, 'nn_bundle_run_id', None) or cfg.run_id}/bundle"


def data_prefix(cfg, data_version, worker_id):
    return f"{cfg.data_run_id or cfg.run_id}/data_v{data_version}/worker_{worker_id}"


def round_prefix(cfg, round_idx):
    return f"{cfg.run_id}/round_{round_idx}"


def manifest_key(cfg):
    return f"{cfg.run_id}/prune/manifest.json"
