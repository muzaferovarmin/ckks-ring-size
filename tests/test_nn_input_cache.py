import stat
from types import SimpleNamespace

import numpy as np

from heferl.fhe_common import Config
from heferl.fhe_profile import PipelineProfiler
from heferl.fhe_server import cached_crypto_context, encrypt_nn_inputs
from heferl.storage import LocalFilesystem


def config(tmp_path, **changes):
    return Config(**dict(dict(
        ring_dim=8192, chunk_size=8, compute_depth_per_round=1, depth_buffer=0,
        scaling_mod_size=26, first_mod_size=30, worker_backend='openfhe', training_mode='nn',
        run_id='run', bucket='bucket', nn_input_cache=True,
        nn_key_cache=str(tmp_path / 'keys')), **changes))


class Model:
    def __init__(self, cc, keys):
        self.cc, self.keys, self.calls = cc, keys, 0
        self.trusted_reset = SimpleNamespace(public_key=keys.publicKey)

    def _encrypt_inputs(self, X, batch_index=None):
        self.calls += 1
        return [self.cc.Encrypt(self.keys.publicKey, self.cc.MakeCKKSPackedPlaintext(column.tolist()))
                for column in X.T]


def test_keys_are_reused_and_private(tmp_path):
    cfg = config(tmp_path)
    cc, keys = cached_crypto_context(cfg)
    ciphertext = cc.Encrypt(keys.publicKey, cc.MakeCKKSPackedPlaintext([1.5, -2.0]))
    cc2, keys2 = cached_crypto_context(cfg)
    assert keys2.publicKey.GetKeyTag() == keys.publicKey.GetKeyTag()
    plain = cc2.Decrypt(keys2.secretKey, ciphertext)
    plain.SetLength(2)
    assert np.allclose(plain.GetRealPackedValue(), [1.5, -2.0], atol=1e-3)
    (root,) = (tmp_path / 'keys').iterdir()
    assert stat.S_IMODE(root.stat().st_mode) == 0o700
    assert stat.S_IMODE((root / 'secret.key').stat().st_mode) == 0o600
    # Different parameters must not share keys.
    cached_crypto_context(config(tmp_path, scaling_mod_size=25))
    assert len(list((tmp_path / 'keys').iterdir())) == 2


def test_inputs_are_encrypted_once_per_dataset(tmp_path):
    cfg = config(tmp_path)
    model = Model(*cached_crypto_context(cfg))
    fs = LocalFilesystem(tmp_path / 'data')
    X, y = np.arange(40, dtype=float).reshape(20, 2) / 40, np.zeros((20, 1))
    run = lambda X: encrypt_nn_inputs(model, X, y, cfg, fs, PipelineProfiler(True),
                                      lambda *a: None, batch_size=8)
    first = run(X)
    assert model.calls == 3 and [(s, e) for _, s, e in first] == [(0, 8), (8, 16), (16, 20)]
    assert run(X) == first and model.calls == 3
    run(X + 1)  # different data gets its own cache entry
    assert model.calls == 6


def test_cache_off_keeps_per_run_inputs(tmp_path):
    cfg = config(tmp_path, nn_input_cache=False)
    model = Model(*cached_crypto_context(cfg))
    fs = LocalFilesystem(tmp_path / 'data')
    X, y = np.ones((4, 2)), np.zeros((4, 1))
    keys = [key for key, _, _ in encrypt_nn_inputs(model, X, y, cfg, fs, PipelineProfiler(True),
                                                    lambda *a: None, batch_size=8)]
    assert keys == ['run/nn/input/batch_0.zip'] and not (tmp_path / 'keys').exists()
