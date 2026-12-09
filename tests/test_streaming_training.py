"""Origin's verbose chunk stream must retain the production gradient semantics."""
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from heferl.fhe_common import Config
from heferl.fhe_prune import RepackPruner
from heferl.fhe_server import init_model, make_optimizer, run_round, setup_crypto_context, write_model
from heferl.fhe_worker import FHEWorker
from heferl.storage import get_fs


@pytest.mark.parametrize('encrypted', [False, True])
def test_streamed_first_round_and_archive_second_round(tmp_path, monkeypatch, capsys, encrypted):
    monkeypatch.setenv('FHE_STORAGE_BACKEND', 'local')
    monkeypatch.setenv('FHE_DATA_DIR', str(tmp_path))
    cfg = Config(chunk_size=4, num_workers=3, verbose=True, encrypt_weights=encrypted,
                 optimizer='gd', optimizer_lr=.05)
    X = np.array([[.1, .2], [.3, -.1], [-.2, .4], [.2, .3], [-.1, -.2]])
    y = np.array([.3, -.1, .2, .4, -.2])
    fs = get_fs()
    cc, keys = setup_crypto_context(cfg)
    cls = FHEWorker.__ray_metadata__.modified_class
    workers = [cls(i, cfg, public_bundle=(cc, keys.publicKey)) for i in range(cfg.num_workers)]
    weights, bias = init_model(cc, keys, cfg, 2)
    optimizer = make_optimizer(cfg, 2)
    reference = make_optimizer(cfg, 2)
    expected_w, expected_b = np.zeros(2), 0.
    try:
        write_model(weights, bias, fs, cfg, 0)
        for worker in workers:
            worker.begin_stream_round(0, 1, 2)
        actors = [SimpleNamespace(process_stream_chunk=SimpleNamespace(remote=w.process_stream_chunk))
                  for w in workers]
        pruner = RepackPruner(cfg, fs, cc, keys.publicKey, X, y)
        with patch('heferl.fhe_prune.ray.get', side_effect=lambda result: result):
            pruner.distribute(stream_workers=actors)
        reports = [worker.finish_stream_round() for worker in workers]
        assert [report['chunks_used'] for report in reports] == [1, 1, 0]
        for round_idx in range(2):
            error = X @ expected_w + expected_b - y
            expected_w, expected_b = reference.step(expected_w, expected_b, X.T @ error / len(y), error.mean())
            weights, bias, actual_w, actual_b, _, _ = run_round(
                cc, keys, fs, weights, bias, cfg, len(y), round_idx, workers, optimizer,
                precomputed_worker_results=reports if round_idx == 0 else None,
                dispatch=lambda method, *args: [getattr(w, method)(*args) for w in workers])
            np.testing.assert_allclose(actual_w, expected_w, atol=2e-4)
            assert actual_b == pytest.approx(expected_b, abs=2e-4)
        output = capsys.readouterr().out
        assert 'dispatching CKKS' in output
        assert 'downloaded; CKKS compute starting' in output
    finally:
        for worker in workers:
            worker.close()
