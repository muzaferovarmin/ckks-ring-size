"""Exercise the real encrypted training path without starting a Ray cluster."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from heferl.fhe_common import Config
from heferl.storage import (
    get_fs, serialize_ciphertext_batch, load_ciphertext_batch,
)
from heferl.fhe_prune import RepackPruner
from heferl.fhe_server import (
    setup_crypto_context, serialize_public_bundle, init_model,
    AdamState, aggregate_worker_gradients, run_round, make_optimizer,
)


class BatchedTrainingTests(unittest.TestCase):
    def test_encrypted_rounds_match_plaintext_and_repacked_data(self):
        self.check_rounds(encrypt_weights=True)

    def test_plaintext_weights_match_plaintext_and_repacked_data(self):
        self.check_rounds(encrypt_weights=False)

    def test_gd_encrypted_rounds(self):
        self.check_rounds(encrypt_weights=True, optimizer="gd")

    def test_nesterov_encrypted_rounds(self):
        self.check_rounds(encrypt_weights=True, optimizer="nesterov")

    def test_nesterov_plaintext_weight_rounds(self):
        self.check_rounds(encrypt_weights=False, optimizer="nesterov")

    def check_rounds(self, encrypt_weights, optimizer="adam"):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {
            "FHE_STORAGE_BACKEND": "local", "FHE_DATA_DIR": root,
            "OMP_NUM_THREADS": "1",
        }):
            cfg = Config(chunk_size=4, ring_dim=8192, num_workers=3,
                         encrypt_weights=encrypt_weights, optimizer=optimizer, optimizer_lr=.01)
            fs = get_fs()
            cc, keys = setup_crypto_context(cfg)
            serialize_public_bundle(cc, keys, fs, cfg)
            X = np.array([[.1, .2], [.3, -.1], [-.2, .4], [.2, .3], [-.1, -.2]])
            y = np.array([.3, -.1, .2, .4, -.2])
            pruner = RepackPruner(cfg, fs, cc, keys.publicKey, X, y)
            pruner.distribute()
            weights, bias = init_model(cc, keys, cfg, 2)
            adam = make_optimizer(cfg, 2)
            reference = make_optimizer(cfg, 2)
            expected_w, expected_b = np.zeros(2), 0.
            # The child has only public material. Use the actual actor class
            # directly so this test doesn't require Ray services or resources.
            script = '''
import json, sys
from pathlib import Path
from heferl.fhe_common import Config
import heferl.fhe_worker as fhe_worker
fhe_worker.CFG = Config(chunk_size=4, ring_dim=8192, num_workers=3)
fhe_worker.CFG.encrypt_weights = sys.argv[3] == "1"
worker = fhe_worker.FHEWorker.__ray_metadata__.modified_class(int(sys.argv[2]), fhe_worker.CFG)
for line in sys.stdin:
    idx = int(line)
    results = worker.compute_round(idx)
    Path(sys.argv[1]).write_text(json.dumps(results))
    print("ROUND_DONE", flush=True)
'''
            result_paths = [Path(root) / f'results_{i}.json' for i in range(3)]
            children = [subprocess.Popen(
                [sys.executable, '-u', '-c', script, str(result_paths[i]), str(i), str(int(encrypt_weights))],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True) for i in range(3)]
            try:
                for idx in range(2):
                    if idx:
                        # Repacking leaves two workers idle and forces the
                        # persistent workers to reload the new data version.
                        pruner.active = np.array([0, 2, 4])
                        pruner.distribute()
                    Xa, ya = pruner.surviving_arrays()
                    eval_w, eval_b = (reference.evaluation_point(expected_w, expected_b)
                                      if hasattr(reference, "evaluation_point")
                                      else (expected_w, expected_b))
                    error = Xa @ eval_w + eval_b - ya
                    expected_w, expected_b = reference.step(
                        expected_w, expected_b, Xa.T @ error / len(ya), error.mean())

                    def compute_all(_futures):
                        for child in children:
                            child.stdin.write(f'{idx}\n')
                            child.stdin.flush()
                        results = []
                        for child, result_path in zip(children, result_paths):
                            output = []
                            for line in child.stdout:
                                if line.strip() == 'ROUND_DONE':
                                    results.append(json.loads(result_path.read_text()))
                                    break
                                output.append(line)
                            else:
                                self.fail('Worker exited: ' + ''.join(output))
                        return results

                    workers = [SimpleNamespace(compute_round=SimpleNamespace(remote=lambda r: r))]
                    with patch('heferl.fhe_server.ray.get', side_effect=compute_all):
                        weights, bias, actual_w, actual_b, _, _ = run_round(
                            cc, keys, fs, weights, bias, cfg, len(ya), idx, workers, adam)
                    np.testing.assert_allclose(actual_w, expected_w, atol=2e-4, rtol=0)
                    self.assertAlmostEqual(actual_b, expected_b, delta=2e-4)
                    artifacts = list((Path(root) / cfg.bucket / cfg.run_id / f'round_{idx}').iterdir())
                    self.assertEqual(len(artifacts), 3 if idx == 0 else 2)
                    model_path = next(p for p in artifacts if p.stem == 'model')
                    self.assertEqual(model_path.suffix, '.zip' if encrypt_weights else '.json')
                    self.assertTrue(all(p.suffix == '.zip' for p in artifacts if p != model_path))
                    if not encrypt_weights:
                        self.assertTrue(all(isinstance(w, float) for w in weights))
                        self.assertIsInstance(bias, float)
            finally:
                for child in children:
                    child.stdin.close()
                    try:
                        child.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
                    child.stdout.close()
            for child in children:
                self.assertEqual(child.returncode, 0)

    def test_invalid_or_missing_batch_aborts_aggregation(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {
            'FHE_STORAGE_BACKEND': 'local', 'FHE_DATA_DIR': root,
        }):
            fs = get_fs()
            cfg = Config(chunk_size=4, ring_dim=8192)
            cc, keys = setup_crypto_context(cfg)
            weights, bias = init_model(cc, keys, cfg, 2)
            key = f'{cfg.run_id}/round_0/grad_worker_0.zip'
            serialize_ciphertext_batch(fs, weights, bias, cfg.bucket, key)
            with self.assertRaises(ValueError):
                load_ciphertext_batch(fs, cfg.bucket, key, 3)
            with self.assertRaises(FileNotFoundError):
                aggregate_worker_gradients(cc, fs, cfg, 0, [
                    {'worker_id': 0, 'chunks_used': 1},
                    {'worker_id': 1, 'chunks_used': 1},
                ], 2)
            with self.assertRaises(RuntimeError):
                aggregate_worker_gradients(cc, fs, cfg, 0, [
                    {'worker_id': 0, 'chunks_used': 0},
                ], 2)


if __name__ == '__main__':
    unittest.main()
