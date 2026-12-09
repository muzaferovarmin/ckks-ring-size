import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock
import numpy as np

from heferl.fhe_profile import PipelineProfiler, EncryptionSummary
from heferl.neural_network import FHENeuralNetwork, NetworkSpec, LayerSpec
from heferl.nn_benchmark import profile_encryption
from heferl.storage import LocalFilesystem, serialize_ciphertext_vector


class TestEncryptionProfiling(unittest.TestCase):
    def test_profiler_propagation(self):
        cfg = SimpleNamespace(chunk_size=4, ring_dim=8192,
                              compute_depth_per_round=4, depth_buffer=0,
                              scaling_mod_size=25)
        model = FHENeuralNetwork.create(NetworkSpec(2, (LayerSpec(1),)), cfg, seed=1)
        profiler = PipelineProfiler(True)
        model.profiler = profiler
        self.assertIs(model.profiler, profiler)
        self.assertIs(model.trusted_reset.profiler, profiler)

    def test_encrypt_inputs_fine_grained_events(self):
        cfg = SimpleNamespace(chunk_size=4, ring_dim=8192,
                              compute_depth_per_round=4, depth_buffer=0,
                              scaling_mod_size=25)
        model = FHENeuralNetwork.create(NetworkSpec(2, (LayerSpec(1),)), cfg, seed=1)
        profiler = PipelineProfiler(True)
        model.profiler = profiler

        X = np.array([[1.0, 2.0], [3.0, 4.0]])
        cts = model._encrypt_inputs(X, batch_index=2)
        self.assertEqual(len(cts), 2)

        steps = [e["step"] for e in profiler.events]
        self.assertIn("crypto_encode", steps)
        self.assertIn("crypto_encrypt", steps)

        encode_events = [e for e in profiler.events if e["step"] == "crypto_encode"]
        self.assertEqual(len(encode_events), 2)
        self.assertEqual(encode_events[0]["feature"], 0)
        self.assertEqual(encode_events[0]["batch"], 2)
        self.assertEqual(encode_events[0]["samples"], 2)
        self.assertEqual(encode_events[0]["slots"], 4)

        summary = profiler.summarize_encryption()
        self.assertEqual(summary.total_ciphertexts, 2)
        self.assertEqual(summary.total_samples, 4)
        self.assertGreater(summary.pure_encrypt_seconds, 0.0)
        self.assertGreater(summary.encode_seconds, 0.0)
        self.assertGreater(summary.throughput_ciphertexts_per_sec, 0.0)

    def test_summarize_encryption_calculation(self):
        profiler = PipelineProfiler(True)
        profiler.events = [
            {"scope": "server", "step": "crypto_encode", "seconds": 0.010, "samples": 100},
            {"scope": "server", "step": "crypto_encrypt", "seconds": 0.040, "samples": 100, "ciphertexts": 1},
            {"scope": "server", "step": "crypto_encode", "seconds": 0.010, "samples": 100},
            {"scope": "server", "step": "crypto_encrypt", "seconds": 0.060, "samples": 100, "ciphertexts": 1},
            {"scope": "server", "step": "nn_encrypt_serialize", "seconds": 0.005, "ciphertexts": 2},
            {"scope": "server", "step": "nn_encrypt_io", "seconds": 0.005, "bytes": 1048576},
        ]
        summary = profiler.summarize_encryption()
        self.assertEqual(summary.total_ciphertexts, 2)
        self.assertEqual(summary.total_samples, 200)
        self.assertAlmostEqual(summary.encode_seconds, 0.020, places=4)
        self.assertAlmostEqual(summary.pure_encrypt_seconds, 0.100, places=4)
        self.assertAlmostEqual(summary.serialize_seconds, 0.005, places=4)
        self.assertAlmostEqual(summary.io_seconds, 0.005, places=4)
        self.assertAlmostEqual(summary.total_wall_seconds, 0.130, places=4)
        self.assertAlmostEqual(summary.median_encrypt_ms, 50.0, places=2)
        self.assertAlmostEqual(summary.mean_encrypt_ms, 50.0, places=2)
        self.assertAlmostEqual(summary.min_encrypt_ms, 40.0, places=2)
        self.assertAlmostEqual(summary.max_encrypt_ms, 60.0, places=2)
        self.assertEqual(summary.total_bytes, 1048576)
        self.assertAlmostEqual(summary.throughput_mb_per_sec, 100.0, places=1)

    def test_events_have_common_timing_schema_and_critical_path(self):
        profiler = PipelineProfiler(True)
        with profiler.step("epoch", phase="epoch"):
            profiler.add("gpu_compute", 0.001, phase="gpu_compute", device="gpu")
        event = profiler.events[-1]
        self.assertEqual(event["phase"], "epoch")
        self.assertEqual(event["operation"], "epoch")
        self.assertLess(event["start_ns"], event["end_ns"])
        self.assertEqual(event["device"], "cpu")
        self.assertIn("process_id", event)
        self.assertIn("thread_id", event)
        summary = profiler.critical_path()
        self.assertGreater(summary["wall_ms"], 0)
        self.assertIn("epoch", summary["phases"])

    def test_storage_serialize_ciphertext_vector_profiles(self, tmp_path=None):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp_dir:
            fs = LocalFilesystem(tmp_dir)
            cfg = SimpleNamespace(chunk_size=4, ring_dim=8192,
                                  compute_depth_per_round=4, depth_buffer=0,
                                  scaling_mod_size=25)
            model = FHENeuralNetwork.create(NetworkSpec(1, (LayerSpec(1),)), cfg, seed=1)
            profiler = PipelineProfiler(True)
            cts = [model.trusted_reset.encrypt_vector([1.0, 2.0])]

            serialize_ciphertext_vector(fs, cts, "bucket", "vector.zip", profiler=profiler, batch_index=3)

            steps = [e["step"] for e in profiler.events]
            self.assertIn("nn_encrypt_serialize", steps)
            self.assertIn("nn_encrypt_io", steps)

            ser_event = [e for e in profiler.events if e["step"] == "nn_encrypt_serialize"][0]
            self.assertEqual(ser_event["ciphertexts"], 1)
            self.assertEqual(ser_event["batch"], 3)

            io_event = [e for e in profiler.events if e["step"] == "nn_encrypt_io"][0]
            self.assertEqual(io_event["batch"], 3)
            self.assertGreater(io_event["bytes"], 0)

    def test_profile_encryption_benchmark_run(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_file = Path(tmp_dir) / "profile.json"
            crypto_override = dict(ring_dim=16384, slots=1024, depth=2,
                                   scaling_mod_size=30, first_mod_size=35)
            stats = profile_encryption(crypto_override=crypto_override, num_ciphertexts=2, output=out_file)
            self.assertEqual(stats["num_ciphertexts"], 2)
            self.assertEqual(stats["crypto"]["slots"], 1024)
            self.assertIn("encode_ms", stats)
            self.assertIn("encrypt_ms", stats)
            self.assertIn("serialize_ms", stats)
            self.assertIn("throughput", stats)
            self.assertTrue(out_file.exists())


if __name__ == "__main__":
    unittest.main()

