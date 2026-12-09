"""Adapter checks without CUDA or an OpenFHE installation."""
import functools
import gc
import io
import operator
import os
import json
from pathlib import Path
import shlex
import tempfile
import types
import unittest
from unittest.mock import patch

from heferl.fides_backend import accumulate_rotations, FidesContext, GPUCiphertext, serialize_to_file, worker_context, worker_options, gpu_actor, check_gpu_capacity


class ProtocolProcess:
    """Small protocol peer: arithmetic lives here, separate from the adapter."""
    def __init__(self, argv, **kwargs):
        self.stdin = io.StringIO()
        self.stdout = types.SimpleNamespace(readline=self.readline, close=lambda: None)
        self.reply = "OK fake CUDA device\n"
        self.values, self.counter, self.commands = {}, 0, []
        self.killed = False
        self.argv = argv
        self.bundle_names = sorted(p.name for p in Path(argv[1]).iterdir())

    def poll(self):
        return 1 if self.killed else None

    def kill(self):
        self.killed = True

    def wait(self, **kwargs):
        self.killed = True

    def readline(self):
        if self.reply is not None:
            reply, self.reply = self.reply, None
            return reply
        line = self.stdin.getvalue()
        self.stdin.seek(0)
        self.stdin.truncate()
        op, *args = shlex.split(line)
        self.commands.append(op)
        if op == "load":
            value = json.loads(Path(args[0]).read_text())
        elif op == "save":
            Path(args[1]).write_text(json.dumps(self.values[int(args[0])]))
            return "OK\n"
        elif op == "drop":
            self.values.pop(int(args[0]), None)
            return "OK\n"
        elif op in ("nn_affine", "nn_propagate"):
            count, width = int(args[0]), int(args[1])
            inputs = [self.values[int(h)] for h in args[2:2 + count]]
            features, units = (count, width) if op == "nn_affine" else (width, count)
            numbers = [float(x) for x in args[2 + count:]]
            weight = lambda f, u: numbers[f * units + u]
            bias = numbers[features * units:]
            # Same left fold as worker.cpp, so results match the per-weight path bit for bit.
            fold = lambda terms: functools.reduce(operator.add, terms)
            if op == "nn_affine":
                outputs = [[fold([inputs[f][i] * weight(f, u) for f in range(features)]) + bias[u]
                            for i in range(len(inputs[0]))] for u in range(units)]
            else:
                outputs = [[fold([inputs[u][i] * weight(f, u) for u in range(units)])
                            for i in range(len(inputs[0]))] for f in range(features)]
            handles = []
            for output in outputs:
                self.counter += 1
                self.values[self.counter] = output
                handles.append(str(self.counter))
            return "OK " + " ".join(handles) + "\n"
        elif op == "sum":
            value = [sum(self.values[int(args[0])])] * 4
        else:
            left = self.values[int(args[0])]
            if op == "multplain":
                right = [float(x) for x in args[2:]]
            elif op.endswith("scalar"):
                right = [float(args[1])] * len(left)
            else:
                right = self.values[int(args[1])]
            if op.startswith("add"):
                value = [a + b for a, b in zip(left, right)]
            elif op.startswith("sub"):
                value = [a - b for a, b in zip(left, right)]
            else:
                value = [a * b for a, b in zip(left, right)]
        self.counter += 1
        self.values[self.counter] = value
        return f"OK {self.counter}\n"


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.public_serializations = []
        def serialize(path, obj, mode):
            self.public_serializations.append(Path(path).name)
            Path(path).write_text(json.dumps(obj if isinstance(obj, list) else "public"))
            return True
        self.cpu = types.SimpleNamespace(
            SerializeEvalMultKey=serialize_key, SerializeEvalAutomorphismKey=serialize_key)
        openfhe = types.SimpleNamespace(BINARY="binary", SerializeToFile=serialize)
        self.patches = [
            patch.dict("sys.modules", openfhe=openfhe),
            patch("heferl.fides_backend.shutil.which", return_value="fake-worker"),
            patch("heferl.fides_backend.subprocess.Popen", side_effect=ProtocolProcess),
            patch("heferl.fides_backend.select.select", side_effect=lambda pipes, *args: (pipes, [], [])),
        ]
        for mock in self.patches:
            mock.start()
        self.gpu = FidesContext(self.cpu, object(), 4)

    def tearDown(self):
        self.gpu.close()
        for mock in reversed(self.patches):
            mock.stop()

    def test_residency_arithmetic_export_and_release(self):
        x = self.gpu.prepare([1., 2., 3., 4.])
        y = self.gpu.prepare([2., 3., 4., 5.])
        prediction = self.gpu.EvalAdd(self.gpu.EvalMult(x, .5), .25)
        error = self.gpu.EvalSub(prediction, y)
        masked = self.gpu.EvalMult(error, self.gpu.MakeCKKSPackedPlaintext([1., 1., 1., 0.]))
        gradient = self.gpu.EvalSum(self.gpu.EvalMult(masked, x), 4)
        with tempfile.TemporaryDirectory(prefix='path with spaces ') as root:
            path = str(Path(root) / 'gradient "quoted".bin') if os.name != "nt" else str(Path(root) / "gradient.bin")
            self.assertTrue(serialize_to_file(path, gradient, "binary"))
            self.assertEqual(json.loads(Path(path).read_text()), [-11.5] * 4)
        self.assertEqual(self.gpu.process.commands.count("load"), 2)
        handle = gradient.handle
        del gradient
        gc.collect()
        self.gpu.flush_drops()  # finalizers only queue the release
        self.assertNotIn(handle, self.gpu.process.values)
        self.assertEqual(self.gpu.process.bundle_names,
                         ["cc.bin", "evalautomorphism.bin", "evalmult.bin", "pubkey.bin"])

    def test_layer_ops_use_one_request_and_match_per_weight_path(self):
        from heferl.neural_network import FHEWorkerAdapter
        adapter = FHEWorkerAdapter(self.gpu)
        x = [self.gpu.prepare([1., 2., 3., 4.]), self.gpu.prepare([-1., 0., .5, 2.])]
        weights, bias = [[.5, -1., 2.], [.25, 3., -.5]], [.1, .2, .3]
        commands = len(self.gpu.process.commands)
        outputs = adapter.affine(x, weights, bias)
        deltas = adapter.propagate(outputs, weights)
        self.assertEqual(self.gpu.process.commands[commands:], ["nn_affine", "nn_propagate"])
        values = lambda cts: [json.loads(self.gpu.export(ct)) for ct in cts]
        native_out, native_delta = values(outputs), values(deltas)
        # The per-weight path must give the same numbers.
        saved = {name: getattr(FidesContext, name) for name in ("nn_affine_ct", "nn_propagate_ct")}
        try:
            for name in saved:  # no native ciphertext-weight ops: the generic per-weight loop runs
                delattr(FidesContext, name)
            with patch("heferl.neural_network._plain", return_value=False):
                outputs = adapter.affine(x, weights, bias)
                self.assertEqual(values(outputs), native_out)
                self.assertEqual(values(adapter.propagate(outputs, weights)), native_delta)
        finally:
            for name, function in saved.items():
                setattr(FidesContext, name, function)
        # Unit 0 is .5 * x1 + .25 * x2 + .1.
        for got, want in zip(native_out[0], [.35, 1.1, 1.725, 2.6]):
            self.assertAlmostEqual(got, want)

    def test_accumulate_flag_and_rotation_keys(self):
        self.assertEqual(self.gpu.process.argv[2:], ["4"])
        gpu = FidesContext(self.cpu, object(), 4, accumulate=True)
        try:
            self.assertEqual(gpu.process.argv[2:], ["4", "accumulate"])
        finally:
            gpu.close()
        gpu = FidesContext(self.cpu, object(), 4, accumulate=True, lazy_relin=True)
        try:
            self.assertEqual(gpu.process.argv[2:], ["4", "accumulate", "lazy"])
        finally:
            gpu.close()
        # FIDESlib::CKKS::GetAccumulateRotationIndices(4, 1, 8192), worked out by hand.
        self.assertEqual(accumulate_rotations(8192), [
            1, 2, 3, 4, 8, 12, 16, 32, 48, 64, 128, 192, 256, 512, 768, 1024, 2048, 3072, 4096])
        self.assertEqual(accumulate_rotations(4), [1, 2, 3])

    def test_failure_and_context_validation(self):
        x = self.gpu.prepare([1., 2., 3., 4.])
        with self.assertRaisesRegex(ValueError, "chunk_size"):
            self.gpu.EvalSum(x, 2)
        other = object.__new__(FidesContext)
        with self.assertRaisesRegex(ValueError, "another"):
            other.prepare(x)
        self.gpu.process.reply = "ERR incompatible parameters\n"
        with self.assertRaisesRegex(RuntimeError, "incompatible parameters"):
            self.gpu.EvalAdd(x, 1.)
        with patch("heferl.fides_backend.select.select", return_value=([], [], [])):
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                self.gpu._response()
        self.assertTrue(self.gpu.process.killed)

    def test_backend_selection(self):
        cfg = types.SimpleNamespace(worker_backend="openfhe")
        self.assertEqual(worker_options(cfg), {})
        self.assertIs(worker_context(self.cpu, None, cfg), self.cpu)
        cfg.worker_backend = "fideslib"
        self.assertEqual(worker_options(cfg), {"num_gpus": 1})
        cfg.num_workers = 2
        ray = types.SimpleNamespace(cluster_resources=lambda: {"GPU": 1})
        with self.assertRaisesRegex(RuntimeError, "needs 2"):
            check_gpu_capacity(ray, cfg)
        ray.cluster_resources = lambda: {"GPU": 2}
        check_gpu_capacity(ray, cfg)
        actor = types.SimpleNamespace(options=lambda **kw: kw)
        self.assertEqual(gpu_actor(actor, cfg), {"num_gpus": 1})
        cfg.worker_backend = "openfhe"
        self.assertIs(gpu_actor(actor, cfg), actor)


def serialize_key(path, mode):
    Path(path).write_text("public evaluation key")
    return True


if __name__ == "__main__":
    unittest.main()
