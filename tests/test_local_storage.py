"""Run inside the development image: python -m unittest discover -s tests."""

import os
import tempfile
import subprocess
import sys
import unittest
import json
import zipfile
from pathlib import Path
from unittest.mock import patch

from openfhe import DeserializeCiphertext
from heferl.fhe_common import Config
from heferl.fhe_server import setup_crypto_context, serialize_public_bundle
from heferl.storage import (
    _gcs_fs, get_fs, put_json, get_json, save_chunks_to_bucket,
    deserialize_from_bucket,
)


class LocalStorageTests(unittest.TestCase):
    def test_native_vector_files_validate_and_cleanup(self):
        from heferl.storage import LocalFilesystem, ciphertext_vector_files
        with tempfile.TemporaryDirectory() as root:
            fs = LocalFilesystem(root)
            archive = Path(root) / 'vector.zip'
            with zipfile.ZipFile(archive, 'w') as target:
                target.writestr('meta.json', json.dumps({'version': 1, 'count': 1}))
                target.writestr('v_0.bin', b'native input')
            with patch('heferl.storage.DeserializeCiphertext') as deserialize:
                with ciphertext_vector_files(fs, '.', 'vector.zip', 1) as paths:
                    self.assertEqual(Path(paths[0]).read_bytes(), b'native input')
                self.assertFalse(Path(paths[0]).exists())
                deserialize.assert_not_called()
            with self.assertRaises(ValueError):
                with ciphertext_vector_files(fs, '.', 'vector.zip', 2):
                    self.fail('invalid metadata accepted')

    def test_local_round_trip(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {
            "FHE_STORAGE_BACKEND": "local", "FHE_DATA_DIR": root,
        }):
            fs = get_fs()
            put_json(fs, "one", "run/meta.json", {"worker": 1})
            put_json(fs, "two", "run/meta.json", {"worker": 2})
            self.assertEqual(get_json(fs, "one", "run/meta.json"), {"worker": 1})
            self.assertEqual(get_json(fs, "two", "run/meta.json"), {"worker": 2})

            cfg = Config(ring_dim=8192, chunk_size=4096)
            cc, keys = setup_crypto_context(cfg)
            serialize_public_bundle(cc, keys, fs, cfg)
            encrypted = cc.Encrypt(keys.publicKey, cc.MakeCKKSPackedPlaintext([1., 2.]))
            save_chunks_to_bucket(fs, cfg.bucket, "chunks", [
                {"x": [encrypted], "y": encrypted, "n": 2},
            ])
            # A separate worker process has no cached keys or secret key.
            subprocess.run([sys.executable, "-c", '''
from heferl.storage import *
from heferl.fhe_common import Config, bundle_prefix
cfg = Config(ring_dim=8192, chunk_size=4096)
fs = get_fs()
cc, _ = load_bundle_from_bucket(fs, cfg.bucket, bundle_prefix(cfg))
xs, ys, sizes, features = load_chunks_from_bucket(fs, cfg.bucket, "chunks")
assert (sizes, features) == ([2], 1)
result = cc.EvalSum(cc.EvalMult(xs[0][0], ys[0]), 2)
serialize_to_bucket(fs, result, cfg.bucket, "result.bin")
'''], check=True)
            result = deserialize_from_bucket(fs, DeserializeCiphertext, cfg.bucket, "result.bin")
            plaintext = cc.Decrypt(keys.secretKey, result)
            plaintext.SetLength(1)
            self.assertAlmostEqual(plaintext.GetRealPackedValue()[0], 5., places=2)

    def test_unknown_backend_fails(self):
        with patch.dict(os.environ, {"FHE_STORAGE_BACKEND": "typo"}):
            with self.assertRaises(ValueError):
                get_fs()

    def test_default_is_gcs(self):
        _gcs_fs.cache_clear()
        self.addCleanup(_gcs_fs.cache_clear)
        with patch.dict(os.environ, {}, clear=True), patch(
            "heferl.storage.gcsfs.GCSFileSystem"
        ) as factory:
            self.assertIs(get_fs(), factory.return_value)
            self.assertIs(get_fs(), factory.return_value)
            factory.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
