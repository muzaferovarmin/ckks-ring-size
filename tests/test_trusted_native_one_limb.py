"""Native trusted child with one-limb ciphertexts, as sent by the GPU's save_reduced.

Needs the built helper: FHE_NN_TRUSTED_EXECUTABLE=<heferl-trusted-reset>.
"""
import os

import numpy as np
import openfhe as o
import pytest

from heferl.neural_network import FHETrustedReset
from heferl.storage import deserialize_ciphertext_vector_bytes, serialize_ciphertext_vector_bytes
from heferl.trusted_reset import NativeTrustedReset

EXECUTABLE = os.getenv('FHE_NN_TRUSTED_EXECUTABLE')
pytestmark = pytest.mark.skipif(not EXECUTABLE, reason='native trusted helper not built')

VALUES = [1.5, -2.25, 0.125, 3.0]


def make(first_bits, scale_bits):
    p = o.CCParamsCKKSRNS()
    p.SetMultiplicativeDepth(3)
    p.SetScalingModSize(scale_bits)
    p.SetFirstModSize(first_bits)
    p.SetRingDim(1 << 12)
    p.SetBatchSize(8)
    p.SetSecurityLevel(o.SecurityLevel.HEStd_NotSet)
    cc = o.GenCryptoContext(p)
    for feature in (o.PKESchemeFeature.PKE, o.PKESchemeFeature.LEVELEDSHE):
        cc.Enable(feature)
    keys = cc.KeyGen()
    cc.EvalMultKeyGen(keys.secretKey)
    return cc, keys, FHETrustedReset(cc, keys.secretKey, keys.publicKey, 8)


def run(reset, ciphertexts):
    service = NativeTrustedReset(reset, EXECUTABLE, 1, threads=1)
    try:
        payload = serialize_ciphertext_vector_bytes(ciphertexts)
        return service.submit('tanh', payload, len(VALUES)).result(timeout=60)
    finally:
        service.close()


def test_native_child_decrypts_one_limb_ciphertext_and_matches_full():
    cc, keys, reset = make(60, 40)
    fresh = cc.Encrypt(keys.publicKey, cc.MakeCKKSPackedPlaintext(VALUES))
    product = cc.EvalMult(fresh, fresh)  # noise-scale degree 2 before reduction
    for ciphertext, expected in ((fresh, np.tanh(VALUES)), (product, np.tanh(np.square(VALUES)))):
        full = run(reset, [ciphertext])
        one = run(reset, [cc.Compress(ciphertext, 1)])
        actual = reset._decrypt(deserialize_ciphertext_vector_bytes(one['values'])[0], len(VALUES))
        assert actual == pytest.approx(expected, abs=1e-5)
        assert np.allclose(one['derivatives'], full['derivatives'], atol=1e-5)


def test_native_child_rejects_one_limb_ciphertext_without_headroom():
    # q0 of 30 bits against a 25-bit scale leaves 5 bits: below the 8-bit guard.
    cc, keys, reset = make(30, 25)
    one = cc.Compress(cc.Encrypt(keys.publicKey, cc.MakeCKKSPackedPlaintext(VALUES)), 1)
    with pytest.raises(RuntimeError, match='headroom'):
        run(reset, [one])


def test_native_child_zero_pool_outputs_decrypt_like_fresh_encryptions(monkeypatch):
    import time
    cc, keys, reset = make(60, 40)
    ciphertext = cc.Encrypt(keys.publicKey, cc.MakeCKKSPackedPlaintext(VALUES))
    payload = serialize_ciphertext_vector_bytes([ciphertext])
    monkeypatch.setenv('FHE_NN_TRUSTED_ZERO_POOL', '4')
    service = NativeTrustedReset(reset, EXECUTABLE, 1, threads=1)
    try:
        outputs = []
        for _ in range(6):  # the first request starts the pool; later ones consume zeros
            outputs.append(service.submit('tanh', payload, len(VALUES)).result(timeout=60))
            time.sleep(0.5)
    finally:
        service.close()
    blobs = [out['values'][0] for out in outputs]
    assert len(set(map(bytes, blobs))) == len(blobs)  # no zero ciphertext is reused
    for out in outputs:
        actual = reset._decrypt(deserialize_ciphertext_vector_bytes(out['values'])[0], len(VALUES))
        assert actual == pytest.approx(np.tanh(VALUES), abs=1e-5)
