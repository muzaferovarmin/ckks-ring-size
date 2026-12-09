"""Native trusted output resets agree with the Python service for every loss.

The parity tests need the built helper: FHE_NN_TRUSTED_EXECUTABLE=<heferl-trusted-reset>.
"""
import os
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import openfhe as o
import pytest

from heferl.fhe_profile import PipelineProfiler
from heferl.neural_network import FHETrustedReset, encode_targets, loss_denominator
from heferl.storage import deserialize_ciphertext_vector_bytes, serialize_ciphertext_vector_bytes
from heferl.trusted_reset import NativeTrustedReset, PythonTrustedReset, output_operation

EXECUTABLE = os.getenv('FHE_NN_TRUSTED_EXECUTABLE')
native = pytest.mark.skipif(not EXECUTABLE, reason='native trusted helper not built')
SAMPLES = 5


def make():
    p = o.CCParamsCKKSRNS()
    p.SetMultiplicativeDepth(3)
    p.SetScalingModSize(40)
    p.SetFirstModSize(60)
    p.SetRingDim(1 << 12)
    p.SetBatchSize(8)
    p.SetSecurityLevel(o.SecurityLevel.HEStd_NotSet)
    cc = o.GenCryptoContext(p)
    for feature in (o.PKESchemeFeature.PKE, o.PKESchemeFeature.LEVELEDSHE):
        cc.Enable(feature)
    keys = cc.KeyGen()
    cc.EvalMultKeyGen(keys.secretKey)
    return FHETrustedReset(cc, keys.secretKey, keys.publicKey, 8)


def submit(service, operation, payload, aux=None, denominator=1.0):
    return service.submit(operation, payload, SAMPLES, aux, denominator).result(timeout=60)


@native
@pytest.mark.parametrize('loss, units, processes', [
    ('mse', 2, 2), ('softmax_xent', 3, 1), ('softmax_xent', 3, 3), ('sigmoid_xent', 1, 1)])
def test_native_output_reset_matches_python(loss, units, processes):
    reset = make()
    rng = np.random.default_rng(4)
    logits = rng.normal(scale=2, size=(SAMPLES, units))
    labels = [0, 1, 2, 1, 0] if loss == 'softmax_xent' else [0, 1, 1, 0, 1]
    targets = rng.normal(size=(SAMPLES, units)) if loss == 'mse' else encode_targets(labels, loss, max(units, 2))
    denominator = loss_denominator(loss, 12, units)
    payload = serialize_ciphertext_vector_bytes([reset.encrypt_vector(column) for column in logits.T])
    expected = submit(PythonTrustedReset(reset, PipelineProfiler(False)), output_operation(loss),
                      payload, targets.T, denominator)
    service = NativeTrustedReset(reset, EXECUTABLE, processes, threads=1)
    try:
        actual = submit(service, output_operation(loss), payload, targets.T, denominator)
    finally:
        service.close()
    decode = lambda result: np.array([reset._decrypt(ct, SAMPLES) for ct in
                                      deserialize_ciphertext_vector_bytes(result['values'])])
    assert actual['loss'] == pytest.approx(expected['loss'], abs=1e-5)
    np.testing.assert_allclose(decode(actual), decode(expected), atol=1e-5)
    assert actual['derivatives'] is None


@native
def test_native_activation_reset_is_unchanged_by_output_restructure():
    reset = make()
    values = np.array([[-1.5, -.25, 0., .5, 2.], [.1, .2, -.3, .4, -.5]])
    payload = serialize_ciphertext_vector_bytes([reset.encrypt_vector(row) for row in values])
    service = NativeTrustedReset(reset, EXECUTABLE, 2, threads=1)
    try:
        result = submit(service, 'tanh', payload)
    finally:
        service.close()
    activated = np.array([reset._decrypt(ct, SAMPLES) for ct in
                          deserialize_ciphertext_vector_bytes(result['values'])])
    np.testing.assert_allclose(activated, np.tanh(values), atol=1e-5)
    np.testing.assert_allclose(result['derivatives'], 1 - np.tanh(values) ** 2, atol=1e-5)


def test_softmax_requests_are_not_split_by_unit():
    calls = []

    class Child:
        def __init__(self, *args):
            pass

        def reset(self, op, values, samples, slots, aux, denominator):
            calls.append((op, list(values), len(aux)))
            return dict(values=values, derivatives=None, loss=1.0, timings={})

        def close(self):
            pass

    owner = SimpleNamespace(cc=object(), public_key=object(), secret_key=object(), slots=4, reset_count=0)
    aux = np.zeros((3, 2))
    with patch('openfhe.Serialize', return_value=b'key'), patch('heferl.trusted_reset._Process', Child):
        service = NativeTrustedReset(owner, '/trusted/helper', 3, threads=1)
        try:
            result = service.submit('output_softmax_xent', [b'a', b'b', b'c'], 2, aux, 4.).result(timeout=5)
            service.submit('output_sigmoid_xent', [b'a'], 2, aux[:1], 4.).result(timeout=5)
        finally:
            service.close()
    assert calls[0] == (7, [b'a', b'b', b'c'], aux.nbytes)
    assert calls[1][0] == 8
    assert result['values'] == [b'a', b'b', b'c'] and owner.reset_count == 0
