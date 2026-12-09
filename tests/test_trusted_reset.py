"""Bounded process ownership and validation without a native installation."""
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from heferl.trusted_reset import NativeTrustedReset


def test_two_requests_use_independent_children_and_close():
    barrier = Barrier(2)
    children = []

    class Child:
        def __init__(self, executable, bundle, threads):
            assert executable == '/trusted/helper'
            assert bundle == [b'private-pipe'] * 3
            assert threads == 5
            self.closed = False
            children.append(self)

        def reset(self, op, values, *args):
            barrier.wait(timeout=3)
            return dict(values=[(id(self), v) for v in values], derivatives=np.ones((1, 3)),
                        loss=0.0, timings={})

        def close(self):
            self.closed = True

    owner = SimpleNamespace(cc=object(), public_key=object(), secret_key=object(),
                            slots=4, reset_count=0)
    with patch('openfhe.Serialize', return_value=b'private-pipe'), patch(
            'heferl.trusted_reset._Process', Child):
        service = NativeTrustedReset(owner, '/trusted/helper', 2, threads=5)
        try:
            futures = [service.submit('tanh', [b'ciphertext'], 3) for _ in range(2)]
            assert len({f.result(timeout=5)['values'][0][0] for f in futures}) == 2
            with pytest.raises(ValueError, match='auxiliary'):
                service.submit('delta', [b'ciphertext'], 3, np.zeros((1, 2)))
            assert owner.reset_count == 2
        finally:
            service.close()
        assert all(child.closed for child in children)


def test_invalid_process_count_does_not_start_children():
    with patch('heferl.trusted_reset._Process') as child:
        with pytest.raises(ValueError, match='PROCESSES'):
            NativeTrustedReset(None, '/trusted/helper', 0)
        child.assert_not_called()


def test_request_is_split_per_ciphertext_and_reassembled_in_order():
    barrier = Barrier(3)

    class Child:
        def __init__(self, executable, bundle, threads):
            pass

        def reset(self, op, values, samples, slots, aux, denominator):
            barrier.wait(timeout=3)  # All three units must run concurrently.
            unit = np.frombuffer(aux, dtype='=f8')
            return dict(values=values, derivatives=None, loss=float(unit.sum()),
                        timings={'decrypt': 1.0, 'encode': 0.5})

        def close(self):
            pass

    owner = SimpleNamespace(cc=object(), public_key=object(), secret_key=object(),
                            slots=4, reset_count=0)
    aux = np.arange(6.0).reshape(3, 2)
    with patch('openfhe.Serialize', return_value=b'key'), patch(
            'heferl.trusted_reset._Process', Child):
        service = NativeTrustedReset(owner, '/trusted/helper', 3, threads=1)
        try:
            result = service.submit('output', [b'a', b'b', b'c'], 2, aux).result(timeout=5)
        finally:
            service.close()
    assert result['values'] == [b'a', b'b', b'c']
    assert result['loss'] == aux.sum()
    assert result['timings']['decrypt'] == 3.0 and result['timings']['encrypt'] == 0
