import gzip
import struct

import numpy as np

from heferl.mnist_paper_benchmark import (
    CONV_FEATURES,
    _features,
    _plaintext,
    _weights,
)


def test_paper_feature_layout_and_plaintext_shape():
    images = np.zeros((64, 28, 28), dtype=np.uint8)
    images[:, 0, 0] = 255
    features = _features(images)
    assert features.shape == (64, 64, 7, 7)
    assert CONV_FEATURES == 256
    assert np.isfinite(_plaintext(images, _weights())).all()


def test_idx_image_header(tmp_path):
    path = tmp_path / "images.gz"
    values = np.arange(28 * 28, dtype=np.uint8)
    with gzip.open(path, "wb") as output:
        output.write(struct.pack(">IIII", 2051, 1, 28, 28))
        output.write(values.tobytes())
    from heferl.mnist_paper_benchmark import _read_idx
    assert _read_idx(path).shape == (1, 28, 28)
