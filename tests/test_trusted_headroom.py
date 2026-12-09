"""FHETrustedReset._compact: one-tower decryption and its headroom guard."""
import openfhe as o
import pytest

from heferl.neural_network import FHETrustedReset

VALUES = [1.5, -2.25, 0.125, 3.0]


def make(first_bits, scale_bits, depth=3):
    p = o.CCParamsCKKSRNS()
    p.SetMultiplicativeDepth(depth)
    p.SetScalingModSize(scale_bits)
    p.SetFirstModSize(first_bits)
    p.SetRingDim(1 << 12)
    p.SetSecurityLevel(o.SecurityLevel.HEStd_NotSet)
    cc = o.GenCryptoContext(p)
    for feature in (o.PKESchemeFeature.PKE, o.PKESchemeFeature.LEVELEDSHE):
        cc.Enable(feature)
    keys = cc.KeyGen()
    cc.EvalMultKeyGen(keys.secretKey)
    reset = FHETrustedReset(cc, keys.secretKey, keys.publicKey, 4)
    return cc, keys, reset


def encrypt(cc, keys):
    return cc.Encrypt(keys.publicKey, cc.MakeCKKSPackedPlaintext(VALUES))


def decrypt(cc, keys, ciphertext):
    return cc.Decrypt(keys.secretKey, ciphertext).GetRealPackedValue()[:len(VALUES)]


def test_multi_limb_ciphertext_is_reduced_and_matches_full_decrypt():
    cc, keys, reset = make(60, 40)
    ct = encrypt(cc, keys)
    compact = reset._compact(ct)
    assert compact.GetLevel() == cc.GetMultiplicativeDepth() + 1
    assert decrypt(cc, keys, compact) == pytest.approx(decrypt(cc, keys, ct), abs=1e-6)
    assert reset._decrypt(ct, 4) == pytest.approx(VALUES, abs=1e-6)


def test_product_is_reduced_with_correct_scale():
    cc, keys, reset = make(60, 40)
    product = cc.EvalMult(encrypt(cc, keys), encrypt(cc, keys))
    expected = [v * v for v in VALUES]
    assert reset._decrypt(product, 4) == pytest.approx(expected, abs=1e-6)


def test_one_limb_ciphertext_with_headroom_passes():
    cc, keys, reset = make(60, 40)
    one = cc.Compress(encrypt(cc, keys), 1)
    assert reset._compact(one) is one
    assert reset._decrypt(one, 4) == pytest.approx(VALUES, abs=1e-6)


def test_small_first_modulus_falls_back_then_one_limb_raises():
    cc, keys, reset = make(30, 25)
    ct = encrypt(cc, keys)
    assert reset._compact(ct) is ct
    assert reset._decrypt(ct, 4) == pytest.approx(VALUES, abs=1e-4)
    with pytest.raises(ValueError, match="headroom"):
        reset._compact(cc.Compress(ct, 1))
