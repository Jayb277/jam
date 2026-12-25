import numpy as np
import pytest

from src.features import handcrafted, spectrogram
from src.mitigate import ber
from src.signals import CLASSES, N, jammer, make_example


@pytest.mark.parametrize("kind", CLASSES[1:])
def test_jammer_has_unit_power(kind):
    j = jammer(kind, np.random.default_rng(0))
    assert len(j) == N
    assert np.mean(np.abs(j) ** 2) == pytest.approx(1, abs=0.01)


def test_shapes():
    r = make_example("tone", np.random.default_rng(0))
    assert spectrogram(r).shape == (128, 63)
    assert handcrafted(r).shape == (10,)


def test_excision_lowers_ber():
    assert ber(15, True, trials=20) < ber(15, False, trials=20) / 3
