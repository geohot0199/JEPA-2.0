import numpy as np
import pytest

from inference.utils import build_episode_split


def test_build_episode_split_is_deterministic_and_partitions_every_episode():
    lengths = np.array([12, 18, 9, 25, 14, 20, 11, 16, 13, 22])

    first = build_episode_split(lengths, seed=42)
    second = build_episode_split(lengths, seed=42)

    for name in ("train", "val", "test"):
        np.testing.assert_array_equal(first[name], second[name])
        assert first[name].ndim == 1
        assert np.all(first[name][:-1] < first[name][1:])

    combined = np.concatenate([first["train"], first["val"], first["test"]])
    np.testing.assert_array_equal(np.sort(combined), np.arange(len(lengths)))


def test_build_episode_split_changes_when_seed_changes():
    lengths = np.arange(1, 31)

    first = build_episode_split(lengths, seed=1)
    second = build_episode_split(lengths, seed=2)

    assert any(
        not np.array_equal(first[name], second[name])
        for name in ("train", "val", "test")
    )


@pytest.mark.parametrize(
    ("lengths", "ratios"),
    [
        ([], (0.8, 0.1, 0.1)),
        ([1, 2, 3], (1.0, 0.0, 0.0)),
        ([1, 2, 3], (0.5, 0.5)),
    ],
)
def test_build_episode_split_rejects_invalid_or_empty_partitions(lengths, ratios):
    with pytest.raises(ValueError):
        build_episode_split(lengths, seed=7, ratios=ratios)
