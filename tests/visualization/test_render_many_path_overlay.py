import pytest

from unilab.visualization.render_many import _path_overlay_indices


def test_sparse_path_overlay_keeps_every_waypoint() -> None:
    assert _path_overlay_indices(6) == (0, 1, 2, 3, 4, 5)


def test_dense_path_overlay_is_bounded_and_keeps_endpoints() -> None:
    indices = _path_overlay_indices(10_000, max_points=300)

    assert len(indices) <= 300
    assert indices[0] == 0
    assert indices[-1] == 9_999


def test_path_overlay_rejects_unusable_limit() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        _path_overlay_indices(3, max_points=1)
