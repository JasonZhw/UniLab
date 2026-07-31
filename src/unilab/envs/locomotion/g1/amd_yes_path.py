"""AMD YES! path generator for G1 path-following locomotion.

Defines a continuous-stroke "AMD YES!" waypoint sequence with per-character
keypoints expressed in absolute world coordinates (meters).

A's bottom-left corner is the origin (0, 0).  x+ is right, y+ is forward.
Backtracking segments are intentional — the heading P-controller handles them
by turning the robot on the spot as needed.

Character layout (width ≈ 1.0 m, height ≤ 1.5 m):
  A: [0.0 … 1.0]    M: [1.0 … 2.0]    D: [2.0 … 2.5]
  Y: [3.0 … 3.3]    E: [3.5 … 4.0]    S: [4.1 … 4.6]
"""

from __future__ import annotations

import numpy as np

from unilab.dtype_config import get_global_dtype


def _lerp_path(waypoints: np.ndarray, step: float = 0.04) -> np.ndarray:
    """Densely interpolate a coarse waypoint path with uniform step size."""
    if len(waypoints) < 2:
        return waypoints
    segments = []
    for i in range(len(waypoints) - 1):
        a = waypoints[i]
        b = waypoints[i + 1]
        dist = float(np.linalg.norm(b - a))
        n_pts = max(2, int(np.ceil(dist / step)))
        t = np.linspace(0, 1, n_pts, endpoint=(i == len(waypoints) - 2))
        seg = a[None, :] + t[:, None] * (b - a)[None, :]
        segments.append(seg)
    return np.concatenate(segments, axis=0)


# ── Per-character keypoints (absolute world coordinates, meters) ───────
#
# Each array defines the stroke order for one character.  The exit of one
# character is the entry of the next, so concatenation yields a continuous
# polyline without explicit connector segments.


_KEYPOINTS_A = np.array(
    [
        [0.0, 0.0],  # bottom-left  ← entry
        [0.5, 1.5],  # apex
        [0.7, 0.9],  # right stroke coming down
        [0.3, 0.9],  # backtrack to crossbar left
        [0.7, 0.9],  # forward to crossbar right
        [1.0, 0.0],  # bottom-right  → M
    ],
    dtype=get_global_dtype(),
)

_KEYPOINTS_M = np.array(
    [
        [1.25, 1.5],  # left peak
        [1.5, 0.0],  # mid-bottom V
        [1.75, 1.5],  # right peak
        [2.0, 0.0],  # bottom-right  → D
    ],
    dtype=get_global_dtype(),
)

_KEYPOINTS_D = np.array(
    [
        [2.0, 1.5],  # stem top
        [2.4, 1.3],  # arc — upper-right
        [2.55, 0.75],  # arc — mid-right
        [2.4, 0.2],  # arc — lower-right
        [2.0, 0.0],  # back to bottom of stem
        [2.5, 0.0],  # forward exit  → Y
    ],
    dtype=get_global_dtype(),
)

_KEYPOINTS_Y = np.array(
    [
        [3.0, 0.0],  # bottom entry (from D exit at 2.5, 0.0)
        [3.0, 0.5],  # centre
        [2.7, 1.5],  # top-left arm
        [3.0, 0.5],  # back to centre
        [3.3, 1.5],  # top-right arm
        [3.0, 0.5],  # back to centre
        [3.0, 0.0],  # bottom  → E
    ],
    dtype=get_global_dtype(),
)

_KEYPOINTS_E = np.array(
    [
        [3.5, 0.0],  # bottom-left
        [3.5, 0.75],  # mid-left
        [4.0, 0.75],  # mid bar right
        [3.5, 0.75],  # backtrack mid bar
        [3.5, 1.5],  # top-left
        [4.0, 1.5],  # top bar right
        [3.5, 1.5],  # backtrack top bar
        [3.5, 0.0],  # back to bottom  → S
    ],
    dtype=get_global_dtype(),
)

_KEYPOINTS_S = np.array(
    [
        [4.0, 0.0],  # entry from E
        [4.5, 0.2],  # curve up-left
        [4.4, 0.3],  # continue curve
        [4.1, 0.75],  # mid-left
        [4.4, 1.2],  # curve up-right
        [4.6, 1.5],  # top-right exit
    ],
    dtype=get_global_dtype(),
)

# ── Public API ─────────────────────────────────────────────────────────


def build_amd_yes_path(
    *,
    step: float = 0.04,
    origin: tuple[float, float] = (0.0, 0.0),
    interpolate: bool = True,
    scale: float = 1.0,
) -> np.ndarray:
    """Build the "AMD YES!" continuous-stroke waypoint path.

    Keypoints are expressed in absolute world coordinates (meters) with
    A's bottom-left at ``origin``.

    Args:
        step: interpolation step size for smooth curves (meters).
        origin: (x, y) world-frame translation applied to the entire path.
        interpolate: if False, return the keypoints directly without
            interpolation, so the robot walks strict straight lines
            between consecutive keypoints.
        scale: uniform scale factor applied to all coordinates (after
            origin translation).  Use > 1.0 to spread keypoints apart.

    Returns:
        (N, 2) float32 array of waypoints in world frame.
    """
    keypoints = np.concatenate(
        [
            _KEYPOINTS_A,
            _KEYPOINTS_M,
            _KEYPOINTS_D,
            _KEYPOINTS_Y,
            _KEYPOINTS_E,
            _KEYPOINTS_S,
        ],
        axis=0,
    )

    keypoints[:, 0] += origin[0]
    keypoints[:, 1] += origin[1]
    keypoints[:, :2] *= scale

    if not interpolate:
        return np.asarray(keypoints, dtype=get_global_dtype())

    return _lerp_path(keypoints, step=step)


def get_path_bounds(path: np.ndarray) -> dict[str, float]:
    """Return bounding box of a path for camera / layout purposes."""
    return {
        "x_min": float(np.min(path[:, 0])),
        "x_max": float(np.max(path[:, 0])),
        "y_min": float(np.min(path[:, 1])),
        "y_max": float(np.max(path[:, 1])),
        "width": float(np.max(path[:, 0]) - np.min(path[:, 0])),
        "height": float(np.max(path[:, 1]) - np.min(path[:, 1])),
    }
