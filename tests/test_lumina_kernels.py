"""Independent functional checks for the lumina_kernels extension."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from lumina_kernels import merge_boolean_rectangles, mesh_components, search_exact


def _greedy_rectangles(mask: np.ndarray) -> np.ndarray:
    rows, columns = mask.shape
    used = np.zeros_like(mask, dtype=bool)
    rectangles: list[tuple[int, int, int, int]] = []
    for row in range(rows):
        column = 0
        while column < columns:
            if not mask[row, column] or used[row, column]:
                column += 1
                continue
            column_end = column + 1
            while (
                column_end < columns
                and mask[row, column_end]
                and not used[row, column_end]
            ):
                column_end += 1
            row_end = row + 1
            while row_end < rows and np.all(
                mask[row_end, column:column_end] & ~used[row_end, column:column_end]
            ):
                row_end += 1
            used[row:row_end, column:column_end] = True
            rectangles.append((column, row, column_end, row_end))
            column = column_end
    if not rectangles:
        return np.empty((0, 4), dtype=np.int32)
    return np.asarray(rectangles, dtype=np.int32)


def _delta_e00(lab1: np.ndarray, lab2: np.ndarray) -> float:
    radians = np.pi / 180.0
    degrees = 180.0 / np.pi

    def chroma_weight(chroma: float) -> float:
        chroma7 = chroma**7
        return float(np.sqrt(chroma7 / (chroma7 + 6103515625.0)))

    def hue(a: float, b: float) -> float:
        value = float(np.atan2(b, a) * degrees)
        return value + 360.0 if value < 0 else value

    x = np.asarray(lab1, dtype=np.float64)
    y = np.asarray(lab2, dtype=np.float64)
    cx = float(np.hypot(x[1], x[2]))
    cy = float(np.hypot(y[1], y[2]))
    factor = 1 + 0.5 * (1 - chroma_weight((cx + cy) / 2))
    a1 = x[1] * factor
    a2 = y[1] * factor
    c1 = float(np.hypot(a1, x[2]))
    c2 = float(np.hypot(a2, y[2]))
    h1 = hue(a1, x[2])
    h2 = hue(a2, y[2])
    dh = h2 - h1
    h = (h1 + h2) / 2
    if c1 * c2 == 0:
        dh = 0.0
        h = h1 + h2
    elif abs(dh) > 180:
        dh += -360.0 if dh > 0 else 360.0
        h += 180.0 if h < 180 else -180.0
    t = (
        1
        - 0.17 * np.cos((h - 30) * radians)
        + 0.24 * np.cos(2 * h * radians)
        + 0.32 * np.cos((3 * h + 6) * radians)
        - 0.20 * np.cos((4 * h - 63) * radians)
    )
    l2 = ((x[0] + y[0]) / 2 - 50) ** 2
    chroma = (c1 + c2) / 2
    angle = 30 * np.exp(-(((h - 275) / 25) ** 2))
    rotation = -np.sin(2 * angle * radians) * (2 * chroma_weight(chroma))
    dl = (y[0] - x[0]) / (1 + 0.015 * l2 / np.sqrt(20 + l2))
    dc = (c2 - c1) / (1 + 0.045 * chroma)
    hue_term = 2 * np.sqrt(c1 * c2) * np.sin((dh / 2) * radians) / (1 + 0.015 * chroma * t)
    return float(np.sqrt(dl**2 + dc**2 + hue_term**2 + rotation * dc * hue_term))


def _closed_mesh(vertices: np.ndarray, faces: np.ndarray) -> None:
    edges = np.concatenate(
        (faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]),
        axis=0,
    )
    edges.sort(axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    assert np.all(counts == 2)
    triangles = vertices[faces]
    twice_area = np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]),
        axis=1,
    )
    assert np.all(twice_area > 0)


def _mesh_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    triangles = vertices[faces].astype(np.float64)
    return float(
        np.sum(
            np.einsum(
                "ij,ij->i",
                triangles[:, 0],
                np.cross(triangles[:, 1], triangles[:, 2]),
            )
        )
        / 6.0
    )


def test_merge_boolean_rectangles_covers_mask_without_overlap() -> None:
    mask = np.array(
        [
            [True, True, False, True],
            [True, True, False, True],
            [False, True, True, True],
        ],
        dtype=bool,
    )
    actual = merge_boolean_rectangles(mask)
    expected = _greedy_rectangles(mask)
    np.testing.assert_array_equal(actual, expected)
    covered = np.zeros_like(mask)
    for x0, y0, x1, y1 in actual:
        assert x0 < x1 and y0 < y1
        assert not covered[y0:y1, x0:x1].any()
        covered[y0:y1, x0:x1] = True
    np.testing.assert_array_equal(covered, mask)


def test_merge_boolean_rectangles_empty_and_full_planes() -> None:
    empty = merge_boolean_rectangles(np.zeros((3, 4), dtype=bool))
    assert empty.shape == (0, 4)
    full = merge_boolean_rectangles(np.ones((2, 3), dtype=bool))
    np.testing.assert_array_equal(full, np.array([[0, 0, 3, 2]], dtype=np.int32))
    zero = merge_boolean_rectangles(np.zeros((0, 0), dtype=bool))
    assert zero.shape == (0, 4)


def test_merge_boolean_rectangles_matches_reference_on_random_masks() -> None:
    rng = np.random.default_rng(371)
    for _ in range(64):
        mask = np.ascontiguousarray(rng.random((6, 11)) < 0.45, dtype=bool)
        np.testing.assert_array_equal(
            merge_boolean_rectangles(mask),
            _greedy_rectangles(mask),
        )


def test_mesh_single_voxel_is_closed_unit_cube() -> None:
    mask = np.ones((1, 1, 1), dtype=bool)
    origins = np.array([[0, 0, 0]], dtype=np.int64)
    vertices, faces, ranges, stats, unsafe = mesh_components(mask, origins, 1, False)
    exposed, patches, normalized = (int(value) for value in stats)
    assert exposed == 6
    assert patches == 6
    assert normalized == 0
    assert ranges.tolist() == [[0, len(vertices), 0, len(faces)]]
    _closed_mesh(vertices, faces)
    assert abs(_mesh_volume(vertices, faces)) == pytest.approx(1.0)
    assert unsafe.shape[1] == 3


def test_mesh_face_adjacent_voxels_share_an_internal_face() -> None:
    mask = np.zeros((1, 1, 2), dtype=bool)
    mask[0, 0, 0] = True
    mask[0, 0, 1] = True
    origins = np.array([[0, 0, 0]], dtype=np.int64)
    vertices, faces, ranges, stats, _unsafe = mesh_components(mask, origins, 1, False)
    exposed, patches, _normalized = (int(value) for value in stats)
    assert exposed == 10
    assert patches >= 6
    _closed_mesh(vertices, faces)
    assert abs(_mesh_volume(vertices, faces)) == pytest.approx(2.0)
    assert ranges[0, 1] == len(vertices)


def test_mesh_disconnected_voxels_and_normalize_flag() -> None:
    mask = np.zeros((1, 2, 2), dtype=bool)
    mask[0, 0, 0] = True
    mask[0, 1, 1] = True
    origins = np.array([[1, 2, 3]], dtype=np.int64)
    for normalize in (False, True):
        vertices, faces, ranges, stats, _unsafe = mesh_components(
            mask, origins, 6, normalize
        )
        exposed, patches, _normalized = (int(value) for value in stats)
        assert exposed == 12
        assert patches == 12
        _closed_mesh(vertices, faces)
        assert abs(_mesh_volume(vertices, faces)) == pytest.approx(2.0)
        assert ranges.shape == (1, 4)


def test_mesh_multiple_origins_duplicate_topology() -> None:
    mask = np.ones((1, 1, 1), dtype=bool)
    origins = np.array([[0, 0, 0], [4, 1, 2]], dtype=np.int64)
    vertices, faces, ranges, stats, _unsafe = mesh_components(mask, origins, 3, False)
    assert ranges.shape == (2, 4)
    first = int(ranges[0, 1] - ranges[0, 0])
    second = int(ranges[1, 1] - ranges[1, 0])
    assert first == second
    assert ranges[0, 3] - ranges[0, 2] == ranges[1, 3] - ranges[1, 2]
    assert int(stats[0]) == 6


def test_mesh_collision_audit_flags_large_doubled_coordinates() -> None:
    mask = np.ones((1, 1, 1), dtype=bool)
    origins = np.array([[1 << 23, 0, 0]], dtype=np.int64)
    _vertices, _faces, _ranges, _stats, unsafe = mesh_components(
        mask, origins, 1, False
    )
    assert len(unsafe) > 0
    assert np.all(np.max(unsafe, axis=1) >= (1 << 24))


@pytest.mark.parametrize(
    "mask, origins, height",
    [
        (np.zeros((1, 1, 1), dtype=bool), np.array([[0, 0, 0]], dtype=np.int64), 1),
        (np.ones((1, 1, 1), dtype=bool), np.zeros((0, 3), dtype=np.int64), 1),
        (np.ones((1, 1, 1), dtype=bool), np.array([[0, 0]], dtype=np.int64), 1),
        (np.ones((1, 1, 1), dtype=bool), np.array([[0, 0, 0]], dtype=np.int64), 0),
        (np.ones((1, 1, 1), dtype=bool), np.array([[-1, 0, 0]], dtype=np.int64), 1),
    ],
)
def test_mesh_rejects_empty_and_boundary_inputs(
    mask: np.ndarray, origins: np.ndarray, height: int
) -> None:
    with pytest.raises((ValueError, TypeError)):
        mesh_components(mask, origins, height, False)


def test_search_exact_matches_published_ciede2000_pair() -> None:
    targets = np.array([[50.0, 2.6772, -79.7751]], dtype=np.float64)
    candidates = np.array([[50.0, 0.0, -82.7485]], dtype=np.float64)
    counts = np.array([5], dtype=np.int16)
    reachable = np.array([True])
    indices, values, fixed = search_exact(targets, candidates, counts, reachable, 5, 5)
    np.testing.assert_array_equal(indices, [[0]])
    np.testing.assert_allclose(values, [[2.0425]], rtol=0, atol=5e-5)
    np.testing.assert_allclose(fixed, [2.0425], rtol=0, atol=5e-5)


def test_search_exact_matches_independent_delta_e00() -> None:
    rng = np.random.default_rng(2000)
    targets = rng.uniform([0, -40, -40], [100, 40, 40], size=(5, 3))
    candidates = rng.uniform([0, -40, -40], [100, 40, 40], size=(9, 3))
    counts = np.array([5, 6, 7, 8, 5, 9, 6, 10, 7], dtype=np.int16)
    reachable = np.array([True, False, True, True, False, True, False, True, True])
    indices, values, fixed = search_exact(
        targets, candidates, counts, reachable, 5, 8
    )
    for row, target in enumerate(targets):
        distances = np.array([_delta_e00(target, candidate) for candidate in candidates])
        for cap_index, cap in enumerate(range(5, 9)):
            feasible = np.flatnonzero(counts <= cap)
            best = feasible[np.argmin(distances[feasible])]
            # Inclusive frontier: earlier caps may already hold a better match.
            prefix = [
                np.flatnonzero(counts <= earlier)[
                    np.argmin(distances[np.flatnonzero(counts <= earlier)])
                ]
                for earlier in range(5, cap + 1)
                if np.any(counts <= earlier)
            ]
            chosen = min(prefix, key=lambda index: (distances[index], index))
            assert indices[row, cap_index] == chosen
            np.testing.assert_allclose(
                values[row, cap_index], distances[chosen], rtol=0, atol=1e-12
            )
            assert best == chosen or distances[best] >= distances[chosen]
        reachable_idx = np.flatnonzero(reachable)
        expected_fixed = distances[reachable_idx[np.argmin(distances[reachable_idx])]]
        np.testing.assert_allclose(fixed[row], expected_fixed, rtol=0, atol=1e-12)


def test_search_exact_stable_ties_and_independent_fixed_max() -> None:
    targets = np.array([[42.0, 3.0, -5.0]], dtype=np.float64)
    candidates = np.vstack((targets, targets, targets, targets + 10))
    counts = np.array([8, 6, 5, 10], dtype=np.int16)
    reachable = np.array([False, False, False, True])
    indices, values, fixed = search_exact(
        targets, candidates, counts, reachable, 6, 8
    )
    np.testing.assert_array_equal(indices, [[1, 1, 0]])
    assert np.all(values == 0)
    assert fixed[0] > 0


def test_search_exact_rejects_illegal_inputs() -> None:
    targets = np.array([[50.0, 0.0, 0.0]], dtype=np.float64)
    candidates = np.array([[50.0, 1.0, 1.0]], dtype=np.float64)
    counts = np.array([5], dtype=np.int16)
    reachable = np.array([True])
    with pytest.raises(ValueError):
        search_exact(targets, candidates, counts, reachable, 4, 8)
    with pytest.raises(ValueError):
        search_exact(targets, candidates, counts, reachable, 8, 31)
    with pytest.raises(ValueError):
        search_exact(targets, candidates, counts, reachable, 8, 6)
    with pytest.raises(ValueError):
        search_exact(targets, candidates, counts[:0], reachable, 5, 6)
    with pytest.raises(ValueError):
        search_exact(targets, candidates[:, :2], counts, reachable, 5, 6)
    with pytest.raises((TypeError, ValueError)):
        search_exact(
            np.asfortranarray(np.vstack((targets, targets))),
            candidates,
            counts,
            reachable,
            5,
            6,
        )


def test_kernels_are_safe_under_thread_concurrency() -> None:
    mask2d = np.ascontiguousarray(np.eye(8, dtype=bool))
    mask3d = np.ones((2, 2, 2), dtype=bool)
    origins = np.array([[0, 0, 0]], dtype=np.int64)
    targets = np.array([[50.0, 0.0, 0.0], [60.0, 10.0, -10.0]], dtype=np.float64)
    candidates = np.array(
        [[50.0, 0.0, 0.0], [61.0, 9.0, -8.0], [40.0, -5.0, 5.0]],
        dtype=np.float64,
    )
    counts = np.array([5, 7, 6], dtype=np.int16)
    reachable = np.array([True, True, False])
    expected_rectangles = merge_boolean_rectangles(mask2d)
    expected_mesh = mesh_components(mask3d, origins, 2, False)
    expected_search = search_exact(targets, candidates, counts, reachable, 5, 7)

    def worker(_index: int) -> None:
        np.testing.assert_array_equal(
            merge_boolean_rectangles(mask2d), expected_rectangles
        )
        vertices, faces, ranges, stats, unsafe = mesh_components(
            mask3d, origins, 2, False
        )
        np.testing.assert_array_equal(vertices, expected_mesh[0])
        np.testing.assert_array_equal(faces, expected_mesh[1])
        np.testing.assert_array_equal(ranges, expected_mesh[2])
        np.testing.assert_array_equal(stats, expected_mesh[3])
        np.testing.assert_array_equal(unsafe, expected_mesh[4])
        indices, values, fixed = search_exact(
            targets, candidates, counts, reachable, 5, 7
        )
        np.testing.assert_array_equal(indices, expected_search[0])
        np.testing.assert_allclose(values, expected_search[1], rtol=0, atol=0)
        np.testing.assert_allclose(fixed, expected_search[2], rtol=0, atol=0)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, range(32)))
