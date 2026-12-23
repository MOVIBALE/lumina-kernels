"""Self-contained checks for plate projection."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from lumina_kernels import project_plate


def _buffers(size: int = 32):
    depth = np.full(size * size, -np.inf)
    top = np.zeros((size * size, 4), dtype=np.uint8)
    pick = np.zeros((size * size, 4), dtype=np.uint8)
    return depth, top, pick


def _reference(vertices, faces, color, identify_id, transform, center, scale, size):
    points = np.asarray(vertices, dtype=np.float64)
    face_indices = np.asarray(faces)
    depth, top, pick = _buffers(size)
    if transform is not None:
        matrix = np.asarray(transform, dtype=np.float64)
        points = points @ matrix[:9].reshape(3, 3) + matrix[9:]
    projected = points.copy()
    projected[:, 0] = (points[:, 0] - center[0]) * scale + size / 2
    projected[:, 1] = (center[1] - points[:, 1]) * scale + size / 2
    pick_color = (identify_id & 255, (identify_id >> 8) & 255, (identify_id >> 16) & 255, 255)
    for face in face_indices:
        tri = projected[face]
        a, b, c = tri
        denom = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(denom) <= 1e-12:
            continue
        x0 = max(int(np.ceil(tri[:, 0].min() - 0.5)), 0)
        x1 = min(int(np.floor(tri[:, 0].max() - 0.5)), size - 1)
        y0 = max(int(np.ceil(tri[:, 1].min() - 0.5)), 0)
        y1 = min(int(np.floor(tri[:, 1].max() - 0.5)), size - 1)
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                px, py = x + 0.5 - c[0], y + 0.5 - c[1]
                wa = ((b[1] - c[1]) * px + (c[0] - b[0]) * py) / denom
                wb = ((c[1] - a[1]) * px + (a[0] - c[0]) * py) / denom
                if wa >= -1e-9 and wb >= -1e-9 and wa + wb <= 1 + 1e-9:
                    z = wa * a[2] + wb * b[2] + (1 - wa - wb) * c[2]
                    idx = y * size + x
                    if z >= depth[idx]:
                        depth[idx] = z
                        top[idx] = (*color, 255)
                        pick[idx] = pick_color
    return depth, top, pick


@pytest.mark.parametrize(
    "vertex_dtype, face_dtype",
    [(np.float64, np.int64), (np.float32, np.uint32)],
)
def test_project_plate_matches_reference_for_both_dtypes(vertex_dtype, face_dtype) -> None:
    vertices = np.array(
        [[-0.4, -0.3, 0.2], [0.5, -0.2, 0.4], [0.1, 0.6, 0.1], [-0.2, 0.4, 0.8]],
        dtype=vertex_dtype,
    )
    faces = np.array([[0, 1, 2], [0, 2, 3], [2, 1, 0]], dtype=face_dtype)
    transform = np.array(
        [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.05, -0.02, 0.1],
        dtype=np.float64,
    )
    depth, top, pick = _buffers(32)
    project_plate(vertices, faces, (11, 22, 33), 0xA1B2C3, transform, (0.0, 0.0), 18.0, depth, top, pick)
    exp_depth, exp_top, exp_pick = _reference(
        vertices, faces, (11, 22, 33), 0xA1B2C3, transform, (0.0, 0.0), 18.0, 32
    )
    np.testing.assert_array_equal(top, exp_top)
    np.testing.assert_array_equal(pick, exp_pick)
    np.testing.assert_array_equal(depth, exp_depth)


def test_project_plate_reverse_winding_clip_and_occlusion() -> None:
    vertices = np.array(
        [[-0.4, -0.3, 0.2], [0.5, -0.2, 0.4], [0.1, 0.6, 0.1], [1.4, 1.3, 0.9]],
        dtype=np.float64,
    )
    depth, top, pick = _buffers(32)
    project_plate(vertices, np.array([[2, 1, 0]], dtype=np.int64), (1, 2, 3), 1, None, (0.0, 0.0), 18.0, depth, top, pick)
    exp_depth, exp_top, exp_pick = _reference(
        vertices, np.array([[2, 1, 0]]), (1, 2, 3), 1, None, (0.0, 0.0), 18.0, 32
    )
    np.testing.assert_array_equal(top, exp_top)
    np.testing.assert_array_equal(pick, exp_pick)
    np.testing.assert_array_equal(depth, exp_depth)

    project_plate(vertices, np.array([[0, 1, 3]], dtype=np.int64), (9, 8, 7), 2, None, (0.0, 0.0), 18.0, depth, top, pick)
    first_depth, first_top, first_pick = _reference(
        vertices, np.array([[2, 1, 0]]), (1, 2, 3), 1, None, (0.0, 0.0), 18.0, 32
    )
    tri_depth, tri_top, tri_pick = _reference(
        vertices, np.array([[0, 1, 3]]), (9, 8, 7), 2, None, (0.0, 0.0), 18.0, 32
    )
    nearer = tri_depth >= first_depth
    first_depth[nearer] = tri_depth[nearer]
    first_top[nearer] = tri_top[nearer]
    first_pick[nearer] = tri_pick[nearer]
    np.testing.assert_array_equal(top, first_top)
    np.testing.assert_array_equal(pick, first_pick)
    np.testing.assert_array_equal(depth, first_depth)


def test_project_plate_id_bounds_and_later_write_wins_ties() -> None:
    vertices = np.array([[-0.2, -0.2, 1.0], [0.2, -0.2, 1.0], [0.0, 0.2, 1.0]], dtype=np.float64)
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    depth, top, pick = _buffers(16)
    project_plate(vertices, faces, (1, 2, 3), 0, None, (0.0, 0.0), 10.0, depth, top, pick)
    project_plate(vertices, faces, (4, 5, 6), 0xFFFFFF, None, (0.0, 0.0), 10.0, depth, top, pick)
    painted = pick[:, 3] == 255
    assert painted.any()
    assert np.all(pick[painted] == (255, 255, 255, 255))
    assert np.all(top[painted] == (4, 5, 6, 255))


def test_project_plate_empty_is_noop_and_rejects_bad_ids_and_indices() -> None:
    depth, top, pick = _buffers(8)
    project_plate(
        np.zeros((0, 3), dtype=np.float64),
        np.zeros((0, 3), dtype=np.int64),
        (1, 2, 3),
        1,
        None,
        (0.0, 0.0),
        1.0,
        depth,
        top,
        pick,
    )
    assert not np.isfinite(depth).any()
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    with pytest.raises(ValueError):
        project_plate(vertices, np.array([[0, 1, 2]], dtype=np.int64), (1, 2, 3), 0x1000000, None, (0, 0), 1, depth, top, pick)
    with pytest.raises(ValueError):
        project_plate(vertices, np.array([[0, 1, 9]], dtype=np.int64), (1, 2, 3), 1, None, (0, 0), 1, depth, top, pick)
    with pytest.raises(ValueError):
        project_plate(vertices, np.array([[0, 1, 2]], dtype=np.int64), (1, 2, 3), -1, None, (0, 0), 1, depth, top, pick)


def test_project_plate_rejects_far_offscreen_and_clips_huge_span() -> None:
    depth, top, pick = _buffers(16)
    far = np.array([[1.0e15, 1.0e15, 1.0], [1.0e15 + 1.0, 1.0e15, 1.0], [1.0e15, 1.0e15 + 1.0, 1.0]])
    project_plate(far, np.array([[0, 1, 2]], dtype=np.int64), (1, 2, 3), 1, None, (0.0, 0.0), 1.0, depth, top, pick)
    assert not np.isfinite(depth).any()
    assert top[:, 3].max() == 0
    huge = np.array([[-1.0e15, -1.0e15, 1.0], [1.0e15, -1.0e15, 1.0], [0.0, 1.0e15, 2.0]])
    project_plate(huge, np.array([[0, 1, 2]], dtype=np.int64), (4, 5, 6), 2, None, (0.0, 0.0), 1.0, depth, top, pick)
    exp_depth, exp_top, exp_pick = _reference(
        huge, np.array([[0, 1, 2]]), (4, 5, 6), 2, None, (0.0, 0.0), 1.0, 16
    )
    np.testing.assert_array_equal(top, exp_top)
    np.testing.assert_array_equal(pick, exp_pick)
    np.testing.assert_array_equal(depth, exp_depth)


def test_project_plate_is_thread_safe_on_independent_buffers() -> None:
    vertices = np.array([[-0.3, -0.3, 0.0], [0.3, -0.3, 0.2], [0.0, 0.3, 0.1]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.uint32)
    depth, top, pick = _buffers(24)
    project_plate(vertices, faces, (7, 8, 9), 42, None, (0.0, 0.0), 12.0, depth, top, pick)

    def worker(_index: int) -> None:
        local_depth, local_top, local_pick = _buffers(24)
        project_plate(
            vertices, faces, (7, 8, 9), 42, None, (0.0, 0.0), 12.0, local_depth, local_top, local_pick
        )
        np.testing.assert_array_equal(local_depth, depth)
        np.testing.assert_array_equal(local_top, top)
        np.testing.assert_array_equal(local_pick, pick)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, range(24)))
