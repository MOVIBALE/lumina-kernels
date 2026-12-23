"""Self-contained checks for mask tracing and all-touched rasterization."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from lumina_kernels import rasterize_touched, trace_mask


def _mask_from_rows(rows: list[str]) -> np.ndarray:
    return np.array([[ch == "1" for ch in row] for row in rows], dtype=bool)


def _rings(xy: np.ndarray, ring_offsets: np.ndarray, polygon_offsets: np.ndarray):
    polygons = []
    for poly in range(len(polygon_offsets) - 1):
        rings = []
        for ring in range(int(polygon_offsets[poly]), int(polygon_offsets[poly + 1])):
            rings.append(xy[int(ring_offsets[ring]) : int(ring_offsets[ring + 1])])
        polygons.append(rings)
    return polygons


def _canonical(polygons):
    packed = []
    for rings in polygons:
        cans = []
        for ring in rings:
            pts = [tuple(map(float, point)) for point in ring]
            if pts and pts[0] == pts[-1]:
                pts = pts[:-1]
            start = min(range(len(pts)), key=lambda i: (pts[i][1], pts[i][0], i))
            cans.append(tuple(pts[start:] + pts[:start]))
        packed.append(tuple(sorted(cans)))
    return tuple(sorted(packed))


def _area(mask: np.ndarray, polygons) -> float:
    total = 0.0
    for rings in polygons:
        for ring in rings:
            pts = ring[:-1] if len(ring) and np.array_equal(ring[0], ring[-1]) else ring
            acc = 0.0
            for i, (x1, y1) in enumerate(pts):
                x2, y2 = pts[(i + 1) % len(pts)]
                acc += x1 * y2 - x2 * y1
            total += acc / 2.0
    return abs(total)


def _pack_polygons(polygons: list[list[list[tuple[float, float]]]]):
    xy = []
    ring_offsets = [0]
    polygon_offsets = [0]
    for rings in polygons:
        for ring in rings:
            xy.extend(ring)
            ring_offsets.append(len(xy))
        polygon_offsets.append(len(ring_offsets) - 1)
    xy_arr = np.asarray(xy, dtype=np.float64).reshape(-1, 2) if xy else np.empty((0, 2))
    return (
        np.ascontiguousarray(xy_arr, dtype=np.float64),
        np.asarray(ring_offsets, dtype=np.int64),
        np.asarray(polygon_offsets, dtype=np.int64),
    )


GOLDEN_SHAPES = [
    (
        ["10", "01"],
        [
            [[(0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)]],
            [[(1.0, 1.0), (1.0, 2.0), (2.0, 2.0), (2.0, 1.0), (1.0, 1.0)]],
        ],
    ),
    (
        ["111", "101", "111"],
        [
            [
                [(0.0, 0.0), (0.0, 3.0), (3.0, 3.0), (3.0, 0.0), (0.0, 0.0)],
                [(1.0, 1.0), (2.0, 1.0), (2.0, 2.0), (1.0, 2.0), (1.0, 1.0)],
            ]
        ],
    ),
    (
        ["111", "101", "110"],
        [
            [
                [(0.0, 0.0), (0.0, 3.0), (2.0, 3.0), (2.0, 2.0), (3.0, 2.0), (3.0, 0.0), (0.0, 0.0)],
                [(1.0, 1.0), (2.0, 1.0), (2.0, 2.0), (1.0, 2.0), (1.0, 1.0)],
            ]
        ],
    ),
    (
        ["1111", "1011", "1101", "1111"],
        [
            [
                [(0.0, 0.0), (0.0, 4.0), (4.0, 4.0), (4.0, 0.0), (0.0, 0.0)],
                [(1.0, 1.0), (2.0, 1.0), (2.0, 2.0), (1.0, 2.0), (1.0, 1.0)],
                [(2.0, 2.0), (3.0, 2.0), (3.0, 3.0), (2.0, 3.0), (2.0, 2.0)],
            ]
        ],
    ),
    (
        ["11111", "10001", "10101", "10001", "11111"],
        [
            [[(2.0, 2.0), (2.0, 3.0), (3.0, 3.0), (3.0, 2.0), (2.0, 2.0)]],
            [
                [(0.0, 0.0), (0.0, 5.0), (5.0, 5.0), (5.0, 0.0), (0.0, 0.0)],
                [(1.0, 1.0), (4.0, 1.0), (4.0, 4.0), (1.0, 4.0), (1.0, 1.0)],
            ],
        ],
    ),
    (
        ["010", "111", "010"],
        [
            [
                [
                    (1.0, 0.0),
                    (1.0, 1.0),
                    (0.0, 1.0),
                    (0.0, 2.0),
                    (1.0, 2.0),
                    (1.0, 3.0),
                    (2.0, 3.0),
                    (2.0, 2.0),
                    (3.0, 2.0),
                    (3.0, 1.0),
                    (2.0, 1.0),
                    (2.0, 0.0),
                    (1.0, 0.0),
                ]
            ]
        ],
    ),
]


@pytest.mark.parametrize("rows, expected", GOLDEN_SHAPES)
def test_trace_mask_matches_golden_pixel_corners(rows, expected) -> None:
    mask = _mask_from_rows(rows)
    xy, ring_offsets, polygon_offsets = trace_mask(mask)
    got = _canonical(_rings(xy, ring_offsets, polygon_offsets))
    want = _canonical(expected)
    assert got == want
    assert _area(mask, _rings(xy, ring_offsets, polygon_offsets)) == float(mask.sum())
    world = xy.copy()
    world[:, 1] = mask.shape[0] - world[:, 1]
    replay = rasterize_touched(
        world,
        ring_offsets,
        polygon_offsets,
        mask.shape[0],
        mask.shape[1],
        0.0,
        float(mask.shape[0]),
        1.0,
    )
    np.testing.assert_array_equal(replay, mask)


def _ring_signed_area(ring: np.ndarray) -> float:
    pts = ring[:-1] if len(ring) and np.array_equal(ring[0], ring[-1]) else ring
    acc = 0.0
    for i, (x1, y1) in enumerate(pts):
        x2, y2 = pts[(i + 1) % len(pts)]
        acc += x1 * y2 - x2 * y1
    return acc / 2.0


def test_trace_mask_hole_keeps_outer_ring_first_for_both_flip_y() -> None:
    mask = _mask_from_rows(["111", "101", "111"])
    for flip_y in (False, True):
        polygons = _rings(*trace_mask(mask, flip_y))
        assert len(polygons) == 1
        rings = polygons[0]
        assert len(rings) == 2
        areas = [_ring_signed_area(ring) for ring in rings]
        assert abs(areas[0]) > abs(areas[1])
        assert abs(areas[0]) == 9.0
        assert abs(areas[1]) == 1.0
        if flip_y:
            assert areas[0] > 0
            assert areas[1] < 0
        else:
            assert areas[0] < 0
            assert areas[1] > 0


def test_trace_mask_flip_y_uses_height_minus_y() -> None:
    mask = _mask_from_rows(["10", "01"])
    xy, ring_offsets, polygon_offsets = trace_mask(mask, True)
    flipped = []
    for rings in _rings(xy, ring_offsets, polygon_offsets):
        flipped.append([np.column_stack((ring[:, 0], mask.shape[0] - ring[:, 1])) for ring in rings])
    xy0, ro0, po0 = trace_mask(mask, False)
    assert _canonical(flipped) == _canonical(_rings(xy0, ro0, po0))
    replay = rasterize_touched(
        xy, ring_offsets, polygon_offsets, mask.shape[0], mask.shape[1], 0.0, float(mask.shape[0]), 1.0
    )
    np.testing.assert_array_equal(replay, mask)


def test_trace_mask_empty_and_full_planes() -> None:
    empty = trace_mask(np.zeros((3, 4), dtype=bool))
    assert empty[0].shape == (0, 2)
    np.testing.assert_array_equal(empty[1], [0])
    np.testing.assert_array_equal(empty[2], [0])
    full = trace_mask(np.ones((2, 3), dtype=bool))
    polygons = _rings(*full)
    assert len(polygons) == 1
    assert _area(np.ones((2, 3), dtype=bool), polygons) == 6.0


GOLDEN_RASTER = [
    ("POLYGON", [[(3, 1), (3, 3), (1, 3), (1, 1), (3, 1)]], ["00000", "00000", "01100", "01100", "00000"]),
    (
        "POLYGON",
        [[(3.00005, 1), (3.00005, 3), (1, 3), (1, 1), (3.00005, 1)]],
        ["00000", "00000", "01100", "01100", "00000"],
    ),
    (
        "POLYGON",
        [[(3.0002, 1), (3.0002, 3), (1, 3), (1, 1), (3.0002, 1)]],
        ["00000", "00000", "01110", "01110", "00000"],
    ),
    (
        "POLYGON",
        [[(1.15, 1.1), (1.15, 1.15), (1.1, 1.15), (1.1, 1.1), (1.15, 1.1)]],
        ["00000", "00000", "00000", "01000", "00000"],
    ),
    (
        "POLYGON",
        [[(1.00005, 1), (1.00005, 3), (1, 3), (1, 1), (1.00005, 1)]],
        ["00000", "00000", "00000", "00000", "00000"],
    ),
    ("POLYGON", [[(0, 0), (4, 4), (4, 0), (0, 0)]], ["00000", "00010", "00110", "01110", "11110"]),
    ("POLYGON", [[(0, 4), (4, 0), (0, 0), (0, 4)]], ["00000", "10000", "11000", "11100", "11110"]),
    (
        "POLYGON",
        [[(0, 0), (5, 0), (5, 5), (0, 5), (0, 0)], [(4, 1), (4, 4), (1, 4), (1, 1), (4, 1)]],
        ["11111", "10001", "10001", "10001", "11111"],
    ),
    (
        "POLYGON",
        [
            [(0, 0), (5, 0), (5, 5), (0, 5), (0, 0)],
            [(3.9, 1.1), (3.9, 3.9), (1.1, 3.9), (1.1, 1.1), (3.9, 1.1)],
        ],
        ["11111", "11111", "11011", "11111", "11111"],
    ),
    (
        "MULTI",
        [
            [[(1, 0), (1, 1), (-1, 1), (-1, 0), (1, 0)]],
            [[(2, 1), (2, 2), (1, 2), (1, 1), (2, 1)]],
        ],
        ["00000", "00000", "00000", "01000", "10000"],
    ),
    (
        "MULTI",
        [
            [[(0, 0), (2, 0), (2, 2), (0, 2), (0, 0)]],
            [[(1, 1), (3, 1), (3, 3), (1, 3), (1, 1)]],
        ],
        ["00000", "00000", "01100", "11100", "11000"],
    ),
    (
        "POLYGON",
        [[(1, 1), (3.0001, 1), (3.0001, 3), (1, 3), (1, 1)]],
        ["00000", "00000", "01110", "01110", "00000"],
    ),
    (
        "POLYGON",
        [[(1, 1), (2.9999, 1), (2.9999, 3), (1, 3), (1, 1)]],
        ["00000", "00000", "01100", "01100", "00000"],
    ),
]


@pytest.mark.parametrize("kind, rings, rows", GOLDEN_RASTER)
def test_rasterize_touched_matches_golden_masks(kind, rings, rows) -> None:
    expected = _mask_from_rows(rows)
    polygons = rings if kind == "MULTI" else [rings]
    xy, ring_offsets, polygon_offsets = _pack_polygons(polygons)
    got = rasterize_touched(xy, ring_offsets, polygon_offsets, 5, 5, 0.0, 5.0, 1.0)
    np.testing.assert_array_equal(got, expected)


def test_rasterize_touched_negative_origin_and_half_pixel() -> None:
    xy, ring_offsets, polygon_offsets = _pack_polygons(
        [[[(-1.5, -0.5), (1.5, -0.5), (1.5, 2.5), (-1.5, 2.5), (-1.5, -0.5)]]]
    )
    got = rasterize_touched(xy, ring_offsets, polygon_offsets, 6, 6, -2.0, 4.0, 1.0)
    np.testing.assert_array_equal(
        got,
        _mask_from_rows(["000000", "111100", "111100", "111100", "111100", "000000"]),
    )
    xy, ring_offsets, polygon_offsets = _pack_polygons(
        [[[(0.0, 0.0), (3.0, 0.0), (3.0, 3.0), (0.0, 3.0), (0.0, 0.0)]]]
    )
    got = rasterize_touched(xy, ring_offsets, polygon_offsets, 7, 4, -0.25, 3.5, 0.5)
    np.testing.assert_array_equal(
        got,
        _mask_from_rows(["0000", "1111", "1111", "1111", "1111", "1111", "1111"]),
    )


def test_trace_mask_checkerboard_roundtrip() -> None:
    mask = np.ascontiguousarray(np.indices((16, 16)).sum(axis=0) % 2 == 0)
    xy, ring_offsets, polygon_offsets = trace_mask(mask)
    world = xy.copy()
    world[:, 1] = mask.shape[0] - world[:, 1]
    replay = rasterize_touched(
        world, ring_offsets, polygon_offsets, 16, 16, 0.0, 16.0, 1.0
    )
    np.testing.assert_array_equal(replay, mask)
    assert int(polygon_offsets[-1]) == int(mask.sum())


def test_rasterize_touched_diagonal_exits_bottom_and_far_offscreen() -> None:
    xy, ring_offsets, polygon_offsets = _pack_polygons(
        [[[(0.0, 5.0), (5.0, -2.0), (5.0, 5.0), (0.0, 5.0)]]]
    )
    got = rasterize_touched(xy, ring_offsets, polygon_offsets, 5, 5, 0.0, 5.0, 1.0)
    assert got.shape == (5, 5)
    assert got.any()
    xy, ring_offsets, polygon_offsets = _pack_polygons(
        [[[(-1.0e6, 2.0), (2.0, 1.0e6), (2.0, 2.0), (-1.0e6, 2.0)]]]
    )
    got = rasterize_touched(xy, ring_offsets, polygon_offsets, 5, 5, 0.0, 5.0, 1.0)
    assert got.shape == (5, 5)


def test_rasterize_touched_hole_does_not_clear_other_polygon() -> None:
    polygons = [
        [[(0.0, 0.0), (5.0, 0.0), (5.0, 5.0), (0.0, 5.0), (0.0, 0.0)]],
        [
            [(1.0, 1.0), (4.0, 1.0), (4.0, 4.0), (1.0, 4.0), (1.0, 1.0)],
            [(2.0, 2.0), (3.0, 2.0), (3.0, 3.0), (2.0, 3.0), (2.0, 2.0)],
        ],
    ]
    xy, ring_offsets, polygon_offsets = _pack_polygons(polygons)
    got = rasterize_touched(xy, ring_offsets, polygon_offsets, 5, 5, 0.0, 5.0, 1.0)
    assert got.all()


def test_trace_and_rasterize_reject_illegal_inputs() -> None:
    with pytest.raises((TypeError, ValueError)):
        trace_mask(np.zeros((2, 2), dtype=np.uint8))
    xy = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    with pytest.raises(ValueError):
        rasterize_touched(xy, np.array([0, 3], dtype=np.int64), np.array([0, 1], dtype=np.int64), 0, 4, 0, 1, 1)
    with pytest.raises(ValueError):
        rasterize_touched(
            np.array([[np.nan, 0.0]], dtype=np.float64),
            np.array([0, 1], dtype=np.int64),
            np.array([0, 1], dtype=np.int64),
            2,
            2,
            0.0,
            2.0,
            1.0,
        )
    with pytest.raises(ValueError):
        rasterize_touched(xy, np.array([1, 3], dtype=np.int64), np.array([0, 1], dtype=np.int64), 2, 2, 0, 2, 1)


def test_pixel_kernels_are_thread_safe() -> None:
    mask = np.ascontiguousarray(np.eye(8, dtype=bool))
    expected = trace_mask(mask)
    xy, ring_offsets, polygon_offsets = expected
    burned = rasterize_touched(xy, ring_offsets, polygon_offsets, 8, 8, 0.0, 8.0, 1.0)

    def worker(_index: int) -> None:
        got = trace_mask(mask)
        for left, right in zip(got, expected):
            np.testing.assert_array_equal(left, right)
        np.testing.assert_array_equal(
            rasterize_touched(xy, ring_offsets, polygon_offsets, 8, 8, 0.0, 8.0, 1.0),
            burned,
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, range(24)))
