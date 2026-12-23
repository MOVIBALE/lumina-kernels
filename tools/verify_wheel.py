"""Verify wheel contents or the installed lumina_kernels extension."""

from __future__ import annotations

import argparse
from email.parser import Parser
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
import zipfile

import numpy as np

LICENSE_NAMES = ("LICENSE", "LICENSE.nanobind", "LICENSE.robin-map")
GLIBC_MAX = (2, 28)
GLIBCXX_MAX = (3, 4, 25)
CXXABI_MAX = (1, 3, 11)
ALLOWED_NEEDED = {
    "ld-linux-x86-64.so.2",
    "libc.so.6",
    "libdl.so.2",
    "libgcc_s.so.1",
    "libm.so.6",
    "libpthread.so.0",
    "librt.so.1",
    "libstdc++.so.6",
}
VERSION_RE = re.compile(
    r"\b(GLIBC|GLIBCXX|CXXABI)_([0-9]+(?:\.[0-9]+)*)\b"
)


def _version_tuple(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split("."))


def _exceeds(found: tuple[int, ...], limit: tuple[int, ...]) -> bool:
    width = max(len(found), len(limit))
    padded_found = found + (0,) * (width - len(found))
    padded_limit = limit + (0,) * (width - len(limit))
    return padded_found > padded_limit


def _run_readelf(args: list[str]) -> str:
    completed = subprocess.run(
        ["readelf", *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout


def verify_linux_elf(path: Path, *, check_manylinux_symbols: bool = True) -> None:
    dynamic = _run_readelf(["-d", str(path)])
    needed = re.findall(r"Shared library: \[([^\]]+)\]", dynamic)
    unexpected = [name for name in needed if name not in ALLOWED_NEEDED]
    assert not unexpected, f"{path.name} depends on non-standard libraries: {unexpected}"

    if not check_manylinux_symbols:
        return

    symbols = _run_readelf(["-Ws", str(path)])
    offenders: list[str] = []
    for line in symbols.splitlines():
        if " UND " not in f" {line} ":
            continue
        for kind, version in VERSION_RE.findall(line):
            parsed = _version_tuple(version)
            if kind == "GLIBC" and _exceeds(parsed, GLIBC_MAX):
                offenders.append(f"{kind}_{version}")
            elif kind == "GLIBCXX" and _exceeds(parsed, GLIBCXX_MAX):
                offenders.append(f"{kind}_{version}")
            elif kind == "CXXABI" and _exceeds(parsed, CXXABI_MAX):
                offenders.append(f"{kind}_{version}")
    assert not offenders, (
        f"{path.name} requires symbols newer than "
        f"GLIBC_2.28 / GLIBCXX_3.4.25 / CXXABI_1.3.11: {sorted(set(offenders))}"
    )


def verify_wheel(path: Path) -> None:
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        metadata_name = next(name for name in names if name.endswith(".dist-info/METADATA"))
        metadata = Parser().parsestr(archive.read(metadata_name).decode("utf-8"))
        assert metadata["Name"] == "lumina-kernels"
        assert metadata["Version"] == "0.1.1"
        assert metadata["License-Expression"] == "AGPL-3.0-only"
        assert metadata["Requires-Python"] == "<3.15,>=3.12" or metadata[
            "Requires-Python"
        ] == ">=3.12,<3.15"

        extensions = [
            name
            for name in names
            if Path(name).name.startswith("_kernels") and name.endswith((".so", ".pyd"))
        ]
        assert extensions, "wheel is missing the _kernels extension"
        for license_name in LICENSE_NAMES:
            assert any(Path(name).name == license_name for name in names), (
                f"wheel is missing {license_name}"
            )

        if platform.system() == "Linux":
            with tempfile.TemporaryDirectory(prefix="lumina-kernels-elf-") as directory:
                extracted = Path(directory) / Path(extensions[0]).name
                extracted.write_bytes(archive.read(extensions[0]))
                verify_linux_elf(extracted, check_manylinux_symbols="manylinux" in path.name)


def _assert_closed_mesh(vertices: np.ndarray, faces: np.ndarray) -> None:
    assert vertices.ndim == 2 and vertices.shape[1] == 3
    assert faces.ndim == 2 and faces.shape[1] == 3
    assert vertices.dtype == np.float32
    assert faces.dtype == np.uint32
    edges = np.concatenate(
        (faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]),
        axis=0,
    )
    edges.sort(axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    assert np.all(counts == 2)


def verify_installed_extension() -> None:
    import lumina_kernels

    mask = np.array(
        [
            [True, True, False, True],
            [True, True, False, True],
            [False, True, True, True],
        ],
        dtype=bool,
    )
    rectangles = lumina_kernels.merge_boolean_rectangles(mask)
    assert rectangles.dtype == np.int32
    assert rectangles.shape[1] == 4
    covered = np.zeros_like(mask, dtype=bool)
    for x0, y0, x1, y1 in rectangles:
        assert not covered[y0:y1, x0:x1].any()
        covered[y0:y1, x0:x1] = True
    np.testing.assert_array_equal(covered, mask)

    volume = np.zeros((1, 2, 2), dtype=bool)
    volume[0, 0, 0] = True
    volume[0, 0, 1] = True
    origins = np.array([[0, 0, 0], [3, 1, 2]], dtype=np.int64)
    vertices, faces, ranges, stats, unsafe = lumina_kernels.mesh_components(
        volume, origins, 4, False
    )
    assert ranges.shape == (2, 4)
    assert stats.shape == (3,)
    exposed, patches, _normalized = (int(value) for value in stats)
    assert exposed == 10
    assert patches >= 6
    _assert_closed_mesh(vertices, faces)
    assert unsafe.dtype == np.int64

    targets = np.array([[50.0, 2.6772, -79.7751]], dtype=np.float64)
    candidates = np.array(
        [
            [50.0, 0.0, -82.7485],
            [50.0, 2.6772, -79.7751],
        ],
        dtype=np.float64,
    )
    counts = np.array([5, 6], dtype=np.int16)
    reachable = np.array([True, False])
    indices, values, fixed = lumina_kernels.search_exact(
        targets, candidates, counts, reachable, 5, 6
    )
    assert indices.tolist() == [[0, 1]]
    assert values[0, 1] == 0.0
    np.testing.assert_allclose(values[0, 0], 2.0425, rtol=0, atol=5e-5)
    np.testing.assert_allclose(fixed[0], values[0, 0], rtol=0, atol=1e-12)

    mask = np.array([[True, False], [False, True]], dtype=bool)
    xy, ring_offsets, polygon_offsets = lumina_kernels.trace_mask(mask)
    assert xy.dtype == np.float64 and xy.shape[1] == 2
    assert ring_offsets.dtype == np.int64 and polygon_offsets.dtype == np.int64
    assert polygon_offsets[0] == 0 and polygon_offsets[-1] == len(ring_offsets) - 1
    world = xy.copy()
    world[:, 1] = 2.0 - world[:, 1]
    burned = lumina_kernels.rasterize_touched(
        world, ring_offsets, polygon_offsets, 2, 2, 0.0, 2.0, 1.0
    )
    assert burned.dtype == np.bool_ and burned.shape == (2, 2)
    np.testing.assert_array_equal(burned, mask)

    vertices = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]], dtype=np.float64)
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    depth = np.full(16, -np.inf)
    top = np.zeros((16, 4), dtype=np.uint8)
    pick = np.zeros((16, 4), dtype=np.uint8)
    lumina_kernels.project_plate(
        vertices, faces, (9, 8, 7), 1, None, (0.5, 0.5), 2.0, depth, top, pick
    )
    assert np.isfinite(depth).any()
    assert top[:, 3].max() == 255
    assert pick[:, 3].max() == 255


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("wheel", nargs="?", type=Path)
    parser.add_argument("--contents-only", action="store_true")
    parser.add_argument("--installed", action="store_true")
    args = parser.parse_args()
    if args.contents_only and args.wheel is None:
        parser.error("--contents-only requires a wheel path")
    if args.wheel is not None:
        verify_wheel(args.wheel)
    if args.installed or not args.contents_only:
        verify_installed_extension()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001 - CLI surfaces assertion context
        print(f"verify_wheel failed: {exc}", file=sys.stderr)
        raise
