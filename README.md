# lumina-kernels

Native C++20 / nanobind CPU kernels for indexed layered surfaces and exhaustive CIEDE2000 material search.

This repository holds the independent `lumina-kernels` package: the compiled extension, Python bindings, tests, and multi-platform wheel workflow. License: **AGPL-3.0-only**. Third-party compile-time headers keep their own files: nanobind (BSD-3-Clause) and robin-map (MIT).

**Version:** `0.1.1` · **Python:** CPython `3.12`, `3.13`, `3.14`

## Installation

Wheels are built by GitHub Actions for review. Install from a local checkout or from a downloaded wheel artifact:

```bash
git clone https://github.com/MOVIBALE/lumina-kernels.git
cd lumina-kernels
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

A C++20 compiler is required when building from source (Apple Clang, GCC, or MSVC).

## API

Inputs are C-contiguous CPU NumPy arrays. Keep them unchanged until the call returns. The kernels release the GIL and leave parallel scheduling to the caller.

- `merge_boolean_rectangles(mask)` covers a boolean plane in row-major greedy order and returns int32 rectangles `[x, y, x_end, y_end]`.
- `mesh_components(mask, origins, height, normalize)` takes a six-connected boolean Z/Y/X component and int64 XYZ origins. It returns float32 vertices, uint32 triangles, half-open vertex/face ranges, per-template counts (exposed faces, patches, subdivided contacts) and exact doubled coordinates needing a float32 collision audit.
- `search_exact(targets, candidates, counts, reachable, minimum, maximum)` accepts float64 Lab rows, int16 layer counts and a boolean fixed-maximum mask. It returns stable catalog indices, cumulative ΔE00 and the independent fixed-maximum baseline.
- `trace_mask(mask, flip_y=False)` traces 4-connected foreground components of a boolean plane into pixel-corner rings and returns float64 `xy`, int64 `ring_offsets` and int64 `polygon_offsets`.
- `rasterize_touched(xy, ring_offsets, polygon_offsets, height, width, west, north, pixel_size)` burns packed polygons with all-touched coverage and returns a boolean mask.
- `project_plate(vertices, faces, rgb, identify_id, transform, center, scale, depth, top, pick)` projects triangles into writable plate buffers. Vertices may be float32 or float64; faces may be uint32 or int64.

```python
import numpy as np
from lumina_kernels import merge_boolean_rectangles, mesh_components, search_exact, trace_mask

mask = np.array([[True, True, False], [True, False, False]], dtype=bool)
print(merge_boolean_rectangles(mask))

volume = np.zeros((1, 1, 1), dtype=bool)
volume[0, 0, 0] = True
origins = np.array([[0, 0, 0]], dtype=np.int64)
vertices, faces, ranges, stats, unsafe = mesh_components(volume, origins, 1, False)

targets = np.array([[50.0, 2.6772, -79.7751]], dtype=np.float64)
candidates = np.array([[50.0, 0.0, -82.7485]], dtype=np.float64)
counts = np.array([5], dtype=np.int16)
reachable = np.array([True])
indices, delta_e00, fixed_max = search_exact(targets, candidates, counts, reachable, 5, 5)
```

## Tests

```bash
python -m pip install ".[test]"
python tools/verify_wheel.py --installed
python -m pytest tests -q
```

`tools/verify_wheel.py --contents-only <wheel>` checks that a wheel contains the native extension and the three license files. On Linux it also inspects ELF symbol versions against the `manylinux_2_28` baseline (`GLIBC_2.28`, `GLIBCXX_3.4.25`, `CXXABI_1.3.11`).

## License

`lumina-kernels` is licensed under AGPL-3.0-only. See `LICENSE`, `LICENSE.nanobind`, and `LICENSE.robin-map`.
