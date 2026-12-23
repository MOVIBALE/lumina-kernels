"""Exact CPU kernels for Lumina-Layers."""

from ._kernels import (
    merge_boolean_rectangles,
    mesh_components,
    rasterize_touched,
    search_exact,
    trace_mask,
)
from ._kernels import project_plate as _project_plate

ENGINE = "native"
__all__ = [
    "ENGINE",
    "merge_boolean_rectangles",
    "mesh_components",
    "search_exact",
    "trace_mask",
    "rasterize_touched",
    "project_plate",
]

_IDENTITY_TRANSFORM = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)


def project_plate(
    vertices,
    faces,
    rgb,
    identify_id,
    transform,
    center,
    scale,
    depth,
    top,
    pick,
):
    """Rasterize one mesh into plate depth, top-color and pick buffers."""
    if transform is None:
        transform = _IDENTITY_TRANSFORM
    else:
        transform = tuple(float(value) for value in transform)
    return _project_plate(
        vertices,
        faces,
        tuple(int(channel) for channel in rgb),
        int(identify_id),
        transform,
        (float(center[0]), float(center[1])),
        float(scale),
        depth,
        top,
        pick,
    )
