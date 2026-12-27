"""Cortical maps of one value per region, drawn with Matplotlib on an inflated surface.

:func:`load_cortical_surfaces` reads the meshes once; :func:`plot_cortical_maps` draws a
row of views per map, and :func:`plot_cortical_view` a single view.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, NamedTuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PolyCollection
from matplotlib.colors import Colormap, Normalize

from .theme import DIVERGING, figure_size

# (hemisphere, medial) of each view, in drawing order.
CORTICAL_VIEWS: tuple[tuple[Literal["lh", "rh"], bool], ...] = (
    ("lh", False),
    ("rh", False),
    ("lh", True),
    ("rh", True),
)


class HemisphereMesh(NamedTuple):
    """Mesh of one hemisphere, with the region index (-1: none) of each vertex."""

    vertices: np.ndarray
    triangles: np.ndarray
    regions: np.ndarray
    sulcal_depth: np.ndarray


CorticalSurfaces = tuple[HemisphereMesh, HemisphereMesh]


def load_cortical_surfaces(
    subjects_dir: str | Path,
    regions: Sequence[str],
    subject: str = "fsaverage",
    parcellation: str = "HCPMMP1",
    surface: str = "inflated",
    spacing: str = "oct6",
) -> CorticalSurfaces:
    """Load the left and right meshes of ``subject`` and the region of each vertex.

    Parameters
    ----------
    subjects_dir
        FreeSurfer subjects directory.
    regions
        Label names of the parcellation, in the order of the values to draw.
    subject
        Subject whose surface is drawn.
    parcellation
        Name of the annotation that defines the regions.
    surface
        Surface geometry, for example ``"inflated"``.
    spacing
        Source spacing of :func:`mne.setup_source_space` that sets how fine the
        triangles are.
    """
    import mne

    kwargs = {"subjects_dir": subjects_dir, "verbose": False}
    sources = mne.setup_source_space(subject, spacing=spacing, add_dist=False, **kwargs)
    labels = mne.read_labels_from_annot(subject, parcellation, **kwargs)
    region_index = {str(name): i for i, name in enumerate(regions)}
    surf_dir = Path(subjects_dir) / subject / "surf"
    meshes = []
    for source, hemi in zip(sources, ("lh", "rh"), strict=True):
        vertices = np.asarray(
            mne.read_surface(surf_dir / f"{hemi}.{surface}")[0], float
        )
        depth = mne.surface.read_curvature(surf_dir / f"{hemi}.sulc", binary=False)
        vertex_regions = np.full(len(vertices), -1, dtype=np.int32)
        for label in labels:
            if label.hemi == hemi and label.name in region_index:
                vertex_regions[label.vertices] = region_index[label.name]
        triangles = np.asarray(source["use_tris"], dtype=np.int32)
        meshes.append(
            HemisphereMesh(vertices, triangles, vertex_regions, np.asarray(depth))
        )
    return meshes[0], meshes[1]


def color_regions(
    maps: Sequence[Sequence[float] | np.ndarray], cmap: str | Colormap = DIVERGING
) -> tuple[list[np.ndarray], ScalarMappable]:
    """RGB of every region for each map, on one color scale symmetric around zero.

    A region without a finite value gets no color. The second output is the scale, for
    a color bar.
    """
    values = np.asarray(maps, dtype=float)
    limit = np.max(np.abs(values), where=np.isfinite(values), initial=0.0) or 1.0
    scale = ScalarMappable(norm=Normalize(-limit, limit), cmap=cmap)
    colors = [
        np.where(np.isfinite(row)[:, None], scale.to_rgba(row)[..., :3], np.nan)
        for row in values
    ]
    return colors, scale


def plot_cortical_view(
    surfaces: CorticalSurfaces,
    colors: np.ndarray,
    hemi: Literal["lh", "rh"],
    medial: bool = False,
    ax: plt.Axes | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Draw one hemisphere, seen from its lateral or medial side.

    Parameters
    ----------
    surfaces
        Meshes from :func:`load_cortical_surfaces`.
    colors
        RGB of each region, for example from :func:`color_regions`. Regions with
        non-finite values show the gray cortex, with sulci darker than gyri.
    hemi
        ``"lh"`` or ``"rh"``.
    medial
        Show the medial side instead of the lateral side.
    ax
        Existing Matplotlib axes to draw into.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=figure_size(columns=1, aspect_ratio=0.7))
    forward = np.array([1.0 if (hemi == "rh") != medial else -1.0, 0.0, 0.0])
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(up, forward)
    vertices, triangles, regions, depth = surfaces[0 if hemi == "lh" else 1]
    corners = vertices[triangles]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    facing = (normals / np.where(norms > 0.0, norms, 1.0)) @ forward
    shade = 0.6 + 0.4 * np.clip(np.abs(facing), 0.0, 1.0) ** 0.8
    # Sulci (positive sulcal depth) in darker gray than gyri.
    gray = np.where(depth[triangles].mean(axis=1) > 0.0, 0.84, 0.93)
    face_colors = gray[:, None].repeat(3, axis=1)
    corner_regions = regions[triangles]
    known = np.flatnonzero((corner_regions >= 0).all(axis=1))
    region_colors = colors[corner_regions[known, 0]]
    painted = np.isfinite(region_colors).all(axis=1)
    face_colors[known[painted]] = region_colors[painted]
    back_to_front = np.argsort((corners @ forward).mean(axis=1))
    ax.add_collection(
        PolyCollection(
            np.stack([corners @ right, corners @ up], axis=-1)[back_to_front],
            facecolors=np.clip(face_colors * shade[:, None], 0.0, 1.0)[back_to_front],
            edgecolors="none",
            antialiased=False,
            rasterized=True,
        )
    )
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.axis("off")
    return ax.get_figure(), ax


def plot_cortical_maps(
    maps: Mapping[str, Sequence[float] | np.ndarray],
    surfaces: CorticalSurfaces,
    cmap: str | Colormap = DIVERGING,
    colorbar_label: str | None = None,
    axes: Any | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """Draw each map as one row of views, all on one color scale symmetric around zero.

    Parameters
    ----------
    maps
        Values of each map by its row label, one value per region; NaN shows no color.
    surfaces
        Meshes from :func:`load_cortical_surfaces`.
    cmap
        Colormap.
    colorbar_label
        Label of the shared color bar.
    axes
        Existing axes, one row per map and one column per view of ``CORTICAL_VIEWS``.

    Returns
    -------
    tuple[matplotlib.figure.Figure, numpy.ndarray]
        The figure and its axes.
    """
    if axes is None:
        _, axes = plt.subplots(
            len(maps),
            len(CORTICAL_VIEWS),
            squeeze=False,
            figsize=figure_size(columns=2, aspect_ratio=0.17 * len(maps)),
            constrained_layout=True,
        )
    axes = np.asarray(axes)
    fig = axes.flat[0].get_figure()
    colors, scale = color_regions(list(maps.values()), cmap=cmap)
    for row, label, region_colors in zip(axes, maps, colors, strict=True):
        for ax, (hemi, medial) in zip(row, CORTICAL_VIEWS, strict=True):
            plot_cortical_view(surfaces, region_colors, hemi, medial=medial, ax=ax)
        row[0].text(0, 0.5, label, ha="right", va="center", transform=row[0].transAxes)
    fig.colorbar(
        scale, ax=axes.ravel().tolist(), label=colorbar_label, shrink=0.5, aspect=25
    )
    return fig, axes


__all__ = [
    "CORTICAL_VIEWS",
    "CorticalSurfaces",
    "HemisphereMesh",
    "color_regions",
    "load_cortical_surfaces",
    "plot_cortical_maps",
    "plot_cortical_view",
]
