# Copyright 2024, UChicago Argonne, LLC
# All Rights Reserved
# Software Name: NEML2 -- the New Engineering material Model Library, version 2
# By: Argonne National Laboratory
# OPEN SOURCE LICENSE (MIT)
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""Inverse pole figure (IPF) fundamental sectors and per-orientation reduction.

The IPF of a sample direction :math:`\\mathbf{d}` is the crystal direction
:math:`\\mathbf{c} = \\mathbf{R}^T \\mathbf{d}`, where :math:`\\mathbf{R}` is the
crystal -> sample orientation, folded into the fundamental sector of the crystal's
Laue group. Unlike :func:`neml2.texture.inverse_pole_figure_points` (which filters a
ragged set of symmetry-equivalent points), :func:`reduce_to_fundamental_sector`
returns exactly one representative per input, in input order and batch shape, so a
color can be traced back to its orientation.

Only the 11 Laue groups are supported: :func:`neml2.ops.symmetry` provides the 11
proper rotation groups, and adding inversion yields the Laue groups. Diffraction
(EBSD / HEDM) cannot detect inversion, so IPF maps are colored on Laue groups.

The sectors are expressed in the neml2 Cartesian crystal frame of
:func:`neml2.ops.symmetry`: the c axis is :math:`z`, and for the hexagonal /
trigonal classes the azimuth 0 edge of the sector is the :math:`x` axis. For the
monoclinic class (``"2"``, 2/m) the two-fold axis is :math:`y`.

Typed inputs and outputs: orientations are ``MRP`` / ``R2`` and directions are
``Vec``. :func:`ipf_crystal_directions` and :func:`reduce_to_fundamental_sector`
return a ``Vec`` that keeps the input's sub-batch and K metadata. The per-point
selection among symmetry images and the color math work on raw ``(..., 3)`` tensors
(``# data-ok texture``), and :func:`ipf_rgb` returns raw RGB for plotting.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import cache
from typing import TYPE_CHECKING

import torch

from neml2.ops import symmetry
from neml2.types import MRP, R2, Vec, euler_rodrigues, rotate, unit

if TYPE_CHECKING:
    from neml2.texture.ipf_color import IPFColorKey

#: Laue group (Hermann-Mauguin) -> neml2 orbifold of its proper rotation subgroup.
LAUE_GROUPS: dict[str, str] = {
    "m-3m": "432",
    "m-3": "23",
    "6/mmm": "622",
    "6/m": "6",
    "-3m": "32",
    "-3": "3",
    "4/mmm": "42",
    "4/m": "4",
    "mmm": "222",
    "2/m": "2",
    "-1": "1",
}

_ORBIFOLD_TO_LAUE = {v: k for k, v in LAUE_GROUPS.items()}

#: Tolerance on the half-space tests that define a sector (float64; lower
#: precisions use :func:`sector_tolerance`).
SECTOR_TOL = 1e-9

# Fixed generic direction used to break ties between distinct symmetry images that
# are equally near the sector center (points on a sector edge). Any direction off
# every symmetry element works; the choice only has to be the same for every input.
_TIE_BREAK = (0.2672612419124244, 0.5345224838248488, 0.8017837257372732)


def sector_tolerance(dtype: torch.dtype) -> float:
    """Half-space test tolerance for ``dtype``: ``SECTOR_TOL`` or ``64 eps``, if larger."""
    return max(SECTOR_TOL, 64.0 * torch.finfo(dtype).eps)


#: Directions per chunk in :func:`reduce_to_fundamental_sector_raw`.
REDUCE_CHUNK = 1 << 18


def laue_orbifold(crystal_symmetry: str) -> str:
    """The neml2 orbifold name for a Laue group given by either name.

    Args:
        crystal_symmetry: a neml2 orbifold (``"432"``, ``"622"``, ...) or the
            Hermann-Mauguin Laue symbol (``"m-3m"``, ``"6/mmm"``, ...).

    Returns:
        The orbifold name used by :func:`neml2.ops.symmetry`.
    """
    if crystal_symmetry in _ORBIFOLD_TO_LAUE:
        return crystal_symmetry
    if crystal_symmetry in LAUE_GROUPS:
        return LAUE_GROUPS[crystal_symmetry]
    raise ValueError(
        f"Unknown crystal symmetry {crystal_symmetry!r}; expected an orbifold "
        f"{tuple(_ORBIFOLD_TO_LAUE)} or a Laue symbol {tuple(LAUE_GROUPS)}"
    )


def laue_name(crystal_symmetry: str) -> str:
    """The Hermann-Mauguin Laue symbol for a crystal symmetry given by either name."""
    return _ORBIFOLD_TO_LAUE[laue_orbifold(crystal_symmetry)]


def _wedge(delta_deg: float) -> list[list[float]]:
    """Upper-hemisphere wedge ``0 <= azimuth <= delta`` (MTEX ``fundamentalSector``)."""
    d = math.radians(delta_deg)
    return [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [math.sin(d), -math.cos(d), 0.0]]


# Fundamental sector normals (half spaces n . v >= 0) in the neml2 crystal frame,
# following MTEX ``symmetry/fundamentalSector`` with the a axis (or, for the
# frame-free classes, x) at azimuth 0.
_SECTOR_NORMALS: dict[str, list[list[float]]] = {
    "432": [[1.0, -1.0, 0.0], [-1.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
    "23": [[0.0, -1.0, 1.0], [-1.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    "622": _wedge(30.0),
    "6": _wedge(60.0),
    "32": _wedge(60.0),
    "3": _wedge(120.0),
    "42": _wedge(45.0),
    "4": _wedge(90.0),
    "222": _wedge(90.0),
    "2": [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
    "1": [[0.0, 0.0, 1.0]],
}

# Azimuth range (radians) of each sector, used by the polar-angle color keys.
_SECTOR_AZIMUTH: dict[str, tuple[float, float]] = {
    "432": (0.0, math.pi / 4),
    "23": (0.0, math.pi / 2),
    "622": (0.0, math.pi / 6),
    "6": (0.0, math.pi / 3),
    "32": (0.0, math.pi / 3),
    "3": (0.0, 2 * math.pi / 3),
    "42": (0.0, math.pi / 4),
    "4": (0.0, math.pi / 2),
    "222": (0.0, math.pi / 2),
    "2": (0.0, math.pi),
    "1": (0.0, 2 * math.pi),
}


def _unit(x: torch.Tensor) -> torch.Tensor:
    return x / torch.linalg.vector_norm(x, dim=-1, keepdim=True)


def sector_vertices(normals: torch.Tensor, tol: float = 1e-7) -> torch.Tensor:
    """Vertices ``(k, 3)`` of the spherical polygon ``{v : n_i . v >= 0}``.

    Every pairwise great-circle intersection that satisfies all half spaces,
    de-duplicated. Empty for a hemisphere; two antipodal points for a lune.
    """
    n = normals.shape[0]
    cand = []
    for i in range(n):
        for j in range(i + 1, n):
            c = torch.linalg.cross(normals[i], normals[j])
            norm = torch.linalg.vector_norm(c)
            if norm < tol:
                continue
            c = c / norm
            cand.extend([c, -c])
    if not cand:
        return normals.new_zeros((0, 3))
    pts = torch.stack(cand)
    inside = (pts @ normals.T >= -tol).all(dim=-1)
    pts = pts[inside]
    keep: list[torch.Tensor] = []
    for p in pts:
        if all(torch.linalg.vector_norm(p - q) > 1e-6 for q in keep):
            keep.append(p)
    return torch.stack(keep) if keep else normals.new_zeros((0, 3))


def sector_center(normals: torch.Tensor) -> torch.Tensor:
    """Center of a spherical polygon, following MTEX ``sphericalRegion.center``.

    * one normal: the normal itself;
    * fewer than three vertices: the normalized mean of the two normals that are
      farthest apart;
    * three vertices: the normalized mean of the vertices;
    * more vertices: the normalized mean of a uniform point set on the polygon.
    """
    if normals.shape[0] < 2:
        return _unit(normals[0])
    v = sector_vertices(normals)
    if v.shape[0] < 3:
        cosines = normals @ normals.T
        idx = int(torch.argmin(cosines))
        i, j = divmod(idx, normals.shape[0])
        return _unit(normals[i] + normals[j])
    if v.shape[0] == 3:
        return _unit(v.sum(dim=0))
    # uniform (Fibonacci) points on the sphere, restricted to the polygon
    npts = 400_000
    k = torch.arange(npts, dtype=normals.dtype, device=normals.device) + 0.5
    z = 1.0 - 2.0 * k / npts
    phi = k * math.pi * (3.0 - math.sqrt(5.0))
    r = torch.sqrt(1.0 - z * z)
    pts = torch.stack([r * torch.cos(phi), r * torch.sin(phi), z], dim=-1)
    inside = (pts @ normals.T >= 0).all(dim=-1)
    c = pts[inside].mean(dim=0)
    if torch.linalg.vector_norm(c) < 1e-4:
        return normals.new_tensor([0.0, 0.0, 1.0])
    return _unit(c)


class FundamentalSector:
    """The IPF fundamental sector of a Laue group in the neml2 crystal frame.

    Args:
        crystal_symmetry: orbifold (``"432"``) or Laue symbol (``"m-3m"``).
        extra_normals: optional additional half-space normals (used, e.g., by the
            MTEX HSV key to split a sector into white / black halves).

    Attributes:
        orbifold: the neml2 orbifold name.
        laue: the Hermann-Mauguin Laue symbol.
        normals: ``(k, 3)`` float64 unit normals; the sector is ``n . v >= 0``.
        vertices: ``(m, 3)`` float64 vertices (``m = 0`` for a hemisphere).
        center: ``(3,)`` float64 center (MTEX rule, see :func:`sector_center`).
        azimuth_range: ``(min, max)`` azimuth of the sector, radians.
    """

    def __init__(
        self, crystal_symmetry: str, extra_normals: Sequence[Sequence[float]] | None = None
    ):
        self.orbifold = laue_orbifold(crystal_symmetry)
        self.laue = _ORBIFOLD_TO_LAUE[self.orbifold]
        rows = list(_SECTOR_NORMALS[self.orbifold])
        if extra_normals is not None:
            rows += [list(r) for r in extra_normals]
        self.normals = _unit(torch.tensor(rows, dtype=torch.float64))
        self.vertices = sector_vertices(self.normals)
        self.center = sector_center(self.normals)
        self.azimuth_range = _SECTOR_AZIMUTH[self.orbifold]

    def contains(self, v: torch.Tensor, tol: float | None = None) -> torch.Tensor:
        """Boolean mask of the raw ``(..., 3)`` directions inside the sector.

        ``tol`` defaults to :func:`sector_tolerance` of ``v``'s dtype.
        """
        tol = sector_tolerance(v.dtype) if tol is None else tol
        n = self.normals.to(device=v.device, dtype=v.dtype)
        return (v @ n.T >= -tol).all(dim=-1)

    def __repr__(self) -> str:
        return f"FundamentalSector({self.laue!r})"


@cache
def fundamental_sector(crystal_symmetry: str) -> FundamentalSector:
    """The (cached) :class:`FundamentalSector` of a Laue group."""
    return FundamentalSector(laue_orbifold(crystal_symmetry))


def laue_operators(
    crystal_symmetry: str, *, dtype: torch.dtype, device: torch.device | str
) -> torch.Tensor:
    """Raw ``(2 n, 3, 3)`` Laue-group operators: the proper rotations and their negatives."""
    ops = symmetry(laue_orbifold(crystal_symmetry), device=device).data  # data-ok texture
    ops = ops.to(dtype=dtype)
    return torch.cat([ops, -ops], dim=0)


def _as_direction_tensor(directions: Vec | torch.Tensor | Sequence[float]) -> torch.Tensor:
    """Raw ``(..., 3)`` floating-point tensor (integers become the default dtype)."""
    if isinstance(directions, Vec):
        v = directions.data  # data-ok texture
    else:
        v = torch.as_tensor(directions)
    if not torch.is_floating_point(v):
        v = v.to(torch.get_default_dtype())
    return v


def reduce_to_fundamental_sector_raw(
    v: torch.Tensor,
    crystal_symmetry: str,
    sector: FundamentalSector | None = None,
) -> torch.Tensor:
    """Raw-tensor core of :func:`reduce_to_fundamental_sector` (``(..., 3)`` in and out).

    Large inputs are processed in chunks of ``REDUCE_CHUNK`` directions so the
    ``(n, S, 3)`` candidate set stays bounded in memory.

    Selection rule, which depends only on the symmetry orbit (not on which
    equivalent direction is passed in): among the images inside the sector, keep
    those nearest the sector center (within the tolerance), then the one with the
    largest component along a fixed generic direction. If no image passes the
    half-space test, the same rule is applied to all images.
    """
    sector = sector if sector is not None else fundamental_sector(crystal_symmetry)
    if not torch.is_floating_point(v):
        v = v.to(torch.get_default_dtype())
    shape = v.shape
    v = _unit(v).reshape(-1, 3)
    tol = sector_tolerance(v.dtype)
    ops = laue_operators(crystal_symmetry, dtype=v.dtype, device=v.device)  # (S, 3, 3)
    nops = ops.shape[0]
    # cand[n, s, i] = sum_j ops[s, i, j] v[n, j]  as one (n, 3) @ (3, 3 S) product
    opmat = ops.reshape(nops * 3, 3).T.contiguous()
    center = sector.center.to(device=v.device, dtype=v.dtype)
    normals = sector.normals.to(device=v.device, dtype=v.dtype)
    tie = torch.tensor(_TIE_BREAK, device=v.device, dtype=v.dtype)
    out = torch.empty_like(v)
    for start in range(0, v.shape[0], REDUCE_CHUNK):
        chunk = v[start : start + REDUCE_CHUNK]
        cand = (chunk @ opmat).reshape(-1, nops, 3)
        score = cand @ center  # nearness to the sector center
        inside = ((cand @ normals.T) >= -tol).all(dim=-1)
        # no image inside (should not happen within tol): consider every image
        inside = inside | ~inside.any(dim=-1, keepdim=True)
        neg_inf = torch.full_like(score, -math.inf)
        best = torch.where(inside, score, neg_inf).amax(dim=-1, keepdim=True)
        # the in-sector images nearest the center, then a fixed tie-break direction
        near = inside & (score >= best - tol)
        pick = torch.where(near, cand @ tie, neg_inf).argmax(dim=-1)
        rows = torch.arange(cand.shape[0], device=v.device)
        out[start : start + REDUCE_CHUNK] = cand[rows, pick]
    return out.reshape(shape)


def reduce_to_fundamental_sector(
    directions: Vec | torch.Tensor,
    crystal_symmetry: str,
    sector: FundamentalSector | None = None,
) -> Vec:
    """Fold crystal directions into the IPF fundamental sector, one per input.

    Each direction is replaced by its Laue-group image (proper rotations and
    inversion) that lies in the sector; among several images on the sector boundary
    the one nearest the sector center is kept (MTEX ``project2FundamentalRegion``),
    and remaining ties are broken by a fixed direction so that every
    symmetry-equivalent input gives the same result. The batch shape, order, device
    and dtype of the input are preserved, so the result maps one-to-one back to the
    input; a ``Vec`` input also keeps its sub-batch and K metadata. Integer input is
    converted to the default floating-point dtype.

    Args:
        directions: ``Vec`` (or raw ``(..., 3)`` tensor) of crystal directions; need
            not be unit.
        crystal_symmetry: orbifold (``"432"``) or Laue symbol (``"m-3m"``).
        sector: optional sector override (defaults to
            :func:`fundamental_sector` of ``crystal_symmetry``).

    Returns:
        ``Vec`` of unit directions in the sector, same batch shape as the input.
    """
    raw = reduce_to_fundamental_sector_raw(
        _as_direction_tensor(directions), crystal_symmetry, sector
    )
    if isinstance(directions, Vec):
        return directions._rewrap(raw, sub_batch_ndim=directions.sub_batch_ndim)
    return Vec(raw)


def _orientation_matrices(orientations: MRP | R2 | torch.Tensor) -> R2:
    """Typed ``R2`` rotation matrices; a raw tensor is read as MRPs (``(..., 3)``)."""
    if isinstance(orientations, R2):
        return orientations
    if not isinstance(orientations, MRP):
        t = torch.as_tensor(orientations)
        if not torch.is_floating_point(t):
            t = t.to(torch.get_default_dtype())
        orientations = MRP(t)
    return euler_rodrigues(orientations)


def _as_vec(x: Vec | torch.Tensor | Sequence[float], like: R2) -> Vec:
    if isinstance(x, Vec):
        return x.to(dtype=like.dtype, device=like.device)
    return Vec(torch.as_tensor(x, dtype=like.dtype, device=like.device))


def _as_r2(x: R2 | torch.Tensor | Sequence[Sequence[float]], like: R2) -> R2:
    if isinstance(x, R2):
        return x.to(dtype=like.dtype, device=like.device)
    return R2(torch.as_tensor(x, dtype=like.dtype, device=like.device))


def ipf_crystal_directions(
    orientations: MRP | R2 | torch.Tensor,
    sample_direction: Vec | torch.Tensor | Sequence[float],
    crystal_frame: R2 | torch.Tensor | Sequence[Sequence[float]] | None = None,
) -> Vec:
    """Crystal directions :math:`\\mathbf{R}^T \\mathbf{d}` parallel to a sample direction.

    Args:
        orientations: crystal -> sample orientations, ``MRP`` or rotation-matrix
            ``R2``, any batch shape. A raw ``(..., 3)`` tensor is read as MRPs.
        sample_direction: the sample direction :math:`\\mathbf{d}` (e.g. ``[0, 0, 1]``
            for IPF-Z); normalized internally. A batch of directions must broadcast
            with the orientations.
        crystal_frame: optional rotation :math:`\\mathbf{F}` from the orientations'
            crystal frame to the neml2 symmetry frame; the result is
            :math:`\\mathbf{F}\\mathbf{R}^T\\mathbf{d}`. See :func:`ipf_rgb`.

    Returns:
        ``Vec`` of unit crystal directions with the broadcast batch shape of the
        orientations and the sample direction, keeping their sub-batch metadata.
    """
    R = _orientation_matrices(orientations)
    d = unit(_as_vec(sample_direction, R))
    c = rotate(d, R.base.transpose())
    if crystal_frame is not None:
        c = rotate(c, _as_r2(crystal_frame, R))
    return unit(c)


def frame_rotation_z(angle_deg: float, *, dtype=torch.float64, device=None) -> R2:
    """Rotation by ``angle_deg`` about the c (z) axis, as an ``R2`` crystal frame.

    For example ``frame_rotation_z(-30)`` maps EDAX/TSL trigonal (-3m, 2-fold axes
    along x) data onto the neml2 ``"32"`` frame (2-fold axes at 30 / 90 / 150 deg).
    """
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    return R2(
        torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=dtype, device=device)
    )


def ipf_rgb(
    orientations: MRP | R2 | torch.Tensor,
    sample_direction: Vec | torch.Tensor | Sequence[float],
    crystal_symmetry: str,
    key: str | IPFColorKey = "tsl",
    crystal_frame: R2 | torch.Tensor | Sequence[Sequence[float]] | None = None,
    **key_kwargs,
) -> torch.Tensor:
    """Per-orientation IPF colors.

    Computes :math:`\\mathbf{R}^T\\mathbf{d}`, folds it into the fundamental sector of
    ``crystal_symmetry`` and colors it with the chosen key. Everything runs batched
    on the orientations' device and in their dtype (use CUDA tensors for GPU).

    Args:
        orientations: crystal -> sample orientations, ``MRP`` or ``R2``, any batch
            shape. A raw ``(..., 3)`` tensor is read as MRPs.
        sample_direction: sample direction of the IPF (``[0, 0, 1]`` = IPF-Z); a
            batch of directions must broadcast with the orientations.
        crystal_symmetry: orbifold (``"432"``) or Laue symbol (``"m-3m"``).
        key: color key name (see :data:`neml2.texture.ipf_color_keys`) or an
            :class:`~neml2.texture.IPFColorKey` instance.
        crystal_frame: optional rotation from the orientations' crystal frame to the
            neml2 symmetry frame (see below).
        **key_kwargs: options forwarded to the key constructor when ``key`` is a name.

    Returns:
        Raw tensor of shape ``batch + (3,)`` with RGB in ``[0, 1]``.

    Crystal frames: the symmetry operators of :func:`neml2.ops.symmetry` fix the
    crystal frame. Checked against EDAX OIM output: cubic, tetragonal,
    orthorhombic, hexagonal (6/m, 6/mmm),
    trigonal -3, b-unique monoclinic and triclinic orientations from EDAX/TSL
    ``.ang`` files (Bunge Euler angles) need no frame change. EDAX/TSL trigonal -3m
    puts its 2-fold axes along x while neml2's ``"32"`` puts them at 30 / 90 / 150
    degrees: pass ``crystal_frame=frame_rotation_z(-30)``. neml2's ``"2"`` is the
    b-unique monoclinic setting (2-fold axis along y); c-unique data can be passed
    with a ``crystal_frame`` that rotates z onto y, but the colors then follow the
    b-unique sector.
    """
    from neml2.texture.ipf_color import get_ipf_color_key  # noqa: PLC0415

    color_key = get_ipf_color_key(key, **key_kwargs)
    c = ipf_crystal_directions(orientations, sample_direction, crystal_frame)
    return color_key(c, crystal_symmetry)
