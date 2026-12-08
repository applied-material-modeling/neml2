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

"""IPF color keys: map crystal directions to RGB.

Every key takes crystal directions (``Vec`` or raw ``(..., 3)``) and a Laue group,
folds the directions into the fundamental sector (see
:func:`neml2.texture.reduce_to_fundamental_sector`) and returns RGB in ``[0, 1]`` as a
raw ``(..., 3)`` tensor on the input's device and dtype. All work is batched torch
code, so CUDA inputs are colored on the GPU.

* ``tsl`` (:class:`TSLKey`): EDAX/TSL OIM classic key, as implemented in
  BlueQuartz EbsdLib ``TSLColorKey``.
* ``oim_pu`` (:class:`OIMPerceptuallyUniformKey`): EDAX OIM v9 perceptually uniform
  palette, as implemented in W. Lenthe's ``orientation_coloring.hpp`` (vendored by
  EbsdLib ``PUCMColorKey``).
* ``mtex_hsv`` (:class:`MTEXHSVKey`): MTEX default ``ipfHSVKey`` (G. Nolze and
  R. Hielscher, J. Appl. Cryst. 49, 1786, 2016).
* ``mtex_tsl`` (:class:`MTEXTSLKey`): MTEX ``ipfTSLKey``.
* ``hkl`` (:class:`MTEXHKLKey`): MTEX ``ipfHKLKey`` ("as HKL Channel 5 does").
* ``mtex_spot`` (:class:`MTEXSpotKey`): MTEX ``ipfSpotKey``.
* ``corner_cosine`` (:class:`CornerCosineKey`): rescaled cosines to the three corners of
  the cubic standard triangle.

Vendor coverage: EDAX/TSL is ``tsl`` (classic) and ``oim_pu`` (v9). Oxford
Instruments (HKL Channel 5 / AZtec) publishes no algorithm; ``hkl`` is MTEX's
reproduction of Channel 5 and is the only open proxy. Bruker ESPRIT publishes no
algorithm either and has no key here; ``tsl`` is the closest common convention.

Only the 11 Laue groups are supported (see :mod:`neml2.texture.ipf`). The MTEX keys
follow MTEX ``develop`` (v7.2) source. Keys that are not continuous across the sector
boundary for a group warn, as MTEX does.

Raw-tensor boundary: the color math works on raw tensors (``# data-ok texture``).
"""

from __future__ import annotations

import colorsys
import math
import warnings
from collections.abc import Sequence
from typing import ClassVar

import torch

from neml2.texture.ipf import (
    FundamentalSector,
    _as_direction_tensor,
    _unit,
    fundamental_sector,
    laue_operators,
    laue_orbifold,
    reduce_to_fundamental_sector_raw,
)
from neml2.types import Vec

_ALL_ORBIFOLDS = ("432", "23", "622", "6", "32", "3", "42", "4", "222", "2", "1")
# Laue groups whose TSL / HKL-style key is discontinuous (MTEX ``warnNoTopologicalKey``).
_DISCONTINUOUS_POLAR = ("1", "2", "3", "32", "4", "6", "23")

# ---------------------------------------------------------------------------
# shared numerics
# ---------------------------------------------------------------------------


def _cross(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a, b = torch.broadcast_tensors(a, b)
    return torch.linalg.cross(a, b, dim=-1)


def _dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a * b).sum(dim=-1)


def _interp1(x: torch.Tensor, xp: torch.Tensor, fp: torch.Tensor) -> torch.Tensor:
    """Linear interpolation of ``fp(xp)`` at ``x`` (``xp`` increasing); clamps outside."""
    xc = x.clamp(xp[0], xp[-1])
    idx = torch.searchsorted(xp, xc.contiguous(), right=True).clamp(1, xp.numel() - 1)
    x0, x1 = xp[idx - 1], xp[idx]
    f0, f1 = fp[idx - 1], fp[idx]
    w = (xc - x0) / (x1 - x0)
    return f0 + w * (f1 - f0)


def hsv_to_rgb(h: torch.Tensor, s: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """HSV -> RGB (MATLAB ``hsv2rgb`` semantics, ``h`` in ``[0, 1]``)."""
    h6 = 6.0 * h
    out = []
    for n in (5.0, 3.0, 1.0):
        k = torch.remainder(n + h6, 6.0)
        out.append(v - v * s * torch.clamp(torch.minimum(k, 4.0 - k), 0.0, 1.0))
    return torch.stack(out, dim=-1)


def _mtex_hsl_to_hsv(
    h: torch.Tensor, s: torch.Tensor, lightness: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """MTEX ``hsl2hsv``."""
    ll = 2.0 * lightness
    ss = torch.where(ll <= 1.0, s * ll, s * (2.0 - ll))
    v = (ll + ss) / 2.0
    sv = torch.nan_to_num(2.0 * ss / (ll + ss), nan=0.0)
    return h, sv, v


_HUE_TABLES: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def _mtex_hue_table(dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """The MTEX ``ar2rgb`` hue-correction lookup table (widens yellow / cyan)."""
    key = (dtype, str(device))
    if key not in _HUE_TABLES:
        z = torch.linspace(0.0, 1.0, 1000, dtype=torch.float64)
        f = torch.full_like(z, 0.5)
        for c in (0.0, 0.6666, 0.3333):
            f = f + torch.exp(-200.0 * (torch.remainder(z - c + 0.5, 1.0) - 0.5) ** 2)
        f = torch.cumsum(f / f.sum(), dim=0)
        _HUE_TABLES[key] = (z.to(device=device, dtype=dtype), f.to(device=device, dtype=dtype))
    return _HUE_TABLES[key]


def _mtex_ar2rgb(
    omega: torch.Tensor,
    radius: torch.Tensor,
    gray: torch.Tensor | float,
    hue_correction: bool = True,
) -> torch.Tensor:
    """MTEX ``ar2rgb``: hue ``omega`` in ``[0, 1]``, lightness-like ``radius`` in ``[0, 1]``."""
    gray = torch.as_tensor(gray, dtype=radius.dtype, device=radius.device)
    lightness = (radius - 0.5) * gray + 0.5
    s = gray * (1.0 - torch.abs(2.0 * radius - 1.0)) / (1.0 - torch.abs(2.0 * lightness - 1.0))
    s = torch.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)
    h, sv, v = _mtex_hsl_to_hsv(omega, s, lightness)
    if hue_correction:
        z, f = _mtex_hue_table(radius.dtype, radius.device)
        h = _interp1(h, z, f)
    return hsv_to_rgb(h, sv, v)


# ---------------------------------------------------------------------------
# MTEX polar coordinates on a spherical region
# ---------------------------------------------------------------------------


def _rotate_about(u: torch.Tensor, k: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rotate ``u`` (``(3,)``, orthogonal to unit ``k``) about ``k`` by each ``angle``."""
    c = torch.cos(angle).unsqueeze(-1)
    s = torch.sin(angle).unsqueeze(-1)
    return u * c + torch.linalg.cross(k, u) * s


def _vec_angle(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    na = torch.linalg.vector_norm(a, dim=-1)
    nb = torch.linalg.vector_norm(b, dim=-1)
    return torch.acos(torch.clamp(_dot(a, b) / (na * nb), -1.0, 1.0))


class _MTEXPolar:
    """MTEX ``sphericalRegion/polarCoordinates`` for one region, center and reference.

    Geometry (normals, the ``correctAngle`` azimuth table) is built once in float64
    on the CPU and cached per (device, dtype).
    """

    def __init__(self, normals: torch.Tensor, center: torch.Tensor, ref: torch.Tensor):
        from neml2.texture.ipf import sector_vertices  # noqa: PLC0415

        self.normals = normals
        self.center = _unit(center)
        c = self.center
        z = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)

        def tangent_null(rx):
            return torch.linalg.vector_norm(rx - _dot(rx, c) * c) < 1e-10

        rx = z - c
        if tangent_null(rx):
            rx = ref - c
        if tangent_null(rx):
            # MTEX ``orth``: any vector orthogonal to the center
            trial = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
            if abs(float(_dot(trial, c))) > 0.9:
                trial = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
            rx = torch.linalg.cross(c, trial)
        rx = _unit(rx - _dot(rx, c) * c)
        ry = _unit(torch.linalg.cross(c, rx))
        self.rx, self.ry = rx, ry

        verts = sector_vertices(normals)
        self.mode = "plain"
        self.table: tuple[torch.Tensor, torch.Tensor] | None = None
        if verts.shape[0] > 0 and (_vec_angle(verts, c.expand_as(verts)) < 1e-8).any():
            raise NotImplementedError("MTEX polar coordinates with the center on a vertex")
        if (torch.abs(normals @ c) < 1e-8).any():
            self.mode = "boundary"
        elif verts.shape[0] > 0:
            self.mode = "corrected"
            self.table = self._correct_angle(verts)
        self._cache: dict[tuple, tuple] = {}

    def _calc_angle(self, v: torch.Tensor) -> torch.Tensor:
        dv = _unit(v - self.center)
        rho = torch.remainder(torch.atan2(_dot(self.ry, dv), _dot(self.rx, dv)), 2 * math.pi)
        return torch.nan_to_num(rho, nan=0.0)

    def _correct_angle(self, verts: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.center
        rho = torch.linspace(0.0, 2 * math.pi, 1000, dtype=torch.float64)
        rho_v = None
        if verts.shape[0] == 3:
            rho_v = self._calc_angle(verts)
            rho = torch.unique(torch.cat([rho, rho_v]))  # sorted
        base = _unit(torch.linalg.cross(self.rx, c))
        n = _rotate_about(base, c, rho)  # (m, 3)
        # distance from the center to the boundary at each azimuth
        cr = _cross(self.normals.unsqueeze(1), n.unsqueeze(0))  # (k, m, 3)
        omega = _vec_angle(cr, c.expand_as(cr)).min(dim=0).values
        d = (omega[:-1] + omega[1:]) / 2 * torch.diff(rho)
        if rho_v is not None:
            is_v = torch.isin(rho[:-1], rho_v)
            arc = torch.remainder(torch.cumsum(is_v.to(torch.int64), dim=0), 3)
            s = torch.zeros(3, dtype=torch.float64).index_add_(0, arc, d)
            d = d / s[arc] / 3
        omega = 2 * math.pi * torch.cumsum(torch.cat([d.new_zeros(1), d / d.sum()]), dim=0)
        return rho, omega

    def _on(self, dtype, device):
        key = (dtype, str(device))
        if key not in self._cache:
            t = None
            if self.table is not None:
                t = tuple(x.to(device=device, dtype=dtype) for x in self.table)
            self._cache[key] = (
                self.normals.to(device=device, dtype=dtype),
                self.center.to(device=device, dtype=dtype),
                self.rx.to(device=device, dtype=dtype),
                self.ry.to(device=device, dtype=dtype),
                t,
            )
        return self._cache[key]

    def __call__(self, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(r, rho)``: ``r`` = 1 at the center, 0 on the boundary; azimuth ``rho``."""
        normals, c, rx, ry, table = self._on(v.dtype, v.device)
        v = _unit(v)
        vxc = _unit(_cross(v, c))
        r = torch.full(v.shape[:-1], math.inf, dtype=v.dtype, device=v.device)
        for i in range(normals.shape[0]):
            bc = _unit(_cross(vxc, normals[i]))
            num = torch.acos(torch.clamp(_dot(-v, bc), -1.0, 1.0))
            den = torch.acos(torch.clamp(_dot(-c, bc), -1.0, 1.0))
            d = torch.nan_to_num(num / den, nan=1.0)
            r = torch.minimum(r, d)
        dv = _unit(v - c)
        rho = torch.remainder(torch.atan2(_dot(ry, dv), _dot(rx, dv)), 2 * math.pi)
        rho = torch.nan_to_num(rho, nan=0.0)
        if self.mode == "boundary":
            rho = torch.remainder(rho, math.pi) * 2
        elif self.mode == "corrected" and table is not None:
            rho = _interp1(rho, table[0], table[1])
        return r, rho


# ---------------------------------------------------------------------------
# key base class and registry
# ---------------------------------------------------------------------------


class IPFColorKey:
    """Base class of IPF color keys.

    Subclasses implement :meth:`color` on raw unit crystal directions; calling the
    key validates the Laue group, folds into the fundamental sector and clamps to
    ``[0, 1]``.
    """

    #: registry name
    name: ClassVar[str] = ""
    #: supported Laue groups (neml2 orbifold names)
    supported: ClassVar[tuple[str, ...]] = _ALL_ORBIFOLDS
    #: groups for which the key is discontinuous across the sector boundary
    discontinuous: ClassVar[tuple[str, ...]] = ()

    def __call__(self, directions: Vec | torch.Tensor, crystal_symmetry: str) -> torch.Tensor:
        """Color crystal directions.

        Args:
            directions: ``Vec`` or raw ``(..., 3)`` crystal directions (any length).
            crystal_symmetry: orbifold (``"432"``) or Laue symbol (``"m-3m"``).

        Returns:
            Raw ``(..., 3)`` RGB in ``[0, 1]``, same device / dtype as the input.
        """
        orbifold = laue_orbifold(crystal_symmetry)
        if orbifold not in self.supported:
            raise ValueError(
                f"IPF color key {self.name!r} does not support Laue group {orbifold!r}; "
                f"supported: {self.supported}"
            )
        if orbifold in self.discontinuous:
            warnings.warn(
                f"IPF color key {self.name!r} is not continuous for Laue group {orbifold!r}",
                stacklevel=2,
            )
        v = _as_direction_tensor(directions)
        if not torch.is_floating_point(v):
            v = v.to(torch.get_default_dtype())
        rgb = self.color(_unit(v), orbifold)
        return torch.clamp(torch.nan_to_num(rgb, nan=0.0), 0.0, 1.0)

    def color(self, v: torch.Tensor, orbifold: str) -> torch.Tensor:
        """Raw ``(..., 3)`` unit directions -> ``(..., 3)`` RGB (subclass hook)."""
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


#: name -> key class
ipf_color_keys: dict[str, type[IPFColorKey]] = {}


def _register(*names: str):
    def deco(cls):
        for n in names:
            ipf_color_keys[n] = cls
        return cls

    return deco


def get_ipf_color_key(key: str | IPFColorKey, **kwargs) -> IPFColorKey:
    """Resolve a color key name (see :data:`ipf_color_keys`) or pass an instance through.

    Args:
        key: key name or :class:`IPFColorKey` instance.
        **kwargs: constructor options when ``key`` is a name.
    """
    if isinstance(key, IPFColorKey):
        if kwargs:
            raise ValueError("key options can only be given with a key name")
        return key
    if key not in ipf_color_keys:
        raise ValueError(f"Unknown IPF color key {key!r}; expected one of {tuple(ipf_color_keys)}")
    return ipf_color_keys[key](**kwargs)


def _polar_angles(v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Polar angle from +z and azimuth in ``[0, 2 pi)``."""
    theta = torch.acos(torch.clamp(v[..., 2], -1.0, 1.0))
    rho = torch.remainder(torch.atan2(v[..., 1], v[..., 0]), 2 * math.pi)
    return theta, rho


# ---------------------------------------------------------------------------
# EDAX / TSL classic (EbsdLib)
# ---------------------------------------------------------------------------


@_register("tsl")
class TSLKey(IPFColorKey):
    """EDAX/TSL OIM classic IPF key (BlueQuartz EbsdLib ``TSLColorKey``).

    With :math:`\\chi` the polar angle and :math:`\\eta` the azimuth of the reduced
    direction::

        r = 1 - chi / chi_max(eta)
        b = |eta - eta_min| / (eta_max - eta_min);   g = 1 - b
        g, b *= chi / chi_max(eta)
        (r, g, b) = sqrt(r, g, b) / max(sqrt(r, g, b))

    The sector corners are pure red (the c axis / [001]), green (azimuth
    ``eta_min``, e.g. [101]) and blue (azimuth ``eta_max``, e.g. [111]).
    :math:`\\chi_{max}(\\eta)` is the sector boundary: exact for cubic
    (``acos(sqrt(1/(2+tan^2 eta)))`` for m-3m, as in EbsdLib) and 90 degrees for
    the other classes. The azimuth window is the neml2 sector's (EbsdLib's trigonal
    window is rotated relative to neml2's frame). For Laue -1, as in OIM, the
    azimuth enters as :math:`|\\eta|` over ``[0, 180]`` degrees, so directions mirrored
    across the xz plane share a color.

    Verified against EDAX OIM output (EbsdLib ``AllLaueClasses_RandO`` reference
    maps): within one 8-bit level for every Laue group, given the crystal frame
    notes in :func:`neml2.texture.ipf_rgb`.
    """

    name = "tsl"

    def color(self, v, orbifold):
        h = reduce_to_fundamental_sector_raw(v, orbifold)
        chi, eta = _polar_angles(h)
        eta_min, eta_max = fundamental_sector(orbifold).azimuth_range
        if orbifold == "1":
            # OIM / EbsdLib triclinic: azimuth window [0, 180] deg applied to |eta|
            eta = torch.abs(torch.atan2(h[..., 1], h[..., 0]))
            eta_min, eta_max = 0.0, math.pi
        if orbifold == "432":
            chi_max = torch.atan2(torch.ones_like(eta), torch.cos(eta))
        elif orbifold == "23":
            chi_max = torch.atan2(
                torch.ones_like(eta), torch.maximum(torch.cos(eta), torch.sin(eta))
            )
        else:
            chi_max = torch.full_like(chi, math.pi / 2)
        f = torch.clamp(chi / chi_max, 0.0, 1.0)
        r = 1.0 - f
        b = torch.clamp(torch.abs(eta - eta_min) / (eta_max - eta_min), 0.0, 1.0)
        g = (1.0 - b) * f
        b = b * f
        rgb = torch.sqrt(torch.stack([r, g, b], dim=-1).clamp_min(0.0))
        mx = rgb.max(dim=-1, keepdim=True).values
        return torch.where(mx > 0, rgb / mx, rgb)


# ---------------------------------------------------------------------------
# corner cosine
# ---------------------------------------------------------------------------


def _triangle_corners(sector: FundamentalSector) -> torch.Tensor:
    """The 3 sector vertices ordered (red, green, blue): highest z, then by azimuth."""
    v = sector.vertices
    if v.shape[0] != 3:
        raise ValueError(f"sector of {sector.laue} is not a spherical triangle")
    i_red = int(torch.argmax(v[:, 2]))
    rest = [i for i in range(3) if i != i_red]
    az = [math.atan2(float(v[i, 1]), float(v[i, 0])) % (2 * math.pi) for i in rest]
    rest = [rest[i] for i in sorted(range(2), key=lambda j: az[j])]
    return v[[i_red, *rest]]


@_register("corner_cosine")
class CornerCosineKey(IPFColorKey):
    """Rescaled cosines to the three sector corners.

    For corners :math:`\\mathbf{v}_i` (red, green, blue)::

        rgb_i = (c . v_i - m_i) / (1 - m_i),   m_i = min_k v_i . v_k

    clamped to ``[0, 1]``. Each channel is 1 at its own corner and 0 at the corner
    farthest from it. On non-cubic sectors the formula does not reach pure blue, so
    only m-3m is supported.
    """

    name = "corner_cosine"
    supported = ("432",)

    def color(self, v, orbifold):
        h = reduce_to_fundamental_sector_raw(v, orbifold)
        corners = _triangle_corners(fundamental_sector(orbifold))
        m = (corners @ corners.T).min(dim=1).values
        corners = corners.to(device=h.device, dtype=h.dtype)
        m = m.to(device=h.device, dtype=h.dtype)
        raw = h @ corners.T
        return (raw - m) / (1.0 - m)


# ---------------------------------------------------------------------------
# MTEX keys
# ---------------------------------------------------------------------------


@_register("mtex_tsl")
class MTEXTSLKey(IPFColorKey):
    """MTEX ``ipfTSLKey`` / ``TSLDirectionKey``.

    White at the sector center, fully saturated on the boundary, the hue running
    around the center with the three corners at red / green / blue (MTEX
    ``polarCoordinates`` + ``correctAngle``), HSL lightness ``0.5 + r/2``; no hue
    correction.
    """

    name = "mtex_tsl"
    discontinuous = _DISCONTINUOUS_POLAR

    def __init__(self):
        self._polar: dict[str, _MTEXPolar] = {}

    def _get_polar(self, orbifold):
        if orbifold not in self._polar:
            s = fundamental_sector(orbifold)
            ref = (
                s.vertices[0]
                if s.vertices.shape[0]
                else torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
            )
            self._polar[orbifold] = _MTEXPolar(s.normals, s.center, ref)
        return self._polar[orbifold]

    def color(self, v, orbifold):
        h = reduce_to_fundamental_sector_raw(v, orbifold)
        r, rho = self._get_polar(orbifold)(h)
        radius = 0.5 + r / 2
        return _mtex_ar2rgb(torch.remainder(rho / (2 * math.pi), 1.0), radius, 1.0, False)


# MTEX ``HSVDirectionKey.updatesR`` reflectors for the Laue groups, in the neml2 frame.
_HSV_REFLECTORS: dict[str, list[list[float]]] = {
    "432": [],
    "622": [],
    "42": [],
    "222": [],
    "1": [],
    "23": [[1.0, -1.0, 0.0]],
    "6": [[math.cos(math.radians(-60)), math.sin(math.radians(-60)), 0.0]],
    "4": [[math.cos(math.radians(-45)), math.sin(math.radians(-45)), 0.0]],
    "32": [[math.cos(math.radians(-60)), math.sin(math.radians(-60)), 0.0]],
    "3": [[math.cos(math.radians(-30)), math.sin(math.radians(-30)), 0.0]],
    "2": [[-1.0, 0.0, 0.0]],
}


@_register("mtex_hsv")
class MTEXHSVKey(IPFColorKey):
    """MTEX default ``ipfHSVKey`` / ``HSVDirectionKey`` (Nolze & Hielscher 2016).

    The Laue sector is split by MTEX's reflector planes into a white half and a
    black half (for groups without enough mirror edges); the white center is the
    center of the reduced sector. Polar coordinates around it give hue (corners at
    red / green / blue after ``correctAngle``) and lightness, with MTEX's gray
    gradient and hue correction.

    Args:
        gray_value: ``(white, black)`` gray value (MTEX ``grayValue``, default
            ``(0.2, 0.5)``).
        gray_gradient: MTEX ``grayGradient`` (default 0.5).
        color_stretching: MTEX ``colorStretching`` exponent (default 1).
    """

    name = "mtex_hsv"
    discontinuous = ("1", "3")

    def __init__(
        self,
        gray_value: float | Sequence[float] = (0.2, 0.5),
        gray_gradient: float | Sequence[float] = 0.5,
        color_stretching: float = 1.0,
    ):
        gv = [gray_value] if isinstance(gray_value, (int, float)) else list(gray_value)
        gg = [gray_gradient] if isinstance(gray_gradient, (int, float)) else list(gray_gradient)
        self.gray_value = (float(gv[0]), float(gv[-1]))
        self.gray_gradient = (float(gg[0]), float(gg[-1]))
        self.color_stretching = float(color_stretching)
        self._geom: dict[str, tuple] = {}

    def _get_geom(self, orbifold):
        if orbifold not in self._geom:
            refl = _unit(
                torch.tensor(_HSV_REFLECTORS[orbifold], dtype=torch.float64).reshape(-1, 3)
            )
            reduced = FundamentalSector(orbifold, extra_normals=refl.tolist())
            polar = _MTEXPolar(
                reduced.normals, reduced.center, torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
            )
            self._geom[orbifold] = (refl, polar)
        return self._geom[orbifold]

    def color(self, v, orbifold):
        h = reduce_to_fundamental_sector_raw(v, orbifold)
        refl, polar = self._get_geom(orbifold)
        white = torch.ones(h.shape[:-1], dtype=torch.bool, device=h.device)
        for i in range(refl.shape[0]):
            n = refl[i].to(device=h.device, dtype=h.dtype)
            ind = _dot(h, n) < 1e-5
            h = torch.where(ind.unsqueeze(-1), h - 2 * _dot(h, n).unsqueeze(-1) * n, h)
            white = white & ~ind
        r, rho = polar(h)
        radius = torch.where(white, 0.5 + r / 2, (1 - r) / 2)
        th = radius * math.pi
        ind = th > math.pi / 2
        gg_w, gg_b = self.gray_gradient
        cs = self.color_stretching
        th_w = ((2 * gg_w * th / math.pi + (1 - gg_w) * (1 - torch.cos(th))) / 2) ** cs
        th_b = ((2 * gg_b * th / math.pi + (1 - gg_b) * (1 - torch.cos(th))) / 2) ** cs
        th = torch.where(ind, th_w, th_b)
        gv_w, gv_b = self.gray_value
        gray = torch.where(
            ind, 1 - 2 * gv_w * torch.abs(th - 0.5), 1 - 2 * gv_b * torch.abs(th - 0.5)
        )
        return _mtex_ar2rgb(torch.remainder(rho / (2 * math.pi), 1.0), th, gray, True)


@_register("hkl", "mtex_hkl")
class MTEXHKLKey(IPFColorKey):
    """MTEX ``ipfHKLKey`` / ``HKLDirectionKey`` (reproduces HKL Channel 5 per MTEX).

    Linear in the polar angle :math:`\\theta` and azimuth :math:`\\rho`, with the
    sector's maximum vertex polar angle and azimuth range::

        r = 1 - theta / theta_max
        g = theta / theta_max * (rho_max - rho) / (rho_max - rho_min)
        b = theta / theta_max * (rho - rho_min) / (rho_max - rho_min)

    No normalization: the triangle interior is darker than the corners (for m-3m,
    [101] is ``(0.18, 0.82, 0)``). Laue -1 uses MTEX's three-lobe special case.
    """

    name = "hkl"
    discontinuous = _DISCONTINUOUS_POLAR

    def color(self, v, orbifold):
        h = reduce_to_fundamental_sector_raw(v, orbifold)
        theta, rho = _polar_angles(h)
        if orbifold == "1":
            maxrho = 2 * math.pi / 3
            rho = torch.where(rho > math.pi, rho - 2 * math.pi, rho)  # MATLAB polar: (-pi, pi]
            rrho = rho + maxrho
            rrho = torch.where(rrho > maxrho, rrho - 2 * math.pi, rrho)
            brho = rho - maxrho
            brho = torch.where(brho < -2 * maxrho, brho + 2 * math.pi, brho)
            nt = torch.abs(math.pi / 2 - theta) / (math.pi / 2)
            r = (1 - nt) * (maxrho - torch.abs(rrho)) / maxrho
            g = (1 - nt) * (maxrho - torch.abs(rho)) / maxrho
            b = (1 - nt) * (maxrho - torch.abs(brho)) / maxrho
            return torch.stack([r, g, b], dim=-1).clamp_min(0.0)
        s = fundamental_sector(orbifold)
        theta_max = float(torch.acos(torch.clamp(s.vertices[:, 2], -1.0, 1.0)).max())
        rho_min, rho_max = s.azimuth_range
        t = theta / theta_max
        r = 1 - t
        g = t * (rho_max - rho) / (rho_max - rho_min)
        b = t * (rho - rho_min) / (rho_max - rho_min)
        return torch.stack([r, g, b], dim=-1)


@_register("mtex_spot")
class MTEXSpotKey(IPFColorKey):
    """MTEX ``ipfSpotKey``: colored spots around chosen crystal directions.

    Each center :math:`\\mathbf{c}_k` with color :math:`C_k` contributes the weight
    :math:`w = ((1 + t)/2)^\\kappa` (de la Vallee Poussin kernel, ``t`` the largest
    cosine to a symmetry-equivalent center, :math:`\\kappa` from the half width), and
    the RGB is the product over centers of ``hsv(C_k)`` with saturation scaled by
    ``w`` (black centers give gray). Away from all centers the color is white.

    Args:
        centers: ``(k, 3)`` crystal directions (default ``[[0, 0, 1]]``).
        colors: ``(k, 3)`` RGB colors (default red).
        halfwidth: kernel half width in degrees (default 10).
    """

    name = "mtex_spot"

    def __init__(
        self,
        centers: Sequence[Sequence[float]] = ((0.0, 0.0, 1.0),),
        colors: Sequence[Sequence[float]] = ((1.0, 0.0, 0.0),),
        halfwidth: float = 10.0,
    ):
        self.centers = _unit(torch.tensor(centers, dtype=torch.float64).reshape(-1, 3))
        self.colors = torch.tensor(colors, dtype=torch.float64).reshape(-1, 3)
        if self.colors.shape[0] != self.centers.shape[0]:
            raise ValueError("centers and colors must have the same length")
        self.kappa = 0.5 * math.log(0.5) / math.log(math.cos(math.radians(halfwidth) / 2))
        self.hsv = [colorsys.rgb_to_hsv(*map(float, c)) for c in self.colors]

    def color(self, v, orbifold):
        ops = laue_operators(orbifold, dtype=v.dtype, device=v.device)
        rgb = torch.ones(v.shape[:-1] + (3,), dtype=v.dtype, device=v.device)
        for k in range(self.centers.shape[0]):
            ck = self.centers[k].to(device=v.device, dtype=v.dtype)
            eq = ops @ ck  # (S, 3)
            t = (v.unsqueeze(-2) * eq).sum(dim=-1).max(dim=-1).values
            w = ((1 + t.clamp(-1.0, 1.0)) / 2) ** self.kappa
            hue, sat, _ = self.hsv[k]
            if float(self.colors[k].abs().sum()) == 0.0:
                g = 1.0 - w
                cdata = torch.stack([g, g, g], dim=-1)
            else:
                cdata = hsv_to_rgb(torch.full_like(w, hue), w * sat, torch.ones_like(w))
            rgb = rgb * cdata
        return rgb


# ---------------------------------------------------------------------------
# EDAX OIM v9 perceptually uniform (W. Lenthe, orientation_coloring.hpp)
# ---------------------------------------------------------------------------

_PI = math.pi
_PI2 = 2 * math.pi


def _wl_hsl_to_rgb(h, s, lightness):
    """Lenthe ``hsl2hsv`` + ``hsv2rgb``."""
    ss = s * torch.where(lightness < 0.5, lightness, 1 - lightness)
    v = ss + lightness
    sv = torch.where(v > 0, 2 * ss / torch.where(v > 0, v, torch.ones_like(v)), torch.zeros_like(v))
    c = sv * v
    x = c * (1 - torch.abs(torch.fmod(6 * h, 2.0) - 1))
    d = v - c
    sector = torch.remainder(torch.floor(6 * h), 6).to(torch.int64)
    zero = torch.zeros_like(c)
    table = torch.stack(
        [
            torch.stack([c, x, zero], -1),
            torch.stack([x, c, zero], -1),
            torch.stack([zero, c, x], -1),
            torch.stack([zero, x, c], -1),
            torch.stack([x, zero, c], -1),
            torch.stack([c, zero, x], -1),
        ],
        dim=-2,
    )  # (..., 6, 3)
    idx = sector.unsqueeze(-1).unsqueeze(-1).expand(*sector.shape, 1, 3)
    rgb = torch.gather(table, -2, idx).squeeze(-2) + d.unsqueeze(-1)
    return rgb.clamp(0.0, 1.0)


def _wl_hemi_to_rgb(theta, rho, white):
    """Lenthe ``hemiToRgb``: fractional hemisphere polar coords -> RGB."""
    p = torch.where(white, 1 - theta / 2, theta / 2)
    y_l = torch.where(white, torch.full_like(theta, 0.25), torch.full_like(theta, 0.5))
    y_s = torch.where(white, torch.full_like(theta, 0.2), torch.full_like(theta, 0.5))
    denom = 1 + math.sqrt(2 * _PI) * math.erf(5 * math.sqrt(2) / 3) * 3 / 10
    k1 = math.sqrt(_PI / 2) / 10
    k2 = 10 * math.sqrt(2)
    h3 = torch.fmod(rho, 1 / 3)
    half = h3 > 1 / 6
    h6 = torch.where(half, 1 / 3 - h3, h3)
    h_new = (h6 + k1 * torch.erf(k2 * h6)) / denom
    hue = rho - h3 + torch.where(half, 1 / 3 - h_new, h_new)
    s_p = torch.sin(p * _PI / 2)
    th = y_l * p + (1 - y_l) * s_p * s_p
    gray = 1 - 2 * y_s * torch.abs(th - 0.5)
    lightness = (th - 0.5) * gray + 0.5
    sat = gray * (1 - torch.abs(2 * th - 1)) / (1 - torch.abs(2 * lightness - 1))
    sat = torch.nan_to_num(sat, nan=0.0, posinf=0.0, neginf=0.0)
    return _wl_hsl_to_rgb(hue, sat, lightness)


def _sph(theta, phi):
    s = torch.sin(phi)
    return torch.stack([torch.cos(theta) * s, torch.sin(theta) * s, torch.cos(phi)], dim=-1)


def _wl_angles(n):
    theta = torch.atan2(n[..., 1], n[..., 0])
    theta = torch.where(theta < 0, theta + _PI2, theta)
    phi = torch.acos(torch.clamp(n[..., 2], -1.0, 1.0))
    return theta, phi


def _wl_cyclic_triangle(n, N):
    theta, phi = _wl_angles(n)
    theta = torch.fmod(theta, _PI2 / N)
    flip = theta > _PI / N
    theta = torch.where(flip, _PI2 / N - theta, theta)
    white = ~flip
    lower = n[..., 2] < 0
    phi = torch.where(lower, _PI - phi, phi)
    white = torch.where(lower, ~white, white)
    if N % 2 == 1:
        theta = torch.where(lower, _PI / N - theta, theta)
    return _sph(theta, phi), white


def _wl_dihedral_triangle(n, N):
    n = torch.where((n[..., 2] < 0).unsqueeze(-1), -n, n)
    theta, phi = _wl_angles(n)
    theta = torch.fmod(theta, _PI2 / N)
    theta = torch.where(theta > _PI / N, _PI2 / N - theta, theta)
    return _sph(theta, torch.abs(phi))


def _wl_cubic_triangle(n):
    a = torch.sort(torch.abs(n), dim=-1).values  # ascending (min, mid, max)
    return torch.stack([a[..., 1], a[..., 0], a[..., 2]], dim=-1)


def _wl_cubic_low_triangle(n):
    a = torch.abs(n)
    x, y, z = a[..., 0], a[..., 1], a[..., 2]
    # rotate cyclically so the largest component is last
    c1 = (x >= y) & (x > z)  # rotate left by one: (y, z, x)
    c2 = (x < y) & (y > z)  # rotate left by two: (z, x, y)
    nx = torch.where(c1, y, torch.where(c2, z, x))
    ny = torch.where(c1, z, torch.where(c2, x, y))
    nz = torch.where(c1, x, torch.where(c2, y, z))
    swap = ny > nx
    out = torch.stack([torch.where(swap, ny, nx), torch.where(swap, nx, ny), nz], dim=-1)
    return out, ~swap


class _WLGeometry:
    """Lenthe sector-to-hemisphere constants and hue-correction table (float64, CPU)."""

    def __init__(self, center, rx, ry, normals, omega_fn, rho_g, rho_b):
        self.center = torch.tensor(center, dtype=torch.float64)
        self.rx = torch.tensor(rx, dtype=torch.float64)
        self.ry = torch.tensor(ry, dtype=torch.float64)
        self.normals = torch.tensor(normals, dtype=torch.float64)
        size = 1000
        irho = [i / (size - 1) for i in range(size)]
        omega = [0.0] * size
        for i in range(size - 1):
            sn, cs = math.sin(_PI2 * irho[i]), math.cos(_PI2 * irho[i])
            n = [self.rx[j].item() * sn - self.ry[j].item() * cs for j in range(3)]
            omega[i + 1] = omega_fn(irho[i], n)
        ind_g = next((i for i, r in enumerate(irho) if r > rho_g), size)
        ind_b = next((i for i, r in enumerate(irho) if r > rho_b), size)
        s_rg = 3 * sum(omega[:ind_g])
        s_gb = 3 * sum(omega[ind_g:ind_b])
        s_br = 3 * sum(omega[ind_b:])
        omega = (
            [o / s_rg for o in omega[:ind_g]]
            + [o / s_gb for o in omega[ind_g:ind_b]]
            + [o / s_br for o in omega[ind_b:]]
        )
        acc, run = [], 0.0
        for o in omega:
            run += o
            acc.append(run)
        self.irho = torch.tensor(irho, dtype=torch.float64)
        self.omega = torch.tensor(acc, dtype=torch.float64)
        self._cache: dict[tuple, tuple] = {}

    def on(self, dtype, device):
        key = (dtype, str(device))
        if key not in self._cache:
            self._cache[key] = tuple(
                x.to(device=device, dtype=dtype)
                for x in (self.center, self.rx, self.ry, self.normals, self.irho, self.omega)
            )
        return self._cache[key]

    def to_hemi(self, n):
        """Lenthe ``fundToHemi``: sector direction -> fractional (theta, rho)."""
        center, rx, ry, normals, irho, omega = self.on(n.dtype, n.device)
        vxc = _unit(_cross(n, center))
        r_min = torch.ones(n.shape[:-1], dtype=n.dtype, device=n.device)
        for i in range(3):
            v = _unit(_cross(vxc, normals[i]))
            r = torch.acos(torch.clamp(-_dot(n, v), -1.0, 1.0)) / torch.acos(
                torch.clamp(-_dot(center, v), -1.0, 1.0)
            )
            r_min = torch.where(r < r_min, r, r_min)
        theta = 1 - r_min
        v = _unit(n - center)
        rho = torch.atan2(_dot(ry, v), _dot(rx, v)) / _PI2
        rho = torch.nan_to_num(torch.where(rho < 0, rho + 1, rho), nan=0.0)
        inner = (rho > irho[0]) & (rho < irho[-1])
        idx = torch.searchsorted(irho, rho.contiguous(), right=True).clamp(1, irho.numel() - 1)
        r0, r1 = irho[idx - 1], irho[idx]
        o0, o1 = omega[idx - 1], omega[idx]
        # Lenthe's interpolation weight, verbatim: (irho[i] - rho) / (irho[i] - irho[i-1])
        interp = o0 + ((r1 - rho) / (r1 - r0)) * (o1 - o0)
        return theta, torch.where(inner, interp, rho)


def _wl_dihedral_geometry(N: int) -> _WLGeometry:
    angle = _PI / N
    s, c = math.sin(angle), math.cos(angle)
    c2_3 = 3 + 2 * c
    kc = 1 / math.sqrt(c2_3)
    kt = math.tan(angle / 2)
    krx = math.sqrt(1 - 1 / c2_3)
    kry = abs(math.cos(angle / 2))
    center = [(1 + c) * kc, s * kc, kc]
    rx = [-krx / 2, -krx * kt / 2, krx]
    ry = [kry * kt, -kry, 0.0]
    normals = [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [s, -c, 0.0]]
    rho_g = math.fmod(math.atan2(2 * kry * kt, -math.sqrt(1 - 1 / c2_3)) + _PI2, _PI2) / _PI2
    rho_b = math.fmod(math.atan2(-2 * kry * kt, -math.sqrt(1 - 1 / c2_3)) + _PI2, _PI2) / _PI2

    def omega_fn(ir, n):
        if ir < rho_g:
            return math.acos((n[2] * center[0] - n[0] * center[2]) / math.hypot(n[0], n[2]))
        if ir < rho_b:
            return math.acos((-n[1] * center[0] + n[0] * center[1]) / math.hypot(n[1], n[0]))
        nx = [
            normals[2][1] * n[2] - normals[2][2] * n[1],
            normals[2][2] * n[0] - normals[2][0] * n[2],
            normals[2][0] * n[1] - normals[2][1] * n[0],
        ]
        mag = math.sqrt(sum(q * q for q in nx))
        return math.acos(sum(nx[j] * center[j] for j in range(3)) / mag)

    return _WLGeometry(center, rx, ry, normals, omega_fn, rho_g, rho_b)


def _wl_cubic_geometry() -> _WLGeometry:
    center = [
        0.47862549063280972775795557014085,
        0.21513724867401406276755961370160,
        0.85125413593678216086647016667920,
    ]
    rx = [
        -0.77642514034632512230434735649784,
        -0.34899513662466263468169382471815,
        0.52475365272718435652736178596868,
    ]
    ry = [0.40997761055293190765064079176041, -0.91209558646301347822616475798505, 0.0]
    r2 = math.sqrt(2)
    normals = [[0.0, 1.0, 0.0], [-1 / r2, 0.0, 1 / r2], [1 / r2, -1 / r2, 0.0]]
    rho_g = 0.33762324015537352214801096852002
    rho_b = 0.61081504295610182824357048263158

    def omega_fn(ir, n):
        if ir < rho_g:
            mag = math.hypot(n[2], n[0])
            return math.acos((center[0] * n[2] - center[2] * n[0]) / mag)
        if ir < rho_b:
            mag = math.hypot(n[1], (n[0] + n[2]) / r2) * r2
            return math.acos(-((center[0] + center[2]) * n[1] - center[1] * (n[0] + n[2])) / mag)
        mag = math.hypot(n[2], (n[1] + n[0]) / r2) * r2
        return math.acos(-((center[1] + center[0]) * n[2] - center[2] * (n[1] + n[0])) / mag)

    return _WLGeometry(center, rx, ry, normals, omega_fn, rho_g, rho_b)


_WL_GEOMETRY: dict[str, _WLGeometry] = {}


def _wl_geometry(name: str) -> _WLGeometry:
    if name not in _WL_GEOMETRY:
        _WL_GEOMETRY[name] = (
            _wl_cubic_geometry() if name == "cubic" else _wl_dihedral_geometry(int(name))
        )
    return _WL_GEOMETRY[name]


def _rotate_z(v: torch.Tensor, deg: float) -> torch.Tensor:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    x, y = v[..., 0], v[..., 1]
    return torch.stack([c * x - s * y, s * x + c * y, v[..., 2]], dim=-1)


@_register("oim_pu")
class OIMPerceptuallyUniformKey(IPFColorKey):
    """EDAX OIM v9 perceptually uniform IPF palette (W. Lenthe ``orientation_coloring.hpp``).

    The direction is folded into the sector, stretched onto a hemisphere
    (``fundToHemi``, with a per-sector hue-correction table that gives each
    corner-to-corner arc a third of the hue circle) and colored in HSL with a white
    center, an erf hue adjustment and a sin^2 lightness gradient (``hemiToRgb``).
    Groups whose sector is not mirror-bounded use a white half and a black half
    (``cyclicIpf`` / ``cubicLowIpf`` / the -3m branch of ``dihedralIpf``), as in the
    reference. This reproduces the "perceptually uniform" palette that EbsdLib
    vendors as EDAX OIM's; OIM v9 ships other palettes (saturated, color-vision
    deficiency) that are not reproduced.

    Frame mapping to the reference: the reference functions receive the direction
    folded into the neml2 sector (as EbsdLib passes its unit-triangle direction);
    for -3m it is first rotated by 30 degrees about c, because the reference puts the
    -3m mirrors at 30 / 90 / 150 degrees. The torch port matches the compiled
    reference to ~1e-9 for all 11 groups. Against EDAX OIM's own perceptually
    uniform maps (EbsdLib reference images) it agrees within one 8-bit level except
    for the tetragonal groups (4/m, 4/mmm: ~22 levels median), where OIM departs
    from the published reference code.
    """

    name = "oim_pu"

    def color(self, v, orbifold):
        h = reduce_to_fundamental_sector_raw(v, orbifold)
        true = torch.ones(h.shape[:-1], dtype=torch.bool, device=h.device)
        if orbifold == "1":
            theta, phi = _wl_angles(h)
            theta = theta / _PI2
            phi = phi / _PI
            white = phi <= 0.5
            phi = torch.where(white, phi, 1 - phi) * 2
            return _wl_hemi_to_rgb(phi, theta, white)
        if orbifold == "432":
            n = _wl_cubic_triangle(h)
            t, r = _wl_geometry("cubic").to_hemi(n)
            return _wl_hemi_to_rgb(t, r, true)
        if orbifold == "23":
            n, white = _wl_cubic_low_triangle(h)
            t, r = _wl_geometry("cubic").to_hemi(n)
            return _wl_hemi_to_rgb(t, r, white)
        dihedral = {"222": 2, "42": 4, "622": 6}
        cyclic = {"2": 2, "3": 3, "4": 4, "6": 6}
        if orbifold in dihedral:
            N = dihedral[orbifold]
            n = _wl_dihedral_triangle(h, N)
            t, r = _wl_geometry(str(N)).to_hemi(n)
            return _wl_hemi_to_rgb(t, r, true)
        if orbifold == "32":
            hr = _rotate_z(h, 30.0)
            _, white = _wl_cyclic_triangle(hr, 3)
            n = _wl_dihedral_triangle(hr, 6)
            t, r = _wl_geometry("6").to_hemi(n)
            return _wl_hemi_to_rgb(t, r, white)
        N = cyclic[orbifold]
        n, white = _wl_cyclic_triangle(h, N)
        t, r = _wl_geometry(str(N)).to_hemi(n)
        return _wl_hemi_to_rgb(t, r, white)
