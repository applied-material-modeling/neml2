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

r"""Banded Jacobians over one ordered site axis.

A system whose unknowns live on an ordered site axis of length $N$ (finite-volume
cells, size bins, ...) has a **banded** Jacobian when the residual of site $i$ depends
only on sites $i-p, \dots, i+p$; $p$ is the half bandwidth. Such a Jacobian is stored
as

$$
D_{i,\,p+o} = \frac{\partial r_i}{\partial x_{i+o}}, \qquad o = -p, \dots, p,
$$

a :class:`~neml2.types.Tensor` of shape ``(*batch, N, 2p+1, r, c)`` with
``sub_batch_ndim = 2`` (the site axis and the band axis) and ``base_ndim = 2``.
Entries that would reach outside ``0 <= i+o < N`` are zero.

**Shared directions.** Because site $i$ only sees its $2p+1$ neighbours, $2p+1$
directions per unknown component recover $D$ exactly: direction
$k\,c_\text{tot} + c$ moves component $c$ of every site $j$ with
$j \bmod (2p+1) = k$ (:func:`banded_shared_seed`). The tangent of row $i$ along
that direction picks up exactly one site of its stencil, $j = i + o$ with
$(i+o) \bmod (2p+1) = k$, and :func:`banded_from_shared_tangent` reads $D$ back.
The cost of the build is therefore $(2p+1)\,c_\text{tot}$ directions, independent
of $N$, instead of $N\,c_\text{tot}$.

**Solve.** Grouping $p$ consecutive sites into one block makes $D$ block
tridiagonal with blocks of size $p\,c$; :func:`banded_solve` solves it by block
parallel cyclic reduction (``"pcr"``, $\lceil\log_2 n\rceil$ steps over all
blocks at once) or block Thomas (``"thomas"``, sequential). Neither pivots
across blocks.
"""

from __future__ import annotations

import math
from typing import Literal, TypeAlias

import torch

from neml2.types._base import TensorWrapper
from neml2.types.tensor import Tensor

#: Block tridiagonal solve algorithm.
BandedSolveMethod: TypeAlias = Literal["pcr", "thomas"]


def band_width(half_bandwidth: int) -> int:
    """Number of stored offsets ``2p+1`` for half bandwidth ``p``."""
    if half_bandwidth < 1:
        raise ValueError(f"half bandwidth must be >= 1, got {half_bandwidth}")
    return 2 * half_bandwidth + 1


def half_bandwidth_of(D: Tensor) -> int:
    """Half bandwidth ``p`` of a banded block (from its band axis ``2p+1``)."""
    _check_banded(D)
    return (int(D.sub_batch_shape[1]) - 1) // 2


def _check_banded(D: Tensor) -> None:
    if D.sub_batch_ndim != 2 or D.base_ndim != 2:
        raise ValueError(
            "banded block must have sub_batch (sites, band) and a 2D base, got "
            f"sub_batch_ndim={D.sub_batch_ndim}, base_ndim={D.base_ndim}"
        )
    q = int(D.sub_batch_shape[1])
    if q < 3 or q % 2 == 0:
        raise ValueError(f"banded block band axis must be 2p+1 >= 3, got {q}")


# ---------------------------------------------------------------------------
# Seed and read-back
# ---------------------------------------------------------------------------


def banded_shared_seed(primal: TensorWrapper, half_bandwidth: int) -> TensorWrapper:
    """Shared-direction seed for a variable on one site axis.

    ``primal`` carries exactly one sub-batch axis (the sites, length ``N``) and a
    base of storage size ``c``. Returns a seed with one ``full`` K axis of
    ``(2p+1) c`` directions; direction ``k c + a`` is 1 on component ``a`` of every
    site ``j`` with ``j mod (2p+1) = k``. Shape
    ``((2p+1) c, *dyn, N, *BASE_SHAPE)``.
    """
    if primal.sub_batch_ndim != 1:
        raise ValueError(
            "banded_shared_seed: a block_tridiagonal variable must have exactly one "
            f"sub-batch axis (the sites), got sub_batch_ndim={primal.sub_batch_ndim}"
        )
    q = band_width(half_bandwidth)
    type_cls = type(primal)
    n_site = int(primal.sub_batch_shape[0])
    base_shape = tuple(type_cls.BASE_SHAPE)
    c = math.prod(base_shape) if base_shape else 1
    dyn_shape = tuple(primal.dynamic_batch_shape)
    dtype, device = primal.dtype, primal.device
    site_class = torch.arange(n_site, device=device) % q  # (N,)
    k_site = torch.arange(q, device=device)  # (q,)
    # hit[k, j] = 1 where site j is moved by direction class k
    hit = (k_site[:, None] == site_class[None, :]).to(dtype)  # (q, N)
    eye = torch.eye(c, dtype=dtype, device=device)  # (c, c)
    # data[k, a, j, b] = hit[k, j] * eye[a, b]
    data = hit[:, None, :, None] * eye[None, :, None, :]  # (q, c, N, c)
    data = data.reshape(q * c, *((1,) * len(dyn_shape)), n_site, *(base_shape or ()))
    if not base_shape:
        data = data.reshape(q * c, *((1,) * len(dyn_shape)), n_site)
    data = data.expand(q * c, *dyn_shape, n_site, *base_shape).contiguous()
    return type_cls(
        data,
        sub_batch_ndim=1,
        sub_batch_state=("full",),
        sub_batch_meta=(n_site,),
        k_ndim=1,
        k_state=("full",),
        k_pairing=(None,),
    )


def banded_from_shared_tangent(tangent: Tensor, half_bandwidth: int, n_col: int) -> Tensor:
    """Read a banded block back from a residual tangent along the shared seed.

    ``tangent`` is in trailing-K form ``(*batch, N, r, K)`` with
    ``K = (2p+1) n_col`` (one site axis as sub-batch, base ``(r, K)``). Returns the
    banded block ``(*batch, N, 2p+1, r, n_col)``. Exact when row ``i`` depends only on
    sites ``i-p .. i+p``.
    """
    q = band_width(half_bandwidth)
    if tangent.sub_batch_ndim != 1 or tangent.base_ndim != 2:
        raise ValueError(
            "banded_from_shared_tangent: expected (*batch, N, r, K), got "
            f"sub_batch_ndim={tangent.sub_batch_ndim}, base_ndim={tangent.base_ndim}"
        )
    K = int(tangent.base_shape[-1])
    if K != q * n_col:
        raise ValueError(
            f"banded_from_shared_tangent: K={K} but (2p+1) * n_col = {q} * {n_col} = {q * n_col}"
        )
    raw = tangent.data
    n_site = int(tangent.sub_batch_shape[0])
    r = int(tangent.base_shape[0])
    lead = raw.shape[: tangent.batch_ndim]
    V = raw.reshape(*lead, n_site, r, q, n_col)  # (*, N, r, q, c)
    # sel[i, p+o, k] = 1 where direction class k moved site i+o (inside the range):
    # a constant selection, so the read-back is one contraction and the dynamic
    # batch stays symbolic under export.
    i = torch.arange(n_site, device=raw.device)[:, None]
    o = torch.arange(-half_bandwidth, half_bandwidth + 1, device=raw.device)[None, :]
    j = i + o  # (N, q)
    inside = (j >= 0) & (j < n_site)
    k = torch.arange(q, device=raw.device)
    sel = ((j % q)[..., None] == k) & inside[..., None]  # (N, q_offsets, q_classes)
    # broadcast-multiply-sum over the direction classes k (q is small)
    D = (V.unsqueeze(-4) * sel.to(raw.dtype)[:, :, None, :, None]).sum(dim=-2)  # (*, N, q, r, c)
    return Tensor(D, tangent.batch_ndim, 2)


def banded_zeros(
    batch_shape: tuple[int, ...] | torch.Size,
    n_site: int,
    half_bandwidth: int,
    n_row: int,
    n_col: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> Tensor:
    """A zero banded block ``(*batch, N, 2p+1, n_row, n_col)``."""
    q = band_width(half_bandwidth)
    data = torch.zeros((*batch_shape, n_site, q, n_row, n_col), dtype=dtype, device=device)
    return Tensor(data, len(batch_shape), 2)


# ---------------------------------------------------------------------------
# Products and conversion
# ---------------------------------------------------------------------------


def _shift_sites(x: torch.Tensor, offset: int, site_dim: int) -> torch.Tensor:
    """``y[i] = x[i + offset]`` along ``site_dim``, zero outside the range."""
    n = x.shape[site_dim]
    if abs(offset) >= n:
        return torch.zeros_like(x)
    if offset == 0:
        return x
    pad_shape = list(x.shape)
    pad_shape[site_dim] = abs(offset)
    pad = x.new_zeros(pad_shape)
    if offset > 0:
        return torch.cat([x.narrow(site_dim, offset, n - offset), pad], dim=site_dim)
    return torch.cat([pad, x.narrow(site_dim, 0, n + offset)], dim=site_dim)


def banded_matmul(D: Tensor, x: Tensor) -> Tensor:
    """``D @ x`` for a banded block and a per-site right-hand side.

    ``x`` is ``(*batch, N, c)`` (a vector per site, ``base_ndim = 1``) or
    ``(*batch, N, c, k)`` (``base_ndim = 2``). The result keeps the per-site
    layout ``(*batch, N, r[, k])``.
    """
    _check_banded(D)
    if x.sub_batch_ndim != 1 or x.base_ndim not in (1, 2):
        raise ValueError(
            "banded_matmul: right-hand side must be per site (*batch, N, c[, k]), got "
            f"sub_batch_ndim={x.sub_batch_ndim}, base_ndim={x.base_ndim}"
        )
    p = half_bandwidth_of(D)
    vec = x.base_ndim == 1
    xd = x.data.unsqueeze(-1) if vec else x.data  # (*bx, N, c, k)
    Dd = D.data  # (*bD, N, q, r, c)
    batch_ndim = max(D.batch_ndim, x.batch_ndim)
    Dd = Dd.reshape(*((1,) * (batch_ndim - D.batch_ndim)), *Dd.shape)
    xd = xd.reshape(*((1,) * (batch_ndim - x.batch_ndim)), *xd.shape)
    site_dim = batch_ndim
    out = None
    for o in range(-p, p + 1):
        term = Dd.select(site_dim + 1, p + o) @ _shift_sites(xd, o, site_dim)
        out = term if out is None else out + term
    assert out is not None
    if vec:
        out = out.squeeze(-1)
    return Tensor(out, batch_ndim, 1)


def banded_to_dense(D: Tensor) -> Tensor:
    """Dense ``(*batch, N r, N c)`` matrix of a banded block (for checks and tests)."""
    _check_banded(D)
    p = half_bandwidth_of(D)
    Dd = D.data
    n_site = int(D.sub_batch_shape[0])
    r, c = int(D.base_shape[0]), int(D.base_shape[1])
    lead = Dd.shape[: D.batch_ndim]
    J = Dd.new_zeros(*lead, n_site, r, n_site, c)
    for i in range(n_site):
        for o in range(-p, p + 1):
            if 0 <= i + o < n_site:
                J[..., i, :, i + o, :] = Dd[..., i, p + o, :, :]
    return Tensor(J.reshape(*lead, n_site * r, n_site * c), D.batch_ndim, 0)


def _to_block_tridiagonal(
    Dd: torch.Tensor, p: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Group ``p`` sites per block: ``(*, N, 2p+1, m, m)`` -> L, A, U ``(*, n, p m, p m)``.

    ``N`` is padded up to ``n p`` with identity rows. ``L[0]`` and ``U[n-1]`` are zero.
    """
    n_site, q, m = Dd.shape[-4], Dd.shape[-3], Dd.shape[-1]
    lead = Dd.shape[:-4]
    n_blk = -(-n_site // p)
    n_pad = n_blk * p - n_site
    if n_pad > 0:
        centre = (torch.arange(q, device=Dd.device) == q // 2).to(Dd.dtype)
        eye = torch.eye(m, dtype=Dd.dtype, device=Dd.device)
        pad = (centre[:, None, None] * eye).expand(*lead, n_pad, q, m, m)
        Dd = torch.cat([Dd, pad], dim=-4)
    # J[..., I, s, :, :] for s = 0, 1, 2 -> blocks (I, I-1), (I, I), (I, I+1)
    rows = []
    for a in range(p):  # site a within the block row
        Da = Dd[..., a::p, :, :, :]  # (*, n, q, m, m)
        cols = []
        for s in range(3):
            parts = []
            for cc in range(p):  # site cc within the target block
                t = (s - 1) * p + cc  # target site offset relative to block start
                o = t - a
                if -p <= o <= p:
                    parts.append(Da[..., p + o, :, :])
                else:
                    parts.append(Dd.new_zeros(*lead, n_blk, m, m))
            cols.append(torch.cat(parts, dim=-1))  # (*, n, m, b)
        rows.append(torch.stack(cols, dim=-3))  # (*, n, 3, m, b)
    J = torch.cat(rows, dim=-2)  # (*, n, 3, b, b)
    L, A, U = J[..., 0, :, :], J[..., 1, :, :], J[..., 2, :, :]
    first = torch.ones(n_blk, 1, 1, dtype=Dd.dtype, device=Dd.device)
    last = first.clone()
    first[0] = 0
    last[-1] = 0
    return L * first, A, U * last


#: Blocks up to this size are multiplied by broadcast-multiply-sum: a batched
#: ``bmm`` of tiny matrices is launch-bound on GPUs and fuses poorly when compiled.
_SMALL_BLOCK = 8


def _mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``a @ b`` on the last two axes, broadcast-multiply-sum for small blocks."""
    if a.shape[-1] <= _SMALL_BLOCK:
        return (a.unsqueeze(-1) * b.unsqueeze(-3)).sum(dim=-2)
    return a @ b


def _block_solve(A: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    """``A^{-1} X`` for a batch of square blocks; a 1x1 block is a division."""
    if A.shape[-1] == 1:
        return X / A
    return torch.linalg.solve(A, X)


def _right_solve(A: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    """``X A^{-1}``."""
    if A.shape[-1] == 1:
        return X / A
    return torch.linalg.solve(A.mT, X.mT).mT


def _thomas(L: torch.Tensor, A: torch.Tensor, U: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    n = A.shape[-3]
    Ap = [A[..., 0, :, :]]
    dp = [d[..., 0, :, :]]
    for i in range(1, n):
        w = _right_solve(Ap[-1], L[..., i, :, :])
        Ap.append(A[..., i, :, :] - _mm(w, U[..., i - 1, :, :]))
        dp.append(d[..., i, :, :] - _mm(w, dp[-1]))
    x = [_block_solve(Ap[-1], dp[-1])]
    for i in range(n - 2, -1, -1):
        x.insert(0, _block_solve(Ap[i], dp[i] - _mm(U[..., i, :, :], x[0])))
    return torch.stack(x, dim=-3)


def _shift_blocks(x: torch.Tensor, s: int, fill_eye: bool) -> torch.Tensor:
    """``y[I] = x[I - s]`` along the block axis (-3); ``fill_eye`` pads with identity."""
    n = x.shape[-3]
    s = max(-n, min(n, s))
    pad = x.new_zeros(*x.shape[:-3], abs(s), x.shape[-2], x.shape[-1])
    if fill_eye:
        pad = pad + torch.eye(x.shape[-2], x.shape[-1], dtype=x.dtype, device=x.device)
    if s > 0:
        return torch.cat([pad, x[..., : n - s, :, :]], dim=-3)
    return torch.cat([x[..., -s:, :, :], pad], dim=-3)


def _pcr(L: torch.Tensor, A: torch.Tensor, U: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    n = A.shape[-3]
    for j in range(max(1, math.ceil(math.log2(n))) if n > 1 else 0):
        s = 2**j
        alpha = -_right_solve(_shift_blocks(A, s, True), L)
        gamma = -_right_solve(_shift_blocks(A, -s, True), U)
        A = A + _mm(alpha, _shift_blocks(U, s, False)) + _mm(gamma, _shift_blocks(L, -s, False))
        d = d + _mm(alpha, _shift_blocks(d, s, False)) + _mm(gamma, _shift_blocks(d, -s, False))
        L = _mm(alpha, _shift_blocks(L, s, False))
        U = _mm(gamma, _shift_blocks(U, -s, False))
    return _block_solve(A, d)


def banded_solve(D: Tensor, b: Tensor, method: BandedSolveMethod = "pcr") -> Tensor:
    """Solve ``D x = b`` for a banded block ``D``.

    ``b`` is per site, ``(*batch, N, m)`` or ``(*batch, N, m, k)``; the result has
    the same layout. ``method`` selects block parallel cyclic reduction (``"pcr"``)
    or block Thomas (``"thomas"``). No pivoting across blocks: the diagonal blocks
    must stay invertible during the elimination.
    """
    _check_banded(D)
    if method not in ("pcr", "thomas"):
        raise ValueError(f"banded_solve: method must be 'pcr' or 'thomas', got {method!r}")
    if b.sub_batch_ndim != 1 or b.base_ndim not in (1, 2):
        raise ValueError(
            "banded_solve: right-hand side must be per site (*batch, N, m[, k]), got "
            f"sub_batch_ndim={b.sub_batch_ndim}, base_ndim={b.base_ndim}"
        )
    n_site = int(D.sub_batch_shape[0])
    if int(b.sub_batch_shape[0]) != n_site:
        raise ValueError(
            f"banded_solve: matrix has {n_site} sites, right-hand side {int(b.sub_batch_shape[0])}"
        )
    m = int(D.base_shape[0])
    if int(D.base_shape[1]) != m:
        raise ValueError(f"banded_solve: diagonal blocks must be square, got {tuple(D.base_shape)}")
    p = half_bandwidth_of(D)
    vec = b.base_ndim == 1
    bd = b.data.unsqueeze(-1) if vec else b.data  # (*bb, N, m, k)
    Dd = D.data
    batch_ndim = max(D.batch_ndim, b.batch_ndim)
    Dd = Dd.reshape(*((1,) * (batch_ndim - D.batch_ndim)), *Dd.shape)
    bd = bd.reshape(*((1,) * (batch_ndim - b.batch_ndim)), *bd.shape)
    lead = torch.broadcast_shapes(Dd.shape[:batch_ndim], bd.shape[:batch_ndim])
    Dd = Dd.expand(*lead, *Dd.shape[batch_ndim:])
    bd = bd.expand(*lead, *bd.shape[batch_ndim:])
    L, A, U = _to_block_tridiagonal(Dd, p)
    n_blk = A.shape[-3]
    k = bd.shape[-1]
    n_pad = n_blk * p - n_site
    if n_pad > 0:
        bd = torch.cat([bd, bd.new_zeros(*lead, n_pad, m, k)], dim=-3)
    rhs = bd.reshape(*lead, n_blk, p * m, k)
    x = (_pcr if method == "pcr" else _thomas)(L, A, U, rhs)
    x = x.reshape(*lead, n_blk * p, m, k)[..., :n_site, :, :]
    if vec:
        x = x.squeeze(-1)
    return Tensor(x, batch_ndim, 1)


# ---------------------------------------------------------------------------
# Structure probe
# ---------------------------------------------------------------------------


def probe_direction_seed(
    primal: TensorWrapper, generator: torch.Generator | None = None
) -> TensorWrapper:
    """A single random direction (one ``full`` K axis of size 1) shaped like ``primal``.

    Used by the ``check_structure`` probe: pushing it through a model gives the
    exact ``J r`` to compare with the product of the stored (banded) pieces.
    """
    data = torch.rand(primal.data.shape, generator=generator, dtype=primal.dtype, device="cpu").to(
        primal.device
    )
    n_sub = primal.sub_batch_ndim
    return type(primal)(
        data.unsqueeze(0),
        sub_batch_ndim=n_sub,
        sub_batch_state=("full",) * n_sub,
        sub_batch_meta=tuple(int(s) for s in primal.sub_batch_shape),
        k_ndim=1,
        k_state=("full",),
        k_pairing=(None,),
    )


def probe_direction_value(seed: TensorWrapper) -> TensorWrapper:
    """The direction carried by a :func:`probe_direction_seed`, as a plain value."""
    return type(seed)(seed.data[0], sub_batch_ndim=seed.sub_batch_ndim)


def probe_tangent_value(tangent: TensorWrapper) -> TensorWrapper:
    """A one-direction tangent as a plain value (K and broadcast axes expanded)."""
    from neml2.types.functions import fullify  # noqa: PLC0415

    t = fullify(tangent)
    if t.sub_batch_state and any(st == "broadcast" for st in t.sub_batch_state):
        t = t.materialize()
    if t.k_ndim != 1 or int(t.data.shape[0]) != 1:
        raise ValueError(f"probe_tangent_value: expected one direction, got k_ndim={t.k_ndim}")
    return type(t)(t.data[0], sub_batch_ndim=t.sub_batch_ndim)


def relative_difference(a: TensorWrapper, b: TensorWrapper) -> float:
    """``max |a - b| / max(max |a|, max |b|, tiny)`` after broadcasting."""
    da, db = torch.broadcast_tensors(a.data.detach(), b.data.detach())
    scale = max(float(da.abs().max()), float(db.abs().max()), torch.finfo(da.dtype).tiny)
    return float((da - db).abs().max()) / scale


__all__ = [
    "BandedSolveMethod",
    "band_width",
    "banded_from_shared_tangent",
    "banded_matmul",
    "banded_shared_seed",
    "banded_solve",
    "banded_to_dense",
    "banded_zeros",
    "half_bandwidth_of",
    "probe_direction_seed",
    "probe_direction_value",
    "probe_tangent_value",
    "relative_difference",
]
