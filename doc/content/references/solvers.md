(solvers-reference)=
# Solvers

Solvers drive the implicit update at the heart of a rate-form constitutive
model. When a model has no closed form — the state at the end of a step depends
on itself — it is written as a residual $r(u, g) = 0$ (unknowns $u$, given
inputs $g$), wrapped in an [](models-ImplicitUpdate), and handed to a solver
that finds the root. This page is the conceptual map of the available solvers
and when to reach for each; the [`[Solvers]` catalog](solvers-syntax) is the
canonical per-type option list (every field, its meaning, its default).

Two kinds compose:

- a **nonlinear solver** runs the outer Newton iteration over $r(u) = 0$;
- a **linear solver** solves the linear system in each Newton step
  ($J\,\Delta u = -r$, where $J = \partial r / \partial u$). The nonlinear
  solver names it through its `linear_solver` field.

## Nonlinear solvers

- [](solvers-Newton) — Newton–Raphson. Each iteration assembles the residual
  and its Jacobian and takes one linear solve; it stops when the relative or
  absolute residual norm falls below `rel_tol` / `abs_tol`, or errors at
  `max_its`. Set `NEML2_LOGS=newton=info` (or `=debug` for the per-iteration
  convergence history); see [](verbosity-control). This is the default choice.
  `abs_tol` is in the units of the residual, so it can fall below round-off when
  the unknowns are large. Setting `step_tol` (off by default; e.g. `1e-12`) also
  accepts an element once the full Newton step is negligible relative to the
  solution, $\max|\Delta u| \le$ `step_tol` $\max|u|$ in every unknown group,
  whatever the units. Do not confuse it with `substep_del_tol`, which guards the
  masked (substepping) solve against false convergence: there `rel_tol` counts
  only if the step actually taken, over all groups together, is also small. That
  option makes convergence stricter and is far too loose (`1e-6`) to accept a
  solution by itself; `step_tol` adds a way to converge.
- [](solvers-NewtonWithLineSearch) — Newton with a globalized step. When the
  full Newton step overshoots (stiff or far-from-solution problems), a line
  search (`BACKTRACKING` or `STRONG_WOLFE`) scales it back to guarantee residual
  decrease. Reach for it when plain Newton stalls or diverges; it inherits every
  `Newton` option and adds the `linesearch_*` controls.

## Linear solvers

Each Newton step solves $J\,\Delta u = -r$. The choice trades assembly +
factorization cost against per-iteration cost.

**Direct** — assemble $J$ and factorize it:

- [](solvers-DenseLU) — a dense LU solve of a single-group system. The default,
  and the right choice for the common small dense update (e.g. a $6\times6$
  stress return).
- [](solvers-SchurComplement) — a block factorization for a two-group system
  (one `BLOCK` + one `DENSE` group, e.g. crystal plasticity's per-grain state
  coupled to a global unknown). It inverts the primary block and solves the
  Schur complement, each with its own nested linear solver (`primary_solver` /
  `schur_solver`).
- [](solvers-BlockTridiagonal) — the solver of a `block_tridiagonal` group:
  unknowns on one ordered site axis (finite-volume cells, size bins) whose
  residuals couple each site only to its near neighbours. See
  [](solvers-banded-sites) below. Use it alone for a single-group system, or as
  the `primary_solver` of a `SchurComplement` when a few shared unknowns couple
  to all the sites.

**Matrix-free iterative** — never assemble $J$; apply $J\,v$ directly:

- [](solvers-GMRES) / [](solvers-BiCGStab) — Krylov solvers that reach the
  solution through a handful of Jacobian-vector products. For the large,
  well-conditioned systems of implicit backward-Euler updates, a few matvecs
  beat an $O(N^3)$ dense factorization, and the win grows with system size and
  on GPU. `GMRES` keeps a restart window (`restart`); both take `max_its` /
  `abs_tol` / `rel_tol`. The inner tolerance can be loose — the outer Newton
  re-solves each step, so an inexact inner solve still converges.

### Preconditioners

An iterative linear solver may take a preconditioner $M^{-1} \approx J^{-1}$
that clusters the spectrum and cuts the iteration count. Each is an authored
`[Solvers]` object referenced by `GMRES` / `BiCGStab`:
[](solvers-NoPreconditioner) (the default), [](solvers-JacobiPreconditioner),
[](solvers-BlockJacobiPreconditioner), and [](solvers-FullPreconditioner).
The `cache_strategy` field governs how often the preconditioner is rebuilt
across Newton iterations — `none` (every step), `chord` (build once, reuse), or
`max_its` (rebuild when a solve exceeds `cache_max_its` iterations).

(solvers-banded-sites)=
### Unknowns on one site axis: `block_tridiagonal`

A finite-volume model on $N$ cells, or a population balance (KWN) on $N$ size
bins, has a site axis: the residual of site $i$ depends only on the sites
$i-p, \dots, i+p$, because a cell changes only through the fluxes at its edges.
Its Jacobian is **banded** with half bandwidth $p$ (tridiagonal for $p = 1$).
Declaring the site group dense ignores that: the Jacobian is built with one
direction per site and stored as $N \times N$ per batch entry, so its memory grows
as $N^2$ and the build, not the factorization, dominates. At the batch sizes of a
finite element run (one size distribution per quadrature point) this limits the
number of sites to a few hundred.

Declaring the group `block_tridiagonal` uses the band instead:

```ini
[EquationSystems]
  [eq_sys]
    type = NonlinearSystem
    model = 'implicit_rate'
    unknowns = 'number_density ; vf'
    residuals = 'number_density_residual ; vf_residual'
    structure = 'block_tridiagonal dense'
    half_bandwidth = '1 0'      # optional, default 1
  []
[]
[Solvers]
  [newton]
    type = Newton
    linear_solver = 'schur'
  []
  [schur]
    type = SchurComplement
    primary_solver = 'bins'
    schur_solver = 'lu'
  []
  [bins]
    type = BlockTridiagonal     # method = 'pcr' (default) or 'thomas'
  []
  [lu]
    type = DenseLU
  []
[]
```

- **Shared directions.** Because site $i$ sees only $2p+1$ sites, $2p+1$
  directions per unknown component recover the band exactly: direction $k$ moves
  every site $j$ with $j \bmod (2p+1) = k$, and each row picks up exactly one site
  of its stencil. The build costs $2p+1$ directions instead of $N$, and the
  models are unchanged.
- **Storage.** The block of the group with itself is stored as
  $(\ldots, N, 2p+1, m, m)$ ($m$ unknown components per site); its blocks against
  other groups are stored as for a `block` group.
- **Solve.** Grouping $p$ sites per block makes the band block tridiagonal.
  [](solvers-BlockTridiagonal) solves it by block parallel cyclic reduction
  ($\lceil \log_2 n \rceil$ steps over all blocks at once) or block Thomas. Prefer
  PCR for compiled models: `neml2-compile` unrolls the Thomas sweep over the sites,
  so its compile time grows with the number of sites.

**The rule on sums.** A site residual may see a sum over the sites only through
an unknown of another (border) group, never directly — mixing all the sites
breaks the shared directions. The volume fraction of a KWN model,
$f = \sum_i w_i\,n_i$, is such a sum: make it an unknown in a `dense` group with
its own residual $f - \sum_i w_i n_i = 0$, as above, and let the bin residuals
read $f$. The crystal-plasticity Taylor model follows the same rule: a grain
residual sees the global unknowns, not the average over grains.

**Checking it.** Neither the stencil width nor the rule on sums is detected
automatically. `check_structure = true` on the system pushes one random
direction through the model before each eager solve and compares it with the
product of the stored pieces; a stencil wider than `half_bandwidth` or a direct
sum over the sites raises an error. It costs one extra model evaluation per
solve and is ignored by the compiled routes, so use it while setting a model up.

**Limits.** One site axis per variable; all `block_tridiagonal` groups of a system
share one `half_bandwidth`, and a system cannot mix `block` and
`block_tridiagonal` groups. No pivoting across blocks: the diagonal blocks must
stay invertible during the elimination (a non-finite result raises the
recoverable `ConvergenceError`). No periodic ends. `DenseLU` and the iterative
solvers refuse a `block_tridiagonal` group, and the pyzag adapter does not
support it yet.

## Derivative (sensitivity) solvers

Differentiating through the converged solve uses the implicit function theorem,
which needs its own linear solves: $\partial u/\partial g = -J^{-1}\,\partial
r/\partial g$ (inputs) and $\partial u/\partial \theta = -J^{-1}\,\partial
r/\partial \theta$ (parameters). [](models-ImplicitUpdate) exposes these as
`input_sensitivity_solver` and `param_sensitivity_solver`. Both default to a
direct solve — so derivatives stay exact regardless of the forward solver — and
either can be set to an iterative solver to trade exactness for speed on large
systems.

## Wiring it together

A solver is assembled from the objects it references. A `Newton` names its
`linear_solver`; an iterative linear solver may name a preconditioner; an
`ImplicitUpdate` names the `Newton` (and, optionally, distinct sensitivity
solvers):

```ini
[Solvers]
  [newton]
    type = Newton
    linear_solver = 'gmres'
  []
  [gmres]
    type = GMRES
    preconditioner = 'bjac'
    cache_strategy = 'chord'
  []
  [bjac]
    type = BlockJacobiPreconditioner
  []
[]

[Models]
  [model]
    type = ImplicitUpdate
    equation_system = 'eq_sys'
    solver = 'newton'
  []
[]
```

## See also

- The [`[Solvers]` catalog](solvers-syntax) — the exhaustive per-type option
  reference (fields, meanings, defaults).
- [](tutorials-models-implicit-model) — a worked implicit update, from residual
  to Newton solve to differentiating through it.
- [](model-compilation-pipeline) — how the direct and iterative solves are
  lowered when a model is compiled with `neml2-compile`.
