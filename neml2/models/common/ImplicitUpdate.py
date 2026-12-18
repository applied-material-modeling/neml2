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

"""Composable implicit update model for Python-native residuals."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import torch

from ...es import AssembledMatrix, AxisLayout, ModelNonlinearSystem, SparseVector
from ...es._helpers import _flatten_base, lag_order
from ...es.assembled import fold_site_rows
from ...factory import register_neml2_object
from ...schema import HitSchema, dependency, option
from ...solvers import ConvergenceError, DenseLU, Newton, RetCode
from ...types import Tensor, TensorWrapper
from ...types.functions import fullify
from .._hit import _opt_list_str
from ..chain_rule import ChainRuleDict
from ..model import Model, register_submodule

if TYPE_CHECKING:
    import nmhit

    from ...factory import _NativeInputFile
    from ...solvers import GMRES, BiCGStab
    from ...solvers.newton import _LinearSolver


#: Falsy spellings of a boolean env var (case-insensitive, trimmed); anything
#: else that is set counts as truthy. Mirrors the C++ parse in
#: ``aoti/solve.cpp::capture_solve_failure_enabled`` so both routes agree.
_FALSY_ENV = frozenset({"", "0", "false", "no", "off"})


def _env_flag(name: str) -> bool:
    """Truthy/falsy read of a boolean env var: unset / ``""`` / ``0`` / ``false``
    / ``no`` / ``off`` (case-insensitive) are OFF, everything else is ON."""
    v = os.environ.get(name)
    return v is not None and v.strip().lower() not in _FALSY_ENV


def _capture_solve_failure() -> bool:
    """Whether to attach a *failure context* (per-element convergence mask +
    best-effort iterate) to the ``ConvergenceError`` a failed solve raises, for
    offline debugging. Opt-in via the ``NEML2_CAPTURE_SOLVE_FAILURE`` env var
    (truthy/falsy) because the capture costs an extra masked re-solve. Same switch
    the compiled runtime reads in ``aoti/solve.cpp`` so both routes enrich the
    exception identically."""
    return _env_flag("NEML2_CAPTURE_SOLVE_FAILURE")


def _var_offset(layout: AxisLayout, group_index: int, name: str) -> tuple[int, int]:
    # Per-variable storage width in the assembled block: base folded with any extra
    # (DENSE: full sub-batch; BLOCK: trailing axes beyond the group common prefix),
    # matching AssembledMatrix's own slicing convention.
    structure = layout.structure[group_index]
    offset = 0
    for candidate in layout.groups[group_index]:
        size = AssembledMatrix._var_storage(layout, group_index, candidate, structure)
        if candidate == name:
            return offset, offset + size
        offset += size
    raise KeyError(f"Variable {name!r} is not in layout group {group_index}")


def _matrix_variable_block(
    matrix: AssembledMatrix,
    row_name: str,
    col_name: str,
) -> Tensor:
    """Sub-block of ``matrix`` for one ``(row_var, col_var)`` pair.

    Returns a :class:`~neml2.types.Tensor` slice via the ``.base[..., r, c]``
    region-view indexing so the caller never sees a raw ``torch.Tensor``.
    """
    row_group_index = next(
        i for i, group in enumerate(matrix.row_layout.groups) if row_name in group
    )
    col_group_index = next(
        i for i, group in enumerate(matrix.col_layout.groups) if col_name in group
    )
    row_start, row_end = _var_offset(matrix.row_layout, row_group_index, row_name)
    col_start, col_end = _var_offset(matrix.col_layout, col_group_index, col_name)
    block = matrix.tensors[row_group_index][col_group_index]
    return block.base[..., row_start:row_end, col_start:col_end]


def _conform_to_declared_sub_batch(
    name: str,
    value: TensorWrapper,
    declared: torch.Size | None,
) -> TensorWrapper:
    """Give *value* the sub-batch axes ``[Settings]`` declares for *name*.

    An initial guess is often a seed rather than a shaped field -- a scalar
    initial condition, or a predictor output built from one. Broadcasting
    handles that everywhere except the equation-system layout, which needs the
    axes to actually be there to count rows against the residual. Since the
    declaration says how wide they are, put them there; this is what lets an
    initial condition go back to being a value (``Scalar(10.0)``) instead of a
    hand-built ``(nbatch, nslip)`` tensor whose only job was to establish a
    shape.

    A value that already carries a sub-batch region is left alone, but must
    agree with the declaration -- two different extents for one variable is a
    contradiction, not something to reconcile silently.

    An unmarked value is only expanded when it has no batch axes at all. With
    batch axes present nothing in the value distinguishes "twelve batch
    members" from "twelve sites", and expanding regardless turns a value that
    already meant sites into ``(12, 12)`` without a word. Guessing is worse
    than refusing, so this raises and the caller says which it meant. This is
    the same rule :func:`~neml2.settings.sub_batch_conflict` applies to the
    driver's initial conditions and forces, so a value that got past the
    driver reshapes here exactly as the driver assumed it would.
    """
    if declared is None or len(declared) == 0:
        return value
    if value.sub_batch_ndim > 0:
        if tuple(value.sub_batch_shape) != tuple(declared):
            raise ValueError(
                f"ImplicitUpdate: [Settings]/example_batch_shape declares {name} "
                f"sub_batch={tuple(declared)}, but its initial guess carries "
                f"sub_batch={tuple(value.sub_batch_shape)} (shape {tuple(value.shape)}). "
                f"Drop one or make them agree."
            )
        return value
    if len(value.batch_shape) > 0:
        raise ValueError(
            f"ImplicitUpdate: [Settings]/example_batch_shape declares {name} "
            f"sub_batch={tuple(declared)}, but its initial guess is unmarked with "
            f"batch shape {tuple(value.batch_shape)} (shape {tuple(value.shape)}). "
            f"Expanding it would append the declared axes to axes that may already "
            f"be them. Mark it with sub_batch_ndim=, or drop the batch axes and let "
            f"the declaration supply them."
        )
    for axis, size in enumerate(declared):
        value = value.sub_batch.expand_at(int(size), axis)
    return value


def _resolve_unknown_sbn(
    unknown_name: str,
    *,
    produced: TensorWrapper | None,
    input_sbn: Mapping[str, int],
    declared: Mapping[str, torch.Size] | None = None,
) -> int:
    """How many trailing batch axes of *unknown_name* are sub-batch axes.

    A sub-batch axis is a property of the *variable*, so every lag of it
    (``alpha``, ``alpha~1``, ...), the initial guess produced for it, and the
    input file's declaration all describe the same rank. Three kinds of signal
    are available here:

    * ``[Settings]/example_batch_shape``, via
      :attr:`~neml2.es.ModelNonlinearSystem.declared_sub_batch_shapes` -- the
      only signal that exists before any tensor does, and the only one
      available to an unknown with neither a history input nor a predictor;
    * the caller's inputs, via their ``sub_batch_ndim`` (``input_sbn``);
    * the value :meth:`ImplicitUpdate._initial_unknowns` produced — from a
      predictor, which is a producer and returns typed, so its metadata is an
      assertion, not a guess.

    A signal of ``0`` is indistinguishable from *unmarked*, so it can never
    contradict a positive one; the answer is the positive rank they agree on,
    or ``0`` when nothing asserts anything. Two *different* positive ranks
    cannot both be right and raise.

    Reading only the history inputs -- which is what this did before -- silently
    returned ``0`` for an unknown with no history (a rate, e.g. ``slip_rates``),
    discarding the sub-batch axis a predictor had just marked and leaving the
    residual model to fail on an unmarked value far downstream.
    """
    asserted: dict[str, int] = {}
    declared_sub = (declared or {}).get(unknown_name)
    if declared_sub is not None and len(declared_sub) > 0:
        asserted[f"{unknown_name} ([Settings]/example_batch_shape)"] = len(declared_sub)
    for name, sbn in input_sbn.items():
        if sbn > 0 and lag_order(name)[0] == unknown_name:
            asserted[name] = sbn
    if produced is not None and produced.sub_batch_ndim > 0:
        asserted[f"{unknown_name} (initial guess)"] = produced.sub_batch_ndim
    ranks = set(asserted.values())
    if not ranks:
        return 0
    if len(ranks) > 1:
        detail = ", ".join(f"{k}={v}" for k, v in sorted(asserted.items()))
        raise ValueError(
            f"ImplicitUpdate: conflicting sub-batch ranks for unknown {unknown_name!r} "
            f"({detail}). A sub-batch axis belongs to the variable, so every lag of it "
            f"and its initial guess must agree."
        )
    return ranks.pop()


def _matrix_pushforward(
    block: Tensor,
    tangent: TensorWrapper,
    output_type: type[TensorWrapper],
    output_sub_batch_shape: torch.Size,
) -> TensorWrapper:
    """Apply an assembled ``du/dg`` block to a leading-K typed tangent.

    Tangents in a ``ChainRuleDict`` are always typed wrappers; the leading
    ``K`` direction axis is the chain-rule batch dim. The block is a
    :class:`~neml2.types.Tensor` with ``base_ndim=2`` (rows x cols of the
    assembled Jacobian sub-block). Flatten the tangent's sub-batch + base
    into a single DOF axis, wrap as :class:`Tensor`, contract via
    :class:`Tensor` matmul, then unflatten back to the output wrapper's
    typed shape.
    """
    # A per-site (paired) tangent stores all sites in one direction; the DENSE
    # block couples sites, so enumerate them before folding into the DOF axis.
    if any(p is not None for p in tangent.k_pairing):
        tangent = fullify(tangent).materialize()
    # Flatten the tangent's (*sub_batch, *BASE) trailing axes into a
    # single DOF axis, wrap as a Tensor whose batch_ndim covers the
    # leading (K, *dynamic_batch) axes. ``tangent.dynamic_batch_shape``
    # already includes the chain-rule K dim, so it is the full leading
    # axis count for the flat tensor.
    type_t = type(tangent)
    # Leading axes to preserve when flattening the tangent's trailing
    # (sub_batch + base) axes into a single DOF axis. A chain-rule tangent's
    # layout is [K | dynamic_batch | sub_batch | base] (see neml2.types._base):
    # the leading region is the K (seed-direction) axes PLUS the dynamic batch
    # axes. The earlier code used len(dynamic_batch_shape), which by definition
    # excludes the K region (dynamic_batch_shape starts after k_ndim), so for a
    # tangent carrying k_ndim > 0 it dropped the K axis -- e.g. an SR2 tangent
    # (K=6, batch=8, base=6) was flattened as if its leading shape were just
    # (8,) and reshaped to (6, 6), failing on size 288.
    dyn_ndim = tangent.k_ndim + len(tangent.dynamic_batch_shape)
    sub_total = 1
    for s in tangent.sub_batch_shape:
        sub_total *= int(s)
    base_size = 1
    for s in type_t.BASE_SHAPE:
        base_size *= int(s)
    flat_tangent_data = tangent.data.reshape(*tangent.data.shape[:dyn_ndim], sub_total * base_size)
    flat_tangent = Tensor(flat_tangent_data, batch_ndim=dyn_ndim, sub_batch_ndim=0)
    # Contract: (*Bblock, n_row, n_col) @ (K, *dyn, n_col) -> (K, *dyn, n_row).
    # Tensor.__matmul__ broadcasts the leading batch axes naturally.
    contribution_t = block @ flat_tangent
    # Re-shape the trailing n_row axis into (*output_sub_batch, *output_BASE).
    out_trailing = (*output_sub_batch_shape, *output_type.BASE_SHAPE)
    if out_trailing:
        contribution = contribution_t.data.reshape(*contribution_t.batch_shape, *out_trailing)
    else:
        # Scalar output with no sub-batch: drop the trailing length-1.
        contribution = contribution_t.data.squeeze(-1)
    # The generic Tensor matmul above is K-unaware (it folds the leading K axes
    # into batch), so re-declare the K region on the output: the contribution's
    # leading axes are [K | dynamic_batch], and downstream chain-rule ops + the
    # final Jacobian assembly need k_ndim to map the K directions back onto the
    # seeded input's base. Carry the tangent's K metadata through unchanged --
    # the contraction touches only the trailing DOF axis, leaving K intact.
    return output_type(
        contribution,
        sub_batch_ndim=len(output_sub_batch_shape),
        k_ndim=tangent.k_ndim,
        k_state=tangent.k_state,
        k_pairing=tangent.k_pairing,
    )


@register_neml2_object("ImplicitUpdate")
class ImplicitUpdate(Model):
    """Update an implicit model by solving the underlying nonlinear system of equations."""

    # Construction-only options (the I/O is dynamic — derived from the wrapped
    # system's unknowns/givens in __init__ — so the schema declares no
    # input/output variables). Drives the syntax catalog; ``from_hit`` below
    # owns the actual parsing (predictor needs the not-natively-registered
    # fallback warning).
    hit = HitSchema(
        dependency(
            "equation_system",
            "get_equation_system",
            "The nonlinear system of equations to solve",
        ),
        dependency(
            "solver",
            "get_solver",
            "Solver used to solve the nonlinear system of equations",
        ),
        dependency(
            "input_sensitivity_solver",
            "get_solver",
            "Linear solver for the input-sensitivity (implicit-function-theorem) solve "
            "du/dg = -A^{-1} B when differentiating outputs w.r.t. inputs. Defaults to the "
            "Newton's linear_solver; set a direct solver (e.g. DenseLU) here to keep input "
            "derivatives exact under an iterative forward solve.",
            default=None,
        ),
        dependency(
            "param_sensitivity_solver",
            "get_solver",
            "Linear solver for the parameter-sensitivity solve du/dtheta = -A^{-1} dr/dtheta "
            "when differentiating outputs w.r.t. (promoted) parameters. Defaults to the "
            "Newton's linear_solver; set a direct solver (e.g. DenseLU) here for exact "
            "parameter derivatives under an iterative forward solve.",
            default=None,
        ),
        dependency(
            "predictor",
            "get_model",
            "An optional predictor to provide an initial guess for the nonlinear solve.",
            default=None,
        ),
        option(
            "max_substepping_level",
            int,
            "Adaptive sub-incrementation depth cap, applied by the COMPILED AOTI "
            "routes only (``neml2-compile``). 0 (default) disables substepping. Level "
            "L lets the compiled solve recursively bisect a failing increment down to "
            "depth L (up to 2^L sub-steps), per-element, interpolating paired forces "
            "and chaining state; a sub-step still failing at depth L raises a "
            "recoverable ConvergenceError so an outer time-stepper can cut the step. "
            "The eager runtime does NOT sub-increment: evaluating an ImplicitUpdate "
            "eagerly with this set > 0 raises (substepping is an AOTI-only feature).",
            default=0,
        ),
        option(
            "incremental_variables",
            list,
            "Names of driving-force inputs the substep driver ramps across each sub-step -- "
            "interpolating the force from its previous-step value to its current value rather "
            "than applying the full increment at once. List a total-form force here (e.g. the "
            "deformation gradient) to sub-increment it; its previous-step value is supplied "
            "automatically. A force that already has a ``~1`` counterpart is ramped without "
            "being listed. Applied by the compiled AOTI routes only; not used by the eager "
            "runtime.",
            default=[],
            optional_reader=_opt_list_str,
        ),
    )

    @classmethod
    def from_hit(cls, node: nmhit.Node, factory: _NativeInputFile) -> ImplicitUpdate:
        system = factory.get_equation_system(node.param_str("equation_system"))
        solver = factory.get_solver(node.param_str("solver"))
        in_sens_name = node.param_optional_str("input_sensitivity_solver", "")
        param_sens_name = node.param_optional_str("param_sensitivity_solver", "")
        input_sensitivity_solver = factory.get_solver(in_sens_name) if in_sens_name else None
        param_sensitivity_solver = factory.get_solver(param_sens_name) if param_sens_name else None
        predictor: Model | None = None
        pred_node = node.find("predictor")
        if pred_node is not None:
            # No try/except here, deliberately. This used to swallow KeyError and
            # fall back to "no predictor (initial guess = zero)", from the v3
            # migration when a HIT type might not yet have a native port. Every
            # type is ported now -- the factory's own contract is that the native
            # surface "must cover every HIT type loaded through neml2" -- so the
            # fallback could no longer fire for its intended reason, and instead
            # caught KeyError from ANYWHERE inside constructing the predictor
            # graph: a missing [Models/...] block, a stale name in a
            # ComposedModel's member list, an unresolvable variable. Each of
            # those became a warning plus a silently disabled predictor, which
            # surfaces much later as an unexplained convergence failure rather
            # than as the wiring error it is.
            predictor = factory.get_model(node.param_str("predictor"))
        return cls(
            system,
            solver,
            predictor=predictor,
            input_sensitivity_solver=input_sensitivity_solver,
            param_sensitivity_solver=param_sensitivity_solver,
            max_substepping_level=int(node.param_optional_int("max_substepping_level", 0)),
            incremental_variables=_opt_list_str(node, "incremental_variables", []),
        )

    def __init__(
        self,
        system: ModelNonlinearSystem,
        solver: Newton,
        predictor: Model | None = None,
        input_sensitivity_solver: _LinearSolver | None = None,
        param_sensitivity_solver: _LinearSolver | None = None,
        max_substepping_level: int = 0,
        incremental_variables: list[str] | None = None,
    ) -> None:
        super().__init__()
        self.system = system
        # Register the residual model as a submodule so ``parameters()`` /
        # ``named_parameters()`` reach the leaves' calibration parameters.
        # ``ModelNonlinearSystem`` is a plain Python object (not an nn.Module),
        # so its ``.model`` attribute is otherwise invisible to the walker.
        # Prefer the residual's HIT block name (e.g. ``surface.E``) over an
        # opaque slot — falls back to ``_residual_model`` when the inner model
        # was built directly in Python or the name would collide.
        register_submodule(self, system.model, fallback="_residual_model")
        self.solver = solver
        # Derivative (sensitivity) linear solvers. Each governs one solve site:
        # `input_sensitivity_solver` the input IFT (du/dg, in
        # `_output_sensitivities`), `param_sensitivity_solver` the parameter adjoint
        # (du/dtheta, in `_ImplicitUpdateFn.backward`). Both default to a DIRECT
        # solve, so derivatives stay exact unless a matrix-free solver is opted in
        # here explicitly -- independent of the forward Newton's linear_solver.
        # Backward-compatible: the default reuses the forward linear_solver when it
        # is itself direct (so a SchurComplement forward keeps a Schur sensitivity
        # solve for its 2-group A), and falls back to DenseLU only when the forward
        # is matrix-free (which has no direct `.solve`).
        default_sensitivity = (
            DenseLU()
            if getattr(solver.linear_solver, "is_iterative", False)
            else solver.linear_solver
        )
        self.input_sensitivity_solver = (
            input_sensitivity_solver
            if input_sensitivity_solver is not None
            else default_sensitivity
        )
        self.param_sensitivity_solver = (
            param_sensitivity_solver
            if param_sensitivity_solver is not None
            else default_sensitivity
        )
        self.predictor = predictor
        self.last_iterations = 0
        self.last_status = RetCode.FAILURE

        predictor_outputs = set(predictor.output_spec) if predictor is not None else set()
        input_names = [
            name
            for name in system.model.input_spec
            if name in system.given_names or name not in predictor_outputs
        ]
        # The predictor may consume variables (e.g. <unknown>~1) that the
        # residual surface does not — those need to surface as ImplicitUpdate
        # inputs so the caller can supply them. C++ ImplicitUpdate does the
        # same: with a ConstantExtrapolationPredictor on the J2 return-map,
        # `flow_rate~1` appears as an input even though `surface` never
        # consumes it.
        if predictor is not None:
            for pred_in in predictor.input_spec:
                if pred_in not in input_names:
                    input_names.append(pred_in)

        all_specs = dict(system.model.input_spec)
        if predictor is not None:
            for pred_in, pred_type in predictor.input_spec.items():
                all_specs.setdefault(pred_in, pred_type)
        self.input_spec = {name: all_specs[name] for name in input_names}
        self.output_spec = {name: system.model.input_spec[name] for name in system.unknown_names}

        # --- Substepping configuration (AOTI-compile directives) -----------
        # These are consumed ONLY by the compiled AOTI export (which reads them as
        # attributes to build the per-element masked substep driver's metadata and
        # classifies roles via ``classify_substep_roles`` itself). The eager runtime
        # does not sub-increment; ``forward`` rejects a model that sets them (see the
        # guard in ``forward``). They are stored (not rejected at construction) so
        # ``neml2-compile`` can load the model and read them.
        self.max_substepping_level = int(max_substepping_level)
        self.incremental_variables = list(incremental_variables or [])
        not_given = [u for u in self.incremental_variables if u not in system.given_names]
        if not_given:
            raise ValueError(
                f"ImplicitUpdate: incremental_variables {not_given} are not driving-force "
                f"(given) inputs of this model; givens are {list(system.given_names)}."
            )
        # Auto-pair each ramped force X with a phantom old-value input ``X~1`` so the
        # compiled substep driver interpolates X~1 -> X across sub-spans (CUR_FORCE/OLD_FORCE
        # roles) instead of holding it static. The phantom is declared as a model input (so it
        # reaches ``meta["inputs"]`` -> the host gathers X's old value, and the C++ runtime
        # requires it) but is never consumed by the residual: the exporter keeps it out of the
        # residual's given groups. Appended last so it never displaces a real given[0].
        for name in self.incremental_variables:
            lag1 = f"{name}~1"
            self.input_spec.setdefault(lag1, self.input_spec[name])

    def _initial_unknowns(
        self,
        state: dict[str, TensorWrapper],
    ) -> dict[str, TensorWrapper]:
        if self.predictor is None:
            return {name: state[name] for name in self.system.unknown_names}

        predicted = self.predictor.call_by_name(state)
        unknowns: dict[str, TensorWrapper] = {}
        for name in self.system.unknown_names:
            if name in predicted:
                unknowns[name] = predicted[name]
            else:
                unknowns[name] = state[name]
        return unknowns

    def _try_solve(
        self,
        state: dict[str, TensorWrapper],
        sub_batch_ndim: dict[str, int] | None = None,
    ) -> tuple[SparseVector | None, RetCode]:
        """Run the nonlinear solve *without raising*.

        Returns ``(solution, ret)``: the disassembled converged unknowns on
        success, ``None`` otherwise. This is the probe primitive the
        substepping driver uses — it inspects ``ret`` to decide whether to
        subdivide, avoiding an exception unwind per attempt. On success the
        converged state is left in ``self.system`` (so ``_output_sensitivities``
        can run against it immediately).
        """
        givens = {name: state[name] for name in self.system.given_names}
        unknowns = self._initial_unknowns(state)
        # Bridge: caller's ``sub_batch_ndim`` dict is keyed by INPUT names
        # (e.g. ``concentration~1``); mirror onto unknowns via ``name~k`` rule.
        # The initial guess is passed in too: when a predictor produces an
        # unknown, that unknown is NOT an input of this model (it is excluded
        # from ``input_spec``), so the predictor's output is the only thing
        # that knows its sub-batch rank.
        full_sbn = dict(sub_batch_ndim) if sub_batch_ndim is not None else {}
        input_asserted = dict(full_sbn)
        declared_sub = self.system.declared_sub_batch_shapes
        for uname in self.system.unknown_names:
            unknowns[uname] = _conform_to_declared_sub_batch(
                uname, unknowns[uname], declared_sub.get(uname)
            )
            full_sbn[uname] = _resolve_unknown_sbn(
                uname,
                produced=unknowns[uname],
                input_sbn=input_asserted,
                declared=declared_sub,
            )
        # Derive the system-wide dyn shape from the caller's state values —
        # specifically the widest leading-batch shape across all inputs after
        # stripping each one's declared sub_batch axes. This is deterministic
        # (the caller's typed-wrapper inputs are the source of truth at call
        # time) and gives the equation system the target axis layout for
        # identity-seed padding, replacing earlier state-shape heuristics
        # that broke once Newton mutated unknown shapes during iteration.
        dyn_shape: tuple[int, ...] = ()
        for name, val in state.items():
            tcls = self.system.model.input_spec.get(name)
            if tcls is None:
                continue  # predictor-only inputs not in the inner model spec
            sbn = full_sbn.get(name, 0)
            dyn_n = max(val.ndim - tcls.BASE_NDIM - sbn, 0)
            if dyn_n > len(dyn_shape):
                dyn_shape = tuple(val.shape[:dyn_n])
        u_sv, g_sv = self.system.to_sparse(unknowns, givens, full_sbn)
        self.system.initialize(u=u_sv, g=g_sv, dyn_shape=dyn_shape)
        if getattr(self.system, "check_structure", False):
            self.system.verify_structure()
        # The shared C++ Newton raises the recoverable ConvergenceError on
        # divergence / max-iterations rather than returning a non-SUCCESS code;
        # translate that into a return code so this probe never unwinds.
        try:
            result = self.solver.solve(self.system)
        except ConvergenceError:
            self.last_status = RetCode.MAXITER
            return None, RetCode.MAXITER
        self.last_iterations = result.iterations
        self.last_status = result.ret
        if result.ret is not RetCode.SUCCESS:
            return None, result.ret
        return self.system.u().disassemble(), result.ret

    def _solve(
        self,
        state: dict[str, TensorWrapper],
        sub_batch_ndim: dict[str, int] | None = None,
    ) -> SparseVector:
        """Single-shot solve; raises the recoverable :class:`ConvergenceError`
        on non-convergence so an outer driver (substepping, or MOOSE's
        time-stepper) can cut the increment and retry.

        When failure capture is enabled (the ``NEML2_CAPTURE_SOLVE_FAILURE`` env
        var), the raised error additionally carries a *failure context* for
        offline debugging -- ``converged_mask`` (per-element bool) and
        ``unknowns`` (best-effort iterate per unknown variable) -- recovered by a
        masked re-solve, mirroring the compiled runtime's capture in
        ``aoti/solve.cpp``."""
        solution, ret = self._try_solve(state, sub_batch_ndim)
        if solution is None:
            err = ConvergenceError(f"Nonlinear solve failed with status {ret.name}")
            if _capture_solve_failure():
                self._attach_failure_context(err)
            raise err
        return solution

    def _attach_failure_context(self, err: ConvergenceError) -> None:
        """Best-effort: re-run the just-failed solve in masking mode (no throw)
        to recover the per-element convergence mask + best-effort iterate, and
        attach them to ``err`` as its ``converged_mask`` / ``unknowns``
        attributes. The system is still initialized from the failed
        :meth:`_try_solve`, so this reuses it. A masked solve is only available
        for direct linear solvers -- otherwise attach nothing and keep the bare
        error."""
        solve_masked = getattr(self.solver, "solve_masked", None)
        if solve_masked is None:
            return
        try:
            mask, _ = solve_masked(self.system)
        except NotImplementedError:
            return
        err.converged_mask = mask
        # Expose the best-effort iterate as the TYPED wrapper per unknown name.
        # This is a deliberate eager-mode enrichment over the compiled route
        # (aoti/solve.cpp), which has no typed wrappers and can only surface a raw
        # ``torch.Tensor``; both remain keyed by unknown name and both carry the
        # dynamic-batch leading dim, so an offline consumer indexes them the same.
        err.unknowns = dict(self.system.u().disassemble().values)

    def _output_sensitivities(self, v: ChainRuleDict) -> ChainRuleDict:
        # B only for the givens that carry a direction; the rest would be unread.
        seeded = [g for g in self.system.given_names if v.get(g)]
        if not seeded:
            return {u: {} for u in self.system.unknown_names}
        A, B = self.system.A_and_B(seeded)
        du_dg = -self.input_sensitivity_solver.solve(A, B)
        assert isinstance(du_dg, AssembledMatrix)

        out: ChainRuleDict = {}
        for unknown_name in self.system.unknown_names:
            unknown_sens: dict[str, TensorWrapper] = {}
            unknown_type = du_dg.row_layout.type_of(unknown_name)
            unknown_sub_batch_shape = du_dg.row_layout.sub_batch_shape(unknown_name)
            for given_name in seeded:
                given_sens = v.get(given_name, {})
                if not given_sens:
                    continue
                block = fold_site_rows(
                    du_dg.row_layout,
                    unknown_name,
                    _matrix_variable_block(du_dg, unknown_name, given_name),
                )
                if block.sub_batch_ndim > 0:
                    # BLOCK pairs the common sub-batch as an intermediate axis; the
                    # eager pushforward can't fold that back, so reject it (the
                    # compiled route rejects sub-batched implicit derivative pairs too).
                    raise NotImplementedError(
                        f"ImplicitUpdate: eager input sensitivity through a BLOCK-structured "
                        f"(per-site) equation system is unsupported ({unknown_name!r} w.r.t. "
                        f"{given_name!r}); use a DENSE structure or the compiled route."
                    )
                for leaf_name, V in given_sens.items():
                    contribution = _matrix_pushforward(
                        block,
                        V,
                        unknown_type,
                        unknown_sub_batch_shape,
                    )
                    if leaf_name in unknown_sens:
                        unknown_sens[leaf_name] = unknown_sens[leaf_name] + contribution
                    else:
                        unknown_sens[leaf_name] = contribution
            out[unknown_name] = unknown_sens
        return out

    def forward(  # type: ignore[override]
        self,
        *inputs,
        v: ChainRuleDict | None = None,
    ):
        # Accept either typed wrappers (the normal ComposedModel-dispatched
        # path) or raw torch.Tensor (direct-Python calls / EquationSystem).
        # Wrap raw at the entry boundary -- per rule 1 the rest of this
        # method works exclusively in typed wrappers.
        typed_inputs: tuple[TensorWrapper, ...] = tuple(
            t if isinstance(t, TensorWrapper) else self.input_spec[name](t)
            for name, t in zip(self.input_spec, inputs, strict=True)
        )
        # V2P-3: sub_batch_labels removed; only propagate sub_batch_ndim.
        input_sbn = {
            name: t.sub_batch_ndim for name, t in zip(self.input_spec, typed_inputs, strict=True)
        }

        # Substepping is an AOTI-compile-only feature: the compiled routes read
        # max_substepping_level / incremental_variables from the metadata and run a
        # per-element masked substep driver in C++. The eager runtime does NOT
        # sub-increment, so reject a model that requests it rather than silently
        # falling back to a whole-batch solve that diverges from the compiled routes.
        if self.max_substepping_level > 0 or self.incremental_variables:
            raise NotImplementedError(
                "ImplicitUpdate: adaptive substepping (max_substepping_level / "
                "incremental_variables) is only supported by the compiled AOTI routes "
                "(compile with `neml2-compile`). The eager runtime does not "
                "sub-increment; remove these options to evaluate this model eagerly."
            )

        if v is not None:
            # Chain-rule pushforward path -- used by the AOTI export wrappers
            # and the v-aware ComposedModel composition. Pure forward, no
            # autograd graph through the Newton solve. (D-039 does not apply
            # here; the IFT is expressed directly in `_output_sensitivities`.)
            state = dict(zip(self.input_spec, typed_inputs, strict=True))
            solved = self._solve(state, sub_batch_ndim=input_sbn)
            wrapped = tuple(solved[name] for name in self.output_spec)
            return (*wrapped, self._output_sensitivities(v))

        # Eager autograd path: Newton runs under no_grad inside the
        # autograd.Function's forward; the Function's backward implements IFT,
        # re-evaluating the residual at u* under autograd so torch.autograd.grad
        # recovers `dr/dinput` and `dr/dparam` in one sweep -- no per-leaf
        # parameter chain-rule actions needed.
        #
        # The autograd.Function boundary is a legitimate raw-tensor surface
        # (PyTorch contract): forward and backward signatures must use raw
        # tensors. We extract `.data` here as the framework-boundary unwrap
        # (CLAUDE.md rule 2 exception) and rewrap on exit using the typed
        # source-of-truth from `self.system.u().disassemble()`.
        raw_inputs = tuple(t.data for t in typed_inputs)  # data-ok autograd.Function boundary
        params = tuple(self.parameters())
        raw_outputs = _ImplicitUpdateFn.apply(
            self, len(raw_inputs), input_sbn, *raw_inputs, *params
        )
        if not isinstance(raw_outputs, tuple):
            raw_outputs = (raw_outputs,)
        # Rewrap using system.u() as the typed-metadata source-of-truth:
        # the system's converged state mirrors u_star with full layout
        # metadata (types, sub_batch_ndim, sub_batch_labels). We attach
        # that metadata to the autograd-graphed raw outputs from Function.apply.
        typed_template = self.system.u().disassemble()
        return tuple(
            self.output_spec[name](
                raw,
                sub_batch_ndim=typed_template[name].sub_batch_ndim,
            )
            for name, raw in zip(self.output_spec, raw_outputs, strict=True)
        )


class _ImplicitUpdateFn(torch.autograd.Function):
    """Autograd-aware Newton solve with implicit-function-theorem backward.

    forward
        Run Newton to convergence in ``no_grad`` mode (so no graph builds up
        through the iterations) and return the converged unknowns as a tuple
        in ``system.unknown_names`` order.

    backward
        At converged ``u*`` we have $r(u*, g, p) = 0$ so by the IFT
        $du*/dθ = -A^{-1} · dr/dθ$ for any parameter ``θ`` (input or model
        parameter). The adjoint vector $λ = A^{-T} · grad_u*$ is computed by
        a single linear solve, then ``torch.autograd.grad(r, [inputs, params],
        -λ)`` extracts the corresponding gradient contributions in one pass.
        No per-leaf parameter chain-rule actions are needed — autograd discovers
        ``dr/dθ`` for free.

    Notes
    -----
    * Only ``inputs`` are passed through ``ctx.save_for_backward`` — that's
      what autograd's version-tracking machinery is designed for. ``u_star``
      is stored as a plain ctx attribute (it's a Function output, not a
      tracked input). ``params`` are accessed live from
      ``owner.parameters()`` in backward — saved-tensor copies are returned
      detached, which would break the autograd path back to the live
      ``nn.Parameter`` objects that ``model.forward`` actually reads from.
    * The Function's positional signature is
      ``(owner, n_inputs, input_sbn, *inputs_and_params)``; only the
      ``*inputs_and_params`` tail participates in PyTorch's grad routing (the
      leading three are non-tensors). The returned grad tuple must therefore
      start with ``(None, None, None, ...)``.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        owner: ImplicitUpdate,
        n_inputs: int,
        input_sbn: dict[str, int],
        *inputs_and_params: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        inputs = inputs_and_params[:n_inputs]
        params = inputs_and_params[n_inputs:]

        # Newton runs detached -- backward uses IFT, not iteration backprop.
        # Wrap each raw input into the declared typed wrapper so the
        # ``_solve`` path (and the system internals it touches) operate
        # in typed-wrapper algebra. The detach happens on the raw
        # tensor first so the autograd graph stops at this boundary.
        state: dict[str, TensorWrapper] = {}
        for name, raw in zip(owner.input_spec, inputs, strict=True):
            type_cls = owner.input_spec[name]
            sbn = input_sbn.get(name, 0)
            kwargs: dict[str, Any] = {"sub_batch_ndim": sbn}
            state[name] = type_cls(raw.detach(), **kwargs)
        with torch.no_grad():
            solved = owner._solve(state, sub_batch_ndim=input_sbn)
        # Autograd boundary: forward must return raw torch.Tensor. The
        # ``.data`` extraction below is the framework-contract exception
        # (CLAUDE.md rule 2); the caller in ``ImplicitUpdate.forward``
        # rewraps using ``system.u().disassemble()`` as the typed source.
        u_star = tuple(
            solved[name].data.detach()  # data-ok autograd.Function boundary
            for name in owner.system.unknown_names
        )

        ctx.owner = owner
        ctx.n_inputs = n_inputs
        ctx.n_params = len(params)
        ctx.input_sbn = input_sbn
        ctx.u_star = u_star
        # save_for_backward gives us autograd's version-tracking for the
        # actual graph-input tensors (inputs + params). Params are saved
        # only so any in-place mutation between forward and backward raises
        # cleanly — backward uses live ``owner.parameters()`` to find the
        # autograd graph from r_flat to each leaf nn.Parameter.
        ctx.save_for_backward(*inputs_and_params)
        return u_star

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, *grad_outputs: torch.Tensor
    ) -> tuple[torch.Tensor | None, ...]:
        owner: ImplicitUpdate = ctx.owner
        system = owner.system
        n_inputs: int = ctx.n_inputs

        saved = ctx.saved_tensors
        inputs = saved[:n_inputs]
        # Live params, not saved (saved copies are detached and don't share
        # identity with the nn.Parameter objects model.forward reads).
        params = tuple(owner.parameters())
        u_star = ctx.u_star

        input_names = tuple(owner.input_spec)
        unknown_names = tuple(system.unknown_names)
        given_set = set(system.given_names)

        # Re-attach grad on the given inputs so the residual graph picks them up.
        # Predictor-only inputs (not in given_names) don't appear in the
        # residual; we propagate zero gradient for them (their entry in the
        # returned grad tuple is built below).
        inputs_g = tuple(
            t.detach().clone().requires_grad_(True) if name in given_set else t.detach()
            for t, name in zip(inputs, input_names, strict=True)
        )

        # Initialize state: u = u* (detached), g = the slice of inputs_g whose
        # names match given_names. u must be detached on read — although
        # ``ctx.u_star`` was detached when stored, ``torch.autograd.Function``
        # attaches the Function's own backward grad_fn to its returned tensors
        # in place, so ``ctx.u_star[i]`` arrives in backward with
        # ``grad_fn = _ImplicitUpdateFnBackward`` and would otherwise leak the
        # outer Function back into the residual graph, causing recursion when
        # ``torch.autograd.grad`` below traverses it.
        # Wrap raw saved tensors into typed wrappers at the autograd boundary
        # so the downstream ``to_sparse`` (Phase 3, strict-typed) sees only
        # ``TensorWrapper`` values. The forward path has the same wrap at
        # its entry; this is the symmetric one for backward.
        input_spec = system.model.input_spec
        u_dict: dict[str, TensorWrapper] = {
            name: input_spec[name](
                u_star[i].detach(),
                sub_batch_ndim=ctx.input_sbn.get(name, 0),
            )
            for i, name in enumerate(unknown_names)
        }
        g_dict: dict[str, TensorWrapper] = {
            name: input_spec[name](inp, sub_batch_ndim=ctx.input_sbn.get(name, 0))
            for inp, name in zip(inputs_g, input_names, strict=True)
            if name in given_set
        }
        u_sv, g_sv = system.to_sparse(u_dict, g_dict, ctx.input_sbn)
        system.initialize(u=u_sv, g=g_sv)

        # Build the autograd-traced residual r(u*, g, p). enable_grad is
        # required because torch.autograd.Function.backward runs in a
        # no_grad context by default.
        with torch.enable_grad():
            _, _, b = system.assemble(need_A=False, need_B=False, need_b=True)
            assert b is not None
            # b is an AssembledVector wrapping a Tensor; the autograd graph
            # is preserved on the underlying data.  We need a raw tensor
            # at the boundary because torch.autograd.grad below works on
            # raw outputs, not on our typed wrapper -- this is the IFT
            # adjoint boundary.
            r_flat = (-b.tensors[0]).data  # b = -r per Newton sign convention

        # A = dr/du computed under no_grad -- we only need its numerical
        # value, not its derivative.
        with torch.no_grad():
            A_only, _, _ = system.assemble(need_A=True, need_B=False, need_b=False)
        assert A_only is not None
        A_block = A_only.tensors[0][0]  # Tensor with base=(n, n)

        # Flatten grad_outputs in unknown_names order (= ulayout flat
        # layout). The default `residual = <unknown>_residual` naming
        # preserves the 1-to-1 row/column ordering between A and the
        # grad-output vector.
        grad_u_parts = [
            _flatten_base(g, system.model.input_spec[name])
            for g, name in zip(grad_outputs, unknown_names, strict=True)
        ]
        from neml2.types import cat as _cat  # noqa: PLC0415

        grad_u_t = _cat([p.base for p in grad_u_parts])

        # Adjoint solve: A^T @ lam = grad_u  =>  lam = A^T \ grad_u, with the
        # configured param-sensitivity solver. A direct solver keeps the exact
        # typed base solve (Tensor.solve, transpose staying in typed-tensor land);
        # an iterative solver runs the shared C++ Krylov loop over A^T (matvec =
        # A^T . v). Raw access here is the autograd.Function boundary (data-ok).
        psolver = owner.param_sensitivity_solver
        if getattr(psolver, "is_iterative", False):
            from typing import cast  # noqa: PLC0415

            from neml2.es.implicit import krylov_solve_raw  # noqa: PLC0415

            a_t_raw = A_block.data.transpose(-1, -2)  # data-ok autograd boundary
            lam = krylov_solve_raw(
                a_t_raw,
                grad_u_t.data,  # data-ok autograd boundary
                **cast("GMRES | BiCGStab", psolver).linear_solve_config(),
            )
        else:
            lam = A_block.base.transpose(-1, -2).solve(grad_u_t).data

        # IFT adjoint: grad_θ = -(dr/dθ)^T · λ for θ ∈ {given_inputs, params}.
        differentiable: list[torch.Tensor] = [
            t for t, name in zip(inputs_g, input_names, strict=True) if name in given_set
        ]
        differentiable.extend(params)
        raw_grads = torch.autograd.grad(
            outputs=r_flat,
            inputs=differentiable,
            grad_outputs=-lam,
            allow_unused=True,
            retain_graph=False,
        )

        # Re-assemble the input-grad tuple in the original input order;
        # predictor-only inputs get zero gradients.
        grad_iter = iter(raw_grads)
        grad_inputs: list[torch.Tensor] = []
        for inp, name in zip(inputs, input_names, strict=True):
            if name in given_set:
                g = next(grad_iter)
                grad_inputs.append(g if g is not None else torch.zeros_like(inp))
            else:
                grad_inputs.append(torch.zeros_like(inp))
        grad_params = [
            (g if g is not None else torch.zeros_like(p))
            for g, p in zip(grad_iter, params, strict=True)
        ]

        # Order matches forward: ``(owner, n_inputs, input_sbn, *inputs,
        # *params)``. The three leading positional args are non-tensor
        # passthroughs; their grad entries are None.
        #
        # Historical note: there used to be a fourth leading arg
        # ``input_labels`` (removed in the V2P-7 label-machinery
        # cleanup). The matching ``None`` in this tuple lingered after
        # the arg was dropped, which made backward return one too many
        # gradients (``returned an incorrect number of gradients
        # (expected N, got N+1)``).
        return (None, None, None, *grad_inputs, *grad_params)


__all__ = ["ImplicitUpdate"]
