// Copyright 2024, UChicago Argonne, LLC
// All Rights Reserved
// Software Name: NEML2 -- the New Engineering material Model Library, version 2
// By: Argonne National Laboratory
// OPEN SOURCE LICENSE (MIT)
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

#include "neml2/csrc/aoti/newton.h"
#include "neml2/csrc/aoti/nonlinear_system.h"
#include "neml2/csrc/aoti/Exception.h"
#include "neml2/csrc/aoti/assertions.h"
#include "neml2/csrc/aoti/log.h"

#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <utility>

#include <ATen/ATen.h>

// Alias so the logging namespace does not collide with the local ``log`` vectors
// (the collect_log buffers) used throughout this file.
namespace nlog = neml2::aoti::log;

namespace neml2::aoti
{
namespace
{
// Bool convergence check: max-norm over the batch must clear (||b|| < atol)
// or (||b||/||b0|| < rtol). Single GPU->CPU sync via .item<bool>().
bool
check_converged(const at::Tensor & b_norm, const at::Tensor & b0_norm, double atol, double rtol)
{
  return at::all(at::logical_or(b_norm < atol, b_norm < rtol * b0_norm)).item<bool>();
}

// Tri-state stop check for the Newton loop. Folds the divergence detection
// (any NaN / Inf in the residual norm) into the same device → host sync as
// the existing convergence check, so on CUDA we still pay only one d2h per
// iteration. The extra cost is a single `isfinite` reduction kernel, which
// is negligible next to the step graph it runs alongside.
enum class StopStatus
{
  Continue = 0,
  Converged = 1,
  Diverged = 2,
};

inline StopStatus
check_stop(const at::Tensor & b_norm,
           const at::Tensor & b0_norm,
           double atol,
           double rtol,
           const at::Tensor & step_converged_mask)
{
  auto diverged = at::any(at::logical_not(at::isfinite(b_norm)));
  auto elem_converged = at::logical_or(b_norm < atol, b_norm < rtol * b0_norm);
  if (step_converged_mask.defined())
    elem_converged = at::logical_or(elem_converged, step_converged_mask);
  auto converged = at::all(elem_converged);
  // Stack on-device into a (2,) bool tensor and pull both bits over in one
  // d2h memcpy. The two reductions feed the same downstream sync, so this is
  // not strictly more sync than the original single-condition check.
  auto packed = at::stack({diverged, converged}).cpu();
  if (packed[0].item<bool>())
    return StopStatus::Diverged;
  if (packed[1].item<bool>())
    return StopStatus::Converged;
  return StopStatus::Continue;
}

// Initial norm as the reference of the relative test. A non-finite one (overflow of the
// squares) becomes 0, which the strict test never passes; otherwise any finite residual
// would pass against `rtol * inf`.
at::Tensor
relative_reference(const at::Tensor & b0_norm)
{
  return at::where(at::isfinite(b0_norm), b0_norm, at::zeros_like(b0_norm));
}

// Number of trailing axes a per-group tensor carries beyond the dynamic-batch
// leading axes. BLOCK / BLOCK_TRIDIAGONAL: sub_batch axes + 1 folded base axis.
// DENSE: 1.
int64_t
group_trail(const GroupLayout & g)
{
  return is_site_structure(g.structure) ? static_cast<int64_t>(g.sub_batch_shape.size()) + 1 : 1;
}

// Per-group sum-of-squares reduction across all groups, summing each group's
// trailing (sub_batch + base) axes, leaving only the dynamic-batch leading
// axes. Used for the convergence norm and the Strong-Wolfe `b · du` scalar.
at::Tensor
pergroup_norm_sq(const std::vector<at::Tensor> & group_tensors,
                 const std::vector<GroupLayout> & groups)
{
  _assert(group_tensors.size() == groups.size(),
          "pergroup_norm_sq: tensor count ",
          group_tensors.size(),
          " != group count ",
          groups.size());
  at::Tensor acc;
  for (std::size_t k = 0; k < group_tensors.size(); ++k)
  {
    const auto & t = group_tensors[k];
    const int64_t trail = group_trail(groups[k]);
    _assert(
        t.dim() >= trail, "pergroup_norm_sq: group tensor ndim=", t.dim(), " < trail ndim=", trail);
    auto sq = t * t;
    std::vector<int64_t> dims;
    dims.reserve(static_cast<std::size_t>(trail));
    for (int64_t d = t.dim() - trail; d < t.dim(); ++d)
      dims.push_back(d);
    sq = sq.sum(dims);
    acc = acc.defined() ? (acc + sq) : sq;
  }
  return acc;
}

// Pairwise sum: sum_k sum_{non-batch}(a_groups[k] * b_groups[k]). Both vectors
// must be the same length with shape-matching entries. Used for the Armijo
// line-search `b · du` criterion.
at::Tensor
pergroup_dot(const std::vector<at::Tensor> & a_groups,
             const std::vector<at::Tensor> & b_groups,
             const std::vector<GroupLayout> & groups)
{
  _assert(a_groups.size() == b_groups.size() && a_groups.size() == groups.size(),
          "pergroup_dot: vector size mismatch (",
          a_groups.size(),
          "/",
          b_groups.size(),
          " vs ",
          groups.size(),
          ")");
  at::Tensor acc;
  for (std::size_t k = 0; k < a_groups.size(); ++k)
  {
    const int64_t trail = group_trail(groups[k]);
    auto prod = a_groups[k] * b_groups[k];
    std::vector<int64_t> dims;
    dims.reserve(static_cast<std::size_t>(trail));
    for (int64_t d = a_groups[k].dim() - trail; d < a_groups[k].dim(); ++d)
      dims.push_back(d);
    prod = prod.sum(dims);
    acc = acc.defined() ? (acc + prod) : prod;
  }
  return acc;
}

// Optional step test: max|du_k| <= step_tol * max|u_k| for every unknown group k, so
// a large group cannot hide a still-moving small one. The max-norm cannot overflow or
// underflow, either of which would pass a moving step as converged in a sum of
// squares. `<=` lets an identically zero group pass. Returns the per-element mask
// (dynamic-batch shape).
at::Tensor
step_converged(const std::vector<at::Tensor> & du,
               const std::vector<at::Tensor> & u,
               const std::vector<GroupLayout> & layout,
               double step_tol)
{
  const auto max_norm = [](const at::Tensor & t, const GroupLayout & g)
  {
    std::vector<int64_t> dims;
    for (int64_t d = t.dim() - group_trail(g); d < t.dim(); ++d)
      dims.push_back(d);
    return at::linalg_vector_norm(t, std::numeric_limits<double>::infinity(), dims);
  };

  // Far from the root no element passes the first group, so one host sync there saves
  // the norms of all the others in most iterations.
  const auto first = max_norm(du[0], layout[0]) <= step_tol * max_norm(u[0], layout[0]);
  if (layout.size() == 1 || !at::any(first).item<bool>())
    return first;

  // Compare the remaining groups together, without further syncs.
  std::vector<at::Tensor> norms;
  norms.reserve(2 * (layout.size() - 1));
  for (const auto * x : {&du, &u})
    for (std::size_t k = 1; k < layout.size(); ++k)
      norms.push_back(max_norm((*x)[k], layout[k]));
  // An initial guess may lack the dynamic batch that du carries.
  const auto halves = at::stack(at::broadcast_tensors(norms)).chunk(2);
  return at::logical_and(first, at::all(halves[0] <= step_tol * halves[1], 0));
}

// Reshape `(*B,)` alpha-per-batch to broadcast against a per-group tensor by
// appending `group_trail` trailing size-1 axes.
at::Tensor
alpha_for_group(const at::Tensor & alpha, const GroupLayout & g)
{
  auto out = alpha;
  const int64_t trail = group_trail(g);
  for (int64_t k = 0; k < trail; ++k)
    out = out.unsqueeze(-1);
  return out;
}

// One Newton iteration: from the current iterate `u` and its residual `b_outs`,
// compute the step, run the optional line search, commit `u` / `b_outs`, and
// return the new per-element residual norm (dynamic-batch shape). Shared by
// solve() and solve_masked() so the two differ only in stop/return handling.
// `log` non-null collects the convergence lines (the collect_log data path);
// `console_debug` also emits them on the `newton` channel at debug. When
// cfg.step_tol > 0, `step_converged_mask` receives the per-element step test, evaluated on the
// full step so that a line-search cutback cannot satisfy it.
at::Tensor
newton_iterate(const SolverConfig & cfg,
               const NonlinearSystem & sys,
               const std::vector<GroupLayout> & unknown_layout,
               const std::vector<GroupLayout> & residual_layout,
               std::vector<at::Tensor> & u,
               std::vector<at::Tensor> & b_outs,
               const at::Tensor & b0_norm,
               std::size_t i,
               bool console_debug,
               std::vector<std::string> * log,
               at::Tensor & step_converged_mask,
               const at::Tensor & frozen = {})
{
  auto step_result = sys.step(u);
  std::vector<at::Tensor> & du = step_result.first;
  _assert(du.size() == unknown_layout.size(),
          "Newton: step() returned ",
          du.size(),
          " du tensors, expected one per unknown group (",
          unknown_layout.size(),
          ")");

  // Masking freeze: zero the step for rows already converged in a prior
  // iteration so an unrelated still-iterating row cannot perturb them. This
  // keeps a converged element bit-identical to solving it alone (elements are
  // decoupled along the dynamic batch). `frozen` is (*B,) bool; undefined = none.
  if (frozen.defined())
    for (std::size_t k = 0; k < du.size(); ++k)
      du[k] = at::where(alpha_for_group(frozen, unknown_layout[k]), at::zeros_like(du[k]), du[k]);

  if (cfg.step_tol > 0.0)
    step_converged_mask = step_converged(du, u, unknown_layout, cfg.step_tol);

  auto alpha = at::ones_like(b0_norm);
  const auto b_dot_du = pergroup_dot(b_outs, du, unknown_layout);
  const auto nb_curr_sq = pergroup_norm_sq(b_outs, residual_layout);

  std::vector<at::Tensor> u_trial(unknown_layout.size());
  std::vector<at::Tensor> b_trial;
  if (cfg.ls_max_iters <= 1)
  {
    for (std::size_t k = 0; k < unknown_layout.size(); ++k)
      u_trial[k] = (u[k] + du[k]).contiguous();
    b_trial = sys.residual(u_trial);
    _assert(b_trial.size() == residual_layout.size(),
            "Newton: residual() returned the wrong number of groups");
  }
  else
  {
    for (std::size_t k_ls = 1; k_ls < cfg.ls_max_iters; ++k_ls)
    {
      for (std::size_t k = 0; k < unknown_layout.size(); ++k)
      {
        const auto alpha_b = alpha_for_group(alpha, unknown_layout[k]);
        u_trial[k] = (u[k] + alpha_b * du[k]).contiguous();
      }
      b_trial = sys.residual(u_trial);
      _assert(b_trial.size() == residual_layout.size(),
              "Newton: residual() returned the wrong number of groups");

      const auto nb_trial_sq = pergroup_norm_sq(b_trial, residual_layout);
      at::Tensor crit;
      if (cfg.ls_type == "STRONG_WOLFE")
        crit = (1.0 - cfg.ls_c * alpha) * nb_curr_sq;
      else // BACKTRACKING
        crit = nb_curr_sq - 2.0 * cfg.ls_c * alpha * b_dot_du;

      // LCOV_EXCL_START -- diagnostic line-search trace (verbosity-gated; see neml2.log)
      if (console_debug || log)
      {
        std::ostringstream oss;
        // Indented one level: a line-search sub-iteration nested under its Newton step.
        oss << "  LS ITERATION " << std::setw(3) << k_ls << ", min(alpha) = " << std::scientific
            << alpha.min().item<double>() << ", max(||R||) = " << std::scientific
            << nb_trial_sq.sqrt().max().item<double>() << ", min(||Rc||) = " << std::scientific
            << crit.sqrt().min().item<double>();
        if (console_debug)
          nlog::emit(nlog::Channel::Newton, nlog::Level::Debug, oss.str());
        if (log)
          log->push_back(oss.str());
      }
      // LCOV_EXCL_STOP

      const auto stop = at::logical_or(nb_trial_sq <= crit, nb_trial_sq <= cfg.atol * cfg.atol);
      if (stop.all().item<bool>())
        break;
      alpha = at::where(stop, alpha, alpha / cfg.ls_cutback);
    }
  }

  u = std::move(u_trial);
  b_outs = std::move(b_trial);

  const auto b_norm = pergroup_norm_sq(b_outs, residual_layout).sqrt();
  // LCOV_EXCL_START -- diagnostic per-iteration trace (verbosity-gated; see neml2.log)
  if (console_debug || log)
  {
    std::ostringstream oss;
    oss << "ITERATION " << std::setw(3) << i << ", |R| = " << std::scientific
        << b_norm.max().item<double>() << ", |R0| = " << std::scientific
        << b0_norm.max().item<double>();
    if (console_debug)
      nlog::emit(nlog::Channel::Newton, nlog::Level::Debug, oss.str());
    if (log)
      log->push_back(oss.str());
  }
  // LCOV_EXCL_STOP
  return b_norm;
}

// Which convergence criterion the batch met (all-reduced): abs_tol, rel_tol,
// both, step_tol, or a mix (different elements by different criteria). One extra pair of
// d2h reductions, paid once at the converged point. Diagnostic-only (feeds the
// end-of-solve summary line), so excluded from coverage.
// LCOV_EXCL_START
std::string
convergence_reason(const at::Tensor & b_norm,
                   const at::Tensor & b0_norm,
                   double atol,
                   double rtol,
                   const at::Tensor & step_converged_mask = {})
{
  const bool abs_all = at::all(b_norm < atol).item<bool>();
  const bool rel_all = at::all(b_norm < rtol * b0_norm).item<bool>();
  if (abs_all && rel_all)
    return "both";
  if (abs_all)
    return "abs_tol";
  if (rel_all)
    return "rel_tol";
  if (step_converged_mask.defined() && at::all(step_converged_mask).item<bool>())
    return "step_tol";
  return "mixed";
}
// LCOV_EXCL_STOP
} // namespace

Newton::Newton(SolverConfig cfg)
  : _cfg(std::move(cfg))
{
}

NewtonResult
Newton::solve(const NonlinearSystem & sys, const std::vector<at::Tensor> & u0) const
{
  const auto & unknown_layout = sys.unknown_layout();
  const auto & residual_layout = sys.residual_layout();

  _assert(u0.size() == unknown_layout.size(),
          "Newton::solve: u0 group count ",
          u0.size(),
          " != unknown group count ",
          unknown_layout.size());

  // Per-group u, kept at natural per-group shape (BLOCK: (*B, *group_sub,
  // group_base_total); DENSE: (*B, group_total)). The iteration body
  // (`newton_iterate`) updates each group via `u[i] = u[i] + alpha * du[i]`.
  std::vector<at::Tensor> u;
  u.reserve(u0.size());
  for (const auto & t : u0)
    u.push_back(t.contiguous());

  auto b_outs = sys.residual(u);
  _assert(b_outs.size() == residual_layout.size(),
          "Newton::solve: residual() returned ",
          b_outs.size(),
          " tensors, expected one per residual group (",
          residual_layout.size(),
          ")");
  auto b0_norm = pergroup_norm_sq(b_outs, residual_layout).sqrt();
  const auto b0_ref = relative_reference(b0_norm);

  const bool console_debug = nlog::enabled(nlog::Channel::Newton, nlog::Level::Debug);
  const bool console_info = nlog::enabled(nlog::Channel::Newton, nlog::Level::Info);
  const bool collect = _cfg.collect_log;
  std::vector<std::string> log;
  std::vector<std::string> * logp = collect ? &log : nullptr;

  // LCOV_EXCL_START -- diagnostic solve banner + initial-residual trace
  if (console_info)
    nlog::begin_solve(nlog::Channel::Newton, "newton solve");

  if (console_debug || collect)
  {
    std::ostringstream oss;
    oss << "ITERATION " << std::setw(3) << 0 << ", |R| = " << std::scientific
        << b0_norm.max().item<double>() << ", |R0| = " << std::scientific
        << b0_norm.max().item<double>();
    if (console_debug)
      nlog::emit(nlog::Channel::Newton, nlog::Level::Debug, oss.str());
    if (collect)
      log.push_back(oss.str());
  }
  // LCOV_EXCL_STOP

  if (check_converged(b0_norm, b0_norm, _cfg.atol, _cfg.rtol))
  {
    // LCOV_EXCL_START -- diagnostic convergence summary
    if (console_info)
    {
      nlog::emit(nlog::Channel::Newton,
                 nlog::Level::Info,
                 "converged at predictor (iters=0, reason=" +
                     convergence_reason(b0_norm, b0_norm, _cfg.atol, _cfg.rtol) + ")");
      nlog::end_solve(nlog::Channel::Newton, "newton solve");
    }
    // LCOV_EXCL_STOP
    return {
        std::move(u), /*converged=*/true, /*converged_mask=*/{}, /*iterations=*/0, std::move(log)};
  }

  for (std::size_t i = 1; i < _cfg.miters; ++i)
  {
    at::Tensor step_converged_mask;
    const auto b_norm = newton_iterate(_cfg,
                                       sys,
                                       unknown_layout,
                                       residual_layout,
                                       u,
                                       b_outs,
                                       b0_norm,
                                       i,
                                       console_debug,
                                       logp,
                                       step_converged_mask);
    const auto status = check_stop(b_norm, b0_ref, _cfg.atol, _cfg.rtol, step_converged_mask);
    if (status == StopStatus::Diverged)
    {
      // LCOV_EXCL_START -- diagnostic divergence summary
      if (console_info)
      {
        nlog::emit(nlog::Channel::Newton,
                   nlog::Level::Info,
                   "diverged at iter " + std::to_string(i) + " (non-finite residual)");
        nlog::end_solve(nlog::Channel::Newton, "newton solve");
      }
      // LCOV_EXCL_STOP
      throw ConvergenceError("AOTI Newton diverged at iter " + std::to_string(i) +
                             " (non-finite residual). Consider tightening the predictor, "
                             "increasing max_linesearch_iterations, or reducing the time step.");
    }
    if (status == StopStatus::Converged)
    {
      // LCOV_EXCL_START -- diagnostic convergence summary
      if (console_info)
      {
        nlog::emit(
            nlog::Channel::Newton,
            nlog::Level::Info,
            "converged (iters=" + std::to_string(i) + ", reason=" +
                convergence_reason(b_norm, b0_ref, _cfg.atol, _cfg.rtol, step_converged_mask) +
                ")");
        nlog::end_solve(nlog::Channel::Newton, "newton solve");
      }
      // LCOV_EXCL_STOP
      return {std::move(u),
              /*converged=*/true,
              /*converged_mask=*/{},
              /*iterations=*/i,
              std::move(log)};
    }
  }

  const auto final_norm = pergroup_norm_sq(b_outs, residual_layout).sqrt();
  // LCOV_EXCL_START -- diagnostic max-iters summary
  if (console_info)
  {
    std::ostringstream oss;
    oss << "NOT converged (max_iters=" << _cfg.miters << ", |R|=" << std::scientific
        << final_norm.max().item<double>() << ", |R0|=" << std::scientific
        << b0_norm.max().item<double>() << ")";
    nlog::emit(nlog::Channel::Newton, nlog::Level::Info, oss.str());
    nlog::end_solve(nlog::Channel::Newton, "newton solve");
  }
  // LCOV_EXCL_STOP

  // Maxed out without converging. A non-converged iterate is not a usable
  // solution, so this is a *recoverable* failure (ConvergenceError): a
  // time-stepping consumer can cut the step and retry. Convergence is an
  // all-reduce over the batch, so this fires if *any* batch member is still
  // unconverged. (Divergence above throws the same type for the same reason.)
  throw ConvergenceError(
      "AOTI Newton failed to converge in " + std::to_string(_cfg.miters) +
      " iterations (max |R| = " + std::to_string(final_norm.max().item<double>()) +
      ", |R0| = " + std::to_string(b0_norm.max().item<double>()) +
      ", atol = " + std::to_string(_cfg.atol) + ", rtol = " + std::to_string(_cfg.rtol) +
      "). Consider reducing the time step or raising max_iterations.");
}

NewtonResult
Newton::solve_masked(const NonlinearSystem & sys, const std::vector<at::Tensor> & u0) const
{
  const auto & unknown_layout = sys.unknown_layout();
  const auto & residual_layout = sys.residual_layout();

  _assert(u0.size() == unknown_layout.size(),
          "Newton::solve_masked: u0 group count ",
          u0.size(),
          " != unknown group count ",
          unknown_layout.size());

  std::vector<at::Tensor> u;
  u.reserve(u0.size());
  for (const auto & t : u0)
    u.push_back(t.contiguous());

  auto b_outs = sys.residual(u);
  _assert(b_outs.size() == residual_layout.size(),
          "Newton::solve_masked: residual() returned ",
          b_outs.size(),
          " tensors, expected one per residual group (",
          residual_layout.size(),
          ")");
  auto b0_norm = pergroup_norm_sq(b_outs, residual_layout).sqrt();
  const auto b0_ref = relative_reference(b0_norm);

  // Materialize broadcast initial guesses to the residual's dynamic batch.
  // Without an iteration to broadcast u through a Newton update, solve_masked
  // would otherwise return unbatched best-effort iterates beside a batched mask.
  for (std::size_t k = 0; k < u.size(); ++k)
  {
    const int64_t trail = group_trail(unknown_layout[k]);
    _assert(u[k].dim() >= trail,
            "Newton::solve_masked: unknown group ndim=",
            u[k].dim(),
            " < trail ndim=",
            trail);
    std::vector<int64_t> target(b0_norm.sizes().begin(), b0_norm.sizes().end());
    target.insert(target.end(), u[k].sizes().end() - trail, u[k].sizes().end());
    u[k] = u[k].expand(target).contiguous();
  }

  const bool console_debug = nlog::enabled(nlog::Channel::Newton, nlog::Level::Debug);
  const bool collect = _cfg.collect_log;
  std::vector<std::string> log;
  std::vector<std::string> * logp = collect ? &log : nullptr;

  // Per-element convergence with a STEP-NORM gate on the relative branch:
  //
  //   converged := ||b|| < atol
  //             OR ( ||b||/||b0|| < rtol  AND  ||du|| < substep_del_tol*(||u||+atol) )
  //
  // The pure relative test ``||b||/||b0|| < rtol`` is unsafe when ``||b0||`` is
  // pathologically large -- e.g. an exponential-map integrator whose predictor
  // (cold Fp = I under a full deformation-gradient jump) inflates the initial
  // residual by many orders of magnitude. Then ``rtol*||b0||`` is a loose
  // *absolute* threshold, and the (line-searched) Newton trajectory dips under it
  // at a still-moving, non-physical WAYPOINT on its way to the true root -- which
  // the pure relative test would certify as "converged", freezing that garbage
  // (the masking driver then never bisects it). Requiring the Newton step to also
  // be small distinguishes a settled root (vanishing step -- passes) from that
  // mid-trajectory waypoint (large step -- rejected, so the sub-step bisects and
  // the iteration continues to the physical root). The absolute branch
  // (``||b|| < atol``) is unconditional. A non-finite norm makes every branch
  // false, so a diverged row is never "converged". The optional step test (step_tol)
  // is an additional, independent branch.
  const auto per_elem_converged =
      [&](const at::Tensor & bn, const at::Tensor & du_norm, const at::Tensor & u_norm)
  {
    auto rel = at::logical_and(bn < _cfg.rtol * b0_ref,
                               du_norm < _cfg.substep_del_tol * (u_norm + _cfg.atol));
    return at::logical_or(bn < _cfg.atol, rel);
  };

  // At the predictor there is no step yet; ||b0||/||b0|| == 1 never clears rtol,
  // so predictor-convergence reduces to the absolute test.
  auto converged = b0_norm < _cfg.atol;
  if (at::all(converged).item<bool>())
    return {std::move(u), /*converged=*/true, converged, /*iterations=*/0, std::move(log)};

  std::size_t reached = 0;
  // Rows converged in a prior iteration are frozen (their Newton step is zeroed)
  // so they stay bit-identical to a solo solve while the rest keep iterating.
  at::Tensor frozen;
  for (std::size_t i = 1; i < _cfg.miters; ++i)
  {
    // Snapshot the iterate so the committed step ||du|| = ||u_new - u_prev|| can
    // gate the relative-convergence branch. `newton_iterate` rebuilds `u` from
    // fresh tensors (u = move(u_trial)), so `u_prev` keeps the old values.
    std::vector<at::Tensor> u_prev = u;
    at::Tensor step_converged_mask;
    const auto b_norm = newton_iterate(_cfg,
                                       sys,
                                       unknown_layout,
                                       residual_layout,
                                       u,
                                       b_outs,
                                       b0_norm,
                                       i,
                                       console_debug,
                                       logp,
                                       step_converged_mask,
                                       frozen);
    reached = i;
    std::vector<at::Tensor> du(u.size());
    for (std::size_t k = 0; k < u.size(); ++k)
      du[k] = u[k] - u_prev[k];
    const auto du_norm = pergroup_norm_sq(du, unknown_layout).sqrt();
    const auto u_norm = pergroup_norm_sq(u, unknown_layout).sqrt();
    converged = per_elem_converged(b_norm, du_norm, u_norm);
    if (step_converged_mask.defined())
      converged =
          at::logical_or(converged, at::logical_and(step_converged_mask, at::isfinite(b_norm)));
    frozen = frozen.defined() ? at::logical_or(frozen, converged) : converged;
    // Stop once every row is converged or non-finite: a non-finite row cannot
    // recover, so iterating further only wastes work on the (sliced) batch.
    const auto done = at::logical_or(converged, at::logical_not(at::isfinite(b_norm)));
    if (at::all(done).item<bool>())
      break;
  }

  const bool all = at::all(converged).item<bool>();
  return {std::move(u), all, converged, reached, std::move(log)};
}
bool
is_site_structure(const std::string & structure)
{
  return structure == "block" || structure == "block_tridiagonal";
}

void
check_structure(const std::string & structure, const char * where)
{
  _assert(structure == "block" || structure == "block_tridiagonal" || structure == "dense",
          where,
          ": unknown group structure '",
          structure,
          "' (expected 'block', 'block_tridiagonal' or 'dense')");
}

} // namespace neml2::aoti
