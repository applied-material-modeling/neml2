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

#pragma once

#include <cstddef>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <ATen/Tensor.h>
#include <c10/core/Device.h>
#include <c10/core/ScalarType.h>

#include "neml2/csrc/aoti/Exception.h"
#include "neml2/csrc/aoti/aoti_export.h"

namespace neml2::aoti
{
/// Tunables for the implicit-segment Newton solve. Supplied at load time
/// via the artifact's `metadata.json` (`solver_config` key); the loader reads
/// and applies them in the constructor. `set_solver_config` is available to
/// override at runtime. Line search is enabled iff `ls_max_iters > 1`;
/// `ls_type` is "BACKTRACKING" or "STRONG_WOLFE".
struct SolverConfig
{
  double atol = 1.0e-10;
  double rtol = 1.0e-8;
  std::size_t miters = 25;
  std::string ls_type = "BACKTRACKING";
  std::size_t ls_max_iters = 1;
  double ls_cutback = 2.0;
  double ls_c = 1.0e-3;
  /// Relative Newton-step tolerance gating the RELATIVE convergence branch of
  /// the masked (substepping) solve: a row is accepted via ||b||/||b0|| < rtol
  /// only if its step also satisfies ||du|| < substep_del_tol*(||u|| + atol).
  /// This rejects a still-moving, non-physical waypoint that merely dips under a
  /// loose rtol*||b0|| threshold when the predictor residual ||b0|| is inflated
  /// (e.g. an exponential-map integrator under a cold, large-jump predictor), so
  /// the substep driver bisects instead of freezing a non-converged iterate. A
  /// genuinely converged root has a vanishing step and still passes; set this
  /// large to recover the pure relative test. Only the masking/substepping path
  /// (`solve_masked`) consults it; the single-shot `solve` is unaffected.
  double substep_del_tol = 1.0e-6;
  /// Relative step tolerance: a batch element also converges once the full
  /// Newton step (before any line-search cutback) satisfies
  /// max|du| <= step_tol * max|u| in every unknown group. Near a root the step
  /// estimates the error in u, so this test is independent of the units of u and
  /// stays reachable when atol is below the round-off level of the residual.
  /// 0 disables it. Unlike substep_del_tol, which restricts the relative branch of
  /// the masked solve, this is an additional way to converge, in both solves.
  double step_tol = 0.0;
  /// When true, the Newton solve records its per-iteration convergence log
  /// (the same `ITERATION ...` / `LS ITERATION ...` lines the `newton` log
  /// channel emits at debug; see log.h) into `NewtonResult::log` so a caller can
  /// surface it as data. Off by default -- it forces a scalar device->host sync
  /// per iteration, so it is opt-in. Console verbosity is a separate concern.
  bool collect_log = false;
};

/// A variable-pair Jacobian: `J[out_name][in_name]` is the unflattened block
/// `(*B, *out_base_shape, *in_base_shape)` for plain-batch variables (e.g.
/// SR2->SR2 -> `(*B,6,6)`; Scalar->SR2 -> `(*B,6)`; R2->R2 -> `(*B,3,3,3,3)`);
/// with sub-batched variables, the layout of its `Model::derivative_forms`
/// entry. Outer keys are the
/// `output_names()`, inner keys the `input_names()`. A constant (out, in) pair
/// is present with an all-zero block.
using VariablePairJacobian = std::map<std::string, std::map<std::string, at::Tensor>>;

/**
 * @brief Thin, self-contained runtime for AOTI-exported NEML2 models.
 *
 * Loads the shared `metadata.json` + per-`<device>/<dtype>/` `.pt2` artifacts
 * produced by `neml2-compile` and exposes them as a plain C++ object: three public
 * operations (`forward` / `jvp` / `jacobian`) keyed by string names, and an
 * owned, mutable parameter surface (`named_parameters()`) for the entries the
 * user explicitly promoted at compile time via `neml2-compile --parameter`.
 *
 * **No NEML2Object inheritance.** This class does not participate in the
 * Registry / Factory / OptionSet machinery. It is constructed directly from
 * a filesystem path -- the loader (Python pybind binding, future driver
 * code) is responsible for parsing any HIT input via `nmhit` and extracting
 * the `meta` field to pass here. This decoupling is deliberate: the C++→
 * will eventually retire the C++ Factory/Registry surface
 * entirely, and this class is shaped to outlive it.
 *
 * **PImpl + visibility.** Every implementation detail -- the per-segment
 * graph state, the Newton/IFT machinery, the metadata layout -- lives behind
 * an opaque `Impl` (see the internal `internal.h`, which is not shipped). The
 * installed header carries only the public surface, and the shared library
 * (`-fvisibility=hidden` + the generated `AOTI_EXPORT` macro) exports only the
 * symbols below. Downstream consumers compile against a stable ABI that does
 * not change when the internals are reorganised.
 *
 * Bake-by-default contract
 * ------------------------
 * Every parameter and buffer in the source model is folded into the AOTI
 * graph as a constant unless the user promoted it via `--parameter NAME`.
 * Baked entries are immutable post-compile; promoted entries are graph inputs
 * and live as live C++ state, mutable through `named_parameters()`. A model
 * compiled with no `--parameter` flags has an empty `named_parameters()` and
 * is effectively a frozen inference artifact.
 *
 * Device pinning
 * --------------
 * The AOTI graphs are pinned to a specific device + dtype at export time and
 * cannot be migrated after load. Promoted-parameter tensors are placed on the
 * same device. There is intentionally no `to()` -- offering one would either
 * be a misleading no-op (graph stays put) or a contract-breaking half-move
 * (params shift, graph doesn't). To retarget, re-run `neml2-compile`.
 *
 * See `doc/content/model_compilation/aoti_packages.md` for the current
 * schema metadata spec (kept in sync with the loader via
 * `kSupportedSchemaVersion`).
 */
class AOTI_EXPORT Model
{
public:
  /// Load a compiled artifact from `artifact_root` -- the folder `neml2-compile`
  /// writes: one shared, device/dtype-independent `metadata.json` at the root
  /// plus per-`<device>/<dtype>/` `.pt2` binaries. The structural metadata backs
  /// every compiled (device, dtype) leaf; the `.pt2` graphs and
  /// promoted parameters for THIS run are taken from
  /// `<artifact_root>/<device-type>/<dtype>/`. Throws if that leaf is absent
  /// (listing the available leaves), on any missing file, or on schema mismatch.
  ///
  /// `device` carries the concrete index (e.g. `cuda:1`), so a multi-device
  /// dispatcher instantiates one Model per GPU from the same `artifact_root`.
  /// The promoted-parameter `values` in the metadata are stored dtype-neutral
  /// (float64) and materialized here on `device`: floating parameters at `dtype`,
  /// an integer/bool parameter at its recorded dtype.
  explicit Model(const std::filesystem::path & artifact_root,
                 at::Device device = at::kCPU,
                 at::ScalarType dtype = at::kDouble);

  /// Declared (not defaulted) here and defined out-of-line where `Impl` is a
  /// complete type, as the PImpl idiom requires.
  ~Model();

  // Non-copyable, non-movable. Held by callers as a unique_ptr / shared_ptr
  // (see pybind binding or test fixtures) or as an automatic on the stack.
  Model(const Model &) = delete;
  Model(Model &&) = delete;
  Model & operator=(const Model &) = delete;
  Model & operator=(Model &&) = delete;

  /// Master inputs / outputs in graph-call order, as recorded in the metadata.
  const std::vector<std::string> & input_names() const noexcept;
  const std::vector<std::string> & output_names() const noexcept;

  /// Per-name base shape (e.g. Scalar -> `{}`, SR2 -> `{6}`, R2 -> `{3,3}`).
  /// Inputs must be passed at their canonical
  /// `(*B, *sub_batch_shape, *base_shape)` shape; the flat per-variable size is
  /// `prod(sub_batch_shape) * prod(base_shape)`.
  const std::vector<std::vector<int64_t>> & input_base_shapes() const noexcept;
  const std::vector<std::vector<int64_t>> & output_base_shapes() const noexcept;

  /// Per-input sub-batch shape -- the structural per-site axes (per-grain,
  /// per-slip-system, per-bin) sitting between the leading dynamic batch `*B`
  /// and the trailing `base_shape`. Empty for a plain-batch input, which is the
  /// common case. Read from the artifact's `metadata.json` at load, so a host
  /// can size an input before it has a tensor for it: input `i` is laid out as
  /// `(*B, *input_sub_batch_shapes()[i], *input_base_shapes()[i])` and each
  /// batch entry is a contiguous block of `prod(sub) * prod(base)` values.
  ///
  /// Sub-batch axes are always materialized at this boundary -- never lazily
  /// broadcast -- which is what makes the contiguous-block statement safe.
  /// Parallel to `input_names()`, same indices.
  const std::vector<std::vector<int64_t>> & input_sub_batch_shapes() const noexcept;

  /// Block layout of each compiled derivative pair, keyed `[output][input]`:
  /// `"plain"` (plain-batch input) `(*B, *out_sub, *out_base, *in_base)`; for a
  /// sub-batched input, `"paired"` (site-local) `(*B, *sub, *out_base, *in_base)`
  /// or `"full"` (sites coupled) `(*B, *out_sub, *out_base, *in_sub, *in_base)`.
  const std::map<std::string, std::map<std::string, std::string>> &
  derivative_forms() const noexcept;

  /// Per-output sub-batch shape, the output-side counterpart of
  /// `input_sub_batch_shapes()`. Parallel to `output_names()`, same indices;
  /// output `i` is returned at
  /// `(*B, *output_sub_batch_shapes()[i], *output_base_shapes()[i])`.
  ///
  /// On this runtime the answer is definite and an empty entry means
  /// plain-batch: the exporter recorded what the producing segment actually
  /// returns -- a forward segment's eager probe, or an implicit segment's
  /// solved-unknown layout -- rather than reading the optional
  /// `[Settings]/example_batch_shape`, which would report an undeclared
  /// sub-batched output as plain. `neml2::eager::Model` exposes the same
  /// signature but reports the *declared* extent; see its own doc.
  ///
  /// Read from `metadata.json` at load, so a host can size an output before
  /// its first call. `forward` materializes each output to the full shape
  /// above, so the contiguous-block guarantee stated for inputs holds for
  /// outputs too.
  const std::vector<std::vector<int64_t>> & output_sub_batch_shapes() const noexcept;

  /// Largest dynamic batch the artifact was compiled for (`neml2-compile
  /// --batch-max`), or `std::nullopt` for a static-batch artifact. Inductor
  /// specializes the kernels to this range -- it picks 32-bit indexing when
  /// every tensor fits -- so every op rejects a call whose dynamic batch (the
  /// product of its leading plain-batch extents) is larger, rather than run
  /// the kernels outside it. `DispatchedModel` splits a larger batch into
  /// chunks of at most this size.
  std::optional<int64_t> batch_max() const noexcept;

  /// Evaluate the model. `inputs` is keyed by the names returned by
  /// `input_names()` and shaped `(*B, *sub_batch_shape, *base_shape)` (see
  /// `input_sub_batch_shapes()`); missing keys throw and a non-canonical
  /// trailing shape is rejected. Returns one tensor per name in
  /// `output_names()` at `(*B, *out_sub_batch_shape, *out_base_shape)`.
  ///
  /// `param_overrides` (default empty) replaces a promoted parameter's value for
  /// this call only, without mutating `named_parameters()`. It exists for the
  /// multi-device dispatcher, which passes each chunk its batched parameters
  /// sliced to the chunk's rows so the per-device stored params stay immutable
  /// (and concurrent workers never race). Each override is taken at the same
  /// `(*B, *param_base)` contract a stored parameter would be.
  std::map<std::string, at::Tensor>
  forward(const std::map<std::string, at::Tensor> & inputs,
          const std::map<std::string, at::Tensor> & param_overrides = {}) const;

  /// Evaluate + JVP. `tangents` shares its keys + `(*B, *sub_batch, *in_base)`
  /// shapes with `inputs`; a missing key defaults to zero. Returns
  /// `{outputs, jvp_outputs}` -- both maps keyed by `output_names()`;
  /// `jvp_outputs[name]` is the directional derivative at the output's
  /// `(*B, *out_sub_batch, *out_base_shape)`.
  /// See `forward` for `param_overrides`.
  std::pair<std::map<std::string, at::Tensor>, std::map<std::string, at::Tensor>>
  jvp(const std::map<std::string, at::Tensor> & inputs,
      const std::map<std::string, at::Tensor> & tangents,
      const std::map<std::string, at::Tensor> & param_overrides = {}) const;

  /// Evaluate + full Jacobian as unflattened variable-pair blocks. Returns
  /// `{outputs, J}` with `J[out_name][in_name]` laid out as its
  /// `derivative_forms` entry (see @ref VariablePairJacobian). Composed across forward segments and
  /// threaded through IFT blocks for implicit segments. See `forward` for
  /// `param_overrides`.
  std::pair<std::map<std::string, at::Tensor>, VariablePairJacobian>
  jacobian(const std::map<std::string, at::Tensor> & inputs,
           const std::map<std::string, at::Tensor> & param_overrides = {}) const;

  /// Evaluate + parameter Jacobian. Returns `{outputs, P}` where
  /// `P[out_name][param_qname]` is the dense block `(*B, *out_base, *param_base)`
  /// -- the parameter analogue of `jacobian()` (reverse-mode AD over the promoted
  /// parameters). Requires the artifact was compiled with `-d OUT:PARAM` over a
  /// promoted parameter; otherwise raises. Supported for single-forward-segment
  /// artifacts (multi-segment / implicit parameter Jacobians are a follow-up).
  /// See `forward` for `param_overrides`.
  std::pair<std::map<std::string, at::Tensor>, VariablePairJacobian>
  param_jacobian(const std::map<std::string, at::Tensor> & inputs,
                 const std::map<std::string, at::Tensor> & param_overrides = {}) const;

  /// Parameter VJP / adjoint. Returns `dL/d(param)` keyed by parameter qualified
  /// name, for the loss `L = sum_o <cotangent_o, out_o>`. `cotangents` is keyed
  /// by output name (each at the output's `(*B, *out_base)` shape); the cheaper
  /// form for many-parameter inverse optimization. Same compile requirement +
  /// single-forward-segment support as `param_jacobian`. See `forward` for
  /// `param_overrides`. (The adjoint graph keeps parameters scalar, so
  /// per-element BATCHED parameters are not yet supported here.)
  std::map<std::string, at::Tensor>
  param_vjp(const std::map<std::string, at::Tensor> & inputs,
            const std::map<std::string, at::Tensor> & cotangents,
            const std::map<std::string, at::Tensor> & param_overrides = {}) const;

  /// Mutable surface for the runtime-flexible parameters (the set promoted
  /// via `neml2-compile --parameter NAME`). Baked entries do not appear here.
  /// Empty when the model was compiled with no promotions.
  ///
  /// The thin class owns the underlying tensors; mutating an entry in-place
  /// is reflected on the next `forward`/`jvp`/`jacobian` call. Replacing the
  /// tensor via assignment is allowed too -- the entry's dtype and shape
  /// must match the compile-time contract, or the next forward will throw.
  std::map<std::string, at::Tensor> & named_parameters() noexcept;
  const std::map<std::string, at::Tensor> & named_parameters() const noexcept;

  /// Natural base shape of each promoted parameter (Scalar -> `{}`, SR2 ->
  /// `{6}`), keyed by qualified name. A stored parameter is `(*pbatch, *base)`;
  /// this is the trailing `*base`. The multi-device dispatcher uses it to tell a
  /// batched parameter (`pbatch == B`) from an unbatched one when slicing per
  /// chunk. Empty when nothing was promoted.
  const std::map<std::string, std::vector<int64_t>> & parameter_base_shapes() const noexcept;

  /// Replace a promoted parameter's value (the runtime-flexible setter). *name*
  /// must be a promoted parameter (appear in `named_parameters()`), else throws.
  /// The new value is taken at the parameter's `(*param_base)` shape; it is used
  /// on the next `forward`/`jvp`/`jacobian`/`param_*` call.
  void set_parameter(const std::string & name, const at::Tensor & value);

  /// Device + dtype the model was compiled for. Read-only -- baked at export
  /// time, immutable for the life of this object.
  at::Device device() const noexcept;
  at::ScalarType dtype() const noexcept;

  /// Configure the implicit-segment Newton solve (convergence tolerances,
  /// iteration cap, line search). The values are normally read from the artifact's
  /// `metadata.json` at construction; call this to override them at runtime.
  /// If never called (and the metadata carries no solver config), sensible
  /// defaults apply (see `SolverConfig`).
  void set_solver_config(const SolverConfig & config);

private:
  // Opaque implementation. Defined in the internal (non-shipped) internal.h
  // and the aoti translation units; never visible to consumers of this header.
  //
  // AOTI_NO_EXPORT overrides the type visibility the enclosing AOTI_EXPORT
  // class would otherwise propagate onto this nested type -- without it, every
  // Impl member would land in the shared library's export table.
  struct AOTI_NO_EXPORT Impl;
  std::unique_ptr<Impl> _impl;
};
} // namespace neml2::aoti
