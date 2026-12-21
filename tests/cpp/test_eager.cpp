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

// Exercises the embedded-Python eager runtime: neml2::eager::load_model loads a
// model from the ORIGINAL .i (no AOTI compile, no stub) by embedding a CPython
// interpreter, and forward() evaluates it. argv[1] is the path to
// tests/aoti/forward_single/model.i (LinearIsotropicElasticity, strain->stress).

#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <vector>

#include <ATen/ATen.h>

#include "neml2/csrc/aoti/Exception.h"
#include "neml2/csrc/eager/Model.h"
#include "neml2/csrc/eager/load_model.h"

#include "test_util.h"

using namespace neml2::eager;

namespace
{
std::map<std::string, at::Tensor>
make_inputs(const Model & model, int64_t b)
{
  const auto & names = model.input_names();
  const auto & bases = model.input_base_shapes();
  const auto opts = at::TensorOptions().dtype(model.dtype()).device(model.device());
  std::map<std::string, at::Tensor> inputs;
  for (std::size_t i = 0; i < names.size(); ++i)
  {
    // Canonical input shape: (b, *base_shape). For a Scalar (empty base) this is
    // just (b,); for SR2 it is (b, 6).
    std::vector<int64_t> shape{b};
    shape.insert(shape.end(), bases[i].begin(), bases[i].end());
    inputs.emplace(names[i], at::randn(shape, opts));
  }
  return inputs;
}
} // namespace

int
main(int argc, char ** argv)
{
  NEML2_CHECK(argc >= 2); // argv[1] = the original .i input file
  const std::string input_file = argv[1];

  at::manual_seed(0);

  auto m = load_model(input_file, "model");

  // Metadata parity with the model declared in the .i (LinearIsotropicElasticity:
  // SR2 strain -> SR2 stress, base shape {6}). These are the same names/base-shapes
  // the AOTI metadata path reports for this model, so eager is a drop-in.
  NEML2_CHECK(m.input_names() == std::vector<std::string>{"strain"});
  NEML2_CHECK(m.output_names() == std::vector<std::string>{"stress"});
  NEML2_CHECK(m.input_base_shapes() == std::vector<std::vector<int64_t>>{{6}});
  NEML2_CHECK(m.output_base_shapes() == std::vector<std::vector<int64_t>>{{6}});
  // Sub-batch shapes complete the drop-in metadata surface. This runtime
  // reports DECLARED extents and this .i declares none, so both vectors are
  // one empty shape per name -- never short, so a host can index them next to
  // the base-shape vectors without a size check. (#8 below covers a declared
  // sub-batched model.)
  NEML2_CHECK(m.input_sub_batch_shapes() == std::vector<std::vector<int64_t>>{{}});
  NEML2_CHECK(m.output_sub_batch_shapes() == std::vector<std::vector<int64_t>>{{}});
  // No declaration: every pair is "plain", without running the planner.
  NEML2_CHECK(m.derivative_forms() == (std::map<std::string, std::map<std::string, std::string>>{
                                          {"stress", {{"strain", "plain"}}}}));
  NEML2_CHECK(m.device().is_cpu());
  NEML2_CHECK(m.dtype() == at::kDouble);

  const int64_t b = 8;
  const auto inputs = make_inputs(m, b);

  const auto out = m.forward(inputs);
  NEML2_CHECK(out.count("stress") == 1);
  NEML2_CHECK(out.at("stress").dim() == 2);
  NEML2_CHECK(out.at("stress").size(0) == b);
  NEML2_CHECK(out.at("stress").size(1) == 6);
  NEML2_CHECK(out.at("stress").device().is_cpu());
  NEML2_CHECK(out.at("stress").dtype() == at::kDouble);
  NEML2_CHECK(at::isfinite(out.at("stress")).all().item<bool>());

  // Deterministic: a second call on the same inputs gives the same result.
  const auto out2 = m.forward(inputs);
  NEML2_CHECK(at::allclose(out.at("stress"), out2.at("stress")));

  // jacobian: unflattened variable-pair block J["stress"]["strain"] = (b, 6, 6);
  // value half matches forward. (Value parity vs autograd is checked in tests/unit.)
  {
    const auto [jout, J] = m.jacobian(inputs);
    const auto & block = J.at("stress").at("strain");
    NEML2_CHECK(block.dim() == 3);
    NEML2_CHECK(block.size(0) == b);
    NEML2_CHECK(block.size(1) == 6);
    NEML2_CHECK(block.size(2) == 6);
    NEML2_CHECK(at::isfinite(block).all().item<bool>());
    NEML2_CHECK(at::allclose(jout.at("stress"), out.at("stress")));

    // jvp output is base-shaped (b, 6) and equals block @ tangent; value half
    // matches forward.
    std::map<std::string, at::Tensor> tang;
    tang.emplace("strain", at::randn({b, 6}, at::TensorOptions().dtype(m.dtype())));
    const auto [vout, jvp] = m.jvp(inputs, tang);
    NEML2_CHECK(at::allclose(vout.at("stress"), out.at("stress")));
    NEML2_CHECK(jvp.at("stress").size(0) == b);
    NEML2_CHECK(jvp.at("stress").size(1) == 6);
    const auto jv = at::einsum("bij,bj->bi", {block, tang.at("strain")});
    NEML2_CHECK(at::allclose(jvp.at("stress"), jv));

    // A missing tangent defaults to zero -> zero directional derivative.
    const auto [_, jvp0] = m.jvp(inputs, {});
    NEML2_CHECK(at::allclose(jvp0.at("stress"), at::zeros_like(jvp0.at("stress"))));
  }

  // Parameter surface: named_parameters() + param_jacobian() expose d(stress)/
  // d(param) over the model's calibration parameters (E, nu). The blocks are
  // (b, 6) for these Scalar parameters; the value half matches forward. (Value
  // parity vs finite differences is checked in tests/unit/test_eager.py.)
  {
    // parameter_base_shapes(): the unified parameter surface, keyed by qualified
    // name (E, nu are Scalars => empty base shape). Derive a name list from the
    // map keys for the per-parameter loops below.
    const auto & pbs = m.parameter_base_shapes();
    NEML2_CHECK(pbs.size() == 2); // LinearIsotropicElasticity: E, nu
    std::vector<std::string> pnames;
    for (const auto & [q, base] : pbs)
    {
      NEML2_CHECK(base.empty()); // scalar parameter
      pnames.push_back(q);
    }

    const auto np = m.named_parameters();
    NEML2_CHECK(np.size() == 2);
    for (const auto & p : pnames)
    {
      NEML2_CHECK(np.count(p) == 1);
      NEML2_CHECK(np.at(p).dim() == 0); // scalar parameter
    }

    const auto [pout, P] = m.param_jacobian(inputs);
    NEML2_CHECK(at::allclose(pout.at("stress"), out.at("stress")));
    for (const auto & p : pnames)
    {
      const auto & block = P.at("stress").at(p);
      NEML2_CHECK(block.dim() == 2);
      NEML2_CHECK(block.size(0) == b);
      NEML2_CHECK(block.size(1) == 6);
      NEML2_CHECK(at::isfinite(block).all().item<bool>());
    }

    // param_vjp: the adjoint dL/d(param) for L = <w, stress> equals the dense
    // contraction <w, d(stress)/d(param)>, at each scalar parameter's natural
    // (scalar) shape.
    const auto w = at::randn({b, 6}, at::TensorOptions().dtype(m.dtype()));
    const auto g = m.param_vjp(inputs, {{"stress", w}});
    NEML2_CHECK(g.size() == pnames.size());
    for (const auto & p : pnames)
    {
      const auto contracted = (w * P.at("stress").at(p)).sum();
      NEML2_CHECK(g.at(p).dim() == 0); // scalar parameter -> scalar grad
      NEML2_CHECK(at::allclose(g.at(p), contracted));
    }

    // set_parameter: replace a parameter value (forwards to torch on the
    // embedded model); named_parameters() reflects it and the next forward
    // changes, then restores exactly when set back.
    const auto & pname = pnames.front();
    const auto orig = m.named_parameters().at(pname).clone();
    const auto out0 = m.forward(inputs).at("stress").clone();
    m.set_parameter(pname, orig * 2.0);
    NEML2_CHECK(at::allclose(m.named_parameters().at(pname), orig * 2.0));
    NEML2_CHECK(!at::allclose(m.forward(inputs).at("stress"), out0));
    m.set_parameter(pname, orig);
    NEML2_CHECK(at::allclose(m.forward(inputs).at("stress"), out0));
    NEML2_CHECK_THROWS(m.set_parameter("does_not_exist", orig));
  }

  // A second handle shares the embedded interpreter and agrees value-for-value.
  {
    auto m2 = load_model(input_file, "model");
    NEML2_CHECK(at::allclose(m2.forward(inputs).at("stress"), out.at("stress")));
  }

  // Explicit device override (the 3-arg ctor): pins the model to a device. "cpu"
  // keeps the test runnable everywhere; result must match the default-device run.
  {
    Model m_cpu(input_file, "model", at::Device(at::kCPU));
    NEML2_CHECK(m_cpu.device().is_cpu());
    NEML2_CHECK(at::allclose(m_cpu.forward(inputs).at("stress"), out.at("stress")));
  }

  // Error paths -- unknown model name, missing file.
  NEML2_CHECK_THROWS(load_model(input_file, "does_not_exist"));
  NEML2_CHECK_THROWS(load_model("/no/such/file.i", "model"));

  // Wrong-dtype input: the Python boundary check raises; the eager runtime
  // normalizes it to neml2::aoti::FatalError across the .so boundary.
  {
    auto bad = inputs;
    bad.at("strain") = bad.at("strain").to(at::kFloat);
    NEML2_CHECK_THROWS(m.forward(bad));
  }

  // Non-canonical input shape: an SR2 strain passed as (b, 1) instead of (b, 6)
  // is rejected (its trailing axes don't match the declared base shape {6}).
  {
    auto bad = inputs;
    bad.at("strain") = at::randn({b, 1}, at::TensorOptions().dtype(m.dtype()));
    NEML2_CHECK_THROWS(m.forward(bad));
  }

  // Missing input -> raises.
  {
    const std::map<std::string, at::Tensor> empty;
    NEML2_CHECK_THROWS(m.forward(empty));
  }

  // The normalized exception is the aoti taxonomy (FatalError), catchable across
  // the libneml2.so / libneml2_eager.so boundary via the shared exported typeinfo.
  {
    bool got_fatal = false;
    try
    {
      load_model(input_file, "does_not_exist");
    }
    catch (const neml2::aoti::FatalError &)
    {
      got_fatal = true;
    }
    catch (...)
    {
    }
    NEML2_CHECK(got_fatal);
  }

  // #4: device-override to CUDA, gated on availability so the cpu cell skips it
  // and the gpu_runner cell exercises the py::cast(*device_override) -> .to(cuda)
  // path end to end (forward + jacobian land on the GPU).
  if (at::hasCUDA())
  {
    Model m_cuda(input_file, "model", at::Device(at::kCUDA));
    NEML2_CHECK(m_cuda.device().is_cuda());
    const auto cuda_inputs = make_inputs(m_cuda, b);
    const auto cout = m_cuda.forward(cuda_inputs);
    NEML2_CHECK(cout.at("stress").device().is_cuda());
    NEML2_CHECK(at::isfinite(cout.at("stress")).all().item<bool>());
    const auto [jc, Jc] = m_cuda.jacobian(cuda_inputs);
    (void)jc;
    NEML2_CHECK(Jc.at("stress").at("strain").device().is_cuda());
  }

  // #3: a non-converging implicit model surfaces a *recoverable* ConvergenceError
  // across the .so boundary. It originates as neml2::aoti::ConvergenceError in
  // libneml2.so's Newton, round-trips through the embedded interpreter as the
  // registered neml2.aoti._aoti.ConvergenceError, and the eager runtime re-raises
  // it as the typed C++ exception (NOT a plain FatalError). argv[2] is the
  // max_its=0 fixture (tests/cpp/fixtures/implicit_diverge.i).
  if (argc >= 3)
  {
    auto md = load_model(argv[2], "model");
    const auto bad_inputs = make_inputs(md, b);
    bool got_conv = false;
    try
    {
      md.forward(bad_inputs);
    }
    catch (const neml2::aoti::ConvergenceError & e)
    {
      got_conv = true;
      NEML2_CHECK(e.recoverable()); // recoverable: a host can cut dt and retry
    }
    NEML2_CHECK(got_conv);
  }

  // #5: external Python model via the `--load` hook. argv[3] is an .i whose model
  // type (ExtScaleStress) is defined in an out-of-package module argv[4], not in
  // the installed neml2 package. Without --load the type is unknown (load fails);
  // with it, the module self-registers into the factory and the model loads + runs
  // (out_stress = 2 * in_stress). This is the embedded-eager counterpart of the
  // `neml2-run --load` flag, for a C++ host driving Python-authored models.
  if (argc >= 5)
  {
    const std::string ext_input = argv[3];
    const std::string ext_module = argv[4];

    // Negative FIRST: the type is not registered yet, so loading without --load
    // throws. (Registration is a process-global side effect of importing the
    // module, so this must run before the --load below registers it.)
    NEML2_CHECK_THROWS(load_model(ext_input, "model"));

    // With --load: the external module registers ExtScaleStress, so it loads.
    auto me = load_model(ext_input, "model", {ext_module});
    NEML2_CHECK(me.input_names() == std::vector<std::string>{"in_stress"});
    NEML2_CHECK(me.output_names() == std::vector<std::string>{"out_stress"});

    // Build the input at the model's own dtype (this paramless model has no
    // calibration coefficients anchoring it to float64, so it takes torch's
    // default) -- the eager boundary rejects a dtype mismatch.
    std::map<std::string, at::Tensor> ein;
    ein.emplace("in_stress", at::ones({4, 6}, at::TensorOptions().dtype(me.dtype())));
    const auto eout = me.forward(ein);
    NEML2_CHECK(eout.count("out_stress") == 1);
    NEML2_CHECK(eout.at("out_stress").size(0) == 4 && eout.at("out_stress").size(1) == 6);
    // The external model doubles its input -> proves it actually ran.
    NEML2_CHECK(at::allclose(eout.at("out_stress"), 2.0 * ein.at("in_stress")));

    // The registration persists in the process-global factory, so a later load
    // WITHOUT --load now resolves the type too -- confirming the hook registered
    // into the shared registry (not a per-call scratch namespace).
    auto me2 = load_model(ext_input, "model");
    NEML2_CHECK(at::allclose(me2.forward(ein).at("out_stress"), eout.at("out_stress")));
  }

  // #6: a torch.linalg.LinAlgError raised inside a model's forward crosses the
  // embedded-Python boundary and is normalized to a *recoverable* aoti::
  // ConvergenceError (NOT a FatalError). Mirrors the aoti-side c10::LinAlgError
  // -> ConvergenceError promotion in libneml2.so; here the promotion happens in
  // the eager guard via `is_torch_linalg_error(e)`. argv[5]/argv[6] are the
  // SingularLinAlgFailure fixture .i + module.
  if (argc >= 7)
  {
    const std::string linalg_input = argv[5];
    const std::string linalg_module = argv[6];

    auto ml = load_model(linalg_input, "model", {linalg_module});
    std::map<std::string, at::Tensor> lin;
    lin.emplace("in_stress", at::ones({4, 6}, at::TensorOptions().dtype(ml.dtype())));

    bool got_conv = false, recoverable = false, is_fatal = false;
    try
    {
      ml.forward(lin);
    }
    catch (const neml2::aoti::FatalError &)
    {
      // Would mean the eager guard mis-classified the LinAlgError as fatal.
      is_fatal = true;
    }
    catch (const neml2::aoti::ConvergenceError & e)
    {
      got_conv = true;
      recoverable = e.recoverable(); // recoverable: a host can cut dt and retry
    }
    NEML2_CHECK(!is_fatal);
    NEML2_CHECK(got_conv);
    NEML2_CHECK(recoverable);
  }

  // #7: a torch.linalg.LinAlgError raised at model *construction* time (in the
  // Python model's __init__) must stay FATAL -- construction failures reflect
  // config errors (invalid parameter, unstable initialization); cutting the
  // time step does not fix them, so promoting to a recoverable ConvergenceError
  // would trigger a futile retry loop. argv[7]/argv[8] are the CtorLinAlgFailure
  // fixture .i + module.
  if (argc >= 9)
  {
    const std::string ctor_input = argv[7];
    const std::string ctor_module = argv[8];

    bool got_fatal = false, got_conv = false;
    try
    {
      // Loading (== constructing the eager Model) is what raises here; forward
      // is unreachable.
      load_model(ctor_input, "model", {ctor_module});
    }
    catch (const neml2::aoti::ConvergenceError &)
    {
      // Would mean the ctor guard incorrectly promoted the LinAlgError.
      got_conv = true;
    }
    catch (const neml2::aoti::FatalError &)
    {
      got_fatal = true;
    }
    NEML2_CHECK(!got_conv);
    NEML2_CHECK(got_fatal);
  }

  // #8: a sub-batched model. argv[9] is tests/aoti/implicit_cross_group_sub_batch,
  // whose [Settings] declares u_per / g_per with sub-batch (3,) and u_glob /
  // g_glob plain. The accessors report the declared extents, forward returns
  // (b, 3) / (b,), the Jacobian has columns for the plain inputs only, and an
  // input that does not carry its declared extent is rejected.
  if (argc >= 10)
  {
    const auto sm = load_model(argv[9], "model");
    NEML2_CHECK(sm.input_names() ==
                std::vector<std::string>({"u_per", "u_glob", "g_glob", "g_per"}));
    NEML2_CHECK(sm.input_sub_batch_shapes() ==
                std::vector<std::vector<int64_t>>({{3}, {}, {}, {3}}));
    NEML2_CHECK(sm.output_names() == std::vector<std::string>({"u_per", "u_glob"}));
    NEML2_CHECK(sm.output_sub_batch_shapes() == std::vector<std::vector<int64_t>>({{3}, {}}));

    const int64_t sb = 4;
    const auto sopts = at::TensorOptions().dtype(sm.dtype()).device(sm.device());
    std::map<std::string, at::Tensor> sin;
    sin.emplace("u_per", 0.1 + 0.5 * at::rand({sb, 3}, sopts));
    sin.emplace("u_glob", 0.1 + 0.5 * at::rand({sb}, sopts));
    sin.emplace("g_glob", 0.1 + 0.5 * at::rand({sb}, sopts));
    sin.emplace("g_per", 0.1 + 0.5 * at::rand({sb, 3}, sopts));

    const auto sout = sm.forward(sin);
    NEML2_CHECK(sout.at("u_per").sizes() == at::IntArrayRef({sb, 3}));
    NEML2_CHECK(sout.at("u_glob").sizes() == at::IntArrayRef({sb}));
    NEML2_CHECK(sout.at("u_per").is_contiguous());
    NEML2_CHECK(at::isfinite(sout.at("u_per")).all().item<bool>());

    const auto [sjout, sJ] = sm.jacobian(sin);
    NEML2_CHECK(at::allclose(sjout.at("u_per"), sout.at("u_per")));
    for (const auto & row : {"u_per", "u_glob"})
    {
      NEML2_CHECK(sJ.at(row).size() == 2);
      NEML2_CHECK(sJ.at(row).count("u_glob") == 1 && sJ.at(row).count("g_glob") == 1);
    }
    NEML2_CHECK(sJ.at("u_per").at("g_glob").sizes() == at::IntArrayRef({sb, 3}));
    NEML2_CHECK(sJ.at("u_glob").at("g_glob").sizes() == at::IntArrayRef({sb}));

    bool got_fatal = false;
    auto bad = sin;
    bad["u_per"] = at::rand({sb, 4}, sopts);
    try
    {
      sm.forward(bad);
    }
    catch (const neml2::aoti::FatalError &)
    {
      got_fatal = true;
    }
    NEML2_CHECK(got_fatal);
  }

  // #9: derivative selection, including sub-batched inputs. argv[10] is
  // tests/aoti/implicit_sub_batch_ift_reduce (closed forms in its header).
  if (argc >= 11)
  {
    const auto rm = load_model(argv[10], "model");
    const int64_t rb = 3, n = 4;
    const double dt = 0.1;
    const auto ropts = at::TensorOptions().dtype(rm.dtype()).device(rm.device());
    std::map<std::string, at::Tensor> rin;
    rin.emplace("x", at::rand({rb, n}, ropts));
    rin.emplace("x~1", at::rand({rb, n}, ropts));
    rin.emplace("s", at::rand({rb}, ropts));
    rin.emplace("t", at::full({rb}, dt, ropts));
    rin.emplace("t~1", at::zeros({rb}, ropts));
    rin.emplace("z", at::rand({rb, n}, ropts));

    // Default: plain inputs only.
    const auto Jd = rm.jacobian(rin).second;
    NEML2_CHECK(Jd.at("vf").count("x~1") == 0 && Jd.at("vf").count("s") == 1);

    const auto J = rm.jacobian(rin, {"vf:s", "x:x~1", "vf:x~1", "y:z"}).second;
    NEML2_CHECK(J.size() == 3 && J.at("vf").size() == 2 && J.at("x").size() == 1);
    const auto R = at::logspace(-1.0, 0.0, n, 10.0, ropts);
    const auto k = -at::logspace(0.0, 1.0, n, 10.0, ropts);
    const auto w = 4.0 / 3.0 * M_PI * R.pow(3);
    const auto dx_dxo = 1.0 / (1.0 - k * dt);
    NEML2_CHECK(at::allclose(J.at("vf").at("s"), (w * dt * dx_dxo).sum().expand({rb})));
    NEML2_CHECK(J.at("x").at("x~1").sizes() == at::IntArrayRef({rb, n, n}));
    NEML2_CHECK(at::allclose(J.at("x").at("x~1"), at::diag(dx_dxo).expand({rb, n, n})));
    NEML2_CHECK(at::allclose(J.at("vf").at("x~1"), (w * dx_dxo).expand({rb, n})));
    NEML2_CHECK(at::allclose(J.at("y").at("z"), R.expand({rb, n})));

    // Every pair has a form (one of each here), and each block has its form's shape.
    const auto & F = rm.derivative_forms();
    NEML2_CHECK(F.size() == rm.output_names().size());
    for (const auto & [o, row] : F)
      NEML2_CHECK(row.size() == rm.input_names().size());
    NEML2_CHECK(F.at("vf").at("s") == "plain" && F.at("y").at("z") == "paired" &&
                F.at("x").at("x~1") == "full" && F.at("vf").at("x~1") == "full");
    const auto at_name = [](const auto & names, const auto & shapes, const std::string & n)
    {
      const auto k = std::find(names.begin(), names.end(), n) - names.begin();
      return shapes[static_cast<std::size_t>(k)];
    };
    for (const auto & [o, row] : J)
      for (const auto & [i, blk] : row)
      {
        const auto & form = F.at(o).at(i);
        std::vector<int64_t> want = {rb};
        const auto osub = at_name(rm.output_names(), rm.output_sub_batch_shapes(), o);
        const auto isub = at_name(rm.input_names(), rm.input_sub_batch_shapes(), i);
        const auto & lead = form == "paired" ? isub : osub;
        want.insert(want.end(), lead.begin(), lead.end());
        const auto ob = at_name(rm.output_names(), rm.output_base_shapes(), o);
        want.insert(want.end(), ob.begin(), ob.end());
        if (form == "full")
          want.insert(want.end(), isub.begin(), isub.end());
        const auto ib = at_name(rm.input_names(), rm.input_base_shapes(), i);
        want.insert(want.end(), ib.begin(), ib.end());
        NEML2_CHECK(blk.sizes() == at::IntArrayRef(want));
      }
  }

  // #10: a block_tridiagonal system (banded site group, BlockTridiagonal) agrees
  // with the dense layout of the same equations, value and input derivatives.
  // argv[11] / argv[12]: tests/aoti/implicit_block_tridiagonal and
  // tests/aoti/implicit_two_group_sites_global.
  if (argc >= 13)
  {
    const auto mb = load_model(argv[11], "model");
    const auto md = load_model(argv[12], "model");
    const int64_t nb = 5;
    const auto o = at::TensorOptions().dtype(at::kDouble);
    const auto c_old = at::rand({nb, 6}, o);
    const std::map<std::string, at::Tensor> bt_in{
        {"c", c_old.clone()},
        {"c~1", c_old},
        {"v_edge", at::linspace(-0.4, 0.6, 5, o).expand({nb, 5}).contiguous()},
        {"f", at::zeros({nb}, o)},
        {"t", at::full({nb}, 0.2, o)},
        {"t~1", at::zeros({nb}, o)}};
    const auto yb = mb.forward(bt_in);
    const auto yd = md.forward(bt_in);
    for (const auto & name : {"c", "f"})
      NEML2_CHECK(at::allclose(yb.at(name), yd.at(name), 1e-10, 1e-12));
    const std::map<std::string, at::Tensor> bt_tan{{"t", at::rand({nb}, o)}};
    const auto jvb = mb.jvp(bt_in, bt_tan).second;
    const auto jvd = md.jvp(bt_in, bt_tan).second;
    for (const auto & name : {"c", "f"})
      NEML2_CHECK(at::allclose(jvb.at(name), jvd.at(name), 1e-10, 1e-12));
    const std::vector<std::string> d{"c:c~1", "f:c~1", "c:t", "f:t"};
    const auto Jb = mb.jacobian(bt_in, d).second;
    const auto Jd = md.jacobian(bt_in, d).second;
    for (const auto & [out, row] : Jb)
      for (const auto & [in, blk] : row)
        NEML2_CHECK(at::allclose(blk, Jd.at(out).at(in), 1e-10, 1e-12));
  }

  return 0;
}
