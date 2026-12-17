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

// Standalone numerics test for the optional relative step test `step_tol` in
// `Newton::solve` and `Newton::solve_masked` (newton.cpp), on a hand-built
// NonlinearSystem with two unknown groups:
//
//   * x^2 = 2e16, started 1e-10 (relative) off the root. The residual cannot drop
//     below its round-off (~1), so neither atol nor rtol is ever met.
//   * y^3 = 0, whose Newton step is -y/3: settled for y0 = 0, and still moving by a
//     third of itself every iteration for y0 = 1.

#include <cmath>
#include <cstdio>
#include <utility>
#include <vector>

#include <ATen/ATen.h>

#include "neml2/csrc/aoti/Exception.h"
#include "neml2/csrc/aoti/newton.h"
#include "neml2/csrc/aoti/nonlinear_system.h"

#include "test_util.h"

using namespace neml2::aoti;

namespace
{
constexpr double c = 2.0e16;

class TwoGroupSystem : public NonlinearSystem
{
public:
  std::vector<at::Tensor> residual(const std::vector<at::Tensor> & u) const override
  {
    return {c - u[0] * u[0], -(u[1] * u[1] * u[1])}; // b = -r
  }

  std::pair<std::vector<at::Tensor>, std::vector<at::Tensor>>
  step(const std::vector<at::Tensor> & u) const override
  {
    std::vector<at::Tensor> du{(c - u[0] * u[0]) / (2.0 * u[0]), -u[1] / 3.0};
    return {std::move(du), residual(u)};
  }

  const std::vector<GroupLayout> & unknown_layout() const override { return _layout; }
  const std::vector<GroupLayout> & residual_layout() const override { return _layout; }

private:
  std::vector<GroupLayout> _layout{GroupLayout{"dense", {}}, GroupLayout{"dense", {}}};
};

Newton
make_newton(double step_tol)
{
  SolverConfig cfg;
  cfg.atol = 1.0e-10;
  cfg.rtol = 1.0e-8;
  cfg.miters = 25;
  cfg.ls_type = "BACKTRACKING";
  cfg.ls_max_iters = 1; // full Newton step
  cfg.step_tol = step_tol;
  return Newton(cfg);
}

// One batch row per entry of `y0`, all with the same x0.
std::vector<at::Tensor>
guess(const std::vector<double> & y0)
{
  const auto y = at::tensor(y0, at::kDouble).unsqueeze(-1);
  return {at::full_like(y, std::sqrt(c) * (1.0 + 1.0e-10)), y};
}

bool
solve_throws(double step_tol, const std::vector<double> & y0)
{
  try
  {
    make_newton(step_tol).solve(TwoGroupSystem(), guess(y0));
  }
  catch (const ConvergenceError &)
  {
    return true;
  }
  return false;
}

bool
at_root(const at::Tensor & x)
{
  return at::all(at::abs(x / std::sqrt(c) - 1.0) < 1.0e-14).item<bool>();
}
} // namespace

int
main()
{
  const TwoGroupSystem sys;

  // Single-shot solve: fails with the option off, converges to the root with it on.
  NEML2_CHECK(solve_throws(0.0, {0.0}));
  const auto res = make_newton(1.0e-12).solve(sys, guess({0.0}));
  NEML2_CHECK(res.converged);
  NEML2_CHECK(at_root(res.u[0]));

  // The settled large group must not hide the small one that is still moving.
  NEML2_CHECK(solve_throws(1.0e-12, {1.0}));

  // Masked solve: the test applies per batch element.
  const auto off = make_newton(0.0).solve_masked(sys, guess({0.0, 1.0}));
  NEML2_CHECK(!at::any(off.converged_mask).item<bool>());
  const auto on = make_newton(1.0e-12).solve_masked(sys, guess({0.0, 1.0}));
  NEML2_CHECK(on.converged_mask[0].item<bool>());
  NEML2_CHECK(!on.converged_mask[1].item<bool>());
  NEML2_CHECK(at_root(on.u[0][0]));

  std::printf("OK\n");
  return 0;
}
