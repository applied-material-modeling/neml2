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

#include "neml2/csrc/aoti/nonlinear_system_aoti.h"
#include "neml2/csrc/aoti/assertions.h"

#include <cstddef>
#include <utility>

#include <torch/csrc/inductor/aoti_package/model_package_loader.h>

namespace neml2::aoti
{
// Out-of-line dtor anchors the NonlinearSystem vtable in this TU.
NonlinearSystem::~NonlinearSystem() = default;

AOTINonlinearSystem::AOTINonlinearSystem(torch::inductor::AOTIModelPackageLoader & residual_loader,
                                         torch::inductor::AOTIModelPackageLoader & jacobian_loader,
                                         torch::inductor::AOTIModelPackageLoader & solve_loader,
                                         std::vector<GroupLayout> unknown_layout,
                                         std::vector<GroupLayout> residual_layout,
                                         std::vector<at::Tensor> g_groups,
                                         std::vector<at::Tensor> params)
  : _residual_loader(residual_loader),
    _jacobian_loader(jacobian_loader),
    _solve_loader(solve_loader),
    _unknown_layout(std::move(unknown_layout)),
    _residual_layout(std::move(residual_layout)),
    _g(std::move(g_groups)),
    _params(std::move(params))
{
}

std::vector<at::Tensor>
AOTINonlinearSystem::build_inputs(const std::vector<at::Tensor> & u) const
{
  std::vector<at::Tensor> v;
  v.reserve(u.size() + _g.size() + _params.size());
  for (const auto & t : u)
    v.push_back(t.contiguous());
  for (const auto & t : _g)
    v.push_back(t);
  for (const auto & t : _params)
    v.push_back(t);
  return v;
}

std::vector<at::Tensor>
AOTINonlinearSystem::residual(const std::vector<at::Tensor> & u) const
{
  return _residual_loader.run(build_inputs(u));
}

std::pair<std::vector<at::Tensor>, std::vector<at::Tensor>>
AOTINonlinearSystem::step(const std::vector<at::Tensor> & u) const
{
  // Chain the operator + solve graphs (no solver algebra here):
  //   jacobian: (*u, *g, *p) -> (*A_blocks, *b_groups)  [n_r*n_u A blocks + n_r b]
  //   solve:    (*A_blocks, *b_groups) -> (*du_groups)   [n_u du]
  // The Jacobian's outputs feed the solve verbatim; the trailing b_groups are
  // returned for the line search (mirrors the old fused `step` graph's du+b).
  const std::size_t n_u = _unknown_layout.size();
  const std::size_t n_r = _residual_layout.size();

  auto jac_outs = _jacobian_loader.run(build_inputs(u));
  // A compiled graph may return permuted strides, and the next one assumes contiguous inputs.
  for (auto & t : jac_outs)
    t = t.contiguous();
  _assert(jac_outs.size() == n_r * n_u + n_r,
          "AOTINonlinearSystem::step: jacobian loader returned ",
          jac_outs.size(),
          " tensors, expected n_residual*n_unknown + n_residual groups (",
          n_r * n_u + n_r,
          ")");

  auto du = _solve_loader.run(jac_outs);
  _assert(du.size() == n_u,
          "AOTINonlinearSystem::step: solve loader returned ",
          du.size(),
          " tensors, expected one per unknown group (",
          n_u,
          ")");

  // b_groups are the last n_r outputs of the jacobian graph.
  std::vector<at::Tensor> b(jac_outs.end() - static_cast<std::ptrdiff_t>(n_r), jac_outs.end());
  return {std::move(du), std::move(b)};
}
} // namespace neml2::aoti
