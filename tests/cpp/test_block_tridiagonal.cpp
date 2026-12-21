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

// cpp-aoti and cpp-dispatch on a block_tridiagonal system. Two artifacts of the
// same equations: tests/aoti/implicit_block_tridiagonal (site group
// block_tridiagonal, BlockTridiagonal primary solve) and
// tests/aoti/implicit_two_group_sites_global (site group dense, DenseLU). The
// compiled value and input derivatives must agree, and a chunked dispatch must
// match the single shot (the scheduler splits the batch only, never the sites).

#include <map>
#include <memory>
#include <string>

#include <ATen/ATen.h>

#include "neml2/csrc/aoti/Model.h"
#include "neml2/csrc/dispatchers/DispatchedModel.h"
#include "neml2/csrc/dispatchers/SimpleScheduler.h"

#include "test_util.h"

using namespace neml2::aoti;

namespace
{
bool
close(const at::Tensor & a, const at::Tensor & b)
{
  return a.sizes() == b.sizes() && at::allclose(a, b, /*rtol=*/1e-10, /*atol=*/1e-12);
}

std::map<std::string, at::Tensor>
inputs(int64_t b)
{
  const auto opts = at::TensorOptions().dtype(at::kDouble);
  const auto c_old = at::rand({b, 6}, opts);
  // edge velocities of both signs, so the upwinding uses both neighbours
  const auto v = at::linspace(-0.4, 0.6, 5, opts).expand({b, 5}).contiguous();
  return {{"c", c_old.clone()},
          {"c~1", c_old},
          {"v_edge", v},
          {"f", at::zeros({b}, opts)},
          {"t", at::full({b}, 0.2, opts)},
          {"t~1", at::zeros({b}, opts)}};
}
} // namespace

int
main(int argc, char ** argv)
{
  NEML2_CHECK(argc >= 3); // argv[1] = banded fixture dir, argv[2] = dense fixture dir
  const std::string banded = std::string(argv[1]) + "/model";
  const std::string dense = std::string(argv[2]) + "/model";
  Model mb(banded, at::kCPU, at::kDouble);
  Model md(dense, at::kCPU, at::kDouble);
  const auto ins = inputs(7);

  // value
  const auto yb = mb.forward(ins);
  const auto yd = md.forward(ins);
  for (const auto & name : {"c", "f"})
    NEML2_CHECK(close(yb.at(name), yd.at(name)));

  // input derivatives through the banded solve (IFT)
  const auto Jb = mb.jacobian(ins).second;
  const auto Jd = md.jacobian(ins).second;
  for (const auto & [o, row] : Jb)
    for (const auto & [i, blk] : row)
      NEML2_CHECK(close(blk, Jd.at(o).at(i)));

  // jvp through the banded solve
  const auto opts = at::TensorOptions().dtype(at::kDouble);
  const std::map<std::string, at::Tensor> tangents{{"c~1", at::rand({7, 6}, opts)},
                                                   {"t", at::rand({7}, opts)}};
  const auto jb = mb.jvp(ins, tangents).second;
  const auto jd = md.jvp(ins, tangents).second;
  for (const auto & name : {"c", "f"})
    NEML2_CHECK(close(jb.at(name), jd.at(name)));

  // chunked dispatch == single shot
  for (std::size_t chunk : {std::size_t{2}, std::size_t{3}, std::size_t{0}})
  {
    DispatchedModel disp(banded,
                         std::make_shared<SimpleScheduler>(SimpleScheduler::Config{"cpu", chunk}));
    const auto yc = disp.forward(ins);
    for (const auto & name : {"c", "f"})
      NEML2_CHECK(close(yc.at(name), yb.at(name)));
    const auto jc = disp.jvp(ins, tangents).second;
    for (const auto & name : {"c", "f"})
      NEML2_CHECK(close(jc.at(name), jb.at(name)));
    const auto Jc = disp.jacobian(ins).second;
    for (const auto & [o, row] : Jb)
      for (const auto & [i, blk] : row)
        NEML2_CHECK(close(Jc.at(o).at(i), blk));
  }
  return 0;
}
