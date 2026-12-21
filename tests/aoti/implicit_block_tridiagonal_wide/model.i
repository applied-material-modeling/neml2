# implicit_block_tridiagonal_wide: a p = 2 stencil (diffusion applied twice,
# a fourth-order smoothing) on seven cells, declared half_bandwidth = 2, solved
# by BlockTridiagonal (two sites per block, the last block padded) with the Thomas
# sweep:
#
#   c_residual = c - c~1 + (t - t~1) * D2(D2(c)),  D2 = div(grad(.))
#
# Linear: max_its = 2 turns a misread band into a failure.

[Settings]
  [example_batch_shape]
    c = '(2; 7)'
    c~1 = '(2; 7)'
  []
[]

[Tensors]
  [edges]
    type = Python
    expr = 'linspace(Scalar(0.0).sub_batch, Scalar(1.0).sub_batch, 8)'
  []
  [centers]
    type = Python
    expr = 'Scalar(0.5 * (edges.data[..., 1:] + edges.data[..., :-1]), sub_batch_ndim=1)'
  []
  [dx]
    type = Python
    expr = 'Scalar(edges.data[..., 1:] - edges.data[..., :-1], sub_batch_ndim=1)'
  []
  [dxc]
    type = Python
    expr = 'Scalar(centers.data[..., 1:] - centers.data[..., :-1], sub_batch_ndim=1)'
  []
[]

[Models]
  [grad1]
    type = FiniteVolumeGradient
    u = 'c'
    dx = 'dxc'
    grad_u = 'g1'
  []
  [l1]
    type = FiniteVolumeAppendBoundaryCondition
    input = 'g1'
    bc_value = 0.0
    side = 'left'
  []
  [r1]
    type = FiniteVolumeAppendBoundaryCondition
    input = 'g1_with_bc_left'
    bc_value = 0.0
    side = 'right'
  []
  [div1]
    type = FiniteVolumeGradient
    u = 'g1_with_bc_left_with_bc_right'
    dx = 'dx'
    grad_u = 'd1'
  []
  [grad2]
    type = FiniteVolumeGradient
    u = 'd1'
    dx = 'dxc'
    grad_u = 'g2'
  []
  [l2]
    type = FiniteVolumeAppendBoundaryCondition
    input = 'g2'
    bc_value = 0.0
    side = 'left'
  []
  [r2]
    type = FiniteVolumeAppendBoundaryCondition
    input = 'g2_with_bc_left'
    bc_value = 0.0
    side = 'right'
  []
  [div2]
    type = FiniteVolumeGradient
    u = 'g2_with_bc_left_with_bc_right'
    dx = 'dx'
    grad_u = 'd2'
  []
  [rate]
    type = ScalarLinearCombination
    from = 'd2'
    to = 'c_rate'
    weights = '-0.01'
  []
  [integrate]
    type = ScalarBackwardEulerTimeIntegration
    variable = 'c'
  []
  [residual]
    type = ComposedModel
    models = 'grad1 l1 r1 div1 grad2 l2 r2 div2 rate integrate'
  []
  [model]
    type = ImplicitUpdate
    equation_system = 'eq_sys'
    solver = 'newton'
  []
[]

[EquationSystems]
  [eq_sys]
    type = NonlinearSystem
    model = 'residual'
    unknowns = 'c'
    residuals = 'c_residual'
    structure = 'block_tridiagonal'
    half_bandwidth = '2'
  []
[]

[Solvers]
  [bt]
    type = BlockTridiagonal
    method = 'thomas'
  []
  [newton]
    type = Newton
    linear_solver = 'bt'
    abs_tol = 1e-12
    rel_tol = 1e-10
    max_its = 2
  []
[]
