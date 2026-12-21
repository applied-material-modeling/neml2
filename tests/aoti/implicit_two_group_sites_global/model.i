# implicit_two_group_sites_global: two DENSE groups solved by SchurComplement,
# a sub-batched unknown on six sites (an upwinded finite-volume advection step)
# and a global unknown that sums it:
#
#   c_residual = c - c~1 - (t - t~1) * (-div(flux(c)) + f)   (per site)
#   f_residual = f - sum_i c_i                                (global)
#
# The compiled Jacobian of this system returns the (c, c) block with permuted
# strides; the runtime must hand it to the compiled solve as a contiguous
# tensor, otherwise the solve reads the wrong entries. The system is linear, so
# Newton with the exact Jacobian converges in one iteration: ``max_its = 2``
# turns a wrong Jacobian into a convergence failure instead of a slower
# solve that still reaches the same answer. Compiled-vs-eager agreement is
# enforced by the test harness.

[Settings]
  [example_batch_shape]
    c = '(2; 6)'
    c~1 = '(2; 6)'
    f = '(2,)'
    v_edge = '(2; 5)'
  []
[]

[Tensors]
  [edges]
    type = Python
    expr = 'linspace(Scalar(0.0).sub_batch, Scalar(1.0).sub_batch, 7)'
  []
  [dx]
    type = Python
    expr = 'Scalar(edges.data[..., 1:] - edges.data[..., :-1], sub_batch_ndim=1)'
  []
[]

[Models]
  [advective_flux]
    type = FiniteVolumeUpwindedAdvectiveFlux
    u = 'c'
    v_edge = 'v_edge'
  []
  [left_bc]
    type = FiniteVolumeAppendBoundaryCondition
    input = 'flux'
    bc_value = 0.0
    side = 'left'
  []
  [right_bc]
    type = FiniteVolumeAppendBoundaryCondition
    input = 'flux_with_bc_left'
    bc_value = 0.0
    side = 'right'
  []
  [divergence]
    type = FiniteVolumeGradient
    u = 'flux_with_bc_left_with_bc_right'
    dx = 'dx'
    grad_u = 'flux_div'
  []
  [rate]
    type = ScalarLinearCombination
    from = 'flux_div f'
    to = 'c_rate'
    weights = '-1 1'
  []
  [integrate]
    type = ScalarBackwardEulerTimeIntegration
    variable = 'c'
  []
  [total]
    type = ScalarIntermediateSum
    from = 'c'
    to = 'c_total'
  []
  [f_residual]
    type = ScalarLinearCombination
    from = 'f c_total'
    to = 'f_residual'
    weights = '1 -1'
  []
  [residual]
    type = ComposedModel
    models = 'advective_flux left_bc right_bc divergence rate integrate total f_residual'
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
    unknowns = 'c ; f'
    residuals = 'c_residual ; f_residual'
    structure = 'dense dense'
  []
[]

[Solvers]
  [lu]
    type = DenseLU
  []
  [schur]
    type = SchurComplement
    primary_solver = 'lu'
    schur_solver = 'lu'
  []
  [newton]
    type = Newton
    linear_solver = 'schur'
    abs_tol = 1e-12
    rel_tol = 1e-10
    max_its = 2
  []
[]
