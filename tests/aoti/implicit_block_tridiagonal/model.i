# implicit_block_tridiagonal: the implicit_two_group_sites_global system with
# the site group declared block_tridiagonal. The site unknown c (six cells,
# upwinded finite-volume advection) is built with 3 shared directions and
# stored banded; the global unknown f sums it. SchurComplement eliminates the
# banded block with BlockTridiagonal (block PCR) as the primary solver.
#
#   c_residual = c - c~1 - (t - t~1) * (-div(flux(c)) + f)   (per site)
#   f_residual = f - sum_i c_i                                (global)
#
# The system is linear: with the exact Jacobian Newton converges in one
# iteration, so ``max_its = 2`` turns a wrong Jacobian or a misread block into
# a convergence failure. Compiled-vs-eager agreement is enforced by the test
# harness.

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
    structure = 'block_tridiagonal dense'
  []
[]

[Solvers]
  [lu]
    type = DenseLU
  []
  [bt]
    type = BlockTridiagonal
  []
  [schur]
    type = SchurComplement
    primary_solver = 'bt'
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
