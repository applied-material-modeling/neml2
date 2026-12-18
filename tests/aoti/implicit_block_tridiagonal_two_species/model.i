# implicit_block_tridiagonal_two_species: two unknowns per site (m = 2) in one
# block_tridiagonal group, each advected on six cells and coupled to the other
# through a linear exchange, plus a global unknown f that sums both:
#
#   a_residual = a - a~1 - (t - t~1) * (-div(flux(a)) - k (a - b) + f)
#   b_residual = b - b~1 - (t - t~1) * (-div(flux(b)) + k (a - b) + f)
#   f_residual = f - sum_i (a_i + b_i)
#
# Linear, so Newton with the exact Jacobian converges in one iteration and
# max_its = 2 turns a misread block into a failure.

[Settings]
  [example_batch_shape]
    a = '(2; 6)'
    a~1 = '(2; 6)'
    b = '(2; 6)'
    b~1 = '(2; 6)'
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
  [flux_a]
    type = FiniteVolumeUpwindedAdvectiveFlux
    u = 'a'
    v_edge = 'v_edge'
    flux = 'Ja'
  []
  [flux_b]
    type = FiniteVolumeUpwindedAdvectiveFlux
    u = 'b'
    v_edge = 'v_edge'
    flux = 'Jb'
  []
  [la]
    type = FiniteVolumeAppendBoundaryCondition
    input = 'Ja'
    bc_value = 0.0
    side = 'left'
  []
  [ra]
    type = FiniteVolumeAppendBoundaryCondition
    input = 'Ja_with_bc_left'
    bc_value = 0.0
    side = 'right'
  []
  [lb]
    type = FiniteVolumeAppendBoundaryCondition
    input = 'Jb'
    bc_value = 0.0
    side = 'left'
  []
  [rb]
    type = FiniteVolumeAppendBoundaryCondition
    input = 'Jb_with_bc_left'
    bc_value = 0.0
    side = 'right'
  []
  [div_a]
    type = FiniteVolumeGradient
    u = 'Ja_with_bc_left_with_bc_right'
    dx = 'dx'
    grad_u = 'div_a'
  []
  [div_b]
    type = FiniteVolumeGradient
    u = 'Jb_with_bc_left_with_bc_right'
    dx = 'dx'
    grad_u = 'div_b'
  []
  [rate_a]
    type = ScalarLinearCombination
    from = 'div_a a b f'
    to = 'a_rate'
    weights = '-1 -0.3 0.3 1'
  []
  [rate_b]
    type = ScalarLinearCombination
    from = 'div_b a b f'
    to = 'b_rate'
    weights = '-1 0.3 -0.3 1'
  []
  [integrate_a]
    type = ScalarBackwardEulerTimeIntegration
    variable = 'a'
  []
  [integrate_b]
    type = ScalarBackwardEulerTimeIntegration
    variable = 'b'
  []
  [total_a]
    type = ScalarIntermediateSum
    from = 'a'
    to = 'a_total'
  []
  [total_b]
    type = ScalarIntermediateSum
    from = 'b'
    to = 'b_total'
  []
  [f_residual]
    type = ScalarLinearCombination
    from = 'f a_total b_total'
    to = 'f_residual'
    weights = '1 -1 -1'
  []
  [residual]
    type = ComposedModel
    models = 'flux_a flux_b la ra lb rb div_a div_b rate_a rate_b integrate_a integrate_b total_a total_b f_residual'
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
    unknowns = 'a b; f'
    residuals = 'a_residual b_residual; f_residual'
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
