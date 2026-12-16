# Advection of a Gaussian pulse out of the domain through the left end. The
# boundary condition u = 0 is appended to the unknown itself, as an empty ghost
# cell, so the upwinded flux on the leftmost edge lets material leave and none
# enter. By t = 0.5 half of the pulse has left; the rest is compared against the
# analytical advected Gaussian, broadened by the numerical diffusion
# D_eff = |v| dx / 2 + v^2 dt / 2 of the upwind / backward-Euler scheme.
v = -0.5
center = 0.25
w = 0.05
t = 0.5

D_eff = 0.0016875
final_center = 0.0

[Tensors]
  [edges]
    type = Python
    expr = 'linspace(Scalar(0.0).sub_batch, Scalar(1.25).sub_batch, 201)'
  []
  [centers]
    type = Python
    expr = 'Scalar(0.5 * (edges.data[..., 1:] + edges.data[..., :-1]), sub_batch_ndim=1)'
  []
  [dx]
    type = Python
    expr = 'Scalar(edges.data[..., 1:] - edges.data[..., :-1], sub_batch_ndim=1)'
  []
  # Every edge except the rightmost one.
  [v_edge_val]
    type = Python
    expr = 'Scalar(torch.full_like(centers.data, ${v}), sub_batch_ndim=1)'
  []
  [ic]
    type = Python
    expr = 'Scalar(torch.exp(-0.5 * ((centers.data - ${center}) / ${w}) ** 2), sub_batch_ndim=1)'
  []
  [time]
    type = Python
    expr = 'linspace(Scalar(0.0).dynamic_batch, Scalar(${t}).dynamic_batch, 501)'
  []

  [result]
    type = Python
    expr = 'Scalar(${w} / math.sqrt(2 * ${D_eff} * ${t} + ${w} ** 2) * torch.exp(-0.5 * (centers.data - ${final_center}) ** 2 / (2 * ${D_eff} * ${t} + ${w} ** 2)), sub_batch_ndim=1)'
  []
[]

[Drivers]
  [driver]
    type = TransientDriver
    model = 'model'
    prescribed_time = 'time'
    ic_Scalar_names = 'concentration'
    ic_Scalar_values = 'ic'
  []
  [verification]
    type = Verification
    driver = 'driver'
    Scalar_names = 'output.concentration'
    Scalar_values = 'result'
    atol = 1e-2
    rtol = 1e-1
    time_steps = '500'
  []
[]

[EquationSystems]
  [eq_sys]
    type = NonlinearSystem
    model = 'implicit_rate'
    unknowns = 'concentration'
  []
[]

[Solvers]
  [newton]
    type = Newton
    linear_solver = 'lu'
  []
  [lu]
    type = DenseLU
  []
[]

[Models]
  [velocity]
    type = ScalarParameterToVariable
    from = 'v_edge_val'
    to = 'v_edge'
  []
  [left_bc]
    type = FiniteVolumeAppendBoundaryCondition
    input = 'concentration'
    bc_value = 0.0
    side = 'left'
  []
  [advective_flux]
    type = FiniteVolumeUpwindedAdvectiveFlux
    u = 'concentration_with_bc_left'
    v_edge = 'v_edge'
  []
  [right_bc]
    type = FiniteVolumeAppendBoundaryCondition
    input = 'flux'
    bc_value = 0.0
    side = 'right'
  []
  [flux_divergence]
    type = FiniteVolumeGradient
    u = 'flux_with_bc_right'
    dx = 'dx'
    grad_u = 'concentration_rate'
  []
  [integrate_u]
    type = ScalarBackwardEulerTimeIntegration
    variable = 'concentration'
  []
  [implicit_rate]
    type = ComposedModel
    models = 'velocity left_bc advective_flux right_bc flux_divergence integrate_u'
  []
  [predictor]
    type = ConstantExtrapolationPredictor
    unknowns_Scalar = 'concentration'
  []
  [model]
    type = ImplicitUpdate
    equation_system = 'eq_sys'
    solver = 'newton'
    predictor = 'predictor'
  []
[]
