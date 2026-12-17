# KWN population balance on a logarithmic radius grid with a prescribed growth
# rate v(R) = a + b / R and a constant nucleation rate J dumped into the
# smallest bin. The number density n is a density per unit radius, so the
# particle count is N = sum n dR and the volume fraction f = sum 4/3 pi R^3 n dR.
#
# Defaults: nucleation only (a = b = 0). The exact solution is n_0 = J t / dR_0
# in the smallest bin and zero elsewhere, so f = 4/3 pi R_0^3 J t; the
# [Verification] block checks both at the final step. The companion
# test_log_grid_conservation.py overrides the variables below to check that pure
# growth conserves N, that N = J t, and that f converges with refinement.
nb = 120
T = 2.0
nt = 51
J = 3.0
a = 0.0
b = 0.0
ic_amplitude = 0.0

[Tensors]
  [edges]
    type = Python
    expr = 'Scalar(torch.logspace(-3.0, 0.0, ${nb} + 1, dtype=torch.float64), sub_batch_ndim=1)'
  []
  [R]
    type = Python
    expr = 'Scalar(0.5 * (edges.data[..., :-1] + edges.data[..., 1:]), sub_batch_ndim=1)'
  []
  [dR]
    type = Python
    expr = 'Scalar(edges.data[..., 1:] - edges.data[..., :-1], sub_batch_ndim=1)'
  []
  [v_edge_val]
    type = Python
    expr = 'Scalar(${a} + ${b} / edges.data[..., 1:-1], sub_batch_ndim=1)'
  []
  # Lognormal particle count per bin (normalized to N = 1, times the
  # amplitude) converted to a density per unit radius.
  [ic]
    type = Python
    expr = 'Scalar(${ic_amplitude} * torch.exp(-0.5 * ((torch.log(R.data) - math.log(0.02)) / 0.15) ** 2) / torch.exp(-0.5 * ((torch.log(R.data) - math.log(0.02)) / 0.15) ** 2).sum() / dR.data, sub_batch_ndim=1)'
  []
  [time]
    type = Python
    expr = 'linspace(Scalar(0.0).dynamic_batch, Scalar(${T}).dynamic_batch, ${nt})'
  []
  [n_exact]
    type = Python
    expr = 'Scalar(torch.cat([torch.tensor([${J} * ${T}], dtype=torch.float64) / dR.data[:1], torch.zeros(${nb} - 1, dtype=torch.float64)]), sub_batch_ndim=1)'
  []
  [f_exact]
    type = Python
    expr = 'Scalar(4.0 / 3.0 * math.pi * R.data[0] ** 3 * ${J} * ${T})'
  []
[]

[Drivers]
  [driver]
    type = TransientDriver
    model = 'model'
    prescribed_time = 'time'
    ic_Scalar_names = 'n'
    ic_Scalar_values = 'ic'
  []
  [verification]
    type = Verification
    driver = 'driver'
    Scalar_names = 'output.n output.f'
    Scalar_values = 'n_exact f_exact'
    rtol = 1e-10
    atol = 1e-12
    time_steps = '50'
  []
[]

[EquationSystems]
  [eq_sys]
    type = NonlinearSystem
    model = 'implicit_rate'
    unknowns = 'n'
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
  [nucleation_rate]
    type = ScalarConstantParameter
    value = ${J}
    parameter = 'nucleation_rate'
  []
  [nucleation]
    type = DumpInSmallestBin
    magnitude = 'nucleation_rate'
    cell_centers = 'R'
    cell_width = 'dR'
    dumped_source = 'nucleation'
  []
  [advective_flux]
    type = FiniteVolumeUpwindedAdvectiveFlux
    u = 'n'
    v_edge = 'v_edge'
    flux = 'flux'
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
  [flux_divergence]
    type = FiniteVolumeGradient
    u = 'flux_with_bc_left_with_bc_right'
    dx = 'dR'
    grad_u = 'flux_div'
  []
  [rate]
    type = ScalarLinearCombination
    from = 'nucleation flux_div'
    to = 'n_rate'
    weights = '1 1'
  []
  [integrate_n]
    type = ScalarBackwardEulerTimeIntegration
    variable = 'n'
  []
  [implicit_rate]
    type = ComposedModel
    models = 'velocity nucleation_rate nucleation advective_flux left_bc right_bc flux_divergence rate integrate_n'
  []
  [predictor]
    type = ConstantExtrapolationPredictor
    unknowns_Scalar = 'n'
  []
  [update]
    type = ImplicitUpdate
    equation_system = 'eq_sys'
    solver = 'newton'
    predictor = 'predictor'
  []
  [volume_fraction]
    type = PrecipitateVolumeFraction
    number_density = 'n'
    radius = 'R'
    cell_width = 'dR'
    volume_fraction = 'f'
  []
  [model]
    type = ComposedModel
    models = 'update volume_fraction'
    additional_outputs = 'n'
  []
[]
