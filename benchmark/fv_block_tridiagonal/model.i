# neml2
# 1D advection-diffusion-reaction of a Gaussian pulse on 240 cells, with a global
# unknown f that couples to the total (f - sum_i c_i / N = 0) and feeds back
# into every cell. The cells are a block_tridiagonal group (3 shared directions,
# banded Jacobian, block cyclic reduction); f is a dense group, eliminated by
# SchurComplement. Each of the ${nbatch} batch entries advects at its own speed.
# Smoke-tested by ctest at a small batch; benchmark/banded_sweep.py measures it
# against the dense layout across sizes.

[Settings]
  [example_batch_shape]
    concentration = '(2; 240)'
    concentration~1 = '(2; 240)'
  []
[]

[Tensors]
  [nbatch]
    type = Python
    expr = '${nbatch}'
  []
  [edges]
    type = Python
    expr = 'linspace(Scalar(0.0).sub_batch, Scalar(1.25).sub_batch, 241)'
  []
  [centers]
    type = Python
    expr = 'Scalar(0.5 * (edges.data[..., 1:] + edges.data[..., :-1]), sub_batch_ndim=1)'
  []
  [dx_centers]
    type = Python
    expr = 'Scalar(centers.data[..., 1:] - centers.data[..., :-1], sub_batch_ndim=1)'
  []
  [dx]
    type = Python
    expr = 'Scalar(edges.data[..., 1:] - edges.data[..., :-1], sub_batch_ndim=1)'
  []
  [D_const]
    type = Python
    expr = 'Scalar(torch.full_like(centers.data, 0.01), sub_batch_ndim=1)'
  []
  [v_const]
    type = Python
    expr = 'Scalar(torch.full_like(centers.data, 0.5), sub_batch_ndim=1)'
  []
  [ic]
    type = Python
    expr = '''
      Scalar(
          torch.exp(-0.5 * ((centers.data - 0.25) / 0.05) ** 2).expand(nbatch, -1).clone(),
          sub_batch_ndim=1,
      )
    '''
  []
  [f0]
    type = Python
    expr = 'Scalar(torch.zeros(nbatch, dtype=torch.float64))'
  []
  [times]
    type = Python
    expr = '''
      Scalar(
          torch.linspace(0.0, 1.0, 50, dtype=torch.float64).unsqueeze(-1)
          * torch.linspace(0.5, 1.5, nbatch, dtype=torch.float64)
      )
    '''
  []
[]

[Drivers]
  [driver]
    type = TransientDriver
    model = 'model'
    prescribed_time = 'times'
    ic_Scalar_names = 'concentration f'
    ic_Scalar_values = 'ic f0'
  []
[]

[EquationSystems]
  [eq_sys]
    type = NonlinearSystem
    model = 'implicit_rate'
    unknowns = 'concentration; f'
    residuals = 'concentration_residual; f_residual'
    structure = 'block_tridiagonal dense'
  []
[]

[Solvers]
  [newton]
    type = Newton
    linear_solver = 'schur'
  []
  [cells]
    type = BlockTridiagonal
  []
  [lu]
    type = DenseLU
  []
  [schur]
    type = SchurComplement
    primary_solver = 'cells'
    schur_solver = 'lu'
  []
[]

[Models]
  [diffusivity]
    type = LinearlyInterpolateToCellEdges
    cell_values = 'D_const'
    cell_centers = 'centers'
    cell_edges = 'edges'
    edge_values = 'D'
  []
  [advection_velocity]
    type = LinearlyInterpolateToCellEdges
    cell_values = 'v_const'
    cell_centers = 'centers'
    cell_edges = 'edges'
    edge_values = 'v_edge'
  []
  [diffusive_flux]
    type = FiniteVolumeGradient
    u = 'concentration'
    prefactor = 'D'
    dx = 'dx_centers'
  []
  [advective_flux]
    type = FiniteVolumeUpwindedAdvectiveFlux
    u = 'concentration'
    v_edge = 'v_edge'
  []
  [total_flux]
    type = ScalarLinearCombination
    from = 'grad_u flux'
    to = 'J'
    weights = '1 1'
  []
  [left_bc]
    type = FiniteVolumeAppendBoundaryCondition
    input = 'J'
    bc_value = 0.0
    side = 'left'
  []
  [right_bc]
    type = FiniteVolumeAppendBoundaryCondition
    input = 'J_with_bc_left'
    bc_value = 0.0
    side = 'right'
  []
  [flux_divergence]
    type = FiniteVolumeGradient
    u = 'J_with_bc_left_with_bc_right'
    dx = 'dx'
    grad_u = 'flux_div'
  []
  [rate_of_change]
    type = ScalarLinearCombination
    from = 'flux_div concentration f'
    to = 'concentration_rate'
    weights = '1 -0.1 0.01'
  []
  [integrate_u]
    type = ScalarBackwardEulerTimeIntegration
    variable = 'concentration'
  []
  [total]
    type = ScalarIntermediateSum
    from = 'concentration'
    to = 'c_total'
  []
  [f_residual]
    type = ScalarLinearCombination
    from = 'f c_total'
    to = 'f_residual'
    weights = '1 -0.004166666666666667'
  []
  [implicit_rate]
    type = ComposedModel
    models = 'diffusivity advection_velocity diffusive_flux advective_flux total_flux left_bc right_bc flux_divergence rate_of_change integrate_u total f_residual'
  []
  [predictor]
    type = ConstantExtrapolationPredictor
    unknowns_Scalar = 'concentration f'
  []
  [model]
    type = ImplicitUpdate
    equation_system = 'eq_sys'
    solver = 'newton'
    predictor = 'predictor'
  []
[]
