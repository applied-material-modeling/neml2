# R, n and dR are per-bin Scalars with sub_batch_ndim=1 (3 size bins) on a
# non-uniform grid; the output f reduces across the bin axis to a
# sub_batch_ndim=0 Scalar:
#   f = 4/3 pi (1^3 * 10 * 0.5 + 2^3 * 20 * 1 + 3^3 * 30 * 2) = 4/3 pi 1785
[Drivers]
  [unit]
    type = ModelUnitTest
    model = 'model'
    input_Scalar_names = 'state/n'
    input_Scalar_values = 'n'
    output_Scalar_names = 'state/f'
    output_Scalar_values = 'f'
  []
[]

[Tensors]
  [R]
    type = Python
    expr = "Scalar(torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64), sub_batch_ndim=1)"
  []
  [dR]
    type = Python
    expr = "Scalar(torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64), sub_batch_ndim=1)"
  []
  [n]
    type = Python
    expr = "Scalar(torch.tensor([10.0, 20.0, 30.0], dtype=torch.float64), sub_batch_ndim=1)"
  []
  [f]
    type = Python
    expr = "Scalar(torch.tensor(7476.990515543707, dtype=torch.float64))"
  []
[]

[Models]
  [model]
    type = PrecipitateVolumeFraction
    radius = 'R'
    cell_width = 'dR'
    number_density = 'state/n'
    volume_fraction = 'state/f'
  []
[]
