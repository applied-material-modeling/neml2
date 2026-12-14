# PrecipitateVolumeFraction with radius and cell_width promoted to model
# inputs, so the promoted-parameter derivative actions are exercised:
#   df/dR_i  = 4 pi R_i^2 n_i dR_i
#   df/ddR_i = 4/3 pi R_i^3 n_i
# Same values as PrecipitateVolumeFraction.i: f = 4/3 pi 1785.
[Drivers]
  [unit]
    type = ModelUnitTest
    model = 'model'
    input_Scalar_names = 'state/n state/R state/dR'
    input_Scalar_values = 'n R dR'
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
    radius = 'state/R'
    cell_width = 'state/dR'
    number_density = 'state/n'
    volume_fraction = 'state/f'
  []
[]
