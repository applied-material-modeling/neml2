# PrecipitateVolumeFraction with one uniform width per batch entry (a different
# grid per entry), with the batch size equal to the bin count:
#   f = 4/3 pi (1^3 * 10 + 2^3 * 20 + 3^3 * 30) dR = 4/3 pi 980 dR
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
    expr = "Scalar(torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64))"
  []
  [n]
    type = Python
    expr = "Scalar(torch.tensor([10.0, 20.0, 30.0], dtype=torch.float64), sub_batch_ndim=1)"
  []
  [f]
    type = Python
    expr = "Scalar(4.0 / 3.0 * torch.pi * 980.0 * torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64))"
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
