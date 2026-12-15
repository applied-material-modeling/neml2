# PrecipitateVolumeFractionBatchedWidth.i with cell_width stored as a parameter instead of
# promoted: the stored value must keep its sub-batch tag.
[Drivers]
  [unit]
    type = ModelUnitTest
    model = 'model'
    input_Scalar_names = 'state/n state/R'
    input_Scalar_values = 'n R'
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
    cell_width = 'dR'
    number_density = 'state/n'
    volume_fraction = 'state/f'
  []
[]
