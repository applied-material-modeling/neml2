# DumpInSmallestBin with cell_width promoted to a model input, so the width
# derivative is exercised: d src_0 / d dx_0 = -mag / dx_0^2, zero for the other
# cells and widths. Source = 2.5 / 0.5 in the first cell.
[Drivers]
  [unit]
    type = ModelUnitTest
    model = 'model'
    input_Scalar_names = 'state/mag state/dx'
    input_Scalar_values = 'mag dx'
    output_Scalar_names = 'state/source'
    output_Scalar_values = 'source'
  []
[]

[Tensors]
  [mag]
    type = Python
    expr = 'Scalar(torch.tensor(2.5, dtype=torch.float64))'
  []
  [centers]
    type = Python
    expr = 'Scalar(torch.tensor([0.1, 0.5, 1.0], dtype=torch.float64), sub_batch_ndim=1)'
  []
  [dx]
    type = Python
    expr = 'Scalar(torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64), sub_batch_ndim=1)'
  []
  [source]
    type = Python
    expr = 'Scalar(torch.tensor([5.0, 0.0, 0.0], dtype=torch.float64), sub_batch_ndim=1)'
  []
[]

[Models]
  [model]
    type = DumpInSmallestBin
    magnitude = 'state/mag'
    cell_centers = 'centers'
    cell_width = 'state/dx'
    dumped_source = 'state/source'
  []
[]
