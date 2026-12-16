# DumpInSmallestBin with cell_centers promoted as well. Only the number of cells
# is read from them, so their derivative is zero.
[Drivers]
  [unit]
    type = ModelUnitTest
    model = 'model'
    input_Scalar_names = 'state/mag state/centers state/dx'
    input_Scalar_values = 'mag centers dx'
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
    cell_centers = 'state/centers'
    cell_width = 'state/dx'
    dumped_source = 'state/source'
  []
[]
