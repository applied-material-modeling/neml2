# DumpInSmallestBinBatchedWidth.i with cell_width stored as a parameter instead of
# promoted: the stored value must keep its sub-batch tag.
[Drivers]
  [unit]
    type = ModelUnitTest
    model = 'model'
    input_Scalar_names = 'state/mag'
    input_Scalar_values = 'mag'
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
    expr = 'Scalar(torch.tensor([0.5, 1.0, 2.0], dtype=torch.float64))'
  []
  [source]
    type = Python
    expr = 'Scalar(torch.tensor([[5.0, 0.0, 0.0], [2.5, 0.0, 0.0], [1.25, 0.0, 0.0]], dtype=torch.float64), sub_batch_ndim=1)'
  []
[]
[Models]
  [model]
    type = DumpInSmallestBin
    magnitude = 'state/mag'
    cell_centers = 'centers'
    cell_width = 'dx'
    dumped_source = 'state/source'
  []
[]
