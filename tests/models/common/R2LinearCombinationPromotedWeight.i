# A weight promoted to a runtime input: C = w * A + 2 * B, so dC/dw = A. The driver checks the
# pushforward against an autograd oracle, so a weight that moves the value while contributing
# nothing to the tangent fails.
[Drivers]
  [unit]
    type = ModelUnitTest
    model = 'model'
    input_R2_names = 'A B'
    input_R2_values = 'foo bar'
    input_Scalar_names = 'w'
    input_Scalar_values = 'w0'
    output_R2_names = 'C'
    output_R2_values = 'baz'
  []
[]

[Tensors]
  [foo]
    type = Python
    expr = 'R2.fill(1, 2, 3, 4, 5, 6, 7, 8, 9)'
  []
  [bar]
    type = Python
    expr = 'R2.fill(9, 8, 7, 6, 5, 4, 3, 2, 1)'
  []
  [w0]
    type = Python
    expr = 'Scalar(0.5)'
  []
  [baz]
    type = Python
    expr = 'R2.fill(18.5, 17, 15.5, 14, 12.5, 11, 9.5, 8, 6.5)'
  []
[]

[Models]
  [model]
    type = R2LinearCombination
    from = 'A B'
    to = 'C'
    weights = 'w 2'
  []
[]
