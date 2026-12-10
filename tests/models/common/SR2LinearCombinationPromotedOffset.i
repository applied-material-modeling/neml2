# The offset promoted to a runtime input: C = A + 2 * B + b, with the Scalar b added to every
# component, so dC/db is all ones. The driver checks the pushforward against an autograd oracle,
# so an offset that moves the value while contributing nothing to the tangent fails.
[Drivers]
  [unit]
    type = ModelUnitTest
    model = 'model'
    input_SR2_names = 'A B'
    input_SR2_values = 'foo bar'
    input_Scalar_names = 'b'
    input_Scalar_values = 'b0'
    output_SR2_names = 'C'
    output_SR2_values = 'baz'
  []
[]

[Tensors]
  [foo]
    type = Python
    expr = 'SR2.fill(1, 2, 3, 4, 5, 6)'
  []
  [bar]
    type = Python
    expr = 'SR2.fill(6, 5, 4, 3, 2, 1)'
  []
  [b0]
    type = Python
    expr = 'Scalar(0.5)'
  []
  [baz]
    type = Python
    expr = 'SR2.fill(13, 12, 11, 10, 9, 8) + Scalar(0.5)'
  []
[]

[Models]
  [model]
    type = SR2LinearCombination
    from = 'A B'
    to = 'C'
    weights = '1 2'
    offset = 'b'
  []
[]
