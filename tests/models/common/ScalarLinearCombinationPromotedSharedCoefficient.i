# A weight and the offset promoted to the same runtime input: c = w * a + 2 * b + w, so
# dc/dw = a + 1 (the shared input's tangent sums both contributions).
[Drivers]
  [unit]
    type = ModelUnitTest
    model = 'model'
    input_Scalar_names = 'a b w'
    input_Scalar_values = 'a0 b0 w0'
    output_Scalar_names = 'c'
    output_Scalar_values = 'c0'
  []
[]

[Tensors]
  [a0]
    type = Python
    expr = 'Scalar(1.5)'
  []
  [b0]
    type = Python
    expr = 'Scalar(-4.0)'
  []
  [w0]
    type = Python
    expr = 'Scalar(3.0)'
  []
  [c0]
    type = Python
    expr = 'Scalar(-0.5)'
  []
[]

[Models]
  [model]
    type = ScalarLinearCombination
    from = 'a b'
    to = 'c'
    weights = 'w 2'
    offset = 'w'
  []
[]
