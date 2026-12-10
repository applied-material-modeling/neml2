# Assemble a Vec from three Scalar components: the inverse of VecComponents.
[Drivers]
  [unit]
    type = ModelUnitTest
    model = 'model'
    input_Scalar_names = 'a b c'
    input_Scalar_values = '1.5 -2.0 3.25'
    output_Vec_names = 'v'
    output_Vec_values = 'expected'
  []
[]

[Tensors]
  [expected]
    type = Python
    expr = 'Vec.fill(1.5, -2.0, 3.25)'
  []
[]

[Models]
  [model]
    type = VecFromComponents
    from = 'a b c'
    to = 'v'
  []
[]
