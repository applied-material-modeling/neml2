# neml2
# 3D interface: two tangential sliding components, magnitude = Euclidean norm.
# edot = sqrt(3^2 + (-4)^2) / 0.5 = 10
[Drivers]
  [unit]
    type = ModelUnitTest
    model = 'model'
    input_Scalar_names = 'rate_1 rate_2'
    input_Scalar_values = '3.0 -4.0'
    output_Scalar_names = 'strain_rate'
    output_Scalar_values = '10.0'
    value_abs_tol = 1e-12
  []
[]

[Models]
  [model]
    type = SlidingDrivenStrainRate
    viscous_sliding_rate = 'rate_1 rate_2'
    length_scale = 0.5
  []
[]
