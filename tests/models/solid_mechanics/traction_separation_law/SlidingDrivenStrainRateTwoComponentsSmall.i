# neml2
# Very slow sliding (long creep tests): the norm has no regularization floor, so
# edot = sqrt((3e-12)^2 + (4e-12)^2) / 0.5 = 1e-11 exactly.
[Drivers]
  [unit]
    type = ModelUnitTest
    model = 'model'
    input_Scalar_names = 'rate_1 rate_2'
    input_Scalar_values = '3e-12 4e-12'
    output_Scalar_names = 'strain_rate'
    output_Scalar_values = '1e-11'
    value_abs_tol = 1e-24
    value_rel_tol = 1e-12
  []
[]

[Models]
  [model]
    type = SlidingDrivenStrainRate
    viscous_sliding_rate = 'rate_1 rate_2'
    length_scale = 0.5
  []
[]
