# neml2
# Diffusive growth with traction_smoothing = 1.0: the Macaulay bracket on Tn is
# replaced by Tn^2/(2 delta) below delta and Tn - delta/2 above (here the
# quadratic part: <Tn> = 0.125).  Same q as
# DiffusiveCavityGrowthRate.i (f* = 0.6633333333, q = 0.0342775221), so
# Vdot = 8 pi * 1e-6 * <Tn>_delta / q.
[Drivers]
  [unit]
    type = ModelUnitTest
    model = 'model'
    input_Scalar_names = 'normal_traction effective_cavity_fraction'
    input_Scalar_values = '0.5 0.6633333333'
    output_Scalar_names = 'cavity_volume_rate'
    output_Scalar_values = '0.0000916516849'
    value_abs_tol = 1e-10
    derivative_abs_tol = 1e-6
  []
[]

[Models]
  [model]
    type = DiffusiveCavityGrowthRate
    diffusivity = 1.0e-6
    traction_smoothing = 1.0
  []
[]
