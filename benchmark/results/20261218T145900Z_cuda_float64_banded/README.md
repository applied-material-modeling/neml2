# Dense against `block_tridiagonal`, compiled, CUDA float64

`banded_sweep.csv` from

```bash
python -m benchmark.banded_sweep --device cuda --sites 60 120 240 480 960 2000 \
    --batch 1000 10000 --routes py-eager py-aoti cpp-aoti --repeat 3 --memory-fraction 0.7 \
    --output banded_sweep.csv
```

- Device: one NVIDIA RTX A5000 (24 GB) with the process capped at 70 % of its memory; the GPU
  was shared with another user's job during the run, so absolute times are noisy.
  Ratios and memory are less so.
- torch 2.12.1+cu126, float64; branch `block-tridiagonal` of NEML2.
- `py-eager`: the native system's build (`A()`, `b()`) and `SchurComplement` solve,
  one Newton iteration, detached.
- `py-aoti`: the compiled Jacobian (build) and solve graphs timed separately, one
  Newton iteration. `cpp-aoti`: the whole compiled model through
  `neml2.aoti.Model`, one step with its Newton iterations.
- Points with a status other than `ok` ran out of device memory (the AOTI shim
  logged `CUDA out of memory` for each).
