# Dense against `block_tridiagonal`, CPU float64

`banded_sweep.csv` from

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m benchmark.banded_sweep --device cpu \
    --sites 60 120 240 480 --batch 1000 --routes py-eager py-aoti cpp-aoti --repeat 3 \
    --output banded_sweep.csv
```

- Intel(R) Xeon(R) Gold 6346 CPU @ 3.10GHz, one thread; torch 2.12.1+cu126, float64; branch `block-tridiagonal` of NEML2.
- Routes as in the CUDA results next to this folder. Memory is not measured on CPU.
