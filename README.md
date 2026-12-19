# intel-oneapi-mkl-lite

A tiny ABI-compatible replacement for Intel oneAPI MKL, backed by OpenBLAS.

`python-pytorch` (Arch) hard-depends on `intel-oneapi-mkl`. That is 1.6 GiB of
files under `/opt/intel` plus `intel-oneapi-{common,openmp,tbb,tcm}` — for a
prebuilt binary that imports **203 symbols** from three shared libraries. This
package provides those same three sonames (plus `libmkl_rt.so.3`) from ~230 KiB
of C and lets OpenBLAS do the math it already does well.

`provides=('intel-oneapi-mkl')` so `python-pytorch`'s dependency is satisfied.
`conflicts=('intel-oneapi-mkl')` so both cannot be installed at once.

## What it provides

| soname | what it is |
|---|---|
| `libmkl_intel_lp64.so.3` | LP64 MKL ABI (int32 `MKL_INT`), all four dtypes |
| `libmkl_gnu_thread.so.3` | same; threaded through OpenBLAS/libgomp |
| `libmkl_core.so.3` | same; kernels delegated to OpenBLAS |
| `libmkl_rt.so.3` | same; alias for software that links the runtime dispatcher |

All four are the same object with different SONAMEs. All symbols are exported
from each, so it does not matter which one a caller ends up binding.

The 203 symbols `libtorch_cpu.so` imports from MKL break down as:

- **BLAS/LAPACK Fortran + CBLAS** (`dgemm_`, `dgesdd_`, `cblas_sgemm_batch`, …)
  — resolved straight out of `libopenblas.so.0` via `DT_NEEDED`.
- **MKL-only GEMM extras** — `cblas_sgemm_pack` / `_pack_get_size` /
  `cblas_sgemm_compute` (torch's `mkl::_mkl_linear`), `cblas_gemm_bf16bf16f32`,
  `cblas_gemm_f16f16f32`. Packed format is private to the shim; bf16/f16
  convert to float and call `cblas_sgemm`.
- **MKL runtime helpers** — `MKL_Somatcopy`/`Domatcopy`/`Domatcopy2`/
  `Somatadd`/`Domatadd` (torch's Unfold3d copies), `MKL_Get_Max_Threads`,
  `MKL_Set_Num_Threads_Local`, `MKL_Set_Dynamic`, `MKL_Get_Version_String`,
  `MKL_Verbose`.
- **DFTI** (FFT) — the full path `torch.fft` uses on this Arch build (no
  pocketfft in the binary). Descriptor API with strides/distances, batch,
  scale, real domain with conjugate-even half spectrum. FFT itself is radix-2
  plus Bluestein for non-powers-of-two; N-D is done axis by axis.
- **VML** — `vms*`/`vmd*` (mode arg) and `vs*`/`vd*` for acos, asin, atan,
  cos, erf, erfc, erfinv, exp, ln, log10, log2, sin, sqrt, tan, tanh, trunc.
  libm (erfinv is Newton on `erf`).
- **SpBLAS** — `mkl_sparse_{s,d,c,z}_{create_csr,create_bsr,export_csr,mv,mm,
  spmmd,trsm,trsv,add}`, `mkl_sparse_spmm`, `mkl_sparse_destroy`. CSR/BSR
  handles reference the caller's arrays like MKL; `spmm`/`add` results own
  their arrays and are freed by `mkl_sparse_destroy`.

## Compatibility notes

- **MKL enum renumbering.** oneAPI 2026.x moved `CblasAMatrix`/`CblasBMatrix`
  from 121/122 to 161/162 and `CblasPacked` from 114 to 151. The shim accepts
  both sets, because torch's binary has one set baked in.
- **Deprecated DFTI params.** torch was built against pre-2026.2 headers and
  still passes `DFTI_INPUT_*`/`DFTI_OUTPUT_*`. Those name the transform's
  input/output buffers, not the forward/backward domain, so the shim keeps
  them separate and resolves them per direction at execute time.
- **Transposed triangular solves.** `descr.mode` describes the stored matrix;
  with `operation=TRANSPOSE`/`CONJUGATE_TRANSPOSE` the triangle flips. The
  shim handles that.
- **OpenBLAS 0.3.34 `cblas_*gemm_batch` crashes** in this build (USE_OPENMP)
  inside `sgemm_batch_thread`, standalone, no torch involved. The shim
  overrides the four batch entry points with a plain loop over
  `cblas_sgemm`.

## Not provided (on purpose)

- MKL headers, `.pc` files, static archives, Fortran modulefiles, the linking
  tool. This is a **runtime** replacement for prebuilt binaries, LP64 only.
- BLACS, ScaLAPACK, FFTW wrappers, VML's complex/PDE functions, DFTI's
  cluster/distributed APIs.
- Speed. FFTs and sparse kernels are correctness-first implementations;
  dense GEMM is OpenBLAS and that is the hot path for most workloads.

## Build and test

```sh
make            # builds lib/libmkl_*.so.3
make test       # C ABI tests (pack, bf16/f16, omat, SpBLAS)
```

`test/test_torch.py` is a differential test: run it once against the real
`intel-oneapi-mkl` and once with `LD_LIBRARY_PATH` pointing at the shim, then
diff. It covers dense/batched GEMM (all dtypes), bf16/f16, `torch.fft`
(1-D/2-D, batched, real/complex, float32/float64, normalisation modes), all
VML unary ops, CSR/BSR sparse ops, and `torch.ops.mkl._mkl_linear`.

Package (Arch):

```sh
makepkg -si
```

## Swapping in

```sh
# uninstall the real oneAPI MKL first (and the intel-oneapi-* packages that
# were only pulled in by it)
pacman -Rns intel-oneapi-mkl intel-oneapi-openmp intel-oneapi-tbb \
            intel-oneapi-tcm intel-oneapi-common
makepkg -si
# verify
python3 -c "import torch; print(torch.randn(64,64) @ torch.randn(64,64).T)"
```

After the swap `/opt/intel` is gone and `python-pytorch` still works.

## License

GPL-3.0-or-later. See `LICENSE`.
