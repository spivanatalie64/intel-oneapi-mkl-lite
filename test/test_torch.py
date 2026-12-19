#!/usr/bin/env python3
"""Differential test for intel-oneapi-mkl-lite.

why: the shim has to behave like MKL from PyTorch's point of view. Run this
script twice -- once with the real intel-oneapi-mkl (no LD_LIBRARY_PATH) and
once with LD_LIBRARY_PATH pointing at the shim -- and diff the output. Any
line that differs between the two runs is a bug in the shim.

usage: python3 test_torch.py > out.txt
       LD_LIBRARY_PATH=/path/to/shim LD_BIND_NOW=1 python3 test_torch.py > out_shim.txt
"""
import sys
import torch

LINES = []


def rec(name, t):
    if isinstance(t, (tuple, list)):
        for i, x in enumerate(t):
            rec(f"{name}[{i}]", x)
        return
    t = t.contiguous()
    v = t.to(torch.complex128) if t.is_complex() else t.to(torch.float64)
    LINES.append(
        f"{name}: dtype={t.dtype} shape={tuple(t.shape)} "
        f"sum={v.sum().item():.10g} absmax={t.abs().max().item():.10g}"
    )


def main():
    torch.manual_seed(1234)
    print("mkl version:", torch.backends.mkl.version if hasattr(torch.backends.mkl, "version") else "?")

    # ---- dense GEMM: Fortran symbols (OpenBLAS) ----
    for dt in (torch.float32, torch.float64):
        a = torch.randn(33, 17, dtype=dt)
        b = torch.randn(17, 19, dtype=dt)
        rec(f"gemm_{dt}", a @ b)
        a2 = torch.randn(4, 33, 17, dtype=dt)
        b2 = torch.randn(4, 17, 19, dtype=dt)
        rec(f"bmm_{dt}", torch.bmm(a2, b2))
    for dt in (torch.complex64, torch.complex128):
        a = torch.randn(33, 17, dtype=dt)
        b = torch.randn(17, 19, dtype=dt)
        rec(f"gemm_{dt}", a @ b)
        a2 = torch.randn(4, 33, 17, dtype=dt)
        b2 = torch.randn(4, 17, 19, dtype=dt)
        rec(f"bmm_{dt}", torch.bmm(a2, b2))

    # ---- bf16 / f16 GEMM paths (cblas_gemm_bf16bf16f32 / f16f16f32) ----
    a = torch.randn(32, 24)
    b = torch.randn(24, 16)
    rec("gemm_bf16", torch.matmul(a.bfloat16(), b.bfloat16()))
    rec("gemm_f16", torch.matmul(a.half(), b.half()))

    # ---- FFT: DFTI ----
    x = torch.randn(128)
    rec("rfft_128", torch.fft.rfft(x))
    rec("irfft_128", torch.fft.irfft(torch.fft.rfft(x)))
    rec("fft_64", torch.fft.fft(torch.randn(64, dtype=torch.complex64)))
    rec("ifft_64", torch.fft.ifft(torch.fft.fft(torch.randn(64, dtype=torch.complex64))))
    # non powers of two -> Bluestein
    x100 = torch.randn(100)
    rec("rfft_100", torch.fft.rfft(x100))
    rec("irfft_100", torch.fft.irfft(torch.fft.rfft(x100)))
    z105 = torch.randn(105, dtype=torch.complex64)
    rec("fft_105", torch.fft.fft(z105))
    rec("ifft_105", torch.fft.ifft(torch.fft.fft(z105)))
    # float64
    xd = torch.randn(96, dtype=torch.float64)
    rec("rfft_f64", torch.fft.rfft(xd))
    rec("irfft_f64", torch.fft.irfft(torch.fft.rfft(xd)))
    rec("fft_f64", torch.fft.fft(torch.randn(90, dtype=torch.complex128)))
    # batch + multi-dim
    xb = torch.randn(3, 48, 50)
    rec("rfft_batch_lastdim", torch.fft.rfft(xb, dim=-1))
    rec("rfft2", torch.fft.rfft2(xb))
    rec("irfft2", torch.fft.irfft2(torch.fft.rfft2(xb)))
    rec("fft2_c", torch.fft.fft2(torch.randn(16, 24, dtype=torch.complex64)))
    rec("ifft2_c", torch.fft.ifft2(torch.fft.fft2(torch.randn(16, 24, dtype=torch.complex64))))
    # onesided=False
    rec("fft_of_real", torch.fft.fft(x))
    # normalization modes (forward/backward scale)
    rec("fft_norm_ortho", torch.fft.fft(torch.randn(32, dtype=torch.complex64), norm="ortho"))
    rec("irfft_norm_forward", torch.fft.irfft(torch.fft.rfft(x), norm="forward"))
    print("fft_ok")

    # ---- VML unary ops ----
    xs = torch.linspace(-0.95, 0.95, 4096)
    xp = torch.linspace(0.01, 4.0, 4096)
    for name in ("acos", "asin", "atan", "cos", "erf", "erfc", "erfinv", "sin", "sqrt", "tan", "tanh", "trunc"):
        src = xs if name in ("acos", "asin", "erfinv") else xp
        rec(f"vml_f32_{name}", getattr(torch, name)(src))
        rec(f"vml_f64_{name}", getattr(torch, name)(src.double()))
    for name in ("exp", "log", "log10", "log2"):
        rec(f"vml_f32_{name}", getattr(torch, name)(xp))
        rec(f"vml_f64_{name}", getattr(torch, name)(xp.double()))
    print("vml_ok")

    # ---- sparse CSR / BSR: SpBLAS ----
    base = torch.randn(8, 8)
    a_csr = base.tril().to_sparse_csr()
    x = torch.randn(8, 3)
    rec("csr_mm_dense", a_csr @ x)
    rec("csr_mm_csr_to_dense", (a_csr @ a_csr).to_dense())
    rec("csr_mv", a_csr @ torch.randn(8))
    rec("csr_add", (a_csr + a_csr).to_dense())
    rec("csr_mm_dense_f64", a_csr.double() @ x.double())
    rec("csr_mm_dense_c64", a_csr.to(torch.complex64) @ x.to(torch.complex64))
    a_bsr = torch.randn(12, 12).to_sparse_bsr(4)
    rec("bsr_mm_dense", a_bsr @ torch.randn(12, 2))
    a_csr2 = base.to_sparse_csr()
    rec("csr_mm_dense_square", a_csr2 @ x)
    print("sparse_ok")

    # ---- mkl::_mkl_linear / packed GEMM ----
    M, K, N = 7, 5, 8
    xw = torch.randn(M, K)
    w = torch.randn(N, K)
    packed = torch.ops.mkl._mkl_reorder_linear_weight(w, M)
    rec("mkl_linear", torch.ops.mkl._mkl_linear(xw, packed, w, None, M))
    bias = torch.randn(N)
    rec("mkl_linear_bias", torch.ops.mkl._mkl_linear(xw, packed, w, bias, M))
    print("mkl_linear_ok")

    # ---- threading knobs ----
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    rec("gemm_2threads", torch.randn(64, 64) @ torch.randn(64, 64))
    torch.set_num_threads(old)

    # ---- misc torch sanity ----
    rec("softmax", torch.softmax(torch.randn(16, 32), dim=-1))
    rec("layer_norm", torch.nn.functional.layer_norm(torch.randn(8, 32), (32,)))
    print("misc_ok")

    print("\n".join(LINES))
    print("ALL_DONE")


if __name__ == "__main__":
    sys.exit(main())
