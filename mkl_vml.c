/*
 * mkl_vml.c — the VML vector-math entry points libtorch_cpu.so imports.
 *
 * why: torch's at::vml template specialisations call MKL's vector math
 * for the common unary ops (acos, asin, atan, cos, erf, erfc, erfinv,
 * exp, ln, log10, log2, sin, sqrt, tan, tanh, trunc) instead of its own
 * vectorised loops when MKL is present. Plain elementwise libm is the
 * honest stand-in: same results to within float/double rounding.
 *
 * Two families exist in MKL: v?Op (no mode arg) and vm?Op (takes an
 * MKL_INT64 mode). torch only calls the vm* ones for float/double, but
 * we export both so anything else linking against MKL keeps working.
 */
#include "mkl_lite.h"

#include <math.h>
#include <stdint.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* why: libm has erf() but no inverse. Winitzki's approximation is good
 * to ~1e-4, then Newton on erf() converges quadratically — 6 iterations
 * gets full double precision, matching MKL's VML_HA mode. */
static double erfinv_d(double y) {
    if (isnan(y)) return y;
    if (y >= 1.0) return y == 1.0 ? INFINITY : NAN;
    if (y <= -1.0) return y == -1.0 ? -INFINITY : NAN;
    if (y == 0.0) return y;
    const double a = 0.147;
    double l = log(1.0 - y * y);
    double t1 = 2.0 / (M_PI * a) + l / 2.0;
    double disc = t1 * t1 - l / a;
    if (disc < 0.0) disc = 0.0;
    double x = sqrt(sqrt(disc) - t1);
    x = copysign(x, y);
    for (int it = 0; it < 6; it++) {
        double f = erf(x) - y;
        double fp = 2.0 / sqrt(M_PI) * exp(-x * x);
        if (fp == 0.0) break;
        double dx = f / fp;
        x -= dx;
        if (fabs(dx) <= 1e-16 * (1.0 + fabs(x))) break;
    }
    return x;
}

#define DEFINE_VML_PAIR(OPNAME, DEXPR, FEXPR)                                 \
    void vd##OPNAME(MKL_INT n, const double *a, double *y) {                  \
        for (MKL_INT i = 0; i < n; i++) {                                     \
            double x = a[i];                                                  \
            y[i] = (DEXPR);                                                   \
        }                                                                     \
    }                                                                         \
    void vmd##OPNAME(MKL_INT n, const double *a, double *y, MKL_INT64 mode) { \
        (void)mode;                                                           \
        vd##OPNAME(n, a, y);                                                  \
    }                                                                         \
    void vs##OPNAME(MKL_INT n, const float *a, float *y) {                    \
        for (MKL_INT i = 0; i < n; i++) {                                     \
            double x = (double)a[i];                                          \
            y[i] = (float)(FEXPR);                                            \
        }                                                                     \
    }                                                                         \
    void vms##OPNAME(MKL_INT n, const float *a, float *y, MKL_INT64 mode) {   \
        (void)mode;                                                           \
        vs##OPNAME(n, a, y);                                                  \
    }

DEFINE_VML_PAIR(Acos, acos(x), acos(x))
DEFINE_VML_PAIR(Asin, asin(x), asin(x))
DEFINE_VML_PAIR(Atan, atan(x), atan(x))
DEFINE_VML_PAIR(Cos, cos(x), cos(x))
DEFINE_VML_PAIR(Erf, erf(x), erf(x))
DEFINE_VML_PAIR(Erfc, erfc(x), erfc(x))
DEFINE_VML_PAIR(ErfInv, erfinv_d(x), erfinv_d(x))
DEFINE_VML_PAIR(Exp, exp(x), exp(x))
DEFINE_VML_PAIR(Ln, log(x), log(x))
DEFINE_VML_PAIR(Log10, log10(x), log10(x))
DEFINE_VML_PAIR(Log2, log2(x), log2(x))
DEFINE_VML_PAIR(Sin, sin(x), sin(x))
DEFINE_VML_PAIR(Sqrt, sqrt(x), sqrt(x))
DEFINE_VML_PAIR(Tan, tan(x), tan(x))
DEFINE_VML_PAIR(Tanh, tanh(x), tanh(x))
DEFINE_VML_PAIR(Trunc, trunc(x), trunc(x))
