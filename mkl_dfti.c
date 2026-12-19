/*
 * mkl_dfti.c — the MKL DFTI surface libtorch_cpu.so imports.
 *
 * why: on this Arch build torch.fft is NOT pocketfft — libtorch_cpu.so has
 * no pocketfft symbols and a page of Dfti* imports, so every CPU FFT
 * (rfft/irfft/fft/ifft, dims, batches) goes through DFTI. This is a real
 * implementation, not a stub: descriptor + strides/distances + batch +
 * scale + real<->complex conjugate-even half spectrum, with a radix-2
 * FFT for powers of two and Bluestein for everything else. N-D is done
 * axis by axis.
 *
 * Conventions match Intel: forward transform has the negative exponent,
 * backward the positive one, DFTI_FORWARD_SCALE multiplies the forward
 * result and DFTI_BACKWARD_SCALE the backward result. For real domains
 * the backward-domain (complex) last dimension is N/2+1.
 */
#include "mkl_lite.h"

#include <complex.h>
#include <math.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

struct DFTI_DESCRIPTOR {
    int precision; /* DFTI_SINGLE / DFTI_DOUBLE */
    int domain;    /* DFTI_COMPLEX / DFTI_REAL */
    int ndim;
    MKL_LONG *dims; /* forward-domain lengths */
    int ntransforms;
    int placement;
    int cce_storage;
    double fscale, bscale;
    /* strides arrays are ndim+1 long: [0] = offset, [1..] = per-axis strides */
    MKL_LONG *fwd_strides, *bwd_strides;
    MKL_LONG fwd_dist, bwd_dist;
    int have_fwd_strides, have_bwd_strides;
    int have_fwd_dist, have_bwd_dist;
    /* why: the deprecated DFTI_INPUT_ and DFTI_OUTPUT_ params name the
     * transform's input/output buffers, not the forward/backward domain.
     * PyTorch's build still passes them, so they cannot be resolved to
     * fwd/bwd until we know the direction at execute time. */
    MKL_LONG *legacy_in_strides, *legacy_out_strides;
    MKL_LONG legacy_in_dist, legacy_out_dist;
    int have_legacy_in_strides, have_legacy_out_strides;
    int have_legacy_in_dist, have_legacy_out_dist;
    int committed;
};

typedef struct DFTI_DESCRIPTOR DFTI_DESCRIPTOR;

/* ---- tiny FFT ---- */

static int64_t next_pow2(int64_t v) {
    int64_t m = 1;
    while (m < v) m <<= 1;
    return m;
}

/* in-place radix-2, no scaling. inverse=0: e^{-2pi i jk/n}, inverse=1: e^{+...} */
static void fft_radix2(double _Complex *a, int64_t n, int inverse) {
    for (int64_t i = 1, j = 0; i < n; i++) {
        int64_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            double _Complex t = a[i];
            a[i] = a[j];
            a[j] = t;
        }
    }
    for (int64_t len = 2; len <= n; len <<= 1) {
        double ang = (inverse ? 2.0 : -2.0) * M_PI / (double)len;
        double _Complex wlen = cos(ang) + sin(ang) * I;
        for (int64_t i = 0; i < n; i += len) {
            double _Complex w = 1.0;
            for (int64_t j = 0; j < len / 2; j++) {
                double _Complex u = a[i + j];
                double _Complex v = a[i + j + len / 2] * w;
                a[i + j] = u + v;
                a[i + j + len / 2] = u - v;
                w *= wlen;
            }
        }
    }
}

/* why Bluestein: MKL handles every length, and torch.fft sizes are not
 * always powers of two. Bluestein turns a length-n DFT into a
 * power-of-two convolution, so radix-2 covers any n in O(n log n). */
static void fft_bluestein(double _Complex *a, int64_t n, int inverse) {
    int64_t m = next_pow2(2 * n - 1);
    double _Complex *pa = calloc((size_t)m, sizeof(double _Complex));
    double _Complex *pb = calloc((size_t)m, sizeof(double _Complex));
    double _Complex *chirp = malloc((size_t)n * sizeof(double _Complex));
    if (!pa || !pb || !chirp) {
        free(pa);
        free(pb);
        free(chirp);
        return;
    }
    double sign = inverse ? 1.0 : -1.0;
    for (int64_t k = 0; k < n; k++) {
        int64_t kk = (k * k) % (2 * n);
        double ang = sign * M_PI * (double)kk / (double)n;
        chirp[k] = cos(ang) + sin(ang) * I;
    }
    for (int64_t k = 0; k < n; k++) {
        pa[k] = a[k] * chirp[k];
        pb[k] = conj(chirp[k]);
        if (k) pb[m - k] = conj(chirp[k]);
    }
    fft_radix2(pa, m, 0);
    fft_radix2(pb, m, 0);
    for (int64_t i = 0; i < m; i++) pa[i] *= pb[i];
    fft_radix2(pa, m, 1);
    double inv_m = 1.0 / (double)m;
    for (int64_t k = 0; k < n; k++) a[k] = pa[k] * inv_m * chirp[k];
    free(pa);
    free(pb);
    free(chirp);
}

static void fft_1d(double _Complex *a, int64_t n, int inverse) {
    if (n <= 1) return;
    if ((n & (n - 1)) == 0)
        fft_radix2(a, n, inverse);
    else
        fft_bluestein(a, n, inverse);
}

/* in-place N-D transform, dense row-major buffer */
static void fft_md(double _Complex *buf, const MKL_LONG *dims, int ndim, int inverse) {
    int64_t maxdim = 1;
    for (int k = 0; k < ndim; k++)
        if (dims[k] > maxdim) maxdim = dims[k];
    double _Complex *line = malloc((size_t)maxdim * sizeof(double _Complex));
    if (!line) return;
    for (int axis = 0; axis < ndim; axis++) {
        int64_t d = dims[axis];
        if (d <= 1) continue;
        int64_t stride = 1;
        for (int k = axis + 1; k < ndim; k++) stride *= dims[k];
        int64_t outer = 1;
        for (int k = 0; k < axis; k++) outer *= dims[k];
        for (int64_t o = 0; o < outer; o++) {
            int64_t base = o * d * stride;
            for (int64_t s = 0; s < stride; s++) {
                for (int64_t i = 0; i < d; i++)
                    line[i] = buf[base + i * stride + s];
                fft_1d(line, d, inverse);
                for (int64_t i = 0; i < d; i++)
                    buf[base + i * stride + s] = line[i];
            }
        }
    }
    free(line);
}

/* ---- element read/write ---- */

static double _Complex rd_cplx(const void *base, int64_t idx, int prec) {
    if (prec == DFTI_SINGLE) {
        const MKL_Complex8 *p = (const MKL_Complex8 *)base;
        return (double)p[idx].real + (double)p[idx].imag * I;
    }
    const MKL_Complex16 *p = (const MKL_Complex16 *)base;
    return p[idx].real + p[idx].imag * I;
}

static void wr_cplx(void *base, int64_t idx, int prec, double _Complex v) {
    if (prec == DFTI_SINGLE) {
        MKL_Complex8 *p = (MKL_Complex8 *)base;
        p[idx].real = (float)creal(v);
        p[idx].imag = (float)cimag(v);
    } else {
        MKL_Complex16 *p = (MKL_Complex16 *)base;
        p[idx].real = creal(v);
        p[idx].imag = cimag(v);
    }
}

static double rd_real(const void *base, int64_t idx, int prec) {
    if (prec == DFTI_SINGLE) return (double)((const float *)base)[idx];
    return ((const double *)base)[idx];
}

static void wr_real(void *base, int64_t idx, int prec, double v) {
    if (prec == DFTI_SINGLE)
        ((float *)base)[idx] = (float)v;
    else
        ((double *)base)[idx] = v;
}

/* dense row-major strides for dims[0..n-1] */
static void dense_strides(const MKL_LONG *dims, int n, MKL_LONG *out) {
    MKL_LONG acc = 1;
    for (int k = n - 1; k >= 0; k--) {
        out[k] = acc;
        acc *= dims[k];
    }
}

/* ---- descriptor plumbing ---- */

static void desc_free_arrays(DFTI_DESCRIPTOR *d) {
    if (!d) return;
    free(d->dims);
    free(d->fwd_strides);
    free(d->bwd_strides);
    free(d->legacy_in_strides);
    free(d->legacy_out_strides);
    d->dims = d->fwd_strides = d->bwd_strides = NULL;
    d->legacy_in_strides = d->legacy_out_strides = NULL;
}

static DFTI_DESCRIPTOR *desc_new(int precision, int domain, int ndim, const MKL_LONG *dims) {
    if (ndim < 1) return NULL;
    DFTI_DESCRIPTOR *d = calloc(1, sizeof(*d));
    if (!d) return NULL;
    d->precision = precision;
    d->domain = domain;
    d->ndim = ndim;
    d->dims = malloc((size_t)ndim * sizeof(MKL_LONG));
    d->fwd_strides = calloc((size_t)ndim + 1, sizeof(MKL_LONG));
    d->bwd_strides = calloc((size_t)ndim + 1, sizeof(MKL_LONG));
    d->legacy_in_strides = calloc((size_t)ndim + 1, sizeof(MKL_LONG));
    d->legacy_out_strides = calloc((size_t)ndim + 1, sizeof(MKL_LONG));
    if (!d->dims || !d->fwd_strides || !d->bwd_strides ||
        !d->legacy_in_strides || !d->legacy_out_strides) {
        desc_free_arrays(d);
        free(d);
        return NULL;
    }
    for (int k = 0; k < ndim; k++) {
        if (dims[k] <= 0) {
            desc_free_arrays(d);
            free(d);
            return NULL;
        }
        d->dims[k] = dims[k];
    }
    d->ntransforms = 1;
    d->placement = DFTI_INPLACE;
    d->cce_storage = DFTI_CCE_FORMAT;
    d->fscale = 1.0;
    d->bscale = 1.0;
    return d;
}

MKL_LONG DftiCreateDescriptor_s_1d(DFTI_DESCRIPTOR_HANDLE *h, int domain, ...) {
    if (!h) return DFTI_INVALID_CONFIGURATION;
    va_list ap;
    va_start(ap, domain);
    MKL_LONG len = va_arg(ap, MKL_LONG);
    va_end(ap);
    DFTI_DESCRIPTOR *d = desc_new(DFTI_SINGLE, domain, 1, &len);
    if (!d) return DFTI_INVALID_CONFIGURATION;
    *h = d;
    return DFTI_NO_ERROR;
}

MKL_LONG DftiCreateDescriptor_d_1d(DFTI_DESCRIPTOR_HANDLE *h, int domain, ...) {
    if (!h) return DFTI_INVALID_CONFIGURATION;
    va_list ap;
    va_start(ap, domain);
    MKL_LONG len = va_arg(ap, MKL_LONG);
    va_end(ap);
    DFTI_DESCRIPTOR *d = desc_new(DFTI_DOUBLE, domain, 1, &len);
    if (!d) return DFTI_INVALID_CONFIGURATION;
    *h = d;
    return DFTI_NO_ERROR;
}

MKL_LONG DftiCreateDescriptor_s_md(DFTI_DESCRIPTOR_HANDLE *h, int domain, MKL_LONG many, ...) {
    if (!h) return DFTI_INVALID_CONFIGURATION;
    va_list ap;
    va_start(ap, many);
    const MKL_LONG *sizes = va_arg(ap, const MKL_LONG *);
    va_end(ap);
    if (!sizes) return DFTI_INVALID_CONFIGURATION;
    DFTI_DESCRIPTOR *d = desc_new(DFTI_SINGLE, domain, (int)many, sizes);
    if (!d) return DFTI_INVALID_CONFIGURATION;
    *h = d;
    return DFTI_NO_ERROR;
}

MKL_LONG DftiCreateDescriptor_d_md(DFTI_DESCRIPTOR_HANDLE *h, int domain, MKL_LONG many, ...) {
    if (!h) return DFTI_INVALID_CONFIGURATION;
    va_list ap;
    va_start(ap, many);
    const MKL_LONG *sizes = va_arg(ap, const MKL_LONG *);
    va_end(ap);
    if (!sizes) return DFTI_INVALID_CONFIGURATION;
    DFTI_DESCRIPTOR *d = desc_new(DFTI_DOUBLE, domain, (int)many, sizes);
    if (!d) return DFTI_INVALID_CONFIGURATION;
    *h = d;
    return DFTI_NO_ERROR;
}

/* why this switch instead of reading a fixed type: DftiSetValue is a
 * varargs API and each parameter has its own argument width. Reading an
 * int as a long would grab garbage; dispatches on the parameter. */
MKL_LONG DftiSetValue(DFTI_DESCRIPTOR_HANDLE h, int param, ...) {
    DFTI_DESCRIPTOR *d = h;
    if (!d) return DFTI_BAD_DESCRIPTOR;
    va_list ap;
    va_start(ap, param);
    MKL_LONG ret = DFTI_NO_ERROR;
    switch (param) {
    case DFTI_FORWARD_SCALE:
        d->fscale = va_arg(ap, double);
        break;
    case DFTI_BACKWARD_SCALE:
        d->bscale = va_arg(ap, double);
        break;
    case DFTI_NUMBER_OF_TRANSFORMS:
        d->ntransforms = (int)va_arg(ap, MKL_LONG);
        break;
    case DFTI_PLACEMENT:
        d->placement = va_arg(ap, int);
        break;
    case DFTI_CONJUGATE_EVEN_STORAGE:
        d->cce_storage = va_arg(ap, int);
        break;
    case DFTI_FWD_DISTANCE:
        d->fwd_dist = va_arg(ap, MKL_LONG);
        d->have_fwd_dist = 1;
        break;
    case DFTI_BWD_DISTANCE:
        d->bwd_dist = va_arg(ap, MKL_LONG);
        d->have_bwd_dist = 1;
        break;
    case DFTI_INPUT_DISTANCE:
        d->legacy_in_dist = va_arg(ap, MKL_LONG);
        d->have_legacy_in_dist = 1;
        break;
    case DFTI_OUTPUT_DISTANCE:
        d->legacy_out_dist = va_arg(ap, MKL_LONG);
        d->have_legacy_out_dist = 1;
        break;
    case DFTI_FWD_STRIDES: {
        const MKL_LONG *p = va_arg(ap, const MKL_LONG *);
        if (!p) {
            ret = DFTI_INVALID_CONFIGURATION;
            break;
        }
        for (int k = 0; k <= d->ndim; k++) d->fwd_strides[k] = p[k];
        d->have_fwd_strides = 1;
        break;
    }
    case DFTI_BWD_STRIDES: {
        const MKL_LONG *p = va_arg(ap, const MKL_LONG *);
        if (!p) {
            ret = DFTI_INVALID_CONFIGURATION;
            break;
        }
        for (int k = 0; k <= d->ndim; k++) d->bwd_strides[k] = p[k];
        d->have_bwd_strides = 1;
        break;
    }
    case DFTI_INPUT_STRIDES: {
        const MKL_LONG *p = va_arg(ap, const MKL_LONG *);
        if (!p) {
            ret = DFTI_INVALID_CONFIGURATION;
            break;
        }
        for (int k = 0; k <= d->ndim; k++) d->legacy_in_strides[k] = p[k];
        d->have_legacy_in_strides = 1;
        break;
    }
    case DFTI_OUTPUT_STRIDES: {
        const MKL_LONG *p = va_arg(ap, const MKL_LONG *);
        if (!p) {
            ret = DFTI_INVALID_CONFIGURATION;
            break;
        }
        for (int k = 0; k <= d->ndim; k++) d->legacy_out_strides[k] = p[k];
        d->have_legacy_out_strides = 1;
        break;
    }
    case DFTI_FORWARD_DOMAIN:
        d->domain = va_arg(ap, int);
        break;
    case DFTI_ORDERING:
    case DFTI_WORKSPACE:
    case DFTI_TRANSPOSE:
    case DFTI_DESTROY_INPUT:
    case DFTI_COMPLEX_STORAGE:
    case DFTI_REAL_STORAGE:
        (void)va_arg(ap, int); /* accepted and ignored */
        break;
    default:
        ret = DFTI_INVALID_CONFIGURATION;
        break;
    }
    va_end(ap);
    return ret;
}

/* fill any stride/distance the caller did not set with dense defaults */
MKL_LONG DftiCommitDescriptor(DFTI_DESCRIPTOR_HANDLE h) {
    DFTI_DESCRIPTOR *d = h;
    if (!d) return DFTI_BAD_DESCRIPTOR;
    int nd = d->ndim;
    MKL_LONG *tmp = malloc((size_t)nd * sizeof(MKL_LONG));
    if (!tmp) return DFTI_MEMORY_ERROR;
    /* forward domain dims: complex -> dims; real -> dims (real lengths) */
    dense_strides(d->dims, nd, tmp);
    if (!d->have_fwd_strides) {
        d->fwd_strides[0] = 0;
        for (int k = 0; k < nd; k++) d->fwd_strides[1 + k] = tmp[k];
    }
    /* backward domain: complex -> dims; real -> dims with last = n/2+1 */
    MKL_LONG *bdims = d->dims;
    MKL_LONG *scratch = NULL;
    if (d->domain == DFTI_REAL) {
        scratch = malloc((size_t)nd * sizeof(MKL_LONG));
        if (!scratch) {
            free(tmp);
            return DFTI_MEMORY_ERROR;
        }
        memcpy(scratch, d->dims, (size_t)nd * sizeof(MKL_LONG));
        scratch[nd - 1] = d->dims[nd - 1] / 2 + 1;
        bdims = scratch;
    }
    dense_strides(bdims, nd, tmp);
    if (!d->have_bwd_strides) {
        d->bwd_strides[0] = 0;
        for (int k = 0; k < nd; k++) d->bwd_strides[1 + k] = tmp[k];
    }
    if (!d->have_fwd_dist) {
        MKL_LONG n = 1;
        for (int k = 0; k < nd; k++) n *= d->dims[k];
        d->fwd_dist = n;
    }
    if (!d->have_bwd_dist) {
        MKL_LONG n = 1;
        for (int k = 0; k < nd; k++) n *= bdims[k];
        d->bwd_dist = n;
    }
    free(scratch);
    free(tmp);
    d->committed = 1;
    return DFTI_NO_ERROR;
}

MKL_LONG DftiFreeDescriptor(DFTI_DESCRIPTOR_HANDLE *h) {
    if (!h) return DFTI_BAD_DESCRIPTOR;
    DFTI_DESCRIPTOR *d = *h;
    if (!d) return DFTI_NO_ERROR;
    desc_free_arrays(d);
    free(d);
    *h = NULL;
    return DFTI_NO_ERROR;
}

MKL_LONG DftiErrorClass(MKL_LONG status, MKL_LONG cls) {
    return (status == cls) ? 1 : 0;
}

char *DftiErrorMessage(MKL_LONG status) {
    switch (status) {
    case DFTI_NO_ERROR:
        return "DFT: no error";
    case DFTI_MEMORY_ERROR:
        return "DFT: memory error";
    case DFTI_INVALID_CONFIGURATION:
        return "DFT: invalid configuration parameters values";
    case DFTI_INCONSISTENT_CONFIGURATION:
        return "DFT: inconsistent configuration parameters values";
    case DFTI_MULTITHREADED_ERROR:
        return "DFT: multithreaded error";
    case DFTI_BAD_DESCRIPTOR:
        return "DFT: invalid descriptor";
    case DFTI_UNIMPLEMENTED:
        return "DFT: operation is not implemented";
    case DFTI_MKL_INTERNAL_ERROR:
        return "DFT: internal error";
    default:
        return "DFT: unknown error (intel-oneapi-mkl-lite)";
    }
}

/* ---- execution ---- */

static MKL_LONG dfti_execute(DFTI_DESCRIPTOR *d, int forward, const void *in, void *out) {
    if (!d) return DFTI_BAD_DESCRIPTOR;
    if (!d->committed) return DFTI_INVALID_CONFIGURATION;
    int nd = d->ndim;
    int64_t N = 1;
    for (int k = 0; k < nd; k++) N *= d->dims[k];
    if (N == 0) return DFTI_NO_ERROR;

    /* legacy INPUT/OUTPUT params win when present: they describe the
     * actual buffers, which for backward maps to bwd/fwd domain */
    const MKL_LONG *in_strides;
    const MKL_LONG *out_strides;
    if (d->have_legacy_in_strides)
        in_strides = d->legacy_in_strides;
    else
        in_strides = forward ? d->fwd_strides : d->bwd_strides;
    if (d->have_legacy_out_strides)
        out_strides = d->legacy_out_strides;
    else
        out_strides = forward ? d->bwd_strides : d->fwd_strides;
    int64_t in_dist = d->have_legacy_in_dist
                          ? d->legacy_in_dist
                          : (forward ? d->fwd_dist : d->bwd_dist);
    int64_t out_dist = d->have_legacy_out_dist
                           ? d->legacy_out_dist
                           : (forward ? d->bwd_dist : d->fwd_dist);
    int real_forward = (d->domain == DFTI_REAL && forward);
    int64_t last = d->dims[nd - 1];
    int64_t half = last / 2 + 1;

    MKL_LONG *dstride = malloc((size_t)nd * sizeof(MKL_LONG));
    double _Complex *buf = malloc((size_t)N * sizeof(double _Complex));
    if (!dstride || !buf) {
        free(dstride);
        free(buf);
        return DFTI_MEMORY_ERROR;
    }
    dense_strides(d->dims, nd, dstride);

    for (int t = 0; t < d->ntransforms; t++) {
        if (d->domain == DFTI_COMPLEX) {
            /* complex in, complex out, same dims */
            for (int64_t lin = 0; lin < N; lin++) {
                int64_t tmp = lin, idx = in_strides[0];
                for (int k = nd - 1; k >= 0; k--) {
                    int64_t c = tmp % d->dims[k];
                    tmp /= d->dims[k];
                    idx += c * in_strides[1 + k];
                }
                buf[lin] = rd_cplx(in, (int64_t)t * in_dist + idx, d->precision);
            }
            fft_md(buf, d->dims, nd, !forward);
            double scale = forward ? d->fscale : d->bscale;
            for (int64_t i = 0; i < N; i++) buf[i] *= scale;
            for (int64_t lin = 0; lin < N; lin++) {
                int64_t tmp = lin, idx = out_strides[0];
                for (int k = nd - 1; k >= 0; k--) {
                    int64_t c = tmp % d->dims[k];
                    tmp /= d->dims[k];
                    idx += c * out_strides[1 + k];
                }
                wr_cplx(out, (int64_t)t * out_dist + idx, d->precision, buf[lin]);
            }
        } else if (real_forward) {
            /* real in, half-spectrum complex out */
            for (int64_t lin = 0; lin < N; lin++) {
                int64_t tmp = lin, idx = in_strides[0];
                for (int k = nd - 1; k >= 0; k--) {
                    int64_t c = tmp % d->dims[k];
                    tmp /= d->dims[k];
                    idx += c * in_strides[1 + k];
                }
                buf[lin] = rd_real(in, (int64_t)t * in_dist + idx, d->precision);
            }
            fft_md(buf, d->dims, nd, 0);
            double scale = d->fscale;
            for (int64_t i = 0; i < N; i++) buf[i] *= scale;
            int64_t Nb = N / last * half;
            for (int64_t lin = 0; lin < Nb; lin++) {
                int64_t tmp = lin, oidx = out_strides[0], bidx = 0;
                for (int k = nd - 1; k >= 0; k--) {
                    int64_t dim = (k == nd - 1) ? half : d->dims[k];
                    int64_t c = tmp % dim;
                    tmp /= dim;
                    oidx += c * out_strides[1 + k];
                    bidx += c * dstride[k];
                }
                /* coordinates index the dense forward-domain buffer directly */
                wr_cplx(out, (int64_t)t * out_dist + oidx, d->precision, buf[bidx]);
            }
        } else {
            /* real_backward: half-spectrum complex in, real out.
             * Rebuild the full spectrum by conjugate symmetry along the
             * last axis (the only axis that was halved). */
            int64_t Nb = N / last * half;
            for (int64_t lin = 0; lin < Nb; lin++) {
                int64_t tmp = lin, iidx = in_strides[0];
                int64_t coord[64];
                int use_stack = nd <= 64;
                int64_t *cx = use_stack ? coord : malloc((size_t)nd * sizeof(int64_t));
                for (int k = nd - 1; k >= 0; k--) {
                    int64_t dim = (k == nd - 1) ? half : d->dims[k];
                    cx[k] = tmp % dim;
                    tmp /= dim;
                    iidx += cx[k] * in_strides[1 + k];
                }
                double _Complex v = rd_cplx(in, (int64_t)t * in_dist + iidx, d->precision);
                int64_t fidx = 0;
                for (int k = 0; k < nd; k++) fidx += cx[k] * dstride[k];
                buf[fidx] = v;
                int64_t j = cx[nd - 1];
                if (j != 0 && !(last % 2 == 0 && j == last / 2))
                    buf[fidx + (last - 2 * j) * dstride[nd - 1]] = conj(v);
                if (!use_stack) free(cx);
            }
            fft_md(buf, d->dims, nd, 1);
            double scale = d->bscale;
            for (int64_t i = 0; i < N; i++) buf[i] *= scale;
            for (int64_t lin = 0; lin < N; lin++) {
                int64_t tmp = lin, oidx = out_strides[0];
                for (int k = nd - 1; k >= 0; k--) {
                    int64_t c = tmp % d->dims[k];
                    tmp /= d->dims[k];
                    oidx += c * out_strides[1 + k];
                }
                wr_real(out, (int64_t)t * out_dist + oidx, d->precision, creal(buf[lin]));
            }
        }
    }
    free(dstride);
    free(buf);
    return DFTI_NO_ERROR;
}

MKL_LONG DftiComputeForward(DFTI_DESCRIPTOR_HANDLE h, void *x, ...) {
    DFTI_DESCRIPTOR *d = h;
    if (!d) return DFTI_BAD_DESCRIPTOR;
    void *out = x;
    if (d->placement != DFTI_INPLACE) {
        va_list ap;
        va_start(ap, x);
        out = va_arg(ap, void *);
        va_end(ap);
        if (!out) return DFTI_BAD_DESCRIPTOR;
    }
    return dfti_execute(d, 1, x, out);
}

MKL_LONG DftiComputeBackward(DFTI_DESCRIPTOR_HANDLE h, void *x, ...) {
    DFTI_DESCRIPTOR *d = h;
    if (!d) return DFTI_BAD_DESCRIPTOR;
    void *out = x;
    if (d->placement != DFTI_INPLACE) {
        va_list ap;
        va_start(ap, x);
        out = va_arg(ap, void *);
        va_end(ap);
        if (!out) return DFTI_BAD_DESCRIPTOR;
    }
    return dfti_execute(d, 0, x, out);
}
