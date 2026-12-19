/*
 * mkl_blas_ext.c — the parts of MKL's BLAS surface OpenBLAS does not have.
 *
 * why: OpenBLAS already exports every BLAS/LAPACK symbol libtorch_cpu.so
 * imports (dgemm_, dgesdd_, cblas_sgemm_batch, ...), so those are left
 * alone and resolved straight out of libopenblas via DT_NEEDED. What is
 * missing is MKL-only: the packed-GEMM API (torch's mkl::_mkl_linear),
 * the bf16/f16 GEMM entries, the omatcopy/omatadd family (torch's
 * Unfold3d copies) and the MKL thread/version helpers.
 */
#include "mkl_lite.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* OpenBLAS (LP64: blasint == int). Declared here instead of including
 * openblas/cblas.h because that header defines CblasConjNoTrans = 114
 * while MKL defines CblasPacked = 114. */
extern void cblas_sgemm(int layout, int transa, int transb, int m, int n, int k,
                        float alpha, const float *a, int lda, const float *b,
                        int ldb, float beta, float *c, int ldc);
extern void cblas_dgemm(int layout, int transa, int transb, int m, int n, int k,
                        double alpha, const double *a, int lda, const double *b,
                        int ldb, double beta, double *c, int ldc);
extern void cblas_cgemm(int layout, int transa, int transb, int m, int n, int k,
                        const void *alpha, const void *a, int lda, const void *b,
                        int ldb, const void *beta, void *c, int ldc);
extern void cblas_zgemm(int layout, int transa, int transb, int m, int n, int k,
                        const void *alpha, const void *a, int lda, const void *b,
                        int ldb, const void *beta, void *c, int ldc);
extern int openblas_get_num_procs(void);
extern int openblas_set_num_threads_local(int num_threads);

/*
 * why we define the batched GEMMs ourselves: OpenBLAS 0.3.34's
 * cblas_sgemm_batch (USE_OPENMP build) segfaults inside sgemm_batch_thread
 * -- reproducible standalone, no torch, no shim. torch.bmm hits it via
 * mkl_gemm_batched, so the shim overrides the whole batch entry point with
 * something boring and correct: loop over the group/batch and call the
 * working single-GEMM. Slower than a tuned batch kernel; does not crash.
 */
void cblas_sgemm_batch(int layout, const int *transa_array, const int *transb_array,
                       const int *m_array, const int *n_array, const int *k_array,
                       const float *alpha_array, const float **a_array,
                       const int *lda_array, const float **b_array,
                       const int *ldb_array, const float *beta_array, float **c_array,
                       const int *ldc_array, const int group_count,
                       const int *group_size) {
    int idx = 0;
    for (int g = 0; g < group_count; g++) {
        for (int i = 0; i < group_size[g]; i++, idx++) {
            cblas_sgemm(layout, transa_array[g], transb_array[g], m_array[g],
                        n_array[g], k_array[g], alpha_array[g], a_array[idx],
                        lda_array[g], b_array[idx], ldb_array[g], beta_array[g],
                        c_array[idx], ldc_array[g]);
        }
    }
}

void cblas_dgemm_batch(int layout, const int *transa_array, const int *transb_array,
                       const int *m_array, const int *n_array, const int *k_array,
                       const double *alpha_array, const double **a_array,
                       const int *lda_array, const double **b_array,
                       const int *ldb_array, const double *beta_array,
                       double **c_array, const int *ldc_array, const int group_count,
                       const int *group_size) {
    int idx = 0;
    for (int g = 0; g < group_count; g++) {
        for (int i = 0; i < group_size[g]; i++, idx++) {
            cblas_dgemm(layout, transa_array[g], transb_array[g], m_array[g],
                        n_array[g], k_array[g], alpha_array[g], a_array[idx],
                        lda_array[g], b_array[idx], ldb_array[g], beta_array[g],
                        c_array[idx], ldc_array[g]);
        }
    }
}

void cblas_cgemm_batch(int layout, const int *transa_array, const int *transb_array,
                       const int *m_array, const int *n_array, const int *k_array,
                       const void *alpha_array, const void **a_array,
                       const int *lda_array, const void **b_array,
                       const int *ldb_array, const void *beta_array, void **c_array,
                       const int *ldc_array, const int group_count,
                       const int *group_size) {
    int idx = 0;
    const MKL_Complex8 *alpha = (const MKL_Complex8 *)alpha_array;
    const MKL_Complex8 *beta = (const MKL_Complex8 *)beta_array;
    for (int g = 0; g < group_count; g++) {
        for (int i = 0; i < group_size[g]; i++, idx++) {
            cblas_cgemm(layout, transa_array[g], transb_array[g], m_array[g],
                        n_array[g], k_array[g], &alpha[g], a_array[idx], lda_array[g],
                        b_array[idx], ldb_array[g], &beta[g], c_array[idx],
                        ldc_array[g]);
        }
    }
}

void cblas_zgemm_batch(int layout, const int *transa_array, const int *transb_array,
                       const int *m_array, const int *n_array, const int *k_array,
                       const void *alpha_array, const void **a_array,
                       const int *lda_array, const void **b_array,
                       const int *ldb_array, const void *beta_array, void **c_array,
                       const int *ldc_array, const int group_count,
                       const int *group_size) {
    int idx = 0;
    const MKL_Complex16 *alpha = (const MKL_Complex16 *)alpha_array;
    const MKL_Complex16 *beta = (const MKL_Complex16 *)beta_array;
    for (int g = 0; g < group_count; g++) {
        for (int i = 0; i < group_size[g]; i++, idx++) {
            cblas_zgemm(layout, transa_array[g], transb_array[g], m_array[g],
                        n_array[g], k_array[g], &alpha[g], a_array[idx], lda_array[g],
                        b_array[idx], ldb_array[g], &beta[g], c_array[idx],
                        ldc_array[g]);
        }
    }
}

/* ------------------------------------------------------------------ */
/* half / bfloat16 conversions                                        */
/* ------------------------------------------------------------------ */

/* why: torch calls the reduced-precision GEMMs with raw uint16 arrays.
 * Convert to float, let OpenBLAS sgemm do the work, convert C back.
 * It's not fast-path MKL, but it is numerically the same math. */
static float bf16_to_f32(uint16_t h) {
    uint32_t bits = (uint32_t)h << 16;
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t man = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign; /* signed zero */
        } else {
            int e = -14;
            while (!(man & 0x400u)) {
                man <<= 1;
                e--;
            }
            man &= 0x3ffu;
            bits = sign | ((uint32_t)(e + 127) << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (man << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (man << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

#define GET_MAT(X, i, j, ld, rowmajor) \
    ((rowmajor) ? (X)[(size_t)(i) * (size_t)(ld) + (size_t)(j)] \
                : (X)[(size_t)(j) * (size_t)(ld) + (size_t)(i)])

#define SET_MAT(X, i, j, ld, rowmajor, v)                                    \
    do {                                                                      \
        if (rowmajor)                                                         \
            (X)[(size_t)(i) * (size_t)(ld) + (size_t)(j)] = (v);              \
        else                                                                  \
            (X)[(size_t)(j) * (size_t)(ld) + (size_t)(i)] = (v);              \
    } while (0)

/* ------------------------------------------------------------------ */
/* packed GEMM: cblas_sgemm_pack / _pack_get_size / _compute          */
/* ------------------------------------------------------------------ */

/* why: MKL renumbered these enums. Headers <= 2025.x had
 * CblasAMatrix=121, CblasBMatrix=122 and CblasPacked=114; the 2026.x
 * headers have 161/162 and 151. torch was built against one set and the
 * shim must accept whichever the binary has baked in. */
#define MKL_OLDPACK 114
#define MKL_NEWPACK 151
static int is_packed_trans(int t) { return t == MKL_OLDPACK || t == MKL_NEWPACK; }
static int is_b_ident(int i) { return i == CBLAS_B_MATRIX || i == 162; }

/* why a private header: MKL's packed format is undocumented. torch only
 * ever packs with our function and computes with our function, so the
 * format only has to be consistent with itself. Storing a header + a
 * plain row-major copy keeps cblas_sgemm_compute a thin wrapper around
 * cblas_sgemm. 32 bytes = 8 floats, and torch allocates
 * pack_get_size()/sizeof(float) + 1 floats, so there is a spare float. */
#define PACK_MAGIC 0x314c4b4du /* "MKL1" */
struct pack_header {
    uint32_t magic;
    int32_t ident; /* CBLAS_A_MATRIX / CBLAS_B_MATRIX */
    int32_t trans; /* CBLAS_NO_TRANS / TRANS / CONJ_TRANS of the source */
    int32_t rows;  /* stored rows of the source matrix */
    int32_t cols;  /* stored cols of the source matrix */
    int32_t ld;    /* source leading dimension */
    int32_t esize; /* element size in bytes */
    int32_t flags;
};

size_t cblas_sgemm_pack_get_size(const int identifier, const int M, const int N,
                                 const int K) {
    size_t elems = is_b_ident(identifier) ? (size_t)K * (size_t)N
                                          : (size_t)M * (size_t)K;
    return sizeof(struct pack_header) + elems * sizeof(float);
}

void cblas_sgemm_pack(const int layout, const int identifier, const int trans,
                      const int M, const int N, const int K, const float alpha,
                      const float *src, const int ld, float *dest) {
    int rowmajor = (layout != CBLAS_COL_MAJOR);
    int rows, cols;
    if (is_b_ident(identifier)) {
        if (trans == CBLAS_NO_TRANS) {
            rows = K;
            cols = N;
        } else {
            rows = N;
            cols = K;
        }
    } else {
        if (trans == CBLAS_NO_TRANS) {
            rows = M;
            cols = K;
        } else {
            rows = K;
            cols = M;
        }
    }
    struct pack_header h = {PACK_MAGIC, identifier, trans, rows, cols, ld,
                            (int32_t)sizeof(float), 0};
    memcpy(dest, &h, sizeof(h));
    float *data = dest + sizeof(struct pack_header) / sizeof(float);
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            float a = GET_MAT(src, i, j, ld, rowmajor);
            data[(size_t)i * (size_t)cols + (size_t)j] = alpha * a;
        }
    }
}

/* Materialise op(A) as dense row-major M x K. Also used for B (K x N). */
static float *materialize_f32(const float *src, int layout, int trans,
                              int rows, int cols, int ld) {
    int rowmajor = (layout != CBLAS_COL_MAJOR);
    float *out = malloc((size_t)rows * (size_t)cols * sizeof(float));
    if (!out) return NULL;
    int notrans = (trans == CBLAS_NO_TRANS);
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            int r = notrans ? i : j;
            int c = notrans ? j : i;
            float v = GET_MAT(src, r, c, ld, rowmajor);
            /* real data: ConjTrans is the same as Trans */
            out[(size_t)i * (size_t)cols + (size_t)j] = v;
        }
    }
    return out;
}

void cblas_sgemm_compute(const int layout, const int transa, const int transb,
                         const int M, const int N, const int K, const float *A,
                         const int lda, const float *B, const int ldb,
                         const float beta, float *C, const int ldc) {
    int rowmajor = (layout != CBLAS_COL_MAJOR);

    /* decode packed operands */
    int b_packed = is_packed_trans(transb);
    int a_packed = is_packed_trans(transa);
    const float *Bdata = B;
    int b_trans = transb, b_ld = ldb;
    int a_trans = transa, a_cols = K;
    if (b_packed) {
        const struct pack_header *h = (const struct pack_header *)B;
        if (h->magic == PACK_MAGIC) {
            Bdata = B + sizeof(struct pack_header) / sizeof(float);
            b_trans = (h->trans == CBLAS_NO_TRANS) ? CBLAS_NO_TRANS : CBLAS_TRANS;
            b_ld = h->cols; /* dense row-major copy */
        } else {
            /* unknown layout: best effort, treat as transposed source */
            b_trans = CBLAS_TRANS;
            b_ld = K;
        }
    }
    if (a_packed) {
        const struct pack_header *h = (const struct pack_header *)A;
        if (h->magic == PACK_MAGIC) {
            a_trans = (h->trans == CBLAS_NO_TRANS) ? CBLAS_NO_TRANS : CBLAS_TRANS;
            a_cols = h->cols;
        } else {
            a_trans = CBLAS_TRANS;
        }
    }

    /* fast path: row-major caller, both operands usable directly
     * (this is what torch.ops.mkl._mkl_linear does: NoTrans A, packed B) */
    if (rowmajor && !a_packed && !b_packed) {
        cblas_sgemm(CBLAS_ROW_MAJOR, transa, transb, M, N, K, 1.0f, A, lda, B,
                    ldb, beta, C, ldc);
        return;
    }
    if (rowmajor && !a_packed && b_packed &&
        (b_trans == CBLAS_TRANS || b_trans == CBLAS_NO_TRANS)) {
        cblas_sgemm(CBLAS_ROW_MAJOR, transa, b_trans, M, N, K, 1.0f, A, lda,
                    Bdata, b_ld, beta, C, ldc);
        return;
    }

    /* generic path: materialise both operands dense row-major */
    float *Ad = NULL, *Bd = NULL, *Cd = NULL;
    if (!a_packed) {
        Ad = materialize_f32(A, layout, transa, M, K, lda);
    } else {
        const struct pack_header *h = (const struct pack_header *)A;
        Ad = malloc((size_t)M * (size_t)K * sizeof(float));
        if (Ad && h->magic == PACK_MAGIC) {
            const float *data = A + sizeof(struct pack_header) / sizeof(float);
            if (a_trans == CBLAS_NO_TRANS) {
                memcpy(Ad, data, (size_t)M * (size_t)K * sizeof(float));
            } else {
                for (int i = 0; i < M; i++)
                    for (int j = 0; j < K; j++)
                        Ad[(size_t)i * (size_t)K + (size_t)j] =
                            data[(size_t)j * (size_t)a_cols + (size_t)i];
            }
        }
    }
    if (!b_packed) {
        Bd = materialize_f32(B, layout, transb, K, N, ldb);
    } else {
        const struct pack_header *h = (const struct pack_header *)B;
        Bd = malloc((size_t)K * (size_t)N * sizeof(float));
        if (Bd && h->magic == PACK_MAGIC) {
            const float *data = B + sizeof(struct pack_header) / sizeof(float);
            if (b_trans == CBLAS_NO_TRANS) {
                memcpy(Bd, data, (size_t)K * (size_t)N * sizeof(float));
            } else {
                for (int i = 0; i < K; i++)
                    for (int j = 0; j < N; j++)
                        Bd[(size_t)i * (size_t)N + (size_t)j] =
                            data[(size_t)j * (size_t)K + (size_t)i];
            }
        }
    }
    Cd = malloc((size_t)M * (size_t)N * sizeof(float));
    if (!Ad || !Bd || !Cd) {
        free(Ad);
        free(Bd);
        free(Cd);
        return;
    }
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++)
            Cd[(size_t)i * (size_t)N + (size_t)j] = GET_MAT(C, i, j, ldc, rowmajor);

    cblas_sgemm(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_NO_TRANS, M, N, K, 1.0f,
                Ad, K, Bd, N, beta, Cd, N);

    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++)
            SET_MAT(C, i, j, ldc, rowmajor,
                    Cd[(size_t)i * (size_t)N + (size_t)j]);
    free(Ad);
    free(Bd);
    free(Cd);
}

/* ------------------------------------------------------------------ */
/* bf16 / f16 GEMM                                                    */
/* ------------------------------------------------------------------ */

static void gemm_reduced(const int layout, const int transa, const int transb,
                         const int M, const int N, const int K, const float alpha,
                         const uint16_t *A, const int lda, const uint16_t *B,
                         const int ldb, const float beta, float *C, const int ldc,
                         int is_f16) {
    int rowmajor = (layout != CBLAS_COL_MAJOR);
    int ta = (transa == CBLAS_NO_TRANS) ? 0 : 1;
    int tb = (transb == CBLAS_NO_TRANS) ? 0 : 1;
    float *Ad = malloc((size_t)M * (size_t)K * sizeof(float));
    float *Bd = malloc((size_t)K * (size_t)N * sizeof(float));
    float *Cd = malloc((size_t)M * (size_t)N * sizeof(float));
    if (!Ad || !Bd || !Cd) {
        free(Ad);
        free(Bd);
        free(Cd);
        return;
    }
    for (int i = 0; i < M; i++)
        for (int j = 0; j < K; j++) {
            uint16_t h = GET_MAT(A, ta ? j : i, ta ? i : j, lda, rowmajor);
            Ad[(size_t)i * (size_t)K + (size_t)j] =
                alpha * (is_f16 ? f16_to_f32(h) : bf16_to_f32(h));
        }
    for (int i = 0; i < K; i++)
        for (int j = 0; j < N; j++) {
            uint16_t h = GET_MAT(B, tb ? j : i, tb ? i : j, ldb, rowmajor);
            Bd[(size_t)i * (size_t)N + (size_t)j] =
                is_f16 ? f16_to_f32(h) : bf16_to_f32(h);
        }
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++)
            Cd[(size_t)i * (size_t)N + (size_t)j] = GET_MAT(C, i, j, ldc, rowmajor);

    cblas_sgemm(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_NO_TRANS, M, N, K, 1.0f,
                Ad, K, Bd, N, beta, Cd, N);

    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++)
            SET_MAT(C, i, j, ldc, rowmajor,
                    Cd[(size_t)i * (size_t)N + (size_t)j]);
    free(Ad);
    free(Bd);
    free(Cd);
}

void cblas_gemm_bf16bf16f32(const int layout, const int transa, const int transb,
                            const int M, const int N, const int K,
                            const float alpha, const uint16_t *A, const int lda,
                            const uint16_t *B, const int ldb, const float beta,
                            float *C, const int ldc) {
    gemm_reduced(layout, transa, transb, M, N, K, alpha, A, lda, B, ldb, beta,
                 C, ldc, 0);
}

void cblas_gemm_f16f16f32(const int layout, const int transa, const int transb,
                          const int M, const int N, const int K,
                          const float alpha, const uint16_t *A, const int lda,
                          const uint16_t *B, const int ldb, const float beta,
                          float *C, const int ldc) {
    gemm_reduced(layout, transa, transb, M, N, K, alpha, A, lda, B, ldb, beta,
                 C, ldc, 1);
}

/* ------------------------------------------------------------------ */
/* MKL omatcopy / omatadd family                                      */
/* ------------------------------------------------------------------ */

static int is_rowmajor(char layout) { return layout == 'R' || layout == 'r'; }

/* 0 = no transpose, 1 = transpose, 2 = conjugate transpose.
 * Conjugation only matters for complex, and torch only calls the real
 * (S/D) variants, so 1 and 2 are the same here. */
static int trans_kind(char trans) {
    if (trans == 'N' || trans == 'n') return 0;
    if (trans == 'T' || trans == 't') return 1;
    if (trans == 'C' || trans == 'c') return 2;
    return 0;
}

#define DEFINE_OMATCOPY(NAME, T)                                              \
    void NAME(char layout, char trans, MKL_INT rows, MKL_INT cols, T alpha,   \
              const T *A, MKL_INT lda, T *B, MKL_INT ldb) {                   \
        int rm = is_rowmajor(layout);                                         \
        int tk = trans_kind(trans);                                           \
        for (MKL_INT i = 0; i < rows; i++) {                                  \
            for (MKL_INT j = 0; j < cols; j++) {                              \
                T v = alpha * GET_MAT(A, i, j, lda, rm);                      \
                if (tk == 0)                                                  \
                    SET_MAT(B, i, j, ldb, rm, v);                             \
                else                                                          \
                    SET_MAT(B, j, i, ldb, rm, v);                             \
            }                                                                 \
        }                                                                     \
    }

DEFINE_OMATCOPY(MKL_Somatcopy, float)
DEFINE_OMATCOPY(MKL_Domatcopy, double)

#define DEFINE_OMATCOPY2(NAME, T)                                             \
    void NAME(char layout, char trans, MKL_INT rows, MKL_INT cols, T alpha,   \
              const T *A, MKL_INT lda, MKL_INT stridea, T *B, MKL_INT ldb,    \
              MKL_INT strideb) {                                              \
        int rm = is_rowmajor(layout);                                         \
        int tk = trans_kind(trans);                                           \
        for (MKL_INT i = 0; i < rows; i++) {                                  \
            for (MKL_INT j = 0; j < cols; j++) {                              \
                const T *pa = rm                                              \
                    ? A + (size_t)i * lda + (size_t)j * stridea               \
                    : A + (size_t)j * lda + (size_t)i * stridea;              \
                T v = alpha * *pa;                                            \
                T *pb;                                                        \
                if (tk == 0)                                                  \
                    pb = rm ? B + (size_t)i * ldb + (size_t)j * strideb        \
                            : B + (size_t)j * ldb + (size_t)i * strideb;      \
                else                                                          \
                    pb = rm ? B + (size_t)j * ldb + (size_t)i * strideb        \
                            : B + (size_t)i * ldb + (size_t)j * strideb;      \
                *pb = v;                                                      \
            }                                                                 \
        }                                                                     \
    }

DEFINE_OMATCOPY2(MKL_Somatcopy2, float)
DEFINE_OMATCOPY2(MKL_Domatcopy2, double)

/* C <- alpha*op(A) + beta*op(B). Read before write per element so
 * C aliasing B (torch calls mkl_somatadd with C == B) is safe. */
#define DEFINE_OMATADD(NAME, T)                                               \
    void NAME(char layout, char transa, char transb, MKL_INT m, MKL_INT n,    \
              T alpha, const T *A, MKL_INT lda, T beta, const T *B,           \
              MKL_INT ldb, T *C, MKL_INT ldc) {                               \
        int rm = is_rowmajor(layout);                                         \
        int ta = trans_kind(transa);                                          \
        int tb = trans_kind(transb);                                          \
        for (MKL_INT i = 0; i < m; i++) {                                     \
            for (MKL_INT j = 0; j < n; j++) {                                 \
                T a = (ta == 0) ? GET_MAT(A, i, j, lda, rm)                   \
                                : GET_MAT(A, j, i, lda, rm);                  \
                T b = (tb == 0) ? GET_MAT(B, i, j, ldb, rm)                   \
                                : GET_MAT(B, j, i, ldb, rm);                  \
                SET_MAT(C, i, j, ldc, rm, alpha * a + beta * b);              \
            }                                                                 \
        }                                                                     \
    }

DEFINE_OMATADD(MKL_Somatadd, float)
DEFINE_OMATADD(MKL_Domatadd, double)

/* ------------------------------------------------------------------ */
/* MKL runtime helpers                                                */
/* ------------------------------------------------------------------ */

/* MKL_Verbose is a real exported int in MKL. torch references it. */
int MKL_Verbose = 0;

void MKL_Get_Version_String(char *buf, int len) {
    /* Keep the "Intel(R) oneAPI Math Kernel Library Version 2026.2" head
     * so anything that parses the version still works, but say plainly
     * what this is. Torch sizes the buffer at 198 bytes. */
    static const char ver[] =
        "Intel(R) oneAPI Math Kernel Library Version 2026.2-Product Build "
        "20260915 for Intel(R) 64 architecture applications "
        "(intel-oneapi-mkl-lite, OpenBLAS backend)";
    if (!buf || len <= 0) return;
    size_t n = sizeof(ver) - 1;
    if ((size_t)len - 1 < n) n = (size_t)len - 1;
    memcpy(buf, ver, n);
    buf[n] = '\0';
}

static int g_mkl_dynamic = 0;
static __thread int t_mkl_local_threads = 0;

static int mkl_default_threads(void) {
    /* MKL honours MKL_NUM_THREADS then OMP_NUM_THREADS; do the same so
     * torch's init_num_threads() -> omp_set_num_threads(mkl_get_max_threads())
     * doesn't silently change the thread count. */
    const char *e = getenv("MKL_NUM_THREADS");
    if (!e || !*e) e = getenv("OMP_NUM_THREADS");
    if (e && *e) {
        int v = atoi(e);
        if (v > 0) return v;
    }
    int p = openblas_get_num_procs();
    return p > 0 ? p : 1;
}

int MKL_Get_Max_Threads(void) {
    if (t_mkl_local_threads > 0) return t_mkl_local_threads;
    return mkl_default_threads();
}

void MKL_Set_Dynamic(int enable) { g_mkl_dynamic = !!enable; }

/* Rounds-trip the thread count into OpenBLAS too: torch calls this from
 * set_num_threads() and expects the BLAS backend to follow. */
int MKL_Set_Num_Threads_Local(int nt) {
    int prev = t_mkl_local_threads;
    t_mkl_local_threads = nt;
    if (nt > 0) openblas_set_num_threads_local(nt);
    return prev;
}
