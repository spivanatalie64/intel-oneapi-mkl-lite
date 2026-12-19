/*
 * test_shim.c — direct ABI tests for the parts of the shim PyTorch does
 * not reach from Python on this install: omatcopy/omatadd (Unfold3d),
 * packed GEMM, bf16/f16 GEMM, and the SpBLAS triangular solvers.
 *
 * Run: make test   (links against lib/libmkl_core.so.3)
 */
#include "mkl_lite.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;

#define CHECK(cond, ...)                                    \
    do {                                                    \
        if (!(cond)) {                                      \
            printf("FAIL %s:%d: ", __FILE__, __LINE__);     \
            printf(__VA_ARGS__);                            \
            printf("\n");                                   \
            failures++;                                     \
        }                                                   \
    } while (0)

static int feq(float a, float b, float tol) { return fabsf(a - b) <= tol; }
static int deq(double a, double b, double tol) { return fabs(a - b) <= tol; }

/* ---- prototypes (MKL ABI) ---- */
extern size_t cblas_sgemm_pack_get_size(int, int, int, int);
extern void cblas_sgemm_pack(int, int, int, int, int, int, float, const float *, int, float *);
extern void cblas_sgemm_compute(int, int, int, int, int, int, const float *, int,
                                const float *, int, float, float *, int);
extern void cblas_gemm_bf16bf16f32(int, int, int, int, int, int, float,
                                   const uint16_t *, int, const uint16_t *, int,
                                   float, float *, int);
extern void cblas_gemm_f16f16f32(int, int, int, int, int, int, float,
                                 const uint16_t *, int, const uint16_t *, int,
                                 float, float *, int);
extern void MKL_Somatcopy(char, char, MKL_INT, MKL_INT, float, const float *, MKL_INT, float *, MKL_INT);
extern void MKL_Somatcopy2(char, char, MKL_INT, MKL_INT, float, const float *, MKL_INT, MKL_INT, float *, MKL_INT, MKL_INT);
extern void MKL_Somatadd(char, char, char, MKL_INT, MKL_INT, float, const float *, MKL_INT, float, const float *, MKL_INT, float *, MKL_INT);
extern void MKL_Domatcopy(char, char, MKL_INT, MKL_INT, double, const double *, MKL_INT, double *, MKL_INT);

/* sparse API */
extern sparse_status_t mkl_sparse_d_create_csr(sparse_matrix_t *, sparse_index_base_t, MKL_INT, MKL_INT,
                                               MKL_INT *, MKL_INT *, MKL_INT *, double *);
extern sparse_status_t mkl_sparse_d_export_csr(sparse_matrix_t, sparse_index_base_t *, MKL_INT *, MKL_INT *,
                                               MKL_INT **, MKL_INT **, MKL_INT **, double **);
extern sparse_status_t mkl_sparse_destroy(sparse_matrix_t);
extern sparse_status_t mkl_sparse_d_mv(sparse_operation_t, double, sparse_matrix_t, struct matrix_descr,
                                       const double *, double, double *);
extern sparse_status_t mkl_sparse_d_mm(sparse_operation_t, double, sparse_matrix_t, struct matrix_descr,
                                       sparse_layout_t, const double *, MKL_INT, MKL_INT, double, double *, MKL_INT);
extern sparse_status_t mkl_sparse_d_add(sparse_operation_t, sparse_matrix_t, double, sparse_matrix_t, sparse_matrix_t *);
extern sparse_status_t mkl_sparse_spmm(sparse_operation_t, sparse_matrix_t, sparse_matrix_t, sparse_matrix_t *);
extern sparse_status_t mkl_sparse_d_spmmd(sparse_operation_t, sparse_matrix_t, sparse_matrix_t,
                                          sparse_layout_t, double *, MKL_INT);
extern sparse_status_t mkl_sparse_d_trsv(sparse_operation_t, double, sparse_matrix_t, struct matrix_descr,
                                         const double *, double *);
extern sparse_status_t mkl_sparse_d_trsm(sparse_operation_t, double, sparse_matrix_t, struct matrix_descr,
                                         sparse_layout_t, const double *, MKL_INT, MKL_INT, double *, MKL_INT);

static void test_pack(void) {
    /* W is N x K = 3 x 4 row major, x is M x K = 2 x 4 */
    const int M = 2, N = 3, K = 4;
    float x[8], W[12], C[6], R[6];
    for (int i = 0; i < M * K; i++) x[i] = (float)(i + 1);
    for (int i = 0; i < N * K; i++) W[i] = (float)(i * 2 + 1);
    size_t sz = cblas_sgemm_pack_get_size(162 /* new CblasBMatrix */, M, N, K);
    CHECK(sz == sizeof(void *) * 4 + (size_t)N * K * 4, "pack size %zu", sz);
    float *P = calloc(sz / 4 + 1, 4);
    cblas_sgemm_pack(101, 162, 112, M, N, K, 1.0f, W, K, P);
    cblas_sgemm_compute(101, 111, 151 /* new CblasPacked */, M, N, K, x, K, P, K, 0.0f, C, N);
    for (int m = 0; m < M; m++)
        for (int n = 0; n < N; n++) {
            float s = 0;
            for (int k = 0; k < K; k++) s += x[m * K + k] * W[n * K + k];
            R[m * N + n] = s;
        }
    for (int i = 0; i < M * N; i++) CHECK(feq(C[i], R[i], 1e-4f), "pack compute[%d] %g vs %g", i, C[i], R[i]);

    /* old enum values must work too */
    float *P2 = calloc(sz / 4 + 1, 4);
    cblas_sgemm_pack(101, 122, 112, M, N, K, 1.0f, W, K, P2);
    float C2[6] = {0};
    cblas_sgemm_compute(101, 111, 114 /* old CblasPacked */, M, N, K, x, K, P2, K, 0.0f, C2, N);
    for (int i = 0; i < M * N; i++) CHECK(feq(C2[i], R[i], 1e-4f), "old enum compute[%d]", i);
    free(P);
    free(P2);
    printf("pack ok\n");
}

static void test_reduced(void) {
    /* bf16: 1.0=0x3f80, 2.0=0x4000, 0.5=0x3f00 ; f16: 1.0=0x3c00, 2.0=0x4000, 0.5=0x3800 */
    uint16_t a_bf[4] = {0x3f80, 0x4000, 0x4000, 0x3f80}; /* [[1,2],[2,1]] */
    uint16_t b_bf[4] = {0x3f80, 0x3f00, 0x3f00, 0x3f80}; /* [[1,.5],[.5,1]] */
    float c[4] = {0};
    cblas_gemm_bf16bf16f32(101, 111, 111, 2, 2, 2, 1.0f, a_bf, 2, b_bf, 2, 0.0f, c, 2);
    /* [[2,2.5],[2.5,2]] */
    CHECK(feq(c[0], 2.0f, 1e-5f) && feq(c[1], 2.5f, 1e-5f) && feq(c[2], 2.5f, 1e-5f) && feq(c[3], 2.0f, 1e-5f),
          "bf16 gemm %g %g %g %g", c[0], c[1], c[2], c[3]);
    uint16_t a_f16[4] = {0x3c00, 0x4000, 0x4000, 0x3c00};
    uint16_t b_f16[4] = {0x3c00, 0x3800, 0x3800, 0x3c00};
    float c2[4] = {0};
    cblas_gemm_f16f16f32(101, 111, 111, 2, 2, 2, 1.0f, a_f16, 2, b_f16, 2, 0.0f, c2, 2);
    CHECK(feq(c2[0], 2.0f, 1e-5f) && feq(c2[1], 2.5f, 1e-5f) && feq(c2[2], 2.5f, 1e-5f) && feq(c2[3], 2.0f, 1e-5f),
          "f16 gemm %g %g %g %g", c2[0], c2[1], c2[2], c2[3]);
    printf("reduced gemm ok\n");
}

static void test_omat(void) {
    /* A row-major 2x3: [[1,2,3],[4,5,6]] */
    float A[6] = {1, 2, 3, 4, 5, 6};
    float B[6] = {0};
    MKL_Somatcopy('R', 'N', 2, 3, 2.0f, A, 3, B, 3);
    float en[6] = {2, 4, 6, 8, 10, 12};
    for (int i = 0; i < 6; i++) CHECK(feq(B[i], en[i], 1e-6f), "omatcopy R N [%d]=%g", i, B[i]);
    memset(B, 0, sizeof(B));
    MKL_Somatcopy('R', 'T', 2, 3, 2.0f, A, 3, B, 2);
    float et[6] = {2, 8, 4, 10, 6, 12}; /* 3x2 row-major of 2*A^T */
    for (int i = 0; i < 6; i++) CHECK(feq(B[i], et[i], 1e-6f), "omatcopy R T [%d]=%g", i, B[i]);
    /* column-major transpose: A col-major [[1,3,5],[2,4,6]], 2*A^T col-major -> {2,6,10,4,8,12} */
    float Ac[6] = {1, 2, 3, 4, 5, 6};
    float Bc[6] = {0};
    MKL_Somatcopy('C', 'T', 2, 3, 2.0f, Ac, 2, Bc, 3);
    float etc[6] = {2, 6, 10, 4, 8, 12};
    for (int i = 0; i < 6; i++) CHECK(feq(Bc[i], etc[i], 1e-6f), "omatcopy C T [%d]=%g", i, Bc[i]);

    /* omatcopy2: 2x4 row-major, lda=8, stridea=2 -> dense 2x4 (ldb=4, strideb=1)
     * row0: 1..4 at offsets 0,2,4,6 ; row1: 5..8 at offsets 8,10,12,14 */
    float A2[16] = {1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0, 7, 0, 8, 0};
    float B2[8] = {0};
    MKL_Somatcopy2('R', 'N', 2, 4, 1.0f, A2, 8, 2, B2, 4, 1);
    float e2[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    for (int i = 0; i < 8; i++) CHECK(feq(B2[i], e2[i], 1e-6f), "omatcopy2 [%d]=%g", i, B2[i]);

    /* somatadd with C == B (torch's call): C = alpha*A + beta*B */
    float X[6] = {1, 2, 3, 4, 5, 6}, Y[6] = {10, 20, 30, 40, 50, 60};
    MKL_Somatadd('R', 'N', 'N', 2, 3, 2.0f, X, 3, 1.0f, Y, 3, Y, 3);
    float ea[6] = {12, 24, 36, 48, 60, 72};
    for (int i = 0; i < 6; i++) CHECK(feq(Y[i], ea[i], 1e-6f), "somatadd [%d]=%g", i, Y[i]);

    /* double variant sanity */
    double Ad[6] = {1, 2, 3, 4, 5, 6}, Bd[6] = {0};
    MKL_Domatcopy('R', 'T', 2, 3, 1.0, Ad, 3, Bd, 2);
    double ed[6] = {1, 4, 2, 5, 3, 6};
    for (int i = 0; i < 6; i++) CHECK(deq(Bd[i], ed[i], 1e-12), "domatcopy [%d]=%g", i, Bd[i]);
    printf("omat ok\n");
}

static const MKL_INT A_crow[5] = {0, 1, 3, 5, 7};
static const MKL_INT A_col[7] = {0, 0, 1, 1, 2, 2, 3};
static double A_val[7] = {4, 1, 5, 2, 6, 3, 7};
/* lower triangular 4x4:
 * [4 0 0 0]
 * [1 5 0 0]
 * [0 2 6 0]
 * [0 0 3 7] */

static sparse_matrix_t make_A(void) {
    MKL_INT *crow = malloc(sizeof(A_crow));
    memcpy(crow, A_crow, sizeof(A_crow));
    MKL_INT *col = malloc(sizeof(A_col));
    memcpy(col, A_col, sizeof(A_col));
    double *val = malloc(sizeof(A_val));
    memcpy(val, A_val, sizeof(A_val));
    sparse_matrix_t h = NULL;
    sparse_status_t st = mkl_sparse_d_create_csr(&h, SPARSE_INDEX_BASE_ZERO, 4, 4,
                                                 crow, crow + 1, col, val);
    CHECK(st == SPARSE_STATUS_SUCCESS, "create_csr %d", st);
    return h;
}

static void test_sparse(void) {
    double x[4] = {1, 2, 3, 4};
    double y[4] = {0};
    sparse_matrix_t A = make_A();
    struct matrix_descr d;
    d.type = SPARSE_MATRIX_TYPE_GENERAL;
    d.mode = SPARSE_FILL_MODE_FULL;
    d.diag = SPARSE_DIAG_NON_UNIT;

    CHECK(mkl_sparse_d_mv(SPARSE_OPERATION_NON_TRANSPOSE, 1.0, A, d, x, 0.0, y) == SPARSE_STATUS_SUCCESS, "mv");
    double ey[4] = {4, 11, 22, 37};
    for (int i = 0; i < 4; i++) CHECK(deq(y[i], ey[i], 1e-12), "mv[%d]=%g", i, y[i]);

    /* mm with 2 columns, row-major */
    double B[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    double Cmm[8] = {0};
    CHECK(mkl_sparse_d_mm(SPARSE_OPERATION_NON_TRANSPOSE, 1.0, A, d, SPARSE_LAYOUT_ROW_MAJOR, B, 2, 2, 0.0, Cmm, 2) == SPARSE_STATUS_SUCCESS, "mm");
    /* A*B: col0 = {4,16,36,64}, col1 = {8,22,44,74} */
    double emm[8] = {4, 8, 16, 22, 36, 44, 64, 74};
    for (int i = 0; i < 8; i++) CHECK(deq(Cmm[i], emm[i], 1e-12), "mm[%d]=%g want %g", i, Cmm[i], emm[i]);

    /* spmm: A*A, then verify by exporting and multiplying */
    sparse_matrix_t AA = NULL;
    CHECK(mkl_sparse_spmm(SPARSE_OPERATION_NON_TRANSPOSE, A, A, &AA) == SPARSE_STATUS_SUCCESS && AA, "spmm");
    double y2[4] = {0};
    CHECK(mkl_sparse_d_mv(SPARSE_OPERATION_NON_TRANSPOSE, 1.0, AA, d, x, 0.0, y2) == SPARSE_STATUS_SUCCESS, "spmm mv");
    double ey2[4];
    /* A*(A*x): first A*x = ey */
    for (int i = 0; i < 4; i++) {
        double s = 0;
        for (int j = 0; j < 4; j++) {
            /* dense A entry lookup */
            double aij = 0;
            if (i == 0 && j == 0) aij = 4;
            if (i == 1 && j == 0) aij = 1;
            if (i == 1 && j == 1) aij = 5;
            if (i == 2 && j == 1) aij = 2;
            if (i == 2 && j == 2) aij = 6;
            if (i == 3 && j == 2) aij = 3;
            if (i == 3 && j == 3) aij = 7;
            s += aij * ey[j];
        }
        ey2[i] = s;
        CHECK(deq(y2[i], ey2[i], 1e-12), "spmm mv[%d]=%g want %g", i, y2[i], ey2[i]);
    }
    mkl_sparse_destroy(AA);

    /* spmmd: dense result equals A*A */
    double Cd[16] = {0};
    CHECK(mkl_sparse_d_spmmd(SPARSE_OPERATION_NON_TRANSPOSE, A, A, SPARSE_LAYOUT_ROW_MAJOR, Cd, 4) == SPARSE_STATUS_SUCCESS, "spmmd");
    double y3[4] = {0};
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) y3[i] += Cd[i * 4 + j] * x[j];
    for (int i = 0; i < 4; i++) CHECK(deq(y3[i], ey2[i], 1e-12), "spmmd y[%d]=%g want %g", i, y3[i], ey2[i]);

    /* add: C = 2*A + A */
    sparse_matrix_t AddC = NULL;
    CHECK(mkl_sparse_d_add(SPARSE_OPERATION_NON_TRANSPOSE, A, 2.0, A, &AddC) == SPARSE_STATUS_SUCCESS && AddC, "add");
    double y4[4] = {0};
    CHECK(mkl_sparse_d_mv(SPARSE_OPERATION_NON_TRANSPOSE, 1.0, AddC, d, x, 0.0, y4) == SPARSE_STATUS_SUCCESS, "add mv");
    for (int i = 0; i < 4; i++) CHECK(deq(y4[i], 3 * ey[i], 1e-12), "add y[%d]=%g want %g", i, y4[i], 3 * ey[i]);
    mkl_sparse_destroy(AddC);

    /* export_csr: nnz via row_end[rows-1] like torch reads it */
    sparse_index_base_t idx;
    MKL_INT rows = 0, cols = 0;
    MKL_INT *rs = NULL, *re = NULL, *ci = NULL;
    double *vv = NULL;
    CHECK(mkl_sparse_d_export_csr(A, &idx, &rows, &cols, &rs, &re, &ci, &vv) == SPARSE_STATUS_SUCCESS, "export");
    CHECK(rows == 4 && cols == 4 && idx == SPARSE_INDEX_BASE_ZERO, "export dims");
    CHECK(re[rows - 1] == 7 && vv[0] == 4.0, "export nnz %d", (int)re[rows - 1]);

    /* triangular solves */
    struct matrix_descr tri;
    tri.type = SPARSE_MATRIX_TYPE_TRIANGULAR;
    tri.mode = SPARSE_FILL_MODE_LOWER;
    tri.diag = SPARSE_DIAG_NON_UNIT;
    double sol[4] = {0};
    /* solve A*z = ey  => z = x */
    CHECK(mkl_sparse_d_trsv(SPARSE_OPERATION_NON_TRANSPOSE, 1.0, A, tri, ey, sol) == SPARSE_STATUS_SUCCESS, "trsv");
    for (int i = 0; i < 4; i++) CHECK(deq(sol[i], x[i], 1e-12), "trsv[%d]=%g want %g", i, sol[i], x[i]);

    /* transpose solve: solve A^T z = ey2, then A^T must map z back to ey2 */
    double solT[4] = {0};
    CHECK(mkl_sparse_d_trsv(SPARSE_OPERATION_TRANSPOSE, 1.0, A, tri, ey2, solT) == SPARSE_STATUS_SUCCESS, "trsv T");
    for (int j = 0; j < 4; j++) {
        double s = 0;
        /* (A^T)[j,i] = A[i,j] */
        for (int i = 0; i < 4; i++) {
            double aij = 0;
            if (i == 0 && j == 0) aij = 4;
            if (i == 1 && j == 0) aij = 1;
            if (i == 1 && j == 1) aij = 5;
            if (i == 2 && j == 1) aij = 2;
            if (i == 2 && j == 2) aij = 6;
            if (i == 3 && j == 2) aij = 3;
            if (i == 3 && j == 3) aij = 7;
            s += aij * solT[i];
        }
        CHECK(deq(s, ey2[j], 1e-12), "trsvT row %d: %g want %g", j, s, ey2[j]);
    }

    /* trsm: 2 RHS row-major, columns [ey, ones] -> [x, A^-1 1] */
    double rhs[8] = {4, 1, 11, 1, 22, 1, 37, 1};
    double out[8] = {0};
    CHECK(mkl_sparse_d_trsm(SPARSE_OPERATION_NON_TRANSPOSE, 1.0, A, tri, SPARSE_LAYOUT_ROW_MAJOR,
                            rhs, 2, 2, out, 2) == SPARSE_STATUS_SUCCESS, "trsm");
    for (int i = 0; i < 4; i++) CHECK(deq(out[i * 2 + 0], x[i], 1e-12), "trsm col0[%d]=%g want %g", i, out[i * 2 + 0], x[i]);
    /* check col1 satisfies A*z = 1 */
    double z1[4];
    for (int i = 0; i < 4; i++) z1[i] = out[i * 2 + 1];
    for (int i = 0; i < 4; i++) {
        double s = 0;
        for (int j = 0; j < 4; j++) {
            double aij = 0;
            if (i == 0 && j == 0) aij = 4;
            if (i == 1 && j == 0) aij = 1;
            if (i == 1 && j == 1) aij = 5;
            if (i == 2 && j == 1) aij = 2;
            if (i == 2 && j == 2) aij = 6;
            if (i == 3 && j == 2) aij = 3;
            if (i == 3 && j == 3) aij = 7;
            s += aij * z1[j];
        }
        CHECK(deq(s, 1.0, 1e-12), "trsm col1 row %d = %g", i, s);
    }

    /* zero diagonal -> SPARSE_STATUS_INVALID_VALUE (torch fills NaN) */
    MKL_INT zc[3] = {0, 1, 1};
    MKL_INT zcol[1] = {1};
    double zval[1] = {2.0};
    sparse_matrix_t Z = NULL;
    CHECK(mkl_sparse_d_create_csr(&Z, SPARSE_INDEX_BASE_ZERO, 2, 2, zc, zc + 1, zcol, zval) == SPARSE_STATUS_SUCCESS, "create Z");
    double zx[2] = {1, 1}, zy[2] = {0, 0};
    sparse_status_t zst = mkl_sparse_d_trsv(SPARSE_OPERATION_NON_TRANSPOSE, 1.0, Z, tri, zx, zy);
    CHECK(zst == SPARSE_STATUS_INVALID_VALUE, "zero diag status %d", zst);
    mkl_sparse_destroy(Z);
    mkl_sparse_destroy(A);
    printf("sparse ok\n");
}

int main(void) {
    test_pack();
    test_reduced();
    test_omat();
    test_sparse();
    if (failures) {
        printf("%d FAILURES\n", failures);
        return 1;
    }
    printf("ALL SHIM TESTS PASSED\n");
    return 0;
}
