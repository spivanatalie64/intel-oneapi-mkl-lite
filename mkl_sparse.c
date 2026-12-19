/*
 * mkl_sparse.c — Inspector-Executor SpBLAS subset libtorch_cpu.so imports.
 *
 * why: torch's sparse CSR support (addmm, addmv, sparse @ dense, sparse @
 * sparse, triangular_solve) is written against MKL's Inspector-Executor
 * API. This implements the calls torch makes, all four scalar types:
 *   create_csr/create_bsr  - handle refers to the caller's arrays (like MKL,
 *                            which does not copy on create)
 *   export_csr             - hands the arrays back (torch copies them out)
 *   mv / mm / spmmd        - sparse*vector, sparse*dense, sparse*sparse->dense
 *   spmm / add             - sparse results; the handle owns its arrays and
 *                            mkl_sparse_destroy() frees them
 *   trsv / trsm            - triangular solve; missing or zero diagonal
 *                            returns SPARSE_STATUS_INVALID_VALUE, which is
 *                            what torch checks for before filling NaN
 *
 * Everything internally converts to double complex lists; real dtypes drop
 * the imaginary part on store. Not the fastest, but the semantics match.
 */
#include "mkl_lite.h"

#include <complex.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

struct sparse_matrix {
    int dtype; /* 0 float, 1 double, 2 complex float, 3 complex double */
    int is_bsr;
    int block_size;
    int block_colmajor;
    sparse_index_base_t indexing;
    MKL_INT rows, cols;   /* full matrix dims */
    MKL_INT brows, bcols; /* block rows/cols */
    MKL_INT *row_start;
    MKL_INT *row_end;
    MKL_INT *col_idx;
    void *vals;
    int owns; /* 1: arrays were malloc'd by us (spmm/add results) */
};

typedef struct sparse_matrix sparse_matrix;

typedef struct {
    int64_t r, c;
    double _Complex v;
} coo_t;

typedef struct {
    int64_t m, n;
    coo_t *e;
    int64_t nnz;
    int64_t *row_start; /* m+1 */
} rowtab_t;

static size_t dtype_elem_size(int dt) {
    switch (dt) {
    case 0: return sizeof(float);
    case 1: return sizeof(double);
    case 2: return sizeof(MKL_Complex8);
    default: return sizeof(MKL_Complex16);
    }
}

static double _Complex val_load(int dt, const void *p, int64_t k) {
    switch (dt) {
    case 0:
        return ((const float *)p)[k];
    case 1:
        return ((const double *)p)[k];
    case 2: {
        const MKL_Complex8 *z = (const MKL_Complex8 *)p;
        return (double)z[k].real + (double)z[k].imag * I;
    }
    default: {
        const MKL_Complex16 *z = (const MKL_Complex16 *)p;
        return z[k].real + z[k].imag * I;
    }
    }
}

static void val_store(int dt, void *p, int64_t k, double _Complex v) {
    switch (dt) {
    case 0:
        ((float *)p)[k] = (float)creal(v);
        break;
    case 1:
        ((double *)p)[k] = creal(v);
        break;
    case 2: {
        MKL_Complex8 *z = (MKL_Complex8 *)p;
        z[k].real = (float)creal(v);
        z[k].imag = (float)cimag(v);
        break;
    }
    default: {
        MKL_Complex16 *z = (MKL_Complex16 *)p;
        z[k].real = creal(v);
        z[k].imag = cimag(v);
        break;
    }
    }
}

static int coo_cmp(const void *pa, const void *pb) {
    const coo_t *a = pa, *b = pb;
    if (a->r != b->r) return a->r < b->r ? -1 : 1;
    if (a->c != b->c) return a->c < b->c ? -1 : 1;
    return 0;
}

static int i64_cmp(const void *pa, const void *pb) {
    int64_t a = *(const int64_t *)pa, b = *(const int64_t *)pb;
    return a < b ? -1 : (a > b ? 1 : 0);
}

/* Expand a handle (CSR or BSR) into a list of (row, col, value) in the
 * logical matrix orientation `op`, sorted by row then column. */
static int rowtab_build(const sparse_matrix *A, int op, rowtab_t *rt) {
    memset(rt, 0, sizeof(*rt));
    if (!A) return -1;
    int64_t base = (A->indexing == SPARSE_INDEX_BASE_ONE) ? 1 : 0;
    int64_t bs = A->is_bsr ? A->block_size : 1;
    int64_t brows = A->brows;
    int64_t nnz_blocks = 0;
    if (brows > 0 && A->row_end) nnz_blocks = (int64_t)A->row_end[brows - 1] - base;
    if (nnz_blocks < 0) nnz_blocks = 0;
    int64_t nent = nnz_blocks * bs * bs;
    int swap = (op != SPARSE_OPERATION_NON_TRANSPOSE);
    int doconj = (op == SPARSE_OPERATION_CONJUGATE_TRANSPOSE);

    rt->m = swap ? A->cols : A->rows;
    rt->n = swap ? A->rows : A->cols;

    coo_t *e = calloc((size_t)(nent > 0 ? nent : 1), sizeof(coo_t));
    if (!e) return -1;
    int64_t p = 0;
    for (int64_t i = 0; i < brows; i++) {
        int64_t s = (int64_t)A->row_start[i] - base;
        int64_t en = (int64_t)A->row_end[i] - base;
        if (!A->is_bsr) {
            for (int64_t k = s; k < en; k++) {
                int64_t j = (int64_t)A->col_idx[k] - base;
                double _Complex v = val_load(A->dtype, A->vals, k);
                if (doconj) v = conj(v);
                e[p].r = swap ? j : i;
                e[p].c = swap ? i : j;
                e[p].v = v;
                p++;
            }
        } else {
            for (int64_t k = s; k < en; k++) {
                int64_t jb = (int64_t)A->col_idx[k] - base;
                for (int64_t bi = 0; bi < bs; bi++) {
                    for (int64_t bj = 0; bj < bs; bj++) {
                        int64_t idx = k * bs * bs +
                            (A->block_colmajor ? (bj * bs + bi) : (bi * bs + bj));
                        double _Complex v = val_load(A->dtype, A->vals, idx);
                        if (doconj) v = conj(v);
                        int64_t r = i * bs + bi;
                        int64_t c = jb * bs + bj;
                        e[p].r = swap ? c : r;
                        e[p].c = swap ? r : c;
                        e[p].v = v;
                        p++;
                    }
                }
            }
        }
    }
    rt->nnz = p;
    if (p > 1) qsort(e, (size_t)p, sizeof(coo_t), coo_cmp);
    rt->e = e;
    rt->row_start = calloc((size_t)rt->m + 1, sizeof(int64_t));
    if (!rt->row_start) {
        free(e);
        memset(rt, 0, sizeof(*rt));
        return -1;
    }
    for (int64_t i = 0; i < rt->m; i++) rt->row_start[i] = 0;
    for (int64_t k = 0; k < p; k++) rt->row_start[e[k].r + 1]++;
    for (int64_t i = 0; i < rt->m; i++) rt->row_start[i + 1] += rt->row_start[i];
    return 0;
}

static void rowtab_free(rowtab_t *rt) {
    free(rt->e);
    free(rt->row_start);
    memset(rt, 0, sizeof(*rt));
}

/* ---- CSR result builder (for spmm / add) ---- */

typedef struct {
    int64_t rows;
    int64_t nnz;
    int64_t cap;
    MKL_INT *row_start; /* rows + 1 */
    int64_t *col;
    double _Complex *val;
    int oom;
} csr_builder;

static void cb_init(csr_builder *b, int64_t rows) {
    memset(b, 0, sizeof(*b));
    b->rows = rows;
    b->row_start = calloc((size_t)rows + 1, sizeof(MKL_INT));
    if (!b->row_start) b->oom = 1;
}

static void cb_push(csr_builder *b, int64_t col, double _Complex v) {
    if (b->oom) return;
    if (b->nnz == b->cap) {
        int64_t ncap = b->cap ? b->cap * 2 : 64;
        int64_t *nc = realloc(b->col, (size_t)ncap * sizeof(int64_t));
        if (!nc) {
            b->oom = 1;
            return;
        }
        b->col = nc;
        double _Complex *nv = realloc(b->val, (size_t)ncap * sizeof(double _Complex));
        if (!nv) {
            b->oom = 1;
            return;
        }
        b->val = nv;
        b->cap = ncap;
    }
    b->col[b->nnz] = col;
    b->val[b->nnz] = v;
    b->nnz++;
}

static void cb_end_row(csr_builder *b, int64_t row) {
    if (!b->oom) b->row_start[row + 1] = (MKL_INT)b->nnz;
}

static void cb_abort(csr_builder *b) {
    free(b->row_start);
    free(b->col);
    free(b->val);
    memset(b, 0, sizeof(*b));
}

static sparse_matrix_t cb_finish(csr_builder *b, int dt, int64_t rows, int64_t cols) {
    if (b->oom) {
        cb_abort(b);
        return NULL;
    }
    sparse_matrix_t A = calloc(1, sizeof(struct sparse_matrix));
    if (!A) {
        cb_abort(b);
        return NULL;
    }
    A->dtype = dt;
    A->is_bsr = 0;
    A->block_size = 1;
    A->indexing = SPARSE_INDEX_BASE_ZERO;
    A->rows = (MKL_INT)rows;
    A->cols = (MKL_INT)cols;
    A->brows = (MKL_INT)rows;
    A->bcols = (MKL_INT)cols;
    A->row_start = b->row_start;
    A->row_end = b->row_start + 1;
    A->col_idx = malloc((size_t)(b->nnz > 0 ? b->nnz : 1) * sizeof(MKL_INT));
    A->vals = malloc((size_t)(b->nnz > 0 ? b->nnz : 1) * dtype_elem_size(dt));
    A->owns = 1;
    if (!A->col_idx || !A->vals) {
        free(A->col_idx);
        free(A->vals);
        free(A);
        free(b->col);
        free(b->val);
        free(b->row_start);
        memset(b, 0, sizeof(*b));
        return NULL;
    }
    for (int64_t k = 0; k < b->nnz; k++) {
        A->col_idx[k] = (MKL_INT)b->col[k];
        val_store(dt, A->vals, k, b->val[k]);
    }
    free(b->col);
    free(b->val);
    memset(b, 0, sizeof(*b));
    return A;
}

/* ---- kernels ---- */

static sparse_status_t core_mv(int dt, int op, double _Complex alpha,
                               const sparse_matrix *A, const void *x,
                               double _Complex beta, void *y) {
    if (!A) return SPARSE_STATUS_NOT_INITIALIZED;
    rowtab_t rt;
    if (rowtab_build(A, op, &rt) != 0) return SPARSE_STATUS_ALLOC_FAILED;
    int64_t m = rt.m;
    double _Complex *tmp = calloc((size_t)(m > 0 ? m : 1), sizeof(double _Complex));
    if (!tmp) {
        rowtab_free(&rt);
        return SPARSE_STATUS_ALLOC_FAILED;
    }
    /* read all of x before touching y: MKL allows x == y */
    for (int64_t k = 0; k < rt.nnz; k++) {
        double _Complex xv = val_load(dt, x, rt.e[k].c);
        tmp[rt.e[k].r] += rt.e[k].v * xv;
    }
    for (int64_t i = 0; i < m; i++) {
        double _Complex yv = val_load(dt, y, i);
        val_store(dt, y, i, alpha * tmp[i] + beta * yv);
    }
    free(tmp);
    rowtab_free(&rt);
    return SPARSE_STATUS_SUCCESS;
}

static sparse_status_t core_mm(int dt, int op, double _Complex alpha,
                               const sparse_matrix *A, sparse_layout_t layout,
                               const void *B, MKL_INT columns, MKL_INT ldb,
                               double _Complex beta, void *C, MKL_INT ldc) {
    if (!A) return SPARSE_STATUS_NOT_INITIALIZED;
    rowtab_t rt;
    if (rowtab_build(A, op, &rt) != 0) return SPARSE_STATUS_ALLOC_FAILED;
    int64_t m = rt.m, cols = columns;
    int rowmajor = (layout == SPARSE_LAYOUT_ROW_MAJOR);
    double _Complex *tmp = calloc((size_t)(m > 0 ? m : 1) * (size_t)(cols > 0 ? cols : 1),
                                  sizeof(double _Complex));
    if (!tmp) {
        rowtab_free(&rt);
        return SPARSE_STATUS_ALLOC_FAILED;
    }
    for (int64_t k = 0; k < rt.nnz; k++) {
        int64_t i = rt.e[k].r, t = rt.e[k].c;
        double _Complex v = rt.e[k].v;
        int64_t boff = rowmajor ? t * (int64_t)ldb : t;
        for (int64_t j = 0; j < cols; j++) {
            double _Complex bv = val_load(dt, B, rowmajor ? boff + j : j * (int64_t)ldb + t);
            tmp[(size_t)i * (size_t)cols + (size_t)j] += v * bv;
        }
    }
    for (int64_t i = 0; i < m; i++) {
        for (int64_t j = 0; j < cols; j++) {
            int64_t idx = rowmajor ? i * (int64_t)ldc + j : j * (int64_t)ldc + i;
            double _Complex cv = val_load(dt, C, idx);
            double _Complex res = alpha * tmp[(size_t)i * (size_t)cols + (size_t)j] + beta * cv;
            val_store(dt, C, idx, res);
        }
    }
    free(tmp);
    rowtab_free(&rt);
    return SPARSE_STATUS_SUCCESS;
}

static sparse_status_t core_spmmd(int dt, int op, const sparse_matrix *A,
                                  const sparse_matrix *B, sparse_layout_t layout,
                                  void *C, MKL_INT ldc) {
    if (!A || !B) return SPARSE_STATUS_NOT_INITIALIZED;
    rowtab_t ra, rb;
    if (rowtab_build(A, op, &ra) != 0) return SPARSE_STATUS_ALLOC_FAILED;
    if (rowtab_build(B, SPARSE_OPERATION_NON_TRANSPOSE, &rb) != 0) {
        rowtab_free(&ra);
        return SPARSE_STATUS_ALLOC_FAILED;
    }
    if (ra.n != rb.m) {
        rowtab_free(&ra);
        rowtab_free(&rb);
        return SPARSE_STATUS_INVALID_VALUE;
    }
    int64_t m = ra.m, n = rb.n;
    int rowmajor = (layout == SPARSE_LAYOUT_ROW_MAJOR);
    double _Complex *tmp = calloc((size_t)(m > 0 ? m : 1) * (size_t)(n > 0 ? n : 1),
                                  sizeof(double _Complex));
    if (!tmp) {
        rowtab_free(&ra);
        rowtab_free(&rb);
        return SPARSE_STATUS_ALLOC_FAILED;
    }
    for (int64_t k = 0; k < ra.nnz; k++) {
        int64_t i = ra.e[k].r, t = ra.e[k].c;
        double _Complex va = ra.e[k].v;
        for (int64_t q = rb.row_start[t]; q < rb.row_start[t + 1]; q++) {
            int64_t j = rb.e[q].c;
            tmp[(size_t)i * (size_t)n + (size_t)j] += va * rb.e[q].v;
        }
    }
    for (int64_t i = 0; i < m; i++) {
        for (int64_t j = 0; j < n; j++) {
            int64_t idx = rowmajor ? i * (int64_t)ldc + j : j * (int64_t)ldc + i;
            val_store(dt, C, idx, tmp[(size_t)i * (size_t)n + (size_t)j]);
        }
    }
    free(tmp);
    rowtab_free(&ra);
    rowtab_free(&rb);
    return SPARSE_STATUS_SUCCESS;
}

static sparse_status_t core_spmm(int dt, int op, const sparse_matrix *A,
                                 const sparse_matrix *B, sparse_matrix_t *pC) {
    if (!A || !B || !pC) return SPARSE_STATUS_NOT_INITIALIZED;
    *pC = NULL;
    rowtab_t ra, rb;
    if (rowtab_build(A, op, &ra) != 0) return SPARSE_STATUS_ALLOC_FAILED;
    if (rowtab_build(B, SPARSE_OPERATION_NON_TRANSPOSE, &rb) != 0) {
        rowtab_free(&ra);
        return SPARSE_STATUS_ALLOC_FAILED;
    }
    if (ra.n != rb.m) {
        rowtab_free(&ra);
        rowtab_free(&rb);
        return SPARSE_STATUS_INVALID_VALUE;
    }
    int64_t m = ra.m, n = rb.n;
    csr_builder b;
    cb_init(&b, m);
    double _Complex *acc = calloc((size_t)(n > 0 ? n : 1), sizeof(double _Complex));
    unsigned char *seen = calloc((size_t)(n > 0 ? n : 1), 1);
    int64_t *touched = malloc((size_t)(n > 0 ? n : 1) * sizeof(int64_t));
    if (!acc || !seen || !touched || b.oom) {
        free(acc);
        free(seen);
        free(touched);
        cb_abort(&b);
        rowtab_free(&ra);
        rowtab_free(&rb);
        return SPARSE_STATUS_ALLOC_FAILED;
    }
    for (int64_t i = 0; i < m; i++) {
        int64_t nt = 0;
        for (int64_t k = ra.row_start[i]; k < ra.row_start[i + 1]; k++) {
            int64_t t = ra.e[k].c;
            double _Complex va = ra.e[k].v;
            for (int64_t q = rb.row_start[t]; q < rb.row_start[t + 1]; q++) {
                int64_t j = rb.e[q].c;
                if (!seen[j]) {
                    seen[j] = 1;
                    touched[nt++] = j;
                    acc[j] = 0.0;
                }
                acc[j] += va * rb.e[q].v;
            }
        }
        if (nt > 1) qsort(touched, (size_t)nt, sizeof(int64_t), i64_cmp);
        for (int64_t z = 0; z < nt; z++) {
            int64_t j = touched[z];
            double _Complex v = acc[j];
            seen[j] = 0;
            acc[j] = 0.0;
            if (creal(v) != 0.0 || cimag(v) != 0.0) cb_push(&b, j, v);
        }
        cb_end_row(&b, i);
    }
    free(acc);
    free(seen);
    free(touched);
    rowtab_free(&ra);
    rowtab_free(&rb);
    sparse_matrix_t C = cb_finish(&b, dt, m, n);
    if (!C) return SPARSE_STATUS_ALLOC_FAILED;
    *pC = C;
    return SPARSE_STATUS_SUCCESS;
}

/* C = alpha*op(A) + B  (that is MKL's order: alpha scales the first arg) */
static sparse_status_t core_add(int dt, int op, const sparse_matrix *A,
                                double _Complex alpha, const sparse_matrix *B,
                                sparse_matrix_t *pC) {
    if (!A || !B || !pC) return SPARSE_STATUS_NOT_INITIALIZED;
    *pC = NULL;
    rowtab_t ra, rb;
    if (rowtab_build(A, op, &ra) != 0) return SPARSE_STATUS_ALLOC_FAILED;
    if (rowtab_build(B, SPARSE_OPERATION_NON_TRANSPOSE, &rb) != 0) {
        rowtab_free(&ra);
        return SPARSE_STATUS_ALLOC_FAILED;
    }
    if (ra.m != rb.m || ra.n != rb.n) {
        rowtab_free(&ra);
        rowtab_free(&rb);
        return SPARSE_STATUS_INVALID_VALUE;
    }
    int64_t m = ra.m, n = ra.n;
    csr_builder b;
    cb_init(&b, m);
    double _Complex *acc = calloc((size_t)(n > 0 ? n : 1), sizeof(double _Complex));
    unsigned char *seen = calloc((size_t)(n > 0 ? n : 1), 1);
    int64_t *touched = malloc((size_t)(n > 0 ? n : 1) * sizeof(int64_t));
    if (!acc || !seen || !touched || b.oom) {
        free(acc);
        free(seen);
        free(touched);
        cb_abort(&b);
        rowtab_free(&ra);
        rowtab_free(&rb);
        return SPARSE_STATUS_ALLOC_FAILED;
    }
    for (int64_t i = 0; i < m; i++) {
        int64_t nt = 0;
        for (int64_t k = ra.row_start[i]; k < ra.row_start[i + 1]; k++) {
            int64_t j = ra.e[k].c;
            if (!seen[j]) {
                seen[j] = 1;
                touched[nt++] = j;
                acc[j] = 0.0;
            }
            acc[j] += alpha * ra.e[k].v;
        }
        for (int64_t k = rb.row_start[i]; k < rb.row_start[i + 1]; k++) {
            int64_t j = rb.e[k].c;
            if (!seen[j]) {
                seen[j] = 1;
                touched[nt++] = j;
                acc[j] = 0.0;
            }
            acc[j] += rb.e[k].v;
        }
        if (nt > 1) qsort(touched, (size_t)nt, sizeof(int64_t), i64_cmp);
        for (int64_t z = 0; z < nt; z++) {
            int64_t j = touched[z];
            double _Complex v = acc[j];
            seen[j] = 0;
            acc[j] = 0.0;
            if (creal(v) != 0.0 || cimag(v) != 0.0) cb_push(&b, j, v);
        }
        cb_end_row(&b, i);
    }
    free(acc);
    free(seen);
    free(touched);
    rowtab_free(&ra);
    rowtab_free(&rb);
    sparse_matrix_t C = cb_finish(&b, dt, m, n);
    if (!C) return SPARSE_STATUS_ALLOC_FAILED;
    *pC = C;
    return SPARSE_STATUS_SUCCESS;
}

/* Collect diagonal values of op(A). Returns 0 if a needed diagonal is
 * missing or zero (torch turns that into NaN output). */
static int tri_diag(const rowtab_t *rt, int unit, double _Complex *diag) {
    int64_t n = rt->m;
    unsigned char *has = calloc((size_t)(n > 0 ? n : 1), 1);
    if (!has) return 0;
    for (int64_t k = 0; k < rt->nnz; k++) {
        if (rt->e[k].r == rt->e[k].c) {
            if (!has[rt->e[k].r]) {
                has[rt->e[k].r] = 1;
                diag[rt->e[k].r] = 0.0;
            }
            diag[rt->e[k].r] += rt->e[k].v;
        }
    }
    int ok = 1;
    for (int64_t i = 0; i < n; i++) {
        if (!has[i]) {
            ok = 0;
            break;
        }
        if (!unit && creal(diag[i]) == 0.0 && cimag(diag[i]) == 0.0) {
            ok = 0;
            break;
        }
    }
    free(has);
    return ok;
}

static void tri_solve_vec(const rowtab_t *rt, int lower, int unit,
                          const double _Complex *diag, const double _Complex *rhs,
                          double _Complex *y) {
    int64_t n = rt->m;
    if (lower) {
        for (int64_t i = 0; i < n; i++) {
            double _Complex s = rhs[i];
            for (int64_t k = rt->row_start[i]; k < rt->row_start[i + 1]; k++) {
                int64_t j = rt->e[k].c;
                if (j < i) s -= rt->e[k].v * y[j];
            }
            y[i] = unit ? s : s / diag[i];
        }
    } else {
        for (int64_t i = n - 1; i >= 0; i--) {
            double _Complex s = rhs[i];
            for (int64_t k = rt->row_start[i]; k < rt->row_start[i + 1]; k++) {
                int64_t j = rt->e[k].c;
                if (j > i) s -= rt->e[k].v * y[j];
            }
            y[i] = unit ? s : s / diag[i];
        }
    }
}

static sparse_status_t core_trsv(int dt, int op, double _Complex alpha,
                                 const sparse_matrix *A, struct matrix_descr descr,
                                 const void *x, void *y) {
    if (!A) return SPARSE_STATUS_NOT_INITIALIZED;
    if (descr.type != SPARSE_MATRIX_TYPE_TRIANGULAR) return SPARSE_STATUS_NOT_SUPPORTED;
    if (A->rows != A->cols) return SPARSE_STATUS_INVALID_VALUE;
    rowtab_t rt;
    if (rowtab_build(A, op, &rt) != 0) return SPARSE_STATUS_ALLOC_FAILED;
    int64_t n = rt.m;
    /* why the XOR: descr.mode describes the stored matrix A. When we solve
     * with op(A) = A^T (or A^H), the triangle flips: a stored lower
     * triangle is an upper triangle after transposition. */
    int lower = (descr.mode == SPARSE_FILL_MODE_LOWER) ^
                (op != SPARSE_OPERATION_NON_TRANSPOSE);
    int unit = (descr.diag == SPARSE_DIAG_UNIT);
    double _Complex *diag = calloc((size_t)(n > 0 ? n : 1), sizeof(double _Complex));
    double _Complex *rhs = calloc((size_t)(n > 0 ? n : 1), sizeof(double _Complex));
    double _Complex *sol = calloc((size_t)(n > 0 ? n : 1), sizeof(double _Complex));
    if (!diag || !rhs || !sol) {
        free(diag);
        free(rhs);
        free(sol);
        rowtab_free(&rt);
        return SPARSE_STATUS_ALLOC_FAILED;
    }
    if (!tri_diag(&rt, unit, diag)) {
        free(diag);
        free(rhs);
        free(sol);
        rowtab_free(&rt);
        return SPARSE_STATUS_INVALID_VALUE;
    }
    for (int64_t i = 0; i < n; i++) rhs[i] = val_load(dt, x, i);
    tri_solve_vec(&rt, lower, unit, diag, rhs, sol);
    /* alpha scales the solution (y = alpha * op(A)^-1 x) */
    for (int64_t i = 0; i < n; i++) val_store(dt, y, i, alpha * sol[i]);
    free(diag);
    free(rhs);
    free(sol);
    rowtab_free(&rt);
    return SPARSE_STATUS_SUCCESS;
}

static sparse_status_t core_trsm(int dt, int op, double _Complex alpha,
                                 const sparse_matrix *A, struct matrix_descr descr,
                                 sparse_layout_t layout, const void *x,
                                 MKL_INT columns, MKL_INT ldx, void *y, MKL_INT ldy) {
    if (!A) return SPARSE_STATUS_NOT_INITIALIZED;
    if (descr.type != SPARSE_MATRIX_TYPE_TRIANGULAR) return SPARSE_STATUS_NOT_SUPPORTED;
    if (A->rows != A->cols) return SPARSE_STATUS_INVALID_VALUE;
    rowtab_t rt;
    if (rowtab_build(A, op, &rt) != 0) return SPARSE_STATUS_ALLOC_FAILED;
    int64_t n = rt.m;
    int rowmajor = (layout == SPARSE_LAYOUT_ROW_MAJOR);
    int lower = (descr.mode == SPARSE_FILL_MODE_LOWER) ^
                (op != SPARSE_OPERATION_NON_TRANSPOSE);
    int unit = (descr.diag == SPARSE_DIAG_UNIT);
    double _Complex *diag = calloc((size_t)(n > 0 ? n : 1), sizeof(double _Complex));
    double _Complex *rhs = calloc((size_t)(n > 0 ? n : 1), sizeof(double _Complex));
    double _Complex *sol = calloc((size_t)(n > 0 ? n : 1), sizeof(double _Complex));
    if (!diag || !rhs || !sol) {
        free(diag);
        free(rhs);
        free(sol);
        rowtab_free(&rt);
        return SPARSE_STATUS_ALLOC_FAILED;
    }
    if (!tri_diag(&rt, unit, diag)) {
        free(diag);
        free(rhs);
        free(sol);
        rowtab_free(&rt);
        return SPARSE_STATUS_INVALID_VALUE;
    }
    for (int64_t c = 0; c < columns; c++) {
        for (int64_t i = 0; i < n; i++) {
            int64_t idx = rowmajor ? i * (int64_t)ldx + c : c * (int64_t)ldx + i;
            rhs[i] = val_load(dt, x, idx);
        }
        tri_solve_vec(&rt, lower, unit, diag, rhs, sol);
        for (int64_t i = 0; i < n; i++) {
            int64_t idx = rowmajor ? i * (int64_t)ldy + c : c * (int64_t)ldy + i;
            val_store(dt, y, idx, alpha * sol[i]);
        }
    }
    free(diag);
    free(rhs);
    free(sol);
    rowtab_free(&rt);
    return SPARSE_STATUS_SUCCESS;
}

/* ---- exported API, one family per dtype ---- */

sparse_status_t mkl_sparse_destroy(sparse_matrix_t A) {
    if (!A) return SPARSE_STATUS_NOT_INITIALIZED;
    if (A->owns) {
        free(A->row_start); /* row_end points into the same allocation */
        free(A->col_idx);
        free(A->vals);
    }
    free(A);
    return SPARSE_STATUS_SUCCESS;
}

sparse_status_t mkl_sparse_spmm(sparse_operation_t operation, const sparse_matrix_t A,
                                const sparse_matrix_t B, sparse_matrix_t *C) {
    if (!A) return SPARSE_STATUS_NOT_INITIALIZED;
    return core_spmm(A->dtype, operation, A, B, C);
}

#define DEFINE_SPARSE_FAMILY(SFX, ELEM_T, ALPHA_T, DT, ALPHA_TO_C)            \
    sparse_status_t mkl_sparse_##SFX##_create_csr(                            \
        sparse_matrix_t *A, const sparse_index_base_t indexing,               \
        const MKL_INT rows, const MKL_INT cols, MKL_INT *rows_start,          \
        MKL_INT *rows_end, MKL_INT *col_indx, ELEM_T *values) {               \
        if (!A) return SPARSE_STATUS_NOT_INITIALIZED;                         \
        sparse_matrix_t h = calloc(1, sizeof(struct sparse_matrix));          \
        if (!h) return SPARSE_STATUS_ALLOC_FAILED;                            \
        h->dtype = (DT);                                                      \
        h->is_bsr = 0;                                                        \
        h->block_size = 1;                                                    \
        h->indexing = indexing;                                               \
        h->rows = rows;                                                       \
        h->cols = cols;                                                       \
        h->brows = rows;                                                      \
        h->bcols = cols;                                                      \
        h->row_start = rows_start;                                            \
        h->row_end = rows_end;                                                \
        h->col_idx = col_indx;                                                \
        h->vals = values;                                                     \
        h->owns = 0;                                                          \
        *A = h;                                                               \
        return SPARSE_STATUS_SUCCESS;                                         \
    }                                                                         \
    sparse_status_t mkl_sparse_##SFX##_create_bsr(                            \
        sparse_matrix_t *A, const sparse_index_base_t indexing,               \
        const sparse_layout_t block_layout, const MKL_INT rows,               \
        const MKL_INT cols, MKL_INT block_size, MKL_INT *rows_start,          \
        MKL_INT *rows_end, MKL_INT *col_indx, ELEM_T *values) {               \
        if (!A) return SPARSE_STATUS_NOT_INITIALIZED;                         \
        sparse_matrix_t h = calloc(1, sizeof(struct sparse_matrix));          \
        if (!h) return SPARSE_STATUS_ALLOC_FAILED;                            \
        h->dtype = (DT);                                                      \
        h->is_bsr = 1;                                                        \
        h->block_size = block_size;                                           \
        h->block_colmajor = (block_layout == SPARSE_LAYOUT_COLUMN_MAJOR);     \
        h->indexing = indexing;                                               \
        h->rows = rows * block_size;                                          \
        h->cols = cols * block_size;                                          \
        h->brows = rows;                                                      \
        h->bcols = cols;                                                      \
        h->row_start = rows_start;                                            \
        h->row_end = rows_end;                                                \
        h->col_idx = col_indx;                                                \
        h->vals = values;                                                     \
        h->owns = 0;                                                          \
        *A = h;                                                               \
        return SPARSE_STATUS_SUCCESS;                                         \
    }                                                                         \
    sparse_status_t mkl_sparse_##SFX##_export_csr(                            \
        const sparse_matrix_t source, sparse_index_base_t *indexing,          \
        MKL_INT *rows, MKL_INT *cols, MKL_INT **rows_start, MKL_INT **rows_end, \
        MKL_INT **col_indx, ELEM_T **values) {                                \
        if (!source) return SPARSE_STATUS_NOT_INITIALIZED;                    \
        if (source->is_bsr) return SPARSE_STATUS_NOT_SUPPORTED;               \
        if (indexing) *indexing = source->indexing;                           \
        if (rows) *rows = source->rows;                                       \
        if (cols) *cols = source->cols;                                       \
        if (rows_start) *rows_start = source->row_start;                      \
        if (rows_end) *rows_end = source->row_end;                            \
        if (col_indx) *col_indx = source->col_idx;                            \
        if (values) *values = (ELEM_T *)source->vals;                         \
        return SPARSE_STATUS_SUCCESS;                                         \
    }                                                                         \
    sparse_status_t mkl_sparse_##SFX##_mv(                                    \
        const sparse_operation_t operation, const ALPHA_T alpha,              \
        const sparse_matrix_t A, const struct matrix_descr descr,             \
        const ELEM_T *x, const ALPHA_T beta, ELEM_T *y) {                     \
        (void)descr;                                                          \
        return core_mv((DT), operation, ALPHA_TO_C(alpha), A, x,              \
                       ALPHA_TO_C(beta), y);                                  \
    }                                                                         \
    sparse_status_t mkl_sparse_##SFX##_mm(                                    \
        const sparse_operation_t operation, const ALPHA_T alpha,              \
        const sparse_matrix_t A, const struct matrix_descr descr,             \
        const sparse_layout_t layout, const ELEM_T *B, const MKL_INT columns, \
        const MKL_INT ldb, const ALPHA_T beta, ELEM_T *C, const MKL_INT ldc) {\
        (void)descr;                                                          \
        return core_mm((DT), operation, ALPHA_TO_C(alpha), A, layout, B,      \
                       columns, ldb, ALPHA_TO_C(beta), C, ldc);               \
    }                                                                         \
    sparse_status_t mkl_sparse_##SFX##_spmmd(                                 \
        const sparse_operation_t operation, const sparse_matrix_t A,          \
        const sparse_matrix_t B, const sparse_layout_t layout, ELEM_T *C,     \
        const MKL_INT ldc) {                                                  \
        return core_spmmd((DT), operation, A, B, layout, C, ldc);             \
    }                                                                         \
    sparse_status_t mkl_sparse_##SFX##_add(                                   \
        const sparse_operation_t operation, const sparse_matrix_t A,          \
        const ALPHA_T alpha, const sparse_matrix_t B, sparse_matrix_t *C) {   \
        return core_add((DT), operation, A, ALPHA_TO_C(alpha), B, C);         \
    }                                                                         \
    sparse_status_t mkl_sparse_##SFX##_trsv(                                  \
        const sparse_operation_t operation, const ALPHA_T alpha,              \
        const sparse_matrix_t A, const struct matrix_descr descr,             \
        const ELEM_T *x, ELEM_T *y) {                                         \
        return core_trsv((DT), operation, ALPHA_TO_C(alpha), A, descr, x, y); \
    }                                                                         \
    sparse_status_t mkl_sparse_##SFX##_trsm(                                  \
        const sparse_operation_t operation, const ALPHA_T alpha,              \
        const sparse_matrix_t A, const struct matrix_descr descr,             \
        const sparse_layout_t layout, const ELEM_T *x, const MKL_INT columns, \
        const MKL_INT ldx, ELEM_T *y, const MKL_INT ldy) {                    \
        return core_trsm((DT), operation, ALPHA_TO_C(alpha), A, descr,        \
                         layout, x, columns, ldx, y, ldy);                    \
    }

/* real families: alpha/beta are the scalar itself */
#define ALPHA_TO_C_F(alpha) ((double _Complex)(alpha))
#define ALPHA_TO_C_D(alpha) ((double _Complex)(alpha))
/* complex families: MKL passes {real, imag} structs by value */
#define ALPHA_TO_C_C8(alpha) ((double)(alpha).real + (double)(alpha).imag * I)
#define ALPHA_TO_C_C16(alpha) ((alpha).real + (alpha).imag * I)

DEFINE_SPARSE_FAMILY(s, float, float, 0, ALPHA_TO_C_F)
DEFINE_SPARSE_FAMILY(d, double, double, 1, ALPHA_TO_C_D)
DEFINE_SPARSE_FAMILY(c, MKL_Complex8, MKL_Complex8, 2, ALPHA_TO_C_C8)
DEFINE_SPARSE_FAMILY(z, MKL_Complex16, MKL_Complex16, 3, ALPHA_TO_C_C16)
