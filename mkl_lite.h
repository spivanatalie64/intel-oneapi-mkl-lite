/*
 * mkl_lite.h — ABI definitions shared by the intel-oneapi-mkl-lite shim.
 *
 * why: libtorch_cpu.so was linked against the real Intel oneAPI MKL (LP64
 * ABI). The shim replaces the libraries, not the binary, so every type,
 * enum and struct layout below has to match Intel's headers exactly.
 * The values are copied from oneAPI 2026.2 (mkl_spblas.h, mkl_dfti.h);
 * they are ABI, not style. Don't "tidy" them.
 */
#ifndef MKL_LITE_H
#define MKL_LITE_H

#include <stddef.h>
#include <stdint.h>

typedef int MKL_INT; /* LP64: 32-bit */
typedef long MKL_LONG;
typedef long long MKL_INT64;

/* MKL_Complex8/16 are {real, imag} structs, passed by value. */
typedef struct {
    float real;
    float imag;
} MKL_Complex8;

typedef struct {
    double real;
    double imag;
} MKL_Complex16;

/* CBLAS constants as MKL defines them. Note: OpenBLAS reuses 114 for
 * CblasConjNoTrans, MKL uses 114 for CblasPacked. That is why this file
 * does not include openblas/cblas.h. */
#define CBLAS_ROW_MAJOR 101
#define CBLAS_COL_MAJOR 102
#define CBLAS_NO_TRANS 111
#define CBLAS_TRANS 112
#define CBLAS_CONJ_TRANS 113
#define CBLAS_PACKED 114
#define CBLAS_A_MATRIX 121
#define CBLAS_B_MATRIX 122

/* ---- SpBLAS (mkl_spblas.h) ---- */

typedef enum {
    SPARSE_STATUS_SUCCESS = 0,
    SPARSE_STATUS_NOT_INITIALIZED = 1,
    SPARSE_STATUS_ALLOC_FAILED = 2,
    SPARSE_STATUS_INVALID_VALUE = 3,
    SPARSE_STATUS_EXECUTION_FAILED = 4,
    SPARSE_STATUS_INTERNAL_ERROR = 5,
    SPARSE_STATUS_NOT_SUPPORTED = 6
} sparse_status_t;

typedef enum {
    SPARSE_OPERATION_NON_TRANSPOSE = 10,
    SPARSE_OPERATION_TRANSPOSE = 11,
    SPARSE_OPERATION_CONJUGATE_TRANSPOSE = 12
} sparse_operation_t;

typedef enum {
    SPARSE_MATRIX_TYPE_GENERAL = 20,
    SPARSE_MATRIX_TYPE_SYMMETRIC = 21,
    SPARSE_MATRIX_TYPE_HERMITIAN = 22,
    SPARSE_MATRIX_TYPE_TRIANGULAR = 23,
    SPARSE_MATRIX_TYPE_DIAGONAL = 24,
    SPARSE_MATRIX_TYPE_BLOCK_TRIANGULAR = 25,
    SPARSE_MATRIX_TYPE_BLOCK_DIAGONAL = 26
} sparse_matrix_type_t;

typedef enum {
    SPARSE_INDEX_BASE_ZERO = 0,
    SPARSE_INDEX_BASE_ONE = 1
} sparse_index_base_t;

typedef enum {
    SPARSE_FILL_MODE_LOWER = 40,
    SPARSE_FILL_MODE_UPPER = 41,
    SPARSE_FILL_MODE_FULL = 42
} sparse_fill_mode_t;

typedef enum {
    SPARSE_DIAG_NON_UNIT = 50,
    SPARSE_DIAG_UNIT = 51
} sparse_diag_type_t;

typedef enum {
    SPARSE_LAYOUT_ROW_MAJOR = 101,
    SPARSE_LAYOUT_COLUMN_MAJOR = 102
} sparse_layout_t;

struct matrix_descr {
    sparse_matrix_type_t type;
    sparse_fill_mode_t mode;
    sparse_diag_type_t diag;
};

typedef struct sparse_matrix *sparse_matrix_t;

/* ---- DFTI (mkl_dfti.h) ---- */

typedef struct DFTI_DESCRIPTOR *DFTI_DESCRIPTOR_HANDLE;

/* DFTI_CONFIG_PARAM values used by torch (and the deprecated aliases) */
#define DFTI_FORWARD_DOMAIN 0
#define DFTI_DIMENSION 1
#define DFTI_LENGTHS 2
#define DFTI_PRECISION 3
#define DFTI_FORWARD_SCALE 4
#define DFTI_BACKWARD_SCALE 5
#define DFTI_NUMBER_OF_TRANSFORMS 7
#define DFTI_COMPLEX_STORAGE 8
#define DFTI_REAL_STORAGE 9
#define DFTI_CONJUGATE_EVEN_STORAGE 10
#define DFTI_PLACEMENT 11
#define DFTI_INPUT_STRIDES 12 /* deprecated alias -> FWD_STRIDES */
#define DFTI_OUTPUT_STRIDES 13
#define DFTI_INPUT_DISTANCE 14
#define DFTI_OUTPUT_DISTANCE 15
#define DFTI_WORKSPACE 17
#define DFTI_ORDERING 18
#define DFTI_TRANSPOSE 19
#define DFTI_DESTROY_INPUT 28
#define DFTI_FWD_DISTANCE 58
#define DFTI_BWD_DISTANCE 59
#define DFTI_FWD_STRIDES 60
#define DFTI_BWD_STRIDES 61

/* DFTI_CONFIG_VALUE values */
#define DFTI_NO_ERROR 0
#define DFTI_MEMORY_ERROR 1
#define DFTI_INVALID_CONFIGURATION 2
#define DFTI_INCONSISTENT_CONFIGURATION 3
#define DFTI_MULTITHREADED_ERROR 4
#define DFTI_BAD_DESCRIPTOR 5
#define DFTI_UNIMPLEMENTED 6
#define DFTI_MKL_INTERNAL_ERROR 7
#define DFTI_COMMITTED 30
#define DFTI_UNCOMMITTED 31
#define DFTI_COMPLEX 32
#define DFTI_REAL 33
#define DFTI_SINGLE 35
#define DFTI_DOUBLE 36
#define DFTI_COMPLEX_COMPLEX 39
#define DFTI_COMPLEX_REAL 40
#define DFTI_REAL_COMPLEX 41
#define DFTI_REAL_REAL 42
#define DFTI_INPLACE 43
#define DFTI_NOT_INPLACE 44
#define DFTI_ORDERED 48
#define DFTI_ALLOW 51
#define DFTI_NONE 53
#define DFTI_CCS_FORMAT 54
#define DFTI_PACK_FORMAT 55
#define DFTI_PERM_FORMAT 56
#define DFTI_CCE_FORMAT 57

#endif /* MKL_LITE_H */
