#include <stdint.h>

#ifndef HIGHS_C_API
#define HIGHS_C_API

#ifdef __cplusplus
extern "C" {
#endif

#ifdef INTEGER_64
typedef int64_t ipc_;
#else
typedef int ipc_;
#endif

#ifdef REAL_32
typedef float rpc_;
#elif REAL_128
typedef __float128 rpc_;
#else
typedef double rpc_;
#endif

ipc_ Highs_lpCall(const ipc_ num_col, const ipc_ num_row,
                  const ipc_ num_nz, const ipc_ a_format,
                  const ipc_ sense, const rpc_ offset,
                  const rpc_* col_cost, const rpc_* col_lower,
                  const rpc_* col_upper, const rpc_* row_lower,
                  const rpc_* row_upper, const ipc_* a_start,
                  const ipc_* a_index, const rpc_* a_value,
                  rpc_* col_value, rpc_* col_dual, rpc_* row_value,
                  rpc_* row_dual, ipc_* col_basis_status,
                  ipc_* row_basis_status, ipc_* model_status);

ipc_ Highs_qpCall(const ipc_ num_col, const ipc_ num_row, 
                  const ipc_ num_nz, const ipc_ q_num_nz, 
                  const ipc_ a_format, const ipc_ q_format,
                  const ipc_ sense, const rpc_ offset, 
                  const rpc_* col_cost, const rpc_* col_lower, 
                  const rpc_* col_upper, const rpc_* row_lower, 
                  const rpc_* row_upper, const ipc_* a_start, 
                  const ipc_* a_index, const rpc_* a_value, 
                  const ipc_* q_start, const ipc_* q_index,
                  const rpc_* q_value, rpc_* col_value, 
                  rpc_* col_dual, rpc_* row_value, rpc_* row_dual, 
                  ipc_* col_basis_status, ipc_* row_basis_status, 
                  ipc_* model_status);

ipc_ Highs_passLp(void* highs, const ipc_ num_col,
                  const ipc_ num_row, const ipc_ num_nz,
                  const ipc_ a_format, const ipc_ sense,
                  const rpc_ offset, const rpc_* col_cost,
                  const rpc_* col_lower, const rpc_* col_upper,
                  const rpc_* row_lower, const rpc_* row_upper,
                  const ipc_* a_start, const ipc_* a_index,
                  const rpc_* a_value);

ipc_ Highs_passHessian(void* highs, const ipc_ dim,
                       const ipc_ num_nz, const ipc_ format,
                       const ipc_* start, const ipc_* index,
                       const rpc_* value);

void* Highs_create(void);

void Highs_destroy(void* highs);

ipc_ Highs_run(void* highs);

ipc_ Highs_setBoolOptionValue(void* highs, const char* option,
                              const ipc_ value);

ipc_ Highs_setIntOptionValue(void* highs, const char* option,
                             const ipc_ value);

ipc_ Highs_setDoubleOptionValue(void* highs, const char* option,
                                const rpc_ value);

ipc_ Highs_setStringOptionValue(void* highs, const char* option,
                                const char* value);

ipc_ Highs_getModelStatus(const void* highs);

ipc_ Highs_getIntInfoValue(const void* highs, const char* info,
                           ipc_* value);

ipc_ Highs_getDoubleInfoValue(const void* highs, const char* info,
                              rpc_* value);

ipc_ Highs_getStringOptionValue(const void* highs, const char* option,
                                char* value);

ipc_ Highs_getSolution(const void* highs, rpc_* col_value,
                       rpc_* col_dual, rpc_* row_value,
                       rpc_* row_dual);

ipc_ Highs_getBasis(const void* highs, ipc_* col_status,
                       ipc_* row_status);

#ifdef __cplusplus
}
#endif

#endif
