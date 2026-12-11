/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    Dummy C API for the HiGHS linear optimization suite                */
/*                                                                       */
/*    Available as open-source under the MIT License                     */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */

#include "highs_c_api.h"
#include <stddef.h>
#include <math.h>

static const ipc_ missing = -199;

void* Highs_create(void) { return NULL; }

void Highs_destroy(void* highs) { }

ipc_ Highs_lpCall(const ipc_ num_col, const ipc_ num_row,
                  const ipc_ num_nz, const ipc_ a_format,
                  const ipc_ sense, const rpc_ offset,
                  const rpc_* col_cost, const rpc_* col_lower,
                  const rpc_* col_upper, const rpc_* row_lower,
                  const rpc_* row_upper, const ipc_* a_start,
                  const ipc_* a_index, const rpc_* a_value,
                  rpc_* col_value, rpc_* col_dual, rpc_* row_value,
                  rpc_* row_dual, ipc_* col_basis_status,
                  ipc_* row_basis_status, 
                  ipc_* model_status) { return missing; }

ipc_ Highs_qpCall(
    const ipc_ num_col, const ipc_ num_row, const ipc_ num_nz,
    const ipc_ q_num_nz, const ipc_ a_format, const ipc_ q_format,
    const ipc_ sense, const rpc_ offset, const rpc_* col_cost,
    const rpc_* col_lower, const rpc_* col_upper, const rpc_* row_lower,
    const rpc_* row_upper, const ipc_* a_start, const ipc_* a_index,
    const rpc_* a_value, const ipc_* q_start, const ipc_* q_index,
    const rpc_* q_value, rpc_* col_value, rpc_* col_dual,
    rpc_* row_value, rpc_* row_dual, ipc_* col_basis_status,
    ipc_* row_basis_status, ipc_* model_status) { return missing; }

ipc_ Highs_passLp(void* highs, const ipc_ num_col,
                  const ipc_ num_row, const ipc_ num_nz,
                  const ipc_ a_format, const ipc_ sense,
                  const rpc_ offset, const rpc_* col_cost,
                  const rpc_* col_lower, const rpc_* col_upper,
                  const rpc_* row_lower, const rpc_* row_upper,
                  const ipc_* a_start, const ipc_* a_index,
                  const rpc_* a_value) { return missing; }

ipc_ Highs_passHessian(void* highs, const ipc_ dim,
                       const ipc_ num_nz, const ipc_ format,
                       const ipc_* start, const ipc_* index,
                       const rpc_* value) { return missing; }

ipc_ Highs_run(void* highs) { return missing; }

ipc_ Highs_setBoolOptionValue(void* highs, const char* option,
                              const ipc_ value) { return missing; }

ipc_ Highs_setIntOptionValue(void* highs, const char* option,
                             const ipc_ value) { return missing; }

ipc_ Highs_setDoubleOptionValue(void* highs, const char* option,
                                 const rpc_ value) { return missing; }

ipc_ Highs_setStringOptionValue(void* highs, const char* option,
                                const char* value) { return missing; }

ipc_ Highs_getModelStatus(const void* highs) { return missing; }

rpc_ Highs_getObjectiveValue(const void* highs) { return INFINITY; }

ipc_ Highs_getIterationCount(const void* highs) { return missing; }

ipc_ Highs_getIntInfoValue(const void* highs, const char* info,
                               ipc_* value) { return missing; }

ipc_ Highs_getDoubleInfoValue(const void* highs, const char* info,
                                  rpc_* value) { return missing; }

ipc_ Highs_getStringOptionValue(const void* highs, const char* option,
                                char* value) { return missing; }

ipc_ Highs_getSolution(const void* highs, rpc_* col_value,
                       rpc_* col_dual, rpc_* row_value,
                       rpc_* row_dual) { return missing; }

ipc_ Highs_getBasis(const void* highs, ipc_* col_status,
                    ipc_* row_status) { return missing; }
