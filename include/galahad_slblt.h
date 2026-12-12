//* \file galahad_slblt.h */
/**
 * \version   GALAHAD 5.6 - 2026-12-12 AT 12:53 GMT
 */

#ifdef __cplusplus
extern "C" {
#else
#include <stdbool.h>
#include <stdint.h>
#endif

// include guard
#ifndef GALAHAD_SLBLT_H
#define GALAHAD_SLBLT_H

// precision
#include "galahad_precision.h"
#include "galahad_cfunctions.h"

// required packages
#include "galahad_nodend.h"

/************************************
 * Derived types
 ************************************/

struct slblt_control_type {
   ipc_ array_base; // Not in Fortran type
   ipc_ print_level;
   ipc_ out;
   ipc_ error;
   ipc_ warning;
   ipc_ ordering;
   ipc_ nemin;
   bool ignore_numa;
   real_sp_ max_load_inbalance;
   ipc_ scaling;
   int64_t small_subtree_threshold;
   ipc_ block_size;
   bool action;
   ipc_ pivot_method;
   rpc_ absolute_pivot_tolerance;
   rpc_ relative_pivot_tolerance;
   struct nodend_control_type nodend_control;
   rpc_ multiplier;
   real_sp_ min_loadbalance;
   ipc_ failed_pivot_method;
   // char unused[80]; // Allow for future expansion
};

struct slblt_inform_type {
   ipc_ status;
   ipc_ matrix_dup;
   ipc_ matrix_missing_diag;
   ipc_ matrix_outrange;
   ipc_ matrix_rank;
   ipc_ maxdepth;
   ipc_ maxfront;
   ipc_ maxsupernode;
   ipc_ num_delay;
   int64_t num_factor;
   int64_t num_flops;
   ipc_ num_neg;
   ipc_ num_sup;
   ipc_ num_two;
   ipc_ alloc_status;
   char bad_alloc[81];
   struct nodend_inform_type nodend_inform;
   ipc_ not_first_pass;
   ipc_ not_second_pass;
   ipc_ nparts;
   int64_t flops;
   // char unused[76]; // Allow for future expansion
};

/************************************
 * Basic subroutines
 ************************************/

/* Initialize control to defaults */
void slblt_default_control(struct slblt_control_type *control);
/* Perform analysis phase for CSC data */
void slblt_analyse(bool check, ipc_ n, ipc_ *order, const int64_t *ptr,
      const ipc_ *row, const rpc_ *val, void **akeep,
      const struct slblt_control_type *control,
      struct slblt_inform_type *inform);
void slblt_analyse_ptr32(bool check, ipc_ n, ipc_ *order, const ipc_ *ptr,
      const ipc_ *row, const rpc_ *val, void **akeep,
      const struct slblt_control_type *control,
      struct slblt_inform_type *inform);
/* Perform analysis phase for coordinate data */
void slblt_analyse_coord(ipc_ n, ipc_ *order, int64_t ne, const ipc_ *row,
      const ipc_ *col, const rpc_ *val, void **akeep,
      const struct slblt_control_type *control,
      struct slblt_inform_type *inform);
/* Perform numerical factorization */
void slblt_factor(bool posdef, const int64_t *ptr, const ipc_ *row,
      const rpc_ *val, rpc_ *scale, void *akeep, void **fkeep,
      const struct slblt_control_type *control,
      struct slblt_inform_type *inform);
void slblt_factor_ptr32(bool posdef, const ipc_ *ptr, const ipc_ *row,
      const rpc_ *val, rpc_ *scale, void *akeep, void **fkeep,
      const struct slblt_control_type *control,
      struct slblt_inform_type *inform);
/* Perform triangular solve(s) for single rhs */
void slblt_solve1(ipc_ job, rpc_ *x1, void *akeep, void *fkeep,
      const struct slblt_control_type *control,
      struct slblt_inform_type *inform);
/* Perform triangular solve(s) for one or more rhs */
void slblt_solve(ipc_ job, ipc_ nrhs, rpc_ *x, ipc_ ldx, void *akeep,
      void *fkeep, const struct slblt_control_type *control,
      struct slblt_inform_type *inform);
/* Free memory */
ipc_ slblt_free_akeep(void **akeep);
ipc_ slblt_free_fkeep(void **fkeep);
ipc_ slblt_free(void **akeep, void **fkeep);

/************************************
 * Advanced subroutines
 ************************************/

/* Retrieve information on pivots (positive-definite case) */
void slblt_enquire_posdef(const void *akeep, const void *fkeep,
      const struct slblt_control_type *control,
      struct slblt_inform_type *inform, rpc_ *d);
/* Retrieve information on pivots (indefinite case) */
void slblt_enquire_indef(const void *akeep, const void *fkeep,
      const struct slblt_control_type *control,
      struct slblt_inform_type *inform, ipc_ *piv_order, rpc_ *d);
/* Alter pivots (indefinite case only) */
void slblt_alter(const rpc_ *d, const void *akeep, void *fkeep,
      const struct slblt_control_type *control,
      struct slblt_inform_type *inform);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif // GALAHAD_SLBLT_H
