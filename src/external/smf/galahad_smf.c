/* THIS VERSION: GALAHAD 5.6 - 2027-01-02 AT 08:26 GMT. */
/* SPDX-License-Identifier: BSD-3-Clause */

/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    C interface to the smf sparse symmetric solver, called by the     */
/*    GALAHAD_SLS Fortran module. smf factorizes a sparse symmetric      */
/*    matrix, given by the lower triangle of its columns in zero-based   */
/*    compressed-column format, as P A P^T = L D L^T. The controls and   */
/*    statistics are passed as plain arrays, so that smf's structures    */
/*    need not be replicated in Fortran. smf handles only double         */
/*    precision reals and 32-bit integers. This file is only compiled    */
/*    if smf is available; otherwise src/dum/C/galahad_smf_dummy.c is    */
/*    used                                                               */
/*                                                                       */
/*    icntl[0] ordering (SMF_ORDER_*)   cntl[0] relative pivot threshold */
/*    icntl[1] scaling (SMF_SCALE_*)    cntl[1] zero-pivot threshold     */
/*    icntl[2] node amalgamation                                         */
/*    icntl[3] threads (0 = automatic)                                   */
/*    icntl[4] print level                                               */
/*                                                                       */
/*    info[0] smf status             info[8] largest supernode           */
/*    info[1] positive eigenvalues   info[9] depth of assembly tree      */
/*    info[2] negative eigenvalues   info[10] number of supernodes       */
/*    info[3] zero eigenvalues       info[11] perturbed pivots           */
/*    info[4] rank                   info[12] entries in the factors     */
/*    info[5] delayed pivots         info[13] flops in the factorization */
/*    info[6] 2x2 pivots             info[14] ordering used              */
/*    info[7] largest front          info[15] 1 if the inertia is exact  */
/*                                                                       */
/*    Nick Gould, for GALAHAD productions, January 2027                  */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */

#include <stddef.h>
#include <stdint.h>
#include <smf/smf_c.h>

#define GALAHAD_SMF_LINFO 16

/* the interface is available */

int galahad_smf_available( void ) { return 1; }

/* set smf's controls from icntl and cntl */

static void galahad_smf_control( const int *icntl, const double *cntl,
                                 smf_ipm_control_t *ctrl ) {
  smf_ipm_default_control( ctrl );
  ctrl->ordering = icntl[0];
  ctrl->scaling = icntl[1];
  ctrl->nemin = icntl[2];
  ctrl->num_threads = icntl[3];
  ctrl->print_level = icntl[4];
  ctrl->pivoting = SMF_PIVOTING_THRESHOLD;
  ctrl->continue_on_singular = 1;
  ctrl->u = cntl[0];
  ctrl->small = cntl[1];
}

/* copy smf's statistics to info */

static void galahad_smf_info( const smf_ipm_info_t *inf, int status,
                              int64_t *info ) {
  int i;
  for ( i = 0; i < GALAHAD_SMF_LINFO; i++ ) info[i] = 0;
  info[0] = status;
  info[1] = inf->num_pos;
  info[2] = inf->num_neg;
  info[3] = inf->num_zero;
  info[4] = inf->matrix_rank;
  info[5] = inf->num_delay;
  info[6] = inf->num_two;
  info[7] = inf->maxfront;
  info[8] = inf->maxsupernode;
  info[9] = inf->maxdepth;
  info[10] = inf->num_sup;
  info[11] = inf->static_pivots;
  info[12] = inf->num_factor;
  info[13] = inf->num_flops;
  info[14] = inf->ordering_used;
  info[15] = inf->inertia_exact;
}

/* create a session, returning smf's status */

int galahad_smf_create( void **session ) {
  smf_ipm_session_t s = NULL;
  int status = smf_ipm_create( &s );
  *session = (void *) s;
  return status;
}

/* store the structure of the matrix of order n (column pointers ptr and
   row indices row, zero based). The symbolic analysis is deferred to the
   first factorization, so that the ordering and scaling may use the values */

int galahad_smf_analyse( void *session, int n, const int *ptr,
                         const int *row, const int *icntl,
                         const double *cntl, int64_t *info ) {
  smf_ipm_control_t ctrl;
  smf_ipm_info_t inf;
  int status;
  galahad_smf_control( icntl, cntl, &ctrl );
  inf.struct_size = (int) sizeof( inf );
  status = smf_ipm_analyse( (smf_ipm_session_t) session, n, ptr, row,
                            NULL, &ctrl, &inf );
  galahad_smf_info( &inf, status, info );
  return status;
}

/* factorize the matrix with values val (in the order of the entries given
   to galahad_smf_analyse); posdef is nonzero if A is positive definite */

int galahad_smf_factor( void *session, int posdef, const double *val,
                        const int *icntl, const double *cntl,
                        int64_t *info ) {
  smf_ipm_control_t ctrl;
  smf_ipm_info_t inf;
  int status;
  galahad_smf_control( icntl, cntl, &ctrl );
  inf.struct_size = (int) sizeof( inf );
  status = smf_ipm_factor( (smf_ipm_session_t) session,
                           posdef ? SMF_POSDEF : SMF_INDEF, val, &ctrl,
                           &inf, NULL );
  galahad_smf_info( &inf, status, info );
  return status;
}

/* solve with the nrhs right-hand sides in x (leading dimension ldx), which
   are overwritten by the solutions. job is 0 for A, 1 for P L, 2 for D and
   3 for (P L)^T */

int galahad_smf_solve( void *session, int job, int nrhs, double *x,
                       int ldx, const int *icntl, const double *cntl ) {
  smf_ipm_control_t ctrl;
  int smf_job;
  galahad_smf_control( icntl, cntl, &ctrl );
  switch ( job ) {
    case 1 : smf_job = SMF_SOLVE_FORWARD; break;
    case 2 : smf_job = SMF_SOLVE_DIAGONAL; break;
    case 3 : smf_job = SMF_SOLVE_BACKWARD; break;
    default : smf_job = SMF_SOLVE_FULL;
  }
  return smf_ipm_solve( (smf_ipm_session_t) session, smf_job, nrhs, x,
                        ldx, &ctrl, NULL );
}

/* release the session */

void galahad_smf_free( void **session ) {
  smf_ipm_session_t s = (smf_ipm_session_t) *session;
  if ( s != NULL ) smf_ipm_free( &s );
  *session = NULL;
}
