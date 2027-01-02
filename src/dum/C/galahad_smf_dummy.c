/* THIS VERSION: GALAHAD 5.6 - 2027-01-02 AT 08:26 GMT. */
/* SPDX-License-Identifier: BSD-3-Clause */

/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    Dummy C interface to the smf sparse symmetric solver, used when   */
/*    smf is not available. galahad_smf_available returns 0, which      */
/*    GALAHAD_SLS reports as an unavailable solver                       */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */

#include <stddef.h>
#include <stdint.h>

int galahad_smf_available( void ) { return 0; }

int galahad_smf_create( void **session ) {
  *session = NULL;
  return -1;
}

int galahad_smf_analyse( void *session, int n, const int *ptr,
                         const int *row, const int *icntl,
                         const double *cntl, int64_t *info ) {
  (void) session; (void) n; (void) ptr; (void) row; (void) icntl;
  (void) cntl; info[0] = -1;
  return -1;
}

int galahad_smf_factor( void *session, int posdef, const double *val,
                        const int *icntl, const double *cntl,
                        int64_t *info ) {
  (void) session; (void) posdef; (void) val; (void) icntl; (void) cntl;
  info[0] = -1;
  return -1;
}

int galahad_smf_solve( void *session, int job, int nrhs, double *x,
                       int ldx, const int *icntl, const double *cntl ) {
  (void) session; (void) job; (void) nrhs; (void) x; (void) ldx;
  (void) icntl; (void) cntl;
  return -1;
}

void galahad_smf_free( void **session ) { *session = NULL; }
