/* THIS VERSION: GALAHAD 5.6 - 2026-12-21 AT 16:08 GMT. */
/* SPDX-License-Identifier: BSD-3-Clause */

/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    C interface to the PIQP quadratic programming solver, called by   */
/*    the GALAHAD_PIQP Fortran module. PIQP solves                       */
/*                                                                       */
/*       minimize 1/2 x^T P x + c^T x  subject to  A x = b,              */
/*                h_l <= G x <= h_u  and  x_l <= x <= x_u,               */
/*                                                                       */
/*    where P is given by its upper triangle. All matrices are passed    */
/*    in zero-based compressed-column format, and the settings and the   */
/*    solution as plain values and arrays, so that PIQP's structures     */
/*    need not be replicated in Fortran. This file is only compiled if   */
/*    PIQP is available; otherwise src/dum/C/galahad_piqp_dummy.c is     */
/*    used                                                               */
/*                                                                       */
/*    Nick Gould, for GALAHAD productions, December 2026                 */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */

#include <stddef.h>
#include <piqp_c/piqp.h>

/* the interface is available */

int galahad_piqp_available( void ) { return 1; }

/* bounds whose modulus is at least PIQP_INF are infinite */

static piqp_float galahad_piqp_bound( double v ) {
  if ( v >= PIQP_INF ) return PIQP_INF;
  if ( v <= - PIQP_INF ) return - PIQP_INF;
  return v;
}

/*
 * Solve the QP. P (n by n, upper triangle), A (p by n) and G (m by n) are
 * given by their numbers of entries and column pointers, row indices and
 * values; P must be given (with h_ne = 0 and h_ptr all zero if it is zero),
 * while A and G are ignored if p or m is zero. The bound arrays c_l, c_u,
 * x_l and x_u are overwritten by their values capped at PIQP's infinity.
 * On return, x, y (p), z_l and z_u (m), and z_bl and z_bu (n) hold PIQP's
 * solution, for which P x + c + A^T y + G^T ( z_u - z_l ) + z_bu - z_bl = 0,
 * and status, iter, obj (= 1/2 x^T P x + c^T x) and time are set. The
 * return value is 0 if PIQP was called, and -1 if its setup failed
 */

int galahad_piqp_solve( int n, int p, int m,
                        int h_ne, int *h_ptr, int *h_row, double *h_val,
                        double *g,
                        int a_ne, int *a_ptr, int *a_row, double *a_val,
                        double *b,
                        int c_ne, int *c_ptr, int *c_row, double *c_val,
                        double *c_l, double *c_u, double *x_l, double *x_u,
                        double eps_abs, double eps_rel, int check_gap,
                        double eps_gap_abs, double eps_gap_rel,
                        int max_iter, int preconditioner_iter, int verbose,
                        double *x, double *y, double *z_l, double *z_u,
                        double *z_bl, double *z_bu,
                        int *status, int *iter, double *obj,
                        double *time ) {
  piqp_csc P, A, G;
  piqp_settings settings;
  piqp_workspace *work = NULL;
  piqp_data_sparse data;
  int i;

  *status = 0;
  *iter = 0;
  *obj = 0.0;
  *time = 0.0;

/*  cap the bounds at PIQP's infinity */

  for ( i = 0; i < m; i++ ) {
    c_l[i] = galahad_piqp_bound( c_l[i] );
    c_u[i] = galahad_piqp_bound( c_u[i] );
  }
  for ( i = 0; i < n; i++ ) {
    x_l[i] = galahad_piqp_bound( x_l[i] );
    x_u[i] = galahad_piqp_bound( x_u[i] );
  }

/*  describe the matrices */

  P.m = n; P.n = n; P.nnz = h_ne; P.p = h_ptr; P.i = h_row; P.x = h_val;
  A.m = p; A.n = n; A.nnz = a_ne; A.p = a_ptr; A.i = a_row; A.x = a_val;
  G.m = m; G.n = n; G.nnz = c_ne; G.p = c_ptr; G.i = c_row; G.x = c_val;

/*  set up the problem data */

  data.n = n; data.p = p; data.m = m;
  data.P = &P; data.c = g;
  data.A = p > 0 ? &A : NULL;
  data.b = p > 0 ? b : NULL;
  data.G = m > 0 ? &G : NULL;
  data.h_l = m > 0 ? c_l : NULL;
  data.h_u = m > 0 ? c_u : NULL;
  data.x_l = x_l; data.x_u = x_u;

/*  set the controls */

  piqp_set_default_settings_sparse( &settings );
  settings.eps_abs = eps_abs;
  settings.eps_rel = eps_rel;
  settings.check_duality_gap = check_gap;
  settings.eps_duality_gap_abs = eps_gap_abs;
  settings.eps_duality_gap_rel = eps_gap_rel;
  settings.max_iter = max_iter;
  settings.preconditioner_iter = preconditioner_iter;
  settings.verbose = verbose;
  settings.compute_timings = 1;

/*  solve the problem */

  piqp_setup_sparse( &work, &data, &settings );
  if ( work == NULL ) return -1;
  *status = (int) piqp_solve( work );

/*  recover the solution */

  *iter = (int) work->result->info.iter;
  *obj = work->result->info.primal_obj;
  *time = work->result->info.run_time;
  for ( i = 0; i < n; i++ ) {
    x[i] = work->result->x[i];
    z_bl[i] = work->result->z_bl[i];
    z_bu[i] = work->result->z_bu[i];
  }
  for ( i = 0; i < p; i++ ) y[i] = work->result->y[i];
  for ( i = 0; i < m; i++ ) {
    z_l[i] = work->result->z_l[i];
    z_u[i] = work->result->z_u[i];
  }
  piqp_cleanup( work );
  return 0;
}
