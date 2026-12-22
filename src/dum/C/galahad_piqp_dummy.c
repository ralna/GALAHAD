/* THIS VERSION: GALAHAD 5.6 - 2026-12-21 AT 16:08 GMT. */
/* SPDX-License-Identifier: BSD-3-Clause */

/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    Dummy C interface to the PIQP quadratic programming solver, used  */
/*    when PIQP is not available. galahad_piqp_available returns 0,      */
/*    which GALAHAD_PIQP reports as an unavailable solver                */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */

int galahad_piqp_available( void ) { return 0; }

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
  (void) n; (void) p; (void) m; (void) h_ne; (void) h_ptr; (void) h_row;
  (void) h_val; (void) g; (void) a_ne; (void) a_ptr; (void) a_row;
  (void) a_val; (void) b; (void) c_ne; (void) c_ptr; (void) c_row;
  (void) c_val; (void) c_l; (void) c_u; (void) x_l; (void) x_u;
  (void) eps_abs; (void) eps_rel; (void) check_gap; (void) eps_gap_abs;
  (void) eps_gap_rel; (void) max_iter; (void) preconditioner_iter;
  (void) verbose; (void) x; (void) y; (void) z_l; (void) z_u; (void) z_bl;
  (void) z_bu;
  *status = 0;
  *iter = 0;
  *obj = 0.0;
  *time = 0.0;
  return -2;
}
