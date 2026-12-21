/* THIS VERSION: GALAHAD 5.6 - 2026-12-21 AT 13:54 GMT. */
/* SPDX-License-Identifier: BSD-3-Clause */

/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    Dummy C interface to the SoPlex linear programming solver, used   */
/*    when SoPlex is not available. galahad_soplex_available returns     */
/*    0, which GALAHAD_SOPLEX reports as an unavailable solver           */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */

int galahad_soplex_available( void ) { return 0; }

int galahad_soplex_solve( int n, int m, const int *a_ptr, const int *a_row,
                          const double *a_val, const double *g,
                          const double *x_l, const double *x_u,
                          const double *c_l, const double *c_u,
                          int verbosity, int algorithm, int iteration_limit,
                          int scaler, int simplifier, int exact,
                          double feasibility_tolerance,
                          double optimality_tolerance, double time_limit,
                          double *x, double *c, double *y, double *z,
                          int *has_solution, int *soplex_status, int *iter,
                          double *obj, double *solve_time ) {
  (void) n; (void) m; (void) a_ptr; (void) a_row; (void) a_val; (void) g;
  (void) x_l; (void) x_u; (void) c_l; (void) c_u; (void) verbosity;
  (void) algorithm; (void) iteration_limit; (void) scaler;
  (void) simplifier; (void) exact; (void) feasibility_tolerance;
  (void) optimality_tolerance; (void) time_limit; (void) x; (void) c;
  (void) y; (void) z;
  *has_solution = 0;
  *soplex_status = 0;
  *iter = 0;
  *obj = 0.0;
  *solve_time = 0.0;
  return -2;
}
