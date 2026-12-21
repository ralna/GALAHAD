/* THIS VERSION: GALAHAD 5.6 - 2026-12-21 AT 13:54 GMT. */
/* SPDX-License-Identifier: BSD-3-Clause */

/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    C interface to the SoPlex linear programming solver, called by    */
/*    the GALAHAD_SOPLEX Fortran module. The problem is passed in        */
/*    zero-based compressed-column format, and loaded into SoPlex        */
/*    through its C++ API (SoPlex's own C API only accepts dense         */
/*    columns). This file is only compiled if SoPlex is available;       */
/*    otherwise the dummy src/dum/C/galahad_soplex_dummy.c is used       */
/*                                                                       */
/*    Nick Gould, for GALAHAD productions, December 2026                 */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */

#include <soplex.h>

using namespace soplex;

extern "C" {

/* the interface is available */

int galahad_soplex_available( void ) { return 1; }

/*
 * Solve the LP
 *
 *   minimize g^T x subject to c_l <= A x <= c_u and x_l <= x <= x_u
 *
 * where A is n by m, stored by columns in a_ptr, a_row and a_val (zero-based
 * indices). Bounds whose modulus is at least 1e+100 (SoPlex's infinity) are
 * infinite. The integer controls are the SoPlex verbosity (0-5), algorithm
 * (0 primal, 1 dual), iteration limit (-1 unlimited), scaler (0-5),
 * simplifier (0-3) and exact (non-zero for an exact rational solve), and
 * the real controls are the primal and dual feasibility tolerances and
 * the time limit (negative for unlimited). On return, x, c (= A x), y and
 * z hold the solution (if SoPlex has one; *has_solution is then non-zero),
 * with g = A^T y + z, and soplex_status, iter and obj (= g^T x) are set.
 * The return value is 0 if SoPlex completed, and -1 if it threw an
 * exception
 */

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
  *has_solution = 0;
  *soplex_status = 0;
  *iter = 0;
  *obj = 0.0;
  *solve_time = 0.0;
  try {
    SoPlex so;

/*  set the controls */

    so.setIntParam( SoPlex::VERBOSITY, verbosity );
    so.setIntParam( SoPlex::OBJSENSE, SoPlex::OBJSENSE_MINIMIZE );
    so.setIntParam( SoPlex::ALGORITHM, algorithm == 0 ?
                    SoPlex::ALGORITHM_PRIMAL : SoPlex::ALGORITHM_DUAL );
    so.setIntParam( SoPlex::ITERLIMIT, iteration_limit );
    so.setIntParam( SoPlex::SCALER, scaler );
    so.setIntParam( SoPlex::SIMPLIFIER, simplifier );
    if ( time_limit >= 0.0 ) so.setRealParam( SoPlex::TIMELIMIT, time_limit );

/*  an exact solve uses rational arithmetic with zero tolerances */

    if ( exact ) {
      so.setIntParam( SoPlex::SOLVEMODE, SoPlex::SOLVEMODE_RATIONAL );
      so.setIntParam( SoPlex::SYNCMODE, SoPlex::SYNCMODE_AUTO );
      so.setRealParam( SoPlex::FEASTOL, 0.0 );
      so.setRealParam( SoPlex::OPTTOL, 0.0 );
    } else {
      so.setRealParam( SoPlex::FEASTOL, feasibility_tolerance );
      so.setRealParam( SoPlex::OPTTOL, optimality_tolerance );
    }

/*  add the rows, initially empty, with their bounds */

    double infinity = so.realParam( SoPlex::INFTY );
    DSVectorReal empty( 0 );
    LPRowSetReal rows( m, 0 );
    for ( int i = 0; i < m; i++ ) {
      double lower = c_l[i] <= - infinity ? - infinity : c_l[i];
      double upper = c_u[i] >= infinity ? infinity : c_u[i];
      rows.add( lower, empty, upper );
    }
    so.addRowsReal( rows );

/*  add the columns, with their objective coefficients and bounds */

    int a_ne = a_ptr[n];
    LPColSetReal cols( n, a_ne );
    DSVectorReal col( 0 );
    for ( int j = 0; j < n; j++ ) {
      col.clear( );
      for ( int k = a_ptr[j]; k < a_ptr[j+1]; k++ )
        col.add( a_row[k], a_val[k] );
      double lower = x_l[j] <= - infinity ? - infinity : x_l[j];
      double upper = x_u[j] >= infinity ? infinity : x_u[j];
      cols.add( g[j], lower, col, upper );
    }
    so.addColsReal( cols );

/*  solve the problem */

    *soplex_status = (int) so.optimize( );
    *iter = so.numIterations( );
    *solve_time = so.solveTime( );

/*  recover the solution */

    if ( so.hasSol( ) ) {
      *has_solution = 1;
      *obj = so.objValueReal( );
      if ( n > 0 ) {
        so.getPrimalReal( x, n );
        so.getRedCostReal( z, n );
      }
      if ( m > 0 ) {
        so.getSlacksReal( c, m );
        so.getDualReal( y, m );
      }
    }
    return 0;
  } catch ( ... ) {
    return -1;
  }
}

}
