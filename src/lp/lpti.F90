! THIS VERSION: GALAHAD 5.6 - 2026-12-21 AT 16:08 GMT.
! SPDX-License-Identifier: BSD-3-Clause

#include "galahad_modules.h"

!  Tests of the full-data (import/solve_lp) interface to LP. The problem

!    minimize x_1 - x_2 + x_3
!    subject to 1 <= 2 x_1 + x_2 <= 4, x_2 + x_3 >= 2,
!               -1 <= x_1 <= 1, -10 <= x_2 <= 10, -10 <= x_3 <= 2,

!  whose unique solution is x = ( -1, 6, -4 ), with objective value -11, is
!  solved by every available solver, with A given in co-ordinate, sparse
!  row-wise and dense storage. Solvers that are not available, or that
!  need a linear solver that is not available, are skipped

   PROGRAM GALAHAD_LP_interface_test
   USE GALAHAD_KINDS_precision
   USE GALAHAD_LP_precision
   USE GALAHAD_SYMBOLS
   IMPLICIT NONE

   INTEGER ( KIND = ip_ ), PARAMETER :: n = 3, m = 2, a_ne = 4, ns = 13
   REAL ( KIND = rp_ ), PARAMETER :: infinity = 10.0_rp_ ** 20
   REAL ( KIND = rp_ ), PARAMETER :: f = 0.0_rp_, obj_sol = - 11.0_rp_
   REAL ( KIND = rp_ ), PARAMETER, DIMENSION( n ) ::                           &
     X_sol = (/ - 1.0_rp_, 6.0_rp_, - 4.0_rp_ /)

!  the LP structures are large, and are given the SAVE attribute so that
!  they are not placed on the stack, which may be small (e.g. on Windows)

   TYPE ( LP_control_type ), SAVE :: control
   TYPE ( LP_inform_type ), SAVE :: inform
   TYPE ( LP_full_data_type ), SAVE :: data
   INTEGER ( KIND = ip_ ) :: is, data_storage_type, status, failures
   REAL ( KIND = rp_ ) :: tol, err
   REAL ( KIND = rp_ ), DIMENSION( n ) :: X, Z
   REAL ( KIND = rp_ ), DIMENSION( m ) :: Y, C
   INTEGER ( KIND = ip_ ), DIMENSION( n ) :: X_stat
   INTEGER ( KIND = ip_ ), DIMENSION( m ) :: C_stat
   REAL ( KIND = rp_ ), DIMENSION( n ), PARAMETER ::                           &
     G = (/ 1.0_rp_, - 1.0_rp_, 1.0_rp_ /),                                    &
     X_l = (/ - 1.0_rp_, - 10.0_rp_, - 10.0_rp_ /),                            &
     X_u = (/ 1.0_rp_, 10.0_rp_, 2.0_rp_ /)
   REAL ( KIND = rp_ ), DIMENSION( m ), PARAMETER ::                           &
     C_l = (/ 1.0_rp_, 2.0_rp_ /), C_u = (/ 4.0_rp_, infinity /)
   INTEGER ( KIND = ip_ ), DIMENSION( a_ne ), PARAMETER ::                     &
     A_row = (/ 1, 1, 2, 2 /), A_col = (/ 1, 2, 2, 3 /)
   INTEGER ( KIND = ip_ ), DIMENSION( m + 1 ), PARAMETER ::                    &
     A_ptr = (/ 1, 3, 5 /)
   REAL ( KIND = rp_ ), DIMENSION( a_ne ), PARAMETER ::                        &
     A_val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
   REAL ( KIND = rp_ ), DIMENSION( m * n ), PARAMETER ::                       &
     A_dense = (/ 2.0_rp_, 1.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_, 1.0_rp_ /)
   CHARACTER ( LEN = 14 ), DIMENSION( 3 ), PARAMETER ::                        &
     types = (/ 'coordinate    ', 'sparse_by_rows', 'dense         ' /)
   CHARACTER ( LEN = 8 ), DIMENSION( ns ), PARAMETER ::                        &
     solvers = (/ 'default ', 'lpa     ', 'lpb     ', 'dlp     ',              &
                  'bpmpd   ', 'bqpd    ', 'highs   ', 'e04nqf  ',              &
                  'clarabel', 'scs     ', 'clp     ', 'soplex  ',              &
                  'piqp    ' /)

   failures = 0

!  an unknown solver is rejected

   WRITE( 6, "( /, ' unknown solver test', / )" )
   CALL LP_full_initialize( 'simplex', data, control, inform )
   IF ( inform%status == GALAHAD_error_unknown_solver ) THEN
     WRITE( 6, "( ' unknown solver: status ', I0, ' as expected' )" )          &
       inform%status
   ELSE
     WRITE( 6, "( ' unknown solver: status ', I0, ' FAILED' )" ) inform%status
     failures = failures + 1
   END IF
   CALL LP_full_terminate( data, control, inform )

!  every solver, with every storage format

   WRITE( 6, "( /, ' solver and storage format tests', / )" )

   DO is = 1, ns
     IF ( is > 4 ) THEN
       tol = EPSILON( 1.0_rp_ ) ** ( 1.0_rp_ / 6.0_rp_ )
     ELSE
       tol = EPSILON( 1.0_rp_ ) ** 0.25_rp_
     END IF
     DO data_storage_type = 1, 3
       CALL LP_full_initialize( TRIM( solvers( is ) ), data, control, inform )
       CALL WHICH_sls( control )
       control%infinity = infinity
       X = 0.0_rp_ ; Y = 0.0_rp_ ; Z = 0.0_rp_
       SELECT CASE ( data_storage_type )
       CASE ( 1 )
         CALL LP_import( control, data, status, n, m,                          &
                         'coordinate', a_ne, A_row, A_col, A_ptr )
         CALL LP_solve_lp( data, status, G, f, A_val, C_l, C_u,                &
                           X_l, X_u, X, C, Y, Z, X_stat, C_stat )
       CASE ( 2 )
         CALL LP_import( control, data, status, n, m,                          &
                         'sparse_by_rows', a_ne, A_row, A_col, A_ptr )
         CALL LP_solve_lp( data, status, G, f, A_val, C_l, C_u,                &
                           X_l, X_u, X, C, Y, Z, X_stat, C_stat )
       CASE ( 3 )
         CALL LP_import( control, data, status, n, m,                          &
                         'dense', a_ne, A_row, A_col, A_ptr )
         CALL LP_solve_lp( data, status, G, f, A_dense, C_l, C_u,              &
                           X_l, X_u, X, C, Y, Z, X_stat, C_stat )
       END SELECT
       CALL LP_information( data, inform, status )
       IF ( UNAVAILABLE( is ) ) THEN
         WRITE( 6, "( 1X, A, 1X, A, ': status ', I0, ' skipped' )" )           &
           solvers( is ), types( data_storage_type ), inform%status
       ELSE IF ( inform%status /= GALAHAD_ok ) THEN
         WRITE( 6, "( 1X, A, 1X, A, ': status ', I0, ' FAILED' )" )            &
           solvers( is ), types( data_storage_type ), inform%status
         failures = failures + 1
       ELSE
         err = MAX( ABS( inform%obj - obj_sol ) / ABS( obj_sol ),              &
                    MAXVAL( ABS( X - X_sol ) ) / MAXVAL( ABS( X_sol ) ) )
         IF ( err > tol ) THEN
           WRITE( 6, "( 1X, A, 1X, A, ': error ', ES8.1, ' FAILED' )" )        &
             solvers( is ), types( data_storage_type ), err
           failures = failures + 1
         ELSE
           WRITE( 6, "( 1X, A, 1X, A, ': objective ', F6.1, ' correct' )" )    &
             solvers( is ), types( data_storage_type ), inform%obj
         END IF
       END IF
       CALL LP_full_terminate( data, control, inform )
     END DO
   END DO

   IF ( failures > 0 ) THEN
     WRITE( 6, "( /, 1X, I0, ' tests FAILED' )" ) failures
     STOP 1
   END IF
   WRITE( 6, "( /, ' tests completed' )" )

   CONTAINS

!-*-*-*-*-*-*-*-*-*-*-   U N A V A I L A B L E   F U N C T I O N   -*-*-*-*-*-*-

     LOGICAL FUNCTION UNAVAILABLE( is )

!  is the solver solvers( is ), or the linear solver it needs, unavailable?

     INTEGER ( KIND = ip_ ), INTENT( IN ) :: is
     INTEGER ( KIND = ip_ ) :: sub_status
     SELECT CASE ( is )
     CASE ( 1, 3 )
       sub_status = inform%LPB_inform%status
     CASE ( 2 )
       sub_status = inform%LPA_inform%status
     CASE ( 4 )
       sub_status = inform%DLP_inform%status
     CASE DEFAULT
       sub_status = GALAHAD_ok
     END SELECT
     UNAVAILABLE = inform%status == GALAHAD_unavailable_solver .OR.            &
                   inform%status == GALAHAD_no_licence .OR.                    &
                   sub_status == GALAHAD_error_unknown_solver .OR.             &
                   sub_status == GALAHAD_unavailable_option
     RETURN

!  End of function UNAVAILABLE

     END FUNCTION UNAVAILABLE

!-*-*-*-*-*-*-*-*-*-*-*-   W H I C H _ S L S   S U B R O U T I N E   -*-*-*-*-*-

     SUBROUTINE WHICH_sls( control )

!  use the linear solvers chosen for the tests (by the environment)

     TYPE ( LP_control_type ) :: control
#include "galahad_sls_defaults.h"
     control%LPB_control%FDC_control%use_sls = use_sls
     control%LPB_control%FDC_control%symmetric_linear_solver =                 &
       symmetric_linear_solver
     control%LPB_control%SBLS_control%symmetric_linear_solver =                &
       symmetric_linear_solver
     control%LPB_control%SBLS_control%definite_linear_solver =                 &
       definite_linear_solver
     control%DLP_control%symmetric_linear_solver = symmetric_linear_solver
     control%DLP_control%definite_linear_solver = definite_linear_solver
     control%DLP_control%FDC_control%use_sls = use_sls
     control%DLP_control%FDC_control%symmetric_linear_solver =                 &
       symmetric_linear_solver
     control%DLP_control%SBLS_control%symmetric_linear_solver =                &
       symmetric_linear_solver
     control%DLP_control%SBLS_control%definite_linear_solver =                 &
       definite_linear_solver
     RETURN

!  End of subroutine WHICH_sls

     END SUBROUTINE WHICH_sls

   END PROGRAM GALAHAD_LP_interface_test
