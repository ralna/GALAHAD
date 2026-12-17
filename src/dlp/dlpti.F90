! THIS VERSION: GALAHAD 5.6 - 2026-12-17 AT 16:22 GMT.

#include "galahad_modules.h"

!  test the interface to DLP that hides the derived problem type, as used
!  by the C, Python and Julia interfaces. The linear program
!
!    minimize g^T x + f subject to c_l <= A x <= c_u and x_l <= x <= x_u,
!
!  with n = 3, m = 2, g = (0,2,0), f = 1, A = (2 1 0), c_l = (1,2),
!                                            (0 1 1)
!  c_u = (2,2), x_l = (-1,-inf,-inf) and x_u = (1,inf,2), has optimal
!  value 1. It is imported once for each storage scheme, and solved twice,
!  the second time with g = (1,2,0), for which the optimal value is 3/2

   PROGRAM GALAHAD_DLP_interface_test
   USE GALAHAD_KINDS_precision
   USE GALAHAD_DLP_precision
   USE GALAHAD_SYMBOLS
   IMPLICIT NONE
   REAL ( KIND = rp_ ), PARAMETER :: zero = 0.0_rp_
   REAL ( KIND = rp_ ), PARAMETER :: one = 1.0_rp_
   REAL ( KIND = rp_ ), PARAMETER :: two = 2.0_rp_
   REAL ( KIND = rp_ ), PARAMETER :: infinity = 10.0_rp_ ** 20
   REAL ( KIND = rp_ ), PARAMETER :: tol = EPSILON( one ) ** 0.25_rp_
   TYPE ( DLP_control_type ) :: control
   TYPE ( DLP_inform_type ) :: inform
   TYPE ( DLP_full_data_type ) :: data
   INTEGER ( KIND = ip_ ) :: n, m, A_ne, A_dense_ne
   INTEGER ( KIND = ip_ ) :: data_storage_type, solve, status, errors
   REAL ( KIND = rp_ ) :: f
   REAL ( KIND = rp_ ), DIMENSION( 2 ) :: f_opt
   REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: X, Z, X_l, X_u, G
   REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: Y, C, C_l, C_u
   INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: A_row, A_col, A_ptr
   INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: A_row_c, A_ptr_c
   REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: A_val, A_val_c
   REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: A_dense, A_dense_c
   INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: C_stat, X_stat
   CHARACTER ( len = 2 ) :: st

!  set up problem data

   n = 3 ;  m = 2 ; A_ne = 4 ; A_dense_ne = m * n
   f = one
   f_opt = (/ one, 1.5_rp_ /)
   ALLOCATE( X( n ), Z( n ), X_l( n ), X_u( n ), G( n ), X_stat( n ) )
   ALLOCATE( C( m ), Y( m ), C_l( m ), C_u( m ), C_stat( m ) )
   C_l = (/ one, two /)
   C_u = (/ two, two /)
   X_l = (/ - one, - infinity, - infinity /)
   X_u = (/ one, infinity, two /)

!  A by rows (co-ordinate and sparse by rows) ...

   ALLOCATE( A_val( A_ne ), A_row( A_ne ), A_col( A_ne ), A_ptr( m + 1 ) )
   A_val = (/ two, one, one, one /)
   A_row = (/ 1, 1, 2, 2 /)
   A_col = (/ 1, 2, 2, 3 /)
   A_ptr = (/ 1, 3, 5 /)

!  ... by columns ...

   ALLOCATE( A_val_c( A_ne ), A_row_c( A_ne ), A_ptr_c( n + 1 ) )
   A_val_c = (/ two, one, one, one /)
   A_row_c = (/ 1, 1, 2, 2 /)
   A_ptr_c = (/ 1, 2, 4, 5 /)

!  ... and dense by rows and by columns

   ALLOCATE( A_dense( A_dense_ne ), A_dense_c( A_dense_ne ) )
   A_dense = (/ two, one, zero, zero, one, one /)
   A_dense_c = (/ two, zero, one, one, zero, one /)

!  =====================================
!  basic test of various storage formats
!  =====================================

   WRITE( 6, "( /, ' basic tests of lp storage formats', / )" )

   errors = 0
   DO data_storage_type = 1, 5
     CALL DLP_initialize( data, control, inform )
     CALL WHICH_sls( control )
     SELECT CASE ( data_storage_type )
     CASE ( 1 ) ! sparse co-ordinate storage
       st = ' C'
       CALL DLP_import( control, data, status, n, m,                           &
                        'coordinate', A_ne, A_row, A_col, A_ptr )
     CASE ( 2 ) ! sparse by rows
       st = ' R'
       CALL DLP_import( control, data, status, n, m,                           &
                        'sparse_by_rows', A_ne, A_row, A_col, A_ptr )
     CASE ( 3 ) ! sparse by columns
       st = 'SC'
       CALL DLP_import( control, data, status, n, m,                           &
                        'sparse_by_columns', A_ne, A_row_c, A_col, A_ptr_c )
     CASE ( 4 ) ! dense
       st = ' D'
       CALL DLP_import( control, data, status, n, m,                           &
                        'dense', A_dense_ne, A_row, A_col, A_ptr )
     CASE ( 5 ) ! dense by columns
       st = 'DC'
       CALL DLP_import( control, data, status, n, m,                           &
                        'dense_by_columns', A_dense_ne, A_row, A_col, A_ptr )
     END SELECT
     IF ( status /= GALAHAD_ok ) THEN
       WRITE( 6, "( A2, ': DLP_import exit status = ', I0 ) " ) st, status
       errors = errors + 1
       CALL DLP_terminate( data, control, inform )
       CYCLE
     END IF

!  solve the problem twice, the second time with a different g

     DO solve = 1, 2
       IF ( solve == 1 ) THEN
         G = (/ zero, two, zero /)
       ELSE
         G = (/ one, two, zero /)
       END IF
       X = zero ; Y = zero ; Z = zero ! start from zero
       SELECT CASE ( data_storage_type )
       CASE ( 1, 2 )
         CALL DLP_solve_lp( data, status, G, f, A_val, C_l, C_u,               &
                            X_l, X_u, X, C, Y, Z, X_stat, C_stat )
       CASE ( 3 )
         CALL DLP_solve_lp( data, status, G, f, A_val_c, C_l, C_u,             &
                            X_l, X_u, X, C, Y, Z, X_stat, C_stat )
       CASE ( 4 )
         CALL DLP_solve_lp( data, status, G, f, A_dense, C_l, C_u,             &
                            X_l, X_u, X, C, Y, Z, X_stat, C_stat )
       CASE ( 5 )
         CALL DLP_solve_lp( data, status, G, f, A_dense_c, C_l, C_u,           &
                            X_l, X_u, X, C, Y, Z, X_stat, C_stat )
       END SELECT
       CALL DLP_information( data, inform, status )

!  the linear solver chosen for the tests may not be available, or may not
!  provide what is needed (PaStiX, for example, cannot provide the pivots)

       IF ( inform%status == GALAHAD_error_unknown_solver .OR.                 &
            inform%status == GALAHAD_unavailable_option ) THEN
         WRITE( 6, "( A2, ' solve ', I0, ': status ', I0, ' skipped' )" )      &
           st, solve, inform%status
         EXIT
       ELSE IF ( inform%status == GALAHAD_ok .AND.                             &
            ABS( inform%obj - f_opt( solve ) ) <= tol ) THEN
         WRITE( 6, "( A2, ' solve ', I0, ':', I6, ' iterations. Optimal',      &
        &  ' objective value = ', F5.2, ' status = ', I0 )" )                  &
           st, solve, inform%iter, inform%obj, inform%status
       ELSE
         WRITE( 6, "( A2, ' solve ', I0, ': DLP_solve exit status = ', I0,     &
        &  ', objective value = ', ES12.4, ' FAILED' )" )                      &
           st, solve, inform%status, inform%obj
         errors = errors + 1
       END IF
     END DO
     CALL DLP_terminate( data, control, inform )  ! delete internal workspace
   END DO

!  an unknown storage scheme is reported

   CALL DLP_initialize( data, control, inform )
   CALL WHICH_sls( control )
   CALL DLP_import( control, data, status, n, m,                               &
                    'unknown', A_ne, A_row, A_col, A_ptr )
   IF ( status == GALAHAD_error_unknown_storage ) THEN
     WRITE( 6, "( /, ' unknown storage scheme: status = ', I0 )" ) status
   ELSE
     WRITE( 6, "( /, ' unknown storage scheme: status = ', I0, ' FAILED' )" ) &
       status
     errors = errors + 1
   END IF
   CALL DLP_terminate( data, control, inform )

   DEALLOCATE( X, C, G, Y, Z, X_l, X_u, C_l, C_u, X_stat, C_stat )
   DEALLOCATE( A_val, A_row, A_col, A_ptr, A_val_c, A_row_c, A_ptr_c )
   DEALLOCATE( A_dense, A_dense_c )
   IF ( errors /= 0 ) THEN
     WRITE( 6, "( /, ' ', I0, ' tests FAILED' )" ) errors
     STOP 1
   END IF
   WRITE( 6, "( /, ' tests completed' )" )

   CONTAINS
     SUBROUTINE WHICH_sls( control )
     TYPE ( DLP_control_type ) :: control
#include "galahad_sls_defaults.h"
     control%symmetric_linear_solver = symmetric_linear_solver
     control%definite_linear_solver = definite_linear_solver
     control%FDC_control%use_sls = use_sls
     control%FDC_control%symmetric_linear_solver = symmetric_linear_solver
     control%SBLS_control%symmetric_linear_solver = symmetric_linear_solver
     control%SBLS_control%definite_linear_solver = definite_linear_solver
     END SUBROUTINE WHICH_sls
   END PROGRAM GALAHAD_DLP_interface_test
