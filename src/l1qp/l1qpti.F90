! THIS VERSION: GALAHAD 5.6 - 2026-12-07 AT 11:23 GMT.
#include "galahad_modules.h"
   PROGRAM GALAHAD_L1QP_interface_test
   USE GALAHAD_KINDS_precision
   USE GALAHAD_L1QP_precision
   USE GALAHAD_SYMBOLS, ONLY: GALAHAD_error_unknown_solver,                    &
                              GALAHAD_unavailable_option
   IMPLICIT NONE
   REAL ( KIND = rp_ ), PARAMETER :: infinity = 10.0_rp_ ** 20
   INTEGER ( KIND = ip_ ), PARAMETER :: nst = 9
   TYPE ( L1QP_control_type ) :: control
   TYPE ( L1QP_inform_type ) :: inform
   TYPE ( L1QP_full_data_type ), SAVE :: data
   INTEGER ( KIND = ip_ ) :: n, m, A_ne, H_ne
   INTEGER ( KIND = ip_ ) :: data_storage_type, status, pass, failures
   REAL ( KIND = rp_ ) :: f, rho, tol, err, obj_first
   REAL ( KIND = rp_ ), DIMENSION( 2, 2 ) :: obj_ref
   REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: X, Z, X_l, X_u, G
   REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: Y, C, C_l, C_u
   INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: A_row, A_col, A_ptr
   INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: A_row_c, A_ptr_c
   INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: A_row_o, A_col_o
   REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: A_val, A_dense
   REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: A_val_c, A_val_o
   REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: A_dense_c
   INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: H_row, H_col, H_ptr
   REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: H_val, H_dense, H_diag
   REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: H_zero, H_dense_c
   INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: C_stat, X_stat
   CHARACTER ( LEN = 2 ) :: st

!  set up problem data. H is the identity, so that every storage scheme
!  describes the same problem, and A = ( 2 1 0 / 0 3 1 ). The co-ordinate
!  entries of A are given in reverse order, and the entries in column 2 of A
!  stored by columns with the row indices decreasing, so that a re-solve
!  that put the values in the wrong order would show

   n = 3 ; m = 2 ; A_ne = 4 ; H_ne = 3
   f = 1.0_rp_
   ALLOCATE( X( n ), Z( n ), X_l( n ), X_u( n ), G( n ), X_stat( n ) )
   ALLOCATE( C( m ), Y( m ), C_l( m ), C_u( m ), C_stat( m ) )
   G = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_ /)
   C_l = (/ 1.0_rp_, 2.0_rp_ /)
   C_u = (/ 2.0_rp_, 2.0_rp_ /)
   X_l = (/ - 1.0_rp_, - infinity, - infinity /)
   X_u = (/ 1.0_rp_, infinity, 2.0_rp_ /)
   ALLOCATE( A_val( A_ne ), A_row( A_ne ), A_col( A_ne ), A_ptr( m + 1 ) )
   A_val = (/ 2.0_rp_, 1.0_rp_, 3.0_rp_, 1.0_rp_ /)
   A_row = (/ 1, 1, 2, 2 /)
   A_col = (/ 1, 2, 2, 3 /)
   A_ptr = (/ 1, 3, 5 /)
   ALLOCATE( A_val_o( A_ne ), A_row_o( A_ne ), A_col_o( A_ne ) )
   A_val_o = (/ 1.0_rp_, 3.0_rp_, 1.0_rp_, 2.0_rp_ /)
   A_row_o = (/ 2, 2, 1, 1 /)
   A_col_o = (/ 3, 2, 2, 1 /)
   ALLOCATE( A_val_c( A_ne ), A_row_c( A_ne ), A_ptr_c( n + 1 ) )
   A_val_c = (/ 2.0_rp_, 3.0_rp_, 1.0_rp_, 1.0_rp_ /)
   A_row_c = (/ 1, 2, 1, 2 /)
   A_ptr_c = (/ 1, 2, 4, 5 /)
   ALLOCATE( H_val( H_ne ), H_row( H_ne ), H_col( H_ne ), H_ptr( n + 1 ) )
   H_val = (/ 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
   H_row = (/ 1, 2, 3 /)
   H_col = (/ 1, 2, 3 /)
   H_ptr = (/ 1, 2, 3, 4 /)
   ALLOCATE( A_dense( m * n ), A_dense_c( m * n ) )
   ALLOCATE( H_dense( n * ( n + 1 ) / 2 ), H_dense_c( n * ( n + 1 ) / 2 ) )
   A_dense = (/ 2.0_rp_, 1.0_rp_, 0.0_rp_, 0.0_rp_, 3.0_rp_, 1.0_rp_ /)
   A_dense_c = (/ 2.0_rp_, 0.0_rp_, 1.0_rp_, 3.0_rp_, 0.0_rp_, 1.0_rp_ /)
   H_dense = (/ 1.0_rp_, 0.0_rp_, 1.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_ /)
   H_dense_c = (/ 1.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_, 0.0_rp_, 1.0_rp_ /)
   ALLOCATE( H_diag( n ), H_zero( 0 ) )
   H_diag = (/ 1.0_rp_, 1.0_rp_, 1.0_rp_ /)

!  =====================================
!  basic test of various storage formats
!  =====================================

!  each problem is solved directly (rho = 0) and as an l_1 penalty problem
!  (rho = 10), and each is solved twice, the second time reusing the
!  imported structure. The second solve must give the same objective value
!  as the first, and all but the zero-Hessian (LP) solves must give the
!  objective value found with co-ordinate storage

   WRITE( 6, "( /, ' basic tests of qp storage formats', / )" )
   tol = EPSILON( 1.0_rp_ ) ** 0.25 ; failures = 0

   DO data_storage_type = 1, nst
     DO pass = 1, 2
       IF ( pass == 1 ) THEN
         rho = 0.0_rp_
       ELSE
         rho = 10.0_rp_
       END IF
       CALL L1QP_initialize( data, control, inform )
       CALL WHICH_sls( control )
       control%infinity = infinity
       control%rho = rho
       X = 0.0_rp_ ; Y = 0.0_rp_ ; Z = 0.0_rp_
       SELECT CASE ( data_storage_type )
       CASE ( 1 )
         st = ' C'
         CALL L1QP_import( control, data, status, n, m,                        &
                           'coordinate', H_ne, H_row, H_col, H_ptr,            &
                           'coordinate', A_ne, A_row_o, A_col_o, A_ptr )
       CASE ( 2 )
         st = ' R'
         CALL L1QP_import( control, data, status, n, m,                        &
                           'sparse_by_rows', H_ne, H_row, H_col, H_ptr,        &
                           'sparse_by_rows', A_ne, A_row, A_col, A_ptr )
       CASE ( 3 )
         st = 'SC'
         CALL L1QP_import( control, data, status, n, m,                        &
                           'sparse_by_columns', H_ne, H_row, H_col, H_ptr,     &
                           'sparse_by_columns', A_ne, A_row_c, A_col, A_ptr_c )
       CASE ( 4 )
         st = ' D'
         CALL L1QP_import( control, data, status, n, m,                        &
                           'dense', H_ne, H_row, H_col, H_ptr,                 &
                           'dense', A_ne, A_row, A_col, A_ptr )
       CASE ( 5 )
         st = 'DC'
         CALL L1QP_import( control, data, status, n, m,                        &
                           'dense_by_columns', H_ne, H_row, H_col, H_ptr,      &
                           'dense_by_columns', A_ne, A_row, A_col, A_ptr )
       CASE ( 6 )
         st = ' L'
         CALL L1QP_import( control, data, status, n, m,                        &
                           'diagonal', H_ne, H_row, H_col, H_ptr,              &
                           'sparse_by_rows', A_ne, A_row, A_col, A_ptr )
       CASE ( 7 )
         st = ' S'
         CALL L1QP_import( control, data, status, n, m,                        &
                           'scaled_identity', H_ne, H_row, H_col, H_ptr,       &
                           'sparse_by_rows', A_ne, A_row, A_col, A_ptr )
       CASE ( 8 )
         st = ' I'
         CALL L1QP_import( control, data, status, n, m,                        &
                           'identity', H_ne, H_row, H_col, H_ptr,              &
                           'sparse_by_rows', A_ne, A_row, A_col, A_ptr )
       CASE ( 9 )
         st = ' Z'
         CALL L1QP_import( control, data, status, n, m,                        &
                           'zero', H_ne, H_row, H_col, H_ptr,                  &
                           'sparse_by_rows', A_ne, A_row, A_col, A_ptr )
       END SELECT
       IF ( status /= 0 ) THEN
         WRITE( 6, "( A2, ' rho = ', F4.1, ': L1QP_import exit status = ',     &
        &       I0, ' FAILED' )" ) st, rho, status
         failures = failures + 1
         CALL L1QP_terminate( data, control, inform )
         CYCLE
       END IF

!  solve twice, the second time reusing the imported structure

       CALL SOLVE( 1_ip_ )
       CALL SOLVE( 2_ip_ )
       CALL L1QP_terminate( data, control, inform )
     END DO
   END DO

   DEALLOCATE( X, C, G, Y, Z, X_l, X_u, C_l, C_u, X_stat, C_stat )
   DEALLOCATE( A_val, A_row, A_col, A_ptr, A_val_o, A_row_o, A_col_o,          &
               A_val_c, A_row_c, A_ptr_c, A_dense, A_dense_c )
   DEALLOCATE( H_val, H_row, H_col, H_ptr, H_dense, H_dense_c, H_diag, H_zero )
   IF ( failures > 0 ) THEN
     WRITE( 6, "( /, ' interface tests: ', I0, ' FAILED' )" ) failures
     STOP 1
   END IF
   WRITE( 6, "( /, ' tests completed' )" )

   CONTAINS

!-*-*-*-*-*-*-*-*-*-*-*-*-   S O L V E   S U B R O U T I N E   -*-*-*-*-*-*-*

     SUBROUTINE SOLVE( solve_number )

!  solve the imported problem with the Hessian and Jacobian values for the
!  current storage scheme, and check the objective value

!  Dummy arguments

     INTEGER ( KIND = ip_ ), INTENT( IN ) :: solve_number

     X = 0.0_rp_ ; Y = 0.0_rp_ ; Z = 0.0_rp_
     SELECT CASE ( data_storage_type )
     CASE ( 1 )
       CALL L1QP_solve_qp( data, status, H_val, G, f, A_val_o, C_l, C_u,       &
                           X_l, X_u, X, C, Y, Z, X_stat, C_stat )
     CASE ( 2 )
       CALL L1QP_solve_qp( data, status, H_val, G, f, A_val, C_l, C_u,         &
                           X_l, X_u, X, C, Y, Z, X_stat, C_stat )
     CASE ( 3 )
       CALL L1QP_solve_qp( data, status, H_val, G, f, A_val_c, C_l, C_u,       &
                           X_l, X_u, X, C, Y, Z, X_stat, C_stat )
     CASE ( 4 )
       CALL L1QP_solve_qp( data, status, H_dense, G, f, A_dense, C_l, C_u,     &
                           X_l, X_u, X, C, Y, Z, X_stat, C_stat )
     CASE ( 5 )
       CALL L1QP_solve_qp( data, status, H_dense_c, G, f, A_dense_c, C_l, C_u, &
                           X_l, X_u, X, C, Y, Z, X_stat, C_stat )
     CASE ( 6, 7 )
       CALL L1QP_solve_qp( data, status, H_diag, G, f, A_val, C_l, C_u,        &
                           X_l, X_u, X, C, Y, Z, X_stat, C_stat )
     CASE ( 8, 9 )
       CALL L1QP_solve_qp( data, status, H_zero, G, f, A_val, C_l, C_u,        &
                           X_l, X_u, X, C, Y, Z, X_stat, C_stat )
     END SELECT
     CALL L1QP_information( data, inform, status )
     IF ( inform%status == GALAHAD_error_unknown_solver .OR.                   &
          inform%status == GALAHAD_unavailable_option ) THEN
       WRITE( 6, "( A2, ' rho = ', F4.1, ' solve ', I0, ': status ', I0,       &
      &             ' skipped' )" ) st, rho, solve_number, inform%status
     ELSE IF ( inform%status /= 0 ) THEN
       WRITE( 6, "( A2, ' rho = ', F4.1, ' solve ', I0,                        &
      &       ': L1QP_solve exit status = ', I0, ' FAILED' )" )                &
         st, rho, solve_number, inform%status
       failures = failures + 1
     ELSE
       WRITE( 6, "( A2, ' rho = ', F4.1, ' solve ', I0,                        &
      &  ': optimal objective value = ', F5.2 )" )                             &
         st, rho, solve_number, inform%obj
       IF ( solve_number == 1 ) THEN
         obj_first = inform%obj
       ELSE
         err = ABS( inform%obj - obj_first ) / MAX( 1.0_rp_, ABS( obj_first ) )
         IF ( err > tol ) THEN
           WRITE( 6, "( A2, ' rho = ', F4.1, ' solve 2 differs from solve 1',  &
          &             ' by ', ES8.1, ' FAILED' )" ) st, rho, err
           failures = failures + 1
         END IF
       END IF
       IF ( data_storage_type == 1 ) THEN
         obj_ref( solve_number, pass ) = inform%obj
       ELSE IF ( data_storage_type < nst ) THEN
         err = ABS( inform%obj - obj_ref( solve_number, pass ) )               &
                 / MAX( 1.0_rp_, ABS( obj_ref( solve_number, pass ) ) )
         IF ( err > tol ) THEN
           WRITE( 6, "( A2, ' rho = ', F4.1, ' solve ', I0, ': error ',        &
          &             ES8.1, ' FAILED' )" ) st, rho, solve_number, err
           failures = failures + 1
         END IF
       END IF
     END IF

!  End of subroutine SOLVE

     END SUBROUTINE SOLVE

!-*-*-*-*-*-*-*-*-   W H I C H _ S L S   S U B R O U T I N E   -*-*-*-*-*-*-*-*-

     SUBROUTINE WHICH_sls( control )
     TYPE ( L1QP_control_type ) :: control
#include "galahad_sls_defaults.h"
     control%CQP_control%FDC_control%use_sls = use_sls
     control%CQP_control%FDC_control%symmetric_linear_solver                   &
       = symmetric_linear_solver
     control%CQP_control%SBLS_control%symmetric_linear_solver                  &
        = symmetric_linear_solver
     control%CQP_control%SBLS_control%definite_linear_solver                   &
        = definite_linear_solver
     END SUBROUTINE WHICH_sls

   END PROGRAM GALAHAD_L1QP_interface_test
