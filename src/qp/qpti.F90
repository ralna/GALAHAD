! THIS VERSION: GALAHAD 5.6 - 2026-12-15 AT 11:00 GMT.
#include "galahad_modules.h"
   PROGRAM GALAHAD_QP_interface_test
   USE GALAHAD_KINDS_precision
   USE GALAHAD_QP_precision
   USE GALAHAD_SYMBOLS
   IMPLICIT NONE

!  Solve the problem
!
!    minimize 1/2 x^T H x + g^T x + f
!
!  subject to c_l <= A x <= c_u and x_l <= x <= x_u, where
!
!        ( 1 0 0 )             ( 2 1 0 )
!    H = ( 0 2 1 )   and   A = ( 0 a 1 ),
!        ( 0 1 h )
!
!  with each of the solvers that the C interface supports, using the
!  full-data routines QP_import, QP_solve_qp, ... . Each problem is imported
!  once and solved twice, the first time with a = 1 and h = 3 and the second
!  with a = 3 and h = 4, after a call to QP_reset_control. The objective
!  values for every solver and every sparse and dense storage scheme must
!  agree with those found by the first solver with co-ordinate storage; the
!  diagonal, scaled-identity, identity and zero Hessian schemes define
!  different problems, and must simply succeed. A status of -26 (unknown
!  solver) or -29 (unavailable option), from QP or the solver it calls,
!  means that a required linear solver is missing, and the solve is skipped.
!  DQP needs a strictly convex Hessian, and so is not used with the zero
!  Hessian; nor is QPA when its linear solver is PaStiX, as it is not reliable

   REAL ( KIND = rp_ ), PARAMETER :: zero = 0.0_rp_
   REAL ( KIND = rp_ ), PARAMETER :: one = 1.0_rp_
   REAL ( KIND = rp_ ), PARAMETER :: infinity = 10.0_rp_ ** 20
   INTEGER ( KIND = ip_ ), PARAMETER :: n = 3, m = 2, H_ne = 4, A_ne = 4
   INTEGER ( KIND = ip_ ), PARAMETER :: n_solvers = 5, n_types = 9

!  the QP structures are large, and are given the SAVE attribute so that
!  they are not placed on the stack, which may be small (e.g. on Windows)

   TYPE ( QP_control_type ), SAVE :: control
   TYPE ( QP_inform_type ), SAVE :: inform
   TYPE ( QP_full_data_type ), SAVE :: data
   INTEGER ( KIND = ip_ ) :: i, k, l, r, pass, status, failures
   INTEGER ( KIND = ip_ ) :: ih, jh, ia, ja, hv_ne, av_ne
   REAL ( KIND = rp_ ) :: f, tol
   REAL ( KIND = rp_ ), DIMENSION( 2 ) :: ref
   LOGICAL, DIMENSION( 2 ) :: have_ref
   INTEGER ( KIND = ip_ ), DIMENSION( H_ne ) :: H_row, H_col, H_row_c, H_perm
   INTEGER ( KIND = ip_ ), DIMENSION( n + 1 ) :: H_ptr, H_ptr_c
   INTEGER ( KIND = ip_ ), DIMENSION( A_ne ) :: A_row, A_col, A_row_c, A_perm
   INTEGER ( KIND = ip_ ), DIMENSION( m + 1 ) :: A_ptr
   INTEGER ( KIND = ip_ ), DIMENSION( n + 1 ) :: A_ptr_c
   REAL ( KIND = rp_ ), DIMENSION( H_ne, 2 ) :: H_coord
   REAL ( KIND = rp_ ), DIMENSION( n, 2 ) :: H_diag
   REAL ( KIND = rp_ ), DIMENSION( A_ne, 2 ) :: A_coord
   REAL ( KIND = rp_ ), DIMENSION( n * ( n + 1 ) / 2 ) :: H_v
   REAL ( KIND = rp_ ), DIMENSION( m * n ) :: A_v
   REAL ( KIND = rp_ ), DIMENSION( n ) :: G, X_l, X_u, X, Z
   REAL ( KIND = rp_ ), DIMENSION( m ) :: C_l, C_u, C, Y
   INTEGER ( KIND = ip_ ), DIMENSION( n ) :: X_stat
   INTEGER ( KIND = ip_ ), DIMENSION( m ) :: C_stat
   CHARACTER ( LEN = 7 ), DIMENSION( n_solvers ) :: solvers =                  &
     (/ 'default', 'qpa    ', 'qpb    ', 'cqp    ', 'dqp    ' /)
   CHARACTER ( LEN = 17 ), DIMENSION( n_types ) :: types =                     &
     (/ 'coordinate       ', 'sparse_by_rows   ', 'Sparse_By_Columns',         &
        'dense            ', 'DENSE_BY_COLUMNS ', 'diagonal         ',         &
        'scaled_identity  ', 'identity         ', 'zero             ' /)

!  set up the problem data

   f = 1.0_rp_
   G = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_ /)
   C_l = (/ 1.0_rp_, 2.0_rp_ /)
   C_u = (/ 2.0_rp_, 2.0_rp_ /)
   X_l = (/ - 1.0_rp_, - infinity, - infinity /)
   X_u = (/ 1.0_rp_, infinity, 2.0_rp_ /)

!  H (lower triangle) by co-ordinates and rows, and by columns, where
!  H_perm gives the co-ordinate entry for each entry by columns

   H_row = (/ 1, 2, 3, 3 /)
   H_col = (/ 1, 2, 2, 3 /)
   H_ptr = (/ 1, 2, 3, 5 /)
   H_row_c = (/ 1, 3, 2, 3 /)
   H_ptr_c = (/ 1, 2, 4, 5 /)
   H_perm = (/ 1, 3, 2, 4 /)
   H_coord( : , 1 ) = (/ 1.0_rp_, 2.0_rp_, 1.0_rp_, 3.0_rp_ /)
   H_coord( : , 2 ) = (/ 1.0_rp_, 2.0_rp_, 1.0_rp_, 4.0_rp_ /)
   H_diag( : , 1 ) = (/ 1.0_rp_, 2.0_rp_, 3.0_rp_ /)
   H_diag( : , 2 ) = (/ 1.0_rp_, 2.0_rp_, 4.0_rp_ /)

!  A by co-ordinates and rows, and by columns

   A_row = (/ 1, 1, 2, 2 /)
   A_col = (/ 1, 2, 2, 3 /)
   A_ptr = (/ 1, 3, 5 /)
   A_row_c = (/ 1, 2, 1, 2 /)
   A_ptr_c = (/ 1, 2, 4, 5 /)
   A_perm = (/ 1, 3, 2, 4 /)
   A_coord( : , 1 ) = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
   A_coord( : , 2 ) = (/ 2.0_rp_, 1.0_rp_, 3.0_rp_, 1.0_rp_ /)

   tol = EPSILON( one ) ** 0.25_rp_
   ref = zero ; have_ref = .FALSE. ; failures = 0

   WRITE( 6, "( /, ' basic tests of qp storage formats', / )" )

   DO r = 1, n_solvers
     DO k = 1, n_types

!  DQP requires a strictly convex Hessian, so cannot solve the problem with
!  the zero Hessian (a linear program)

       IF ( r == 5 .AND. k == 9 ) THEN
         WRITE( 6, "( 1X, A, 1X, A, ': not applicable, skipped' )" )           &
           TRIM( types( k ) ), TRIM( solvers( r ) )
         CYCLE
       END IF

       CALL QP_full_initialize( TRIM( solvers( r ) ), data, control, inform )
       IF ( inform%status /= GALAHAD_ok ) THEN
         WRITE( 6, "( 1X, A, ': QP_full_initialize exit status = ', I0,        &
        &  ' FAILED' )" ) TRIM( solvers( r ) ), inform%status
         failures = failures + 1
         CYCLE
       END IF
       CALL WHICH_sls( control )

!  QPA is unreliable on the linear program (the zero Hessian) when its
!  linear systems are solved by PaStiX: it may stop with a wrong verdict of
!  infeasibility or unboundedness, or at its iteration limit

       IF ( r == 2 .AND. k == 9 .AND.                                          &
            control%QPA_control%symmetric_linear_solver( 1 : 6 ) == 'pastix' ) &
         THEN
         WRITE( 6, "( 1X, A, 1X, A, ': not reliable with PaStiX, skipped' )" ) &
           TRIM( types( k ) ), TRIM( solvers( r ) )
         CALL QP_full_terminate( data, control, inform )
         CYCLE
       END IF

!  import the problem structure

       SELECT CASE ( k )
       CASE ( 1 ) ! sparse co-ordinate storage
         CALL QP_import( control, data, status, n, m,                          &
                         types( k ), H_ne, H_row = H_row, H_col = H_col,       &
                         A_type = types( k ), A_ne = A_ne, A_row = A_row,      &
                         A_col = A_col )
       CASE ( 2 ) ! sparse by rows
         CALL QP_import( control, data, status, n, m,                          &
                         types( k ), H_ne, H_col = H_col, H_ptr = H_ptr,       &
                         A_type = types( k ), A_ne = A_ne, A_col = A_col,      &
                         A_ptr = A_ptr )
       CASE ( 3 ) ! sparse by columns
         CALL QP_import( control, data, status, n, m,                          &
                         types( k ), H_ne, H_row = H_row_c, H_ptr = H_ptr_c,   &
                         A_type = types( k ), A_ne = A_ne, A_row = A_row_c,    &
                         A_ptr = A_ptr_c )
       CASE ( 4, 5 ) ! dense by rows or columns
         CALL QP_import( control, data, status, n, m,                          &
                         types( k ), H_ne, A_type = types( k ), A_ne = A_ne )
       CASE DEFAULT ! diagonal, scaled identity, identity or zero
         CALL QP_import( control, data, status, n, m,                          &
                         types( k ), H_ne, A_type = 'sparse_by_rows',          &
                         A_ne = A_ne, A_col = A_col, A_ptr = A_ptr )
       END SELECT
       IF ( status /= GALAHAD_ok ) THEN
         WRITE( 6, "( 1X, A, 1X, A, ': QP_import exit status = ', I0,          &
        &  ' FAILED' )" ) TRIM( types( k ) ), TRIM( solvers( r ) ), status
         failures = failures + 1
         CALL QP_full_terminate( data, control, inform )
         CYCLE
       END IF

!  solve the problem twice, with different values, reusing the imported
!  structure

       DO pass = 1, 2

!  set the values in the storage format

         A_v = zero ; H_v = zero
         DO l = 1, A_ne
           ia = A_row( l ) ; ja = A_col( l )
           SELECT CASE ( k )
           CASE ( 3 )
             A_v( l ) = A_coord( A_perm( l ), pass )
           CASE ( 4 )
             A_v( n * ( ia - 1 ) + ja ) = A_coord( l, pass )
           CASE ( 5 )
             A_v( m * ( ja - 1 ) + ia ) = A_coord( l, pass )
           CASE DEFAULT
             A_v( l ) = A_coord( l, pass )
           END SELECT
         END DO
         DO l = 1, H_ne
           ih = H_row( l ) ; jh = H_col( l )
           SELECT CASE ( k )
           CASE ( 1, 2 )
             H_v( l ) = H_coord( l, pass )
           CASE ( 3 )
             H_v( l ) = H_coord( H_perm( l ), pass )
           CASE ( 4 )
             H_v( ih * ( ih - 1 ) / 2 + jh ) = H_coord( l, pass )
           CASE ( 5 )
             H_v( n * ( jh - 1 ) - ( jh - 1 ) * ( jh - 2 ) / 2 + ih - jh + 1 ) &
               = H_coord( l, pass )
           END SELECT
         END DO
         SELECT CASE ( k )
         CASE ( 1 : 3 )
           hv_ne = H_ne
         CASE ( 4, 5 )
           hv_ne = n * ( n + 1 ) / 2
         CASE ( 6 )
           H_v( : n ) = H_diag( : , pass )
           hv_ne = n
         CASE ( 7 )
           H_v( 1 ) = 2.0_rp_
           hv_ne = 1
         CASE DEFAULT
           hv_ne = 0
         END SELECT
         IF ( k == 4 .OR. k == 5 ) THEN
           av_ne = m * n
         ELSE
           av_ne = A_ne
         END IF

!  reset the control parameters before the re-solve

         IF ( pass == 2 ) THEN
           CALL QP_reset_control( control, data, status )
           IF ( status /= GALAHAD_ok ) THEN
             WRITE( 6, "( 1X, A, 1X, A, ': QP_reset_control exit status = ',   &
            &  I0, ' FAILED' )" ) TRIM( types( k ) ), TRIM( solvers( r ) ),    &
               status
             failures = failures + 1
           END IF
         END IF

!  solve the problem

         X = zero ; Y = zero ; Z = zero
         CALL QP_solve_qp( data, status, H_v( : hv_ne ), G, f,                 &
                           A_v( : av_ne ), C_l, C_u, X_l, X_u, X, C, Y, Z,     &
                           X_stat, C_stat )
         CALL QP_information( data, inform, status )

         IF ( inform%status /= GALAHAD_ok .AND.                                &
              ( SKIP_status( inform%status ) .OR.                              &
                SKIP_status( inform%QPA_inform%status ) .OR.                   &
                SKIP_status( inform%QPB_inform%status ) .OR.                   &
                SKIP_status( inform%CQP_inform%status ) .OR.                   &
                SKIP_status( inform%DQP_inform%status ) ) ) THEN
           WRITE( 6, "( 1X, A, 1X, A, ' solve ', I0, ': status ', I0,          &
          &  ' skipped' )" ) TRIM( types( k ) ), TRIM( solvers( r ) ), pass,   &
             inform%status
         ELSE IF ( inform%status /= GALAHAD_ok ) THEN
           WRITE( 6, "( 1X, A, 1X, A, ' solve ', I0, ': QP_solve exit ',       &
          &  'status = ', I0, ' FAILED' )" ) TRIM( types( k ) ),               &
             TRIM( solvers( r ) ), pass, inform%status
           WRITE( 6, "( 3X, 'statuses: QPA ', I0, ' (SLS ', I0, '), QPB ',     &
          &  I0, ', CQP ', I0, ', DQP ', I0 )" ) inform%QPA_inform%status,     &
             inform%QPA_inform%SLS_inform%status, inform%QPB_inform%status,    &
             inform%CQP_inform%status, inform%DQP_inform%status
           failures = failures + 1
         ELSE
           WRITE( 6, "( 1X, A, 1X, A, ' solve ', I0, ': optimal objective ',   &
          &  'value = ', F5.2 )" ) TRIM( types( k ) ), TRIM( solvers( r ) ),   &
             pass, inform%obj
           IF ( k == 1 .AND. .NOT. have_ref( pass ) ) THEN
             ref( pass ) = inform%obj
             have_ref( pass ) = .TRUE.
           ELSE IF ( k <= 5 ) THEN
             IF ( ABS( inform%obj - ref( pass ) ) >                            &
                  tol * MAX( ABS( ref( pass ) ), one ) ) THEN
               WRITE( 6, "( 1X, A, 1X, A, ' solve ', I0, ': objective ',       &
              &  'differs from reference value FAILED' )" )                    &
                 TRIM( types( k ) ), TRIM( solvers( r ) ), pass
               failures = failures + 1
             END IF
           END IF
         END IF
       END DO

!  delete internal workspace

       CALL QP_full_terminate( data, control, inform )
     END DO
   END DO

   IF ( failures > 0 ) THEN
     WRITE( 6, "( /, 1X, I0, ' tests FAILED' )" ) failures
     STOP 1
   END IF
   WRITE( 6, "( /, ' tests completed' )" )

   CONTAINS

!-*-*-*-*-*-*-*-*-   S K I P _ s t a t u s   F U N C T I O N   -*-*-*-*-*-*-*-*-

     LOGICAL FUNCTION SKIP_status( status )

!  is status one that means the requested linear solver, or an option it
!  needs, is unavailable?

!  Dummy arguments

     INTEGER ( KIND = ip_ ), INTENT( IN ) :: status

     SKIP_status = status == GALAHAD_error_unknown_solver .OR.                 &
                   status == GALAHAD_unavailable_option

!  End of function SKIP_status

     END FUNCTION SKIP_status

!-*-*-*-*-*-*-*-*-   W H I C H _ s l s   S U B R O U T I N E   -*-*-*-*-*-*-*-*-

     SUBROUTINE WHICH_sls( control )

!  use the linear solvers chosen when the tests were configured

!  Dummy arguments

     TYPE ( QP_control_type ), INTENT( INOUT ) :: control

#include "galahad_sls_defaults.h"
     control%QPA_control%symmetric_linear_solver = symmetric_linear_solver
     control%QPB_control%FDC_control%use_sls = use_sls
     control%QPB_control%FDC_control%symmetric_linear_solver                   &
       = symmetric_linear_solver
     control%QPB_control%SBLS_control%symmetric_linear_solver                  &
       = symmetric_linear_solver
     control%QPB_control%SBLS_control%definite_linear_solver                   &
       = definite_linear_solver
     control%QPB_control%LSQP_control%FDC_control%use_sls = use_sls
     control%QPB_control%LSQP_control%FDC_control%symmetric_linear_solver      &
       = symmetric_linear_solver
     control%QPB_control%LSQP_control%SBLS_control%symmetric_linear_solver     &
       = symmetric_linear_solver
     control%QPB_control%LSQP_control%SBLS_control%definite_linear_solver      &
       = definite_linear_solver
     control%CQP_control%FDC_control%use_sls = use_sls
     control%CQP_control%FDC_control%symmetric_linear_solver                   &
       = symmetric_linear_solver
     control%CQP_control%SBLS_control%symmetric_linear_solver                  &
       = symmetric_linear_solver
     control%CQP_control%SBLS_control%definite_linear_solver                   &
       = definite_linear_solver
     control%DQP_control%FDC_control%symmetric_linear_solver                   &
       = symmetric_linear_solver
     control%DQP_control%symmetric_linear_solver = symmetric_linear_solver
     control%DQP_control%definite_linear_solver = definite_linear_solver

!  End of subroutine WHICH_sls

     END SUBROUTINE WHICH_sls

   END PROGRAM GALAHAD_QP_interface_test
