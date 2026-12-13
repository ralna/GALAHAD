! THIS VERSION: GALAHAD 5.6 - 2026-12-12 AT 16:25 GMT.

#include "galahad_modules.h"

!  test the interface to SLBLT intended for calls from C and other languages

   PROGRAM GALAHAD_SLBLT_interface_test
   USE GALAHAD_KINDS_precision
   USE GALAHAD_SLBLT_precision, ONLY: SLBLT_full_data_type,                    &
         SLBLT_control_type, SLBLT_inform_type, SLBLT_initialize,              &
         SLBLT_analyse_matrix, SLBLT_factorize_matrix, SLBLT_solve_system,     &
         SLBLT_partial_solve, SLBLT_information, SLBLT_terminate
   USE GALAHAD_SYMBOLS, ONLY: GALAHAD_ok, GALAHAD_error_restrictions,          &
                              GALAHAD_error_unknown_storage,                   &
                              GALAHAD_error_call_order
   IMPLICIT NONE
   TYPE ( SLBLT_full_data_type ) :: data
   TYPE ( SLBLT_control_type ) control
   TYPE ( SLBLT_inform_type ) :: inform
   INTEGER ( KIND = ip_ ) :: i, storage_type, status, status_lower, failures
   INTEGER ( KIND = ip_ ), PARAMETER :: n = 5, ne  = 7
   REAL ( KIND = rp_ ), PARAMETER :: zero = 0.0_rp_, one = 1.0_rp_
   REAL ( KIND = rp_ ), PARAMETER :: good_x = EPSILON( one ) ** 0.333
   REAL ( KIND = rp_ ), DIMENSION( n ) :: X, X_lower
   CHARACTER ( LEN = 4 ), PARAMETER :: upper_parts = 'LDUB'
   CHARACTER ( LEN = 4 ), PARAMETER :: lower_parts = 'ldub'
   CHARACTER ( LEN = 17 ) :: label
   INTEGER ( KIND = ip_ ), DIMENSION( 0 ) :: null
   INTEGER ( KIND = ip_ ), DIMENSION( ne ) :: row = (/ 1, 2, 2, 3, 3, 4, 5 /)
   INTEGER ( KIND = ip_ ), DIMENSION( ne ) :: col = (/ 1, 1, 5, 2, 3, 3, 5 /)
   INTEGER ( KIND = ip_ ), DIMENSION( n + 1 ) :: ptr = (/ 1, 2, 4, 6, 7, 8 /)
   INTEGER ( KIND = ip_ ), DIMENSION( ne ) :: rowc = (/ 1, 2, 3, 5, 3, 4, 5 /)
   INTEGER ( KIND = ip_ ), DIMENSION( n + 1 ) :: ptrc = (/ 1, 3, 5, 7, 7, 8 /)
   REAL ( KIND = rp_ ), DIMENSION( ne ) ::                                     &
     val = (/ 2.0_rp_, 3.0_rp_, 6.0_rp_, 4.0_rp_, 1.0_rp_, 5.0_rp_, 1.0_rp_ /)
   REAL ( KIND = rp_ ), DIMENSION( ne ) ::                                     &
     valc = (/ 2.0_rp_, 3.0_rp_, 4.0_rp_, 6.0_rp_, 1.0_rp_, 5.0_rp_, 1.0_rp_ /)
   REAL ( KIND = rp_ ), DIMENSION( n * ( n + 1 ) / 2 ) ::                      &
     dense = (/ 2.0_rp_, 3.0_rp_, 0.0_rp_, 0.0_rp_, 4.0_rp_, 1.0_rp_, 0.0_rp_, &
                0.0_rp_, 5.0_rp_, 0.0_rp_, 0.0_rp_, 6.0_rp_, 0.0_rp_, 0.0_rp_, &
                1.0_rp_ /)
   REAL ( KIND = rp_ ), DIMENSION( n ) ::                                      &
     diag = (/ 1.0_rp_, 2.0_rp_, 3.0_rp_, 4.0_rp_, 5.0_rp_ /)
   REAL ( KIND = rp_ ), DIMENSION( n ) ::                                      &
     rhs = (/ 8.0_rp_, 45.0_rp_,  31.0_rp_, 15.0_rp_, 17.0_rp_ /)
   REAL ( KIND = rp_ ), DIMENSION( n ) ::                                      &
     SOL = (/ 1.0_rp_, 2.0_rp_, 3.0_rp_, 4.0_rp_, 5.0_rp_ /)

   failures = 0

!  =====================================
!  basic test of various storage formats
!  =====================================

   WRITE( 6, "( ' storage            solve  partial' )" )
   DO storage_type = 1, 5
     CALL SLBLT_initialize( data, control, inform )
     control%print_level = - 1 ; control%out = - 1
     control%error = - 1 ; control%warning = - 1
     SELECT CASE( storage_type )
     CASE ( 1 )
       label = ' coordinate      '
       CALL SLBLT_analyse_matrix( control, data, status, n,                    &
                                  'coordinate', ne, row, col, null )
     CASE ( 2 )
       label = ' sparse by rows  '
       CALL SLBLT_analyse_matrix( control, data, status, n,                    &
                                  'sparse_by_rows', ne, null, col, ptr )
     CASE ( 3 )
       label = ' sparse by cols  '
       CALL SLBLT_analyse_matrix( control, data, status, n,                    &
                                  'SPARSE_BY_COLUMNS', ne, rowc, null, ptrc )
     CASE ( 4 )
       label = ' dense           '
       CALL SLBLT_analyse_matrix( control, data, status, n,                    &
                                  'dense', ne, null, null, null )
     CASE ( 5 )
       label = ' diagonal, posdef'
       control%posdef = .TRUE.
       CALL SLBLT_analyse_matrix( control, data, status, n,                    &
                                  'diagonal', ne, null, null, null )
     END SELECT
     WRITE( 6, "( A17 )", advance = 'no' ) label
     IF ( status < 0 ) THEN
       WRITE( 6, "( '  fail in analyse, status = ', I0 )" ) status
       failures = failures + 1 ; CYCLE
     END IF

!  factorize the matrix

     SELECT CASE( storage_type )
     CASE ( 3 )
       CALL SLBLT_factorize_matrix( data, status, valc )
     CASE ( 4 )
       CALL SLBLT_factorize_matrix( data, status, dense )
     CASE ( 5 )
       CALL SLBLT_factorize_matrix( data, status, diag )
     CASE DEFAULT
       CALL SLBLT_factorize_matrix( data, status, val )
     END SELECT
     IF ( status < 0 ) THEN
       WRITE( 6, "( '  fail in factorize, status = ', I0 )" ) status
       failures = failures + 1 ; CYCLE
     END IF

!  solve the system

     IF ( storage_type == 5 ) THEN
       X = diag * SOL
     ELSE
       X = rhs
     END IF
     CALL SLBLT_solve_system( data, status, X )
     IF ( status >= GALAHAD_ok .AND.                                           &
          MAXVAL( ABS( X( 1 : n ) - SOL( 1: n ) ) ) <= good_x ) THEN
       WRITE( 6, "( '     ok ' )", advance = 'no' )
     ELSE
       WRITE( 6, "( '   fail ' )", advance = 'no' )
       failures = failures + 1
     END IF

!  obtain the solution by partial solves

     IF ( storage_type == 5 ) THEN
       X = diag * SOL
       CALL SLBLT_partial_solve( 'S', data, status, X )
       CALL SLBLT_partial_solve( 'U', data, status, X )
     ELSE
       X = rhs
       CALL SLBLT_partial_solve( 'L', data, status, X )
       CALL SLBLT_partial_solve( 'D', data, status, X )
       CALL SLBLT_partial_solve( 'U', data, status, X )
     END IF
     IF ( status >= GALAHAD_ok .AND.                                           &
          MAXVAL( ABS( X( 1 : n ) - SOL( 1: n ) ) ) <= good_x ) THEN
       WRITE( 6, "( '      ok' )" )
     ELSE
       WRITE( 6, "( '    fail' )" )
       failures = failures + 1
     END IF
     CALL SLBLT_information( data, inform, status )
     CALL SLBLT_terminate( data, control, inform )
   END DO

!  ========================================================
!  partial solves with lower-case parts and an invalid part
!  ========================================================

   CALL SLBLT_initialize( data, control, inform )
   control%print_level = - 1 ; control%out = - 1
   control%error = - 1 ; control%warning = - 1
   CALL SLBLT_analyse_matrix( control, data, status, n,                        &
                              'coordinate', ne, row, col, null )
   IF ( status >= GALAHAD_ok ) CALL SLBLT_factorize_matrix( data, status, val )
   IF ( status >= GALAHAD_ok ) THEN

!  a lower-case part gives the same status and solution as an upper-case one

     DO i = 1, 4
       X = rhs
       CALL SLBLT_partial_solve( upper_parts( i : i ), data, status, X )
       X_lower = rhs
       CALL SLBLT_partial_solve( lower_parts( i : i ), data, status_lower,     &
                                 X_lower )
       IF ( status_lower /= status ) THEN
         WRITE( 6, "( ' part = ', A, ': status ', I0, ' /= ', I0 )" )          &
           lower_parts( i : i ), status_lower, status
         failures = failures + 1
       ELSE IF ( MAXVAL( ABS( X_lower - X ) ) > zero ) THEN
         WRITE( 6, "( ' part = ', A, ': solution differs' )" )                 &
           lower_parts( i : i )
         failures = failures + 1
       END IF
     END DO

!  any other part is rejected

     X = rhs
     CALL SLBLT_partial_solve( 'X', data, status, X )
     IF ( status /= GALAHAD_error_restrictions ) THEN
       WRITE( 6, "( ' part = X: status ', I0, ' /= ', I0 )" )                  &
         status, GALAHAD_error_restrictions
       failures = failures + 1
     END IF
   ELSE
     WRITE( 6, "( ' partial-solve checks: status = ', I0 )" ) status
     failures = failures + 1
   END IF
   CALL SLBLT_terminate( data, control, inform )

!  ==================================
!  an unknown storage scheme, and
!  a solve before any factorization
!  ==================================

   CALL SLBLT_initialize( data, control, inform )
   control%print_level = - 1 ; control%out = - 1
   control%error = - 1 ; control%warning = - 1
   CALL SLBLT_analyse_matrix( control, data, status, n,                        &
                              'unknown', ne, null, null, null )
   IF ( status /= GALAHAD_error_unknown_storage ) THEN
     WRITE( 6, "( ' unknown storage: status ', I0, ' /= ', I0 )" )             &
       status, GALAHAD_error_unknown_storage
     failures = failures + 1
   END IF
   X = rhs
   CALL SLBLT_solve_system( data, status, X )
   IF ( status /= GALAHAD_error_call_order ) THEN
     WRITE( 6, "( ' solve before factorize: status ', I0, ' /= ', I0 )" )      &
       status, GALAHAD_error_call_order
     failures = failures + 1
   END IF
   CALL SLBLT_terminate( data, control, inform )

   IF ( failures > 0 ) THEN
     WRITE( 6, "( 1X, I0, ' check(s) failed' )" ) failures
     STOP 1
   END IF
   WRITE( 6, "( ' all interface checks ok' )" )
   STOP
   END PROGRAM GALAHAD_SLBLT_interface_test
