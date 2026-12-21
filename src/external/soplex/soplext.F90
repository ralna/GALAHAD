! THIS VERSION: GALAHAD 5.6 - 2026-12-21 AT 13:54 GMT.
! SPDX-License-Identifier: BSD-3-Clause

#include "galahad_modules.h"

   PROGRAM GALAHAD_SOPLEX_test

!  test the GALAHAD interface to the solver SoPlex on a linear program, with
!  the dual and primal simplex methods, and with an exact (rational) solve.
!  The first-order optimality conditions are checked at the computed
!  solutions. If SoPlex is not available (the dummy is used), the tests are
!  skipped

!  Nick Gould, December 2026

   USE GALAHAD_KINDS_precision, ONLY: ip_, rp_
   USE GALAHAD_SOPLEX_precision, ONLY: SOPLEX_data_type, SOPLEX_control_type,  &
                                       SOPLEX_inform_type, SOPLEX_initialize,  &
                                       SOPLEX_solve, SOPLEX_terminate,         &
                                       QPT_problem_type, SMT_put
   USE GALAHAD_SYMBOLS, ONLY: GALAHAD_ok, GALAHAD_unavailable_solver
   IMPLICIT NONE ( TYPE, EXTERNAL )

!  local variables

   INTEGER ( KIND = ip_ ), PARAMETER :: n = 3, m = 2, a_ne = 4
   REAL ( KIND = rp_ ), PARAMETER :: zero = 0.0_rp_, one = 1.0_rp_
   REAL ( KIND = rp_ ), PARAMETER :: infinity = 10.0_rp_ ** 20

!  SoPlex stops when its (absolute, 1.0E-6) tolerances are met, and the
!  results are converted to the working precision, so compare with eps^(1/4)

   REAL ( KIND = rp_ ), PARAMETER :: tol = EPSILON( one ) ** 0.25_rp_
   INTEGER ( KIND = ip_ ), PARAMETER :: n_run = 3
   CHARACTER ( LEN = 30 ), PARAMETER, DIMENSION( n_run ) :: algorithms = (/    &
     'dual                          ', 'primal                        ',       &
     'dual                          ' /)
   LOGICAL, PARAMETER, DIMENSION( n_run ) :: exact                             &
     = (/ .FALSE., .FALSE., .TRUE. /)
   INTEGER ( KIND = ip_ ) :: run, status, failures
   CHARACTER ( LEN = 12 ) :: name
   TYPE ( QPT_problem_type ) :: prob
   TYPE ( SOPLEX_data_type ) :: data
   TYPE ( SOPLEX_control_type ) :: control
   TYPE ( SOPLEX_inform_type ) :: inform

!  the problem is to minimize g^T x + f subject to c_l <= A x <= c_u and
!  x_l <= x <= x_u. The unique solution is x = ( 1/2, 0, 2 ) with f = 3/2

   ALLOCATE( prob%G( n ), prob%X_l( n ), prob%X_u( n ), prob%X( n ),           &
             prob%Z( n ), prob%C_l( m ), prob%C_u( m ), prob%C( m ),           &
             prob%Y( m ), STAT = status )
   ALLOCATE( prob%A%val( a_ne ), prob%A%row( a_ne ), prob%A%ptr( n + 1 ),      &
             STAT = status )
   prob%n = n ; prob%m = m ; prob%f = one
   prob%G = (/ 1.0_rp_, 2.0_rp_, 0.0_rp_ /)
   prob%gradient_kind = 2
   CALL SMT_put( prob%A%type, 'SPARSE_BY_COLUMNS', status )
   prob%A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
   prob%A%row = (/ 1, 1, 2, 2 /)
   prob%A%ptr = (/ 1, 2, 4, 5 /)
   prob%C_l = (/ 1.0_rp_, 2.0_rp_ /)
   prob%C_u = (/ 2.0_rp_, 2.0_rp_ /)
   prob%X_l = (/ - 1.0_rp_, - infinity, - infinity /)
   prob%X_u = (/ 1.0_rp_, infinity, 2.0_rp_ /)

   failures = 0
   DO run = 1, n_run
     CALL SOPLEX_initialize( data, control, inform )
     control%algorithm = algorithms( run )
     control%exact = exact( run )
     control%infinity = infinity
     IF ( exact( run ) ) THEN
       name = TRIM( algorithms( run ) ) // ' exact'
     ELSE
       name = TRIM( algorithms( run ) )
     END IF
     prob%X = zero ; prob%Y = zero ; prob%Z = zero
     CALL SOPLEX_solve( prob, data, control, inform )
     IF ( inform%status == GALAHAD_unavailable_solver ) THEN
       WRITE( 6, "( ' SoPlex is not available, tests skipped' )" )
       CALL SOPLEX_terminate( data, control, inform )
       GO TO 900
     END IF
     IF ( inform%status /= GALAHAD_ok ) THEN
       WRITE( 6, "( ' LP ', A, ': status = ', I0 )" ) TRIM( name ),            &
         inform%status
       failures = failures + 1
     ELSE IF ( .NOT. KKT_ok( ) ) THEN
       WRITE( 6, "( ' LP ', A, ': optimality conditions fail' )" ) TRIM( name )
       failures = failures + 1
     ELSE
       WRITE( 6, "( ' LP ', A, ': f = ', ES12.4, ', ', I0, ' iterations' )" )  &
         TRIM( name ), inform%obj, inform%iter
     END IF
     CALL SOPLEX_terminate( data, control, inform )
   END DO

   IF ( failures > 0 ) THEN
     WRITE( 6, "( 1X, I0, ' SoPlex test(s) failed' )" ) failures
     ERROR STOP 1
   END IF
   WRITE( 6, "( ' SoPlex tests passed' )" )

!  tidy up

900 CONTINUE
   DEALLOCATE( prob%G, prob%X_l, prob%X_u, prob%X, prob%Z, prob%C_l,           &
               prob%C_u, prob%C, prob%Y, STAT = status )
   DEALLOCATE( prob%A%type, prob%A%val, prob%A%row, prob%A%ptr, STAT = status )

   CONTAINS

     LOGICAL FUNCTION KKT_ok( )

!  check that x is feasible, that g - A^T y - z = 0, that the signs of y
!  and z are consistent with the active bounds, that complementary
!  slackness holds, and that x and f are as expected

     INTEGER ( KIND = ip_ ) :: i, j, k
     REAL ( KIND = rp_ ) :: r( n ), c( m ), f

     c = zero ; r = prob%G
     DO j = 1, n
       DO k = prob%A%ptr( j ), prob%A%ptr( j + 1 ) - 1
         i = prob%A%row( k )
         c( i ) = c( i ) + prob%A%val( k ) * prob%X( j )
         r( j ) = r( j ) - prob%A%val( k ) * prob%Y( i )
       END DO
     END DO
     f = prob%f + DOT_PRODUCT( prob%G, prob%X )
     r = r - prob%Z
     KKT_ok = MAXVAL( ABS( r ) ) <= tol .AND.                                  &
              ABS( f - inform%obj ) <= tol * MAX( one, ABS( f ) ) .AND.        &
              MAXVAL( ABS( c - prob%C ) ) <= tol
     DO i = 1, m
       KKT_ok = KKT_ok .AND. c( i ) >= prob%C_l( i ) - tol .AND.               &
                c( i ) <= prob%C_u( i ) + tol
       IF ( c( i ) > prob%C_l( i ) + tol )                                     &
         KKT_ok = KKT_ok .AND. prob%Y( i ) <= tol
       IF ( c( i ) < prob%C_u( i ) - tol )                                     &
         KKT_ok = KKT_ok .AND. prob%Y( i ) >= - tol
     END DO
     DO j = 1, n
       KKT_ok = KKT_ok .AND. prob%X( j ) >= prob%X_l( j ) - tol .AND.          &
                prob%X( j ) <= prob%X_u( j ) + tol
       IF ( prob%X( j ) > prob%X_l( j ) + tol )                                &
         KKT_ok = KKT_ok .AND. prob%Z( j ) <= tol
       IF ( prob%X( j ) < prob%X_u( j ) - tol )                                &
         KKT_ok = KKT_ok .AND. prob%Z( j ) >= - tol
     END DO
     KKT_ok = KKT_ok .AND.                                                     &
       MAXVAL( ABS( prob%X - (/ 0.5_rp_, zero, 2.0_rp_ /) ) ) <= tol .AND.     &
       ABS( inform%obj - 1.5_rp_ ) <= tol
     RETURN

!  end of function KKT_ok

     END FUNCTION KKT_ok

!  end of program GALAHAD_SOPLEX_test

   END PROGRAM GALAHAD_SOPLEX_test
