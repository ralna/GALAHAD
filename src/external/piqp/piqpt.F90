! THIS VERSION: GALAHAD 5.6 - 2026-12-21 AT 16:08 GMT.
! SPDX-License-Identifier: BSD-3-Clause

#include "galahad_modules.h"

   PROGRAM GALAHAD_PIQP_test

!  test the GALAHAD interface to the solver PIQP on a linear and a convex
!  quadratic program, with and without the duality-gap test. The first-order
!  optimality conditions are checked at the computed solutions. If PIQP is
!  not available (the dummy is used), the tests are skipped

!  Nick Gould, December 2026

   USE, INTRINSIC :: ISO_C_BINDING, ONLY: C_DOUBLE
   USE GALAHAD_KINDS_precision, ONLY: ip_, rp_
   USE GALAHAD_PIQP_precision, ONLY: PIQP_data_type, PIQP_control_type,           &
                                    PIQP_inform_type, PIQP_initialize,           &
                                    PIQP_solve, PIQP_terminate,                  &
                                    QPT_problem_type, SMT_put
   USE GALAHAD_SYMBOLS, ONLY: GALAHAD_ok, GALAHAD_unavailable_solver
   IMPLICIT NONE ( TYPE, EXTERNAL )

!  local variables

   INTEGER ( KIND = ip_ ), PARAMETER :: n = 3, m = 2, a_ne = 4, h_ne = 4
   REAL ( KIND = rp_ ), PARAMETER :: zero = 0.0_rp_, one = 1.0_rp_
   REAL ( KIND = rp_ ), PARAMETER :: infinity = 10.0_rp_ ** 20

!  PIQP works in double precision and stops when its (1.0E-8 and smaller)
!  tolerances are met, and the results are converted to the working
!  precision, so compare with eps^(1/4), where eps is the larger of the
!  working and double precisions

   REAL ( KIND = rp_ ), PARAMETER :: tol                                       &
     = MAX( EPSILON( one ), REAL( EPSILON( 1.0_C_DOUBLE ), KIND = rp_ ) )      &
         ** 0.25_rp_
   INTEGER ( KIND = ip_ ), PARAMETER :: n_alg = 2
   CHARACTER ( LEN = 30 ), PARAMETER, DIMENSION( n_alg ) :: algorithms = (/    &
     'gap                           ', 'no-gap                        ' /)
   INTEGER ( KIND = ip_ ) :: alg, pass, status, failures
   LOGICAL :: qp
   TYPE ( QPT_problem_type ) :: prob
   TYPE ( PIQP_data_type ) :: data
   TYPE ( PIQP_control_type ) :: control
   TYPE ( PIQP_inform_type ) :: inform

!  the problem is to minimize 1/2 x^T H x + g^T x + f subject to
!  c_l <= A x <= c_u and x_l <= x <= x_u, where H is zero (pass 1) or the
!  positive-definite matrix with lower triangle [ 2 0 0 ; 1 2 0 ; 0 0 3 ]
!  (pass 2). As an LP, the unique solution is x = ( 1/2, 0, 2 ) with
!  f = 3/2, and as a QP it is x = ( 0, 1, 1 ) with f = 11/2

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
   DO pass = 1, 2
     qp = pass == 2
     IF ( qp ) THEN
       ALLOCATE( prob%H%val( h_ne ), prob%H%row( h_ne ), prob%H%col( h_ne ),   &
                 STAT = status )
       CALL SMT_put( prob%H%type, 'COORDINATE', status )
       prob%H%ne = h_ne
       prob%H%val = (/ 2.0_rp_, 1.0_rp_, 2.0_rp_, 3.0_rp_ /)
       prob%H%row = (/ 1, 2, 2, 3 /)
       prob%H%col = (/ 1, 1, 2, 3 /)
     END IF
     DO alg = 1, n_alg
       CALL PIQP_initialize( data, control, inform )
       control%check_duality_gap = alg == 1
       control%infinity = infinity
       prob%X = zero ; prob%Y = zero ; prob%Z = zero
       CALL PIQP_solve( prob, data, control, inform )
       IF ( inform%status == GALAHAD_unavailable_solver ) THEN
         WRITE( 6, "( ' PIQP is not available, tests skipped' )" )
         CALL PIQP_terminate( data, control, inform )
         GO TO 900
       END IF
       IF ( inform%status /= GALAHAD_ok ) THEN
         WRITE( 6, "( 1X, A, 1X, A, ': status = ', I0 )" )                     &
           TRIM( MERGE( 'QP', 'LP', qp ) ), TRIM( algorithms( alg ) ),         &
           inform%status
         failures = failures + 1
       ELSE IF ( .NOT. KKT_ok( ) ) THEN
         WRITE( 6, "( 1X, A, 1X, A, ': optimality conditions fail' )" )        &
           TRIM( MERGE( 'QP', 'LP', qp ) ), TRIM( algorithms( alg ) )
         failures = failures + 1
       ELSE
         WRITE( 6, "( 1X, A, 1X, A, ': f = ', ES12.4, ', ', I0,                &
        &             ' iterations' )" ) TRIM( MERGE( 'QP', 'LP', qp ) ),      &
           TRIM( algorithms( alg ) ), inform%obj, inform%iter
       END IF
       CALL PIQP_terminate( data, control, inform )
     END DO
   END DO

   IF ( failures > 0 ) THEN
     WRITE( 6, "( 1X, I0, ' PIQP test(s) failed' )" ) failures
     ERROR STOP 1
   END IF
   WRITE( 6, "( ' PIQP tests passed' )" )

!  tidy up

900 CONTINUE
   DEALLOCATE( prob%G, prob%X_l, prob%X_u, prob%X, prob%Z, prob%C_l,           &
               prob%C_u, prob%C, prob%Y, STAT = status )
   DEALLOCATE( prob%A%type, prob%A%val, prob%A%row, prob%A%ptr, STAT = status )
   IF ( ALLOCATED( prob%H%type ) )                                             &
     DEALLOCATE( prob%H%type, prob%H%val, prob%H%row, prob%H%col,              &
                 STAT = status )

   CONTAINS

     LOGICAL FUNCTION KKT_ok( )

!  check that x is feasible, that g + H x - A^T y - z = 0, that the signs of
!  y and z are consistent with the active bounds, that complementary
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
     IF ( qp ) THEN
       DO k = 1, h_ne
         i = prob%H%row( k ) ; j = prob%H%col( k )
         r( i ) = r( i ) + prob%H%val( k ) * prob%X( j )
         f = f + prob%H%val( k ) * prob%X( i ) * prob%X( j )
         IF ( i /= j ) THEN
           r( j ) = r( j ) + prob%H%val( k ) * prob%X( i )
         ELSE
           f = f - 0.5_rp_ * prob%H%val( k ) * prob%X( i ) ** 2
         END IF
       END DO
     END IF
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
     IF ( qp ) THEN
       KKT_ok = KKT_ok .AND.                                                   &
         MAXVAL( ABS( prob%X - (/ zero, one, one /) ) ) <= tol .AND.           &
         ABS( inform%obj - 5.5_rp_ ) <= tol
     ELSE
       KKT_ok = KKT_ok .AND.                                                   &
         MAXVAL( ABS( prob%X - (/ 0.5_rp_, zero, 2.0_rp_ /) ) ) <= tol .AND.   &
         ABS( inform%obj - 1.5_rp_ ) <= tol
     END IF
     RETURN

!  end of function KKT_ok

     END FUNCTION KKT_ok

!  end of program GALAHAD_PIQP_test

   END PROGRAM GALAHAD_PIQP_test
