! THIS VERSION: GALAHAD 5.6 - 2026-12-03 AT 14:23 GMT.

#include "galahad_modules.h"

!  test program for GALAHAD_QPT_CLARABEL

!  (a) solve the QP

!    minimize   1/2 ( 2 x1^2 + 2 x1 x2 + 2 x2^2 ) + x1 + 2 x2 + 1
!    subject to x1 + x2 = 1, 0 <= x1 <= 1/2 and 0 <= x2,

!  whose solution is x = ( 1/2, 1/2 ), with objective value 13/4, Lagrange
!  multiplier y = 7/2 and dual variables z = ( -1, 0 ) (in the GALAHAD
!  convention H x + g = A^T y + z), with H and A stored in coordinate,
!  sparse-by-rows and dense formats

!  (b) check that the infeasible problem with the additional bounds
!      x2 <= 1/4 is detected

!  (c) check that the unbounded LP  minimize - x1 subject to x1 - x2 = 1,
!      0 <= x2 is detected

!  (d) check that n = 0 is rejected

   PROGRAM GALAHAD_QPT_CLARABEL_test
   USE GALAHAD_KINDS_precision, ONLY: ip_, rp_
   USE GALAHAD_SYMBOLS, ONLY: GALAHAD_ok, GALAHAD_unavailable_solver,          &
                              GALAHAD_error_primal_infeasible,                 &
                              GALAHAD_error_unbounded,                         &
                              GALAHAD_error_restrictions
   USE GALAHAD_SMT_precision, ONLY: SMT_put
   USE GALAHAD_QPT_precision, ONLY: QPT_problem_type
   USE GALAHAD_QPT_CLARABEL_precision, ONLY: CLARABEL_control_type,            &
         CLARABEL_inform_type, CLARABEL_data_type, CLARABEL_initialize,        &
         CLARABEL_solve, CLARABEL_terminate
   IMPLICIT NONE
   REAL ( KIND = rp_ ), PARAMETER :: zero = 0.0_rp_, one = 1.0_rp_
   REAL ( KIND = rp_ ), PARAMETER :: half = 0.5_rp_, two = 2.0_rp_
   REAL ( KIND = rp_ ), PARAMETER :: infinity = 10.0_rp_ ** 20
   TYPE ( QPT_problem_type ) :: prob
   TYPE ( CLARABEL_data_type ) :: data
   TYPE ( CLARABEL_control_type ) :: control
   TYPE ( CLARABEL_inform_type ) :: inform
   INTEGER ( KIND = ip_ ) :: smt_stat, storage, failures
   REAL ( KIND = rp_ ) :: tol, err

!  the accuracy expected of the solution: the default gap and feasibility
!  tolerances are the larger of Clarabel's (10^-8) and EPSILON**0.75

   tol = EPSILON( one ) ** ( one / 3.0_rp_ )
   failures = 0

!  check that Clarabel is available

   CALL CLARABEL_initialize( data, control, inform )
   IF ( inform%status == GALAHAD_unavailable_solver ) THEN
     WRITE( 6, "( ' Clarabel is not installed, test skipped' )" )
     CALL CLARABEL_terminate( data, control, inform )
     STOP
   END IF
   CALL CLARABEL_terminate( data, control, inform )

!  set up the problem

   prob%n = 2 ; prob%m = 1 ; prob%f = one
   ALLOCATE( prob%G( prob%n ), prob%X_l( prob%n ), prob%X_u( prob%n ) )
   ALLOCATE( prob%X( prob%n ), prob%Z( prob%n ) )
   ALLOCATE( prob%C_l( prob%m ), prob%C_u( prob%m ) )
   ALLOCATE( prob%C( prob%m ), prob%Y( prob%m ) )

!  (a) solve the QP with different storage formats

   DO storage = 1, 3
     prob%Hessian_kind = - 1
     prob%G = (/ one, two /)
     prob%X_l = (/ zero, zero /)
     prob%X_u = (/ half, infinity /)
     prob%C_l = (/ one /) ; prob%C_u = (/ one /)
     prob%X = zero
     SELECT CASE ( storage )
     CASE ( 1 )
       prob%H%ne = 3
       CALL SMT_put( prob%H%type, 'COORDINATE', smt_stat )
       ALLOCATE( prob%H%row( 3 ), prob%H%col( 3 ), prob%H%val( 3 ) )
       prob%H%row = (/ 1, 2, 2 /)
       prob%H%col = (/ 1, 1, 2 /)
       prob%H%val = (/ two, one, two /)
       prob%A%ne = 2
       CALL SMT_put( prob%A%type, 'COORDINATE', smt_stat )
       ALLOCATE( prob%A%row( 2 ), prob%A%col( 2 ), prob%A%val( 2 ) )
       prob%A%row = (/ 1, 1 /)
       prob%A%col = (/ 1, 2 /)
       prob%A%val = (/ one, one /)
     CASE ( 2 )
       CALL SMT_put( prob%H%type, 'SPARSE_BY_ROWS', smt_stat )
       ALLOCATE( prob%H%ptr( 3 ), prob%H%col( 3 ), prob%H%val( 3 ) )
       prob%H%ptr = (/ 1, 2, 4 /)
       prob%H%col = (/ 1, 1, 2 /)
       prob%H%val = (/ two, one, two /)
       CALL SMT_put( prob%A%type, 'SPARSE_BY_ROWS', smt_stat )
       ALLOCATE( prob%A%ptr( 2 ), prob%A%col( 2 ), prob%A%val( 2 ) )
       prob%A%ptr = (/ 1, 3 /)
       prob%A%col = (/ 1, 2 /)
       prob%A%val = (/ one, one /)
     CASE ( 3 )
       CALL SMT_put( prob%H%type, 'DENSE', smt_stat )
       ALLOCATE( prob%H%val( 3 ) )
       prob%H%val = (/ two, one, two /)
       CALL SMT_put( prob%A%type, 'DENSE', smt_stat )
       ALLOCATE( prob%A%val( 2 ) )
       prob%A%val = (/ one, one /)
     END SELECT

     CALL CLARABEL_initialize( data, control, inform )
     control%infinity = infinity
!    control%print_level = 1
     CALL CLARABEL_solve( prob, data, control, inform )
     err = MAX( ABS( inform%obj - 3.25_rp_ ),                                  &
                MAXVAL( ABS( prob%X - (/ half, half /) ) ),                    &
                ABS( prob%C( 1 ) - one ),                                      &
                ABS( prob%Y( 1 ) - 3.5_rp_ ),                                  &
                MAXVAL( ABS( prob%Z - (/ - one, zero /) ) ) ) /                &
           MAX( one, ABS( inform%obj ) )
     WRITE( 6, "( ' storage ', I0, ': status ', I0, ', clarabel status ',     &
    &  I0, ', ', I0, ' iterations, error = ', ES9.2 )" ) storage,              &
       inform%status, inform%clarabel_status, inform%iter, err
     IF ( inform%status /= GALAHAD_ok .OR. err > tol ) THEN
       WRITE( 6, "( ' x ', 2ES15.7, /, ' y ', ES15.7, /, ' z ', 2ES15.7 )" )   &
         prob%X, prob%Y, prob%Z
       failures = failures + 1
     END IF
     CALL CLARABEL_terminate( data, control, inform )
     IF ( ALLOCATED( prob%H%row ) ) DEALLOCATE( prob%H%row )
     IF ( ALLOCATED( prob%H%col ) ) DEALLOCATE( prob%H%col )
     IF ( ALLOCATED( prob%H%ptr ) ) DEALLOCATE( prob%H%ptr )
     IF ( ALLOCATED( prob%A%row ) ) DEALLOCATE( prob%A%row )
     IF ( ALLOCATED( prob%A%col ) ) DEALLOCATE( prob%A%col )
     IF ( ALLOCATED( prob%A%ptr ) ) DEALLOCATE( prob%A%ptr )
     DEALLOCATE( prob%H%val, prob%H%type, prob%A%val, prob%A%type )
   END DO

!  use coordinate storage for the remaining tests

   CALL SMT_put( prob%A%type, 'COORDINATE', smt_stat )
   prob%A%ne = 2
   ALLOCATE( prob%A%row( 2 ), prob%A%col( 2 ), prob%A%val( 2 ) )
   prob%A%row = (/ 1, 1 /)
   prob%A%col = (/ 1, 2 /)
   prob%A%val = (/ one, one /)

!  (b) the infeasible problem

   CALL SMT_put( prob%H%type, 'COORDINATE', smt_stat )
   prob%H%ne = 3
   ALLOCATE( prob%H%row( 3 ), prob%H%col( 3 ), prob%H%val( 3 ) )
   prob%H%row = (/ 1, 2, 2 /)
   prob%H%col = (/ 1, 1, 2 /)
   prob%H%val = (/ two, one, two /)
   prob%G = (/ one, two /)
   prob%X_l = (/ zero, zero /)
   prob%X_u = (/ half, 0.25_rp_ /)
   prob%C_l = (/ one /) ; prob%C_u = (/ one /)
   CALL CLARABEL_initialize( data, control, inform )
   control%infinity = infinity
   CALL CLARABEL_solve( prob, data, control, inform )
   WRITE( 6, "( ' infeasible: status ', I0, ', clarabel status ', I0 )" )      &
     inform%status, inform%clarabel_status
   IF ( inform%status /= GALAHAD_error_primal_infeasible )                     &
     failures = failures + 1
   CALL CLARABEL_terminate( data, control, inform )
   DEALLOCATE( prob%H%row, prob%H%col, prob%H%val, prob%H%type )

!  (c) the unbounded LP

   CALL SMT_put( prob%H%type, 'ZERO', smt_stat )
   prob%A%val = (/ one, - one /)
   prob%G = (/ - one, zero /)
   prob%X_l = (/ - infinity, zero /)
   prob%X_u = (/ infinity, infinity /)
   CALL CLARABEL_initialize( data, control, inform )
   control%infinity = infinity
   CALL CLARABEL_solve( prob, data, control, inform )
   WRITE( 6, "( ' unbounded: status ', I0, ', clarabel status ', I0 )" )       &
     inform%status, inform%clarabel_status
   IF ( inform%status /= GALAHAD_error_unbounded ) failures = failures + 1
   CALL CLARABEL_terminate( data, control, inform )

!  (d) n = 0

   prob%n = 0
   CALL CLARABEL_initialize( data, control, inform )
   CALL CLARABEL_solve( prob, data, control, inform )
   WRITE( 6, "( ' n = 0: status ', I0 )" ) inform%status
   IF ( inform%status /= GALAHAD_error_restrictions ) failures = failures + 1
   CALL CLARABEL_terminate( data, control, inform )

!  tidy up

   DEALLOCATE( prob%G, prob%X_l, prob%X_u, prob%X, prob%Z )
   DEALLOCATE( prob%C_l, prob%C_u, prob%C, prob%Y )
   DEALLOCATE( prob%H%type )
   DEALLOCATE( prob%A%row, prob%A%col, prob%A%val, prob%A%type )

   IF ( failures > 0 ) THEN
     WRITE( 6, "( ' Clarabel test failed, ', I0, ' failure(s)' )" ) failures
     STOP 1
   END IF
   WRITE( 6, "( ' Clarabel test passed' )" )

   END PROGRAM GALAHAD_QPT_CLARABEL_test
