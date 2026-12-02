! THIS VERSION: GALAHAD 5.6 - 2026-12-02 AT 08:25 GMT.

#include "galahad_modules.h"

!  test program for GALAHAD_QPT_SCS: solve the QP

!    minimize   1/2 ( 2 x1^2 + 2 x1 x2 + 2 x2^2 ) + x1 + 2 x2 + 1
!    subject to x1 + x2 = 1, 0 <= x1 <= 1/2 and 0 <= x2,

!  whose solution is x = ( 1/2, 1/2 ), with objective value 13/4, Lagrange
!  multiplier y = 7/2 and dual variables z = ( -1, 0 ) (in the GALAHAD
!  convention H x + g = A^T y + z)

   PROGRAM GALAHAD_QPT_SCS_test
   USE GALAHAD_KINDS_precision, ONLY: ip_, rp_
   USE GALAHAD_SYMBOLS, ONLY: GALAHAD_ok, GALAHAD_unavailable_solver
   USE GALAHAD_SMT_precision, ONLY: SMT_put
   USE GALAHAD_QPT_precision, ONLY: QPT_problem_type
   USE GALAHAD_QPT_SCS_precision, ONLY: SCS_control_type, SCS_inform_type,     &
                                        SCS_data_type, SCS_initialize,         &
                                        SCS_solve, SCS_terminate
   IMPLICIT NONE
   REAL ( KIND = rp_ ), PARAMETER :: infinity = 10.0_rp_ ** 20
   TYPE ( QPT_problem_type ) :: prob
   TYPE ( SCS_data_type ) :: data
   TYPE ( SCS_control_type ) :: control
   TYPE ( SCS_inform_type ) :: inform
   INTEGER ( KIND = ip_ ) :: smt_stat, status
   REAL ( KIND = rp_ ) :: tol, err

!  set up the problem

   prob%n = 2 ; prob%m = 1 ; prob%f = 1.0_rp_
   ALLOCATE( prob%G( prob%n ), prob%X_l( prob%n ), prob%X_u( prob%n ) )
   ALLOCATE( prob%X( prob%n ), prob%Z( prob%n ) )
   ALLOCATE( prob%C_l( prob%m ), prob%C_u( prob%m ) )
   ALLOCATE( prob%C( prob%m ), prob%Y( prob%m ) )
   prob%G = (/ 1.0_rp_, 2.0_rp_ /)
   prob%X_l = (/ 0.0_rp_, 0.0_rp_ /)
   prob%X_u = (/ 0.5_rp_, infinity /)
   prob%C_l = (/ 1.0_rp_ /)
   prob%C_u = (/ 1.0_rp_ /)
   prob%X = 0.0_rp_

!  the lower triangle of H in co-ordinate form

   prob%H%ne = 3
   CALL SMT_put( prob%H%type, 'COORDINATE', smt_stat )
   ALLOCATE( prob%H%row( prob%H%ne ), prob%H%col( prob%H%ne ),                 &
             prob%H%val( prob%H%ne ) )
   prob%H%row = (/ 1, 2, 2 /)
   prob%H%col = (/ 1, 1, 2 /)
   prob%H%val = (/ 2.0_rp_, 1.0_rp_, 2.0_rp_ /)

!  A in co-ordinate form

   prob%A%ne = 2
   CALL SMT_put( prob%A%type, 'COORDINATE', smt_stat )
   ALLOCATE( prob%A%row( prob%A%ne ), prob%A%col( prob%A%ne ),                 &
             prob%A%val( prob%A%ne ) )
   prob%A%row = (/ 1, 1 /)
   prob%A%col = (/ 1, 2 /)
   prob%A%val = (/ 1.0_rp_, 1.0_rp_ /)

!  solve the problem

   CALL SCS_initialize( data, control, inform )
   IF ( inform%status == GALAHAD_unavailable_solver ) THEN
     WRITE( 6, "( ' SCS is not installed, test skipped' )" )
     CALL SCS_terminate( data, control, inform )
     DEALLOCATE( prob%G, prob%X_l, prob%X_u, prob%X, prob%Z )
     DEALLOCATE( prob%C_l, prob%C_u, prob%C, prob%Y )
     DEALLOCATE( prob%H%row, prob%H%col, prob%H%val, prob%H%type )
     DEALLOCATE( prob%A%row, prob%A%col, prob%A%val, prob%A%type )
     STOP
   END IF
   control%infinity = infinity
   control%eps_abs = 10.0_rp_ ** ( - 7 )
   control%eps_rel = 10.0_rp_ ** ( - 7 )
!  control%print_level = 1
   CALL SCS_solve( prob, data, control, inform )

!  check the solution (SCS is a first-order method, so only moderate
!  accuracy is expected)

   WRITE( 6, "( ' SCS status ', I0, ' (', A, '), ', I0, ' iterations' )" )     &
     inform%status, TRIM( inform%status_msg ), inform%iter
   WRITE( 6, "( ' objective ', ES15.7 )" ) inform%obj
   WRITE( 6, "( ' x ', 2ES15.7, /, ' y ', ES15.7, /, ' z ', 2ES15.7 )" )       &
     prob%X, prob%Y, prob%Z
   tol = 10.0_rp_ ** ( - 4 )
   err = MAX( ABS( inform%obj - 3.25_rp_ ),                                    &
              MAXVAL( ABS( prob%X - (/ 0.5_rp_, 0.5_rp_ /) ) ),                &
              ABS( prob%Y( 1 ) - 3.5_rp_ ),                                    &
              MAXVAL( ABS( prob%Z - (/ - 1.0_rp_, 0.0_rp_ /) ) ) )
   status = inform%status
   CALL SCS_terminate( data, control, inform )

!  tidy up

   DEALLOCATE( prob%G, prob%X_l, prob%X_u, prob%X, prob%Z )
   DEALLOCATE( prob%C_l, prob%C_u, prob%C, prob%Y )
   DEALLOCATE( prob%H%row, prob%H%col, prob%H%val, prob%H%type )
   DEALLOCATE( prob%A%row, prob%A%col, prob%A%val, prob%A%type )

   IF ( status /= GALAHAD_ok .OR. err > tol ) THEN
     WRITE( 6, "( ' SCS test failed, error = ', ES9.2 )" ) err
     STOP 1
   END IF
   WRITE( 6, "( ' SCS test passed, error = ', ES9.2 )" ) err

   END PROGRAM GALAHAD_QPT_SCS_test
