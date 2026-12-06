! THIS VERSION: GALAHAD 5.6 - 2026-12-04 AT 14:33 GMT.

#include "galahad_modules.h"

!  test the reformulation of a linear program as an equivalent l_1 penalty
!  problem by LPQP, and its restoration

   PROGRAM GALAHAD_LPQP_TEST
   USE GALAHAD_KINDS_precision
   USE GALAHAD_QPT_precision
   USE GALAHAD_LPQP_precision
   USE GALAHAD_SYMBOLS
   IMPLICIT NONE
   REAL ( KIND = rp_ ), PARAMETER :: rho = 10.0_rp_
   TYPE ( QPT_problem_type ) :: p
   TYPE ( LPQP_data_type ) :: data
   TYPE ( LPQP_control_type ) :: control
   TYPE ( LPQP_inform_type ) :: inform
   INTEGER ( KIND = ip_ ) :: n, m, smt_stat, test, i, j, l
   LOGICAL :: wrong
   REAL ( KIND = rp_ ), DIMENSION( 6 ), PARAMETER :: A_dense =                &
     (/ 2.0_rp_, 1.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_, 1.0_rp_ /)
   REAL ( KIND = rp_ ), DIMENSION( 2 ) :: C_l, C_u

!  minimize 2 x_1 + x_2 + 2 x_3 subject to c_l <= ( x_1 + x_2, x_2 + x_3 )
!  <= c_u and 0 <= x <= 10. In the first test the constraints are bounded
!  on both sides, and the restored problem must have the original bounds.
!  In the second, the first constraint is inconsistent, which must be
!  reported

   n = 3 ; m = 2
   DO test = 1, 2
     IF ( test == 1 ) THEN
       C_l = (/ 1.0_rp_, 1.0_rp_ /) ; C_u = (/ 2.0_rp_, 3.0_rp_ /)
     ELSE
       C_l = (/ 2.0_rp_, 1.0_rp_ /) ; C_u = (/ 1.0_rp_, 3.0_rp_ /)
     END IF
     ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ), p%C( m ), p%C_l( m ),        &
               p%C_u( m ), p%X( n ), p%Y( m ), p%Z( n ) )
     p%n = n ; p%m = m ; p%f = 0.0_rp_
     p%gradient_kind = GALAHAD_GENERAL
     p%G = (/ 2.0_rp_, 1.0_rp_, 2.0_rp_ /)
     p%X_l = 0.0_rp_ ; p%X_u = 10.0_rp_
     p%C_l = C_l ; p%C_u = C_u
     p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_ ; p%C = 0.0_rp_
     CALL SMT_put( p%A%type, 'COORDINATE', smt_stat ) ; p%A%ne = 4
     ALLOCATE( p%A%row( 4 ), p%A%col( 4 ), p%A%val( 4 ) )
     p%A%row = (/ 1, 1, 2, 2 /) ; p%A%col = (/ 1, 2, 2, 3 /)
     p%A%val = 1.0_rp_
     CALL SMT_put( p%H%type, 'COORDINATE', smt_stat ) ; p%H%ne = 0
     ALLOCATE( p%H%row( 0 ), p%H%col( 0 ), p%H%val( 0 ) )

     CALL LPQP_initialize( control )
     CALL LPQP_formulate( p, rho, .TRUE., data, control, inform )
     IF ( test == 1 ) THEN
       IF ( inform%status /= GALAHAD_ok ) THEN
         WRITE( 6, "( ' range constraint test: LPQP_formulate status = ',     &
        &             I0, ' FAILED' )" ) inform%status
         STOP 1
       END IF
       CALL LPQP_restore( p, data )
       IF ( ANY( p%C_l( : m ) /= C_l ) .OR. ANY( p%C_u( : m ) /= C_u ) ) THEN
         WRITE( 6, "( ' range constraint test: bounds not restored,',         &
        &             ' c_l = ', 2ES9.1, ' c_u = ', 2ES9.1, ' FAILED' )" )     &
           p%C_l( : m ), p%C_u( : m )
         STOP 1
       END IF
       WRITE( 6, "( ' range constraint test: bounds restored' )" )
     ELSE
       IF ( inform%status /= GALAHAD_error_primal_infeasible ) THEN
         WRITE( 6, "( ' inconsistent constraint test: LPQP_formulate',        &
        &             ' status = ', I0, ' FAILED' )" ) inform%status
         STOP 1
       END IF
       WRITE( 6, "( ' inconsistent constraint test: infeasibility',           &
      &           ' reported' )" )
     END IF
     CALL LPQP_terminate( data, control, inform )
     DEALLOCATE( p%G, p%X_l, p%X_u, p%C, p%C_l, p%C_u, p%X, p%Y, p%Z )
     DEALLOCATE( p%A%row, p%A%col, p%A%val, p%A%type )
     DEALLOCATE( p%H%row, p%H%col, p%H%val, p%H%type )
     IF ( ALLOCATED( p%A%ptr ) ) DEALLOCATE( p%A%ptr )
     IF ( ALLOCATED( p%H%ptr ) ) DEALLOCATE( p%H%ptr )
   END DO

!  reformulate the same problem with A = ( 2 1 0 / 0 1 1 ) stored as a dense
!  (test 3) or sparse row-wise (test 4) matrix, and the reformulated
!  Jacobian required in co-ordinate form. The entries from the original
!  Jacobian must be in the correct rows and columns, and the dimensions
!  of the reformulated Jacobian must be those of the reformulated problem

   DO test = 3, 4
     ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ), p%C( m ), p%C_l( m ),        &
               p%C_u( m ), p%X( n ), p%Y( m ), p%Z( n ) )
     p%n = n ; p%m = m ; p%f = 0.0_rp_
     p%gradient_kind = GALAHAD_GENERAL
     p%G = (/ 2.0_rp_, 1.0_rp_, 2.0_rp_ /)
     p%X_l = 0.0_rp_ ; p%X_u = 10.0_rp_
     p%C_l = (/ 1.0_rp_, 1.0_rp_ /) ; p%C_u = (/ 1.0_rp_, 1.0_rp_ /)
     p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_ ; p%C = 0.0_rp_
     IF ( test == 3 ) THEN
       CALL SMT_put( p%A%type, 'DENSE', smt_stat )
       ALLOCATE( p%A%val( m * n ) )
       p%A%val = A_dense
     ELSE
       CALL SMT_put( p%A%type, 'SPARSE_BY_ROWS', smt_stat )
       ALLOCATE( p%A%col( 4 ), p%A%ptr( m + 1 ), p%A%val( 4 ) )
       p%A%col = (/ 1, 2, 2, 3 /) ; p%A%ptr = (/ 1, 3, 5 /)
       p%A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
     END IF
     CALL SMT_put( p%H%type, 'COORDINATE', smt_stat ) ; p%H%ne = 0
     ALLOCATE( p%H%row( 0 ), p%H%col( 0 ), p%H%val( 0 ) )

     CALL LPQP_initialize( control )
     control%a_output_format = 'COORDINATE'
     CALL LPQP_formulate( p, rho, .TRUE., data, control, inform )
     IF ( inform%status /= GALAHAD_ok ) THEN
       WRITE( 6, "( ' co-ordinate output test ', I0, ': LPQP_formulate',      &
      &             ' status = ', I0, ' FAILED' )" ) test, inform%status
       STOP 1
     END IF
     wrong = p%A%m /= p%m .OR. p%A%n /= p%n
     DO l = 1, p%A%ne
       i = p%A%row( l ) ; j = p%A%col( l )
       IF ( i < 1 .OR. i > p%m .OR. j < 1 .OR. j > p%n ) THEN
         wrong = .TRUE.
       ELSE IF ( j <= n ) THEN
         wrong = wrong .OR. p%A%val( l ) /= A_dense( n * ( i - 1 ) + j )
       END IF
     END DO
     IF ( wrong ) THEN
       WRITE( 6, "( ' co-ordinate output test ', I0, ': Jacobian wrong',      &
      &             ' FAILED' )" ) test
       STOP 1
     END IF
     WRITE( 6, "( ' co-ordinate output test ', I0, ': Jacobian correct' )" )  &
       test
     CALL LPQP_restore( p, data )
     CALL LPQP_terminate( data, control, inform )
     DEALLOCATE( p%G, p%X_l, p%X_u, p%C, p%C_l, p%C_u, p%X, p%Y, p%Z )
     DEALLOCATE( p%A%val, p%A%type )
     IF ( ALLOCATED( p%A%row ) ) DEALLOCATE( p%A%row )
     IF ( ALLOCATED( p%A%col ) ) DEALLOCATE( p%A%col )
     IF ( ALLOCATED( p%A%ptr ) ) DEALLOCATE( p%A%ptr )
     DEALLOCATE( p%H%row, p%H%col, p%H%val, p%H%type )
     IF ( ALLOCATED( p%H%ptr ) ) DEALLOCATE( p%H%ptr )
   END DO
   WRITE( 6, "( /, ' tests completed' )" )
   END PROGRAM GALAHAD_LPQP_TEST
