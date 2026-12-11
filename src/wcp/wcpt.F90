! THIS VERSION: GALAHAD 5.6 - 2026-12-10 AT 22:09 GMT.
#include "galahad_modules.h"
   PROGRAM GALAHAD_WCP_test_program
   USE GALAHAD_KINDS_precision
   USE GALAHAD_QPT_precision
   USE GALAHAD_WCP_precision
   USE GALAHAD_SYMBOLS, ONLY: GALAHAD_error_unknown_solver,                  &
                              GALAHAD_unavailable_option
   IMPLICIT NONE
   REAL ( KIND = rp_ ), PARAMETER :: infty = 10.0_rp_ ** 20
   TYPE ( QPT_problem_type ) :: p
   TYPE ( WCP_data_type ) :: data
   TYPE ( WCP_control_type ) :: control
   TYPE ( WCP_inform_type ) :: info
   INTEGER ( KIND = ip_ ) :: i, n, m, a_ne, gradient_kind, data_storage_type
   INTEGER ( KIND = ip_ ) :: status, smt_stat, l
   INTEGER ( KIND = ip_ ) :: scratch_out = 56
   REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: R
   CHARACTER ( len = 1 ) :: st
!  CHARACTER( 10 ) :: probname = "TESTDECK  "
!  CHARACTER( 16 ) :: filename = "TESTDECK.SIF    "

   p%gradient_kind = 1
   p%f = 0.0_rp_

!  ================
!  error exit tests
!  ================

   WRITE( 6, "( /, ' error exit tests ', / )" )

!  tests for status = - 1 ... - 3

   n = 3 ; m = 2 ; a_ne = 4
   ALLOCATE( p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y_l( m ), p%Z_l( n ), p%Y_u( m ), p%Z_u( n ) )
   ALLOCATE( p%A%ptr( m + 1 ) )

   p%new_problem_structure = .TRUE.
   p%n = n ; p%m = m
   p%C_l = (/ 1.0_rp_, 2.0_rp_ /)
   p%C_u = (/ 4.0_rp_, infty /)
   p%X_l = (/ - 1.0_rp_, - infty, - infty /)
   p%X_u = (/ 1.0_rp_, infty, 2.0_rp_ /)

   CALL WCP_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
   control%restore_problem = 1

   DO status = 1, 3
     IF ( status == 2 ) CYCLE
     IF ( status == 3 ) CYCLE
     ALLOCATE( p%A%val( a_ne ), p%A%row( 0 ), p%A%col( a_ne ) )
     CALL SMT_put( p%A%type, 'SPARSE_BY_ROWS', smt_stat )
     p%A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
     p%A%col = (/ 1, 2, 2, 3 /)
     p%A%ptr = (/ 1, 3, 5 /)
     p%X = 0.0_rp_
     p%Y_l = 0.0_rp_ ; p%Z_l = 0.0_rp_ ; p%Y_u = 0.0_rp_ ; p%Z_u = 0.0_rp_

     IF ( status == 1 ) THEN
       p%n = 0 ; p%m = - 1
     ELSE IF ( status == 3 ) THEN
       DEALLOCATE( p%A%val )
       ALLOCATE( p%A%val( 1 ) )
     END IF

     CALL WCP_solve( p, data, control, info )
     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &      F6.1, ' status = ', I6 )" ) status, info%iter, info%obj, info%status
     ELSE
       WRITE( 6, "(I2, ': WCP_solve exit status = ', I6 )") status, info%status
     END IF
     DEALLOCATE( p%A%val, p%A%row, p%A%col )
     IF ( status == 1 ) THEN
       p%n = n ; p%m = m
     END IF
   END DO

   CALL WCP_terminate( data, control, info )
   DEALLOCATE( p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y_l, p%Z_l, p%Y_u, p%Z_u, p%C, p%A%ptr )

!  special test for status = - 4

   status = 4
   n = 1 ; m = 0 ; a_ne = 0
   ALLOCATE( p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y_l( m ), p%Z_l( n ), p%Y_u( m ), p%Z_u( n ) )
   ALLOCATE( p%A%ptr( m + 1 ) )
   ALLOCATE( p%A%val( a_ne ), p%A%row( a_ne ), p%A%col( a_ne ) )
   p%new_problem_structure = .TRUE.
   IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
   CALL SMT_put( p%A%type, 'COORDINATE', smt_stat )
   p%n = n ; p%m = m ; p%A%ne = a_ne
   p%X_l = (/ 0.0_rp_ /)
   p%X_u = (/ infty /)
   CALL WCP_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
   control%restore_problem = 1
   control%maxit = 1
!  control%print_level = 1
#ifdef REAL_32
   control%stop_c = 10.0_rp_ ** ( - 37 )
#else
   control%stop_c = 10.0_rp_ ** ( - 80 )
#endif
   p%X = 0.0_rp_
   p%Y_l = 0.0_rp_ ; p%Z_l = 0.0_rp_ ; p%Y_u = 0.0_rp_ ; p%Z_u = 0.0_rp_
   CALL WCP_solve( p, data, control, info )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &      F6.1, ' status = ', I6 )" ) status, info%iter, info%obj, info%status
     ELSE
       WRITE( 6, "(I2, ': WCP_solve exit status = ', I6 )") status, info%status
   END IF
   CALL WCP_terminate( data, control, info )
   DEALLOCATE( p%A%val, p%A%row, p%A%col )
   DEALLOCATE( p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y_l, p%Z_l, p%Y_u, p%Z_u, p%C, p%A%ptr )

!  tests for status = - 5 ... - 8

   n = 3 ; m = 2 ; a_ne = 4
   ALLOCATE( p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y_l( m ), p%Z_l( n ), p%Y_u( m ), p%Z_u( n ) )
   ALLOCATE( p%A%ptr( m + 1 ) )
   ALLOCATE( p%X0( n ) )

   p%new_problem_structure = .TRUE.
   p%n = n ; p%m = m
   p%C_l = (/ 1.0_rp_, 2.0_rp_ /)
   p%C_u = (/ 4.0_rp_, infty /)
   p%X_l = (/ - 1.0_rp_, - infty, - infty /)
   p%X_u = (/ 1.0_rp_, infty, 2.0_rp_ /)
   p%X0 = (/  -2.0_rp_, 1.0_rp_, 3.0_rp_ /)

   CALL WCP_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
   control%restore_problem = 1

   DO status = 5, 8
     IF ( status == 7 ) CYCLE
     IF ( status == 8 ) CYCLE
     ALLOCATE( p%A%val( a_ne ), p%A%row( 0 ), p%A%col( a_ne ) )
     IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
     CALL SMT_put( p%A%type, 'SPARSE_BY_ROWS', smt_stat )
     p%A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
     p%A%col = (/ 1, 2, 2, 3 /)
     p%A%ptr = (/ 1, 3, 5 /)
     p%X = 0.0_rp_
     p%Y_l = 0.0_rp_ ; p%Z_l = 0.0_rp_ ; p%Y_u = 0.0_rp_ ; p%Z_u = 0.0_rp_

     IF ( status == 5 ) THEN
       p%X_u( 1 ) = - 2.0_rp_
     ELSE IF ( status == 6 ) THEN
       p%new_problem_structure = .TRUE.
       p%n = n ; p%m = m
       p%C_l = (/ 1.0_rp_, 2.0_rp_ /)
       p%C_u = (/ 4.0_rp_, infty /)
       p%X_l = (/ - 1.0_rp_, 8.0_rp_, - infty /)
       p%X_u = (/ 1.0_rp_, infty, 2.0_rp_ /)
     ELSE
     END IF

     CALL WCP_solve( p, data, control, info )
     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &      F6.1, ' status = ', I6 )" ) status, info%iter, info%obj, info%status
     ELSE
       WRITE( 6, "(I2, ': WCP_solve exit status = ', I6 )") status, info%status
     END IF
     DEALLOCATE( p%A%val, p%A%row, p%A%col )
     IF ( status == 8 ) THEN
       control%stop_c = EPSILON( 1.0_rp_ ) ** 0.33
     END IF
   END DO

   CALL WCP_terminate( data, control, info )
   DEALLOCATE( p%X0, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y_l, p%Z_l, p%Y_u, p%Z_u, p%C, p%A%ptr )

!  =====================================
!  basic test of various storage formats
!  =====================================

   WRITE( 6, "( /, ' basic tests of storage formats ', / )" )
   n = 3 ; m = 2 ; a_ne = 4
   ALLOCATE( p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y_l( m ), p%Z_l( n ), p%Y_u( m ), p%Z_u( n ) )

   p%new_problem_structure = .TRUE.
   p%n = n ; p%m = m
   p%C_l = (/ 1.0_rp_, 2.0_rp_ /)
   p%C_u = (/ 2.0_rp_, 2.0_rp_ /)
   p%X_l = (/ - 1.0_rp_, - infty, - infty /)
   p%X_u = (/ 1.0_rp_, infty, 2.0_rp_ /)
   ALLOCATE( p%A%ptr( m + 1 ) )
   DO data_storage_type = 0, 2
     CALL WCP_initialize( data, control, info )
     CALL WHICH_sls( control )
     control%infinity = infty
     control%restore_problem = 2
     control%print_level = 0
     control%mu_target = 1.0_rp_
!    control%print_level = 3
!    control%FDC_control%print_level = 3
     DO gradient_kind = 0, 2
       p%gradient_kind = gradient_kind
       p%new_problem_structure = .TRUE.
       IF ( p%gradient_kind == 2 ) THEN
         ALLOCATE( p%G( n ) )
         p%G = (/ 0.1_rp_, 1.0_rp_, 2.0_rp_ /)
       END IF
       IF ( data_storage_type == 0 ) THEN
         st = 'C'
         ALLOCATE( p%A%val( a_ne ), p%A%row( a_ne ), p%A%col( a_ne ) )
         IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
         CALL SMT_put( p%A%type, 'COORDINATE', smt_stat )
         p%A%row = (/ 1, 1, 2, 2 /)
         p%A%col = (/ 1, 2, 2, 3 /) ; p%A%ne = a_ne
       ELSE IF ( data_storage_type == 1 ) THEN
         st = 'R'
         ALLOCATE( p%A%val( a_ne ), p%A%row( 0 ), p%A%col( a_ne ) )
         IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
         CALL SMT_put( p%A%type, 'SPARSE_BY_ROWS', smt_stat )
         p%A%col = (/ 1, 2, 2, 3 /)
         p%A%ptr = (/ 1, 3, 5 /)
       ELSE
         st = 'D'
         ALLOCATE( p%A%val( n*m ), p%A%row( 0 ), p%A%col( n*m ) )
         IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
         CALL SMT_put( p%A%type, 'DENSE', smt_stat )
       END IF
       control%stop_c = 10.0_rp_ ** ( - 12 )
       DO i = 1, 2
         IF ( data_storage_type == 0 ) THEN
           p%A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
         ELSE IF ( data_storage_type == 1 ) THEN
           p%A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
         ELSE
           p%A%val = (/ 2.0_rp_, 1.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_, 1.0_rp_ /)
         END IF
         p%X = (/  -2.0_rp_, 1.0_rp_,  3.0_rp_ /)
         p%Y_l = 0.0_rp_ ; p%Z_l = 0.0_rp_ ; p%Y_u = 0.0_rp_ ; p%Z_u = 0.0_rp_
         CALL WCP_solve( p, data, control, info )
         IF ( info%status == 0 ) THEN
           WRITE( 6, "( A1, 2I1, ':', I6, ' iterations. Value = ', F6.1 )" ) &
             st, gradient_kind + 1, i, info%iter, info%obj
         ELSE
           WRITE( 6, "( ' WCP_solve exit status = ', I6 ) " ) info%status
         END IF
       END DO
       IF ( p%gradient_kind == 2 ) DEALLOCATE( p%G )
       DEALLOCATE( p%A%val, p%A%row, p%A%col )
     END DO
     CALL WCP_terminate( data, control, info )
   END DO
   DEALLOCATE( p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y_l, p%Z_l, p%Y_u, p%Z_u, p%C, p%A%ptr )

!  =============================
!  basic test of various options
!  =============================

   WRITE( 6, "( /, ' basic tests of options ', / )" )

   n = 2 ; m = 1 ; a_ne = 2
   ALLOCATE( p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y_l( m ), p%Z_l( n ), p%Y_u( m ), p%Z_u( n ) )
   ALLOCATE( p%A%ptr( m + 1 ) )
   ALLOCATE( p%X0( n ) )

   p%n = n ; p%m = m
   p%C_l = (/ 1.0_rp_ /)
   p%C_u = (/ 1.0_rp_ /)
   p%X_l = (/ 0.0_rp_, 0.0_rp_ /)
   p%X_u = (/ 2.0_rp_, 3.0_rp_ /)
   p%X0 = (/  -2.0_rp_, 1.0_rp_ /)

   p%gradient_kind = 1
   p%new_problem_structure = .TRUE.
   ALLOCATE( p%A%val( a_ne ), p%A%row( 0 ), p%A%col( a_ne ) )
   IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
   CALL SMT_put( p%A%type, 'SPARSE_BY_ROWS', smt_stat )
   p%A%col = (/ 1, 2 /)
   p%A%ptr = (/ 1, 3 /)
   CALL WCP_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
   control%restore_problem = 2
   control%mu_target = 1.0_rp_
!  control%print_level = 3

!  test with new and existing data

   DO i = 0, 7
     IF ( i == 1 ) THEN
       control%factor = - 1
     ELSE IF ( i == 2 ) THEN
       control%factor = 1
     ELSE IF ( i == 3 ) THEN
       control%max_col = 0
     ELSE IF ( i == 4 ) THEN
       control%factor = 2
     ELSE IF ( i == 5 ) THEN
       control%just_feasible = .TRUE.
     ELSE IF ( i == 6 ) THEN
     ELSE IF ( i == 7 ) THEN
       control%mu_target = 10.0_rp_
     END IF

     p%A%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%X = 0.0_rp_
     p%Y_l = 0.0_rp_ ; p%Z_l = 0.0_rp_ ; p%Y_u = 0.0_rp_ ; p%Z_u = 0.0_rp_
!    control%print_level = 4
     CALL WCP_solve( p, data, control, info )
!    write(6,"('x=', 2ES12.4)") p%X
     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &       F6.1, ' status = ', I6 )" ) i, info%iter, info%obj, info%status
     ELSE
       WRITE( 6, "( I2, ': WCP_solve exit status = ', I6 ) " ) i, info%status
     END IF
   END DO
   CALL WCP_terminate( data, control, info )

!  case when there are no bounded variables

   p%X_l = (/ - infty, - infty /)
   p%X_u = (/ infty, infty /)
   p%new_problem_structure = .TRUE.
   IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
   CALL SMT_put( p%A%type, 'SPARSE_BY_ROWS', smt_stat )
   p%A%col = (/ 1, 2 /)
   p%A%ptr = (/ 1, 3 /)
   CALL WCP_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
   control%restore_problem = 2
!  control%print_level = 4
   control%mu_target = 1.0_rp_

   DO i = 8, 8

     p%A%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%X = 0.0_rp_
     p%Y_l = 0.0_rp_ ; p%Z_l = 0.0_rp_ ; p%Y_u = 0.0_rp_ ; p%Z_u = 0.0_rp_
     CALL WCP_solve( p, data, control, info )
!    write(6,"('x=', 2ES12.4)") p%X
     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &       F6.1, ' status = ', I6 )" ) i, info%iter, info%obj, info%status
     ELSE
       WRITE( 6, "( I2, ': WCP_solve exit status = ', I6 ) " ) i, info%status
     END IF
   END DO
   CALL WCP_terminate( data, control, info )

!  case when there are no free variables

   p%X_l = (/ 0.5_rp_, 0.5_rp_ /)
   p%X_u = (/ 0.5_rp_, 0.5_rp_ /)
   p%new_problem_structure = .TRUE.
   IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
   CALL SMT_put( p%A%type, 'SPARSE_BY_ROWS', smt_stat )
   p%A%col = (/ 1, 2 /)
   p%A%ptr = (/ 1, 3 /)
   CALL WCP_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
   control%restore_problem = 1
!  control%print_level = 1
   DO i = 9, 9

     p%A%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%X = 0.0_rp_
     p%Y_l = 0.0_rp_ ; p%Z_l = 0.0_rp_ ; p%Y_u = 0.0_rp_ ; p%Z_u = 0.0_rp_
!    control%print_level = 1
     CALL WCP_solve( p, data, control, info )
!    write(6,"('x=', 2ES12.4)") p%X
     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &       F6.1, ' status = ', I6 )" ) i, info%iter, info%obj, info%status
     ELSE
       WRITE( 6, "( I2, ': WCP_solve exit status = ', I6 ) " ) i, info%status
     END IF
   END DO
   CALL WCP_terminate( data, control, info )
   DEALLOCATE( p%A%val, p%A%row, p%A%col )
   DEALLOCATE( p%X0, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y_l, p%Z_l, p%Y_u, p%Z_u, p%C, p%A%ptr )

!  ============================
!  full test of generic problem
!  ============================

   WRITE( 6, "( /, ' full test of generic problems ', / )" )

   n = 14 ; m = 17 ; a_ne = 46
   ALLOCATE( p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y_l( m ), p%Z_l( n ), p%Y_u( m ), p%Z_u( n ) )
   ALLOCATE( p%A%ptr( m + 1 ) )
   ALLOCATE( p%A%val( a_ne ), p%A%row( a_ne ), p%A%col( a_ne ) )
   ALLOCATE( p%X0( n ) )
   p%new_problem_structure = .TRUE.
   IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
   CALL SMT_put( p%A%type, 'COORDINATE', smt_stat )
   p%n = n ; p%m = m ; p%A%ne = a_ne
   p%C_l = (/ 4.0_rp_, 2.0_rp_, 6.0_rp_, - 100.0_rp_, - 100.0_rp_,             &
              4.0_rp_, 2.0_rp_, 6.0_rp_, - 100.0_rp_, - 100.0_rp_,             &
              - 10.0_rp_, - 10.0_rp_, - 10.0_rp_, - 10.0_rp_,                  &
              - 10.0_rp_, - 10.0_rp_, - 10.0_rp_ /)
   p%C_u = (/ 4.0_rp_, 100.0_rp_, 10.0_rp_, 2.0_rp_, 100.0_rp_,                &
              4.0_rp_, 100.0_rp_, 10.0_rp_, 2.0_rp_, 100.0_rp_,                &
              10.0_rp_, 10.0_rp_, 10.0_rp_, 10.0_rp_,                          &
              10.0_rp_, 10.0_rp_, 10.0_rp_ /)
   p%X_l = (/ 1.0_rp_, 0.0_rp_, 1.0_rp_, 2.0_rp_, -100.0_rp_, -100.0_rp_,      &
              -100.0_rp_, 1.0_rp_, 0.0_rp_, 1.0_rp_, 2.0_rp_, -100.0_rp_,      &
              -100.0_rp_, -100.0_rp_ /)
   p%X_u = (/ 1.0_rp_, 100.0_rp_, 100.0_rp_, 3.0_rp_, 4.0_rp_, 0.0_rp_,        &
              100.0_rp_, 1.0_rp_, 100.0_rp_, 100.0_rp_, 3.0_rp_, 4.0_rp_,      &
              0.0_rp_, 100.0_rp_ /)
   p%A%val = (/ 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                   &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,          &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                   &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                   &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,          &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                   &
                1.0_rp_, - 1.0_rp_, 1.0_rp_, - 1.0_rp_, 1.0_rp_, - 1.0_rp_,    &
                1.0_rp_, - 1.0_rp_, 1.0_rp_, - 1.0_rp_, 1.0_rp_, - 1.0_rp_,    &
                1.0_rp_, - 1.0_rp_ /)
   p%A%row = (/ 1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 5, 5, 5,                &
                6, 6, 6, 7, 7, 8, 8, 8, 8, 8, 8, 9, 9, 10, 10, 10,             &
                11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16, 17, 17 /)
   p%A%col = (/ 1, 3, 5, 1, 2, 1, 2, 3, 4, 5, 6, 5, 6, 2, 4, 6,                &
                8, 10, 12, 8, 9, 8, 9, 10, 11, 12, 13, 12, 13, 9, 11, 13,      &
                1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14 /)

   p%gradient_kind = 1

   CALL WCP_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
   control%restore_problem = 2
   control%out = scratch_out
   control%error = scratch_out
   control%print_level = 101
!  control%out = 6
!  control%error = 6
!  control%print_level = 1
   control%mu_target = 1.0_rp_
   p%X = 0.0_rp_
   p%Y_l = 0.0_rp_ ; p%Z_l = 0.0_rp_ ; p%Y_u = 0.0_rp_ ; p%Z_u = 0.0_rp_
   p%X0 = p%X
   OPEN( UNIT = scratch_out, STATUS = 'SCRATCH' )
   CALL WCP_solve( p, data, control, info )
   CLOSE( UNIT = scratch_out )
    IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &       F6.1, ' status = ', I6 )" ) 1, info%iter, info%obj, info%status
   ELSE
     WRITE( 6, "( I2, ': WCP_solve exit status = ', I6 ) " ) 1, info%status
   END IF
   CALL WCP_terminate( data, control, info )

!  CALL QPT_A_from_C_to_S( p, i )
!  write(6,*) ' exitcode ', i
!  CALL QPT_write_to_sif( p, probname, filename, 6, .FALSE., .FALSE.,          &
!                         0.5 * infty, no_H = .TRUE. )
   DEALLOCATE( p%A%val, p%A%ptr, p%A%row, p%A%col )
   DEALLOCATE( p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y_l, p%Z_l, p%Y_u, p%Z_u, p%C )

!  second example

   n = 14 ; m = 17 ; a_ne = 46
   ALLOCATE( p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y_l( m ), p%Z_l( n ), p%Y_u( m ), p%Z_u( n ) )
   ALLOCATE( p%A%ptr( m + 1 ) )
   ALLOCATE( p%A%val( a_ne ), p%A%row( a_ne ), p%A%col( a_ne ) )
   p%new_problem_structure = .TRUE.
   IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
   CALL SMT_put( p%A%type, 'COORDINATE', smt_stat )
   p%n = n ; p%m = m ; p%A%ne = a_ne
   p%C_l = (/ 4.0_rp_, 2.0_rp_, 6.0_rp_, - 100.0_rp_, - 100.0_rp_,             &
              4.0_rp_, 2.0_rp_, 6.0_rp_, - 100.0_rp_, - 100.0_rp_,             &
              - 10.0_rp_, - 10.0_rp_, - 10.0_rp_, - 10.0_rp_,                  &
              - 10.0_rp_, - 10.0_rp_, - 10.0_rp_ /)
   p%C_u = (/ 4.0_rp_, infty, 10.0_rp_, 2.0_rp_, 100.0_rp_,                    &
              4.0_rp_, infty, 10.0_rp_, 2.0_rp_, 100.0_rp_,                    &
              10.0_rp_, 10.0_rp_, 10.0_rp_, 10.0_rp_,                          &
              10.0_rp_, 10.0_rp_, 10.0_rp_ /)
   p%X_l = (/ 1.0_rp_, 0.0_rp_, 1.0_rp_, 2.0_rp_, -100.0_rp_, -100.0_rp_,      &
              -100.0_rp_, 1.0_rp_, 0.0_rp_, 1.0_rp_, 2.0_rp_, -100.0_rp_,      &
              -100.0_rp_, -100.0_rp_ /)
   p%X_u = (/ 1.0_rp_, 100.0_rp_, 100.0_rp_, 3.0_rp_, 4.0_rp_, 0.0_rp_,        &
              100.0_rp_, 1.0_rp_, 100.0_rp_, 100.0_rp_, 3.0_rp_, 4.0_rp_,      &
              0.0_rp_, 100.0_rp_ /)
   p%A%val = (/ 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                   &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,          &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                   &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                   &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,          &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                   &
                1.0_rp_, - 1.0_rp_, 1.0_rp_, - 1.0_rp_, 1.0_rp_, - 1.0_rp_,    &
                1.0_rp_, - 1.0_rp_, 1.0_rp_, - 1.0_rp_, 1.0_rp_, - 1.0_rp_,    &
                1.0_rp_, - 1.0_rp_ /)
   p%A%row = (/ 1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 5, 5, 5,                &
                6, 6, 6, 7, 7, 8, 8, 8, 8, 8, 8, 9, 9, 10, 10, 10,             &
                11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16, 17, 17 /)
   p%A%col = (/ 1, 3, 5, 1, 2, 1, 2, 3, 4, 5, 6, 5, 6, 2, 4, 6,                &
                8, 10, 12, 8, 9, 8, 9, 10, 11, 12, 13, 12, 13, 9, 11, 13,      &
                1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14 /)

   CALL WCP_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
   control%treat_zero_bounds_as_general = .TRUE.
   control%restore_problem = 2
   control%out = scratch_out
   control%error = scratch_out
   control%print_level = 101
!  control%out = 6
!  control%error = 6
!  control%print_level = 1
   control%stop_c = 10.0_rp_ ** ( - 10 )
   control%mu_target = 1.0_rp_
   p%X = 0.0_rp_
   p%Y_l = 0.0_rp_ ; p%Z_l = 0.0_rp_ ; p%Y_u = 0.0_rp_ ; p%Z_u = 0.0_rp_
   OPEN( UNIT = scratch_out, STATUS = 'SCRATCH' )
   CALL WCP_solve( p, data, control, info )
!  CLOSE( UNIT = scratch_out )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &       F6.1, ' status = ', I6 )" ) 2, info%iter, info%obj, info%status
   ELSE
     WRITE( 6, "( I2, ': WCP_solve exit status = ', I6 ) " ) 2, info%status
   END IF
   CALL WCP_terminate( data, control, info )
   DEALLOCATE( p%A%val, p%A%row, p%A%col )
   DEALLOCATE( p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y_l, p%Z_l, p%Y_u, p%Z_u, p%C )
   DEALLOCATE( p%A%type )

!  ======================================================================
!  check that the multipliers of equality constraints are returned. For
!  g = ( 0, 2, 0 ), 1 <= 2 x_1 + x_2 <= 2, x_2 + x_3 = 2, -1 <= x_1 <= 1
!  and x_3 <= 2, the well-centred point must satisfy the dual equations
!  g = A^T ( y_l + y_u ) + z_l + z_u to within the dual accuracy required
!  ======================================================================

   WRITE( 6, "( /, ' equality multiplier test ', / )" )
   n = 3 ; m = 2 ; a_ne = 4
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y_l( m ), p%Z_l( n ), p%Y_u( m ), p%Z_u( n ) )
   ALLOCATE( p%C( m ), R( n ) )
   p%new_problem_structure = .TRUE.
   p%n = n ; p%m = m ; p%gradient_kind = 2
   p%G = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_ /)
   p%C_l = (/ 1.0_rp_, 2.0_rp_ /) ; p%C_u = (/ 2.0_rp_, 2.0_rp_ /)
   p%X_l = (/ - 1.0_rp_, - infty, - infty /)
   p%X_u = (/ 1.0_rp_, infty, 2.0_rp_ /)
   CALL SMT_put( p%A%type, 'COORDINATE', smt_stat ) ; p%A%ne = a_ne
   ALLOCATE( p%A%val( a_ne ), p%A%row( a_ne ), p%A%col( a_ne ) )
   p%A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
   p%A%row = (/ 1, 1, 2, 2 /) ; p%A%col = (/ 1, 2, 2, 3 /)
   CALL WCP_initialize( data, control, info )
   CALL WHICH_sls( control )
   p%X = 0.0_rp_
   p%Y_l = 0.0_rp_ ; p%Z_l = 0.0_rp_ ; p%Y_u = 0.0_rp_ ; p%Z_u = 0.0_rp_
   CALL WCP_solve( p, data, control, info )

!  skip the test if the linear solver requested is not available

   IF ( info%status == GALAHAD_error_unknown_solver .OR.                       &
        info%status == GALAHAD_unavailable_option ) THEN
     WRITE( 6, "( ' skipped, WCP_solve exit status = ', I0 )" ) info%status
   ELSE IF ( info%status /= 0 ) THEN
     WRITE( 6, "( ' WCP_solve exit status = ', I0, ' FAILED' )" ) info%status
     STOP 1
   ELSE
     R = p%G - p%Z_l - p%Z_u
     DO l = 1, a_ne
       R( p%A%col( l ) ) = R( p%A%col( l ) ) - p%A%val( l ) *                  &
         ( p%Y_l( p%A%row( l ) ) + p%Y_u( p%A%row( l ) ) )
     END DO
     IF ( MAXVAL( ABS( R ) ) > control%stop_d ) THEN
       WRITE( 6, "( ' dual residual = ', ES8.1, ' FAILED' )" )                 &
         MAXVAL( ABS( R ) )
       STOP 1
     ELSE
       WRITE( 6, "( ' dual equations satisfied' )" )
     END IF
   END IF
   CALL WCP_terminate( data, control, info )
   DEALLOCATE( p%A%val, p%A%row, p%A%col, p%A%type, p%G )
   DEALLOCATE( p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y_l, p%Z_l, p%Y_u, p%Z_u, p%C, R )


!  test A in every storage format

   CALL LP_FORMAT_TESTS( )
!  storage formats in the import routine

   CALL IMPORT_FORMAT_TESTS( )

   WRITE( 6, "( /, ' tests completed' )" )

!  check that the specification file sets output-line-prefix

   BLOCK
     TYPE ( WCP_data_type ), SAVE :: sdata
     TYPE ( WCP_control_type ), SAVE :: control
     TYPE ( WCP_inform_type ), SAVE :: inform
     INTEGER ( KIND = ip_ ) :: spec_unit
     CALL WCP_initialize( sdata, control, inform )
     OPEN( NEWUNIT = spec_unit, STATUS = 'SCRATCH' )
     WRITE( spec_unit, "( 'BEGIN WCP SPECIFICATIONS' )" )
     WRITE( spec_unit, "( '  output-line-prefix  ""WCP""' )" )
     WRITE( spec_unit, "( 'END WCP SPECIFICATIONS' )" )
     REWIND( spec_unit )
     CALL WCP_read_specfile( control, spec_unit )
     CLOSE( spec_unit )
     IF ( TRIM( control%prefix ) /= '"WCP"' ) THEN
       WRITE( 6, "( ' WCP specification file test FAILED' )" )
       STOP 1
     END IF
     CALL WCP_terminate( sdata, control, inform )
     WRITE( 6, "( ' WCP specification file test passed' )" )
   END BLOCK

   CONTAINS
     SUBROUTINE WHICH_sls( control )
     TYPE ( WCP_control_type ) :: control
#include "galahad_sls_defaults.h"
     control%FDC_control%use_sls = use_sls
     control%FDC_control%symmetric_linear_solver = symmetric_linear_solver
     control%SBLS_control%symmetric_linear_solver = symmetric_linear_solver
     control%SBLS_control%definite_linear_solver = definite_linear_solver
     END SUBROUTINE WHICH_sls

!-*-*-*-*-*-   L P _ F O R M A T _ T E S T S   S U B R O U T I N E   -*-*-*-*-*-

     SUBROUTINE LP_FORMAT_TESTS( )

!  Check that A may be given in any of the six storage formats (co-ordinate,
!  sparse by rows or columns, and dense by rows or columns, with DENSE a
!  synonym for DENSE_BY_ROWS), with the type strings in either case (the
!  types are set by QPT_put_A, which converts them to upper case). The
!  problem

!    find a well-centred point satisfying  c_l <= Ax <= c_u, x_l <= x <= x_u,

!  with A = ( 2 1 0 / 0 1 1 ), is solved for each format. The points found
!  must agree with those found with A in upper-case co-ordinate form. Each
!  problem is then re-solved with new_problem_structure = .FALSE. and the
!  values of A doubled, reusing the structure from the first pass.

!  Local variables

     INTEGER ( KIND = ip_ ), PARAMETER :: n = 3, m = 2, nf = 6
     REAL ( KIND = rp_ ), PARAMETER :: infty_f = 10.0_rp_ ** 20
     INTEGER ( KIND = ip_ ) :: ia, pass, failures, stat
     REAL ( KIND = rp_ ) :: tol, err
     REAL ( KIND = rp_ ), DIMENSION( n, 2 ) :: X_ref
     INTEGER ( KIND = ip_ ), DIMENSION( 0 : nf ), PARAMETER ::                 &
       fmt_id = (/ 1, 1, 2, 3, 4, 4, 5 /)
     CHARACTER ( LEN = 17 ), DIMENSION( 0 : nf ), PARAMETER ::                 &
       types = (/ 'COORDINATE       ', 'coordinate       ',                    &
                  'Sparse_By_Rows   ', 'sparse_by_columns',                    &
                  'dense            ', 'Dense_By_Rows    ',                    &
                  'DENSE_BY_COLUMNS ' /)
     TYPE ( QPT_problem_type ) :: pf
     TYPE ( WCP_data_type ), SAVE :: dataf
     TYPE ( WCP_control_type ) :: controlf
     TYPE ( WCP_inform_type ) :: informf

     WRITE( 6, "( /, ' storage format tests', / )" )
     tol = EPSILON( 1.0_rp_ ) ** 0.25 ; failures = 0
     pf%n = n ; pf%m = m ; pf%f = 0.0_rp_ ; pf%gradient_kind = 1
     ALLOCATE( pf%X_l( n ), pf%X_u( n ), pf%C( m ), pf%C_l( m ),               &
               pf%C_u( m ), pf%X( n ), pf%Y_l( m ), pf%Y_u( m ), pf%Z_l( n ),  &
               pf%Z_u( n ) )
     pf%X_l = (/ - 1.0_rp_, - 10.0_rp_, - 10.0_rp_ /)
     pf%X_u = (/ 1.0_rp_, 10.0_rp_, 2.0_rp_ /)
     pf%C_l = (/ 1.0_rp_, 2.0_rp_ /) ; pf%C_u = (/ 4.0_rp_, infty_f /)

!  loop over the formats for A, the first being the reference

     DO ia = 0, nf
       CALL WCP_initialize( dataf, controlf, informf )
       CALL WHICH_sls( controlf )
       controlf%infinity = infty_f
       DO pass = 1, 2
         pf%new_problem_structure = pass == 1

!  A = ( 2 1 0 / 0 1 1 )

         IF ( pf%new_problem_structure ) THEN
           IF ( ALLOCATED( pf%A%type ) ) DEALLOCATE( pf%A%type )
           IF ( ALLOCATED( pf%A%row ) ) DEALLOCATE( pf%A%row )
           IF ( ALLOCATED( pf%A%col ) ) DEALLOCATE( pf%A%col )
           IF ( ALLOCATED( pf%A%ptr ) ) DEALLOCATE( pf%A%ptr )
           IF ( ALLOCATED( pf%A%val ) ) DEALLOCATE( pf%A%val )
           CALL QPT_put_A( pf%A%type, TRIM( types( ia ) ), inform = stat )
           IF ( stat /= 0 ) STOP 1
           SELECT CASE ( fmt_id( ia ) )
           CASE ( 1 )
             ALLOCATE( pf%A%row( 4 ), pf%A%col( 4 ), pf%A%val( 4 ) )
             pf%A%ne = 4
             pf%A%row = (/ 1, 1, 2, 2 /) ; pf%A%col = (/ 1, 2, 2, 3 /)
           CASE ( 2 )
             ALLOCATE( pf%A%col( 4 ), pf%A%ptr( m + 1 ), pf%A%val( 4 ) )
             pf%A%col = (/ 1, 2, 2, 3 /) ; pf%A%ptr = (/ 1, 3, 5 /)
           CASE ( 3 )
             ALLOCATE( pf%A%row( 4 ), pf%A%ptr( n + 1 ), pf%A%val( 4 ) )
             pf%A%row = (/ 1, 1, 2, 2 /) ; pf%A%ptr = (/ 1, 2, 4, 5 /)
           CASE DEFAULT
             ALLOCATE( pf%A%val( m * n ) )
           END SELECT
         END IF
         SELECT CASE ( fmt_id( ia ) )
         CASE ( 1, 2, 3 )
           pf%A%val = REAL( pass, KIND = rp_ )                                 &
             * (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
         CASE ( 4 )
           pf%A%val = REAL( pass, KIND = rp_ )                                 &
             * (/ 2.0_rp_, 1.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_, 1.0_rp_ /)
         CASE ( 5 )
           pf%A%val = REAL( pass, KIND = rp_ )                                 &
             * (/ 2.0_rp_, 0.0_rp_, 1.0_rp_, 1.0_rp_, 0.0_rp_, 1.0_rp_ /)
         END SELECT
         pf%X = 0.0_rp_ ; pf%Y_l = 0.0_rp_ ; pf%Y_u = 0.0_rp_
         pf%Z_l = 0.0_rp_ ; pf%Z_u = 0.0_rp_
         CALL WCP_solve( pf, dataf, controlf, informf )
         IF ( informf%status == GALAHAD_error_unknown_solver .OR.              &
              informf%status == GALAHAD_unavailable_option ) THEN
           WRITE( 6, "( ' A ', A, ' pass ', I0, ': status ', I0,               &
          &             ' skipped' )" ) types( ia ), pass, informf%status
           EXIT
         ELSE IF ( informf%status /= 0 ) THEN
           WRITE( 6, "( ' A ', A, ' pass ', I0, ': status ', I0, ' FAILED' )" )&
             types( ia ), pass, informf%status
           failures = failures + 1
         ELSE IF ( ia == 0 ) THEN
           X_ref( : , pass ) = pf%X
         ELSE
           err = MAXVAL( ABS( pf%X - X_ref( : , pass ) ) )                     &
                   / MAX( 1.0_rp_, MAXVAL( ABS( X_ref( : , pass ) ) ) )
           IF ( err > tol ) THEN
             WRITE( 6, "( ' A ', A, ' pass ', I0, ': error ', ES8.1,           &
            &             ' FAILED' )" ) types( ia ), pass, err
             failures = failures + 1
           END IF
         END IF
       END DO
       CALL WCP_terminate( dataf, controlf, informf )
     END DO

     DEALLOCATE( pf%X_l, pf%X_u, pf%C, pf%C_l, pf%C_u, pf%X, pf%Y_l, pf%Y_u,   &
                 pf%Z_l, pf%Z_u )
     IF ( ALLOCATED( pf%A%type ) ) DEALLOCATE( pf%A%type )
     IF ( ALLOCATED( pf%A%row ) ) DEALLOCATE( pf%A%row )
     IF ( ALLOCATED( pf%A%col ) ) DEALLOCATE( pf%A%col )
     IF ( ALLOCATED( pf%A%ptr ) ) DEALLOCATE( pf%A%ptr )
     IF ( ALLOCATED( pf%A%val ) ) DEALLOCATE( pf%A%val )
     IF ( failures > 0 ) THEN
       WRITE( 6, "( ' storage format tests: ', I0, ' FAILED' )" ) failures
       STOP 1
     END IF
     WRITE( 6, "( ' storage format tests: all solutions agree' )" )

!  End of subroutine LP_FORMAT_TESTS

     END SUBROUTINE LP_FORMAT_TESTS
!-*-*-*-   I M P O R T _ F O R M A T _ T E S T S   S U B R O U T I N E   -*-*-*-

     SUBROUTINE IMPORT_FORMAT_TESTS( )

!  Check that WCP_import accepts A in each of the six storage formats
!  (co-ordinate, sparse by rows or columns, and dense by rows or columns,
!  with some of the types in lower or mixed case). For each format, the
!  problem is solved, and then solved again with different values, so that
!  values given in the wrong order would show; the results must agree with
!  those for co-ordinate storage

!  Local variables

     INTEGER ( KIND = ip_ ), PARAMETER :: n = 3, m = 2, a_ne = 4, h_ne = 4
     INTEGER ( KIND = ip_ ), PARAMETER :: nformats = 6
     REAL ( KIND = rp_ ), PARAMETER :: infty_f = 10.0_rp_ ** 20
     INTEGER ( KIND = ip_ ) :: i, j, k, l, pass, status_f, failures
     INTEGER ( KIND = ip_ ), DIMENSION( n ) :: X_stat_f
     INTEGER ( KIND = ip_ ), DIMENSION( m ) :: C_stat_f
     INTEGER ( KIND = ip_ ), DIMENSION( a_ne ), PARAMETER ::                   &
       a_row = (/ 1, 1, 2, 2 /), a_col = (/ 1, 2, 2, 3 /),                     &
       a_row_c = (/ 1, 2, 1, 2 /), a_perm = (/ 1, 3, 2, 4 /)
     INTEGER ( KIND = ip_ ), DIMENSION( m + 1 ), PARAMETER ::                  &
       a_ptr = (/ 1, 3, 5 /)
     INTEGER ( KIND = ip_ ), DIMENSION( n + 1 ), PARAMETER ::                  &
       a_ptr_c = (/ 1, 2, 4, 5 /)
     REAL ( KIND = rp_ ), DIMENSION( n ), PARAMETER ::                         &
       g = (/ 1.0_rp_, 2.0_rp_, - 1.0_rp_ /),                                  &
       x_l = (/ - 1.0_rp_, - 1.0_rp_, - 1.0_rp_ /),                            &
       x_u = (/ 1.0_rp_, 2.0_rp_, 2.0_rp_ /)
     REAL ( KIND = rp_ ), DIMENSION( m ), PARAMETER ::                         &
       c_l = (/ 1.0_rp_, 1.0_rp_ /), c_u = (/ 3.0_rp_, 3.0_rp_ /)
     REAL ( KIND = rp_ ) :: tol
     REAL ( KIND = rp_ ), DIMENSION( n, 2 ) :: ref
     REAL ( KIND = rp_ ), DIMENSION( n ) :: X_f, Z_l_f, Z_u_f
     REAL ( KIND = rp_ ), DIMENSION( m ) :: C_f, Y_l_f, Y_u_f
     REAL ( KIND = rp_ ), DIMENSION( a_ne, 2 ) :: a_coord
     REAL ( KIND = rp_ ), DIMENSION( m * n ) :: A_v
     LOGICAL :: ok
     CHARACTER ( LEN = 17 ), DIMENSION( nformats ), PARAMETER ::               &
       types = (/ 'COORDINATE       ', 'SPARSE_BY_ROWS   ',                    &
                  'sparse_by_columns', 'DENSE            ',                    &
                  'Dense_By_Rows    ', 'DENSE_BY_COLUMNS ' /)
     TYPE ( WCP_control_type ) :: control_f
     TYPE ( WCP_inform_type ) :: inform_f
     TYPE ( WCP_full_data_type ), SAVE :: data_f

!  the entries of A and H, in co-ordinate order, for the two solves

     a_coord( : , 1 ) = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
     a_coord( : , 2 ) = (/ 2.0_rp_, 1.0_rp_, 3.0_rp_, 1.0_rp_ /)
     tol = EPSILON( 1.0_rp_ ) ** 0.25

     WRITE( 6, "( /, ' import storage format tests', / )" )
     failures = 0 ; ref = 0.0_rp_
     DO k = 1, nformats
       CALL WCP_initialize( data_f, control_f, inform_f )
       CALL WHICH_sls( control_f )
       control_f%infinity = infty_f
       CALL WCP_import( control_f, data_f, status_f, n, m,                     &
                        TRIM( types( k ) ), a_ne,                              &
                        MERGE( a_row_c, a_row, k == 3 ), a_col,                &
                        MERGE( a_ptr_c, (/ a_ptr, 0_ip_ /), k == 3 ) )
       ok = status_f == 0
       DO pass = 1, 2
         IF ( .NOT. ok ) EXIT

!  set the values of A and H in the storage format

         A_v = 0.0_rp_
         SELECT CASE ( k )
         CASE ( 1, 2 )
           A_v( : a_ne ) = a_coord( : , pass )
         CASE ( 3 )
           A_v( : a_ne ) = a_coord( a_perm, pass )
         CASE ( 4, 5 )
           DO l = 1, a_ne
             i = a_row( l ) ; j = a_col( l )
             A_v( n * ( i - 1 ) + j ) = a_coord( l, pass )
           END DO
         CASE ( 6 )
           DO l = 1, a_ne
             i = a_row( l ) ; j = a_col( l )
             A_v( m * ( j - 1 ) + i ) = a_coord( l, pass )
           END DO
         END SELECT

!  solve the problem

         X_f = 0.0_rp_ ; Y_l_f = 0.0_rp_ ; Y_u_f = 0.0_rp_
         Z_l_f = 0.0_rp_ ; Z_u_f = 0.0_rp_
         CALL WCP_find_wcp( data_f, status_f, g, A_v, c_l, c_u, x_l, x_u,      &
                            X_f, C_f, Y_l_f, Y_u_f, Z_l_f, Z_u_f,              &
                            X_stat_f, C_stat_f )
         CALL WCP_information( data_f, inform_f, status_f )
         IF ( inform_f%status == GALAHAD_error_unknown_solver .OR.             &
              inform_f%status == GALAHAD_unavailable_option ) THEN
           EXIT
         ELSE IF ( status_f /= 0 .OR. inform_f%status /= 0 ) THEN
           ok = .FALSE.
         ELSE IF ( k == 1 ) THEN
           ref( : , pass ) = X_f
         ELSE
           ok = MAXVAL( ABS( X_f - ref( : , pass ) ) ) <= tol
         END IF
       END DO
       IF ( inform_f%status == GALAHAD_error_unknown_solver .OR.               &
            inform_f%status == GALAHAD_unavailable_option ) THEN
         WRITE( 6, "( ' type ', A, ': inform%status = ', I0, ' skipped' )" )   &
           TRIM( types( k ) ), inform_f%status
       ELSE IF ( ok ) THEN
         WRITE( 6, "( ' type ', A, ': ok' )" ) TRIM( types( k ) )
       ELSE
         WRITE( 6, "( ' type ', A, ': status = ', I0, ', inform%status = ',    &
        &  I0, ' FAILED' )" ) TRIM( types( k ) ), status_f, inform_f%status
         failures = failures + 1
       END IF
       CALL WCP_terminate( data_f, control_f, inform_f )
     END DO
     IF ( failures > 0 ) STOP 1

!  End of subroutine IMPORT_FORMAT_TESTS

     END SUBROUTINE IMPORT_FORMAT_TESTS

   END PROGRAM GALAHAD_WCP_test_program



