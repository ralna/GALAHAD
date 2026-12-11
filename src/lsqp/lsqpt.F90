! THIS VERSION: GALAHAD 5.6 - 2026-12-10 AT 22:09 GMT.
#include "galahad_modules.h"
   PROGRAM GALAHAD_LSQP_test_deck
   USE GALAHAD_KINDS_precision
   USE GALAHAD_LSQP_precision
   USE GALAHAD_QPT_precision, ONLY: QPT_put_H, QPT_put_A
   USE GALAHAD_SYMBOLS
   IMPLICIT NONE
   REAL ( KIND = rp_ ), PARAMETER :: infty = 10.0_rp_ ** 20
   TYPE ( QPT_problem_type ) :: p
   TYPE ( LSQP_data_type ) :: data
   TYPE ( LSQP_control_type ) :: control
   TYPE ( LSQP_inform_type ) :: info
   INTEGER ( KIND = ip_ ) :: i, n, m, a_ne, Hessian_kind, data_storage_type
   INTEGER ( KIND = ip_ ) :: status, tests, smt_stat
   INTEGER ( KIND = ip_ ) :: scratch_out = 56
   REAL ( KIND = rp_ ) :: stop_c
   CHARACTER ( len = 1 ) :: st

   n = 3 ; m = 2 ; a_ne = 4
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( p%A%ptr( m + 1 ) )

!  ================
!  error exit tests
!  ================

   WRITE( 6, "( /, ' error exit tests ', / )" )

!  tests for status = - 1 ... - 24

   DO status = 1, 24

     IF ( status == - GALAHAD_error_allocate ) CYCLE
     IF ( status == - GALAHAD_error_deallocate ) CYCLE
!    IF ( status == - GALAHAD_error_restrictions ) CYCLE
!    IF ( status == - GALAHAD_error_bad_bounds ) CYCLE
!    IF ( status == - GALAHAD_error_primal_infeasible ) CYCLE
     IF ( status == - GALAHAD_error_dual_infeasible ) CYCLE
     IF ( status == - GALAHAD_error_unbounded ) CYCLE
     IF ( status == - GALAHAD_error_no_center ) CYCLE
     IF ( status == - GALAHAD_error_analysis ) CYCLE
     IF ( status == - GALAHAD_error_factorization ) CYCLE
     IF ( status == - GALAHAD_error_solve ) CYCLE
     IF ( status == - GALAHAD_error_uls_analysis ) CYCLE
     IF ( status == - GALAHAD_error_uls_factorization ) CYCLE
     IF ( status == - GALAHAD_error_uls_solve ) CYCLE
     IF ( status == - GALAHAD_error_preconditioner ) CYCLE
!    IF ( status == - GALAHAD_error_ill_conditioned ) CYCLE
     IF ( status == - GALAHAD_error_tiny_step ) CYCLE
!    IF ( status == - GALAHAD_error_max_iterations ) CYCLE
     IF ( status == - GALAHAD_error_cpu_limit ) CYCLE
     IF ( status == - GALAHAD_error_inertia ) CYCLE
     IF ( status == - GALAHAD_error_file ) CYCLE
     IF ( status == - GALAHAD_error_io ) CYCLE
     IF ( status == - GALAHAD_error_upper_entry ) CYCLE
     IF ( status == - GALAHAD_error_sort ) CYCLE

     CALL LSQP_initialize( data, control, info )
     CALL WHICH_sls( control )
     control%infinity = infty
     control%restore_problem = 1

     p%new_problem_structure = .TRUE.
     p%gradient_kind = 0
     p%Hessian_kind = 0
     p%n = n ; p%m = m ; p%f = 1.0_rp_
     p%G = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_ /)
     p%C_l = (/ 1.0_rp_, 2.0_rp_ /)
     p%C_u = (/ 4.0_rp_, infty /)
     p%X_l = (/ - 1.0_rp_, - infty, - infty /)
     p%X_u = (/ 1.0_rp_, infty, 2.0_rp_ /)

     ALLOCATE( p%A%val( a_ne ), p%A%row( 0 ), p%A%col( a_ne ) )
     IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
     CALL SMT_put( p%A%type, 'SPARSE_BY_ROWS', smt_stat )
     p%A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
     p%A%col = (/ 1, 2, 2, 3 /)
     p%A%ptr = (/ 1, 3, 5 /)
     p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_

     IF ( status == - GALAHAD_error_restrictions ) THEN
       p%n = 0 ; p%m = - 1
     ELSE IF ( status == - GALAHAD_error_bad_bounds ) THEN
       p%X_u( 1 ) = - 2.0_rp_
     ELSE IF ( status == - GALAHAD_error_primal_infeasible ) THEN
!      control%print_level = 1
       p%X_l = (/ - 1.0_rp_, 8.0_rp_, - infty /)
       p%X_u = (/ 1.0_rp_, infty, 2.0_rp_ /)
     ELSE IF ( status == - GALAHAD_error_ill_conditioned ) THEN
!      control%print_level = 1
       control%stop_c = EPSILON( 1.0_rp_ ) ** 4
       p%Hessian_kind = 1
       ALLOCATE( p%X0( n ) )
       p%X0 = (/  -2.0_rp_, 1.0_rp_, 3.0_rp_ /)
       p%X_l = (/ - 1.0_rp_, - infty, - infty /)
       p%X_u = (/ 1.0_rp_, infty, 2.0_rp_ /)
     ELSE IF ( status == - GALAHAD_error_max_iterations ) THEN
       control%maxit = 1
!      control%print_level = 1
     ELSE IF ( status == - GALAHAD_error_cpu_limit ) THEN
       control%cpu_time_limit = 0.0
!      control%print_level = 1
     ELSE
     END IF

     CALL LSQP_solve( p, data, control, info )
     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &      F6.1, ' status = ', I6 )" ) status, info%iter, info%obj, info%status
     ELSE
       WRITE( 6, "(I2, ': LSQP_solve exit status = ', I6 )") status, info%status
     END IF
     DEALLOCATE( p%A%val, p%A%row, p%A%col )
     CALL LSQP_terminate( data, control, info )
   END DO
   CALL LSQP_terminate( data, control, info )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C )
   DEALLOCATE( p%A%ptr )
   DEALLOCATE( p%X0 )

!  special test for status = - 8

   status = 8
   n = 1 ; m = 0 ; a_ne = 0
   ALLOCATE( p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( p%A%ptr( m + 1 ) )
   ALLOCATE( p%A%val( a_ne ), p%A%row( a_ne ), p%A%col( a_ne ) )
   p%new_problem_structure = .TRUE.
   p%Hessian_kind = 0
   p%gradient_kind = 0
   IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
   CALL SMT_put( p%A%type, 'COORDINATE', smt_stat )
   p%n = n ; p%m = m ; p%A%ne = a_ne
   p%X_l = (/ 0.0_rp_ /)
   p%X_u = (/ infty /)
   CALL LSQP_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
   control%restore_problem = 1
!  control%print_level = 1
#ifdef REAL_32
   control%stop_c = 10.0_rp_ ** ( - 37 )
#else
   control%stop_c = 10.0_rp_ ** ( - 80 )
#endif
   p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
!  control%maxit = 1000
   CALL LSQP_solve( p, data, control, info )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &      F6.1, ' status = ', I6 )" ) status, info%iter, info%obj, info%status
      write(6,*) info%obj
     ELSE
       WRITE( 6, "(I2, ': LSQP_solve exit status = ', I6 )") status, info%status
   END IF
   CALL LSQP_terminate( data, control, info )
   DEALLOCATE( p%A%val, p%A%row, p%A%col )
   DEALLOCATE( p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C )
   DEALLOCATE( p%A%ptr )

!  =====================================
!  basic test of various storage formats
!  =====================================

   WRITE( 6, "( /, ' basic tests of storage formats ', / )" )
   n = 3 ; m = 2 ; a_ne = 4
   ALLOCATE( p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y( m ), p%Z( n ) )

   p%new_problem_structure = .TRUE.
   p%n = n ; p%m = m
   p%C_l = (/ 1.0_rp_, 2.0_rp_ /)
   p%C_u = (/ 2.0_rp_, 2.0_rp_ /)
   p%X_l = (/ - 1.0_rp_, - infty, - infty /)
   p%X_u = (/ 1.0_rp_, infty, 2.0_rp_ /)
   p%gradient_kind = 0
   ALLOCATE( p%A%ptr( m + 1 ) )
   DO data_storage_type = 0, 2
     CALL LSQP_initialize( data, control, info )
     CALL WHICH_sls( control )
     control%infinity = infty
     control%restore_problem = 2
     stop_c = control%stop_c
     control%print_level = 0
     DO Hessian_kind = 0, 2
       p%new_problem_structure = .TRUE.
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
       IF ( Hessian_kind == 0 ) THEN
         control%stop_c = 10.0_rp_ ** ( - 12 )
       ELSE
         control%stop_c = stop_c
       END IF
       p%Hessian_kind = Hessian_kind
       IF ( p%Hessian_kind == 2 ) THEN
         ALLOCATE( p%WEIGHT( n ) )
         p%WEIGHT = (/ 0.1_rp_, 1.0_rp_, 2.0_rp_ /)
       END IF
       IF ( p%Hessian_kind /= 0 ) THEN
         ALLOCATE( p%X0( n ) )
         p%X0 = (/  -2.0_rp_, 1.0_rp_, 3.0_rp_ /)
       END IF
       DO i = 1, 2
         IF ( data_storage_type == 0 ) THEN
           p%A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
         ELSE IF ( data_storage_type == 1 ) THEN
           p%A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
         ELSE
           p%A%val = (/ 2.0_rp_, 1.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_, 1.0_rp_ /)
         END IF
         p%X = (/  -2.0_rp_, 1.0_rp_,  3.0_rp_ /) ; p%Y = 0.0_rp_
         p%Z = 0.0_rp_
         CALL LSQP_solve( p, data, control, info )
         IF ( info%status == 0 ) THEN
           WRITE( 6, "( A1, 2I1, ':', I6, ' iterations. Value = ', F6.1 )" ) &
             st, Hessian_kind + 1, i, info%iter, info%obj
         ELSE
           WRITE( 6, "( ' LSQP_solve exit status = ', I6 ) " ) info%status
         END IF
       END DO
       IF ( p%Hessian_kind == 2 ) DEALLOCATE( p%WEIGHT )
       IF ( p%Hessian_kind /= 0 ) DEALLOCATE( p%X0 )
       DEALLOCATE( p%A%val, p%A%row, p%A%col )
     END DO
     CALL LSQP_terminate( data, control, info )
   END DO
   DEALLOCATE( p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C )
   DEALLOCATE( p%A%ptr )

!  =============================
!  basic test of various options
!  =============================

   WRITE( 6, "( /, ' basic tests of options ', / )" )

   n = 2 ; m = 1 ; a_ne = 2
   ALLOCATE( p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( p%A%ptr( m + 1 ) )
   ALLOCATE( p%X0( n ) )

   p%n = n ; p%m = m
   p%C_l = (/ 1.0_rp_ /)
   p%C_u = (/ 1.0_rp_ /)
   p%X_l = (/ 0.0_rp_, 0.0_rp_ /)
   p%X_u = (/ 2.0_rp_, 3.0_rp_ /)
   p%X0 = (/  -2.0_rp_, 1.0_rp_ /)

   p%new_problem_structure = .TRUE.
   p%gradient_kind = 0
   p%Hessian_kind = 1
   ALLOCATE( p%A%val( a_ne ), p%A%row( 0 ), p%A%col( a_ne ) )
   IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
   CALL SMT_put( p%A%type, 'SPARSE_BY_ROWS', smt_stat )
   p%A%col = (/ 1, 2 /)
   p%A%ptr = (/ 1, 3 /)
   CALL LSQP_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
   control%restore_problem = 2

!  test with new and existing data

   tests = 8
   DO i = 0, tests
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
       control%getdua = .TRUE.
     ELSE IF ( i == 7 ) THEN
       control%muzero = 1.0_rp_
       control%feasol = .FALSE.
     ELSE IF ( i == 8 ) THEN
       p%gradient_kind = 1
     END IF

     p%A%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
!    control%print_level = 4
     CALL LSQP_solve( p, data, control, info )
!    write(6,"('x=', 2ES12.4)") p%X
     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &       F6.1, ' status = ', I6 )" ) i, info%iter, info%obj, info%status
     ELSE
       WRITE( 6, "( I2, ': LSQP_solve exit status = ', I6 ) " ) i, info%status
     END IF
   END DO
   CALL LSQP_terminate( data, control, info )

!  case when there are no bounded variables

   p%X_l = (/ - infty, - infty /)
   p%X_u = (/ infty, infty /)
   p%new_problem_structure = .TRUE.
   IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
   CALL SMT_put( p%A%type, 'SPARSE_BY_ROWS', smt_stat )
   p%A%col = (/ 1, 2 /)
   p%A%ptr = (/ 1, 3 /)
   CALL LSQP_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
   control%restore_problem = 2
!  control%print_level = 4
   DO i = tests + 1, tests + 1

     p%A%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
     CALL LSQP_solve( p, data, control, info )
!    write(6,"('x=', 2ES12.4)") p%X
     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &       F6.1, ' status = ', I6 )" ) i, info%iter, info%obj, info%status
     ELSE
       WRITE( 6, "( I2, ': LSQP_solve exit status = ', I6 ) " ) i, info%status
     END IF
   END DO
   CALL LSQP_terminate( data, control, info )

!  case when there are no free variables

   p%X_l = (/ 0.5_rp_, 0.5_rp_ /)
   p%X_u = (/ 0.5_rp_, 0.5_rp_ /)
   p%new_problem_structure = .TRUE.
   IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
   CALL SMT_put( p%A%type, 'SPARSE_BY_ROWS', smt_stat )
   p%A%col = (/ 1, 2 /)
   p%A%ptr = (/ 1, 3 /)
   CALL LSQP_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
   control%restore_problem = 1
   DO i = tests + 2, tests + 2

     p%A%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
!    control%print_level = 1
     CALL LSQP_solve( p, data, control, info )
!    write(6,"('x=', 2ES12.4)") p%X
     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &       F6.1, ' status = ', I6 )" ) i, info%iter, info%obj, info%status
     ELSE
       WRITE( 6, "( I2, ': LSQP_solve exit status = ', I6 ) " ) i, info%status
     END IF
   END DO
   CALL LSQP_terminate( data, control, info )
   DEALLOCATE( p%A%val, p%A%row, p%A%col )
   DEALLOCATE( p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C, p%X0 )
   DEALLOCATE( p%A%ptr )

!  ============================
!  full test of generic problem
!  ============================

   WRITE( 6, "( /, ' full test of generic problems ', / )" )

   n = 14 ; m = 17 ; a_ne = 46
   ALLOCATE( p%X_l( n ), p%X_u( n ), p%X0( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( p%A%ptr( m + 1 ) )
   ALLOCATE( p%A%val( a_ne ), p%A%row( a_ne ), p%A%col( a_ne ) )
   p%gradient_kind = 0
   p%Hessian_kind = 1
   p%new_problem_structure = .TRUE.
   IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
   CALL SMT_put( p%A%type, 'COORDINATE', smt_stat )
   p%n = n ; p%m = m ; p%A%ne = a_ne
   p%C_l = (/ 4.0_rp_, 2.0_rp_, 6.0_rp_, - infty, - infty,                     &
              4.0_rp_, 2.0_rp_, 6.0_rp_, - infty, - infty,                     &
              - 10.0_rp_, - 10.0_rp_, - 10.0_rp_, - 10.0_rp_,                  &
              - 10.0_rp_, - 10.0_rp_, - 10.0_rp_ /)
   p%C_u = (/ 4.0_rp_, infty, 10.0_rp_, 2.0_rp_, infty,                        &
              4.0_rp_, infty, 10.0_rp_, 2.0_rp_, infty,                        &
              10.0_rp_, 10.0_rp_, 10.0_rp_, 10.0_rp_,                          &
              10.0_rp_, 10.0_rp_, 10.0_rp_ /)
   p%X_l = (/ 1.0_rp_, 0.0_rp_, 1.0_rp_, 2.0_rp_, - infty, - infty, - infty,   &
              1.0_rp_, 0.0_rp_, 1.0_rp_, 2.0_rp_, - infty, - infty, - infty /)
   p%X_u = (/ 1.0_rp_, infty, infty, 3.0_rp_, 4.0_rp_, 0.0_rp_, infty,         &
              1.0_rp_, infty, infty, 3.0_rp_, 4.0_rp_, 0.0_rp_, infty /)
   p%x0 =  (/ 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_,   &
              0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_ /)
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

   CALL LSQP_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
   control%restore_problem = 2
!  control%print_level = 1
!  control%print_level = 101
   control%out = scratch_out
   control%error = scratch_out
!  control%out = 6
!  control%error = 6
   p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
   OPEN( UNIT = scratch_out, STATUS = 'SCRATCH' )
   CALL LSQP_solve( p, data, control, info )
   CLOSE( UNIT = scratch_out )
    IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &       F6.1, ' status = ', I6 )" ) 1, info%iter, info%obj, info%status
   ELSE
     WRITE( 6, "( I2, ': LSQP_solve exit status = ', I6 ) " ) 1, info%status
   END IF
   CALL LSQP_terminate( data, control, info )
   DEALLOCATE( p%A%val, p%A%row, p%A%col )
   DEALLOCATE( p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C, p%X0 )
   DEALLOCATE( p%A%ptr )

!  second example

   n = 14 ; m = 17 ; a_ne = 46
   ALLOCATE( p%X_l( n ), p%X_u( n ), p%X0( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( p%A%ptr( m + 1 ) )
   ALLOCATE( p%A%val( a_ne ), p%A%row( a_ne ), p%A%col( a_ne ) )
   p%new_problem_structure = .TRUE.
   p%gradient_kind = 1
   p%Hessian_kind = 1
   IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
   CALL SMT_put( p%A%type, 'COORDINATE', smt_stat )
   p%n = n ; p%m = m ; p%A%ne = a_ne
   p%C_l = (/ 4.0_rp_, 2.0_rp_, 6.0_rp_, - infty, - infty,                     &
              4.0_rp_, 2.0_rp_, 6.0_rp_, - infty, - infty,                     &
              - 10.0_rp_, - 10.0_rp_, - 10.0_rp_, - 10.0_rp_,                  &
              - 10.0_rp_, - 10.0_rp_, - 10.0_rp_ /)
   p%C_u = (/ 4.0_rp_, infty, 10.0_rp_, 2.0_rp_, infty,                        &
              4.0_rp_, infty, 10.0_rp_, 2.0_rp_, infty,                        &
              10.0_rp_, 10.0_rp_, 10.0_rp_, 10.0_rp_,                          &
              10.0_rp_, 10.0_rp_, 10.0_rp_ /)
   p%X_l = (/ 1.0_rp_, 0.0_rp_, 1.0_rp_, 2.0_rp_, - infty, - infty, - infty,   &
              1.0_rp_, 0.0_rp_, 1.0_rp_, 2.0_rp_, - infty, - infty, - infty /)
   p%X_u = (/ 1.0_rp_, infty, infty, 3.0_rp_, 4.0_rp_, 0.0_rp_, infty,         &
              1.0_rp_, infty, infty, 3.0_rp_, 4.0_rp_, 0.0_rp_, infty /)
   p%x0 =  (/ 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_,   &
              0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_ /)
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

   CALL LSQP_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
   control%treat_zero_bounds_as_general = .TRUE.
   control%restore_problem = 2
!  control%print_level = 101
!  control%print_level = 1
   control%out = scratch_out
   control%error = scratch_out
   control%stop_c = 10.0_rp_ ** ( - 10 )
   control%potential_unbounded = - 20.0_rp_
!  control%out = 6
!  control%error = 6
   p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
   OPEN( UNIT = scratch_out, STATUS = 'SCRATCH' )
   CALL LSQP_solve( p, data, control, info )
   CLOSE( UNIT = scratch_out )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &       F6.1, ' status = ', I6 )" ) 2, info%iter, info%obj, info%status
   ELSE
     WRITE( 6, "( I2, ': LSQP_solve exit status = ', I6 ) " ) 2, info%status
   END IF
   CALL LSQP_terminate( data, control, info )
   DEALLOCATE( p%A%val, p%A%row, p%A%col )
   DEALLOCATE( p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C, p%X0 )
   DEALLOCATE( p%A%ptr )

!  Third example

   n = 14 ; m = 17 ; a_ne = 46
   ALLOCATE( p%X_l( n ), p%X_u( n ), p%G( n ), p%X0( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( p%A%ptr( m + 1 ) )
   ALLOCATE( p%A%val( a_ne ), p%A%row( a_ne ), p%A%col( a_ne ) )
   p%new_problem_structure = .TRUE.
   p%gradient_kind = 2
   p%Hessian_kind = 1
   IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
   CALL SMT_put( p%A%type, 'COORDINATE', smt_stat )
   p%n = n ; p%m = m ; p%A%ne = a_ne
   p%C_l = (/ 4.0_rp_, 2.0_rp_, 6.0_rp_, - infty, - infty,                     &
              4.0_rp_, 2.0_rp_, 6.0_rp_, - infty, - infty,                     &
              - 10.0_rp_, - 10.0_rp_, - 10.0_rp_, - 10.0_rp_,                  &
              - 10.0_rp_, - 10.0_rp_, - 10.0_rp_ /)
   p%C_u = (/ 4.0_rp_, infty, 10.0_rp_, 2.0_rp_, infty,                        &
              4.0_rp_, infty, 10.0_rp_, 2.0_rp_, infty,                        &
              10.0_rp_, 10.0_rp_, 10.0_rp_, 10.0_rp_,                          &
              10.0_rp_, 10.0_rp_, 10.0_rp_ /)
   p%X_l = (/ 1.0_rp_, 0.0_rp_, 1.0_rp_, 2.0_rp_, - infty, - infty, - infty,   &
              1.0_rp_, 0.0_rp_, 1.0_rp_, 2.0_rp_, - infty, - infty, - infty /)
   p%X_u = (/ 1.0_rp_, infty, infty, 3.0_rp_, 4.0_rp_, 0.0_rp_, infty,         &
              1.0_rp_, infty, infty, 3.0_rp_, 4.0_rp_, 0.0_rp_, infty /)
   p%x0 =  (/ 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_,   &
              0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_ /)
   p%G =   (/ 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_,   &
              0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_ /)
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

   CALL LSQP_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
   control%treat_zero_bounds_as_general = .TRUE.
   control%restore_problem = 2
!  control%print_level = 101
!  control%print_level = 1
   control%out = scratch_out
   control%error = scratch_out
   control%stop_c = 10.0_rp_ ** ( - 10 )
   control%potential_unbounded = - 20.0_rp_
!  control%out = 6
!  control%error = 6
   p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
   OPEN( UNIT = scratch_out, STATUS = 'SCRATCH' )
   CALL LSQP_solve( p, data, control, info )
   CLOSE( UNIT = scratch_out )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &       F6.1, ' status = ', I6 )" ) 3, info%iter, info%obj, info%status
   ELSE
     WRITE( 6, "( I2, ': LSQP_solve exit status = ', I6 ) " ) 2, info%status
   END IF
   CALL LSQP_terminate( data, control, info )
   DEALLOCATE( p%A%val, p%A%row, p%A%col )
   DEALLOCATE( p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C, p%X0, p%G )
   DEALLOCATE( p%A%ptr )
   DEALLOCATE( p%A%type )
!  storage format tests

   CALL FORMAT_TESTS( )

!  storage formats in the import routine

   CALL IMPORT_FORMAT_TESTS( )

!  re-solve test with weights and targets

   CALL RESOLVE_TEST( )

!  re-solve shifted least-distance problems with different weights

   CALL SLDQP_RESOLVE_TESTS( )
!  test with constant targets

   CALL TARGET_TEST( )

   WRITE( 6, "( /, ' tests completed' )" )

!  check that the specification file sets output-line-prefix and
!  barrier-fixed-until-iteration

   BLOCK
     TYPE ( LSQP_data_type ), SAVE :: sdata
     TYPE ( LSQP_control_type ), SAVE :: control
     TYPE ( LSQP_inform_type ), SAVE :: inform
     INTEGER ( KIND = ip_ ) :: spec_unit
     CALL LSQP_initialize( sdata, control, inform )
     OPEN( NEWUNIT = spec_unit, STATUS = 'SCRATCH' )
     WRITE( spec_unit, "( 'BEGIN LSQP SPECIFICATIONS' )" )
     WRITE( spec_unit, "( '  output-line-prefix  ""LSQP""' )" )
     WRITE( spec_unit, "( '  maximum-poor-iterations-before-infeasible  9' )" )
     WRITE( spec_unit, "( '  barrier-fixed-until-iteration  7' )" )
     WRITE( spec_unit, "( 'END LSQP SPECIFICATIONS' )" )
     REWIND( spec_unit )
     CALL LSQP_read_specfile( control, spec_unit )
     CLOSE( spec_unit )
     IF ( TRIM( control%prefix ) /= '"LSQP"' .OR. control%infeas_max /= 9 .OR. &
          control%muzero_fixed /= 7 ) THEN
       WRITE( 6, "( ' LSQP specification file test FAILED' )" )
       STOP 1
     END IF
     CALL LSQP_terminate( sdata, control, inform )
     WRITE( 6, "( ' LSQP specification file test passed' )" )
   END BLOCK

   CONTAINS
     SUBROUTINE WHICH_sls( control )
     TYPE ( LSQP_control_type ) :: control
#include "galahad_sls_defaults.h"
     control%FDC_control%use_sls = use_sls
     control%FDC_control%symmetric_linear_solver = symmetric_linear_solver
     control%SBLS_control%symmetric_linear_solver = symmetric_linear_solver
     control%SBLS_control%definite_linear_solver = definite_linear_solver
     END SUBROUTINE WHICH_sls
!-*-*-*-*-*-*-   F O R M A T _ T E S T S   S U B R O U T I N E   -*-*-*-*-*-*-

     SUBROUTINE FORMAT_TESTS( )

!  Check that A may be given in any of the six storage formats
!  (co-ordinate, sparse by rows or columns, and dense by rows or columns,
!  with DENSE a synonym for DENSE_BY_ROWS), with the type strings in either
!  case (the types are set by QPT_put_H and QPT_put_A, which convert them
!  to upper case). The problem

!    minimize 1/2 || x ||^2 + g'x
!      subject to  c_l <= Ax <= c_u,  x_l <= x <= x_u,

!  with A = ( 2 1 0 / 0 1 1 ), is solved for each format, and then solved
!  again with A scaled by 2 and the structure reused
!  (new_problem_structure = .FALSE.). The solutions must agree with
!  those found with the matrices in upper-case co-ordinate form

!  Local variables

     INTEGER ( KIND = ip_ ), PARAMETER :: n = 3, m = 2, nf = 6
     REAL ( KIND = rp_ ), PARAMETER :: infty_f = 10.0_rp_ ** 20
     INTEGER ( KIND = ip_ ) :: ih, ia, pass, failures
     INTEGER ( KIND = ip_ ), DIMENSION( m ) :: C_stat_f
     INTEGER ( KIND = ip_ ), DIMENSION( n ) :: B_stat_f
     REAL ( KIND = rp_ ) :: tol, err
     REAL ( KIND = rp_ ), DIMENSION( 2 ) :: obj_ref
     REAL ( KIND = rp_ ), DIMENSION( n, 2 ) :: X_ref
     INTEGER ( KIND = ip_ ), DIMENSION( 0 : nf ), PARAMETER ::                 &
       fmt_id = (/ 1, 1, 2, 3, 4, 4, 5 /)
     CHARACTER ( LEN = 17 ), DIMENSION( 0 : nf ), PARAMETER ::                 &
       types = (/ 'COORDINATE       ', 'coordinate       ',                    &
                  'Sparse_By_Rows   ', 'sparse_by_columns',                    &
                  'dense            ', 'Dense_By_Rows    ',                    &
                  'DENSE_BY_COLUMNS ' /)
     TYPE ( QPT_problem_type ) :: pf
     TYPE ( LSQP_data_type ), SAVE :: dataf
     TYPE ( LSQP_control_type ) :: controlf
     TYPE ( LSQP_inform_type ) :: informf

     WRITE( 6, "( /, ' storage format tests', / )" )
     tol = EPSILON( 1.0_rp_ ) ** 0.25 ; failures = 0
     pf%n = n ; pf%m = m ; pf%f = 0.0_rp_
     ALLOCATE( pf%G( n ), pf%X_l( n ), pf%X_u( n ), pf%C( m ), pf%C_l( m ),    &
               pf%C_u( m ), pf%X( n ), pf%Y( m ), pf%Z( n ) )
     pf%G = (/ 1.0_rp_, - 1.0_rp_, 1.0_rp_ /)
     pf%X_l = (/ - 1.0_rp_, - infty_f, - infty_f /)
     pf%X_u = (/ 1.0_rp_, infty_f, 2.0_rp_ /)
     pf%C_l = (/ 1.0_rp_, 2.0_rp_ /) ; pf%C_u = (/ 4.0_rp_, infty_f /)
     pf%Hessian_kind = 1 ; pf%target_kind = 0
     ALLOCATE( pf%X0( n ) ) ; pf%X0 = 0.0_rp_

!  loop over the formats for A, the first being the reference

     DO ih = 0, nf
       IF ( ih == 0 ) THEN
         ia = 0
       ELSE
         ia = ih
       END IF
       CALL LSQP_initialize( dataf, controlf, informf )
       CALL WHICH_sls( controlf )
       controlf%infinity = infty_f
       DO pass = 1, 2
         pf%new_problem_structure = pass == 1
         CALL FORMAT_SET_MATRICES( pf, .FALSE., types( ih ), types( ia ),      &
                                   fmt_id( ih ), fmt_id( ia ),                 &
                                   REAL( pass, KIND = rp_ ) )
         pf%X = 0.0_rp_ ; pf%Y = 0.0_rp_ ; pf%Z = 0.0_rp_
         CALL LSQP_solve( pf, dataf, controlf, informf, C_stat_f, B_stat_f )
         IF ( informf%status == GALAHAD_error_unknown_solver .OR.              &
              informf%status == GALAHAD_unavailable_option ) THEN
           WRITE( 6, "( ' H ', A, ' A ', A, ' pass ', I0, ': status ', I0,     &
          &             ' skipped' )" ) types( ih ), types( ia ), pass,        &
             informf%status
           EXIT
         ELSE IF ( informf%status /= 0 ) THEN
           WRITE( 6, "( ' H ', A, ' A ', A, ' pass ', I0, ': status ', I0,     &
          &             ' FAILED' )" ) types( ih ), types( ia ), pass,         &
             informf%status
           failures = failures + 1
         ELSE IF ( ih == 0 ) THEN
           obj_ref( pass ) = informf%obj ; X_ref( : , pass ) = pf%X
         ELSE
           err = MAX( ABS( informf%obj - obj_ref( pass ) )                     &
                        / MAX( 1.0_rp_, ABS( obj_ref( pass ) ) ),              &
                      MAXVAL( ABS( pf%X - X_ref( : , pass ) ) )                &
                        / MAX( 1.0_rp_, MAXVAL( ABS( X_ref( : , pass ) ) ) ) )
           IF ( err > tol ) THEN
             WRITE( 6, "( ' H ', A, ' A ', A, ' pass ', I0, ': error ',        &
            &               ES8.1, ' FAILED' )" ) types( ih ), types( ia ),    &
               pass, err
             failures = failures + 1
           END IF
         END IF
       END DO
       CALL LSQP_terminate( dataf, controlf, informf )
     END DO

     DEALLOCATE( pf%G, pf%X_l, pf%X_u, pf%C, pf%C_l, pf%C_u, pf%X, pf%Y,       &
                 pf%Z )
     DEALLOCATE( pf%X0 )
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

!  End of subroutine FORMAT_TESTS

     END SUBROUTINE FORMAT_TESTS

!-*-*-*-   F O R M A T _ S E T _ M A T R I C E S   S U B R O U T I N E   -*-*-*-

     SUBROUTINE FORMAT_SET_MATRICES( pf, set_h, type_h, type_a, format_h,      &
                                     format_a, scale )

!  Set H (if set_h is true) and A in the formats format_h and format_a
!  (1 = co-ordinate, 2 = sparse by rows, 3 = sparse by columns, 4 = dense
!  by rows and 5 = dense by columns), with types type_h and type_a, and
!  their values scaled by scale. The structure is only set if
!  pf%new_problem_structure is true

!  Dummy arguments

     TYPE ( QPT_problem_type ), INTENT( INOUT ) :: pf
     LOGICAL, INTENT( IN ) :: set_h
     CHARACTER ( LEN = * ), INTENT( IN ) :: type_h, type_a
     INTEGER ( KIND = ip_ ), INTENT( IN ) :: format_h, format_a
     REAL ( KIND = rp_ ), INTENT( IN ) :: scale

!  Local variables

     INTEGER ( KIND = ip_ ) :: stat

!  H = ( 4 1 0 / 1 3 1 / 0 1 2 ), stored by its lower triangle

     IF ( set_h ) THEN
       IF ( pf%new_problem_structure ) THEN
         IF ( ALLOCATED( pf%H%type ) ) DEALLOCATE( pf%H%type )
         IF ( ALLOCATED( pf%H%row ) ) DEALLOCATE( pf%H%row )
         IF ( ALLOCATED( pf%H%col ) ) DEALLOCATE( pf%H%col )
         IF ( ALLOCATED( pf%H%ptr ) ) DEALLOCATE( pf%H%ptr )
         IF ( ALLOCATED( pf%H%val ) ) DEALLOCATE( pf%H%val )
         CALL QPT_put_H( pf%H%type, TRIM( type_h ), inform = stat )
         IF ( stat /= 0 ) STOP 1
         SELECT CASE ( format_h )
         CASE ( 1 )
           ALLOCATE( pf%H%row( 5 ), pf%H%col( 5 ), pf%H%val( 5 ) )
           pf%H%ne = 5
           pf%H%row = (/ 1, 2, 2, 3, 3 /) ; pf%H%col = (/ 1, 1, 2, 2, 3 /)
         CASE ( 2 )
           ALLOCATE( pf%H%col( 5 ), pf%H%ptr( n + 1 ), pf%H%val( 5 ) )
           pf%H%col = (/ 1, 1, 2, 2, 3 /) ; pf%H%ptr = (/ 1, 2, 4, 6 /)
         CASE ( 3 )
           ALLOCATE( pf%H%row( 5 ), pf%H%ptr( n + 1 ), pf%H%val( 5 ) )
           pf%H%row = (/ 1, 2, 2, 3, 3 /) ; pf%H%ptr = (/ 1, 3, 5, 6 /)
         CASE DEFAULT
           ALLOCATE( pf%H%val( n * ( n + 1 ) / 2 ) )
         END SELECT
       END IF
       SELECT CASE ( format_h )
       CASE ( 1, 2, 3 )
         pf%H%val = scale * (/ 4.0_rp_, 1.0_rp_, 3.0_rp_, 1.0_rp_,             &
                               2.0_rp_ /)
       CASE ( 4 )
         pf%H%val = scale * (/ 4.0_rp_, 1.0_rp_, 3.0_rp_, 0.0_rp_,             &
                               1.0_rp_, 2.0_rp_ /)
       CASE ( 5 )
         pf%H%val = scale * (/ 4.0_rp_, 1.0_rp_, 0.0_rp_, 3.0_rp_,             &
                               1.0_rp_, 2.0_rp_ /)
       END SELECT
     END IF

!  A = ( 2 1 0 / 0 1 1 )

     IF ( pf%new_problem_structure ) THEN
       IF ( ALLOCATED( pf%A%type ) ) DEALLOCATE( pf%A%type )
       IF ( ALLOCATED( pf%A%row ) ) DEALLOCATE( pf%A%row )
       IF ( ALLOCATED( pf%A%col ) ) DEALLOCATE( pf%A%col )
       IF ( ALLOCATED( pf%A%ptr ) ) DEALLOCATE( pf%A%ptr )
       IF ( ALLOCATED( pf%A%val ) ) DEALLOCATE( pf%A%val )
       CALL QPT_put_A( pf%A%type, TRIM( type_a ), inform = stat )
       IF ( stat /= 0 ) STOP 1
       SELECT CASE ( format_a )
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
     SELECT CASE ( format_a )
     CASE ( 1, 2, 3 )
       pf%A%val = scale * (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
     CASE ( 4 )
       pf%A%val = scale * (/ 2.0_rp_, 1.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_,      &
                             1.0_rp_ /)
     CASE ( 5 )
       pf%A%val = scale * (/ 2.0_rp_, 0.0_rp_, 1.0_rp_, 1.0_rp_, 0.0_rp_,      &
                             1.0_rp_ /)
     END SELECT

!  End of subroutine FORMAT_SET_MATRICES

     END SUBROUTINE FORMAT_SET_MATRICES


!-*-*-*-   I M P O R T _ F O R M A T _ T E S T S   S U B R O U T I N E   -*-*-*-

     SUBROUTINE IMPORT_FORMAT_TESTS( )

!  Check that LSQP_import accepts A in each of the six storage formats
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
     REAL ( KIND = rp_ ), DIMENSION( n ), PARAMETER ::                         &
       w = (/ 1.0_rp_, 2.0_rp_, 1.0_rp_ /), x0 = (/ 0.0_rp_, 0.0_rp_, 0.0_rp_ /)
     REAL ( KIND = rp_ ) :: tol
     REAL ( KIND = rp_ ), DIMENSION( 2 ) :: ref
     REAL ( KIND = rp_ ), DIMENSION( n ) :: X_f, Z_f
     REAL ( KIND = rp_ ), DIMENSION( m ) :: C_f, Y_f
     REAL ( KIND = rp_ ), DIMENSION( a_ne, 2 ) :: a_coord
     REAL ( KIND = rp_ ), DIMENSION( m * n ) :: A_v
     LOGICAL :: ok
     CHARACTER ( LEN = 17 ), DIMENSION( nformats ), PARAMETER ::               &
       types = (/ 'COORDINATE       ', 'SPARSE_BY_ROWS   ',                    &
                  'sparse_by_columns', 'DENSE            ',                    &
                  'Dense_By_Rows    ', 'DENSE_BY_COLUMNS ' /)
     TYPE ( LSQP_control_type ) :: control_f
     TYPE ( LSQP_inform_type ) :: inform_f
     TYPE ( LSQP_full_data_type ), SAVE :: data_f

!  the entries of A and H, in co-ordinate order, for the two solves

     a_coord( : , 1 ) = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
     a_coord( : , 2 ) = (/ 2.0_rp_, 1.0_rp_, 3.0_rp_, 1.0_rp_ /)
     tol = EPSILON( 1.0_rp_ ) ** 0.25

     WRITE( 6, "( /, ' import storage format tests', / )" )
     failures = 0 ; ref = 0.0_rp_
     DO k = 1, nformats
       CALL LSQP_initialize( data_f, control_f, inform_f )
       CALL WHICH_sls( control_f )
       control_f%infinity = infty_f
       CALL LSQP_import( control_f, data_f, status_f, n, m,                    &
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

         X_f = 0.0_rp_ ; Y_f = 0.0_rp_ ; Z_f = 0.0_rp_
         CALL LSQP_solve_qp( data_f, status_f, w, x0, g, 1.0_rp_, A_v,         &
                             c_l, c_u, x_l, x_u, X_f, C_f, Y_f, Z_f,           &
                             X_stat_f, C_stat_f )
         CALL LSQP_information( data_f, inform_f, status_f )
         IF ( inform_f%status == GALAHAD_error_unknown_solver .OR.             &
              inform_f%status == GALAHAD_unavailable_option ) THEN
           EXIT
         ELSE IF ( status_f /= 0 .OR. inform_f%status /= 0 ) THEN
           ok = .FALSE.
         ELSE IF ( k == 1 ) THEN
           ref( pass ) = inform_f%obj
         ELSE
           ok = ABS( inform_f%obj - ref( pass ) ) <=                           &
                  tol * MAX( 1.0_rp_, ABS( ref( pass ) ) )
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
       CALL LSQP_terminate( data_f, control_f, inform_f )
     END DO
     IF ( failures > 0 ) STOP 1

!  End of subroutine IMPORT_FORMAT_TESTS

     END SUBROUTINE IMPORT_FORMAT_TESTS

!-*-*-*-*-*-*-   R E S O L V E _ T E S T   S U B R O U T I N E   -*-*-*-*-*-*-

     SUBROUTINE RESOLVE_TEST( )

!  Solve the weighted least-distance problem

!    minimize 1/2 || W ( x - x0 ) ||^2 + g'x
!      subject to  c_l <= Ax <= c_u,  x_l <= x <= x_u,

!  with A = ( 2 1 0 / 0 1 1 ), and then solve it again with A scaled by 2
!  and the structure reused (new_problem_structure = .FALSE.). The second
!  solution must agree with that of the scaled problem solved from
!  scratch, and the weights W and targets x0 must not be changed

!  Local variables

     INTEGER ( KIND = ip_ ), PARAMETER :: n = 3, m = 2
     REAL ( KIND = rp_ ), PARAMETER :: infty_r = 10.0_rp_ ** 20
     REAL ( KIND = rp_ ), DIMENSION( n ), PARAMETER ::                         &
       w = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_ /),                                    &
       x0 = (/ 0.5_rp_, - 0.5_rp_, 0.25_rp_ /)
     INTEGER ( KIND = ip_ ) :: run, smt_stat_r
     INTEGER ( KIND = ip_ ), DIMENSION( m ) :: C_stat_r
     INTEGER ( KIND = ip_ ), DIMENSION( n ) :: B_stat_r
     REAL ( KIND = rp_ ) :: tol, obj_resolve, err
     REAL ( KIND = rp_ ), DIMENSION( n ) :: X_resolve
     LOGICAL :: unchanged
     TYPE ( QPT_problem_type ) :: pr
     TYPE ( LSQP_data_type ), SAVE :: data_r
     TYPE ( LSQP_control_type ) :: control_r
     TYPE ( LSQP_inform_type ) :: inform_r

     WRITE( 6, "( /, ' re-solve test', / )" )
     tol = EPSILON( 1.0_rp_ ) ** 0.25 ; unchanged = .TRUE.
     pr%n = n ; pr%m = m ; pr%f = 0.0_rp_
     ALLOCATE( pr%G( n ), pr%X_l( n ), pr%X_u( n ), pr%C( m ), pr%C_l( m ),    &
               pr%C_u( m ), pr%X( n ), pr%Y( m ), pr%Z( n ) )
     pr%G = (/ 1.0_rp_, - 1.0_rp_, 1.0_rp_ /)
     pr%X_l = (/ - 1.0_rp_, - infty_r, - infty_r /)
     pr%X_u = (/ 1.0_rp_, infty_r, 2.0_rp_ /)
     pr%C_l = (/ 1.0_rp_, 2.0_rp_ /) ; pr%C_u = (/ 4.0_rp_, infty_r /)
     pr%Hessian_kind = 2 ; pr%target_kind = 2
     ALLOCATE( pr%WEIGHT( n ), pr%X0( n ) )
     pr%WEIGHT = w ; pr%X0 = x0
     CALL SMT_put( pr%A%type, 'COORDINATE', smt_stat_r )
     ALLOCATE( pr%A%row( 4 ), pr%A%col( 4 ), pr%A%val( 4 ) )
     pr%A%ne = 4 ; pr%A%row = (/ 1, 1, 2, 2 /) ; pr%A%col = (/ 1, 2, 2, 3 /)

!  run 1: solve the problem, and then the scaled one reusing the structure.
!  run 2: solve the scaled problem from scratch

     DO run = 1, 2
       CALL LSQP_initialize( data_r, control_r, inform_r )
       CALL WHICH_sls( control_r )
       control_r%infinity = infty_r
       IF ( run == 1 ) THEN
         pr%new_problem_structure = .TRUE.
         pr%A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
         pr%X = 0.0_rp_ ; pr%Y = 0.0_rp_ ; pr%Z = 0.0_rp_
         CALL LSQP_solve( pr, data_r, control_r, inform_r, C_stat_r,           &
                          B_stat_r )
         IF ( inform_r%status /= 0 ) EXIT
         unchanged = unchanged .AND. ALL( pr%WEIGHT == w ) .AND.               &
                     ALL( pr%X0 == x0 )
       END IF
       pr%new_problem_structure = run == 2
       pr%A%val = (/ 4.0_rp_, 2.0_rp_, 2.0_rp_, 2.0_rp_ /)
       pr%X = 0.0_rp_ ; pr%Y = 0.0_rp_ ; pr%Z = 0.0_rp_
       CALL LSQP_solve( pr, data_r, control_r, inform_r, C_stat_r, B_stat_r )
       IF ( inform_r%status /= 0 ) EXIT
       unchanged = unchanged .AND. ALL( pr%WEIGHT == w ) .AND.                 &
                   ALL( pr%X0 == x0 )
       IF ( run == 1 ) THEN
         obj_resolve = inform_r%obj ; X_resolve = pr%X
       END IF
       CALL LSQP_terminate( data_r, control_r, inform_r )
     END DO

!  skip the test if the requested linear solver is unavailable

     IF ( inform_r%status == GALAHAD_error_unknown_solver .OR.                 &
          inform_r%status == GALAHAD_unavailable_option ) THEN
       WRITE( 6, "( ' re-solve test: LSQP_solve exit status = ', I0,           &
      &             ' skipped' )" ) inform_r%status
       CALL LSQP_terminate( data_r, control_r, inform_r )
       DEALLOCATE( pr%G, pr%X_l, pr%X_u, pr%C, pr%C_l, pr%C_u, pr%X, pr%Y,     &
                   pr%Z, pr%WEIGHT, pr%X0 )
       DEALLOCATE( pr%A%type, pr%A%row, pr%A%col, pr%A%val )
       RETURN
     ELSE IF ( inform_r%status /= 0 ) THEN
       WRITE( 6, "( ' re-solve test: LSQP_solve exit status = ', I0,           &
      &             ' FAILED' )" ) inform_r%status
       STOP 1
     END IF
     err = MAX( ABS( inform_r%obj - obj_resolve )                              &
                  / MAX( 1.0_rp_, ABS( inform_r%obj ) ),                       &
                MAXVAL( ABS( pr%X - X_resolve ) )                              &
                  / MAX( 1.0_rp_, MAXVAL( ABS( pr%X ) ) ) )
     DEALLOCATE( pr%G, pr%X_l, pr%X_u, pr%C, pr%C_l, pr%C_u, pr%X, pr%Y,       &
                 pr%Z, pr%WEIGHT, pr%X0 )
     DEALLOCATE( pr%A%type, pr%A%row, pr%A%col, pr%A%val )
     IF ( .NOT. unchanged ) THEN
       WRITE( 6, "( ' re-solve test: the weights or targets were changed',     &
      &             ' FAILED' )" )
       STOP 1
     ELSE IF ( err > tol ) THEN
       WRITE( 6, "( ' re-solve test: solution differs by ', ES8.1,             &
      &             ' from that from scratch FAILED' )" ) err
       STOP 1
     END IF
     WRITE( 6, "( ' re-solve test: solutions agree' )" )

!  End of subroutine RESOLVE_TEST

     END SUBROUTINE RESOLVE_TEST

!-*-*-*-   S L D Q P _ R E S O L V E _ T E S T S   S U B R O U T I N E   -*-*-*-

     SUBROUTINE SLDQP_RESOLVE_TESTS( )

!  Check that a shifted least-distance problem imported once may be solved
!  repeatedly by LSQP_solve_qp with different weights w: each solve must
!  succeed and agree with a solve after a fresh import. LSQP_solve
!  once changed the internal Hessian kind when w was all ones or all
!  zeros, so that any later solve failed with status -92

!  Local variables

     INTEGER ( KIND = ip_ ), PARAMETER :: n = 3, m = 2, a_ne = 4
     INTEGER ( KIND = ip_ ), PARAMETER :: nseq = 5
     REAL ( KIND = rp_ ), PARAMETER :: infty_r = 10.0_rp_ ** 20
     INTEGER ( KIND = ip_ ) :: i, k, status_r, failures
     INTEGER ( KIND = ip_ ), DIMENSION( nseq ), PARAMETER ::                   &
       seq = (/ 1, 2, 3, 1, 3 /)
     INTEGER ( KIND = ip_ ), DIMENSION( n ) :: X_stat_r
     INTEGER ( KIND = ip_ ), DIMENSION( m ) :: C_stat_r
     INTEGER ( KIND = ip_ ), DIMENSION( a_ne ), PARAMETER ::                   &
       a_row = (/ 1, 1, 2, 2 /), a_col = (/ 1, 2, 2, 3 /)
     INTEGER ( KIND = ip_ ), DIMENSION( m + 1 ), PARAMETER ::                  &
       a_ptr = (/ 1, 3, 5 /)
     REAL ( KIND = rp_ ), DIMENSION( a_ne ), PARAMETER ::                      &
       a_val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
     INTEGER ( KIND = ip_ ), DIMENSION( 1 ), PARAMETER :: h_dum = (/ 1 /)
     REAL ( KIND = rp_ ), DIMENSION( n ), PARAMETER ::                         &
       g = (/ 1.0_rp_, 2.0_rp_, - 1.0_rp_ /),                                  &
       x0 = (/ 0.5_rp_, 0.0_rp_, 0.25_rp_ /),                                  &
       x_l = (/ - 1.0_rp_, - 1.0_rp_, - 1.0_rp_ /),                            &
       x_u = (/ 1.0_rp_, 2.0_rp_, 2.0_rp_ /)
     REAL ( KIND = rp_ ), DIMENSION( m ), PARAMETER ::                         &
       c_l = (/ 1.0_rp_, 1.0_rp_ /), c_u = (/ 3.0_rp_, 3.0_rp_ /)
     REAL ( KIND = rp_ ), DIMENSION( n, 3 ) :: W
     REAL ( KIND = rp_ ), DIMENSION( 3 ) :: ref
     REAL ( KIND = rp_ ) :: tol, obj
     REAL ( KIND = rp_ ), DIMENSION( n ) :: X_r, Z_r
     REAL ( KIND = rp_ ), DIMENSION( m ) :: C_r, Y_r
     LOGICAL :: ok
     TYPE ( LSQP_control_type ) :: control_r
     TYPE ( LSQP_inform_type ) :: inform_r
     TYPE ( LSQP_full_data_type ), SAVE :: data_r

!  the weights: all ones, all zeros and general

     W( : , 1 ) = 1.0_rp_ ; W( : , 2 ) = 0.0_rp_
     W( : , 3 ) = (/ 1.0_rp_, 2.0_rp_, 0.5_rp_ /)
     tol = EPSILON( 1.0_rp_ ) ** 0.25

     WRITE( 6, "( /, ' shifted least-distance re-solve tests', / )" )
     failures = 0 ; ref = 0.0_rp_

!  reference values: each weight after a fresh import (k <= 0), then the
!  sequence of weights seq after a single import (k = 1, ..., nseq)

     DO k = 1 - 3, nseq
       IF ( k <= 1 ) THEN
         IF ( k <= 0 ) THEN
           i = k + 3
         ELSE
           i = seq( 1 )
         END IF
         IF ( k == 1 .OR. k <= 0 ) THEN
           IF ( k /= 1 - 3 ) CALL LSQP_terminate( data_r, control_r, inform_r )
           CALL LSQP_initialize( data_r, control_r, inform_r )
           CALL WHICH_sls( control_r )
           control_r%infinity = infty_r
           CALL LSQP_import( control_r, data_r, status_r, n, m,                &
                             'COORDINATE', a_ne, a_row, a_col, a_ptr )
           IF ( status_r /= 0 ) THEN
             WRITE( 6, "( ' import status = ', I0, ' FAILED' )" ) status_r
             failures = failures + 1 ; CYCLE
           END IF
         END IF
       ELSE
         i = seq( k )
       END IF
       IF ( k <= 0 .AND. .NOT. ANY( seq == i ) ) CYCLE

!  solve the problem with weights W( : , i )

       X_r = 0.0_rp_ ; Y_r = 0.0_rp_ ; Z_r = 0.0_rp_
       CALL LSQP_solve_qp( data_r, status_r, W( : , i ), x0, g, 1.0_rp_,       &
              a_val, c_l, c_u, x_l, x_u, X_r, C_r, Y_r, Z_r,                   &
              X_stat_r, C_stat_r )
       CALL LSQP_information( data_r, inform_r, status_r )
       obj = inform_r%obj
       IF ( inform_r%status == GALAHAD_error_unknown_solver .OR.               &
            inform_r%status == GALAHAD_unavailable_option ) THEN
         WRITE( 6, "( ' solve ', I0, ', w = ', 3F4.1, ': status = ', I0,       &
        &  ' skipped' )" ) k, W( : , i ), inform_r%status
         CYCLE
       END IF
       IF ( k <= 0 ) THEN
         ok = inform_r%status == 0
         ref( i ) = obj
       ELSE
         ok = inform_r%status == 0 .AND.                                       &
              ABS( obj - ref( i ) ) <= tol * MAX( 1.0_rp_, ABS( ref( i ) ) )
       END IF
       IF ( k > 0 .OR. .NOT. ok ) THEN
         IF ( ok ) THEN
           WRITE( 6, "( ' solve ', I0, ', w = ', 3F4.1, ': ok' )" )            &
             k, W( : , i )
         ELSE
           WRITE( 6, "( ' solve ', I0, ', w = ', 3F4.1, ': status = ', I0,     &
          &  ' FAILED' )" ) k, W( : , i ), inform_r%status
           failures = failures + 1
         END IF
       END IF
     END DO
     CALL LSQP_terminate( data_r, control_r, inform_r )
     IF ( failures > 0 ) STOP 1

!  End of subroutine SLDQP_RESOLVE_TESTS

     END SUBROUTINE SLDQP_RESOLVE_TESTS
!-*-*-*-*-*-*-*-   T A R G E T _ T E S T   S U B R O U T I N E   -*-*-*-*-*-*-*-

     SUBROUTINE TARGET_TEST( )

!  Solve the least-distance problem

!    minimize 1/2 || W ( x - x0 ) ||^2 + g'x
!      subject to  c_l <= Ax <= c_u,  x_l <= x <= x_u,

!  with W = I (Hessian_kind = 1) or general W (Hessian_kind = 2), and
!  constant targets x0 = 0 or 1. The variables are reordered by the
!  preprocessor, and one is fixed. Each problem is solved with
!  target_kind = 2 and explicit targets, and then with target_kind = 0 or 1,
!  first with %X0 set to a wrong value that must be ignored, and then with
!  %X0 not allocated. The three solutions must agree

!  Local variables

     INTEGER ( KIND = ip_ ), PARAMETER :: n = 4, m = 2
     REAL ( KIND = rp_ ), PARAMETER :: infty_t = 10.0_rp_ ** 20
     REAL ( KIND = rp_ ), PARAMETER :: wrong = 5.0_rp_
     INTEGER ( KIND = ip_ ) :: h_kind, t_kind, run, smt_stat_t
     INTEGER ( KIND = ip_ ), DIMENSION( m ) :: C_stat_t
     INTEGER ( KIND = ip_ ), DIMENSION( n ) :: B_stat_t
     REAL ( KIND = rp_ ) :: tol, obj_ref, err
     REAL ( KIND = rp_ ), DIMENSION( n ) :: X_ref
     TYPE ( QPT_problem_type ) :: pt
     TYPE ( LSQP_data_type ), SAVE :: data_t
     TYPE ( LSQP_control_type ) :: control_t
     TYPE ( LSQP_inform_type ) :: inform_t

     WRITE( 6, "( /, ' constant target test', / )" )
     tol = EPSILON( 1.0_rp_ ) ** 0.25
     pt%n = n ; pt%m = m ; pt%f = 0.0_rp_ ; pt%gradient_kind = 2
     ALLOCATE( pt%G( n ), pt%X_l( n ), pt%X_u( n ), pt%C( m ), pt%C_l( m ),    &
               pt%C_u( m ), pt%X( n ), pt%Y( m ), pt%Z( n ), pt%WEIGHT( n ) )
     pt%G = (/ 1.0_rp_, - 1.0_rp_, 0.5_rp_, 1.0_rp_ /)
     pt%WEIGHT = (/ 1.0_rp_, 2.0_rp_, 1.0_rp_, 3.0_rp_ /)
     pt%X_l = (/ 0.0_rp_, - infty_t, - 1.0_rp_, 0.5_rp_ /)
     pt%X_u = (/ 2.0_rp_, infty_t, 1.0_rp_, 0.5_rp_ /)
     pt%C_l = (/ 1.0_rp_, - infty_t /) ; pt%C_u = (/ 1.0_rp_, 3.0_rp_ /)
     CALL SMT_put( pt%A%type, 'COORDINATE', smt_stat_t )
     ALLOCATE( pt%A%row( 5 ), pt%A%col( 5 ), pt%A%val( 5 ) )
     pt%A%ne = 5 ; pt%A%row = (/ 1, 1, 2, 2, 2 /)
     pt%A%col = (/ 1, 2, 2, 3, 4 /)
     pt%A%val = (/ 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)

!  run 1: target_kind = 2 with explicit targets; run 2: target_kind = 0 or 1
!  with wrong explicit targets; run 3: target_kind = 0 or 1 without targets

     DO h_kind = 1, 2
       DO t_kind = 0, 1
         DO run = 1, 3
           pt%Hessian_kind = h_kind
           SELECT CASE ( run )
           CASE ( 1 )
             pt%target_kind = 2
             ALLOCATE( pt%X0( n ) ) ; pt%X0 = REAL( t_kind, KIND = rp_ )
           CASE ( 2 )
             pt%target_kind = t_kind
             ALLOCATE( pt%X0( n ) ) ; pt%X0 = wrong
           CASE DEFAULT
             pt%target_kind = t_kind
           END SELECT
           CALL LSQP_initialize( data_t, control_t, inform_t )
           CALL WHICH_sls( control_t )
           control_t%infinity = infty_t
           pt%new_problem_structure = .TRUE.
           pt%X = 0.0_rp_ ; pt%Y = 0.0_rp_ ; pt%Z = 0.0_rp_
           CALL LSQP_solve( pt, data_t, control_t, inform_t, C_stat_t,         &
                            B_stat_t )
           CALL LSQP_terminate( data_t, control_t, inform_t )
           IF ( ALLOCATED( pt%X0 ) ) DEALLOCATE( pt%X0 )
           IF ( inform_t%status /= 0 ) THEN
             WRITE( 6, "( ' constant target test ', 3I2, ': LSQP_solve exit',  &
            &             ' status = ', I0, ' FAILED' )" )                     &
               h_kind, t_kind, run, inform_t%status
             STOP 1
           END IF
           IF ( run == 1 ) THEN
             obj_ref = inform_t%obj ; X_ref = pt%X
           ELSE
             err = MAX( ABS( inform_t%obj - obj_ref )                          &
                          / MAX( 1.0_rp_, ABS( obj_ref ) ),                    &
                        MAXVAL( ABS( pt%X - X_ref ) )                          &
                          / MAX( 1.0_rp_, MAXVAL( ABS( X_ref ) ) ) )
             IF ( err > tol ) THEN
               WRITE( 6, "( ' constant target test ', 3I2, ': solution',       &
              &             ' differs by ', ES8.1, ' FAILED' )" )              &
                 h_kind, t_kind, run, err
               STOP 1
             END IF
           END IF
         END DO
       END DO
     END DO
     DEALLOCATE( pt%G, pt%X_l, pt%X_u, pt%C, pt%C_l, pt%C_u, pt%X, pt%Y,       &
                 pt%Z, pt%WEIGHT )
     DEALLOCATE( pt%A%type, pt%A%row, pt%A%col, pt%A%val )
     WRITE( 6, "( ' constant target test: solutions agree' )" )

!  End of subroutine TARGET_TEST

     END SUBROUTINE TARGET_TEST

   END PROGRAM GALAHAD_LSQP_test_deck



