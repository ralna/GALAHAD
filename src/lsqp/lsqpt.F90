! THIS VERSION: GALAHAD 5.6 - 2026-12-06 AT 07:40 GMT.
#include "galahad_modules.h"
   PROGRAM GALAHAD_LSQP_test_deck
   USE GALAHAD_KINDS_precision
   USE GALAHAD_LSQP_precision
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
!  re-solve test with weights and targets

   CALL RESOLVE_TEST( )

!  re-solve shifted least-distance problems with different weights

   CALL SLDQP_RESOLVE_TESTS( )
!  test with constant targets

   CALL TARGET_TEST( )

   WRITE( 6, "( /, ' tests completed' )" )

   CONTAINS
     SUBROUTINE WHICH_sls( control )
     TYPE ( LSQP_control_type ) :: control
#include "galahad_sls_defaults.h"
     control%FDC_control%use_sls = use_sls
     control%FDC_control%symmetric_linear_solver = symmetric_linear_solver
     control%SBLS_control%symmetric_linear_solver = symmetric_linear_solver
     control%SBLS_control%definite_linear_solver = definite_linear_solver
     END SUBROUTINE WHICH_sls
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



