! THIS VERSION: GALAHAD 5.6 - 2026-12-05 AT 16:02 GMT.
#include "galahad_modules.h"
   PROGRAM GALAHAD_BQP_EXAMPLE
   USE GALAHAD_KINDS_precision
   USE GALAHAD_BQP_precision
   USE GALAHAD_QPT_precision, ONLY: QPT_put_H
   USE GALAHAD_SYMBOLS
   USE GALAHAD_USERDATA_precision
   IMPLICIT NONE
   REAL ( KIND = rp_ ), PARAMETER :: infty = 10.0_rp_ ** 20
   TYPE ( QPT_problem_type ) :: p
   TYPE ( BQP_data_type ) :: data
   TYPE ( BQP_control_type ) :: control
   TYPE ( BQP_inform_type ) :: info
   TYPE ( USERDATA_type ) :: userdata
   INTEGER ( KIND = ip_ ) :: n, h_ne, tests, smt_stat
   INTEGER ( KIND = ip_ ) :: data_storage_type, i, status, scratch_out = 56
   CHARACTER ( len = 1 ) :: st
   INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: B_stat

   n = 3 ; h_ne = 4
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%X( n ), p%Z( n ) )
   ALLOCATE( p%H%ptr( n + 1 ) )
   ALLOCATE( B_stat( n ) )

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
     IF ( status == - GALAHAD_error_primal_infeasible ) CYCLE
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
     IF ( status == - GALAHAD_error_ill_conditioned ) CYCLE
     IF ( status == - GALAHAD_error_tiny_step ) CYCLE
!    IF ( status == - GALAHAD_error_max_iterations ) CYCLE
!    IF ( status == - GALAHAD_error_cpu_limit ) CYCLE
     IF ( status == - GALAHAD_error_inertia ) CYCLE
     IF ( status == - GALAHAD_error_file ) CYCLE
     IF ( status == - GALAHAD_error_io ) CYCLE
     IF ( status == - GALAHAD_error_upper_entry ) CYCLE
     IF ( status == - GALAHAD_error_sort ) CYCLE

     CALL BQP_initialize( data, control, info )
     control%infinity = infty

     p%new_problem_structure = .TRUE.
     p%n = n ; p%f = 1.0_rp_
     p%G = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_ /)
     p%X_l = (/ - 1.0_rp_, - infty, - infty /)
     p%X_u = (/ 1.0_rp_, infty, 2.0_rp_ /)

     ALLOCATE( p%H%val( h_ne ), p%H%row( 0 ), p%H%col( h_ne ) )
     IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
     CALL SMT_put( p%H%type, 'SPARSE_BY_ROWS', smt_stat )
     p%H%val = (/ 1.0_rp_, 1.0_rp_, 2.0_rp_, 3.0_rp_ /)
     p%H%col = (/ 1, 2, 2, 3 /)
     p%H%ptr = (/ 1, 3, 4, 5 /)
     p%X = 0.0_rp_ ; p%Z = 0.0_rp_

     IF ( status == - GALAHAD_error_restrictions ) THEN
       p%n = 0
     ELSE IF ( status == - GALAHAD_error_bad_bounds ) THEN
       p%X_u( 1 ) = - 2.0_rp_
     ELSE IF ( status == - GALAHAD_error_max_iterations ) THEN
       control%maxit = 0
!      control%print_level = 1
     ELSE IF ( status == - GALAHAD_error_cpu_limit ) THEN
       control%cpu_time_limit = 0.0
!      control%print_level = 1
     ELSE
     END IF

!    control%out = 6 ; control%print_level = 1
     CALL BQP_solve( p, B_stat, data, control, info, userdata )
     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &      F6.1, ' status = ', I6 )" ) status, info%iter,                     &
              info%obj, info%status
     ELSE
       WRITE( 6, "(I2, ': BQP_solve exit status = ', I6 )") status, info%status
     END IF
     DEALLOCATE( p%H%val, p%H%row, p%H%col )
     CALL BQP_terminate( data, control, info )
!    IF ( status == - GALAHAD_error_max_iterations ) STOP
!    IF ( status == - GALAHAD_error_primal_infeasible ) STOP

   END DO
   CALL BQP_terminate( data, control, info )
   DEALLOCATE( p%G, p%X_l, p%X_u )
   DEALLOCATE( p%X, p%Z, B_stat )
   DEALLOCATE( p%H%ptr )

!  special test for status = - 20

   status = - GALAHAD_error_inertia
   n = 1 ; h_ne = 1
   IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
   CALL SMT_put( p%H%type, 'COORDINATE', smt_stat )
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%X( n ), p%Z( n ) )
   ALLOCATE( p%H%ptr( n + 1 ) )
   ALLOCATE( p%H%val( h_ne ), p%H%row( h_ne ), p%H%col( h_ne ) )
   ALLOCATE( B_stat( n ) )
   p%new_problem_structure = .TRUE.
   p%n = n ; p%H%ne = h_ne
   p%f = 0.0_rp_
   p%G = (/ 0.0_rp_ /)
   p%X_l = (/ 0.0_rp_ /)
   p%X_u = (/ infty /)
   p%H%val = (/ - 1.0_rp_ /)
   p%H%row = (/ 1 /)
   p%H%col = (/ 1 /)
   CALL BQP_initialize( data, control, info )
   control%infinity = infty
!  control%print_level = 1
   p%X = 1.0_rp_ ; p%Z = 0.0_rp_
   CALL BQP_solve( p, B_stat, data, control, info, userdata )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &          F6.1, ' status = ', I6 )" ) status, info%iter,                 &
                  info%obj, info%status
     ELSE
       WRITE( 6, "(I2, ': BQP_solve exit status = ', I6 )") status, info%status
   END IF
   CALL BQP_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%G, p%X_l, p%X_u )
   DEALLOCATE( p%X, p%Z, B_stat )
   DEALLOCATE( p%H%ptr )

!  =====================================
!  basic test of various storage formats
!  =====================================

   WRITE( 6, "( /, ' basic tests of storage formats ', / )" )

   n = 3 ; h_ne = 4
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%X( n ), p%Z( n ) )
   ALLOCATE( p%H%ptr( n + 1 ) )
   ALLOCATE( B_stat( n ) )

   p%n = n ; p%f = 0.96_rp_
   p%G = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_ /)
   p%X_l = (/ - 1.0_rp_, - infty, - infty /)
   p%X_u = (/ 1.0_rp_, infty, 2.0_rp_ /)

   DO data_storage_type = -3, 0
     CALL BQP_initialize( data, control, info )
     control%infinity = infty
!    control%out = 6 ; control%print_level = 11
     p%new_problem_structure = .TRUE.
     IF ( data_storage_type == 0 ) THEN           ! sparse co-ordinate storage
       st = 'C'
       ALLOCATE( p%H%val( h_ne ), p%H%row( h_ne ), p%H%col( h_ne ) )
       IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
       CALL SMT_put( p%H%type, 'COORDINATE', smt_stat )
       p%H%row = (/ 1, 2, 2, 3 /)
       p%H%col = (/ 1, 1, 2, 3 /) ; p%H%ne = h_ne
     ELSE IF ( data_storage_type == - 1 ) THEN     ! sparse row-wise storage
       st = 'R'
       ALLOCATE( p%H%val( h_ne ), p%H%row( 0 ), p%H%col( h_ne ) )
       IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
       CALL SMT_put( p%H%type, 'SPARSE_BY_ROWS', smt_stat )
       p%H%col = (/ 1, 1, 2, 3 /)
       p%H%ptr = (/ 1, 2, 4, 5 /)
     ELSE IF ( data_storage_type == - 2 ) THEN      ! dense storage
       st = 'D'
       ALLOCATE( p%H%val(n*(n+1)/2), p%H%row(0), p%H%col(0))
       IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
       CALL SMT_put( p%H%type, 'DENSE', smt_stat )
     ELSE IF ( data_storage_type == - 3 ) THEN      ! diagonal H, dense A
       st = 'I'
       ALLOCATE( p%H%val(n), p%H%row(0), p%H%col(n))
       IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
       CALL SMT_put( p%H%type, 'DIAGONAL', smt_stat )
     END IF

!  test with new and existing data

     DO i = 1, 2
       IF ( data_storage_type == 0 ) THEN          ! sparse co-ordinate storage
         p%H%val = (/ 1.0_rp_, 1.0_rp_, 2.0_rp_, 3.0_rp_ /)
       ELSE IF ( data_storage_type == - 1 ) THEN    !  sparse row-wise storage
         p%H%val = (/ 1.0_rp_, 1.0_rp_, 2.0_rp_, 3.0_rp_ /)
       ELSE IF ( data_storage_type == - 2 ) THEN    !  dense storage
         p%H%val = (/ 1.0_rp_, 1.0_rp_, 2.0_rp_, 0.0_rp_, 0.0_rp_, 3.0_rp_ /)
       ELSE IF ( data_storage_type == - 3 ) THEN    !  diagonal/dense storage
         p%H%val = (/ 1.0_rp_, 2.0_rp_, 3.0_rp_ /)
       END IF
       p%X = 0.0_rp_ ; p%Z = 0.0_rp_
       CALL BQP_solve( p, B_stat, data, control, info, userdata )

      IF ( info%status == 0 ) THEN
         WRITE( 6, "( A1,I1,':', I6,' iterations. Optimal objective value = ', &
     &            F6.1, ' status = ', I6 )" ) st, i, info%iter,                &
                  info%obj, info%status
       ELSE
         WRITE( 6, "( A1, I1,': BQP_solve exit status = ', I6 ) " )            &
           st, i, info%status
       END IF
     END DO
     CALL BQP_terminate( data, control, info )
     DEALLOCATE( p%H%val, p%H%row, p%H%col )
!    STOP
   END DO
   DEALLOCATE( p%G, p%X_l, p%X_u )
   DEALLOCATE( p%X, p%Z, B_stat )
   DEALLOCATE( p%H%ptr )

!  =============================
!  basic test of various options
!  =============================

   WRITE( 6, "( /, ' basic tests of options ', / )" )

   n = 2 ; h_ne = 3
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%X( n ), p%Z( n ) )
   ALLOCATE( p%H%ptr( n + 1 ) )
   ALLOCATE( B_stat( n ) )

   p%n = n ; p%f = 0.05_rp_
   p%G = (/ 0.0_rp_, 0.0_rp_ /)
   p%X_l = (/ 0.0_rp_, 0.0_rp_ /)
   p%X_u = (/ 2.0_rp_, 3.0_rp_ /)

   p%new_problem_structure = .TRUE.
   ALLOCATE( p%H%val( h_ne ), p%H%row( 0 ), p%H%col( h_ne ) )
   IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
   CALL SMT_put( p%H%type, 'SPARSE_BY_ROWS', smt_stat )
   p%H%col = (/ 1, 1, 2 /)
   p%H%ptr = (/ 1, 2, 4 /)
   CALL BQP_initialize( data, control, info )
   control%infinity = infty
!  control%out = 6 ; control%print_level = 1

!  test with new and existing data

   tests = 2
   DO i = 1, tests
     IF ( i == 1 ) THEN
       B_stat = 1
     ELSE IF ( i == 2 ) THEN
       B_stat = 0
     END IF

     p%H%val = (/ 1.0_rp_, 1.0_rp_, 2.0_rp_ /)
     p%X = 0.0_rp_ ; p%Z = 0.0_rp_
!    control%print_level = 4
     CALL BQP_solve( p, B_stat, data, control, info, userdata )
!    write(6,"('x=', 2ES12.4)") p%X
     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &                F6.1, ' status = ', I6 )" ) i, info%iter,                &
                      info%obj, info%status
     ELSE
       WRITE( 6, "( I2, ': BQP_solve exit status = ', I6 ) " ) i, info%status
     END IF
   END DO
   CALL BQP_terminate( data, control, info )

!  case when there are no bounded variables

   p%X_l = (/ - infty, - infty /)
   p%X_u = (/ infty, infty /)
   p%new_problem_structure = .TRUE.
   IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
   CALL SMT_put( p%H%type, 'SPARSE_BY_ROWS', smt_stat )
   p%H%col = (/ 1, 1, 2 /)
   p%H%ptr = (/ 1, 2, 4 /)
   CALL BQP_initialize( data, control, info )
   control%infinity = infty
!  control%out = 6 ; control%print_level = 1
!  control%EQP_control%print_level = 21
!  control%print_level = 4
   DO i = tests + 1, tests + 1
     p%H%val = (/ 1.0_rp_, 1.0_rp_, 2.0_rp_ /)
     p%X = 0.0_rp_ ; p%Z = 0.0_rp_
     CALL BQP_solve( p, B_stat, data, control, info, userdata )
!    write(6,"('x=', 2ES12.4)") p%X
     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &                F6.1, ' status = ', I6 )" ) i, info%iter,                &
                      info%obj, info%status
     ELSE
       WRITE( 6, "( I2, ': BQP_solve exit status = ', I6 ) " ) i, info%status
     END IF
   END DO
   CALL BQP_terminate( data, control, info )

!  case when there are no free variables

   p%X_l = (/ 0.5_rp_, 0.5_rp_ /)
   p%X_u = (/ 0.5_rp_, 0.5_rp_ /)
   p%new_problem_structure = .TRUE.
   IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
   CALL SMT_put( p%H%type, 'SPARSE_BY_ROWS', smt_stat )
   p%H%col = (/ 1, 2 /)
   p%H%ptr = (/ 1, 2, 3 /)
   CALL BQP_initialize( data, control, info )
   control%maxit = 1
   control%infinity = infty
   DO i = tests + 2, tests + 2
     p%H%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%X = 0.0_rp_ ; p%Z = 0.0_rp_
!    control%print_level = 1
     CALL BQP_solve( p, B_stat, data, control, info, userdata )
!    write(6,"('x=', 2ES12.4)") p%X
     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &                F6.1, ' status = ', I6 )" ) i, info%iter,                &
                      info%obj, info%status
!      write(6,*) info%obj
     ELSE
       WRITE( 6, "( I2, ': BQP_solve exit status = ', I6 ) " ) i, info%status
     END IF
   END DO
   CALL BQP_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%G, p%X_l, p%X_u )
   DEALLOCATE( p%X, p%Z, B_stat )
   DEALLOCATE( p%H%ptr )

!  ============================
!  full test of generic problem
!  ============================

   WRITE( 6, "( /, ' full test of generic problems ', / )" )

   n = 14 ; h_ne = 21
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%X( n ), p%Z( n ) )
   ALLOCATE( p%H%ptr( n + 1 ) )
   ALLOCATE( p%H%val( h_ne ), p%H%row( h_ne ), p%H%col( h_ne ) )
   ALLOCATE( B_stat( n ) )
   p%new_problem_structure = .TRUE.
   IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
   CALL SMT_put( p%H%type, 'COORDINATE', smt_stat )
   p%n = n ; p%H%ne = h_ne
   p%f = 1.0_rp_
   p%G = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_, 0.0_rp_, 2.0_rp_, 0.0_rp_, 2.0_rp_,     &
            0.0_rp_, 2.0_rp_, 0.0_rp_, 0.0_rp_, 2.0_rp_, 0.0_rp_, 2.0_rp_ /)
   p%X_l = (/ 1.0_rp_, 0.0_rp_, 1.0_rp_, 2.0_rp_, - infty, - infty, - infty,   &
              1.0_rp_, 0.0_rp_, 1.0_rp_, 2.0_rp_, - infty, - infty, - infty /)
   p%X_u = (/ 1.0_rp_, infty, infty, 3.0_rp_, 4.0_rp_, 0.0_rp_, infty,         &
              1.0_rp_, infty, infty, 3.0_rp_, 4.0_rp_, 0.0_rp_, infty /)
   p%H%val = (/ 1.0_rp_, 1.0_rp_, 2.0_rp_, 2.0_rp_, 3.0_rp_, 3.0_rp_, 4.0_rp_, &
                4.0_rp_, 5.0_rp_, 5.0_rp_, 6.0_rp_, 6.0_rp_, 7.0_rp_, 7.0_rp_, &
                8.0_rp_, 9.0_rp_, 10.0_rp_, 11.0_rp_, 12.0_rp_, 13.0_rp_,      &
                14.0_rp_ /)
   p%H%row = (/ 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14,                 &
                8, 9, 10, 11, 12, 13, 14 /)
   p%H%col = (/ 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7,                      &
                8, 9, 10, 11, 12, 13, 14 /)

   CALL BQP_initialize( data, control, info )
   control%infinity = infty
   control%print_level = 101
   control%out = scratch_out
   control%error = scratch_out
!  control%out = 6
!  control%error = 6
   p%X = 0.0_rp_ ; p%Z = 0.0_rp_
   OPEN( UNIT = scratch_out, STATUS = 'SCRATCH' )
   CALL BQP_solve( p, B_stat, data, control, info, userdata )
   CLOSE( UNIT = scratch_out )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &                F6.1, ' status = ', I6 )" ) 1, info%iter,                &
                      info%obj, info%status
   ELSE
     WRITE( 6, "( I2, ': BQP_solve exit status = ', I6 ) " ) 1, info%status
   END IF
   CALL BQP_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%G, p%X_l, p%X_u )
   DEALLOCATE( p%X, p%Z, B_stat )
   DEALLOCATE( p%H%ptr )

!  Second problem

   n = 14 ; h_ne = 14
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%X( n ), p%Z( n ) )
   ALLOCATE( p%H%ptr( n + 1 ) )
   ALLOCATE( p%H%val( h_ne ), p%H%row( h_ne ), p%H%col( h_ne ) )
   ALLOCATE( B_stat( n ) )
   p%new_problem_structure = .TRUE.
   IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
   CALL SMT_put( p%H%type, 'COORDINATE', smt_stat )
   p%n = n ; p%H%ne = h_ne
   p%f = 1.0_rp_
   p%G = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_, 0.0_rp_, 2.0_rp_, 0.0_rp_, 2.0_rp_,     &
            0.0_rp_, 2.0_rp_, 0.0_rp_, 0.0_rp_, 2.0_rp_, 0.0_rp_, 2.0_rp_ /)
   p%X_l = (/ 1.0_rp_, 0.0_rp_, 1.0_rp_, 2.0_rp_, - infty, - infty, - infty,   &
              1.0_rp_, 0.0_rp_, 1.0_rp_, 2.0_rp_, - infty, - infty, - infty /)
   p%X_u = (/ 1.0_rp_, infty, infty, 3.0_rp_, 4.0_rp_, 0.0_rp_, infty,         &
              1.0_rp_, infty, infty, 3.0_rp_, 4.0_rp_, 0.0_rp_, infty /)
   p%H%val = (/ 1.0_rp_, 1.0_rp_, 2.0_rp_, 2.0_rp_, 3.0_rp_, 3.0_rp_,          &
                4.0_rp_, 4.0_rp_, 5.0_rp_, 5.0_rp_, 6.0_rp_, 6.0_rp_,          &
                7.0_rp_, 7.0_rp_ /)
   p%H%row = (/ 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14 /)
   p%H%col = (/ 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14 /)

   CALL BQP_initialize( data, control, info )
   control%infinity = infty
   p%X = 0.0_rp_ ; p%Z = 0.0_rp_
   CALL BQP_solve( p, B_stat, data, control, info, userdata )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &                F6.1, ' status = ', I6 )" ) 2, info%iter,                &
                      info%obj, info%status
   ELSE
     WRITE( 6, "( I2, ': BQP_solve exit status = ', I6 ) " ) 2, info%status
   END IF
   CALL BQP_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%G, p%X_l, p%X_u )
   DEALLOCATE( p%X, p%Z, B_stat )
   DEALLOCATE( p%H%ptr )

!  Third problem

   n = 14 ; h_ne = 14
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%X( n ), p%Z( n ) )
   ALLOCATE( p%H%ptr( n + 1 ) )
   ALLOCATE( p%H%val( h_ne ), p%H%row( h_ne ), p%H%col( h_ne ) )
   ALLOCATE( B_stat( n ) )
   p%new_problem_structure = .TRUE.
   IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
   CALL SMT_put( p%H%type, 'COORDINATE', smt_stat )
   p%n = n ; p%H%ne = h_ne
   p%f = 1.0_rp_
   p%G = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_, 0.0_rp_, 2.0_rp_, 0.0_rp_, 2.0_rp_,     &
            0.0_rp_, 2.0_rp_, 0.0_rp_, 0.0_rp_, 2.0_rp_, 0.0_rp_, 2.0_rp_ /)
   p%X_l = (/ 1.0_rp_, 0.0_rp_, 1.0_rp_, 2.0_rp_, - infty, - infty, - infty,   &
              1.0_rp_, 0.0_rp_, 1.0_rp_, 2.0_rp_, - infty, - infty, - infty /)
   p%X_u = (/ 1.0_rp_, infty, infty, 3.0_rp_, 4.0_rp_, 0.0_rp_, infty,         &
              1.0_rp_, infty, infty, 3.0_rp_, 4.0_rp_, 0.0_rp_, infty /)
   p%H%val = (/ 1.0_rp_, 1.0_rp_, 2.0_rp_, 2.0_rp_, 3.0_rp_, 3.0_rp_,          &
                4.0_rp_, 4.0_rp_, 5.0_rp_, 5.0_rp_, 6.0_rp_, 6.0_rp_,          &
                7.0_rp_, 7.0_rp_ /)
   p%H%row = (/ 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14 /)
   p%H%col = (/ 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14 /)

   CALL BQP_initialize( data, control, info )
   control%infinity = infty
   p%X = 0.0_rp_ ; p%Z = 0.0_rp_
   B_stat = 0
   B_stat( 2 ) = - 1 ; B_stat( 9 ) = - 1
   CALL BQP_solve( p, B_stat, data, control, info, userdata )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &                F6.1, ' status = ', I6 )" ) 3, info%iter,                &
                      info%obj, info%status
   ELSE
     WRITE( 6, "( I2, ': BQP_solve exit status = ', I6 ) " ) 2, info%status
   END IF
   CALL BQP_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%H%type )
   DEALLOCATE( p%G, p%X_l, p%X_u )
   DEALLOCATE( p%X, p%Z, B_stat )
   DEALLOCATE( p%H%ptr )

!  Fourth and Fifth problems

   n = 14 ; h_ne = 14
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%X( n ), p%Z( n ) )
   ALLOCATE( p%H%ptr( n + 1 ) )
   ALLOCATE( p%H%val( h_ne ), p%H%row( h_ne ), p%H%col( h_ne ) )
   ALLOCATE( B_stat( n ) )
   p%new_problem_structure = .TRUE.
   IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
   CALL SMT_put( p%H%type, 'COORDINATE', smt_stat )
   p%n = n ; p%H%ne = h_ne
   p%f = 1.0_rp_
   p%G = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_, 0.0_rp_, 2.0_rp_, 0.0_rp_, 2.0_rp_,     &
            0.0_rp_, 2.0_rp_, 0.0_rp_, 0.0_rp_, 2.0_rp_, 0.0_rp_, 2.0_rp_ /)
   p%X_l = (/ - infty, - infty, - infty, - infty, - infty, - infty, - infty,   &
              - infty, - infty, - infty, - infty, - infty, - infty, - infty  /)
   p%X_u = - p%X_l
   p%H%val = (/ 1.0_rp_, 1.0_rp_, 2.0_rp_, 2.0_rp_, 3.0_rp_, 3.0_rp_,          &
                4.0_rp_, 4.0_rp_, 5.0_rp_, 5.0_rp_, 6.0_rp_, 6.0_rp_,          &
                7.0_rp_, 7.0_rp_ /)
   p%H%row = (/ 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14 /)
   p%H%col = (/ 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14 /)

   CALL BQP_initialize( data, control, info )
   control%infinity = infty
   p%X = 0.0_rp_ ; p%Z = 0.0_rp_
   B_stat = 0
   B_stat( 2 ) = - 1 ; B_stat( 9 ) = - 1
   CALL BQP_solve( p, B_stat, data, control, info, userdata )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &                F6.1, ' status = ', I6 )" ) 4, info%iter,                &
                      info%obj, info%status
   ELSE
     WRITE( 6, "( I2, ': BQP_solve exit status = ', I6 ) " ) 2, info%status
   END IF

!  control%out = 6 ; control%print_level = 1
!  control%EQP_control%print_level = 2

   p%X_l( 1 ) = 1.0_rp_ ; p%X_u( 1 ) =  p%X_l( 1 )
   p%X = 0.0_rp_ ; p%Z = 0.0_rp_
   B_stat = 0
   B_stat( 2 ) = - 1 ; B_stat( 9 ) = - 1
   CALL BQP_solve( p, B_stat, data, control, info, userdata )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &                F6.1, ' status = ', I6 )" ) 5, info%iter,                &
                      info%obj, info%status
   ELSE
     WRITE( 6, "( I2, ': BQP_solve exit status = ', I6 ) " ) 2, info%status
   END IF

   CALL BQP_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%H%type )
   DEALLOCATE( p%G, p%X_l, p%X_u )
   DEALLOCATE( p%X, p%Z, B_stat )
   DEALLOCATE( p%H%ptr )

!  test H in every storage format

   CALL H_FORMAT_TESTS( )
!  storage formats in the import routine

   CALL IMPORT_FORMAT_TESTS( )

   WRITE( 6, "( /, ' tests completed' )" )

   CONTAINS

!-*-*-*-*-*-   H _ F O R M A T _ T E S T S   S U B R O U T I N E   -*-*-*-*-*-

     SUBROUTINE H_FORMAT_TESTS( )

!  Check that H may be given in any of the six storage formats (co-ordinate,
!  sparse by rows or columns, and dense by rows or columns, with DENSE a
!  synonym for DENSE_BY_ROWS), with the type strings in either case (the
!  types are set by QPT_put_H, which converts them to upper case). The
!  problem

!    minimize 1/2 x'Hx + g'x  subject to  x_l <= x <= x_u,

!  with H = ( 4 1 0 / 1 3 1 / 0 1 2 ), is solved for each format, and then
!  solved again with H scaled by 2. The solutions must agree with those
!  found with H in upper-case co-ordinate form

!  Local variables

     INTEGER ( KIND = ip_ ), PARAMETER :: n = 3, nf = 6
     INTEGER ( KIND = ip_ ) :: ih, pass, failures, stat
     INTEGER ( KIND = ip_ ), DIMENSION( n ) :: B_stat_f
     REAL ( KIND = rp_ ) :: tol, err, scale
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
     TYPE ( BQP_data_type ), SAVE :: dataf
     TYPE ( BQP_control_type ) :: controlf
     TYPE ( BQP_inform_type ) :: informf
     TYPE ( USERDATA_type ) :: userdataf

     WRITE( 6, "( /, ' storage format tests', / )" )
     tol = EPSILON( 1.0_rp_ ) ** 0.25 ; failures = 0
     pf%n = n ; pf%f = 0.0_rp_
     ALLOCATE( pf%G( n ), pf%X_l( n ), pf%X_u( n ), pf%X( n ), pf%Z( n ) )
     pf%G = (/ 1.0_rp_, - 3.0_rp_, 1.0_rp_ /)
     pf%X_l = (/ - 1.0_rp_, - 1.0_rp_, - 1.0_rp_ /)
     pf%X_u = (/ 1.0_rp_, 0.5_rp_, 1.0_rp_ /)

!  loop over the formats for H, the first being the reference

     DO ih = 0, nf
       CALL BQP_initialize( dataf, controlf, informf )
       DO pass = 1, 2
         pf%new_problem_structure = pass == 1
         scale = REAL( pass, KIND = rp_ )

!  H = ( 4 1 0 / 1 3 1 / 0 1 2 ), stored by its lower triangle

         IF ( pf%new_problem_structure ) THEN
           IF ( ALLOCATED( pf%H%type ) ) DEALLOCATE( pf%H%type )
           IF ( ALLOCATED( pf%H%row ) ) DEALLOCATE( pf%H%row )
           IF ( ALLOCATED( pf%H%col ) ) DEALLOCATE( pf%H%col )
           IF ( ALLOCATED( pf%H%ptr ) ) DEALLOCATE( pf%H%ptr )
           IF ( ALLOCATED( pf%H%val ) ) DEALLOCATE( pf%H%val )
           CALL QPT_put_H( pf%H%type, TRIM( types( ih ) ), inform = stat )
           IF ( stat /= 0 ) STOP 1
           SELECT CASE ( fmt_id( ih ) )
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
         SELECT CASE ( fmt_id( ih ) )
         CASE ( 1, 2, 3 )
           pf%H%val = scale * (/ 4.0_rp_, 1.0_rp_, 3.0_rp_, 1.0_rp_, 2.0_rp_ /)
         CASE ( 4 )
           pf%H%val = scale * (/ 4.0_rp_, 1.0_rp_, 3.0_rp_, 0.0_rp_, 1.0_rp_,  &
                                 2.0_rp_ /)
         CASE ( 5 )
           pf%H%val = scale * (/ 4.0_rp_, 1.0_rp_, 0.0_rp_, 3.0_rp_, 1.0_rp_,  &
                                 2.0_rp_ /)
         END SELECT
         pf%X = 0.0_rp_ ; pf%Z = 0.0_rp_ ; B_stat_f = 0
         CALL BQP_solve( pf, B_stat_f, dataf, controlf, informf, userdataf )
         IF ( informf%status /= 0 ) THEN
           WRITE( 6, "( ' H ', A, ' pass ', I0, ': status ', I0, ' FAILED' )" )&
             types( ih ), pass, informf%status
           failures = failures + 1
         ELSE IF ( ih == 0 ) THEN
           obj_ref( pass ) = informf%obj ; X_ref( : , pass ) = pf%X
         ELSE
           err = MAX( ABS( informf%obj - obj_ref( pass ) )                     &
                        / MAX( 1.0_rp_, ABS( obj_ref( pass ) ) ),              &
                      MAXVAL( ABS( pf%X - X_ref( : , pass ) ) )                &
                        / MAX( 1.0_rp_, MAXVAL( ABS( X_ref( : , pass ) ) ) ) )
           IF ( err > tol ) THEN
             WRITE( 6, "( ' H ', A, ' pass ', I0, ': error ', ES8.1,           &
            &             ' FAILED' )" ) types( ih ), pass, err
             failures = failures + 1
           END IF
         END IF
       END DO
       CALL BQP_terminate( dataf, controlf, informf )
     END DO

     DEALLOCATE( pf%G, pf%X_l, pf%X_u, pf%X, pf%Z )
     IF ( ALLOCATED( pf%H%type ) ) DEALLOCATE( pf%H%type )
     IF ( ALLOCATED( pf%H%row ) ) DEALLOCATE( pf%H%row )
     IF ( ALLOCATED( pf%H%col ) ) DEALLOCATE( pf%H%col )
     IF ( ALLOCATED( pf%H%ptr ) ) DEALLOCATE( pf%H%ptr )
     IF ( ALLOCATED( pf%H%val ) ) DEALLOCATE( pf%H%val )
     IF ( failures > 0 ) THEN
       WRITE( 6, "( ' storage format tests: ', I0, ' FAILED' )" ) failures
       STOP 1
     END IF
     WRITE( 6, "( ' storage format tests: all solutions agree' )" )

!  End of subroutine H_FORMAT_TESTS

     END SUBROUTINE H_FORMAT_TESTS

!-*-*-*-   I M P O R T _ F O R M A T _ T E S T S   S U B R O U T I N E   -*-*-*-

     SUBROUTINE IMPORT_FORMAT_TESTS( )

!  Check that BQP_import accepts H in each of the six storage formats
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
     INTEGER ( KIND = ip_ ), DIMENSION( h_ne ), PARAMETER ::                   &
       h_row = (/ 1, 2, 3, 3 /), h_col = (/ 1, 2, 2, 3 /),                     &
       h_row_c = (/ 1, 3, 2, 3 /), h_perm = (/ 1, 3, 2, 4 /)
     INTEGER ( KIND = ip_ ), DIMENSION( n + 1 ), PARAMETER ::                  &
       h_ptr = (/ 1, 2, 3, 5 /), h_ptr_c = (/ 1, 2, 4, 5 /)
     REAL ( KIND = rp_ ), DIMENSION( n ), PARAMETER ::                         &
       g = (/ 1.0_rp_, 2.0_rp_, - 1.0_rp_ /),                                  &
       x_l = (/ - 1.0_rp_, - 1.0_rp_, - 1.0_rp_ /),                            &
       x_u = (/ 1.0_rp_, 2.0_rp_, 2.0_rp_ /)
     REAL ( KIND = rp_ ) :: tol
     REAL ( KIND = rp_ ), DIMENSION( 2 ) :: ref
     REAL ( KIND = rp_ ), DIMENSION( n ) :: X_f, Z_f
     REAL ( KIND = rp_ ), DIMENSION( h_ne, 2 ) :: h_coord
     REAL ( KIND = rp_ ), DIMENSION( n * ( n + 1 ) / 2 ) :: H_v
     LOGICAL :: ok
     CHARACTER ( LEN = 17 ), DIMENSION( nformats ), PARAMETER ::               &
       types = (/ 'COORDINATE       ', 'SPARSE_BY_ROWS   ',                    &
                  'sparse_by_columns', 'DENSE            ',                    &
                  'Dense_By_Rows    ', 'DENSE_BY_COLUMNS ' /)
     TYPE ( BQP_control_type ) :: control_f
     TYPE ( BQP_inform_type ) :: inform_f
     TYPE ( BQP_full_data_type ), SAVE :: data_f

!  the entries of A and H, in co-ordinate order, for the two solves

     h_coord( : , 1 ) = (/ 1.0_rp_, 2.0_rp_, 1.0_rp_, 3.0_rp_ /)
     h_coord( : , 2 ) = (/ 1.0_rp_, 2.0_rp_, 1.0_rp_, 4.0_rp_ /)
     tol = EPSILON( 1.0_rp_ ) ** 0.25

     WRITE( 6, "( /, ' import storage format tests', / )" )
     failures = 0 ; ref = 0.0_rp_
     DO k = 1, nformats
       CALL BQP_initialize( data_f, control_f, inform_f )
       control_f%infinity = infty_f
       CALL BQP_import( control_f, data_f, status_f, n,                        &
                        TRIM( types( k ) ), h_ne,                              &
                        MERGE( h_row_c, h_row, k == 3 ), h_col,                &
                        MERGE( h_ptr_c, h_ptr, k == 3 ) )
       ok = status_f == GALAHAD_ready_to_solve
       DO pass = 1, 2
         IF ( .NOT. ok ) EXIT

!  set the values of A and H in the storage format

         H_v = 0.0_rp_
         SELECT CASE ( k )
         CASE ( 1, 2 )
           H_v( : h_ne ) = h_coord( : , pass )
         CASE ( 3 )
           H_v( : h_ne ) = h_coord( h_perm, pass )
         CASE ( 4, 5 )
           DO l = 1, h_ne
             i = h_row( l ) ; j = h_col( l )
             H_v( i * ( i - 1 ) / 2 + j ) = h_coord( l, pass )
           END DO
         CASE ( 6 )
           DO l = 1, h_ne
             i = h_row( l ) ; j = h_col( l )
             H_v( n * ( j - 1 ) - j * ( j - 1 ) / 2 + i ) = h_coord( l, pass )
           END DO
         END SELECT

!  solve the problem

         X_f = 0.0_rp_ ; Z_f = 0.0_rp_
         CALL BQP_solve_given_h( data_f, status_f, H_v, g, 1.0_rp_,            &
                                 x_l, x_u, X_f, Z_f, X_stat_f )
         CALL BQP_information( data_f, inform_f, status_f )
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
       CALL BQP_terminate( data_f, control_f, inform_f )
     END DO
     IF ( failures > 0 ) STOP 1

!  End of subroutine IMPORT_FORMAT_TESTS

     END SUBROUTINE IMPORT_FORMAT_TESTS

   END PROGRAM GALAHAD_BQP_EXAMPLE
