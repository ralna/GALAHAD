! THIS VERSION: GALAHAD 5.6 - 2026-12-10 AT 22:09 GMT.
#include "galahad_modules.h"
   PROGRAM GALAHAD_BQPB_EXAMPLE
   USE GALAHAD_KINDS_precision
   USE GALAHAD_BQPB_precision
   USE GALAHAD_SYMBOLS
   IMPLICIT NONE
   REAL ( KIND = rp_ ), PARAMETER :: infty = 10.0_rp_ ** 20
   TYPE ( QPT_problem_type ) :: p
   TYPE ( BQPB_data_type ) :: data
   TYPE ( BQPB_control_type ) :: control
   TYPE ( BQPB_inform_type ) :: info
   INTEGER ( KIND = ip_ ) :: n, h_ne, tests, smt_stat
   INTEGER ( KIND = ip_ ) :: data_storage_type, i, status, scratch_out = 56
   CHARACTER ( len = 1 ) :: st
   INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: X_stat

   n = 3 ; h_ne = 4
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%X( n ), p%Z( n ) )
   ALLOCATE( p%H%ptr( n + 1 ) )
   ALLOCATE( X_stat( n ) )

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

     CALL BQPB_initialize( data, control, info )
     CALL WHICH_sls( control )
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
     p%H%col = (/ 1, 1, 2, 3 /)
     p%H%ptr = (/ 1, 2, 4, 5 /)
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
     CALL BQPB_solve( p, data, control, info, X_stat )
     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &      F6.1, ' status = ', I6 )" ) status, info%iter,                     &
              info%obj, info%status
     ELSE
       WRITE( 6, "(I2, ': BQPB_solve exit status = ', I6 )") status, info%status
     END IF
     DEALLOCATE( p%H%val, p%H%row, p%H%col )
     CALL BQPB_terminate( data, control, info )
!    IF ( status == - GALAHAD_error_max_iterations ) STOP
!    IF ( status == - GALAHAD_error_primal_infeasible ) STOP

   END DO
   CALL BQPB_terminate( data, control, info )
   DEALLOCATE( p%G, p%X_l, p%X_u )
   DEALLOCATE( p%X, p%Z, X_stat )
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
   ALLOCATE( X_stat( n ) )
   p%new_problem_structure = .TRUE.
   p%n = n ; p%H%ne = h_ne
   p%f = 0.0_rp_
   p%G = (/ 0.0_rp_ /)
   p%X_l = (/ 0.0_rp_ /)
   p%X_u = (/ infty /)
   p%H%val = (/ - 1.0_rp_ /)
   p%H%row = (/ 1 /)
   p%H%col = (/ 1 /)
   CALL BQPB_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
!  control%print_level = 1
   p%X = 1.0_rp_ ; p%Z = 0.0_rp_
   CALL BQPB_solve( p, data, control, info, X_stat )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &          F6.1, ' status = ', I6 )" ) status, info%iter,                 &
                  info%obj, info%status
     ELSE
       WRITE( 6, "(I2, ': BQPB_solve exit status = ', I6 )") status, info%status
   END IF
   CALL BQPB_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%G, p%X_l, p%X_u )
   DEALLOCATE( p%X, p%Z, X_stat )
   DEALLOCATE( p%H%ptr )

!  =====================================
!  basic test of various storage formats
!  =====================================

   WRITE( 6, "( /, ' basic tests of storage formats ', / )" )

   n = 3 ; h_ne = 4
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%X( n ), p%Z( n ) )
   ALLOCATE( p%H%ptr( n + 1 ) )
   ALLOCATE( X_stat( n ) )

   p%n = n ; p%f = 0.96_rp_
   p%G = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_ /)
   p%X_l = (/ - 1.0_rp_, - infty, - infty /)
   p%X_u = (/ 1.0_rp_, infty, 2.0_rp_ /)

   DO data_storage_type = -3, 0
     CALL BQPB_initialize( data, control, info )
     CALL WHICH_sls( control )
     control%infinity = infty
!    control%out = 6 ; control%print_level = 11
     p%new_problem_structure = .TRUE.
     IF ( data_storage_type == 0 ) THEN           ! sparse co-ordinate storage
       st = 'C'
       ALLOCATE( p%H%val( h_ne ), p%H%row( h_ne ), p%H%col( h_ne ) )
       IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
       CALL SMT_put( p%H%type, 'COORDINATE', smt_stat )
       p%H%row = (/ 1, 1, 2, 3 /)
       p%H%col = (/ 1, 2, 2, 3 /) ; p%H%ne = h_ne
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
       CALL BQPB_solve( p, data, control, info, X_stat )

      IF ( info%status == 0 ) THEN
         WRITE( 6, "( A1,I1,':', I6,' iterations. Optimal objective value = ',&
     &            F6.1, ' status = ', I6 )" ) st, i, info%iter,               &
                  info%obj, info%status
       ELSE
         WRITE( 6, "( A1, I1,': BQPB_solve exit status = ', I6 ) " )           &
           st, i, info%status
       END IF
     END DO
     CALL BQPB_terminate( data, control, info )
     DEALLOCATE( p%H%val, p%H%row, p%H%col )
!    STOP
   END DO
   DEALLOCATE( p%G, p%X_l, p%X_u )
   DEALLOCATE( p%X, p%Z, X_stat )
   DEALLOCATE( p%H%ptr )

!  =============================
!  basic test of various options
!  =============================

   WRITE( 6, "( /, ' basic tests of options ', / )" )

   n = 2 ; h_ne = 3
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%X( n ), p%Z( n ) )
   ALLOCATE( p%H%ptr( n + 1 ) )
   ALLOCATE( X_stat( n ) )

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
   CALL BQPB_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
!  control%out = 6 ; control%print_level = 1

!  test with new and existing data

   tests = 2
   DO i = 1, tests
     IF ( i == 1 ) THEN
       X_stat = 1
     ELSE IF ( i == 2 ) THEN
       X_stat = 0
     END IF

     p%H%val = (/ 1.0_rp_, 1.0_rp_, 2.0_rp_ /)
     p%X = 0.0_rp_ ; p%Z = 0.0_rp_
!    control%print_level = 4
     CALL BQPB_solve( p, data, control, info, X_stat )
!    write(6,"('x=', 2ES12.4)") p%X
     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &                F6.1, ' status = ', I6 )" ) i, info%iter,                &
                      info%obj, info%status
     ELSE
       WRITE( 6, "( I2, ': BQPB_solve exit status = ', I6 ) " ) i, info%status
     END IF
   END DO
   CALL BQPB_terminate( data, control, info )

!  case when there are no bounded variables

   p%X_l = (/ - infty, - infty /)
   p%X_u = (/ infty, infty /)
   p%new_problem_structure = .TRUE.
   IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
   CALL SMT_put( p%H%type, 'SPARSE_BY_ROWS', smt_stat )
   p%H%col = (/ 1, 2 /)
   p%H%ptr = (/ 1, 2, 3 /)
   CALL BQPB_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
!  control%out = 6 ; control%print_level = 1
!  control%EQP_control%print_level = 21
!  control%print_level = 4
   DO i = tests + 1, tests + 1
     p%H%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%X = 0.0_rp_ ; p%Z = 0.0_rp_
     CALL BQPB_solve( p, data, control, info, X_stat )
!    write(6,"('x=', 2ES12.4)") p%X
     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &                F6.1, ' status = ', I6 )" ) i, info%iter,                &
                      info%obj, info%status
     ELSE
       WRITE( 6, "( I2, ': BQPB_solve exit status = ', I6 ) " ) i, info%status
     END IF
   END DO
   CALL BQPB_terminate( data, control, info )

!  case when there are no free variables

   p%X_l = (/ 0.5_rp_, 0.5_rp_ /)
   p%X_u = (/ 0.5_rp_, 0.5_rp_ /)
   p%new_problem_structure = .TRUE.
   IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
   CALL SMT_put( p%H%type, 'SPARSE_BY_ROWS', smt_stat )
   p%H%col = (/ 1, 2 /)
   p%H%ptr = (/ 1, 2, 3 /)
   CALL BQPB_initialize( data, control, info )
   CALL WHICH_sls( control )
!  control%print_level = 1
   control%infinity = infty
   DO i = tests + 2, tests + 2
     p%H%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%X = 0.0_rp_ ; p%Z = 0.0_rp_
!    control%print_level = 1
     CALL BQPB_solve( p, data, control, info, X_stat )
!    write(6,"('x=', 2ES12.4)") p%X
     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &                F6.1, ' status = ', I6 )" ) i, info%iter,                &
                      info%obj, info%status
!      write(6,*) info%obj
     ELSE
       WRITE( 6, "( I2, ': BQPB_solve exit status = ', I6 ) " ) i, info%status
     END IF
   END DO
   CALL BQPB_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%G, p%X_l, p%X_u )
   DEALLOCATE( p%X, p%Z, X_stat )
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
   ALLOCATE( X_stat( n ) )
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

   CALL BQPB_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
   control%print_level = 101
   control%out = scratch_out
   control%error = scratch_out
!  control%out = 6
!  control%error = 6
   p%X = 0.0_rp_ ; p%Z = 0.0_rp_
   OPEN( UNIT = scratch_out, STATUS = 'SCRATCH' )
   CALL BQPB_solve( p, data, control, info, X_stat )
   CLOSE( UNIT = scratch_out )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &                F6.1, ' status = ', I6 )" ) 1, info%iter,                &
                      info%obj, info%status
   ELSE
     WRITE( 6, "( I2, ': BQPB_solve exit status = ', I6 ) " ) 1, info%status
   END IF
   CALL BQPB_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%G, p%X_l, p%X_u )
   DEALLOCATE( p%X, p%Z, X_stat )
   DEALLOCATE( p%H%ptr )

!  Second problem

   n = 14 ; h_ne = 14
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%X( n ), p%Z( n ) )
   ALLOCATE( p%H%ptr( n + 1 ) )
   ALLOCATE( p%H%val( h_ne ), p%H%row( h_ne ), p%H%col( h_ne ) )
   ALLOCATE( X_stat( n ) )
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

   CALL BQPB_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
   p%X = 0.0_rp_ ; p%Z = 0.0_rp_
   CALL BQPB_solve( p, data, control, info, X_stat )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &                F6.1, ' status = ', I6 )" ) 2, info%iter,                &
                      info%obj, info%status
   ELSE
     WRITE( 6, "( I2, ': BQPB_solve exit status = ', I6 ) " ) 2, info%status
   END IF
   CALL BQPB_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%G, p%X_l, p%X_u )
   DEALLOCATE( p%X, p%Z, X_stat )
   DEALLOCATE( p%H%ptr )

!  Third problem

   n = 14 ; h_ne = 14
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%X( n ), p%Z( n ) )
   ALLOCATE( p%H%ptr( n + 1 ) )
   ALLOCATE( p%H%val( h_ne ), p%H%row( h_ne ), p%H%col( h_ne ) )
   ALLOCATE( X_stat( n ) )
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

   CALL BQPB_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
   p%X = 0.0_rp_ ; p%Z = 0.0_rp_
   X_stat = 0
   X_stat( 2 ) = - 1 ; X_stat( 9 ) = - 1
   CALL BQPB_solve( p, data, control, info, X_stat )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &                F6.1, ' status = ', I6 )" ) 3, info%iter,                &
                      info%obj, info%status
   ELSE
     WRITE( 6, "( I2, ': BQPB_solve exit status = ', I6 ) " ) 2, info%status
   END IF
   CALL BQPB_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%H%type )
   DEALLOCATE( p%G, p%X_l, p%X_u )
   DEALLOCATE( p%X, p%Z, X_stat )
   DEALLOCATE( p%H%ptr )

!  Fourth and Fifth problems

   n = 14 ; ; h_ne = 14
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%X( n ), p%Z( n ) )
   ALLOCATE( p%H%ptr( n + 1 ) )
   ALLOCATE( p%H%val( h_ne ), p%H%row( h_ne ), p%H%col( h_ne ) )
   ALLOCATE( X_stat( n ) )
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

   CALL BQPB_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
   p%X = 0.0_rp_ ; p%Z = 0.0_rp_
   X_stat = 0
   X_stat( 2 ) = - 1 ; X_stat( 9 ) = - 1
   CALL BQPB_solve( p, data, control, info, X_stat )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &                F6.1, ' status = ', I6 )" ) 4, info%iter,                &
                      info%obj, info%status
   ELSE
     WRITE( 6, "( I2, ': BQPB_solve exit status = ', I6 ) " ) 2, info%status
   END IF

!  control%out = 6 ; control%print_level = 1
!  control%EQP_control%print_level = 2

   p%X_l( 1 ) = 1.0_rp_ ; p%X_u( 1 ) =  p%X_l( 1 )
   p%X = 0.0_rp_ ; p%Z = 0.0_rp_
   X_stat = 0
   X_stat( 2 ) = - 1 ; X_stat( 9 ) = - 1
   CALL BQPB_solve( p, data, control, info, X_stat )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &                F6.1, ' status = ', I6 )" ) 5, info%iter,                &
                      info%obj, info%status
   ELSE
     WRITE( 6, "( I2, ': BQPB_solve exit status = ', I6 ) " ) 2, info%status
   END IF

   CALL BQPB_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%H%type )
   DEALLOCATE( p%G, p%X_l, p%X_u )
   DEALLOCATE( p%X, p%Z, X_stat )
   DEALLOCATE( p%H%ptr )
!  re-solve shifted least-distance problems with different weights

   CALL SLDQP_RESOLVE_TESTS( )

   WRITE( 6, "( /, ' tests completed' )" )

!  check that the specification file sets the default file names

   BLOCK
     TYPE ( BQPB_data_type ), SAVE :: sdata
     TYPE ( BQPB_control_type ), SAVE :: control
     TYPE ( BQPB_inform_type ), SAVE :: inform
     CALL BQPB_initialize( sdata, control, inform )
     IF ( control%sif_file_name /= 'BQPBPROB.SIF' .OR.                         &
          control%qplib_file_name /= 'BQPBPROB.qplib' ) THEN
       WRITE( 6, "( ' BQPB specification file test FAILED' )" )
       STOP 1
     END IF
     CALL BQPB_terminate( sdata, control, inform )
     WRITE( 6, "( ' BQPB specification file test passed' )" )
   END BLOCK

   CONTAINS
     SUBROUTINE WHICH_sls( control )
     TYPE ( BQPB_control_type ) :: control
#include "galahad_sls_defaults.h"
     control%FDC_control%use_sls = use_sls
     control%FDC_control%symmetric_linear_solver = symmetric_linear_solver
     control%SBLS_control%symmetric_linear_solver = symmetric_linear_solver
     control%SBLS_control%definite_linear_solver = definite_linear_solver
     END SUBROUTINE WHICH_sls

!-*-*-*-   S L D Q P _ R E S O L V E _ T E S T S   S U B R O U T I N E   -*-*-*-

     SUBROUTINE SLDQP_RESOLVE_TESTS( )

!  Check that a shifted least-distance problem imported once may be solved
!  repeatedly by BQPB_solve_sldqp with different weights w: each solve must
!  succeed and agree with a solve after a fresh import. BQPB_solve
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
     INTEGER ( KIND = ip_ ), DIMENSION( 1 ), PARAMETER :: h_dum = (/ 1 /)
     REAL ( KIND = rp_ ), DIMENSION( n ), PARAMETER ::                         &
       g = (/ 1.0_rp_, 2.0_rp_, - 1.0_rp_ /),                                  &
       x0 = (/ 0.5_rp_, 0.0_rp_, 0.25_rp_ /),                                  &
       x_l = (/ - 1.0_rp_, - 1.0_rp_, - 1.0_rp_ /),                            &
       x_u = (/ 1.0_rp_, 2.0_rp_, 2.0_rp_ /)
     REAL ( KIND = rp_ ), DIMENSION( n, 3 ) :: W
     REAL ( KIND = rp_ ), DIMENSION( 3 ) :: ref
     REAL ( KIND = rp_ ) :: tol, obj
     REAL ( KIND = rp_ ), DIMENSION( n ) :: X_r, Z_r
     LOGICAL :: ok
     TYPE ( BQPB_control_type ) :: control_r
     TYPE ( BQPB_inform_type ) :: inform_r
     TYPE ( BQPB_full_data_type ), SAVE :: data_r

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
           IF ( k /= 1 - 3 ) CALL BQPB_terminate( data_r, control_r, inform_r )
           CALL BQPB_initialize( data_r, control_r, inform_r )
           CALL WHICH_sls( control_r )
           control_r%infinity = infty_r
           CALL BQPB_import( control_r, data_r, status_r, n,                   &
                             'SHIFTED_LEAST_DISTANCE', 0_ip_, h_dum, h_dum,    &
                             h_dum )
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

       X_r = 0.0_rp_ ; Z_r = 0.0_rp_
       CALL BQPB_solve_sldqp( data_r, status_r, W( : , i ), x0, g, 1.0_rp_,    &
                              x_l, x_u, X_r, Z_r, X_stat_r )
       CALL BQPB_information( data_r, inform_r, status_r )
       obj = inform_r%obj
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
     CALL BQPB_terminate( data_r, control_r, inform_r )
     IF ( failures > 0 ) STOP 1

!  End of subroutine SLDQP_RESOLVE_TESTS

     END SUBROUTINE SLDQP_RESOLVE_TESTS

   END PROGRAM GALAHAD_BQPB_EXAMPLE
