! THIS VERSION: GALAHAD 5.6 - 2026-12-10 AT 22:09 GMT.
#include "galahad_modules.h"
   PROGRAM GALAHAD_L1QP_EXAMPLE
   USE GALAHAD_KINDS_precision
   USE GALAHAD_L1QP_precision
   USE GALAHAD_SYMBOLS
   USE GALAHAD_QPT_precision, ONLY: QPT_put_H, QPT_put_A
   USE GALAHAD_LMS_precision
   IMPLICIT NONE
   REAL ( KIND = rp_ ), PARAMETER :: infty = 10.0_rp_ ** 20
   TYPE ( QPT_problem_type ) :: p
   TYPE ( L1QP_data_type ) :: data
   TYPE ( L1QP_control_type ) :: control
   TYPE ( L1QP_inform_type ) :: info
   TYPE ( LMS_control_type ) :: LMS_control
   TYPE ( LMS_inform_type ) :: LMS_inform
   INTEGER ( KIND = ip_ ) :: n, m, h_ne, a_ne, tests, smt_stat
   INTEGER ( KIND = ip_ ) :: data_storage_type, i, status, scratch_out = 56
   REAL ( KIND = rp_ ) :: delta, err, f, f_sol
   CHARACTER ( len = 1 ) :: st
   INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: C_stat, X_stat
   INTEGER ( KIND = ip_ ) :: lp_trial, lp_errors
   INTEGER ( KIND = i8_ ) :: lp_seed
   REAL ( KIND = rp_ ) :: lp_f, lp_f_sol
   REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: S, Y
   INTEGER ( KIND = ip_ ) :: l, a_ne_save, n_wrong
   INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: A_row, A_col
   REAL ( KIND = rp_ ) :: viol
   REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: A_val, C_l, C_u, X_l, X_u

!go to 77
!go to 111
   n = 3 ; m = 2 ; h_ne = 4 ; a_ne = 4
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( p%H%ptr( n + 1 ), p%A%ptr( m + 1 ) )
   ALLOCATE( X_stat( n ), C_stat( m ) )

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
     IF ( status == - GALAHAD_error_ill_conditioned ) CYCLE
!    IF ( status == - GALAHAD_error_tiny_step ) CYCLE
!    IF ( status == - GALAHAD_error_max_iterations ) CYCLE
!    IF ( status == - GALAHAD_error_cpu_limit ) CYCLE
     IF ( status == - GALAHAD_error_inertia ) CYCLE
     IF ( status == - GALAHAD_error_file ) CYCLE
     IF ( status == - GALAHAD_error_io ) CYCLE
!    IF ( status == - GALAHAD_error_upper_entry ) CYCLE
     IF ( status == - GALAHAD_error_sort ) CYCLE

     CALL L1QP_initialize( data, control, info )
     CALL WHICH_sls( control )
     control%infinity = infty
     control%restore_problem = 1
! control%print_level = 1

!control%print_level = 3
!control%CQP_control%maxit = 2
!control%CQP_control%SBLS_control%print_level = 3
!control%CQP_control%SBLS_control%preconditioner = 3

     p%new_problem_structure = .TRUE.
     p%n = n ; p%m = m ; p%f = 1.0_rp_
     p%G = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_ /)
     p%C_l = (/ 1.0_rp_, 2.0_rp_ /)
     p%C_u = (/ 4.0_rp_, infty /)
     p%X_l = (/ - 1.0_rp_, - infty, - infty /)
     p%X_u = (/ 1.0_rp_, infty, 2.0_rp_ /)

     ALLOCATE( p%H%val( h_ne ), p%H%row( 0 ), p%H%col( h_ne ) )
     ALLOCATE( p%A%val( a_ne ), p%A%row( 0 ), p%A%col( a_ne ) )
     IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
     CALL SMT_put( p%H%type, 'SPARSE_BY_ROWS', smt_stat )
     p%H%val = (/ 1.0_rp_, 1.0_rp_, 2.0_rp_, 3.0_rp_ /)
     p%H%col = (/ 1, 1, 2, 3 /)
     p%H%ptr = (/ 1, 2, 4, 5 /)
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
     ELSE IF ( status == - GALAHAD_error_tiny_step ) THEN
!      control%print_level = 1
       control%stop_abs_c = 0.0_rp_
       control%stop_rel_c = 0.0_rp_
!      p%X_l = (/ - 1.0_rp_, 8.0_rp_, - infty /)
!      p%X_u = (/ 1.0_rp_, infty, 2.0_rp_ /)
     ELSE IF ( status == - GALAHAD_error_max_iterations ) THEN
       control%CQP_control%maxit = 0
!      control%print_level = 1
     ELSE IF ( status == - GALAHAD_error_cpu_limit ) THEN
       control%cpu_time_limit = -1.0
       p%X( 2 ) = 100000000.0_rp_
!      control%print_level = 1
!      control%CQP_control%maxit = 1
     ELSE IF ( status == - GALAHAD_error_upper_entry ) THEN
       p%H%col( 1 ) = 2
     ELSE
     END IF

!    control%out = 6 ; control%print_level = 1

     CALL L1QP_solve( p, data, control, info, C_stat, X_stat )
     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &      F6.1, ' status = ', I6 )" ) status, info%CQP_inform%iter,          &
              info%obj, info%status
     ELSE
       WRITE( 6, "(I2, ': L1QP_solve exit status = ', I6 )") status, info%status
     END IF
     DEALLOCATE( p%H%val, p%H%row, p%H%col )
     DEALLOCATE( p%A%val, p%A%row, p%A%col )
     CALL L1QP_terminate( data, control, info )
!    IF ( status == - GALAHAD_error_max_iterations ) STOP
!    IF ( status == - GALAHAD_error_primal_infeasible ) STOP
!    IF ( status == - GALAHAD_error_cpu_limit ) STOP
   END DO
   CALL L1QP_terminate( data, control, info )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C, X_stat, C_stat )
   DEALLOCATE( p%H%ptr, p%A%ptr )

!  special test for status = - 7

   status = - GALAHAD_error_unbounded
   n = 1 ; m = 0 ; h_ne = 1 ; a_ne = 0
   IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
   CALL SMT_put( p%H%type, 'COORDINATE', smt_stat )
   IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
   CALL SMT_put( p%A%type, 'COORDINATE', smt_stat )
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( p%H%ptr( n + 1 ), p%A%ptr( m + 1 ) )
   ALLOCATE( p%H%val( h_ne ), p%H%row( h_ne ), p%H%col( h_ne ) )
   ALLOCATE( p%A%val( a_ne ), p%A%row( a_ne ), p%A%col( a_ne ) )
   ALLOCATE( X_stat( n ), C_stat( m ) )
   p%new_problem_structure = .TRUE.
   p%n = n ; p%m = m ; p%H%ne = h_ne ; p%A%ne = a_ne
   p%f = 0.0_rp_
   p%G = (/ - 1.0_rp_ /)
!  p%X_l = (/ - infty /)
   p%X_l = (/ 0.0_rp_ /)
   p%X_u = (/ infty /)
   p%H%val = (/ 0.0_rp_ /)
   p%H%row = (/ 1 /)
   p%H%col = (/ 1 /)
   CALL L1QP_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = 0.1_rp_ * infty
   control%restore_problem = 1
!  control%print_level = 1
!  control%print_level = 4
!  control%stop_d = EPSILON( 1.0_rp_ )
!  control%CQP_control%SBLS_control%print_level = 4

!  control%CQP_control%maxit = 3
!  control%puiseux = .TRUE.
!  control%puiseux = .FALSE.
!  control%series_order = 2
!  control%every_order = .FALSE.

   p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
   CALL L1QP_solve( p, data, control, info, C_stat, X_stat )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &          F6.1, ' status = ', I6 )" ) status, info%CQP_inform%iter,      &
                  info%obj, info%status
     ELSE
       WRITE( 6, "(I2, ': L1QP_solve exit status = ', I6 )") status, info%status
   END IF
   CALL L1QP_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%A%val, p%A%row, p%A%col )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C, X_stat, C_stat )
   DEALLOCATE( p%H%ptr, p%A%ptr )

!  stop
!111 continue
!  =====================================
!  basic test of various storage formats
!  =====================================

   WRITE( 6, "( /, ' basic tests of storage formats ', / )" )

   n = 3 ; m = 2 ; h_ne = 4 ; a_ne = 4
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( p%H%ptr( n + 1 ), p%A%ptr( m + 1 ) )
   ALLOCATE( X_stat( n ), C_stat( m ) )

   p%n = n ; p%m = m ; p%f = 0.96_rp_
   p%G = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_ /)
   p%C_l = (/ 1.0_rp_, 2.0_rp_ /)
   p%C_u = (/ 4.0_rp_, infty /)
   p%X_l = (/ - 1.0_rp_, - infty, - infty /)
   p%X_u = (/ 1.0_rp_, infty, 2.0_rp_ /)

!  DO data_storage_type = -3, -3
!  DO data_storage_type = -7, -7
   DO data_storage_type = -7, 0
     CALL L1QP_initialize( data, control, info )
     CALL WHICH_sls( control )
     control%infinity = infty
     control%restore_problem = 2
!    control%out = 6 ; control%print_level = 1
!    control%CQP_control%SBLS_control%print_level = 4
!    control%CQP_control%SBLS_control%SLS_control%print_level = 3
!    control%CQP_control%SBLS_control%SLS_control%print_level_solver = 2
!    control%CQP_control%SBLS_control%preconditioner = 3
!    control%CQP_control%SBLS_control%factorization = 2
!    control%CQP_control%SBLS_control%itref_max = 2
     p%new_problem_structure = .TRUE.
     IF ( data_storage_type == 0 ) THEN           ! sparse co-ordinate storage
       st = 'C'
       ALLOCATE( p%H%val( h_ne ), p%H%row( h_ne ), p%H%col( h_ne ) )
       ALLOCATE( p%A%val( a_ne ), p%A%row( a_ne ), p%A%col( a_ne ) )
       IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
       CALL SMT_put( p%H%type, 'COORDINATE', smt_stat )
       p%H%row = (/ 1, 2, 2, 3 /)
       p%H%col = (/ 1, 1, 2, 3 /) ; p%H%ne = h_ne
       IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
       CALL SMT_put( p%A%type, 'COORDINATE', smt_stat )
       p%A%row = (/ 1, 1, 2, 2 /)
       p%A%col = (/ 1, 2, 2, 3 /) ; p%A%ne = a_ne
     ELSE IF ( data_storage_type == - 1 ) THEN     ! sparse row-wise storage
       st = 'R'
       ALLOCATE( p%H%val( h_ne ), p%H%row( 0 ), p%H%col( h_ne ) )
       ALLOCATE( p%A%val( a_ne ), p%A%row( 0 ), p%A%col( a_ne ) )
       IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
       CALL SMT_put( p%H%type, 'SPARSE_BY_ROWS', smt_stat )
       p%H%col = (/ 1, 1, 2, 3 /)
       p%H%ptr = (/ 1, 2, 4, 5 /)
       IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
       CALL SMT_put( p%A%type, 'SPARSE_BY_ROWS', smt_stat )
       p%A%col = (/ 1, 2, 2, 3 /)
       p%A%ptr = (/ 1, 3, 5 /)
     ELSE IF ( data_storage_type == - 2 ) THEN      ! dense storage
       st = 'D'
       ALLOCATE( p%H%val(n*(n+1)/2), p%H%row(0), p%H%col(0))
       ALLOCATE( p%A%val(n*m), p%A%row(0), p%A%col(n*m) )
       IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
       CALL SMT_put( p%H%type, 'DENSE', smt_stat )
       IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
       CALL SMT_put( p%A%type, 'DENSE', smt_stat )
     ELSE IF ( data_storage_type == - 3 ) THEN      ! diagonal H, dense A
       st = 'G'
       ALLOCATE( p%H%val(n), p%H%row(0), p%H%col(n))
       ALLOCATE( p%A%val(n*m), p%A%row(0), p%A%col(n*m) )
       IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
       CALL SMT_put( p%H%type, 'DIAGONAL', smt_stat )
       IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
       CALL SMT_put( p%A%type, 'DENSE', smt_stat )
     ELSE IF ( data_storage_type == - 4 ) THEN      ! scaled identity H, dense A
       st = 'S'
       ALLOCATE( p%H%val(1), p%H%row(0), p%H%col(n))
       ALLOCATE( p%A%val(n*m), p%A%row(0), p%A%col(n*m) )
       IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
       CALL SMT_put( p%H%type, 'SCALED_IDENTITY', smt_stat )
       IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
       CALL SMT_put( p%A%type, 'DENSE', smt_stat )
     ELSE IF ( data_storage_type == - 5 ) THEN      ! identity H, dense A
       st = 'I'
       ALLOCATE( p%H%val(0), p%H%row(0), p%H%col(n))
       ALLOCATE( p%A%val(n*m), p%A%row(0), p%A%col(n*m) )
       IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
       CALL SMT_put( p%H%type, 'IDENTITY', smt_stat )
       IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
       CALL SMT_put( p%A%type, 'DENSE', smt_stat )
     ELSE IF ( data_storage_type == - 6 ) THEN      ! no H, dense A
       st = 'N'
!      ALLOCATE( p%H%val(0), p%H%row(0), p%H%col(n))
       ALLOCATE( p%A%val(n*m), p%A%row(0), p%A%col(n*m) )
       IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
       CALL SMT_put( p%H%type, 'NONE', smt_stat )
       IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
       CALL SMT_put( p%A%type, 'DENSE', smt_stat )
     ELSE IF ( data_storage_type == - 7 ) THEN      ! no H, dense A
       st = 'B'
!      ALLOCATE( p%H%val(0), p%H%row(0), p%H%col(n))
       ALLOCATE( p%A%val(n*m), p%A%row(0), p%A%col(n*m) )
       IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
       CALL SMT_put( p%H%type, 'LBFGS', smt_stat )
       IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
       CALL SMT_put( p%A%type, 'DENSE', smt_stat )
       CALL LMS_initialize( p%H_lm, LMS_control, LMS_inform )
       LMS_control%memory_length = 2
       LMS_control%method = 1
       CALL LMS_setup( n, p%H_lm, LMS_control, LMS_inform )
       ALLOCATE( S( p%n ), Y( p%n ) )
       DO i = 1, p%n + 2
         S = 1.0_rp_
         S( 1 ) = REAL( MOD( i, p%n ) + 1, KIND = rp_ )
         Y = S
         delta = 1.0_rp_ / S( 1 )
!         S = 0.0_rp_
!         S( MOD( i - 1, p%n ) + 1 ) = 1.0_rp_
!         Y = S
!         delta = REAL( MOD( i, 3 ) + 1, KIND = rp_ )
         CALL LMS_form( S, Y, delta, p%H_lm, LMS_control, LMS_inform )
       END DO
       DEALLOCATE( S, Y )
     END IF

!  test with new and existing data

     DO i = 1, 2
!    DO i = 1, 1
       IF ( data_storage_type == 0 ) THEN          ! sparse co-ordinate storage
         p%H%val = (/ 1.0_rp_, 1.0_rp_, 2.0_rp_, 3.0_rp_ /)
         p%A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
       ELSE IF ( data_storage_type == - 1 ) THEN    !  sparse row-wise storage
         p%H%val = (/ 1.0_rp_, 1.0_rp_, 2.0_rp_, 3.0_rp_ /)
         p%A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
       ELSE IF ( data_storage_type == - 2 ) THEN    !  dense storage
         p%H%val = (/ 1.0_rp_, 1.0_rp_, 2.0_rp_, 0.0_rp_, 0.0_rp_, 3.0_rp_ /)
         p%A%val = (/ 2.0_rp_, 1.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_, 1.0_rp_ /)
       ELSE IF ( data_storage_type == - 3 ) THEN    !  diagonal/dense storage
         p%H%val = (/ 1.0_rp_, 2.0_rp_, 3.0_rp_ /)
         p%A%val = (/ 2.0_rp_, 1.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_, 1.0_rp_ /)
       ELSE IF ( data_storage_type == - 4 ) THEN    ! scaled I/dense storage
         p%H%val( 1 ) = 2.0_rp_
         p%A%val = (/ 2.0_rp_, 1.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_, 1.0_rp_ /)
       ELSE IF ( data_storage_type == - 5 ) THEN    ! identity/dense storage
         p%A%val = (/ 2.0_rp_, 1.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_, 1.0_rp_ /)
       ELSE IF ( data_storage_type == - 6 ) THEN    ! none/dense storage
         p%A%val = (/ 2.0_rp_, 1.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_, 1.0_rp_ /)
       ELSE IF ( data_storage_type == - 7 ) THEN    ! LM/dense storage
         p%A%val = (/ 2.0_rp_, 1.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_, 1.0_rp_ /)
       END IF
       p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
       CALL L1QP_solve( p, data, control, info, C_stat, X_stat )

       IF ( info%status == 0 ) THEN
         WRITE( 6, "( A1,I1,':', I6,' iterations. Optimal objective value = ', &
     &            F6.1, ' status = ', I6 )" ) st, i, info%CQP_inform%iter,     &
                  info%obj, info%status
       ELSE
         WRITE( 6, "( A1, I1,': L1QP_solve exit status = ', I6 ) " )           &
           st, i, info%status
       END IF
!      STOP
     END DO
     CALL L1QP_terminate( data, control, info )
     IF ( ALLOCATED( p%H%row ) ) DEALLOCATE( p%H%row )
     IF ( ALLOCATED( p%H%col ) ) DEALLOCATE( p%H%col )
     IF ( ALLOCATED( p%H%val ) ) DEALLOCATE( p%H%val )
     DEALLOCATE( p%A%val, p%A%row, p%A%col )
     IF ( data_storage_type == - 7 )                                           &
       CALL LMS_terminate( p%H_lm, LMS_control, LMS_inform )
!    STOP
   END DO
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C, X_stat, C_stat )
   DEALLOCATE( p%H%ptr, p%A%ptr )
!stop
!  =============================
!  basic test of various options
!  =============================

   WRITE( 6, "( /, ' basic tests of options ', / )" )

   n = 2 ; m = 1 ; h_ne = 2 ; a_ne = 2
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( p%H%ptr( n + 1 ), p%A%ptr( m + 1 ) )
   ALLOCATE( X_stat( n ), C_stat( m ) )

   p%n = n ; p%m = m ; p%f = 0.05_rp_
   p%G = (/ 0.0_rp_, 0.0_rp_ /)
   p%C_l = (/ 1.0_rp_ /)
   p%C_u = (/ 1.0_rp_ /)
   p%X_l = (/ 0.0_rp_, 0.0_rp_ /)
   p%X_u = (/ 2.0_rp_, 3.0_rp_ /)

   p%new_problem_structure = .TRUE.
   ALLOCATE( p%H%val( h_ne ), p%H%row( 0 ), p%H%col( h_ne ) )
   ALLOCATE( p%A%val( a_ne ), p%A%row( 0 ), p%A%col( a_ne ) )
   IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
   CALL SMT_put( p%H%type, 'SPARSE_BY_ROWS', smt_stat )
   p%H%col = (/ 1, 2 /)
   p%H%ptr = (/ 1, 2, 3 /)
   IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
   CALL SMT_put( p%A%type, 'SPARSE_BY_ROWS', smt_stat )
   p%A%col = (/ 1, 2 /)
   p%A%ptr = (/ 1, 3 /)
   CALL L1QP_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
   control%restore_problem = 2
!    control%out = 6 ; control%print_level = 1
!    control%CQP_control%print_level = 5
!    control%CQP_control%FDC_control%print_level = 1
!    control%CQP_control%SBLS_control%print_level = 1
!    control%DQP_control%print_level = 1
!    control%DQP_control%SBLS_control%print_level = 1

!  test with new and existing data

   tests = 17
   DO i = 0, tests
     IF ( i == 0 ) THEN
       cycle
!      control%precon = 0
     ELSE IF ( i == 1 ) THEN
       cycle
!      control%precon = 1
     ELSE IF ( i == 2 ) THEN
       cycle
!      control%precon = 2
     ELSE IF ( i == 3 ) THEN
       cycle
!      control%precon = 3
     ELSE IF ( i == 4 ) THEN
       cycle
!      control%precon = 5
     ELSE IF ( i == 5 ) THEN
       control%CQP_control%SBLS_control%factorization = - 1
     ELSE IF ( i == 6 ) THEN
       control%CQP_control%SBLS_control%factorization = 1
     ELSE IF ( i == 7 ) THEN
       control%CQP_control%SBLS_control%max_col = 0
     ELSE IF ( i == 8 ) THEN
       control%CQP_control%SBLS_control%factorization = 2
!      control%precon = 0
     ELSE IF ( i == 9 ) THEN
       cycle
!      control%print_level = 2
!      control%precon = 1
     ELSE IF ( i == 10 ) THEN
       cycle
!      control%precon = 2
     ELSE IF ( i == 11 ) THEN
       cycle
!      control%precon = 3
     ELSE IF ( i == 12 ) THEN
       cycle
!      control%precon = 5
     ELSE IF ( i == 13 ) THEN
       cycle
     ELSE IF ( i == 14 ) THEN
       cycle
     ELSE IF ( i == 15 ) THEN
       control%CQP_control%feasol = .FALSE.
     ELSE IF ( i == 16 ) THEN
       X_stat = 0 ; C_stat = 0 ; X_stat( 1 ) = - 1
     ELSE IF ( i == 17 ) THEN
       X_stat = 0 ; C_stat = 0 ; C_stat( 1 ) = - 1
     END IF

     p%H%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%A%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
!    control%print_level = 4
     CALL L1QP_solve( p, data, control, info, C_stat, X_stat )
!    write(6,"('x=', 2ES12.4)") p%X
     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &                F6.1, ' status = ', I6 )" ) i, info%CQP_inform%iter,     &
                      info%obj, info%status
     ELSE
       WRITE( 6, "( I2, ': L1QP_solve exit status = ', I6 ) " ) i, info%status
     END IF
   END DO
   CALL L1QP_terminate( data, control, info )

!  case when there are no bounded variables

   p%X_l = (/ - infty, - infty /)
   p%X_u = (/ infty, infty /)
   p%new_problem_structure = .TRUE.
   IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
   CALL SMT_put( p%H%type, 'SPARSE_BY_ROWS', smt_stat )
   p%H%col = (/ 1, 2 /)
   p%H%ptr = (/ 1, 2, 3 /)
   IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
   CALL SMT_put( p%A%type, 'SPARSE_BY_ROWS', smt_stat )
   p%A%col = (/ 1, 2 /)
   p%A%ptr = (/ 1, 3 /)
   CALL L1QP_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
   control%restore_problem = 2
!  control%out = 6 ; control%print_level = 11
!  control%EQP_control%print_level = 21
!  control%print_level = 4
   DO i = tests + 1, tests + 1
     p%H%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%A%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
     CALL L1QP_solve( p, data, control, info, C_stat, X_stat )
!    write(6,"('x=', 2ES12.4)") p%X
     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &                F6.1, ' status = ', I6 )" ) i, info%CQP_inform%iter,     &
                      info%obj, info%status
     ELSE
       WRITE( 6, "( I2, ': L1QP_solve exit status = ', I6 ) " ) i, info%status
     END IF
   END DO
   CALL L1QP_terminate( data, control, info )

!  case when there are no free variables

   p%X_l = (/ 0.5_rp_, 0.5_rp_ /)
   p%X_u = (/ 0.5_rp_, 0.5_rp_ /)
   p%new_problem_structure = .TRUE.
   IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
   CALL SMT_put( p%H%type, 'SPARSE_BY_ROWS', smt_stat )
   p%H%col = (/ 1, 2 /)
   p%H%ptr = (/ 1, 2, 3 /)
   IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
   CALL SMT_put( p%A%type, 'SPARSE_BY_ROWS', smt_stat )
   p%A%col = (/ 1, 2 /)
   p%A%ptr = (/ 1, 3 /)
   CALL L1QP_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%CRO_control%error = 0
!  control%print_level = 4
   control%infinity = infty
   control%restore_problem = 2
   DO i = tests + 2, tests + 2
     p%H%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%A%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
!    control%print_level = 1
     CALL L1QP_solve( p, data, control, info, C_stat, X_stat )
!    write(6,"('x=', 2ES12.4)") p%X
     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &                F6.1, ' status = ', I6 )" ) i, info%CQP_inform%iter,     &
                      info%obj, info%status
!      write(6,*) info%obj
     ELSE
       WRITE( 6, "( I2, ': L1QP_solve exit status = ', I6 ) " ) i, info%status
     END IF
   END DO
   CALL L1QP_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%A%val, p%A%row, p%A%col )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C, X_stat, C_stat )
   DEALLOCATE( p%H%ptr, p%A%ptr )

!  ============================
!  full test of generic problem
!  ============================

   WRITE( 6, "( /, ' full test of generic problems ', / )" )

   n = 14 ; m = 17 ; h_ne = 21 ; a_ne = 46
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( p%H%ptr( n + 1 ), p%A%ptr( m + 1 ) )
   ALLOCATE( p%H%val( h_ne ), p%H%row( h_ne ), p%H%col( h_ne ) )
   ALLOCATE( p%A%val( a_ne ), p%A%row( a_ne ), p%A%col( a_ne ) )
   ALLOCATE( X_stat( n ), C_stat( m ) )
   p%new_problem_structure = .TRUE.
   IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
   CALL SMT_put( p%H%type, 'COORDINATE', smt_stat )
   IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
   CALL SMT_put( p%A%type, 'COORDINATE', smt_stat )
   p%n = n ; p%m = m ; p%H%ne = h_ne ; p%A%ne = a_ne
   p%f = 1.0_rp_
   p%G = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_, 0.0_rp_, 2.0_rp_, 0.0_rp_, 2.0_rp_,     &
            0.0_rp_, 2.0_rp_, 0.0_rp_, 0.0_rp_, 2.0_rp_, 0.0_rp_, 2.0_rp_ /)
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
   p%H%val = (/ 1.0_rp_, 1.0_rp_, 2.0_rp_, 2.0_rp_, 3.0_rp_, 3.0_rp_, 4.0_rp_, &
                4.0_rp_, 5.0_rp_, 5.0_rp_, 6.0_rp_, 6.0_rp_, 7.0_rp_, 7.0_rp_, &
                8.0_rp_, 9.0_rp_, 10.0_rp_, 11.0_rp_, 12.0_rp_, 13.0_rp_,      &
                14.0_rp_ /)
   p%H%row = (/ 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14,                 &
                8, 9, 10, 11, 12, 13, 14  /)
   p%H%col = (/ 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7,                      &
                8, 9, 10, 11, 12, 13, 14  /)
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

   CALL L1QP_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
   control%restore_problem = 1
   control%print_level = 101
   control%out = scratch_out
   control%error = scratch_out
!  control%out = 6
!  control%error = 6
   p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
   OPEN( UNIT = scratch_out, STATUS = 'SCRATCH' )
   CALL L1QP_solve( p, data, control, info, C_stat, X_stat )
   CLOSE( UNIT = scratch_out )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &                F6.1, ' status = ', I6 )" ) 1, info%CQP_inform%iter,     &
                      info%obj, info%status
   ELSE
     WRITE( 6, "( I2, ': L1QP_solve exit status = ', I6 ) " ) 1, info%status
   END IF
   CALL L1QP_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%A%val, p%A%row, p%A%col )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C, X_stat, C_stat )
   DEALLOCATE( p%H%ptr, p%A%ptr )

!  Second problem

   n = 14 ; m = 17 ; h_ne = 21 ; a_ne = 46
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( p%H%ptr( n + 1 ), p%A%ptr( m + 1 ) )
   ALLOCATE( p%H%val( h_ne ), p%H%row( h_ne ), p%H%col( h_ne ) )
   ALLOCATE( p%A%val( a_ne ), p%A%row( a_ne ), p%A%col( a_ne ) )
   ALLOCATE( X_stat( n ), C_stat( m ) )
   p%new_problem_structure = .TRUE.
   IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
   CALL SMT_put( p%H%type, 'COORDINATE', smt_stat )
   IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
   CALL SMT_put( p%A%type, 'COORDINATE', smt_stat )
   p%n = n ; p%m = m ; p%H%ne = h_ne ; p%A%ne = a_ne
   p%f = 1.0_rp_
   p%G = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_, 0.0_rp_, 2.0_rp_, 0.0_rp_, 2.0_rp_,     &
            0.0_rp_, 2.0_rp_, 0.0_rp_, 0.0_rp_, 2.0_rp_, 0.0_rp_, 2.0_rp_ /)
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
   p%H%val = (/ 1.0_rp_, 1.0_rp_, 2.0_rp_, 2.0_rp_, 3.0_rp_, 3.0_rp_, 4.0_rp_, &
                4.0_rp_, 5.0_rp_, 5.0_rp_, 6.0_rp_, 6.0_rp_, 7.0_rp_, 7.0_rp_, &
                8.0_rp_, 9.0_rp_, 10.0_rp_, 11.0_rp_, 12.0_rp_, 13.0_rp_,      &
                14.0_rp_ /)
   p%H%row = (/ 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14,                 &
                8, 9, 10, 11, 12, 13, 14  /)
   p%H%col = (/ 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7,                      &
                8, 9, 10, 11, 12, 13, 14  /)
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

   CALL L1QP_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
   control%restore_problem = 0
   control%treat_zero_bounds_as_general = .TRUE.
   p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
   CALL L1QP_solve( p, data, control, info, C_stat, X_stat )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &                F6.1, ' status = ', I6 )" ) 2, info%CQP_inform%iter,     &
                      info%obj, info%status
   ELSE
     WRITE( 6, "( I2, ': L1QP_solve exit status = ', I6 ) " ) 2, info%status
   END IF
   CALL L1QP_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%A%val, p%A%row, p%A%col )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C, X_stat, C_stat )
   DEALLOCATE( p%H%ptr, p%A%ptr )

!  Third problem

   n = 14 ; m = 17 ; h_ne = 21 ; a_ne = 46
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( p%H%ptr( n + 1 ), p%A%ptr( m + 1 ) )
   ALLOCATE( p%H%val( h_ne ), p%H%row( h_ne ), p%H%col( h_ne ) )
   ALLOCATE( p%A%val( a_ne ), p%A%row( a_ne ), p%A%col( a_ne ) )
   ALLOCATE( X_stat( n ), C_stat( m ) )
   p%new_problem_structure = .TRUE.
   IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
   CALL SMT_put( p%H%type, 'COORDINATE', smt_stat )
   IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
   CALL SMT_put( p%A%type, 'COORDINATE', smt_stat )
   p%n = n ; p%m = m ; p%H%ne = h_ne ; p%A%ne = a_ne
   p%f = 1.0_rp_
   p%G = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_, 0.0_rp_, 2.0_rp_, 0.0_rp_, 2.0_rp_,     &
            0.0_rp_, 2.0_rp_, 0.0_rp_, 0.0_rp_, 2.0_rp_, 0.0_rp_, 2.0_rp_ /)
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
   p%H%val = (/ 1.0_rp_, 1.0_rp_, 2.0_rp_, 2.0_rp_, 3.0_rp_, 3.0_rp_, 4.0_rp_, &
                4.0_rp_, 5.0_rp_, 5.0_rp_, 6.0_rp_, 6.0_rp_, 7.0_rp_, 7.0_rp_, &
                8.0_rp_, 9.0_rp_, 10.0_rp_, 11.0_rp_, 12.0_rp_, 13.0_rp_,      &
                14.0_rp_ /)
   p%H%row = (/ 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14,                 &
                8, 9, 10, 11, 12, 13, 14  /)
   p%H%col = (/ 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7,                      &
                8, 9, 10, 11, 12, 13, 14  /)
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

   CALL L1QP_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
   control%restore_problem = 0
   control%treat_zero_bounds_as_general = .TRUE.
   p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
   X_stat = 0 ; C_stat = 0
   X_stat( 2 ) = - 1 ; X_stat( 9 ) = - 1
   C_stat( 8 ) = - 1 ; C_stat( 9 ) = - 1
!  C_stat( 10 ) = 1 ; C_stat( 11 ) = 1
!  C_stat( 12 ) = 1 ; C_stat( 13 ) = 1
!  C_stat( 14 ) = 1 ; C_stat( 15 ) = 1
!  C_stat( 16 ) = 1 ; C_stat( 17 ) = 1
   CALL L1QP_solve( p, data, control, info, C_stat, X_stat )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &                F6.1, ' status = ', I6 )" ) 3, info%CQP_inform%iter,     &
                      info%obj, info%status
   ELSE
     WRITE( 6, "( I2, ': L1QP_solve exit status = ', I6 ) " ) 3, info%status
   END IF
   CALL L1QP_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%A%val, p%A%row, p%A%col )
   DEALLOCATE( p%A%type, p%H%type )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C, X_stat, C_stat )
   DEALLOCATE( p%H%ptr, p%A%ptr )

!  Fourth and Fifth problems

!77 continue
   n = 14 ; m = 10 ; h_ne = 21 ; a_ne = 32
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( p%H%ptr( n + 1 ), p%A%ptr( m + 1 ) )
   ALLOCATE( p%H%val( h_ne ), p%H%row( h_ne ), p%H%col( h_ne ) )
   ALLOCATE( p%A%val( a_ne ), p%A%row( a_ne ), p%A%col( a_ne ) )
   ALLOCATE( X_stat( n ), C_stat( m ) )
   p%new_problem_structure = .TRUE.
   IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
   CALL SMT_put( p%H%type, 'COORDINATE', smt_stat )
   IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
   CALL SMT_put( p%A%type, 'COORDINATE', smt_stat )
   p%n = n ; p%m = m ; p%H%ne = h_ne ; p%A%ne = a_ne
   p%f = 1.0_rp_
   p%G = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_, 0.0_rp_, 2.0_rp_, 0.0_rp_, 2.0_rp_,     &
            0.0_rp_, 2.0_rp_, 0.0_rp_, 0.0_rp_, 2.0_rp_, 0.0_rp_, 2.0_rp_ /)
   p%X_l = (/ - infty, - infty, - infty, - infty, - infty, - infty, - infty,   &
              - infty, - infty, - infty, - infty, - infty, - infty, - infty  /)
   p%X_u = - p%X_l
   p%H%val = (/ 1.0_rp_, 1.0_rp_, 2.0_rp_, 2.0_rp_, 3.0_rp_, 3.0_rp_, 4.0_rp_, &
                4.0_rp_, 5.0_rp_, 5.0_rp_, 6.0_rp_, 6.0_rp_, 7.0_rp_, 7.0_rp_, &
                8.0_rp_, 9.0_rp_, 10.0_rp_, 11.0_rp_, 12.0_rp_, 13.0_rp_,      &
                14.0_rp_ /)
   p%H%row = (/ 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14,                 &
                8, 9, 10, 11, 12, 13, 14  /)
   p%H%col = (/ 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7,                      &
                8, 9, 10, 11, 12, 13, 14  /)
   p%A%val = (/ 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                   &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,          &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                   &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                   &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,          &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
   p%A%row = (/ 1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 5, 5, 5,                &
                6, 6, 6, 7, 7, 8, 8, 8, 8, 8, 8, 9, 9, 10, 10, 10  /)
   p%A%col = (/ 1, 3, 5, 1, 2, 1, 2, 3, 4, 5, 6, 5, 6, 2, 4, 5,                &
                8, 10, 12, 8, 9, 8, 9, 10, 11, 12, 13, 12, 13, 9, 11, 12 /)
   p%C_l = 0.0_rp_
   DO i = 1, p%A%ne
     p%C_l( p%A%row( i ) ) = p%C_l( p%A%row( i ) ) + p%A%val( i )
   END DO
   p%C_u = p%C_l

   CALL L1QP_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
   control%restore_problem = 0
   control%treat_zero_bounds_as_general = .TRUE.
!  control%out = 6 ; control%print_level = 1
!  control%CQP_control%print_level = 5
!  control%CQP_control%FDC_control%print_level = 1
!  control%CQP_control%SBLS_control%print_level = 1
   p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
   X_stat = 0 ; C_stat = 0
   X_stat( 2 ) = - 1 ; X_stat( 9 ) = - 1
   C_stat( 8 ) = - 1 ; C_stat( 9 ) = - 1
   CALL L1QP_solve( p, data, control, info, C_stat, X_stat )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &                F6.1, ' status = ', I6 )" ) 4, info%CQP_inform%iter,     &
                      info%obj, info%status
   ELSE
     WRITE( 6, "( I2, ': L1QP_solve exit status = ', I6 ) " ) 4, info%status
   END IF

!  control%out = 6 ; control%print_level = 1
!  control%EQP_control%print_level = 2

   p%X_l( 1 ) = 1.0_rp_ ; p%X_u( 1 ) =  p%X_l( 1 )
   p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
   X_stat = 0 ; C_stat = 0
   X_stat( 2 ) = - 1 ; X_stat( 9 ) = - 1
   C_stat( 8 ) = - 1 ; C_stat( 9 ) = - 1
   CALL L1QP_solve( p, data, control, info, C_stat, X_stat )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &                F6.1, ' status = ', I6 )" ) 5, info%CQP_inform%iter,     &
                      info%obj, info%status
   ELSE
     WRITE( 6, "( I2, ': L1QP_solve exit status = ', I6 ) " ) 5, info%status
   END IF

   CALL L1QP_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%A%val, p%A%row, p%A%col )
   DEALLOCATE( p%A%type, p%H%type )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C, X_stat, C_stat )
   DEALLOCATE( p%H%ptr, p%A%ptr )

!  ===============================================================
!  check that CQP's pounce gives the exact solution of the problem
!  minimize 1/2||x - e||^2 s.t. x_1 + x_2 <= 1 and x_3 <= 0, whose
!  solution is x = (1/2,1/2,0), y = -1/2 and z = (0,0,-1)
!  ===============================================================

   WRITE( 6, "( /, ' pounce test ', / )" )
   n = 3 ; m = 1
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ), p%C( m ), p%C_l( m ),          &
             p%C_u( m ), p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( X_stat( n ), C_stat( m ) )
   p%new_problem_structure = .TRUE.
   p%n = n ; p%m = m ; p%f = 0.0_rp_ ; p%G = - 1.0_rp_
   p%X_l = - infty ; p%X_u = (/ infty, infty, 0.0_rp_ /)
   p%C_l = - infty ; p%C_u = 1.0_rp_
   p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
   CALL SMT_put( p%H%type, 'COORDINATE', smt_stat ) ; p%H%ne = n
   ALLOCATE( p%H%row( n ), p%H%col( n ), p%H%val( n ) )
   p%H%row = (/ 1, 2, 3 /) ; p%H%col = (/ 1, 2, 3 /) ; p%H%val = 1.0_rp_
   CALL SMT_put( p%A%type, 'COORDINATE', smt_stat ) ; p%A%ne = 2
   ALLOCATE( p%A%row( 2 ), p%A%col( 2 ), p%A%val( 2 ) )
   p%A%row = (/ 1, 1 /) ; p%A%col = (/ 1, 2 /) ; p%A%val = 1.0_rp_
   CALL L1QP_initialize( data, control, info )
   control%infinity = infty

!  use LAPACK solvers, as CQP cannot use some of the external ones

   control%CQP_control%SBLS_control%symmetric_linear_solver = 'sytr '
   control%CQP_control%SBLS_control%definite_linear_solver = 'potr '
   control%CQP_control%SBLS_pounce_control%symmetric_linear_solver = 'sytr '
   control%CQP_control%SBLS_pounce_control%definite_linear_solver = 'potr '
   CALL L1QP_solve( p, data, control, info, C_stat, X_stat )
   IF ( info%status == GALAHAD_ok ) THEN
     err = MAX( MAXVAL( ABS( p%X - (/ 0.5_rp_, 0.5_rp_, 0.0_rp_ /) ) ),        &
                ABS( p%Y( 1 ) + 0.5_rp_ ),                                     &
                MAXVAL( ABS( p%Z - (/ 0.0_rp_, 0.0_rp_, - 1.0_rp_ /) ) ) )
     IF ( err > EPSILON( 1.0_rp_ ) ** 0.75 ) THEN
       WRITE( 6, "( ' pounce test: solution error = ', ES8.1, ' FAILED' )" ) err
       STOP 1
     END IF
     WRITE( 6, "( ' pounce test: solution correct' )" )
   ELSE
     WRITE( 6, "( ' pounce test: L1QP_solve exit status = ', I0, ' FAILED' )" )&
       info%status
     STOP 1
   END IF
   CALL L1QP_terminate( data, control, info )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C, p%C_l, p%C_u, p%X, p%Y, p%Z,            &
               X_stat, C_stat )
   DEALLOCATE( p%H%row, p%H%col, p%H%val, p%H%type )
   DEALLOCATE( p%A%row, p%A%col, p%A%val, p%A%type )


!  ==================================================================
!  check that an LP solved with refinement (for which CQP is given a
!  diagonal Hessian, and does not pounce) runs to completion: minimize
!  - x_1 - x_2 - x_3 s.t. x_1 + x_2 <= 1, x >= 0 and x_3 <= 0
!  ==================================================================

   WRITE( 6, "( /, ' LP refinement test ', / )" )
   n = 3 ; m = 1
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ), p%C( m ), p%C_l( m ),          &
             p%C_u( m ), p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( X_stat( n ), C_stat( m ) )
   p%new_problem_structure = .TRUE.
   p%n = n ; p%m = m ; p%f = 0.0_rp_ ; p%G = - 1.0_rp_
   p%X_l = 0.0_rp_ ; p%X_u = (/ infty, infty, 0.0_rp_ /)
   p%C_l = - infty ; p%C_u = 1.0_rp_
   p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
   CALL SMT_put( p%H%type, 'ZERO', smt_stat )
   CALL SMT_put( p%A%type, 'COORDINATE', smt_stat ) ; p%A%ne = 2
   ALLOCATE( p%A%row( 2 ), p%A%col( 2 ), p%A%val( 2 ) )
   p%A%row = (/ 1, 1 /) ; p%A%col = (/ 1, 2 /) ; p%A%val = 1.0_rp_
   CALL L1QP_initialize( data, control, info )
   control%infinity = infty ; control%refine = .TRUE.
   control%CQP_control%SBLS_control%symmetric_linear_solver = 'sytr '
   control%CQP_control%SBLS_control%definite_linear_solver = 'potr '
   control%DQP_control%symmetric_linear_solver = 'sytr '
   control%DQP_control%definite_linear_solver = 'potr '
   CALL L1QP_solve( p, data, control, info, C_stat, X_stat )
   IF ( info%status == GALAHAD_ok ) THEN
     WRITE( 6, "( ' LP refinement test: solved' )" )
   ELSE
     WRITE( 6, "( ' LP refinement test: L1QP_solve exit status = ', I0,       &
    &             ' FAILED' )" ) info%status
     STOP 1
   END IF
   CALL L1QP_terminate( data, control, info )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C, p%C_l, p%C_u, p%X, p%Y, p%Z,            &
               X_stat, C_stat )
   DEALLOCATE( p%A%row, p%A%col, p%A%val, p%A%type, p%H%type )
   IF ( ALLOCATED( p%H%val ) ) DEALLOCATE( p%H%val )

!  ===================================================================
!  tests of problems with a zero or singular Hessian: minimize
!  - x_1 - x_2 / 10 - x_3 (+ x_1^2 / 2) s.t. x_1 + x_2 <= 1, x >= 0
!  and x_3 <= 0 (x_3 <= 1). CQP pounces on these problems, so their
!  solutions should be exact
!  ===================================================================

   WRITE( 6, "( /, ' zero and singular Hessian tests ', / )" )
   n = 3 ; m = 1
   DO i = 1, 1
     ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ), p%C( m ), p%C_l( m ),        &
               p%C_u( m ), p%X( n ), p%Y( m ), p%Z( n ) )
     ALLOCATE( X_stat( n ), C_stat( m ) )
     p%new_problem_structure = .TRUE.
     p%n = n ; p%m = m ; p%f = 0.0_rp_
     p%G = (/ - 1.0_rp_, - 0.1_rp_, - 1.0_rp_ /)
     p%X_l = 0.0_rp_ ; p%C_l = - infty ; p%C_u = 1.0_rp_
     p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
     CALL SMT_put( p%A%type, 'COORDINATE', smt_stat ) ; p%A%ne = 2
     ALLOCATE( p%A%row( 2 ), p%A%col( 2 ), p%A%val( 2 ) )
     p%A%row = (/ 1, 1 /) ; p%A%col = (/ 1, 2 /) ; p%A%val = 1.0_rp_
     IF ( ALLOCATED( p%H%row ) ) DEALLOCATE( p%H%row )
     IF ( ALLOCATED( p%H%col ) ) DEALLOCATE( p%H%col )
     IF ( ALLOCATED( p%H%ptr ) ) DEALLOCATE( p%H%ptr )
     IF ( ALLOCATED( p%H%val ) ) DEALLOCATE( p%H%val )
     CALL SMT_put( p%H%type, 'COORDINATE', smt_stat )
     IF ( i == 1 ) THEN

!  an LP, with a Hessian with no entries; the solution is x = (1,0,0)

       p%H%ne = 0
       ALLOCATE( p%H%row( 0 ), p%H%col( 0 ), p%H%val( 0 ) )
       p%X_u = (/ infty, infty, 0.0_rp_ /)
       f_sol = - 1.0_rp_
     ELSE

!  a QP with positive semi-definite Hessian diag(1,0,0); the solution is
!  x = (9/10,1/10,1)

       p%H%ne = 1
       ALLOCATE( p%H%row( 1 ), p%H%col( 1 ), p%H%val( 1 ) )
       p%H%row = 1 ; p%H%col = 1 ; p%H%val = 1.0_rp_
       p%X_u = (/ infty, infty, 1.0_rp_ /)
       f_sol = - 1.505_rp_
     END IF
     CALL L1QP_initialize( data, control, info )
     control%infinity = infty
     control%CQP_control%SBLS_control%symmetric_linear_solver = 'sytr '
     control%CQP_control%SBLS_control%definite_linear_solver = 'potr '
     control%DQP_control%symmetric_linear_solver = 'sytr '
     control%DQP_control%definite_linear_solver = 'potr '

!  refine the solution of the LP; the user's Hessian must be unchanged

     control%refine = .TRUE.
     CALL L1QP_solve( p, data, control, info, C_stat, X_stat )
     f = DOT_PRODUCT( p%G, p%X ) + 0.5_rp_ * SUM( p%H%val( : p%H%ne ) )     &
           * p%X( 1 ) ** 2
     IF ( info%status /= GALAHAD_ok ) THEN
       WRITE( 6, "( ' case ', I0, ': L1QP_solve exit status = ', I0,          &
      &             ' FAILED' )" ) i, info%status
       STOP 1
     ELSE IF ( ABS( f - f_sol ) > EPSILON( 1.0_rp_ ) ** 0.75 ) THEN
       WRITE( 6, "( ' case ', I0, ': objective error = ', ES8.1,              &
      &             ' FAILED' )" ) i, ABS( f - f_sol )
       STOP 1
     ELSE IF ( SMT_get( p%H%type ) /= 'COORDINATE' .OR. p%H%ne /= 0 ) THEN
       WRITE( 6, "( ' case ', I0, ': Hessian not restored FAILED' )" ) i
       STOP 1
     ELSE
       WRITE( 6, "( ' case ', I0, ': solution correct' )" ) i
     END IF
     CALL L1QP_terminate( data, control, info )
     DEALLOCATE( p%G, p%X_l, p%X_u, p%C, p%C_l, p%C_u, p%X, p%Y, p%Z,          &
                 X_stat, C_stat )
     DEALLOCATE( p%H%row, p%H%col, p%H%val, p%H%type )
     DEALLOCATE( p%A%row, p%A%col, p%A%val, p%A%type )
   END DO


!  ======================================================================
!  check that the refinement is abandoned if DQP fails. The first of the
!  random LPs below (with its inactive constraints bounded on one side
!  only) is solved as an l_1 penalty problem, and DQP is only allowed a
!  single iteration for each perturbed problem, so the solution found
!  before the refinement must be returned, with a warning, and with
!  statuses that match it
!  ======================================================================

   WRITE( 6, "( /, ' failed refinement test ', / )" )
   lp_seed = 12345 ; n = 20 ; m = n / 2
   CALL LP_planted( p, n, m, lp_seed, lp_f_sol )
   DO i = 1, m
     IF ( p%C_l( i ) < p%C_u( i ) .AND. p%C_u( i ) < infty )                  &
       p%C_u( i ) = infty
   END DO
   a_ne_save = p%A%ne
   ALLOCATE( A_row( a_ne_save ), A_col( a_ne_save ), A_val( a_ne_save ),      &
             C_l( m ), C_u( m ), X_l( n ), X_u( n ), X_stat( n ), C_stat( m ) )
   A_row = p%A%row( : a_ne_save ) ; A_col = p%A%col( : a_ne_save )
   A_val = p%A%val( : a_ne_save )
   C_l = p%C_l( : m ) ; C_u = p%C_u( : m )
   X_l = p%X_l( : n ) ; X_u = p%X_u( : n )
   CALL L1QP_initialize( data, control, info )
   control%infinity = infty
   control%rho = 10.0_rp_
   control%refine = .TRUE.
   control%DLP_control%maxit = 1
   control%CQP_control%SBLS_control%symmetric_linear_solver = 'sytr '
   control%CQP_control%SBLS_control%definite_linear_solver = 'potr '
   control%DLP_control%symmetric_linear_solver = 'sytr '
   control%DLP_control%definite_linear_solver = 'potr '
   CALL L1QP_solve( p, data, control, info, C_stat, X_stat )

!  compute the violation of the constraints and bounds, using a copy of
!  the data (L1QP may change the storage of A)

   p%C( : m ) = 0.0_rp_
   DO l = 1, a_ne_save
     p%C( A_row( l ) ) = p%C( A_row( l ) ) + A_val( l ) * p%X( A_col( l ) )
   END DO
   viol = MAX( 0.0_rp_, MAXVAL( C_l - p%C( : m ) ),                           &
               MAXVAL( p%C( : m ) - C_u ), MAXVAL( X_l - p%X( : n ) ),        &
               MAXVAL( p%X( : n ) - X_u ) )

!  count the variables and constraints whose returned status does not match
!  the returned solution, i.e., that are said to be on a bound but are not

   n_wrong = 0
   DO i = 1, n
     IF ( X_stat( i ) < 0 ) THEN
       IF ( ABS( p%X( i ) - X_l( i ) ) > control%stop_abs_p )                 &
         n_wrong = n_wrong + 1
     ELSE IF ( X_stat( i ) > 0 ) THEN
       IF ( ABS( p%X( i ) - X_u( i ) ) > control%stop_abs_p )                 &
         n_wrong = n_wrong + 1
     END IF
   END DO
   DO i = 1, m
     IF ( C_stat( i ) < 0 ) THEN
       IF ( ABS( p%C( i ) - C_l( i ) ) > control%stop_abs_p )                 &
         n_wrong = n_wrong + 1
     ELSE IF ( C_stat( i ) > 0 ) THEN
       IF ( ABS( p%C( i ) - C_u( i ) ) > control%stop_abs_p )                 &
         n_wrong = n_wrong + 1
     END IF
   END DO
   IF ( info%status /= GALAHAD_warning_inaccurate_solution ) THEN
     WRITE( 6, "( ' failed refinement test: L1QP_solve exit status = ', I0,   &
    &             ' FAILED' )" ) info%status
     STOP 1
   ELSE IF ( viol > control%stop_abs_p ) THEN
     WRITE( 6, "( ' failed refinement test: infeasible solution,',            &
    &             ' violation = ', ES8.1, ' FAILED' )" ) viol
     STOP 1
   ELSE IF ( n_wrong > 0 ) THEN
     WRITE( 6, "( ' failed refinement test: ', I0, ' statuses do not',       &
    &             ' match the solution FAILED' )" ) n_wrong
     STOP 1
   ELSE
     WRITE( 6, "( ' failed refinement test: feasible solution' )" )
   END IF
   CALL L1QP_terminate( data, control, info )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C, p%C_l, p%C_u, p%X, p%Y, p%Z,            &
               X_stat, C_stat, A_row, A_col, A_val, C_l, C_u, X_l, X_u )
   DEALLOCATE( p%A%row, p%A%col, p%A%val, p%A%type, p%H%type )
   IF ( ALLOCATED( p%A%ptr ) ) DEALLOCATE( p%A%ptr )

!  ======================================================================
!  random LPs with known solutions, solved with refinement, many of which
!  are degenerate, so that their perturbed solutions have constraints or
!  bounds on their bounds but not in the active set
!  ======================================================================

   WRITE( 6, "( /, ' random LP tests ', / )" )
   lp_errors = 0 ; lp_seed = 12345
   DO lp_trial = 1, 6
     n = 10 * ( 1 + ( lp_trial + 2 ) / 3 ) ; m = n / 2
     CALL LP_planted( p, n, m, lp_seed, lp_f_sol )
     ALLOCATE( X_stat( n ), C_stat( m ) )
     CALL L1QP_initialize( data, control, info )
     control%refine = .TRUE.
     control%CQP_control%SBLS_control%symmetric_linear_solver = 'sytr '
     control%CQP_control%SBLS_control%definite_linear_solver = 'potr '
     control%DLP_control%symmetric_linear_solver = 'sytr '
     control%DLP_control%definite_linear_solver = 'potr '
     control%infinity = infty
     CALL L1QP_solve( p, data, control, info, C_stat, X_stat )
     lp_f = DOT_PRODUCT( p%G( : n ), p%X( : n ) )
     IF ( info%status /= GALAHAD_ok ) THEN
       lp_errors = lp_errors + 1
       WRITE( 6, "( ' LP ', I0, ': L1QP_solve exit status = ', I0,         &
      &             ' FAILED' )" ) lp_trial, info%status
     ELSE IF ( ABS( lp_f - lp_f_sol ) > EPSILON( 1.0_rp_ ) ** 0.75 *          &
               MAX( 1.0_rp_, ABS( lp_f_sol ) ) ) THEN
       lp_errors = lp_errors + 1
       WRITE( 6, "( ' LP ', I0, ': objective error = ', ES8.1, ' FAILED' )" )  &
         lp_trial, ABS( lp_f - lp_f_sol )
     ELSE
       WRITE( 6, "( ' LP ', I0, ': solution correct' )" ) lp_trial
     END IF
     CALL L1QP_terminate( data, control, info )
     DEALLOCATE( p%G, p%X_l, p%X_u, p%C, p%C_l, p%C_u, p%X, p%Y, p%Z,          &
                 X_stat, C_stat )
     DEALLOCATE( p%A%row, p%A%col, p%A%val, p%A%type, p%H%type )
   END DO
   IF ( lp_errors > 0 ) THEN
     WRITE( 6, "( /, 1X, I0, ' random LP tests failed' )" ) lp_errors
     STOP 1
   END IF

!  ======================================================================
!  check that the bounds of constraints bounded on both sides are restored
!  after solving an l_1 penalty problem, and that the refinement uses them.
!  For minimize 2 x_1 + x_2 + 2 x_3 subject to 1 <= x_1 + x_2 <= 2,
!  1 <= x_2 + x_3 <= 3 and 0 <= x <= 10, the solution is ( 0, 1, 0 ) for
!  any penalty parameter rho > 2
!  ======================================================================

   WRITE( 6, "( /, ' penalty range constraint tests ', / )" )
   n = 3 ; m = 2
   DO i = 0, 1
     ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ), p%C( m ), p%C_l( m ),        &
               p%C_u( m ), p%X( n ), p%Y( m ), p%Z( n ), X_stat( n ),         &
               C_stat( m ) )
     p%new_problem_structure = .TRUE.
     p%n = n ; p%m = m ; p%f = 0.0_rp_
     p%G = (/ 2.0_rp_, 1.0_rp_, 2.0_rp_ /)
     p%X_l = 0.0_rp_ ; p%X_u = 10.0_rp_
     p%C_l = (/ 1.0_rp_, 1.0_rp_ /) ; p%C_u = (/ 2.0_rp_, 3.0_rp_ /)
     p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
     CALL SMT_put( p%A%type, 'COORDINATE', smt_stat ) ; p%A%ne = 4
     ALLOCATE( p%A%row( 4 ), p%A%col( 4 ), p%A%val( 4 ) )
     p%A%row = (/ 1, 1, 2, 2 /) ; p%A%col = (/ 1, 2, 2, 3 /)
     p%A%val = 1.0_rp_
     CALL SMT_put( p%H%type, 'ZERO', smt_stat )
     CALL L1QP_initialize( data, control, info )
     control%infinity = infty
     control%rho = 10.0_rp_
     control%refine = i == 1
     control%CQP_control%SBLS_control%symmetric_linear_solver = 'sytr '
     control%CQP_control%SBLS_control%definite_linear_solver = 'potr '
     control%DLP_control%symmetric_linear_solver = 'sytr '
     control%DLP_control%definite_linear_solver = 'potr '
     CALL L1QP_solve( p, data, control, info, C_stat, X_stat )
     IF ( info%status /= GALAHAD_ok ) THEN
       WRITE( 6, "( ' refine = ', L1, ': L1QP_solve exit status = ', I0,      &
      &             ' FAILED' )" ) control%refine, info%status
       STOP 1
     ELSE IF ( ANY( p%C_l( : m ) /= (/ 1.0_rp_, 1.0_rp_ /) ) .OR.             &
               ANY( p%C_u( : m ) /= (/ 2.0_rp_, 3.0_rp_ /) ) ) THEN
       WRITE( 6, "( ' refine = ', L1, ': constraint bounds not restored,',    &
      &             ' c_l = ', 2ES9.1, ' c_u = ', 2ES9.1, ' FAILED' )" )       &
         control%refine, p%C_l( : m ), p%C_u( : m )
       STOP 1
     ELSE IF ( MAXVAL( ABS( p%X( : n ) - (/ 0.0_rp_, 1.0_rp_, 0.0_rp_ /) ) )  &
               > SQRT( EPSILON( 1.0_rp_ ) ) ) THEN
       WRITE( 6, "( ' refine = ', L1, ': wrong solution x = ', 3ES12.4,       &
      &             ' FAILED' )" ) control%refine, p%X( : n )
       STOP 1
     ELSE
       WRITE( 6, "( ' refine = ', L1, ': solution correct' )" ) control%refine
     END IF
     CALL L1QP_terminate( data, control, info )
     DEALLOCATE( p%G, p%X_l, p%X_u, p%C, p%C_l, p%C_u, p%X, p%Y, p%Z,          &
                 X_stat, C_stat )
     DEALLOCATE( p%A%row, p%A%col, p%A%val, p%A%type, p%H%type )
     IF ( ALLOCATED( p%A%ptr ) ) DEALLOCATE( p%A%ptr )
   END DO

   CALL RESOLVE_TESTS( )
   CALL FORMAT_TESTS( )
   CALL COUNT_TESTS( )
   CALL REFINE_TESTS( )
   CALL CONSTRAINT_VALUE_TESTS( )
   WRITE( 6, "( /, ' tests completed' )" )

!  check that the specification file sets converted-sif-file-name and
!  converted-qplib-file-name

   BLOCK
     TYPE ( L1QP_data_type ), SAVE :: sdata
     TYPE ( L1QP_control_type ), SAVE :: control
     TYPE ( L1QP_inform_type ), SAVE :: inform
     INTEGER ( KIND = ip_ ) :: spec_unit
     CALL L1QP_initialize( sdata, control, inform )
     OPEN( NEWUNIT = spec_unit, STATUS = 'SCRATCH' )
     WRITE( spec_unit, "( 'BEGIN L1QP SPECIFICATIONS' )" )
     WRITE( spec_unit, "( '  converted-sif-file-name  CONV.SIF' )" )
     WRITE( spec_unit, "( '  converted-qplib-file-name  CONV.qplib' )" )
     WRITE( spec_unit, "( 'END L1QP SPECIFICATIONS' )" )
     REWIND( spec_unit )
     CALL L1QP_read_specfile( control, spec_unit )
     CLOSE( spec_unit )
     IF ( control%converted_sif_file_name /= 'CONV.SIF' .OR.                   &
          control%converted_qplib_file_name /= 'CONV.qplib' ) THEN
       WRITE( 6, "( ' L1QP specification file test FAILED' )" )
       STOP 1
     END IF
     CALL L1QP_terminate( sdata, control, inform )
     WRITE( 6, "( ' L1QP specification file test passed' )" )
   END BLOCK

   CONTAINS

!  generate a random LP, minimize g^T x s.t. c_l <= A x <= c_u and
!  x_l <= x <= x_u, with a known solution x_s, multipliers y_s and dual
!  variables z_s, and optimal value f_s = g^T x_s; about 30% of the variables
!  are free, 40% on a bound and 30% strictly between them, and about 15% of
!  the constraints are equations, 50% active inequalities and 35% inactive

     SUBROUTINE LP_planted( p, n, m, seed, f_s )
     TYPE ( QPT_problem_type ), INTENT( INOUT ) :: p
     INTEGER ( KIND = ip_ ), INTENT( IN ) :: n, m
     INTEGER ( KIND = i8_ ), INTENT( INOUT ) :: seed
     REAL ( KIND = rp_ ), INTENT( OUT ) :: f_s
     INTEGER ( KIND = ip_ ) :: i, j, k, l, nnzr, s
     REAL ( KIND = rp_ ) :: r
     INTEGER ( KIND = ip_ ), DIMENSION( MIN( n, 5 ) ) :: cols
     REAL ( KIND = rp_ ), DIMENSION( n ) :: x_s, z_s
     REAL ( KIND = rp_ ), DIMENSION( m ) :: y_s, c_s
     nnzr = MIN( n, 5_ip_ )
     p%n = n ; p%m = m ; p%f = 0.0_rp_ ; p%new_problem_structure = .TRUE.
     ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ), p%C( m ), p%C_l( m ),        &
               p%C_u( m ), p%X( n ), p%Y( m ), p%Z( n ) )
     ALLOCATE( p%A%row( m * nnzr ), p%A%col( m * nnzr ), p%A%val( m * nnzr ) )
     l = 0
     DO i = 1, m
       k = 0
       DO WHILE ( k < nnzr )
         j = MIN( n, 1 + INT( uniform( seed ) * n, ip_ ) )
         IF ( ANY( cols( : k ) == j ) ) CYCLE
         k = k + 1 ; cols( k ) = j
         l = l + 1 ; p%A%row( l ) = i ; p%A%col( l ) = j
         p%A%val( l ) = 2.0_rp_ * uniform( seed ) - 1.0_rp_
       END DO
     END DO
     CALL SMT_put( p%A%type, 'COORDINATE', s ) ; p%A%ne = l
     CALL SMT_put( p%H%type, 'ZERO', s )
     DO j = 1, n
       x_s( j ) = 2.0_rp_ * uniform( seed ) - 1.0_rp_
     END DO
     DO j = 1, n
       r = uniform( seed ) ; z_s( j ) = 0.0_rp_
       IF ( r < 0.3_rp_ ) THEN
         p%X_l( j ) = - infty ; p%X_u( j ) = infty
       ELSE IF ( r < 0.5_rp_ ) THEN
         p%X_l( j ) = x_s( j ) ; p%X_u( j ) = x_s( j ) + 1.0_rp_
         z_s( j ) = 0.1_rp_ + uniform( seed )
       ELSE IF ( r < 0.7_rp_ ) THEN
         p%X_u( j ) = x_s( j ) ; p%X_l( j ) = x_s( j ) - 1.0_rp_
         z_s( j ) = - 0.1_rp_ - uniform( seed )
       ELSE
         p%X_l( j ) = x_s( j ) - 0.1_rp_ - uniform( seed )
         p%X_u( j ) = x_s( j ) + 0.1_rp_ + uniform( seed )
       END IF
     END DO
     c_s = 0.0_rp_
     DO l = 1, p%A%ne
       c_s( p%A%row( l ) ) = c_s( p%A%row( l ) )                              &
         + p%A%val( l ) * x_s( p%A%col( l ) )
     END DO
     DO i = 1, m
       r = uniform( seed ) ; y_s( i ) = 0.0_rp_
       IF ( r < 0.15_rp_ ) THEN
         p%C_l( i ) = c_s( i ) ; p%C_u( i ) = c_s( i )
         y_s( i ) = 2.0_rp_ * uniform( seed ) - 1.0_rp_
       ELSE IF ( r < 0.4_rp_ ) THEN
         p%C_l( i ) = c_s( i ) ; p%C_u( i ) = infty
         y_s( i ) = 0.1_rp_ + uniform( seed )
       ELSE IF ( r < 0.65_rp_ ) THEN
         p%C_u( i ) = c_s( i ) ; p%C_l( i ) = - infty
         y_s( i ) = - 0.1_rp_ - uniform( seed )
       ELSE
         p%C_l( i ) = c_s( i ) - 0.1_rp_ - uniform( seed )
         p%C_u( i ) = c_s( i ) + 0.1_rp_ + uniform( seed )
       END IF
     END DO

!  g = A^T y_s + z_s

     p%G = z_s
     DO l = 1, p%A%ne
       p%G( p%A%col( l ) ) = p%G( p%A%col( l ) )                              &
         + p%A%val( l ) * y_s( p%A%row( l ) )
     END DO
     f_s = DOT_PRODUCT( p%G, x_s )
     p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
     END SUBROUTINE LP_planted

!  a uniform pseudo-random number in [0,1)

     REAL ( KIND = rp_ ) FUNCTION uniform( seed )
     INTEGER ( KIND = i8_ ), INTENT( INOUT ) :: seed
     seed = MOD( 1103515245_i8_ * seed + 12345_i8_, 2147483648_i8_ )
     uniform = REAL( seed, KIND = rp_ ) / 2147483648.0_rp_
     END FUNCTION uniform
     SUBROUTINE WHICH_sls( control )
     TYPE ( L1QP_control_type ) :: control
#include "galahad_sls_defaults.h"
     control%CQP_control%FDC_control%use_sls = use_sls
     control%CQP_control%FDC_control%symmetric_linear_solver                   &
       = symmetric_linear_solver
     control%CQP_control%SBLS_control%symmetric_linear_solver                  &
        = symmetric_linear_solver
     control%CQP_control%SBLS_control%definite_linear_solver                   &
        = definite_linear_solver
     END SUBROUTINE WHICH_sls

!-*-*-*-*-*-*   R E S O L V E _ T E S T S   S U B R O U T I N E   -*-*-*-*-*-*-*

     SUBROUTINE RESOLVE_TESTS( )

!  Solve the problem

!    minimize 1/2 x'Hx + g'x  subject to  c_l <= Ax <= c_u,  x_l <= x <= x_u,

!  with H = ( 4 1 0 / 1 3 1 / 0 1 2 ) and A = ( 2 1 0 / 0 1 1 ), and then
!  solve it again with H and A scaled by 2 and the structure reused
!  (new_problem_structure = .FALSE.), without (refine = .FALSE.) and with
!  (refine = .TRUE.) a final refinement by DQP. The second solution must
!  agree with that of the scaled problem solved from scratch, and
!  new_problem_structure must be returned unchanged

!  Local variables

     INTEGER ( KIND = ip_ ), PARAMETER :: n = 3, m = 2
     REAL ( KIND = rp_ ), PARAMETER :: infty_r = 10.0_rp_ ** 20
     INTEGER ( KIND = ip_ ) :: i, run, pass, stat
     INTEGER ( KIND = ip_ ), DIMENSION( m ) :: C_stat_r
     INTEGER ( KIND = ip_ ), DIMENSION( n ) :: X_stat_r
     REAL ( KIND = rp_ ) :: tol, err, obj_resolve
     REAL ( KIND = rp_ ), DIMENSION( n ) :: X_resolve
     LOGICAL :: refine
     TYPE ( QPT_problem_type ) :: pr
     TYPE ( L1QP_data_type ), SAVE :: data_r
     TYPE ( L1QP_control_type ) :: control_r
     TYPE ( L1QP_inform_type ) :: inform_r

     WRITE( 6, "( /, ' re-solve tests', / )" )
     tol = EPSILON( 1.0_rp_ ) ** 0.25
     pr%n = n ; pr%m = m ; pr%f = 0.0_rp_
     ALLOCATE( pr%G( n ), pr%X_l( n ), pr%X_u( n ), pr%C( m ), pr%C_l( m ),    &
               pr%C_u( m ), pr%X( n ), pr%Y( m ), pr%Z( n ) )
     pr%G = (/ 1.0_rp_, - 1.0_rp_, 1.0_rp_ /)
     pr%X_l = (/ - 1.0_rp_, - infty_r, - infty_r /)
     pr%X_u = (/ 1.0_rp_, infty_r, 2.0_rp_ /)
     pr%C_l = (/ 1.0_rp_, 2.0_rp_ /) ; pr%C_u = (/ 4.0_rp_, infty_r /)
     CALL SMT_put( pr%H%type, 'SPARSE_BY_ROWS', stat )
     ALLOCATE( pr%H%col( 5 ), pr%H%ptr( n + 1 ), pr%H%val( 5 ) )
     pr%H%col = (/ 1, 1, 2, 2, 3 /) ; pr%H%ptr = (/ 1, 2, 4, 6 /)
     CALL SMT_put( pr%A%type, 'DENSE', stat )
     ALLOCATE( pr%A%val( m * n ) )

     DO i = 1, 2
       refine = i == 2

!  run 1: solve the problem, and then the scaled one reusing the structure.
!  run 2: solve the scaled problem from scratch

       DO run = 1, 2
         CALL L1QP_initialize( data_r, control_r, inform_r )
         CALL WHICH_sls( control_r )
         control_r%infinity = infty_r ; control_r%refine = refine
         DO pass = run, 2
           pr%new_problem_structure = pass == run
           pr%H%val = REAL( pass, KIND = rp_ )                                 &
             * (/ 4.0_rp_, 1.0_rp_, 3.0_rp_, 1.0_rp_, 2.0_rp_ /)
           pr%A%val = REAL( pass, KIND = rp_ )                                 &
             * (/ 2.0_rp_, 1.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_, 1.0_rp_ /)
           pr%X = 0.0_rp_ ; pr%Y = 0.0_rp_ ; pr%Z = 0.0_rp_
           CALL L1QP_solve( pr, data_r, control_r, inform_r, C_stat_r,         &
                            X_stat_r )
           IF ( inform_r%status /= 0 ) THEN
             WRITE( 6, "( ' refine = ', L1, ' run ', I0, ' pass ', I0,         &
            &             ': status ', I0, ' FAILED' )" )                      &
               refine, run, pass, inform_r%status
             STOP 1
           END IF
           IF ( pr%new_problem_structure .NEQV. ( pass == run ) ) THEN
             WRITE( 6, "( ' refine = ', L1, ' run ', I0, ' pass ', I0,         &
            &             ': new_problem_structure changed FAILED' )" )        &
               refine, run, pass
             STOP 1
           END IF
         END DO
         IF ( run == 1 ) THEN
           obj_resolve = inform_r%obj ; X_resolve = pr%X
         END IF
         CALL L1QP_terminate( data_r, control_r, inform_r )
       END DO
       err = MAX( ABS( inform_r%obj - obj_resolve )                            &
                    / MAX( 1.0_rp_, ABS( inform_r%obj ) ),                     &
                  MAXVAL( ABS( pr%X - X_resolve ) )                            &
                    / MAX( 1.0_rp_, MAXVAL( ABS( pr%X ) ) ) )
       IF ( err > tol ) THEN
         WRITE( 6, "( ' refine = ', L1, ': re-solve differs by ', ES8.1,       &
        &             ' from solve from scratch FAILED' )" ) refine, err
         STOP 1
       END IF
       WRITE( 6, "( ' refine = ', L1, ': solutions agree' )" ) refine
     END DO
     DEALLOCATE( pr%G, pr%X_l, pr%X_u, pr%C, pr%C_l, pr%C_u, pr%X, pr%Y,       &
                 pr%Z, pr%H%type, pr%H%col, pr%H%ptr, pr%H%val, pr%A%type,     &
                 pr%A%val )

!  End of subroutine RESOLVE_TESTS

     END SUBROUTINE RESOLVE_TESTS


!-*-*-*-*-*-*-   F O R M A T _ T E S T S   S U B R O U T I N E   -*-*-*-*-*-*-

     SUBROUTINE FORMAT_TESTS( )

!  Check that H and A may be given in any of the six storage formats
!  (co-ordinate, sparse by rows or columns, and dense by rows or columns,
!  with DENSE a synonym for DENSE_BY_ROWS), with the type strings in either
!  case (the types are set by QPT_put_H and QPT_put_A, which convert them
!  to upper case). The problem

!    minimize 1/2 x'Hx + g'x  subject to  c_l <= Ax <= c_u,  x_l <= x <= x_u,

!  with H = ( 4 1 0 / 1 3 1 / 0 1 2 ) and A = ( 2 1 0 / 0 1 1 ), is solved
!  for each format, directly (rho = 0) and as an l_1 penalty problem
!  (rho = 10), both with a new structure and again with the structure
!  reused (new_problem_structure = .FALSE.) and the values of H and A
!  doubled. The last two passes reuse the structure while rho switches
!  between zero and positive, when L1QP must set up a new structure
!  itself. The solutions must agree with those found with the matrices in
!  upper-case co-ordinate form, and new_problem_structure must be returned
!  unchanged. Only the first n components of x are compared, as the arrays
!  in pf may be enlarged when rho is positive

!  Local variables

     INTEGER ( KIND = ip_ ), PARAMETER :: n = 3, m = 2, nf = 6, np = 6
     REAL ( KIND = rp_ ), PARAMETER :: infty_f = 10.0_rp_ ** 20
     INTEGER ( KIND = ip_ ) :: ih, ia, pass, failures
     INTEGER ( KIND = ip_ ), DIMENSION( m ) :: C_stat_f
     INTEGER ( KIND = ip_ ), DIMENSION( n ) :: B_stat_f
     REAL ( KIND = rp_ ) :: tol, err
     REAL ( KIND = rp_ ), DIMENSION( np ) :: obj_ref
     REAL ( KIND = rp_ ), DIMENSION( n, np ) :: X_ref
     REAL ( KIND = rp_ ), DIMENSION( np ), PARAMETER ::                        &
       rho = (/ 0.0_rp_, 0.0_rp_, 10.0_rp_, 10.0_rp_, 0.0_rp_, 10.0_rp_ /),    &
       scale = (/ 1.0_rp_, 2.0_rp_, 1.0_rp_, 2.0_rp_, 1.0_rp_, 1.0_rp_ /)
     LOGICAL, DIMENSION( np ), PARAMETER :: new_structure =                    &
       (/ .TRUE., .FALSE., .TRUE., .FALSE., .FALSE., .FALSE. /)
     INTEGER ( KIND = ip_ ), DIMENSION( 0 : nf ), PARAMETER ::                 &
       fmt_id = (/ 1, 1, 2, 3, 4, 4, 5 /)
     CHARACTER ( LEN = 17 ), DIMENSION( 0 : nf ), PARAMETER ::                 &
       types = (/ 'COORDINATE       ', 'coordinate       ',                    &
                  'Sparse_By_Rows   ', 'sparse_by_columns',                    &
                  'dense            ', 'Dense_By_Rows    ',                    &
                  'DENSE_BY_COLUMNS ' /)
     TYPE ( QPT_problem_type ) :: pf
     TYPE ( L1QP_data_type ), SAVE :: dataf
     TYPE ( L1QP_control_type ) :: controlf
     TYPE ( L1QP_inform_type ) :: informf

     WRITE( 6, "( /, ' storage format tests', / )" )
     tol = EPSILON( 1.0_rp_ ) ** 0.25 ; failures = 0
     pf%n = n ; pf%m = m ; pf%f = 0.0_rp_
     ALLOCATE( pf%G( n ), pf%X_l( n ), pf%X_u( n ), pf%C( m ), pf%C_l( m ),    &
               pf%C_u( m ), pf%X( n ), pf%Y( m ), pf%Z( n ) )
     pf%G = (/ 1.0_rp_, - 1.0_rp_, 1.0_rp_ /)
     pf%X_l = (/ - 1.0_rp_, - infty_f, - infty_f /)
     pf%X_u = (/ 1.0_rp_, infty_f, 2.0_rp_ /)
     pf%C_l = (/ 1.0_rp_, 2.0_rp_ /) ; pf%C_u = (/ 4.0_rp_, infty_f /)

!  loop over the formats for H, and a different one for A, the first
!  pair being the reference

     DO ih = 0, nf
       IF ( ih == 0 ) THEN
         ia = 0
       ELSE
         ia = MOD( ih + 1, nf ) + 1
       END IF
       CALL L1QP_initialize( dataf, controlf, informf )
       CALL WHICH_sls( controlf )
       controlf%infinity = infty_f
       DO pass = 1, np
         controlf%rho = rho( pass )
         pf%new_problem_structure = new_structure( pass )
         CALL FORMAT_SET_MATRICES( pf, .TRUE., types( ih ), types( ia ),       &
                                   fmt_id( ih ), fmt_id( ia ), scale( pass ) )
         pf%X = 0.0_rp_ ; pf%Y = 0.0_rp_ ; pf%Z = 0.0_rp_
         CALL L1QP_solve( pf, dataf, controlf, informf, C_stat_f, B_stat_f )
         IF ( pf%new_problem_structure .NEQV. new_structure( pass ) ) THEN
           WRITE( 6, "( ' H ', A, ' A ', A, ' pass ', I0,                      &
          &             ': new_problem_structure changed FAILED' )" )          &
             types( ih ), types( ia ), pass
           failures = failures + 1
         END IF
         IF ( informf%status /= 0 ) THEN
           WRITE( 6, "( ' H ', A, ' A ', A, ' pass ', I0, ': status ', I0,     &
          &             ' FAILED' )" ) types( ih ), types( ia ), pass,         &
             informf%status
           failures = failures + 1
         ELSE IF ( ih == 0 ) THEN
           obj_ref( pass ) = informf%obj ; X_ref( : , pass ) = pf%X( : n )
         ELSE
           err = MAX( ABS( informf%obj - obj_ref( pass ) )                     &
                        / MAX( 1.0_rp_, ABS( obj_ref( pass ) ) ),              &
                      MAXVAL( ABS( pf%X( : n ) - X_ref( : , pass ) ) )         &
                        / MAX( 1.0_rp_, MAXVAL( ABS( X_ref( : , pass ) ) ) ) )
           IF ( err > tol ) THEN
             WRITE( 6, "( ' H ', A, ' A ', A, ' pass ', I0, ': error ',        &
            &               ES8.1, ' FAILED' )" ) types( ih ), types( ia ),    &
               pass, err
             failures = failures + 1
           END IF
         END IF
       END DO
       CALL L1QP_terminate( dataf, controlf, informf )
     END DO

     DEALLOCATE( pf%G, pf%X_l, pf%X_u, pf%C, pf%C_l, pf%C_u, pf%X, pf%Y,       &
                 pf%Z )
     IF ( ALLOCATED( pf%H%type ) ) DEALLOCATE( pf%H%type )
     IF ( ALLOCATED( pf%H%row ) ) DEALLOCATE( pf%H%row )
     IF ( ALLOCATED( pf%H%col ) ) DEALLOCATE( pf%H%col )
     IF ( ALLOCATED( pf%H%ptr ) ) DEALLOCATE( pf%H%ptr )
     IF ( ALLOCATED( pf%H%val ) ) DEALLOCATE( pf%H%val )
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

!-*-*-*-*-*-*-*   C O U N T _ T E S T S   S U B R O U T I N E   -*-*-*-*-*-*-*-*

     SUBROUTINE COUNT_TESTS( )

!  Check that the number of entries in A is counted for A stored by
!  columns. The problem

!    minimize 1/2 x'Hx + g'x  subject to  c_l <= Ax <= c_u,  x_l <= x <= x_u,

!  with H = diag( 4, 3, 2 ), is first solved without general constraints,
!  and then, with the same data, with A = ( 2 1 0 / 0 1 1 ) stored sparse
!  by columns (k = 1) or dense by columns (k = 2). If the entries of A are
!  not counted, the count from the first problem is used, and as it is
!  zero, the second problem is wrongly solved as a separable
!  bound-constrained problem. The solution must agree with that found
!  from scratch with A in co-ordinate form

!  Local variables

     INTEGER ( KIND = ip_ ), PARAMETER :: n = 3, m = 2
     REAL ( KIND = rp_ ), PARAMETER :: infty_c = 10.0_rp_ ** 20
     INTEGER ( KIND = ip_ ) :: k, stat
     INTEGER ( KIND = ip_ ), DIMENSION( m ) :: C_stat_c
     INTEGER ( KIND = ip_ ), DIMENSION( n ) :: B_stat_c
     REAL ( KIND = rp_ ) :: tol, err, obj_ref
     REAL ( KIND = rp_ ), DIMENSION( n ) :: X_ref
     TYPE ( QPT_problem_type ) :: pc
     TYPE ( L1QP_data_type ), SAVE :: datac
     TYPE ( L1QP_control_type ) :: controlc
     TYPE ( L1QP_inform_type ) :: informc

     WRITE( 6, "( /, ' entry count tests', / )" )
     tol = EPSILON( 1.0_rp_ ) ** 0.25
     pc%n = n ; pc%f = 0.0_rp_
     ALLOCATE( pc%G( n ), pc%X_l( n ), pc%X_u( n ), pc%C( m ), pc%C_l( m ),    &
               pc%C_u( m ), pc%X( n ), pc%Y( m ), pc%Z( n ) )
     pc%G = (/ 1.0_rp_, - 1.0_rp_, 1.0_rp_ /)
     pc%X_l = (/ - 1.0_rp_, - infty_c, - infty_c /)
     pc%X_u = (/ 1.0_rp_, infty_c, 2.0_rp_ /)
     pc%C_l = (/ 1.0_rp_, 2.0_rp_ /) ; pc%C_u = (/ 4.0_rp_, infty_c /)
     CALL QPT_put_H( pc%H%type, 'DIAGONAL', inform = stat )
     IF ( stat /= 0 ) STOP 1
     ALLOCATE( pc%H%val( n ) )
     pc%H%val = (/ 4.0_rp_, 3.0_rp_, 2.0_rp_ /)

!  k = 0: the reference, with A in co-ordinate form, solved from scratch

     DO k = 0, 2
       CALL L1QP_initialize( datac, controlc, informc )
       CALL WHICH_sls( controlc )
       controlc%infinity = infty_c

!  first solve the problem without general constraints

       IF ( k > 0 ) THEN
         pc%m = 0 ; pc%new_problem_structure = .TRUE.
         CALL QPT_put_A( pc%A%type, 'COORDINATE', inform = stat )
         IF ( stat /= 0 ) STOP 1
         ALLOCATE( pc%A%row( 0 ), pc%A%col( 0 ), pc%A%val( 0 ) )
         pc%A%ne = 0
         pc%X = 0.0_rp_ ; pc%Z = 0.0_rp_
         CALL L1QP_solve( pc, datac, controlc, informc, C_stat_c, B_stat_c )
         IF ( informc%status /= 0 ) THEN
           WRITE( 6, "( ' entry count test ', I0, ': status ', I0,             &
          &             ' without constraints FAILED' )" ) k, informc%status
           STOP 1
         END IF
         DEALLOCATE( pc%A%type, pc%A%row, pc%A%col, pc%A%val )
       END IF

!  now solve it with the constraints

       pc%m = m ; pc%new_problem_structure = .TRUE.
       SELECT CASE ( k )
       CASE ( 0 )
         CALL QPT_put_A( pc%A%type, 'COORDINATE', inform = stat )
         ALLOCATE( pc%A%row( 4 ), pc%A%col( 4 ), pc%A%val( 4 ) )
         pc%A%ne = 4
         pc%A%row = (/ 1, 1, 2, 2 /) ; pc%A%col = (/ 1, 2, 2, 3 /)
         pc%A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
       CASE ( 1 )
         CALL QPT_put_A( pc%A%type, 'SPARSE_BY_COLUMNS', inform = stat )
         ALLOCATE( pc%A%row( 4 ), pc%A%ptr( n + 1 ), pc%A%val( 4 ) )
         pc%A%row = (/ 1, 1, 2, 2 /) ; pc%A%ptr = (/ 1, 2, 4, 5 /)
         pc%A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
       CASE ( 2 )
         CALL QPT_put_A( pc%A%type, 'DENSE_BY_COLUMNS', inform = stat )
         ALLOCATE( pc%A%val( m * n ) )
         pc%A%val = (/ 2.0_rp_, 0.0_rp_, 1.0_rp_, 1.0_rp_, 0.0_rp_, 1.0_rp_ /)
       END SELECT
       IF ( stat /= 0 ) STOP 1
       pc%X = 0.0_rp_ ; pc%Y = 0.0_rp_ ; pc%Z = 0.0_rp_
       CALL L1QP_solve( pc, datac, controlc, informc, C_stat_c, B_stat_c )
       IF ( informc%status /= 0 ) THEN
         WRITE( 6, "( ' entry count test ', I0, ': status ', I0,               &
        &             ' FAILED' )" ) k, informc%status
         STOP 1
       END IF
       IF ( k == 0 ) THEN
         obj_ref = informc%obj ; X_ref = pc%X
       ELSE
         err = MAX( ABS( informc%obj - obj_ref )                               &
                      / MAX( 1.0_rp_, ABS( obj_ref ) ),                        &
                    MAXVAL( ABS( pc%X - X_ref ) )                              &
                      / MAX( 1.0_rp_, MAXVAL( ABS( X_ref ) ) ) )
         IF ( err > tol ) THEN
           WRITE( 6, "( ' entry count test ', I0, ': error ', ES8.1,           &
          &             ' FAILED' )" ) k, err
           STOP 1
         END IF
       END IF
       CALL L1QP_terminate( datac, controlc, informc )
       DEALLOCATE( pc%A%type, pc%A%val )
       IF ( ALLOCATED( pc%A%row ) ) DEALLOCATE( pc%A%row )
       IF ( ALLOCATED( pc%A%col ) ) DEALLOCATE( pc%A%col )
       IF ( ALLOCATED( pc%A%ptr ) ) DEALLOCATE( pc%A%ptr )
     END DO
     DEALLOCATE( pc%G, pc%X_l, pc%X_u, pc%C, pc%C_l, pc%C_u, pc%X, pc%Y,       &
                 pc%Z, pc%H%type, pc%H%val )
     WRITE( 6, "( ' entry count tests: all solutions agree' )" )

!  End of subroutine COUNT_TESTS

     END SUBROUTINE COUNT_TESTS

!-*-*-*-*-*-*-   R E F I N E _ T E S T S   S U B R O U T I N E   -*-*-*-*-*-*-*-

     SUBROUTINE REFINE_TESTS( )

!  Check the refinement of the solution of an LP, and the information
!  returned. The LP

!    minimize g'x  subject to  c_l <= Ax <= c_u,  x_l <= x <= x_u,

!  with A = ( 2 1 0 / 0 1 1 ), is solved with control%refine = .TRUE.,
!  first without the optional status arrays (which must not be needed),
!  and then with them, filled with nonsense on entry. The returned
!  statuses must be consistent with the solution. The QP with H = I is
!  then solved without refinement, and must be reported as feasible.
!  Finally, the controls for the LP refinement must have been initialized
!  as those for DQP

!  Local variables

     INTEGER ( KIND = ip_ ), PARAMETER :: n = 3, m = 2
     REAL ( KIND = rp_ ), PARAMETER :: infty_r = 10.0_rp_ ** 20
     INTEGER ( KIND = ip_ ) :: i, stat, failures
     INTEGER ( KIND = ip_ ), DIMENSION( m ) :: C_stat_r
     INTEGER ( KIND = ip_ ), DIMENSION( n ) :: X_stat_r
     REAL ( KIND = rp_ ) :: tol, x_l_dist, x_u_dist, c_l_dist, c_u_dist
     TYPE ( QPT_problem_type ) :: pr
     TYPE ( L1QP_data_type ), SAVE :: datar
     TYPE ( L1QP_control_type ) :: controlr
     TYPE ( L1QP_inform_type ) :: informr

     WRITE( 6, "( /, ' refinement tests', / )" )
     tol = EPSILON( 1.0_rp_ ) ** 0.25 ; failures = 0
     pr%n = n ; pr%m = m ; pr%f = 0.0_rp_ ; pr%new_problem_structure = .TRUE.
     ALLOCATE( pr%G( n ), pr%X_l( n ), pr%X_u( n ), pr%C( m ), pr%C_l( m ),    &
               pr%C_u( m ), pr%X( n ), pr%Y( m ), pr%Z( n ) )
     pr%G = (/ 1.0_rp_, - 1.0_rp_, 1.0_rp_ /)
     pr%X_l = (/ - 1.0_rp_, - 10.0_rp_, - 10.0_rp_ /)
     pr%X_u = (/ 1.0_rp_, 10.0_rp_, 2.0_rp_ /)
     pr%C_l = (/ 1.0_rp_, 2.0_rp_ /) ; pr%C_u = (/ 4.0_rp_, infty_r /)
     CALL QPT_put_A( pr%A%type, 'COORDINATE', inform = stat )
     IF ( stat /= 0 ) STOP 1
     ALLOCATE( pr%A%row( 4 ), pr%A%col( 4 ), pr%A%val( 4 ) )
     pr%A%ne = 4
     pr%A%row = (/ 1, 1, 2, 2 /) ; pr%A%col = (/ 1, 2, 2, 3 /)
     pr%A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
     CALL QPT_put_H( pr%H%type, 'ZERO', inform = stat )
     IF ( stat /= 0 ) STOP 1

!  refine the LP solution, without and then with the status arrays

     DO i = 1, 2
       CALL L1QP_initialize( datar, controlr, informr )
       CALL WHICH_sls( controlr )
       controlr%infinity = infty_r ; controlr%refine = .TRUE.
       pr%X = 0.0_rp_ ; pr%Y = 0.0_rp_ ; pr%Z = 0.0_rp_
       IF ( i == 1 ) THEN
         CALL L1QP_solve( pr, datar, controlr, informr )
       ELSE
         C_stat_r = 99 ; X_stat_r = 99
         CALL L1QP_solve( pr, datar, controlr, informr, C_stat_r, X_stat_r )
       END IF
       IF ( informr%status == GALAHAD_error_unknown_solver .OR.                &
            informr%status == GALAHAD_unavailable_option ) THEN
         WRITE( 6, "( ' LP refine ', I0, ': status ', I0, ' skipped' )" )      &
           i, informr%status
       ELSE IF ( informr%status /= 0 ) THEN
         WRITE( 6, "( ' LP refine ', I0, ': status ', I0, ' FAILED' )" )       &
           i, informr%status
         failures = failures + 1
       ELSE IF ( .NOT. informr%feasible ) THEN
         WRITE( 6, "( ' LP refine ', I0, ': inform%feasible = .FALSE.',        &
        &             ' FAILED' )" ) i
         failures = failures + 1
       ELSE IF ( i == 2 ) THEN

!  a variable or constraint is active if and only if it is on a bound

         DO stat = 1, n
           x_l_dist = ABS( pr%X( stat ) - pr%X_l( stat ) )
           x_u_dist = ABS( pr%X( stat ) - pr%X_u( stat ) )
           IF ( ( X_stat_r( stat ) < 0 .AND. x_l_dist > tol ) .OR.             &
                ( X_stat_r( stat ) > 0 .AND. x_u_dist > tol ) .OR.             &
                ( X_stat_r( stat ) == 0 .AND.                                  &
                  MIN( x_l_dist, x_u_dist ) <= tol ) .OR.                      &
                ABS( X_stat_r( stat ) ) > 2 ) THEN
             WRITE( 6, "( ' LP refine: x(', I0, ') = ', ES10.2,                &
            &  ', X_stat = ', I0, ' FAILED' )" )                               &
               stat, pr%X( stat ), X_stat_r( stat )
             failures = failures + 1
           END IF
         END DO
         DO stat = 1, m
           c_l_dist = ABS( pr%C( stat ) - pr%C_l( stat ) )
           c_u_dist = ABS( pr%C( stat ) - pr%C_u( stat ) )
           IF ( ( C_stat_r( stat ) < 0 .AND. c_l_dist > tol ) .OR.             &
                ( C_stat_r( stat ) > 0 .AND. c_u_dist > tol ) .OR.             &
                ( C_stat_r( stat ) == 0 .AND.                                  &
                  MIN( c_l_dist, c_u_dist ) <= tol ) .OR.                      &
                ABS( C_stat_r( stat ) ) > 2 ) THEN
             WRITE( 6, "( ' LP refine: c(', I0, ') = ', ES10.2,                &
            &  ', C_stat = ', I0, ' FAILED' )" )                               &
               stat, pr%C( stat ), C_stat_r( stat )
             failures = failures + 1
           END IF
         END DO
       END IF
       CALL L1QP_terminate( datar, controlr, informr )
     END DO

!  solve the QP with H = I without refinement, and check feasibility

     DEALLOCATE( pr%H%type )
     CALL QPT_put_H( pr%H%type, 'IDENTITY', inform = stat )
     IF ( stat /= 0 ) STOP 1
     CALL L1QP_initialize( datar, controlr, informr )
     CALL WHICH_sls( controlr )
     controlr%infinity = infty_r
     pr%new_problem_structure = .TRUE.
     pr%X = 0.0_rp_ ; pr%Y = 0.0_rp_ ; pr%Z = 0.0_rp_
     CALL L1QP_solve( pr, datar, controlr, informr, C_stat_r, X_stat_r )
     IF ( informr%status == GALAHAD_error_unknown_solver .OR.                  &
          informr%status == GALAHAD_unavailable_option ) THEN
       WRITE( 6, "( ' QP feasible: status ', I0, ' skipped' )" ) informr%status
     ELSE IF ( informr%status /= 0 ) THEN
       WRITE( 6, "( ' QP feasible: status ', I0, ' FAILED' )" ) informr%status
       failures = failures + 1
     ELSE IF ( .NOT. informr%feasible ) THEN
       WRITE( 6, "( ' QP feasible: inform%feasible = .FALSE. FAILED' )" )
       failures = failures + 1
     END IF

!  the controls for the LP refinement must be initialized as those for DQP

     IF ( controlr%DLP_control%SBLS_control%factorization /=                   &
          controlr%DQP_control%SBLS_control%factorization .OR.                 &
          ( controlr%DLP_control%GLTR_control%steihaug_toint .NEQV.            &
            controlr%DQP_control%GLTR_control%steihaug_toint ) ) THEN
       WRITE( 6, "( ' DLP_control not initialized FAILED' )" )
       failures = failures + 1
     END IF
     CALL L1QP_terminate( datar, controlr, informr )

     DEALLOCATE( pr%G, pr%X_l, pr%X_u, pr%C, pr%C_l, pr%C_u, pr%X, pr%Y,       &
                 pr%Z, pr%A%row, pr%A%col, pr%A%val, pr%A%type, pr%H%type )
     IF ( failures > 0 ) THEN
       WRITE( 6, "( ' refinement tests: ', I0, ' FAILED' )" ) failures
       STOP 1
     END IF
     WRITE( 6, "( ' refinement tests: all passed' )" )

!  End of subroutine REFINE_TESTS

     END SUBROUTINE REFINE_TESTS

!-  C O N S T R A I N T _ V A L U E _ T E S T S   S U B R O U T I N E  -

     SUBROUTINE CONSTRAINT_VALUE_TESTS( )

!  Check that the constraint values C returned when the problem is solved as
!  an l_1 penalty problem (rho > 0) are A x, whether A is stored by
!  co-ordinates (k = 1), by rows (k = 2) or as a dense matrix (k = 3). The
!  problem is

!    minimize 1/2 x'Hx + g'x  subject to  c_l <= Ax <= c_u,  x_l <= x <= x_u,

!  with H = ( 1 0 0 / 0 2 1 / 0 1 3 ) and A = ( 2 1 0 / 0 1 1 ). Formerly, the
!  contributions from the penalty slacks were removed from C only for
!  co-ordinate storage

!  Local variables

     INTEGER ( KIND = ip_ ), PARAMETER :: n = 3, m = 2
     REAL ( KIND = rp_ ), PARAMETER :: infty_v = 10.0_rp_ ** 20
     INTEGER ( KIND = ip_ ) :: k, stat, failures
     INTEGER ( KIND = ip_ ), DIMENSION( m ) :: C_stat_v
     INTEGER ( KIND = ip_ ), DIMENSION( n ) :: B_stat_v
     REAL ( KIND = rp_ ) :: tol, err
     REAL ( KIND = rp_ ), DIMENSION( m ) :: AX
     CHARACTER ( LEN = 14 ), DIMENSION( 3 ), PARAMETER ::                      &
       types = (/ 'COORDINATE    ', 'SPARSE_BY_ROWS', 'DENSE         ' /)
     TYPE ( QPT_problem_type ) :: pv
     TYPE ( L1QP_data_type ), SAVE :: datav
     TYPE ( L1QP_control_type ) :: controlv
     TYPE ( L1QP_inform_type ) :: informv

     WRITE( 6, "( /, ' constraint value tests', / )" )
     tol = EPSILON( 1.0_rp_ ) ** 0.25
     failures = 0
     DO k = 1, 3
       pv%n = n ; pv%m = m ; pv%f = 1.0_rp_
       pv%gradient_kind = 2 ; pv%Hessian_kind = - 1
       ALLOCATE( pv%G( n ), pv%X_l( n ), pv%X_u( n ), pv%C( m ), pv%C_l( m ),  &
                 pv%C_u( m ), pv%X( n ), pv%Y( m ), pv%Z( n ) )
       pv%G = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_ /)
       pv%X_l = (/ - 1.0_rp_, - infty_v, - infty_v /)
       pv%X_u = (/ 1.0_rp_, infty_v, 2.0_rp_ /)
       pv%C_l = (/ 1.0_rp_, 2.0_rp_ /) ; pv%C_u = (/ 2.0_rp_, 2.0_rp_ /)
       CALL QPT_put_H( pv%H%type, 'COORDINATE', inform = stat )
       IF ( stat /= 0 ) STOP 1
       pv%H%ne = 4
       ALLOCATE( pv%H%val( 4 ), pv%H%row( 4 ), pv%H%col( 4 ) )
       pv%H%val = (/ 1.0_rp_, 2.0_rp_, 1.0_rp_, 3.0_rp_ /)
       pv%H%row = (/ 1, 2, 3, 3 /) ; pv%H%col = (/ 1, 2, 2, 3 /)
       CALL QPT_put_A( pv%A%type, TRIM( types( k ) ), inform = stat )
       IF ( stat /= 0 ) STOP 1
       SELECT CASE ( k )
       CASE ( 1 )
         pv%A%ne = 4
         ALLOCATE( pv%A%val( 4 ), pv%A%row( 4 ), pv%A%col( 4 ) )
         pv%A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
         pv%A%row = (/ 1, 1, 2, 2 /) ; pv%A%col = (/ 1, 2, 2, 3 /)
       CASE ( 2 )
         ALLOCATE( pv%A%val( 4 ), pv%A%col( 4 ), pv%A%ptr( m + 1 ) )
         pv%A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
         pv%A%col = (/ 1, 2, 2, 3 /) ; pv%A%ptr = (/ 1, 3, 5 /)
       CASE ( 3 )
         ALLOCATE( pv%A%val( m * n ) )
         pv%A%val = (/ 2.0_rp_, 1.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_, 1.0_rp_ /)
       END SELECT

       CALL L1QP_initialize( datav, controlv, informv )
       CALL WHICH_sls( controlv )
       controlv%infinity = infty_v
       controlv%rho = 10.0_rp_
       pv%X = 0.0_rp_ ; pv%Y = 0.0_rp_ ; pv%Z = 0.0_rp_
       CALL L1QP_solve( pv, datav, controlv, informv, C_stat_v, B_stat_v )
       IF ( informv%status /= 0 ) THEN
         WRITE( 6, "( 1X, A, ': L1QP_solve exit status = ', I0, ' FAILED' )" ) &
           TRIM( types( k ) ), informv%status
         failures = failures + 1
       ELSE
         AX( 1 ) = 2.0_rp_ * pv%X( 1 ) + pv%X( 2 )
         AX( 2 ) = pv%X( 2 ) + pv%X( 3 )
         err = MAXVAL( ABS( pv%C( : m ) - AX ) )
         IF ( err <= tol * MAX( 1.0_rp_, MAXVAL( ABS( AX ) ) ) ) THEN
           WRITE( 6, "( 1X, A, ': ok' )" ) TRIM( types( k ) )
         ELSE
           WRITE( 6, "( 1X, A, ': C differs from A x by ', ES8.1,              &
          &             ' FAILED' )" ) TRIM( types( k ) ), err
           failures = failures + 1
         END IF
       END IF
       CALL L1QP_terminate( datav, controlv, informv )
       DEALLOCATE( pv%G, pv%X_l, pv%X_u, pv%C, pv%C_l, pv%C_u, pv%X, pv%Y,     &
                   pv%Z, pv%H%val, pv%H%row, pv%H%col, pv%A%val, pv%H%type,    &
                   pv%A%type )
       IF ( ALLOCATED( pv%A%row ) ) DEALLOCATE( pv%A%row )
       IF ( ALLOCATED( pv%A%col ) ) DEALLOCATE( pv%A%col )
       IF ( ALLOCATED( pv%A%ptr ) ) DEALLOCATE( pv%A%ptr )
     END DO
     IF ( failures > 0 ) STOP 1

!  End of subroutine CONSTRAINT_VALUE_TESTS

     END SUBROUTINE CONSTRAINT_VALUE_TESTS

   END PROGRAM GALAHAD_L1QP_EXAMPLE
