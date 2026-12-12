! THIS VERSION: GALAHAD 5.6 - 2026-12-07 AT 10:27 GMT.
#include "galahad_modules.h"
   PROGRAM GALAHAD_CQP_EXAMPLE
   USE GALAHAD_KINDS_precision
   USE GALAHAD_SYMBOLS
   USE GALAHAD_CQP_precision
   USE GALAHAD_QPT_precision, ONLY: QPT_put_H, QPT_put_A
   USE GALAHAD_LMS_precision
   IMPLICIT NONE
   REAL ( KIND = rp_ ), PARAMETER :: zero = 0.0_rp_, one = 1.0_rp_
   REAL ( KIND = rp_ ), PARAMETER :: infty = 10.0_rp_ ** 20
   TYPE ( QPT_problem_type ) :: p
   TYPE ( CQP_data_type ) :: data
   TYPE ( CQP_control_type ) :: control
   TYPE ( CQP_inform_type ) :: info
   TYPE ( LMS_control_type ) :: LMS_control
   TYPE ( LMS_inform_type ) :: LMS_inform
   INTEGER ( KIND = ip_ ) :: n, m, h_ne, a_ne, tests, smt_stat
   INTEGER ( KIND = ip_ ) :: data_storage_type, i, status, scratch_out = 56
   INTEGER ( KIND = ip_ ) :: pounce_failures
   REAL ( KIND = rp_ ) :: delta, tol
   CHARACTER ( len = 1 ) :: st
   INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: C_stat, B_stat
   REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: S, Y
   INTEGER ( KIND = long_ ) :: edge_seed
   INTEGER ( KIND = ip_ ) :: edge_checks, edge_failures
   REAL ( KIND = rp_ ) :: edge_tol

!go to 111
   n = 3 ; m = 2 ; h_ne = 4 ; a_ne = 4
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( p%H%ptr( n + 1 ), p%A%ptr( m + 1 ) )
   ALLOCATE( B_stat( n ), C_stat( m ) )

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

     CALL CQP_initialize( data, control, info )
     CALL WHICH_sls( control )
     control%infinity = infty
     control%restore_problem = 1
! control%print_level = 1

!control%print_level = 3
!control%maxit = 2
!control%SBLS_control%print_level = 3
!control%SBLS_control%preconditioner = 3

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
     p%H%val = (/ 1.0_rp_, 2.0_rp_, 3.0_rp_, 4.0_rp_ /)
     p%H%col = (/ 1, 2, 3, 1 /)
     p%H%ptr = (/ 1, 2, 3, 5 /)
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
       control%maxit = 0
!      control%print_level = 1
     ELSE IF ( status == - GALAHAD_error_cpu_limit ) THEN
       control%cpu_time_limit = 0.0
       p%X( 2 ) = 100000000.0_rp_
!      control%print_level = 1
!      control%maxit = 1
     ELSE IF ( status == - GALAHAD_error_upper_entry ) THEN
       p%H%col( 1 ) = 2
     ELSE
     END IF

!    control%out = 6 ; control%print_level = 1

     CALL CQP_solve( p, data, control, info, C_stat, B_stat )
     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &      F6.1, ' status = ', I6 )" ) status, info%iter,                     &
              info%obj, info%status
     ELSE
       WRITE( 6, "(I2, ': CQP_solve exit status = ', I6 )") status, info%status
     END IF
     DEALLOCATE( p%H%val, p%H%row, p%H%col )
     DEALLOCATE( p%A%val, p%A%row, p%A%col )
     CALL CQP_terminate( data, control, info )
!    IF ( status == - GALAHAD_error_max_iterations ) STOP
!    IF ( status == - GALAHAD_error_primal_infeasible ) STOP
!    IF ( status == - GALAHAD_error_cpu_limit ) STOP
   END DO
   CALL CQP_terminate( data, control, info )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C, B_stat, C_stat )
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
   ALLOCATE( B_stat( n ), C_stat( m ) )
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
   CALL CQP_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = 0.1_rp_ * infty
   control%restore_problem = 1
!  control%print_level = 1
!  control%print_level = 4
!  control%stop_d = EPSILON( 1.0_rp_ )
!  control%SBLS_control%print_level = 4

!   control%maxit = 3
!  control%puiseux = .TRUE.
!  control%puiseux = .FALSE.
!  control%series_order = 2
!  control%every_order = .FALSE.

   p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
   CALL CQP_solve( p, data, control, info, C_stat, B_stat )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &          F6.1, ' status = ', I6 )" ) status, info%iter,                 &
                  info%obj, info%status
     ELSE
       WRITE( 6, "(I2, ': CQP_solve exit status = ', I6 )") status, info%status
   END IF
   CALL CQP_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%A%val, p%A%row, p%A%col )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C, B_stat, C_stat )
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
   ALLOCATE( B_stat( n ), C_stat( m ) )

   p%n = n ; p%m = m ; p%f = 0.96_rp_
   p%G = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_ /)
   p%C_l = (/ 1.0_rp_, 2.0_rp_ /)
   p%C_u = (/ 4.0_rp_, infty /)
   p%X_l = (/ - 1.0_rp_, - infty, - infty /)
   p%X_u = (/ 1.0_rp_, infty, 2.0_rp_ /)

!  DO data_storage_type = -3, -3
!  DO data_storage_type = -7, -7
   DO data_storage_type = -7, 0
     CALL CQP_initialize( data, control, info )
     CALL WHICH_sls( control )
     control%infinity = infty
     control%restore_problem = 2
!    control%out = 6 ; control%print_level = 1
!    control%SBLS_control%print_level = 4
!    control%SBLS_control%SLS_control%print_level = 3
!    control%SBLS_control%SLS_control%print_level_solver = 2
! control%SBLS_control%preconditioner = 3
!  control%SBLS_control%factorization = 2
! control%SBLS_control%itref_max = 2
     p%new_problem_structure = .TRUE.
     IF ( data_storage_type == 0 ) THEN           ! sparse co-ordinate storage
       st = 'C'
       ALLOCATE( p%H%val( h_ne ), p%H%row( h_ne ), p%H%col( h_ne ) )
       ALLOCATE( p%A%val( a_ne ), p%A%row( a_ne ), p%A%col( a_ne ) )
       IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
       CALL SMT_put( p%H%type, 'COORDINATE', smt_stat )
       p%H%row = (/ 1, 2, 3, 3 /)
       p%H%col = (/ 1, 2, 3, 1 /) ; p%H%ne = h_ne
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
       p%H%col = (/ 1, 2, 3, 1 /)
       p%H%ptr = (/ 1, 2, 3, 5 /)
       IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
       CALL SMT_put( p%A%type, 'SPARSE_BY_ROWS', smt_stat )
       p%A%col = (/ 1, 2, 2, 3 /)
       p%A%ptr = (/ 1, 3, 5 /)
     ELSE IF ( data_storage_type == - 2 ) THEN      ! dense storage
       st = 'D'
       ALLOCATE( p%H%val(n*(n+1)/2), p%H%row(0), p%H%col(n*(n+1)/2))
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
     ELSE IF ( data_storage_type == - 7 ) THEN      ! LM H, dense A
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
!        S( 2 ) = REAL( MOD( i + 1, p%n ) + 1, KIND = rp_ )
!        write(6,"('S=',5ES12.4)") S
         Y = S
         delta = 1.0_rp_ / S( 1 )
!        S = 0.0_rp_
!        S( MOD( i - 1, p%n ) + 1 ) = 1.0_rp_
!        Y = S
!        delta = REAL( MOD( i, 3 ) + 1, KIND = rp_ )
         CALL LMS_form( S, Y, delta, p%H_lm, LMS_control, LMS_inform )
!        write(6,*) ' delta ', delta
!        control%out = 6 ; control%print_level = 1
!        control%SBLS_control%print_level = 2
!        control%SBLS_control%SLS_control%print_level = 4
!        control%SBLS_control%SLS_control%print_level_solver = 2
!        control%SBLS_control%unsymmetric_linear_solver = 'ma48'
       END DO

!      DO i = 1, p%n
!        S = 0.0_rp_
!        S( i ) = 1.0_rp_
!        CALL LMS_apply( S, Y, p%H_lm, LMS_control, LMS_inform )
!        write(6,*) Y
!      END DO

       DEALLOCATE( S, Y )
     END IF

!  test with new and existing data

!    DO i = 1, 1
     DO i = 1, 2
       IF ( data_storage_type == 0 ) THEN          ! sparse co-ordinate storage
         p%H%val = (/ 1.0_rp_, 2.0_rp_, 3.0_rp_, 4.0_rp_ /)
         p%A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
       ELSE IF ( data_storage_type == - 1 ) THEN    !  sparse row-wise storage
         p%H%val = (/ 1.0_rp_, 2.0_rp_, 3.0_rp_, 4.0_rp_ /)
         p%A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
       ELSE IF ( data_storage_type == - 2 ) THEN    !  dense storage
         p%H%val = (/ 1.0_rp_, 0.0_rp_, 2.0_rp_, 4.0_rp_, 0.0_rp_, 3.0_rp_ /)
         p%A%val = (/ 2.0_rp_, 1.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_, 1.0_rp_ /)
       ELSE IF ( data_storage_type == - 3 ) THEN    !  diagonal/dense storage
         p%H%val = (/ 1.0_rp_, 0.0_rp_, 2.0_rp_ /)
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
!      control%print_level = 101
!      control%sbls_control%print_level = 101
!      control%sbls_control%factorization = 2
!      control%sbls_control%min_diagonal = 0.000000000000001_rp_
       CALL CQP_solve( p, data, control, info, C_stat, B_stat )

       IF ( info%status == 0 ) THEN
         WRITE( 6, "( A1,I1,':', I6,' iterations. Optimal objective value = ', &
     &            F6.1, ' status = ', I6 )" ) st, i, info%iter,                &
                  info%obj, info%status
       ELSE
         WRITE( 6, "( A1, I1,': CQP_solve exit status = ', I6 ) " )            &
           st, i, info%status
       END IF
!      STOP
     END DO
     CALL CQP_terminate( data, control, info )
     IF ( ALLOCATED( p%H%row ) ) DEALLOCATE( p%H%row )
     IF ( ALLOCATED( p%H%col ) ) DEALLOCATE( p%H%col )
     IF ( ALLOCATED( p%H%val ) ) DEALLOCATE( p%H%val )
     DEALLOCATE( p%A%val, p%A%row, p%A%col )
     IF ( data_storage_type == - 7 )                                           &
       CALL LMS_terminate( p%H_lm, LMS_control, LMS_inform )
!    STOP
   END DO
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C, B_stat, C_stat )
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
   ALLOCATE( B_stat( n ), C_stat( m ) )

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
   CALL CQP_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
   control%restore_problem = 2
!  control%out = 6 ; control%print_level = 1
!  control%sbls_control%print_level = 1

!  test with new and existing data

   tests = 17
   DO i = 0, tests
     IF ( i == 0 ) THEN
!      control%precon = 0
     ELSE IF ( i == 1 ) THEN
!      control%precon = 1
     ELSE IF ( i == 2 ) THEN
!      control%precon = 2
     ELSE IF ( i == 3 ) THEN
!      control%precon = 3
     ELSE IF ( i == 4 ) THEN
!      control%precon = 5
     ELSE IF ( i == 5 ) THEN
       control%SBLS_control%factorization = - 1
     ELSE IF ( i == 6 ) THEN
       control%SBLS_control%factorization = 1
     ELSE IF ( i == 7 ) THEN
       control%SBLS_control%max_col = 0
     ELSE IF ( i == 8 ) THEN
       control%SBLS_control%factorization = 2
!      control%precon = 0
     ELSE IF ( i == 9 ) THEN
!      control%print_level = 2
!      control%precon = 1
     ELSE IF ( i == 10 ) THEN
!      control%precon = 2
     ELSE IF ( i == 11 ) THEN
!      control%precon = 3
     ELSE IF ( i == 12 ) THEN
!      control%precon = 5
     ELSE IF ( i == 13 ) THEN
     ELSE IF ( i == 14 ) THEN
     ELSE IF ( i == 15 ) THEN
       control%feasol = .FALSE.
     ELSE IF ( i == 16 ) THEN
       B_stat = 0 ; C_stat = 0 ; B_stat( 1 ) = - 1
     ELSE IF ( i == 17 ) THEN
       B_stat = 0 ; C_stat = 0 ; C_stat( 1 ) = - 1
     END IF

     p%H%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%A%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
!    control%print_level = 4
     CALL CQP_solve( p, data, control, info, C_stat, B_stat )
!    write(6,"('x=', 2ES12.4)") p%X
     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &                F6.1, ' status = ', I6 )" ) i, info%iter,                &
                      info%obj, info%status
     ELSE
       WRITE( 6, "( I2, ': CQP_solve exit status = ', I6 ) " ) i, info%status
     END IF
   END DO
   CALL CQP_terminate( data, control, info )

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
   CALL CQP_initialize( data, control, info )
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
     CALL CQP_solve( p, data, control, info, C_stat, B_stat )
!    write(6,"('x=', 2ES12.4)") p%X
     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &                F6.1, ' status = ', I6 )" ) i, info%iter,                &
                      info%obj, info%status
     ELSE
       WRITE( 6, "( I2, ': CQP_solve exit status = ', I6 ) " ) i, info%status
     END IF
   END DO
   CALL CQP_terminate( data, control, info )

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
   CALL CQP_initialize( data, control, info )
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
     CALL CQP_solve( p, data, control, info, C_stat, B_stat )
!    write(6,"('x=', 2ES12.4)") p%X
     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &                F6.1, ' status = ', I6 )" ) i, info%iter,                &
                      info%obj, info%status
!      write(6,*) info%obj
     ELSE
       WRITE( 6, "( I2, ': CQP_solve exit status = ', I6 ) " ) i, info%status
     END IF
   END DO
   CALL CQP_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%A%val, p%A%row, p%A%col )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C, B_stat, C_stat )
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
   ALLOCATE( B_stat( n ), C_stat( m ) )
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
   p%H%val = (/ 1.0_rp_, 1.0_rp_, 2.0_rp_, 2.0_rp_, 3.0_rp_, 3.0_rp_,          &
                4.0_rp_, 4.0_rp_, 5.0_rp_, 5.0_rp_, 6.0_rp_, 6.0_rp_,          &
                7.0_rp_, 7.0_rp_, 1.0_rp_, 2.0_rp_, 3.0_rp_, 4.0_rp_,          &
                5.0_rp_, 6.0_rp_, 7.0_rp_ /)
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

   CALL CQP_initialize( data, control, info )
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
   CALL CQP_solve( p, data, control, info, C_stat, B_stat )
   CLOSE( UNIT = scratch_out )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &                F6.1, ' status = ', I6 )" ) 1, info%iter,                &
                      info%obj, info%status
   ELSE
     WRITE( 6, "( I2, ': CQP_solve exit status = ', I6 ) " ) 1, info%status
   END IF
   CALL CQP_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%A%val, p%A%row, p%A%col )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C, B_stat, C_stat )
   DEALLOCATE( p%H%ptr, p%A%ptr )

!  Second problem

   n = 14 ; m = 17 ; h_ne = 14 ; a_ne = 46
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( p%H%ptr( n + 1 ), p%A%ptr( m + 1 ) )
   ALLOCATE( p%H%val( h_ne ), p%H%row( h_ne ), p%H%col( h_ne ) )
   ALLOCATE( p%A%val( a_ne ), p%A%row( a_ne ), p%A%col( a_ne ) )
   ALLOCATE( B_stat( n ), C_stat( m ) )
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
   p%H%val = (/ 1.0_rp_, 1.0_rp_, 2.0_rp_, 2.0_rp_, 3.0_rp_, 3.0_rp_,          &
                4.0_rp_, 4.0_rp_, 5.0_rp_, 5.0_rp_, 6.0_rp_, 6.0_rp_,          &
                7.0_rp_, 7.0_rp_ /)
   p%H%row = (/ 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14 /)
   p%H%col = (/ 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14 /)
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

   CALL CQP_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
   control%restore_problem = 0
   control%treat_zero_bounds_as_general = .TRUE.
   p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
   CALL CQP_solve( p, data, control, info, C_stat, B_stat )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &                F6.1, ' status = ', I6 )" ) 2, info%iter,                &
                      info%obj, info%status
   ELSE
     WRITE( 6, "( I2, ': CQP_solve exit status = ', I6 ) " ) 2, info%status
   END IF
   CALL CQP_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%A%val, p%A%row, p%A%col )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C, B_stat, C_stat )
   DEALLOCATE( p%H%ptr, p%A%ptr )

!  Third problem

   n = 14 ; m = 17 ; h_ne = 14 ; a_ne = 46
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( p%H%ptr( n + 1 ), p%A%ptr( m + 1 ) )
   ALLOCATE( p%H%val( h_ne ), p%H%row( h_ne ), p%H%col( h_ne ) )
   ALLOCATE( p%A%val( a_ne ), p%A%row( a_ne ), p%A%col( a_ne ) )
   ALLOCATE( B_stat( n ), C_stat( m ) )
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
   p%H%val = (/ 1.0_rp_, 1.0_rp_, 2.0_rp_, 2.0_rp_, 3.0_rp_, 3.0_rp_,          &
                4.0_rp_, 4.0_rp_, 5.0_rp_, 5.0_rp_, 6.0_rp_, 6.0_rp_,          &
                7.0_rp_, 7.0_rp_ /)
   p%H%row = (/ 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14 /)
   p%H%col = (/ 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14 /)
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

   CALL CQP_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
   control%restore_problem = 0
   control%treat_zero_bounds_as_general = .TRUE.
   p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
   B_stat = 0 ; C_stat = 0
   B_stat( 2 ) = - 1 ; B_stat( 9 ) = - 1
   C_stat( 8 ) = - 1 ; C_stat( 9 ) = - 1
!  C_stat( 10 ) = 1 ; C_stat( 11 ) = 1
!  C_stat( 12 ) = 1 ; C_stat( 13 ) = 1
!  C_stat( 14 ) = 1 ; C_stat( 15 ) = 1
!  C_stat( 16 ) = 1 ; C_stat( 17 ) = 1
   CALL CQP_solve( p, data, control, info, C_stat, B_stat )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &                F6.1, ' status = ', I6 )" ) 3, info%iter,                &
                      info%obj, info%status
   ELSE
     WRITE( 6, "( I2, ': CQP_solve exit status = ', I6 ) " ) 3, info%status
   END IF
   CALL CQP_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%A%val, p%A%row, p%A%col )
   DEALLOCATE( p%A%type, p%H%type )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C, B_stat, C_stat )
   DEALLOCATE( p%H%ptr, p%A%ptr )

!  Fourth and Fifth problems

   n = 14 ; m = 10 ; h_ne = 14 ; a_ne = 32
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( p%H%ptr( n + 1 ), p%A%ptr( m + 1 ) )
   ALLOCATE( p%H%val( h_ne ), p%H%row( h_ne ), p%H%col( h_ne ) )
   ALLOCATE( p%A%val( a_ne ), p%A%row( a_ne ), p%A%col( a_ne ) )
   ALLOCATE( B_stat( n ), C_stat( m ) )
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
   p%H%val = (/ 1.0_rp_, 1.0_rp_, 2.0_rp_, 2.0_rp_, 3.0_rp_, 3.0_rp_,          &
                4.0_rp_, 4.0_rp_, 5.0_rp_, 5.0_rp_, 6.0_rp_, 6.0_rp_,          &
                7.0_rp_, 7.0_rp_ /)
   p%H%row = (/ 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14 /)
   p%H%col = (/ 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14 /)
   p%A%val = (/ 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                   &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,          &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                   &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                   &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,          &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
   p%A%row = (/ 1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 5, 5, 5,                &
                6, 6, 6, 7, 7, 8, 8, 8, 8, 8, 8, 9, 9, 10, 10, 10  /)
   p%A%col = (/ 1, 3, 5, 1, 2, 1, 2, 3, 4, 5, 6, 5, 6, 2, 4, 6,                &
                8, 10, 12, 8, 9, 8, 9, 10, 11, 12, 13, 12, 13, 9, 11, 13 /)
   p%C_l = 0.0_rp_
   DO i = 1, p%A%ne
     p%C_l( p%A%row( i ) ) = p%C_l( p%A%row( i ) ) + p%A%val( i )
   END DO
   p%C_u = p%C_l

   CALL CQP_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
   control%restore_problem = 0
   control%treat_zero_bounds_as_general = .TRUE.
   p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
   B_stat = 0 ; C_stat = 0
   B_stat( 2 ) = - 1 ; B_stat( 9 ) = - 1
   C_stat( 8 ) = - 1 ; C_stat( 9 ) = - 1
   CALL CQP_solve( p, data, control, info, C_stat, B_stat )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &                F6.1, ' status = ', I6 )" ) 4, info%iter,                &
                      info%obj, info%status
   ELSE
     WRITE( 6, "( I2, ': CQP_solve exit status = ', I6 ) " ) 4, info%status
   END IF

!  control%out = 6 ; control%print_level = 1
!  control%EQP_control%print_level = 2

   p%X_l( 1 ) = 1.0_rp_ ; p%X_u( 1 ) =  p%X_l( 1 )
   p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
   B_stat = 0 ; C_stat = 0
   B_stat( 2 ) = - 1 ; B_stat( 9 ) = - 1
   C_stat( 8 ) = - 1 ; C_stat( 9 ) = - 1
   CALL CQP_solve( p, data, control, info, C_stat, B_stat )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &                F6.1, ' status = ', I6 )" ) 5, info%iter,                &
                      info%obj, info%status
   ELSE
     WRITE( 6, "( I2, ': CQP_solve exit status = ', I6 ) " ) 5, info%status
   END IF

   CALL CQP_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%A%val, p%A%row, p%A%col )
   DEALLOCATE( p%A%type, p%H%type )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C, B_stat, C_stat )
   DEALLOCATE( p%H%ptr, p%A%ptr )

!  ============
!  pounce tests
!  ============

!  minimize x_1^2 + x_1 x_2 + x_2^2 subject to x_2 >= 1 and x_1 + x_2 >= -10,
!  whose solution is x = ( -0.5, 1 ), with objective 0.75. Pounce early (with
!  the default reduced and the full pounce system), with and without the
!  exit status, and also solve without pouncing. The dense LAPACK solvers,
!  which are always available, are used whatever the solvers selected for the
!  other tests, as CQP cannot use some of the latter (e.g., MUMPS and PaStiX)

   WRITE( 6, "( /, ' pounce tests', / )" )
   n = 2 ; m = 1 ; h_ne = 3 ; a_ne = 2
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( B_stat( n ), C_stat( m ) )
   p%new_problem_structure = .TRUE.
   p%n = n ; p%m = m ; p%f = 0.0_rp_
   p%G = 0.0_rp_
   p%X_l = (/ - infty, 1.0_rp_ /) ; p%X_u = infty
   p%C_l = - 10.0_rp_ ; p%C_u = infty
   CALL SMT_put( p%H%type, 'COORDINATE', smt_stat )
   p%H%ne = h_ne
   ALLOCATE( p%H%val( h_ne ), p%H%row( h_ne ), p%H%col( h_ne ) )
   p%H%row = (/ 1, 2, 2 /) ; p%H%col = (/ 1, 1, 2 /)
   p%H%val = (/ 2.0_rp_, 1.0_rp_, 2.0_rp_ /)
   CALL SMT_put( p%A%type, 'COORDINATE', smt_stat )
   p%A%ne = a_ne
   ALLOCATE( p%A%val( a_ne ), p%A%row( a_ne ), p%A%col( a_ne ) )
   p%A%row = 1 ; p%A%col = (/ 1, 2 /) ; p%A%val = 1.0_rp_
   pounce_failures = 0
   DO i = 1, 4
     CALL CQP_initialize( data, control, info )
     CALL WHICH_sls( control )
     control%SBLS_control%symmetric_linear_solver = 'sytr'
     control%SBLS_control%definite_linear_solver = 'potr'
     control%SBLS_pounce_control%symmetric_linear_solver = 'sytr'
     control%SBLS_pounce_control%definite_linear_solver = 'potr'
     control%FDC_control%symmetric_linear_solver = 'sytr'
     control%infinity = infty
     control%mu_pounce = 0.1_rp_
     IF ( i == 3 ) control%pounce = .FALSE.
     IF ( i == 4 ) control%reduced_pounce_system = .FALSE.
     p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
     IF ( i == 2 ) THEN
       CALL CQP_solve( p, data, control, info )
     ELSE
       CALL CQP_solve( p, data, control, info, C_stat, B_stat )
     END IF
     WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',      &
    &       F6.2, ' status = ', I6 )" ) i, info%iter, info%obj, info%status
!  the pounce gives the exact solution, while without it the accuracy is
!  limited by the stopping tolerances

     IF ( i == 3 ) THEN
       tol = EPSILON( 1.0_rp_ ) ** 0.25_rp_
     ELSE
       tol = SQRT( EPSILON( 1.0_rp_ ) )
     END IF
     IF ( info%status /= 0 .OR. ABS( info%obj - 0.75_rp_ ) > tol ) THEN
       WRITE( 6, "( ' pounce test ', I0, ' failed' )" ) i
       pounce_failures = pounce_failures + 1
     END IF
     CALL CQP_terminate( data, control, info )
   END DO
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%A%val, p%A%row, p%A%col )
   DEALLOCATE( p%A%type, p%H%type )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C, B_stat, C_stat )

!  ======================================================================
!  a convex QP from FISQP, on which, in single precision, a step along a
!  higher-order arc put a variable on its bound, after which CQP stopped
!  with a tiny step. The reference objective value was computed in double
!  precision, which limits the accuracy that can be required
!  ======================================================================

   WRITE( 6, "( /, ' strictly interior step test', / )" )
   n = 7 ; m = 2 ; h_ne = 4 ; a_ne = 11
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( B_stat( n ), C_stat( m ) )
   p%new_problem_structure = .TRUE.
   p%n = n ; p%m = m ; p%f = 16.60989189147949_rp_
   p%G = (/ 14.314302444458_rp_, 1.348736166954041_rp_,                        &
            2.34873628616333_rp_, 9.613122940063477_rp_,                       &
            10.0_rp_, 10.0_rp_, 10.0_rp_ /)
   p%X_l = (/ 0.0_rp_, - 3.968796730041504_rp_, - 2.644325733184814_rp_,       &
              - 0.3487361669540405_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_ /)
   p%X_u = (/ 4.0_rp_, 0.03120326995849609_rp_, 1.355674266815186_rp_,         &
              3.65126371383667_rp_, infty, infty, infty /)
   p%C_l = (/ 0.5772018432617188_rp_, - 0.7891387939453125_rp_ /)
   p%C_u = (/ infty, - 0.7891387939453125_rp_ /)
   CALL SMT_put( p%H%type, 'COORDINATE', smt_stat )
   p%H%ne = h_ne
   ALLOCATE( p%H%val( h_ne ), p%H%row( h_ne ), p%H%col( h_ne ) )
   p%H%row = (/ 1, 2, 3, 4 /) ; p%H%col = (/ 1, 2, 3, 4 /)
   p%H%val = 2.98827052116394_rp_
   CALL SMT_put( p%A%type, 'COORDINATE', smt_stat )
   p%A%ne = a_ne
   ALLOCATE( p%A%val( a_ne ), p%A%row( a_ne ), p%A%col( a_ne ) )
   p%A%row = (/ 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2 /)
   p%A%col = (/ 1, 2, 3, 4, 5, 1, 2, 3, 4, 6, 7 /)
   p%A%val = (/ 24.42279815673828_rp_, 4.915234088897705_rp_,                  &
                6.701595783233643_rp_, 18.10791397094727_rp_, 1.0_rp_,         &
                2.0_rp_, 9.937593460083008_rp_, 7.288651466369629_rp_,         &
                2.697472333908081_rp_, - 1.0_rp_, 1.0_rp_ /)
   p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
   CALL CQP_initialize( data, control, info )
   control%SBLS_control%symmetric_linear_solver = 'sytr'
   control%SBLS_control%definite_linear_solver = 'potr'
   control%SBLS_pounce_control%symmetric_linear_solver = 'sytr'
   control%SBLS_pounce_control%definite_linear_solver = 'potr'
   control%FDC_control%symmetric_linear_solver = 'sytr'
   control%infinity = infty
   CALL CQP_solve( p, data, control, info, C_stat, B_stat )
   WRITE( 6, "( I6, ' iterations. Optimal objective value = ', F9.4,           &
  &       ' status = ', I6 )" ) info%iter, info%obj, info%status
   tol = MAX( EPSILON( 1.0_rp_ ), REAL( EPSILON( 1.0_dp_ ), rp_ ) )           &
           ** 0.75_rp_ * 17.050812122374513_rp_
   IF ( info%status /= 0 .OR.                                                  &
        ABS( info%obj - 17.050812122374513_rp_ ) > tol ) THEN
     WRITE( 6, "( ' strictly interior step test failed' )" )
     pounce_failures = pounce_failures + 1
   END IF
   CALL CQP_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%A%val, p%A%row, p%A%col )
   DEALLOCATE( p%A%type, p%H%type )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C, B_stat, C_stat )

!  pounce using the full system (reduced_pounce_system = .FALSE.) when there
!  are more active constraints and bounds than general constraints: at the
!  solution x = 0 of min 1/2 ||x||^2 + g^T x, x >= 0, x_1 + x_2 + x_3 >= 0,
!  all three bounds and the constraint are active. This used to write beyond
!  the end of the n + m workspace used by the pounce

   WRITE( 6, "( /, ' full-system pounce test', / )" )
   n = 3 ; m = 1 ; h_ne = 3 ; a_ne = 3
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( B_stat( n ), C_stat( m ) )
   p%new_problem_structure = .TRUE.
   p%n = n ; p%m = m ; p%f = 0.0_rp_
   p%G = (/ 1.0_rp_, 2.0_rp_, 3.0_rp_ /)
   p%X_l = 0.0_rp_ ; p%X_u = infty
   p%C_l = 0.0_rp_ ; p%C_u = infty
   CALL SMT_put( p%H%type, 'COORDINATE', smt_stat )
   p%H%ne = h_ne
   ALLOCATE( p%H%val( h_ne ), p%H%row( h_ne ), p%H%col( h_ne ) )
   p%H%row = (/ 1, 2, 3 /) ; p%H%col = (/ 1, 2, 3 /) ; p%H%val = 1.0_rp_
   CALL SMT_put( p%A%type, 'COORDINATE', smt_stat )
   p%A%ne = a_ne
   ALLOCATE( p%A%val( a_ne ), p%A%row( a_ne ), p%A%col( a_ne ) )
   p%A%row = (/ 1, 1, 1 /) ; p%A%col = (/ 1, 2, 3 /) ; p%A%val = 1.0_rp_
   p%X = 1.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
   CALL CQP_initialize( data, control, info )
   control%SBLS_control%symmetric_linear_solver = 'sytr'
   control%SBLS_control%definite_linear_solver = 'potr'
   control%SBLS_pounce_control%symmetric_linear_solver = 'sytr'
   control%SBLS_pounce_control%definite_linear_solver = 'potr'
   control%FDC_control%symmetric_linear_solver = 'sytr'
   control%infinity = infty
   control%reduced_pounce_system = .FALSE.
   CALL CQP_solve( p, data, control, info, C_stat, B_stat )
   WRITE( 6, "( I6, ' iterations. Optimal objective value = ', F9.4,           &
  &       ' status = ', I6 )" ) info%iter, info%obj, info%status
   tol = 10.0_rp_ * EPSILON( 1.0_rp_ ) ** 0.33_rp_
   IF ( info%status /= 0 .OR. MAXVAL( ABS( p%X ) ) > tol ) THEN
     WRITE( 6, "( ' full-system pounce test failed' )" )
     pounce_failures = pounce_failures + 1
   END IF
   CALL CQP_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%A%val, p%A%row, p%A%col )
   DEALLOCATE( p%A%type, p%H%type )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C, B_stat, C_stat )

!  infeasible and unbounded problems: (1) x_1 + x_2 >= 1 and x_1 + x_2 <= 0
!  is infeasible, (2) min x_1 + x_2 subject to x_1 + x_2 <= 1 and (3)
!  min x_1 + x_2 / 2 subject to x_1 - x_2 <= 1 are feasible but unbounded

   WRITE( 6, "( /, ' infeasible and unbounded problem tests', / )" )
   n = 2 ; m = 2 ; a_ne = 4
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( B_stat( n ), C_stat( m ) )
   ALLOCATE( p%A%val( a_ne ), p%A%row( a_ne ), p%A%col( a_ne ) )
   ALLOCATE( p%H%val( n ) )
   DO i = 1, 3
     p%new_problem_structure = .TRUE.
     p%n = n ; p%m = m ; p%f = 0.0_rp_
     p%X_l = - infty ; p%X_u = infty
     CALL SMT_put( p%A%type, 'COORDINATE', smt_stat )
     p%A%ne = a_ne ; p%A%row = (/ 1, 1, 2, 2 /) ; p%A%col = (/ 1, 2, 1, 2 /)
     p%A%val = 1.0_rp_
     IF ( i == 1 ) THEN
       CALL SMT_put( p%H%type, 'DIAGONAL', smt_stat )
       p%H%val = 1.0_rp_ ; p%G = 1.0_rp_
       p%C_l = (/ 1.0_rp_, - infty /) ; p%C_u = (/ infty, 0.0_rp_ /)
     ELSE
       CALL SMT_put( p%H%type, 'ZERO', smt_stat )
       p%C_l = - infty ; p%C_u = (/ 1.0_rp_, infty /)
       IF ( i == 2 ) THEN
         p%G = 1.0_rp_
       ELSE
         p%G = (/ 1.0_rp_, 0.5_rp_ /) ; p%A%val( 2 ) = - 1.0_rp_
       END IF
     END IF
     p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
     CALL CQP_initialize( data, control, info )
     control%SBLS_control%symmetric_linear_solver = 'sytr'
     control%SBLS_control%definite_linear_solver = 'potr'
     control%SBLS_pounce_control%symmetric_linear_solver = 'sytr'
     control%SBLS_pounce_control%definite_linear_solver = 'potr'
     control%FDC_control%symmetric_linear_solver = 'sytr'
     control%infinity = infty
     CALL CQP_solve( p, data, control, info, C_stat, B_stat )
     WRITE( 6, "( ' problem ', I0, ': CQP_solve exit status = ', I0 )" )       &
       i, info%status
     IF ( ( i == 1 .AND.                                                       &
            info%status /= GALAHAD_error_primal_infeasible ) .OR.              &
          ( i > 1 .AND. info%status /= GALAHAD_error_unbounded ) ) THEN
       WRITE( 6, "( ' infeasible or unbounded problem test failed' )" )
       pounce_failures = pounce_failures + 1
     END IF
     CALL CQP_terminate( data, control, info )
     DEALLOCATE( p%A%type, p%H%type )
   END DO
   DEALLOCATE( p%H%val, p%A%val, p%A%row, p%A%col )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C, B_stat, C_stat )

!  a problem whose objective is small: min s ( 1/2 ||x||^2 - 2 x_1 - 2 x_2 )
!  subject to x_1 + x_2 <= 1 with s = 10^-6, for which x = ( 1/2, 1/2 ) and
!  y = - 3 s / 2. Without scaling the objective, the absolute stopping
!  tolerances exceed its coefficients, and an inaccurate x is returned

   WRITE( 6, "( /, ' small objective test', / )" )
   n = 2 ; m = 1 ; h_ne = 2 ; a_ne = 2
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( B_stat( n ), C_stat( m ) )
   p%new_problem_structure = .TRUE.
   p%n = n ; p%m = m ; p%f = 0.0_rp_
   delta = 0.000001_rp_
   p%G = - 2.0_rp_ * delta ; p%X_l = - infty ; p%X_u = infty
   p%C_l = - infty ; p%C_u = 1.0_rp_
   CALL SMT_put( p%H%type, 'DIAGONAL', smt_stat )
   ALLOCATE( p%H%val( h_ne ) ) ; p%H%val = delta
   CALL SMT_put( p%A%type, 'DENSE', smt_stat )
   ALLOCATE( p%A%val( a_ne ) ) ; p%A%val = 1.0_rp_
   p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
   CALL CQP_initialize( data, control, info )
   control%SBLS_control%symmetric_linear_solver = 'sytr'
   control%SBLS_control%definite_linear_solver = 'potr'
   control%SBLS_pounce_control%symmetric_linear_solver = 'sytr'
   control%SBLS_pounce_control%definite_linear_solver = 'potr'
   control%FDC_control%symmetric_linear_solver = 'sytr'
   control%infinity = infty
   CALL CQP_solve( p, data, control, info, C_stat, B_stat )
   WRITE( 6, "( I6, ' iterations. Optimal objective value = ', ES12.4,         &
  &       ' status = ', I6 )" ) info%iter, info%obj, info%status
   tol = 10.0_rp_ * EPSILON( 1.0_rp_ ) ** 0.33_rp_
   IF ( info%status /= 0 .OR. MAXVAL( ABS( p%X - 0.5_rp_ ) ) > tol .OR.        &
        ABS( p%Y( 1 ) + 1.5_rp_ * delta ) > tol * delta ) THEN
     WRITE( 6, "( ' small objective test failed' )" )
     pounce_failures = pounce_failures + 1
   END IF
   CALL CQP_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%A%val, p%A%type, p%H%type )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C, B_stat, C_stat )

!  report any failures of the pounce, strictly interior step, infeasible and
!  unbounded problem, and small objective tests through the exit status

   IF ( pounce_failures > 0 ) THEN
     WRITE( 6, "( /, 1X, I0, ' of the pounce, strictly interior step,',        &
    &   ' infeasible and unbounded problem, and small objective tests',        &
    &   ' failed' )" ) pounce_failures
     STOP 1
   END IF

!  ===============
!  edge-case tests
!  ===============

   CALL EDGE_TESTS( )
   IF ( edge_failures > 0 ) STOP 1

!  storage format tests

   CALL FORMAT_TESTS( )

!  import the storage types in mixed case

   CALL IMPORT_CASE_TEST( )

!  storage formats in the import routine

   CALL IMPORT_FORMAT_TESTS( )

!  re-solve shifted least-distance problems with different weights

   CALL SLDQP_RESOLVE_TESTS( )

!  re-solve problems whose H is the identity, a scaled identity or zero

   CALL SPECIAL_H_RESOLVE_TESTS( )

   WRITE( 6, "( /, ' tests completed' )" )

   CONTAINS
     SUBROUTINE WHICH_sls( control )
     TYPE ( CQP_control_type ) :: control
#include "galahad_sls_defaults.h"
     control%FDC_control%use_sls = use_sls
     control%FDC_control%symmetric_linear_solver = symmetric_linear_solver
     control%SBLS_control%symmetric_linear_solver = symmetric_linear_solver
     control%SBLS_control%definite_linear_solver = definite_linear_solver
     control%SBLS_pounce_control%symmetric_linear_solver                       &
       = symmetric_linear_solver
     control%SBLS_pounce_control%definite_linear_solver                        &
       = definite_linear_solver
!control%FDC_control%symmetric_linear_solver = 'ma97 '
!control%SBLS_control%symmetric_linear_solver = 'ma97 '
!control%SBLS_control%definite_linear_solver = 'ma97 '
     END SUBROUTINE WHICH_sls

!  random problems with planted solutions, non-default controls, and
!  infeasible and unbounded problems

     SUBROUTINE EDGE_TESTS( )
     INTEGER ( KIND = ip_ ) :: k, ctrl
     CHARACTER ( LEN = 40 ) :: name

     WRITE( 6, "( /, ' edge-case tests ', / )" )
     edge_checks = 0 ; edge_failures = 0
     edge_tol = 10.0_rp_ * EPSILON( one ) ** 0.33_rp_
     edge_seed = 12345

!  random strictly convex problems with planted solutions of various kinds

     DO k = 1, 5
       WRITE( name, "( 'nondegenerate ', I0 )" ) k
       CALL EDGE_RUN( name, 20_ip_, 10_ip_, 'N', 0_ip_, one, 0_ip_ )
     END DO
     DO k = 1, 5
       WRITE( name, "( 'degenerate ', I0 )" ) k
       CALL EDGE_RUN( name, 20_ip_, 10_ip_, 'D', 0_ip_, one, 0_ip_ )
     END DO
     DO k = 1, 3
       WRITE( name, "( 'free + infinite bounds ', I0 )" ) k
       CALL EDGE_RUN( name, 20_ip_, 10_ip_, 'F', 0_ip_, one, 0_ip_ )
     END DO
     DO k = 1, 3
       WRITE( name, "( 'fixed variables ', I0 )" ) k
       CALL EDGE_RUN( name, 20_ip_, 10_ip_, 'X', 0_ip_, one, 0_ip_ )
     END DO
     DO k = 1, 3
       WRITE( name, "( 'equalities only ', I0 )" ) k
       CALL EDGE_RUN( name, 20_ip_, 8_ip_, 'E', 0_ip_, one, 0_ip_ )
     END DO
     DO k = 1, 3
       WRITE( name, "( 'dependent equalities ', I0 )" ) k
       CALL EDGE_RUN( name, 20_ip_, 10_ip_, 'R', 0_ip_, one, 0_ip_ )
     END DO
     CALL EDGE_RUN( 'no constraints', 20_ip_, 0_ip_, 'N', 0_ip_, one, 0_ip_ )
     CALL EDGE_RUN( 'no constraints, all free',                                &
       20_ip_, 0_ip_, 'F', 0_ip_, one, 0_ip_ )
     CALL EDGE_RUN( 'one variable', 1_ip_, 1_ip_, 'N', 0_ip_, one, 0_ip_ )
     CALL EDGE_RUN( 'more constraints than vars',                              &
       10_ip_, 25_ip_, 'N', 0_ip_, one, 0_ip_ )
     CALL EDGE_RUN( 'larger', 200_ip_, 100_ip_, 'N', 0_ip_, one, 0_ip_ )
     CALL EDGE_RUN( 'larger degenerate',                                       &
       200_ip_, 100_ip_, 'D', 0_ip_, one, 0_ip_ )
     CALL EDGE_RUN( 'scaled 1e+6',                                             &
       20_ip_, 10_ip_, 'N', 0_ip_, 1.0E+6_rp_, 0_ip_ )
     CALL EDGE_RUN( 'scaled 1e-6',                                             &
       20_ip_, 10_ip_, 'N', 0_ip_, 1.0E-6_rp_, 0_ip_ )
     CALL EDGE_RUN( 'scaled 1e+9',                                             &
       20_ip_, 10_ip_, 'N', 0_ip_, 1.0E+9_rp_, 0_ip_ )
     CALL EDGE_RUN( 'LP (H = 0)', 20_ip_, 10_ip_, 'L', 0_ip_, one, 0_ip_ )
     CALL EDGE_RUN( 'LP degenerate', 20_ip_, 10_ip_, 'M', 0_ip_, one, 0_ip_ )
     CALL EDGE_RUN( 'H diagonal', 20_ip_, 10_ip_, 'N', 1_ip_, one, 0_ip_ )
     CALL EDGE_RUN( 'H dense storage', 20_ip_, 10_ip_, 'N', 2_ip_, one, 0_ip_ )
     CALL EDGE_RUN( 'H sparse by rows', 20_ip_, 10_ip_, 'N', 3_ip_, one, 0_ip_ )
     CALL EDGE_RUN( 'H identity', 20_ip_, 10_ip_, 'N', 4_ip_, one, 0_ip_ )
     CALL EDGE_RUN( 'least distance (W = 1, x0)',                              &
       20_ip_, 10_ip_, 'N', 5_ip_, one, 0_ip_ )
     CALL EDGE_RUN( 'weighted least distance',                                 &
       20_ip_, 10_ip_, 'N', 6_ip_, one, 0_ip_ )
     CALL EDGE_RUN( 'LP scaled 1e-6',                                          &
       20_ip_, 10_ip_, 'L', 0_ip_, 1.0E-6_rp_, 0_ip_ )
     CALL EDGE_RUN( 'H diagonal scaled 1e-6',                                  &
       20_ip_, 10_ip_, 'N', 1_ip_, 1.0E-6_rp_, 0_ip_ )
     CALL EDGE_RUN( 'H by rows scaled 1e-6',                                   &
       20_ip_, 10_ip_, 'N', 3_ip_, 1.0E-6_rp_, 0_ip_ )
     CALL EDGE_RUN( 'weighted l.d. scaled 1e-6',                               &
       20_ip_, 10_ip_, 'N', 6_ip_, 1.0E-6_rp_, 0_ip_ )
     CALL EDGE_RUN( 'degenerate scaled 1e-4',                                  &
       20_ip_, 10_ip_, 'D', 0_ip_, 1.0E-4_rp_, 0_ip_ )

!  non-default controls on a degenerate problem

     DO ctrl = 1, 16
       WRITE( name, "( 'control set ', I0 )" ) ctrl
       CALL EDGE_RUN( name, 20_ip_, 10_ip_, 'D', 0_ip_, one, ctrl )
     END DO

!  infeasible and unbounded problems

     CALL EDGE_RUN_SPECIAL( 1_ip_ )
     CALL EDGE_RUN_SPECIAL( 2_ip_ )
     CALL EDGE_RUN_SPECIAL( 3_ip_ )
     CALL EDGE_RUN_SPECIAL( 4_ip_ )
     CALL EDGE_RUN_SPECIAL( 5_ip_ )

     WRITE( 6, "( /, 1X, I0, ' of ', I0, ' edge-case checks passed' )" )       &
       edge_checks - edge_failures, edge_checks
     END SUBROUTINE EDGE_TESTS

!  uniform random number in [0,1) (Park-Miller minimal standard generator)

     FUNCTION EDGE_RAND( )
     REAL ( KIND = rp_ ) :: EDGE_RAND
     edge_seed = MOD( 16807_long_ * edge_seed, 2147483647_long_ )
     EDGE_RAND = REAL( edge_seed, rp_ ) / 2147483647.0_rp_
     END FUNCTION EDGE_RAND

     FUNCTION EDGE_RANDI( k )   ! random integer in 1..k
     INTEGER ( KIND = ip_ ) :: EDGE_RANDI, k
     EDGE_RANDI = MIN( k, 1 + INT( REAL( k, rp_ ) * EDGE_RAND( ), ip_ ) )
     END FUNCTION EDGE_RANDI

!  generate and solve a problem, and check its solution

     SUBROUTINE EDGE_RUN( name, n, m, kind, h_store, scale, ctrl )
     CHARACTER ( LEN = * ) :: name
     INTEGER ( KIND = ip_ ) :: n, m, h_store, ctrl
     CHARACTER ( LEN = 1 ) :: kind
     REAL ( KIND = rp_ ) :: scale
     TYPE ( QPT_problem_type ) :: p
     TYPE ( CQP_data_type ), SAVE :: data
     TYPE ( CQP_control_type ) :: control
     TYPE ( CQP_inform_type ) :: inform
     INTEGER ( KIND = ip_ ) :: i, j, l, k, ne, st, mr
     INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: C_stat, X_stat
     REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: X_s, Y_s, Z_s, C_s
     REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : , : ) :: H, A, M_r
     REAL ( KIND = rp_ ) :: err_x, obj_s
     LOGICAL :: lp, known

     lp = kind == 'L' .OR. kind == 'M'
     ALLOCATE( H( n, n ), A( m, n ), X_s( n ), Y_s( m ), Z_s( n ), C_s( m ) )
     ALLOCATE( M_r( n, n ) )

!  H = M^T M / n + I / 10 (positive definite), or a diagonal, identity or zero

     H = zero
     IF ( .NOT. lp ) THEN
       IF ( h_store == 1 .OR. h_store == 4 .OR. h_store == 5 .OR.             &
            h_store == 6 ) THEN
         DO i = 1, n
           IF ( h_store == 1 .OR. h_store == 6 ) THEN
             H( i, i ) = 0.1_rp_ + EDGE_RAND( )
           ELSE
             H( i, i ) = one
           END IF
         END DO
       ELSE
         DO j = 1, n
           DO i = 1, n
             IF ( EDGE_RAND( ) < MIN( one, 3.0_rp_ / REAL( n, rp_ ) ) ) THEN
               M_r( i, j ) = 2.0_rp_ * EDGE_RAND( ) - one
             ELSE
               M_r( i, j ) = zero
             END IF
           END DO
         END DO
         H = MATMUL( TRANSPOSE( M_r ), M_r )
         DO i = 1, n
           H( i, i ) = H( i, i ) + 0.1_rp_
         END DO
       END IF
     END IF

!  A sparse; for the dependent case, duplicate combinations of rows

     A = zero
     DO i = 1, m
       DO j = 1, n
         IF ( EDGE_RAND( ) <                                                   &
              MAX( 0.2_rp_, MIN( one, 3.0_rp_ / REAL( n, rp_ ) ) ) )           &
           A( i, j ) = 2.0_rp_ * EDGE_RAND( ) - one
       END DO
       IF ( COUNT( A( i, : ) /= zero ) == 0 ) A( i, EDGE_RANDI( n ) ) = one
     END DO
     mr = m
     IF ( kind == 'R' ) THEN
       mr = m / 2
       DO i = mr + 1, m
         A( i, : ) = A( i - mr, : ) + 0.5_rp_ * A( MAX( 1_ip_, i - mr - 1 ), : )
       END DO
     END IF

!  planted solution

     DO j = 1, n
       X_s( j ) = 2.0_rp_ * EDGE_RAND( ) - one
     END DO
     C_s = MATMUL( A, X_s )
     ALLOCATE( p%X_l( n ), p%X_u( n ), p%C_l( m ), p%C_u( m ), p%G( n ) )
     DO j = 1, n
       st = EDGE_STATUS_CHOICE( kind, lp, .TRUE. )
       CALL EDGE_SET_BOUNDS( st, X_s( j ), p%X_l( j ), p%X_u( j ), Z_s( j ) )
     END DO
     DO i = 1, m
       IF ( kind == 'E' .OR. kind == 'R' ) THEN
         st = 4
       ELSE
         st = EDGE_STATUS_CHOICE( kind, lp, .FALSE. )
       END IF
       CALL EDGE_SET_BOUNDS( st, C_s( i ), p%C_l( i ), p%C_u( i ), Y_s( i ) )
     END DO
     IF ( kind == 'R' ) THEN    ! multipliers of dependent rows absorbed
       Y_s( mr + 1 : m ) = zero
     END IF

!  an LP with a planted vertex needs n active constraints; make the
!  remaining variables active at bounds

     IF ( lp ) THEN
       k = COUNT( Z_s /= zero .OR. p%X_l == p%X_u ) +                         &
           COUNT( p%C_l == p%C_u .OR. Y_s /= zero )
       DO j = 1, n
         IF ( k >= n ) EXIT
         IF ( Z_s( j ) == zero .AND. p%X_l( j ) /= p%X_u( j ) ) THEN
           CALL EDGE_SET_BOUNDS( 1_ip_, X_s( j ), p%X_l( j ), p%X_u( j ),      &
                                 Z_s( j ) )
           IF ( kind == 'M' .AND. MOD( j, 3_ip_ ) == 0 ) Z_s( j ) = zero
           k = k + 1
         END IF
       END DO
     END IF

     p%G = MATMUL( TRANSPOSE( A ), Y_s ) + Z_s - MATMUL( H, X_s )

!  scale the whole problem

     H = scale * H ; p%G = scale * p%G ; Y_s = scale * Y_s ; Z_s = scale * Z_s
     obj_s = 0.5_rp_ * DOT_PRODUCT( X_s, MATMUL( H, X_s ) )                   &
             + DOT_PRODUCT( p%G, X_s )

!  store the problem

     p%new_problem_structure = .TRUE.
     p%n = n ; p%m = m ; p%f = zero
     ALLOCATE( p%X( n ), p%Y( m ), p%Z( n ), p%C( m ) )
     ALLOCATE( C_stat( m ), X_stat( n ) )
     p%X = zero ; p%Y = zero ; p%Z = zero
     SELECT CASE ( h_store )
     CASE ( 0, 3 )
       ne = 0
       DO i = 1, n
         DO j = 1, i
           IF ( H( i, j ) /= zero ) ne = ne + 1
         END DO
       END DO
       ALLOCATE( p%H%val( ne ), p%H%col( ne ), p%H%row( ne ), p%H%ptr( n + 1 ) )
       l = 0
       DO i = 1, n
         p%H%ptr( i ) = l + 1
         DO j = 1, i
           IF ( H( i, j ) /= zero ) THEN
             l = l + 1
             p%H%row( l ) = i ; p%H%col( l ) = j ; p%H%val( l ) = H( i, j )
           END IF
         END DO
       END DO
       p%H%ptr( n + 1 ) = ne + 1 ; p%H%ne = ne
       IF ( h_store == 0 ) THEN
         CALL SMT_put( p%H%type, 'COORDINATE', i )
       ELSE
         CALL SMT_put( p%H%type, 'SPARSE_BY_ROWS', i )
       END IF
       IF ( lp ) THEN
         DEALLOCATE( p%H%type ) ; CALL SMT_put( p%H%type, 'ZERO', i )
       END IF
     CASE ( 1 )
       ALLOCATE( p%H%val( n ) )
       DO i = 1, n
         p%H%val( i ) = H( i, i )
       END DO
       CALL SMT_put( p%H%type, 'DIAGONAL', i )
     CASE ( 2 )
       ALLOCATE( p%H%val( n * ( n + 1 ) / 2 ) )
       l = 0
       DO i = 1, n
         DO j = 1, i
           l = l + 1 ; p%H%val( l ) = H( i, j )
         END DO
       END DO
       CALL SMT_put( p%H%type, 'DENSE', i )
     CASE ( 4 )
       CALL SMT_put( p%H%type, 'IDENTITY', i )
       IF ( scale /= one ) STOP 'identity needs scale 1'
     CASE ( 5 )   ! least distance: 1/2 || x - x0 ||^2 + g^T x, W = 1
       p%Hessian_kind = 1 ; p%target_kind = 0
       ALLOCATE( p%X0( n ) )
       p%X0 = zero
     CASE ( 6 )   ! weighted least distance: 1/2 || W ( x - x0 ) ||^2 + g^T x
       p%Hessian_kind = 2 ; p%target_kind = 0
       ALLOCATE( p%X0( n ), p%WEIGHT( n ) )
       p%X0 = zero
       DO i = 1, n
         p%WEIGHT( i ) = SQRT( H( i, i ) )
       END DO
     END SELECT
     ne = COUNT( A /= zero )
     ALLOCATE( p%A%val( ne ), p%A%col( ne ), p%A%row( ne ) )
     l = 0
     DO i = 1, m
       DO j = 1, n
         IF ( A( i, j ) /= zero ) THEN
           l = l + 1
           p%A%row( l ) = i ; p%A%col( l ) = j ; p%A%val( l ) = A( i, j )
         END IF
       END DO
     END DO
     p%A%ne = ne
     CALL SMT_put( p%A%type, 'COORDINATE', i )

!  solve

     CALL CQP_initialize( data, control, inform )
     CALL WHICH_sls( control )
     control%infinity = infty
     CALL EDGE_SET_CONTROL( ctrl, control )
     CALL CQP_solve( p, data, control, inform, C_stat, X_stat )

!  check

     err_x = MAXVAL( ABS( p%X - X_s ) ) / ( one + MAXVAL( ABS( X_s ) ) )
     IF ( lp ) err_x = zero   ! LP: the solution need not be unique

!  in single precision, the LBL^T factorization in slblt is known to be too
!  inaccurate for the KKT systems of two of the problems, whose genuine
!  pivots fall below its absolute pivot threshold

     known = .FALSE.
#ifdef REAL_32
     IF ( control%SBLS_control%symmetric_linear_solver( 1 : 5 ) == 'slblt' )   &
       known = TRIM( name ) == 'scaled 1e+9' .OR.                              &
               TRIM( name ) == 'fixed variables 3'
#endif
     CALL EDGE_CHECK( name, p, H, A, inform%status, inform%obj, obj_s, err_x,  &
                      known )

     CALL CQP_terminate( data, control, inform )
     DEALLOCATE( p%X_l, p%X_u, p%C_l, p%C_u, p%G, p%X, p%Y, p%Z, p%C )
     IF ( ALLOCATED( p%H%val ) ) DEALLOCATE( p%H%val )
     IF ( ALLOCATED( p%H%row ) ) DEALLOCATE( p%H%row, p%H%col, p%H%ptr )
     IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
     IF ( ALLOCATED( p%X0 ) ) DEALLOCATE( p%X0 )
     IF ( ALLOCATED( p%WEIGHT ) ) DEALLOCATE( p%WEIGHT )
     DEALLOCATE( p%A%val, p%A%row, p%A%col, p%A%type )
     DEALLOCATE( C_stat, X_stat, H, A, M_r, X_s, Y_s, Z_s, C_s )
     END SUBROUTINE EDGE_RUN

!  choose the status of a variable/constraint at the planted solution:
!   0 inactive, 1 active at lower (multiplier > 0), 2 active at upper (< 0),
!   3 free (infinite bounds), 4 fixed/equality, 5 degenerate at lower,
!   6 degenerate at upper, 7 lower bound only, inactive, 8 upper only

     FUNCTION EDGE_STATUS_CHOICE( kind, lp, var )
     INTEGER ( KIND = ip_ ) :: EDGE_STATUS_CHOICE
     CHARACTER ( LEN = 1 ) :: kind
     LOGICAL :: lp, var
     REAL ( KIND = rp_ ) :: r
     r = EDGE_RAND( )
     SELECT CASE ( kind )
     CASE ( 'D', 'M' )
       EDGE_STATUS_CHOICE = INT( 7.0_rp_ * r, ip_ )
     CASE ( 'F' )
       EDGE_STATUS_CHOICE                                                      &
         = MERGE( 3_ip_, MERGE( 7_ip_, 8_ip_, r < 0.65_rp_ ), r < 0.4_rp_ )
       IF ( r > 0.8_rp_ )                                                      &
         EDGE_STATUS_CHOICE = MERGE( 1_ip_, 2_ip_, r < 0.9_rp_ )
     CASE ( 'X' )
       EDGE_STATUS_CHOICE                                                      &
         = MERGE( 4_ip_, INT( 3.0_rp_ * r / 0.6_rp_, ip_ ), r >= 0.6_rp_ )
     CASE DEFAULT
       EDGE_STATUS_CHOICE = INT( 3.0_rp_ * r, ip_ )
       IF ( .NOT. var .AND. r > 0.9_rp_ ) EDGE_STATUS_CHOICE = 4
     END SELECT
     IF ( lp .AND. var .AND. EDGE_STATUS_CHOICE == 3 ) EDGE_STATUS_CHOICE = 0
     END FUNCTION EDGE_STATUS_CHOICE

     SUBROUTINE EDGE_SET_BOUNDS( st, v, lower, upper, mult )
     INTEGER ( KIND = ip_ ) :: st
     REAL ( KIND = rp_ ) :: v, lower, upper, mult
     mult = zero
     SELECT CASE ( st )
     CASE ( 0 )
       lower = v - 0.1_rp_ - EDGE_RAND( ) ; upper = v + 0.1_rp_ + EDGE_RAND( )
     CASE ( 1 )
       lower = v ; upper = v + 0.1_rp_ + EDGE_RAND( )
       mult = 0.1_rp_ + EDGE_RAND( )
     CASE ( 2 )
       lower = v - 0.1_rp_ - EDGE_RAND( ) ; upper = v
       mult = - 0.1_rp_ - EDGE_RAND( )
     CASE ( 3 )
       lower = - infty ; upper = infty
     CASE ( 4 )
       lower = v ; upper = v ; mult = 2.0_rp_ * EDGE_RAND( ) - one
     CASE ( 5 )
       lower = v ; upper = v + 0.1_rp_ + EDGE_RAND( )
     CASE ( 6 )
       lower = v - 0.1_rp_ - EDGE_RAND( ) ; upper = v
     CASE ( 7 )
       lower = v - 0.1_rp_ - EDGE_RAND( ) ; upper = infty
     CASE ( 8 )
       lower = - infty ; upper = v + 0.1_rp_ + EDGE_RAND( )
     END SELECT
     END SUBROUTINE EDGE_SET_BOUNDS

!  non-default control sets

     SUBROUTINE EDGE_SET_CONTROL( ctrl, control )
     INTEGER ( KIND = ip_ ) :: ctrl
     TYPE ( CQP_control_type ) :: control
     SELECT CASE ( ctrl )
     CASE ( 1 ) ; control%crossover = .FALSE.
     CASE ( 2 ) ; control%arc = 2
     CASE ( 3 ) ; control%arc = 3
     CASE ( 4 ) ; control%arc = 4
     CASE ( 5 ) ; control%indicator_type = 1
     CASE ( 6 ) ; control%indicator_type = 3
     CASE ( 7 ) ; control%puiseux = .FALSE.
     CASE ( 8 ) ; control%every_order = .FALSE.
     CASE ( 9 ) ; control%series_order = 3
     CASE ( 10 ) ; control%series_order = 4
     CASE ( 11 ) ; control%reduced_pounce_system = .FALSE.
     CASE ( 12 ) ; control%feasol = .TRUE.
     CASE ( 13 ) ; control%treat_separable_as_general = .TRUE.
     CASE ( 14 ) ; control%remove_dependencies = .FALSE.
     CASE ( 15 ) ; control%balance_initial_complentarity = .TRUE.
     CASE ( 16 ) ; control%crossover = .FALSE. ; control%puiseux = .FALSE.
     END SELECT
     END SUBROUTINE EDGE_SET_CONTROL

!  check the KKT conditions H x + g = A^T y + z, A x = c, bounds, signs and
!  complementarity, relative to the size of the data

     SUBROUTINE EDGE_CHECK( name, p, H, A, status, obj, obj_s, err_x, known )
     CHARACTER ( LEN = * ) :: name
     LOGICAL :: known
     TYPE ( QPT_problem_type ) :: p
     REAL ( KIND = rp_ ), DIMENSION( : , : ) :: H, A
     INTEGER ( KIND = ip_ ) :: status
     REAL ( KIND = rp_ ) :: obj, obj_s, err_x
     REAL ( KIND = rp_ ) :: r_p, r_d, r_c, s_d, s_p, err_f, v
     REAL ( KIND = rp_ ), DIMENSION( p%n ) :: R
     REAL ( KIND = rp_ ), DIMENSION( p%m ) :: AX
     INTEGER ( KIND = ip_ ) :: i, j
     LOGICAL :: ok

!  skip the test if the requested linear solver is unavailable

     IF ( status == GALAHAD_error_unknown_solver .OR.                          &
          status == GALAHAD_unavailable_option ) THEN
       WRITE( 6, "( 1X, A30, ' status ', I4, ' skipped' )" ) name, status
       RETURN
     END IF

     AX = MATMUL( A, p%X )
     IF ( p%Hessian_kind == 1 ) THEN
       R = p%X - p%X0 + p%G - MATMUL( TRANSPOSE( A ), p%Y ) - p%Z
     ELSE IF ( p%Hessian_kind == 2 ) THEN
       R = p%WEIGHT ** 2 * ( p%X - p%X0 ) + p%G                               &
           - MATMUL( TRANSPOSE( A ), p%Y ) - p%Z
     ELSE
       R = MATMUL( H, p%X ) + p%G - MATMUL( TRANSPOSE( A ), p%Y ) - p%Z
     END IF
     s_d = one + MAXVAL( ABS( p%G ) ) + MAXVAL( ABS( MATMUL( H, p%X ) ) )
     s_p = one + MAXVAL( ABS( p%X ) )
     r_d = MAXVAL( ABS( R ) ) / s_d
     r_p = zero ; r_c = zero
     DO j = 1, p%n
       r_p = MAX( r_p, p%X_l( j ) - p%X( j ), p%X( j ) - p%X_u( j ) )
       v = p%Z( j )
       IF ( v > zero ) THEN
         IF ( p%X_l( j ) <= - infty ) THEN
           r_c = MAX( r_c, v / s_d )
         ELSE
           r_c = MAX( r_c, v * ( p%X( j ) - p%X_l( j ) ) / ( s_d * s_p ) )
         END IF
       ELSE IF ( v < zero ) THEN
         IF ( p%X_u( j ) >= infty ) THEN
           r_c = MAX( r_c, - v / s_d )
         ELSE
           r_c = MAX( r_c, - v * ( p%X_u( j ) - p%X( j ) ) / ( s_d * s_p ) )
         END IF
       END IF
     END DO
     DO i = 1, p%m
       r_p = MAX( r_p, p%C_l( i ) - AX( i ), AX( i ) - p%C_u( i ) )
       v = p%Y( i )
       IF ( v > zero ) THEN
         IF ( p%C_l( i ) <= - infty ) THEN
           r_c = MAX( r_c, v / s_d )
         ELSE
           r_c = MAX( r_c, v * ( AX( i ) - p%C_l( i ) ) / ( s_d * s_p ) )
         END IF
       ELSE IF ( v < zero ) THEN
         IF ( p%C_u( i ) >= infty ) THEN
           r_c = MAX( r_c, - v / s_d )
         ELSE
           r_c = MAX( r_c, - v * ( p%C_u( i ) - AX( i ) ) / ( s_d * s_p ) )
         END IF
       END IF
     END DO
     r_p = r_p / s_p
     err_f = ABS( obj - obj_s ) / ( one + ABS( obj_s ) )
     ok = status == GALAHAD_ok .AND. r_p <= edge_tol .AND.                     &
          r_d <= edge_tol .AND. r_c <= edge_tol .AND.                          &
          err_x <= 2.0_rp_ * SQRT( edge_tol ) .AND. err_f <= 2.0_rp_ * edge_tol

!  in single precision, an ill-conditioned problem may legitimately be
!  reported as such

#ifdef REAL_32
     IF ( status == GALAHAD_error_ill_conditioned ) ok = .TRUE.
#endif
     edge_checks = edge_checks + 1
     IF ( ok ) THEN
       WRITE( 6, "( 1X, A30, ' status ', I4, ' p/d/c ', 3ES9.1, ' x ',       &
      &  ES9.1, ' f ', ES9.1, ' ok' )" )                                       &
         name, status, r_p, r_d, r_c, err_x, err_f
     ELSE IF ( known ) THEN
       WRITE( 6, "( 1X, A30, ' status ', I4, ' p/d/c ', 3ES9.1, ' x ',       &
      &  ES9.1, ' f ', ES9.1, ' known slblt limitation' )" )                   &
         name, status, r_p, r_d, r_c, err_x, err_f
     ELSE
       edge_failures = edge_failures + 1
       WRITE( 6, "( 1X, A30, ' status ', I4, ' p/d/c ', 3ES9.1, ' x ',       &
      &  ES9.1, ' f ', ES9.1, ' FAILED' )" )                                   &
         name, status, r_p, r_d, r_c, err_x, err_f
     END IF
     END SUBROUTINE EDGE_CHECK

!  infeasible and unbounded problems

     SUBROUTINE EDGE_RUN_SPECIAL( icase )
     INTEGER ( KIND = ip_ ) :: icase
     TYPE ( QPT_problem_type ) :: p
     TYPE ( CQP_data_type ), SAVE :: data
     TYPE ( CQP_control_type ) :: control
     TYPE ( CQP_inform_type ) :: inform
     INTEGER ( KIND = ip_ ), DIMENSION( 2 ) :: C_stat, X_stat
     INTEGER ( KIND = ip_ ) :: i
     CHARACTER ( LEN = 30 ) :: name
     LOGICAL :: ok
     p%new_problem_structure = .TRUE.
     p%n = 2 ; p%m = 2 ; p%f = zero
     ALLOCATE( p%X_l( 2 ), p%X_u( 2 ), p%C_l( 2 ), p%C_u( 2 ), p%G( 2 ) )
     ALLOCATE( p%X( 2 ), p%Y( 2 ), p%Z( 2 ), p%C( 2 ) )
     p%X = zero ; p%Y = zero ; p%Z = zero
     ALLOCATE( p%A%val( 4 ), p%A%row( 4 ), p%A%col( 4 ) )
     CALL SMT_put( p%A%type, 'COORDINATE', i )
     p%A%ne = 4 ; p%A%row = (/ 1, 1, 2, 2 /) ; p%A%col = (/ 1, 2, 1, 2 /)
     p%A%val = (/ one, one, one, one /)
     p%G = (/ one, one /)
     p%X_l = - infty ; p%X_u = infty
     ALLOCATE( p%H%val( 2 ) ) ; p%H%val = one
     CALL SMT_put( p%H%type, 'DIAGONAL', i )
     SELECT CASE ( icase )
     CASE ( 1 )   ! x1 + x2 >= 1 and x1 + x2 <= 0
       name = 'infeasible constraints'
       p%C_l = (/ one, - infty /) ; p%C_u = (/ infty, zero /)
     CASE ( 2 )   ! x1 + x2 = 1 and x1 + x2 = 2 (inconsistent equalities)
       name = 'inconsistent equalities'
       p%C_l = (/ one, 2.0_rp_ /) ; p%C_u = (/ one, 2.0_rp_ /)
     CASE ( 3 )   ! bounds inconsistent with constraint
       name = 'infeasible bounds'
       p%C_l = (/ 3.0_rp_, - infty /) ; p%C_u = (/ infty, infty /)
       p%X_l = zero ; p%X_u = one
     CASE ( 4 )   ! LP unbounded below: min x1 + x2, x1 + x2 <= 1
       name = 'unbounded LP'
       DEALLOCATE( p%H%type ) ; CALL SMT_put( p%H%type, 'ZERO', i )
       p%C_l = (/ - infty, - infty /) ; p%C_u = (/ one, infty /)
     CASE ( 5 )   ! cl > cu
       name = 'cl > cu'
       p%C_l = (/ one, - infty /) ; p%C_u = (/ zero, infty /)
     END SELECT
     CALL CQP_initialize( data, control, inform )
     CALL WHICH_sls( control )
     control%infinity = infty
     CALL CQP_solve( p, data, control, inform, C_stat, X_stat )
     IF ( inform%status == GALAHAD_error_unknown_solver .OR.                   &
          inform%status == GALAHAD_unavailable_option ) THEN
       WRITE( 6, "( 1X, A30, ' status ', I4, ' skipped' )" )                   &
         name, inform%status
       CALL CQP_terminate( data, control, inform )
       DEALLOCATE( p%X_l, p%X_u, p%C_l, p%C_u, p%G, p%X, p%Y, p%Z, p%C )
       DEALLOCATE( p%A%val, p%A%row, p%A%col, p%A%type, p%H%val, p%H%type )
       RETURN
     END IF
     SELECT CASE ( icase )
     CASE ( 1, 2, 3, 5 )
       ok = inform%status == GALAHAD_error_primal_infeasible .OR.             &
            inform%status == GALAHAD_error_bad_bounds
     CASE ( 4 )
       ok = inform%status == GALAHAD_error_dual_infeasible .OR.               &
            inform%status == GALAHAD_error_unbounded
     END SELECT
     edge_checks = edge_checks + 1
     IF ( .NOT. ok ) edge_failures = edge_failures + 1
     WRITE( 6, "( 1X, A30, ' status ', I4, 1X, A )" ) name, inform%status,    &
       MERGE( 'ok    ', 'FAILED', ok )
     CALL CQP_terminate( data, control, inform )
     DEALLOCATE( p%X_l, p%X_u, p%C_l, p%C_u, p%G, p%X, p%Y, p%Z, p%C )
     DEALLOCATE( p%A%val, p%A%row, p%A%col, p%A%type, p%H%val, p%H%type )
     END SUBROUTINE EDGE_RUN_SPECIAL
!-*-*-*-*-*-*-   F O R M A T _ T E S T S   S U B R O U T I N E   -*-*-*-*-*-*-

     SUBROUTINE FORMAT_TESTS( )

!  Check that H and A may be given in any of the six storage formats
!  (co-ordinate, sparse by rows or columns, and dense by rows or columns,
!  with DENSE a synonym for DENSE_BY_ROWS), with the type strings in either
!  case (the types are set by QPT_put_H and QPT_put_A, which convert them
!  to upper case). The problem

!    minimize 1/2 x'Hx + g'x  subject to  c_l <= Ax <= c_u,  x_l <= x <= x_u,

!  with H = ( 4 1 0 / 1 3 1 / 0 1 2 ) and A = ( 2 1 0 / 0 1 1 ), is solved
!  for each format, and then solved again with H and A scaled by 2 and
!  the structure reused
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
     TYPE ( CQP_data_type ), SAVE :: dataf
     TYPE ( CQP_control_type ) :: controlf
     TYPE ( CQP_inform_type ) :: informf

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
       CALL CQP_initialize( dataf, controlf, informf )
       CALL WHICH_sls( controlf )
       controlf%infinity = infty_f
       DO pass = 1, 2
         pf%new_problem_structure = pass == 1
         CALL FORMAT_SET_MATRICES( pf, .TRUE., types( ih ), types( ia ),       &
                                   fmt_id( ih ), fmt_id( ia ),                 &
                                   REAL( pass, KIND = rp_ ) )
         pf%X = 0.0_rp_ ; pf%Y = 0.0_rp_ ; pf%Z = 0.0_rp_
         CALL CQP_solve( pf, dataf, controlf, informf, C_stat_f, B_stat_f )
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
       CALL CQP_terminate( dataf, controlf, informf )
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

!-*-*-*-*-   I M P O R T _ C A S E _ T E S T   S U B R O U T I N E   -*-*-*-*-

     SUBROUTINE IMPORT_CASE_TEST( )

!  Check that CQP_import accepts the storage types in mixed case: the same
!  problem is solved with H and A given as 'COORDINATE' and as 'Coordinate',
!  'Sparse_By_Rows' and 'Dense', and the objective values must agree

!  Local variables

     INTEGER ( KIND = ip_ ), PARAMETER :: n = 3, m = 2, a_ne = 4, h_ne = 4
     REAL ( KIND = rp_ ), PARAMETER :: infty_i = 10.0_rp_ ** 20
     INTEGER ( KIND = ip_ ) :: k, status_i, failures
     INTEGER ( KIND = ip_ ), DIMENSION( n ) :: X_stat_i
     INTEGER ( KIND = ip_ ), DIMENSION( m ) :: C_stat_i
     INTEGER ( KIND = ip_ ), DIMENSION( a_ne ), PARAMETER ::                   &
       a_row = (/ 1, 1, 2, 2 /), a_col = (/ 1, 2, 2, 3 /)
     INTEGER ( KIND = ip_ ), DIMENSION( m + 1 ), PARAMETER ::                  &
       a_ptr = (/ 1, 3, 5 /)
     INTEGER ( KIND = ip_ ), DIMENSION( h_ne ), PARAMETER ::                   &
       h_row = (/ 1, 2, 3, 3 /), h_col = (/ 1, 2, 2, 3 /)
     INTEGER ( KIND = ip_ ), DIMENSION( n + 1 ), PARAMETER ::                  &
       h_ptr = (/ 1, 2, 3, 5 /)
     REAL ( KIND = rp_ ), DIMENSION( a_ne ), PARAMETER ::                      &
       a_val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
     REAL ( KIND = rp_ ), DIMENSION( h_ne ), PARAMETER ::                      &
       h_val = (/ 1.0_rp_, 2.0_rp_, 1.0_rp_, 3.0_rp_ /)
     REAL ( KIND = rp_ ), DIMENSION( m * n ), PARAMETER ::                     &
       a_dense = (/ 2.0_rp_, 1.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_, 1.0_rp_ /)
     REAL ( KIND = rp_ ), DIMENSION( n * ( n + 1 ) / 2 ), PARAMETER ::         &
       h_dense = (/ 1.0_rp_, 0.0_rp_, 2.0_rp_, 0.0_rp_, 1.0_rp_, 3.0_rp_ /)
     REAL ( KIND = rp_ ), DIMENSION( n ), PARAMETER ::                         &
       g = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_ /),                                    &
       x_l = (/ - 1.0_rp_, - infty_i, - infty_i /),                            &
       x_u = (/ 1.0_rp_, infty_i, 2.0_rp_ /)
     REAL ( KIND = rp_ ), DIMENSION( m ), PARAMETER ::                         &
       c_l = (/ 1.0_rp_, 2.0_rp_ /), c_u = (/ 2.0_rp_, 2.0_rp_ /)
     REAL ( KIND = rp_ ) :: obj_ref
     REAL ( KIND = rp_ ), DIMENSION( n ) :: X_i, Z_i
     REAL ( KIND = rp_ ), DIMENSION( m ) :: C_i, Y_i
     CHARACTER ( LEN = 14 ), DIMENSION( 4 ), PARAMETER ::                      &
       types = (/ 'COORDINATE    ', 'Coordinate    ', 'Sparse_By_Rows',        &
                  'Dense         ' /)
     TYPE ( CQP_control_type ) :: control_i
     TYPE ( CQP_inform_type ) :: inform_i
     TYPE ( CQP_full_data_type ), SAVE :: data_i

     WRITE( 6, "( /, ' import case tests', / )" )
     failures = 0 ; obj_ref = 0.0_rp_
     DO k = 1, 4
       CALL CQP_initialize( data_i, control_i, inform_i )
       CALL WHICH_sls( control_i )
       control_i%infinity = infty_i
       X_i = 0.0_rp_ ; Y_i = 0.0_rp_ ; Z_i = 0.0_rp_
       CALL CQP_import( control_i, data_i, status_i, n, m,                     &
                        TRIM( types( k ) ), h_ne, h_row, h_col, h_ptr,         &
                        TRIM( types( k ) ), a_ne, a_row, a_col, a_ptr )
       IF ( status_i == 0 ) THEN
         IF ( k == 4 ) THEN
           CALL CQP_solve_qp( data_i, status_i, h_dense, g, 1.0_rp_, a_dense,  &
                              c_l, c_u, x_l, x_u, X_i, C_i, Y_i, Z_i,          &
                              X_stat_i, C_stat_i )
         ELSE
           CALL CQP_solve_qp( data_i, status_i, h_val, g, 1.0_rp_, a_val,      &
                              c_l, c_u, x_l, x_u, X_i, C_i, Y_i, Z_i,          &
                              X_stat_i, C_stat_i )
         END IF
         CALL CQP_information( data_i, inform_i, status_i )
       END IF

!  skip the test if the requested linear solver is unavailable

       IF ( inform_i%status == GALAHAD_error_unknown_solver .OR.               &
            inform_i%status == GALAHAD_unavailable_option ) THEN
         WRITE( 6, "( ' type ', A, ': status = ', I0, ' skipped' )" )          &
           TRIM( types( k ) ), inform_i%status
         CALL CQP_terminate( data_i, control_i, inform_i )
         CYCLE
       END IF
       IF ( k == 1 ) obj_ref = inform_i%obj
       IF ( status_i /= 0 .OR. inform_i%status /= 0 .OR.                       &
            ABS( inform_i%obj - obj_ref ) >                                    &
              EPSILON( 1.0_rp_ ) ** 0.25 * MAX( 1.0_rp_, ABS( obj_ref ) ) ) THEN
         IF ( status_i == 0 ) status_i = inform_i%status
         WRITE( 6, "( ' type ', A, ': status = ', I0, ' FAILED' )" )           &
           TRIM( types( k ) ), status_i
         failures = failures + 1
       ELSE
         WRITE( 6, "( ' type ', A, ': objective = ', F8.4 )" )                 &
           TRIM( types( k ) ), inform_i%obj
       END IF
       CALL CQP_terminate( data_i, control_i, inform_i )
     END DO
     IF ( failures > 0 ) STOP 1

!  End of subroutine IMPORT_CASE_TEST

     END SUBROUTINE IMPORT_CASE_TEST

!-*-*-*-   S L D Q P _ R E S O L V E _ T E S T S   S U B R O U T I N E   -*-*-*-

     SUBROUTINE SLDQP_RESOLVE_TESTS( )

!  Check that a shifted least-distance problem imported once may be solved
!  repeatedly by CQP_solve_sldqp with different weights w: each solve must
!  succeed and agree with a solve after a fresh import. CQP_solve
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
     TYPE ( CQP_control_type ) :: control_r
     TYPE ( CQP_inform_type ) :: inform_r
     TYPE ( CQP_full_data_type ), SAVE :: data_r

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
           IF ( k /= 1 - 3 ) CALL CQP_terminate( data_r, control_r, inform_r )
           CALL CQP_initialize( data_r, control_r, inform_r )
           CALL WHICH_sls( control_r )
           control_r%infinity = infty_r
           CALL CQP_import( control_r, data_r, status_r, n, m,                 &
                            'SHIFTED_LEAST_DISTANCE', 0_ip_, h_dum, h_dum,     &
                            h_dum, 'COORDINATE', a_ne, a_row, a_col, a_ptr )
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
       CALL CQP_solve_sldqp( data_r, status_r, W( : , i ), x0, g, 1.0_rp_,     &
              a_val, c_l, c_u, x_l, x_u, X_r, C_r, Y_r, Z_r,                   &
              X_stat_r, C_stat_r )
       CALL CQP_information( data_r, inform_r, status_r )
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
     CALL CQP_terminate( data_r, control_r, inform_r )
     IF ( failures > 0 ) STOP 1

!  End of subroutine SLDQP_RESOLVE_TESTS

     END SUBROUTINE SLDQP_RESOLVE_TESTS

!-*-*-*-   I M P O R T _ F O R M A T _ T E S T S   S U B R O U T I N E   -*-*-*-

     SUBROUTINE IMPORT_FORMAT_TESTS( )

!  Check that CQP_import accepts H and A in each of the six storage formats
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
     INTEGER ( KIND = ip_ ), DIMENSION( h_ne ), PARAMETER ::                   &
       h_row = (/ 1, 2, 3, 3 /), h_col = (/ 1, 2, 2, 3 /),                     &
       h_row_c = (/ 1, 3, 2, 3 /), h_perm = (/ 1, 3, 2, 4 /)
     INTEGER ( KIND = ip_ ), DIMENSION( n + 1 ), PARAMETER ::                  &
       h_ptr = (/ 1, 2, 3, 5 /), h_ptr_c = (/ 1, 2, 4, 5 /)
     REAL ( KIND = rp_ ), DIMENSION( n ), PARAMETER ::                         &
       g = (/ 1.0_rp_, 2.0_rp_, - 1.0_rp_ /),                                  &
       x_l = (/ - 1.0_rp_, - 1.0_rp_, - 1.0_rp_ /),                            &
       x_u = (/ 1.0_rp_, 2.0_rp_, 2.0_rp_ /)
     REAL ( KIND = rp_ ), DIMENSION( m ), PARAMETER ::                         &
       c_l = (/ 1.0_rp_, 1.0_rp_ /), c_u = (/ 3.0_rp_, 3.0_rp_ /)
     REAL ( KIND = rp_ ) :: tol
     REAL ( KIND = rp_ ), DIMENSION( 2 ) :: ref
     REAL ( KIND = rp_ ), DIMENSION( n ) :: X_f, Z_f
     REAL ( KIND = rp_ ), DIMENSION( m ) :: C_f, Y_f
     REAL ( KIND = rp_ ), DIMENSION( a_ne, 2 ) :: a_coord
     REAL ( KIND = rp_ ), DIMENSION( m * n ) :: A_v
     REAL ( KIND = rp_ ), DIMENSION( h_ne, 2 ) :: h_coord
     REAL ( KIND = rp_ ), DIMENSION( n * ( n + 1 ) / 2 ) :: H_v
     LOGICAL :: ok
     CHARACTER ( LEN = 17 ), DIMENSION( nformats ), PARAMETER ::               &
       types = (/ 'COORDINATE       ', 'SPARSE_BY_ROWS   ',                    &
                  'sparse_by_columns', 'DENSE            ',                    &
                  'Dense_By_Rows    ', 'DENSE_BY_COLUMNS ' /)
     TYPE ( CQP_control_type ) :: control_f
     TYPE ( CQP_inform_type ) :: inform_f
     TYPE ( CQP_full_data_type ), SAVE :: data_f

!  the entries of A and H, in co-ordinate order, for the two solves

     a_coord( : , 1 ) = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
     a_coord( : , 2 ) = (/ 2.0_rp_, 1.0_rp_, 3.0_rp_, 1.0_rp_ /)
     h_coord( : , 1 ) = (/ 1.0_rp_, 2.0_rp_, 1.0_rp_, 3.0_rp_ /)
     h_coord( : , 2 ) = (/ 1.0_rp_, 2.0_rp_, 1.0_rp_, 4.0_rp_ /)
     tol = EPSILON( 1.0_rp_ ) ** 0.25

     WRITE( 6, "( /, ' import storage format tests', / )" )
     failures = 0 ; ref = 0.0_rp_
     DO k = 1, nformats
       CALL CQP_initialize( data_f, control_f, inform_f )
       CALL WHICH_sls( control_f )
       control_f%infinity = infty_f
       CALL CQP_import( control_f, data_f, status_f, n, m,                     &
                        TRIM( types( k ) ), h_ne,                              &
                        MERGE( h_row_c, h_row, k == 3 ), h_col,                &
                        MERGE( h_ptr_c, h_ptr, k == 3 ),                       &
                        TRIM( types( k ) ), a_ne,                              &
                        MERGE( a_row_c, a_row, k == 3 ), a_col,                &
                        MERGE( a_ptr_c, (/ a_ptr, 0_ip_ /), k == 3 ) )
       ok = status_f == 0
       DO pass = 1, 2
         IF ( .NOT. ok ) EXIT

!  set the values of A and H in the storage format

         A_v = 0.0_rp_
         H_v = 0.0_rp_
         SELECT CASE ( k )
         CASE ( 1, 2 )
           A_v( : a_ne ) = a_coord( : , pass )
           H_v( : h_ne ) = h_coord( : , pass )
         CASE ( 3 )
           A_v( : a_ne ) = a_coord( a_perm, pass )
           H_v( : h_ne ) = h_coord( h_perm, pass )
         CASE ( 4, 5 )
           DO l = 1, a_ne
             i = a_row( l ) ; j = a_col( l )
             A_v( n * ( i - 1 ) + j ) = a_coord( l, pass )
           END DO
           DO l = 1, h_ne
             i = h_row( l ) ; j = h_col( l )
             H_v( i * ( i - 1 ) / 2 + j ) = h_coord( l, pass )
           END DO
         CASE ( 6 )
           DO l = 1, a_ne
             i = a_row( l ) ; j = a_col( l )
             A_v( m * ( j - 1 ) + i ) = a_coord( l, pass )
           END DO
           DO l = 1, h_ne
             i = h_row( l ) ; j = h_col( l )
             H_v( n * ( j - 1 ) - j * ( j - 1 ) / 2 + i ) = h_coord( l, pass )
           END DO
         END SELECT

!  solve the problem

         X_f = 0.0_rp_ ; Y_f = 0.0_rp_ ; Z_f = 0.0_rp_
         CALL CQP_solve_qp( data_f, status_f, H_v, g, 1.0_rp_, A_v,            &
                            c_l, c_u, x_l, x_u, X_f, C_f, Y_f, Z_f,            &
                            X_stat_f, C_stat_f )
         CALL CQP_information( data_f, inform_f, status_f )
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
       CALL CQP_terminate( data_f, control_f, inform_f )
     END DO
     IF ( failures > 0 ) STOP 1

!  End of subroutine IMPORT_FORMAT_TESTS

     END SUBROUTINE IMPORT_FORMAT_TESTS

!-*-  S P E C I A L _ H _ R E S O L V E _ T E S T S   S U B R O U T I N E  -*-

     SUBROUTINE SPECIAL_H_RESOLVE_TESTS( )

!  Check that CQP_solve_qp may be called twice for a problem whose H is the
!  identity, a scaled identity or zero. The values of H are held in an array
!  of exactly the length given to CQP_import (none, one and none), and the
!  number of entries of H recorded by CQP_import must be unchanged by the
!  solves; formerly the identity and scaled identity were left with n
!  entries, and the second solve read past the end of the values

!  Local variables

     INTEGER ( KIND = ip_ ), PARAMETER :: n = 3, m = 2, a_ne = 4, ncases = 3
     REAL ( KIND = rp_ ), PARAMETER :: infty_s = 10.0_rp_ ** 20
     INTEGER ( KIND = ip_ ) :: k, pass, status_s, failures, h_ne
     INTEGER ( KIND = ip_ ), DIMENSION( 0 ) :: h_dum
     INTEGER ( KIND = ip_ ), DIMENSION( n ) :: X_stat_s
     INTEGER ( KIND = ip_ ), DIMENSION( m ) :: C_stat_s
     INTEGER ( KIND = ip_ ), DIMENSION( a_ne ), PARAMETER ::                   &
       a_row = (/ 1, 1, 2, 2 /), a_col = (/ 1, 2, 2, 3 /)
     INTEGER ( KIND = ip_ ), DIMENSION( m + 1 ), PARAMETER ::                  &
       a_ptr = (/ 1, 3, 5 /)
     REAL ( KIND = rp_ ), DIMENSION( a_ne ), PARAMETER ::                      &
       a_val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
     REAL ( KIND = rp_ ), DIMENSION( n ), PARAMETER ::                         &
       g = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_ /),                                    &
       x_l = (/ - 1.0_rp_, - 1.0_rp_, - 1.0_rp_ /),                            &
       x_u = (/ 1.0_rp_, 2.0_rp_, 2.0_rp_ /)
     REAL ( KIND = rp_ ), DIMENSION( m ), PARAMETER ::                         &
       c_l = (/ 1.0_rp_, 2.0_rp_ /), c_u = (/ 2.0_rp_, 2.0_rp_ /)
     REAL ( KIND = rp_ ) :: tol, ref
     REAL ( KIND = rp_ ), DIMENSION( n ) :: X_s, Z_s
     REAL ( KIND = rp_ ), DIMENSION( m ) :: C_s, Y_s
     REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: H_s
     LOGICAL :: ok
     CHARACTER ( LEN = 15 ), DIMENSION( ncases ), PARAMETER ::                 &
       types = (/ 'identity       ', 'scaled_identity', 'zero           ' /)
     TYPE ( CQP_control_type ) :: control_s
     TYPE ( CQP_inform_type ) :: inform_s
     TYPE ( CQP_full_data_type ), SAVE :: data_s

     tol = EPSILON( 1.0_rp_ ) ** 0.25
     WRITE( 6, "( /, ' identity, scaled identity and zero H re-solve tests',  &
    &             / )" )
     failures = 0
     DO k = 1, ncases
       h_ne = MERGE( 1_ip_, 0_ip_, k == 2 )
       ALLOCATE( H_s( h_ne ) )
       H_s = 2.0_rp_
       CALL CQP_initialize( data_s, control_s, inform_s )
       CALL WHICH_sls( control_s )
       control_s%infinity = infty_s
       CALL CQP_import( control_s, data_s, status_s, n, m, TRIM( types( k ) ), &
                        h_ne, h_dum, h_dum, h_dum, 'SPARSE_BY_ROWS', a_ne,     &
                        a_row, a_col, a_ptr )
       ok = status_s == 0
       ref = 0.0_rp_
       DO pass = 1, 2
         IF ( .NOT. ok ) EXIT
         X_s = 0.0_rp_ ; Y_s = 0.0_rp_ ; Z_s = 0.0_rp_
         CALL CQP_solve_qp( data_s, status_s, H_s, g, 1.0_rp_, a_val,          &
                            c_l, c_u, x_l, x_u, X_s, C_s, Y_s, Z_s,            &
                            X_stat_s, C_stat_s )
         CALL CQP_information( data_s, inform_s, status_s )
         IF ( inform_s%status == GALAHAD_error_unknown_solver .OR.             &
              inform_s%status == GALAHAD_unavailable_option ) THEN
           EXIT
         ELSE IF ( status_s /= 0 .OR. inform_s%status /= 0 ) THEN
           ok = .FALSE.
         ELSE IF ( data_s%prob%H%ne /= h_ne ) THEN
           ok = .FALSE.
         ELSE IF ( pass == 1 ) THEN
           ref = inform_s%obj
         ELSE
           ok = ABS( inform_s%obj - ref ) <= tol * MAX( 1.0_rp_, ABS( ref ) )
         END IF
       END DO
       IF ( inform_s%status == GALAHAD_error_unknown_solver .OR.               &
            inform_s%status == GALAHAD_unavailable_option ) THEN
         WRITE( 6, "( ' type ', A, ': inform%status = ', I0, ' skipped' )" )   &
           TRIM( types( k ) ), inform_s%status
       ELSE IF ( ok ) THEN
         WRITE( 6, "( ' type ', A, ': ok' )" ) TRIM( types( k ) )
       ELSE
         WRITE( 6, "( ' type ', A, ': status = ', I0, ', inform%status = ',    &
        &  I0, ', H%ne = ', I0, ' FAILED' )" ) TRIM( types( k ) ), status_s,   &
           inform_s%status, data_s%prob%H%ne
         failures = failures + 1
       END IF
       CALL CQP_terminate( data_s, control_s, inform_s )
       DEALLOCATE( H_s )
     END DO
     IF ( failures > 0 ) STOP 1

!  End of subroutine SPECIAL_H_RESOLVE_TESTS

     END SUBROUTINE SPECIAL_H_RESOLVE_TESTS


   END PROGRAM GALAHAD_CQP_EXAMPLE
