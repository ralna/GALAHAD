! THIS VERSION: GALAHAD 5.6 - 2026-12-28 AT 10:12 GMT.
! SPDX-License-Identifier: BSD-3-Clause
#include "galahad_modules.h"
   PROGRAM GALAHAD_QPA_EXAMPLE
   USE GALAHAD_KINDS_precision
   USE GALAHAD_QPA_precision
   USE GALAHAD_QPT_precision, ONLY: QPT_put_H, QPT_put_A
   USE GALAHAD_SYMBOLS
   IMPLICIT NONE

!  data for the edge-case tests (see QPA_edge_tests below)

   REAL ( KIND = rp_ ), PARAMETER :: zero = 0.0_rp_, one = 1.0_rp_
   REAL ( KIND = rp_ ), PARAMETER :: eps = EPSILON( one )
   REAL ( KIND = rp_ ), PARAMETER :: tol = eps ** ( 1.0_rp_ / 3.0_rp_ )
   REAL ( KIND = rp_ ), PARAMETER :: infinity = 10.0_rp_ ** 19
   REAL ( KIND = rp_ ), PARAMETER :: big_bound = 10.0_rp_ ** 20

!  a problem in co-ordinate form, kept separately from the copy given to QPA

   TYPE :: qp_type
     INTEGER ( KIND = ip_ ) :: n = 0, m = 0, h_ne = 0, a_ne = 0
     REAL ( KIND = rp_ ) :: f = zero
     INTEGER ( KIND = ip_ ), ALLOCATABLE :: h_row( : ), h_col( : )
     INTEGER ( KIND = ip_ ), ALLOCATABLE :: a_row( : ), a_col( : )
     REAL ( KIND = rp_ ), ALLOCATABLE :: h_val( : ), a_val( : ), g( : )
     REAL ( KIND = rp_ ), ALLOCATABLE :: x_l( : ), x_u( : ), c_l( : ), c_u( : )
     REAL ( KIND = rp_ ), ALLOCATABLE :: x_star( : )   ! planted solution
     LOGICAL :: has_star = .FALSE.
   END TYPE qp_type

!  the outcome of a solve

   TYPE :: result_type
     INTEGER ( KIND = ip_ ) :: status = 0, iter = 0
     INTEGER ( KIND = ip_ ) :: num_g_infeas = 0, num_b_infeas = 0
     REAL ( KIND = rp_ ) :: obj = zero, infeas_g = zero, infeas_b = zero
     REAL ( KIND = rp_ ), ALLOCATABLE :: x( : ), y( : ), z( : )
     INTEGER ( KIND = ip_ ), ALLOCATABLE :: c_stat( : ), b_stat( : )
   END TYPE result_type

   INTEGER ( KIND = ip_ ) :: nfail, npass
   INTEGER ( KIND = i8_ ) :: seed

   REAL ( KIND = rp_ ), PARAMETER :: infty = 10.0_rp_ ** 20
   TYPE ( QPT_problem_type ) :: p

!  QPA_data_type is large (over 0.5 Mbyte), and as the tests are compiled with
!  -fopenmp, local variables would otherwise be placed on the stack, which
!  may then overflow (for example on Windows, whose default stack is small)

   TYPE ( QPA_data_type ), SAVE :: data
   TYPE ( QPA_control_type ) :: control
   TYPE ( QPA_inform_type ) :: info
   INTEGER ( KIND = ip_ ) :: n, m, h_ne, a_ne, smt_stat, i
   INTEGER ( KIND = ip_ ) :: data_storage_type, tests, status, scratch_out = 56
   CHARACTER ( LEN = 1 ) :: st
   INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: C_stat, B_stat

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
     IF ( status == - GALAHAD_error_bad_bounds ) CYCLE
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
     IF ( status == - GALAHAD_error_tiny_step ) CYCLE
!    IF ( status == - GALAHAD_error_max_iterations ) CYCLE
!    IF ( status == - GALAHAD_error_cpu_limit ) CYCLE
     IF ( status == - GALAHAD_error_inertia ) CYCLE
     IF ( status == - GALAHAD_error_file ) CYCLE
     IF ( status == - GALAHAD_error_io ) CYCLE
!    IF ( status == - GALAHAD_error_upper_entry ) CYCLE
     IF ( status == - GALAHAD_error_sort ) CYCLE

     CALL QPA_initialize( data, control, info )
     CALL WHICH_sls( control )
     control%infinity = infty
     control%restore_problem = 1

     p%new_problem_structure = .TRUE.
     p%n = n ; p%m = m ; p%f = 1.0_rp_
     p%G = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_ /)
     p%C_l = (/ 1.0_rp_, 2.0_rp_ /)
     p%C_u = (/ 4.0_rp_, infty /)
     p%X_l = (/ - 1.0_rp_, - infty, - infty /)
     p%X_u = (/ 1.0_rp_, infty, 2.0_rp_ /)
     p%rho_g = 10.0_rp_ ; p%rho_b = 10.0_rp_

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
     ELSE IF ( status == - GALAHAD_error_primal_infeasible ) THEN
!      control%print_level = 1
       control%solve_qp = .TRUE.
       p%X_l = (/ - 1.0_rp_, 8.0_rp_, - infty /)
       p%X_u = (/ 1.0_rp_, infty, 2.0_rp_ /)
     ELSE IF ( status == - GALAHAD_error_max_iterations ) THEN
       control%maxit = 1
!      control%print_level = 1
     ELSE IF ( status == - GALAHAD_error_cpu_limit ) THEN
       control%solve_within_bounds = .TRUE.
       control%cpu_time_limit = 0.0
!      control%print_level = 1
       p%rho_g = 0.1_rp_ ; p%rho_b = 0.1_rp_
       control%precon = 1
     ELSE IF ( status == - GALAHAD_error_upper_entry ) THEN
       p%H%col( 1 ) = 2
     ELSE
     END IF

     CALL QPA_solve( p, C_stat, B_stat, data, control, info )
     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &      F6.1, ' status = ', I6 )" ) status, info%iter, info%obj, info%status
     ELSE
       WRITE( 6, "(I2, ': QPA_solve exit status = ', I6 )") status, info%status
     END IF
     DEALLOCATE( p%H%val, p%H%row, p%H%col )
     DEALLOCATE( p%A%val, p%A%row, p%A%col )
     DEALLOCATE( p%A%type, p%H%type )
   END DO
   CALL QPA_terminate( data, control, info )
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
   p%f = 0.0_rp_ ; p%rho_g = 10.0_rp_ ; p%rho_b = 10.0_rp_
   p%G = (/ 0.0_rp_ /)
   p%X_l = (/ 0.0_rp_ /)
   p%X_u = (/ infty /)
   p%H%val = (/ - 1.0_rp_ /)
   p%H%row = (/ 1 /)
   p%H%col = (/ 1 /)
   CALL QPA_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
   control%restore_problem = 2
   control%solve_qp = .TRUE.
   control%cold_start = 1
!  control%print_level = 1
   p%X = 1.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
   CALL QPA_solve( p, C_stat, B_stat, data, control, info )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &      F6.1, ' status = ', I6 )" ) status, info%iter, info%obj, info%status
     ELSE
       WRITE( 6, "(I2, ': QPA_solve exit status = ', I6 )") status, info%status
   END IF
   CALL QPA_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%A%val, p%A%row, p%A%col )
   DEALLOCATE( p%A%type, p%H%type )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C, B_stat, C_stat )
   DEALLOCATE( p%H%ptr, p%A%ptr )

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

!  DO data_storage_type = -3, 0
   DO data_storage_type = 0, -3, -1
     p%rho_g = 10.0_rp_ ; p%rho_b = 10.0_rp_
     CALL QPA_initialize( data, control, info )
     CALL WHICH_sls( control )
!    control%print_level = 1
     control%infinity = infty
     control%restore_problem = 2
     control%solve_qp = .TRUE.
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
       st = 'I'
       ALLOCATE( p%H%val(n), p%H%row(0), p%H%col(n))
       ALLOCATE( p%A%val(n*m), p%A%row(0), p%A%col(n*m) )
       IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
       CALL SMT_put( p%H%type, 'DIAGONAL', smt_stat )
       IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
       CALL SMT_put( p%A%type, 'DENSE', smt_stat )
     END IF

!  test with new and existing data

     DO i = 1, 2
       p%rho_g = 10.0_rp_ ; p%rho_b = 10.0_rp_
       control%solve_qp = .TRUE.
       IF ( data_storage_type == 0 ) THEN          ! sparse co-ordinate storage
         p%H%val = (/ 1.0_rp_, 2.0_rp_, 3.0_rp_, 4.0_rp_ /)
         p%A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
       ELSE IF ( data_storage_type == - 1 ) THEN    !  sparse row-wise storage
         p%H%val = (/ 1.0_rp_, 2.0_rp_, 3.0_rp_, 4.0_rp_ /)
         p%A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
       ELSE IF ( data_storage_type == - 2 ) THEN    !  dense storage
         p%H%val = (/ 1.0_rp_, 0.0_rp_, 2.0_rp_, 4.0_rp_, 0.0_rp_, 3.0_rp_ /)
         p%A%val = (/ 2.0_rp_, 1.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_, 1.0_rp_ /)
       ELSE IF ( data_storage_type == - 3 ) THEN    !  dense storage
         p%H%val = (/ 1.0_rp_, 0.0_rp_, 2.0_rp_ /)
         p%A%val = (/ 2.0_rp_, 1.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_, 1.0_rp_ /)
       END IF
       p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
       CALL QPA_solve( p, C_stat, B_stat, data, control, info )
       IF ( info%status == 0 ) THEN
         WRITE( 6, "( A1,I1,':', I6, ' iterations. Optimal objective value = ',&
       &       F6.1, ' status = ', I6 )") st, i,info%iter, info%obj, info%status
       ELSE
         WRITE( 6, "( A1, I1,': QPA_solve exit status = ', I6 ) " )           &
           st, i, info%status
       END IF
     END DO
     CALL QPA_terminate( data, control, info )
     DEALLOCATE( p%H%val, p%H%row, p%H%col )
     DEALLOCATE( p%A%val, p%A%row, p%A%col )
     DEALLOCATE( p%A%type, p%H%type )
   END DO
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C, B_stat, C_stat )
   DEALLOCATE( p%H%ptr, p%A%ptr )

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
   CALL QPA_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
   control%restore_problem = 2
   control%solve_qp = .TRUE.

!  test with new and existing data

   tests = 23
   DO i = 0, tests
     p%rho_g = 10.0_rp_ ; p%rho_b = 10.0_rp_
     p%C_l = (/ 1.0_rp_ /) ; p%C_u = (/ 1.0_rp_ /)
     IF ( i == 0 ) THEN
       control%precon = 0
     ELSE IF ( i == 1 ) THEN
       control%precon = 1
     ELSE IF ( i == 2 ) THEN
       control%precon = 2
     ELSE IF ( i == 3 ) THEN
       control%precon = 3
     ELSE IF ( i == 4 ) THEN
       control%precon = 5
     ELSE IF ( i == 5 ) THEN
       control%factor = - 1
     ELSE IF ( i == 6 ) THEN
       control%factor = 1
     ELSE IF ( i == 7 ) THEN
       control%max_col = 0
     ELSE IF ( i == 8 ) THEN
       control%factor = 2
       control%precon = 0
     ELSE IF ( i == 9 ) THEN
!      control%print_level = 2
       control%precon = 1
     ELSE IF ( i == 10 ) THEN
       control%precon = 2
     ELSE IF ( i == 11 ) THEN
       control%precon = 3
     ELSE IF ( i == 12 ) THEN
       control%precon = 4
     ELSE IF ( i == 13 ) THEN
       control%precon = 5
     ELSE IF ( i == 14 ) THEN
       control%precon = 6
       control%max_sc = 5
!      control%primal = .TRUE.
     ELSE IF ( i == 15 ) THEN
       control%max_sc = 75
       control%solve_qp = .FALSE.
!      control%feasol = .FALSE.
     ELSE IF ( i == 16 ) THEN
       control%cold_start = 0
       B_stat = 0 ; C_stat = 0 ; B_stat( 1 ) = - 1
     ELSE IF ( i == 17 ) THEN
       control%cold_start = 0
       B_stat = 0 ; C_stat = 0 ; C_stat( 1 ) = - 1
     ELSE IF ( i == 18 ) THEN
       control%cold_start = 2
     ELSE IF ( i == 19 ) THEN
       control%cold_start = 3
     ELSE IF ( i == 20 ) THEN
       control%cold_start = 4
     ELSE IF ( i == 21 ) THEN
       control%cold_start = 1
       control%deletion_strategy = 1
     ELSE IF ( i == 22 ) THEN
       control%deletion_strategy = 2
     ELSE IF ( i == 23 ) THEN
       control%solve_within_bounds = .FALSE.
!      control%feasol = .FALSE.
     END IF

     p%H%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%A%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_

!    control%print_level = 4
     CALL QPA_solve( p, C_stat, B_stat, data, control, info )
!    write(6,"('x=', 2ES12.4)") p%X
     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &       F6.1, ' status = ', I6 )" ) i, info%iter, info%obj, info%status
     ELSE
       WRITE( 6, "( I2, ': QPA_solve exit status = ', I6 ) " ) i, info%status
     END IF
   END DO
   CALL QPA_terminate( data, control, info )
   DEALLOCATE( p%A%type, p%H%type )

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
   CALL QPA_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
   control%restore_problem = 2
   control%solve_qp = .TRUE.
!  control%print_level = 4
   DO i = tests + 1, tests + 1
     p%rho_g = 10.0_rp_ ; p%rho_b = 10.0_rp_
     p%C_l = (/ 1.0_rp_ /) ; p%C_u = (/ 1.0_rp_ /)
     p%H%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%A%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
     CALL QPA_solve( p, C_stat, B_stat, data, control, info )
!    write(6,"('x=', 2ES12.4)") p%X
     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &       F6.1, ' status = ', I6 )" ) i, info%iter, info%obj, info%status
     ELSE
       WRITE( 6, "( I2, ': QPA_solve exit status = ', I6 ) " ) i, info%status
     END IF
   END DO
   CALL QPA_terminate( data, control, info )
   DEALLOCATE( p%A%type, p%H%type )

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
   CALL QPA_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
   control%restore_problem = 2
   DO i = tests + 2, tests + 2
     p%rho_g = 10.0_rp_ ; p%rho_b = 10.0_rp_
     p%C_l = (/ 1.0_rp_ /) ; p%C_u = (/ 1.0_rp_ /)
     p%H%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%A%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
!    control%print_level = 1
     CALL QPA_solve( p, C_stat, B_stat, data, control, info )
!    write(6,"('x=', 2ES12.4)") p%X
     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &       F6.1, ' status = ', I6 )" ) i, info%iter, info%obj, info%status
     ELSE
       WRITE( 6, "( I2, ': QPA_solve exit status = ', I6 ) " ) i, info%status
     END IF
   END DO
   CALL QPA_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%A%val, p%A%row, p%A%col )
   DEALLOCATE( p%A%type, p%H%type )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C, B_stat, C_stat )
   DEALLOCATE( p%H%ptr, p%A%ptr )

!  ============================
!  full test of generic problem
!  ============================

   WRITE( 6, "( /, ' full test of generic problems ', / )" )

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
   p%f = 1.0_rp_ ; p%rho_g = 10.0_rp_ ; p%rho_b = 10.0_rp_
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
   p%H%col = (/ 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7 /)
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

   CALL QPA_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
   control%restore_problem = 1
   control%print_level = 101
   control%itref_max = 3
   control%out = scratch_out
   control%error = scratch_out
   control%solve_qp = .TRUE.
!  control%print_level = 1
!  control%out = 6
!  control%error = 6
   p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
   OPEN( UNIT = scratch_out, STATUS = 'SCRATCH' )
   CALL QPA_solve( p, C_stat, B_stat, data, control, info )
   CLOSE( UNIT = scratch_out )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &       F6.1, ' status = ', I6 )" ) 1, info%iter, info%obj, info%status
   ELSE
     WRITE( 6, "( I2, ': QPA_solve exit status = ', I6 ) " ) 1, info%status
   END IF
   CALL QPA_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%A%val, p%A%row, p%A%col )
   DEALLOCATE( p%A%type, p%H%type )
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
   p%f = 1.0_rp_ ; p%rho_g = 10.0_rp_ ; p%rho_b = 10.0_rp_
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

   CALL QPA_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
   control%restore_problem = 0
   control%treat_zero_bounds_as_general = .TRUE.
!  control%print_level = 1
   p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
   CALL QPA_solve( p, C_stat, B_stat, data, control, info )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &       F6.1, ' status = ', I6 )" ) 2, info%iter, info%obj, info%status
   ELSE
     WRITE( 6, "( I2, ': QPA_solve exit status = ', I6 ) " ) 2, info%status
   END IF
   CALL QPA_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%A%val, p%A%row, p%A%col )
   DEALLOCATE( p%A%type, p%H%type )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C, B_stat, C_stat )
   DEALLOCATE( p%H%ptr, p%A%ptr )

!  Third problem

   n = 14 ; m = 17 ; h_ne = 7 ; a_ne = 46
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
   p%f = 1.0_rp_ ; p%rho_g = 10.0_rp_ ; p%rho_b = 10.0_rp_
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
   p%H%val = (/ 1.0_rp_, 2.0_rp_, 3.0_rp_, 4.0_rp_, 5.0_rp_, 6.0_rp_, 7.0_rp_ /)
   p%H%row = (/ 1, 2, 3, 4, 5, 6, 7 /)
   p%H%col = (/ 1, 2, 3, 4, 5, 6, 7 /)
   p%X_l = (/ 1.0_rp_, 0.0_rp_, 1.0_rp_, 2.0_rp_, - infty, - infty, - infty,   &
              1.0_rp_, 0.0_rp_, 1.0_rp_, 2.0_rp_, - infty, - infty, - infty /)
   p%X_u = (/ 1.0_rp_, infty, infty, 3.0_rp_, 4.0_rp_, 0.0_rp_, infty,         &
              1.0_rp_, infty, infty, 3.0_rp_, 4.0_rp_, 0.0_rp_, infty /)

   CALL QPA_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
   control%restore_problem = 0
   control%treat_zero_bounds_as_general = .TRUE.
!  control%print_level = 1 ; control%out = 6 ; control%error = 6
   p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
   control%cold_start = 0
   B_stat = 0 ; C_stat = 0
   B_stat( 2 ) = - 1 ; B_stat( 9 ) = - 1
   C_stat( 8 ) = - 1 ; C_stat( 9 ) = - 1
!  C_stat( 10 ) = 1 ; C_stat( 11 ) = 1
!  C_stat( 12 ) = 1 ; C_stat( 13 ) = 1
!  C_stat( 14 ) = 1 ; C_stat( 15 ) = 1
!  C_stat( 16 ) = 1 ; C_stat( 17 ) = 1
   CALL QPA_solve( p, C_stat, B_stat, data, control, info )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &       F6.1, ' status = ', I6 )" ) 3, info%iter, info%obj, info%status
   ELSE
     WRITE( 6, "( I2, ': QPA_solve exit status = ', I6 ) " ) 3, info%status
   END IF
   CALL QPA_terminate( data, control, info )

   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%A%val, p%A%row, p%A%col )
   DEALLOCATE( p%H%ptr, p%A%ptr )
   DEALLOCATE( p%A%type, p%H%type )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C, B_stat, C_stat )

!  edge-case and reliability tests

   CALL QPA_edge_tests( )

!  storage format tests

   CALL FORMAT_TESTS( )

!  storage formats in the import routine

   CALL IMPORT_FORMAT_TESTS( )

   WRITE( 6, "( /, ' tests completed' )" )

!  check that the specification file sets increase-rho-b-factor, space-critical
!  and output-line-prefix

   BLOCK
     TYPE ( QPA_data_type ), SAVE :: sdata
     TYPE ( QPA_control_type ), SAVE :: control
     TYPE ( QPA_inform_type ), SAVE :: inform
     INTEGER ( KIND = ip_ ) :: spec_unit
     CALL QPA_initialize( sdata, control, inform )
     OPEN( NEWUNIT = spec_unit, STATUS = 'SCRATCH' )
     WRITE( spec_unit, "( 'BEGIN QPA SPECIFICATIONS' )" )
     WRITE( spec_unit, "( '  increase-rho-g-factor  5.0' )" )
     WRITE( spec_unit, "( '  increase-rho-b-factor  3.0' )" )
     WRITE( spec_unit, "( '  space-critical  yes' )" )
     WRITE( spec_unit, "( '  output-line-prefix  ""QPA""' )" )
     WRITE( spec_unit, "( 'END QPA SPECIFICATIONS' )" )
     REWIND( spec_unit )
     CALL QPA_read_specfile( control, spec_unit )
     CLOSE( spec_unit )
     IF ( control%increase_rho_g_factor /= 5.0_rp_ .OR.                        &
          control%increase_rho_b_factor /= 3.0_rp_ .OR.                        &
          .NOT. control%space_critical .OR.                                    &
          TRIM( control%prefix ) /= '"QPA"' ) THEN
       WRITE( 6, "( ' QPA specification file test FAILED' )" )
       STOP 1
     END IF
     CALL QPA_terminate( sdata, control, inform )
     WRITE( 6, "( ' QPA specification file test passed' )" )
   END BLOCK

   CONTAINS
     SUBROUTINE WHICH_sls( control )
     TYPE ( QPA_control_type ) :: control
#include "galahad_sls_defaults_ls.h"
     control%symmetric_linear_solver = symmetric_linear_solver
     END SUBROUTINE WHICH_sls

!-*-*-*-*-*-*-  Q P A _ E D G E _ T E S T S   S U B R O U T I N E  -*-*-*-*-*-*-

     SUBROUTINE QPA_edge_tests( )

!  Edge-case and reliability tests for QPA. Every solution is checked
!  independently of QPA through the KKT conditions of the original problem

!    minimize 1/2 x'Hx + g'x + f  s.t.  c_l <= Ax <= c_u,  x_l <= x <= x_u,

!  using QPA's convention Hx + g = A'y + z, with y_i >= 0 (<= 0) when the i-th
!  constraint is active at its lower (upper) bound, and similarly for z.
!  Random problems are generated with a planted solution (x*,y*,z*) and a
!  positive-definite H, so that x* is the unique minimizer and x can be
!  compared with it directly. Each check prints "ok" or "FAIL"; the program
!  stops with exit code 1 if any check fails.

     nfail = 0 ; npass = 0 ; seed = 1234567_i8_
#ifdef REAL_32
     WRITE( 6, "( '  qpa edge-case tests, single precision', / )" )
#elif REAL_128
     WRITE( 6, "( '  qpa edge-case tests, quadruple precision', / )" )
#else
     WRITE( 6, "( '  qpa edge-case tests, double precision', / )" )
#endif

     WRITE( 6, "( ' -- invalid input --' )" )
     CALL case_invalid_input( )
     CALL case_upper_entry( )

     WRITE( 6, "( /, ' -- small and special problems --' )" )
     CALL case_small_problems( )

     WRITE( 6, "( /, ' -- infeasible and unbounded problems --' )" )
     CALL case_infeasible_unbounded( )

     WRITE( 6, "( /, ' -- fixed variables --' )" )
     CALL case_fixed_variables( )

     WRITE( 6, "( /, ' -- randomized problems with planted solutions --' )" )
     CALL case_planted_sweep( )

     WRITE( 6, "( /, ' -- duplicated entries in H and A --' )" )
     CALL case_duplicates( )

     WRITE( 6, "( /, ' -- extreme scaling and infinite bounds --' )" )
     CALL case_scaling_and_bounds( )

     WRITE( 6, "( /, ' -- starting points and warm starts --' )" )
     CALL case_starts( )

     WRITE( 6, "( /, ' -- non-default control parameters --' )" )
     CALL case_controls( )

     WRITE( 6, "( /, ' -- l_1 penalty problems and larger problems --' )" )
     CALL case_l1_and_large( )
     CALL case_l1_equalities( )

     WRITE( 6, "( /, ' -- failed updates of the Schur complement --' )" )
     CALL case_failed_schur_update( )

     WRITE( 6, "( /, '  ', I0, ' checks passed, ', I0, ' failed' )" )         &
       npass, nfail
     IF ( nfail /= 0 ) THEN
       WRITE( 6, "( '  qpa edge-case tests FAILED' )" )
       STOP 1
     END IF
     WRITE( 6, "( '  qpa edge-case tests completed' )" )

!  End of subroutine QPA_edge_tests

     END SUBROUTINE QPA_edge_tests


!  =========================================================================
!  reporting
!  =========================================================================

   SUBROUTINE report( cond, label )
   LOGICAL, INTENT( IN ) :: cond
   CHARACTER ( * ), INTENT( IN ) :: label
   IF ( cond ) THEN
     WRITE( 6, "( '  ok   : ', A )" ) label
     npass = npass + 1
   ELSE
     WRITE( 6, "( '  FAIL : ', A )" ) label
     nfail = nfail + 1
   END IF
   FLUSH( 6 )
   END SUBROUTINE report

!  =========================================================================
!  random numbers (a simple 64-bit LCG, identical in every precision)
!  =========================================================================

   REAL ( KIND = rp_ ) FUNCTION urand( )      ! uniform on [0,1)
   seed = seed * 6364136223846793005_i8_ + 1442695040888963407_i8_
   urand = REAL( ISHFT( seed, - 11 ), rp_ ) / 2.0_rp_ ** 53
   urand = MIN( MAX( urand, zero ), one - eps )
   END FUNCTION urand

   INTEGER ( KIND = ip_ ) FUNCTION irand( k )   ! uniform on 1..k
   INTEGER ( KIND = ip_ ), INTENT( IN ) :: k
   irand = MIN( k, 1_ip_ + INT( urand( ) * REAL( k, rp_ ), ip_ ) )
   END FUNCTION irand

!  =========================================================================
!  products with the stored (co-ordinate) matrices
!  =========================================================================

   SUBROUTINE h_prod( qp, x, hx )             ! hx = H x, H symmetric
   TYPE ( qp_type ), INTENT( IN ) :: qp
   REAL ( KIND = rp_ ), INTENT( IN ) :: x( : )
   REAL ( KIND = rp_ ), INTENT( OUT ) :: hx( : )
   INTEGER ( KIND = ip_ ) :: k, i, j
   hx( : qp%n ) = zero
   DO k = 1, qp%h_ne
     i = qp%h_row( k ) ; j = qp%h_col( k )
     hx( i ) = hx( i ) + qp%h_val( k ) * x( j )
     IF ( i /= j ) hx( j ) = hx( j ) + qp%h_val( k ) * x( i )
   END DO
   END SUBROUTINE h_prod

   SUBROUTINE a_prod( qp, x, ax )             ! ax = A x
   TYPE ( qp_type ), INTENT( IN ) :: qp
   REAL ( KIND = rp_ ), INTENT( IN ) :: x( : )
   REAL ( KIND = rp_ ), INTENT( OUT ) :: ax( : )
   INTEGER ( KIND = ip_ ) :: k
   ax( : qp%m ) = zero
   DO k = 1, qp%a_ne
     ax( qp%a_row( k ) ) = ax( qp%a_row( k ) )                                 &
                         + qp%a_val( k ) * x( qp%a_col( k ) )
   END DO
   END SUBROUTINE a_prod

   SUBROUTINE at_prod( qp, y, aty )           ! aty = A' y
   TYPE ( qp_type ), INTENT( IN ) :: qp
   REAL ( KIND = rp_ ), INTENT( IN ) :: y( : )
   REAL ( KIND = rp_ ), INTENT( OUT ) :: aty( : )
   INTEGER ( KIND = ip_ ) :: k
   aty( : qp%n ) = zero
   DO k = 1, qp%a_ne
     aty( qp%a_col( k ) ) = aty( qp%a_col( k ) )                               &
                          + qp%a_val( k ) * y( qp%a_row( k ) )
   END DO
   END SUBROUTINE at_prod

   REAL ( KIND = rp_ ) FUNCTION objective( qp, x )
   TYPE ( qp_type ), INTENT( IN ) :: qp
   REAL ( KIND = rp_ ), INTENT( IN ) :: x( : )
   REAL ( KIND = rp_ ) :: hx( qp%n )
   CALL h_prod( qp, x, hx )
   objective = 0.5_rp_ * DOT_PRODUCT( x( : qp%n ), hx ) +                      &
               DOT_PRODUCT( qp%g, x( : qp%n ) ) + qp%f
   END FUNCTION objective

!  =========================================================================
!  KKT check of (x,y,z) for the original problem. Returns the largest of
!  the relative primal infeasibility, the relative dual residual
!  || Hx + g - A'y - z ||, and the relative violation of the sign and
!  complementarity conditions; the individual measures are returned too
!  =========================================================================

   REAL ( KIND = rp_ ) FUNCTION kkt_error( qp, x, y, z, pinf, dres, comp )
   TYPE ( qp_type ), INTENT( IN ) :: qp
   REAL ( KIND = rp_ ), INTENT( IN ) :: x( : ), y( : ), z( : )
   REAL ( KIND = rp_ ), INTENT( OUT ) :: pinf, dres, comp
   REAL ( KIND = rp_ ) :: hx( qp%n ), ax( MAX( qp%m, 1 ) ), aty( qp%n )
   REAL ( KIND = rp_ ) :: r( qp%n ), xs, gs, d
   INTEGER ( KIND = ip_ ) :: i
   CALL h_prod( qp, x, hx )
   CALL a_prod( qp, x, ax )
   CALL at_prod( qp, y, aty )
   xs = MAX( one, MAXVAL( ABS( x( : qp%n ) ) ) )
   gs = MAX( TINY( one ), MAXVAL( ABS( qp%g ) ), MAXVAL( ABS( hx ) ),          &
             MAXVAL( ABS( aty ) ), MAXVAL( ABS( z( : qp%n ) ) ) )
!  primal infeasibility, relative to the size of x (and of Ax)
   pinf = zero
   DO i = 1, qp%n
     IF ( qp%x_l( i ) > - infinity ) pinf = MAX( pinf, qp%x_l( i ) - x( i ) )
     IF ( qp%x_u( i ) < infinity ) pinf = MAX( pinf, x( i ) - qp%x_u( i ) )
   END DO
   DO i = 1, qp%m
     IF ( qp%c_l( i ) > - infinity ) pinf = MAX( pinf, qp%c_l( i ) - ax( i ) )
     IF ( qp%c_u( i ) < infinity ) pinf = MAX( pinf, ax( i ) - qp%c_u( i ) )
   END DO
   IF ( qp%m > 0 ) xs = MAX( xs, MAXVAL( ABS( ax( : qp%m ) ) ) )
   pinf = pinf / xs
!  dual residual
   r = hx + qp%g - aty - z( : qp%n )
   dres = MAXVAL( ABS( r ) ) / gs
!  signs and complementarity: a positive (negative) multiplier needs a finite
!  lower (upper) bound that is (nearly) active
   comp = zero
   DO i = 1, qp%n
     d = bound_gap( z( i ), x( i ), qp%x_l( i ), qp%x_u( i ), xs )
     comp = MAX( comp, d )
   END DO
   DO i = 1, qp%m
     d = bound_gap( y( i ), ax( i ), qp%c_l( i ), qp%c_u( i ), xs )
     comp = MAX( comp, d )
   END DO
   comp = comp / ( gs * xs )
   kkt_error = MAX( pinf, dres, comp )
   END FUNCTION kkt_error

!  |multiplier| times the distance to the bound it belongs to. A nonzero
!  multiplier for an infinite bound has the wrong sign; it is measured by its
!  size times scale_inf (the scale of x), so rounding-level values pass

   REAL ( KIND = rp_ ) FUNCTION bound_gap( mult, v, lo, up, scale_inf )
   REAL ( KIND = rp_ ), INTENT( IN ) :: mult, v, lo, up, scale_inf
   bound_gap = zero
   IF ( mult > zero ) THEN
     IF ( lo > - infinity ) THEN
       bound_gap = mult * ABS( v - lo )
     ELSE
       bound_gap = mult * scale_inf
     END IF
   ELSE IF ( mult < zero ) THEN
     IF ( up < infinity ) THEN
       bound_gap = - mult * ABS( up - v )
     ELSE
       bound_gap = - mult * scale_inf
     END IF
   END IF
   END FUNCTION bound_gap

!  =========================================================================
!  solve a stored problem with QPA (on a fresh copy of the data)
!  =========================================================================

   SUBROUTINE solve( qp, control, res, x0, c_stat0, b_stat0, n_override,     &
                     m_override, rho, restored )
   TYPE ( qp_type ), INTENT( IN ) :: qp
   TYPE ( QPA_control_type ), INTENT( IN ) :: control
   TYPE ( result_type ), INTENT( OUT ) :: res
   REAL ( KIND = rp_ ), OPTIONAL, INTENT( IN ) :: x0( : )
   INTEGER ( KIND = ip_ ), OPTIONAL, INTENT( IN ) :: c_stat0( : ), b_stat0( : )
   INTEGER ( KIND = ip_ ), OPTIONAL, INTENT( IN ) :: n_override, m_override
   REAL ( KIND = rp_ ), OPTIONAL, INTENT( IN ) :: rho
   LOGICAL, OPTIONAL, INTENT( OUT ) :: restored
   TYPE ( QPT_problem_type ) :: p
   TYPE ( QPA_data_type ), SAVE :: data
   TYPE ( QPA_control_type ) :: ctrl
   TYPE ( QPA_inform_type ) :: inform
   INTEGER ( KIND = ip_ ) :: s, mm
   mm = MAX( qp%m, 1_ip_ )
   ALLOCATE( p%G( qp%n ), p%X_l( qp%n ), p%X_u( qp%n ), p%X( qp%n ),           &
             p%Z( qp%n ), p%C( mm ), p%C_l( mm ), p%C_u( mm ), p%Y( mm ) )
   ALLOCATE( res%x( qp%n ), res%z( qp%n ), res%y( mm ),                        &
             res%c_stat( mm ), res%b_stat( qp%n ) )
   p%new_problem_structure = .TRUE.
   p%n = qp%n ; p%m = qp%m ; p%f = qp%f
   p%G = qp%g ; p%X_l = qp%x_l ; p%X_u = qp%x_u
   p%C_l = zero ; p%C_u = zero
   IF ( qp%m > 0 ) THEN
     p%C_l( : qp%m ) = qp%c_l ; p%C_u( : qp%m ) = qp%c_u
   END IF
   p%rho_g = 10.0_rp_ ; p%rho_b = 10.0_rp_
   IF ( PRESENT( rho ) ) THEN
     p%rho_g = rho ; p%rho_b = rho
   END IF
   p%X = zero ; p%Y = zero ; p%Z = zero ; p%C = zero
   IF ( PRESENT( x0 ) ) p%X = x0( : qp%n )
   CALL SMT_put( p%H%type, 'COORDINATE', s )
   CALL SMT_put( p%A%type, 'COORDINATE', s )
   ALLOCATE( p%H%val( MAX( qp%h_ne, 1 ) ), p%H%row( MAX( qp%h_ne, 1 ) ),       &
             p%H%col( MAX( qp%h_ne, 1 ) ) )
   ALLOCATE( p%A%val( MAX( qp%a_ne, 1 ) ), p%A%row( MAX( qp%a_ne, 1 ) ),       &
             p%A%col( MAX( qp%a_ne, 1 ) ) )
   p%H%ne = qp%h_ne ; p%A%ne = qp%a_ne
   IF ( qp%h_ne > 0 ) THEN
     p%H%val( : qp%h_ne ) = qp%h_val( : qp%h_ne )
     p%H%row( : qp%h_ne ) = qp%h_row( : qp%h_ne )
     p%H%col( : qp%h_ne ) = qp%h_col( : qp%h_ne )
   END IF
   IF ( qp%a_ne > 0 ) THEN
     p%A%val( : qp%a_ne ) = qp%a_val( : qp%a_ne )
     p%A%row( : qp%a_ne ) = qp%a_row( : qp%a_ne )
     p%A%col( : qp%a_ne ) = qp%a_col( : qp%a_ne )
   END IF
   res%c_stat = 0 ; res%b_stat = 0
   IF ( PRESENT( c_stat0 ) ) res%c_stat( : qp%m ) = c_stat0( : qp%m )
   IF ( PRESENT( b_stat0 ) ) res%b_stat = b_stat0( : qp%n )
   CALL QPA_initialize( data, ctrl, inform )
   ctrl = control
   IF ( PRESENT( n_override ) ) p%n = n_override
   IF ( PRESENT( m_override ) ) p%m = m_override
   CALL QPA_solve( p, res%c_stat, res%b_stat, data, ctrl, inform )
   res%status = inform%status ; res%iter = inform%iter ; res%obj = inform%obj
   res%infeas_g = inform%infeas_g ; res%infeas_b = inform%infeas_b
   res%num_g_infeas = inform%num_g_infeas
   res%num_b_infeas = inform%num_b_infeas
   res%x = p%X ; res%z = p%Z ; res%y = p%Y
!  check that the values of H and A given to QPA have been restored exactly
   IF ( PRESENT( restored ) ) THEN
     restored = p%H%ne == qp%h_ne .AND. p%A%ne == qp%a_ne
     IF ( restored .AND. qp%h_ne > 0 ) restored =                              &
       ALL( p%H%val( : qp%h_ne ) == qp%h_val( : qp%h_ne ) ) .AND.              &
       ALL( p%H%row( : qp%h_ne ) == qp%h_row( : qp%h_ne ) ) .AND.              &
       ALL( p%H%col( : qp%h_ne ) == qp%h_col( : qp%h_ne ) )
     IF ( restored .AND. qp%a_ne > 0 ) restored =                              &
       ALL( p%A%val( : qp%a_ne ) == qp%a_val( : qp%a_ne ) ) .AND.              &
       ALL( p%A%row( : qp%a_ne ) == qp%a_row( : qp%a_ne ) ) .AND.              &
       ALL( p%A%col( : qp%a_ne ) == qp%a_col( : qp%a_ne ) )
   END IF
   CALL QPA_terminate( data, ctrl, inform )
   END SUBROUTINE solve

!  default controls for the tests: quiet, and solving the QP itself

   SUBROUTINE set_controls( control )
   TYPE ( QPA_control_type ), INTENT( OUT ) :: control
   TYPE ( QPA_data_type ), SAVE :: data
   TYPE ( QPA_inform_type ) :: inform
   CALL QPA_initialize( data, control, inform )
   CALL QPA_terminate( data, control, inform )
   control%infinity = infinity
   control%solve_qp = .TRUE.
   control%print_level = 0
   END SUBROUTINE set_controls

!  check a result: status 0, KKT conditions and, for a planted problem, x*

   SUBROUTINE check( qp, res, label, ok_out )
   TYPE ( qp_type ), INTENT( IN ) :: qp
   TYPE ( result_type ), INTENT( IN ) :: res
   CHARACTER ( * ), INTENT( IN ) :: label
   LOGICAL, OPTIONAL, INTENT( OUT ) :: ok_out
   REAL ( KIND = rp_ ) :: e, pinf, dres, comp, dx
   CHARACTER ( LEN = 100 ) :: buf
   LOGICAL :: ok
   IF ( res%status /= 0 ) THEN
     WRITE( buf, "( ' (status ', I0, ', QPA infeas g ', ES8.1, ' in ', I0,    &
    &       ', b ', ES8.1, ' in ', I0, ')' )" ) res%status, res%infeas_g,      &
       res%num_g_infeas, res%infeas_b, res%num_b_infeas
     ok = .FALSE.
   ELSE
     e = kkt_error( qp, res%x, res%y, res%z, pinf, dres, comp )
     dx = zero
     IF ( qp%has_star ) dx = MAXVAL( ABS( res%x - qp%x_star ) ) /              &
                             MAX( one, MAXVAL( ABS( qp%x_star ) ) )
     ok = e <= tol .AND. dx <= tol
     WRITE( buf, "( ' (infeas ', ES8.1, ', dual ', ES8.1, ', comp ', ES8.1,    &
    &               ', |x-x*| ', ES8.1, ')' )" ) pinf, dres, comp, dx
   END IF
   IF ( PRESENT( ok_out ) ) THEN
     ok_out = ok
     IF ( .NOT. ok ) WRITE( 6, "( '         ', A, A )" ) label, TRIM( buf )
   ELSE
     IF ( ok ) THEN
       CALL report( .TRUE., label )
     ELSE
       CALL report( .FALSE., label // TRIM( buf ) )
     END IF
   END IF
   END SUBROUTINE check

!  =========================================================================
!  random problems with a planted solution
!  =========================================================================

!  kinds of degeneracy that can be requested
!   n_fixed      fraction of fixed variables (x_l = x_u)
!   weak         fraction of active bounds/constraints with zero multiplier
!   dependent    number of constraint rows that are copies of other rows
!   scale        the objective (H and g) and the multipliers are scaled by
!                scale, so that the problem is a consistently scaled copy
!                of the unscaled one

   SUBROUTINE planted( qp, n, m, weak, fixed, dependent, scale )
   TYPE ( qp_type ), INTENT( OUT ) :: qp
   INTEGER ( KIND = ip_ ), INTENT( IN ) :: n, m, dependent
   REAL ( KIND = rp_ ), INTENT( IN ) :: weak, fixed, scale
   INTEGER ( KIND = ip_ ) :: i, j, k, kk, per_row, nh, src
   REAL ( KIND = rp_ ) :: ystar( MAX( m, 1 ) ), zstar( n ), hx( n ), aty( n )
   REAL ( KIND = rp_ ) :: ax( MAX( m, 1 ) ), offsum( n ), u, mult
   qp%n = n ; qp%m = m ; qp%f = urand( ) - 0.5_rp_
!  H: random sparse symmetric, made positive definite by diagonal dominance
   nh = n + 2 * n
   ALLOCATE( qp%h_row( nh ), qp%h_col( nh ), qp%h_val( nh ) )
   offsum = zero ; k = 0
   DO kk = 1, 2 * n
     i = irand( n ) ; j = irand( n )
     IF ( i == j ) CYCLE
     k = k + 1
     qp%h_row( k ) = MAX( i, j ) ; qp%h_col( k ) = MIN( i, j )
     qp%h_val( k ) = 2.0_rp_ * urand( ) - one
     offsum( i ) = offsum( i ) + ABS( qp%h_val( k ) )
     offsum( j ) = offsum( j ) + ABS( qp%h_val( k ) )
   END DO
   DO i = 1, n
     k = k + 1
     qp%h_row( k ) = i ; qp%h_col( k ) = i
     qp%h_val( k ) = offsum( i ) + 0.1_rp_ + urand( )
   END DO
   qp%h_ne = k
   qp%h_val( : k ) = scale * qp%h_val( : k )
!  A: about three entries per row; the last "dependent" rows copy others
   per_row = MIN( 3_ip_, n )
   ALLOCATE( qp%a_row( MAX( per_row * m, 1 ) ),                                &
             qp%a_col( MAX( per_row * m, 1 ) ),                                &
             qp%a_val( MAX( per_row * m, 1 ) ) )
   k = 0
   DO i = 1, m
     IF ( i > m - dependent .AND. i > 1 ) THEN
       src = irand( i - 1 )
       DO kk = 1, k
         IF ( qp%a_row( kk ) == src ) THEN
           IF ( k + 1 > SIZE( qp%a_row ) ) EXIT
           k = k + 1
           qp%a_row( k ) = i ; qp%a_col( k ) = qp%a_col( kk )
           qp%a_val( k ) = qp%a_val( kk )
         END IF
       END DO
     ELSE
       DO kk = 1, per_row
         k = k + 1
         qp%a_row( k ) = i
         qp%a_col( k ) = MOD( i + ( kk - 1 ) * ( 1 + n / per_row ) - 1, n ) + 1
         qp%a_val( k ) = 2.0_rp_ * urand( ) - one
       END DO
     END IF
   END DO
   qp%a_ne = k
!  the planted solution and the status of every bound and constraint
   ALLOCATE( qp%x_star( n ), qp%g( n ), qp%x_l( n ), qp%x_u( n ),              &
             qp%c_l( MAX( m, 1 ) ), qp%c_u( MAX( m, 1 ) ) )
   DO i = 1, n
     qp%x_star( i ) = 2.0_rp_ * urand( ) - one
   END DO
   CALL a_prod( qp, qp%x_star, ax )
   zstar = zero
   DO i = 1, n
     u = urand( )
     mult = MERGE( zero, 0.1_rp_ + urand( ), urand( ) < weak )
     IF ( u < fixed ) THEN                          ! fixed variable
       qp%x_l( i ) = qp%x_star( i ) ; qp%x_u( i ) = qp%x_star( i )
       zstar( i ) = scale * ( 2.0_rp_ * urand( ) - one )
     ELSE IF ( u < fixed + 0.25_rp_ ) THEN          ! active lower bound
       qp%x_l( i ) = qp%x_star( i ) ; qp%x_u( i ) = qp%x_star( i ) + one
       IF ( urand( ) < 0.3_rp_ ) qp%x_u( i ) = big_bound
       zstar( i ) = scale * mult
     ELSE IF ( u < fixed + 0.5_rp_ ) THEN           ! active upper bound
       qp%x_u( i ) = qp%x_star( i ) ; qp%x_l( i ) = qp%x_star( i ) - one
       IF ( urand( ) < 0.3_rp_ ) qp%x_l( i ) = - big_bound
       zstar( i ) = - scale * mult
     ELSE IF ( u < fixed + 0.75_rp_ ) THEN          ! inactive, bounded
       qp%x_l( i ) = qp%x_star( i ) - 0.5_rp_ - urand( )
       qp%x_u( i ) = qp%x_star( i ) + 0.5_rp_ + urand( )
     ELSE                                           ! free
       qp%x_l( i ) = - big_bound ; qp%x_u( i ) = big_bound
     END IF
   END DO
   ystar = zero
   DO i = 1, m
     u = urand( )
     mult = MERGE( zero, 0.1_rp_ + urand( ), urand( ) < weak )
     IF ( i > m - dependent .AND. i > 1 ) THEN     ! copy: keep consistent,
       qp%c_l( i ) = ax( i ) - one ; qp%c_u( i ) = ax( i ) + one   ! inactive
       IF ( u < 0.5_rp_ ) THEN                     ! or an active equality
         qp%c_l( i ) = ax( i ) ; qp%c_u( i ) = ax( i )
       END IF
     ELSE IF ( u < 0.2_rp_ ) THEN                  ! equality
       qp%c_l( i ) = ax( i ) ; qp%c_u( i ) = ax( i )
       ystar( i ) = scale * ( 2.0_rp_ * urand( ) - one )
     ELSE IF ( u < 0.45_rp_ ) THEN                 ! active lower
       qp%c_l( i ) = ax( i ) ; qp%c_u( i ) = ax( i ) + one
       IF ( urand( ) < 0.3_rp_ ) qp%c_u( i ) = big_bound
       ystar( i ) = scale * mult
     ELSE IF ( u < 0.7_rp_ ) THEN                  ! active upper
       qp%c_u( i ) = ax( i ) ; qp%c_l( i ) = ax( i ) - one
       IF ( urand( ) < 0.3_rp_ ) qp%c_l( i ) = - big_bound
       ystar( i ) = - scale * mult
     ELSE                                          ! inactive
       qp%c_l( i ) = ax( i ) - 0.5_rp_ - urand( )
       qp%c_u( i ) = ax( i ) + 0.5_rp_ + urand( )
       IF ( urand( ) < 0.3_rp_ ) qp%c_l( i ) = - big_bound
     END IF
   END DO
!  g = A'y* + z* - H x* makes (x*,y*,z*) a KKT point, hence (H positive
!  definite) x* the unique solution
   CALL h_prod( qp, qp%x_star, hx )
   CALL at_prod( qp, ystar, aty )
   qp%g = aty + zstar - hx
   qp%has_star = .TRUE.
   END SUBROUTINE planted

!  =========================================================================
!  sweep: many random planted problems, with and without degeneracy
!  =========================================================================

   SUBROUTINE case_planted_sweep( )
   TYPE ( qp_type ) :: qp
   TYPE ( QPA_control_type ) :: control
   TYPE ( result_type ) :: res
   INTEGER ( KIND = ip_ ) :: trial, kind, ntrial, nbad, n, m
   LOGICAL :: ok
   CHARACTER ( LEN = 80 ) :: lab
   CHARACTER ( LEN = 24 ), PARAMETER :: kinds( 4 ) =                           &
     [ CHARACTER ( LEN = 24 ) :: 'nondegenerate', 'weakly active',            &
       'fixed variables', 'dependent constraints' ]
   CALL set_controls( control )
   ntrial = 40
   DO kind = 1, 4
     nbad = 0
     DO trial = 1, ntrial
       n = 5 + irand( 40_ip_ ) ; m = irand( n )
       SELECT CASE ( kind )
       CASE ( 1 ) ; CALL planted( qp, n, m, zero, zero, 0_ip_, one )
       CASE ( 2 ) ; CALL planted( qp, n, m, 0.5_rp_, zero, 0_ip_, one )
       CASE ( 3 ) ; CALL planted( qp, n, m, zero, 0.3_rp_, 0_ip_, one )
       CASE ( 4 ) ; CALL planted( qp, n, m, zero, zero, MIN( 3_ip_, m / 2 ),   &
                                  one )
       END SELECT
       CALL solve( qp, control, res )
       WRITE( lab, "( A, ' trial ', I0, ' (n = ', I0, ', m = ', I0, ')' )" )   &
         TRIM( kinds( kind ) ), trial, n, m
       CALL check( qp, res, TRIM( lab ), ok )
       IF ( .NOT. ok ) nbad = nbad + 1
     END DO
     WRITE( lab, "( A, ': ', I0, ' random problems' )" ) TRIM( kinds( kind ) ),&
       ntrial
     IF ( nbad > 0 ) WRITE( lab, "( A, ' (', I0, ' failed)' )" )               &
       TRIM( lab ), nbad
     CALL report( nbad == 0, TRIM( lab ) )
   END DO
   END SUBROUTINE case_planted_sweep


!  =========================================================================
!  build a problem from dense data (H lower triangle taken from Hd)
!  =========================================================================

   SUBROUTINE make_dense( qp, n, m, hd, ad, g, xl, xu, cl, cu )
   TYPE ( qp_type ), INTENT( OUT ) :: qp
   INTEGER ( KIND = ip_ ), INTENT( IN ) :: n, m
   REAL ( KIND = rp_ ), INTENT( IN ) :: hd( n, n ), ad( MAX( m, 1 ), n )
   REAL ( KIND = rp_ ), INTENT( IN ) :: g( n ), xl( n ), xu( n )
   REAL ( KIND = rp_ ), INTENT( IN ) :: cl( MAX( m, 1 ) ), cu( MAX( m, 1 ) )
   INTEGER ( KIND = ip_ ) :: i, j, k
   qp%n = n ; qp%m = m ; qp%f = zero
   ALLOCATE( qp%h_row( MAX( n * n, 1 ) ), qp%h_col( MAX( n * n, 1 ) ),        &
             qp%h_val( MAX( n * n, 1 ) ) )
   ALLOCATE( qp%a_row( MAX( n * m, 1 ) ), qp%a_col( MAX( n * m, 1 ) ),        &
             qp%a_val( MAX( n * m, 1 ) ) )
   k = 0
   DO j = 1, n
     DO i = j, n
       IF ( hd( i, j ) /= zero ) THEN
         k = k + 1 ; qp%h_row( k ) = i ; qp%h_col( k ) = j
         qp%h_val( k ) = hd( i, j )
       END IF
     END DO
   END DO
   qp%h_ne = k
   k = 0
   DO i = 1, m
     DO j = 1, n
       IF ( ad( i, j ) /= zero ) THEN
         k = k + 1 ; qp%a_row( k ) = i ; qp%a_col( k ) = j
         qp%a_val( k ) = ad( i, j )
       END IF
     END DO
   END DO
   qp%a_ne = k
   ALLOCATE( qp%g( n ), qp%x_l( n ), qp%x_u( n ), qp%c_l( MAX( m, 1 ) ),      &
             qp%c_u( MAX( m, 1 ) ) )
   qp%g = g ; qp%x_l = xl ; qp%x_u = xu ; qp%c_l = cl ; qp%c_u = cu
   END SUBROUTINE make_dense

!  check that a solve ends with an expected status

   SUBROUTINE check_status( res, expected, label )
   TYPE ( result_type ), INTENT( IN ) :: res
   INTEGER ( KIND = ip_ ), INTENT( IN ) :: expected
   CHARACTER ( * ), INTENT( IN ) :: label
   CHARACTER ( LEN = 40 ) :: buf
   IF ( res%status == expected ) THEN
     CALL report( .TRUE., label )
   ELSE
     WRITE( buf, "( ' (status ', I0, ', expected ', I0, ')' )" )               &
       res%status, expected
     CALL report( .FALSE., label // TRIM( buf ) )
   END IF
   END SUBROUTINE check_status

!  identity-like dense helpers

   SUBROUTINE eye( a, d )
   REAL ( KIND = rp_ ), INTENT( OUT ) :: a( :, : )
   REAL ( KIND = rp_ ), INTENT( IN ) :: d
   INTEGER ( KIND = ip_ ) :: i
   a = zero
   DO i = 1, MIN( SIZE( a, 1 ), SIZE( a, 2 ) )
     a( i, i ) = d
   END DO
   END SUBROUTINE eye

!  =========================================================================
!  invalid input
!  =========================================================================

   SUBROUTINE case_invalid_input( )
   TYPE ( qp_type ) :: qp
   TYPE ( QPA_control_type ) :: control
   TYPE ( result_type ) :: res
   REAL ( KIND = rp_ ) :: h( 2, 2 ), a( 1, 2 )
   CALL set_controls( control )
   CALL eye( h, one ) ; a = one
   CALL make_dense( qp, 2_ip_, 1_ip_, h, a, (/ one, one /), (/ - one, - one /),&
                    (/ one, one /), (/ zero /), (/ one /) )
   qp%n = 0
   CALL solve_raw( qp, control, res )
   CALL check_status( res, GALAHAD_error_restrictions, 'n = 0' )
   qp%n = 2 ; qp%m = - 1
   CALL solve_raw( qp, control, res )
   CALL check_status( res, GALAHAD_error_restrictions, 'm = -1' )
   qp%m = 1
   END SUBROUTINE case_invalid_input

!  in co-ordinate storage, an entry (i,j) of H with i < j is accepted and
!  treated as its mirror image (j,i); the result must match the lower form

   SUBROUTINE case_upper_entry( )
   TYPE ( qp_type ) :: qp
   TYPE ( QPA_control_type ) :: control
   TYPE ( result_type ) :: res, res_low
   REAL ( KIND = rp_ ) :: h( 2, 2 ), a( 1, 2 )
   INTEGER ( KIND = ip_ ) :: k
   CALL set_controls( control )
   h = RESHAPE( (/ 2.0_rp_, one, one, 2.0_rp_ /), (/ 2, 2 /) ) ; a = zero
   CALL make_dense( qp, 2_ip_, 0_ip_, h, a, (/ - one, - one /),                &
                    (/ - big_bound, - big_bound /), (/ big_bound, big_bound /),&
                    (/ zero /), (/ zero /) )
   CALL solve( qp, control, res_low )
   DO k = 1, qp%h_ne
     IF ( qp%h_row( k ) /= qp%h_col( k ) ) THEN
       qp%h_row( k ) = qp%h_col( k ) ; qp%h_col( k ) = 2
     END IF
   END DO
   CALL solve( qp, control, res )
   CALL report( res%status == 0 .AND. res_low%status == 0 .AND.               &
                MAXVAL( ABS( res%x - res_low%x ) ) <= tol .AND.               &
                MAXVAL( ABS( res%x - one / 3.0_rp_ ) ) <= tol,                &
                'co-ordinate H entry above the diagonal used as its mirror' )
   END SUBROUTINE case_upper_entry

!  as solve, but passing n and m straight through (for invalid sizes)

   SUBROUTINE solve_raw( qp, control, res )
   TYPE ( qp_type ), INTENT( IN ) :: qp
   TYPE ( QPA_control_type ), INTENT( IN ) :: control
   TYPE ( result_type ), INTENT( OUT ) :: res
   TYPE ( qp_type ) :: q2
   q2 = qp
   q2%n = MAX( qp%n, 1_ip_ ) ; q2%m = MAX( qp%m, 0_ip_ )
   CALL solve( q2, control, res, n_override = qp%n, m_override = qp%m )
   END SUBROUTINE solve_raw

!  =========================================================================
!  small and special problems
!  =========================================================================

   SUBROUTINE case_small_problems( )
   TYPE ( qp_type ) :: qp
   TYPE ( QPA_control_type ) :: control
   TYPE ( result_type ) :: res
   REAL ( KIND = rp_ ) :: h1( 1, 1 ), a1( 1, 1 ), h5( 5, 5 ), a5( 1, 5 )
   REAL ( KIND = rp_ ) :: h3( 3, 3 ), a3( 2, 3 ), g5( 5 )
   INTEGER ( KIND = ip_ ) :: i
   CALL set_controls( control )
!  n = 1, no constraints, no bounds: x = 2
   h1 = 2.0_rp_ ; a1 = zero
   CALL make_dense( qp, 1_ip_, 0_ip_, h1, a1, (/ - 4.0_rp_ /),                 &
                    (/ - big_bound /), (/ big_bound /), (/ zero /), (/ zero /) )
   CALL solve( qp, control, res )
   CALL check( qp, res, 'n = 1 unconstrained' )
   CALL report( res%status == 0 .AND. ABS( res%x( 1 ) - 2.0_rp_ ) <= tol,      &
                'n = 1 unconstrained: x = 2' )
!  n = 1 with an active bound
   CALL make_dense( qp, 1_ip_, 0_ip_, h1, a1, (/ - 4.0_rp_ /),                 &
                    (/ - big_bound /), (/ one /), (/ zero /), (/ zero /) )
   CALL solve( qp, control, res )
   CALL check( qp, res, 'n = 1, active upper bound' )
!  LP (H = 0) with a vertex solution: min -x1 - x2, x1 + x2 <= 1, 0 <= x
   h3 = zero ; a3 = zero ; a3( 1, 1 : 2 ) = one ; a3( 2, 3 ) = one
   CALL make_dense( qp, 3_ip_, 2_ip_, h3, a3, (/ - one, - 2.0_rp_, one /),     &
                    (/ zero, zero, zero /),                                    &
                    (/ big_bound, big_bound, 5.0_rp_ /),                       &
                    (/ - big_bound, zero /), (/ one, 3.0_rp_ /) )
   CALL solve( qp, control, res )
   CALL check( qp, res, 'LP (H = 0) with a vertex solution' )
   CALL report( res%status == 0 .AND. ABS( res%x( 2 ) - one ) <= tol .AND.    &
                ABS( res%x( 1 ) ) <= tol .AND. ABS( res%x( 3 ) ) <= tol,       &
                'LP (H = 0): x = (0, 1, 0)' )
!  nonconvex, bounded: H = -I on a box; any KKT point is acceptable
   CALL eye( h5, - one ) ; a5 = zero
   DO i = 1, 5
     g5( i ) = 0.3_rp_ * REAL( i - 3, rp_ )
   END DO
   CALL make_dense( qp, 5_ip_, 0_ip_, h5, a5, g5, (/ ( - one, i = 1, 5 ) /),   &
                    (/ ( 2.0_rp_, i = 1, 5 ) /), (/ zero /), (/ zero /) )
   CALL solve( qp, control, res )
   CALL check( qp, res, 'nonconvex (H = -I) on a box' )
!  a zero row of A with consistent bounds 0 <= 0 x <= 1
   CALL eye( h3, one ) ; a3 = zero ; a3( 2, : ) = one
   CALL make_dense( qp, 3_ip_, 2_ip_, h3, a3, (/ one, - one, 2.0_rp_ /),       &
                    (/ ( - big_bound, i = 1, 3 ) /),                           &
                    (/ ( big_bound, i = 1, 3 ) /),                             &
                    (/ zero, one /), (/ one, big_bound /) )
   CALL solve( qp, control, res )
   CALL check( qp, res, 'zero row 0 <= 0 x <= 1' )
   END SUBROUTINE case_small_problems

!  =========================================================================
!  infeasible and unbounded problems
!  =========================================================================

   SUBROUTINE case_infeasible_unbounded( )
   TYPE ( qp_type ) :: qp
   TYPE ( QPA_control_type ) :: control
   TYPE ( result_type ) :: res
   REAL ( KIND = rp_ ) :: h2( 2, 2 ), a2( 2, 2 ), h1( 1, 1 ), a1( 1, 1 )
   CALL set_controls( control )
   CALL eye( h2, one )
!  x1 + x2 >= 3 and x1 + x2 <= 1
   a2 = one
   CALL make_dense( qp, 2_ip_, 2_ip_, h2, a2, (/ zero, zero /),                &
                    (/ - big_bound, - big_bound /), (/ big_bound, big_bound /),&
                    (/ 3.0_rp_, - big_bound /), (/ big_bound, one /) )
   CALL solve( qp, control, res )
   CALL check_status( res, GALAHAD_error_primal_infeasible,                    &
                      'contradictory constraints' )
!  inconsistent dependent equalities x1 + x2 = 1, 2 x1 + 2 x2 = 3
   a2( 2, : ) = 2.0_rp_
   CALL make_dense( qp, 2_ip_, 2_ip_, h2, a2, (/ zero, zero /),                &
                    (/ - big_bound, - big_bound /), (/ big_bound, big_bound /),&
                    (/ one, 3.0_rp_ /), (/ one, 3.0_rp_ /) )
   CALL solve( qp, control, res )
   CALL check_status( res, GALAHAD_error_primal_infeasible,                    &
                      'inconsistent dependent equalities' )
!  constraints and bounds in conflict: x1 + x2 >= 3 with 0 <= x <= 1
   a2 = zero ; a2( 1, : ) = one
   CALL make_dense( qp, 2_ip_, 1_ip_, h2, a2( 1 : 1, : ), (/ zero, zero /),    &
                    (/ zero, zero /), (/ one, one /),                          &
                    (/ 3.0_rp_ /), (/ big_bound /) )
   CALL solve( qp, control, res )
   CALL check_status( res, GALAHAD_error_primal_infeasible,                    &
                      'constraints in conflict with bounds' )
!  a zero row with inconsistent bounds 1 <= 0 x
   a2 = zero ; a2( 1, 1 ) = one
   CALL make_dense( qp, 2_ip_, 2_ip_, h2, a2, (/ zero, zero /),                &
                    (/ - big_bound, - big_bound /), (/ big_bound, big_bound /),&
                    (/ zero, one /), (/ big_bound, big_bound /) )
   CALL solve( qp, control, res )
   CALL check_status( res, GALAHAD_error_primal_infeasible,                    &
                      'zero row with 1 <= 0 x' )
!  unbounded LP: min -x, x >= 0
   h1 = zero ; a1 = zero
   CALL make_dense( qp, 1_ip_, 0_ip_, h1, a1, (/ - one /), (/ zero /),         &
                    (/ big_bound /), (/ zero /), (/ zero /) )
   CALL solve( qp, control, res )
   CALL check_status( res, GALAHAD_error_unbounded, 'unbounded LP' )
!  unbounded nonconvex QP: min -x^2/2
   h1 = - one
   CALL make_dense( qp, 1_ip_, 0_ip_, h1, a1, (/ zero /), (/ - big_bound /),   &
                    (/ big_bound /), (/ zero /), (/ zero /) )
   CALL solve( qp, control, res, x0 = (/ 0.1_rp_ /) )
   CALL check_status( res, GALAHAD_error_unbounded, 'unbounded nonconvex QP' )
!  the same, starting from the stationary point x = 0 (a maximum)
   CALL solve( qp, control, res, x0 = (/ zero /) )
   CALL check_status( res, GALAHAD_error_unbounded,                            &
                      'unbounded nonconvex QP from a stationary point' )
   END SUBROUTINE case_infeasible_unbounded

!  =========================================================================
!  fixed variables (QPP removes them and shifts the constraint bounds)
!  =========================================================================

   SUBROUTINE case_fixed_variables( )
   TYPE ( qp_type ) :: qp
   TYPE ( QPA_control_type ) :: control
   TYPE ( result_type ) :: res
   REAL ( KIND = rp_ ) :: h4( 4, 4 ), a4( 1, 4 ), rhs
   CALL set_controls( control )
!  three variables fixed at 1, constraint 0.1 x1 + 0.2 x2 + 0.3 x3 = rhs with
!  rhs the floating-point sum of the terms, so the fixed values satisfy it;
!  removing the fixed variables leaves a residual of order eps
   CALL eye( h4, zero ) ; h4( 4, 4 ) = one
   a4 = zero ; a4( 1, 1 : 3 ) = (/ 0.1_rp_, 0.2_rp_, 0.3_rp_ /)
   rhs = 0.1_rp_ + 0.2_rp_ + 0.3_rp_
   CALL make_dense( qp, 4_ip_, 1_ip_, h4, a4, (/ zero, zero, zero, - one /),   &
                    (/ one, one, one, - 10.0_rp_ /),                           &
                    (/ one, one, one, 10.0_rp_ /), (/ rhs /), (/ rhs /) )
   CALL solve( qp, control, res )
   CALL check( qp, res, 'row whose variables are all fixed (equality)' )
!  the same as an inequality, active at the fixed values
   CALL make_dense( qp, 4_ip_, 1_ip_, h4, a4, (/ zero, zero, zero, - one /),   &
                    (/ one, one, one, - 10.0_rp_ /),                           &
                    (/ one, one, one, 10.0_rp_ /), (/ rhs /), (/ big_bound /) )
   CALL solve( qp, control, res )
   CALL check( qp, res, 'row whose variables are all fixed (lower bound)' )
   END SUBROUTINE case_fixed_variables

!  =========================================================================
!  duplicated entries in H and A, which should be summed: every entry of a
!  random problem with a planted solution is split into two halves, given as
!  separate entries; the solution must be that of the original problem, and
!  the data given to QPA must be restored on exit
!  =========================================================================

   SUBROUTINE case_duplicates( )
   TYPE ( qp_type ) :: qp, qpd
   TYPE ( QPA_control_type ) :: control
   TYPE ( result_type ) :: res
   INTEGER ( KIND = ip_ ) :: trial, nbad, nunrestored, n, m
   LOGICAL :: ok, restored
   CHARACTER ( LEN = 80 ) :: lab
   CALL set_controls( control )
   nbad = 0 ; nunrestored = 0
   DO trial = 1, 10
     n = 5 + irand( 40_ip_ ) ; m = irand( n )
     CALL planted( qp, n, m, zero, zero, 0_ip_, one )
     CALL split_entries( qp, qpd )
     CALL solve( qpd, control, res, restored = restored )
     WRITE( lab, "( 'duplicates trial ', I0, ' (n = ', I0, ', m = ', I0,     &
    &               ')' )" ) trial, n, m
     CALL check( qp, res, TRIM( lab ), ok )
     IF ( .NOT. ok ) nbad = nbad + 1
     IF ( .NOT. restored ) nunrestored = nunrestored + 1
   END DO
   WRITE( lab, "( 'every entry duplicated: 10 problems' )" )
   IF ( nbad > 0 ) WRITE( lab, "( A, ' (', I0, ' failed)' )" ) TRIM( lab ), nbad
   CALL report( nbad == 0, TRIM( lab ) )
   WRITE( lab, "( 'duplicated entries restored on exit: 10 problems' )" )
   IF ( nunrestored > 0 )                                                      &
     WRITE( lab, "( A, ' (', I0, ' failed)' )" ) TRIM( lab ), nunrestored
   CALL report( nunrestored == 0, TRIM( lab ) )
   END SUBROUTINE case_duplicates

!  split every entry of H and A into two halves, the second halves being
!  appended after all of the original entries

   SUBROUTINE split_entries( qp, qpd )
   TYPE ( qp_type ), INTENT( IN ) :: qp
   TYPE ( qp_type ), INTENT( OUT ) :: qpd
   INTEGER ( KIND = ip_ ) :: hne, ane
   REAL ( KIND = rp_ ), PARAMETER :: frac = 0.3_rp_
   qpd = qp
   hne = qp%h_ne ; ane = qp%a_ne
   qpd%h_ne = 2 * hne ; qpd%a_ne = 2 * ane
   DEALLOCATE( qpd%h_row, qpd%h_col, qpd%h_val,                               &
               qpd%a_row, qpd%a_col, qpd%a_val )
   ALLOCATE( qpd%h_row( MAX( 2 * hne, 1 ) ), qpd%h_col( MAX( 2 * hne, 1 ) ),  &
             qpd%h_val( MAX( 2 * hne, 1 ) ), qpd%a_row( MAX( 2 * ane, 1 ) ),  &
             qpd%a_col( MAX( 2 * ane, 1 ) ), qpd%a_val( MAX( 2 * ane, 1 ) ) )
   qpd%h_row( : hne ) = qp%h_row( : hne )
   qpd%h_row( hne + 1 : 2 * hne ) = qp%h_row( : hne )
   qpd%h_col( : hne ) = qp%h_col( : hne )
   qpd%h_col( hne + 1 : 2 * hne ) = qp%h_col( : hne )
   qpd%h_val( : hne ) = frac * qp%h_val( : hne )
   qpd%h_val( hne + 1 : 2 * hne ) = qp%h_val( : hne ) - qpd%h_val( : hne )
   qpd%a_row( : ane ) = qp%a_row( : ane )
   qpd%a_row( ane + 1 : 2 * ane ) = qp%a_row( : ane )
   qpd%a_col( : ane ) = qp%a_col( : ane )
   qpd%a_col( ane + 1 : 2 * ane ) = qp%a_col( : ane )
   qpd%a_val( : ane ) = frac * qp%a_val( : ane )
   qpd%a_val( ane + 1 : 2 * ane ) = qp%a_val( : ane ) - qpd%a_val( : ane )
   END SUBROUTINE split_entries

!  =========================================================================
!  extreme scaling and infinite bounds
!  =========================================================================

   SUBROUTINE case_scaling_and_bounds( )
   TYPE ( qp_type ) :: qp
   TYPE ( QPA_control_type ) :: control
   TYPE ( result_type ) :: res
   INTEGER ( KIND = ip_ ) :: k
   REAL ( KIND = rp_ ), PARAMETER :: scales( 4 ) =                             &
     (/ 1.0E-6_rp_, 1.0E-3_rp_, 1.0E+3_rp_, 1.0E+6_rp_ /)
   CHARACTER ( LEN = 60 ) :: lab
   CALL set_controls( control )
   DO k = 1, SIZE( scales )
     CALL planted( qp, 30_ip_, 15_ip_, zero, zero, 0_ip_, scales( k ) )
     CALL solve( qp, control, res, rho = 10.0_rp_ * scales( k ) )
     WRITE( lab, "( 'objective and multipliers scaled by ', ES8.1 )" )      &
       scales( k )
     CALL check( qp, res, TRIM( lab ) )
   END DO
!  infinite bounds given as +-1e30 (beyond control%infinity) and finite but
!  huge inactive bounds +-1e18
   CALL planted( qp, 30_ip_, 15_ip_, zero, zero, 0_ip_, one )
   WHERE ( qp%x_l <= - infinity ) qp%x_l = - 1.0E+30_rp_
   WHERE ( qp%x_u >= infinity ) qp%x_u = 1.0E+30_rp_
   CALL solve( qp, control, res )
   CALL check( qp, res, 'infinite bounds given as +-1e30' )
   WHERE ( qp%x_l <= - infinity ) qp%x_l = - 1.0E+18_rp_
   WHERE ( qp%x_u >= infinity ) qp%x_u = 1.0E+18_rp_
   CALL solve( qp, control, res )
   CALL check( qp, res, 'huge finite inactive bounds +-1e18' )
   END SUBROUTINE case_scaling_and_bounds

!  =========================================================================
!  starting points and warm starts
!  =========================================================================

   SUBROUTINE case_starts( )
   TYPE ( qp_type ) :: qp
   TYPE ( QPA_control_type ) :: control
   TYPE ( result_type ) :: res, res0
   INTEGER ( KIND = ip_ ) :: cs
   CHARACTER ( LEN = 60 ) :: lab
   CALL set_controls( control )
   CALL planted( qp, 40_ip_, 25_ip_, 0.3_rp_, zero, 2_ip_, one )
   DO cs = 1, 4
     control%cold_start = cs
     CALL solve( qp, control, res )
     WRITE( lab, "( 'cold_start = ', I0 )" ) cs
     CALL check( qp, res, TRIM( lab ) )
   END DO
   control%cold_start = 1
   CALL solve( qp, control, res, x0 = qp%x_star )
   CALL check( qp, res, 'cold_start = 1 from the solution' )
   CALL solve( qp, control, res, x0 = qp%x_star + 1.0E+6_rp_ )
   CALL check( qp, res, 'cold_start = 1 from x* + 1e6' )
!  warm start (cold_start = 0) with the optimal and with an empty working set
   control%cold_start = 3
   CALL solve( qp, control, res0 )
   control%cold_start = 0
   CALL solve( qp, control, res, x0 = res0%x, c_stat0 = res0%c_stat,          &
               b_stat0 = res0%b_stat )
   CALL check( qp, res, 'cold_start = 0 with the optimal working set' )
   CALL solve( qp, control, res, c_stat0 = 0 * res0%c_stat,                    &
               b_stat0 = 0 * res0%b_stat )
   CALL check( qp, res, 'cold_start = 0 with an empty working set' )
   CALL solve( qp, control, res, c_stat0 = - SIGN( 1_ip_, res0%c_stat + 1 ),   &
               b_stat0 = SIGN( 1_ip_, res0%b_stat ) )
   CALL check( qp, res, 'cold_start = 0 with a wrong working set' )
   END SUBROUTINE case_starts

!  =========================================================================
!  non-default control parameters
!  =========================================================================

   SUBROUTINE case_controls( )
   TYPE ( qp_type ) :: qp
   TYPE ( QPA_control_type ) :: control, base
   TYPE ( result_type ) :: res
   INTEGER ( KIND = ip_ ) :: k
   CHARACTER ( LEN = 60 ) :: lab
   CALL set_controls( base )
   CALL planted( qp, 40_ip_, 25_ip_, 0.3_rp_, zero, 2_ip_, one )
   DO k = 1, 22
     control = base
     SELECT CASE ( k )
     CASE ( 1 ) ; control%factor = 1 ; lab = 'factor = 1 (Schur complement)'
     CASE ( 2 ) ; control%factor = 2 ; lab = 'factor = 2 (augmented system)'
     CASE ( 3 ) ; control%precon = 1 ; lab = 'precon = 1 (none)'
     CASE ( 4 ) ; control%precon = 2 ; lab = 'precon = 2 (full)'
     CASE ( 5 ) ; control%precon = 3 ; lab = 'precon = 3 (band)'
     CASE ( 6 ) ; control%precon = 3 ; control%nsemib = 0
                  lab = 'precon = 3, nsemib = 0'
     CASE ( 7 ) ; control%precon = 4 ; lab = 'precon = 4 (diagonal)'
     CASE ( 8 ) ; control%deletion_strategy = 1 ; lab = 'deletion_strategy = 1'
     CASE ( 9 ) ; control%deletion_strategy = 5 ; lab = 'deletion_strategy = 5'
     CASE ( 10 ) ; control%randomize = .FALSE. ; lab = 'randomize = .false.'
     CASE ( 11 ) ; control%max_sc = 1 ; lab = 'max_sc = 1'
     CASE ( 12 ) ; control%max_col = 1 ; lab = 'max_col = 1'
     CASE ( 13 ) ; control%inner_stop_relative = 0.5_rp_
                   lab = 'inner_stop_relative = 0.5'
     CASE ( 14 ) ; control%feas_tol = 1.0E-8_rp_ ; lab = 'feas_tol = 1e-8'
     CASE ( 15 ) ; control%treat_zero_bounds_as_general = .TRUE.
                   lab = 'treat_zero_bounds_as_general'
     CASE ( 16 ) ; control%full_max_fill = 1 ; lab = 'full_max_fill = 1'
     CASE ( 17 ) ; control%cg_maxit = 1 ; lab = 'cg_maxit = 1'
     CASE ( 18 ) ; control%infeas_check_interval = 1
                   lab = 'infeas_check_interval = 1'
     CASE ( 19 ) ; control%symmetric_linear_solver = 'sils'
                   lab = 'symmetric_linear_solver = sils'
     CASE ( 20 ) ; control%symmetric_linear_solver = 'sytr'
                   lab = 'symmetric_linear_solver = sytr'
     CASE ( 21 ) ; control%increase_rho_g_factor = 100.0_rp_
                   control%increase_rho_b_factor = 100.0_rp_
                   lab = 'increase_rho_g/b_factor = 100'
     CASE ( 22 ) ; control%multiplier_tol = 1.0E-6_rp_
                   lab = 'multiplier_tol = 1e-6'
     END SELECT
     CALL solve( qp, control, res )
     CALL check( qp, res, TRIM( lab ) )
   END DO
!  too few iterations
   control = base ; control%maxit = 1
   CALL solve( qp, control, res )
   CALL check_status( res, GALAHAD_error_max_iterations, 'maxit = 1' )
   END SUBROUTINE case_controls

!  =========================================================================
!  l_1 penalty problems (solve_qp = .false.) and larger problems
!  =========================================================================

   SUBROUTINE case_l1_and_large( )
   TYPE ( qp_type ) :: qp
   TYPE ( QPA_control_type ) :: control
   TYPE ( result_type ) :: res
   INTEGER ( KIND = ip_ ) :: trial, nbad
   LOGICAL :: ok
   CHARACTER ( LEN = 60 ) :: lab
   CALL set_controls( control )
!  with rho = 10 above every multiplier (all at most 2 here) the l_1 penalty
!  is exact, so the l_1 problem has the same solution as the QP
   control%solve_qp = .FALSE.
   nbad = 0
   DO trial = 1, 10
     CALL planted( qp, 10_ip_ + irand( 30_ip_ ), irand( 20_ip_ ), 0.2_rp_,     &
                   zero, 0_ip_, one )
     CALL solve( qp, control, res )
     WRITE( lab, "( 'l_1 problem trial ', I0 )" ) trial
     CALL check( qp, res, TRIM( lab ), ok )
     IF ( .NOT. ok ) nbad = nbad + 1
   END DO
   CALL report( nbad == 0,                                                     &
               'exact l_1 penalty (solve_qp = .false.): 10 problems' )
   control%solve_qp = .TRUE.
   nbad = 0
   DO trial = 1, 4
     CALL planted( qp, 300_ip_, 150_ip_ + 25_ip_ * trial, 0.2_rp_, 0.05_rp_,   &
                   3_ip_, one )
     CALL solve( qp, control, res )
     WRITE( lab, "( 'large problem trial ', I0 )" ) trial
     CALL check( qp, res, TRIM( lab ), ok )
     IF ( .NOT. ok ) nbad = nbad + 1
   END DO
   CALL report( nbad == 0,                                                     &
               'larger problems (n = 300, m = 175..250): 4 problems' )
   END SUBROUTINE case_l1_and_large

!  =========================================================================
!  larger problems on which, in single precision, an update of the Schur
!  complement once failed when a constraint was added to the working set.
!  The record of the working set was then left inconsistent, so that every
!  later factorization was of a singular matrix, and QPA repeated the same
!  failure until it reached its iteration limit. The last problem, solved
!  with a large pivot tolerance, also once ended in a STOP when the Schur
!  complement of the reference matrix was formed
!  =========================================================================

   SUBROUTINE case_failed_schur_update( )
   TYPE ( qp_type ) :: qp
   TYPE ( QPA_control_type ) :: control
   TYPE ( result_type ) :: res
   INTEGER ( KIND = ip_ ) :: trial
   INTEGER ( KIND = i8_ ), DIMENSION( 3 ), PARAMETER :: seeds =               &
     (/ 79365_i8_, 261527_i8_, - 6340995906382703248_i8_ /)
   INTEGER ( KIND = ip_ ), DIMENSION( 3 ), PARAMETER :: ms =                   &
     (/ 175_ip_, 200_ip_, 250_ip_ /)
   CHARACTER ( LEN = 60 ) :: lab
   CALL set_controls( control )
   DO trial = 1, 3
     seed = seeds( trial )
     CALL planted( qp, 300_ip_, ms( trial ), 0.2_rp_, 0.05_rp_, 3_ip_, one )
     CALL solve( qp, control, res )
     WRITE( lab, "( 'seeded larger problem ', I0 )" ) trial
     CALL check( qp, res, TRIM( lab ) )
   END DO
   control%SLS_control%relative_pivot_tolerance = 0.1_rp_
   seed = seeds( 3 )
   CALL planted( qp, 300_ip_, ms( 3 ), 0.2_rp_, 0.05_rp_, 3_ip_, one )
   CALL solve( qp, control, res )
   CALL check( qp, res, 'seeded larger problem 3, pivot tolerance 0.1' )
   END SUBROUTINE case_failed_schur_update

!  in the l_1 problems, a violated equality constraint is penalized like any
!  other: q(x) = 1 + 2 x_2 + 1/2 x^T H x with H = ( 1 0 0 ; 0 2 1 ; 0 1 3 ),
!  1 <= 2 x_1 + x_2 <= 2, x_2 + x_3 = b, -1 <= x_1 <= 1, x_3 <= 2 and
!  rho_g = rho_b = 1. For b = 2 and 5, the minimizer violates the equality
!  from below (with merit 61/23 and 130/23), and for b = - 3 from above
!  (merit 5/2), so the multiplier of the equality is rho_g and - rho_g

   SUBROUTINE case_l1_equalities( )
   INTEGER ( KIND = ip_ ), PARAMETER :: n = 3, m = 2, a_ne = 4, h_ne = 4
   TYPE ( QPA_control_type ) :: control
   TYPE ( QPA_inform_type ) :: inform
   TYPE ( QPA_full_data_type ), SAVE :: fdata
   INTEGER ( KIND = ip_ ) :: status, k, bc
   INTEGER ( KIND = ip_ ) :: X_stat( n ), C_stat( m ), H_ptr( n + 1 )
   INTEGER ( KIND = ip_ ) :: A_ptr( m + 1 )
   INTEGER ( KIND = ip_ ), PARAMETER :: H_row( h_ne ) = (/ 1, 2, 3, 3 /)
   INTEGER ( KIND = ip_ ), PARAMETER :: H_col( h_ne ) = (/ 1, 2, 2, 3 /)
   INTEGER ( KIND = ip_ ), PARAMETER :: A_row( a_ne ) = (/ 1, 1, 2, 2 /)
   INTEGER ( KIND = ip_ ), PARAMETER :: A_col( a_ne ) = (/ 1, 2, 2, 3 /)
   REAL ( KIND = rp_ ), PARAMETER :: H_val( h_ne ) =                           &
     (/ 1.0_rp_, 2.0_rp_, 1.0_rp_, 3.0_rp_ /)
   REAL ( KIND = rp_ ), PARAMETER :: A_val( a_ne ) =                           &
     (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
   REAL ( KIND = rp_ ), PARAMETER :: G( n ) = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_ /)
   REAL ( KIND = rp_ ), DIMENSION( 3 ), PARAMETER ::                           &
     b = (/ 2.0_rp_, 5.0_rp_, - 3.0_rp_ /),                                    &
     merit = (/ 61.0_rp_ / 23.0_rp_, 130.0_rp_ / 23.0_rp_, 2.5_rp_ /),         &
     y_eq = (/ 1.0_rp_, 1.0_rp_, - 1.0_rp_ /)
   REAL ( KIND = rp_ ) :: X( n ), Z( n ), C( m ), Y( m ), C_l( m ), C_u( m )
   REAL ( KIND = rp_ ) :: X_l( n ), X_u( n ), tol
   CHARACTER ( LEN = 60 ) :: lab
   tol = SQRT( EPSILON( one ) )
   X_l = (/ - one, - big_bound, - big_bound /)
   X_u = (/ one, big_bound, 2.0_rp_ /)
   DO bc = 1, 2
     DO k = 1, 3
       C_l = (/ one, b( k ) /) ; C_u = (/ 2.0_rp_, b( k ) /)
       CALL QPA_initialize( fdata, control, inform )
       control%symmetric_linear_solver = 'sytr'
       control%infinity = infinity
       CALL QPA_import( control, fdata, status, n, m,                          &
                        'coordinate', h_ne, H_row, H_col, H_ptr,               &
                        'coordinate', a_ne, A_row, A_col, A_ptr )
       X = zero ; Y = zero ; Z = zero
       IF ( bc == 1 ) THEN
         CALL QPA_solve_l1qp( fdata, status, H_val, G, one, one, one,          &
                              A_val, C_l, C_u, X_l, X_u, X, C, Y, Z,           &
                              X_stat, C_stat )
       ELSE
         CALL QPA_solve_bcl1qp( fdata, status, H_val, G, one, one,             &
                                A_val, C_l, C_u, X_l, X_u, X, C, Y, Z,         &
                                X_stat, C_stat )
       END IF
       CALL QPA_information( fdata, inform, status )
       IF ( bc == 1 ) THEN
         WRITE( lab, "( 'l_1 problem with equality = ', F4.1 )" ) b( k )
       ELSE
         WRITE( lab, "( 'bcl_1 problem with equality = ', F4.1 )" ) b( k )
       END IF
       CALL report( inform%status == GALAHAD_ok .AND.                          &
                    ABS( inform%merit - merit( k ) ) <= tol .AND.              &
                    ABS( Y( 2 ) - y_eq( k ) ) <= tol, TRIM( lab ) )
       CALL QPA_terminate( fdata, control, inform )
     END DO
   END DO
   END SUBROUTINE case_l1_equalities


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
     TYPE ( QPA_data_type ), SAVE :: dataf
     TYPE ( QPA_control_type ) :: controlf
     TYPE ( QPA_inform_type ) :: informf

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
       CALL QPA_initialize( dataf, controlf, informf )
       CALL WHICH_sls( controlf )
       controlf%infinity = infty_f
       controlf%solve_qp = .TRUE.
       DO pass = 1, 2
         pf%new_problem_structure = pass == 1
         CALL FORMAT_SET_MATRICES( pf, .TRUE., types( ih ), types( ia ),       &
                                   fmt_id( ih ), fmt_id( ia ),                 &
                                   REAL( pass, KIND = rp_ ) )
         pf%X = 0.0_rp_ ; pf%Y = 0.0_rp_ ; pf%Z = 0.0_rp_
         CALL QPA_solve( pf, C_stat_f, B_stat_f, dataf, controlf, informf )
         IF ( informf%status /= 0 ) THEN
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
       CALL QPA_terminate( dataf, controlf, informf )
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

!-*-*-*-   I M P O R T _ F O R M A T _ T E S T S   S U B R O U T I N E   -*-*-*-

     SUBROUTINE IMPORT_FORMAT_TESTS( )

!  Check that QPA_import accepts H and A in each of the six storage formats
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
     TYPE ( QPA_control_type ) :: control_f
     TYPE ( QPA_inform_type ) :: inform_f
     TYPE ( QPA_full_data_type ), SAVE :: data_f

!  the entries of A and H, in co-ordinate order, for the two solves

     a_coord( : , 1 ) = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
     a_coord( : , 2 ) = (/ 2.0_rp_, 1.0_rp_, 3.0_rp_, 1.0_rp_ /)
     h_coord( : , 1 ) = (/ 1.0_rp_, 2.0_rp_, 1.0_rp_, 3.0_rp_ /)
     h_coord( : , 2 ) = (/ 1.0_rp_, 2.0_rp_, 1.0_rp_, 4.0_rp_ /)
     tol = EPSILON( 1.0_rp_ ) ** 0.25

     WRITE( 6, "( /, ' import storage format tests', / )" )
     failures = 0 ; ref = 0.0_rp_
     DO k = 1, nformats
       CALL QPA_initialize( data_f, control_f, inform_f )
       CALL WHICH_sls( control_f )
       control_f%infinity = infty_f
       CALL QPA_import( control_f, data_f, status_f, n, m,                     &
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
         CALL QPA_solve_qp( data_f, status_f, H_v, g, 1.0_rp_, A_v,            &
                            c_l, c_u, x_l, x_u, X_f, C_f, Y_f, Z_f,            &
                            X_stat_f, C_stat_f )
         CALL QPA_information( data_f, inform_f, status_f )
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
       CALL QPA_terminate( data_f, control_f, inform_f )
     END DO
     IF ( failures > 0 ) STOP 1

!  End of subroutine IMPORT_FORMAT_TESTS

     END SUBROUTINE IMPORT_FORMAT_TESTS

   END PROGRAM GALAHAD_QPA_EXAMPLE
