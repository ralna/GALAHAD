! THIS VERSION: GALAHAD 5.6 - 2026-12-10 AT 22:09 GMT.
#include "galahad_modules.h"
   PROGRAM GALAHAD_QPB_EXAMPLE
   USE GALAHAD_KINDS_precision
   USE GALAHAD_QPB_precision
   USE GALAHAD_QPT_precision, ONLY: QPT_put_H, QPT_put_A
   USE GALAHAD_SYMBOLS
   IMPLICIT NONE
   REAL ( KIND = rp_ ), PARAMETER :: infbnd = 10.0_rp_ ** 9
   REAL ( KIND = rp_ ), PARAMETER :: infty = 10.0_rp_ * infbnd
   TYPE ( QPT_problem_type ) :: p
   TYPE ( QPB_data_type ) :: data
   TYPE ( QPB_control_type ) :: control
   TYPE ( QPB_inform_type ) :: info
   INTEGER ( KIND = ip_ ) :: n, m, h_ne, a_ne, smt_stat
   INTEGER ( KIND = ip_ ) :: data_storage_type, i, status, scratch_out = 56
   CHARACTER ( len = 1 ) :: st

   n = 3 ; m = 2 ; h_ne = 4 ; a_ne = 4
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( p%H%ptr( n + 1 ), p%A%ptr( m + 1 ) )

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

     CALL QPB_initialize( data, control, info )
     CALL WHICH_sls( control )
     control%infinity = infbnd
     control%restore_problem = 1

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
       control%initial_radius = EPSILON( 1.0_rp_ ) ** 2
     ELSE IF ( status == - GALAHAD_error_max_iterations ) THEN
       control%maxit = 1
!      control%print_level = 1
     ELSE IF ( status == - GALAHAD_error_cpu_limit ) THEN
       control%cpu_time_limit = 0.0
!      control%print_level = 1
     ELSE IF ( status == - GALAHAD_error_upper_entry ) THEN
       p%H%col( 1 ) = 2
     ELSE
     END IF

     CALL QPB_solve( p, data, control, info )
     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &      F6.1, ' status = ', I6 )" ) status, info%iter, info%obj, info%status
     ELSE
       WRITE( 6, "(I2, ': QPB_solve exit status = ', I6 )") status, info%status
     END IF
     DEALLOCATE( p%H%val, p%H%row, p%H%col )
     DEALLOCATE( p%A%val, p%A%row, p%A%col )
     CALL QPB_terminate( data, control, info )
   END DO
   CALL QPB_terminate( data, control, info )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C )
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
   p%new_problem_structure = .TRUE.
   p%n = n ; p%m = m ; p%H%ne = h_ne ; p%A%ne = a_ne
   p%f = 0.0_rp_
   p%G = (/ 0.0_rp_ /)
   p%X_l = (/ 0.0_rp_ /)
   p%X_u = (/ infty /)
   p%H%val = (/ - 1.0_rp_ /)
   p%H%row = (/ 1 /)
   p%H%col = (/ 1 /)
   CALL QPB_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infbnd
   control%restore_problem = 1
!  control%print_level = 1
   p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
   CALL QPB_solve( p, data, control, info )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &      F6.1, ' status = ', I6 )" ) status, info%iter, info%obj, info%status
     ELSE
       WRITE( 6, "(I2, ': QPB_solve exit status = ', I6 )") status, info%status
   END IF
   CALL QPB_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%A%val, p%A%row, p%A%col )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C )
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

   p%n = n ; p%m = m ; p%f = 0.96_rp_
   p%G = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_ /)
   p%C_l = (/ 1.0_rp_, 2.0_rp_ /)
   p%C_u = (/ 4.0_rp_, infty /)
   p%X_l = (/ - 1.0_rp_, - infty, - infty /)
   p%X_u = (/ 1.0_rp_, infty, 2.0_rp_ /)

   DO data_storage_type = -3, 0
     CALL QPB_initialize( data, control, info )
     CALL WHICH_sls( control )
     control%infinity = infbnd
     control%restore_problem = 2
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
       END IF
       p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
       CALL QPB_solve( p, data, control, info )
      IF ( info%status == 0 ) THEN
         WRITE( 6, "( A1,I1,':', I6, ' iterations. Optimal objective value = ',&
       &       F6.1, ' status = ', I6 )") st, i,info%iter, info%obj, info%status
       ELSE
         WRITE( 6, "( A1, I1,': QPB_solve exit status = ', I6 ) " )           &
           st, i, info%status
       END IF
     END DO
     CALL QPB_terminate( data, control, info )
     DEALLOCATE( p%H%val, p%H%row, p%H%col )
     DEALLOCATE( p%A%val, p%A%row, p%A%col )
     DEALLOCATE( p%A%type, p%H%type )
!    STOP
   END DO
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C )
   DEALLOCATE( p%H%ptr, p%A%ptr )

!  =============================
!  basic test of various options
!  =============================

   WRITE( 6, "( /, ' basic tests of options ', / )" )

   n = 2 ; m = 1 ; h_ne = 3 ; a_ne = 2
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( p%H%ptr( n + 1 ), p%A%ptr( m + 1 ) )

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
   p%H%col = (/ 1, 2, 1 /)
   p%H%ptr = (/ 1, 2, 4 /)
   IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
   CALL SMT_put( p%A%type, 'SPARSE_BY_ROWS', smt_stat )
   p%A%col = (/ 1, 2 /)
   p%A%ptr = (/ 1, 3 /)
   CALL QPB_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infbnd
   control%restore_problem = 2
! control%print_level = 1
! control%SBLS_control%print_level = 1
! control%LSQP_control%print_level = 1

!  test with new and existing data

   DO i = 0, 20
     IF ( i == 0 ) THEN
       control%precon = 0
     ELSE IF ( i == 1 ) THEN
       control%SBLS_control%preconditioner = 1
     ELSE IF ( i == 2 ) THEN
       control%SBLS_control%preconditioner = 2
     ELSE IF ( i == 3 ) THEN
       control%SBLS_control%preconditioner = 3
     ELSE IF ( i == 4 ) THEN
       control%SBLS_control%preconditioner = 4
     ELSE IF ( i == 5 ) THEN
       control%SBLS_control%preconditioner = 5
     ELSE IF ( i == 6 ) THEN
       control%SBLS_control%preconditioner = 11
     ELSE IF ( i == 7 ) THEN
       control%SBLS_control%preconditioner = 12
     ELSE IF ( i == 8 ) THEN
       control%SBLS_control%preconditioner = - 1
     ELSE IF ( i == 9 ) THEN
       control%SBLS_control%preconditioner = - 2
     ELSE IF ( i == 10 ) THEN
       control%SBLS_control%factorization = - 1
     ELSE IF ( i == 11 ) THEN
       control%SBLS_control%factorization = 1
     ELSE IF ( i == 12 ) THEN
       control%SBLS_control%factorization = 1
       control%SBLS_control%max_col = 0
     ELSE IF ( i == 13 ) THEN
       control%SBLS_control%factorization = 2
       control%SBLS_control%preconditioner = 0
     ELSE IF ( i == 14 ) THEN
       control%SBLS_control%preconditioner = 1
     ELSE IF ( i == 15 ) THEN
       control%SBLS_control%preconditioner = 2
     ELSE IF ( i == 16 ) THEN
       control%SBLS_control%preconditioner = 3
     ELSE IF ( i == 17 ) THEN
       control%SBLS_control%preconditioner = 5
     ELSE IF ( i == 18 ) THEN
       control%center = .FALSE.
     ELSE IF ( i == 19 ) THEN
       control%primal = .TRUE.
     ELSE IF ( i == 20 ) THEN
       control%feasol = .FALSE.
     END IF

     p%H%val = (/ 1.0_rp_, 1.0_rp_, 0.25_rp_ /)
     p%A%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
!    control%print_level = 1
     CALL QPB_solve( p, data, control, info )
!    write(6,"('x=', 2ES12.4)") p%X
     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &       F6.1, ' status = ', I6 )" ) i, info%iter, info%obj, info%status
     ELSE
       WRITE( 6, "( I2, ': QPB_solve exit status = ', I6 ) " ) i, info%status
     END IF
   END DO
   CALL QPB_terminate( data, control, info )

!  case when there are no bounded variables

   p%X_l = (/ - infty, - infty /)
   p%X_u = (/ infty, infty /)
   p%new_problem_structure = .TRUE.
   IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
   CALL SMT_put( p%H%type, 'SPARSE_BY_ROWS', smt_stat )
   p%H%col = (/ 1, 2, 1 /)
   p%H%ptr = (/ 1, 2, 4 /)
   IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
   CALL SMT_put( p%A%type, 'SPARSE_BY_ROWS', smt_stat )
   p%A%col = (/ 1, 2 /)
   p%A%ptr = (/ 1, 3 /)
   CALL QPB_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infbnd
   control%restore_problem = 2
!  control%print_level = 4
   DO i = 21, 21
     p%H%val = (/ 1.0_rp_, 1.0_rp_, 0.0_rp_ /)
     p%A%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
     CALL QPB_solve( p, data, control, info )
!    write(6,"('x=', 2ES12.4)") p%X
     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &       F6.1, ' status = ', I6 )" ) i, info%iter, info%obj, info%status
     ELSE
       WRITE( 6, "( I2, ': QPB_solve exit status = ', I6 ) " ) i, info%status
     END IF
   END DO
   CALL QPB_terminate( data, control, info )

!  case when there are no free variables ...

   p%X_l = (/ 0.5_rp_, 0.5_rp_ /)
   p%X_u = (/ 0.5_rp_, 0.5_rp_ /)
   p%new_problem_structure = .TRUE.
   IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
   CALL SMT_put( p%H%type, 'SPARSE_BY_ROWS', smt_stat )
   p%H%col = (/ 1, 2, 1 /)
   p%H%ptr = (/ 1, 2, 4 /)
   IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
   CALL SMT_put( p%A%type, 'SPARSE_BY_ROWS', smt_stat )
   p%A%col = (/ 1, 2 /)
   p%A%ptr = (/ 1, 3 /)
   CALL QPB_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infbnd
   control%restore_problem = 2
!  control%print_level = 11
!  control%out = 6
!  control%error = 6
   DO i = 22, 22
     p%H%val = (/ 1.0_rp_, 1.0_rp_, 0.0_rp_ /)
     p%A%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
!    control%print_level = 1
     CALL QPB_solve( p, data, control, info )
!    write(6,"('x=', 2ES12.4)") p%X
     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &       F6.1, ' status = ', I6 )" ) i, info%iter, info%obj, info%status
     ELSE
       WRITE( 6, "( I2, ': QPB_solve exit status = ', I6 ) " ) i, info%status
     END IF
   END DO
   CALL QPB_terminate( data, control, info )

!  ... and infeasible

!   p%C_l = (/ 0.0_rp_ /)
!   p%C_u = (/ 0.0_rp_ /)

!   CALL QPB_initialize( data, control, info )
!   CALL WHICH_sls( control )
!   control%infinity = infbnd
!   control%restore_problem = 2
!!  control%print_level = 11
!!  control%out = 6
!!  control%error = 6
!   DO i = 23, 23
!     p%H%val = (/ 1.0_rp_, 1.0_rp_ /)
!     p%A%val = (/ 1.0_rp_, 1.0_rp_ /)
!     p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
!!    control%print_level = 1
!     CALL QPB_solve( p, data, control, info )
!!    write(6,"('x=', 2ES12.4)") p%X
!     IF ( info%status == 0 ) THEN
!       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',   &
!     &       F6.1, ' status = ', I6 )" ) i, info%iter, info%obj, info%status
!     ELSE
!       WRITE( 6, "( I2, ': QPB_solve exit status = ', I6 ) " ) i, info%status
!     END IF
!   END DO
!   CALL QPB_terminate( data, control, info )

   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%A%val, p%A%row, p%A%col )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C )
   DEALLOCATE( p%H%ptr, p%A%ptr )
   DEALLOCATE( p%A%type, p%H%type )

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
   p%H%val = (/ 1.0_rp_, 1.0_rp_, 2.0_rp_, 2.0_rp_, 3.0_rp_, 3.0_rp_,          &
                4.0_rp_, 4.0_rp_, 5.0_rp_, 5.0_rp_, 6.0_rp_, 6.0_rp_,          &
                7.0_rp_, 7.0_rp_ /)
   p%H%row = (/ 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14 /)
   p%H%col = (/ 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7 /)

   CALL QPB_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infbnd
   control%restore_problem = 1
   control%print_level = 101
   control%itref_max = 3
   control%out = scratch_out
   control%error = scratch_out
!  control%print_level = 1
!  control%out = 6
!  control%error = 6
   p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
   OPEN( UNIT = scratch_out, STATUS = 'SCRATCH' )
   CALL QPB_solve( p, data, control, info )
   CLOSE( UNIT = scratch_out )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &       F6.1, ' status = ', I6 )" ) 1, info%iter, info%obj, info%status
   ELSE
     WRITE( 6, "( I2, ': QPB_solve exit status = ', I6 ) " ) 1, info%status
   END IF
   CALL QPB_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%A%val, p%A%row, p%A%col )
   DEALLOCATE( p%H%ptr, p%A%ptr )
   DEALLOCATE( p%A%type, p%H%type )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C )

!  Second problem

   n = 14 ; m = 17 ; h_ne = 14 ; a_ne = 46
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( p%H%ptr( n + 1 ), p%A%ptr( m + 1 ) )
   ALLOCATE( p%H%val( h_ne ), p%H%row( h_ne ), p%H%col( h_ne ) )
   ALLOCATE( p%A%val( a_ne ), p%A%row( a_ne ), p%A%col( a_ne ) )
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

   CALL QPB_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infbnd
   control%restore_problem = 0
   control%treat_zero_bounds_as_general = .TRUE.
   p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
   CALL QPB_solve( p, data, control, info )
!write(6,*) ' solver ', info%sbls_inform%sls_inform%solver
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &       F6.1, ' status = ', I6 )" ) 2, info%iter, info%obj, info%status
   ELSE
     WRITE( 6, "( I2, ': QPB_solve exit status = ', I6 ) " ) 2, info%status
   END IF
   CALL QPB_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%A%val, p%A%row, p%A%col )
   DEALLOCATE( p%H%ptr, p%A%ptr )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C )
   DEALLOCATE( p%A%type, p%H%type )
   IF ( ALLOCATED( p%WEIGHT ) ) DEALLOCATE( p%WEIGHT )
   IF ( ALLOCATED( p%X0 ) ) DEALLOCATE( p%X0 )
!  storage format tests

   CALL FORMAT_TESTS( )

!  storage formats in the import routine

   CALL IMPORT_FORMAT_TESTS( )

   WRITE( 6, "( /, ' tests completed' )" )

!  check that the specification file sets output-line-prefix (without changing
!  sif-file-name)

   BLOCK
     TYPE ( QPB_data_type ), SAVE :: sdata
     TYPE ( QPB_control_type ), SAVE :: control
     TYPE ( QPB_inform_type ), SAVE :: inform
     INTEGER ( KIND = ip_ ) :: spec_unit
     CALL QPB_initialize( sdata, control, inform )
     OPEN( NEWUNIT = spec_unit, STATUS = 'SCRATCH' )
     WRITE( spec_unit, "( 'BEGIN QPB SPECIFICATIONS' )" )
     WRITE( spec_unit, "( '  output-line-prefix  ""QPB""' )" )
     WRITE( spec_unit, "( 'END QPB SPECIFICATIONS' )" )
     REWIND( spec_unit )
     CALL QPB_read_specfile( control, spec_unit )
     CLOSE( spec_unit )
     IF ( TRIM( control%prefix ) /= '"QPB"' .OR.                               &
          control%sif_file_name /= 'QPBPROB.SIF' ) THEN
       WRITE( 6, "( ' QPB specification file test FAILED' )" )
       STOP 1
     END IF
     CALL QPB_terminate( sdata, control, inform )
     WRITE( 6, "( ' QPB specification file test passed' )" )
   END BLOCK

   CONTAINS
     SUBROUTINE WHICH_sls( control )
     TYPE ( QPB_control_type ) :: control
#include "galahad_sls_defaults.h"
!symmetric_linear_solver = 'slblt'
!definite_linear_solver = 'slblt'
     control%FDC_control%use_sls = use_sls
     control%FDC_control%symmetric_linear_solver = symmetric_linear_solver
     control%SBLS_control%symmetric_linear_solver = symmetric_linear_solver
     control%SBLS_control%definite_linear_solver = definite_linear_solver
     control%LSQP_control%FDC_control%use_sls = use_sls
     control%LSQP_control%FDC_control%symmetric_linear_solver                  &
       = symmetric_linear_solver
     control%LSQP_control%SBLS_control%symmetric_linear_solver                 &
       = symmetric_linear_solver
     control%LSQP_control%SBLS_control%definite_linear_solver                  &
       = definite_linear_solver
     END SUBROUTINE WHICH_sls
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
     TYPE ( QPB_data_type ), SAVE :: dataf
     TYPE ( QPB_control_type ) :: controlf
     TYPE ( QPB_inform_type ) :: informf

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
       CALL QPB_initialize( dataf, controlf, informf )
       CALL WHICH_sls( controlf )
       controlf%infinity = infty_f
       DO pass = 1, 2
         pf%new_problem_structure = pass == 1
         CALL FORMAT_SET_MATRICES( pf, .TRUE., types( ih ), types( ia ),       &
                                   fmt_id( ih ), fmt_id( ia ),                 &
                                   REAL( pass, KIND = rp_ ) )
         pf%X = 0.0_rp_ ; pf%Y = 0.0_rp_ ; pf%Z = 0.0_rp_
         CALL QPB_solve( pf, dataf, controlf, informf, C_stat_f, B_stat_f )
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
       CALL QPB_terminate( dataf, controlf, informf )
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

!  Check that QPB_import accepts H and A in each of the six storage formats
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
     TYPE ( QPB_control_type ) :: control_f
     TYPE ( QPB_inform_type ) :: inform_f
     TYPE ( QPB_full_data_type ), SAVE :: data_f

!  the entries of A and H, in co-ordinate order, for the two solves

     a_coord( : , 1 ) = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
     a_coord( : , 2 ) = (/ 2.0_rp_, 1.0_rp_, 3.0_rp_, 1.0_rp_ /)
     h_coord( : , 1 ) = (/ 1.0_rp_, 2.0_rp_, 1.0_rp_, 3.0_rp_ /)
     h_coord( : , 2 ) = (/ 1.0_rp_, 2.0_rp_, 1.0_rp_, 4.0_rp_ /)
     tol = EPSILON( 1.0_rp_ ) ** 0.25

     WRITE( 6, "( /, ' import storage format tests', / )" )
     failures = 0 ; ref = 0.0_rp_
     DO k = 1, nformats
       CALL QPB_initialize( data_f, control_f, inform_f )
       CALL WHICH_sls( control_f )
       control_f%infinity = infty_f
       CALL QPB_import( control_f, data_f, status_f, n, m,                     &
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
         CALL QPB_solve_qp( data_f, status_f, H_v, g, 1.0_rp_, A_v,            &
                            c_l, c_u, x_l, x_u, X_f, C_f, Y_f, Z_f,            &
                            X_stat_f, C_stat_f )
         CALL QPB_information( data_f, inform_f, status_f )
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
       CALL QPB_terminate( data_f, control_f, inform_f )
     END DO
     IF ( failures > 0 ) STOP 1

!  End of subroutine IMPORT_FORMAT_TESTS

     END SUBROUTINE IMPORT_FORMAT_TESTS

   END PROGRAM GALAHAD_QPB_EXAMPLE
