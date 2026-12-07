! THIS VERSION: GALAHAD 5.6 - 2026-12-05 AT 09:00 GMT.
#include "galahad_modules.h"
   PROGRAM GALAHAD_SCALE_TEST
   USE GALAHAD_KINDS_precision
   USE GALAHAD_SCALE_precision
   USE GALAHAD_SMT_precision
   USE GALAHAD_SYMBOLS
   IMPLICIT NONE
   REAL ( KIND = rp_ ), PARAMETER :: infty = 10.0_rp_ ** 20
   REAL ( KIND = rp_ ), PARAMETER :: one = 1.0_rp_
   TYPE ( QPT_problem_type ) :: p
   TYPE ( SCALE_trans_type ) :: trans
   TYPE ( SCALE_data_type ) :: data
   TYPE ( SCALE_control_type ) :: control
   TYPE ( SCALE_inform_type ) :: info
   INTEGER ( KIND = ip_ ) :: n, m, h_ne, a_ne, tests, smt_stat
   INTEGER ( KIND = ip_ ) :: data_storage_type, i, status, scratch_out = 56
   CHARACTER ( len = 1 ) :: st
   INTEGER ( KIND = ip_ ) :: scale
   CHARACTER ( LEN = 17 ), DIMENSION( 0 : 3 ), PARAMETER :: FORMATS =         &
     (/ 'COORDINATE       ', 'DENSE_BY_ROWS    ', 'DENSE_BY_COLUMNS ',         &
        'SPARSE_BY_COLUMNS' /)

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
     IF ( status == - GALAHAD_error_bad_bounds ) CYCLE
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
     IF ( status == - GALAHAD_error_cpu_limit ) CYCLE
     IF ( status == - GALAHAD_error_inertia ) CYCLE
     IF ( status == - GALAHAD_error_file ) CYCLE
     IF ( status == - GALAHAD_error_io ) CYCLE
     IF ( status == - GALAHAD_error_upper_entry ) CYCLE
     IF ( status == - GALAHAD_error_sort ) CYCLE

     CALL SCALE_initialize( data, control, info )
     control%infinity = infty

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
       p%n = - 1 ; p%m = - 1
       scale = 1
       control%print_level = - 1
     ELSE IF ( status == - GALAHAD_error_bad_bounds ) THEN
       p%X_u( 1 ) = - 2.0_rp_
       scale = 1
     ELSE IF ( status == - GALAHAD_error_max_iterations ) THEN
       control%maxit = 0
       scale = 2
!      control%print_level = 1
     ELSE IF ( status == - GALAHAD_error_upper_entry ) THEN
       scale = 1
       p%H%col( 1 ) = 2
     ELSE
     END IF

!    control%out = 6 ; control%print_level = 1
     CALL SCALE_get( p, scale, trans, data, control, info )
!    CALL SCALE_apply( p, trans, data, control, info )
!    CALL SCALE_recover( p, trans, data, control, info )
     WRITE( 6, "( I2, ': SCALE exit status = ', I6 )") status, info%status
     DEALLOCATE( p%H%val, p%H%row, p%H%col )
     DEALLOCATE( p%A%val, p%A%row, p%A%col )
     CALL SCALE_terminate( data, control, info, trans )
!    IF ( status == - GALAHAD_error_max_iterations ) STOP
!    IF ( status == - GALAHAD_error_primal_infeasible ) STOP
!    IF ( status == - GALAHAD_error_cpu_limit ) STOP

   END DO
   CALL SCALE_terminate( data, control, info, trans )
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
   p%C = (/ 1.0_rp_, 2.0_rp_ /)
   p%C_l = (/ 1.0_rp_, 2.0_rp_ /)
   p%C_u = (/ 4.0_rp_, infty /)
   p%X_l = (/ - 1.0_rp_, - infty, - infty /)
   p%X_u = (/ 1.0_rp_, infty, 2.0_rp_ /)
   p%X = one ; p%Y = one ; p%Z = one

   DO data_storage_type = -3, 0
     CALL SCALE_initialize( data, control, info )
     control%infinity = infty
!    control%out = 6 ; control%print_level = 11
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

!  test with every available scaling

     DO scale = 1, 7
       IF ( scale == 3 ) THEN
!         control%out = 6
!         control%print_level = 2
          control%print_level = 0
       ELSE
          control%print_level = 0
       END IF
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
       CALL SCALE_get( p, scale, trans, data, control, info )
       WRITE( 6, "( A1, I1,': SCALE exit status = ', I6 ) " )                  &
         st, scale, info%status
       CALL SCALE_apply( p, trans, data, control, info )
       CALL SCALE_recover( p, trans, data, control, info )
     END DO
     CALL SCALE_terminate( data, control, info, trans )
     DEALLOCATE( p%H%val, p%H%row, p%H%col )
     DEALLOCATE( p%A%val, p%A%row, p%A%col )
!    STOP
   END DO
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C )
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

   p%n = n ; p%m = m ; p%f = 0.05_rp_
   p%G = (/ 0.0_rp_, 0.0_rp_ /)
   p%C = (/ 1.0_rp_, 2.0_rp_ /)
   p%C_l = (/ 1.0_rp_ /)
   p%C_u = (/ 1.0_rp_ /)
   p%X_l = (/ 0.0_rp_, 0.0_rp_ /)
   p%X_u = (/ 2.0_rp_, 3.0_rp_ /)
   p%X = one ; p%Y = one ; p%Z = one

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
   CALL SCALE_initialize( data, control, info )
   control%infinity = infty
!  control%out = 6 ; control%print_level = 1

!  test with new and existing data

   tests = 8
   DO i = 0, tests
     IF ( i == 0 ) THEN
       scale = 1
       control%shift_x = 0
     ELSE IF ( i == 1 ) THEN
       control%shift_x = 1
       control%scale_x = 0
     ELSE IF ( i == 2 ) THEN
       control%scale_x = 1
       control%shift_c = 0
     ELSE IF ( i == 3 ) THEN
       control%shift_c = 1
       control%scale_c = 0
     ELSE IF ( i == 4 ) THEN
       control%scale_c = 1
       control%shift_f = 0
!      control%precon = 5
     ELSE IF ( i == 5 ) THEN
       control%shift_f = 1
       control%scale_f = 0
     ELSE IF ( i == 6 ) THEN
       control%scale_f = 0
       scale = 2
     END IF
     p%H%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%A%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
!    control%print_level = 4
     CALL SCALE_get( p, scale, trans, data, control, info )
     WRITE( 6, "( I2, ': SCALE exit status = ', I6 ) " ) i, info%status
     CALL SCALE_apply( p, trans, data, control, info )
     CALL SCALE_recover( p, trans, data, control, info )
   END DO
   CALL SCALE_terminate( data, control, info, trans )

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
   CALL SCALE_initialize( data, control, info )
   scale = 1
   control%infinity = infty
   DO i = tests + 1, tests + 1
     p%H%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%A%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
     CALL SCALE_get( p, scale, trans, data, control, info )
     WRITE( 6, "( I2, ': SCALE exit status = ', I6 ) " ) i, info%status
     CALL SCALE_apply( p, trans, data, control, info )
     CALL SCALE_recover( p, trans, data, control, info )
   END DO
   CALL SCALE_terminate( data, control, info, trans )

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
   CALL SCALE_initialize( data, control, info )
   control%infinity = infty
   DO i = tests + 2, tests + 2
     p%H%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%A%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
!    control%print_level = 1
     CALL SCALE_get( p, scale, trans, data, control, info )
     WRITE( 6, "( I2, ': SCALE exit status = ', I6 ) " ) i, info%status
     CALL SCALE_apply( p, trans, data, control, info )
     CALL SCALE_recover( p, trans, data, control, info )
   END DO
   CALL SCALE_terminate( data, control, info, trans )

!  case when there are no constraints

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
   p%A%ptr = (/ 1, 1 /)
   CALL SCALE_initialize( data, control, info )
   control%infinity = infty
   DO i = tests + 3, tests + 3
     p%H%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%A%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%m = 0
     p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
!    control%print_level = 1
     CALL SCALE_get( p, scale, trans, data, control, info )
     WRITE( 6, "( I2, ': SCALE exit status = ', I6 ) " ) i, info%status
     CALL SCALE_apply( p, trans, data, control, info )
     CALL SCALE_recover( p, trans, data, control, info )
   END DO
   CALL SCALE_terminate( data, control, info, trans )
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%A%val, p%A%row, p%A%col )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C )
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
   p%C = p%C_l
   p%X = one ; p%Y = one ; p%Z = one

   CALL SCALE_initialize( data, control, info )
   control%infinity = infty
   control%print_level = 101
   control%out = scratch_out
   control%error = scratch_out
!  control%out = 6
!  control%error = 6
   p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
   OPEN( UNIT = scratch_out, STATUS = 'SCRATCH' )
   CALL SCALE_get( p, scale, trans, data, control, info )
   WRITE( 6, "( I2, ': SCALE exit status = ', I6 ) " ) 1, info%status
   CALL SCALE_apply( p, trans, data, control, info )
   CALL SCALE_recover( p, trans, data, control, info )
   CLOSE( UNIT = scratch_out )
   CALL SCALE_terminate( data, control, info, trans )
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%A%val, p%A%row, p%A%col )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C )
   DEALLOCATE( p%H%ptr, p%A%ptr )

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
   p%C = p%C_l
   p%X = one ; p%Y = one ; p%Z = one

   CALL SCALE_initialize( data, control, info )
   control%infinity = infty
   p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
   CALL SCALE_get( p, scale, trans, data, control, info )
   WRITE( 6, "( I2, ': SCALE exit status = ', I6 ) " ) 2, info%status
   CALL SCALE_apply( p, trans, data, control, info )
   CALL SCALE_recover( p, trans, data, control, info )
   CALL SCALE_terminate( data, control, info, trans )
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%A%val, p%A%row, p%A%col )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C )
   DEALLOCATE( p%H%ptr, p%A%ptr )

!  Third problem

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
   p%C = p%C_l
   p%X = one ; p%Y = one ; p%Z = one

   CALL SCALE_initialize( data, control, info )
   control%infinity = infty
   p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
   CALL SCALE_get( p, scale, trans, data, control, info )
   WRITE( 6, "( I2, ': SCALE exit status = ', I6 ) " ) 2, info%status
   CALL SCALE_apply( p, trans, data, control, info )
   CALL SCALE_recover( p, trans, data, control, info )
   CALL SCALE_terminate( data, control, info, trans )
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%A%val, p%A%row, p%A%col )
   DEALLOCATE( p%A%type, p%H%type )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C )
   DEALLOCATE( p%H%ptr, p%A%ptr )

!  Fourth and Fifth problems

   n = 14 ; m = 10 ; h_ne = 14 ; a_ne = 32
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
   p%C = p%C_l
   p%X = one ; p%Y = one ; p%Z = one

   CALL SCALE_initialize( data, control, info )
   control%infinity = infty
   p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
   CALL SCALE_get( p, scale, trans, data, control, info )
   WRITE( 6, "( I2, ': SCALE exit status = ', I6 ) " ) 2, info%status
   CALL SCALE_apply( p, trans, data, control, info )
   CALL SCALE_recover( p, trans, data, control, info )

!  control%out = 6 ; control%print_level = 1
!  control%ESCALE_control%print_level = 2

   p%X_l( 1 ) = 1.0_rp_ ; p%X_u( 1 ) =  p%X_l( 1 )
   p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
   CALL SCALE_get( p, scale, trans, data, control, info )
   WRITE( 6, "( I2, ': SCALE exit status = ', I6 ) " ) 2, info%status
   CALL SCALE_apply( p, trans, data, control, info )
   CALL SCALE_recover( p, trans, data, control, info )

   CALL SCALE_terminate( data, control, info, trans )
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%A%val, p%A%row, p%A%col )
   DEALLOCATE( p%A%type, p%H%type )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C )
   DEALLOCATE( p%H%ptr, p%A%ptr )

   CALL FORMAT_TESTS( )
   WRITE( 6, "( /, ' tests completed' )" )

   CONTAINS

!-*-*-*-*-*-*-   F O R M A T _ T E S T S   S U B R O U T I N E   -*-*-*-*-*-*-*-

     SUBROUTINE FORMAT_TESTS( )

!  Check that H and A may be stored by columns (sparse or dense) or as
!  DENSE_BY_ROWS. For the problem with H = ( 4 1 0 / 1 3 1 / 0 1 2 ) and
!  A = ( 2 1 0 / 0 1 1 ), both stored by co-ordinates (k = 0), dense by
!  rows (k = 1), dense by columns (k = 2) or sparse by columns (k = 3),
!  compute the scale factors with every available scaling, and apply
!  them. The scale factors and the scaled H and A must agree with those
!  when k = 0. After the scaling has been undone, H and A must be those
!  given, stored in the same way

!  Local variables

     INTEGER ( KIND = ip_ ), PARAMETER :: nf = 3, mf = 2
     INTEGER ( KIND = ip_ ) :: k, sc
     REAL ( KIND = rp_ ) :: tol
     LOGICAL :: wrong
     REAL ( KIND = rp_ ), DIMENSION( nf, nf ), PARAMETER :: H_full = RESHAPE( &
       (/ 4.0_rp_, 1.0_rp_, 0.0_rp_, 1.0_rp_, 3.0_rp_, 1.0_rp_,                &
          0.0_rp_, 1.0_rp_, 2.0_rp_ /), (/ nf, nf /) )
     REAL ( KIND = rp_ ), DIMENSION( mf, nf ), PARAMETER :: A_full = RESHAPE( &
       (/ 2.0_rp_, 0.0_rp_, 1.0_rp_, 1.0_rp_, 0.0_rp_, 1.0_rp_ /),             &
       (/ mf, nf /) )
     REAL ( KIND = rp_ ), DIMENSION( nf ) :: X_scale_ref
     REAL ( KIND = rp_ ), DIMENSION( mf ) :: C_scale_ref
     REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : , : ) :: AD, HD
     REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : , : ) :: A_ref, H_ref
     TYPE ( QPT_problem_type ) :: pf
     TYPE ( SCALE_trans_type ) :: transf
     TYPE ( SCALE_data_type ), SAVE :: dataf
     TYPE ( SCALE_control_type ) :: controlf
     TYPE ( SCALE_inform_type ) :: informf

     WRITE( 6, "( /, ' storage format tests', / )" )
     tol = SQRT( EPSILON( 1.0_rp_ ) )
     pf%n = nf ; pf%m = mf ; pf%f = 0.0_rp_
     ALLOCATE( pf%G( nf ), pf%X_l( nf ), pf%X_u( nf ), pf%C( mf ),             &
               pf%C_l( mf ), pf%C_u( mf ), pf%X( nf ), pf%Y( mf ), pf%Z( nf ) )

     DO sc = 1, 7
       DO k = 0, 3
         pf%G = (/ 1.0_rp_, - 1.0_rp_, 1.0_rp_ /)
         pf%X_l = (/ - 1.0_rp_, - infty, - infty /)
         pf%X_u = (/ 1.0_rp_, infty, 2.0_rp_ /)
         pf%C_l = (/ 1.0_rp_, 2.0_rp_ /) ; pf%C_u = (/ 4.0_rp_, infty /)
         pf%X = 0.0_rp_ ; pf%Y = 0.0_rp_ ; pf%Z = 0.0_rp_ ; pf%C = 0.0_rp_
         CALL SET_MATRIX( pf%H, k, nf, nf, H_full, .TRUE. )
         CALL SET_MATRIX( pf%A, k, mf, nf, A_full, .FALSE. )
         CALL SCALE_initialize( dataf, controlf, informf )
         controlf%infinity = infty
         CALL SCALE_get( pf, sc, transf, dataf, controlf, informf )
         IF ( informf%status /= GALAHAD_ok ) THEN
           WRITE( 6, "( ' format test ', A, ' scale ', I0, ': SCALE_get',     &
          &             ' status ', I0, ' FAILED' )" )                         &
             TRIM( FORMATS( k ) ), sc, informf%status
           STOP 1
         END IF
         CALL SCALE_apply( pf, transf, dataf, controlf, informf )
         wrong = informf%status /= GALAHAD_ok .OR.                             &
                 SMT_get( pf%H%type ) /= FORMATS( k ) .OR.                     &
                 SMT_get( pf%A%type ) /= FORMATS( k )
         IF ( .NOT. wrong ) THEN
           CALL DENSE_MATRIX( pf%H, nf, nf, .TRUE., HD )
           CALL DENSE_MATRIX( pf%A, mf, nf, .FALSE., AD )
           IF ( k == 0 ) THEN
             H_ref = HD ; A_ref = AD
             X_scale_ref = transf%X_scale( : nf )
             C_scale_ref = transf%C_scale( : mf )
           ELSE
             wrong = MAXVAL( ABS( HD - H_ref ) ) > tol * MAXVAL( ABS( H_ref ) )&
                .OR. MAXVAL( ABS( AD - A_ref ) ) > tol * MAXVAL( ABS( A_ref ) )&
                .OR. MAXVAL( ABS( transf%X_scale( : nf ) - X_scale_ref ) )     &
                       > tol * MAXVAL( ABS( X_scale_ref ) )                    &
                .OR. MAXVAL( ABS( transf%C_scale( : mf ) - C_scale_ref ) )     &
                       > tol * MAXVAL( ABS( C_scale_ref ) )
           END IF
         END IF
         IF ( wrong ) THEN
           WRITE( 6, "( ' format test ', A, ' scale ', I0, ': scaled',        &
          &             ' problem wrong FAILED' )" ) TRIM( FORMATS( k ) ), sc
           STOP 1
         END IF
         CALL SCALE_recover( pf, transf, dataf, controlf, informf )
         wrong = informf%status /= GALAHAD_ok .OR.                             &
                 SMT_get( pf%H%type ) /= FORMATS( k ) .OR.                     &
                 SMT_get( pf%A%type ) /= FORMATS( k )
         IF ( .NOT. wrong ) THEN
           CALL DENSE_MATRIX( pf%H, nf, nf, .TRUE., HD )
           CALL DENSE_MATRIX( pf%A, mf, nf, .FALSE., AD )
           wrong = MAXVAL( ABS( HD - H_full ) ) > tol * MAXVAL( ABS( H_full ) )&
              .OR. MAXVAL( ABS( AD - A_full ) ) > tol * MAXVAL( ABS( A_full ) )
         END IF
         IF ( wrong ) THEN
           WRITE( 6, "( ' format test ', A, ' scale ', I0, ': recovered',     &
          &             ' problem wrong FAILED' )" ) TRIM( FORMATS( k ) ), sc
           STOP 1
         END IF
         CALL SCALE_terminate( dataf, controlf, informf, transf )
         DEALLOCATE( pf%H%val, pf%H%type, pf%A%val, pf%A%type )
         IF ( ALLOCATED( pf%H%row ) ) DEALLOCATE( pf%H%row )
         IF ( ALLOCATED( pf%H%col ) ) DEALLOCATE( pf%H%col )
         IF ( ALLOCATED( pf%H%ptr ) ) DEALLOCATE( pf%H%ptr )
         IF ( ALLOCATED( pf%A%row ) ) DEALLOCATE( pf%A%row )
         IF ( ALLOCATED( pf%A%col ) ) DEALLOCATE( pf%A%col )
         IF ( ALLOCATED( pf%A%ptr ) ) DEALLOCATE( pf%A%ptr )
       END DO
       WRITE( 6, "( ' format tests with scale ', I0, ': correct' )" ) sc
     END DO
     DEALLOCATE( pf%G, pf%X_l, pf%X_u, pf%C, pf%C_l, pf%C_u, pf%X, pf%Y,       &
                 pf%Z, AD, HD, A_ref, H_ref )

!  End of subroutine FORMAT_TESTS

     END SUBROUTINE FORMAT_TESTS

!-*-*-*-*-*-*-*-*-   S E T _ M A T R I X   S U B R O U T I N E   -*-*-*-*-*-*-*-

     SUBROUTINE SET_MATRIX( M, k, nr, nc, D, sym )

!  store the nr by nc matrix D in M by co-ordinates (k = 0), dense by rows
!  (k = 1), dense by columns (k = 2) or sparse by columns (k = 3). Only the
!  lower triangle is stored if sym is .TRUE.

!  Dummy arguments

     TYPE ( SMT_type ), INTENT( INOUT ) :: M
     INTEGER ( KIND = ip_ ), INTENT( IN ) :: k, nr, nc
     REAL ( KIND = rp_ ), INTENT( IN ), DIMENSION( nr, nc ) :: D
     LOGICAL, INTENT( IN ) :: sym

!  Local variables

     INTEGER ( KIND = ip_ ) :: i, j, l, i_start, stat

     CALL SMT_put( M%type, FORMATS( k ), stat )
     M%m = nr ; M%n = nc
     IF ( k == 1 .OR. k == 2 ) THEN
       IF ( sym ) THEN
         M%ne = ( nr * ( nr + 1 ) ) / 2
       ELSE
         M%ne = nr * nc
       END IF
       ALLOCATE( M%val( M%ne ) )
     ELSE
       M%ne = 0
       DO j = 1, nc
         i_start = 1 ; IF ( sym ) i_start = j
         M%ne = M%ne + COUNT( D( i_start : nr, j ) /= 0.0_rp_ )
       END DO
       ALLOCATE( M%row( M%ne ), M%val( M%ne ) )
       IF ( k == 0 ) THEN
         ALLOCATE( M%col( M%ne ) )
       ELSE
         ALLOCATE( M%ptr( nc + 1 ) )
       END IF
     END IF

     l = 0
     IF ( k == 1 ) THEN
       DO i = 1, nr
         DO j = 1, nc
           IF ( sym .AND. j > i ) EXIT
           l = l + 1 ; M%val( l ) = D( i, j )
         END DO
       END DO
     ELSE
       DO j = 1, nc
         IF ( k == 3 ) M%ptr( j ) = l + 1
         i_start = 1 ; IF ( sym ) i_start = j
         DO i = i_start, nr
           IF ( k == 2 ) THEN
             l = l + 1 ; M%val( l ) = D( i, j )
           ELSE IF ( D( i, j ) /= 0.0_rp_ ) THEN
             l = l + 1 ; M%row( l ) = i ; M%val( l ) = D( i, j )
             IF ( k == 0 ) M%col( l ) = j
           END IF
         END DO
       END DO
       IF ( k == 3 ) M%ptr( nc + 1 ) = l + 1
     END IF

!  End of subroutine SET_MATRIX

     END SUBROUTINE SET_MATRIX

!-*-*-*-*-*-*-*-   D E N S E _ M A T R I X   S U B R O U T I N E   -*-*-*-*-*-*-

     SUBROUTINE DENSE_MATRIX( M, nr, nc, sym, D )

!  the nr by nc dense matrix D whose entries are stored in M. If sym is
!  .TRUE., M holds the lower triangle of a symmetric matrix

!  Dummy arguments

     TYPE ( SMT_type ), INTENT( IN ) :: M
     INTEGER ( KIND = ip_ ), INTENT( IN ) :: nr, nc
     LOGICAL, INTENT( IN ) :: sym
     REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : , : ) :: D

!  Local variables

     INTEGER ( KIND = ip_ ) :: i, j, l

     IF ( ALLOCATED( D ) ) DEALLOCATE( D )
     ALLOCATE( D( nr, nc ) )
     D = 0.0_rp_
     SELECT CASE ( SMT_get( M%type ) )
     CASE ( 'COORDINATE' )
       DO l = 1, M%ne
         CALL ADD_ENTRY( D, sym, M%row( l ), M%col( l ), M%val( l ) )
       END DO
     CASE ( 'SPARSE_BY_ROWS' )
       DO i = 1, nr
         DO l = M%ptr( i ), M%ptr( i + 1 ) - 1
           CALL ADD_ENTRY( D, sym, i, M%col( l ), M%val( l ) )
         END DO
       END DO
     CASE ( 'SPARSE_BY_COLUMNS' )
       DO j = 1, nc
         DO l = M%ptr( j ), M%ptr( j + 1 ) - 1
           CALL ADD_ENTRY( D, sym, M%row( l ), j, M%val( l ) )
         END DO
       END DO
     CASE ( 'DENSE_BY_ROWS' )
       l = 0
       DO i = 1, nr
         DO j = 1, nc
           IF ( sym .AND. j > i ) EXIT
           l = l + 1 ; CALL ADD_ENTRY( D, sym, i, j, M%val( l ) )
         END DO
       END DO
     CASE ( 'DENSE_BY_COLUMNS' )
       l = 0
       DO j = 1, nc
         DO i = 1, nr
           IF ( sym .AND. i < j ) CYCLE
           l = l + 1 ; CALL ADD_ENTRY( D, sym, i, j, M%val( l ) )
         END DO
       END DO
     END SELECT

!  End of subroutine DENSE_MATRIX

     END SUBROUTINE DENSE_MATRIX

!-*-*-*-*-*-*-*-*-   A D D _ E N T R Y   S U B R O U T I N E   -*-*-*-*-*-*-*-*-

     SUBROUTINE ADD_ENTRY( D, sym, i, j, val )

!  add val to D( i, j ), and to D( j, i ) if D is symmetric

!  Dummy arguments

     REAL ( KIND = rp_ ), INTENT( INOUT ), DIMENSION( : , : ) :: D
     LOGICAL, INTENT( IN ) :: sym
     INTEGER ( KIND = ip_ ), INTENT( IN ) :: i, j
     REAL ( KIND = rp_ ), INTENT( IN ) :: val

     D( i, j ) = D( i, j ) + val
     IF ( sym .AND. i /= j ) D( j, i ) = D( j, i ) + val

!  End of subroutine ADD_ENTRY

     END SUBROUTINE ADD_ENTRY

   END PROGRAM GALAHAD_SCALE_TEST
