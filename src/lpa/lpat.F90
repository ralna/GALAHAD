! THIS VERSION: GALAHAD 5.6 - 2026-12-23 AT 11:02 GMT.
! SPDX-License-Identifier: BSD-3-Clause
#include "galahad_modules.h"
   PROGRAM GALAHAD_LPA_EXAMPLE
   USE GALAHAD_KINDS_precision
   USE GALAHAD_LPA_precision
   USE GALAHAD_SYMBOLS
   IMPLICIT NONE
   REAL ( KIND = rp_ ), PARAMETER :: infty = 10.0_rp_ ** 20
   TYPE ( QPT_problem_type ) :: p
   TYPE ( LPA_data_type ) :: data
   TYPE ( LPA_control_type ) :: control
   TYPE ( LPA_inform_type ) :: inform
   INTEGER ( KIND = ip_ ) :: n, m, a_ne, tests, smt_stat, pass, passes
   INTEGER ( KIND = ip_ ) :: data_storage_type, i, warm, dual, status
   CHARACTER ( len = 1 ) :: st, du, wa
   INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: C_stat, X_stat

!GO TO 10
   n = 3 ; m = 2 ; a_ne = 4
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( p%A%ptr( m + 1 ) )
   ALLOCATE( X_stat( n ), C_stat( m ) )
   p%new_problem_structure = .TRUE.

!  ================
!  error exit tests
!  ================

   WRITE( 6, "( /, ' error exit tests ', / )" )

!  tests for status = - 1 ... - 24

   DO status = 1, 100
     SELECT CASE ( - status )
     CASE ( GALAHAD_error_restrictions )
       passes = 3
     CASE ( GALAHAD_error_bad_bounds )
       passes = 2
     CASE ( GALAHAD_error_primal_infeasible )
       passes = 9
     CASE ( GALAHAD_error_unbounded )
       passes = 3
     CASE ( GALAHAD_error_max_iterations )
       passes = 1
     CASE ( GALAHAD_error_time_limit )
       passes = 1
!    CASE ( GALAHAD_error_integer_ws )
!    CASE ( GALAHAD_unavailable_option )
     CASE DEFAULT
       CYCLE
     END SELECT

     CALL LPA_initialize( data, control, inform )
     control%error = 0 ; control%out = 0 ; control%print_level = - 1
     control%infinity = 0.1_rp_ * infty

     p%n = n ; p%m = m ; p%f = 1.0_rp_
     p%G = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_ /)
     p%C_l = (/ 1.0_rp_, 2.0_rp_ /)
     p%C_u = (/ 4.0_rp_, infty /)
     p%X_l = (/ - 1.0_rp_, - infty, - infty /)
     p%X_u = (/ 1.0_rp_, infty, 2.0_rp_ /)

     CALL SMT_put( p%A%type, 'SPARSE_BY_ROWS', smt_stat )
     ALLOCATE( p%A%val( a_ne ), p%A%col( a_ne ) )
     p%A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
     p%A%col = (/ 1, 2, 2, 3 /)
     p%A%ptr = (/ 1, 3, 5 /)
     p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_

     DO pass = 1, passes
       SELECT CASE ( - status )
       CASE ( GALAHAD_error_restrictions )
         SELECT CASE ( pass )
         CASE( 1 )
           p%n = 0
         CASE( 2 )
           p%n = n ; p%m = - 1
         CASE( 3 )
           p%m = - 1
           DEALLOCATE( p%A%type )
           CALL SMT_put( p%A%type, 'NONSENSE', smt_stat )
         END SELECT
       CASE ( GALAHAD_error_bad_bounds )
         SELECT CASE ( pass )
         CASE( 1 )
           p%X_u( 1 ) = - 2.0_rp_
         CASE( 2 )
           p%X_u( 1 ) = 1.0_rp_ ; p%C_u( 1 ) = - 2.0_rp_
         END SELECT
       CASE ( GALAHAD_error_primal_infeasible )
         SELECT CASE ( pass )
         CASE( 1 )
           p%X_l = (/ - 1.0_rp_, 8.0_rp_, - infty /)
           p%X_u = (/ 1.0_rp_, infty, 2.0_rp_ /)
         CASE( 2 )
           p%X_l = (/ 0.0_rp_, 0.0_rp_, - infty /)
           p%X_u = (/ 0.0_rp_, 0.0_rp_, infty /)
           p%C_l = (/ 1.0_rp_, 2.0_rp_ /)
           p%C_u = (/ 1.0_rp_, infty /)
         CASE( 3 )
           p%C_l = (/ - infty, 2.0_rp_ /)
           p%C_u = (/ - 1.0_rp_, infty /)
         CASE( 4 )
           p%C_l = (/ - 2.0_rp_, 2.0_rp_ /)
           p%C_u = (/ - 1.0_rp_, infty /)
         CASE( 5 )
           p%C_l = (/ 1.0_rp_, 2.0_rp_ /)
           p%C_u = (/ infty, infty /)
         CASE( 6 )
           control%dual = .TRUE.
           p%C_l = (/ 1.0_rp_, 2.0_rp_ /)
           p%C_u = (/ 1.0_rp_, infty /)
         CASE( 7 )
           p%C_l = (/ - infty, 2.0_rp_ /)
           p%C_u = (/ - 1.0_rp_, infty /)
         CASE( 8 )
           p%C_l = (/ - 2.0_rp_, 2.0_rp_ /)
           p%C_u = (/ - 1.0_rp_, infty /)
         CASE( 9 )
           p%C_l = (/ 1.0_rp_, 2.0_rp_ /)
           p%C_u = (/ infty, infty /)
         END SELECT
       CASE ( GALAHAD_error_unbounded )
         SELECT CASE ( pass )
         CASE( 1 )
           p%X_l = (/ - infty, - infty, - infty /)
           p%X_u = (/ infty, infty, infty /)
         CASE( 2 )
           DEALLOCATE( p%A%val, p%A%col, p%A%ptr )
           CALL SMT_put( p%A%type, 'SPARSE_BY_ROWS', smt_stat )
           p%m = 0
           ALLOCATE( p%A%val( 0 ), p%A%col( 0 ), p%A%ptr( 1 ) )
           p%A%ptr = (/ 1 /)
           p%X_l( 1 ) = - infty ; p%G( 1 ) = 1.0_rp_
         CASE( 3 )
           p%X_u( 1 ) = infty ; p%G( 1 ) = - 1.0_rp_
         END SELECT
       CASE ( GALAHAD_error_max_iterations )
         control%maxit = 0
       CASE ( GALAHAD_error_time_limit )
         control%cpu_time_limit = 0.0
         p%X( 2 ) = 100000000.0_rp_
       END SELECT
!      control%out = 6 ; control%print_level = 2
       CALL LPA_solve( p, data, control, inform, C_stat, X_stat )
       IF ( inform%status == 0 ) THEN
         WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',  &
     &        F7.2, ' status = ', I4 )" ) status, inform%iter,                 &
              inform%obj, inform%status
       ELSE
         WRITE( 6,"(I2,': LPA_solve exit status = ', I4)") status, inform%status
       END IF
       IF ( status == GALAHAD_unavailable_option ) THEN
         WRITE( 6, "( ' necessary HSL solver LA04 not availble, stopping' )" )
         STOP
       END IF
     END DO
     CALL LPA_terminate( data, control, inform )
     DEALLOCATE( p%A%val, p%A%col )
   END DO
   CALL LPA_terminate( data, control, inform )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C, X_stat, C_stat, p%A%ptr, p%A%type )
!  stop

!  =====================================
!  basic test of various storage formats
!  =====================================

!10 CONTINUE
   WRITE( 6, "( /, ' basic tests of storage formats ', / )" )

   n = 14 ; m = 7 ; a_ne = 14
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( X_stat( n ), C_stat( m ) )
   p%n = n ; p%m = m ; p%A%ne = a_ne
   p%f = 0.0_rp_
   p%G = (/ 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, - 0.5_rp_,   &
            - 0.57143_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_,        &
            0.0_rp_ /)
   p%X_l = (/ - infty, - infty, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.5_rp_,   &
              0.5_rp_, - infty, - infty, - infty, - infty, 0.1_rp_, 0.1_rp_  /)
   p%X_u = (/ infty, infty, infty, infty, infty, infty, 2.0_rp_,               &
              2.0_rp_, 3.0_rp_, 3.0_rp_, 0.0_rp_, 0.0_rp_, 0.1_rp_, 0.1_rp_  /)
   p%C_l = (/ 1.0_rp_, 1.0_rp_, 1.0_rp_, - infty, - infty, - infty, - infty /)
   p%C_u = (/ 1.0_rp_, infty, 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)

!  DO data_storage_type = - 2, - 2
!  DO data_storage_type = - 1, - 1
!  DO data_storage_type = 0, 0
   DO data_storage_type = - 2, 0
     CALL LPA_initialize( data, control, inform )
     control%infinity = 0.1_rp_ * infty
     p%new_problem_structure = .TRUE.
!    control%print_level = 2
     IF ( data_storage_type == 0 ) THEN           ! sparse co-ordinate storage
       st = 'C'
       ALLOCATE( p%A%val( a_ne ), p%A%row( a_ne ), p%A%col( a_ne ) )
       CALL SMT_put( p%A%type, 'COORDINATE', smt_stat )
       p%A%val = (/ 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,      &
                    1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,      &
                    1.0_rp_, 1.0_rp_ /)
       p%A%row = (/ 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7 /)
       p%A%col = (/ 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14 /)
     ELSE IF ( data_storage_type == - 1 ) THEN     ! sparse row-wise storage
       st = 'R'
       ALLOCATE( p%A%val( a_ne ), p%A%ptr( m + 1 ), p%A%col( a_ne ) )
       CALL SMT_put( p%A%type, 'SPARSE_BY_ROWS', smt_stat )
       p%A%val = (/ 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,      &
                    1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,      &
                    1.0_rp_, 1.0_rp_ /)
       p%A%col = (/ 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14 /)
       p%A%ptr = (/ 1, 3, 5, 7, 9, 11, 13, 15 /)
     ELSE IF ( data_storage_type == - 2 ) THEN    ! dense storage
       st = 'D'
       ALLOCATE( p%A%val( m * n ) )
       p%A%val = (/ 1.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_,      &
                    0.0_rp_, 1.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_,      &
                    0.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_, 0.0_rp_, 0.0_rp_,      &
                    0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_, 0.0_rp_,      &
                    0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_,      &
                    1.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_,      &
                    0.0_rp_, 1.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_,      &
                    0.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_, 0.0_rp_, 0.0_rp_,      &
                    0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_, 0.0_rp_,      &
                    0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_,      &
                    1.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_,      &
                    0.0_rp_, 1.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_,      &
                    0.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_, 0.0_rp_, 0.0_rp_,      &
                    0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_, 0.0_rp_,      &
                    0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_,      &
                    1.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_,      &
                    0.0_rp_, 1.0_rp_ /)
       CALL SMT_put( p%A%type, 'DENSE', smt_stat )
     END IF

!  test with solves via the primal and dual

     DO dual = 0, 0
!    DO dual = 0, 1
       IF ( dual == 0 ) THEN
         control%dual = .FALSE.
         du = 'P'
       ELSE
         control%dual = .TRUE.
         du = 'D'
       END IF

!  test with cold and warm starts

!      DO warm = 0, 0
       DO warm = 0, 1
         IF ( warm == 0 ) THEN
           control%warm_start = .FALSE.
           wa = 'C'
         ELSE
           control%warm_start = .TRUE.
           wa = 'W'
         END IF
!        control%print_level = 1
         CALL LPA_solve( p, data, control, inform, C_stat, X_stat )
         IF ( inform%status == 0 ) THEN
           WRITE( 6, "( 3A1, ':', I6,' iterations. Optimal objective value',   &
       &     ' = ', F7.2, ' status = ', I4 )" ) st, du, wa, inform%iter,       &
                    inform%obj, inform%status
         ELSE
           WRITE( 6, "( 3A1, ': LPA_solve exit status = ', I4 ) " )            &
             st, du, wa, inform%status
           X_stat = - 1 ; C_stat = - 1 ! set on failure to allow next warm start
         END IF
!write(6,"( ' xstat ', 15I3 )" ) x_stat
!write(6,"( ' cstat ', 15I3 )" ) c_stat
       END DO
!      STOP
     END DO
     CALL LPA_terminate( data, control, inform )
     IF ( data_storage_type == 0 ) THEN
       DEALLOCATE( p%A%val, p%A%row, p%A%col, p%A%type )
     ELSE IF ( data_storage_type == - 1 ) THEN
       st = 'R'
       DEALLOCATE( p%A%val, p%A%ptr, p%A%col, p%A%type )
     ELSE IF ( data_storage_type == - 2 ) THEN
       DEALLOCATE( p%A%val, p%A%type )
     END IF
   END DO
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C, X_stat, C_stat )
!stop
!  =============================
!  basic test of various options
!  =============================

   WRITE( 6, "( /, ' basic tests of options ', / )" )

   n = 14 ; m = 7 ; a_ne = 14
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( X_stat( n ), C_stat( m ) )
   p%n = n ; p%m = m ; p%A%ne = a_ne
   p%f = 0.0_rp_
   p%G = (/ 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, - 0.5_rp_,   &
            - 0.57143_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_,        &
            0.0_rp_ /)
   p%X_l = (/ - infty, - infty, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.5_rp_,   &
              0.5_rp_, - infty, - infty, - infty, - infty, 0.1_rp_, 0.1_rp_  /)
   p%X_u = (/ infty, infty, infty, infty, infty, infty, 2.0_rp_,               &
              2.0_rp_, 3.0_rp_, 3.0_rp_, 0.0_rp_, 0.0_rp_, 0.1_rp_, 0.1_rp_  /)
   p%C_l = (/ 1.0_rp_, 1.0_rp_, 1.0_rp_, - infty, - infty, - infty, - infty /)
   p%C_u = (/ 1.0_rp_, infty, 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)

   ALLOCATE( p%A%val( a_ne ), p%A%ptr( m + 1 ), p%A%col( a_ne ) )
   CALL SMT_put( p%A%type, 'SPARSE_BY_ROWS', smt_stat )
   p%A%val = (/ 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
   p%A%col = (/ 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14 /)
   p%A%ptr = (/ 1, 3, 5, 7, 9, 11, 13, 15 /)

!  test with new and existing data

   tests = 4
   DO i = 0, tests
     CALL LPA_initialize( data, control, inform )
     control%infinity = 0.1_rp_ * infty

     IF ( i == 1 ) THEN
       control%min_real_factor_size = 0
     ELSE IF ( i == 2 ) THEN
       control%min_integer_factor_size = 0
     ELSE IF ( i == 3 ) THEN
       control%scale = .TRUE.
     ELSE IF ( i == 4 ) THEN
       control%steepest_edge = .FALSE.
     END IF

!    control%print_level = 2
     CALL LPA_solve( p, data, control, inform, C_stat, X_stat )
!    write(6,"('x=', 2ES12.4)") p%X
     IF ( inform%status == 0 ) THEN
       WRITE( 6, "( I3, ':', I6, ' iterations. Optimal objective value = ',    &
     &                F7.2, ' status = ', I4 )" ) i, inform%iter,              &
                      inform%obj, inform%status
     ELSE
       WRITE( 6, "( I3, ': LPA_solve exit status = ', I4 ) " ) i, inform%status
     END IF
   END DO
   CALL LPA_terminate( data, control, inform )
   DEALLOCATE( p%A%val, p%A%ptr, p%A%col, p%A%type )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C, X_stat, C_stat )

!  check that every storage scheme for A gives the same problem to LA04

   CALL FORMAT_TESTS( )
   CALL GRADIENT_KIND_TESTS( )
   WRITE( 6, "( /, ' tests completed' )" )

   CONTAINS

!-*-*-*-*-*-*-*-*-*-*-   F O R M A T _ T E S T S   -*-*-*-*-*-*-*-*-*-*-*-*-

     SUBROUTINE FORMAT_TESTS( )

!  solve a small LP with A stored in each of the formats 'COORDINATE',
!  'SPARSE_BY_ROWS', 'SPARSE_BY_COLUMNS', 'DENSE', 'DENSE_BY_ROWS' and
!  'DENSE_BY_COLUMNS', and check that the data handed to LA04 (the
!  constraint matrix, right-hand sides, costs and bounds) are the same as
!  for co-ordinate storage, that the solutions agree when LA04 is
!  available, and that the user's A is returned unchanged

!  Local variables

     INTEGER ( KIND = ip_ ), PARAMETER :: nf = 4, mf = 3, nef = 8
     INTEGER ( KIND = ip_ ), PARAMETER :: nformats = 6
     REAL ( KIND = rp_ ), PARAMETER :: zero = 0.0_rp_, one = 1.0_rp_
     REAL ( KIND = rp_ ), PARAMETER :: ten = 10.0_rp_
     CHARACTER ( LEN = 17 ), DIMENSION( nformats ), PARAMETER :: formats =   &
       (/ 'COORDINATE       ', 'SPARSE_BY_ROWS   ', 'SPARSE_BY_COLUMNS',     &
          'DENSE            ', 'DENSE_BY_ROWS    ', 'DENSE_BY_COLUMNS ' /)
     INTEGER ( KIND = ip_ ) :: format, dual, i, j, l, mr, nr, stat
     INTEGER ( KIND = ip_ ) :: status_ref, failures, checks
     REAL ( KIND = rp_ ) :: tol, obj_ref
     LOGICAL :: ok
     TYPE ( QPT_problem_type ) :: pf
     TYPE ( LPA_data_type ) :: dataf
     TYPE ( LPA_control_type ) :: controlf
     TYPE ( LPA_inform_type ) :: informf
     REAL ( KIND = rp_ ), DIMENSION( mf, nf ) :: A_dense
     REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: A_in
     REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: B_ref, C_ref, X_ref
     REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : , : ) :: A_ref, A_la04
     REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : , : ) :: BND_ref

!  the matrix A, row by row

     A_dense( 1, : ) = (/ 1.0_rp_, 2.0_rp_, 0.0_rp_, 1.0_rp_ /)
     A_dense( 2, : ) = (/ 0.0_rp_, 1.0_rp_, 3.0_rp_, 0.0_rp_ /)
     A_dense( 3, : ) = (/ 2.0_rp_, 0.0_rp_, 1.0_rp_, 1.0_rp_ /)

     tol = ten * EPSILON( one ) * MAXVAL( ABS( A_dense ) )
     failures = 0 ; checks = 0
     pf%n = nf ; pf%m = mf ; pf%f = 0.5_rp_
     pf%gradient_kind = 2 ; pf%Hessian_kind = 0
     ALLOCATE( pf%G( nf ), pf%X_l( nf ), pf%X_u( nf ), pf%X( nf ),           &
               pf%Z( nf ), pf%C_l( mf ), pf%C_u( mf ), pf%C( mf ),           &
               pf%Y( mf ) )
     pf%G = (/ 1.0_rp_, - 1.0_rp_, 2.0_rp_, - 1.0_rp_ /)
     pf%X_l = (/ 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_ /)
     pf%X_u = (/ 3.0_rp_, 3.0_rp_, 3.0_rp_, infty /)
     pf%C_l = (/ 1.0_rp_, - infty, 0.0_rp_ /)
     pf%C_u = (/ 4.0_rp_, 2.0_rp_, infty /)

     DO dual = 0, 1
       DO format = 1, nformats

!  store A in the required format

         CALL SMT_put( pf%A%type, TRIM( formats( format ) ), stat )
         SELECT CASE ( TRIM( formats( format ) ) )
         CASE ( 'COORDINATE' )
           ALLOCATE( pf%A%row( nef ), pf%A%col( nef ), pf%A%val( nef ) )
           pf%A%ne = nef
           pf%A%row = (/ 3, 1, 2, 1, 3, 2, 1, 3 /)
           pf%A%col = (/ 4, 2, 3, 4, 1, 2, 1, 3 /)
           pf%A%val = (/ 1.0_rp_, 2.0_rp_, 3.0_rp_, 1.0_rp_, 2.0_rp_,        &
                         1.0_rp_, 1.0_rp_, 1.0_rp_ /)
         CASE ( 'SPARSE_BY_ROWS' )
           ALLOCATE( pf%A%ptr( mf + 1 ), pf%A%col( nef ),                    &
                     pf%A%val( nef ) )
           pf%A%ptr = (/ 1, 4, 6, 9 /)
           pf%A%col = (/ 1, 2, 4, 2, 3, 1, 3, 4 /)
           pf%A%val = (/ 1.0_rp_, 2.0_rp_, 1.0_rp_, 1.0_rp_, 3.0_rp_,        &
                         2.0_rp_, 1.0_rp_, 1.0_rp_ /)
         CASE ( 'SPARSE_BY_COLUMNS' )
           ALLOCATE( pf%A%ptr( nf + 1 ), pf%A%row( nef ),                    &
                     pf%A%val( nef ) )
           pf%A%ptr = (/ 1, 3, 5, 7, 9 /)
           pf%A%row = (/ 1, 3, 1, 2, 2, 3, 1, 3 /)
           pf%A%val = (/ 1.0_rp_, 2.0_rp_, 2.0_rp_, 1.0_rp_, 3.0_rp_,        &
                         1.0_rp_, 1.0_rp_, 1.0_rp_ /)
         CASE ( 'DENSE', 'DENSE_BY_ROWS' )
           ALLOCATE( pf%A%val( mf * nf ) )
           pf%A%val = RESHAPE( TRANSPOSE( A_dense ), (/ mf * nf /) )
         CASE ( 'DENSE_BY_COLUMNS' )
           ALLOCATE( pf%A%val( mf * nf ) )
           pf%A%val = RESHAPE( A_dense, (/ mf * nf /) )
         END SELECT
         ALLOCATE( A_in( SIZE( pf%A%val ) ) )
         A_in = pf%A%val

!  solve the problem

         CALL LPA_initialize( dataf, controlf, informf )
         controlf%infinity = 0.1_rp_ * infty
         controlf%dual = dual == 1
         pf%new_problem_structure = .TRUE.
         pf%X = zero ; pf%Y = zero ; pf%Z = zero
         CALL LPA_solve( pf, dataf, controlf, informf )

!  recover the matrix given to LA04 from its column-wise storage

         ok = ALLOCATED( dataf%A_ptr ) .AND. ALLOCATED( dataf%A_row ) .AND.  &
              ALLOCATED( dataf%A_val )
         IF ( ok ) THEN
           mr = dataf%m ; nr = dataf%n
           ALLOCATE( A_la04( mr, nr ) )
           A_la04 = zero
           DO j = 1, nr
             DO l = dataf%A_ptr( j ), dataf%A_ptr( j + 1 ) - 1
               i = dataf%A_row( l )
               A_la04( i, j ) = A_la04( i, j ) + dataf%A_val( l )
             END DO
           END DO
         END IF

!  record the co-ordinate data as the reference ...

         IF ( format == 1 ) THEN
           IF ( .NOT. ok ) THEN
             WRITE( 6, "( ' format tests: no LA04 data for co-ordinate',     &
            &             ' storage, status ', I0 )" ) informf%status
             checks = checks + 1 ; failures = failures + 1
           ELSE
             ALLOCATE( A_ref( mr, nr ), B_ref( mr ), C_ref( nr ),            &
                       BND_ref( SIZE( dataf%BND, 1 ), SIZE( dataf%BND, 2 ) ),&
                       X_ref( nf ) )
             A_ref = A_la04 ; B_ref = dataf%B( : mr )
             C_ref = dataf%C( : nr ) ; BND_ref = dataf%BND
             X_ref = pf%X ; obj_ref = informf%obj
             status_ref = informf%status

!  solve the problem again, now saying that its structure is unchanged,
!  and check that the outcome is the same

             checks = checks + 1
             pf%new_problem_structure = .FALSE.
             CALL LPA_solve( pf, dataf, controlf, informf )
             IF ( informf%status /= status_ref ) THEN
               WRITE( 6, "( ' format tests: re-solve with dual = ', L1,      &
              &             ' gives status ', I0, ' rather than ', I0 )" )   &
                 dual == 1, informf%status, status_ref
               failures = failures + 1
             END IF
           END IF

!  ... and compare the other formats with it

         ELSE IF ( ALLOCATED( A_ref ) ) THEN
           checks = checks + 1
           IF ( ok ) ok = mr == SIZE( A_ref, 1 ) .AND. nr == SIZE( A_ref, 2 )
           IF ( ok ) ok = MAXVAL( ABS( A_la04 - A_ref ) ) <= tol .AND.       &
                MAXVAL( ABS( dataf%B( : mr ) - B_ref ) ) <=                  &
                  tol * ( one + MAXVAL( ABS( B_ref ) ) ) .AND.               &
                MAXVAL( ABS( dataf%C( : nr ) - C_ref ) ) <=                  &
                  tol * ( one + MAXVAL( ABS( C_ref ) ) )
           IF ( ok ) ok = SIZE( dataf%BND, 1 ) == SIZE( BND_ref, 1 ) .AND.   &
                          SIZE( dataf%BND, 2 ) == SIZE( BND_ref, 2 )
           IF ( ok ) ok = ALL( dataf%BND == BND_ref )
           IF ( ok ) ok = informf%status == status_ref
           IF ( ok .AND. status_ref == GALAHAD_ok ) ok =                     &
             MAXVAL( ABS( pf%X - X_ref ) ) <=                                &
               SQRT( tol ) * ( one + MAXVAL( ABS( X_ref ) ) ) .AND.          &
             ABS( informf%obj - obj_ref ) <=                                 &
               SQRT( tol ) * ( one + ABS( obj_ref ) )
           IF ( .NOT. ok ) THEN
             WRITE( 6, "( ' format tests: ', A, ', dual = ', L1,             &
            &             ': data differ from co-ordinate storage,',         &
            &             ' status ', I0 )" ) TRIM( formats( format ) ),     &
               dual == 1, informf%status
             failures = failures + 1
           END IF
         END IF

!  check that the user's A has been returned unchanged

         checks = checks + 1
         IF ( SMT_get( pf%A%type ) /= TRIM( formats( format ) ) .OR.         &
              SIZE( pf%A%val ) /= SIZE( A_in ) ) THEN
           ok = .FALSE.
         ELSE
           ok = ALL( pf%A%val == A_in )
         END IF
         IF ( .NOT. ok ) THEN
           WRITE( 6, "( ' format tests: ', A, ', dual = ', L1,               &
          &             ': A has been changed' )" )                          &
             TRIM( formats( format ) ), dual == 1
           failures = failures + 1
         END IF

         CALL LPA_terminate( dataf, controlf, informf )
         IF ( ALLOCATED( A_la04 ) ) DEALLOCATE( A_la04 )
         DEALLOCATE( A_in, pf%A%type, pf%A%val )
         IF ( ALLOCATED( pf%A%row ) ) DEALLOCATE( pf%A%row )
         IF ( ALLOCATED( pf%A%col ) ) DEALLOCATE( pf%A%col )
         IF ( ALLOCATED( pf%A%ptr ) ) DEALLOCATE( pf%A%ptr )
       END DO
       IF ( ALLOCATED( A_ref ) ) DEALLOCATE( A_ref, B_ref, C_ref, BND_ref,   &
                                             X_ref )
     END DO
     DEALLOCATE( pf%G, pf%X_l, pf%X_u, pf%X, pf%Z, pf%C_l, pf%C_u, pf%C,     &
                 pf%Y )

     WRITE( 6, "( /, 1X, I0, ' of ', I0, ' format checks passed' )" )        &
       checks - failures, checks
     IF ( failures > 0 ) STOP 1

!  End of subroutine FORMAT_TESTS

     END SUBROUTINE FORMAT_TESTS

!-*-*-*-*-*-   G R A D I E N T _ K I N D _ T E S T S   -*-*-*-*-*-*-*-*-*-*-

     SUBROUTINE GRADIENT_KIND_TESTS( )

!  solve a small LP with g = 0 (gradient_kind = 0) and g = e (gradient_kind
!  = 1), for which G is not allocated, via both the primal and the dual, and
!  check that the solution agrees with that when g is given explicitly
!  (gradient_kind = 2)

!  Local variables

     INTEGER ( KIND = ip_ ), PARAMETER :: nf = 4, mf = 3, nef = 8
     REAL ( KIND = rp_ ), PARAMETER :: zero = 0.0_rp_, one = 1.0_rp_
     REAL ( KIND = rp_ ), PARAMETER :: ten = 10.0_rp_
     INTEGER ( KIND = ip_ ) :: kind, dual, stat, status_ref, failures, checks
     REAL ( KIND = rp_ ) :: tol, obj_ref
     LOGICAL :: ok
     TYPE ( QPT_problem_type ) :: pf
     TYPE ( LPA_data_type ) :: dataf
     TYPE ( LPA_control_type ) :: controlf
     TYPE ( LPA_inform_type ) :: informf
     REAL ( KIND = rp_ ), DIMENSION( nf ) :: X_ref, Z_ref

     WRITE( 6, "( /, ' gradient_kind tests ', / )" )
     tol = SQRT( ten * EPSILON( one ) )
     failures = 0 ; checks = 0
     pf%n = nf ; pf%m = mf ; pf%f = 0.5_rp_ ; pf%Hessian_kind = 0
     ALLOCATE( pf%X_l( nf ), pf%X_u( nf ), pf%X( nf ), pf%Z( nf ),           &
               pf%C_l( mf ), pf%C_u( mf ), pf%C( mf ), pf%Y( mf ) )
     pf%X_l = (/ 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_ /)
     pf%X_u = (/ 3.0_rp_, 3.0_rp_, 3.0_rp_, infty /)
     pf%C_l = (/ 1.0_rp_, - infty, 0.0_rp_ /)
     pf%C_u = (/ 4.0_rp_, 2.0_rp_, infty /)
     CALL SMT_put( pf%A%type, 'COORDINATE', stat )
     ALLOCATE( pf%A%row( nef ), pf%A%col( nef ), pf%A%val( nef ) )
     pf%A%ne = nef
     pf%A%row = (/ 3, 1, 2, 1, 3, 2, 1, 3 /)
     pf%A%col = (/ 4, 2, 3, 4, 1, 2, 1, 3 /)
     pf%A%val = (/ 1.0_rp_, 2.0_rp_, 3.0_rp_, 1.0_rp_, 2.0_rp_,              &
                   1.0_rp_, 1.0_rp_, 1.0_rp_ /)

     DO kind = 0, 1
       DO dual = 0, 1

!  solve with g given explicitly

         ALLOCATE( pf%G( nf ) )
         pf%G = REAL( kind, KIND = rp_ ) ; pf%gradient_kind = 2
         CALL LPA_initialize( dataf, controlf, informf )
         controlf%infinity = 0.1_rp_ * infty
         controlf%dual = dual == 1
         pf%new_problem_structure = .TRUE.
         pf%X = zero ; pf%Y = zero ; pf%Z = zero
         CALL LPA_solve( pf, dataf, controlf, informf )
         CALL LPA_terminate( dataf, controlf, informf )
         DEALLOCATE( pf%G )
         status_ref = informf%status
         IF ( status_ref == GALAHAD_unavailable_option ) THEN
           WRITE( 6, "( ' gradient_kind ', I0, ', dual = ', L1,              &
          &             ': LA04 unavailable, skipped' )" ) kind, dual == 1
           CYCLE
         END IF
         obj_ref = informf%obj ; X_ref = pf%X ; Z_ref = pf%Z

!  solve with g implied by gradient_kind

         pf%gradient_kind = kind
         CALL LPA_initialize( dataf, controlf, informf )
         controlf%infinity = 0.1_rp_ * infty
         controlf%dual = dual == 1
         pf%new_problem_structure = .TRUE.
         pf%X = zero ; pf%Y = zero ; pf%Z = zero
         CALL LPA_solve( pf, dataf, controlf, informf )
         CALL LPA_terminate( dataf, controlf, informf )
         checks = checks + 1
         ok = informf%status == status_ref
         IF ( ok .AND. status_ref == GALAHAD_ok ) ok =                       &
           ABS( informf%obj - obj_ref ) <= tol * ( one + ABS( obj_ref ) )    &
           .AND. MAXVAL( ABS( pf%X - X_ref ) ) <=                            &
                   tol * ( one + MAXVAL( ABS( X_ref ) ) )                    &
           .AND. MAXVAL( ABS( pf%Z - Z_ref ) ) <=                            &
                   tol * ( one + MAXVAL( ABS( Z_ref ) ) )
         IF ( ok ) THEN
           WRITE( 6, "( ' gradient_kind ', I0, ', dual = ', L1,              &
          &             ': correct' )" ) kind, dual == 1
         ELSE
           WRITE( 6, "( ' gradient_kind ', I0, ', dual = ', L1,              &
          &             ': status ', I0, ' (', I0, ') objective ', ES12.4,   &
          &             ' (', ES12.4, ') FAILED' )" ) kind, dual == 1,       &
             informf%status, status_ref, informf%obj, obj_ref
           failures = failures + 1
         END IF
       END DO
     END DO
     DEALLOCATE( pf%X_l, pf%X_u, pf%X, pf%Z, pf%C_l, pf%C_u, pf%C, pf%Y,     &
                 pf%A%type, pf%A%row, pf%A%col, pf%A%val )

     WRITE( 6, "( /, 1X, I0, ' of ', I0, ' gradient_kind checks passed' )" ) &
       checks - failures, checks
     IF ( failures > 0 ) STOP 1

!  End of subroutine GRADIENT_KIND_TESTS

     END SUBROUTINE GRADIENT_KIND_TESTS

   END PROGRAM GALAHAD_LPA_EXAMPLE
