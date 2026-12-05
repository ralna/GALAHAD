! THIS VERSION: GALAHAD 5.6 - 2026-12-05 AT 16:02 GMT.
#include "galahad_modules.h"
   PROGRAM GALAHAD_EQP_EXAMPLE
   USE GALAHAD_KINDS_precision
   USE GALAHAD_EQP_precision
   USE GALAHAD_SYMBOLS, ONLY: GALAHAD_ok, GALAHAD_error_unknown_solver,        &
                              GALAHAD_unavailable_option,                      &
                              GALAHAD_error_primal_infeasible
   IMPLICIT NONE
   REAL ( KIND = rp_ ), PARAMETER :: infty = 10.0_rp_ ** 20
   TYPE ( QPT_problem_type ) :: p
   TYPE ( EQP_data_type ) :: data
   TYPE ( EQP_control_type ) :: control
   TYPE ( EQP_inform_type ) :: info
   INTEGER ( KIND = ip_ ) :: n, m, h_ne, a_ne, prec, i, tests, status
   INTEGER ( KIND = ip_ ) :: preconditioner, factorization, smt_stat
   INTEGER ( KIND = ip_ ) :: data_storage_type, scratch_out = 56
   CHARACTER ( len = 1 ) :: st

   n = 3 ; m = 2 ; h_ne = 4 ; a_ne = 4
   ALLOCATE( p%G( n ), p%C( m ), p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( p%H%ptr( n + 1 ), p%A%ptr( m + 1 ) )

!  ================
!  error exit tests
!  ================

   WRITE( 6, "( /, ' error exit tests ', / )" )
   p%new_problem_structure = .TRUE.
   p%n = n ; p%m = m ; p%f = 1.0_rp_
   p%G = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_ /)

   CALL EQP_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%print_level = 0
!  control%print_level = 1
   control%sbls_control%sls_control%warning = - 1
   control%sbls_control%sls_control%out = - 1
   control%sbls_control%uls_control%warning = - 1

!  tests for status = - 1 ... - 10

   DO i = 1, 4
!  DO i = 1, 3
!    IF ( i == 3 .OR. i == 4 ) CYCLE
     ALLOCATE( p%H%val( h_ne ), p%H%col( h_ne ) )
     ALLOCATE( p%A%val( a_ne ), p%A%col( a_ne ) )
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

     IF ( i == 1 ) THEN
       p%n = n ; p%m = m
       p%A%val = (/ 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
       p%A%col = (/ 1, 2, 1, 2 /)
       p%C = (/ 1.0_rp_, 1.00000001_rp_ /)
       control%SBLS_control%preconditioner = - 1 ; factorization = 2
       status = 25
!      control%print_level = 2
       p%H%val(4)=0.0_rp_
     ELSE IF ( i == 2 ) THEN
       p%n = 0 ; p%m = - 1
       status = 3
     ELSE IF ( i == 3 ) THEN
       p%n = n ; p%m = m
       p%A%val = (/ 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
       p%A%col = (/ 1, 2, 1, 2 /)
       p%C = (/ 1.0_rp_, 2.0_rp_ /)
       control%sbls_control%preconditioner = - 1
!      control%print_level = 2
       status = 5
     ELSE IF ( i == 4 ) THEN
       p%n = n ; p%m = m
       p%A%val = (/ 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
       p%A%col = (/ 1, 2, 1, 2 /)
       p%C = (/ 1.0_rp_, 2.0_rp_ /)
       control%sbls_control%preconditioner = 2
       status = 5
     ELSE IF ( i == 5 ) THEN
       p%n = n ; p%m = m
       p%A%val = (/ 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
       p%A%col = (/ 1, 2, 1, 2 /)
       p%C = (/ 1.0_rp_, 1.000000000001_rp_ /)
       control%SBLS_control%preconditioner = - 1 ; factorization = 2
       status = 16
!      control%print_level = 2
       p%H%val(4)=0.0_rp_
     ELSE
     END IF

     IF ( i == 1 ) THEN
       CALL EQP_resolve( p, data, control, info )
     ELSE
       CALL EQP_solve( p, data, control, info )
     END IF
     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &   F6.1, ' status = ', I6 )" ) status, info%cg_iter, info%obj, info%status
     ELSE
       WRITE( 6, "(I2, ': EQP_solve exit status = ', I6 )") status, info%status
     END IF
     DEALLOCATE( p%H%val, p%H%col )
     DEALLOCATE( p%A%val, p%A%col )
   END DO

   CALL EQP_terminate( data, control, info )
   DEALLOCATE( p%H%ptr, p%A%ptr )
   DEALLOCATE( p%G, p%X, p%Y, p%Z, p%C )

!  =====================================
!  basic test of various storage formats
!  =====================================

   WRITE( 6, "( /, ' basic tests of storage formats ', / )" )

   n = 3 ; m = 1 ; h_ne = 4 ; a_ne = 2
   ALLOCATE( p%C( m ) )
   ALLOCATE( p%G( n ), p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( p%H%ptr( n + 1 ), p%A%ptr( m + 1 ) )

   p%n = n ; p%m = m ; p%f = 0.96_rp_
   p%G = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_ /)
   p%C = (/ 2.0_rp_ /)

   DO prec = 1, 8
     SELECT CASE( prec)
     CASE( 1 : 4 ) ; preconditioner = prec
     CASE( 5 ) ; preconditioner = 11
     CASE( 6 ) ; preconditioner = 12
     CASE( 7 ) ; preconditioner = -1
     CASE( 8 ) ; preconditioner = -2
     END SELECT
     DO factorization = 1, 2
       DO data_storage_type = -3, 1
!      DO data_storage_type = -3, -3
         CALL EQP_initialize( data, control, info )
         CALL WHICH_sls( control )
!        control%print_level = 1
!        control%print_level = 2
!        control%fdc_control%print_level = 10
         control%sbls_control%preconditioner = preconditioner
         control%SBLS_control%factorization = factorization
         p%new_problem_structure = .TRUE.
         IF ( data_storage_type == 0 ) THEN   ! sparse co-ordinate storage
           st = 'C'
           ALLOCATE( p%H%val( h_ne ), p%H%row( h_ne ), p%H%col( h_ne ) )
           ALLOCATE( p%A%val( a_ne ), p%A%row( a_ne ), p%A%col( a_ne ) )
           IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
           CALL SMT_put( p%H%type, 'COORDINATE', smt_stat )
           p%H%row = (/ 1, 2, 3, 3 /)
           p%H%col = (/ 1, 2, 3, 1 /) ; p%H%ne = h_ne
           IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
           CALL SMT_put( p%A%type, 'COORDINATE', smt_stat )
           p%A%row = (/ 1, 1 /)
           p%A%col = (/ 1, 2 /) ; p%A%ne = a_ne
         ELSE IF ( data_storage_type == - 1 ) THEN ! sparse row-wise storage
           st = 'R'
           ALLOCATE( p%H%val( h_ne ), p%H%col( h_ne ) )
           ALLOCATE( p%A%val( a_ne ), p%A%col( a_ne ) )
           IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
           CALL SMT_put( p%H%type, 'SPARSE_BY_ROWS', smt_stat )
           p%H%col = (/ 1, 2, 3, 1 /)
           p%H%ptr = (/ 1, 2, 3, 5 /)
           IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
           CALL SMT_put( p%A%type, 'SPARSE_BY_ROWS', smt_stat )
           p%A%col = (/ 1, 2 /)
           p%A%ptr = (/ 1, 3 /)
         ELSE IF ( data_storage_type == - 2 ) THEN ! dense storage
           st = 'D'
           ALLOCATE( p%H%val(n*(n+1)/2) )
           ALLOCATE( p%A%val(n*m) )
           IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
           CALL SMT_put( p%H%type, 'DENSE', smt_stat )
           IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
           CALL SMT_put( p%A%type, 'DENSE', smt_stat )
         ELSE IF ( data_storage_type == - 3 ) THEN ! diagonal/dense storage
           st = 'I'
           ALLOCATE( p%H%val(n) )
           ALLOCATE( p%A%val(n*m) )
           IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
           CALL SMT_put( p%H%type, 'DIAGONAL', smt_stat )
           IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
           CALL SMT_put( p%A%type, 'DENSE', smt_stat )
         ELSE IF ( data_storage_type == 1 ) THEN ! weighted/dense storage
           st = 'W'
           ALLOCATE( p%WEIGHT(n) )
           ALLOCATE( p%X0(n) )
           ALLOCATE( p%A%val(n*m) )
           IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
           IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
           CALL SMT_put( p%A%type, 'DENSE', smt_stat )
         END IF

!  test with new and existing data

         DO i = 0, 2
           control%new_a = 2 - i
           control%new_h = 2 - i
           p%Hessian_kind = - 1
           IF ( data_storage_type == 0 ) THEN     ! sparse co-ordinate storage
             p%H%val = (/ 1.0_rp_, 2.0_rp_, 3.0_rp_, 4.0_rp_ /)
             p%A%val = (/ 2.0_rp_, 1.0_rp_ /)
           ELSE IF ( data_storage_type == - 1 ) THEN  !  sparse row-wise storage
             p%H%val = (/ 1.0_rp_, 2.0_rp_, 3.0_rp_, 4.0_rp_ /)
             p%A%val = (/ 2.0_rp_, 1.0_rp_ /)
           ELSE IF ( data_storage_type == - 2 ) THEN    ! dense storage
             p%H%val = (/ 1.0_rp_, 0.0_rp_, 2.0_rp_, 4.0_rp_, 0.0_rp_, 3.0_rp_/)
             p%A%val = (/ 2.0_rp_, 1.0_rp_, 0.0_rp_ /)
           ELSE IF ( data_storage_type == - 3 ) THEN    ! diagonal/dense storage
             p%H%val = (/ 1.0_rp_, 1.0_rp_, 2.0_rp_ /)
             p%A%val = (/ 2.0_rp_, 1.0_rp_, 0.0_rp_ /)
           ELSE IF ( data_storage_type == 1 ) THEN      ! weight/dense storage
             p%WEIGHT = (/ 1.0_rp_, 1.0_rp_, 2.0_rp_ /)
             p%X0 = (/ 1.0_rp_, 0.0_rp_, -1.0_rp_ /)
             p%Hessian_kind = 2
             p%target_kind = - 1
             p%A%val = (/ 2.0_rp_, 1.0_rp_, 0.0_rp_ /)
           END IF
           p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
           CALL EQP_solve( p, data, control, info )
           IF ( info%status == 0 ) THEN
             WRITE( 6, "( A1, I1, A1, I2, A1, I1, ':', I6, ' iterations. ',    &
           &      'Optimal objective value = ', F6.1, ' status = ', I6 )")     &
               st, i, 'P', preconditioner, 'F', factorization,                 &
               info%cg_iter, info%obj, info%status
           ELSE
             WRITE( 6, "( A1, I1, A1, I2, A1, I1, ' ',                         &
            &   'EQP_solve exit status = ', I6 ) " )                           &
               st, i, 'P', preconditioner, 'F', factorization, info%status
           END IF
         END DO
         IF ( data_storage_type == 0 ) THEN   ! sparse co-ordinate storage
           DEALLOCATE( p%H%val, p%H%row, p%H%col )
           DEALLOCATE( p%A%val, p%A%row, p%A%col )
         ELSE IF ( data_storage_type == - 1 ) THEN ! sparse row-wise storage
           DEALLOCATE( p%H%val, p%H%col )
           DEALLOCATE( p%A%val, p%A%col )
         ELSE IF ( data_storage_type == - 2 ) THEN ! dense storage
           DEALLOCATE( p%H%val )
           DEALLOCATE( p%A%val )
         ELSE IF ( data_storage_type == - 3 ) THEN ! diagonal/dense storage
           DEALLOCATE( p%H%val )
           DEALLOCATE( p%A%val )
         ELSE IF ( data_storage_type == 1 ) THEN ! weight/dense storage
           DEALLOCATE( p%WEIGHT )
           DEALLOCATE( p%X0 )
           DEALLOCATE( p%A%val )
         END IF
         CALL EQP_terminate( data, control, info )
       END DO
     END DO
   END DO
   DEALLOCATE( p%G, p%X, p%Y, p%Z, p%C )
   DEALLOCATE( p%H%ptr, p%A%ptr )

!  =============================
!  basic test of various options
!  =============================

   WRITE( 6, "( /, ' basic tests of options ', / )" )

   n = 2 ; m = 1 ; h_ne = 2 ; a_ne = 2
   ALLOCATE( p%G( n ), p%C( m ), p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( p%H%ptr( n + 1 ), p%A%ptr( m + 1 ) )

   p%n = n ; p%m = m ; p%f = 0.05_rp_
   p%G = (/ 0.0_rp_, 0.0_rp_ /)
   p%C = (/ 1.0_rp_ /)

   p%new_problem_structure = .TRUE.
   ALLOCATE( p%H%val( h_ne ), p%H%row( 0 ), p%H%col( h_ne ) )
   ALLOCATE( p%A%val( a_ne ), p%A%row( 0 ), p%A%col( a_ne ) )
   IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
   CALL SMT_put( p%H%type, 'SPARSE_BY_ROWS', smt_stat )
   p%Hessian_kind = - 1
   p%H%col = (/ 1, 2 /)
   p%H%ptr = (/ 1, 2, 3 /)
   IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
   CALL SMT_put( p%A%type, 'SPARSE_BY_ROWS', smt_stat )
   p%A%col = (/ 1, 2 /)
   p%A%ptr = (/ 1, 3 /)
   CALL EQP_initialize( data, control, info )
   CALL WHICH_sls( control )

!  test with new and existing data

   tests = 22
   DO i = 0, tests
     IF ( i == 0 ) THEN
       control%sbls_control%preconditioner = 0
     ELSE IF ( i == 1 ) THEN
       control%sbls_control%preconditioner = 1
     ELSE IF ( i == 2 ) THEN
       control%sbls_control%preconditioner = 2
     ELSE IF ( i == 3 ) THEN
       control%sbls_control%preconditioner = 3
     ELSE IF ( i == 4 ) THEN
       control%sbls_control%preconditioner = 4
     ELSE IF ( i == 5 ) THEN
       control%SBLS_control%factorization = - 1
     ELSE IF ( i == 6 ) THEN
       control%SBLS_control%factorization = 1
     ELSE IF ( i == 7 ) THEN
       control%max_col = 0
     ELSE IF ( i == 8 ) THEN
       control%SBLS_control%factorization = 2
       control%sbls_control%preconditioner = 0
     ELSE IF ( i == 9 ) THEN
!      control%print_level = 2
       control%sbls_control%preconditioner = 11
     ELSE IF ( i == 10 ) THEN
       control%sbls_control%preconditioner = 12
     ELSE IF ( i == 11 ) THEN
       control%sbls_control%preconditioner = - 1
     ELSE IF ( i == 12 ) THEN
       control%sbls_control%preconditioner = - 2
     ELSE IF ( i == 13 ) THEN

     ELSE IF ( i == 14 ) THEN
       control%max_col = 5
!      control%primal = .TRUE.
     ELSE IF ( i == 15 ) THEN
       control%max_col = 75
     ELSE IF ( i == 16 ) THEN
!      control%feasol = .FALSE.
     ELSE IF ( i == 16 ) THEN

     ELSE IF ( i == 17 ) THEN

     ELSE IF ( i == 18 ) THEN

     ELSE IF ( i == 19 ) THEN

     ELSE IF ( i == 20 ) THEN

     ELSE IF ( i == 21 ) THEN

     ELSE IF ( i == 22 ) THEN

     END IF

     p%H%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%A%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_

!    control%print_level = 4
     CALL EQP_solve( p, data, control, info )
!    write(6,"('x=', 2ES12.4)") p%X
     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &       F6.1, ' status = ', I6 )" ) i, info%cg_iter, info%obj, info%status
     ELSE
       WRITE( 6, "( I2, ': EQP_solve exit status = ', I6 ) " ) i, info%status
     END IF
   END DO
   CALL EQP_terminate( data, control, info )

!  case when there are no bounded variables

   p%new_problem_structure = .TRUE.
   IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
   CALL SMT_put( p%H%type, 'SPARSE_BY_ROWS', smt_stat )
   p%H%col = (/ 1, 2 /)
   p%H%ptr = (/ 1, 2, 3 /)
   IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
   CALL SMT_put( p%A%type, 'SPARSE_BY_ROWS', smt_stat )
   p%A%col = (/ 1, 2 /)
   p%A%ptr = (/ 1, 3 /)
   CALL EQP_initialize( data, control, info )
   CALL WHICH_sls( control )
!  control%print_level = 4
   DO i = tests + 1, tests + 1
     p%H%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%A%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
     CALL EQP_solve( p, data, control, info )
!    write(6,"('x=', 2ES12.4)") p%X
     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &       F6.1, ' status = ', I6 )" ) i, info%cg_iter, info%obj, info%status
     ELSE
       WRITE( 6, "( I2, ': EQP_solve exit status = ', I6 ) " ) i, info%status
     END IF
   END DO
   CALL EQP_terminate( data, control, info )

!  case when there are no free variables

   p%new_problem_structure = .TRUE.
   IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
   CALL SMT_put( p%H%type, 'SPARSE_BY_ROWS', smt_stat )
   p%H%col = (/ 1, 2 /)
   p%H%ptr = (/ 1, 2, 3 /)
   IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
   CALL SMT_put( p%A%type, 'SPARSE_BY_ROWS', smt_stat )
   p%A%col = (/ 1, 2 /)
   p%A%ptr = (/ 1, 3 /)
   CALL EQP_initialize( data, control, info )
   CALL WHICH_sls( control )
   DO i = tests + 2, tests + 2
     p%H%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%A%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
!    control%print_level = 1
     CALL EQP_solve( p, data, control, info )
!    write(6,"('x=', 2ES12.4)") p%X
     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &       F6.1, ' status = ', I6 )" ) i, info%cg_iter, info%obj, info%status
     ELSE
       WRITE( 6, "( I2, ': EQP_solve exit status = ', I6 ) " ) i, info%status
     END IF
   END DO
   CALL EQP_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col, p%H%ptr )
   DEALLOCATE( p%A%val, p%A%row, p%A%col, p%A%ptr )
   DEALLOCATE( p%G, p%X, p%Y, p%Z, p%C )

!  ============================
!  full test of generic problem
!  ============================

   WRITE( 6, "( /, ' full test of generic problems ', / )" )

   n = 14 ; m = 8 ; h_ne = 28 ; a_ne = 27
   ALLOCATE( p%G( n ), p%C( m ), p%X( n ), p%Y( m ), p%Z( n ) )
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
   p%C = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_,     &
            2.0_rp_ /)
   p%H%val = (/ 1.0_rp_, 1.0_rp_, 2.0_rp_, 2.0_rp_, 3.0_rp_, 3.0_rp_,          &
                4.0_rp_, 4.0_rp_, 5.0_rp_, 5.0_rp_, 6.0_rp_, 6.0_rp_,          &
                7.0_rp_, 7.0_rp_, 20.0_rp_, 20.0_rp_, 20.0_rp_, 20.0_rp_,      &
                20.0_rp_, 20.0_rp_, 20.0_rp_, 20.0_rp_, 20.0_rp_, 20.0_rp_,    &
                20.0_rp_, 20.0_rp_, 20.0_rp_, 20.0_rp_ /)
   p%H%row = (/ 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14,                 &
                1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14 /)
   p%H%col = (/ 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7,                      &
                1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14 /)
   p%A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                   &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                   &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                   &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,          &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
   p%A%row = (/ 1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 5, 5, 5,                &
                6, 6, 6, 7, 7, 8, 8, 8, 8, 8, 8 /)
   p%A%col = (/ 1, 3, 5, 1, 2, 1, 2, 3, 4, 5, 6, 5, 6, 2, 4, 6,                &
                8, 10, 12, 8, 9, 8, 10, 11, 12, 13, 14 /)

   CALL EQP_initialize( data, control, info )
   CALL WHICH_sls( control )
!  control%print_level = 1
   control%itref_max = 3
   control%out = scratch_out
   control%error = scratch_out
!  control%print_level = 1
!  control%out = 6
!  control%error = 6
   p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
   OPEN( UNIT = scratch_out, STATUS = 'SCRATCH' )
   CALL EQP_solve( p, data, control, info )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',   &
     &       F6.1, ' status = ', I6 )" ) 1, info%cg_iter, info%obj, info%status
   ELSE
     WRITE( 6, "( I2, ': EQP_solve exit status = ', I6 ) " ) 1, info%status
   END IF
   CALL EQP_resolve( p, data, control, info )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I1, 'R:', I6, ' iterations. Optimal objective value = ',   &
     &       F6.1, ' status = ', I6 )" ) 1, info%cg_iter, info%obj, info%status
   ELSE
     WRITE( 6, "( I1, 'R: EQP_solve exit status = ', I6 ) " ) 1, info%status
   END IF
   CLOSE( UNIT = scratch_out )
   CALL EQP_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col, p%H%ptr )
   DEALLOCATE( p%A%val, p%A%row, p%A%col, p%A%ptr )
   DEALLOCATE( p%G, p%X, p%Y, p%Z, p%C )

!  Second problem

   n = 14 ; m = 8 ; h_ne = 14 ; a_ne = 27
   ALLOCATE( p%G( n ), p%C( m ), p%X( n ), p%Y( m ), p%Z( n ) )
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
   p%C = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_,     &
            2.0_rp_ /)
   p%H%val = (/ 1.0_rp_, 1.0_rp_, 2.0_rp_, 2.0_rp_, 3.0_rp_, 3.0_rp_,          &
                4.0_rp_, 4.0_rp_, 5.0_rp_, 5.0_rp_, 6.0_rp_, 6.0_rp_,          &
                7.0_rp_, 7.0_rp_ /)
   p%H%row = (/ 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14 /)
   p%H%col = (/ 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14 /)
   p%A%val = (/ 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                   &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                   &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                   &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,          &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
   p%A%row = (/ 1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 5, 5, 5,                &
                6, 6, 6, 7, 7, 8, 8, 8, 8, 8, 8 /)
   p%A%col = (/ 1, 3, 5, 1, 2, 1, 2, 3, 4, 5, 6, 5, 6, 2, 4, 6,                &
                8, 10, 12, 8, 9, 8, 10, 11, 12, 13, 14 /)

   CALL EQP_initialize( data, control, info )
   CALL WHICH_sls( control )
!  control%FDC_control%symmetric_linear_solver = 'slblt'
!  control%FDC_control%SLS_control%ordering = 0
!  control%print_level = 1
!  control%FDC_control%print_level = 3
   control%sbls_control%preconditioner = - 2
   control%SBLS_control%factorization = 2
   p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
   CALL EQP_solve( p, data, control, info )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &       F6.1, ' status = ', I6 )" ) 2, info%cg_iter, info%obj, info%status
   ELSE
     WRITE( 6, "( I2, ': EQP_solve exit status = ', I6 ) " ) 2, info%status
   END IF
   CALL EQP_resolve( p, data, control, info )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I1, 'R:', I6, ' iterations. Optimal objective value = ',   &
     &       F6.1, ' status = ', I6 )" ) 2, info%cg_iter, info%obj, info%status
   ELSE
     WRITE( 6, "( I1, 'R: EQP_solve exit status = ', I6 ) " ) 2, info%status
   END IF
   CALL EQP_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col, p%H%ptr )
   DEALLOCATE( p%A%val, p%A%row, p%A%col, p%A%ptr )
   DEALLOCATE( p%G, p%X, p%Y, p%Z, p%C, STAT = smt_stat )

!  Third problem

   n = 14 ; m = 8 ; h_ne = 14 ; a_ne = 27
   ALLOCATE( p%G( n ), p%C( m ), p%X( n ), p%Y( m ), p%Z( n ) )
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
   p%C = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_,     &
            2.0_rp_ /)
   p%A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                   &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                   &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                   &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,          &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
   p%A%row = (/ 1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 5, 5, 5,                &
                6, 6, 6, 7, 7, 8, 8, 8, 8, 8, 8 /)
   p%A%col = (/ 1, 3, 5, 1, 2, 1, 2, 3, 4, 5, 6, 5, 6, 2, 4, 6,                &
                8, 10, 12, 8, 9, 8, 10, 11, 12, 13, 14 /)
   p%H%val = (/ 1.0_rp_, 2.0_rp_, 3.0_rp_, 4.0_rp_, 5.0_rp_, 6.0_rp_, 7.0_rp_, &
                1.0_rp_, 2.0_rp_, 3.0_rp_, 4.0_rp_, 5.0_rp_, 6.0_rp_, 7.0_rp_ /)
   p%H%row = (/ 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14 /)
   p%H%col = (/ 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14 /)

   CALL EQP_initialize( data, control, info )
   CALL WHICH_sls( control )
!  control%print_level = 1 ; control%out = 6 ; control%error = 6
   control%sbls_control%preconditioner = 2
   control%SBLS_control%factorization = 1
   p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
   CALL EQP_solve( p, data, control, info )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &       F6.1, ' status = ', I6 )" ) 3, info%cg_iter, info%obj, info%status
   ELSE
     WRITE( 6, "( I2, ': EQP_solve exit status = ', I6 ) " ) 3, info%status
   END IF
   CALL EQP_resolve( p, data, control, info )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I1, 'R:', I6, ' iterations. Optimal objective value = ',   &
     &       F6.1, ' status = ', I6 )" ) 3, info%cg_iter, info%obj, info%status
   ELSE
     WRITE( 6, "( I1, 'R: EQP_solve exit status = ', I6 ) " ) 3, info%status
   END IF
   CALL EQP_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col, p%H%ptr, p%H%type )
   DEALLOCATE( p%A%val, p%A%row, p%A%col, p%A%ptr, p%A%type )
   DEALLOCATE( p%G, p%X, p%Y, p%Z, p%C )

!  ======================================================================
!  minimize 1 + g^T x subject to 2 x_1 + x_2 + 3 = 0 and x_2 + x_3 = 0,
!  with H = 0 and g = ( 0, 2, 0 ). The constraints are consistent, but g is
!  not in the range of A^T, so the problem is unbounded below along the
!  null-space direction ( 1, -2, 2 ); this must not be reported as
!  inconsistent constraints
!  ======================================================================

   WRITE( 6, "( /, ' unbounded problem test' )" )
   n = 3 ; m = 2 ; a_ne = 4
   ALLOCATE( p%G( n ), p%X( n ), p%Y( m ), p%Z( n ), p%C( m ) )
   ALLOCATE( p%A%val( a_ne ), p%A%row( a_ne ), p%A%col( a_ne ) )
   p%new_problem_structure = .TRUE.
   p%n = n ; p%m = m ; p%f = 1.0_rp_
   p%G = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_ /)
   p%C = (/ 3.0_rp_, 0.0_rp_ /)
   CALL SMT_put( p%H%type, 'ZERO', smt_stat )
   CALL SMT_put( p%A%type, 'COORDINATE', smt_stat ) ; p%A%ne = a_ne
   p%A%row = (/ 1, 1, 2, 2 /) ; p%A%col = (/ 1, 2, 2, 3 /)
   p%A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
   p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
   CALL EQP_initialize( data, control, info )

!  the inconsistency of the singular preconditioning system can only be
!  detected if the linear solver reports it, as sytr does, so use sytr
!  whichever solver has been selected for the other tests

   control%FDC_control%symmetric_linear_solver = 'sytr'
   control%SBLS_control%symmetric_linear_solver = 'sytr'
   control%SBLS_control%definite_linear_solver = 'potr'
   CALL EQP_solve( p, data, control, info )
   IF ( info%status == GALAHAD_error_unknown_solver .OR.                       &
        info%status == GALAHAD_unavailable_option ) THEN
     WRITE( 6, "( ' skipped, EQP_solve exit status = ', I0 )" ) info%status
   ELSE IF ( info%status == GALAHAD_ok .OR.                                    &
             info%status == GALAHAD_error_primal_infeasible ) THEN
     WRITE( 6, "( ' EQP_solve exit status = ', I0, ' FAILED' )" ) info%status
     STOP 1
   ELSE
     WRITE( 6, "( ' EQP_solve exit status = ', I0 )" ) info%status
   END IF
   CALL EQP_terminate( data, control, info )
   DEALLOCATE( p%A%val, p%A%row, p%A%col, p%A%type, p%H%type )
   DEALLOCATE( p%G, p%X, p%Y, p%Z, p%C )
!  re-solve shifted least-distance problems with different weights

   CALL SLDQP_RESOLVE_TESTS( )

   WRITE( 6, "( /, ' tests completed' )" )

   CONTAINS
     SUBROUTINE WHICH_sls( control )
     TYPE ( EQP_control_type ) :: control
#include "galahad_sls_defaults.h"
     control%FDC_control%use_sls = use_sls
     control%FDC_control%symmetric_linear_solver = symmetric_linear_solver
     control%SBLS_control%symmetric_linear_solver = symmetric_linear_solver
     control%SBLS_control%definite_linear_solver = definite_linear_solver
!control%FDC_control%symmetric_linear_solver = 'ma97 '
!control%SBLS_control%symmetric_linear_solver = 'ma97 '
!control%SBLS_control%definite_linear_solver = 'ma97 '
     END SUBROUTINE WHICH_sls
!-*-*-*-   S L D Q P _ R E S O L V E _ T E S T S   S U B R O U T I N E   -*-*-*-

     SUBROUTINE SLDQP_RESOLVE_TESTS( )

!  Check that a shifted least-distance problem imported once may be solved
!  repeatedly by EQP_solve_sldqp with different weights w: each solve must
!  succeed and agree with a solve after a fresh import. EQP_solve
!  once changed the internal Hessian kind when w was all ones or all
!  zeros, so that any later solve failed with status -92

!  Local variables

     INTEGER ( KIND = ip_ ), PARAMETER :: n = 3, m = 2, a_ne = 4
     INTEGER ( KIND = ip_ ), PARAMETER :: nseq = 4
     REAL ( KIND = rp_ ), PARAMETER :: infty_r = 10.0_rp_ ** 20
     INTEGER ( KIND = ip_ ) :: i, k, status_r, failures
     INTEGER ( KIND = ip_ ), DIMENSION( nseq ), PARAMETER ::                   &
       seq = (/ 1, 3, 1, 3 /)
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
       c = (/ - 2.0_rp_, - 1.0_rp_ /)
     REAL ( KIND = rp_ ), DIMENSION( n, 3 ) :: W
     REAL ( KIND = rp_ ), DIMENSION( 3 ) :: ref
     REAL ( KIND = rp_ ) :: tol, obj
     REAL ( KIND = rp_ ), DIMENSION( n ) :: X_r
     REAL ( KIND = rp_ ), DIMENSION( m ) :: C_r, Y_r
     LOGICAL :: ok
     TYPE ( EQP_control_type ) :: control_r
     TYPE ( EQP_inform_type ) :: inform_r
     TYPE ( EQP_full_data_type ), SAVE :: data_r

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
           IF ( k /= 1 - 3 ) CALL EQP_terminate( data_r, control_r, inform_r )
           CALL EQP_initialize( data_r, control_r, inform_r )
           CALL WHICH_sls( control_r )
           CALL EQP_import( control_r, data_r, status_r, n, m,                 &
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

       X_r = 0.0_rp_ ; Y_r = 0.0_rp_
       CALL EQP_solve_sldqp( data_r, status_r, W( : , i ), x0, g, 1.0_rp_,     &
                             a_val, c, X_r, Y_r )
       CALL EQP_information( data_r, inform_r, status_r )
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
     CALL EQP_terminate( data_r, control_r, inform_r )
     IF ( failures > 0 ) STOP 1

!  End of subroutine SLDQP_RESOLVE_TESTS

     END SUBROUTINE SLDQP_RESOLVE_TESTS

   END PROGRAM GALAHAD_EQP_EXAMPLE


