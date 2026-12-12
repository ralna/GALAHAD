! THIS VERSION: GALAHAD 5.6 - 2026-12-10 AT 22:09 GMT.
#include "galahad_modules.h"
   PROGRAM GALAHAD_EQP_EXAMPLE
   USE GALAHAD_KINDS_precision
   USE GALAHAD_EQP_precision
   USE GALAHAD_QPT_precision, ONLY: QPT_put_H, QPT_put_A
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


!  test H and A in every storage format

   CALL FORMAT_TESTS( )
   WRITE( 6, "( /, ' tests completed' )" )

!  check that the specification file sets output-line-prefix

   BLOCK
     TYPE ( EQP_data_type ), SAVE :: sdata
     TYPE ( EQP_control_type ), SAVE :: control
     TYPE ( EQP_inform_type ), SAVE :: inform
     INTEGER ( KIND = ip_ ) :: spec_unit
     CALL EQP_initialize( sdata, control, inform )
     OPEN( NEWUNIT = spec_unit, STATUS = 'SCRATCH' )
     WRITE( spec_unit, "( 'BEGIN EQP SPECIFICATIONS' )" )
     WRITE( spec_unit, "( '  output-line-prefix  ""EQP""' )" )
     WRITE( spec_unit, "( 'END EQP SPECIFICATIONS' )" )
     REWIND( spec_unit )
     CALL EQP_read_specfile( control, spec_unit )
     CLOSE( spec_unit )
     IF ( TRIM( control%prefix ) /= '"EQP"' ) THEN
       WRITE( 6, "( ' EQP specification file test FAILED' )" )
       STOP 1
     END IF
     CALL EQP_terminate( sdata, control, inform )
     WRITE( 6, "( ' EQP specification file test passed' )" )
   END BLOCK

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


!-*-*-*-*-*-*-   F O R M A T _ T E S T S   S U B R O U T I N E   -*-*-*-*-*-*-

     SUBROUTINE FORMAT_TESTS( )

!  Check that H and A may be given in any of the six storage formats
!  (co-ordinate, sparse by rows or columns, and dense by rows or columns,
!  with DENSE a synonym for DENSE_BY_ROWS), with the type strings in either
!  case (the types are set by QPT_put_H and QPT_put_A, which convert them
!  to upper case). The equality-constrained problem with
!  H = ( 4 1 0 / 1 3 1 / 0 1 2 ) and A = ( 2 1 0 / 0 1 1 ) is solved for
!  each format, and then re-solved with different constraint values. The
!  solutions must agree with those found with the matrices in upper-case
!  co-ordinate form

!  Local variables

     INTEGER ( KIND = ip_ ), PARAMETER :: n_f = 3, m_f = 2, nf = 6
     INTEGER ( KIND = ip_ ) :: ih, ia, pass, failures, stat
     REAL ( KIND = rp_ ) :: tol, err
     REAL ( KIND = rp_ ), DIMENSION( 2 ) :: obj_ref
     REAL ( KIND = rp_ ), DIMENSION( n_f, 2 ) :: X_ref
     INTEGER ( KIND = ip_ ), DIMENSION( 0 : nf ), PARAMETER ::                 &
       fmt_id = (/ 1, 1, 2, 3, 4, 4, 5 /)
     CHARACTER ( LEN = 17 ), DIMENSION( 0 : nf ), PARAMETER ::                 &
       types = (/ 'COORDINATE       ', 'coordinate       ',                    &
                  'Sparse_By_Rows   ', 'sparse_by_columns',                    &
                  'dense            ', 'Dense_By_Rows    ',                    &
                  'DENSE_BY_COLUMNS ' /)
     TYPE ( QPT_problem_type ) :: pf
     TYPE ( EQP_data_type ), SAVE :: dataf
     TYPE ( EQP_control_type ) :: controlf
     TYPE ( EQP_inform_type ) :: informf

     WRITE( 6, "( /, ' storage format tests', / )" )
     tol = EPSILON( 1.0_rp_ ) ** 0.25 ; failures = 0
     pf%n = n_f ; pf%m = m_f ; pf%f = 0.0_rp_
     pf%Hessian_kind = - 1 ; pf%gradient_kind = 2
     ALLOCATE( pf%G( n_f ), pf%C( m_f ), pf%X( n_f ), pf%Y( m_f ),             &
               pf%Z( n_f ) )
     pf%G = (/ 1.0_rp_, - 1.0_rp_, 1.0_rp_ /)

!  loop over the formats for H, and a different one for A, the first
!  pair being the reference

     DO ih = 0, nf
       IF ( ih == 0 ) THEN
         ia = 0
       ELSE
         ia = MOD( ih + 1, nf ) + 1
       END IF

!  H = ( 4 1 0 / 1 3 1 / 0 1 2 ), stored by its lower triangle

       CALL QPT_put_H( pf%H%type, TRIM( types( ih ) ), inform = stat )
       IF ( stat /= 0 ) STOP 1
       SELECT CASE ( fmt_id( ih ) )
       CASE ( 1 )
         ALLOCATE( pf%H%row( 5 ), pf%H%col( 5 ), pf%H%val( 5 ) )
         pf%H%ne = 5
         pf%H%row = (/ 1, 2, 2, 3, 3 /) ; pf%H%col = (/ 1, 1, 2, 2, 3 /)
         pf%H%val = (/ 4.0_rp_, 1.0_rp_, 3.0_rp_, 1.0_rp_, 2.0_rp_ /)
       CASE ( 2 )
         ALLOCATE( pf%H%col( 5 ), pf%H%ptr( n_f + 1 ), pf%H%val( 5 ) )
         pf%H%col = (/ 1, 1, 2, 2, 3 /) ; pf%H%ptr = (/ 1, 2, 4, 6 /)
         pf%H%val = (/ 4.0_rp_, 1.0_rp_, 3.0_rp_, 1.0_rp_, 2.0_rp_ /)
       CASE ( 3 )
         ALLOCATE( pf%H%row( 5 ), pf%H%ptr( n_f + 1 ), pf%H%val( 5 ) )
         pf%H%row = (/ 1, 2, 2, 3, 3 /) ; pf%H%ptr = (/ 1, 3, 5, 6 /)
         pf%H%val = (/ 4.0_rp_, 1.0_rp_, 3.0_rp_, 1.0_rp_, 2.0_rp_ /)
       CASE ( 4 )
         ALLOCATE( pf%H%val( 6 ) )
         pf%H%val = (/ 4.0_rp_, 1.0_rp_, 3.0_rp_, 0.0_rp_, 1.0_rp_, 2.0_rp_ /)
       CASE ( 5 )
         ALLOCATE( pf%H%val( 6 ) )
         pf%H%val = (/ 4.0_rp_, 1.0_rp_, 0.0_rp_, 3.0_rp_, 1.0_rp_, 2.0_rp_ /)
       END SELECT

!  A = ( 2 1 0 / 0 1 1 )

       CALL QPT_put_A( pf%A%type, TRIM( types( ia ) ), inform = stat )
       IF ( stat /= 0 ) STOP 1
       SELECT CASE ( fmt_id( ia ) )
       CASE ( 1 )
         ALLOCATE( pf%A%row( 4 ), pf%A%col( 4 ), pf%A%val( 4 ) )
         pf%A%ne = 4
         pf%A%row = (/ 1, 1, 2, 2 /) ; pf%A%col = (/ 1, 2, 2, 3 /)
         pf%A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
       CASE ( 2 )
         ALLOCATE( pf%A%col( 4 ), pf%A%ptr( m_f + 1 ), pf%A%val( 4 ) )
         pf%A%col = (/ 1, 2, 2, 3 /) ; pf%A%ptr = (/ 1, 3, 5 /)
         pf%A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
       CASE ( 3 )
         ALLOCATE( pf%A%row( 4 ), pf%A%ptr( n_f + 1 ), pf%A%val( 4 ) )
         pf%A%row = (/ 1, 1, 2, 2 /) ; pf%A%ptr = (/ 1, 2, 4, 5 /)
         pf%A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
       CASE ( 4 )
         ALLOCATE( pf%A%val( 6 ) )
         pf%A%val = (/ 2.0_rp_, 1.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_, 1.0_rp_ /)
       CASE ( 5 )
         ALLOCATE( pf%A%val( 6 ) )
         pf%A%val = (/ 2.0_rp_, 0.0_rp_, 1.0_rp_, 1.0_rp_, 0.0_rp_, 1.0_rp_ /)
       END SELECT

!  solve, and then re-solve with different constraint values

       CALL EQP_initialize( dataf, controlf, informf )
       CALL WHICH_sls( controlf )
       pf%new_problem_structure = .TRUE.
       DO pass = 1, 2
         IF ( pass == 1 ) THEN
           pf%C = (/ 1.0_rp_, 2.0_rp_ /)
           pf%X = 0.0_rp_ ; pf%Y = 0.0_rp_ ; pf%Z = 0.0_rp_
           CALL EQP_solve( pf, dataf, controlf, informf )
         ELSE
           pf%C = (/ - 1.0_rp_, 0.5_rp_ /)
           CALL EQP_resolve( pf, dataf, controlf, informf )
         END IF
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
       CALL EQP_terminate( dataf, controlf, informf )
       DEALLOCATE( pf%H%type, pf%A%type )
       IF ( ALLOCATED( pf%H%row ) ) DEALLOCATE( pf%H%row )
       IF ( ALLOCATED( pf%H%col ) ) DEALLOCATE( pf%H%col )
       IF ( ALLOCATED( pf%H%ptr ) ) DEALLOCATE( pf%H%ptr )
       IF ( ALLOCATED( pf%H%val ) ) DEALLOCATE( pf%H%val )
       IF ( ALLOCATED( pf%A%row ) ) DEALLOCATE( pf%A%row )
       IF ( ALLOCATED( pf%A%col ) ) DEALLOCATE( pf%A%col )
       IF ( ALLOCATED( pf%A%ptr ) ) DEALLOCATE( pf%A%ptr )
       IF ( ALLOCATED( pf%A%val ) ) DEALLOCATE( pf%A%val )
     END DO
     DEALLOCATE( pf%G, pf%C, pf%X, pf%Y, pf%Z )
     IF ( failures > 0 ) THEN
       WRITE( 6, "( ' storage format tests: ', I0, ' FAILED' )" ) failures
       STOP 1
     END IF
     WRITE( 6, "( ' storage format tests: all solutions agree' )" )

!  End of subroutine FORMAT_TESTS

     END SUBROUTINE FORMAT_TESTS
   END PROGRAM GALAHAD_EQP_EXAMPLE


