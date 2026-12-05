! THIS VERSION: GALAHAD 5.6 - 2026-12-05 AT 09:00 GMT.
#include "galahad_modules.h"
   PROGRAM GALAHAD_SBLS_EXAMPLE
   USE GALAHAD_KINDS_precision
   USE GALAHAD_SBLS_precision
   USE GALAHAD_QPT_precision, ONLY: QPT_put_H, QPT_put_A
   USE GALAHAD_LMS_precision
   USE GALAHAD_SYMBOLS
   IMPLICIT NONE
   TYPE ( SMT_type ) :: H, A, C
   TYPE ( SBLS_data_type ) :: data
   TYPE ( SBLS_control_type ) :: control
   TYPE ( SBLS_inform_type ) :: info
   TYPE ( LMS_data_type ) :: H_lm, H_lmr
   TYPE ( LMS_control_type ) :: LMS_control
   TYPE ( LMS_inform_type ) :: LMS_inform
   REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: D
   REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: S
   REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: Y
   REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: SOL
!  REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: SOL1
   INTEGER ( KIND = ip_ ) :: n, m, h_ne, a_ne, c_ne, prec, preconditioner
   INTEGER ( KIND = ip_ ) :: data_storage_type, i, l, tests, status, solvers
   INTEGER ( KIND = ip_ ) :: smt_stat, factorization
   INTEGER ( KIND = ip_ ) :: iord, n_pord, pord_list( 2 )
   CHARACTER ( LEN = 32 ) :: pastix_ord_env
   INTEGER ( KIND = ip_ ) :: scratch_out = 56
   REAL ( KIND = rp_ ) :: delta
!  LOGICAL :: all_generic_tests = .FALSE.
   LOGICAL :: all_generic_tests = .TRUE.

   IF ( ALLOCATED( C%type ) ) DEALLOCATE( C%type )
   CALL SMT_put( C%type, 'COORDINATE', smt_stat ) ; C%ne = 0
   ALLOCATE( C%val( C%ne ), C%row( C%ne ), C%col( C%ne ) )

   n = 3 ; m = 2 ; h_ne = 4 ; a_ne = 4
   ALLOCATE( H%ptr( n + 1 ), A%ptr( m + 1 ) )

!  ================
!  error exit tests
!  ================

   WRITE( 6, "( /, ' error exit tests ' )" )
   WRITE( 6, "( /, ' test   status' )" )

   CALL SBLS_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%print_level = 0
   control%sls_control%warning = - 1
   control%sls_control%out = - 1
   control%uls_control%warning = - 1
!  control%print_level = 1
! write(6,*) control%unsymmetric_linear_solver

!  tests for status = - 3 and - 15

   DO l = 1, 2
     IF ( l == 1 ) THEN
       status = 3
     ELSE
       status = 15
     END IF
     ALLOCATE( H%val( h_ne ), H%col( h_ne ) )
     ALLOCATE( A%val( a_ne ), A%col( a_ne ) )
     IF ( ALLOCATED( H%type ) ) DEALLOCATE( H%type )
     CALL SMT_put( H%type, 'SPARSE_BY_ROWS', smt_stat )
     H%val = (/ 1.0_rp_, 2.0_rp_, 3.0_rp_, 4.0_rp_ /)
     H%col = (/ 1, 2, 3, 1 /)
     H%ptr = (/ 1, 2, 3, 5 /)
     IF ( ALLOCATED( A%type ) ) DEALLOCATE( A%type )
     CALL SMT_put( A%type, 'SPARSE_BY_ROWS', smt_stat )
     A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
     A%col = (/ 1, 2, 2, 3 /)
     A%ptr = (/ 1, 3, 5 /)

     IF ( status == 3 ) THEN
       n = 0 ; m = - 1
     ELSE
       n = 3 ; m = 2
       A%val = (/ 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
       A%col = (/ 1, 2, 1, 2 /)
       control%preconditioner = 2
       control%perturb_to_make_definite = .FALSE.
     END IF

     CALL SBLS_form_and_factorize( n, m, H, A, C, data, control, info )
     WRITE( 6, "( I5, I9 )" ) status, info%status
     DEALLOCATE( H%val, H%col )
     DEALLOCATE( A%val, A%col )
   END DO

   CALL SBLS_terminate( data, control, info )
   DEALLOCATE( H%ptr, A%ptr )
   DEALLOCATE( C%val, C%row, C%col )

!  check that a solve after a failed factorization is reported as an error.
!  The null-space factorization is only available with preconditioner 2

   WRITE( 6, "( /, ' solve after failure test' )" )
   n = 3 ; m = 2 ; h_ne = 3 ; a_ne = 4
   ALLOCATE( H%val( h_ne ), H%row( h_ne ), H%col( h_ne ) )
   ALLOCATE( A%val( a_ne ), A%row( a_ne ), A%col( a_ne ) )
   ALLOCATE( C%val( 0 ), C%row( 0 ), C%col( 0 ), SOL( n + m ) )
   IF ( ALLOCATED( H%type ) ) DEALLOCATE( H%type )
   CALL SMT_put( H%type, 'COORDINATE', smt_stat )
   IF ( ALLOCATED( A%type ) ) DEALLOCATE( A%type )
   CALL SMT_put( A%type, 'COORDINATE', smt_stat )
   H%ne = h_ne ; A%ne = a_ne ; C%ne = 0
   H%row = (/ 1, 2, 3 /) ; H%col = (/ 1, 2, 3 /)
   H%val = (/ 1.0_rp_, 2.0_rp_, 3.0_rp_ /)
   A%row = (/ 1, 1, 2, 2 /) ; A%col = (/ 1, 2, 2, 3 /)
   A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
   CALL SBLS_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%factorization = 3 ; control%preconditioner = 1
   CALL SBLS_form_and_factorize( n, m, H, A, C, data, control, info )
   status = info%status
   SOL = 1.0_rp_
   CALL SBLS_solve( n, m, A, C, data, control, info, SOL )
   WRITE( 6, "( ' factorize status = ', I0, ', solve status = ', I0 )" )     &
     status, info%status
   IF ( status == GALAHAD_ok .OR.                                              &
        info%status /= GALAHAD_error_call_order ) THEN
     WRITE( 6, "( ' solve after failure test FAILED' )" )
     STOP 1
   END IF
   CALL SBLS_terminate( data, control, info )
   DEALLOCATE( H%val, H%row, H%col, A%val, A%row, A%col )
   DEALLOCATE( C%val, C%row, C%col, SOL )

!  =====================================
!  basic test of various storage formats
!  =====================================

   WRITE( 6, "( /, ' basic tests of storage formats ' )" )

   n = 3 ; m = 2 ; h_ne = 4 ; a_ne = 3 ; c_ne = 3
   ALLOCATE( H%ptr( n + 1 ), A%ptr( m + 1 ), C%ptr( m + 1 ), SOL( n + m ) )
   ALLOCATE( D( n ), S( n ), Y( n ) )
   D = (/ 1.0_rp_, 2.0_rp_, 3.0_rp_ /)
! set up limited-memory matrices
   CALL LMS_initialize( H_lm, LMS_control, LMS_inform )
   LMS_control%memory_length = 2
   LMS_control%method = 1
   CALL LMS_setup( n, H_lm, LMS_control, LMS_inform )
   DO i = 1, 5
     S = 1.0_rp_
     S( 1 ) = REAL( MOD( i, 3 ) + 1, KIND = rp_ )
     Y = S
     delta = 1.0_rp_ / S( 1 )
!     S = 0.0_rp_
!     S( MOD( i - 1, 3 ) + 1 ) = 1.0_rp_
!     Y = S
!     delta = REAL( MOD( i, 3 ) + 1, KIND = rp_ )
     CALL LMS_form( S, Y, delta, H_lm, LMS_control, LMS_inform )
   END DO
! H_lm%restricted = 0
! H_lm%n = n
! H_lm%n_restriction = n
!  WRITE(6,*) delta
!  DO i = 1, 3
!    S = 0.0_rp_
!    S( MOD( i - 1, 3 ) + 1 ) = 1.0_rp_
!    CALL LMS_apply( S, Y, H_lm, LMS_control, LMS_inform )
!    write(6,"( 3ES12.4 )" ) Y
!  END DO
   DEALLOCATE( S, Y )
   ALLOCATE( S( n + 1 ), Y( n + 1 ) )
   CALL LMS_initialize( H_lmr, LMS_control, LMS_inform )
   LMS_control%memory_length = 2
   LMS_control%method = 1
   CALL LMS_setup( n + 1, H_lmr, LMS_control, LMS_inform )
   DO i = 1, 5
     S = 1.0_rp_
     S( 1 ) = REAL( MOD( i, 3 ) + 1, KIND = rp_ )
     Y = S
     delta = 1.0_rp_ / S( 1 )
!     S = 0.0_rp_
!     S( MOD( i - 1, 3 ) + 1 ) = 1.0_rp_
!     Y = S
!     delta = REAL( MOD( i, 3 ) + 1, KIND = rp_ )
     CALL LMS_form( S, Y, delta, H_lmr, LMS_control, LMS_inform )
   END DO
   H_lmr%restricted = 1
   H_lmr%n = n + 1
   H_lmr%n_restriction = n
   ALLOCATE( H_lmr%RESTRICTION( n ) )
   DO i = 1, n
     H_lmr%RESTRICTION( i ) = n + 1 - i
   END DO
!  WRITE(6,*) delta
!  DO i = 1, 3
!    S = 0.0_rp_
!    S( MOD( i - 1, 3 ) + 1 ) = 1.0_rp_
!    CALL LMS_apply( S, Y, H_lmr, LMS_control, LMS_inform )
!    write(6,"( 3ES12.4 )" ) Y
!  END DO
   DEALLOCATE( S, Y )
!  DO prec = 6, 8
!  DO prec = 6, 11
   DO prec = 14, 14
!  DO prec = 1, 15
!    WRITE( 6, "( /, 8X, 'storage prec fact  new   status residual     value')")
     WRITE( 6, "( /, 8X, 'storage prec fact  new   status residual' )" )
     SELECT CASE( prec)
     CASE( 1 : 8 ) ; preconditioner = prec
     CASE( 9 : 11 ) ; preconditioner = prec - 3   ! restricted LBFGS
     CASE( 12 ) ; preconditioner = 11
     CASE( 13 ) ; preconditioner = 12
     CASE( 14 ) ; preconditioner = - 1
     CASE( 15 ) ; preconditioner = - 2
     END SELECT
     DO factorization = 1, 2
!    DO factorization = 2, 2
       DO data_storage_type = - 5, 0
         CALL SBLS_initialize( data, control, info )
         CALL WHICH_sls( control )
!        control%print_level = 1
         control%preconditioner = preconditioner
         control%factorization = factorization
         control%get_norm_residual = .TRUE.
         IF ( data_storage_type == 0 ) THEN   ! sparse co-ordinate storage
           IF ( ALLOCATED( H%type ) ) DEALLOCATE( H%type )
           CALL SMT_put( H%type, 'COORDINATE', smt_stat )  ; H%ne = h_ne
           ALLOCATE( H%val( h_ne ), H%row( h_ne ), H%col( h_ne ) )
           H%row = (/ 1, 2, 3, 3 /)
           H%col = (/ 1, 2, 3, 1 /)
           IF ( ALLOCATED( A%type ) ) DEALLOCATE( A%type )
           CALL SMT_put( A%type, 'COORDINATE', smt_stat )  ; A%ne = a_ne
           ALLOCATE( A%val( a_ne ), A%row( a_ne ), A%col( a_ne ) )
           A%row = (/ 1, 1, 2 /)
           A%col = (/ 1, 2, 3 /)
           IF ( preconditioner > 0 ) THEN
             IF ( ALLOCATED( C%type ) ) DEALLOCATE( C%type )
             CALL SMT_put( C%type, 'COORDINATE', smt_stat ) ; C%ne = c_ne
             ALLOCATE( C%val( c_ne ), C%row( c_ne ), C%col( c_ne ) )
             C%row = (/ 1, 2, 2 /)
             C%col = (/ 1, 1, 2 /)
           ELSE
             IF ( ALLOCATED( C%type ) ) DEALLOCATE( C%type )
             CALL SMT_put( C%type, 'COORDINATE', smt_stat ) ; C%ne = 0
             ALLOCATE( C%val( C%ne ), C%row( C%ne ), C%col( C%ne ) )
           END IF
         ELSE IF ( data_storage_type == - 1 ) THEN ! sparse row-wise storage
           IF ( ALLOCATED( H%type ) ) DEALLOCATE( H%type )
           CALL SMT_put( H%type, 'SPARSE_BY_ROWS', smt_stat )
           IF ( ALLOCATED( A%type ) ) DEALLOCATE( A%type )
           CALL SMT_put( A%type, 'SPARSE_BY_ROWS', smt_stat )
           ALLOCATE( H%val( h_ne ), H%col( h_ne ) )
           ALLOCATE( A%val( a_ne ), A%col( a_ne ) )
           H%col = (/ 1, 2, 3, 1 /)
           H%ptr = (/ 1, 2, 3, 5 /)
           A%col = (/ 1, 2, 3 /)
           A%ptr = (/ 1, 3, 4 /)
           IF ( preconditioner > 0 ) THEN
             IF ( ALLOCATED( C%type ) ) DEALLOCATE( C%type )
             CALL SMT_put( C%type, 'SPARSE_BY_ROWS', smt_stat )
             ALLOCATE( C%val( c_ne ), C%col( c_ne ) )
             C%col = (/ 1, 1, 2 /)
             C%ptr = (/ 1, 2, 4 /)
           ELSE
             IF ( ALLOCATED( C%type ) ) DEALLOCATE( C%type )
             CALL SMT_put( C%type, 'COORDINATE', smt_stat ) ; C%ne = 0
             ALLOCATE( C%val( C%ne ), C%row( C%ne ), C%col( C%ne ) )
           END IF
         ELSE IF ( data_storage_type == - 2 ) THEN ! dense storage
           IF ( ALLOCATED( H%type ) ) DEALLOCATE( H%type )
           CALL SMT_put( H%type, 'DENSE', smt_stat )
           IF ( ALLOCATED( A%type ) ) DEALLOCATE( A%type )
           CALL SMT_put( A%type, 'DENSE', smt_stat )
           ALLOCATE( H%val( n * ( n + 1 ) / 2 ) )
           ALLOCATE( A%val( n * m ) )
           IF ( preconditioner > 0 ) THEN
             IF ( ALLOCATED( C%type ) ) DEALLOCATE( C%type )
             CALL SMT_put( C%type, 'DENSE', smt_stat )
             ALLOCATE( C%val( m * ( m + 1 ) / 2 ) )
           ELSE
             IF ( ALLOCATED( C%type ) ) DEALLOCATE( C%type )
             CALL SMT_put( C%type, 'COORDINATE', smt_stat ) ; C%ne = 0
             ALLOCATE( C%val( C%ne ), C%row( C%ne ), C%col( C%ne ) )
           END IF
         ELSE IF ( data_storage_type == - 3 ) THEN ! diagonal storage
           IF ( ALLOCATED( H%type ) ) DEALLOCATE( H%type )
           CALL SMT_put( H%type, 'DIAGONAL', smt_stat )
           IF ( ALLOCATED( A%type ) ) DEALLOCATE( A%type )
           CALL SMT_put( A%type, 'DENSE', smt_stat )
           ALLOCATE( H%val( n ) )
           ALLOCATE( A%val( n * m ) )
           IF ( preconditioner > 0 ) THEN
             IF ( ALLOCATED( C%type ) ) DEALLOCATE( C%type )
             CALL SMT_put( C%type, 'DIAGONAL', smt_stat )
             ALLOCATE( C%val( m ) )
           ELSE
             IF ( ALLOCATED( C%type ) ) DEALLOCATE( C%type )
             CALL SMT_put( C%type, 'COORDINATE', smt_stat ) ; C%ne = 0
             ALLOCATE( C%val( C%ne ), C%row( C%ne ), C%col( C%ne ) )
           END IF
         ELSE IF ( data_storage_type == - 4 ) THEN ! scaled identity storage
           IF ( ALLOCATED( H%type ) ) DEALLOCATE( H%type )
           CALL SMT_put( H%type, 'SCALED_IDENTITY', smt_stat )
           IF ( ALLOCATED( A%type ) ) DEALLOCATE( A%type )
           CALL SMT_put( A%type, 'DENSE', smt_stat )
           ALLOCATE( H%val( 1 ) )
           ALLOCATE( A%val( n * m ) )
           IF ( preconditioner > 0 ) THEN
             IF ( ALLOCATED( C%type ) ) DEALLOCATE( C%type )
             CALL SMT_put( C%type, 'SCALED_IDENTITY', smt_stat )
             ALLOCATE( C%val( 1 ) )
           ELSE
             IF ( ALLOCATED( C%type ) ) DEALLOCATE( C%type )
             CALL SMT_put( C%type, 'ZERO', smt_stat )
           END IF
         ELSE IF ( data_storage_type == - 5 ) THEN ! identity storage
           IF ( ALLOCATED( H%type ) ) DEALLOCATE( H%type )
           CALL SMT_put( H%type, 'IDENTITY', smt_stat )
           IF ( ALLOCATED( A%type ) ) DEALLOCATE( A%type )
           CALL SMT_put( A%type, 'DENSE', smt_stat )
           ALLOCATE( A%val( n * m ) )
           IF ( preconditioner > 0 ) THEN
             IF ( ALLOCATED( C%type ) ) DEALLOCATE( C%type )
             CALL SMT_put( C%type, 'IDENTITY', smt_stat )
           ELSE
             IF ( ALLOCATED( C%type ) ) DEALLOCATE( C%type )
             CALL SMT_put( C%type, 'ZERO', smt_stat )
           END IF
         END IF

!  test with new and existing data

         DO i = 0, 2
           control%new_a = 2 - i
           control%new_h = 2 - i
           control%new_c = 2 - i
           IF ( data_storage_type == 0 ) THEN     ! sparse co-ordinate storage
             H%val = (/ 1.0_rp_, 2.0_rp_, 3.0_rp_, 1.0_rp_ /)
             A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_ /)
             IF ( preconditioner > 0 ) C%val = (/ 4.0_rp_, 1.0_rp_, 2.0_rp_ /)
           ELSE IF ( data_storage_type == - 1 ) THEN  !  sparse row-wise storage
             H%val = (/ 1.0_rp_, 2.0_rp_, 3.0_rp_, 1.0_rp_ /)
             A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_ /)
             IF ( preconditioner > 0 ) C%val = (/ 4.0_rp_, 1.0_rp_, 2.0_rp_ /)
           ELSE IF ( data_storage_type == - 2 ) THEN    !  dense storage
             H%val = (/ 1.0_rp_, 0.0_rp_, 2.0_rp_, 1.0_rp_, 0.0_rp_, 3.0_rp_ /)
             A%val = (/ 2.0_rp_, 1.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_ /)
             IF ( preconditioner > 0 ) C%val = (/ 4.0_rp_, 1.0_rp_, 2.0_rp_ /)
           ELSE IF ( data_storage_type == - 3 ) THEN    !  dense storage
             H%val = (/ 1.0_rp_, 1.0_rp_, 2.0_rp_ /)
             A%val = (/ 2.0_rp_, 1.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_ /)
             IF ( preconditioner > 0 ) C%val = (/ 4.0_rp_, 2.0_rp_ /)
           ELSE IF ( data_storage_type == - 4 ) THEN    !  scaled identity
             H%val = (/ 2.0_rp_ /)
             A%val = (/ 2.0_rp_, 1.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_ /)
             IF ( preconditioner > 0 ) C%val = (/ 2.0_rp_ /)
           ELSE IF ( data_storage_type == - 5 ) THEN    !  identity
             A%val = (/ 2.0_rp_, 1.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_ /)
           END IF
           IF ( preconditioner == 5 ) THEN
             CALL SBLS_form_and_factorize( n, m, H, A, C, data, control, info, &
                                           D = D )
           ELSE IF ( preconditioner == 6 .OR. preconditioner == 7 ) THEN
!control%print_level = 11
             CALL SBLS_form_and_factorize( n, m, H, A, C, data, control, info, &
                                           H_lm = H_lm )
           ELSE IF ( preconditioner == 8 ) THEN
             CALL SBLS_form_and_factorize( n, m, H, A, C, data, control, info, &
                                           D = D, H_lm = H_lm )
           ELSE IF ( preconditioner == 9 .OR. preconditioner == 10 ) THEN
!control%print_level = 11
             CALL SBLS_form_and_factorize( n, m, H, A, C, data, control, info, &
                                           H_lm = H_lmr )
           ELSE IF ( preconditioner == 11 ) THEN
             CALL SBLS_form_and_factorize( n, m, H, A, C, data, control, info, &
                                           D = D, H_lm = H_lmr )
           ELSE
             CALL SBLS_form_and_factorize( n, m, H, A, C, data, control, info )
           END IF
           IF ( info%status < 0 ) THEN
             WRITE( 6, "( A15, 3I5, I9 )" ) SMT_get( H%type ),                 &
               preconditioner, factorization, control%new_h, info%status
             CYCLE
           END IF
!          SOL( : n ) = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_ /)
!          SOL( n + 1 : ) = (/ 2.0_rp_, 1.0_rp_ /)
!          SOL( : n ) = (/ 7.0_rp_, 0.0_rp_, 4.0_rp_ /)
           SOL( : n ) = (/ 3.0_rp_, 2.0_rp_, 4.0_rp_ /)
           SOL( n + 1 : ) = (/ 2.0_rp_, 0.0_rp_ /)
           IF ( preconditioner == 6 .OR. preconditioner == 7 .OR.              &
                preconditioner == 8 ) THEN
!control%print_level = 4
             CALL SBLS_solve( n, m, A, C, data, control, info, SOL,            &
                              H_lm = H_lm )
           ELSE IF ( preconditioner == 9 .OR. preconditioner == 10 .OR.        &
                preconditioner == 11 ) THEN
!control%print_level = 4
             CALL SBLS_solve( n, m, A, C, data, control, info, SOL,            &
                              H_lm = H_lmr )
           ELSE
             CALL SBLS_solve( n, m, A, C, data, control, info, SOL )
           END IF
           IF ( info%status == 0 ) THEN
!            WRITE( 6, "( A15, 3I5, I9, A9, ES10.2 )" ) SMT_get( H%type ),     &
             WRITE( 6, "( A15, 3I5, I9, A9 )" ) SMT_get( H%type ),             &
               preconditioner, factorization, control%new_h, info%status,      &
               type_residual( info%norm_residual )
!              type_residual( info%norm_residual ), info%norm_residual
           ELSE
             WRITE( 6, "( A15, 3I5, I9 )" ) SMT_get( H%type ),                 &
               preconditioner, factorization, control%new_h, info%status
           END IF
         END DO
         CALL SBLS_terminate( data, control, info )
         IF ( data_storage_type == 0 ) THEN
           DEALLOCATE( H%val, H%row, H%col )
           DEALLOCATE( A%val, A%row, A%col )
         ELSE IF ( data_storage_type == - 1 ) THEN
           DEALLOCATE( H%val, H%col )
           DEALLOCATE( A%val, A%col )
         ELSE IF ( data_storage_type == - 2 ) THEN
           DEALLOCATE( H%val )
           DEALLOCATE( A%val )
         ELSE IF ( data_storage_type == - 3 ) THEN
           DEALLOCATE( H%val )
           DEALLOCATE( A%val )
         ELSE IF ( data_storage_type == - 4 ) THEN
           DEALLOCATE( H%val )
           DEALLOCATE( A%val )
         ELSE IF ( data_storage_type == - 5 ) THEN
           DEALLOCATE( A%val )
         END IF
         IF ( preconditioner > 0 ) THEN
           IF ( data_storage_type == 0 ) THEN
             DEALLOCATE( C%val, C%row, C%col )
           ELSE IF ( data_storage_type == - 1 ) THEN
             DEALLOCATE( C%val, C%col )
           ELSE IF ( data_storage_type == - 2 .OR.                            &
                     data_storage_type == - 3 .OR.                            &
                     data_storage_type == - 4 ) THEN
             DEALLOCATE( C%val )
           END IF
         ELSE
           IF ( data_storage_type == 0 .OR.                                   &
                data_storage_type == - 1 .OR.                                 &
                data_storage_type == - 2 .OR.                                 &
                data_storage_type == - 3 ) THEN
             DEALLOCATE( C%val, C%row, C%col )
           END IF
         END IF
       END DO
     END DO
   END DO
   DEALLOCATE( SOL, D )
   DEALLOCATE( H%ptr, A%ptr, C%ptr )
   CALL LMS_terminate( H_lm, LMS_control, LMS_inform )
   CALL LMS_terminate( H_lmr, LMS_control, LMS_inform )

!  ==============================================
!  basic test of various symmetric linear solvers
!  ==============================================

   WRITE( 6, "( /, ' basic tests of symmetric linear solvers ' )" )
   WRITE( 6, "( /, 4X, '<---  solver  --->', /,                                &
  &                4X, 'definite  symmetric  status residual' )" )

   n = 3 ; m = 2 ; h_ne = 4 ; a_ne = 3 ; c_ne = 3
   ALLOCATE( H%ptr( n + 1 ), A%ptr( m + 1 ), C%ptr( m + 1 ), SOL( n + m ) )
   DO solvers = 1, 14
     CALL SBLS_initialize( data, control, info )
     CALL WHICH_sls( control )
     control%error = - 1
     control%sls_control%error = - 1
!    control%print_level = 1
     control%preconditioner = 2
     control%factorization = 2
     control%get_norm_residual = .TRUE.
     SELECT CASE( solvers )
     CASE ( 1 )
       control%symmetric_linear_solver = 'sils'
       control%definite_linear_solver = 'sils'
     CASE ( 2 )
       control%symmetric_linear_solver = 'ma57'
       control%definite_linear_solver = 'ma57'
     CASE ( 3 )
       control%symmetric_linear_solver = 'ma77'
       control%definite_linear_solver = 'ma77'
     CASE ( 4 )
       control%symmetric_linear_solver = 'ma86'
       control%definite_linear_solver = 'ma86'
     CASE ( 5 )
       control%symmetric_linear_solver = 'slblt'
       control%definite_linear_solver = 'ma87'
     CASE ( 6 )
       control%symmetric_linear_solver = 'ma97'
       control%definite_linear_solver = 'ma97'
     CASE ( 7 )
       control%symmetric_linear_solver = 'pardiso'
       control%definite_linear_solver = 'pardiso'
     CASE ( 8 )
       control%symmetric_linear_solver = 'mkl_pardiso'
       control%definite_linear_solver = 'mkl_pardiso'
     CASE ( 9 )
       control%symmetric_linear_solver = 'wsmp'
       control%definite_linear_solver = 'wsmp'
     CASE ( 10 )
       control%symmetric_linear_solver = 'pastix'
       control%definite_linear_solver = 'pastix'
     CASE ( 11 )
       control%symmetric_linear_solver = 'sytr'
       control%definite_linear_solver = 'potr'
     CASE ( 12 )
       control%symmetric_linear_solver = 'sytr'
       control%definite_linear_solver = 'sytr'
     CASE ( 13 )
       CYCLE
     CASE ( 14 )
       control%symmetric_linear_solver = 'slblt'
       control%definite_linear_solver = 'slblt'
     END SELECT
     IF ( ALLOCATED( H%type ) ) DEALLOCATE( H%type )
     CALL SMT_put( H%type, 'COORDINATE', smt_stat )  ; H%ne = h_ne
     ALLOCATE( H%val( h_ne ), H%row( h_ne ), H%col( h_ne ) )
     H%row = (/ 1, 2, 3, 3 /)
     H%col = (/ 1, 2, 3, 1 /)
     IF ( ALLOCATED( A%type ) ) DEALLOCATE( A%type )
     CALL SMT_put( A%type, 'COORDINATE', smt_stat )  ; A%ne = a_ne
     ALLOCATE( A%val( a_ne ), A%row( a_ne ), A%col( a_ne ) )
     A%row = (/ 1, 1, 2 /)
     A%col = (/ 1, 2, 3 /)
     IF ( ALLOCATED( C%type ) ) DEALLOCATE( C%type )
     CALL SMT_put( C%type, 'COORDINATE', smt_stat ) ; C%ne = c_ne
     ALLOCATE( C%val( c_ne ), C%row( c_ne ), C%col( c_ne ) )
     C%row = (/ 1, 2, 2 /)
     C%col = (/ 1, 1, 2 /)

!  test with new and existing data

     control%new_a = 2
     control%new_h = 2
     control%new_c = 2
     H%val = (/ 1.0_rp_, 2.0_rp_, 3.0_rp_, 1.0_rp_ /)
     A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_ /)
     C%val = (/ 4.0_rp_, 1.0_rp_, 2.0_rp_ /)
     CALL SBLS_form_and_factorize( n, m, H, A, C, data, control, info )
     IF ( info%status < 0 ) THEN
       WRITE( 6, "( 2A10, I9 )" )                                              &
         ADJUSTR( control%definite_linear_solver( 1 : 10 ) ),                  &
         ADJUSTR( control%symmetric_linear_solver( 1 : 10 ) ),                 &
         info%status
     ELSE
       SOL( : n ) = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_ /)
       SOL( n + 1 : ) = (/ 2.0_rp_, 1.0_rp_ /)
       CALL SBLS_solve( n, m, A, C, data, control, info, SOL )
       IF ( info%status == 0 ) THEN
         WRITE( 6, "( 2A10, I9, A9 )" )                                        &
           ADJUSTR( control%definite_linear_solver( 1 : 10 ) ),                &
           ADJUSTR( control%symmetric_linear_solver( 1 : 10 ) ),               &
           info%status, type_residual( info%norm_residual )
       ELSE
         WRITE( 6, "( 2A10, I9 )" )                                            &
           ADJUSTR( control%definite_linear_solver( 1 : 10 ) ),                &
           ADJUSTR( control%symmetric_linear_solver( 1 : 10 ) ),               &
           info%status
       END IF
     END IF

     CALL SBLS_terminate( data, control, info )
     DEALLOCATE( H%val, H%row, H%col )
     DEALLOCATE( A%val, A%row, A%col )
     DEALLOCATE( C%val, C%row, C%col )
   END DO
   DEALLOCATE( SOL )
   DEALLOCATE( H%ptr, A%ptr, C%ptr )

!  exercise the PaStiX solver with each ordering listed in the environment
!  variable GALAHAD_PASTIX_ORDERINGS (0 = Scotch, 1 = Metis) so that both
!  orderings are covered in a single run; PaStiX aborts if an uncompiled
!  ordering is requested, so only the compiled ones must be listed

   CALL GET_ENVIRONMENT_VARIABLE( 'GALAHAD_PASTIX_ORDERINGS', pastix_ord_env )
   n_pord = 0
   IF ( INDEX( pastix_ord_env, '0' ) > 0 ) THEN
     n_pord = n_pord + 1 ; pord_list( n_pord ) = 0
   END IF
   IF ( INDEX( pastix_ord_env, '1' ) > 0 ) THEN
     n_pord = n_pord + 1 ; pord_list( n_pord ) = 1
   END IF
   IF ( n_pord > 0 ) THEN
     WRITE( 6, "( /, ' PaStiX ordering tests (0 = Scotch, 1 = Metis)' )" )
     WRITE( 6, "( 4X, 'ordering  status residual' )" )
     n = 3 ; m = 2 ; h_ne = 4 ; a_ne = 3 ; c_ne = 3
     ALLOCATE( SOL( n + m ) )
     CALL SMT_put( H%type, 'COORDINATE', smt_stat ) ; H%ne = h_ne
     ALLOCATE( H%val( h_ne ), H%row( h_ne ), H%col( h_ne ) )
     H%row = (/ 1, 2, 3, 3 /) ; H%col = (/ 1, 2, 3, 1 /)
     H%val = (/ 1.0_rp_, 2.0_rp_, 3.0_rp_, 1.0_rp_ /)
     CALL SMT_put( A%type, 'COORDINATE', smt_stat ) ; A%ne = a_ne
     ALLOCATE( A%val( a_ne ), A%row( a_ne ), A%col( a_ne ) )
     A%row = (/ 1, 1, 2 /) ; A%col = (/ 1, 2, 3 /)
     A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_ /)
     CALL SMT_put( C%type, 'COORDINATE', smt_stat ) ; C%ne = c_ne
     ALLOCATE( C%val( c_ne ), C%row( c_ne ), C%col( c_ne ) )
     C%row = (/ 1, 2, 2 /) ; C%col = (/ 1, 1, 2 /)
     C%val = (/ 4.0_rp_, 1.0_rp_, 2.0_rp_ /)
   END IF
   DO iord = 1, n_pord
     CALL SBLS_initialize( data, control, info )
     control%error = - 1 ; control%sls_control%error = - 1
     control%preconditioner = 2 ; control%factorization = 2
     control%get_norm_residual = .TRUE.
     control%symmetric_linear_solver = 'pastix'
     control%definite_linear_solver = 'pastix'
     control%sls_control%pastix_ordering = pord_list( iord )
     control%new_a = 2 ; control%new_h = 2 ; control%new_c = 2
     CALL SBLS_form_and_factorize( n, m, H, A, C, data, control, info )
     IF ( info%status < 0 ) THEN
       WRITE( 6, "( I9, I9 )" ) pord_list( iord ), info%status
     ELSE
       SOL( : n ) = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_ /)
       SOL( n + 1 : ) = (/ 2.0_rp_, 1.0_rp_ /)
       CALL SBLS_solve( n, m, A, C, data, control, info, SOL )
       WRITE( 6, "( I9, I9, A9 )" ) pord_list( iord ), info%status,            &
         type_residual( info%norm_residual )
     END IF
     CALL SBLS_terminate( data, control, info )
   END DO
   IF ( n_pord > 0 ) THEN
     DEALLOCATE( H%val, H%row, H%col, A%val, A%row, A%col )
     DEALLOCATE( C%val, C%row, C%col, SOL )
   END IF

!  ================================================
!  basic test of various unsymmetric linear solvers
!  ================================================

   WRITE( 6, "( /, ' basic tests of unsymmetric linear solvers ' )" )
   WRITE( 6, "( /, 4X, 'solver   status residual' )" )

   n = 3 ; m = 2 ; h_ne = 4 ; a_ne = 3 ; c_ne = 3
   ALLOCATE( H%ptr( n + 1 ), A%ptr( m + 1 ), C%ptr( m + 1 ), SOL( n + m ) )
   DO solvers = 1, 3
     CALL SBLS_initialize( data, control, info )
     CALL WHICH_sls( control )
!    control%print_level = 1
     control%preconditioner = - 1
     control%factorization = 2
     control%get_norm_residual = .TRUE.
     SELECT CASE( solvers )
     CASE ( 1 )
       control%unsymmetric_linear_solver = 'gls'
     CASE ( 2 )
       control%unsymmetric_linear_solver = 'ma48'
     CASE ( 3 )
       control%unsymmetric_linear_solver = 'getr'
     END SELECT
     IF ( ALLOCATED( H%type ) ) DEALLOCATE( H%type )
     CALL SMT_put( H%type, 'COORDINATE', smt_stat )  ; H%ne = h_ne
     ALLOCATE( H%val( h_ne ), H%row( h_ne ), H%col( h_ne ) )
     H%row = (/ 1, 2, 3, 3 /)
     H%col = (/ 1, 2, 3, 1 /)
     IF ( ALLOCATED( A%type ) ) DEALLOCATE( A%type )
     CALL SMT_put( A%type, 'COORDINATE', smt_stat )  ; A%ne = a_ne
     ALLOCATE( A%val( a_ne ), A%row( a_ne ), A%col( a_ne ) )
     A%row = (/ 1, 1, 2 /)
     A%col = (/ 1, 2, 3 /)
     IF ( ALLOCATED( C%type ) ) DEALLOCATE( C%type )
     CALL SMT_put( C%type, 'COORDINATE', smt_stat ) ; C%ne = c_ne
     ALLOCATE( C%val( c_ne ), C%row( c_ne ), C%col( c_ne ) )
     C%row = (/ 1, 2, 2 /)
     C%col = (/ 1, 1, 2 /)

!  test with new and existing data

     control%new_a = 2
     control%new_h = 2
     control%new_c = 2
     H%val = (/ 1.0_rp_, 2.0_rp_, 3.0_rp_, 1.0_rp_ /)
     A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_ /)
     C%val = (/ 4.0_rp_, 1.0_rp_, 2.0_rp_ /)
     CALL SBLS_form_and_factorize( n, m, H, A, C, data, control, info )
     IF ( info%status < 0 ) THEN
       WRITE( 6, "( A10, I9 )" )                                               &
         ADJUSTR( control%unsymmetric_linear_solver( 1 : 10 ) ),               &
         info%status
     ELSE
       SOL( : n ) = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_ /)
       SOL( n + 1 : ) = (/ 2.0_rp_, 1.0_rp_ /)
       CALL SBLS_solve( n, m, A, C, data, control, info, SOL )
       IF ( info%status == 0 ) THEN
         WRITE( 6, "( A10, I9, A9 )" )                                         &
           ADJUSTR( control%unsymmetric_linear_solver( 1 : 10 ) ),             &
           info%status, type_residual( info%norm_residual )
       ELSE
         WRITE( 6, "( A10, I9 )" )                                             &
           ADJUSTR( control%unsymmetric_linear_solver( 1 : 10 ) ),             &
           info%status
       END IF
     END IF

     CALL SBLS_terminate( data, control, info )
     DEALLOCATE( H%val, H%row, H%col )
     DEALLOCATE( A%val, A%row, A%col )
     DEALLOCATE( C%val, C%row, C%col )
   END DO
   DEALLOCATE( SOL )
   DEALLOCATE( H%ptr, A%ptr, C%ptr )

!  =============================
!  basic test of various options
!  =============================

   WRITE( 6, "( /, ' basic tests of options ' )" )

   n = 2 ; m = 1 ; h_ne = 2 ; a_ne = 2
   ALLOCATE( H%ptr( n + 1 ), A%ptr( m + 1 ) )
   ALLOCATE( SOL( n + m ) )

   IF ( ALLOCATED( C%type ) ) DEALLOCATE( C%type )
   CALL SMT_put( C%type, 'COORDINATE', smt_stat ) ; C%ne = 0
   ALLOCATE( C%val( C%ne ), C%row( C%ne ), C%col( C%ne ) )

   SOL( : n ) = (/ 0.0_rp_, 0.0_rp_ /)
   SOL( n + 1 : ) = (/ 1.0_rp_ /)

   ALLOCATE( H%val( h_ne ), H%row( 0 ), H%col( h_ne ) )
   ALLOCATE( A%val( a_ne ), A%row( 0 ), A%col( a_ne ) )
   IF ( ALLOCATED( H%type ) ) DEALLOCATE( H%type )
   CALL SMT_put( H%type, 'SPARSE_BY_ROWS', smt_stat )
   H%col = (/ 1, 2 /)
   H%ptr = (/ 1, 2, 3 /)
   IF ( ALLOCATED( A%type ) ) DEALLOCATE( A%type )
   CALL SMT_put( A%type, 'SPARSE_BY_ROWS', smt_stat )
   A%col = (/ 1, 2 /)
   A%ptr = (/ 1, 3 /)
   CALL SBLS_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%get_norm_residual = .TRUE.

!  test with new and existing data

   WRITE( 6, "( /, ' test   status residual' )" )
   tests = 22
   DO i = 0, tests
     IF ( i == 0 ) THEN
       control%preconditioner = 0
     ELSE IF ( i == 1 ) THEN
       control%preconditioner = 1
     ELSE IF ( i == 2 ) THEN
       control%preconditioner = 2
     ELSE IF ( i == 3 ) THEN
       control%preconditioner = 3
     ELSE IF ( i == 4 ) THEN
       control%preconditioner = 4
     ELSE IF ( i == 5 ) THEN
       control%factorization = - 1
     ELSE IF ( i == 6 ) THEN
       control%factorization = 1
     ELSE IF ( i == 7 ) THEN
       control%max_col = 0
     ELSE IF ( i == 8 ) THEN
       control%factorization = 2
       control%preconditioner = 0
     ELSE IF ( i == 9 ) THEN
!      control%print_level = 2
       control%preconditioner = 11
     ELSE IF ( i == 10 ) THEN
       control%preconditioner = 12
     ELSE IF ( i == 11 ) THEN
       control%preconditioner = -1
     ELSE IF ( i == 12 ) THEN
       control%preconditioner = -2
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

     H%val = (/ 1.0_rp_, 1.0_rp_ /)
     A%val = (/ 1.0_rp_, 1.0_rp_ /)

!    control%print_level = 4
     CALL SBLS_form_and_factorize( n, m, H, A, C, data, control, info )
     IF ( info%status == 0 )                                                   &
       CALL SBLS_solve( n, m, A, C, data, control, info, SOL )
!    write(6,"('x=', 2ES12.4)") X
     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I5, I9, A9 )" )                                            &
         i, info%status, type_residual( info%norm_residual )
     ELSE
       WRITE( 6, "( I5, I9 )" ) i, info%status
     END IF
   END DO
   CALL SBLS_terminate( data, control, info )

   DEALLOCATE( H%val, H%row, H%col, H%ptr, H%type )
   DEALLOCATE( A%val, A%row, A%col, A%ptr, A%type )
   DEALLOCATE( SOL )

!  ============================
!  full test of generic problem
!  ============================

   WRITE( 6, "( /, ' full test of generic problems ' )" )
   WRITE( 6, "( /, ' test   status residual' )" )

   n = 14 ; m = 8 ; h_ne = 28 ; a_ne = 27
   ALLOCATE( SOL( n + m ) )
   ALLOCATE( H%val( h_ne ), H%row( h_ne ), H%col( h_ne ) )
   ALLOCATE( A%val( a_ne ), A%row( a_ne ), A%col( a_ne ) )
   IF ( ALLOCATED( H%type ) ) DEALLOCATE( H%type )
   CALL SMT_put( H%type, 'COORDINATE', smt_stat )
   IF ( ALLOCATED( A%type ) ) DEALLOCATE( A%type )
   CALL SMT_put( A%type, 'COORDINATE', smt_stat )
   H%ne = h_ne ; A%ne = a_ne
   SOL( : n ) = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_, 0.0_rp_, 2.0_rp_, 0.0_rp_,       &
                   2.0_rp_, 0.0_rp_, 2.0_rp_, 0.0_rp_, 0.0_rp_, 2.0_rp_,       &
                   0.0_rp_, 2.0_rp_ /)
   SOL( n + 1 : ) = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_,   &
                       1.0_rp_, 2.0_rp_ /)
   H%val = (/ 1.0_rp_, 1.0_rp_, 2.0_rp_, 2.0_rp_, 3.0_rp_, 3.0_rp_,            &
              4.0_rp_, 4.0_rp_, 5.0_rp_, 5.0_rp_, 6.0_rp_, 6.0_rp_,            &
              7.0_rp_, 7.0_rp_, 20.0_rp_, 20.0_rp_, 20.0_rp_, 20.0_rp_,        &
              20.0_rp_, 20.0_rp_, 20.0_rp_, 20.0_rp_, 20.0_rp_, 20.0_rp_,      &
              20.0_rp_, 20.0_rp_, 20.0_rp_, 20.0_rp_ /)
   H%row = (/ 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14,                   &
              1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14 /)
   H%col = (/ 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7,                        &
              1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14 /)
   A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                     &
              1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                     &
              1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                     &
              1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,            &
              1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
   A%row = (/ 1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 5, 5, 5,                  &
              6, 6, 6, 7, 7, 8, 8, 8, 8, 8, 8 /)
   A%col = (/ 1, 3, 5, 1, 2, 1, 2, 3, 4, 5, 6, 5, 6, 2, 4, 6,                  &
              8, 10, 12, 8, 9, 8, 10, 11, 12, 13, 14 /)

   CALL SBLS_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%get_norm_residual = .TRUE.
   control%itref_max = 3
   control%print_level = 101
   control%out = scratch_out ;  control%error = scratch_out
!  control%print_level = 1 ; control%out = 6 ; control%error = 6
!  control%symmetric_linear_solver = 'ma57'
!  control%definite_linear_solver = 'ma57'
   control%preconditioner = 1 ; control%factorization = 2
   control%sls_control%ordering = 7
   OPEN( UNIT = scratch_out, STATUS = 'SCRATCH' )
   CALL SBLS_form_and_factorize( n, m, H, A, C, data, control, info )
   IF ( info%status == 0 )                                                     &
     CALL SBLS_solve( n, m, A, C, data, control, info, SOL )
   CLOSE( UNIT = scratch_out )
   IF ( info%status == 0 ) THEN
     WRITE( 6, "( I5, I9, A9 )" )                                              &
       1, info%status, type_residual( info%norm_residual )
   ELSE
     WRITE( 6, "( I5, I9 )" ) 1, info%status
   END IF
   CALL SBLS_terminate( data, control, info )
   DEALLOCATE( H%val, H%row, H%col, H%type )
   DEALLOCATE( A%val, A%row, A%col, A%type )
   DEALLOCATE( SOL )

!  Second problem

   IF ( .NOT. all_generic_tests ) GO TO 30
   n = 14 ; m = 8 ; h_ne = 14 ; a_ne = 27
   ALLOCATE( SOL( n + m ) )
   ALLOCATE( H%val( h_ne ), H%row( h_ne ), H%col( h_ne ) )
   ALLOCATE( A%val( a_ne ), A%row( a_ne ), A%col( a_ne ) )
   IF ( ALLOCATED( H%type ) ) DEALLOCATE( H%type )
   CALL SMT_put( H%type, 'COORDINATE', smt_stat )
   IF ( ALLOCATED( A%type ) ) DEALLOCATE( A%type )
   CALL SMT_put( A%type, 'COORDINATE', smt_stat )
   H%ne = h_ne ; A%ne = a_ne
   SOL( : n ) = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_, 0.0_rp_, 2.0_rp_, 0.0_rp_,       &
                   2.0_rp_, 0.0_rp_, 2.0_rp_, 0.0_rp_, 0.0_rp_, 2.0_rp_,       &
                   0.0_rp_, 2.0_rp_ /)
   SOL( n + 1 : ) = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_, 0.0_rp_,                     &
                       0.0_rp_, 0.0_rp_, 1.0_rp_, 2.0_rp_ /)
   H%val = (/ 1.0_rp_, 1.0_rp_, 2.0_rp_, 2.0_rp_, 3.0_rp_, 3.0_rp_,            &
              4.0_rp_, 4.0_rp_, 5.0_rp_, 5.0_rp_, 6.0_rp_, 6.0_rp_,            &
              7.0_rp_, 7.0_rp_ /)
   H%row = (/ 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14 /)
   H%col = (/ 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14 /)
   A%val = (/ 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                     &
              1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                     &
              1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                     &
              1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,            &
              1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
   A%row = (/ 1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 5, 5, 5,                  &
              6, 6, 6, 7, 7, 8, 8, 8, 8, 8, 8 /)
   A%col = (/ 1, 3, 5, 1, 2, 1, 2, 3, 4, 5, 6, 5, 6, 2, 4, 6,                  &
              8, 10, 12, 8, 9, 8, 10, 11, 12, 13, 14 /)
   CALL SBLS_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%get_norm_residual = .TRUE.
!  control%print_level = 1
!  control%print_level = 1 ; control%out = 6 ; control%error = 6
   control%preconditioner = - 2 ; control%factorization = 2
!  control%sls_control%ordering = 7
!  control%unsymmetric_linear_solver = 'getr'
   CALL SBLS_form_and_factorize( n, m, H, A, C, data, control, info )
   IF ( info%status == 0 )                                                     &
     CALL SBLS_solve( n, m, A, C, data, control, info, SOL )
   IF ( info%status == 0 ) THEN
     WRITE( 6, "( I5, I9, A9 )" )                                              &
       2, info%status, type_residual( info%norm_residual )
   ELSE
     WRITE( 6, "( I5, I9 )" ) 2, info%status
   END IF
   CALL SBLS_terminate( data, control, info )
   DEALLOCATE( H%val, H%row, H%col, H%type )
   DEALLOCATE( A%val, A%row, A%col, A%type )
   DEALLOCATE( SOL )

!  Third problem

30 CONTINUE
!  IF ( .NOT. all_generic_tests ) GO TO 40
!  WRITE( 25, "( /, ' third problem ', / )" )
   n = 14 ; m = 8 ; h_ne = 14 ; a_ne = 26
   ALLOCATE( SOL( n + m ) )
   ALLOCATE( H%val( h_ne ), H%row( h_ne ), H%col( h_ne ) )
   ALLOCATE( A%val( a_ne ), A%row( a_ne ), A%col( a_ne ) )
   IF ( ALLOCATED( H%type ) ) DEALLOCATE( H%type )
   CALL SMT_put( H%type, 'COORDINATE', smt_stat )
   IF ( ALLOCATED( A%type ) ) DEALLOCATE( A%type )
   CALL SMT_put( A%type, 'COORDINATE', smt_stat )
   H%ne = h_ne ; A%ne = a_ne
   SOL( : n ) = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_, 0.0_rp_, 2.0_rp_, 0.0_rp_,       &
                   2.0_rp_, 0.0_rp_, 2.0_rp_, 0.0_rp_, 0.0_rp_, 2.0_rp_,       &
                   0.0_rp_, 2.0_rp_ /)
   SOL( n + 1 : ) = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_,            &
                       0.0_rp_, 1.0_rp_, 2.0_rp_ /)
   A%val = (/ 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                     &
              1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                     &
              1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                     &
              1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                     &
              1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
   A%row = (/ 1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 5, 5,                     &
              6, 6, 6, 7, 7, 8, 8, 8, 8, 8, 8 /)
   A%col = (/ 1, 3, 5, 1, 2, 1, 2, 3, 4, 5, 6, 5, 6, 2, 6,                     &
              8, 10, 12, 8, 9, 8, 10, 11, 12, 13, 14 /)
   H%val = (/ 1.0_rp_, 2.0_rp_, 3.0_rp_, 4.0_rp_, 5.0_rp_, 6.0_rp_, 7.0_rp_,   &
              1.0_rp_, 2.0_rp_, 3.0_rp_, 4.0_rp_, 5.0_rp_, 6.0_rp_, 7.0_rp_ /)
   H%row = (/ 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14 /)
   H%col = (/ 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14 /)
!  SOL = 0.0_rp_
!  DO l = 1, a_ne
!    i = A%row( l )
!    j = A%col( l )
!    val = A%val( l )
!    SOL( n + i ) = SOL( n + i ) + val
!    SOL( j ) = SOL( j ) + val
!  END DO
!  DO l = 1, h_ne
!    i = H%row( l )
!    j = H%col( l )
!    val = H%val( l )
!    SOL( i ) = SOL( i ) + val
!    IF ( i /= j ) SOL( j ) = SOL( j ) + val
!  END DO
   CALL SBLS_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%get_norm_residual = .TRUE.
!  control%print_level = 2 ; control%out = 6 ; control%error = 6
   control%preconditioner = 2 ; control%factorization = 1
   control%min_diagonal = 1.0_rp_
   CALL SBLS_form_and_factorize( n, m, H, A, C, data, control, info )
   IF ( info%status == 0 )                                                     &
     CALL SBLS_solve( n, m, A, C, data, control, info, SOL )
!  ALLOCATE( SOL1( n + m ) )
!  SOL1 = SOL
!  WRITE( 6, "( ' solution ', /, ( 3ES24.16 ) )" ) SOL
!     WRITE( 25,"( ' solution ', /, ( 5ES24.16 ) )" ) SOL
   IF ( info%status == 0 ) THEN
     WRITE( 6, "( I5, I9, A9 )" )                                              &
       3, info%status, type_residual( info%norm_residual )
   ELSE
     WRITE( 6, "( I5, I9 )" ) 3, info%status
   END IF
   CALL SBLS_terminate( data, control, info )
   DEALLOCATE( H%val, H%row, H%col, H%type )
   DEALLOCATE( A%val, A%row, A%col, A%type )
   DEALLOCATE( SOL )

!  Forth problem

!40 CONTINUE
   IF ( .NOT. all_generic_tests ) GO TO 50
!  WRITE( 25, "( /, ' forth problem ', / )" )
   n = 14 ; m = 8 ; h_ne = 14 ; a_ne = 26
   ALLOCATE( SOL( n + m ) )
   ALLOCATE( H%val( h_ne ), H%row( h_ne ), H%col( h_ne ) )
   ALLOCATE( A%val( a_ne ), A%row( a_ne ), A%col( a_ne ) )
   IF ( ALLOCATED( H%type ) ) DEALLOCATE( H%type )
   CALL SMT_put( H%type, 'COORDINATE', smt_stat )
   IF ( ALLOCATED( A%type ) ) DEALLOCATE( A%type )
   CALL SMT_put( A%type, 'COORDINATE', smt_stat )
   H%ne = h_ne ; A%ne = a_ne
   SOL( : n ) = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_, 0.0_rp_, 2.0_rp_, 0.0_rp_,       &
                   2.0_rp_, 0.0_rp_, 2.0_rp_, 0.0_rp_, 0.0_rp_, 2.0_rp_,       &
                   0.0_rp_, 2.0_rp_ /)
   SOL( n + 1 : ) = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_,            &
                       0.0_rp_, 1.0_rp_, 2.0_rp_ /)
   A%val = (/ 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                     &
              1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                     &
              1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                     &
              1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                     &
              1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
   A%row = (/ 1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 5, 5,                     &
              6, 6, 6, 7, 7, 8, 8, 8, 8, 8, 8 /)
   A%col = (/ 1, 3, 5, 1, 2, 1, 2, 3, 4, 5, 6, 5, 6, 2, 6,                     &
              8, 10, 12, 8, 9, 8, 10, 11, 12, 13, 14 /)
   H%val = (/ 1.0_rp_, 2.0_rp_, 3.0_rp_, 4.0_rp_, 5.0_rp_, 6.0_rp_, 7.0_rp_,   &
              1.0_rp_, 2.0_rp_, 3.0_rp_, 4.0_rp_, 5.0_rp_, 6.0_rp_, 7.0_rp_ /)
   H%row = (/ 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14 /)
   H%col = (/ 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14 /)
   CALL SBLS_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%get_norm_residual = .TRUE.
!  control%print_level = 2 ; control%out = 6 ; control%error = 6
   control%preconditioner = 2 ; control%factorization = 3
   control%min_diagonal = 1.0_rp_
   CALL SBLS_form_and_factorize( n, m, H, A, C, data, control, info )
   IF ( info%status == 0 )                                                     &
     CALL SBLS_solve( n, m, A, C, data, control, info, SOL )
!  WRITE( 6, "( ' solution ', /, ( 3ES24.16 ) )" ) SOL
!  WRITE(6,*) ' diff ', MAXVAL( ABS( SOL - SOL1 ) )
!     WRITE( 25,"( ' solution ', /, ( 5ES24.16 ) )" ) SOL
   IF ( info%status == 0 ) THEN
     WRITE( 6, "( I5, I9, A9 )" )                                             &
       4, info%status, type_residual( info%norm_residual )
   ELSE
     WRITE( 6, "( I5, I9 )" ) 3, info%status
   END IF
   CALL SBLS_terminate( data, control, info )
   DEALLOCATE( H%val, H%row, H%col, H%type )
   DEALLOCATE( A%val, A%row, A%col, A%type )
   DEALLOCATE( SOL )
!  DEALLOCATE( SOL1 )

50 CONTINUE

!  check the status from SBLS_fredholm_alternative for the singular system
!  with H = diag( 1, 0 ), A = ( 1  0 ) and C = 0, in which x_2 does not
!  appear, and an inconsistent right-hand side. Only some solvers provide
!  the Fredholm alternative, and the others must report that it is
!  unavailable, rather than that the solve failed

   WRITE( 6, "( /, ' Fredholm alternative test ' )" )
   n = 2 ; m = 1 ; h_ne = 1 ; a_ne = 1
   ALLOCATE( SOL( n + m ) )
   ALLOCATE( H%val( h_ne ), H%row( h_ne ), H%col( h_ne ) )
   ALLOCATE( A%val( a_ne ), A%row( a_ne ), A%col( a_ne ) )
   IF ( ALLOCATED( H%type ) ) DEALLOCATE( H%type )
   CALL SMT_put( H%type, 'COORDINATE', smt_stat )
   IF ( ALLOCATED( A%type ) ) DEALLOCATE( A%type )
   CALL SMT_put( A%type, 'COORDINATE', smt_stat )
   H%ne = h_ne ; A%ne = a_ne
   H%val = (/ 1.0_rp_ /) ; H%row = (/ 1 /) ; H%col = (/ 1 /)
   A%val = (/ 1.0_rp_ /) ; A%row = (/ 1 /) ; A%col = (/ 1 /)
   SOL = 1.0_rp_
   CALL SBLS_initialize( data, control, info )
   CALL WHICH_sls( control )
   control%preconditioner = 2 ; control%factorization = 2
   CALL SBLS_form_and_factorize( n, m, H, A, C, data, control, info )
   IF ( info%status /= GALAHAD_ok ) THEN
     WRITE( 6, "( ' factorization status = ', I0, ', test skipped' )" )       &
       info%status
   ELSE
     CALL SBLS_fredholm_alternative( n, m, A, data%efactors, control, info,    &
                                     SOL )
     IF ( info%status == GALAHAD_ok .OR.                                       &
          info%status == GALAHAD_unavailable_option ) THEN
       WRITE( 6, "( ' status = ', I0 )" ) info%status
     ELSE
       WRITE( 6, "( ' SBLS_fredholm_alternative status = ', I0, ' FAILED' )" ) &
         info%status
       STOP 1
     END IF
   END IF
   CALL SBLS_terminate( data, control, info )
   DEALLOCATE( H%val, H%row, H%col, H%type )
   DEALLOCATE( A%val, A%row, A%col, A%type )
   DEALLOCATE( SOL )

   DEALLOCATE( C%val, C%row, C%col, C%type )

!  test H, A and C in every storage format

   CALL FORMAT_TESTS( )
   WRITE( 6, "( /, ' tests completed' )" )

   CONTAINS
     CHARACTER ( len = 8 ) FUNCTION type_residual( residual )
     REAL ( KIND = rp_ ) :: residual
     REAL, PARAMETER :: ten = 10.0_rp_
#ifdef REAL_32
     REAL, PARAMETER :: tiny = ten ** ( - 6 )
     REAL, PARAMETER :: small = ten ** ( - 3 )
     REAL, PARAMETER :: medium = ten ** ( - 2 )
#else
     REAL, PARAMETER :: tiny = ten ** ( - 12 )
     REAL, PARAMETER :: small = ten ** ( - 8 )
     REAL, PARAMETER :: medium = ten ** ( - 4 )
#endif
     REAL, PARAMETER :: large = 1.0_rp_
     IF ( ABS( residual ) < tiny ) THEN
       type_residual = '    tiny'
     ELSE IF ( ABS( residual ) < small ) THEN
       type_residual = '   small'
     ELSE IF ( ABS( residual ) < medium ) THEN
       type_residual = '  medium'
     ELSE IF ( ABS( residual ) < large ) THEN
       type_residual = '   large'
     ELSE
       type_residual = '    huge'
     END IF
     RETURN
     END FUNCTION type_residual

     SUBROUTINE WHICH_sls( control )
     TYPE ( SBLS_control_type ) :: control
#include "galahad_sls_defaults_ls.h"
     control%symmetric_linear_solver = symmetric_linear_solver
     control%definite_linear_solver = definite_linear_solver
     END SUBROUTINE WHICH_sls

!-*-*-*-*-*-*-   F O R M A T _ T E S T S   S U B R O U T I N E   -*-*-*-*-*-*-

     SUBROUTINE FORMAT_TESTS( )

!  Check that H, A and C may be given in any of the six storage formats
!  (co-ordinate, sparse by rows or columns, and dense by rows or columns,
!  with DENSE a synonym for DENSE_BY_ROWS), with the type strings in either
!  case (the types are set by QPT_put_H and QPT_put_A, which convert them
!  to upper case). The system

!    ( H  A^T ) ( x ) = ( b )
!    ( A  -C  ) ( y )   ( d )

!  with H = ( 4 1 0 / 1 3 1 / 0 1 2 ), A = ( 2 1 0 / 0 1 1 ) and
!  C = ( 1/2 1/4 / 1/4 1 ) is factorized and solved for each format, both
!  with the explicit augmented system (factorization = 2) and the Schur
!  complement (factorization = 1). The solutions must agree with that
!  found with the matrices in upper-case co-ordinate form

!  Local variables

     INTEGER ( KIND = ip_ ), PARAMETER :: n_f = 3, m_f = 2, nf = 6
     INTEGER ( KIND = ip_ ) :: ih, ia, fact, failures, stat
     REAL ( KIND = rp_ ) :: tol, err
     REAL ( KIND = rp_ ), DIMENSION( n_f + m_f ) :: SOL_f, SOL_ref
     REAL ( KIND = rp_ ), DIMENSION( n_f + m_f ), PARAMETER ::                 &
       rhs = (/ 1.0_rp_, - 2.0_rp_, 3.0_rp_, 0.5_rp_, - 1.0_rp_ /)
     INTEGER ( KIND = ip_ ), DIMENSION( 0 : nf ), PARAMETER ::                 &
       fmt_id = (/ 1, 1, 2, 3, 4, 4, 5 /)
     CHARACTER ( LEN = 17 ), DIMENSION( 0 : nf ), PARAMETER ::                 &
       types = (/ 'COORDINATE       ', 'coordinate       ',                    &
                  'Sparse_By_Rows   ', 'sparse_by_columns',                    &
                  'dense            ', 'Dense_By_Rows    ',                    &
                  'DENSE_BY_COLUMNS ' /)
     TYPE ( SMT_type ) :: H_f, A_f, C_f
     TYPE ( SBLS_data_type ), SAVE :: data_f
     TYPE ( SBLS_control_type ) :: control_f
     TYPE ( SBLS_inform_type ) :: info_f

     WRITE( 6, "( /, ' storage format tests', / )" )
     tol = EPSILON( 1.0_rp_ ) ** 0.5 ; failures = 0

!  loop over the factorizations, and the formats for H and C, and a
!  different one for A, the first being the reference

     DO fact = 1, 2
       DO ih = 0, nf
         IF ( ih == 0 ) THEN
           ia = 0
         ELSE
           ia = MOD( ih + 1, nf ) + 1
         END IF

!  H = ( 4 1 0 / 1 3 1 / 0 1 2 ), stored by its lower triangle

         CALL QPT_put_H( H_f%type, TRIM( types( ih ) ), inform = stat )
         IF ( stat /= 0 ) STOP 1
         H_f%m = n_f ; H_f%n = n_f
         SELECT CASE ( fmt_id( ih ) )
         CASE ( 1 )
           ALLOCATE( H_f%row( 5 ), H_f%col( 5 ), H_f%val( 5 ) )
           H_f%ne = 5
           H_f%row = (/ 1, 2, 2, 3, 3 /) ; H_f%col = (/ 1, 1, 2, 2, 3 /)
           H_f%val = (/ 4.0_rp_, 1.0_rp_, 3.0_rp_, 1.0_rp_, 2.0_rp_ /)
         CASE ( 2 )
           ALLOCATE( H_f%col( 5 ), H_f%ptr( n_f + 1 ), H_f%val( 5 ) )
           H_f%col = (/ 1, 1, 2, 2, 3 /) ; H_f%ptr = (/ 1, 2, 4, 6 /)
           H_f%val = (/ 4.0_rp_, 1.0_rp_, 3.0_rp_, 1.0_rp_, 2.0_rp_ /)
         CASE ( 3 )
           ALLOCATE( H_f%row( 5 ), H_f%ptr( n_f + 1 ), H_f%val( 5 ) )
           H_f%row = (/ 1, 2, 2, 3, 3 /) ; H_f%ptr = (/ 1, 3, 5, 6 /)
           H_f%val = (/ 4.0_rp_, 1.0_rp_, 3.0_rp_, 1.0_rp_, 2.0_rp_ /)
         CASE ( 4 )
           ALLOCATE( H_f%val( 6 ) )
           H_f%val = (/ 4.0_rp_, 1.0_rp_, 3.0_rp_, 0.0_rp_, 1.0_rp_, 2.0_rp_ /)
         CASE ( 5 )
           ALLOCATE( H_f%val( 6 ) )
           H_f%val = (/ 4.0_rp_, 1.0_rp_, 0.0_rp_, 3.0_rp_, 1.0_rp_, 2.0_rp_ /)
         END SELECT

!  A = ( 2 1 0 / 0 1 1 )

         CALL QPT_put_A( A_f%type, TRIM( types( ia ) ), inform = stat )
         IF ( stat /= 0 ) STOP 1
         A_f%m = m_f ; A_f%n = n_f
         SELECT CASE ( fmt_id( ia ) )
         CASE ( 1 )
           ALLOCATE( A_f%row( 4 ), A_f%col( 4 ), A_f%val( 4 ) )
           A_f%ne = 4
           A_f%row = (/ 1, 1, 2, 2 /) ; A_f%col = (/ 1, 2, 2, 3 /)
           A_f%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
         CASE ( 2 )
           ALLOCATE( A_f%col( 4 ), A_f%ptr( m_f + 1 ), A_f%val( 4 ) )
           A_f%col = (/ 1, 2, 2, 3 /) ; A_f%ptr = (/ 1, 3, 5 /)
           A_f%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
         CASE ( 3 )
           ALLOCATE( A_f%row( 4 ), A_f%ptr( n_f + 1 ), A_f%val( 4 ) )
           A_f%row = (/ 1, 1, 2, 2 /) ; A_f%ptr = (/ 1, 2, 4, 5 /)
           A_f%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
         CASE ( 4 )
           ALLOCATE( A_f%val( 6 ) )
           A_f%val = (/ 2.0_rp_, 1.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_, 1.0_rp_ /)
         CASE ( 5 )
           ALLOCATE( A_f%val( 6 ) )
           A_f%val = (/ 2.0_rp_, 0.0_rp_, 1.0_rp_, 1.0_rp_, 0.0_rp_, 1.0_rp_ /)
         END SELECT

!  C = ( 1/2 1/4 / 1/4 1 ), stored by its lower triangle

         CALL QPT_put_H( C_f%type, TRIM( types( ih ) ), inform = stat )
         IF ( stat /= 0 ) STOP 1
         C_f%m = m_f ; C_f%n = m_f
         SELECT CASE ( fmt_id( ih ) )
         CASE ( 1 )
           ALLOCATE( C_f%row( 3 ), C_f%col( 3 ), C_f%val( 3 ) )
           C_f%ne = 3
           C_f%row = (/ 1, 2, 2 /) ; C_f%col = (/ 1, 1, 2 /)
         CASE ( 2 )
           ALLOCATE( C_f%col( 3 ), C_f%ptr( m_f + 1 ), C_f%val( 3 ) )
           C_f%col = (/ 1, 1, 2 /) ; C_f%ptr = (/ 1, 2, 4 /)
         CASE ( 3 )
           ALLOCATE( C_f%row( 3 ), C_f%ptr( m_f + 1 ), C_f%val( 3 ) )
           C_f%row = (/ 1, 2, 2 /) ; C_f%ptr = (/ 1, 3, 4 /)
         CASE DEFAULT
           ALLOCATE( C_f%val( 3 ) )
         END SELECT
         C_f%val = (/ 0.5_rp_, 0.25_rp_, 1.0_rp_ /)

!  factorize and solve

         CALL SBLS_initialize( data_f, control_f, info_f )
         CALL WHICH_sls( control_f )
         control_f%preconditioner = 2 ; control_f%factorization = fact
         CALL SBLS_form_and_factorize( n_f, m_f, H_f, A_f, C_f, data_f,        &
                                       control_f, info_f )
         IF ( info_f%status == 0 ) THEN
           SOL_f = rhs
           CALL SBLS_solve( n_f, m_f, A_f, C_f, data_f, control_f, info_f,     &
                            SOL_f )
         END IF
         IF ( info_f%status /= 0 ) THEN
           WRITE( 6, "( ' factorization ', I0, ' H ', A, ' A ', A,             &
          &             ': status ', I0, ' FAILED' )" ) fact, types( ih ),     &
             types( ia ), info_f%status
           failures = failures + 1
         ELSE IF ( ih == 0 ) THEN
           SOL_ref = SOL_f
         ELSE
           err = MAXVAL( ABS( SOL_f - SOL_ref ) )                              &
                   / MAX( 1.0_rp_, MAXVAL( ABS( SOL_ref ) ) )
           IF ( err > tol ) THEN
             WRITE( 6, "( ' factorization ', I0, ' H ', A, ' A ', A,           &
            &             ': error ', ES8.1, ' FAILED' )" ) fact,              &
               types( ih ), types( ia ), err
             failures = failures + 1
           END IF
         END IF
         CALL SBLS_terminate( data_f, control_f, info_f )
         DEALLOCATE( H_f%type, A_f%type, C_f%type )
         IF ( ALLOCATED( H_f%row ) ) DEALLOCATE( H_f%row )
         IF ( ALLOCATED( H_f%col ) ) DEALLOCATE( H_f%col )
         IF ( ALLOCATED( H_f%ptr ) ) DEALLOCATE( H_f%ptr )
         IF ( ALLOCATED( H_f%val ) ) DEALLOCATE( H_f%val )
         IF ( ALLOCATED( A_f%row ) ) DEALLOCATE( A_f%row )
         IF ( ALLOCATED( A_f%col ) ) DEALLOCATE( A_f%col )
         IF ( ALLOCATED( A_f%ptr ) ) DEALLOCATE( A_f%ptr )
         IF ( ALLOCATED( A_f%val ) ) DEALLOCATE( A_f%val )
         IF ( ALLOCATED( C_f%row ) ) DEALLOCATE( C_f%row )
         IF ( ALLOCATED( C_f%col ) ) DEALLOCATE( C_f%col )
         IF ( ALLOCATED( C_f%ptr ) ) DEALLOCATE( C_f%ptr )
         IF ( ALLOCATED( C_f%val ) ) DEALLOCATE( C_f%val )
       END DO
     END DO
     IF ( failures > 0 ) THEN
       WRITE( 6, "( ' storage format tests: ', I0, ' FAILED' )" ) failures
       STOP 1
     END IF
     WRITE( 6, "( ' storage format tests: all solutions agree' )" )

!  End of subroutine FORMAT_TESTS

     END SUBROUTINE FORMAT_TESTS

   END PROGRAM GALAHAD_SBLS_EXAMPLE


