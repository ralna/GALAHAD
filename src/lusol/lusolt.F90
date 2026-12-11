! THIS VERSION: GALAHAD 5.6 - 2026-12-10 AT 11:11 GMT.

#include "galahad_modules.h"

!  Tests for GALAHAD_LUSOL

   PROGRAM GALAHAD_LUSOL_TEST_PROGRAM
   USE GALAHAD_KINDS_precision, ONLY: ip_, rp_
   USE GALAHAD_SYMBOLS, ONLY: GALAHAD_ok, GALAHAD_error_restrictions,          &
         GALAHAD_error_call_order, GALAHAD_error_real_ws,                      &
         GALAHAD_error_unknown_storage, GALAHAD_unavailable_option
   USE GALAHAD_SMT_precision, ONLY: SMT_put
   USE GALAHAD_LUSOL_precision, ONLY: LUSOL_initialize, LUSOL_read_specfile,   &
         LUSOL_factorize, LUSOL_solve, LUSOL_enquire, LUSOL_replace_column,    &
         LUSOL_terminate, SMT_type, LUSOL_control_type, LUSOL_inform_type,     &
         LUSOL_data_type
   IMPLICIT NONE ( TYPE, EXTERNAL )
   TYPE ( SMT_type ) :: matrix
   TYPE ( LUSOL_data_type ) :: data
   TYPE ( LUSOL_control_type ) :: control
   TYPE ( LUSOL_inform_type ) :: inform
   INTEGER ( KIND = ip_ ) :: i, j, l, type, s, pc
   INTEGER ( KIND = ip_ ), PARAMETER :: spec = 23
   REAL ( KIND = rp_ ) :: res, tol, d
   REAL ( KIND = rp_ ), PARAMETER :: zero = 0.0_rp_, one = 1.0_rp_
   REAL ( KIND = rp_ ), PARAMETER :: two = 2.0_rp_, half = 0.5_rp_
   REAL ( KIND = rp_ ), PARAMETER :: epsmch = EPSILON( one )

!  a 4 by 3 matrix of rank 2, whose rows 3 and 4 are row1 + row2 and
!  2 row1, stored by columns as a dense array

   INTEGER ( KIND = ip_ ), PARAMETER :: mr = 4, nr = 3
   REAL ( KIND = rp_ ), DIMENSION( mr, nr ) :: AR = RESHAPE(                   &
     (/ 1.0_rp_, 0.0_rp_, 1.0_rp_, 2.0_rp_, 2.0_rp_, 1.0_rp_, 3.0_rp_,         &
        4.0_rp_, 0.0_rp_, 1.0_rp_, 1.0_rp_, 0.0_rp_ /), (/ mr, nr /) )
   REAL ( KIND = rp_ ) :: BR( mr ), XR( nr ), CR( nr ), YR( mr )
   INTEGER ( KIND = ip_ ) :: ROWSR( mr ), COLSR( nr ), MARK( mr )

!  a nonsingular 3 by 3 matrix

   INTEGER ( KIND = ip_ ), PARAMETER :: n3 = 3
   REAL ( KIND = rp_ ), DIMENSION( n3, n3 ) :: A3 = RESHAPE(                   &
     (/ 4.0_rp_, 1.0_rp_, 0.0_rp_, 1.0_rp_, 3.0_rp_, 1.0_rp_, 0.0_rp_,         &
        1.0_rp_, 2.0_rp_ /), (/ n3, n3 /) )
   REAL ( KIND = rp_ ) :: B3( n3 ), X3( n3 ), C3( n3 ), A3N( n3, n3 )
   REAL ( KIND = rp_ ) :: B2( 2 ), X2( 2 )

   tol = epsmch ** 0.5_rp_

!  =========================================================================
!  a rectangular, rank-deficient matrix in each storage scheme and with
!  partial, rook and complete pivoting. The coordinate version has a
!  duplicate and an out-of-range entry
!  =========================================================================

   DO type = 1, 3
     matrix%m = mr ; matrix%n = nr
     SELECT CASE( type )
     CASE ( 1 )
       CALL SMT_put( matrix%type, 'COORDINATE', s )
       matrix%ne = 11
       ALLOCATE( matrix%val( 11 ), matrix%row( 11 ), matrix%col( 11 ) )
       l = 0
       DO j = 1, nr
         DO i = 1, mr
           IF ( AR( i, j ) /= zero ) THEN
             l = l + 1
             matrix%row( l ) = i ; matrix%col( l ) = j
             matrix%val( l ) = AR( i, j )
           END IF
         END DO
       END DO
       matrix%val( 1 ) = half * AR( 1, 1 )
       matrix%row( 10 ) = 1 ; matrix%col( 10 ) = 1
       matrix%val( 10 ) = half * AR( 1, 1 )
       matrix%row( 11 ) = mr + 1 ; matrix%col( 11 ) = 1
       matrix%val( 11 ) = one
     CASE ( 2 )
       CALL SMT_put( matrix%type, 'SPARSE_BY_ROWS', s )
       ALLOCATE( matrix%val( 9 ), matrix%ptr( mr + 1 ), matrix%col( 9 ) )
       l = 0
       matrix%ptr( 1 ) = 1
       DO i = 1, mr
         DO j = 1, nr
           IF ( AR( i, j ) /= zero ) THEN
             l = l + 1
             matrix%col( l ) = j ; matrix%val( l ) = AR( i, j )
           END IF
         END DO
         matrix%ptr( i + 1 ) = l + 1
       END DO
     CASE ( 3 )
       CALL SMT_put( matrix%type, 'DENSE', s )
       ALLOCATE( matrix%val( mr * nr ) )
       matrix%val = RESHAPE( TRANSPOSE( AR ), (/ mr * nr /) )
     END SELECT

     DO pc = 1, 3
       WRITE( 6, "( ' storage ', I0, ' pivot_control ', I0 )",                 &
              advance = 'no' ) type, pc
       CALL LUSOL_initialize( data, control, inform )
       control%error = - 1 ; control%out = - 1 ; control%print_level = - 1
       control%pivot_control = pc

!  factorize, and check the rank, duplicates and out-of-range entries

       CALL LUSOL_factorize( matrix, data, control, inform )
       IF ( inform%status /= GALAHAD_ok .OR. inform%rank /= 2 ) THEN
         WRITE( 6, "( /, ' factorize status = ', I0, ', rank = ', I0,          &
        &             ' FAILED' )" ) inform%status, inform%rank
         STOP 1
       END IF
       IF ( type == 1 .AND. ( inform%duplicates /= 1 .OR.                      &
                              inform%out_of_range /= 1 ) ) THEN
         WRITE( 6, "( /, ' duplicates = ', I0, ', out_of_range = ', I0,        &
        &             ' FAILED' )" ) inform%duplicates, inform%out_of_range
         STOP 1
       END IF

!  the first two rows and columns reported must be independent, and ROWS
!  and COLS must be permutations

       CALL LUSOL_enquire( data, inform, ROWSR, COLSR )
       MARK = 0
       DO i = 1, mr
         IF ( ROWSR( i ) >= 1 .AND. ROWSR( i ) <= mr )                         &
           MARK( ROWSR( i ) ) = MARK( ROWSR( i ) ) + 1
       END DO
       IF ( inform%status /= GALAHAD_ok .OR. inform%rank /= 2 .OR.             &
            ANY( MARK /= 1 ) ) THEN
         WRITE( 6, "( /, ' enquire status = ', I0, ', rank = ', I0,            &
        &             ', rows ', 4( 1X, I0 ), ' FAILED' )" )                   &
           inform%status, inform%rank, ROWSR
         STOP 1
       END IF
       MARK = 0
       DO j = 1, nr
         IF ( COLSR( j ) >= 1 .AND. COLSR( j ) <= nr )                         &
           MARK( COLSR( j ) ) = MARK( COLSR( j ) ) + 1
       END DO
       IF ( ANY( MARK( : nr ) /= 1 ) .OR.                                      &
            ABS( AR( ROWSR( 1 ), COLSR( 1 ) ) * AR( ROWSR( 2 ), COLSR( 2 ) )   &
                 - AR( ROWSR( 1 ), COLSR( 2 ) ) * AR( ROWSR( 2 ), COLSR( 1 ) ) &
               ) <= tol ) THEN
         WRITE( 6, "( /, ' rows ', 4( 1X, I0 ), ', cols ', 3( 1X, I0 ),        &
        &             ' FAILED' )" ) ROWSR, COLSR
         STOP 1
       END IF

!  solve the consistent system A x = b, with b = A (1,1,1)

       BR = MATMUL( AR, (/ one, one, one /) )
       CALL LUSOL_solve( BR, XR, data, control, inform, .FALSE. )
       res = MAXVAL( ABS( MATMUL( AR, XR ) - BR ) )
       IF ( inform%status /= GALAHAD_ok .OR. res > tol ) THEN
         WRITE( 6, "( /, ' solve status = ', I0, ', residual = ', ES9.2,       &
        &             ' FAILED' )" ) inform%status, res
         STOP 1
       END IF

!  solve the consistent system A^T y = c, with c = A^T (1,0,0,1)

       CR = MATMUL( (/ one, zero, zero, one /), AR )
       CALL LUSOL_solve( CR, YR, data, control, inform, .TRUE. )
       res = MAXVAL( ABS( MATMUL( YR, AR ) - CR ) )
       IF ( inform%status /= GALAHAD_ok .OR. res > tol ) THEN
         WRITE( 6, "( /, ' transpose solve status = ', I0, ', residual = ',    &
        &             ES9.2, ' FAILED' )" ) inform%status, res
         STOP 1
       END IF
       CALL LUSOL_terminate( data, control, inform )
       WRITE( 6, "( ' ok' )" )
     END DO
     SELECT CASE( type )
     CASE ( 1 )
       DEALLOCATE( matrix%val, matrix%row, matrix%col )
     CASE ( 2 )
       DEALLOCATE( matrix%val, matrix%ptr, matrix%col )
     CASE ( 3 )
       DEALLOCATE( matrix%val )
     END SELECT
   END DO

!  =========================================================================
!  an incompatible system A x = b is reported by lusol_info = 1 and a
!  positive residual
!  =========================================================================

   WRITE( 6, "( ' incompatible system' )", advance = 'no' )
   matrix%m = mr ; matrix%n = nr
   CALL SMT_put( matrix%type, 'DENSE', s )
   ALLOCATE( matrix%val( mr * nr ) )
   matrix%val = RESHAPE( TRANSPOSE( AR ), (/ mr * nr /) )
   CALL LUSOL_initialize( data, control, inform )
   control%error = - 1 ; control%out = - 1 ; control%print_level = - 1
   CALL LUSOL_factorize( matrix, data, control, inform )
   BR = (/ one, zero, zero, zero /)
   CALL LUSOL_solve( BR, XR, data, control, inform, .FALSE. )
   IF ( inform%status /= GALAHAD_ok .OR. inform%lusol_info /= 1 .OR.           &
        inform%resid <= zero ) THEN
     WRITE( 6, "( /, ' incompatible solve status = ', I0, ', info = ',         &
    &             I0, ' FAILED' )" ) inform%status, inform%lusol_info
     STOP 1
   END IF

!  threshold diagonal pivoting is unavailable

   control%pivot_control = 5
   CALL LUSOL_factorize( matrix, data, control, inform )
   IF ( inform%status /= GALAHAD_unavailable_option ) THEN
     WRITE( 6, "( /, ' diagonal pivoting status = ', I0, ' FAILED' )" )        &
       inform%status
     STOP 1
   END IF

!  the factors are not available after a failed factorization

   CALL LUSOL_solve( BR, XR, data, control, inform, .FALSE. )
   IF ( inform%status /= GALAHAD_error_call_order ) THEN
     WRITE( 6, "( /, ' solve without factors status = ', I0, ' FAILED' )" )    &
       inform%status
     STOP 1
   END IF

!  nor if they were not kept

   control%pivot_control = 1
   control%keep_lu = .FALSE.
   CALL LUSOL_factorize( matrix, data, control, inform )
   IF ( inform%status /= GALAHAD_ok .OR. inform%rank /= 2 ) THEN
     WRITE( 6, "( /, ' keep_lu false status = ', I0, ', rank = ', I0,          &
    &             ' FAILED' )" ) inform%status, inform%rank
     STOP 1
   END IF
   CALL LUSOL_solve( BR, XR, data, control, inform, .FALSE. )
   IF ( inform%status /= GALAHAD_error_call_order ) THEN
     WRITE( 6, "( /, ' solve with discarded factors status = ', I0,            &
    &             ' FAILED' )" ) inform%status
     STOP 1
   END IF
   CALL LUSOL_terminate( data, control, inform )
   DEALLOCATE( matrix%val )
   WRITE( 6, "( ' ok' )" )

!  =========================================================================
!  a pivot that lies within the computed rank, but that is flagged as
!  singular, is treated as zero in the solves. A = diag( 1, d ), where d
!  lies between the zero tolerance small and the singularity tolerance u_tol1.
!  Also check the relative tolerance used to judge incompatibility
!  =========================================================================

   WRITE( 6, "( ' zero pivot within the rank' )", advance = 'no' )
   d = epsmch ** 0.735_rp_
   matrix%m = 2 ; matrix%n = 2 ; matrix%ne = 2
   CALL SMT_put( matrix%type, 'COORDINATE', s )
   ALLOCATE( matrix%val( 2 ), matrix%row( 2 ), matrix%col( 2 ) )
   matrix%row = (/ 1, 2 /) ; matrix%col = (/ 1, 2 /)
   matrix%val = (/ one, d /)
   CALL LUSOL_initialize( data, control, inform )
   control%error = - 1 ; control%out = - 1 ; control%print_level = - 1
   IF ( .NOT. ( d > control%small .AND. d < control%u_tol1 ) ) THEN
     WRITE( 6, "( /, ' test value d = ', ES9.2, ' not in range FAILED' )" ) d
     STOP 1
   END IF
   CALL LUSOL_factorize( matrix, data, control, inform )
   IF ( inform%status /= GALAHAD_ok .OR. inform%rank /= 1 .OR.                 &
        inform%nrank /= 2 ) THEN
     WRITE( 6, "( /, ' factorize status = ', I0, ', rank = ', I0,              &
    &             ', nrank = ', I0, ' FAILED' )" )                             &
       inform%status, inform%rank, inform%nrank
     STOP 1
   END IF

!  b = ( 1, 1 ): x = ( 1, 0 ), and the second equation is ignored

   DO i = 1, 2
     B2 = (/ one, one /)
     CALL LUSOL_solve( B2, X2, data, control, inform, i == 2 )
     IF ( inform%status /= GALAHAD_ok .OR. ABS( X2( 1 ) - one ) > tol .OR.     &
          X2( 2 ) /= zero .OR. inform%lusol_info /= 1 .OR.                     &
          ABS( inform%resid - one ) > tol ) THEN
       WRITE( 6, "( /, ' solve ', I0, ' status = ', I0, ', x = ', 2ES9.2,      &
      &             ', info = ', I0, ', resid = ', ES9.2, ' FAILED' )" )       &
         i, inform%status, X2, inform%lusol_info, inform%resid
       STOP 1
     END IF

!  b = ( 1, 0 ): x = ( 1, 0 ), and the system is compatible

     B2 = (/ one, zero /)
     CALL LUSOL_solve( B2, X2, data, control, inform, i == 2 )
     IF ( inform%status /= GALAHAD_ok .OR. ABS( X2( 1 ) - one ) > tol .OR.     &
          X2( 2 ) /= zero .OR. inform%lusol_info /= 0 .OR.                     &
          inform%resid /= zero ) THEN
       WRITE( 6, "( /, ' solve ', I0, ' status = ', I0, ', x = ', 2ES9.2,      &
      &             ', info = ', I0, ', resid = ', ES9.2, ' FAILED' )" )       &
         i, inform%status, X2, inform%lusol_info, inform%resid
       STOP 1
     END IF

!  b = ( 1, e ), with e = epsmch ** 0.65 between the zero tolerance small
!  and incompatibility_tolerance, as might arise from rounding errors: the
!  residual e is positive, but small relative to ||b||_1 + amax ||x||_1, so
!  the system is judged to be compatible

     B2 = (/ one, epsmch ** 0.65_rp_ /)
     IF ( .NOT. ( B2( 2 ) > control%small .AND.                                &
                  B2( 2 ) < control%incompatibility_tolerance ) ) THEN
       WRITE( 6, "( /, ' test value e = ', ES9.2, ' not in range',             &
      &             ' FAILED' )" ) B2( 2 )
       STOP 1
     END IF
     CALL LUSOL_solve( B2, X2, data, control, inform, i == 2 )
     IF ( inform%status /= GALAHAD_ok .OR. ABS( X2( 1 ) - one ) > tol .OR.     &
          X2( 2 ) /= zero .OR. inform%lusol_info /= 0 .OR.                     &
          inform%resid <= zero ) THEN
       WRITE( 6, "( /, ' solve ', I0, ' status = ', I0, ', x = ', 2ES9.2,      &
      &             ', info = ', I0, ', resid = ', ES9.2, ' FAILED' )" )       &
         i, inform%status, X2, inform%lusol_info, inform%resid
       STOP 1
     END IF

!  b = ( 1, 3 * incompatibility_tolerance ): the residual exceeds
!  incompatibility_tolerance * ( ||b||_1 + amax ||x||_1 ), roughly twice
!  incompatibility_tolerance, so the system is judged to be incompatible

     B2 = (/ one, 3.0_rp_ * control%incompatibility_tolerance /)
     CALL LUSOL_solve( B2, X2, data, control, inform, i == 2 )
     IF ( inform%status /= GALAHAD_ok .OR. ABS( X2( 1 ) - one ) > tol .OR.     &
          X2( 2 ) /= zero .OR. inform%lusol_info /= 1 ) THEN
       WRITE( 6, "( /, ' solve ', I0, ' status = ', I0, ', x = ', 2ES9.2,      &
      &             ', info = ', I0, ', resid = ', ES9.2, ' FAILED' )" )       &
         i, inform%status, X2, inform%lusol_info, inform%resid
       STOP 1
     END IF
   END DO
   CALL LUSOL_terminate( data, control, inform )
   DEALLOCATE( matrix%val, matrix%row, matrix%col )
   WRITE( 6, "( ' ok' )" )

!  =========================================================================
!  replace a column of a nonsingular 3 by 3 matrix, first by a column that
!  keeps it nonsingular, and then by one that makes it singular
!  =========================================================================

   WRITE( 6, "( ' replace column' )", advance = 'no' )
   matrix%m = n3 ; matrix%n = n3
   CALL SMT_put( matrix%type, 'DENSE', s )
   ALLOCATE( matrix%val( n3 * n3 ) )
   matrix%val = RESHAPE( TRANSPOSE( A3 ), (/ n3 * n3 /) )
   CALL LUSOL_initialize( data, control, inform )
   control%error = - 1 ; control%out = - 1 ; control%print_level = - 1
   CALL LUSOL_factorize( matrix, data, control, inform )
   IF ( inform%status /= GALAHAD_ok .OR. inform%rank /= n3 ) THEN
     WRITE( 6, "( /, ' factorize status = ', I0, ', rank = ', I0,              &
    &             ' FAILED' )" ) inform%status, inform%rank
     STOP 1
   END IF

!  replace column 2 by ( 1, 0, 5 )

   A3N = A3
   A3N( :, 2 ) = (/ one, zero, 5.0_rp_ /)
   C3 = A3N( :, 2 )
   CALL LUSOL_replace_column( 2_ip_, C3, data, control, inform )
   IF ( inform%status /= GALAHAD_ok .OR. inform%rank /= n3 .OR.                &
        inform%n_updates /= 1 ) THEN
     WRITE( 6, "( /, ' replace status = ', I0, ', rank = ', I0,                &
    &             ', updates = ', I0, ' FAILED' )" )                           &
       inform%status, inform%rank, inform%n_updates
     STOP 1
   END IF
   B3 = MATMUL( A3N, (/ one, two, - one /) )
   CALL LUSOL_solve( B3, X3, data, control, inform, .FALSE. )
   res = MAXVAL( ABS( MATMUL( A3N, X3 ) - B3 ) )
   IF ( inform%status /= GALAHAD_ok .OR. res > tol ) THEN
     WRITE( 6, "( /, ' solve status = ', I0, ', residual = ', ES9.2,           &
    &             ' FAILED' )" ) inform%status, res
     STOP 1
   END IF
   CALL LUSOL_solve( B3, X3, data, control, inform, .TRUE. )
   res = MAXVAL( ABS( MATMUL( X3, A3N ) - B3 ) )
   IF ( inform%status /= GALAHAD_ok .OR. res > tol ) THEN
     WRITE( 6, "( /, ' transpose solve status = ', I0, ', residual = ',        &
    &             ES9.2, ' FAILED' )" ) inform%status, res
     STOP 1
   END IF

!  replace column 3 by column 1, so that A has rank 2

   A3N( :, 3 ) = A3N( :, 1 )
   C3 = A3N( :, 3 )
   CALL LUSOL_replace_column( 3_ip_, C3, data, control, inform )
   IF ( inform%status /= GALAHAD_ok .OR. inform%rank /= 2 ) THEN
     WRITE( 6, "( /, ' singular replace status = ', I0, ', rank = ', I0,       &
    &             ' FAILED' )" ) inform%status, inform%rank
     STOP 1
   END IF
   B3 = MATMUL( A3N, (/ one, two, zero /) )
   CALL LUSOL_solve( B3, X3, data, control, inform, .FALSE. )
   res = MAXVAL( ABS( MATMUL( A3N, X3 ) - B3 ) )
   IF ( inform%status /= GALAHAD_ok .OR. res > tol ) THEN
     WRITE( 6, "( /, ' singular solve status = ', I0, ', residual = ',         &
    &             ES9.2, ' FAILED' )" ) inform%status, res
     STOP 1
   END IF

!  an out-of-range column index is rejected

   CALL LUSOL_replace_column( 4_ip_, C3, data, control, inform )
   IF ( inform%status /= GALAHAD_error_restrictions ) THEN
     WRITE( 6, "( /, ' replace column 4 status = ', I0, ' FAILED' )" )         &
       inform%status
     STOP 1
   END IF
   CALL LUSOL_terminate( data, control, inform )
   DEALLOCATE( matrix%val )
   WRITE( 6, "( ' ok' )" )

!  =========================================================================
!  threshold symmetric pivoting for a symmetric positive-definite matrix
!  =========================================================================

   WRITE( 6, "( ' symmetric pivoting' )", advance = 'no' )
   matrix%m = n3 ; matrix%n = n3
   ALLOCATE( matrix%val( n3 * n3 ) )
   matrix%val = RESHAPE( TRANSPOSE( A3 ), (/ n3 * n3 /) )
   CALL LUSOL_initialize( data, control, inform )
   control%error = - 1 ; control%out = - 1 ; control%print_level = - 1
   control%pivot_control = 4
   CALL LUSOL_factorize( matrix, data, control, inform )
   B3 = MATMUL( A3, (/ one, two, - one /) )
   CALL LUSOL_solve( B3, X3, data, control, inform, .FALSE. )
   res = MAXVAL( ABS( MATMUL( A3, X3 ) - B3 ) )
   IF ( inform%status /= GALAHAD_ok .OR. inform%rank /= n3 .OR.                &
        res > tol ) THEN
     WRITE( 6, "( /, ' status = ', I0, ', rank = ', I0, ', residual = ',       &
    &             ES9.2, ' FAILED' )" ) inform%status, inform%rank, res
     STOP 1
   END IF
   CALL LUSOL_terminate( data, control, inform )
   DEALLOCATE( matrix%val )
   WRITE( 6, "( ' ok' )" )

!  =========================================================================
!  a dense 30 by 30 matrix, with initial arrays of the minimum size, and
!  then with a maximum size that is too small
!  =========================================================================

   WRITE( 6, "( ' array sizes' )", advance = 'no' )
   matrix%m = 30 ; matrix%n = 30
   ALLOCATE( matrix%val( 900 ) )
   l = 0
   DO i = 1, 30
     DO j = 1, 30
       l = l + 1
       IF ( i == j ) THEN
         matrix%val( l ) = 31.0_rp_
       ELSE
         matrix%val( l ) = one / REAL( i + j, KIND = rp_ )
       END IF
     END DO
   END DO
   CALL LUSOL_initialize( data, control, inform )
   control%error = - 1 ; control%out = - 1 ; control%print_level = - 1
   control%initial_fill_in_factor = 1
   control%min_factor_size = 1
   CALL LUSOL_factorize( matrix, data, control, inform )
   IF ( inform%status /= GALAHAD_ok .OR. inform%rank /= 30 .OR.                &
        inform%factor_size < 1020 ) THEN
     WRITE( 6, "( /, ' small arrays status = ', I0, ', rank = ', I0,           &
    &             ', size = ', I0, ' FAILED' )" )                              &
       inform%status, inform%rank, inform%factor_size
     STOP 1
   END IF
   control%space_critical = .TRUE.
   control%max_factor_size = 1000
   CALL LUSOL_factorize( matrix, data, control, inform )
   IF ( inform%status /= GALAHAD_error_real_ws ) THEN
     WRITE( 6, "( /, ' maximum size status = ', I0, ' FAILED' )" )             &
       inform%status
     STOP 1
   END IF

!  a maximum size smaller than the number of entries

   control%max_factor_size = 500
   CALL LUSOL_factorize( matrix, data, control, inform )
   IF ( inform%status /= GALAHAD_error_real_ws ) THEN
     WRITE( 6, "( /, ' too small maximum size status = ', I0, ' FAILED' )" )   &
       inform%status
     STOP 1
   END IF
   CALL LUSOL_terminate( data, control, inform )
   DEALLOCATE( matrix%val )
   WRITE( 6, "( ' ok' )" )

!  =========================================================================
!  input errors, and the specification file
!  =========================================================================

   WRITE( 6, "( ' input errors' )", advance = 'no' )
   CALL LUSOL_initialize( data, control, inform )
   control%error = - 1 ; control%out = - 1 ; control%print_level = - 1
   matrix%m = 0 ; matrix%n = 3
   CALL LUSOL_factorize( matrix, data, control, inform )
   IF ( inform%status /= GALAHAD_error_restrictions ) THEN
     WRITE( 6, "( /, ' m = 0 status = ', I0, ' FAILED' )" ) inform%status
     STOP 1
   END IF
   matrix%m = 3
   CALL SMT_put( matrix%type, 'DIAGONAL', s )
   CALL LUSOL_factorize( matrix, data, control, inform )
   IF ( inform%status /= GALAHAD_error_unknown_storage ) THEN
     WRITE( 6, "( /, ' unknown storage status = ', I0, ' FAILED' )" )          &
       inform%status
     STOP 1
   END IF
   CALL LUSOL_terminate( data, control, inform )

   OPEN( spec, STATUS = 'SCRATCH' )
   WRITE( spec, "( 'BEGIN LUSOL SPECIFICATIONS' )" )
   WRITE( spec, "( '  pivot-control  3' )" )
   WRITE( spec, "( '  maximum-multiplier-in-factorization  5.0' )" )
   WRITE( spec, "( '  relative-incompatibility-tolerance  1.0E-3' )" )
   WRITE( spec, "( '  keep-factors  NO' )" )
   WRITE( spec, "( 'END LUSOL SPECIFICATIONS' )" )
   REWIND( spec )
   CALL LUSOL_read_specfile( control, spec )
   CLOSE( spec )
   IF ( control%pivot_control /= 3 .OR. control%l_tol1 /= 5.0_rp_ .OR.         &
        ABS( control%incompatibility_tolerance - 0.001_rp_ ) > tol .OR.        &
        control%keep_lu ) THEN
     WRITE( 6, "( /, ' specfile FAILED' )" )
     STOP 1
   END IF
   DEALLOCATE( matrix%type )
   WRITE( 6, "( ' ok' )" )
   STOP
   END PROGRAM GALAHAD_LUSOL_TEST_PROGRAM
