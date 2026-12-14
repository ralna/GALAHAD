! THIS VERSION: GALAHAD 5.6 - 2026-12-13 AT 15:56 GMT.
#include "galahad_modules.h"
   PROGRAM GALAHAD_ULS_TEST_PROGRAM
   USE GALAHAD_KINDS_precision
   USE GALAHAD_SYMBOLS
   USE GALAHAD_ULS_precision
   IMPLICIT NONE
   TYPE ( SMT_type ) :: matrix
   TYPE ( ULS_data_type ) :: data
   TYPE ( ULS_control_type ) control
   TYPE ( ULS_inform_type ) :: inform
   INTEGER ( KIND = ip_ ) :: i, j, l, ordering, solver, type, s, pc
   LOGICAL :: alternative
   INTEGER ( KIND = ip_ ), PARAMETER :: n = 5, ne  = 7
   INTEGER ( KIND = ip_ ) :: ORDER( n )
   REAL ( KIND = rp_ ) :: B( n ), X( n ), B3( 3 ), X3( 3 )
   REAL ( KIND = rp_ ) :: res, tol
!  REAL ( KIND = rp_ ) :: B2( n, 2 ), X2( n, 2 )
   INTEGER ( KIND = ip_ ) :: ROWS( n ), COLS( n )

!  a 4 by 3 matrix of rank 2, whose rows 3 and 4 are row1 + row2 and
!  2 row1, stored by columns as a dense array, with x = (1,1,1) and
!  y = (1,0,0,1)

   INTEGER ( KIND = ip_ ), PARAMETER :: mr = 4, nr = 3
   REAL ( KIND = rp_ ), DIMENSION( mr, nr ) :: AR = RESHAPE(                   &
     (/ 1.0_rp_, 0.0_rp_, 1.0_rp_, 2.0_rp_, 2.0_rp_, 1.0_rp_, 3.0_rp_,         &
        4.0_rp_, 0.0_rp_, 1.0_rp_, 1.0_rp_, 0.0_rp_ /), (/ mr, nr /) )
   REAL ( KIND = rp_ ) :: BR( mr ), XR( nr ), CR( nr ), YR( mr )
   INTEGER ( KIND = ip_ ) :: ROWSR( mr ), COLSR( nr ), MARK( mr )
   INTEGER ( KIND = ip_ ), DIMENSION( ne ) :: row = (/ 1, 2, 2, 3, 3, 4, 5 /)
   INTEGER ( KIND = ip_ ), DIMENSION( ne ) :: col = (/ 1, 1, 5, 2, 3, 3, 4 /)
   INTEGER ( KIND = ip_ ), DIMENSION( n + 1 ) :: ptr = (/ 1, 2, 4, 6, 7, 8 /)
   REAL ( KIND = rp_ ), DIMENSION( ne ) ::                                     &
     val = (/ 2.0_rp_, 3.0_rp_, 6.0_rp_, 4.0_rp_, 1.0_rp_, 5.0_rp_, 1.0_rp_ /)
   REAL ( KIND = rp_ ), DIMENSION( n * n ) ::                                  &
     dense = (/ 2.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_,                   &
                3.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_, 6.0_rp_,                   &
                0.0_rp_, 4.0_rp_, 1.0_rp_, 0.0_rp_, 0.0_rp_,                   &
                0.0_rp_, 0.0_rp_, 5.0_rp_, 0.0_rp_, 0.0_rp_,                   &
                0.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_, 0.0_rp_ /)
   REAL ( KIND = rp_ ), DIMENSION( n ) ::                                      &
     rhs = (/ 2.0_rp_,  33.0_rp_,  11.0_rp_,  15.0_rp_,  4.0_rp_ /)
   REAL ( KIND = rp_ ), DIMENSION( n ) ::                                      &
     rhst = (/ 8.0_rp_,  12.0_rp_,  23.0_rp_,  5.0_rp_,  12.0_rp_ /)
   REAL ( KIND = rp_ ), DIMENSION( n ) ::                                      &
     SOL = (/ 1.0_rp_,  2.0_rp_,  3.0_rp_,  4.0_rp_,  5.0_rp_ /)

! Choose optional ordering
   DO i = 1, n
     ORDER( i ) = n - i + 1
   END DO

! Read matrix order and number of entries
!  DO type = 1, 1
!  DO type = 2, 2
   DO type = 1, 3
! Allocate arrays of appropriate sizes
     SELECT CASE( type )
     CASE ( 1 )
       write(6,"( ' coordinate storage ' )" )
       CALL SMT_put( matrix%type, 'COORDINATE', s )
       ALLOCATE( matrix%val( ne ), matrix%row( ne ), matrix%col( ne ) )
     CASE ( 2 )
       write(6,"( ' sparse by rows storage ' )" )
       ALLOCATE( matrix%val( ne ), matrix%ptr( n + 1 ), matrix%col( ne ) )
       CALL SMT_put( matrix%type, 'SPARSE_BY_ROWS', s )
     CASE ( 3 )
       write(6,"( ' dense storage ' )" )
       ALLOCATE( matrix%val( n * n ) )
       CALL SMT_put( matrix%type, 'DENSE', s )
     END SELECT
     matrix%m = n ; matrix%n = n
     DO ordering = 1, 3
!    DO ordering = 1, 1
       IF ( ordering == 1 ) THEN
         write(6,"( '  default ordering' )" )
       ELSE IF ( ordering == 2 ) THEN
         write(6,"( '  computed ordering' )" )
       ELSE
         write(6,"( '  provided ordering' )" )
       END IF
       WRITE( 6,"( '   solver  1 RHS 1 refine 1 RHST 1 refine')")
!      DO solver = 1, 1
       DO solver = 1, 5
! assign the matrix and right-hand side
         SELECT CASE( type )
         CASE ( 1 )
           matrix%ne = ne
           matrix%row = row
           matrix%col = col
           matrix%val = val
         CASE ( 2 )
           matrix%col = col
           matrix%val = val
           matrix%ptr = ptr
         CASE ( 3 )
           matrix%val = dense
         END SELECT
         B = rhs
! Initialize the structures
         IF ( solver == 1 ) THEN
           WRITE( 6, "( '     gls  ' )", advance = 'no' )
           CALL ULS_initialize( 'gls ', data, control, inform )
         ELSE IF ( solver == 2 ) THEN
           WRITE( 6, "( '     ma48 ' )", advance = 'no' )
           CALL ULS_initialize( 'ma48', data, control, inform )
         ELSE IF ( solver == 3 ) THEN
           WRITE( 6, "( '     getr ' )", advance = 'no' )
           CALL ULS_initialize( 'getr', data, control, inform )
         ELSE IF ( solver == 4 ) THEN
           WRITE( 6, "( '     lusol' )", advance = 'no' )
           CALL ULS_initialize( 'lusol', data, control, inform )
         ELSE IF ( solver == 5 ) THEN
           WRITE( 6, "( '     geqp ' )", advance = 'no' )
           CALL ULS_initialize( 'geqp', data, control, inform )
         END IF
! Factorize
         CALL ULS_factorize( matrix, data, control, inform )
         IF ( inform%status == GALAHAD_unavailable_option ) THEN
           WRITE( 6, "( '  none ' )", advance = 'no' )
           WRITE( 6, "( '' )" )
           CYCLE
         ELSE IF ( inform%status < 0 ) THEN
           WRITE( 6, "( '  fail in factorize ' )", advance = 'no' )
           WRITE( 6, "( '' )" )
           CYCLE
         END IF
! Solve without refinement
         CALL ULS_solve( matrix, B, X, data, control, inform, .FALSE. )
         IF ( MAXVAL( ABS( X( 1 : n ) - SOL( 1: n ) ) )                        &
                 <= EPSILON( 1.0_rp_ ) ** 0.5 ) THEN
           WRITE( 6, "( '   ok  ' )", advance = 'no' )
         ELSE
           WRITE( 6, "( '  fail ' )", advance = 'no' )
         END IF
! Perform one refinement
         control%max_iterative_refinements = 1
         CALL ULS_solve( matrix, B, X, data, control, inform, .FALSE. )
         IF ( MAXVAL( ABS( X( 1 : n ) - SOL( 1: n ) ) )                        &
                 <= EPSILON( 1.0_rp_ ) ** 0.5 ) THEN
           WRITE( 6, "( '    ok  ' )", advance = 'no' )
         ELSE
           WRITE( 6, "( '  fail  ' )", advance = 'no' )
         END IF
! Solve transpose without refinement
         B = rhst
         CALL ULS_solve( matrix, B, X, data, control, inform, .TRUE. )
         IF ( MAXVAL( ABS( X( 1 : n ) - SOL( 1: n ) ) )                        &
                 <= EPSILON( 1.0_rp_ ) ** 0.5 ) THEN
           WRITE( 6, "( '   ok  ' )", advance = 'no' )
         ELSE
           WRITE( 6, "( '  fail ' )", advance = 'no' )
         END IF
! Perform one refinement
         control%max_iterative_refinements = 1
         CALL ULS_solve( matrix, B, X, data, control, inform, .TRUE. )
         IF ( MAXVAL( ABS( X( 1 : n ) - SOL( 1: n ) ) )                        &
                 <= EPSILON( 1.0_rp_ ) ** 0.5 ) THEN
           WRITE( 6, "( '    ok  ' )", advance = 'no' )
         ELSE
           WRITE( 6, "( '  fail  ' )", advance = 'no' )
         END IF
! Solve multiple RHS without refinement
!         B2( : , 1 ) = B ; B2( : , 2 ) = B
!         X2 = B2
!         control%max_iterative_refinements = 0
!         CALL ULS_solve( matrix, B2, X2, data, control, inform, .FALSE. )
!         IF ( MAXVAL( ABS( X2( 1 : n, 1 ) - SOL( 1 : n ) ) )                  &
!                 <= EPSILON( 1.0_rp_ ) ** 0.5 .AND.                           &
!              MAXVAL( ABS( X2( 1 : n, 2 ) - SOL( 1 : n ) ) )                  &
!                 <= EPSILON( 1.0_rp_ ) ** 0.5 ) THEN
!           WRITE( 6, "( '      ok  ' )", advance = 'no' )
!         ELSE
!           WRITE( 6, "( '     fail ' )", advance = 'no' )
!         END IF
! Perform one refinement
!         control%max_iterative_refinements = 1
!         CALL ULS_solve( matrix, B2, X2, data, control, inform, .FALSE. )
!         IF ( MAXVAL( ABS( X2( 1 : n, 1 ) - SOL( 1 : n ) ) )                  &
!                 <= EPSILON( 1.0_rp_ ) ** 0.5 .AND.                           &
!              MAXVAL( ABS( X2( 1 : n, 2 ) - SOL( 1 : n ) ) )                  &
!                 <= EPSILON( 1.0_rp_ ) ** 0.5 ) THEN
!           WRITE( 6, "( '       ok  ' )", advance = 'no' )
!         ELSE
!           WRITE( 6, "( '      fail ' )", advance = 'no' )
!         END IF
         CALL ULS_enquire( data, inform, ROWS, COLS )
         CALL ULS_terminate( data, control, inform )
         WRITE( 6, "( '' )" )
       END DO
     END DO
     SELECT CASE( type )
     CASE ( 1 )
       DEALLOCATE( matrix%val, matrix%row, matrix%col )
     CASE ( 2 )
       DEALLOCATE( matrix%val, matrix%ptr, matrix%col )
     CASE ( 3 )
       DEALLOCATE( matrix%val )
     CASE ( 4 )
       DEALLOCATE( matrix%val )
     END SELECT
   END DO
!stop
! Test error returns
   WRITE( 6, "( ' error tests' )" )
   WRITE( 6, "( '   solver     -3   -26')" )
   DO solver = 1, 2
! Initialize the structures
     IF ( solver == 1 ) THEN
       WRITE( 6, "( '     gls  ' )", advance = 'no' )
       CALL ULS_initialize( 'gls ', data, control, inform )
     ELSE IF ( solver == 2 ) THEN
       WRITE( 6, "( '     ma48 ' )", advance = 'no')
       CALL ULS_initialize( 'ma48', data, control, inform )
     ELSE IF ( solver == 3 ) THEN
       WRITE( 6, "( '     getr ' )", advance = 'no')
       CALL ULS_initialize( 'getr', data, control, inform )
     END IF
     control%error = - 1 ; control%warning = - 1
     control%out = - 1 ; control%print_level = - 1
     matrix%n = 0 ;  matrix%m = 0 ; matrix%ne = 0
     CALL SMT_put( matrix%type, 'COORDINATE', s )
     ALLOCATE( matrix%val( 0 ), matrix%row( 0 ), matrix%col( 0 ) )
! Factorize
     CALL ULS_factorize( matrix, data, control, inform )
     WRITE( 6, "( I6 )" ) inform%status
     DEALLOCATE( matrix%val, matrix%row, matrix%col )
     CALL ULS_terminate( data, control, inform )
   END DO
   WRITE( 6, "( '  unknown ' )", advance = 'no' )
   CALL ULS_initialize( 'unknown_solver', data, control, inform )
   WRITE( 6, "( 6X, I6 )" ) inform%status
   CALL ULS_terminate( data, control, inform )

!  getr cannot solve systems with a singular matrix, here
!  A = ( 1 2 0 ; 2 4 0 ; 0 0 1 ) of rank 2, and must say so, even when the
!  system A x = ( 1, 2, 1 ) is consistent

   WRITE( 6, "( /, ' singular getr test' )" )
   CALL ULS_initialize( 'getr', data, control, inform )
   control%error = - 1 ; control%warning = - 1
   control%out = - 1 ; control%print_level = - 1
   matrix%m = 3 ; matrix%n = 3 ; matrix%ne = 5
   CALL SMT_put( matrix%type, 'COORDINATE', s )
   ALLOCATE( matrix%val( 5 ), matrix%row( 5 ), matrix%col( 5 ) )
   matrix%row = (/ 1, 1, 2, 2, 3 /) ; matrix%col = (/ 1, 2, 1, 2, 3 /)
   matrix%val = (/ 1.0_rp_, 2.0_rp_, 2.0_rp_, 4.0_rp_, 1.0_rp_ /)
   CALL ULS_factorize( matrix, data, control, inform )
   IF ( inform%status /= GALAHAD_ok .OR. inform%rank /= 2 ) THEN
     WRITE( 6, "( ' factorize status = ', I0, ', rank = ', I0, ' FAILED' )" )  &
       inform%status, inform%rank
     STOP 1
   END IF
   B3 = (/ 1.0_rp_, 2.0_rp_, 1.0_rp_ /)
   CALL ULS_solve( matrix, B3, X3, data, control, inform, .FALSE. )
   IF ( inform%status /= GALAHAD_error_solve ) THEN
     WRITE( 6, "( ' solve status = ', I0, ' FAILED' )" ) inform%status
     STOP 1
   END IF
   WRITE( 6, "( ' failure reported' )" )
   DEALLOCATE( matrix%val, matrix%row, matrix%col, matrix%type )
   CALL ULS_terminate( data, control, inform )

!  getr must sum duplicate entries and ignore those out of range. Here
!  A = ( 2 1 0 ; 1 3 1 ; 0 1 4 ), with A(1,1) given as two halves and an
!  extra entry in the non-existent row 4, and A x = ( 3, 5, 5 ) has the
!  solution x = ( 1, 1, 1 )

   WRITE( 6, "( /, ' getr duplicate and out-of-range test' )" )
   CALL ULS_initialize( 'getr', data, control, inform )
   control%error = - 1 ; control%warning = - 1
   control%out = - 1 ; control%print_level = - 1
   matrix%m = 3 ; matrix%n = 3 ; matrix%ne = 9
   CALL SMT_put( matrix%type, 'COORDINATE', s )
   ALLOCATE( matrix%val( 9 ), matrix%row( 9 ), matrix%col( 9 ) )
   matrix%row = (/ 1, 1, 2, 2, 2, 3, 3, 1, 4 /)
   matrix%col = (/ 1, 2, 1, 2, 3, 2, 3, 1, 3 /)
   matrix%val = (/ 1.0_rp_, 1.0_rp_, 1.0_rp_, 3.0_rp_, 1.0_rp_, 1.0_rp_,       &
                   4.0_rp_, 1.0_rp_, 9.0_rp_ /)
   CALL ULS_factorize( matrix, data, control, inform )
   IF ( inform%status /= GALAHAD_ok .OR. inform%rank /= 3 .OR.                 &
        inform%duplicates /= 1 .OR. inform%out_of_range /= 1 ) THEN
     WRITE( 6, "( ' factorize status = ', I0, ', rank = ', I0,                 &
    &  ', duplicates = ', I0, ', out_of_range = ', I0, ' FAILED' )" )          &
       inform%status, inform%rank, inform%duplicates, inform%out_of_range
     STOP 1
   END IF
   B3 = (/ 3.0_rp_, 5.0_rp_, 5.0_rp_ /)
   CALL ULS_solve( matrix, B3, X3, data, control, inform, .FALSE. )
   res = MAXVAL( ABS( X3 - 1.0_rp_ ) )
   IF ( inform%status /= GALAHAD_ok .OR.                                       &
        res > EPSILON( 1.0_rp_ ) ** 0.5 ) THEN
     WRITE( 6, "( ' solve status = ', I0, ', error = ', ES9.2, ' FAILED' )" )  &
       inform%status, res
     STOP 1
   END IF
   WRITE( 6, "( ' ok' )" )
   DEALLOCATE( matrix%val, matrix%row, matrix%col, matrix%type )
   CALL ULS_terminate( data, control, inform )

!  LUSOL and GEQP tests: a rectangular, rank-deficient matrix in each
!  storage scheme, using LUSOL with partial, rook and complete pivoting
!  (pc = 1, 2, 3) and GEQP (pc = 4). The coordinate version has a duplicate
!  and an out-of-range entry. The solves follow ULS_enquire, to check that
!  enquire leaves the factors intact

   WRITE( 6, "( /, ' lusol and geqp tests' )" )
   tol = EPSILON( 1.0_rp_ ) ** 0.5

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
           IF ( AR( i, j ) /= 0.0_rp_ ) THEN
             l = l + 1
             matrix%row( l ) = i ; matrix%col( l ) = j
             matrix%val( l ) = AR( i, j )
           END IF
         END DO
       END DO
       matrix%val( 1 ) = 0.5_rp_ * AR( 1, 1 )
       matrix%row( 10 ) = 1 ; matrix%col( 10 ) = 1
       matrix%val( 10 ) = 0.5_rp_ * AR( 1, 1 )
       matrix%row( 11 ) = mr + 1 ; matrix%col( 11 ) = 1
       matrix%val( 11 ) = 1.0_rp_
     CASE ( 2 )
       CALL SMT_put( matrix%type, 'SPARSE_BY_ROWS', s )
       ALLOCATE( matrix%val( 9 ), matrix%ptr( mr + 1 ), matrix%col( 9 ) )
       l = 0
       matrix%ptr( 1 ) = 1
       DO i = 1, mr
         DO j = 1, nr
           IF ( AR( i, j ) /= 0.0_rp_ ) THEN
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

     DO pc = 1, 4
       IF ( pc <= 3 ) THEN
         WRITE( 6, "( ' storage ', I0, ' lusol pivot_control ', I0 )",         &
                advance = 'no' ) type, pc
         CALL ULS_initialize( 'lusol', data, control, inform )
         control%pivot_control = pc
       ELSE
         WRITE( 6, "( ' storage ', I0, ' geqp' )", advance = 'no' ) type
         CALL ULS_initialize( 'geqp', data, control, inform )
       END IF
       control%error = - 1 ; control%warning = - 1
       control%out = - 1 ; control%print_level = - 1

!  factorize, and check the rank, duplicates and out-of-range entries

       CALL ULS_factorize( matrix, data, control, inform )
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

       CALL ULS_enquire( data, inform, ROWSR, COLSR )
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

       BR = MATMUL( AR, (/ 1.0_rp_, 1.0_rp_, 1.0_rp_ /) )
       CALL ULS_solve( matrix, BR, XR, data, control, inform, .FALSE. )
       res = MAXVAL( ABS( MATMUL( AR, XR ) - BR ) )
       IF ( inform%status /= GALAHAD_ok .OR. res > tol ) THEN
         WRITE( 6, "( /, ' solve status = ', I0, ', residual = ', ES9.2,       &
        &             ' FAILED' )" ) inform%status, res
         STOP 1
       END IF

!  solve the consistent system A^T y = c, with c = A^T (1,0,0,1)

       CR = MATMUL( (/ 1.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_ /), AR )
       CALL ULS_solve( matrix, CR, YR, data, control, inform, .TRUE. )
       res = MAXVAL( ABS( MATMUL( YR, AR ) - CR ) )
       IF ( inform%status /= GALAHAD_ok .OR. res > tol ) THEN
         WRITE( 6, "( /, ' transpose solve status = ', I0, ', residual = ',    &
        &             ES9.2, ' FAILED' )" ) inform%status, res
         STOP 1
       END IF
       CALL ULS_terminate( data, control, inform )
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

!  an incompatible system A x = b is reported by more_info = 1, threshold
!  diagonal pivoting and the Fredholm alternative are unavailable, and
!  arrays for the factors that are initially too small are enlarged

   WRITE( 6, "( ' other lusol tests' )", advance = 'no' )
   matrix%m = mr ; matrix%n = nr
   CALL SMT_put( matrix%type, 'DENSE', s )
   ALLOCATE( matrix%val( mr * nr ) )
   matrix%val = RESHAPE( TRANSPOSE( AR ), (/ mr * nr /) )
   CALL ULS_initialize( 'lusol', data, control, inform )
   control%error = - 1 ; control%warning = - 1
   control%out = - 1 ; control%print_level = - 1
   CALL ULS_factorize( matrix, data, control, inform )
   BR = (/ 1.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_ /)
   CALL ULS_solve( matrix, BR, XR, data, control, inform, .FALSE. )
   IF ( inform%status /= GALAHAD_ok .OR. inform%more_info /= 1 ) THEN
     WRITE( 6, "( /, ' incompatible solve status = ', I0, ', more_info = ',    &
    &             I0, ' FAILED' )" ) inform%status, inform%more_info
     STOP 1
   END IF
   CALL ULS_fredholm_alternative( matrix, BR, XR, data, control, inform,       &
                                  alternative )
   IF ( inform%status /= GALAHAD_unavailable_option ) THEN
     WRITE( 6, "( /, ' fredholm status = ', I0, ' FAILED' )" ) inform%status
     STOP 1
   END IF
   control%pivot_control = 5
   CALL ULS_factorize( matrix, data, control, inform )
   IF ( inform%status /= GALAHAD_unavailable_option ) THEN
     WRITE( 6, "( /, ' diagonal pivoting status = ', I0, ' FAILED' )" )        &
       inform%status
     STOP 1
   END IF
   CALL ULS_terminate( data, control, inform )
   DEALLOCATE( matrix%val )

!  a dense 30 by 30 matrix, with initial arrays of the minimum size

   matrix%m = 30 ; matrix%n = 30
   ALLOCATE( matrix%val( 900 ) )
   l = 0
   DO i = 1, 30
     DO j = 1, 30
       l = l + 1
       IF ( i == j ) THEN
         matrix%val( l ) = 31.0_rp_
       ELSE
         matrix%val( l ) = 1.0_rp_ / REAL( i + j, KIND = rp_ )
       END IF
     END DO
   END DO
   CALL ULS_initialize( 'lusol', data, control, inform )
   control%error = - 1 ; control%warning = - 1
   control%out = - 1 ; control%print_level = - 1
   control%initial_fill_in_factor = 1
   control%min_real_factor_size = 1
   CALL ULS_factorize( matrix, data, control, inform )
   IF ( inform%status /= GALAHAD_ok .OR. inform%rank /= 30 .OR.                &
        inform%workspace_factors <= 901 ) THEN
     WRITE( 6, "( /, ' small arrays status = ', I0, ', rank = ', I0,           &
    &             ', workspace = ', I0, ' FAILED' )" )                         &
       inform%status, inform%rank, inform%workspace_factors
     STOP 1
   END IF
   CALL ULS_terminate( data, control, inform )
   DEALLOCATE( matrix%val )
   WRITE( 6, "( ' ok' )" )

!  GEQP: incompatible systems A x = b and A^T y = c are reported by
!  more_info = 1, and the Fredholm alternative is unavailable

   WRITE( 6, "( ' other geqp tests' )", advance = 'no' )
   matrix%m = mr ; matrix%n = nr
   ALLOCATE( matrix%val( mr * nr ) )
   matrix%val = RESHAPE( TRANSPOSE( AR ), (/ mr * nr /) )
   CALL ULS_initialize( 'geqp', data, control, inform )
   control%error = - 1 ; control%warning = - 1
   control%out = - 1 ; control%print_level = - 1
   CALL ULS_factorize( matrix, data, control, inform )
   BR = (/ 1.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_ /)
   CALL ULS_solve( matrix, BR, XR, data, control, inform, .FALSE. )
   IF ( inform%status /= GALAHAD_ok .OR. inform%more_info /= 1 ) THEN
     WRITE( 6, "( /, ' incompatible solve status = ', I0, ', more_info = ',    &
    &             I0, ' FAILED' )" ) inform%status, inform%more_info
     STOP 1
   END IF

!  the columns of A are (1,0,1,2), (2,1,3,4) and (0,1,1,0), and the third
!  is the second less twice the first, so c = (0,0,1) is incompatible

   CR = (/ 0.0_rp_, 0.0_rp_, 1.0_rp_ /)
   CALL ULS_solve( matrix, CR, YR, data, control, inform, .TRUE. )
   IF ( inform%status /= GALAHAD_ok .OR. inform%more_info /= 1 ) THEN
     WRITE( 6, "( /, ' incompatible transpose solve status = ', I0,            &
    &             ', more_info = ', I0, ' FAILED' )" )                         &
       inform%status, inform%more_info
     STOP 1
   END IF
   CALL ULS_fredholm_alternative( matrix, BR, XR, data, control, inform,       &
                                  alternative )
   IF ( inform%status /= GALAHAD_unavailable_option ) THEN
     WRITE( 6, "( /, ' fredholm status = ', I0, ' FAILED' )" ) inform%status
     STOP 1
   END IF
   CALL ULS_terminate( data, control, inform )

!  GEQP with the wide 3 by 4 matrix A^T: consistent systems A^T y = c and
!  A x = b, with c = A^T (1,0,0,1) and b = A (1,1,1), are solved, and two
!  independent rows and columns are found

   matrix%m = nr ; matrix%n = mr
   matrix%val = RESHAPE( AR, (/ mr * nr /) )
   CALL ULS_initialize( 'geqp', data, control, inform )
   control%error = - 1 ; control%warning = - 1
   control%out = - 1 ; control%print_level = - 1
   CALL ULS_factorize( matrix, data, control, inform )
   IF ( inform%status /= GALAHAD_ok .OR. inform%rank /= 2 ) THEN
     WRITE( 6, "( /, ' wide factorize status = ', I0, ', rank = ', I0,         &
    &             ' FAILED' )" ) inform%status, inform%rank
     STOP 1
   END IF
   CR = MATMUL( (/ 1.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_ /), AR )
   CALL ULS_solve( matrix, CR, YR, data, control, inform, .FALSE. )
   res = MAXVAL( ABS( MATMUL( YR, AR ) - CR ) )
   IF ( inform%status /= GALAHAD_ok .OR. inform%more_info /= 0 .OR.            &
        res > tol ) THEN
     WRITE( 6, "( /, ' wide solve status = ', I0, ', residual = ', ES9.2,      &
    &             ' FAILED' )" ) inform%status, res
     STOP 1
   END IF
   BR = MATMUL( AR, (/ 1.0_rp_, 1.0_rp_, 1.0_rp_ /) )
   CALL ULS_solve( matrix, BR, XR, data, control, inform, .TRUE. )
   res = MAXVAL( ABS( MATMUL( AR, XR ) - BR ) )
   IF ( inform%status /= GALAHAD_ok .OR. inform%more_info /= 0 .OR.            &
        res > tol ) THEN
     WRITE( 6, "( /, ' wide transpose solve status = ', I0, ', residual = ',   &
    &             ES9.2, ' FAILED' )" ) inform%status, res
     STOP 1
   END IF
   CALL ULS_enquire( data, inform, COLSR, ROWSR )
   IF ( inform%status /= GALAHAD_ok .OR. inform%rank /= 2 .OR.                 &
        ABS( AR( ROWSR( 1 ), COLSR( 1 ) ) * AR( ROWSR( 2 ), COLSR( 2 ) )       &
             - AR( ROWSR( 1 ), COLSR( 2 ) ) * AR( ROWSR( 2 ), COLSR( 1 ) )     &
           ) <= tol ) THEN
     WRITE( 6, "( /, ' wide enquire status = ', I0, ', rows ', 3( 1X, I0 ),    &
    &             ', cols ', 4( 1X, I0 ), ' FAILED' )" )                       &
       inform%status, COLSR, ROWSR
     STOP 1
   END IF
   CALL ULS_terminate( data, control, inform )
   DEALLOCATE( matrix%val, matrix%type )
   WRITE( 6, "( ' ok' )" )
   STOP
   END PROGRAM GALAHAD_ULS_TEST_PROGRAM
