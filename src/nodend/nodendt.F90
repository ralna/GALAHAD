! THIS VERSION: GALAHAD 5.6 - 2026-12-29 AT 08:10 GMT.
! SPDX-License-Identifier: BSD-3-Clause

#include "galahad_modules.h"

     PROGRAM NODEND_test
     USE GALAHAD_KINDS, ONLY: ip_
     USE GALAHAD_NODEND_precision
     USE GALAHAD_SMT_precision
     INTEGER, PARAMETER :: out = 6
!    INTEGER ( KIND = ip_ ), PARAMETER :: n = 3, nz = 5, nz_compact = 4
!    INTEGER ( KIND = ip_ ), DIMENSION( n + 1 ) :: PTR = (/ 1, 3, 4, 6 /)
!    INTEGER ( KIND = ip_ ), DIMENSION( nz ) :: IND = (/ 1, 3, 2, 1, 3 /)
     INTEGER ( KIND = ip_ ), PARAMETER :: n = 3, nz = 2, nz_compact = 4
     INTEGER ( KIND = ip_ ), DIMENSION( n + 1 ) :: PTR = (/ 1, 2, 2, 3 /)
     INTEGER ( KIND = ip_ ), DIMENSION( nz ) :: IND = (/ 3, 1 /)
     INTEGER ( KIND = ip_ ), DIMENSION( n ) :: PERM
     TYPE ( SMT_type ) :: A
     TYPE ( NODEND_control_type ) :: control
     TYPE ( NODEND_inform_type ) :: inform
     INTEGER ( KIND = ip_ ) :: version, type, status

!  test the full storage versions

     DO version = 1, 3
       CALL NODEND_initialize( control, inform )
       SELECT CASE( version )
       CASE( 1 )
         control%version = '4.0'
       CASE( 2 )
         control%version = '5.1'
       CASE( 3 )
         control%version = '5.2'
       END SELECT
       CALL NODEND_order_adjacency( n, PTR, IND, PERM, control, inform )
       IF ( PERM( 1 ) <= 0 ) THEN
         WRITE( out, "( ' No Nodend ', A, ' available, stopping' )" )          &
           TRIM( control%version )
       ELSE IF ( inform%status < 0 ) THEN
         WRITE( out, "( ' Nodend ', A, ' failure, status = ', I0 )" )          &
           TRIM( control%version ), inform%status
       ELSE 
         IF ( inform%status == 0 ) THEN
           WRITE( out, "(  ' Nodend ', A, ' call successful' )" )              &
             TRIM( control%version )
         ELSE
           WRITE( out, "(  ' Nodend ', A, ' call unsuccessful,',               &
          &  ' no permutation found' )" ) TRIM( control%version )
         END IF
       END IF
     END DO

!  test the half storage versions

     ALLOCATE( A%row( nz_compact ), A%col( nz_compact ), A%ptr( n + 1 ),       &
               STAT = status )
     A%n = n ; A%ne = nz_compact
     A%row = (/ 1, 2, 3, 3 /)
     A%col = (/ 1, 2, 1, 3 /)
     A%ptr = (/ 1, 2, 3, 5 /)

     DO version = 1, 3
       CALL NODEND_initialize( control, inform )
       SELECT CASE( version )
       CASE( 1 )
         control%version = '4.0'
       CASE( 2 )
         control%version = '5.1'
       CASE( 3 )
         control%version = '5.2'
       END SELECT
       CALL NODEND_half_order( n, A%ptr, A%col, PERM, control, inform )
       IF ( PERM( 1 ) <= 0 ) THEN
         WRITE( out, "( ' No Nodend_half ', A, ' available, stopping' )" )     &
           TRIM( control%version )
       ELSE IF ( inform%status < 0 ) THEN
         WRITE( out, "( ' Nodend_half ', A, ' failure, status = ', I0 )" )     &
           TRIM( control%version ), inform%status
       ELSE 
         IF ( inform%status == 0 ) THEN
           WRITE( out, "(  ' Nodend_half ', A, ' call successful' )" )         &
             TRIM( control%version )
         ELSE
           WRITE( out, "(  ' Nodend_half ', A, ' call unsuccessful,',          &
          &  ' no permutation found' )" ) TRIM( control%version )
         END IF
       END IF
     END DO

!  test the different storage versions

     DO type = 1, 3
       CALL NODEND_initialize( control, inform )
       SELECT CASE( type )
       CASE( 1 )
         CALL SMT_put( A%type, 'COORDINATE', status )
       CASE( 2 )
         CALL SMT_put( A%type, 'SPARSE_BY_ROWS', status )
       CASE( 3 )
         CALL SMT_put( A%type, 'DENSE', status )
       END SELECT
       CALL NODEND_order( A, PERM, control, inform )
       IF ( PERM( 1 ) <= 0 ) THEN
         WRITE( out, "( ' No Nodend ', A, ' available, stopping' )" )          &
           TRIM( control%version )
       ELSE IF ( inform%status < 0 ) THEN
         WRITE( out, "( ' Nodend ', A, ' storage failure, status = ', I0 )" )  &
           TRIM( SMT_get( A%type ) ), inform%status
       ELSE 
         IF ( inform%status == 0 ) THEN
           WRITE( out, "(  ' Nodend ', A, ' storage call successful' )" )      &
             TRIM( SMT_get( A%type ) )
         ELSE
           WRITE( out, "(  ' Nodend ', A, ' storage call unsuccessful,',       &
          &  ' no permutation found' )" ) TRIM( SMT_get( A%type ) )
         END IF
       END IF
       DEALLOCATE( A%type )
     END DO

     DEALLOCATE( A%row, A%col, A%ptr )

!  the lower triangle of the 5-point Laplacian on a 10 by 10 grid, given in
!  co-ordinate form, first cleanly, and then with duplicate, diagonal and
!  out-of-range entries appended. The adjacency graph, and hence the
!  permutation, must be the same

   BLOCK
     INTEGER ( KIND = ip_ ), PARAMETER :: ng = 10, n_grid = ng * ng
     INTEGER ( KIND = ip_ ), PARAMETER :: ne_clean = 2 * ng * ( ng - 1 )
     INTEGER ( KIND = ip_ ), PARAMETER :: ne_extra = 6
     INTEGER ( KIND = ip_ ) :: i, j, l
     INTEGER ( KIND = ip_ ) :: PERM_clean( n_grid ), PERM_grid( n_grid )
     LOGICAL :: seen( n_grid )
     TYPE ( SMT_type ) :: G
     CALL SMT_put( G%type, 'COORDINATE', status )
     G%n = n_grid
     ALLOCATE( G%row( ne_clean + ne_extra ), G%col( ne_clean + ne_extra ) )
     l = 0
     DO j = 1, ng
       DO i = 1, ng
         IF ( i < ng ) THEN
           l = l + 1 ; G%row( l ) = ( j - 1 ) * ng + i + 1
           G%col( l ) = ( j - 1 ) * ng + i
         END IF
         IF ( j < ng ) THEN
           l = l + 1 ; G%row( l ) = j * ng + i
           G%col( l ) = ( j - 1 ) * ng + i
         END IF
       END DO
     END DO
     G%ne = ne_clean
     CALL NODEND_initialize( control, inform )
     CALL NODEND_order( G, PERM_clean, control, inform )
     IF ( inform%status /= 0 ) THEN
       WRITE( out, "( ' Nodend grid failure, status = ', I0 )" ) inform%status
       STOP 1
     END IF
     G%row( ne_clean + 1 : ne_clean + ne_extra ) =                            &
       (/ G%row( 1 ), G%col( 2 ), 5_ip_, n_grid + 1, 3_ip_, - 1_ip_ /)
     G%col( ne_clean + 1 : ne_clean + ne_extra ) =                            &
       (/ G%col( 1 ), G%row( 2 ), 5_ip_, 1_ip_, 2 * n_grid, 4_ip_ /)
     G%ne = ne_clean + ne_extra
     CALL NODEND_order( G, PERM_grid, control, inform )
     seen = .FALSE.
     DO i = 1, n_grid
       j = PERM_grid( i )
       IF ( j >= 1 .AND. j <= n_grid ) seen( j ) = .TRUE.
     END DO
     IF ( inform%status /= 0 .OR. .NOT. ALL( seen ) .OR.                      &
          ANY( PERM_grid /= PERM_clean ) ) THEN
       WRITE( out, "( ' Nodend grid with faulty entries FAILED, status = ',   &
      &  I0 )" ) inform%status
       STOP 1
     END IF
     WRITE( out, "( ' Nodend grid with faulty entries passed' )" )
     DEALLOCATE( G%row, G%col, G%type )
   END BLOCK

!  order a 30 by 30 grid with MeTiS 5.1 and 5.2, and check that changing the
!  subgraph size at which nested dissection switches to minimum degree
!  changes the ordering, while still giving a permutation

   BLOCK
     INTEGER ( KIND = ip_ ), PARAMETER :: ng = 30, n_grid = ng * ng
     INTEGER ( KIND = ip_ ), PARAMETER :: ne_grid = 2 * ng * ( ng - 1 )
     INTEGER ( KIND = ip_ ), PARAMETER, DIMENSION( 3 ) ::                     &
       switch = (/ 0_ip_, 10_ip_, 1000_ip_ /)
     INTEGER ( KIND = ip_ ) :: i, j, l, trial
     INTEGER ( KIND = ip_ ) :: PERM_grid( n_grid, 3 )
     LOGICAL :: seen( n_grid ), ok
     TYPE ( SMT_type ) :: G
     CALL SMT_put( G%type, 'COORDINATE', status )
     G%n = n_grid ; G%ne = ne_grid
     ALLOCATE( G%row( ne_grid ), G%col( ne_grid ) )
     l = 0
     DO j = 1, ng
       DO i = 1, ng
         IF ( i < ng ) THEN
           l = l + 1 ; G%row( l ) = ( j - 1 ) * ng + i + 1
           G%col( l ) = ( j - 1 ) * ng + i
         END IF
         IF ( j < ng ) THEN
           l = l + 1 ; G%row( l ) = j * ng + i
           G%col( l ) = ( j - 1 ) * ng + i
         END IF
       END DO
     END DO
     DO version = 2, 3
       ok = .TRUE.
       DO trial = 1, 3
         CALL NODEND_initialize( control, inform )
         IF ( version == 2 ) THEN
           control%version = '5.1'
         ELSE
           control%version = '5.2'
         END IF
         control%metis5_mmdswitch = switch( trial )
         CALL NODEND_order( G, PERM_grid( : , trial ), control, inform )
         seen = .FALSE.
         DO i = 1, n_grid
           j = PERM_grid( i, trial )
           IF ( j >= 1 .AND. j <= n_grid ) seen( j ) = .TRUE.
         END DO
         IF ( inform%status /= 0 .OR. .NOT. ALL( seen ) ) ok = .FALSE.
       END DO
       IF ( .NOT. ok .OR.                                                      &
            ALL( PERM_grid( : , 3 ) == PERM_grid( : , 1 ) ) ) THEN
         WRITE( out, "( ' Nodend ', A, ' metis5_mmdswitch test FAILED' )" )   &
           TRIM( control%version )
         STOP 1
       END IF
       WRITE( out, "( ' Nodend ', A, ' metis5_mmdswitch test passed' )" )     &
         TRIM( control%version )
     END DO
     DEALLOCATE( G%row, G%col, G%type )
   END BLOCK

!  check that the specification file sets print-level and metis5_mmdswitch

   BLOCK
     TYPE ( NODEND_control_type ), SAVE :: control
     TYPE ( NODEND_inform_type ), SAVE :: inform
     INTEGER ( KIND = ip_ ) :: spec_unit
     CALL NODEND_initialize( control, inform )
     OPEN( NEWUNIT = spec_unit, STATUS = 'SCRATCH' )
     WRITE( spec_unit, "( 'BEGIN NODEND SPECIFICATIONS' )" )
     WRITE( spec_unit, "( '  print-level  2' )" )
     WRITE( spec_unit, "( '  metis5-mmdswitch  500' )" )
     WRITE( spec_unit, "( 'END NODEND SPECIFICATIONS' )" )
     REWIND( spec_unit )
     CALL NODEND_read_specfile( control, spec_unit )
     CLOSE( spec_unit )
     IF ( control%print_level /= 2 .OR. control%metis5_mmdswitch /= 500 ) THEN
       WRITE( 6, "( ' NODEND specification file test FAILED' )" )
       STOP 1
     END IF
     WRITE( 6, "( ' NODEND specification file test passed' )" )
   END BLOCK

     END PROGRAM NODEND_test
