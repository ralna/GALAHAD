! THIS VERSION: GALAHAD 5.6 - 2026-12-27 AT 11:15 GMT.
! SPDX-License-Identifier: BSD-3-Clause
#include "galahad_modules.h"
   PROGRAM GALAHAD_AMD_EXAMPLE
   USE GALAHAD_KINDS_precision
   USE GALAHAD_AMD_precision
   IMPLICIT NONE
   TYPE ( AMD_data_type ) :: data
   TYPE ( AMD_control_type ) :: control
   TYPE ( AMD_inform_type ) :: inform
   INTEGER ( KIND = ip_ ), PARAMETER :: n = 5
   INTEGER ( KIND = ip_ ), PARAMETER :: nz = 10
   INTEGER ( KIND = ip_ ), DIMENSION( n + 1 ) :: PTR = (/ 1, 3, 6, 9, 10, 11 /)
   INTEGER ( KIND = ip_ ), DIMENSION( nz ) :: ROW = (/ 2, 1, 5, 3, 2, 5, 4, &
                                                       3, 4, 5 /)
   INTEGER ( KIND = ip_ ), DIMENSION( n ) :: PERM
   INTEGER ( KIND = ip_ ), PARAMETER :: n_big = 2221142, m_big = 1200
   INTEGER ( KIND = ip_ ) :: i, l
   INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: PTR_big, ROW_big
   INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: PERM_big, POS
   INTEGER ( KIND = ip_ ), PARAMETER :: n_hub = 2000, n_full = 20
   INTEGER ( KIND = ip_ ) :: j, n_fail
   CALL AMD_initialize( data, control, inform ) ! Initialize control parameters
   CALL AMD_order( n, PTR, ROW, PERM, data, control, inform ) ! find permutation
   WRITE( 6, "( ' Aggressive absorption' )" )
   IF ( inform%status == 0 ) THEN               !  Successful return
     WRITE( 6, "( ' AMD: permutation =', /, 10( I5 ) )" ) PERM
   ELSE                                         !  Error returns
     WRITE( 6, "( ' AMD_solve exit status = ', I6 ) " ) inform%status
   END IF
   control%aggressive = .FALSE.
   WRITE( 6, "( ' Non-aggressive absorption' )" )
   CALL AMD_order( n, PTR, ROW, PERM, data, control, inform ) ! find permutation
   IF ( inform%status == 0 ) THEN               !  Successful return
     WRITE( 6, "( ' AMD: permutation =', /, 10( I5 ) )" ) PERM
   ELSE                                         !  Error returns
     WRITE( 6, "( ' AMD_solve exit status = ', I6 ) " ) inform%status
   END IF

!  a large diagonal matrix plus a small arrow, whose hub (variable n_big)
!  is adjacent to the m_big variables before it. The supervariable hash of
!  the hub is a sum of about m_big * n_big indices, which exceeds the
!  largest default (32-bit) integer

   ALLOCATE( PTR_big( n_big + 1 ), ROW_big( n_big + m_big ),                  &
             PERM_big( n_big ), POS( n_big ) )
   l = 0
   DO i = 1, n_big
     PTR_big( i ) = l + 1
     l = l + 1 ; ROW_big( l ) = i
     IF ( i >= n_big - m_big .AND. i < n_big ) THEN
       l = l + 1 ; ROW_big( l ) = n_big
     END IF
   END DO
   PTR_big( n_big + 1 ) = l + 1
   control%aggressive = .TRUE.
   CALL AMD_order( n_big, PTR_big, ROW_big, PERM_big, data, control, inform )
   WRITE( 6, "( ' Large arrow' )" )
   IF ( inform%status == 0 ) THEN

!  check that PERM_big is a permutation

     POS = 0
     DO i = 1, n_big
       l = PERM_big( i )
       IF ( l < 1 .OR. l > n_big ) EXIT
       IF ( POS( l ) /= 0 ) EXIT
       POS( l ) = i
     END DO
     IF ( i > n_big ) THEN
       WRITE( 6, "( ' AMD: valid permutation' )" )
     ELSE
       WRITE( 6, "( ' AMD: invalid permutation' )" )
       STOP 1
     END IF
   ELSE
     WRITE( 6, "( ' AMD_solve exit status = ', I6 ) " ) inform%status
     STOP 1
   END IF
   DEALLOCATE( PTR_big, ROW_big, PERM_big, POS )

!  dense rows. A tridiagonal matrix of order n_hub plus a hub (variable 1)
!  adjacent to every other variable; the hub is dense (degree n_hub - 1 >
!  10 * SQRT( n_hub )), so it should be removed and ordered last

   n_fail = 0
   ALLOCATE( PTR_big( n_hub + 1 ), ROW_big( 3 * n_hub ), PERM_big( n_hub ),   &
             POS( n_hub ) )
   l = 0
   DO j = 1, n_hub
     PTR_big( j ) = l + 1
     l = l + 1 ; ROW_big( l ) = j
     IF ( j == 1 ) THEN
       DO i = 2, n_hub
         l = l + 1 ; ROW_big( l ) = i
       END DO
     ELSE IF ( j < n_hub ) THEN
       l = l + 1 ; ROW_big( l ) = j + 1
     END IF
   END DO
   PTR_big( n_hub + 1 ) = l + 1
   CALL AMD_order( n_hub, PTR_big, ROW_big, PERM_big, data, control, inform )
   IF ( inform%status /= 0 .OR. inform%dense_rows /= 1 .OR.                   &
        .NOT. valid( n_hub, PERM_big ) .OR. PERM_big( n_hub ) /= 1 ) THEN
     WRITE( 6, "( ' AMD: hub not treated as dense, status = ', I0,            &
    &  ', dense rows = ', I0 )" ) inform%status, inform%dense_rows
     n_fail = n_fail + 1
   END IF

!  as above, but with dense-row detection switched off

   control%dense_row = - 1.0_rp_
   CALL AMD_order( n_hub, PTR_big, ROW_big, PERM_big, data, control, inform )
   IF ( inform%status /= 0 .OR. inform%dense_rows /= 0 .OR.                   &
        .NOT. valid( n_hub, PERM_big ) ) THEN
     WRITE( 6, "( ' AMD: dense-row detection not switched off' )" )
     n_fail = n_fail + 1
   END IF
   DEALLOCATE( PTR_big, ROW_big, PERM_big, POS )

!  a full matrix of order n_full, so that every row has degree n_full - 1.
!  With dense_row = 0, all rows are dense if dense_min < n_full - 1, and
!  none are otherwise

   ALLOCATE( PTR_big( n_full + 1 ), ROW_big( n_full * ( n_full + 1 ) / 2 ),   &
             PERM_big( n_full ), POS( n_full ) )
   l = 0
   DO j = 1, n_full
     PTR_big( j ) = l + 1
     DO i = j, n_full
       l = l + 1 ; ROW_big( l ) = i
     END DO
   END DO
   PTR_big( n_full + 1 ) = l + 1
   control%dense_row = 0.0_rp_
   control%dense_min = n_full - 2
   CALL AMD_order( n_full, PTR_big, ROW_big, PERM_big, data, control, inform )
   IF ( inform%status /= 0 .OR. inform%dense_rows /= n_full .OR.              &
        .NOT. valid( n_full, PERM_big ) ) THEN
     WRITE( 6, "( ' AMD: full matrix not wholly dense' )" )
     n_fail = n_fail + 1
   END IF
   control%dense_min = n_full - 1
   CALL AMD_order( n_full, PTR_big, ROW_big, PERM_big, data, control, inform )
   IF ( inform%status /= 0 .OR. inform%dense_rows /= 0 .OR.                   &
        .NOT. valid( n_full, PERM_big ) ) THEN
     WRITE( 6, "( ' AMD: dense_min ignored' )" )
     n_fail = n_fail + 1
   END IF
   DEALLOCATE( PTR_big, ROW_big, PERM_big, POS )
   IF ( n_fail > 0 ) STOP 1
   WRITE( 6, "( ' AMD: dense-row tests passed' )" )
   CALL AMD_terminate( data, control, inform )  !  delete internal workspace

   CONTAINS

!  is PERM a permutation of 1, ..., n?

     LOGICAL FUNCTION valid( n, PERM )
     INTEGER ( KIND = ip_ ), INTENT( IN ) :: n
     INTEGER ( KIND = ip_ ), INTENT( IN ) :: PERM( n )
     LOGICAL :: seen( n )
     INTEGER ( KIND = ip_ ) :: k
     seen = .FALSE. ; valid = .FALSE.
     DO k = 1, n
       IF ( PERM( k ) < 1 .OR. PERM( k ) > n ) RETURN
       IF ( seen( PERM( k ) ) ) RETURN
       seen( PERM( k ) ) = .TRUE.
     END DO
     valid = .TRUE.
     END FUNCTION valid
   END PROGRAM GALAHAD_AMD_EXAMPLE
