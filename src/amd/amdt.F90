! THIS VERSION: GALAHAD 5.6 - 2026-12-24 AT 14:59 GMT.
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
   CALL AMD_terminate( data, control, inform )  !  delete internal workspace
   END PROGRAM GALAHAD_AMD_EXAMPLE
