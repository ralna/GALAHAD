! THIS VERSION: GALAHAD 5.6 - 2026-12-07 AT 10:22 GMT.

#include "galahad_modules.h"
#include "galahad_cfunctions.h"

!-*-*-*-*-*-*-*-  G A L A H A D _  L P Q P    C   I N T E R F A C E  -*-*-*-*-*-

!  Copyright reserved, Gould/Orban/Toint, for GALAHAD productions
!  Principal authors: Jaroslav Fowkes & Nick Gould

!  History -
!    originally released GALAHAD Version 5.6. December 7th 2026

!  For full documentation, see
!   http://galahad.rl.ac.uk/galahad-www/specs.html

!  LPQP is only used as a sub-package (for example, by L1QP), so this
!  interface provides the C interoperable control and inform types and the
!  routines that copy them to and from their fortran counterparts, but no
!  C-callable procedures

  MODULE GALAHAD_LPQP_precision_ciface
    USE GALAHAD_KINDS_precision
    USE GALAHAD_common_ciface
    USE GALAHAD_LPQP_precision, ONLY:                                          &
        f_lpqp_control_type => LPQP_control_type,                              &
        f_lpqp_inform_type  => LPQP_inform_type

    IMPLICIT NONE

!-------------------------------------------------
!  D e r i v e d   t y p e   d e f i n i t i o n s
!-------------------------------------------------

    TYPE, BIND( C ) :: lpqp_control_type
      INTEGER ( KIND = ipc_ ) :: error
      INTEGER ( KIND = ipc_ ) :: out
      INTEGER ( KIND = ipc_ ) :: print_level
      REAL ( KIND = rpc_ ) :: infinity
      LOGICAL ( KIND = C_BOOL ) :: space_critical
      LOGICAL ( KIND = C_BOOL ) :: deallocate_error_fatal
      CHARACTER ( KIND = C_CHAR ), DIMENSION( 31 ) :: h_output_format
      CHARACTER ( KIND = C_CHAR ), DIMENSION( 31 ) :: a_output_format
      CHARACTER ( KIND = C_CHAR ), DIMENSION( 31 ) :: prefix
    END TYPE lpqp_control_type

    TYPE, BIND( C ) :: lpqp_inform_type
      INTEGER ( KIND = ipc_ ) :: status
      INTEGER ( KIND = ipc_ ) :: alloc_status
      CHARACTER ( KIND = C_CHAR ), DIMENSION( 81 ) :: bad_alloc
      REAL ( KIND = rpc_ ) :: time
      REAL ( KIND = rpc_ ) :: clock_time
    END TYPE lpqp_inform_type

!----------------------
!   P r o c e d u r e s
!----------------------

  CONTAINS

!  copy C control parameters to fortran

    SUBROUTINE copy_control_in( ccontrol, fcontrol )
    TYPE ( lpqp_control_type ), INTENT( IN ) :: ccontrol
    TYPE ( f_lpqp_control_type ), INTENT( OUT ) :: fcontrol
    INTEGER ( KIND = ip_ ) :: i

    ! Integers
    fcontrol%error = ccontrol%error
    fcontrol%out = ccontrol%out
    fcontrol%print_level = ccontrol%print_level

    ! Reals
    fcontrol%infinity = ccontrol%infinity

    ! Logicals
    fcontrol%space_critical = ccontrol%space_critical
    fcontrol%deallocate_error_fatal = ccontrol%deallocate_error_fatal

    ! Strings
    fcontrol%h_output_format = ' '
    DO i = 1, LEN( fcontrol%h_output_format )
      IF ( ccontrol%h_output_format( i ) == C_NULL_CHAR ) EXIT
      fcontrol%h_output_format( i : i ) = ccontrol%h_output_format( i )
    END DO
    fcontrol%a_output_format = ' '
    DO i = 1, LEN( fcontrol%a_output_format )
      IF ( ccontrol%a_output_format( i ) == C_NULL_CHAR ) EXIT
      fcontrol%a_output_format( i : i ) = ccontrol%a_output_format( i )
    END DO
    fcontrol%prefix = ' '
    DO i = 1, LEN( fcontrol%prefix )
      IF ( ccontrol%prefix( i ) == C_NULL_CHAR ) EXIT
      fcontrol%prefix( i : i ) = ccontrol%prefix( i )
    END DO
    RETURN

    END SUBROUTINE copy_control_in

!  copy fortran control parameters to C

    SUBROUTINE copy_control_out( fcontrol, ccontrol )
    TYPE ( f_lpqp_control_type ), INTENT( IN ) :: fcontrol
    TYPE ( lpqp_control_type ), INTENT( OUT ) :: ccontrol
    INTEGER ( KIND = ip_ ) :: i, l

    ! Integers
    ccontrol%error = fcontrol%error
    ccontrol%out = fcontrol%out
    ccontrol%print_level = fcontrol%print_level

    ! Reals
    ccontrol%infinity = fcontrol%infinity

    ! Logicals
    ccontrol%space_critical = fcontrol%space_critical
    ccontrol%deallocate_error_fatal = fcontrol%deallocate_error_fatal

    ! Strings
    l = LEN( fcontrol%h_output_format )
    DO i = 1, l
      ccontrol%h_output_format( i ) = fcontrol%h_output_format( i : i )
    END DO
    ccontrol%h_output_format( l + 1 ) = C_NULL_CHAR
    l = LEN( fcontrol%a_output_format )
    DO i = 1, l
      ccontrol%a_output_format( i ) = fcontrol%a_output_format( i : i )
    END DO
    ccontrol%a_output_format( l + 1 ) = C_NULL_CHAR
    l = LEN( fcontrol%prefix )
    DO i = 1, l
      ccontrol%prefix( i ) = fcontrol%prefix( i : i )
    END DO
    ccontrol%prefix( l + 1 ) = C_NULL_CHAR
    RETURN

    END SUBROUTINE copy_control_out

!  copy C inform parameters to fortran

    SUBROUTINE copy_inform_in( cinform, finform )
    TYPE ( lpqp_inform_type ), INTENT( IN ) :: cinform
    TYPE ( f_lpqp_inform_type ), INTENT( OUT ) :: finform
    INTEGER ( KIND = ip_ ) :: i

    ! Integers
    finform%status = cinform%status
    finform%alloc_status = cinform%alloc_status

    ! Reals
    finform%time = cinform%time
    finform%clock_time = cinform%clock_time

    ! Strings
    finform%bad_alloc = ' '
    DO i = 1, LEN( finform%bad_alloc )
      IF ( cinform%bad_alloc( i ) == C_NULL_CHAR ) EXIT
      finform%bad_alloc( i : i ) = cinform%bad_alloc( i )
    END DO
    RETURN

    END SUBROUTINE copy_inform_in

!  copy fortran inform parameters to C

    SUBROUTINE copy_inform_out( finform, cinform )
    TYPE ( f_lpqp_inform_type ), INTENT( IN ) :: finform
    TYPE ( lpqp_inform_type ), INTENT( OUT ) :: cinform
    INTEGER ( KIND = ip_ ) :: i, l

    ! Integers
    cinform%status = finform%status
    cinform%alloc_status = finform%alloc_status

    ! Reals
    cinform%time = finform%time
    cinform%clock_time = finform%clock_time

    ! Strings
    l = LEN( finform%bad_alloc )
    DO i = 1, l
      cinform%bad_alloc( i ) = finform%bad_alloc( i : i )
    END DO
    cinform%bad_alloc( l + 1 ) = C_NULL_CHAR
    RETURN

    END SUBROUTINE copy_inform_out

  END MODULE GALAHAD_LPQP_precision_ciface
