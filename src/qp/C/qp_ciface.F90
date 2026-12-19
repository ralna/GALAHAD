! THIS VERSION: GALAHAD 5.6 - 2026-12-19 AT 14:34 GMT.
! SPDX-License-Identifier: BSD-3-Clause

#include "galahad_modules.h"
#include "galahad_cfunctions.h"

!-*-*-*-*-*-*-*  G A L A H A D _  Q P    C   I N T E R F A C E  -*-*-*-*-*-*-*-*

!  Copyright reserved, Gould/Orban/Toint, for GALAHAD productions
!  Principal authors: Jaroslav Fowkes & Nick Gould

!  History -
!    originally released GALAHAD Version 5.6. December 14th 2026

!  For full documentation, see
!   http://galahad.rl.ac.uk/galahad-www/specs.html

  MODULE GALAHAD_QP_precision_ciface
    USE GALAHAD_KINDS_precision
    USE GALAHAD_common_ciface
    USE GALAHAD_QP_precision, ONLY:                                            &
        f_qp_control_type   => QP_control_type,                                &
        f_qp_time_type      => QP_time_type,                                   &
        f_qp_inform_type    => QP_inform_type,                                 &
        f_qp_full_data_type => QP_full_data_type,                              &
        f_qp_initialize     => QP_full_initialize,                             &
        f_qp_read_specfile  => QP_read_specfile,                               &
        f_qp_import         => QP_import,                                      &
        f_qp_reset_control  => QP_reset_control,                               &
        f_qp_solve_qp       => QP_solve_qp,                                    &
        f_qp_information    => QP_information,                                 &
        f_qp_terminate      => QP_full_terminate

    USE GALAHAD_PRESOL_precision_ciface, ONLY:                                 &
        presolve_inform_type,                                                  &
        presolve_control_type,                                                 &
        copy_presolve_inform_in   => copy_inform_in,                           &
        copy_presolve_inform_out  => copy_inform_out,                          &
        copy_presolve_control_in  => copy_control_in,                          &
        copy_presolve_control_out => copy_control_out

    USE GALAHAD_QPA_precision_ciface, ONLY:                                    &
        qpa_inform_type,                                                       &
        qpa_control_type,                                                      &
        copy_qpa_inform_in   => copy_inform_in,                                &
        copy_qpa_inform_out  => copy_inform_out,                               &
        copy_qpa_control_in  => copy_control_in,                               &
        copy_qpa_control_out => copy_control_out

    USE GALAHAD_QPB_precision_ciface, ONLY:                                    &
        qpb_inform_type,                                                       &
        qpb_control_type,                                                      &
        copy_qpb_inform_in   => copy_inform_in,                                &
        copy_qpb_inform_out  => copy_inform_out,                               &
        copy_qpb_control_in  => copy_control_in,                               &
        copy_qpb_control_out => copy_control_out

    USE GALAHAD_CQP_precision_ciface, ONLY:                                    &
        cqp_inform_type,                                                       &
        cqp_control_type,                                                      &
        copy_cqp_inform_in   => copy_inform_in,                                &
        copy_cqp_inform_out  => copy_inform_out,                               &
        copy_cqp_control_in  => copy_control_in,                               &
        copy_cqp_control_out => copy_control_out

    USE GALAHAD_DQP_precision_ciface, ONLY:                                    &
        dqp_inform_type,                                                       &
        dqp_control_type,                                                      &
        copy_dqp_inform_in   => copy_inform_in,                                &
        copy_dqp_inform_out  => copy_inform_out,                               &
        copy_dqp_control_in  => copy_control_in,                               &
        copy_dqp_control_out => copy_control_out

    IMPLICIT NONE

!-------------------------------------------------
!  D e r i v e d   t y p e   d e f i n i t i o n s
!-------------------------------------------------

!  the controls for SCALE, QPC, CDQP and the external solvers are not
!  available from C; their default values are used

    TYPE, BIND( C ) :: qp_control_type
      LOGICAL ( KIND = C_BOOL ) :: f_indexing
      INTEGER ( KIND = ipc_ ) :: error
      INTEGER ( KIND = ipc_ ) :: out
      INTEGER ( KIND = ipc_ ) :: print_level
      INTEGER ( KIND = ipc_ ) :: scale
      INTEGER ( KIND = ipc_ ) :: sif_file_device
      REAL ( KIND = rpc_ ) :: infinity
      LOGICAL ( KIND = C_BOOL ) :: presolve
      LOGICAL ( KIND = C_BOOL ) :: convex
      LOGICAL ( KIND = C_BOOL ) :: space_critical
      LOGICAL ( KIND = C_BOOL ) :: deallocate_error_fatal
      LOGICAL ( KIND = C_BOOL ) :: generate_sif_file
      CHARACTER ( KIND = C_CHAR ), DIMENSION( 31 ) :: sif_file_name
      CHARACTER ( KIND = C_CHAR ), DIMENSION( 31 ) :: prefix
      TYPE ( presolve_control_type ) :: presolve_control
      TYPE ( qpa_control_type ) :: qpa_control
      TYPE ( qpb_control_type ) :: qpb_control
      TYPE ( cqp_control_type ) :: cqp_control
      TYPE ( dqp_control_type ) :: dqp_control
    END TYPE qp_control_type

    TYPE, BIND( C ) :: qp_time_type
      REAL ( KIND = rpc_ ) :: total
      REAL ( KIND = rpc_ ) :: presolve
      REAL ( KIND = rpc_ ) :: scale
      REAL ( KIND = rpc_ ) :: solve
      REAL ( KIND = rpc_ ) :: clock_total
      REAL ( KIND = rpc_ ) :: clock_presolve
      REAL ( KIND = rpc_ ) :: clock_scale
      REAL ( KIND = rpc_ ) :: clock_solve
    END TYPE qp_time_type

    TYPE, BIND( C ) :: qp_inform_type
      INTEGER ( KIND = ipc_ ) :: status
      INTEGER ( KIND = ipc_ ) :: alloc_status
      CHARACTER ( KIND = C_CHAR ), DIMENSION( 81 ) :: bad_alloc
      REAL ( KIND = rpc_ ) :: obj
      REAL ( KIND = rpc_ ) :: primal_infeasibility
      REAL ( KIND = rpc_ ) :: dual_infeasibility
      REAL ( KIND = rpc_ ) :: complementary_slackness
      INTEGER ( KIND = ipc_ ) :: iter
      TYPE ( qp_time_type ) :: time
      TYPE ( presolve_inform_type ) :: presolve_inform
      TYPE ( qpa_inform_type ) :: qpa_inform
      TYPE ( qpb_inform_type ) :: qpb_inform
      TYPE ( cqp_inform_type ) :: cqp_inform
      TYPE ( dqp_inform_type ) :: dqp_inform
    END TYPE qp_inform_type

!----------------------
!   P r o c e d u r e s
!----------------------

  CONTAINS

!  copy C control parameters to fortran

    SUBROUTINE copy_control_in( ccontrol, fcontrol, f_indexing )
    TYPE ( qp_control_type ), INTENT( IN ) :: ccontrol
    TYPE ( f_qp_control_type ), INTENT( OUT ) :: fcontrol
    LOGICAL, OPTIONAL, INTENT( OUT ) :: f_indexing
    INTEGER ( KIND = ip_ ) :: i

    ! C or Fortran sparse matrix indexing
    IF ( PRESENT( f_indexing ) ) f_indexing = ccontrol%f_indexing

    ! Integers
    fcontrol%error = ccontrol%error
    fcontrol%out = ccontrol%out
    fcontrol%print_level = ccontrol%print_level
    fcontrol%scale = ccontrol%scale
    fcontrol%sif_file_device = ccontrol%sif_file_device

    ! Reals
    fcontrol%infinity = ccontrol%infinity

    ! Logicals
    fcontrol%presolve = ccontrol%presolve
    fcontrol%convex = ccontrol%convex
    fcontrol%space_critical = ccontrol%space_critical
    fcontrol%deallocate_error_fatal = ccontrol%deallocate_error_fatal
    fcontrol%generate_sif_file = ccontrol%generate_sif_file

    ! Derived types
    CALL copy_presolve_control_in( ccontrol%presolve_control,                  &
                                   fcontrol%presolve_control )
    CALL copy_qpa_control_in( ccontrol%qpa_control, fcontrol%qpa_control )
    CALL copy_qpb_control_in( ccontrol%qpb_control, fcontrol%qpb_control )
    CALL copy_cqp_control_in( ccontrol%cqp_control, fcontrol%cqp_control )
    CALL copy_dqp_control_in( ccontrol%dqp_control, fcontrol%dqp_control )

    ! Strings
    fcontrol%sif_file_name = ' '
    DO i = 1, LEN( fcontrol%sif_file_name )
      IF ( ccontrol%sif_file_name( i ) == C_NULL_CHAR ) EXIT
      fcontrol%sif_file_name( i : i ) = ccontrol%sif_file_name( i )
    END DO
    fcontrol%prefix = ' '
    DO i = 1, LEN( fcontrol%prefix )
      IF ( ccontrol%prefix( i ) == C_NULL_CHAR ) EXIT
      fcontrol%prefix( i : i ) = ccontrol%prefix( i )
    END DO
    RETURN

    END SUBROUTINE copy_control_in

!  copy fortran control parameters to C

    SUBROUTINE copy_control_out( fcontrol, ccontrol, f_indexing )
    TYPE ( f_qp_control_type ), INTENT( IN ) :: fcontrol
    TYPE ( qp_control_type ), INTENT( OUT ) :: ccontrol
    LOGICAL, OPTIONAL, INTENT( IN ) :: f_indexing
    INTEGER ( KIND = ip_ ) :: i, l

    ! C or Fortran sparse matrix indexing
    IF ( PRESENT( f_indexing ) ) ccontrol%f_indexing = f_indexing

    ! Integers
    ccontrol%error = fcontrol%error
    ccontrol%out = fcontrol%out
    ccontrol%print_level = fcontrol%print_level
    ccontrol%scale = fcontrol%scale
    ccontrol%sif_file_device = fcontrol%sif_file_device

    ! Reals
    ccontrol%infinity = fcontrol%infinity

    ! Logicals
    ccontrol%presolve = fcontrol%presolve
    ccontrol%convex = fcontrol%convex
    ccontrol%space_critical = fcontrol%space_critical
    ccontrol%deallocate_error_fatal = fcontrol%deallocate_error_fatal
    ccontrol%generate_sif_file = fcontrol%generate_sif_file

    ! Derived types
    CALL copy_presolve_control_out( fcontrol%presolve_control,                 &
                                    ccontrol%presolve_control )
    CALL copy_qpa_control_out( fcontrol%qpa_control, ccontrol%qpa_control )
    CALL copy_qpb_control_out( fcontrol%qpb_control, ccontrol%qpb_control )
    CALL copy_cqp_control_out( fcontrol%cqp_control, ccontrol%cqp_control )
    CALL copy_dqp_control_out( fcontrol%dqp_control, ccontrol%dqp_control )

    ! Strings
    l = LEN( fcontrol%sif_file_name )
    DO i = 1, l
      ccontrol%sif_file_name( i ) = fcontrol%sif_file_name( i : i )
    END DO
    ccontrol%sif_file_name( l + 1 ) = C_NULL_CHAR
    l = LEN( fcontrol%prefix )
    DO i = 1, l
      ccontrol%prefix( i ) = fcontrol%prefix( i : i )
    END DO
    ccontrol%prefix( l + 1 ) = C_NULL_CHAR
    RETURN

    END SUBROUTINE copy_control_out

!  copy C time parameters to fortran

    SUBROUTINE copy_time_in( ctime, ftime )
    TYPE ( qp_time_type ), INTENT( IN ) :: ctime
    TYPE ( f_qp_time_type ), INTENT( OUT ) :: ftime

    ! Reals
    ftime%total = ctime%total
    ftime%presolve = ctime%presolve
    ftime%scale = ctime%scale
    ftime%solve = ctime%solve
    ftime%clock_total = ctime%clock_total
    ftime%clock_presolve = ctime%clock_presolve
    ftime%clock_scale = ctime%clock_scale
    ftime%clock_solve = ctime%clock_solve
    RETURN

    END SUBROUTINE copy_time_in

!  copy fortran time parameters to C

    SUBROUTINE copy_time_out( ftime, ctime )
    TYPE ( f_qp_time_type ), INTENT( IN ) :: ftime
    TYPE ( qp_time_type ), INTENT( OUT ) :: ctime

    ! Reals
    ctime%total = ftime%total
    ctime%presolve = ftime%presolve
    ctime%scale = ftime%scale
    ctime%solve = ftime%solve
    ctime%clock_total = ftime%clock_total
    ctime%clock_presolve = ftime%clock_presolve
    ctime%clock_scale = ftime%clock_scale
    ctime%clock_solve = ftime%clock_solve
    RETURN

    END SUBROUTINE copy_time_out

!  copy C inform parameters to fortran

    SUBROUTINE copy_inform_in( cinform, finform )
    TYPE ( qp_inform_type ), INTENT( IN ) :: cinform
    TYPE ( f_qp_inform_type ), INTENT( OUT ) :: finform
    INTEGER ( KIND = ip_ ) :: i

    ! Integers
    finform%status = cinform%status
    finform%alloc_status = cinform%alloc_status
    finform%iter = cinform%iter

    ! Reals
    finform%obj = cinform%obj
    finform%primal_infeasibility = cinform%primal_infeasibility
    finform%dual_infeasibility = cinform%dual_infeasibility
    finform%complementary_slackness = cinform%complementary_slackness

    ! Derived types
    CALL copy_time_in( cinform%time, finform%time )
    CALL copy_presolve_inform_in( cinform%presolve_inform,                     &
                                  finform%presolve_inform )
    CALL copy_qpa_inform_in( cinform%qpa_inform, finform%qpa_inform )
    CALL copy_qpb_inform_in( cinform%qpb_inform, finform%qpb_inform )
    CALL copy_cqp_inform_in( cinform%cqp_inform, finform%cqp_inform )
    CALL copy_dqp_inform_in( cinform%dqp_inform, finform%dqp_inform )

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
    TYPE ( f_qp_inform_type ), INTENT( IN ) :: finform
    TYPE ( qp_inform_type ), INTENT( OUT ) :: cinform
    INTEGER ( KIND = ip_ ) :: i, l

    ! Integers
    cinform%status = finform%status
    cinform%alloc_status = finform%alloc_status
    cinform%iter = finform%iter

    ! Reals
    cinform%obj = finform%obj
    cinform%primal_infeasibility = finform%primal_infeasibility
    cinform%dual_infeasibility = finform%dual_infeasibility
    cinform%complementary_slackness = finform%complementary_slackness

    ! Derived types
    CALL copy_time_out( finform%time, cinform%time )
    CALL copy_presolve_inform_out( finform%presolve_inform,                    &
                                   cinform%presolve_inform )
    CALL copy_qpa_inform_out( finform%qpa_inform, cinform%qpa_inform )
    CALL copy_qpb_inform_out( finform%qpb_inform, cinform%qpb_inform )
    CALL copy_cqp_inform_out( finform%cqp_inform, cinform%cqp_inform )
    CALL copy_dqp_inform_out( finform%dqp_inform, cinform%dqp_inform )

    ! Strings
    l = LEN( finform%bad_alloc )
    DO i = 1, l
      cinform%bad_alloc( i ) = finform%bad_alloc( i : i )
    END DO
    cinform%bad_alloc( l + 1 ) = C_NULL_CHAR
    RETURN

    END SUBROUTINE copy_inform_out

!  The Fortran QP control, inform and full-data types contain those of every
!  QP solver, and are large. gfortran builds a default-initialized copy of a
!  derived type on the stack whenever one is allocated, so the allocations
!  are made in the following routines, whose stack is released on return,
!  rather than in the C-interface routines that use the types

!  allocate a Fortran full-data type

    SUBROUTINE allocate_full_data( fdata, alloc_stat )
#if !defined( __GNUC__ ) || __GNUC__ >= 12
!GCC$ ATTRIBUTES NOINLINE :: allocate_full_data
#endif
    TYPE ( f_qp_full_data_type ), POINTER :: fdata
    INTEGER ( KIND = ipc_ ), INTENT( OUT ) :: alloc_stat
    ALLOCATE( fdata, STAT = alloc_stat )
    RETURN
    END SUBROUTINE allocate_full_data

!  allocate a Fortran control type

    SUBROUTINE allocate_control( fcontrol, alloc_stat )
#if !defined( __GNUC__ ) || __GNUC__ >= 12
!GCC$ ATTRIBUTES NOINLINE :: allocate_control
#endif
    TYPE ( f_qp_control_type ), ALLOCATABLE :: fcontrol
    INTEGER ( KIND = ipc_ ), INTENT( OUT ) :: alloc_stat
    ALLOCATE( fcontrol, STAT = alloc_stat )
    RETURN
    END SUBROUTINE allocate_control

!  allocate a Fortran inform type

    SUBROUTINE allocate_inform( finform, alloc_stat )
#if !defined( __GNUC__ ) || __GNUC__ >= 12
!GCC$ ATTRIBUTES NOINLINE :: allocate_inform
#endif
    TYPE ( f_qp_inform_type ), ALLOCATABLE :: finform
    INTEGER ( KIND = ipc_ ), INTENT( OUT ) :: alloc_stat
    ALLOCATE( finform, STAT = alloc_stat )
    RETURN
    END SUBROUTINE allocate_inform

  END MODULE GALAHAD_QP_precision_ciface

!  --------------------------------------
!  C interface to fortran qp_initialize
!  --------------------------------------

  SUBROUTINE qp_initialize( csolver, cdata, ccontrol, status ) BIND( C )
  USE GALAHAD_QP_precision_ciface
  USE GALAHAD_SYMBOLS, ONLY: GALAHAD_error_allocate
  IMPLICIT NONE

!  dummy arguments

  TYPE ( C_PTR ), INTENT( IN ), VALUE :: csolver
  INTEGER ( KIND = ipc_ ), INTENT( OUT ) :: status
  TYPE ( C_PTR ), INTENT( OUT ) :: cdata ! data is a black-box
  TYPE ( qp_control_type ), INTENT( OUT ) :: ccontrol

!  local variables

  CHARACTER ( KIND = C_CHAR, LEN = opt_strlen( csolver ) ) :: fsolver
  TYPE ( f_qp_full_data_type ), POINTER :: fdata
  TYPE ( f_qp_control_type ), ALLOCATABLE :: fcontrol
  TYPE ( f_qp_inform_type ), ALLOCATABLE :: finform
  INTEGER ( KIND = ipc_ ) :: alloc_stat
  LOGICAL :: f_indexing

!  allocate the large Fortran derived types (see allocate_control)

  CALL allocate_control( fcontrol, alloc_stat )
  IF ( alloc_stat /= 0 ) THEN
    cdata = C_NULL_PTR ; status = GALAHAD_error_allocate ; RETURN
  END IF
  CALL allocate_inform( finform, alloc_stat )
  IF ( alloc_stat /= 0 ) THEN
    cdata = C_NULL_PTR ; status = GALAHAD_error_allocate ; RETURN
  END IF

!  convert C string to Fortran string

  fsolver = cstr_to_fchar( csolver )

!  allocate fdata

  CALL allocate_full_data( fdata, alloc_stat )
  IF ( alloc_stat /= 0 ) THEN
    cdata = C_NULL_PTR ; status = GALAHAD_error_allocate ; RETURN
  END IF
  cdata = C_LOC( fdata )

!  initialize required fortran types

  CALL f_qp_initialize( fsolver, fdata, fcontrol, finform )
  status = finform%status

!  C sparse matrix indexing by default

  f_indexing = .FALSE.
  fdata%f_indexing = f_indexing

!  copy control out

  CALL copy_control_out( fcontrol, ccontrol, f_indexing )

  DEALLOCATE( fcontrol, finform, STAT = alloc_stat )
  RETURN

  END SUBROUTINE qp_initialize

!  -----------------------------------------
!  C interface to fortran qp_read_specfile
!  -----------------------------------------

  SUBROUTINE qp_read_specfile( ccontrol, cspecfile ) BIND( C )
  USE GALAHAD_QP_precision_ciface
  IMPLICIT NONE

!  dummy arguments

  TYPE ( qp_control_type ), INTENT( INOUT ) :: ccontrol
  TYPE ( C_PTR ), INTENT( IN ), VALUE :: cspecfile

!  local variables

  TYPE ( f_qp_control_type ), ALLOCATABLE :: fcontrol
  INTEGER ( KIND = ipc_ ) :: alloc_stat
  CHARACTER ( KIND = C_CHAR, LEN = strlen( cspecfile ) ) :: fspecfile
  LOGICAL :: f_indexing

!  device unit number for specfile

  INTEGER ( KIND = ipc_ ), PARAMETER :: device = 10


!  allocate the large Fortran derived types (see allocate_control)

  CALL allocate_control( fcontrol, alloc_stat )
  IF ( alloc_stat /= 0 ) THEN
    RETURN
  END IF

!  convert C string to Fortran string

  fspecfile = cstr_to_fchar( cspecfile )

!  copy control in

  CALL copy_control_in( ccontrol, fcontrol, f_indexing )

!  open specfile for reading

  OPEN( UNIT = device, FILE = fspecfile )

!  read control parameters from the specfile

  CALL f_qp_read_specfile( fcontrol, device )

!  close specfile

  CLOSE( device )

!  copy control out

  CALL copy_control_out( fcontrol, ccontrol, f_indexing )
  DEALLOCATE( fcontrol, STAT = alloc_stat )
  RETURN

  END SUBROUTINE qp_read_specfile

!  ----------------------------------
!  C interface to fortran qp_import
!  ----------------------------------

  SUBROUTINE qp_import( ccontrol, cdata, status, n, m,                         &
                        chtype, hne, hrow, hcol, hptr,                         &
                        catype, ane, arow, acol, aptr ) BIND( C )
  USE GALAHAD_QP_precision_ciface
  USE GALAHAD_SYMBOLS, ONLY: GALAHAD_error_allocate
  IMPLICIT NONE

!  dummy arguments

  INTEGER ( KIND = ipc_ ), INTENT( OUT ) :: status
  TYPE ( qp_control_type ), INTENT( INOUT ) :: ccontrol
  TYPE ( C_PTR ), INTENT( INOUT ) :: cdata
  INTEGER ( KIND = ipc_ ), INTENT( IN ), VALUE :: n, m, hne, ane
  INTEGER ( KIND = ipc_ ), INTENT( IN ), DIMENSION( hne ), OPTIONAL :: hrow
  INTEGER ( KIND = ipc_ ), INTENT( IN ), DIMENSION( hne ), OPTIONAL :: hcol
  INTEGER ( KIND = ipc_ ), INTENT( IN ), DIMENSION( n + 1 ), OPTIONAL :: hptr
  TYPE ( C_PTR ), INTENT( IN ), VALUE :: chtype
  INTEGER ( KIND = ipc_ ), INTENT( IN ), DIMENSION( ane ), OPTIONAL :: arow
  INTEGER ( KIND = ipc_ ), INTENT( IN ), DIMENSION( ane ), OPTIONAL :: acol
  INTEGER ( KIND = ipc_ ), INTENT( IN ), OPTIONAL,                             &
                           DIMENSION( MAX( m, n ) + 1 ) :: aptr
  TYPE ( C_PTR ), INTENT( IN ), VALUE :: catype

!  local variables

  CHARACTER ( KIND = C_CHAR, LEN = opt_strlen( chtype ) ) :: fhtype
  CHARACTER ( KIND = C_CHAR, LEN = opt_strlen( catype ) ) :: fatype
  TYPE ( f_qp_control_type ), ALLOCATABLE :: fcontrol
  INTEGER ( KIND = ipc_ ) :: alloc_stat
  TYPE ( f_qp_full_data_type ), POINTER :: fdata
  LOGICAL :: f_indexing

!  allocate the large Fortran derived types (see allocate_control)

  CALL allocate_control( fcontrol, alloc_stat )
  IF ( alloc_stat /= 0 ) THEN
    status = GALAHAD_error_allocate ; RETURN
  END IF

!  copy control and inform in

  CALL copy_control_in( ccontrol, fcontrol, f_indexing )

!  associate data pointer

  CALL C_F_POINTER( cdata, fdata )

!  convert C string to Fortran string

  fhtype = cstr_to_fchar( chtype )
  fatype = cstr_to_fchar( catype )

!  is fortran-style 1-based indexing used?

  fdata%f_indexing = f_indexing

!  import the problem data into the required QP structure

  CALL f_qp_import( fcontrol, fdata, status, n, m,                             &
                    fhtype, hne, hrow, hcol, hptr,                             &
                    fatype, ane, arow, acol, aptr )

!  copy control out

  CALL copy_control_out( fcontrol, ccontrol, f_indexing )
  DEALLOCATE( fcontrol, STAT = alloc_stat )
  RETURN

  END SUBROUTINE qp_import

!  -----------------------------------------
!  C interface to fortran qp_reset_control
!  -----------------------------------------

  SUBROUTINE qp_reset_control( ccontrol, cdata, status ) BIND( C )
  USE GALAHAD_QP_precision_ciface
  USE GALAHAD_SYMBOLS, ONLY: GALAHAD_error_allocate
  IMPLICIT NONE

!  dummy arguments

  INTEGER ( KIND = ipc_ ), INTENT( OUT ) :: status
  TYPE ( qp_control_type ), INTENT( INOUT ) :: ccontrol
  TYPE ( C_PTR ), INTENT( INOUT ) :: cdata

!  local variables

  TYPE ( f_qp_control_type ), ALLOCATABLE :: fcontrol
  INTEGER ( KIND = ipc_ ) :: alloc_stat
  TYPE ( f_qp_full_data_type ), POINTER :: fdata
  LOGICAL :: f_indexing

!  allocate the large Fortran derived types (see allocate_control)

  CALL allocate_control( fcontrol, alloc_stat )
  IF ( alloc_stat /= 0 ) THEN
    status = GALAHAD_error_allocate ; RETURN
  END IF

!  copy control in

  CALL copy_control_in( ccontrol, fcontrol, f_indexing )

!  associate data pointer

  CALL C_F_POINTER( cdata, fdata )

!  is fortran-style 1-based indexing used?

  fdata%f_indexing = f_indexing

!  import the control parameters into the required structure

  CALL f_qp_reset_control( fcontrol, fdata, status )
  DEALLOCATE( fcontrol, STAT = alloc_stat )
  RETURN

  END SUBROUTINE qp_reset_control

!  ------------------------------------
!  C interface to fortran qp_solve_qp
!  ------------------------------------

  SUBROUTINE qp_solve_qp( cdata, status, n, m, hne, hval, g, f, ane, aval,     &
                          cl, cu, xl, xu, x, c, y, z, xstat, cstat ) BIND( C )
  USE GALAHAD_QP_precision_ciface
  IMPLICIT NONE

!  dummy arguments

  INTEGER ( KIND = ipc_ ), INTENT( IN ), VALUE :: n, m, ane, hne
  INTEGER ( KIND = ipc_ ), INTENT( INOUT ) :: status
  REAL ( KIND = rpc_ ), INTENT( IN ), DIMENSION( hne ) :: hval
  REAL ( KIND = rpc_ ), INTENT( IN ), DIMENSION( ane ) :: aval
  REAL ( KIND = rpc_ ), INTENT( IN ), DIMENSION( n ) :: g
  REAL ( KIND = rpc_ ), INTENT( IN ), VALUE :: f
  REAL ( KIND = rpc_ ), INTENT( IN ), DIMENSION( m ) :: cl, cu
  REAL ( KIND = rpc_ ), INTENT( IN ), DIMENSION( n ) :: xl, xu
  REAL ( KIND = rpc_ ), INTENT( INOUT ), DIMENSION( n ) :: x, z
  REAL ( KIND = rpc_ ), INTENT( INOUT ), DIMENSION( m ) :: y
  REAL ( KIND = rpc_ ), INTENT( OUT ), DIMENSION( m ) :: c
  INTEGER ( KIND = ipc_ ), INTENT( OUT ), DIMENSION( n ) :: xstat
  INTEGER ( KIND = ipc_ ), INTENT( OUT ), DIMENSION( m ) :: cstat
  TYPE ( C_PTR ), INTENT( INOUT ) :: cdata

!  local variables

  TYPE ( f_qp_full_data_type ), POINTER :: fdata

!  associate data pointer

  CALL C_F_POINTER( cdata, fdata )

!  solve the qp

  CALL f_qp_solve_qp( fdata, status, hval, g, f, aval, cl, cu, xl, xu,         &
                      x, c, y, z, xstat, cstat )
  RETURN

  END SUBROUTINE qp_solve_qp

!  ---------------------------------------
!  C interface to fortran qp_information
!  ---------------------------------------

  SUBROUTINE qp_information( cdata, cinform, status ) BIND( C )
  USE GALAHAD_QP_precision_ciface
  USE GALAHAD_SYMBOLS, ONLY: GALAHAD_error_allocate
  IMPLICIT NONE

!  dummy arguments

  TYPE ( C_PTR ), INTENT( INOUT ) :: cdata
  TYPE ( qp_inform_type ), INTENT( INOUT ) :: cinform
  INTEGER ( KIND = ipc_ ), INTENT( OUT ) :: status

!  local variables

  TYPE ( f_qp_full_data_type ), pointer :: fdata
  TYPE ( f_qp_inform_type ), ALLOCATABLE :: finform
  INTEGER ( KIND = ipc_ ) :: alloc_stat

!  allocate the large Fortran derived types (see allocate_control)

  CALL allocate_inform( finform, alloc_stat )
  IF ( alloc_stat /= 0 ) THEN
    status = GALAHAD_error_allocate ; RETURN
  END IF

!  associate data pointer

  CALL C_F_POINTER( cdata, fdata )

!  obtain QP solution information

  CALL f_qp_information( fdata, finform, status )

!  copy inform out

  CALL copy_inform_out( finform, cinform )
  DEALLOCATE( finform, STAT = alloc_stat )
  RETURN

  END SUBROUTINE qp_information

!  -------------------------------------
!  C interface to fortran qp_terminate
!  -------------------------------------

  SUBROUTINE qp_terminate( cdata, ccontrol, cinform ) BIND( C )
  USE GALAHAD_QP_precision_ciface
  IMPLICIT NONE

!  dummy arguments

  TYPE ( C_PTR ), INTENT( INOUT ) :: cdata
  TYPE ( qp_control_type ), INTENT( IN ) :: ccontrol
  TYPE ( qp_inform_type ), INTENT( INOUT ) :: cinform

!  local variables

  TYPE ( f_qp_full_data_type ), pointer :: fdata
  TYPE ( f_qp_control_type ), ALLOCATABLE :: fcontrol
  TYPE ( f_qp_inform_type ), ALLOCATABLE :: finform
  INTEGER ( KIND = ipc_ ) :: alloc_stat
  LOGICAL :: f_indexing

!  allocate the large Fortran derived types (see allocate_control)

  CALL allocate_control( fcontrol, alloc_stat )
  IF ( alloc_stat /= 0 ) THEN
    RETURN
  END IF
  CALL allocate_inform( finform, alloc_stat )
  IF ( alloc_stat /= 0 ) THEN
    RETURN
  END IF

!  copy control in

  CALL copy_control_in( ccontrol, fcontrol, f_indexing )

!  copy inform in

  CALL copy_inform_in( cinform, finform )

!  associate data pointer

  CALL C_F_POINTER( cdata, fdata )

!  deallocate workspace

  CALL f_qp_terminate( fdata, fcontrol, finform )

!  copy inform out

  CALL copy_inform_out( finform, cinform )

!  deallocate data

  DEALLOCATE( fdata ); cdata = C_NULL_PTR
  DEALLOCATE( fcontrol, finform, STAT = alloc_stat )
  RETURN

  END SUBROUTINE qp_terminate
