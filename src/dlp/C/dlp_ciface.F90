! THIS VERSION: GALAHAD 5.6 - 2026-12-19 AT 14:34 GMT.
! SPDX-License-Identifier: BSD-3-Clause

#include "galahad_modules.h"
#include "galahad_cfunctions.h"

!-*-*-*-*-*-*-*-  G A L A H A D _  D L P    C   I N T E R F A C E  -*-*-*-*-*-

!  Copyright reserved, Gould/Orban/Toint, for GALAHAD productions
!  Principal author: Nick Gould

!  History -
!    originally released GALAHAD Version 5.6. December 17th 2026

!  For full documentation, see
!   http://galahad.rl.ac.uk/galahad-www/specs.html

!  DLP_control_type, DLP_time_type and DLP_inform_type are aliases for the
!  corresponding DQP types, and so the C interface uses the DQP structures
!  dqp_control_type and dqp_inform_type, and copies them with the DQP
!  routines

  MODULE GALAHAD_DLP_precision_ciface
    USE GALAHAD_KINDS_precision
    USE GALAHAD_common_ciface
    USE GALAHAD_DLP_precision, ONLY:                                           &
        f_dlp_control_type   => DLP_control_type,                              &
        f_dlp_inform_type    => DLP_inform_type,                               &
        f_dlp_full_data_type => DLP_full_data_type,                            &
        f_dlp_initialize     => DLP_initialize,                                &
        f_dlp_read_specfile  => DLP_read_specfile,                             &
        f_dlp_import         => DLP_import,                                    &
        f_dlp_reset_control  => DLP_reset_control,                             &
        f_dlp_solve_lp       => DLP_solve_lp,                                  &
        f_dlp_information    => DLP_information,                               &
        f_dlp_terminate      => DLP_terminate
    USE GALAHAD_DQP_precision_ciface, ONLY:                                    &
        dqp_control_type,                                                      &
        dqp_inform_type,                                                       &
        copy_control_in,                                                       &
        copy_control_out,                                                      &
        copy_inform_in,                                                        &
        copy_inform_out

    IMPLICIT NONE

  CONTAINS

!  The Fortran control, inform and full-data types are large. gfortran builds
!  a default-initialized copy of a derived type on the stack whenever one is
!  allocated, so the allocations are made in the following routines, whose
!  stack is released on return, rather than in dlp_initialize

!  allocate a Fortran full-data type

    SUBROUTINE allocate_full_data( fdata, alloc_stat )
#if !defined( __GNUC__ ) || __GNUC__ >= 12
!GCC$ ATTRIBUTES NOINLINE :: allocate_full_data
#endif
    TYPE ( f_dlp_full_data_type ), POINTER :: fdata
    INTEGER ( KIND = ipc_ ), INTENT( OUT ) :: alloc_stat
    ALLOCATE( fdata, STAT = alloc_stat )
    RETURN
    END SUBROUTINE allocate_full_data

!  allocate a Fortran control type

    SUBROUTINE allocate_control( fcontrol, alloc_stat )
#if !defined( __GNUC__ ) || __GNUC__ >= 12
!GCC$ ATTRIBUTES NOINLINE :: allocate_control
#endif
    TYPE ( f_dlp_control_type ), ALLOCATABLE :: fcontrol
    INTEGER ( KIND = ipc_ ), INTENT( OUT ) :: alloc_stat
    ALLOCATE( fcontrol, STAT = alloc_stat )
    RETURN
    END SUBROUTINE allocate_control

!  allocate a Fortran inform type

    SUBROUTINE allocate_inform( finform, alloc_stat )
#if !defined( __GNUC__ ) || __GNUC__ >= 12
!GCC$ ATTRIBUTES NOINLINE :: allocate_inform
#endif
    TYPE ( f_dlp_inform_type ), ALLOCATABLE :: finform
    INTEGER ( KIND = ipc_ ), INTENT( OUT ) :: alloc_stat
    ALLOCATE( finform, STAT = alloc_stat )
    RETURN
    END SUBROUTINE allocate_inform

  END MODULE GALAHAD_DLP_precision_ciface

!  -------------------------------------
!  C interface to fortran dlp_initialize
!  -------------------------------------

  SUBROUTINE dlp_initialize( cdata, ccontrol, status ) BIND( C )
  USE GALAHAD_DLP_precision_ciface
  USE GALAHAD_SYMBOLS, ONLY: GALAHAD_error_allocate
  IMPLICIT NONE

!  dummy arguments

  INTEGER ( KIND = ipc_ ), INTENT( OUT ) :: status
  TYPE ( C_PTR ), INTENT( OUT ) :: cdata ! data is a black-box
  TYPE ( dqp_control_type ), INTENT( OUT ) :: ccontrol

!  local variables

  INTEGER ( KIND = ipc_ ) :: alloc_stat
  TYPE ( f_dlp_full_data_type ), POINTER :: fdata
  TYPE ( f_dlp_control_type ), ALLOCATABLE :: fcontrol
  TYPE ( f_dlp_inform_type ), ALLOCATABLE :: finform
  LOGICAL :: f_indexing

!  allocate fdata, and the large Fortran types (see allocate_full_data)

  CALL allocate_control( fcontrol, alloc_stat )
  IF ( alloc_stat == 0 ) CALL allocate_inform( finform, alloc_stat )
  IF ( alloc_stat == 0 ) CALL allocate_full_data( fdata, alloc_stat )
  IF ( alloc_stat /= 0 ) THEN
    cdata = C_NULL_PTR ; status = GALAHAD_error_allocate ; RETURN
  END IF
  cdata = C_LOC( fdata )

!  initialize required fortran types

  CALL f_dlp_initialize( fdata, fcontrol, finform )
  status = finform%status

!  C sparse matrix indexing by default

  f_indexing = .FALSE.
  fdata%f_indexing = f_indexing

!  copy control out

  CALL copy_control_out( fcontrol, ccontrol, f_indexing )
  DEALLOCATE( fcontrol, finform )
  RETURN

  END SUBROUTINE dlp_initialize

!  ----------------------------------------
!  C interface to fortran dlp_read_specfile
!  ----------------------------------------

  SUBROUTINE dlp_read_specfile( ccontrol, cspecfile ) BIND( C )
  USE GALAHAD_DLP_precision_ciface
  IMPLICIT NONE

!  dummy arguments

  TYPE ( dqp_control_type ), INTENT( INOUT ) :: ccontrol
  TYPE ( C_PTR ), INTENT( IN ), VALUE :: cspecfile

!  local variables

  TYPE ( f_dlp_control_type ) :: fcontrol
  CHARACTER ( KIND = C_CHAR, LEN = strlen( cspecfile ) ) :: fspecfile
  LOGICAL :: f_indexing

!  device unit number for specfile

  INTEGER ( KIND = ipc_ ), PARAMETER :: device = 10

!  convert C string to Fortran string

  fspecfile = cstr_to_fchar( cspecfile )

!  copy control in

  CALL copy_control_in( ccontrol, fcontrol, f_indexing )

!  open specfile for reading

  OPEN( UNIT = device, FILE = fspecfile )

!  read control parameters from the specfile

  CALL f_dlp_read_specfile( fcontrol, device )

!  close specfile

  CLOSE( device )

!  copy control out

  CALL copy_control_out( fcontrol, ccontrol, f_indexing )
  RETURN

  END SUBROUTINE dlp_read_specfile

!  ---------------------------------
!  C interface to fortran dlp_import
!  ---------------------------------

  SUBROUTINE dlp_import( ccontrol, cdata, status, n, m,                        &
                         catype, ane, arow, acol, aptr ) BIND( C )
  USE GALAHAD_DLP_precision_ciface
  IMPLICIT NONE

!  dummy arguments

  INTEGER ( KIND = ipc_ ), INTENT( OUT ) :: status
  TYPE ( dqp_control_type ), INTENT( INOUT ) :: ccontrol
  TYPE ( C_PTR ), INTENT( INOUT ) :: cdata
  INTEGER ( KIND = ipc_ ), INTENT( IN ), VALUE :: n, m, ane
  INTEGER ( KIND = ipc_ ), INTENT( IN ), DIMENSION( ane ), OPTIONAL :: arow
  INTEGER ( KIND = ipc_ ), INTENT( IN ), DIMENSION( ane ), OPTIONAL :: acol
  INTEGER ( KIND = ipc_ ), INTENT( IN ), OPTIONAL,                             &
                           DIMENSION( MAX( m, n ) + 1 ) :: aptr
  TYPE ( C_PTR ), INTENT( IN ), VALUE :: catype

!  local variables

  CHARACTER ( KIND = C_CHAR, LEN = opt_strlen( catype ) ) :: fatype
  TYPE ( f_dlp_control_type ) :: fcontrol
  TYPE ( f_dlp_full_data_type ), POINTER :: fdata
  LOGICAL :: f_indexing

!  copy control and inform in

  CALL copy_control_in( ccontrol, fcontrol, f_indexing )

!  associate data pointer

  CALL C_F_POINTER( cdata, fdata )

!  convert C string to Fortran string

  fatype = cstr_to_fchar( catype )

!  is fortran-style 1-based indexing used?

  fdata%f_indexing = f_indexing

!  import the problem data into the required DLP structure

  CALL f_dlp_import( fcontrol, fdata, status, n, m,                            &
                     fatype, ane, arow, acol, aptr )

!  copy control out

  CALL copy_control_out( fcontrol, ccontrol, f_indexing )
  RETURN

  END SUBROUTINE dlp_import

!  ----------------------------------------
!  C interface to fortran dlp_reset_control
!  ----------------------------------------

  SUBROUTINE dlp_reset_control( ccontrol, cdata, status ) BIND( C )
  USE GALAHAD_DLP_precision_ciface
  IMPLICIT NONE

!  dummy arguments

  INTEGER ( KIND = ipc_ ), INTENT( OUT ) :: status
  TYPE ( dqp_control_type ), INTENT( INOUT ) :: ccontrol
  TYPE ( C_PTR ), INTENT( INOUT ) :: cdata

!  local variables

  TYPE ( f_dlp_control_type ) :: fcontrol
  TYPE ( f_dlp_full_data_type ), POINTER :: fdata
  LOGICAL :: f_indexing

!  copy control in

  CALL copy_control_in( ccontrol, fcontrol, f_indexing )

!  associate data pointer

  CALL C_F_POINTER( cdata, fdata )

!  is fortran-style 1-based indexing used?

  fdata%f_indexing = f_indexing

!  import the control parameters into the required structure

  CALL f_dlp_reset_control( fcontrol, fdata, status )
  RETURN

  END SUBROUTINE dlp_reset_control

!  -----------------------------------
!  C interface to fortran dlp_solve_lp
!  -----------------------------------

  SUBROUTINE dlp_solve_lp( cdata, status, n, m, g, f, ane, aval,               &
                           cl, cu, xl, xu, x, c, y, z, xstat, cstat ) BIND( C )
  USE GALAHAD_DLP_precision_ciface
  IMPLICIT NONE

!  dummy arguments

  INTEGER ( KIND = ipc_ ), INTENT( IN ), VALUE :: n, m, ane
  INTEGER ( KIND = ipc_ ), INTENT( INOUT ) :: status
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

  TYPE ( f_dlp_full_data_type ), POINTER :: fdata

!  associate data pointer

  CALL C_F_POINTER( cdata, fdata )

!  solve the lp

  CALL f_dlp_solve_lp( fdata, status, g, f, aval, cl, cu, xl, xu, x, c, y, z,  &
                       xstat, cstat )
  RETURN

  END SUBROUTINE dlp_solve_lp

!  --------------------------------------
!  C interface to fortran dlp_information
!  --------------------------------------

  SUBROUTINE dlp_information( cdata, cinform, status ) BIND( C )
  USE GALAHAD_DLP_precision_ciface
  IMPLICIT NONE

!  dummy arguments

  TYPE ( C_PTR ), INTENT( INOUT ) :: cdata
  TYPE ( dqp_inform_type ), INTENT( INOUT ) :: cinform
  INTEGER ( KIND = ipc_ ), INTENT( OUT ) :: status

!  local variables

  TYPE ( f_dlp_full_data_type ), pointer :: fdata
  TYPE ( f_dlp_inform_type ) :: finform

!  associate data pointer

  CALL C_F_POINTER( cdata, fdata )

!  obtain DLP solution information

  CALL f_dlp_information( fdata, finform, status )

!  copy inform out

  CALL copy_inform_out( finform, cinform )
  RETURN

  END SUBROUTINE dlp_information

!  ------------------------------------
!  C interface to fortran dlp_terminate
!  ------------------------------------

  SUBROUTINE dlp_terminate( cdata, ccontrol, cinform ) BIND( C )
  USE GALAHAD_DLP_precision_ciface
  IMPLICIT NONE

!  dummy arguments

  TYPE ( C_PTR ), INTENT( INOUT ) :: cdata
  TYPE ( dqp_control_type ), INTENT( IN ) :: ccontrol
  TYPE ( dqp_inform_type ), INTENT( INOUT ) :: cinform

!  local variables

  TYPE ( f_dlp_full_data_type ), pointer :: fdata
  TYPE ( f_dlp_control_type ) :: fcontrol
  TYPE ( f_dlp_inform_type ) :: finform
  LOGICAL :: f_indexing

!  copy control in

  CALL copy_control_in( ccontrol, fcontrol, f_indexing )

!  copy inform in

  CALL copy_inform_in( cinform, finform )

!  associate data pointer

  CALL C_F_POINTER( cdata, fdata )

!  deallocate workspace

  CALL f_dlp_terminate( fdata, fcontrol, finform )

!  copy inform out

  CALL copy_inform_out( finform, cinform )

!  deallocate data

  DEALLOCATE( fdata ); cdata = C_NULL_PTR
  RETURN

  END SUBROUTINE dlp_terminate
