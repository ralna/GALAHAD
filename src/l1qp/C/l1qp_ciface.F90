! THIS VERSION: GALAHAD 5.6 - 2026-12-19 AT 14:34 GMT.
! SPDX-License-Identifier: BSD-3-Clause

#include "galahad_modules.h"
#include "galahad_cfunctions.h"

!-*-*-*-*-*-*-*-  G A L A H A D _  L 1 Q P    C   I N T E R F A C E  -*-*-*-*-*-

!  Copyright reserved, Gould/Orban/Toint, for GALAHAD productions
!  Principal authors: Jaroslav Fowkes & Nick Gould

!  History -
!    originally released GALAHAD Version 5.6. December 7th 2026

!  For full documentation, see
!   http://galahad.rl.ac.uk/galahad-www/specs.html

  MODULE GALAHAD_L1QP_precision_ciface
    USE GALAHAD_KINDS_precision
    USE GALAHAD_common_ciface
    USE GALAHAD_L1QP_precision, ONLY:                                          &
        f_l1qp_control_type   => L1QP_control_type,                            &
        f_l1qp_time_type      => L1QP_time_type,                               &
        f_l1qp_inform_type    => L1QP_inform_type,                             &
        f_l1qp_full_data_type => L1QP_full_data_type,                          &
        f_l1qp_initialize     => L1QP_initialize,                              &
        f_l1qp_read_specfile  => L1QP_read_specfile,                           &
        f_l1qp_import         => L1QP_import,                                  &
        f_l1qp_reset_control  => L1QP_reset_control,                           &
        f_l1qp_solve_qp       => L1QP_solve_qp,                                &
        f_l1qp_information    => L1QP_information,                             &
        f_l1qp_terminate      => L1QP_terminate

    USE GALAHAD_LPQP_precision_ciface, ONLY:                                   &
        lpqp_inform_type,                                                      &
        lpqp_control_type,                                                     &
        copy_lpqp_inform_in   => copy_inform_in,                               &
        copy_lpqp_inform_out  => copy_inform_out,                              &
        copy_lpqp_control_in  => copy_control_in,                              &
        copy_lpqp_control_out => copy_control_out

    USE GALAHAD_CQP_precision_ciface, ONLY:                                    &
        cqp_inform_type,                                                       &
        cqp_control_type,                                                      &
        copy_cqp_inform_in   => copy_inform_in,                                &
        copy_cqp_inform_out  => copy_inform_out,                               &
        copy_cqp_control_in  => copy_control_in,                               &
        copy_cqp_control_out => copy_control_out

!  DLP_control_type is an alias for DQP_control_type, so the DLP controls
!  are copied with the DQP routines

    USE GALAHAD_DQP_precision_ciface, ONLY:                                    &
        dqp_inform_type,                                                       &
        dqp_control_type,                                                      &
        copy_dqp_inform_in   => copy_inform_in,                                &
        copy_dqp_inform_out  => copy_inform_out,                               &
        copy_dqp_control_in  => copy_control_in,                               &
        copy_dqp_control_out => copy_control_out

    USE GALAHAD_CRO_precision_ciface, ONLY:                                    &
        cro_inform_type,                                                       &
        cro_control_type,                                                      &
        copy_cro_inform_in   => copy_inform_in,                                &
        copy_cro_inform_out  => copy_inform_out,                               &
        copy_cro_control_in  => copy_control_in,                               &
        copy_cro_control_out => copy_control_out

    USE GALAHAD_RPD_precision_ciface, ONLY:                                    &
        rpd_inform_type,                                                       &
        rpd_control_type,                                                      &
        copy_rpd_inform_in   => copy_inform_in,                                &
        copy_rpd_inform_out  => copy_inform_out,                               &
        copy_rpd_control_in  => copy_control_in,                               &
        copy_rpd_control_out => copy_control_out

    IMPLICIT NONE

!-------------------------------------------------
!  D e r i v e d   t y p e   d e f i n i t i o n s
!-------------------------------------------------

    TYPE, BIND( C ) :: l1qp_control_type
      LOGICAL ( KIND = C_BOOL ) :: f_indexing
      INTEGER ( KIND = ipc_ ) :: error
      INTEGER ( KIND = ipc_ ) :: out
      INTEGER ( KIND = ipc_ ) :: print_level
      INTEGER ( KIND = ipc_ ) :: restore_problem
      INTEGER ( KIND = ipc_ ) :: sif_file_device
      INTEGER ( KIND = ipc_ ) :: qplib_file_device
      INTEGER ( KIND = ipc_ ) :: converted_sif_file_device
      INTEGER ( KIND = ipc_ ) :: converted_qplib_file_device
      REAL ( KIND = rpc_ ) :: infinity
      REAL ( KIND = rpc_ ) :: stop_abs_p
      REAL ( KIND = rpc_ ) :: stop_rel_p
      REAL ( KIND = rpc_ ) :: stop_abs_d
      REAL ( KIND = rpc_ ) :: stop_rel_d
      REAL ( KIND = rpc_ ) :: stop_abs_c
      REAL ( KIND = rpc_ ) :: stop_rel_c
      REAL ( KIND = rpc_ ) :: identical_bounds_tol
      REAL ( KIND = rpc_ ) :: rho
      REAL ( KIND = rpc_ ) :: cpu_time_limit
      REAL ( KIND = rpc_ ) :: clock_time_limit
      LOGICAL ( KIND = C_BOOL ) :: treat_zero_bounds_as_general
      LOGICAL ( KIND = C_BOOL ) :: crossover
      LOGICAL ( KIND = C_BOOL ) :: refine
      LOGICAL ( KIND = C_BOOL ) :: space_critical
      LOGICAL ( KIND = C_BOOL ) :: deallocate_error_fatal
      LOGICAL ( KIND = C_BOOL ) :: generate_sif_file
      LOGICAL ( KIND = C_BOOL ) :: generate_qplib_file
      LOGICAL ( KIND = C_BOOL ) :: generate_converted_sif_file
      LOGICAL ( KIND = C_BOOL ) :: generate_converted_qplib_file
      CHARACTER ( KIND = C_CHAR ), DIMENSION( 31 ) :: sif_file_name
      CHARACTER ( KIND = C_CHAR ), DIMENSION( 31 ) :: qplib_file_name
      CHARACTER ( KIND = C_CHAR ), DIMENSION( 31 ) :: converted_sif_file_name
      CHARACTER ( KIND = C_CHAR ), DIMENSION( 31 ) :: converted_qplib_file_name
      CHARACTER ( KIND = C_CHAR ), DIMENSION( 31 ) :: prefix
      TYPE ( lpqp_control_type ) :: lpqp_control
      TYPE ( cqp_control_type ) :: cqp_control
      TYPE ( cro_control_type ) :: cro_control
      TYPE ( dqp_control_type ) :: dlp_control
      TYPE ( dqp_control_type ) :: dqp_control
    END TYPE l1qp_control_type

    TYPE, BIND( C ) :: l1qp_time_type
      REAL ( KIND = rpc_ ) :: total
      REAL ( KIND = rpc_ ) :: preprocess
      REAL ( KIND = rpc_ ) :: find_dependent
      REAL ( KIND = rpc_ ) :: analyse
      REAL ( KIND = rpc_ ) :: factorize
      REAL ( KIND = rpc_ ) :: solve
      REAL ( KIND = rpc_ ) :: clock_total
      REAL ( KIND = rpc_ ) :: clock_preprocess
      REAL ( KIND = rpc_ ) :: clock_find_dependent
      REAL ( KIND = rpc_ ) :: clock_analyse
      REAL ( KIND = rpc_ ) :: clock_factorize
      REAL ( KIND = rpc_ ) :: clock_solve
    END TYPE l1qp_time_type

    TYPE, BIND( C ) :: l1qp_inform_type
      INTEGER ( KIND = ipc_ ) :: status
      INTEGER ( KIND = ipc_ ) :: alloc_status
      CHARACTER ( KIND = C_CHAR ), DIMENSION( 81 ) :: bad_alloc
      INTEGER ( KIND = ipc_ ) :: factorization_status
      INTEGER ( KIND = longc_ ) :: factorization_integer
      INTEGER ( KIND = longc_ ) :: factorization_real
      INTEGER ( KIND = ipc_ ) :: threads
      REAL ( KIND = rpc_ ) :: obj
      REAL ( KIND = rpc_ ) :: primal_infeasibility
      REAL ( KIND = rpc_ ) :: dual_infeasibility
      REAL ( KIND = rpc_ ) :: complementary_slackness
      LOGICAL ( KIND = C_BOOL ) :: feasible
      TYPE ( l1qp_time_type ) :: time
      TYPE ( lpqp_inform_type ) :: lpqp_inform
      TYPE ( cqp_inform_type ) :: cqp_inform
      TYPE ( dqp_inform_type ) :: dqp_inform
      TYPE ( cro_inform_type ) :: cro_inform
      TYPE ( rpd_inform_type ) :: rpd_inform
    END TYPE l1qp_inform_type

!----------------------
!   P r o c e d u r e s
!----------------------

  CONTAINS

!  copy C control parameters to fortran

    SUBROUTINE copy_control_in( ccontrol, fcontrol, f_indexing )
    TYPE ( l1qp_control_type ), INTENT( IN ) :: ccontrol
    TYPE ( f_l1qp_control_type ), INTENT( OUT ) :: fcontrol
    LOGICAL, OPTIONAL, INTENT( OUT ) :: f_indexing
    INTEGER ( KIND = ip_ ) :: i

    ! C or Fortran sparse matrix indexing
    IF ( PRESENT( f_indexing ) ) f_indexing = ccontrol%f_indexing

    ! Integers
    fcontrol%error = ccontrol%error
    fcontrol%out = ccontrol%out
    fcontrol%print_level = ccontrol%print_level
    fcontrol%restore_problem = ccontrol%restore_problem
    fcontrol%sif_file_device = ccontrol%sif_file_device
    fcontrol%qplib_file_device = ccontrol%qplib_file_device
    fcontrol%converted_sif_file_device = ccontrol%converted_sif_file_device
    fcontrol%converted_qplib_file_device                                       &
      = ccontrol%converted_qplib_file_device

    ! Reals
    fcontrol%infinity = ccontrol%infinity
    fcontrol%stop_abs_p = ccontrol%stop_abs_p
    fcontrol%stop_rel_p = ccontrol%stop_rel_p
    fcontrol%stop_abs_d = ccontrol%stop_abs_d
    fcontrol%stop_rel_d = ccontrol%stop_rel_d
    fcontrol%stop_abs_c = ccontrol%stop_abs_c
    fcontrol%stop_rel_c = ccontrol%stop_rel_c
    fcontrol%identical_bounds_tol = ccontrol%identical_bounds_tol
    fcontrol%rho = ccontrol%rho
    fcontrol%cpu_time_limit = ccontrol%cpu_time_limit
    fcontrol%clock_time_limit = ccontrol%clock_time_limit

    ! Logicals
    fcontrol%treat_zero_bounds_as_general                                      &
      = ccontrol%treat_zero_bounds_as_general
    fcontrol%crossover = ccontrol%crossover
    fcontrol%refine = ccontrol%refine
    fcontrol%space_critical = ccontrol%space_critical
    fcontrol%deallocate_error_fatal = ccontrol%deallocate_error_fatal
    fcontrol%generate_sif_file = ccontrol%generate_sif_file
    fcontrol%generate_qplib_file = ccontrol%generate_qplib_file
    fcontrol%generate_converted_sif_file                                       &
      = ccontrol%generate_converted_sif_file
    fcontrol%generate_converted_qplib_file                                     &
      = ccontrol%generate_converted_qplib_file

    ! Derived types
    CALL copy_lpqp_control_in( ccontrol%lpqp_control, fcontrol%lpqp_control )
    CALL copy_cqp_control_in( ccontrol%cqp_control, fcontrol%cqp_control )
    CALL copy_cro_control_in( ccontrol%cro_control, fcontrol%cro_control )
    CALL copy_dqp_control_in( ccontrol%dlp_control, fcontrol%dlp_control )
    CALL copy_dqp_control_in( ccontrol%dqp_control, fcontrol%dqp_control )

    ! Strings
    fcontrol%sif_file_name = ' '
    DO i = 1, LEN( fcontrol%sif_file_name )
      IF ( ccontrol%sif_file_name( i ) == C_NULL_CHAR ) EXIT
      fcontrol%sif_file_name( i : i ) = ccontrol%sif_file_name( i )
    END DO
    fcontrol%qplib_file_name = ' '
    DO i = 1, LEN( fcontrol%qplib_file_name )
      IF ( ccontrol%qplib_file_name( i ) == C_NULL_CHAR ) EXIT
      fcontrol%qplib_file_name( i : i ) = ccontrol%qplib_file_name( i )
    END DO
    fcontrol%converted_sif_file_name = ' '
    DO i = 1, LEN( fcontrol%converted_sif_file_name )
      IF ( ccontrol%converted_sif_file_name( i ) == C_NULL_CHAR ) EXIT
      fcontrol%converted_sif_file_name( i : i )                                &
        = ccontrol%converted_sif_file_name( i )
    END DO
    fcontrol%converted_qplib_file_name = ' '
    DO i = 1, LEN( fcontrol%converted_qplib_file_name )
      IF ( ccontrol%converted_qplib_file_name( i ) == C_NULL_CHAR ) EXIT
      fcontrol%converted_qplib_file_name( i : i )                              &
        = ccontrol%converted_qplib_file_name( i )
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
    TYPE ( f_l1qp_control_type ), INTENT( IN ) :: fcontrol
    TYPE ( l1qp_control_type ), INTENT( OUT ) :: ccontrol
    LOGICAL, OPTIONAL, INTENT( IN ) :: f_indexing
    INTEGER ( KIND = ip_ ) :: i, l

    ! C or Fortran sparse matrix indexing
    IF ( PRESENT( f_indexing ) ) ccontrol%f_indexing = f_indexing

    ! Integers
    ccontrol%error = fcontrol%error
    ccontrol%out = fcontrol%out
    ccontrol%print_level = fcontrol%print_level
    ccontrol%restore_problem = fcontrol%restore_problem
    ccontrol%sif_file_device = fcontrol%sif_file_device
    ccontrol%qplib_file_device = fcontrol%qplib_file_device
    ccontrol%converted_sif_file_device = fcontrol%converted_sif_file_device
    ccontrol%converted_qplib_file_device                                       &
      = fcontrol%converted_qplib_file_device

    ! Reals
    ccontrol%infinity = fcontrol%infinity
    ccontrol%stop_abs_p = fcontrol%stop_abs_p
    ccontrol%stop_rel_p = fcontrol%stop_rel_p
    ccontrol%stop_abs_d = fcontrol%stop_abs_d
    ccontrol%stop_rel_d = fcontrol%stop_rel_d
    ccontrol%stop_abs_c = fcontrol%stop_abs_c
    ccontrol%stop_rel_c = fcontrol%stop_rel_c
    ccontrol%identical_bounds_tol = fcontrol%identical_bounds_tol
    ccontrol%rho = fcontrol%rho
    ccontrol%cpu_time_limit = fcontrol%cpu_time_limit
    ccontrol%clock_time_limit = fcontrol%clock_time_limit

    ! Logicals
    ccontrol%treat_zero_bounds_as_general                                      &
      = fcontrol%treat_zero_bounds_as_general
    ccontrol%crossover = fcontrol%crossover
    ccontrol%refine = fcontrol%refine
    ccontrol%space_critical = fcontrol%space_critical
    ccontrol%deallocate_error_fatal = fcontrol%deallocate_error_fatal
    ccontrol%generate_sif_file = fcontrol%generate_sif_file
    ccontrol%generate_qplib_file = fcontrol%generate_qplib_file
    ccontrol%generate_converted_sif_file                                       &
      = fcontrol%generate_converted_sif_file
    ccontrol%generate_converted_qplib_file                                     &
      = fcontrol%generate_converted_qplib_file

    ! Derived types
    CALL copy_lpqp_control_out( fcontrol%lpqp_control, ccontrol%lpqp_control )
    CALL copy_cqp_control_out( fcontrol%cqp_control, ccontrol%cqp_control )
    CALL copy_cro_control_out( fcontrol%cro_control, ccontrol%cro_control )
    CALL copy_dqp_control_out( fcontrol%dlp_control, ccontrol%dlp_control )
    CALL copy_dqp_control_out( fcontrol%dqp_control, ccontrol%dqp_control )

    ! Strings
    l = LEN( fcontrol%sif_file_name )
    DO i = 1, l
      ccontrol%sif_file_name( i ) = fcontrol%sif_file_name( i : i )
    END DO
    ccontrol%sif_file_name( l + 1 ) = C_NULL_CHAR
    l = LEN( fcontrol%qplib_file_name )
    DO i = 1, l
      ccontrol%qplib_file_name( i ) = fcontrol%qplib_file_name( i : i )
    END DO
    ccontrol%qplib_file_name( l + 1 ) = C_NULL_CHAR
    l = LEN( fcontrol%converted_sif_file_name )
    DO i = 1, l
      ccontrol%converted_sif_file_name( i )                                    &
        = fcontrol%converted_sif_file_name( i : i )
    END DO
    ccontrol%converted_sif_file_name( l + 1 ) = C_NULL_CHAR
    l = LEN( fcontrol%converted_qplib_file_name )
    DO i = 1, l
      ccontrol%converted_qplib_file_name( i )                                  &
        = fcontrol%converted_qplib_file_name( i : i )
    END DO
    ccontrol%converted_qplib_file_name( l + 1 ) = C_NULL_CHAR
    l = LEN( fcontrol%prefix )
    DO i = 1, l
      ccontrol%prefix( i ) = fcontrol%prefix( i : i )
    END DO
    ccontrol%prefix( l + 1 ) = C_NULL_CHAR
    RETURN

    END SUBROUTINE copy_control_out

!  copy C time parameters to fortran

    SUBROUTINE copy_time_in( ctime, ftime )
    TYPE ( l1qp_time_type ), INTENT( IN ) :: ctime
    TYPE ( f_l1qp_time_type ), INTENT( OUT ) :: ftime

    ! Reals
    ftime%total = ctime%total
    ftime%preprocess = ctime%preprocess
    ftime%find_dependent = ctime%find_dependent
    ftime%analyse = ctime%analyse
    ftime%factorize = ctime%factorize
    ftime%solve = ctime%solve
    ftime%clock_total = ctime%clock_total
    ftime%clock_preprocess = ctime%clock_preprocess
    ftime%clock_find_dependent = ctime%clock_find_dependent
    ftime%clock_analyse = ctime%clock_analyse
    ftime%clock_factorize = ctime%clock_factorize
    ftime%clock_solve = ctime%clock_solve
    RETURN

    END SUBROUTINE copy_time_in

!  copy fortran time parameters to C

    SUBROUTINE copy_time_out( ftime, ctime )
    TYPE ( f_l1qp_time_type ), INTENT( IN ) :: ftime
    TYPE ( l1qp_time_type ), INTENT( OUT ) :: ctime

    ! Reals
    ctime%total = ftime%total
    ctime%preprocess = ftime%preprocess
    ctime%find_dependent = ftime%find_dependent
    ctime%analyse = ftime%analyse
    ctime%factorize = ftime%factorize
    ctime%solve = ftime%solve
    ctime%clock_total = ftime%clock_total
    ctime%clock_preprocess = ftime%clock_preprocess
    ctime%clock_find_dependent = ftime%clock_find_dependent
    ctime%clock_analyse = ftime%clock_analyse
    ctime%clock_factorize = ftime%clock_factorize
    ctime%clock_solve = ftime%clock_solve
    RETURN

    END SUBROUTINE copy_time_out

!  copy C inform parameters to fortran

    SUBROUTINE copy_inform_in( cinform, finform )
    TYPE ( l1qp_inform_type ), INTENT( IN ) :: cinform
    TYPE ( f_l1qp_inform_type ), INTENT( OUT ) :: finform
    INTEGER ( KIND = ip_ ) :: i

    ! Integers
    finform%status = cinform%status
    finform%alloc_status = cinform%alloc_status
    finform%factorization_status = cinform%factorization_status
    finform%factorization_integer = cinform%factorization_integer
    finform%factorization_real = cinform%factorization_real
    finform%threads = cinform%threads

    ! Reals
    finform%obj = cinform%obj
    finform%primal_infeasibility = cinform%primal_infeasibility
    finform%dual_infeasibility = cinform%dual_infeasibility
    finform%complementary_slackness = cinform%complementary_slackness

    ! Logicals
    finform%feasible = cinform%feasible

    ! Derived types
    CALL copy_time_in( cinform%time, finform%time )
    CALL copy_lpqp_inform_in( cinform%lpqp_inform, finform%lpqp_inform )
    CALL copy_cqp_inform_in( cinform%cqp_inform, finform%cqp_inform )
    CALL copy_dqp_inform_in( cinform%dqp_inform, finform%dqp_inform )
    CALL copy_cro_inform_in( cinform%cro_inform, finform%cro_inform )
    CALL copy_rpd_inform_in( cinform%rpd_inform, finform%rpd_inform )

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
    TYPE ( f_l1qp_inform_type ), INTENT( IN ) :: finform
    TYPE ( l1qp_inform_type ), INTENT( OUT ) :: cinform
    INTEGER ( KIND = ip_ ) :: i, l

    ! Integers
    cinform%status = finform%status
    cinform%alloc_status = finform%alloc_status
    cinform%factorization_status = finform%factorization_status
    cinform%factorization_integer = finform%factorization_integer
    cinform%factorization_real = finform%factorization_real
    cinform%threads = finform%threads

    ! Reals
    cinform%obj = finform%obj
    cinform%primal_infeasibility = finform%primal_infeasibility
    cinform%dual_infeasibility = finform%dual_infeasibility
    cinform%complementary_slackness = finform%complementary_slackness

    ! Logicals
    cinform%feasible = finform%feasible

    ! Derived types
    CALL copy_time_out( finform%time, cinform%time )
    CALL copy_lpqp_inform_out( finform%lpqp_inform, cinform%lpqp_inform )
    CALL copy_cqp_inform_out( finform%cqp_inform, cinform%cqp_inform )
    CALL copy_dqp_inform_out( finform%dqp_inform, cinform%dqp_inform )
    CALL copy_cro_inform_out( finform%cro_inform, cinform%cro_inform )
    CALL copy_rpd_inform_out( finform%rpd_inform, cinform%rpd_inform )

    ! Strings
    l = LEN( finform%bad_alloc )
    DO i = 1, l
      cinform%bad_alloc( i ) = finform%bad_alloc( i : i )
    END DO
    cinform%bad_alloc( l + 1 ) = C_NULL_CHAR
    RETURN

    END SUBROUTINE copy_inform_out

!  The Fortran control, inform and full-data types are large. gfortran builds
!  a default-initialized copy of a derived type on the stack whenever one is
!  allocated, so the allocations are made in the following routines, whose
!  stack is released on return, rather than in l1qp_initialize

!  allocate a Fortran full-data type

    SUBROUTINE allocate_full_data( fdata, alloc_stat )
#if !defined( __GNUC__ ) || __GNUC__ >= 12
!GCC$ ATTRIBUTES NOINLINE :: allocate_full_data
#endif
    TYPE ( f_l1qp_full_data_type ), POINTER :: fdata
    INTEGER ( KIND = ipc_ ), INTENT( OUT ) :: alloc_stat
    ALLOCATE( fdata, STAT = alloc_stat )
    RETURN
    END SUBROUTINE allocate_full_data

!  allocate a Fortran control type

    SUBROUTINE allocate_control( fcontrol, alloc_stat )
#if !defined( __GNUC__ ) || __GNUC__ >= 12
!GCC$ ATTRIBUTES NOINLINE :: allocate_control
#endif
    TYPE ( f_l1qp_control_type ), ALLOCATABLE :: fcontrol
    INTEGER ( KIND = ipc_ ), INTENT( OUT ) :: alloc_stat
    ALLOCATE( fcontrol, STAT = alloc_stat )
    RETURN
    END SUBROUTINE allocate_control

!  allocate a Fortran inform type

    SUBROUTINE allocate_inform( finform, alloc_stat )
#if !defined( __GNUC__ ) || __GNUC__ >= 12
!GCC$ ATTRIBUTES NOINLINE :: allocate_inform
#endif
    TYPE ( f_l1qp_inform_type ), ALLOCATABLE :: finform
    INTEGER ( KIND = ipc_ ), INTENT( OUT ) :: alloc_stat
    ALLOCATE( finform, STAT = alloc_stat )
    RETURN
    END SUBROUTINE allocate_inform

  END MODULE GALAHAD_L1QP_precision_ciface

!  --------------------------------------
!  C interface to fortran l1qp_initialize
!  --------------------------------------

  SUBROUTINE l1qp_initialize( cdata, ccontrol, status ) BIND( C )
  USE GALAHAD_L1QP_precision_ciface
  USE GALAHAD_SYMBOLS, ONLY: GALAHAD_error_allocate
  IMPLICIT NONE

!  dummy arguments

  INTEGER ( KIND = ipc_ ), INTENT( OUT ) :: status
  TYPE ( C_PTR ), INTENT( OUT ) :: cdata ! data is a black-box
  TYPE ( l1qp_control_type ), INTENT( OUT ) :: ccontrol

!  local variables

  INTEGER ( KIND = ipc_ ) :: alloc_stat
  TYPE ( f_l1qp_full_data_type ), POINTER :: fdata
  TYPE ( f_l1qp_control_type ), ALLOCATABLE :: fcontrol
  TYPE ( f_l1qp_inform_type ), ALLOCATABLE :: finform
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

  CALL f_l1qp_initialize( fdata, fcontrol, finform )
  status = finform%status

!  C sparse matrix indexing by default

  f_indexing = .FALSE.
  fdata%f_indexing = f_indexing

!  copy control out

  CALL copy_control_out( fcontrol, ccontrol, f_indexing )

  DEALLOCATE( fcontrol, finform )
  RETURN

  END SUBROUTINE l1qp_initialize

!  -----------------------------------------
!  C interface to fortran l1qp_read_specfile
!  -----------------------------------------

  SUBROUTINE l1qp_read_specfile( ccontrol, cspecfile ) BIND( C )
  USE GALAHAD_L1QP_precision_ciface
  IMPLICIT NONE

!  dummy arguments

  TYPE ( l1qp_control_type ), INTENT( INOUT ) :: ccontrol
  TYPE ( C_PTR ), INTENT( IN ), VALUE :: cspecfile

!  local variables

  TYPE ( f_l1qp_control_type ) :: fcontrol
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

  CALL f_l1qp_read_specfile( fcontrol, device )

!  close specfile

  CLOSE( device )

!  copy control out

  CALL copy_control_out( fcontrol, ccontrol, f_indexing )
  RETURN

  END SUBROUTINE l1qp_read_specfile

!  ----------------------------------
!  C interface to fortran l1qp_import
!  ----------------------------------

  SUBROUTINE l1qp_import( ccontrol, cdata, status, n, m,                       &
                          chtype, hne, hrow, hcol, hptr,                       &
                          catype, ane, arow, acol, aptr ) BIND( C )
  USE GALAHAD_L1QP_precision_ciface
  IMPLICIT NONE

!  dummy arguments

  INTEGER ( KIND = ipc_ ), INTENT( OUT ) :: status
  TYPE ( l1qp_control_type ), INTENT( INOUT ) :: ccontrol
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
  TYPE ( f_l1qp_control_type ) :: fcontrol
  TYPE ( f_l1qp_full_data_type ), POINTER :: fdata
  LOGICAL :: f_indexing

!  copy control and inform in

  CALL copy_control_in( ccontrol, fcontrol, f_indexing )

!  associate data pointer

  CALL C_F_POINTER( cdata, fdata )

!  convert C string to Fortran string

  fhtype = cstr_to_fchar( chtype )
  fatype = cstr_to_fchar( catype )

!  is fortran-style 1-based indexing used?

  fdata%f_indexing = f_indexing

!  import the problem data into the required L1QP structure

  CALL f_l1qp_import( fcontrol, fdata, status, n, m,                           &
                      fhtype, hne, hrow, hcol, hptr,                           &
                      fatype, ane, arow, acol, aptr )

!  copy control out

  CALL copy_control_out( fcontrol, ccontrol, f_indexing )
  RETURN

  END SUBROUTINE l1qp_import

!  -----------------------------------------
!  C interface to fortran l1qp_reset_control
!  -----------------------------------------

  SUBROUTINE l1qp_reset_control( ccontrol, cdata, status ) BIND( C )
  USE GALAHAD_L1QP_precision_ciface
  IMPLICIT NONE

!  dummy arguments

  INTEGER ( KIND = ipc_ ), INTENT( OUT ) :: status
  TYPE ( l1qp_control_type ), INTENT( INOUT ) :: ccontrol
  TYPE ( C_PTR ), INTENT( INOUT ) :: cdata

!  local variables

  TYPE ( f_l1qp_control_type ) :: fcontrol
  TYPE ( f_l1qp_full_data_type ), POINTER :: fdata
  LOGICAL :: f_indexing

!  copy control in

  CALL copy_control_in( ccontrol, fcontrol, f_indexing )

!  associate data pointer

  CALL C_F_POINTER( cdata, fdata )

!  is fortran-style 1-based indexing used?

  fdata%f_indexing = f_indexing

!  import the control parameters into the required structure

  CALL f_l1qp_reset_control( fcontrol, fdata, status )
  RETURN

  END SUBROUTINE l1qp_reset_control

!  ------------------------------------
!  C interface to fortran l1qp_solve_qp
!  ------------------------------------

  SUBROUTINE l1qp_solve_qp( cdata, status, n, m, hne, hval, g, f, ane, aval,   &
                            cl, cu, xl, xu, x, c, y, z, xstat, cstat ) BIND( C )
  USE GALAHAD_L1QP_precision_ciface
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

  TYPE ( f_l1qp_full_data_type ), POINTER :: fdata

!  associate data pointer

  CALL C_F_POINTER( cdata, fdata )

!  solve the qp

  CALL f_l1qp_solve_qp( fdata, status, hval, g, f, aval, cl, cu, xl, xu,       &
                        x, c, y, z, xstat, cstat )
  RETURN

  END SUBROUTINE l1qp_solve_qp

!  ---------------------------------------
!  C interface to fortran l1qp_information
!  ---------------------------------------

  SUBROUTINE l1qp_information( cdata, cinform, status ) BIND( C )
  USE GALAHAD_L1QP_precision_ciface
  IMPLICIT NONE

!  dummy arguments

  TYPE ( C_PTR ), INTENT( INOUT ) :: cdata
  TYPE ( l1qp_inform_type ), INTENT( INOUT ) :: cinform
  INTEGER ( KIND = ipc_ ), INTENT( OUT ) :: status

!  local variables

  TYPE ( f_l1qp_full_data_type ), pointer :: fdata
  TYPE ( f_l1qp_inform_type ) :: finform

!  associate data pointer

  CALL C_F_POINTER( cdata, fdata )

!  obtain L1QP solution information

  CALL f_l1qp_information( fdata, finform, status )

!  copy inform out

  CALL copy_inform_out( finform, cinform )
  RETURN

  END SUBROUTINE l1qp_information

!  -------------------------------------
!  C interface to fortran l1qp_terminate
!  -------------------------------------

  SUBROUTINE l1qp_terminate( cdata, ccontrol, cinform ) BIND( C )
  USE GALAHAD_L1QP_precision_ciface
  IMPLICIT NONE

!  dummy arguments

  TYPE ( C_PTR ), INTENT( INOUT ) :: cdata
  TYPE ( l1qp_control_type ), INTENT( IN ) :: ccontrol
  TYPE ( l1qp_inform_type ), INTENT( INOUT ) :: cinform

!  local variables

  TYPE ( f_l1qp_full_data_type ), pointer :: fdata
  TYPE ( f_l1qp_control_type ) :: fcontrol
  TYPE ( f_l1qp_inform_type ) :: finform
  LOGICAL :: f_indexing

!  copy control in

  CALL copy_control_in( ccontrol, fcontrol, f_indexing )

!  copy inform in

  CALL copy_inform_in( cinform, finform )

!  associate data pointer

  CALL C_F_POINTER( cdata, fdata )

!  deallocate workspace

  CALL f_l1qp_terminate( fdata, fcontrol, finform )

!  copy inform out

  CALL copy_inform_out( finform, cinform )

!  deallocate data

  DEALLOCATE( fdata ); cdata = C_NULL_PTR
  RETURN

  END SUBROUTINE l1qp_terminate
