#include <fintrf.h>

!  THIS VERSION: GALAHAD 5.6 - 2026-12-21 AT 10:51 GMT.
! SPDX-License-Identifier: BSD-3-Clause

!-*-*-*-  G A L A H A D _ L P _ M A T L A B _ T Y P E S   M O D U L E  -*-*-

!  Copyright reserved, Gould/Orban/Toint, for GALAHAD productions
!  Principal author: Nick Gould

!  History -
!   originally released with GALAHAD Version 5.6. December 21st, 2026

!  For full documentation, see
!   http://galahad.rl.ac.uk/galahad-www/specs.html

    MODULE GALAHAD_LP_MATLAB_TYPES

!  provide control and inform values for Matlab interfaces to LP

      USE GALAHAD_MATLAB
      USE GALAHAD_SCALE_MATLAB_TYPES, ONLY: SCALE_pointer_type,                &
            SCALE_matlab_control_set, SCALE_matlab_control_get,                &
            SCALE_matlab_inform_create, SCALE_matlab_inform_get
      USE GALAHAD_PRESOLVE_MATLAB_TYPES, ONLY: PRESOLVE_pointer_type,          &
            PRESOLVE_matlab_control_set, PRESOLVE_matlab_control_get,          &
            PRESOLVE_matlab_inform_create, PRESOLVE_matlab_inform_get
      USE GALAHAD_LPA_MATLAB_TYPES, ONLY: LPA_pointer_type,                    &
            LPA_matlab_control_set, LPA_matlab_control_get,                    &
            LPA_matlab_inform_create, LPA_matlab_inform_get
      USE GALAHAD_LPB_MATLAB_TYPES, ONLY: LPB_pointer_type,                    &
            LPB_matlab_control_set, LPB_matlab_control_get,                    &
            LPB_matlab_inform_create, LPB_matlab_inform_get
      USE GALAHAD_DQP_MATLAB_TYPES, ONLY: DQP_pointer_type,                    &
            DQP_matlab_control_set, DQP_matlab_control_get,                    &
            DQP_matlab_inform_create, DQP_matlab_inform_get
      USE GALAHAD_LP_double, ONLY: LP_control_type, LP_inform_type

      IMPLICIT NONE

      PRIVATE
      PUBLIC :: LP_matlab_control_set, LP_matlab_control_get,                  &
                LP_matlab_inform_create, LP_matlab_inform_get

!--------------------
!   P r e c i s i o n
!--------------------

      INTEGER, PARAMETER :: wp = KIND( 1.0D+0 )

!----------------------
!   P a r a m e t e r s
!----------------------

      INTEGER, PARAMETER :: slen = 30

!--------------------------
!  Derived type definitions
!--------------------------

      TYPE, PUBLIC :: LP_time_pointer_type
        mwPointer :: pointer
        mwPointer :: total, presolve, scale, solve
        mwPointer :: clock_total, clock_presolve, clock_scale, clock_solve
      END TYPE

      TYPE, PUBLIC :: LP_pointer_type
        mwPointer :: pointer
        mwPointer :: status, alloc_status, bad_alloc
        mwPointer :: obj, primal_infeasibility, dual_infeasibility
        mwPointer :: complementary_slackness, iter
        TYPE ( LP_time_pointer_type ) :: time_pointer
        TYPE ( SCALE_pointer_type ) :: SCALE_pointer
        TYPE ( PRESOLVE_pointer_type ) :: PRESOLVE_pointer
        TYPE ( LPA_pointer_type ) :: LPA_pointer
        TYPE ( LPB_pointer_type ) :: LPB_pointer
        TYPE ( DQP_pointer_type ) :: DLP_pointer
      END TYPE
    CONTAINS

!-*-  L P _ M A T L A B _ C O N T R O L _ S E T  S U B R O U T I N E   -*-

      SUBROUTINE LP_matlab_control_set( ps, LP_control, len )

!  --------------------------------------------------------------

!  Set matlab control arguments from values provided to LP

!  Arguments

!  ps - given pointer to the structure
!  LP_control - LP control structure
!  len - length of any character component

!  --------------------------------------------------------------

      mwPointer :: ps
      mwSize :: len
      TYPE ( LP_control_type ) :: LP_control

!  local variables

      INTEGER :: j, nfields
      mwPointer :: pc, mxGetField
      mwSize :: mxGetNumberOfFields
      LOGICAL :: mxIsStruct
      CHARACTER ( LEN = slen ) :: name, mxGetFieldNameByNumber

      nfields = mxGetNumberOfFields( ps )
      DO j = 1, nfields
        name = mxGetFieldNameByNumber( ps, j )
        SELECT CASE ( TRIM( name ) )
        CASE( 'error' )
          CALL MATLAB_get_value( ps, 'error',                                  &
                                 pc, LP_control%error )
        CASE( 'out' )
          CALL MATLAB_get_value( ps, 'out',                                    &
                                 pc, LP_control%out )
        CASE( 'print_level' )
          CALL MATLAB_get_value( ps, 'print_level',                            &
                                 pc, LP_control%print_level )
        CASE( 'scale' )
          CALL MATLAB_get_value( ps, 'scale',                                  &
                                 pc, LP_control%scale )
        CASE( 'sif_file_device' )
          CALL MATLAB_get_value( ps, 'sif_file_device',                        &
                                 pc, LP_control%sif_file_device )
        CASE( 'infinity' )
          CALL MATLAB_get_value( ps, 'infinity',                               &
                                 pc, LP_control%infinity )
        CASE( 'presolve' )
          CALL MATLAB_get_value( ps, 'presolve',                               &
                                 pc, LP_control%presolve )
        CASE( 'space_critical' )
          CALL MATLAB_get_value( ps, 'space_critical',                         &
                                 pc, LP_control%space_critical )
        CASE( 'deallocate_error_fatal' )
          CALL MATLAB_get_value( ps, 'deallocate_error_fatal',                 &
                                 pc, LP_control%deallocate_error_fatal )
        CASE( 'generate_sif_file' )
          CALL MATLAB_get_value( ps, 'generate_sif_file',                      &
                                 pc, LP_control%generate_sif_file )
        CASE( 'sif_file_name' )
          CALL galmxGetCharacter( ps, 'sif_file_name',                         &
                                  pc, LP_control%sif_file_name, len )
        CASE( 'prefix' )
          CALL galmxGetCharacter( ps, 'prefix',                                &
                                  pc, LP_control%prefix, len )
        CASE( 'SCALE_control' )
          pc = mxGetField( ps, 1_mwi_, 'SCALE_control' )
          IF ( .NOT. mxIsStruct( pc ) )                                        &
            CALL mexErrMsgTxt( ' component SCALE_control must be a structure' )
          CALL SCALE_matlab_control_set( pc, LP_control%SCALE_control, len )
        CASE( 'PRESOLVE_control' )
          pc = mxGetField( ps, 1_mwi_, 'PRESOLVE_control' )
          IF ( .NOT. mxIsStruct( pc ) )                                        &
           CALL mexErrMsgTxt( ' component PRESOLVE_control must be a structure')
          CALL PRESOLVE_matlab_control_set( pc,                                &
                                            LP_control%PRESOLVE_control, len )
        CASE( 'LPA_control' )
          pc = mxGetField( ps, 1_mwi_, 'LPA_control' )
          IF ( .NOT. mxIsStruct( pc ) )                                        &
            CALL mexErrMsgTxt( ' component LPA_control must be a structure' )
          CALL LPA_matlab_control_set( pc, LP_control%LPA_control, len )
        CASE( 'LPB_control' )
          pc = mxGetField( ps, 1_mwi_, 'LPB_control' )
          IF ( .NOT. mxIsStruct( pc ) )                                        &
            CALL mexErrMsgTxt( ' component LPB_control must be a structure' )
          CALL LPB_matlab_control_set( pc, LP_control%LPB_control, len )
        CASE( 'DLP_control' )
          pc = mxGetField( ps, 1_mwi_, 'DLP_control' )
          IF ( .NOT. mxIsStruct( pc ) )                                        &
            CALL mexErrMsgTxt( ' component DLP_control must be a structure' )
          CALL DQP_matlab_control_set( pc, LP_control%DLP_control, len )
        END SELECT
      END DO

      RETURN

!  End of subroutine LP_matlab_control_set

      END SUBROUTINE LP_matlab_control_set

!-*-  L P _ M A T L A B _ C O N T R O L _ G E T  S U B R O U T I N E   -*-

      SUBROUTINE LP_matlab_control_get( struct, LP_control, name )

!  --------------------------------------------------------------

!  Get matlab control arguments from values provided to LP

!  Arguments

!  struct - pointer to the structure for which this will be a component
!  LP_control - LP control structure
!  name - name of component of the structure

!  --------------------------------------------------------------

      mwPointer :: struct
      TYPE ( LP_control_type ) :: LP_control
      CHARACTER ( len = * ), OPTIONAL :: name

!  local variables

      mwPointer :: mxCreateStructMatrix
      mwPointer :: pointer

      INTEGER * 4, PARAMETER :: ninform = 17
      CHARACTER ( LEN = 31 ), PARAMETER :: finform( ninform ) = (/             &
         'error                          ', 'out                            ', &
         'print_level                    ', 'scale                          ', &
         'sif_file_device                ', 'infinity                       ', &
         'presolve                       ', 'space_critical                 ', &
         'deallocate_error_fatal         ', 'generate_sif_file              ', &
         'sif_file_name                  ', 'prefix                         ', &
         'SCALE_control                  ', 'PRESOLVE_control               ', &
         'LPA_control                    ', 'LPB_control                    ', &
         'DLP_control                    ' /)

!  create the structure

      IF ( PRESENT( name ) ) THEN
        CALL MATLAB_create_substructure( struct, name, pointer,                &
                                         ninform, finform )
      ELSE
        struct = mxCreateStructMatrix( 1_mws_, 1_mws_, ninform, finform )
        pointer = struct
      END IF

!  create the components and get the values

      CALL MATLAB_fill_component( pointer, 'error',                            &
                                  LP_control%error )
      CALL MATLAB_fill_component( pointer, 'out',                              &
                                  LP_control%out )
      CALL MATLAB_fill_component( pointer, 'print_level',                      &
                                  LP_control%print_level )
      CALL MATLAB_fill_component( pointer, 'scale',                            &
                                  LP_control%scale )
      CALL MATLAB_fill_component( pointer, 'sif_file_device',                  &
                                  LP_control%sif_file_device )
      CALL MATLAB_fill_component( pointer, 'infinity',                         &
                                  LP_control%infinity )
      CALL MATLAB_fill_component( pointer, 'presolve',                         &
                                  LP_control%presolve )
      CALL MATLAB_fill_component( pointer, 'space_critical',                   &
                                  LP_control%space_critical )
      CALL MATLAB_fill_component( pointer, 'deallocate_error_fatal',           &
                                  LP_control%deallocate_error_fatal )
      CALL MATLAB_fill_component( pointer, 'generate_sif_file',                &
                                  LP_control%generate_sif_file )
      CALL MATLAB_fill_component( pointer, 'sif_file_name',                    &
                                  LP_control%sif_file_name )
      CALL MATLAB_fill_component( pointer, 'prefix',                           &
                                  LP_control%prefix )

!  create the components of sub-structure SCALE_control

      CALL SCALE_matlab_control_get( pointer, LP_control%SCALE_control,        &
                                     'SCALE_control' )

!  create the components of sub-structure PRESOLVE_control

      CALL PRESOLVE_matlab_control_get( pointer, LP_control%PRESOLVE_control,  &
                                        'PRESOLVE_control' )

!  create the components of sub-structure LPA_control

      CALL LPA_matlab_control_get( pointer, LP_control%LPA_control,            &
                                   'LPA_control' )

!  create the components of sub-structure LPB_control

      CALL LPB_matlab_control_get( pointer, LP_control%LPB_control,            &
                                   'LPB_control' )

!  create the components of sub-structure DLP_control

      CALL DQP_matlab_control_get( pointer, LP_control%DLP_control,            &
                                   'DLP_control' )

      RETURN

!  End of subroutine LP_matlab_control_get

      END SUBROUTINE LP_matlab_control_get

!-*- L P _ M A T L A B _ I N F O R M _ C R E A T E  S U B R O U T I N E  -*-

      SUBROUTINE LP_matlab_inform_create( struct, LP_pointer, name )

!  --------------------------------------------------------------

!  Create matlab pointers to hold LP_inform values

!  Arguments

!  struct - pointer to the structure for which this will be a component
!  LP_pointer - LP pointer sub-structure
!  name - optional name of component of the structure (root of structure if
!         absent)

!  --------------------------------------------------------------

      mwPointer :: struct
      TYPE ( LP_pointer_type ) :: LP_pointer
      CHARACTER ( len = * ), OPTIONAL :: name

!  local variables

      mwPointer :: mxCreateStructMatrix

      INTEGER * 4, PARAMETER :: ninform = 14
      CHARACTER ( LEN = 24 ), PARAMETER :: finform( ninform ) = (/             &
           'status                  ', 'alloc_status            ',             &
           'bad_alloc               ', 'obj                     ',             &
           'primal_infeasibility    ', 'dual_infeasibility      ',             &
           'complementary_slackness ', 'iter                    ',             &
           'time                    ', 'SCALE_inform            ',             &
           'PRESOLVE_inform         ', 'LPA_inform              ',             &
           'LPB_inform              ', 'DLP_inform              ' /)
      INTEGER * 4, PARAMETER :: t_ninform = 8
      CHARACTER ( LEN = 21 ), PARAMETER :: t_finform( t_ninform ) = (/         &
           'total                ', 'presolve             ',                   &
           'scale                ', 'solve                ',                   &
           'clock_total          ', 'clock_presolve       ',                   &
           'clock_scale          ', 'clock_solve          '         /)

!  create the structure

      IF ( PRESENT( name ) ) THEN
        CALL MATLAB_create_substructure( struct, name, LP_pointer%pointer,     &
                                         ninform, finform )
      ELSE
        struct = mxCreateStructMatrix( 1_mws_, 1_mws_, ninform, finform )
        LP_pointer%pointer = struct
      END IF

!  Define the components of the structure

      CALL MATLAB_create_integer_component( LP_pointer%pointer,                &
        'status', LP_pointer%status )
      CALL MATLAB_create_integer_component( LP_pointer%pointer,                &
         'alloc_status', LP_pointer%alloc_status )
      CALL MATLAB_create_char_component( LP_pointer%pointer,                   &
        'bad_alloc', LP_pointer%bad_alloc )
      CALL MATLAB_create_real_component( LP_pointer%pointer,                   &
        'obj', LP_pointer%obj )
      CALL MATLAB_create_real_component( LP_pointer%pointer,                   &
         'primal_infeasibility', LP_pointer%primal_infeasibility )
      CALL MATLAB_create_real_component( LP_pointer%pointer,                   &
         'dual_infeasibility', LP_pointer%dual_infeasibility )
      CALL MATLAB_create_real_component( LP_pointer%pointer,                   &
         'complementary_slackness', LP_pointer%complementary_slackness )
      CALL MATLAB_create_integer_component( LP_pointer%pointer,                &
        'iter', LP_pointer%iter )

!  Define the components of sub-structure time

      CALL MATLAB_create_substructure( LP_pointer%pointer,                     &
        'time', LP_pointer%time_pointer%pointer, t_ninform, t_finform )
      CALL MATLAB_create_real_component( LP_pointer%time_pointer%pointer,      &
        'total', LP_pointer%time_pointer%total )
      CALL MATLAB_create_real_component( LP_pointer%time_pointer%pointer,      &
        'presolve', LP_pointer%time_pointer%presolve )
      CALL MATLAB_create_real_component( LP_pointer%time_pointer%pointer,      &
        'scale', LP_pointer%time_pointer%scale )
      CALL MATLAB_create_real_component( LP_pointer%time_pointer%pointer,      &
        'solve', LP_pointer%time_pointer%solve )
      CALL MATLAB_create_real_component( LP_pointer%time_pointer%pointer,      &
        'clock_total', LP_pointer%time_pointer%clock_total )
      CALL MATLAB_create_real_component( LP_pointer%time_pointer%pointer,      &
        'clock_presolve', LP_pointer%time_pointer%clock_presolve )
      CALL MATLAB_create_real_component( LP_pointer%time_pointer%pointer,      &
        'clock_scale', LP_pointer%time_pointer%clock_scale )
      CALL MATLAB_create_real_component( LP_pointer%time_pointer%pointer,      &
        'clock_solve', LP_pointer%time_pointer%clock_solve )

!  Define the components of sub-structure SCALE_inform

      CALL SCALE_matlab_inform_create( LP_pointer%pointer,                     &
                                       LP_pointer%SCALE_pointer, 'SCALE_inform')

!  Define the components of sub-structure PRESOLVE_inform

      CALL PRESOLVE_matlab_inform_create( LP_pointer%pointer,                  &
                                          LP_pointer%PRESOLVE_pointer,         &
                                         'PRESOLVE_inform' )

!  Define the components of sub-structure LPA_inform

      CALL LPA_matlab_inform_create( LP_pointer%pointer,                       &
                                     LP_pointer%LPA_pointer, 'LPA_inform' )

!  Define the components of sub-structure LPB_inform

      CALL LPB_matlab_inform_create( LP_pointer%pointer,                       &
                                     LP_pointer%LPB_pointer, 'LPB_inform' )

!  Define the components of sub-structure DLP_inform

      CALL DQP_matlab_inform_create( LP_pointer%pointer,                       &
                                     LP_pointer%DLP_pointer, 'DLP_inform' )

      RETURN

!  End of subroutine LP_matlab_inform_create

      END SUBROUTINE LP_matlab_inform_create

!-*-*-  L P _ M A T L A B _ I N F O R M _ G E T   S U B R O U T I N E   -*-*-

      SUBROUTINE LP_matlab_inform_get( LP_inform, LP_pointer )

!  --------------------------------------------------------------

!  Set LP_inform values from matlab pointers

!  Arguments

!  LP_inform - LP inform structure
!  LP_pointer - LP pointer structure

!  --------------------------------------------------------------

      TYPE ( LP_inform_type ) :: LP_inform
      TYPE ( LP_pointer_type ) :: LP_pointer

!  local variables

      mwPointer :: mxGetPr

      CALL MATLAB_copy_to_ptr( LP_inform%status,                               &
                               mxGetPr( LP_pointer%status ) )
      CALL MATLAB_copy_to_ptr( LP_inform%alloc_status,                         &
                               mxGetPr( LP_pointer%alloc_status ) )
      CALL MATLAB_copy_to_ptr( LP_pointer%pointer,                             &
                               'bad_alloc', LP_inform%bad_alloc )
      CALL MATLAB_copy_to_ptr( LP_inform%obj,                                  &
                               mxGetPr( LP_pointer%obj ) )
      CALL MATLAB_copy_to_ptr( LP_inform%primal_infeasibility,                 &
                               mxGetPr( LP_pointer%primal_infeasibility ) )
      CALL MATLAB_copy_to_ptr( LP_inform%dual_infeasibility,                   &
                               mxGetPr( LP_pointer%dual_infeasibility ) )
      CALL MATLAB_copy_to_ptr( LP_inform%complementary_slackness,              &
                               mxGetPr( LP_pointer%complementary_slackness ) )
      CALL MATLAB_copy_to_ptr( LP_inform%iter,                                 &
                               mxGetPr( LP_pointer%iter ) )

!  time components

      CALL MATLAB_copy_to_ptr( REAL( LP_inform%time%total, wp ),               &
                               mxGetPr( LP_pointer%time_pointer%total ) )
      CALL MATLAB_copy_to_ptr( REAL( LP_inform%time%presolve, wp ),            &
                               mxGetPr( LP_pointer%time_pointer%presolve ) )
      CALL MATLAB_copy_to_ptr( REAL( LP_inform%time%scale, wp ),               &
                               mxGetPr( LP_pointer%time_pointer%scale ) )
      CALL MATLAB_copy_to_ptr( REAL( LP_inform%time%solve, wp ),               &
                               mxGetPr( LP_pointer%time_pointer%solve ) )
      CALL MATLAB_copy_to_ptr( REAL( LP_inform%time%clock_total, wp ),         &
                           mxGetPr( LP_pointer%time_pointer%clock_total ) )
      CALL MATLAB_copy_to_ptr( REAL( LP_inform%time%clock_presolve, wp ),      &
                           mxGetPr( LP_pointer%time_pointer%clock_presolve ) )
      CALL MATLAB_copy_to_ptr( REAL( LP_inform%time%clock_scale, wp ),         &
                           mxGetPr( LP_pointer%time_pointer%clock_scale ) )
      CALL MATLAB_copy_to_ptr( REAL( LP_inform%time%clock_solve, wp ),         &
                           mxGetPr( LP_pointer%time_pointer%clock_solve ) )

!  scale and presolve strategies

      CALL SCALE_matlab_inform_get( LP_inform%SCALE_inform,                    &
                                    LP_pointer%SCALE_pointer )
      CALL PRESOLVE_matlab_inform_get( LP_inform%PRESOLVE_inform,              &
                                       LP_pointer%PRESOLVE_pointer )

!  linear programming solvers

      CALL LPA_matlab_inform_get( LP_inform%LPA_inform,                        &
                                  LP_pointer%LPA_pointer )
      CALL LPB_matlab_inform_get( LP_inform%LPB_inform,                        &
                                  LP_pointer%LPB_pointer )
      CALL DQP_matlab_inform_get( LP_inform%DLP_inform,                        &
                                  LP_pointer%DLP_pointer )

      RETURN

!  End of subroutine LP_matlab_inform_get

      END SUBROUTINE LP_matlab_inform_get

!-*-*-*-  E N D  o f  G A L A H A D _ L P _ T Y P E S   M O D U L E  -*-*-*-

    END MODULE GALAHAD_LP_MATLAB_TYPES
