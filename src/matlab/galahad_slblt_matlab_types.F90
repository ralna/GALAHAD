#include <fintrf.h>

!  THIS VERSION: GALAHAD 5.6 - 2027-01-01 AT 12:57 GMT.
!  SPDX-License-Identifier: BSD-3-Clause

!-*-*-  G A L A H A D _ S L B L T _ M A T L A B _ T Y P E S   M O D U L E  -*-*-

!  Copyright reserved, Gould/Orban/Toint, for GALAHAD productions
!  Principal author: Nick Gould

!  History -
!   originally released with GALAHAD Version 5.6. December 12th, 2026

!  For full documentation, see
!   http://galahad.rl.ac.uk/galahad-www/specs.html

    MODULE GALAHAD_SLBLT_MATLAB_TYPES

!  provide control and inform values for Matlab interfaces to SLBLT

      USE GALAHAD_MATLAB
      USE GALAHAD_SLBLT_double, ONLY: SLBLT_control_type, SLBLT_inform_type
      USE GALAHAD_NODEND_MATLAB_TYPES

      IMPLICIT NONE

      PRIVATE
      PUBLIC :: SLBLT_matlab_control_set, SLBLT_matlab_control_get,            &
                SLBLT_matlab_inform_create, SLBLT_matlab_inform_get

!--------------------
!   P r e c i s i o n
!--------------------

      INTEGER, PARAMETER :: wp = KIND( 1.0D+0 )
      INTEGER, PARAMETER :: long = SELECTED_INT_KIND( 18 )

!----------------------
!   P a r a m e t e r s
!----------------------

      INTEGER, PARAMETER :: slen = 30

!--------------------------
!  Derived type definitions
!--------------------------

      TYPE, PUBLIC :: SLBLT_pointer_type
        mwPointer :: pointer, status, alloc_status, bad_alloc, matrix_dup
        mwPointer :: matrix_missing_diag, matrix_outrange, matrix_rank
        mwPointer :: maxdepth, maxfront, maxsupernode, num_delay, num_factor
        mwPointer :: num_flops, num_neg, num_sup, num_two, not_first_pass
        mwPointer :: not_second_pass, nparts, flops
        TYPE ( NODEND_pointer_type ) :: NODEND_pointer
      END TYPE

    CONTAINS

!-*-  S L B L T _ M A T L A B _ C O N T R O L _ S E T  S U B R O U T I N E   -*-

      SUBROUTINE SLBLT_matlab_control_set( ps, SLBLT_control, len )

!  --------------------------------------------------------------

!  Set matlab control arguments from values provided to SLBLT

!  Arguments

!  ps - given pointer to the structure
!  SLBLT_control - SLBLT control structure
!  len - length of any character component

!  --------------------------------------------------------------

      mwPointer :: ps
      mwSize :: len
      TYPE ( SLBLT_control_type ) :: SLBLT_control

!  local variables

      INTEGER :: i, nfields
      mwPointer :: pc, mxGetField
      mwSize :: mxGetNumberOfFields
      LOGICAL :: mxIsStruct
      REAL ( KIND = wp ) :: rvalue
      CHARACTER ( LEN = slen ) :: name, mxGetFieldNameByNumber

      nfields = mxGetNumberOfFields( ps )
      DO i = 1, nfields
        name = mxGetFieldNameByNumber( ps, i )
        SELECT CASE ( TRIM( name ) )
        CASE( 'print_level' )
          CALL MATLAB_get_value( ps, 'print_level',                            &
                                 pc, SLBLT_control%print_level )
        CASE( 'out' )
          CALL MATLAB_get_value( ps, 'out',                                    &
                                 pc, SLBLT_control%out )
        CASE( 'error' )
          CALL MATLAB_get_value( ps, 'error',                                  &
                                 pc, SLBLT_control%error )
        CASE( 'warning' )
          CALL MATLAB_get_value( ps, 'warning',                                &
                                 pc, SLBLT_control%warning )
        CASE( 'ordering' )
          CALL MATLAB_get_value( ps, 'ordering',                               &
                                 pc, SLBLT_control%ordering )
        CASE( 'nemin' )
          CALL MATLAB_get_value( ps, 'nemin',                                  &
                                 pc, SLBLT_control%nemin )
        CASE( 'ignore_numa' )
          CALL MATLAB_get_value( ps, 'ignore_numa',                            &
                                 pc, SLBLT_control%ignore_numa )
        CASE( 'max_load_inbalance' )
          CALL MATLAB_get_value( ps, 'max_load_inbalance', pc, rvalue )
          SLBLT_control%max_load_inbalance = REAL( rvalue )
        CASE( 'scaling' )
          CALL MATLAB_get_value( ps, 'scaling',                                &
                                 pc, SLBLT_control%scaling )
        CASE( 'small_subtree_threshold' )
          CALL galmxGetLong( ps, 'small_subtree_threshold',                    &
                             pc, SLBLT_control%small_subtree_threshold )
        CASE( 'block_size' )
          CALL MATLAB_get_value( ps, 'block_size',                             &
                                 pc, SLBLT_control%block_size )
        CASE( 'action' )
          CALL MATLAB_get_value( ps, 'action',                                 &
                                 pc, SLBLT_control%action )
        CASE( 'posdef' )
          CALL MATLAB_get_value( ps, 'posdef',                                 &
                                 pc, SLBLT_control%posdef )
        CASE( 'pivot_method' )
          CALL MATLAB_get_value( ps, 'pivot_method',                           &
                                 pc, SLBLT_control%pivot_method )
        CASE( 'panel_width' )
          CALL MATLAB_get_value( ps, 'panel_width',                            &
                                 pc, SLBLT_control%panel_width )
        CASE( 'memory_release_threshold' )
          CALL galmxGetLong( ps, 'memory_release_threshold',                   &
                             pc, SLBLT_control%memory_release_threshold )
        CASE( 'blas_threads' )
          CALL MATLAB_get_value( ps, 'blas_threads',                           &
                                 pc, SLBLT_control%blas_threads )
        CASE( 'absolute_pivot_tolerance' )
          CALL MATLAB_get_value( ps, 'absolute_pivot_tolerance',               &
                                 pc, SLBLT_control%absolute_pivot_tolerance )
        CASE( 'relative_pivot_tolerance' )
          CALL MATLAB_get_value( ps, 'relative_pivot_tolerance',               &
                                 pc, SLBLT_control%relative_pivot_tolerance )
        CASE( 'multiplier' )
          CALL MATLAB_get_value( ps, 'multiplier',                             &
                                 pc, SLBLT_control%multiplier )
        CASE( 'min_loadbalance' )
          CALL MATLAB_get_value( ps, 'min_loadbalance', pc, rvalue )
          SLBLT_control%min_loadbalance = REAL( rvalue )
        CASE( 'failed_pivot_method' )
          CALL MATLAB_get_value( ps, 'failed_pivot_method',                    &
                                 pc, SLBLT_control%failed_pivot_method )
        CASE( 'NODEND_control' )
          pc = mxGetField( ps, 1_mwi_, 'NODEND_control' )
          IF ( .NOT. mxIsStruct( pc ) )                                        &
            CALL mexErrMsgTxt( ' component NODEND_control must be a structure' )
          CALL NODEND_matlab_control_set( pc, SLBLT_control%NODEND_control,    &
                                          len )
        END SELECT
      END DO

      RETURN

!  End of subroutine SLBLT_matlab_control_set

      END SUBROUTINE SLBLT_matlab_control_set

!-*-  S L B L T _ M A T L A B _ C O N T R O L _ G E T  S U B R O U T I N E   -*-

      SUBROUTINE SLBLT_matlab_control_get( struct, SLBLT_control, name )

!  --------------------------------------------------------------

!  Get matlab control arguments from values provided to SLBLT

!  Arguments

!  struct - pointer to the structure for which this will be a component
!  SLBLT_control - SLBLT control structure
!  name - name of component of the structure

!  --------------------------------------------------------------

      mwPointer :: struct
      TYPE ( SLBLT_control_type ) :: SLBLT_control
      CHARACTER ( len = * ), OPTIONAL :: name

!  local variables

      mwPointer :: mxCreateStructMatrix
      mwPointer :: pointer

      INTEGER * 4, PARAMETER :: ninform = 23
      CHARACTER ( LEN = 24 ), PARAMETER :: finform( ninform ) = (/             &
           'print_level             ', 'out                     ',             &
           'error                   ', 'warning                 ',             &
           'ordering                ', 'nemin                   ',             &
           'ignore_numa             ', 'max_load_inbalance      ',             &
           'scaling                 ', 'small_subtree_threshold ',             &
           'block_size              ', 'action                  ',             &
           'posdef                  ', 'pivot_method            ',             &
           'panel_width             ', 'memory_release_threshold',             &
           'blas_threads            ',                                         &
           'absolute_pivot_tolerance', 'relative_pivot_tolerance',             &
           'multiplier              ', 'min_loadbalance         ',             &
           'failed_pivot_method     ', 'NODEND_control          ' /)

!  create the structure

      IF ( PRESENT( name ) ) THEN
        CALL MATLAB_create_substructure( struct, name, pointer,                &
                                         ninform, finform )
      ELSE
        struct = mxCreateStructMatrix( 1_mws_, 1_mws_, ninform, finform )
        pointer = struct
      END IF

!  create the components and get the values

      CALL MATLAB_fill_component( pointer, 'print_level',                      &
                                  SLBLT_control%print_level )
      CALL MATLAB_fill_component( pointer, 'out',                              &
                                  SLBLT_control%out )
      CALL MATLAB_fill_component( pointer, 'error',                            &
                                  SLBLT_control%error )
      CALL MATLAB_fill_component( pointer, 'warning',                          &
                                  SLBLT_control%warning )
      CALL MATLAB_fill_component( pointer, 'ordering',                         &
                                  SLBLT_control%ordering )
      CALL MATLAB_fill_component( pointer, 'nemin',                            &
                                  SLBLT_control%nemin )
      CALL MATLAB_fill_component( pointer, 'ignore_numa',                      &
                                  SLBLT_control%ignore_numa )
      CALL MATLAB_fill_component( pointer, 'max_load_inbalance',               &
                                  REAL( SLBLT_control%max_load_inbalance,      &
                                        KIND = wp ) )
      CALL MATLAB_fill_component( pointer, 'scaling',                          &
                                  SLBLT_control%scaling )
      CALL MATLAB_fill_long_component( pointer, 'small_subtree_threshold',     &
                                       SLBLT_control%small_subtree_threshold )
      CALL MATLAB_fill_component( pointer, 'block_size',                       &
                                  SLBLT_control%block_size )
      CALL MATLAB_fill_component( pointer, 'action',                           &
                                  SLBLT_control%action )
      CALL MATLAB_fill_component( pointer, 'posdef',                           &
                                  SLBLT_control%posdef )
      CALL MATLAB_fill_component( pointer, 'pivot_method',                     &
                                  SLBLT_control%pivot_method )
      CALL MATLAB_fill_component( pointer, 'panel_width',                      &
                                  SLBLT_control%panel_width )
      CALL MATLAB_fill_long_component( pointer, 'memory_release_threshold',    &
                                       SLBLT_control%memory_release_threshold )
      CALL MATLAB_fill_component( pointer, 'blas_threads',                     &
                                  SLBLT_control%blas_threads )
      CALL MATLAB_fill_component( pointer, 'absolute_pivot_tolerance',         &
                                  SLBLT_control%absolute_pivot_tolerance )
      CALL MATLAB_fill_component( pointer, 'relative_pivot_tolerance',         &
                                  SLBLT_control%relative_pivot_tolerance )
      CALL MATLAB_fill_component( pointer, 'multiplier',                       &
                                  SLBLT_control%multiplier )
      CALL MATLAB_fill_component( pointer, 'min_loadbalance',                  &
                                  REAL( SLBLT_control%min_loadbalance,         &
                                        KIND = wp ) )
      CALL MATLAB_fill_component( pointer, 'failed_pivot_method',              &
                                  SLBLT_control%failed_pivot_method )

!  create the components of sub-structure NODEND_control

      CALL NODEND_matlab_control_get( pointer, SLBLT_control%NODEND_control,   &
                                      'NODEND_control' )
      RETURN

!  End of subroutine SLBLT_matlab_control_get

      END SUBROUTINE SLBLT_matlab_control_get

!-  S L B L T _ M A T L A B _ I N F O R M _ C R E A T E  S U B R O U T I N E  -

      SUBROUTINE SLBLT_matlab_inform_create( struct, SLBLT_pointer, name )

!  --------------------------------------------------------------

!  Create matlab pointers to hold SLBLT_inform values

!  Arguments

!  struct - pointer to the structure for which this will be a component
!  SLBLT_pointer - SLBLT pointer sub-structure
!  name - optional name of component of the structure (root of structure if
!         absent)

!  --------------------------------------------------------------

      mwPointer :: struct
      TYPE ( SLBLT_pointer_type ) :: SLBLT_pointer
      CHARACTER ( len = * ), OPTIONAL :: name

!  local variables

      mwPointer :: mxCreateStructMatrix

      INTEGER * 4, PARAMETER :: ninform = 21
      CHARACTER ( LEN = 24 ), PARAMETER :: finform( ninform ) = (/             &
           'status                  ', 'alloc_status            ',             &
           'bad_alloc               ', 'matrix_dup              ',             &
           'matrix_missing_diag     ', 'matrix_outrange         ',             &
           'matrix_rank             ', 'maxdepth                ',             &
           'maxfront                ', 'maxsupernode            ',             &
           'num_delay               ', 'num_factor              ',             &
           'num_flops               ', 'num_neg                 ',             &
           'num_sup                 ', 'num_two                 ',             &
           'not_first_pass          ', 'not_second_pass         ',             &
           'nparts                  ', 'flops                   ',             &
           'NODEND_inform           ' /)

!  create the structure

      IF ( PRESENT( name ) ) THEN
        CALL MATLAB_create_substructure( struct, name, SLBLT_pointer%pointer,  &
                                         ninform, finform )
      ELSE
        struct = mxCreateStructMatrix( 1_mws_, 1_mws_, ninform, finform )
        SLBLT_pointer%pointer = struct
      END IF

!  create the components

      CALL MATLAB_create_integer_component( SLBLT_pointer%pointer,             &
        'status', SLBLT_pointer%status )
      CALL MATLAB_create_integer_component( SLBLT_pointer%pointer,             &
        'alloc_status', SLBLT_pointer%alloc_status )
      CALL MATLAB_create_char_component( SLBLT_pointer%pointer,                &
        'bad_alloc', SLBLT_pointer%bad_alloc )
      CALL MATLAB_create_integer_component( SLBLT_pointer%pointer,             &
        'matrix_dup', SLBLT_pointer%matrix_dup )
      CALL MATLAB_create_integer_component( SLBLT_pointer%pointer,             &
        'matrix_missing_diag', SLBLT_pointer%matrix_missing_diag )
      CALL MATLAB_create_integer_component( SLBLT_pointer%pointer,             &
        'matrix_outrange', SLBLT_pointer%matrix_outrange )
      CALL MATLAB_create_integer_component( SLBLT_pointer%pointer,             &
        'matrix_rank', SLBLT_pointer%matrix_rank )
      CALL MATLAB_create_integer_component( SLBLT_pointer%pointer,             &
        'maxdepth', SLBLT_pointer%maxdepth )
      CALL MATLAB_create_integer_component( SLBLT_pointer%pointer,             &
        'maxfront', SLBLT_pointer%maxfront )
      CALL MATLAB_create_integer_component( SLBLT_pointer%pointer,             &
        'maxsupernode', SLBLT_pointer%maxsupernode )
      CALL MATLAB_create_integer_component( SLBLT_pointer%pointer,             &
        'num_delay', SLBLT_pointer%num_delay )
      CALL MATLAB_create_long_component( SLBLT_pointer%pointer,                &
        'num_factor', SLBLT_pointer%num_factor )
      CALL MATLAB_create_long_component( SLBLT_pointer%pointer,                &
        'num_flops', SLBLT_pointer%num_flops )
      CALL MATLAB_create_integer_component( SLBLT_pointer%pointer,             &
        'num_neg', SLBLT_pointer%num_neg )
      CALL MATLAB_create_integer_component( SLBLT_pointer%pointer,             &
        'num_sup', SLBLT_pointer%num_sup )
      CALL MATLAB_create_integer_component( SLBLT_pointer%pointer,             &
        'num_two', SLBLT_pointer%num_two )
      CALL MATLAB_create_integer_component( SLBLT_pointer%pointer,             &
        'not_first_pass', SLBLT_pointer%not_first_pass )
      CALL MATLAB_create_integer_component( SLBLT_pointer%pointer,             &
        'not_second_pass', SLBLT_pointer%not_second_pass )
      CALL MATLAB_create_integer_component( SLBLT_pointer%pointer,             &
        'nparts', SLBLT_pointer%nparts )
      CALL MATLAB_create_long_component( SLBLT_pointer%pointer,                &
        'flops', SLBLT_pointer%flops )

!  define the components of sub-structure NODEND_inform

      CALL NODEND_matlab_inform_create( SLBLT_pointer%pointer,                 &
                                        SLBLT_pointer%NODEND_pointer,          &
                                        'NODEND_inform' )
      RETURN

!  End of subroutine SLBLT_matlab_inform_create

      END SUBROUTINE SLBLT_matlab_inform_create

!-*-  S L B L T _ M A T L A B _ I N F O R M _ G E T   S U B R O U T I N E  -*-

      SUBROUTINE SLBLT_matlab_inform_get( SLBLT_inform, SLBLT_pointer )

!  --------------------------------------------------------------

!  Set SLBLT_inform values from matlab pointers

!  Arguments

!  SLBLT_inform - SLBLT inform structure
!  SLBLT_pointer - SLBLT pointer structure

!  --------------------------------------------------------------

      TYPE ( SLBLT_inform_type ) :: SLBLT_inform
      TYPE ( SLBLT_pointer_type ) :: SLBLT_pointer

!  local variables

      mwPointer :: mxGetPr

      CALL MATLAB_copy_to_ptr( SLBLT_inform%status,                            &
             mxGetPr( SLBLT_pointer%status ) )
      CALL MATLAB_copy_to_ptr( SLBLT_inform%alloc_status,                      &
             mxGetPr( SLBLT_pointer%alloc_status ) )
      CALL MATLAB_copy_to_ptr( SLBLT_pointer%pointer,                          &
             'bad_alloc', SLBLT_inform%bad_alloc )
      CALL MATLAB_copy_to_ptr( SLBLT_inform%matrix_dup,                        &
             mxGetPr( SLBLT_pointer%matrix_dup ) )
      CALL MATLAB_copy_to_ptr( SLBLT_inform%matrix_missing_diag,               &
             mxGetPr( SLBLT_pointer%matrix_missing_diag ) )
      CALL MATLAB_copy_to_ptr( SLBLT_inform%matrix_outrange,                   &
             mxGetPr( SLBLT_pointer%matrix_outrange ) )
      CALL MATLAB_copy_to_ptr( SLBLT_inform%matrix_rank,                       &
             mxGetPr( SLBLT_pointer%matrix_rank ) )
      CALL MATLAB_copy_to_ptr( SLBLT_inform%maxdepth,                          &
             mxGetPr( SLBLT_pointer%maxdepth ) )
      CALL MATLAB_copy_to_ptr( SLBLT_inform%maxfront,                          &
             mxGetPr( SLBLT_pointer%maxfront ) )
      CALL MATLAB_copy_to_ptr( SLBLT_inform%maxsupernode,                      &
             mxGetPr( SLBLT_pointer%maxsupernode ) )
      CALL MATLAB_copy_to_ptr( SLBLT_inform%num_delay,                         &
             mxGetPr( SLBLT_pointer%num_delay ) )
      CALL galmxCopyLongToPtr( SLBLT_inform%num_factor,                        &
             mxGetPr( SLBLT_pointer%num_factor ) )
      CALL galmxCopyLongToPtr( SLBLT_inform%num_flops,                         &
             mxGetPr( SLBLT_pointer%num_flops ) )
      CALL MATLAB_copy_to_ptr( SLBLT_inform%num_neg,                           &
             mxGetPr( SLBLT_pointer%num_neg ) )
      CALL MATLAB_copy_to_ptr( SLBLT_inform%num_sup,                           &
             mxGetPr( SLBLT_pointer%num_sup ) )
      CALL MATLAB_copy_to_ptr( SLBLT_inform%num_two,                           &
             mxGetPr( SLBLT_pointer%num_two ) )
      CALL MATLAB_copy_to_ptr( SLBLT_inform%not_first_pass,                    &
             mxGetPr( SLBLT_pointer%not_first_pass ) )
      CALL MATLAB_copy_to_ptr( SLBLT_inform%not_second_pass,                   &
             mxGetPr( SLBLT_pointer%not_second_pass ) )
      CALL MATLAB_copy_to_ptr( SLBLT_inform%nparts,                            &
             mxGetPr( SLBLT_pointer%nparts ) )
      CALL galmxCopyLongToPtr( SLBLT_inform%flops,                             &
             mxGetPr( SLBLT_pointer%flops ) )

!  nested-dissection ordering

      CALL NODEND_matlab_inform_get( SLBLT_inform%NODEND_inform,               &
                                     SLBLT_pointer%NODEND_pointer )
      RETURN

!  End of subroutine SLBLT_matlab_inform_get

      END SUBROUTINE SLBLT_matlab_inform_get

!-*-*-  E N D  o f  G A L A H A D _ S L B L T _ T Y P E S   M O D U L E  -*-*-

    END MODULE GALAHAD_SLBLT_MATLAB_TYPES
