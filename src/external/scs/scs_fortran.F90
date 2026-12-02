! THIS VERSION: GALAHAD 5.6 - 2026-12-01 AT 15:52 GMT.

#include "galahad_modules.h"

!-*-*-*-*-*-*-*-*-*-  G A L A H A D  -  S C S    M O D U L E -*-*-*-*-*-*-*-*-

!  module to provide Fortran interfaces to the C functions of SCS
!  (https://github.com/cvxgrp/scs). scs_int and scs_float correspond to
!  ipc_ and rpc_, and must match the integer and real types for which SCS
!  was built

!  Copyright reserved, GALAHAD productions
!  Principal authors: Alexis Montoison, Nick Gould and their pet AIs

!  History -
!   originally released in GALAHAD Version 5.6. August 10th 2026

  MODULE GALAHAD_SCS_precision

    USE GALAHAD_KINDS_precision, ONLY: ipc_
    USE, INTRINSIC :: ISO_C_BINDING, ONLY: C_PTR
    USE SCS_TYPES_precision, ONLY: ScsData, ScsCone, ScsSettings,              &
                                   ScsSolution, ScsInfo

    IMPLICIT NONE ( TYPE, EXTERNAL )

    PRIVATE
    PUBLIC :: scs_init, scs_update, scs_solve, scs_finish, scs,                &
              scs_set_default_settings, scs_version

!----------------------
!   I n t e r f a c e s
!----------------------

!  interface blocks for the C functions

    INTERFACE

!---------------------------------------------
! scs_init
!---------------------------------------------

!  Initialize SCS and allocate memory.

!  All the inputs must be already allocated in memory before calling. After
!  this function returns then the memory associated with d, k and stgs
!  can be freed as SCS maintains deep copies of these internally.

!  It performs:
!  - data and settings validation
!  - problem data scaling
!  - automatic parameters tuning (if enabled)
!  - setup linear system solver:
!       - direct solver: KKT matrix factorization is performed here
!       - indirect solver: KKT matrix preconditioning is performed here.

!  d - Problem data.
!  k - Cone data.
!  stgs - SCS solve settings.
!  returns the solver workspace (C_NULL_PTR on failure).

      FUNCTION scs_init( d, k, stgs ) RESULT( init )                           &
                         BIND( C, NAME = "scs_init" )
        IMPORT :: ScsData, ScsCone, ScsSettings, C_PTR
        TYPE ( ScsData ), INTENT( IN ) :: d
        TYPE ( ScsCone ), INTENT( IN ) :: k
        TYPE ( ScsSettings ), INTENT( IN ) :: stgs
        TYPE ( C_PTR ) :: init
      END FUNCTION scs_init

!---------------------------------------------
! scs_update
!---------------------------------------------

!  Update the b vector, c vector, or both, before another solve call.

!  After a solve we can reuse the SCS workspace in another solve if the only
!  problem data that has changed are the b and c vectors.

!  w - SCS workspace from scs_init (modified in-place).
!  b - New b vector (C_NULL_PTR if unchanged).
!  c - New c vector (C_NULL_PTR if unchanged).
!  returns 0 if update successful.

      FUNCTION scs_update( w, b, c ) RESULT( update )                          &
                           BIND( C, NAME = "scs_update" )
        IMPORT :: C_PTR, ipc_
        TYPE ( C_PTR ), VALUE :: w
        TYPE ( C_PTR ), VALUE :: b
        TYPE ( C_PTR ), VALUE :: c
        INTEGER ( KIND = ipc_ ) :: update
      END FUNCTION scs_update

!---------------------------------------------
! scs_solve
!---------------------------------------------

!  Solve quadratic cone program initialized by scs_init.

!  w - Workspace allocated by scs_init.
!  sol - Solution will be stored here. If members x, y, s are C_NULL_PTR
!        then SCS will allocate memory for them which must be freed by the
!        caller.
!  info - Information about the solve will be stored here.
!  warm_start - Whether to use the entries of sol as warm-start for
!               the solve.
!  returns the exit flag, one of the SCS_... values in SCS_TYPES.

      FUNCTION scs_solve( w, sol, info, warm_start ) RESULT( solve )           &
                          BIND( C, NAME = "scs_solve" )
        IMPORT :: C_PTR, ScsSolution, ScsInfo, ipc_
        TYPE ( C_PTR ), VALUE :: w
        TYPE ( ScsSolution ), INTENT( INOUT ) :: sol
        TYPE ( ScsInfo ), INTENT( INOUT ) :: info
        INTEGER ( KIND = ipc_ ), VALUE :: warm_start
        INTEGER ( KIND = ipc_ ) :: solve
      END FUNCTION scs_solve

!---------------------------------------------
! scs_finish
!---------------------------------------------

!  Clean up allocated SCS workspace.

!  w - Workspace allocated by scs_init, will be deallocated.

      SUBROUTINE scs_finish( w ) BIND( C, NAME = "scs_finish" )
        IMPORT :: C_PTR
        TYPE ( C_PTR ), VALUE :: w
      END SUBROUTINE scs_finish

!---------------------------------------------
! scs
!---------------------------------------------

!  Solve quadratic cone program defined by data in d and cone k.

!  All the inputs must already be allocated in memory before calling.

!  d - Problem data.
!  k - Cone data.
!  stgs - SCS solver settings.
!  sol - Solution will be stored here. If members x, y, s are C_NULL_PTR
!        then SCS will allocate memory for them.
!  info - Information about the solve will be stored here.
!  returns the exit flag, one of the SCS_... values in SCS_TYPES.

      FUNCTION scs( d, k, stgs, sol, info ) RESULT( scs_ret )                  &
                    BIND( C, NAME = "scs" )
        IMPORT :: ScsData, ScsCone, ScsSettings, ScsSolution, ScsInfo, ipc_
        TYPE ( ScsData ), INTENT( IN ) :: d
        TYPE ( ScsCone ), INTENT( IN ) :: k
        TYPE ( ScsSettings ), INTENT( IN ) :: stgs
        TYPE ( ScsSolution ), INTENT( INOUT ) :: sol
        TYPE ( ScsInfo ), INTENT( INOUT ) :: info
        INTEGER ( KIND = ipc_ ) :: scs_ret
      END FUNCTION scs

!---------------------------------------------
! scs_set_default_settings
!---------------------------------------------

!  Helper function to set all settings to default values.

!  stgs - Settings struct that will be populated.

      SUBROUTINE scs_set_default_settings( stgs )                              &
                   BIND( C, NAME = "scs_set_default_settings" )
        IMPORT :: ScsSettings
        TYPE ( ScsSettings ), INTENT( OUT ) :: stgs
      END SUBROUTINE scs_set_default_settings

!---------------------------------------------
! scs_version
!---------------------------------------------

!  Helper function that returns the current version of SCS as a pointer to
!  a null-terminated C string (use C_F_POINTER to access it).

      FUNCTION scs_version( ) RESULT( version )                                &
                            BIND( C, NAME = "scs_version" )
        IMPORT :: C_PTR
        TYPE ( C_PTR ) :: version
      END FUNCTION scs_version

    END INTERFACE

!  End of module GALAHAD_SCS

  END MODULE GALAHAD_SCS_precision
