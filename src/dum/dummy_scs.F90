! THIS VERSION: GALAHAD 5.6 - 2026-12-13 AT 12:39 GMT.

#include "galahad_modules.h"

!-*-*-*-*-  G A L A H A D  -  D U M M Y   S C S   F U N C T I O N S  -*-*-*-*-

!  Dummy (stub) versions of the C functions of SCS used by GALAHAD, for when
!  SCS (https://github.com/cvxgrp/scs) is not available. They provide the
!  C symbols scs_init, scs_update, scs_solve, scs_finish, scs,
!  scs_set_default_settings and scs_version. Functions that return an SCS
!  exit flag return - 199 (GALAHAD_unavailable_solver), and those that
!  return pointers return C_NULL_PTR, so that scs_version( ) may be used to
!  determine whether SCS is present.

!  The pointer results of scs_init and scs_version are declared as
!  INTEGER( C_INTPTR_T ) zero, which is returned exactly as a NULL void *,
!  rather than as TYPE( C_PTR ). This avoids a spurious gfortran warning
!  ("Inconsistent internal state: No location in expression") when
!  compiling with -finit-derived, which tries to initialize derived-type
!  function results

!  The structures that SCS passes by reference are received here as C
!  pointers (passed by value), so these stubs are independent of the
!  layout of the structures and of the real precision. The integer kind ipc_
!  must match scs_int, i.e., the stubs must be compiled with INTEGER_64
!  defined if SCS uses 64-bit integers

!  Copyright reserved, GALAHAD productions
!  Principal authors: Alexis Montoison, Nick Gould and their pet AIs

!  History -
!   originally released in GALAHAD Version 5.6. December 2nd 2026

   FUNCTION scs_init( d, k, stgs ) RESULT( init )                              &
                      BIND( C, NAME = "scs_init" )
   USE, INTRINSIC :: ISO_C_BINDING, ONLY: C_PTR, C_INTPTR_T
   IMPLICIT NONE
   TYPE ( C_PTR ), VALUE :: d, k, stgs
   INTEGER ( KIND = C_INTPTR_T ) :: init
   init = 0_C_INTPTR_T
   END FUNCTION scs_init

   FUNCTION scs_update( w, b, c ) RESULT( update )                             &
                        BIND( C, NAME = "scs_update" )
   USE, INTRINSIC :: ISO_C_BINDING, ONLY: C_PTR
   USE GALAHAD_KINDS, ONLY: ipc_
   IMPLICIT NONE
   TYPE ( C_PTR ), VALUE :: w, b, c
   INTEGER ( KIND = ipc_ ) :: update
   update = - 199_ipc_
   END FUNCTION scs_update

   FUNCTION scs_solve( w, sol, info, warm_start ) RESULT( solve )              &
                       BIND( C, NAME = "scs_solve" )
   USE, INTRINSIC :: ISO_C_BINDING, ONLY: C_PTR
   USE GALAHAD_KINDS, ONLY: ipc_
   IMPLICIT NONE
   TYPE ( C_PTR ), VALUE :: w, sol, info
   INTEGER ( KIND = ipc_ ), VALUE :: warm_start
   INTEGER ( KIND = ipc_ ) :: solve
   solve = - 199_ipc_
   END FUNCTION scs_solve

   SUBROUTINE scs_finish( w ) BIND( C, NAME = "scs_finish" )
   USE, INTRINSIC :: ISO_C_BINDING, ONLY: C_PTR
   IMPLICIT NONE
   TYPE ( C_PTR ), VALUE :: w
   END SUBROUTINE scs_finish

   FUNCTION scs( d, k, stgs, sol, info ) RESULT( scs_ret )                     &
                 BIND( C, NAME = "scs" )
   USE, INTRINSIC :: ISO_C_BINDING, ONLY: C_PTR
   USE GALAHAD_KINDS, ONLY: ipc_
   IMPLICIT NONE
   TYPE ( C_PTR ), VALUE :: d, k, stgs, sol, info
   INTEGER ( KIND = ipc_ ) :: scs_ret
   scs_ret = - 199_ipc_
   END FUNCTION scs

   SUBROUTINE scs_set_default_settings( stgs )                                 &
                BIND( C, NAME = "scs_set_default_settings" )
   USE, INTRINSIC :: ISO_C_BINDING, ONLY: C_PTR
   IMPLICIT NONE
   TYPE ( C_PTR ), VALUE :: stgs
   END SUBROUTINE scs_set_default_settings

   FUNCTION scs_version( ) RESULT( version )                                   &
                         BIND( C, NAME = "scs_version" )
   USE, INTRINSIC :: ISO_C_BINDING, ONLY: C_INTPTR_T
   IMPLICIT NONE
   INTEGER ( KIND = C_INTPTR_T ) :: version
   version = 0_C_INTPTR_T
   END FUNCTION scs_version
