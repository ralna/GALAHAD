! THIS VERSION: GALAHAD 5.6 - 2026-12-22 AT 15:02 GMT.
! SPDX-License-Identifier: BSD-3-Clause

#include "galahad_modules.h"

!-*-*-*-*-*-*-*- G A L A H A D  -  Q P O A S E S _ F   M O D U L E -*-*-*-*-*-*-

  MODULE GALAHAD_QPOASES_F_precision

!  Fortran interface to the C++ interface to qpOASES (qpoases_c_interface.cpp)

!  qpOASES, and the C++ interface to it, use the qpOASES types real_t and
!  int_t, which are double and int when qpOASES is compiled with its default
!  settings. The data are copied to and from arrays of these types, so that
!  the single and double precision versions of GALAHAD, with either 32- or
!  64-bit integers, may use a single qpOASES library. qpOASES is not used in
!  quadruple precision. qpOASES uses int_t = int when built with CMake, but
!  int_t = long when built with its makefile under Linux; the latter must be
!  signalled by defining QPOASES_LONG_INTEGERS (see README.qpoases)

    USE, INTRINSIC :: ISO_C_BINDING, ONLY: C_INT, C_LONG, C_DOUBLE, C_PTR,     &
                                           C_LOC
    USE GALAHAD_KINDS_precision, ONLY: ipc_, rpc_
    USE QPOASES_TYPES_precision, ONLY: qpOASES_options_type

    IMPLICIT NONE ( TYPE, EXTERNAL )

    PRIVATE
    PUBLIC :: qpOASES_options_type, qpOASES_solve

!----------------------
!   P a r a m e t e r s
!----------------------

!  qpOASES return values used here: RET_INVALID_ARGUMENTS, and GALAHAD-
!  specific values reported if workspace cannot be allocated, or if qpOASES
!  is unavailable (as in quadruple precision)

    INTEGER ( ipc_ ), PARAMETER :: ret_invalid_arguments = 3
    INTEGER ( ipc_ ), PARAMETER :: ret_allocation_error = - 1
    INTEGER ( ipc_ ), PARAMETER :: ret_unavailable = - 199

!  the kind of the qpOASES integer type int_t

#ifdef QPOASES_LONG_INTEGERS
    INTEGER, PARAMETER :: qpi_ = C_LONG
#else
    INTEGER, PARAMETER :: qpi_ = C_INT
#endif

!-------------------------------------------------
!  D e r i v e d   t y p e   d e f i n i t i o n s
!-------------------------------------------------

!  the qpOASES options with the types of qpOASES (see qpoases_types.F90):
!  enumerations are C ints, while the other integers have type int_t

    TYPE, BIND( C ) :: qpOASES_options_c_type
        INTEGER ( C_INT ) :: printLevel
        INTEGER ( C_INT ) :: enableRamping
        INTEGER ( C_INT ) :: enableFarBounds
        INTEGER ( C_INT ) :: enableFlippingBounds
        INTEGER ( C_INT ) :: enableRegularisation
        INTEGER ( C_INT ) :: enableFullLITests
        INTEGER ( C_INT ) :: enableNZCTests
        INTEGER ( qpi_ ) :: enableDriftCorrection
        INTEGER ( qpi_ ) :: enableCholeskyRefactorisation
        INTEGER ( C_INT ) :: enableEqualities
        REAL ( C_DOUBLE ) :: terminationTolerance
        REAL ( C_DOUBLE ) :: boundTolerance
        REAL ( C_DOUBLE ) :: boundRelaxation
        REAL ( C_DOUBLE ) :: epsNum
        REAL ( C_DOUBLE ) :: epsDen
        REAL ( C_DOUBLE ) :: maxPrimalJump
        REAL ( C_DOUBLE ) :: maxDualJump
        REAL ( C_DOUBLE ) :: initialRamping
        REAL ( C_DOUBLE ) :: finalRamping
        REAL ( C_DOUBLE ) :: initialFarBounds
        REAL ( C_DOUBLE ) :: growFarBounds
        INTEGER ( C_INT ) :: initialStatusBounds
        REAL ( C_DOUBLE ) :: epsFlipping
        INTEGER ( qpi_ ) :: numRegularisationSteps
        REAL ( C_DOUBLE ) :: epsRegularisation
        INTEGER ( qpi_ ) :: numRefinementSteps
        REAL ( C_DOUBLE ) :: epsIterRef
        REAL ( C_DOUBLE ) :: epsLITests
        REAL ( C_DOUBLE ) :: epsNZCTests
        REAL ( C_DOUBLE ) :: rcondSMin
        INTEGER ( C_INT ) :: enableInertiaCorrection
        INTEGER ( C_INT ) :: enableDropInfeasibles
        INTEGER ( qpi_ ) :: dropBoundPriority
        INTEGER ( qpi_ ) :: dropEqConPriority
        INTEGER ( qpi_ ) :: dropIneqConPriority
    END TYPE qpOASES_options_c_type

!----------------------
!   I n t e r f a c e s
!----------------------

!  interface block for the C function

    INTERFACE
      FUNCTION c_sparse_solve_all( nV, nC, H_row, H_ptr, H_val, g,             &
                                   A_row, A_ptr, A_val, lb, ub, lbA, ubA,      &
                                   userOptions, nWSR, cputime, x, y, objVal )  &
                                   BIND( C, NAME = "qpOASES_c_solve_dbl" )
          IMPORT :: C_PTR, C_DOUBLE, qpi_
          INTEGER ( qpi_ ) :: c_sparse_solve_all
          INTEGER ( qpi_ ), VALUE :: nV, nC
          TYPE ( C_PTR ), VALUE :: H_row, H_ptr, H_val, g
          TYPE ( C_PTR ), VALUE :: A_row, A_ptr, A_val
          TYPE ( C_PTR ), VALUE :: lb, ub, lbA, ubA
          TYPE ( C_PTR ), VALUE :: userOptions
          INTEGER ( qpi_ ), INTENT( INOUT ) :: nWSR
          REAL ( C_DOUBLE ), INTENT( INOUT ) :: cputime
          TYPE ( C_PTR ), VALUE :: x, y, objVal
      END FUNCTION c_sparse_solve_all
    END INTERFACE

  CONTAINS

!-*-*-*-*-*-*-*-   q p O A S E S _ s o l v e   S U B R O U T I N E   -*-*-*-*-*-

    SUBROUTINE qpOASES_solve( n, m, H_row, H_ptr, H_val, g, A_row, A_ptr,      &
                              A_val, x_l, x_u, c_l, c_u, options,              &
                              iter, cputime, x_sol, y_sol, f_sol, status )

!  solve the QP with Hessian H and constraint matrix A, both stored by
!  columns with 1-based indices (H by its upper triangle), using qpOASES.
!  On input iter and cputime give the maximum numbers of working-set
!  recalculations and seconds allowed, and on output those used. status
!  is the qpOASES return value

!  Dummy arguments

      INTEGER ( ipc_ ), INTENT( IN ), VALUE :: n, m
      INTEGER ( ipc_ ), INTENT( IN ) :: H_ptr( n + 1 )
      INTEGER ( ipc_ ), INTENT( IN ) :: H_row( H_ptr( n + 1 ) - 1 )
      REAL ( rpc_ ), INTENT( IN ) :: H_val( H_ptr( n + 1 ) - 1 )
      REAL ( rpc_ ), INTENT( IN ) :: G( n )
      INTEGER ( ipc_ ), INTENT( IN ) :: A_ptr( n + 1 )
      INTEGER ( ipc_ ), INTENT( IN ) :: A_row( A_ptr( n + 1 ) - 1 )
      REAL ( rpc_ ), INTENT( IN ) :: A_val( A_ptr( n + 1 ) - 1 )
      REAL ( rpc_ ), INTENT( IN ) :: X_l( n ), X_u( n )
      REAL ( rpc_ ), INTENT( IN ) :: C_l( m ), C_u( m )
      INTEGER ( ipc_ ), INTENT( INOUT ) :: iter
      REAL ( rpc_ ), INTENT( INOUT ) :: cpuTime
      TYPE ( qpOASES_options_type ), INTENT( IN ) :: options
      REAL ( rpc_ ), INTENT( OUT ) :: X_sol( n )
      REAL ( rpc_ ), INTENT( OUT ) :: Y_sol( n + m )
      REAL ( rpc_ ), INTENT( OUT ) :: f_sol
      INTEGER ( ipc_ ), INTENT( OUT ) :: status

!  Local variables

      INTEGER ( ipc_ ) :: h_ne, a_ne, alloc_status
      INTEGER ( qpi_ ) :: n_c, m_c, nwsr_c
      REAL ( C_DOUBLE ), TARGET :: f_c
      REAL ( C_DOUBLE ) :: cputime_c
      TYPE ( qpOASES_options_c_type ), TARGET :: options_c
      INTEGER ( qpi_ ), ALLOCATABLE, TARGET, DIMENSION( : ) :: H_row_c, H_ptr_c
      INTEGER ( qpi_ ), ALLOCATABLE, TARGET, DIMENSION( : ) :: A_row_c, A_ptr_c
      REAL ( C_DOUBLE ), ALLOCATABLE, TARGET, DIMENSION( : ) :: H_val_c, A_val_c
      REAL ( C_DOUBLE ), ALLOCATABLE, TARGET, DIMENSION( : ) :: G_c, X_c, Y_c
      REAL ( C_DOUBLE ), ALLOCATABLE, TARGET, DIMENSION( : ) :: X_l_c, X_u_c
      REAL ( C_DOUBLE ), ALLOCATABLE, TARGET, DIMENSION( : ) :: C_l_c, C_u_c

#ifdef REAL_128

!  qpOASES is not used in quadruple precision

      status = ret_unavailable
      RETURN
#endif

!  check that the dimensions may be represented by qpOASES integers

      h_ne = H_ptr( n + 1 ) - 1 ; a_ne = A_ptr( n + 1 ) - 1
      IF ( MAX( n + m, h_ne, a_ne, iter ) > HUGE( n_c ) ) THEN
        status = ret_invalid_arguments
        RETURN
      END IF

!  allocate space for the data with qpOASES types

      ALLOCATE( H_row_c( MAX( h_ne, 1_ipc_ ) ), H_ptr_c( n + 1 ),              &
                A_row_c( MAX( a_ne, 1_ipc_ ) ), A_ptr_c( n + 1 ),              &
                H_val_c( MAX( h_ne, 1_ipc_ ) ), A_val_c( MAX( a_ne, 1_ipc_ ) ),&
                G_c( n ), X_l_c( n ), X_u_c( n ), C_l_c( MAX( m, 1_ipc_ ) ),   &
                C_u_c( MAX( m, 1_ipc_ ) ), X_c( n ), Y_c( n + m ),             &
                STAT = alloc_status )
      IF ( alloc_status /= 0 ) THEN
        status = ret_allocation_error
        GO TO 900
      END IF

!  copy the data, with 0-based indices

      n_c = INT( n, KIND = qpi_ ) ; m_c = INT( m, KIND = qpi_ )
      H_ptr_c = INT( H_ptr - 1, KIND = qpi_ )
      H_row_c( : h_ne ) = INT( H_row - 1, KIND = qpi_ )
      H_val_c( : h_ne ) = REAL( H_val, KIND = C_DOUBLE )
      A_ptr_c = INT( A_ptr - 1, KIND = qpi_ )
      A_row_c( : a_ne ) = INT( A_row - 1, KIND = qpi_ )
      A_val_c( : a_ne ) = REAL( A_val, KIND = C_DOUBLE )
      G_c = REAL( G, KIND = C_DOUBLE )
      X_l_c = REAL( X_l, KIND = C_DOUBLE )
      X_u_c = REAL( X_u, KIND = C_DOUBLE )
      C_l_c( : m ) = REAL( C_l, KIND = C_DOUBLE )
      C_u_c( : m ) = REAL( C_u, KIND = C_DOUBLE )
      nwsr_c = INT( iter, KIND = qpi_ )
      cputime_c = REAL( cputime, KIND = C_DOUBLE )
      CALL copy_options( options, options_c )

!  call the C++ interface to qpOASES

      status = INT( c_sparse_solve_all( n_c, m_c, C_LOC( H_row_c ),            &
                      C_LOC( H_ptr_c ), C_LOC( H_val_c ), C_LOC( G_c ),        &
                      C_LOC( A_row_c ), C_LOC( A_ptr_c ), C_LOC( A_val_c ),    &
                      C_LOC( X_l_c ), C_LOC( X_u_c ), C_LOC( C_l_c ),          &
                      C_LOC( C_u_c ), C_LOC( options_c ), nwsr_c, cputime_c,   &
                      C_LOC( X_c ), C_LOC( Y_c ), C_LOC( f_c ) ), KIND = ipc_ )

!  copy the results back

      iter = INT( nwsr_c, KIND = ipc_ )
      cputime = REAL( cputime_c, KIND = rpc_ )
      IF ( status == 0 ) THEN
        X_sol = REAL( X_c, KIND = rpc_ )
        Y_sol = REAL( Y_c, KIND = rpc_ )
        f_sol = REAL( f_c, KIND = rpc_ )
      END IF

!  deallocate the workspace

900 CONTINUE
      IF ( ALLOCATED( H_row_c ) ) DEALLOCATE( H_row_c, STAT = alloc_status )
      IF ( ALLOCATED( H_ptr_c ) ) DEALLOCATE( H_ptr_c, STAT = alloc_status )
      IF ( ALLOCATED( A_row_c ) ) DEALLOCATE( A_row_c, STAT = alloc_status )
      IF ( ALLOCATED( A_ptr_c ) ) DEALLOCATE( A_ptr_c, STAT = alloc_status )
      IF ( ALLOCATED( H_val_c ) ) DEALLOCATE( H_val_c, STAT = alloc_status )
      IF ( ALLOCATED( A_val_c ) ) DEALLOCATE( A_val_c, STAT = alloc_status )
      IF ( ALLOCATED( G_c ) ) DEALLOCATE( G_c, STAT = alloc_status )
      IF ( ALLOCATED( X_l_c ) ) DEALLOCATE( X_l_c, STAT = alloc_status )
      IF ( ALLOCATED( X_u_c ) ) DEALLOCATE( X_u_c, STAT = alloc_status )
      IF ( ALLOCATED( C_l_c ) ) DEALLOCATE( C_l_c, STAT = alloc_status )
      IF ( ALLOCATED( C_u_c ) ) DEALLOCATE( C_u_c, STAT = alloc_status )
      IF ( ALLOCATED( X_c ) ) DEALLOCATE( X_c, STAT = alloc_status )
      IF ( ALLOCATED( Y_c ) ) DEALLOCATE( Y_c, STAT = alloc_status )
      RETURN

!  End of subroutine qpOASES_solve

    END SUBROUTINE qpOASES_solve

!-*-*-*-*-*-*-*-*-   c o p y _ o p t i o n s   S U B R O U T I N E   -*-*-*-*-*-

    SUBROUTINE copy_options( options, options_c )

!  copy the qpOASES options to a structure with the types of qpOASES

!  Dummy arguments

      TYPE ( qpOASES_options_type ), INTENT( IN ) :: options
      TYPE ( qpOASES_options_c_type ), INTENT( OUT ) :: options_c

      options_c%printLevel = INT( options%printLevel, KIND = C_INT )
      options_c%enableRamping = INT( options%enableRamping, KIND = C_INT )
      options_c%enableFarBounds = INT( options%enableFarBounds, KIND = C_INT )
      options_c%enableFlippingBounds =                                         &
        INT( options%enableFlippingBounds, KIND = C_INT )
      options_c%enableRegularisation =                                         &
        INT( options%enableRegularisation, KIND = C_INT )
      options_c%enableFullLITests =                                            &
        INT( options%enableFullLITests, KIND = C_INT )
      options_c%enableNZCTests = INT( options%enableNZCTests, KIND = C_INT )
      options_c%enableDriftCorrection =                                        &
        INT( options%enableDriftCorrection, KIND = qpi_ )
      options_c%enableCholeskyRefactorisation =                                &
        INT( options%enableCholeskyRefactorisation, KIND = qpi_ )
      options_c%enableEqualities = INT( options%enableEqualities, KIND = C_INT )
      options_c%terminationTolerance =                                         &
        REAL( options%terminationTolerance, KIND = C_DOUBLE )
      options_c%boundTolerance = REAL( options%boundTolerance, KIND = C_DOUBLE )
      options_c%boundRelaxation =                                              &
        REAL( options%boundRelaxation, KIND = C_DOUBLE )
      options_c%epsNum = REAL( options%epsNum, KIND = C_DOUBLE )
      options_c%epsDen = REAL( options%epsDen, KIND = C_DOUBLE )
      options_c%maxPrimalJump = REAL( options%maxPrimalJump, KIND = C_DOUBLE )
      options_c%maxDualJump = REAL( options%maxDualJump, KIND = C_DOUBLE )
      options_c%initialRamping = REAL( options%initialRamping, KIND = C_DOUBLE )
      options_c%finalRamping = REAL( options%finalRamping, KIND = C_DOUBLE )
      options_c%initialFarBounds =                                             &
        REAL( options%initialFarBounds, KIND = C_DOUBLE )
      options_c%growFarBounds = REAL( options%growFarBounds, KIND = C_DOUBLE )
      options_c%initialStatusBounds =                                          &
        INT( options%initialStatusBounds, KIND = C_INT )
      options_c%epsFlipping = REAL( options%epsFlipping, KIND = C_DOUBLE )
      options_c%numRegularisationSteps =                                       &
        INT( options%numRegularisationSteps, KIND = qpi_ )
      options_c%epsRegularisation =                                            &
        REAL( options%epsRegularisation, KIND = C_DOUBLE )
      options_c%numRefinementSteps =                                           &
        INT( options%numRefinementSteps, KIND = qpi_ )
      options_c%epsIterRef = REAL( options%epsIterRef, KIND = C_DOUBLE )
      options_c%epsLITests = REAL( options%epsLITests, KIND = C_DOUBLE )
      options_c%epsNZCTests = REAL( options%epsNZCTests, KIND = C_DOUBLE )
      options_c%rcondSMin = REAL( options%rcondSMin, KIND = C_DOUBLE )
      options_c%enableInertiaCorrection =                                      &
        INT( options%enableInertiaCorrection, KIND = C_INT )
      options_c%enableDropInfeasibles =                                        &
        INT( options%enableDropInfeasibles, KIND = C_INT )
      options_c%dropBoundPriority =                                            &
        INT( options%dropBoundPriority, KIND = qpi_ )
      options_c%dropEqConPriority =                                            &
        INT( options%dropEqConPriority, KIND = qpi_ )
      options_c%dropIneqConPriority =                                          &
        INT( options%dropIneqConPriority, KIND = qpi_ )

      RETURN

!  End of subroutine copy_options

    END SUBROUTINE copy_options

!  End of module GALAHAD_QPOASES_F

  END MODULE GALAHAD_QPOASES_F_precision
