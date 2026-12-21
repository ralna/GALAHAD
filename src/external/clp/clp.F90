! THIS VERSION: GALAHAD 5.6 - 2026-12-21 AT 11:37 GMT.
! SPDX-License-Identifier: BSD-3-Clause

#include "galahad_modules.h"

!-*-*-*-*-*-*-*-*-*-*-  G A L A H A D _ C L P   M O D U L E  -*-*-*-*-*-*-*-*-*-

!  Copyright reserved, Gould/Orban/Toint, for GALAHAD productions
!  Principal author: Nick Gould

!  History -
!   originally released in GALAHAD Version 5.6. December 21st 2026

!  For full documentation, see
!   http://galahad.rl.ac.uk/galahad-www/specs.html

   MODULE GALAHAD_CLP_precision

!     ------------------------------------------------
!     |                                              |
!     | Minimize the linear or quadratic objective   |
!     |                                              |
!     |         1/2 x^T H x + g^T x + f              |
!     |                                              |
!     | subject to the linear constraints and bounds |
!     |                                              |
!     |          c_l <= A x <= c_u                   |
!     |          x_l <=  x <= x_u                    |
!     |                                              |
!     | for some positive semi-definite Hessian H    |
!     | (possibly zero) using the COIN-OR CLP        |
!     | package (which must be provided externally). |
!     | See README.clp for details of how this is    |
!     | possible                                     |
!     |                                              |
!     ------------------------------------------------

      USE, INTRINSIC :: ISO_C_BINDING, ONLY: C_INT, C_DOUBLE, C_PTR,           &
                                             C_NULL_PTR, C_ASSOCIATED,         &
                                             C_F_POINTER
      USE GALAHAD_KINDS_precision, ONLY: ip_, rp_
      USE GALAHAD_SYMBOLS, ONLY: GALAHAD_ok,                                   &
                                 GALAHAD_error_allocate,                       &
                                 GALAHAD_error_deallocate,                     &
                                 GALAHAD_error_restrictions,                   &
                                 GALAHAD_error_primal_infeasible,              &
                                 GALAHAD_error_unbounded,                      &
                                 GALAHAD_error_max_iterations,                 &
                                 GALAHAD_error_time_limit,                     &
                                 GALAHAD_unavailable_solver,                   &
                                 GALAHAD_error_clp
      USE GALAHAD_SPACE_precision, ONLY: SPACE_resize_array, SPACE_dealloc_array
      USE GALAHAD_SPECFILE_precision, ONLY: SPECFILE_item_type, SPECFILE_read, &
                                            SPECFILE_assign_value
      USE GALAHAD_SMT_precision, ONLY: SMT_type, SMT_get, SMT_put
      USE GALAHAD_QPT_precision, ONLY: QPT_problem_type
      USE GALAHAD_CONVERT_precision, ONLY: CONVERT_control_type,               &
                                       CONVERT_inform_type,                    &
                                       CONVERT_to_sparse_column_format,        &
                                       CONVERT_to_symmetric_sparse_column_format

      IMPLICIT NONE ( TYPE, EXTERNAL )

      PRIVATE
      PUBLIC :: CLP_initialize, CLP_read_specfile, CLP_solve,                  &
                CLP_terminate, QPT_problem_type, SMT_type, SMT_get, SMT_put

!----------------------
!   I n t e r f a c e s
!----------------------

      INTERFACE CLP_resize
        MODULE PROCEDURE CLP_resize_int, CLP_resize_real
      END INTERFACE CLP_resize

      INTERFACE CLP_dealloc
        MODULE PROCEDURE CLP_dealloc_int, CLP_dealloc_real
      END INTERFACE CLP_dealloc

!----------------------
!   P a r a m e t e r s
!----------------------

      REAL ( KIND = rp_ ), PARAMETER :: zero = 0.0_rp_
      REAL ( KIND = rp_ ), PARAMETER :: one = 1.0_rp_
      REAL ( KIND = rp_ ), PARAMETER :: ten = 10.0_rp_
      REAL ( KIND = C_DOUBLE ), PARAMETER :: clp_infinity = HUGE( 1.0_C_DOUBLE )

!  the largest dimension that CLP can handle

      INTEGER ( KIND = ip_ ), PARAMETER :: clp_huge_int = HUGE( 1_C_INT )

!---------------------------------
!   C L P   p a r a m e t e r s
!---------------------------------

!  return values from Clp_status

      INTEGER ( KIND = C_INT ), PARAMETER :: clp_optimal = 0
      INTEGER ( KIND = C_INT ), PARAMETER :: clp_primal_infeasible = 1
      INTEGER ( KIND = C_INT ), PARAMETER :: clp_dual_infeasible = 2
      INTEGER ( KIND = C_INT ), PARAMETER :: clp_stopped_on_limit = 3

!  secondary status (from Clp_secondaryStatus) when status 3 is caused by
!  reaching the time limit

      INTEGER ( KIND = C_INT ), PARAMETER :: clp_stopped_on_time = 9

!-------------------------------------
!   C L P   C   A P I   b i n d i n g s
!-------------------------------------

      INTERFACE
        FUNCTION Clp_newModel( ) RESULT( model )                               &
                 BIND( C, NAME = 'Clp_newModel' )
          IMPORT :: C_PTR
          TYPE ( C_PTR ) :: model
        END FUNCTION Clp_newModel

        SUBROUTINE Clp_deleteModel( model ) BIND( C, NAME = 'Clp_deleteModel' )
          IMPORT :: C_PTR
          TYPE ( C_PTR ), VALUE :: model
        END SUBROUTINE Clp_deleteModel

        SUBROUTINE Clp_loadProblem( model, numcols, numrows, start, index,     &
                                    value, collb, colub, obj, rowlb, rowub )   &
                                    BIND( C, NAME = 'Clp_loadProblem' )
          IMPORT :: C_PTR, C_INT, C_DOUBLE
          TYPE ( C_PTR ), VALUE :: model
          INTEGER ( KIND = C_INT ), VALUE :: numcols, numrows
          INTEGER ( KIND = C_INT ), DIMENSION( * ) :: start, index
          REAL ( KIND = C_DOUBLE ), DIMENSION( * ) :: value, collb, colub, obj
          REAL ( KIND = C_DOUBLE ), DIMENSION( * ) :: rowlb, rowub
        END SUBROUTINE Clp_loadProblem

        SUBROUTINE Clp_loadQuadraticObjective( model, numbercolumns, start,    &
                                               column, element )               &
                   BIND( C, NAME = 'Clp_loadQuadraticObjective' )
          IMPORT :: C_PTR, C_INT, C_DOUBLE
          TYPE ( C_PTR ), VALUE :: model
          INTEGER ( KIND = C_INT ), VALUE :: numbercolumns
          INTEGER ( KIND = C_INT ), DIMENSION( * ) :: start, column
          REAL ( KIND = C_DOUBLE ), DIMENSION( * ) :: element
        END SUBROUTINE Clp_loadQuadraticObjective

        SUBROUTINE Clp_setLogLevel( model, value )                             &
                   BIND( C, NAME = 'Clp_setLogLevel' )
          IMPORT :: C_PTR, C_INT
          TYPE ( C_PTR ), VALUE :: model
          INTEGER ( KIND = C_INT ), VALUE :: value
        END SUBROUTINE Clp_setLogLevel

        SUBROUTINE Clp_scaling( model, mode ) BIND( C, NAME = 'Clp_scaling' )
          IMPORT :: C_PTR, C_INT
          TYPE ( C_PTR ), VALUE :: model
          INTEGER ( KIND = C_INT ), VALUE :: mode
        END SUBROUTINE Clp_scaling

        SUBROUTINE Clp_setMaximumIterations( model, value )                    &
                   BIND( C, NAME = 'Clp_setMaximumIterations' )
          IMPORT :: C_PTR, C_INT
          TYPE ( C_PTR ), VALUE :: model
          INTEGER ( KIND = C_INT ), VALUE :: value
        END SUBROUTINE Clp_setMaximumIterations

        SUBROUTINE Clp_setMaximumSeconds( model, value )                       &
                   BIND( C, NAME = 'Clp_setMaximumSeconds' )
          IMPORT :: C_PTR, C_DOUBLE
          TYPE ( C_PTR ), VALUE :: model
          REAL ( KIND = C_DOUBLE ), VALUE :: value
        END SUBROUTINE Clp_setMaximumSeconds

        SUBROUTINE Clp_setPrimalTolerance( model, value )                      &
                   BIND( C, NAME = 'Clp_setPrimalTolerance' )
          IMPORT :: C_PTR, C_DOUBLE
          TYPE ( C_PTR ), VALUE :: model
          REAL ( KIND = C_DOUBLE ), VALUE :: value
        END SUBROUTINE Clp_setPrimalTolerance

        SUBROUTINE Clp_setDualTolerance( model, value )                        &
                   BIND( C, NAME = 'Clp_setDualTolerance' )
          IMPORT :: C_PTR, C_DOUBLE
          TYPE ( C_PTR ), VALUE :: model
          REAL ( KIND = C_DOUBLE ), VALUE :: value
        END SUBROUTINE Clp_setDualTolerance

        FUNCTION Clp_initialSolve( model ) RESULT( status )                    &
                 BIND( C, NAME = 'Clp_initialSolve' )
          IMPORT :: C_PTR, C_INT
          TYPE ( C_PTR ), VALUE :: model
          INTEGER ( KIND = C_INT ) :: status
        END FUNCTION Clp_initialSolve

        FUNCTION Clp_initialBarrierSolve( model ) RESULT( status )             &
                 BIND( C, NAME = 'Clp_initialBarrierSolve' )
          IMPORT :: C_PTR, C_INT
          TYPE ( C_PTR ), VALUE :: model
          INTEGER ( KIND = C_INT ) :: status
        END FUNCTION Clp_initialBarrierSolve

        FUNCTION Clp_initialBarrierNoCrossSolve( model ) RESULT( status )      &
                 BIND( C, NAME = 'Clp_initialBarrierNoCrossSolve' )
          IMPORT :: C_PTR, C_INT
          TYPE ( C_PTR ), VALUE :: model
          INTEGER ( KIND = C_INT ) :: status
        END FUNCTION Clp_initialBarrierNoCrossSolve

        FUNCTION Clp_dual( model, ifvaluespass ) RESULT( status )              &
                 BIND( C, NAME = 'Clp_dual' )
          IMPORT :: C_PTR, C_INT
          TYPE ( C_PTR ), VALUE :: model
          INTEGER ( KIND = C_INT ), VALUE :: ifvaluespass
          INTEGER ( KIND = C_INT ) :: status
        END FUNCTION Clp_dual

        FUNCTION Clp_primal( model, ifvaluespass ) RESULT( status )            &
                 BIND( C, NAME = 'Clp_primal' )
          IMPORT :: C_PTR, C_INT
          TYPE ( C_PTR ), VALUE :: model
          INTEGER ( KIND = C_INT ), VALUE :: ifvaluespass
          INTEGER ( KIND = C_INT ) :: status
        END FUNCTION Clp_primal

        FUNCTION Clp_status( model ) RESULT( status )                          &
                 BIND( C, NAME = 'Clp_status' )
          IMPORT :: C_PTR, C_INT
          TYPE ( C_PTR ), VALUE :: model
          INTEGER ( KIND = C_INT ) :: status
        END FUNCTION Clp_status

        FUNCTION Clp_secondaryStatus( model ) RESULT( status )                 &
                 BIND( C, NAME = 'Clp_secondaryStatus' )
          IMPORT :: C_PTR, C_INT
          TYPE ( C_PTR ), VALUE :: model
          INTEGER ( KIND = C_INT ) :: status
        END FUNCTION Clp_secondaryStatus

        FUNCTION Clp_numberIterations( model ) RESULT( iter )                  &
                 BIND( C, NAME = 'Clp_numberIterations' )
          IMPORT :: C_PTR, C_INT
          TYPE ( C_PTR ), VALUE :: model
          INTEGER ( KIND = C_INT ) :: iter
        END FUNCTION Clp_numberIterations

        FUNCTION Clp_objectiveValue( model ) RESULT( obj )                     &
                 BIND( C, NAME = 'Clp_objectiveValue' )
          IMPORT :: C_PTR, C_DOUBLE
          TYPE ( C_PTR ), VALUE :: model
          REAL ( KIND = C_DOUBLE ) :: obj
        END FUNCTION Clp_objectiveValue

        FUNCTION Clp_sumPrimalInfeasibilities( model ) RESULT( sum )           &
                 BIND( C, NAME = 'Clp_sumPrimalInfeasibilities' )
          IMPORT :: C_PTR, C_DOUBLE
          TYPE ( C_PTR ), VALUE :: model
          REAL ( KIND = C_DOUBLE ) :: sum
        END FUNCTION Clp_sumPrimalInfeasibilities

        FUNCTION Clp_sumDualInfeasibilities( model ) RESULT( sum )             &
                 BIND( C, NAME = 'Clp_sumDualInfeasibilities' )
          IMPORT :: C_PTR, C_DOUBLE
          TYPE ( C_PTR ), VALUE :: model
          REAL ( KIND = C_DOUBLE ) :: sum
        END FUNCTION Clp_sumDualInfeasibilities

        FUNCTION Clp_getColSolution( model ) RESULT( x )                       &
                 BIND( C, NAME = 'Clp_getColSolution' )
          IMPORT :: C_PTR
          TYPE ( C_PTR ), VALUE :: model
          TYPE ( C_PTR ) :: x
        END FUNCTION Clp_getColSolution

        FUNCTION Clp_getRowActivity( model ) RESULT( c )                       &
                 BIND( C, NAME = 'Clp_getRowActivity' )
          IMPORT :: C_PTR
          TYPE ( C_PTR ), VALUE :: model
          TYPE ( C_PTR ) :: c
        END FUNCTION Clp_getRowActivity

        FUNCTION Clp_getRowPrice( model ) RESULT( y )                          &
                 BIND( C, NAME = 'Clp_getRowPrice' )
          IMPORT :: C_PTR
          TYPE ( C_PTR ), VALUE :: model
          TYPE ( C_PTR ) :: y
        END FUNCTION Clp_getRowPrice

        FUNCTION Clp_getReducedCost( model ) RESULT( z )                       &
                 BIND( C, NAME = 'Clp_getReducedCost' )
          IMPORT :: C_PTR
          TYPE ( C_PTR ), VALUE :: model
          TYPE ( C_PTR ) :: z
        END FUNCTION Clp_getReducedCost
      END INTERFACE

!-------------------------------------------------
!  D e r i v e d   t y p e   d e f i n i t i o n s
!-------------------------------------------------

!  - - - - - - - - - - - - - - - - - - - - - - - -
!   control derived type with component defaults
!  - - - - - - - - - - - - - - - - - - - - - - - -

      TYPE, PUBLIC :: CLP_control_type

!   error and warning diagnostics occur on stream error

        INTEGER ( KIND = ip_ ) :: error = 6

!   general output occurs on stream out

        INTEGER ( KIND = ip_ ) :: out = 6

!   the level of output required is specified by print_level

        INTEGER ( KIND = ip_ ) :: print_level = 0

!   the amount of output produced by CLP itself (on standard output):
!    0 none, 1 final statistics, 2 factorizations, 3 iterations and more,
!    4 verbose

        INTEGER ( KIND = ip_ ) :: clp_log_level = 0

!   the maximum number of iterations allowed

        INTEGER ( KIND = ip_ ) :: maximum_iterations = clp_huge_int

!   the scaling used by CLP: 0 none, 1 equilibrium, 2 geometric, 3 automatic,
!    4 automatic, but initially as 3 and then dynamic

        INTEGER ( KIND = ip_ ) :: scaling = 3

!   any bound larger than infinity in modulus will be regarded as infinite

        REAL ( KIND = rp_ ) :: infinity = ten ** 19

!   the feasibility tolerance for the primal and dual problems as used by CLP

        REAL ( KIND = rp_ ) :: primal_tolerance = ten ** ( - 7 )
        REAL ( KIND = rp_ ) :: dual_tolerance = ten ** ( - 7 )

!   the maximum time (in seconds) allowed; a negative value means no limit

        REAL ( KIND = rp_ ) :: time_limit = - one

!   the algorithm used: 'choose' (CLP decides, after its own presolve),
!    'dual' (dual simplex), 'primal' (primal simplex), 'barrier' (interior
!    point followed by crossover to a basis) or 'barrier_no_crossover'

        CHARACTER ( LEN = 30 ) :: algorithm = 'choose' // REPEAT( ' ', 24 )

!   if %space_critical true, every effort will be made to use as little
!     space as possible. This may result in longer computation time

        LOGICAL :: space_critical = .FALSE.

!   if %deallocate_error_fatal is true, any array/pointer deallocation error
!     will terminate execution. Otherwise, computation will continue

        LOGICAL :: deallocate_error_fatal = .FALSE.

!  all output lines will be prefixed by %prefix(2:LEN(TRIM(%prefix))-1)
!   where %prefix contains the required string enclosed in
!   quotes, e.g. "string" or 'string'

        CHARACTER ( LEN = 30 ) :: prefix = '""                            '

      END TYPE CLP_control_type

!  - - - - - - - - - - - - - - - - - - - - -
!   inform derived type with component defaults
!  - - - - - - - - - - - - - - - - - - - - -

      TYPE, PUBLIC :: CLP_inform_type

!  return status. Possible values are
!     0 the problem has been solved
!    -3 the problem dimensions are too large for CLP (or n < 0 or m < 0)
!    -9 the problem is primal infeasible
!   -11 the problem is unbounded (the dual problem is infeasible)
!   -18 the iteration limit was reached
!   -19 the time limit was reached
!  -120 CLP failed; see %clp_status and %clp_secondary_status
!  -199 CLP is not available (the dummy has been called)

        INTEGER ( KIND = ip_ ) :: status = 0

!  the status (from Clp_status) and secondary status (from
!   Clp_secondaryStatus) returned by CLP

        INTEGER ( KIND = ip_ ) :: clp_status = 0
        INTEGER ( KIND = ip_ ) :: clp_secondary_status = 0

!  the status of the last attempted allocation/deallocation

        INTEGER ( KIND = ip_ ) :: alloc_status = 0

!  the name of the array for which an allocation/deallocation error ocurred

        CHARACTER ( LEN = 80 ) :: bad_alloc = REPEAT( ' ', 80 )

!  the total number of iterations required

        INTEGER ( KIND = ip_ ) :: iter = - 1

!  the value of the objective function at the best estimate of the solution
!   determined by CLP_solve

        REAL ( KIND = rp_ ) :: obj = HUGE( one )

!  the sums of the primal and dual infeasibilities reported by CLP

        REAL ( KIND = rp_ ) :: primal_infeasibility = HUGE( one )
        REAL ( KIND = rp_ ) :: dual_infeasibility = HUGE( one )

      END TYPE CLP_inform_type

!  - - - - - - - - - - - - -
!   data derived type for CLP
!  - - - - - - - - - - - - -

      TYPE, PUBLIC :: CLP_data_type
        INTEGER ( KIND = ip_ ) :: a_m, a_n, a_ne, h_n, h_ne
        INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: A_ptr, A_row
        INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: H_ptr, H_row
        REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: A_val, H_val
        INTEGER ( KIND = C_INT ), ALLOCATABLE, DIMENSION( : ) :: A_ptr_c
        INTEGER ( KIND = C_INT ), ALLOCATABLE, DIMENSION( : ) :: A_row_c
        INTEGER ( KIND = C_INT ), ALLOCATABLE, DIMENSION( : ) :: H_ptr_c
        INTEGER ( KIND = C_INT ), ALLOCATABLE, DIMENSION( : ) :: H_row_c
        REAL ( KIND = C_DOUBLE ), ALLOCATABLE, DIMENSION( : ) :: A_val_c
        REAL ( KIND = C_DOUBLE ), ALLOCATABLE, DIMENSION( : ) :: H_val_c
        REAL ( KIND = C_DOUBLE ), ALLOCATABLE, DIMENSION( : ) :: G_c
        REAL ( KIND = C_DOUBLE ), ALLOCATABLE, DIMENSION( : ) :: X_l_c, X_u_c
        REAL ( KIND = C_DOUBLE ), ALLOCATABLE, DIMENSION( : ) :: C_l_c, C_u_c
        TYPE ( C_PTR ) :: model = C_NULL_PTR
      END TYPE CLP_data_type

   CONTAINS

!-*-*-*-*-*-*-   C L P _ I N I T I A L I Z E   S U B R O U T I N E   -*-*-*-*-*-

      SUBROUTINE CLP_initialize( data, control, inform )

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-
!
!  Default control data for CLP. This routine should be called before
!  CLP_solve
!
!  ---------------------------------------------------------------------------
!
!  Arguments:
!
!  data     private internal data
!  control  a structure containing control information. See preamble
!  inform   a structure containing output information. See preamble
!
! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Dummy arguments

      TYPE ( CLP_data_type ), INTENT( INOUT ) :: data
      TYPE ( CLP_control_type ), INTENT( OUT ) :: control
      TYPE ( CLP_inform_type ), INTENT( OUT ) :: inform

!  any CLP model left by a previous solve is removed

      IF ( C_ASSOCIATED( data%model ) ) CALL Clp_deleteModel( data%model )
      data%model = C_NULL_PTR
      inform%status = GALAHAD_ok

      RETURN

!  End of CLP_initialize

      END SUBROUTINE CLP_initialize

!-*-*-*-*-   C L P _ R E A D _ S P E C F I L E  S U B R O U T I N E   -*-*-*-*-

      SUBROUTINE CLP_read_specfile( control, device, alt_specname )

!  Reads the content of a specification file, and performs the assignment of
!  values associated with given keywords to the corresponding control parameters

!  The default values as given by CLP_initialize could (roughly)
!  have been set as:

! BEGIN CLP SPECIFICATIONS (DEFAULT)
!  error-printout-device                             6
!  printout-device                                   6
!  print-level                                       0
!  clp-log-level                                     0
!  maximum-number-of-iterations                      2147483647
!  scaling                                           3
!  infinity-value                                    1.0D+19
!  primal-tolerance                                  1.0D-7
!  dual-tolerance                                    1.0D-7
!  maximum-cpu-time-limit                            -1.0
!  algorithm                                         choose
!  space-critical                                    no
!  deallocate-error-fatal                            no
!  output-line-prefix                                ""
! END CLP SPECIFICATIONS (DEFAULT)

!  Dummy arguments

      TYPE ( CLP_control_type ), INTENT( INOUT ) :: control
      INTEGER ( KIND = ip_ ), INTENT( IN ) :: device
      CHARACTER( LEN = * ), OPTIONAL :: alt_specname

!  Local variables

      INTEGER ( KIND = ip_ ), PARAMETER :: error = 1
      INTEGER ( KIND = ip_ ), PARAMETER :: out = error + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: print_level = out + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: clp_log_level = print_level + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: maximum_iterations                  &
                                             = clp_log_level + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: scaling = maximum_iterations + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: infinity = scaling + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: primal_tolerance = infinity + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: dual_tolerance                      &
                                             = primal_tolerance + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: time_limit = dual_tolerance + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: algorithm = time_limit + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: space_critical = algorithm + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: deallocate_error_fatal              &
                                             = space_critical + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: prefix = deallocate_error_fatal + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: lspec = prefix
      CHARACTER( LEN = 3 ), PARAMETER :: specname = 'CLP'
      TYPE ( SPECFILE_item_type ), DIMENSION( lspec ) :: spec

!  define the keywords

      spec( error )%keyword = 'error-printout-device'
      spec( out )%keyword = 'printout-device'
      spec( print_level )%keyword = 'print-level'
      spec( clp_log_level )%keyword = 'clp-log-level'
      spec( maximum_iterations )%keyword = 'maximum-number-of-iterations'
      spec( scaling )%keyword = 'scaling'
      spec( infinity )%keyword = 'infinity-value'
      spec( primal_tolerance )%keyword = 'primal-tolerance'
      spec( dual_tolerance )%keyword = 'dual-tolerance'
      spec( time_limit )%keyword = 'maximum-cpu-time-limit'
      spec( algorithm )%keyword = 'algorithm'
      spec( space_critical )%keyword = 'space-critical'
      spec( deallocate_error_fatal )%keyword = 'deallocate-error-fatal'
      spec( prefix )%keyword = 'output-line-prefix'

!  read the specfile

      IF ( PRESENT( alt_specname ) ) THEN
        CALL SPECFILE_read( device, alt_specname, spec, lspec, control%error )
      ELSE
        CALL SPECFILE_read( device, specname, spec, lspec, control%error )
      END IF

!  interpret the result

!  set integer values

      CALL SPECFILE_assign_value( spec( error ), control%error,                &
                                  control%error )
      CALL SPECFILE_assign_value( spec( out ), control%out,                    &
                                  control%error )
      CALL SPECFILE_assign_value( spec( print_level ), control%print_level,    &
                                  control%error )
      CALL SPECFILE_assign_value( spec( clp_log_level ),                       &
                                  control%clp_log_level,                       &
                                  control%error )
      CALL SPECFILE_assign_value( spec( maximum_iterations ),                  &
                                  control%maximum_iterations,                  &
                                  control%error )
      CALL SPECFILE_assign_value( spec( scaling ), control%scaling,            &
                                  control%error )

!  set real values

      CALL SPECFILE_assign_value( spec( infinity ), control%infinity,          &
                                  control%error )
      CALL SPECFILE_assign_value( spec( primal_tolerance ),                    &
                                  control%primal_tolerance,                    &
                                  control%error )
      CALL SPECFILE_assign_value( spec( dual_tolerance ),                      &
                                  control%dual_tolerance,                      &
                                  control%error )
      CALL SPECFILE_assign_value( spec( time_limit ), control%time_limit,      &
                                  control%error )

!  set logical values

      CALL SPECFILE_assign_value( spec( space_critical ),                      &
                                  control%space_critical,                      &
                                  control%error )
      CALL SPECFILE_assign_value( spec( deallocate_error_fatal ),              &
                                  control%deallocate_error_fatal,              &
                                  control%error )

!  set character values

      CALL SPECFILE_assign_value( spec( algorithm ), control%algorithm,        &
                                  control%error )
      CALL SPECFILE_assign_value( spec( prefix ), control%prefix,              &
                                  control%error )

      RETURN

!  End of CLP_read_specfile

      END SUBROUTINE CLP_read_specfile

!-*-*-*-*-*-*-*-*-*-   C L P _ S O L V E   S U B R O U T I N E   -*-*-*-*-*-*-*-

      SUBROUTINE CLP_solve( prob, data, control, inform )

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-
!
!  Solve the linear or convex quadratic program
!
!     minimize     1/2 x^T H x + g^T x + f
!
!     subject to   c_l <= A x <= c_u  and  x_l <= x <= x_u
!
!  using CLP. H is used if %H%type is set and is not 'ZERO' or 'NONE', and
!  must then be positive semi-definite. The Lagrange multipliers y and dual
!  variables z satisfy g + H x = A^T y + z at the solution
!
!  Arguments:
!
!  prob     a structure of type QPT_problem_type that holds the problem.
!           %n, %m, %A, %G, %f, %X_l, %X_u, %C_l, %C_u (and %H for a QP)
!           must be set, and %X, %Y, %Z and %C are set on exit
!  data     private internal data
!  control  a structure containing control information. See preamble
!  inform   a structure containing output information. See preamble
!
! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Dummy arguments

      TYPE ( QPT_problem_type ), INTENT( INOUT ) :: prob
      TYPE ( CLP_data_type ), INTENT( INOUT ) :: data
      TYPE ( CLP_control_type ), INTENT( IN ) :: control
      TYPE ( CLP_inform_type ), INTENT( OUT ) :: inform

!  Local variables

      INTEGER ( KIND = ip_ ) :: i, m, n
      INTEGER ( KIND = C_INT ) :: n_c, m_c, solve_status
      LOGICAL :: qp, printe
      CHARACTER ( LEN = 80 ) :: array_name
      TYPE ( CONVERT_control_type ) :: control_convert
      TYPE ( CONVERT_inform_type ) :: inform_convert
      TYPE ( C_PTR ) :: c_vector
      REAL ( KIND = C_DOUBLE ), POINTER, DIMENSION( : ) :: f_vector

      n = prob%n ; m = prob%m
      printe = control%error > 0 .AND. control%print_level > 0

!  check that the dimensions are allowed. CLP uses (32-bit) C int indices

      IF ( n < 0 .OR. m < 0 .OR. n > clp_huge_int .OR. m > clp_huge_int ) THEN
        inform%status = GALAHAD_error_restrictions
        RETURN
      END IF

!  convert A into sparse-column format

      prob%A%m = m ; prob%A%n = n
      CALL CONVERT_to_sparse_column_format( prob%A, data%a_m, data%a_n,        &
                                            data%a_ne, data%A_val,             &
                                            data%A_row, data%A_ptr,            &
                                            control_convert, inform_convert )
      IF ( inform_convert%status /= GALAHAD_ok ) THEN
        inform%status = inform_convert%status
        inform%alloc_status = inform_convert%alloc_status
        RETURN
      END IF
      IF ( data%a_ne > clp_huge_int ) THEN
        inform%status = GALAHAD_error_restrictions
        RETURN
      END IF

!  check to see if the problem is a QP

      IF ( ALLOCATED( prob%H%type ) ) THEN
        SELECT CASE ( SMT_get( prob%H%type ) )
        CASE ( 'IDENTITY', 'SCALED_IDENTITY', 'DIAGONAL' )
          data%h_ne = n
        CASE ( 'DENSE', 'DENSE_BY_ROWS', 'DENSE_BY_COLUMNS' )
          data%h_ne = ( n * ( n + 1 ) ) / 2
        CASE ( 'SPARSE_BY_ROWS', 'SPARSE_BY_COLUMNS' )
          data%h_ne = prob%H%ptr( n + 1 ) - 1
        CASE ( 'COORDINATE' )
          data%h_ne = prob%H%ne
        CASE DEFAULT
          data%h_ne = 0
        END SELECT
      ELSE
        data%h_ne = 0
      END IF
      qp = data%h_ne > 0

!  convert H into symmetric sparse-column format (lower triangle by columns)

      IF ( qp ) THEN
        prob%H%m = n ; prob%H%n = n
        CALL CONVERT_to_symmetric_sparse_column_format( prob%H, data%h_n,      &
                                                        data%h_ne, data%H_val, &
                                                        data%H_row, data%H_ptr,&
                                                        control_convert,       &
                                                        inform_convert )
        IF ( inform_convert%status /= GALAHAD_ok ) THEN
          inform%status = inform_convert%status
          inform%alloc_status = inform_convert%alloc_status
          RETURN
        END IF
        IF ( data%h_ne > clp_huge_int ) THEN
          inform%status = GALAHAD_error_restrictions
          RETURN
        END IF
      END IF

!  allocate space for CLP's copies of the data

      CALL CLP_resize( n + 1, data%A_ptr_c, 'clp: data%A_ptr_c',               &
                       control, inform )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      CALL CLP_resize( MAX( data%a_ne, 1_ip_ ), data%A_row_c,                 &
                       'clp: data%A_row_c', control, inform )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      CALL CLP_resize( MAX( data%a_ne, 1_ip_ ), data%A_val_c,                 &
                       'clp: data%A_val_c', control, inform )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      CALL CLP_resize( MAX( n, 1_ip_ ), data%G_c, 'clp: data%G_c',             &
                       control, inform )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      CALL CLP_resize( MAX( n, 1_ip_ ), data%X_l_c, 'clp: data%X_l_c',         &
                       control, inform )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      CALL CLP_resize( MAX( n, 1_ip_ ), data%X_u_c, 'clp: data%X_u_c',         &
                       control, inform )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      CALL CLP_resize( MAX( m, 1_ip_ ), data%C_l_c, 'clp: data%C_l_c',         &
                       control, inform )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      CALL CLP_resize( MAX( m, 1_ip_ ), data%C_u_c, 'clp: data%C_u_c',         &
                       control, inform )
      IF ( inform%status /= GALAHAD_ok ) RETURN

!  copy A, using zero-based indices

      data%A_ptr_c( : n + 1 ) = INT( data%A_ptr( : n + 1 ) - 1, KIND = C_INT )
      data%A_row_c( : data%a_ne )                                              &
        = INT( data%A_row( : data%a_ne ) - 1, KIND = C_INT )
      data%A_val_c( : data%a_ne )                                              &
        = REAL( data%A_val( : data%a_ne ), KIND = C_DOUBLE )

!  copy g (taking account of prob%gradient_kind) and the bounds; bounds
!  that are infinite (see control%infinity) are passed to CLP as its infinity

      SELECT CASE ( prob%gradient_kind )
      CASE ( 0 )
        data%G_c( : n ) = 0.0_C_DOUBLE
      CASE ( 1 )
        data%G_c( : n ) = 1.0_C_DOUBLE
      CASE DEFAULT
        data%G_c( : n ) = REAL( prob%G( : n ), KIND = C_DOUBLE )
      END SELECT
      DO i = 1, n
        IF ( prob%X_l( i ) > - control%infinity ) THEN
          data%X_l_c( i ) = REAL( prob%X_l( i ), KIND = C_DOUBLE )
        ELSE
          data%X_l_c( i ) = - clp_infinity
        END IF
        IF ( prob%X_u( i ) < control%infinity ) THEN
          data%X_u_c( i ) = REAL( prob%X_u( i ), KIND = C_DOUBLE )
        ELSE
          data%X_u_c( i ) = clp_infinity
        END IF
      END DO
      DO i = 1, m
        IF ( prob%C_l( i ) > - control%infinity ) THEN
          data%C_l_c( i ) = REAL( prob%C_l( i ), KIND = C_DOUBLE )
        ELSE
          data%C_l_c( i ) = - clp_infinity
        END IF
        IF ( prob%C_u( i ) < control%infinity ) THEN
          data%C_u_c( i ) = REAL( prob%C_u( i ), KIND = C_DOUBLE )
        ELSE
          data%C_u_c( i ) = clp_infinity
        END IF
      END DO

!  copy H, using zero-based indices

      IF ( qp ) THEN
        CALL CLP_resize( n + 1, data%H_ptr_c, 'clp: data%H_ptr_c',             &
                         control, inform )
        IF ( inform%status /= GALAHAD_ok ) RETURN

        CALL CLP_resize( data%h_ne, data%H_row_c, 'clp: data%H_row_c',         &
                         control, inform )
        IF ( inform%status /= GALAHAD_ok ) RETURN

        CALL CLP_resize( data%h_ne, data%H_val_c, 'clp: data%H_val_c',         &
                         control, inform )
        IF ( inform%status /= GALAHAD_ok ) RETURN

        data%H_ptr_c( : n + 1 ) = INT( data%H_ptr( : n + 1 ) - 1, KIND = C_INT )
        data%H_row_c( : data%h_ne )                                            &
          = INT( data%H_row( : data%h_ne ) - 1, KIND = C_INT )
        data%H_val_c( : data%h_ne )                                            &
          = REAL( data%H_val( : data%h_ne ), KIND = C_DOUBLE )
      END IF

!  make sure that there is space for the solution

      array_name = 'clp: prob%X'
      CALL SPACE_resize_array( n, prob%X, inform%status,                       &
             inform%alloc_status, array_name = array_name,                     &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      array_name = 'clp: prob%Z'
      CALL SPACE_resize_array( n, prob%Z, inform%status,                       &
             inform%alloc_status, array_name = array_name,                     &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      array_name = 'clp: prob%C'
      CALL SPACE_resize_array( m, prob%C, inform%status,                       &
             inform%alloc_status, array_name = array_name,                     &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      array_name = 'clp: prob%Y'
      CALL SPACE_resize_array( m, prob%Y, inform%status,                       &
             inform%alloc_status, array_name = array_name,                     &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) RETURN

!  create a new CLP model, removing any left by a previous solve

      IF ( C_ASSOCIATED( data%model ) ) CALL Clp_deleteModel( data%model )
      data%model = Clp_newModel( )

!  make sure that CLP is available (the dummy returns a null model)

      IF ( .NOT. C_ASSOCIATED( data%model ) ) THEN
        inform%status = GALAHAD_unavailable_solver
        IF ( printe ) WRITE( control%error,                                    &
          "( ' call to CLP failed, substitute dummy package called' )" )
        RETURN
      END IF

!  pass the problem to CLP

      n_c = INT( n, KIND = C_INT ) ; m_c = INT( m, KIND = C_INT )
      CALL Clp_loadProblem( data%model, n_c, m_c, data%A_ptr_c,                &
                            data%A_row_c, data%A_val_c, data%X_l_c,            &
                            data%X_u_c, data%G_c, data%C_l_c, data%C_u_c )
      IF ( qp ) CALL Clp_loadQuadraticObjective( data%model, n_c,              &
                                                 data%H_ptr_c, data%H_row_c,   &
                                                 data%H_val_c )

!  set the controls

      CALL Clp_setLogLevel( data%model,                                        &
        INT( MAX( 0_ip_, MIN( control%clp_log_level, 4_ip_ ) ), KIND = C_INT ) )
      CALL Clp_scaling( data%model,                                            &
        INT( MAX( 0_ip_, MIN( control%scaling, 4_ip_ ) ), KIND = C_INT ) )
      CALL Clp_setMaximumIterations( data%model,                               &
        INT( MAX( 0_ip_, MIN( control%maximum_iterations, clp_huge_int ) ),    &
             KIND = C_INT ) )
      CALL Clp_setMaximumSeconds( data%model,                                  &
                                  REAL( control%time_limit, KIND = C_DOUBLE ) )
      CALL Clp_setPrimalTolerance( data%model,                                 &
        REAL( control%primal_tolerance, KIND = C_DOUBLE ) )
      CALL Clp_setDualTolerance( data%model,                                   &
        REAL( control%dual_tolerance, KIND = C_DOUBLE ) )

!  solve the problem with the chosen algorithm

      SELECT CASE ( TRIM( control%algorithm ) )
      CASE ( 'dual' )
        solve_status = Clp_dual( data%model, 0_C_INT )
      CASE ( 'primal' )
        solve_status = Clp_primal( data%model, 0_C_INT )
      CASE ( 'barrier' )
        solve_status = Clp_initialBarrierSolve( data%model )
      CASE ( 'barrier_no_crossover' )
        solve_status = Clp_initialBarrierNoCrossSolve( data%model )
      CASE DEFAULT
        solve_status = Clp_initialSolve( data%model )
      END SELECT

!  record the exit status

      inform%clp_status = INT( Clp_status( data%model ), KIND = ip_ )
      inform%clp_secondary_status                                              &
        = INT( Clp_secondaryStatus( data%model ), KIND = ip_ )
      SELECT CASE ( inform%clp_status )
      CASE ( clp_optimal )
        inform%status = GALAHAD_ok
      CASE ( clp_primal_infeasible )
        inform%status = GALAHAD_error_primal_infeasible
      CASE ( clp_dual_infeasible )
        inform%status = GALAHAD_error_unbounded
      CASE ( clp_stopped_on_limit )
        IF ( inform%clp_secondary_status == clp_stopped_on_time ) THEN
          inform%status = GALAHAD_error_time_limit
        ELSE
          inform%status = GALAHAD_error_max_iterations
        END IF
      CASE DEFAULT
        inform%status = GALAHAD_error_clp
      END SELECT
      IF ( printe .AND. inform%status /= GALAHAD_ok ) WRITE( control%error,    &
         "( ' CLP status = ', I0, ', secondary status = ', I0 )" )             &
         inform%clp_status, inform%clp_secondary_status

!  recover the iteration count, objective value and infeasibilities

      inform%iter = INT( Clp_numberIterations( data%model ), KIND = ip_ )
      inform%obj = REAL( Clp_objectiveValue( data%model ), KIND = rp_ )        &
                     + prob%f
      inform%primal_infeasibility                                              &
        = REAL( Clp_sumPrimalInfeasibilities( data%model ), KIND = rp_ )
      inform%dual_infeasibility                                                &
        = REAL( Clp_sumDualInfeasibilities( data%model ), KIND = rp_ )

!  recover the primal and dual solutions. CLP's row prices and reduced costs
!  are the y and z for which g + H x = A^T y + z

      c_vector = Clp_getColSolution( data%model )
      IF ( n > 0 .AND. C_ASSOCIATED( c_vector ) ) THEN
        CALL C_F_POINTER( c_vector, f_vector, (/ n /) )
        prob%X( : n ) = REAL( f_vector( : n ), KIND = rp_ )
      END IF
      c_vector = Clp_getReducedCost( data%model )
      IF ( n > 0 .AND. C_ASSOCIATED( c_vector ) ) THEN
        CALL C_F_POINTER( c_vector, f_vector, (/ n /) )
        prob%Z( : n ) = REAL( f_vector( : n ), KIND = rp_ )
      END IF
      c_vector = Clp_getRowActivity( data%model )
      IF ( m > 0 .AND. C_ASSOCIATED( c_vector ) ) THEN
        CALL C_F_POINTER( c_vector, f_vector, (/ m /) )
        prob%C( : m ) = REAL( f_vector( : m ), KIND = rp_ )
      END IF
      c_vector = Clp_getRowPrice( data%model )
      IF ( m > 0 .AND. C_ASSOCIATED( c_vector ) ) THEN
        CALL C_F_POINTER( c_vector, f_vector, (/ m /) )
        prob%Y( : m ) = REAL( f_vector( : m ), KIND = rp_ )
      END IF

      RETURN

!  End of CLP_solve

      END SUBROUTINE CLP_solve

!-*-*-*-*-*-*-   C L P _ T E R M I N A T E   S U B R O U T I N E   -*-*-*-*-*-*-

      SUBROUTINE CLP_terminate( data, control, inform )

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-
!
!  Deallocate internal arrays at the end of the computation
!
!  Arguments:
!
!   data    see Subroutine CLP_initialize
!   control see Subroutine CLP_initialize
!   inform  see Subroutine CLP_solve
!
! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Dummy arguments

      TYPE ( CLP_data_type ), INTENT( INOUT ) :: data
      TYPE ( CLP_control_type ), INTENT( IN ) :: control
      TYPE ( CLP_inform_type ), INTENT( INOUT ) :: inform

!  Local variables

      CHARACTER ( LEN = 80 ) :: array_name

!  remove the CLP model

      IF ( C_ASSOCIATED( data%model ) ) CALL Clp_deleteModel( data%model )
      data%model = C_NULL_PTR

!  deallocate arrays

      array_name = 'clp: data%A_ptr'
      CALL SPACE_dealloc_array( data%A_ptr, inform%status,                     &
             inform%alloc_status, array_name = array_name,                     &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'clp: data%A_row'
      CALL SPACE_dealloc_array( data%A_row, inform%status,                     &
             inform%alloc_status, array_name = array_name,                     &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'clp: data%A_val'
      CALL SPACE_dealloc_array( data%A_val, inform%status,                     &
             inform%alloc_status, array_name = array_name,                     &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'clp: data%H_ptr'
      CALL SPACE_dealloc_array( data%H_ptr, inform%status,                     &
             inform%alloc_status, array_name = array_name,                     &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'clp: data%H_row'
      CALL SPACE_dealloc_array( data%H_row, inform%status,                     &
             inform%alloc_status, array_name = array_name,                     &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'clp: data%H_val'
      CALL SPACE_dealloc_array( data%H_val, inform%status,                     &
             inform%alloc_status, array_name = array_name,                     &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL CLP_dealloc( data%A_ptr_c, 'clp: data%A_ptr_c', control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL CLP_dealloc( data%A_row_c, 'clp: data%A_row_c', control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL CLP_dealloc( data%A_val_c, 'clp: data%A_val_c', control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL CLP_dealloc( data%H_ptr_c, 'clp: data%H_ptr_c', control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL CLP_dealloc( data%H_row_c, 'clp: data%H_row_c', control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL CLP_dealloc( data%H_val_c, 'clp: data%H_val_c', control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL CLP_dealloc( data%G_c, 'clp: data%G_c', control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL CLP_dealloc( data%X_l_c, 'clp: data%X_l_c', control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL CLP_dealloc( data%X_u_c, 'clp: data%X_u_c', control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL CLP_dealloc( data%C_l_c, 'clp: data%C_l_c', control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL CLP_dealloc( data%C_u_c, 'clp: data%C_u_c', control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      RETURN

!  End of subroutine CLP_terminate

      END SUBROUTINE CLP_terminate

!-*-*-*-*-*-*-*-   C L P _ R E S I Z E _ I N T   S U B R O U T I N E   -*-*-*-

      SUBROUTINE CLP_resize_int( n, array, name, control, inform )

!  ensure that the C int array has length n. The SPACE routines only handle
!  GALAHAD's own kinds, so the array is (re)allocated directly

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: n
      INTEGER ( KIND = C_INT ), ALLOCATABLE, DIMENSION( : ) :: array
      CHARACTER ( LEN = * ), INTENT( IN ) :: name
      TYPE ( CLP_control_type ), INTENT( IN ) :: control
      TYPE ( CLP_inform_type ), INTENT( INOUT ) :: inform

      inform%status = GALAHAD_ok
      IF ( ALLOCATED( array ) ) THEN
        IF ( SIZE( array ) == n .OR. ( SIZE( array ) > n .AND.                 &
             .NOT. control%space_critical ) ) RETURN
        DEALLOCATE( array, STAT = inform%alloc_status )
        IF ( inform%alloc_status /= 0 ) THEN
          inform%status = GALAHAD_error_deallocate
          inform%bad_alloc = name ; RETURN
        END IF
      END IF
      ALLOCATE( array( n ), STAT = inform%alloc_status )
      IF ( inform%alloc_status /= 0 ) THEN
        inform%status = GALAHAD_error_allocate
        inform%bad_alloc = name
      END IF
      RETURN

!  End of subroutine CLP_resize_int

      END SUBROUTINE CLP_resize_int

!-*-*-*-*-*-*-   C L P _ R E S I Z E _ R E A L   S U B R O U T I N E   -*-*-*-

      SUBROUTINE CLP_resize_real( n, array, name, control, inform )

!  ensure that the C double array has length n (see CLP_resize_int)

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: n
      REAL ( KIND = C_DOUBLE ), ALLOCATABLE, DIMENSION( : ) :: array
      CHARACTER ( LEN = * ), INTENT( IN ) :: name
      TYPE ( CLP_control_type ), INTENT( IN ) :: control
      TYPE ( CLP_inform_type ), INTENT( INOUT ) :: inform

      inform%status = GALAHAD_ok
      IF ( ALLOCATED( array ) ) THEN
        IF ( SIZE( array ) == n .OR. ( SIZE( array ) > n .AND.                 &
             .NOT. control%space_critical ) ) RETURN
        DEALLOCATE( array, STAT = inform%alloc_status )
        IF ( inform%alloc_status /= 0 ) THEN
          inform%status = GALAHAD_error_deallocate
          inform%bad_alloc = name ; RETURN
        END IF
      END IF
      ALLOCATE( array( n ), STAT = inform%alloc_status )
      IF ( inform%alloc_status /= 0 ) THEN
        inform%status = GALAHAD_error_allocate
        inform%bad_alloc = name
      END IF
      RETURN

!  End of subroutine CLP_resize_real

      END SUBROUTINE CLP_resize_real

!-*-*-*-*-*-*-   C L P _ D E A L L O C _ I N T   S U B R O U T I N E   -*-*-*-

      SUBROUTINE CLP_dealloc_int( array, name, control, inform )

!  deallocate the C int array

!  Dummy arguments

      INTEGER ( KIND = C_INT ), ALLOCATABLE, DIMENSION( : ) :: array
      CHARACTER ( LEN = * ), INTENT( IN ) :: name
      TYPE ( CLP_control_type ), INTENT( IN ) :: control
      TYPE ( CLP_inform_type ), INTENT( INOUT ) :: inform

      inform%status = GALAHAD_ok
      IF ( .NOT. ALLOCATED( array ) ) RETURN
      DEALLOCATE( array, STAT = inform%alloc_status )
      IF ( inform%alloc_status /= 0 ) THEN
        inform%status = GALAHAD_error_deallocate
        inform%bad_alloc = name
        IF ( control%error > 0 ) WRITE( control%error,                         &
          "( ' ** Deallocation error for ', A, ', status = ', I0 )" )          &
          TRIM( name ), inform%alloc_status
      END IF
      RETURN

!  End of subroutine CLP_dealloc_int

      END SUBROUTINE CLP_dealloc_int

!-*-*-*-*-*-   C L P _ D E A L L O C _ R E A L   S U B R O U T I N E   -*-*-*-

      SUBROUTINE CLP_dealloc_real( array, name, control, inform )

!  deallocate the C double array

!  Dummy arguments

      REAL ( KIND = C_DOUBLE ), ALLOCATABLE, DIMENSION( : ) :: array
      CHARACTER ( LEN = * ), INTENT( IN ) :: name
      TYPE ( CLP_control_type ), INTENT( IN ) :: control
      TYPE ( CLP_inform_type ), INTENT( INOUT ) :: inform

      inform%status = GALAHAD_ok
      IF ( .NOT. ALLOCATED( array ) ) RETURN
      DEALLOCATE( array, STAT = inform%alloc_status )
      IF ( inform%alloc_status /= 0 ) THEN
        inform%status = GALAHAD_error_deallocate
        inform%bad_alloc = name
        IF ( control%error > 0 ) WRITE( control%error,                         &
          "( ' ** Deallocation error for ', A, ', status = ', I0 )" )          &
          TRIM( name ), inform%alloc_status
      END IF
      RETURN

!  End of subroutine CLP_dealloc_real

      END SUBROUTINE CLP_dealloc_real

!-*-*-*-*-*-*-*-  E N D  o f  G A L A H A D _ C L P   M O D U L E  -*-*-*-*-*-*-

   END MODULE GALAHAD_CLP_precision
