! THIS VERSION: GALAHAD 5.6 - 2026-12-21 AT 13:54 GMT.
! SPDX-License-Identifier: BSD-3-Clause

#include "galahad_modules.h"

!-*-*-*-*-*-*-*-*-  G A L A H A D _ S O P L E X   M O D U L E  -*-*-*-*-*-*-*-*-

!  Copyright reserved, Gould/Orban/Toint, for GALAHAD productions
!  Principal author: Nick Gould

!  History -
!   originally released in GALAHAD Version 5.6. December 21st 2026

!  For full documentation, see
!   http://galahad.rl.ac.uk/galahad-www/specs.html

   MODULE GALAHAD_SOPLEX_precision

!     ------------------------------------------------
!     |                                              |
!     | Minimize the linear objective                |
!     |                                              |
!     |                g^T x + f                     |
!     |                                              |
!     | subject to the linear constraints and bounds |
!     |                                              |
!     |          c_l <= A x <= c_u                   |
!     |          x_l <=  x <= x_u                    |
!     |                                              |
!     | using the SoPlex package (which must be      |
!     | provided externally). See README.soplex for  |
!     | details of how this is possible              |
!     |                                              |
!     ------------------------------------------------

      USE, INTRINSIC :: ISO_C_BINDING, ONLY: C_INT, C_DOUBLE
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
                                 GALAHAD_error_soplex
      USE GALAHAD_SPACE_precision, ONLY: SPACE_resize_array, SPACE_dealloc_array
      USE GALAHAD_SPECFILE_precision, ONLY: SPECFILE_item_type, SPECFILE_read, &
                                            SPECFILE_assign_value
      USE GALAHAD_SMT_precision, ONLY: SMT_type, SMT_get, SMT_put
      USE GALAHAD_QPT_precision, ONLY: QPT_problem_type
      USE GALAHAD_CONVERT_precision, ONLY: CONVERT_control_type,               &
                                           CONVERT_inform_type,                &
                                           CONVERT_to_sparse_column_format

      IMPLICIT NONE ( TYPE, EXTERNAL )

      PRIVATE
      PUBLIC :: SOPLEX_initialize, SOPLEX_read_specfile, SOPLEX_solve,         &
                SOPLEX_terminate, QPT_problem_type, SMT_type, SMT_get, SMT_put

!----------------------
!   I n t e r f a c e s
!----------------------

      INTERFACE SOPLEX_resize
        MODULE PROCEDURE SOPLEX_resize_int, SOPLEX_resize_real
      END INTERFACE SOPLEX_resize

      INTERFACE SOPLEX_dealloc
        MODULE PROCEDURE SOPLEX_dealloc_int, SOPLEX_dealloc_real
      END INTERFACE SOPLEX_dealloc

!----------------------
!   P a r a m e t e r s
!----------------------

      REAL ( KIND = rp_ ), PARAMETER :: one = 1.0_rp_
      REAL ( KIND = rp_ ), PARAMETER :: ten = 10.0_rp_
      REAL ( KIND = C_DOUBLE ), PARAMETER :: soplex_infinity                   &
                                               = HUGE( 1.0_C_DOUBLE )

!  the largest dimension that SoPlex can handle

      INTEGER ( KIND = ip_ ), PARAMETER :: soplex_huge_int = HUGE( 1_C_INT )

!---------------------------------------
!   S o P l e x   p a r a m e t e r s
!---------------------------------------

!  status values returned by SoPlex (SPxSolverBase::Status)

      INTEGER ( KIND = ip_ ), PARAMETER :: soplex_abort_time = - 7
      INTEGER ( KIND = ip_ ), PARAMETER :: soplex_abort_iter = - 6
      INTEGER ( KIND = ip_ ), PARAMETER :: soplex_optimal = 1
      INTEGER ( KIND = ip_ ), PARAMETER :: soplex_unbounded = 2
      INTEGER ( KIND = ip_ ), PARAMETER :: soplex_infeasible = 3
      INTEGER ( KIND = ip_ ), PARAMETER :: soplex_inf_or_unbd = 4

!-----------------------------------------------
!   G A L A H A D   S o P l e x   b i n d i n g s
!-----------------------------------------------

      INTERFACE
        FUNCTION galahad_soplex_available( ) RESULT( available )               &
                 BIND( C, NAME = 'galahad_soplex_available' )
          IMPORT :: C_INT
          INTEGER ( KIND = C_INT ) :: available
        END FUNCTION galahad_soplex_available

        FUNCTION galahad_soplex_solve( n, m, a_ptr, a_row, a_val, g, x_l, x_u, &
                                       c_l, c_u, verbosity, algorithm,         &
                                       iteration_limit, scaler, simplifier,    &
                                       exact, feasibility_tolerance,           &
                                       optimality_tolerance, time_limit,       &
                                       x, c, y, z, has_solution,               &
                                       soplex_status, iter, obj, solve_time )  &
                 RESULT( status ) BIND( C, NAME = 'galahad_soplex_solve' )
          IMPORT :: C_INT, C_DOUBLE
          INTEGER ( KIND = C_INT ), VALUE :: n, m
          INTEGER ( KIND = C_INT ), DIMENSION( * ) :: a_ptr, a_row
          REAL ( KIND = C_DOUBLE ), DIMENSION( * ) :: a_val, g, x_l, x_u
          REAL ( KIND = C_DOUBLE ), DIMENSION( * ) :: c_l, c_u
          INTEGER ( KIND = C_INT ), VALUE :: verbosity, algorithm
          INTEGER ( KIND = C_INT ), VALUE :: iteration_limit, scaler
          INTEGER ( KIND = C_INT ), VALUE :: simplifier, exact
          REAL ( KIND = C_DOUBLE ), VALUE :: feasibility_tolerance
          REAL ( KIND = C_DOUBLE ), VALUE :: optimality_tolerance, time_limit
          REAL ( KIND = C_DOUBLE ), DIMENSION( * ) :: x, c, y, z
          INTEGER ( KIND = C_INT ) :: has_solution, soplex_status, iter
          REAL ( KIND = C_DOUBLE ) :: obj, solve_time
          INTEGER ( KIND = C_INT ) :: status
        END FUNCTION galahad_soplex_solve
      END INTERFACE

!-------------------------------------------------
!  D e r i v e d   t y p e   d e f i n i t i o n s
!-------------------------------------------------

!  - - - - - - - - - - - - - - - - - - - - - - - -
!   control derived type with component defaults
!  - - - - - - - - - - - - - - - - - - - - - - - -

      TYPE, PUBLIC :: SOPLEX_control_type

!   error and warning diagnostics occur on stream error

        INTEGER ( KIND = ip_ ) :: error = 6

!   general output occurs on stream out

        INTEGER ( KIND = ip_ ) :: out = 6

!   the level of output required is specified by print_level

        INTEGER ( KIND = ip_ ) :: print_level = 0

!   the amount of output produced by SoPlex itself (on standard output):
!    0 errors, 1 warnings, 2 debug, 3 normal, 4 high, 5 full

        INTEGER ( KIND = ip_ ) :: soplex_verbosity = 0

!   the maximum number of iterations allowed (negative means no limit)

        INTEGER ( KIND = ip_ ) :: maximum_iterations = - 1

!   the scaling used by SoPlex: 0 none, 1 uni-equilibrium, 2 bi-equilibrium,
!    3 geometric (1 iteration), 4 geometric (8 iterations), 5 least squares,
!    6 geometric-equilibrium

        INTEGER ( KIND = ip_ ) :: scaling = 2

!   the presolve used by SoPlex: 0 none, 1 automatic, 2 PaPILO (if SoPlex
!    has been built with it), 3 SoPlex's internal presolve

        INTEGER ( KIND = ip_ ) :: presolve = 3

!   any bound larger than infinity in modulus will be regarded as infinite

        REAL ( KIND = rp_ ) :: infinity = ten ** 19

!   the primal (feasibility) and dual (optimality) feasibility tolerances
!    used by SoPlex

        REAL ( KIND = rp_ ) :: feasibility_tolerance = ten ** ( - 6 )
        REAL ( KIND = rp_ ) :: optimality_tolerance = ten ** ( - 6 )

!   the maximum time (in seconds) allowed; a negative value means no limit

        REAL ( KIND = rp_ ) :: time_limit = - one

!   the algorithm used: 'dual' (dual simplex) or 'primal' (primal simplex)

        CHARACTER ( LEN = 30 ) :: algorithm = 'dual' // REPEAT( ' ', 26 )

!   if %exact is true, the problem will be solved exactly, using rational
!    arithmetic, and the exact solution will be rounded to double precision.
!    The tolerances are then ignored

        LOGICAL :: exact = .FALSE.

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

      END TYPE SOPLEX_control_type

!  - - - - - - - - - - - - - - - - - - - - -
!   inform derived type with component defaults
!  - - - - - - - - - - - - - - - - - - - - -

      TYPE, PUBLIC :: SOPLEX_inform_type

!  return status. Possible values are
!     0 the problem has been solved
!    -3 the problem dimensions are too large for SoPlex (or n < 0 or m < 0)
!    -9 the problem is primal infeasible (or SoPlex cannot decide whether
!       it is infeasible or unbounded)
!   -11 the problem is unbounded
!   -18 the iteration limit was reached
!   -19 the time limit was reached
!  -121 SoPlex failed; see %soplex_status
!  -199 SoPlex is not available (the dummy has been called)

        INTEGER ( KIND = ip_ ) :: status = 0

!  the status returned by SoPlex (SPxSolverBase::Status)

        INTEGER ( KIND = ip_ ) :: soplex_status = 0

!  the status of the last attempted allocation/deallocation

        INTEGER ( KIND = ip_ ) :: alloc_status = 0

!  the name of the array for which an allocation/deallocation error ocurred

        CHARACTER ( LEN = 80 ) :: bad_alloc = REPEAT( ' ', 80 )

!  the total number of iterations required

        INTEGER ( KIND = ip_ ) :: iter = - 1

!  the value of the objective function at the best estimate of the solution
!   determined by SOPLEX_solve

        REAL ( KIND = rp_ ) :: obj = HUGE( one )

!  the time (in seconds) reported by SoPlex for its solve

        REAL ( KIND = rp_ ) :: time = 0.0_rp_

      END TYPE SOPLEX_inform_type

!  - - - - - - - - - - - - - - -
!   data derived type for SoPlex
!  - - - - - - - - - - - - - - -

      TYPE, PUBLIC :: SOPLEX_data_type
        INTEGER ( KIND = ip_ ) :: a_m, a_n, a_ne
        INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: A_ptr, A_row
        REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: A_val
        INTEGER ( KIND = C_INT ), ALLOCATABLE, DIMENSION( : ) :: A_ptr_c
        INTEGER ( KIND = C_INT ), ALLOCATABLE, DIMENSION( : ) :: A_row_c
        REAL ( KIND = C_DOUBLE ), ALLOCATABLE, DIMENSION( : ) :: A_val_c
        REAL ( KIND = C_DOUBLE ), ALLOCATABLE, DIMENSION( : ) :: G_c
        REAL ( KIND = C_DOUBLE ), ALLOCATABLE, DIMENSION( : ) :: X_l_c, X_u_c
        REAL ( KIND = C_DOUBLE ), ALLOCATABLE, DIMENSION( : ) :: C_l_c, C_u_c
        REAL ( KIND = C_DOUBLE ), ALLOCATABLE, DIMENSION( : ) :: X_c, Z_c
        REAL ( KIND = C_DOUBLE ), ALLOCATABLE, DIMENSION( : ) :: C_c, Y_c
      END TYPE SOPLEX_data_type

   CONTAINS

!-*-*-*-*-   S O P L E X _ I N I T I A L I Z E   S U B R O U T I N E   -*-*-*-*-

      SUBROUTINE SOPLEX_initialize( data, control, inform )

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-
!
!  Default control data for SoPlex. This routine should be called before
!  SOPLEX_solve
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

      TYPE ( SOPLEX_data_type ), INTENT( INOUT ) :: data
      TYPE ( SOPLEX_control_type ), INTENT( OUT ) :: control
      TYPE ( SOPLEX_inform_type ), INTENT( OUT ) :: inform

      data%a_ne = 0
      inform%status = GALAHAD_ok

      RETURN

!  End of SOPLEX_initialize

      END SUBROUTINE SOPLEX_initialize

!-*-*-   S O P L E X _ R E A D _ S P E C F I L E  S U B R O U T I N E   -*-*-

      SUBROUTINE SOPLEX_read_specfile( control, device, alt_specname )

!  Reads the content of a specification file, and performs the assignment of
!  values associated with given keywords to the corresponding control parameters

!  The default values as given by SOPLEX_initialize could (roughly)
!  have been set as:

! BEGIN SOPLEX SPECIFICATIONS (DEFAULT)
!  error-printout-device                             6
!  printout-device                                   6
!  print-level                                       0
!  soplex-verbosity                                  0
!  maximum-number-of-iterations                      -1
!  scaling                                           2
!  presolve                                          3
!  infinity-value                                    1.0D+19
!  feasibility-tolerance                             1.0D-6
!  optimality-tolerance                              1.0D-6
!  maximum-cpu-time-limit                            -1.0
!  algorithm                                         dual
!  exact-solve                                       no
!  space-critical                                    no
!  deallocate-error-fatal                            no
!  output-line-prefix                                ""
! END SOPLEX SPECIFICATIONS (DEFAULT)

!  Dummy arguments

      TYPE ( SOPLEX_control_type ), INTENT( INOUT ) :: control
      INTEGER ( KIND = ip_ ), INTENT( IN ) :: device
      CHARACTER( LEN = * ), OPTIONAL :: alt_specname

!  Local variables

      INTEGER ( KIND = ip_ ), PARAMETER :: error = 1
      INTEGER ( KIND = ip_ ), PARAMETER :: out = error + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: print_level = out + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: soplex_verbosity = print_level + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: maximum_iterations                  &
                                             = soplex_verbosity + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: scaling = maximum_iterations + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: presolve = scaling + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: infinity = presolve + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: feasibility_tolerance = infinity + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: optimality_tolerance                &
                                             = feasibility_tolerance + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: time_limit                          &
                                             = optimality_tolerance + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: algorithm = time_limit + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: exact = algorithm + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: space_critical = exact + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: deallocate_error_fatal              &
                                             = space_critical + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: prefix = deallocate_error_fatal + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: lspec = prefix
      CHARACTER( LEN = 6 ), PARAMETER :: specname = 'SOPLEX'
      TYPE ( SPECFILE_item_type ), DIMENSION( lspec ) :: spec

!  define the keywords

      spec( error )%keyword = 'error-printout-device'
      spec( out )%keyword = 'printout-device'
      spec( print_level )%keyword = 'print-level'
      spec( soplex_verbosity )%keyword = 'soplex-verbosity'
      spec( maximum_iterations )%keyword = 'maximum-number-of-iterations'
      spec( scaling )%keyword = 'scaling'
      spec( presolve )%keyword = 'presolve'
      spec( infinity )%keyword = 'infinity-value'
      spec( feasibility_tolerance )%keyword = 'feasibility-tolerance'
      spec( optimality_tolerance )%keyword = 'optimality-tolerance'
      spec( time_limit )%keyword = 'maximum-cpu-time-limit'
      spec( algorithm )%keyword = 'algorithm'
      spec( exact )%keyword = 'exact-solve'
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
      CALL SPECFILE_assign_value( spec( soplex_verbosity ),                    &
                                  control%soplex_verbosity,                    &
                                  control%error )
      CALL SPECFILE_assign_value( spec( maximum_iterations ),                  &
                                  control%maximum_iterations,                  &
                                  control%error )
      CALL SPECFILE_assign_value( spec( scaling ), control%scaling,            &
                                  control%error )
      CALL SPECFILE_assign_value( spec( presolve ), control%presolve,          &
                                  control%error )

!  set real values

      CALL SPECFILE_assign_value( spec( infinity ), control%infinity,          &
                                  control%error )
      CALL SPECFILE_assign_value( spec( feasibility_tolerance ),               &
                                  control%feasibility_tolerance,               &
                                  control%error )
      CALL SPECFILE_assign_value( spec( optimality_tolerance ),                &
                                  control%optimality_tolerance,                &
                                  control%error )
      CALL SPECFILE_assign_value( spec( time_limit ), control%time_limit,      &
                                  control%error )

!  set logical values

      CALL SPECFILE_assign_value( spec( exact ), control%exact,                &
                                  control%error )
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

!  End of SOPLEX_read_specfile

      END SUBROUTINE SOPLEX_read_specfile

!-*-*-*-*-*-*-*-   S O P L E X _ S O L V E   S U B R O U T I N E   -*-*-*-*-*-*-

      SUBROUTINE SOPLEX_solve( prob, data, control, inform )

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-
!
!  Solve the linear program
!
!     minimize     g^T x + f
!
!     subject to   c_l <= A x <= c_u  and  x_l <= x <= x_u
!
!  using SoPlex. The Lagrange multipliers y and dual variables z satisfy
!  g = A^T y + z at the solution
!
!  Arguments:
!
!  prob     a structure of type QPT_problem_type that holds the problem.
!           %n, %m, %A, %G, %f, %X_l, %X_u, %C_l and %C_u must be set,
!           and %X, %Y, %Z and %C are set on exit
!  data     private internal data
!  control  a structure containing control information. See preamble
!  inform   a structure containing output information. See preamble
!
! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Dummy arguments

      TYPE ( QPT_problem_type ), INTENT( INOUT ) :: prob
      TYPE ( SOPLEX_data_type ), INTENT( INOUT ) :: data
      TYPE ( SOPLEX_control_type ), INTENT( IN ) :: control
      TYPE ( SOPLEX_inform_type ), INTENT( OUT ) :: inform

!  Local variables

      INTEGER ( KIND = ip_ ) :: i, m, n
      INTEGER ( KIND = C_INT ) :: n_c, m_c, solve_status, algorithm, exact
      INTEGER ( KIND = C_INT ) :: iteration_limit, has_solution
      INTEGER ( KIND = C_INT ) :: soplex_status, iter
      REAL ( KIND = C_DOUBLE ) :: obj, solve_time
      LOGICAL :: printe
      CHARACTER ( LEN = 80 ) :: array_name
      TYPE ( CONVERT_control_type ) :: control_convert
      TYPE ( CONVERT_inform_type ) :: inform_convert

      n = prob%n ; m = prob%m
      printe = control%error > 0 .AND. control%print_level > 0

!  make sure that SoPlex is available (the dummy reports that it is not)

      IF ( galahad_soplex_available( ) == 0_C_INT ) THEN
        inform%status = GALAHAD_unavailable_solver
        IF ( printe ) WRITE( control%error,                                    &
          "( ' call to SoPlex failed, substitute dummy package called' )" )
        RETURN
      END IF

!  check that the dimensions are allowed. SoPlex uses (32-bit) C int indices

      IF ( n < 0 .OR. m < 0 .OR. n > soplex_huge_int .OR.                      &
           m > soplex_huge_int ) THEN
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
      IF ( data%a_ne > soplex_huge_int ) THEN
        inform%status = GALAHAD_error_restrictions
        RETURN
      END IF

!  allocate space for SoPlex's copies of the data and the solution

      CALL SOPLEX_resize( n + 1, data%A_ptr_c, 'soplex: data%A_ptr_c',         &
                          control, inform )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      CALL SOPLEX_resize( MAX( data%a_ne, 1_ip_ ), data%A_row_c,               &
                          'soplex: data%A_row_c', control, inform )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      CALL SOPLEX_resize( MAX( data%a_ne, 1_ip_ ), data%A_val_c,               &
                          'soplex: data%A_val_c', control, inform )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      CALL SOPLEX_resize( MAX( n, 1_ip_ ), data%G_c, 'soplex: data%G_c',       &
                          control, inform )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      CALL SOPLEX_resize( MAX( n, 1_ip_ ), data%X_l_c, 'soplex: data%X_l_c',   &
                          control, inform )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      CALL SOPLEX_resize( MAX( n, 1_ip_ ), data%X_u_c, 'soplex: data%X_u_c',   &
                          control, inform )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      CALL SOPLEX_resize( MAX( n, 1_ip_ ), data%X_c, 'soplex: data%X_c',       &
                          control, inform )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      CALL SOPLEX_resize( MAX( n, 1_ip_ ), data%Z_c, 'soplex: data%Z_c',       &
                          control, inform )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      CALL SOPLEX_resize( MAX( m, 1_ip_ ), data%C_l_c, 'soplex: data%C_l_c',   &
                          control, inform )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      CALL SOPLEX_resize( MAX( m, 1_ip_ ), data%C_u_c, 'soplex: data%C_u_c',   &
                          control, inform )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      CALL SOPLEX_resize( MAX( m, 1_ip_ ), data%C_c, 'soplex: data%C_c',       &
                          control, inform )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      CALL SOPLEX_resize( MAX( m, 1_ip_ ), data%Y_c, 'soplex: data%Y_c',       &
                          control, inform )
      IF ( inform%status /= GALAHAD_ok ) RETURN

!  copy A, using zero-based indices

      data%A_ptr_c( : n + 1 ) = INT( data%A_ptr( : n + 1 ) - 1, KIND = C_INT )
      data%A_row_c( : data%a_ne )                                              &
        = INT( data%A_row( : data%a_ne ) - 1, KIND = C_INT )
      data%A_val_c( : data%a_ne )                                              &
        = REAL( data%A_val( : data%a_ne ), KIND = C_DOUBLE )

!  copy g (taking account of prob%gradient_kind) and the bounds; bounds
!  that are infinite (see control%infinity) are passed as HUGE, which
!  SoPlex treats as infinite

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
          data%X_l_c( i ) = - soplex_infinity
        END IF
        IF ( prob%X_u( i ) < control%infinity ) THEN
          data%X_u_c( i ) = REAL( prob%X_u( i ), KIND = C_DOUBLE )
        ELSE
          data%X_u_c( i ) = soplex_infinity
        END IF
      END DO
      DO i = 1, m
        IF ( prob%C_l( i ) > - control%infinity ) THEN
          data%C_l_c( i ) = REAL( prob%C_l( i ), KIND = C_DOUBLE )
        ELSE
          data%C_l_c( i ) = - soplex_infinity
        END IF
        IF ( prob%C_u( i ) < control%infinity ) THEN
          data%C_u_c( i ) = REAL( prob%C_u( i ), KIND = C_DOUBLE )
        ELSE
          data%C_u_c( i ) = soplex_infinity
        END IF
      END DO

!  make sure that there is space for the solution

      array_name = 'soplex: prob%X'
      CALL SPACE_resize_array( n, prob%X, inform%status,                       &
             inform%alloc_status, array_name = array_name,                     &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      array_name = 'soplex: prob%Z'
      CALL SPACE_resize_array( n, prob%Z, inform%status,                       &
             inform%alloc_status, array_name = array_name,                     &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      array_name = 'soplex: prob%C'
      CALL SPACE_resize_array( m, prob%C, inform%status,                       &
             inform%alloc_status, array_name = array_name,                     &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      array_name = 'soplex: prob%Y'
      CALL SPACE_resize_array( m, prob%Y, inform%status,                       &
             inform%alloc_status, array_name = array_name,                     &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) RETURN

!  set the controls that need translation

      IF ( TRIM( control%algorithm ) == 'primal' ) THEN
        algorithm = 0_C_INT
      ELSE
        algorithm = 1_C_INT
      END IF
      IF ( control%exact ) THEN
        exact = 1_C_INT
      ELSE
        exact = 0_C_INT
      END IF
      IF ( control%maximum_iterations < 0 ) THEN
        iteration_limit = - 1_C_INT
      ELSE
        iteration_limit                                                        &
          = INT( MIN( control%maximum_iterations, soplex_huge_int ),           &
                 KIND = C_INT )
      END IF

!  solve the problem

      n_c = INT( n, KIND = C_INT ) ; m_c = INT( m, KIND = C_INT )
      solve_status = galahad_soplex_solve( n_c, m_c, data%A_ptr_c,             &
        data%A_row_c, data%A_val_c, data%G_c, data%X_l_c, data%X_u_c,          &
        data%C_l_c, data%C_u_c,                                                &
        INT( MAX( 0_ip_, MIN( control%soplex_verbosity, 5_ip_ ) ),             &
             KIND = C_INT ),                                                   &
        algorithm, iteration_limit,                                            &
        INT( MAX( 0_ip_, MIN( control%scaling, 6_ip_ ) ), KIND = C_INT ),      &
        INT( MAX( 0_ip_, MIN( control%presolve, 3_ip_ ) ), KIND = C_INT ),     &
        exact, REAL( control%feasibility_tolerance, KIND = C_DOUBLE ),         &
        REAL( control%optimality_tolerance, KIND = C_DOUBLE ),                 &
        REAL( control%time_limit, KIND = C_DOUBLE ),                           &
        data%X_c, data%C_c, data%Y_c, data%Z_c, has_solution,                  &
        soplex_status, iter, obj, solve_time )

!  SoPlex threw an exception

      IF ( solve_status /= 0_C_INT ) THEN
        inform%status = GALAHAD_error_soplex
        IF ( printe ) WRITE( control%error,                                    &
          "( ' SoPlex failed with an exception' )" )
        RETURN
      END IF

!  record the exit status

      inform%soplex_status = INT( soplex_status, KIND = ip_ )
      SELECT CASE ( inform%soplex_status )
      CASE ( soplex_optimal )
        inform%status = GALAHAD_ok
      CASE ( soplex_infeasible, soplex_inf_or_unbd )
        inform%status = GALAHAD_error_primal_infeasible
      CASE ( soplex_unbounded )
        inform%status = GALAHAD_error_unbounded
      CASE ( soplex_abort_iter )
        inform%status = GALAHAD_error_max_iterations
      CASE ( soplex_abort_time )
        inform%status = GALAHAD_error_time_limit
      CASE DEFAULT
        inform%status = GALAHAD_error_soplex
      END SELECT
      IF ( printe .AND. inform%status /= GALAHAD_ok ) WRITE( control%error,    &
         "( ' SoPlex status = ', I0 )" ) inform%soplex_status

!  recover the iteration count, time, objective value and solution. SoPlex's
!  dual values and reduced costs are the y and z for which g = A^T y + z

      inform%iter = INT( iter, KIND = ip_ )
      inform%time = REAL( solve_time, KIND = rp_ )
      IF ( has_solution /= 0_C_INT ) THEN
        inform%obj = REAL( obj, KIND = rp_ ) + prob%f
        prob%X( : n ) = REAL( data%X_c( : n ), KIND = rp_ )
        prob%Z( : n ) = REAL( data%Z_c( : n ), KIND = rp_ )
        prob%C( : m ) = REAL( data%C_c( : m ), KIND = rp_ )
        prob%Y( : m ) = REAL( data%Y_c( : m ), KIND = rp_ )
      END IF

      RETURN

!  End of SOPLEX_solve

      END SUBROUTINE SOPLEX_solve

!-*-*-*-*-*-*-   S O P L E X _ T E R M I N A T E   S U B R O U T I N E   -*-*-*-

      SUBROUTINE SOPLEX_terminate( data, control, inform )

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-
!
!  Deallocate internal arrays at the end of the computation
!
!  Arguments:
!
!   data    see Subroutine SOPLEX_initialize
!   control see Subroutine SOPLEX_initialize
!   inform  see Subroutine SOPLEX_solve
!
! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Dummy arguments

      TYPE ( SOPLEX_data_type ), INTENT( INOUT ) :: data
      TYPE ( SOPLEX_control_type ), INTENT( IN ) :: control
      TYPE ( SOPLEX_inform_type ), INTENT( INOUT ) :: inform

!  Local variables

      CHARACTER ( LEN = 80 ) :: array_name

!  deallocate arrays

      array_name = 'soplex: data%A_ptr'
      CALL SPACE_dealloc_array( data%A_ptr, inform%status,                     &
             inform%alloc_status, array_name = array_name,                     &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'soplex: data%A_row'
      CALL SPACE_dealloc_array( data%A_row, inform%status,                     &
             inform%alloc_status, array_name = array_name,                     &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'soplex: data%A_val'
      CALL SPACE_dealloc_array( data%A_val, inform%status,                     &
             inform%alloc_status, array_name = array_name,                     &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL SOPLEX_dealloc( data%A_ptr_c, 'soplex: data%A_ptr_c',               &
                           control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL SOPLEX_dealloc( data%A_row_c, 'soplex: data%A_row_c',               &
                           control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL SOPLEX_dealloc( data%A_val_c, 'soplex: data%A_val_c',               &
                           control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL SOPLEX_dealloc( data%G_c, 'soplex: data%G_c',                       &
                           control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL SOPLEX_dealloc( data%X_l_c, 'soplex: data%X_l_c',                   &
                           control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL SOPLEX_dealloc( data%X_u_c, 'soplex: data%X_u_c',                   &
                           control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL SOPLEX_dealloc( data%C_l_c, 'soplex: data%C_l_c',                   &
                           control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL SOPLEX_dealloc( data%C_u_c, 'soplex: data%C_u_c',                   &
                           control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL SOPLEX_dealloc( data%X_c, 'soplex: data%X_c',                       &
                           control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL SOPLEX_dealloc( data%Z_c, 'soplex: data%Z_c',                       &
                           control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL SOPLEX_dealloc( data%C_c, 'soplex: data%C_c',                       &
                           control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL SOPLEX_dealloc( data%Y_c, 'soplex: data%Y_c',                       &
                           control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      RETURN

!  End of subroutine SOPLEX_terminate

      END SUBROUTINE SOPLEX_terminate

!-*-*-*-*-*-*-*-   S O P L E X _ R E S I Z E _ I N T   S U B R O U T I N E   -*-

      SUBROUTINE SOPLEX_resize_int( n, array, name, control, inform )

!  ensure that the C int array has length n. The SPACE routines only handle
!  GALAHAD's own kinds, so the array is (re)allocated directly

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: n
      INTEGER ( KIND = C_INT ), ALLOCATABLE, DIMENSION( : ) :: array
      CHARACTER ( LEN = * ), INTENT( IN ) :: name
      TYPE ( SOPLEX_control_type ), INTENT( IN ) :: control
      TYPE ( SOPLEX_inform_type ), INTENT( INOUT ) :: inform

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

!  End of subroutine SOPLEX_resize_int

      END SUBROUTINE SOPLEX_resize_int

!-*-*-*-*-*-*-   S O P L E X _ R E S I Z E _ R E A L   S U B R O U T I N E  -*-

      SUBROUTINE SOPLEX_resize_real( n, array, name, control, inform )

!  ensure that the C double array has length n (see SOPLEX_resize_int)

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: n
      REAL ( KIND = C_DOUBLE ), ALLOCATABLE, DIMENSION( : ) :: array
      CHARACTER ( LEN = * ), INTENT( IN ) :: name
      TYPE ( SOPLEX_control_type ), INTENT( IN ) :: control
      TYPE ( SOPLEX_inform_type ), INTENT( INOUT ) :: inform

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

!  End of subroutine SOPLEX_resize_real

      END SUBROUTINE SOPLEX_resize_real

!-*-*-*-*-*-*-   S O P L E X _ D E A L L O C _ I N T   S U B R O U T I N E -*-

      SUBROUTINE SOPLEX_dealloc_int( array, name, control, inform )

!  deallocate the C int array

!  Dummy arguments

      INTEGER ( KIND = C_INT ), ALLOCATABLE, DIMENSION( : ) :: array
      CHARACTER ( LEN = * ), INTENT( IN ) :: name
      TYPE ( SOPLEX_control_type ), INTENT( IN ) :: control
      TYPE ( SOPLEX_inform_type ), INTENT( INOUT ) :: inform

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

!  End of subroutine SOPLEX_dealloc_int

      END SUBROUTINE SOPLEX_dealloc_int

!-*-*-*-   S O P L E X _ D E A L L O C _ R E A L   S U B R O U T I N E  -*-

      SUBROUTINE SOPLEX_dealloc_real( array, name, control, inform )

!  deallocate the C double array

!  Dummy arguments

      REAL ( KIND = C_DOUBLE ), ALLOCATABLE, DIMENSION( : ) :: array
      CHARACTER ( LEN = * ), INTENT( IN ) :: name
      TYPE ( SOPLEX_control_type ), INTENT( IN ) :: control
      TYPE ( SOPLEX_inform_type ), INTENT( INOUT ) :: inform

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

!  End of subroutine SOPLEX_dealloc_real

      END SUBROUTINE SOPLEX_dealloc_real

!-*-*-*-*-*-  E N D  o f  G A L A H A D _ S O P L E X   M O D U L E  -*-*-*-*-*-

   END MODULE GALAHAD_SOPLEX_precision
