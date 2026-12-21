! THIS VERSION: GALAHAD 5.6 - 2026-12-21 AT 16:08 GMT.
! SPDX-License-Identifier: BSD-3-Clause

#include "galahad_modules.h"

!-*-*-*-*-*-*-*-*-*-  G A L A H A D _ P I Q P   M O D U L E  -*-*-*-*-*-*-*-*-*-

!  Copyright reserved, Gould/Orban/Toint, for GALAHAD productions
!  Principal author: Nick Gould

!  History -
!   originally released in GALAHAD Version 5.6. December 21st 2026

!  For full documentation, see
!   http://galahad.rl.ac.uk/galahad-www/specs.html

   MODULE GALAHAD_PIQP_precision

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
!     | (possibly zero) using the PIQP package       |
!     | (which must be provided externally). See     |
!     | README.piqp for details of how this is       |
!     | possible                                     |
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
                                 GALAHAD_unavailable_solver,                   &
                                 GALAHAD_error_piqp
      USE GALAHAD_SPACE_precision, ONLY: SPACE_resize_array, SPACE_dealloc_array
      USE GALAHAD_SPECFILE_precision, ONLY: SPECFILE_item_type, SPECFILE_read, &
                                            SPECFILE_assign_value
      USE GALAHAD_SMT_precision, ONLY: SMT_type, SMT_get, SMT_put
      USE GALAHAD_QPT_precision, ONLY: QPT_problem_type
      USE GALAHAD_CONVERT_precision, ONLY: CONVERT_control_type,               &
                                       CONVERT_inform_type,                    &
                                       CONVERT_to_sparse_column_format,        &
                                       CONVERT_to_symmetric_sparse_row_format

      IMPLICIT NONE ( TYPE, EXTERNAL )

      PRIVATE
      PUBLIC :: PIQP_initialize, PIQP_read_specfile, PIQP_solve,               &
                PIQP_terminate, QPT_problem_type, SMT_type, SMT_get, SMT_put

!----------------------
!   I n t e r f a c e s
!----------------------

      INTERFACE PIQP_resize
        MODULE PROCEDURE PIQP_resize_int, PIQP_resize_real
      END INTERFACE PIQP_resize

      INTERFACE PIQP_dealloc
        MODULE PROCEDURE PIQP_dealloc_int, PIQP_dealloc_real
      END INTERFACE PIQP_dealloc

!----------------------
!   P a r a m e t e r s
!----------------------

      REAL ( KIND = rp_ ), PARAMETER :: one = 1.0_rp_
      REAL ( KIND = rp_ ), PARAMETER :: ten = 10.0_rp_
      REAL ( KIND = C_DOUBLE ), PARAMETER :: piqp_infinity                     &
                                               = HUGE( 1.0_C_DOUBLE )

!  the largest dimension that PIQP can handle

      INTEGER ( KIND = ip_ ), PARAMETER :: piqp_huge_int = HUGE( 1_C_INT )

!-----------------------------------
!   P I Q P   p a r a m e t e r s
!-----------------------------------

!  status values returned by PIQP (piqp_status)

      INTEGER ( KIND = ip_ ), PARAMETER :: piqp_solved = 1
      INTEGER ( KIND = ip_ ), PARAMETER :: piqp_max_iter_reached = - 1
      INTEGER ( KIND = ip_ ), PARAMETER :: piqp_primal_infeasible = - 2
      INTEGER ( KIND = ip_ ), PARAMETER :: piqp_dual_infeasible = - 3

!-------------------------------------------
!   G A L A H A D   P I Q P   b i n d i n g s
!-------------------------------------------

      INTERFACE
        FUNCTION galahad_piqp_available( ) RESULT( available )                 &
                 BIND( C, NAME = 'galahad_piqp_available' )
          IMPORT :: C_INT
          INTEGER ( KIND = C_INT ) :: available
        END FUNCTION galahad_piqp_available

        FUNCTION galahad_piqp_solve( n, p, m, h_ne, h_ptr, h_row, h_val, g,    &
                                     a_ne, a_ptr, a_row, a_val, b,             &
                                     c_ne, c_ptr, c_row, c_val,                &
                                     c_l, c_u, x_l, x_u, eps_abs, eps_rel,     &
                                     check_gap, eps_gap_abs, eps_gap_rel,      &
                                     max_iter, preconditioner_iter, verbose,   &
                                     x, y, z_l, z_u, z_bl, z_bu,               &
                                     status, iter, obj, time )                 &
                 RESULT( solve_status ) BIND( C, NAME = 'galahad_piqp_solve' )
          IMPORT :: C_INT, C_DOUBLE
          INTEGER ( KIND = C_INT ), VALUE :: n, p, m, h_ne, a_ne, c_ne
          INTEGER ( KIND = C_INT ), DIMENSION( * ) :: h_ptr, h_row
          INTEGER ( KIND = C_INT ), DIMENSION( * ) :: a_ptr, a_row
          INTEGER ( KIND = C_INT ), DIMENSION( * ) :: c_ptr, c_row
          REAL ( KIND = C_DOUBLE ), DIMENSION( * ) :: h_val, g, a_val, b
          REAL ( KIND = C_DOUBLE ), DIMENSION( * ) :: c_val, c_l, c_u
          REAL ( KIND = C_DOUBLE ), DIMENSION( * ) :: x_l, x_u
          REAL ( KIND = C_DOUBLE ), VALUE :: eps_abs, eps_rel
          INTEGER ( KIND = C_INT ), VALUE :: check_gap
          REAL ( KIND = C_DOUBLE ), VALUE :: eps_gap_abs, eps_gap_rel
          INTEGER ( KIND = C_INT ), VALUE :: max_iter, preconditioner_iter
          INTEGER ( KIND = C_INT ), VALUE :: verbose
          REAL ( KIND = C_DOUBLE ), DIMENSION( * ) :: x, y, z_l, z_u
          REAL ( KIND = C_DOUBLE ), DIMENSION( * ) :: z_bl, z_bu
          INTEGER ( KIND = C_INT ) :: status, iter
          REAL ( KIND = C_DOUBLE ) :: obj, time
          INTEGER ( KIND = C_INT ) :: solve_status
        END FUNCTION galahad_piqp_solve
      END INTERFACE

!-------------------------------------------------
!  D e r i v e d   t y p e   d e f i n i t i o n s
!-------------------------------------------------

!  - - - - - - - - - - - - - - - - - - - - - - - -
!   control derived type with component defaults
!  - - - - - - - - - - - - - - - - - - - - - - - -

      TYPE, PUBLIC :: PIQP_control_type

!   error and warning diagnostics occur on stream error

        INTEGER ( KIND = ip_ ) :: error = 6

!   general output occurs on stream out

        INTEGER ( KIND = ip_ ) :: out = 6

!   the level of output required is specified by print_level

        INTEGER ( KIND = ip_ ) :: print_level = 0

!   the maximum number of iterations allowed

        INTEGER ( KIND = ip_ ) :: maximum_iterations = 250

!   the number of iterations used by PIQP's (Ruiz equilibration)
!    preconditioner

        INTEGER ( KIND = ip_ ) :: preconditioner_iterations = 10

!   any bound larger than infinity in modulus will be regarded as infinite

        REAL ( KIND = rp_ ) :: infinity = ten ** 19

!   the absolute and relative tolerances on the primal and dual residuals
!    used by PIQP to judge convergence

        REAL ( KIND = rp_ ) :: absolute_tolerance = ten ** ( - 8 )
        REAL ( KIND = rp_ ) :: relative_tolerance = ten ** ( - 9 )

!   the absolute and relative tolerances on the duality gap, used if
!    %check_duality_gap is true

        REAL ( KIND = rp_ ) :: duality_gap_absolute_tolerance = ten ** ( - 8 )
        REAL ( KIND = rp_ ) :: duality_gap_relative_tolerance = ten ** ( - 9 )

!   if %check_duality_gap is true, PIQP also requires that the duality gap
!    is small before it declares convergence

        LOGICAL :: check_duality_gap = .TRUE.

!   if %piqp_verbose is true, PIQP will report its progress (on standard
!    output)

        LOGICAL :: piqp_verbose = .FALSE.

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

      END TYPE PIQP_control_type

!  - - - - - - - - - - - - - - - - - - - - -
!   inform derived type with component defaults
!  - - - - - - - - - - - - - - - - - - - - -

      TYPE, PUBLIC :: PIQP_inform_type

!  return status. Possible values are
!     0 the problem has been solved
!    -3 the problem dimensions are too large for PIQP (or n < 0 or m < 0)
!    -9 the problem is primal infeasible
!   -11 the problem is unbounded (the dual problem is infeasible)
!   -18 the iteration limit was reached
!  -122 PIQP failed; see %piqp_status
!  -199 PIQP is not available (the dummy has been called)

        INTEGER ( KIND = ip_ ) :: status = 0

!  the status returned by PIQP (piqp_status)

        INTEGER ( KIND = ip_ ) :: piqp_status = 0

!  the status of the last attempted allocation/deallocation

        INTEGER ( KIND = ip_ ) :: alloc_status = 0

!  the name of the array for which an allocation/deallocation error ocurred

        CHARACTER ( LEN = 80 ) :: bad_alloc = REPEAT( ' ', 80 )

!  the total number of iterations required

        INTEGER ( KIND = ip_ ) :: iter = - 1

!  the value of the objective function at the best estimate of the solution
!   determined by PIQP_solve

        REAL ( KIND = rp_ ) :: obj = HUGE( one )

!  the time (in seconds) reported by PIQP for its solve

        REAL ( KIND = rp_ ) :: time = 0.0_rp_

      END TYPE PIQP_inform_type

!  - - - - - - - - - - - - - -
!   data derived type for PIQP
!  - - - - - - - - - - - - - -

      TYPE, PUBLIC :: PIQP_data_type
        INTEGER ( KIND = ip_ ) :: a_m, a_n, a_ne, h_n, h_ne
        INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: A_ptr, A_row
        INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: H_ptr, H_col
        INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: ROW_map
        REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: A_val, H_val
        INTEGER ( KIND = C_INT ), ALLOCATABLE, DIMENSION( : ) :: H_ptr_c
        INTEGER ( KIND = C_INT ), ALLOCATABLE, DIMENSION( : ) :: H_row_c
        INTEGER ( KIND = C_INT ), ALLOCATABLE, DIMENSION( : ) :: AE_ptr_c
        INTEGER ( KIND = C_INT ), ALLOCATABLE, DIMENSION( : ) :: AE_row_c
        INTEGER ( KIND = C_INT ), ALLOCATABLE, DIMENSION( : ) :: AI_ptr_c
        INTEGER ( KIND = C_INT ), ALLOCATABLE, DIMENSION( : ) :: AI_row_c
        REAL ( KIND = C_DOUBLE ), ALLOCATABLE, DIMENSION( : ) :: H_val_c
        REAL ( KIND = C_DOUBLE ), ALLOCATABLE, DIMENSION( : ) :: AE_val_c
        REAL ( KIND = C_DOUBLE ), ALLOCATABLE, DIMENSION( : ) :: AI_val_c
        REAL ( KIND = C_DOUBLE ), ALLOCATABLE, DIMENSION( : ) :: G_c, B_c
        REAL ( KIND = C_DOUBLE ), ALLOCATABLE, DIMENSION( : ) :: C_l_c, C_u_c
        REAL ( KIND = C_DOUBLE ), ALLOCATABLE, DIMENSION( : ) :: X_l_c, X_u_c
        REAL ( KIND = C_DOUBLE ), ALLOCATABLE, DIMENSION( : ) :: X_c, Y_c
        REAL ( KIND = C_DOUBLE ), ALLOCATABLE, DIMENSION( : ) :: Z_l_c, Z_u_c
        REAL ( KIND = C_DOUBLE ), ALLOCATABLE, DIMENSION( : ) :: Z_bl_c, Z_bu_c
      END TYPE PIQP_data_type

   CONTAINS

!-*-*-*-*-*-   P I Q P _ I N I T I A L I Z E   S U B R O U T I N E   -*-*-*-*-*-

      SUBROUTINE PIQP_initialize( data, control, inform )

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-
!
!  Default control data for PIQP. This routine should be called before
!  PIQP_solve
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

      TYPE ( PIQP_data_type ), INTENT( INOUT ) :: data
      TYPE ( PIQP_control_type ), INTENT( OUT ) :: control
      TYPE ( PIQP_inform_type ), INTENT( OUT ) :: inform

      data%a_ne = 0 ; data%h_ne = 0
      inform%status = GALAHAD_ok

      RETURN

!  End of PIQP_initialize

      END SUBROUTINE PIQP_initialize

!-*-*-*-   P I Q P _ R E A D _ S P E C F I L E  S U B R O U T I N E   -*-*-*-*-

      SUBROUTINE PIQP_read_specfile( control, device, alt_specname )

!  Reads the content of a specification file, and performs the assignment of
!  values associated with given keywords to the corresponding control parameters

!  The default values as given by PIQP_initialize could (roughly)
!  have been set as:

! BEGIN PIQP SPECIFICATIONS (DEFAULT)
!  error-printout-device                             6
!  printout-device                                   6
!  print-level                                       0
!  maximum-number-of-iterations                      250
!  preconditioner-iterations                         10
!  infinity-value                                    1.0D+19
!  absolute-tolerance                                1.0D-8
!  relative-tolerance                                1.0D-9
!  duality-gap-absolute-tolerance                    1.0D-8
!  duality-gap-relative-tolerance                    1.0D-9
!  check-duality-gap                                 yes
!  piqp-verbose                                      no
!  space-critical                                    no
!  deallocate-error-fatal                            no
!  output-line-prefix                                ""
! END PIQP SPECIFICATIONS (DEFAULT)

!  Dummy arguments

      TYPE ( PIQP_control_type ), INTENT( INOUT ) :: control
      INTEGER ( KIND = ip_ ), INTENT( IN ) :: device
      CHARACTER( LEN = * ), OPTIONAL :: alt_specname

!  Local variables

      INTEGER ( KIND = ip_ ), PARAMETER :: error = 1
      INTEGER ( KIND = ip_ ), PARAMETER :: out = error + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: print_level = out + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: maximum_iterations = print_level + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: preconditioner_iterations           &
                                             = maximum_iterations + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: infinity                            &
                                             = preconditioner_iterations + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: absolute_tolerance = infinity + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: relative_tolerance                  &
                                             = absolute_tolerance + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: duality_gap_absolute_tolerance      &
                                             = relative_tolerance + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: duality_gap_relative_tolerance      &
                                          = duality_gap_absolute_tolerance + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: check_duality_gap                   &
                                          = duality_gap_relative_tolerance + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: piqp_verbose = check_duality_gap + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: space_critical = piqp_verbose + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: deallocate_error_fatal              &
                                             = space_critical + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: prefix = deallocate_error_fatal + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: lspec = prefix
      CHARACTER( LEN = 4 ), PARAMETER :: specname = 'PIQP'
      TYPE ( SPECFILE_item_type ), DIMENSION( lspec ) :: spec

!  define the keywords

      spec( error )%keyword = 'error-printout-device'
      spec( out )%keyword = 'printout-device'
      spec( print_level )%keyword = 'print-level'
      spec( maximum_iterations )%keyword = 'maximum-number-of-iterations'
      spec( preconditioner_iterations )%keyword = 'preconditioner-iterations'
      spec( infinity )%keyword = 'infinity-value'
      spec( absolute_tolerance )%keyword = 'absolute-tolerance'
      spec( relative_tolerance )%keyword = 'relative-tolerance'
      spec( duality_gap_absolute_tolerance )%keyword                           &
        = 'duality-gap-absolute-tolerance'
      spec( duality_gap_relative_tolerance )%keyword                           &
        = 'duality-gap-relative-tolerance'
      spec( check_duality_gap )%keyword = 'check-duality-gap'
      spec( piqp_verbose )%keyword = 'piqp-verbose'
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
      CALL SPECFILE_assign_value( spec( maximum_iterations ),                  &
                                  control%maximum_iterations,                  &
                                  control%error )
      CALL SPECFILE_assign_value( spec( preconditioner_iterations ),           &
                                  control%preconditioner_iterations,           &
                                  control%error )

!  set real values

      CALL SPECFILE_assign_value( spec( infinity ), control%infinity,          &
                                  control%error )
      CALL SPECFILE_assign_value( spec( absolute_tolerance ),                  &
                                  control%absolute_tolerance,                  &
                                  control%error )
      CALL SPECFILE_assign_value( spec( relative_tolerance ),                  &
                                  control%relative_tolerance,                  &
                                  control%error )
      CALL SPECFILE_assign_value( spec( duality_gap_absolute_tolerance ),      &
                                  control%duality_gap_absolute_tolerance,      &
                                  control%error )
      CALL SPECFILE_assign_value( spec( duality_gap_relative_tolerance ),      &
                                  control%duality_gap_relative_tolerance,      &
                                  control%error )

!  set logical values

      CALL SPECFILE_assign_value( spec( check_duality_gap ),                   &
                                  control%check_duality_gap,                   &
                                  control%error )
      CALL SPECFILE_assign_value( spec( piqp_verbose ),                        &
                                  control%piqp_verbose,                        &
                                  control%error )
      CALL SPECFILE_assign_value( spec( space_critical ),                      &
                                  control%space_critical,                      &
                                  control%error )
      CALL SPECFILE_assign_value( spec( deallocate_error_fatal ),              &
                                  control%deallocate_error_fatal,              &
                                  control%error )

!  set character values

      CALL SPECFILE_assign_value( spec( prefix ), control%prefix,              &
                                  control%error )

      RETURN

!  End of PIQP_read_specfile

      END SUBROUTINE PIQP_read_specfile

!-*-*-*-*-*-*-*-*-   P I Q P _ S O L V E   S U B R O U T I N E   -*-*-*-*-*-*-*-

      SUBROUTINE PIQP_solve( prob, data, control, inform )

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-
!
!  Solve the linear or convex quadratic program
!
!     minimize     1/2 x^T H x + g^T x + f
!
!     subject to   c_l <= A x <= c_u  and  x_l <= x <= x_u
!
!  using PIQP. H is used if %H%type is set and is not 'ZERO' or 'NONE', and
!  must then be positive semi-definite. The constraints for which
!  c_l = c_u are passed to PIQP as equations, and the remainder as
!  inequalities. The Lagrange multipliers y and dual variables z satisfy
!  g + H x = A^T y + z at the solution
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
      TYPE ( PIQP_data_type ), INTENT( INOUT ) :: data
      TYPE ( PIQP_control_type ), INTENT( IN ) :: control
      TYPE ( PIQP_inform_type ), INTENT( OUT ) :: inform

!  Local variables

      INTEGER ( KIND = ip_ ) :: i, j, k, m, n, n_eq, n_in, r, ae_ne, ai_ne
      INTEGER ( KIND = C_INT ) :: solve_status, check_gap, verbose
      INTEGER ( KIND = C_INT ) :: piqp_status, iter
      REAL ( KIND = C_DOUBLE ) :: obj, time
      LOGICAL :: qp, printe
      CHARACTER ( LEN = 80 ) :: array_name
      TYPE ( CONVERT_control_type ) :: control_convert
      TYPE ( CONVERT_inform_type ) :: inform_convert

      n = prob%n ; m = prob%m
      printe = control%error > 0 .AND. control%print_level > 0

!  make sure that PIQP is available (the dummy reports that it is not)

      IF ( galahad_piqp_available( ) == 0_C_INT ) THEN
        inform%status = GALAHAD_unavailable_solver
        IF ( printe ) WRITE( control%error,                                    &
          "( ' call to PIQP failed, substitute dummy package called' )" )
        RETURN
      END IF

!  check that the dimensions are allowed. PIQP uses (32-bit) C int indices

      IF ( n < 0 .OR. m < 0 .OR. n > piqp_huge_int .OR.                        &
           m > piqp_huge_int ) THEN
        inform%status = GALAHAD_error_restrictions
        RETURN
      END IF

!  convert A into sparse-column format, with the row indices in each column
!  in increasing order and without duplicates, as PIQP requires

      control_convert%order = .TRUE.
      control_convert%sum_duplicates = .TRUE.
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
      IF ( data%a_ne > piqp_huge_int ) THEN
        inform%status = GALAHAD_error_restrictions
        RETURN
      END IF

!  split the constraints into equations (c_l = c_u) and inequalities.
!  ROW_map(i) = j > 0 if constraint i is the j-th equation, and = - j if it
!  is the j-th inequality

      array_name = 'piqp: data%ROW_map'
      CALL SPACE_resize_array( MAX( m, 1_ip_ ), data%ROW_map, inform%status,   &
             inform%alloc_status, array_name = array_name,                     &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      n_eq = 0 ; n_in = 0
      DO i = 1, m
        IF ( prob%C_l( i ) == prob%C_u( i ) ) THEN
          n_eq = n_eq + 1
          data%ROW_map( i ) = n_eq
        ELSE
          n_in = n_in + 1
          data%ROW_map( i ) = - n_in
        END IF
      END DO
      ae_ne = 0
      DO k = 1, data%a_ne
        IF ( data%ROW_map( data%A_row( k ) ) > 0 ) ae_ne = ae_ne + 1
      END DO
      ai_ne = data%a_ne - ae_ne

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

!  convert H into symmetric sparse-row format; its lower triangle by rows
!  is the upper triangle by columns that PIQP requires

      IF ( qp ) THEN
        prob%H%m = n ; prob%H%n = n
        CALL CONVERT_to_symmetric_sparse_row_format( prob%H, data%h_n,         &
                                                     data%h_ne, data%H_val,    &
                                                     data%H_col, data%H_ptr,   &
                                                     control_convert,          &
                                                     inform_convert )
        IF ( inform_convert%status /= GALAHAD_ok ) THEN
          inform%status = inform_convert%status
          inform%alloc_status = inform_convert%alloc_status
          RETURN
        END IF
        IF ( data%h_ne > piqp_huge_int ) THEN
          inform%status = GALAHAD_error_restrictions
          RETURN
        END IF
      ELSE
        data%h_ne = 0
      END IF

!  allocate space for PIQP's copies of the data and the solution

      CALL PIQP_resize( n + 1, data%H_ptr_c, 'piqp: data%H_ptr_c',             &
                        control, inform )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      CALL PIQP_resize( MAX( data%h_ne, 1_ip_ ), data%H_row_c,                 &
                        'piqp: data%H_row_c', control, inform )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      CALL PIQP_resize( MAX( data%h_ne, 1_ip_ ), data%H_val_c,                 &
                        'piqp: data%H_val_c', control, inform )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      CALL PIQP_resize( n + 1, data%AE_ptr_c, 'piqp: data%AE_ptr_c',           &
                        control, inform )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      CALL PIQP_resize( MAX( ae_ne, 1_ip_ ), data%AE_row_c,                    &
                        'piqp: data%AE_row_c', control, inform )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      CALL PIQP_resize( MAX( ae_ne, 1_ip_ ), data%AE_val_c,                    &
                        'piqp: data%AE_val_c', control, inform )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      CALL PIQP_resize( n + 1, data%AI_ptr_c, 'piqp: data%AI_ptr_c',           &
                        control, inform )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      CALL PIQP_resize( MAX( ai_ne, 1_ip_ ), data%AI_row_c,                    &
                        'piqp: data%AI_row_c', control, inform )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      CALL PIQP_resize( MAX( ai_ne, 1_ip_ ), data%AI_val_c,                    &
                        'piqp: data%AI_val_c', control, inform )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      CALL PIQP_resize( MAX( n, 1_ip_ ), data%G_c, 'piqp: data%G_c',           &
                        control, inform )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      CALL PIQP_resize( MAX( n_eq, 1_ip_ ), data%B_c, 'piqp: data%B_c',        &
                        control, inform )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      CALL PIQP_resize( MAX( n_in, 1_ip_ ), data%C_l_c, 'piqp: data%C_l_c',    &
                        control, inform )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      CALL PIQP_resize( MAX( n_in, 1_ip_ ), data%C_u_c, 'piqp: data%C_u_c',    &
                        control, inform )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      CALL PIQP_resize( MAX( n, 1_ip_ ), data%X_l_c, 'piqp: data%X_l_c',       &
                        control, inform )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      CALL PIQP_resize( MAX( n, 1_ip_ ), data%X_u_c, 'piqp: data%X_u_c',       &
                        control, inform )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      CALL PIQP_resize( MAX( n, 1_ip_ ), data%X_c, 'piqp: data%X_c',           &
                        control, inform )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      CALL PIQP_resize( MAX( n_eq, 1_ip_ ), data%Y_c, 'piqp: data%Y_c',        &
                        control, inform )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      CALL PIQP_resize( MAX( n_in, 1_ip_ ), data%Z_l_c, 'piqp: data%Z_l_c',    &
                        control, inform )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      CALL PIQP_resize( MAX( n_in, 1_ip_ ), data%Z_u_c, 'piqp: data%Z_u_c',    &
                        control, inform )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      CALL PIQP_resize( MAX( n, 1_ip_ ), data%Z_bl_c, 'piqp: data%Z_bl_c',     &
                        control, inform )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      CALL PIQP_resize( MAX( n, 1_ip_ ), data%Z_bu_c, 'piqp: data%Z_bu_c',     &
                        control, inform )
      IF ( inform%status /= GALAHAD_ok ) RETURN

!  copy H, using zero-based indices. If H is zero, its column pointers are
!  all zero

      IF ( qp ) THEN
        data%H_ptr_c( : n + 1 ) = INT( data%H_ptr( : n + 1 ) - 1, KIND = C_INT )
        data%H_row_c( : data%h_ne )                                            &
          = INT( data%H_col( : data%h_ne ) - 1, KIND = C_INT )
        data%H_val_c( : data%h_ne )                                            &
          = REAL( data%H_val( : data%h_ne ), KIND = C_DOUBLE )
      ELSE
        data%H_ptr_c( : n + 1 ) = 0_C_INT
      END IF

!  copy the equation and inequality rows of A into separate matrices, using
!  zero-based indices. As ROW_map increases with i within each set, the row
!  indices in each column remain in increasing order

      ae_ne = 0 ; ai_ne = 0
      data%AE_ptr_c( 1 ) = 0_C_INT ; data%AI_ptr_c( 1 ) = 0_C_INT
      DO j = 1, n
        DO k = data%A_ptr( j ), data%A_ptr( j + 1 ) - 1
          r = data%ROW_map( data%A_row( k ) )
          IF ( r > 0 ) THEN
            ae_ne = ae_ne + 1
            data%AE_row_c( ae_ne ) = INT( r - 1, KIND = C_INT )
            data%AE_val_c( ae_ne ) = REAL( data%A_val( k ), KIND = C_DOUBLE )
          ELSE
            ai_ne = ai_ne + 1
            data%AI_row_c( ai_ne ) = INT( - r - 1, KIND = C_INT )
            data%AI_val_c( ai_ne ) = REAL( data%A_val( k ), KIND = C_DOUBLE )
          END IF
        END DO
        data%AE_ptr_c( j + 1 ) = INT( ae_ne, KIND = C_INT )
        data%AI_ptr_c( j + 1 ) = INT( ai_ne, KIND = C_INT )
      END DO

!  copy g (taking account of prob%gradient_kind) and the bounds; bounds
!  that are infinite (see control%infinity) are passed as HUGE, which the
!  C interface replaces by PIQP's infinity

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
          data%X_l_c( i ) = - piqp_infinity
        END IF
        IF ( prob%X_u( i ) < control%infinity ) THEN
          data%X_u_c( i ) = REAL( prob%X_u( i ), KIND = C_DOUBLE )
        ELSE
          data%X_u_c( i ) = piqp_infinity
        END IF
      END DO
      DO i = 1, m
        r = data%ROW_map( i )
        IF ( r > 0 ) THEN
          data%B_c( r ) = REAL( prob%C_l( i ), KIND = C_DOUBLE )
        ELSE
          IF ( prob%C_l( i ) > - control%infinity ) THEN
            data%C_l_c( - r ) = REAL( prob%C_l( i ), KIND = C_DOUBLE )
          ELSE
            data%C_l_c( - r ) = - piqp_infinity
          END IF
          IF ( prob%C_u( i ) < control%infinity ) THEN
            data%C_u_c( - r ) = REAL( prob%C_u( i ), KIND = C_DOUBLE )
          ELSE
            data%C_u_c( - r ) = piqp_infinity
          END IF
        END IF
      END DO

!  make sure that there is space for the solution

      array_name = 'piqp: prob%X'
      CALL SPACE_resize_array( n, prob%X, inform%status,                       &
             inform%alloc_status, array_name = array_name,                     &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      array_name = 'piqp: prob%Z'
      CALL SPACE_resize_array( n, prob%Z, inform%status,                       &
             inform%alloc_status, array_name = array_name,                     &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      array_name = 'piqp: prob%C'
      CALL SPACE_resize_array( m, prob%C, inform%status,                       &
             inform%alloc_status, array_name = array_name,                     &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      array_name = 'piqp: prob%Y'
      CALL SPACE_resize_array( m, prob%Y, inform%status,                       &
             inform%alloc_status, array_name = array_name,                     &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) RETURN

!  set the logical controls

      IF ( control%check_duality_gap ) THEN
        check_gap = 1_C_INT
      ELSE
        check_gap = 0_C_INT
      END IF
      IF ( control%piqp_verbose ) THEN
        verbose = 1_C_INT
      ELSE
        verbose = 0_C_INT
      END IF

!  solve the problem

      solve_status = galahad_piqp_solve( INT( n, KIND = C_INT ),               &
        INT( n_eq, KIND = C_INT ), INT( n_in, KIND = C_INT ),                  &
        INT( data%h_ne, KIND = C_INT ), data%H_ptr_c, data%H_row_c,            &
        data%H_val_c, data%G_c,                                                &
        INT( ae_ne, KIND = C_INT ), data%AE_ptr_c, data%AE_row_c,              &
        data%AE_val_c, data%B_c,                                               &
        INT( ai_ne, KIND = C_INT ), data%AI_ptr_c, data%AI_row_c,              &
        data%AI_val_c, data%C_l_c, data%C_u_c, data%X_l_c, data%X_u_c,         &
        REAL( control%absolute_tolerance, KIND = C_DOUBLE ),                   &
        REAL( control%relative_tolerance, KIND = C_DOUBLE ), check_gap,        &
        REAL( control%duality_gap_absolute_tolerance, KIND = C_DOUBLE ),       &
        REAL( control%duality_gap_relative_tolerance, KIND = C_DOUBLE ),       &
        INT( MAX( 0_ip_, MIN( control%maximum_iterations, piqp_huge_int ) ),   &
             KIND = C_INT ),                                                   &
        INT( MAX( 0_ip_, MIN( control%preconditioner_iterations,               &
                              piqp_huge_int ) ), KIND = C_INT ),               &
        verbose, data%X_c, data%Y_c, data%Z_l_c, data%Z_u_c, data%Z_bl_c,      &
        data%Z_bu_c, piqp_status, iter, obj, time )

!  PIQP's setup failed

      IF ( solve_status /= 0_C_INT ) THEN
        inform%status = GALAHAD_error_piqp
        IF ( printe ) WRITE( control%error,                                    &
          "( ' PIQP failed to set up the problem' )" )
        RETURN
      END IF

!  record the exit status

      inform%piqp_status = INT( piqp_status, KIND = ip_ )
      SELECT CASE ( inform%piqp_status )
      CASE ( piqp_solved )
        inform%status = GALAHAD_ok
      CASE ( piqp_primal_infeasible )
        inform%status = GALAHAD_error_primal_infeasible
      CASE ( piqp_dual_infeasible )
        inform%status = GALAHAD_error_unbounded
      CASE ( piqp_max_iter_reached )
        inform%status = GALAHAD_error_max_iterations
      CASE DEFAULT
        inform%status = GALAHAD_error_piqp
      END SELECT
      IF ( printe .AND. inform%status /= GALAHAD_ok ) WRITE( control%error,    &
         "( ' PIQP status = ', I0 )" ) inform%piqp_status

!  recover the iteration count, time, objective value and solution. PIQP's
!  multipliers satisfy H x + g + A_e^T y + A_i^T ( z_u - z_l ) + z_bu - z_bl
!  = 0, so the y and z for which g + H x = A^T y + z are y = - y (for the
!  equations), z_l - z_u (for the inequalities) and z = z_bl - z_bu

      inform%iter = INT( iter, KIND = ip_ )
      inform%time = REAL( time, KIND = rp_ )
      inform%obj = REAL( obj, KIND = rp_ ) + prob%f
      prob%X( : n ) = REAL( data%X_c( : n ), KIND = rp_ )
      prob%Z( : n ) = REAL( data%Z_bl_c( : n ) - data%Z_bu_c( : n ),          &
                            KIND = rp_ )
      DO i = 1, m
        r = data%ROW_map( i )
        IF ( r > 0 ) THEN
          prob%Y( i ) = - REAL( data%Y_c( r ), KIND = rp_ )
        ELSE
          prob%Y( i ) = REAL( data%Z_l_c( - r ) - data%Z_u_c( - r ),          &
                              KIND = rp_ )
        END IF
      END DO

!  compute the constraint values c = A x

      prob%C( : m ) = 0.0_rp_
      DO j = 1, n
        DO k = data%A_ptr( j ), data%A_ptr( j + 1 ) - 1
          i = data%A_row( k )
          prob%C( i ) = prob%C( i ) + data%A_val( k ) * prob%X( j )
        END DO
      END DO

      RETURN

!  End of PIQP_solve

      END SUBROUTINE PIQP_solve

!-*-*-*-*-*-   P I Q P _ T E R M I N A T E   S U B R O U T I N E   -*-*-*-*-*-*-

      SUBROUTINE PIQP_terminate( data, control, inform )

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-
!
!  Deallocate internal arrays at the end of the computation
!
!  Arguments:
!
!   data    see Subroutine PIQP_initialize
!   control see Subroutine PIQP_initialize
!   inform  see Subroutine PIQP_solve
!
! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Dummy arguments

      TYPE ( PIQP_data_type ), INTENT( INOUT ) :: data
      TYPE ( PIQP_control_type ), INTENT( IN ) :: control
      TYPE ( PIQP_inform_type ), INTENT( INOUT ) :: inform

!  Local variables

      CHARACTER ( LEN = 80 ) :: array_name

!  deallocate arrays

      array_name = 'piqp: data%A_ptr'
      CALL SPACE_dealloc_array( data%A_ptr, inform%status,                     &
             inform%alloc_status, array_name = array_name,                     &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'piqp: data%A_row'
      CALL SPACE_dealloc_array( data%A_row, inform%status,                     &
             inform%alloc_status, array_name = array_name,                     &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'piqp: data%H_ptr'
      CALL SPACE_dealloc_array( data%H_ptr, inform%status,                     &
             inform%alloc_status, array_name = array_name,                     &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'piqp: data%H_col'
      CALL SPACE_dealloc_array( data%H_col, inform%status,                     &
             inform%alloc_status, array_name = array_name,                     &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'piqp: data%ROW_map'
      CALL SPACE_dealloc_array( data%ROW_map, inform%status,                   &
             inform%alloc_status, array_name = array_name,                     &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'piqp: data%A_val'
      CALL SPACE_dealloc_array( data%A_val, inform%status,                     &
             inform%alloc_status, array_name = array_name,                     &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'piqp: data%H_val'
      CALL SPACE_dealloc_array( data%H_val, inform%status,                     &
             inform%alloc_status, array_name = array_name,                     &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL PIQP_dealloc( data%H_ptr_c, 'piqp: data%H_ptr_c',                   &
                         control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL PIQP_dealloc( data%H_row_c, 'piqp: data%H_row_c',                   &
                         control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL PIQP_dealloc( data%H_val_c, 'piqp: data%H_val_c',                   &
                         control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL PIQP_dealloc( data%AE_ptr_c, 'piqp: data%AE_ptr_c',                 &
                         control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL PIQP_dealloc( data%AE_row_c, 'piqp: data%AE_row_c',                 &
                         control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL PIQP_dealloc( data%AE_val_c, 'piqp: data%AE_val_c',                 &
                         control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL PIQP_dealloc( data%AI_ptr_c, 'piqp: data%AI_ptr_c',                 &
                         control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL PIQP_dealloc( data%AI_row_c, 'piqp: data%AI_row_c',                 &
                         control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL PIQP_dealloc( data%AI_val_c, 'piqp: data%AI_val_c',                 &
                         control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL PIQP_dealloc( data%G_c, 'piqp: data%G_c',                           &
                         control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL PIQP_dealloc( data%B_c, 'piqp: data%B_c',                           &
                         control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL PIQP_dealloc( data%C_l_c, 'piqp: data%C_l_c',                       &
                         control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL PIQP_dealloc( data%C_u_c, 'piqp: data%C_u_c',                       &
                         control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL PIQP_dealloc( data%X_l_c, 'piqp: data%X_l_c',                       &
                         control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL PIQP_dealloc( data%X_u_c, 'piqp: data%X_u_c',                       &
                         control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL PIQP_dealloc( data%X_c, 'piqp: data%X_c',                           &
                         control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL PIQP_dealloc( data%Y_c, 'piqp: data%Y_c',                           &
                         control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL PIQP_dealloc( data%Z_l_c, 'piqp: data%Z_l_c',                       &
                         control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL PIQP_dealloc( data%Z_u_c, 'piqp: data%Z_u_c',                       &
                         control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL PIQP_dealloc( data%Z_bl_c, 'piqp: data%Z_bl_c',                     &
                         control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      CALL PIQP_dealloc( data%Z_bu_c, 'piqp: data%Z_bu_c',                     &
                         control, inform )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      RETURN

!  End of subroutine PIQP_terminate

      END SUBROUTINE PIQP_terminate

!-*-*-*-*-*-*-*-   P I Q P _ R E S I Z E _ I N T   S U B R O U T I N E   -*-*-*-

      SUBROUTINE PIQP_resize_int( n, array, name, control, inform )

!  ensure that the C int array has length n. The SPACE routines only handle
!  GALAHAD's own kinds, so the array is (re)allocated directly

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: n
      INTEGER ( KIND = C_INT ), ALLOCATABLE, DIMENSION( : ) :: array
      CHARACTER ( LEN = * ), INTENT( IN ) :: name
      TYPE ( PIQP_control_type ), INTENT( IN ) :: control
      TYPE ( PIQP_inform_type ), INTENT( INOUT ) :: inform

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

!  End of subroutine PIQP_resize_int

      END SUBROUTINE PIQP_resize_int

!-*-*-*-*-*-*-   P I Q P _ R E S I Z E _ R E A L   S U B R O U T I N E  -*-*-*-

      SUBROUTINE PIQP_resize_real( n, array, name, control, inform )

!  ensure that the C double array has length n (see PIQP_resize_int)

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: n
      REAL ( KIND = C_DOUBLE ), ALLOCATABLE, DIMENSION( : ) :: array
      CHARACTER ( LEN = * ), INTENT( IN ) :: name
      TYPE ( PIQP_control_type ), INTENT( IN ) :: control
      TYPE ( PIQP_inform_type ), INTENT( INOUT ) :: inform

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

!  End of subroutine PIQP_resize_real

      END SUBROUTINE PIQP_resize_real

!-*-*-*-*-*-*-   P I Q P _ D E A L L O C _ I N T   S U B R O U T I N E -*-*-*-

      SUBROUTINE PIQP_dealloc_int( array, name, control, inform )

!  deallocate the C int array

!  Dummy arguments

      INTEGER ( KIND = C_INT ), ALLOCATABLE, DIMENSION( : ) :: array
      CHARACTER ( LEN = * ), INTENT( IN ) :: name
      TYPE ( PIQP_control_type ), INTENT( IN ) :: control
      TYPE ( PIQP_inform_type ), INTENT( INOUT ) :: inform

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

!  End of subroutine PIQP_dealloc_int

      END SUBROUTINE PIQP_dealloc_int

!-*-*-*-   P I Q P _ D E A L L O C _ R E A L   S U B R O U T I N E  -*-*-*-

      SUBROUTINE PIQP_dealloc_real( array, name, control, inform )

!  deallocate the C double array

!  Dummy arguments

      REAL ( KIND = C_DOUBLE ), ALLOCATABLE, DIMENSION( : ) :: array
      CHARACTER ( LEN = * ), INTENT( IN ) :: name
      TYPE ( PIQP_control_type ), INTENT( IN ) :: control
      TYPE ( PIQP_inform_type ), INTENT( INOUT ) :: inform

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

!  End of subroutine PIQP_dealloc_real

      END SUBROUTINE PIQP_dealloc_real

!-*-*-*-*-*-  E N D  o f  G A L A H A D _ P I Q P   M O D U L E  -*-*-*-*-*-*-*-

   END MODULE GALAHAD_PIQP_precision
