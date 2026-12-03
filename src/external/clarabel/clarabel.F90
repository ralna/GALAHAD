! THIS VERSION: GALAHAD 5.6 - 2026-12-03 AT 14:23 GMT.

#include "galahad_modules.h"

!-*-*-*-*-*-*-  G A L A H A D _ Q P T _ C L A R A B E L   M O D U L E  -*-*-*-*-

!  Solve the convex quadratic program

!    minimize     q(x) = 1/2 x^T H x + g^T x + f
!    subject to   c_l <= A x <= c_u and x_l <= x <= x_u,

!  stored as a GALAHAD QPT_problem_type, using the interior-point conic
!  solver Clarabel (https://github.com/oxfordcontrol/Clarabel.cpp)

!  Copyright reserved, GALAHAD productions
!  Principal authors: Nick Gould, Alexis Montoison and their pet AIs

!  History -
!   originally released in GALAHAD Version 5.6. December 3rd 2026

  MODULE GALAHAD_QPT_CLARABEL_precision

!  The QP is posed as the Clarabel cone program

!    minimize 1/2 x^T P x + q^T x  subject to  A_c x + s = b, s in K,

!  with P = H (upper triangle), q = g, and the rows of A_c and b ordered as
!  the cones in K:

!  (a) zero cone: equality constraints a_i^T x = c_l_i and fixed variables
!      x_j = x_l_j
!  (b) nonnegative cone: a_i^T x <= c_u_i and -a_i^T x <= -c_l_i for the
!      finite bounds of the remaining constraints, and x_j <= x_u_j and
!      -x_j <= -x_l_j for the finite bounds of the remaining variables

!  The Lagrange multipliers y and dual variables z are then recovered in
!  GALAHAD's convention H x + g = A^T y + z.

!  Clarabel is called through the thin C layer galahad_clarabel.c, which
!  builds Clarabel's own structures; the controls and information passed to
!  and from it are held in the BIND(C) types CLARABEL_c_control_type and
!  CLARABEL_c_inform_type below, whose layouts mirror the structures
!  galahad_clarabel_control and galahad_clarabel_inform in that file

    USE GALAHAD_KINDS_precision, ONLY: ip_, ipc_, rp_, rpc_
    USE, INTRINSIC :: ISO_C_BINDING, ONLY: C_DOUBLE, C_INT32_T, C_INT64_T
    USE GALAHAD_SYMBOLS, ONLY: GALAHAD_ok,                                     &
                               GALAHAD_error_restrictions,                     &
                               GALAHAD_error_primal_infeasible,                &
                               GALAHAD_error_unbounded,                        &
                               GALAHAD_error_ill_conditioned,                  &
                               GALAHAD_error_max_iterations,                   &
                               GALAHAD_error_cpu_limit,                        &
                               GALAHAD_error_unknown_storage,                  &
                               GALAHAD_error_clarabel,                         &
                               GALAHAD_warning_inaccurate_solution,            &
                               GALAHAD_unavailable_solver
    USE GALAHAD_SPACE_precision, ONLY: SPACE_resize_array, SPACE_dealloc_array
    USE GALAHAD_SMT_precision, ONLY: SMT_type, SMT_get
    USE GALAHAD_QPT_precision, ONLY: QPT_problem_type

    IMPLICIT NONE ( TYPE, EXTERNAL )

    PRIVATE
    PUBLIC :: CLARABEL_initialize, CLARABEL_solve, CLARABEL_terminate

!  the names of the functions in the C layer for this precision and
!  integer size

#ifdef INTEGER_64
#ifdef REAL_32
#define CLARABEL_SOLVE_NAME "galahad_clarabel_solve_single_64"
#define CLARABEL_AVAILABLE_NAME "galahad_clarabel_available_single_64"
#define CLARABEL_DEFAULTS_NAME "galahad_clarabel_defaults_single_64"
#elif REAL_128
#define CLARABEL_SOLVE_NAME "galahad_clarabel_solve_quadruple_64"
#define CLARABEL_AVAILABLE_NAME "galahad_clarabel_available_quadruple_64"
#define CLARABEL_DEFAULTS_NAME "galahad_clarabel_defaults_quadruple_64"
#else
#define CLARABEL_SOLVE_NAME "galahad_clarabel_solve_double_64"
#define CLARABEL_AVAILABLE_NAME "galahad_clarabel_available_double_64"
#define CLARABEL_DEFAULTS_NAME "galahad_clarabel_defaults_double_64"
#endif
#else
#ifdef REAL_32
#define CLARABEL_SOLVE_NAME "galahad_clarabel_solve_single"
#define CLARABEL_AVAILABLE_NAME "galahad_clarabel_available_single"
#define CLARABEL_DEFAULTS_NAME "galahad_clarabel_defaults_single"
#elif REAL_128
#define CLARABEL_SOLVE_NAME "galahad_clarabel_solve_quadruple"
#define CLARABEL_AVAILABLE_NAME "galahad_clarabel_available_quadruple"
#define CLARABEL_DEFAULTS_NAME "galahad_clarabel_defaults_quadruple"
#else
#define CLARABEL_SOLVE_NAME "galahad_clarabel_solve_double"
#define CLARABEL_AVAILABLE_NAME "galahad_clarabel_available_double"
#define CLARABEL_DEFAULTS_NAME "galahad_clarabel_defaults_double"
#endif
#endif

!----------------------
!   P a r a m e t e r s
!----------------------

    REAL ( KIND = rp_ ), PARAMETER :: zero = 0.0_rp_
    REAL ( KIND = rp_ ), PARAMETER :: one = 1.0_rp_
    REAL ( KIND = rp_ ), PARAMETER :: ten = 10.0_rp_
    REAL ( KIND = rp_ ), PARAMETER :: epsmch = EPSILON( one )

!  the smallest values allowed for the default gap and feasibility
!  tolerances. Clarabel's (absolute) defaults are below EPSILON in single
!  precision, and would only allow inaccurate solutions to be found

    REAL ( KIND = rp_ ), PARAMETER :: tol_min = epsmch ** 0.75_rp_

!  Clarabel's solver statuses (ClarabelSolverStatus)

    INTEGER ( KIND = ip_ ), PARAMETER :: clarabel_unsolved = 0
    INTEGER ( KIND = ip_ ), PARAMETER :: clarabel_solved = 1
    INTEGER ( KIND = ip_ ), PARAMETER :: clarabel_primal_infeasible = 2
    INTEGER ( KIND = ip_ ), PARAMETER :: clarabel_dual_infeasible = 3
    INTEGER ( KIND = ip_ ), PARAMETER :: clarabel_almost_solved = 4
    INTEGER ( KIND = ip_ ), PARAMETER ::                                       &
      clarabel_almost_primal_infeasible = 5
    INTEGER ( KIND = ip_ ), PARAMETER ::                                       &
      clarabel_almost_dual_infeasible = 6
    INTEGER ( KIND = ip_ ), PARAMETER :: clarabel_max_iterations = 7
    INTEGER ( KIND = ip_ ), PARAMETER :: clarabel_max_time = 8
    INTEGER ( KIND = ip_ ), PARAMETER :: clarabel_numerical_error = 9
    INTEGER ( KIND = ip_ ), PARAMETER :: clarabel_insufficient_progress = 10

!-------------------------------------------------
!  D e r i v e d   t y p e   d e f i n i t i o n s
!-------------------------------------------------

!  - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
!   controls and information exchanged with the C layer (the layouts must
!   match galahad_clarabel_control and galahad_clarabel_inform there)
!  - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

    TYPE, BIND( C ) :: CLARABEL_c_control_type
      REAL ( KIND = C_DOUBLE ) :: time_limit
      REAL ( KIND = C_DOUBLE ) :: tol_gap_abs
      REAL ( KIND = C_DOUBLE ) :: tol_gap_rel
      REAL ( KIND = C_DOUBLE ) :: tol_feas
      REAL ( KIND = C_DOUBLE ) :: tol_infeas_abs
      REAL ( KIND = C_DOUBLE ) :: tol_infeas_rel
      REAL ( KIND = C_DOUBLE ) :: tol_ktratio
      REAL ( KIND = C_DOUBLE ) :: reduced_tol_gap_abs
      REAL ( KIND = C_DOUBLE ) :: reduced_tol_gap_rel
      REAL ( KIND = C_DOUBLE ) :: reduced_tol_feas
      REAL ( KIND = C_DOUBLE ) :: reduced_tol_infeas_abs
      REAL ( KIND = C_DOUBLE ) :: reduced_tol_infeas_rel
      REAL ( KIND = C_DOUBLE ) :: reduced_tol_ktratio
      REAL ( KIND = C_DOUBLE ) :: static_regularization_constant
      INTEGER ( KIND = C_INT32_T ) :: max_iter
      INTEGER ( KIND = C_INT32_T ) :: verbose
      INTEGER ( KIND = C_INT32_T ) :: equilibrate_enable
      INTEGER ( KIND = C_INT32_T ) :: equilibrate_max_iter
      INTEGER ( KIND = C_INT32_T ) :: presolve_enable
      INTEGER ( KIND = C_INT32_T ) :: static_regularization_enable
      INTEGER ( KIND = C_INT32_T ) :: dynamic_regularization_enable
      INTEGER ( KIND = C_INT32_T ) :: iterative_refinement_enable
      INTEGER ( KIND = C_INT32_T ) :: max_threads
      INTEGER ( KIND = C_INT32_T ) :: padding
    END TYPE CLARABEL_c_control_type

    TYPE, BIND( C ) :: CLARABEL_c_inform_type
      REAL ( KIND = C_DOUBLE ) :: obj_val
      REAL ( KIND = C_DOUBLE ) :: obj_val_dual
      REAL ( KIND = C_DOUBLE ) :: r_prim
      REAL ( KIND = C_DOUBLE ) :: r_dual
      REAL ( KIND = C_DOUBLE ) :: res_primal_inf
      REAL ( KIND = C_DOUBLE ) :: res_dual_inf
      REAL ( KIND = C_DOUBLE ) :: gap_abs
      REAL ( KIND = C_DOUBLE ) :: gap_rel
      REAL ( KIND = C_DOUBLE ) :: solve_time
      INTEGER ( KIND = C_INT32_T ) :: status
      INTEGER ( KIND = C_INT32_T ) :: iterations
    END TYPE CLARABEL_c_inform_type

!  - - - - - - - - - - - - - - - - - - - - - - - -
!   control derived type with component defaults
!  - - - - - - - - - - - - - - - - - - - - - - - -

    TYPE, PUBLIC :: CLARABEL_control_type

!  error and warning diagnostics occur on stream error

      INTEGER ( KIND = ip_ ) :: error = 6

!  general output occurs on stream out (not yet used; Clarabel writes to
!  stdout)

      INTEGER ( KIND = ip_ ) :: out = 6

!  the level of output required. <= 0 gives no output, >= 1 asks Clarabel to
!  report its progress

      INTEGER ( KIND = ip_ ) :: print_level = 0

!  the maximum number of iterations allowed

      INTEGER ( KIND = ip_ ) :: maxit = 200

!  the maximum number of iterations used to equilibrate (scale) the data

      INTEGER ( KIND = ip_ ) :: equilibrate_max_iter = 10

!  the maximum number of threads used by Clarabel's linear solver (0 means
!  that Clarabel chooses)

      INTEGER ( KIND = ip_ ) :: max_threads = 0

!  the absolute and relative duality-gap, feasibility, absolute and relative
!  infeasibility, and KT-ratio tolerances used to judge convergence. These
!  are replaced by Clarabel's defaults in CLARABEL_initialize, with the gap
!  and feasibility tolerances (and their reduced counterparts below) at
!  least EPSILON**0.75

      REAL ( KIND = rp_ ) :: tol_gap_abs = ten ** ( - 8 )
      REAL ( KIND = rp_ ) :: tol_gap_rel = ten ** ( - 8 )
      REAL ( KIND = rp_ ) :: tol_feas = ten ** ( - 8 )
      REAL ( KIND = rp_ ) :: tol_infeas_abs = ten ** ( - 8 )
      REAL ( KIND = rp_ ) :: tol_infeas_rel = ten ** ( - 8 )
      REAL ( KIND = rp_ ) :: tol_ktratio = ten ** ( - 6 )

!  the reduced tolerances used to judge whether an inaccurate solution
!  (see GALAHAD_warning_inaccurate_solution) has been found

      REAL ( KIND = rp_ ) :: reduced_tol_gap_abs = 5.0_rp_ * ten ** ( - 5 )
      REAL ( KIND = rp_ ) :: reduced_tol_gap_rel = 5.0_rp_ * ten ** ( - 5 )
      REAL ( KIND = rp_ ) :: reduced_tol_feas = ten ** ( - 4 )
      REAL ( KIND = rp_ ) :: reduced_tol_infeas_abs = 5.0_rp_ * ten ** ( - 5 )
      REAL ( KIND = rp_ ) :: reduced_tol_infeas_rel = 5.0_rp_ * ten ** ( - 5 )
      REAL ( KIND = rp_ ) :: reduced_tol_ktratio = ten ** ( - 4 )

!  the constant used for static regularization of the KKT matrix

      REAL ( KIND = rp_ ) :: static_regularization_constant = ten ** ( - 8 )

!  the maximum CPU time allowed (-ve means infinite)

      REAL ( KIND = rp_ ) :: cpu_time_limit = - one

!  any bound larger than infinity in modulus will be regarded as infinite

      REAL ( KIND = rp_ ) :: infinity = ten ** 19

!  should the data be equilibrated (scaled) before the solve?

      LOGICAL :: equilibrate = .TRUE.

!  should Clarabel remove constraints with infinite bounds itself?

      LOGICAL :: presolve = .TRUE.

!  should static and dynamic regularization of the KKT matrix be used?

      LOGICAL :: static_regularization = .TRUE.
      LOGICAL :: dynamic_regularization = .TRUE.

!  should iterative refinement be used for the KKT systems?

      LOGICAL :: iterative_refinement = .TRUE.

!  if space_critical is true, every effort will be made to use as little
!  space as possible. This may result in longer computation time

      LOGICAL :: space_critical = .FALSE.

!  if deallocate_error_fatal is true, any array/pointer deallocation error
!  will terminate execution. Otherwise, computation will continue

      LOGICAL :: deallocate_error_fatal = .FALSE.
    END TYPE CLARABEL_control_type

!  - - - - - - - - - - - - - - - - - - - - - - -
!   inform derived type with component defaults
!  - - - - - - - - - - - - - - - - - - - - - - -

    TYPE, PUBLIC :: CLARABEL_inform_type

!  return status. See CLARABEL_solve for details

      INTEGER ( KIND = ip_ ) :: status = GALAHAD_ok

!  the status of the last attempted allocation/deallocation

      INTEGER ( KIND = ip_ ) :: alloc_status = 0

!  the solver status returned by Clarabel (see the clarabel_* parameters)

      INTEGER ( KIND = ip_ ) :: clarabel_status = 0

!  the number of iterations performed

      INTEGER ( KIND = ip_ ) :: iter = 0

!  the primal and dual objective function values

      REAL ( KIND = rp_ ) :: obj = zero
      REAL ( KIND = rp_ ) :: dobj = zero

!  the primal and dual residuals, the primal and dual infeasibility
!  residuals, and the absolute and relative duality gaps reported by Clarabel

      REAL ( KIND = rp_ ) :: primal_infeasibility = zero
      REAL ( KIND = rp_ ) :: dual_infeasibility = zero
      REAL ( KIND = rp_ ) :: primal_infeasibility_certificate = zero
      REAL ( KIND = rp_ ) :: dual_infeasibility_certificate = zero
      REAL ( KIND = rp_ ) :: duality_gap = zero
      REAL ( KIND = rp_ ) :: relative_duality_gap = zero

!  the time (in seconds) spent by Clarabel

      REAL ( KIND = rp_ ) :: solve_time = zero

!  the name of the array for which an allocation/deallocation error occurred

      CHARACTER ( LEN = 80 ) :: bad_alloc = REPEAT( ' ', 80 )
    END TYPE CLARABEL_inform_type

!  - - - - - - - - - -
!   data derived type
!  - - - - - - - - - -

    TYPE, PUBLIC :: CLARABEL_data_type
      INTEGER ( KIND = ip_ ) :: n = 0, m = 0, m_c = 0, m_zero = 0
      INTEGER ( KIND = ip_ ) :: h_ne = 0, a_ne = 0

!  arrays passed to Clarabel (0-based compressed-sparse-column matrices P and
!  A_c, the vectors q and b, and the solution x, z and s)

      INTEGER ( KIND = ipc_ ), ALLOCATABLE, DIMENSION( : ) :: P_p, P_i
      INTEGER ( KIND = ipc_ ), ALLOCATABLE, DIMENSION( : ) :: A_p, A_i
      REAL ( KIND = rpc_ ), ALLOCATABLE, DIMENSION( : ) :: P_x, A_x
      REAL ( KIND = rpc_ ), ALLOCATABLE, DIMENSION( : ) :: q_c, b_c
      REAL ( KIND = rpc_ ), ALLOCATABLE, DIMENSION( : ) :: x_sol, z_sol, s_sol

!  the rows of A_c (0-based, -1 if none) associated with each constraint and
!  variable bound

      INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: c_eq_row
      INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: c_ub_row
      INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: c_lb_row
      INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: x_eq_row
      INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: x_ub_row
      INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: x_lb_row

!  workspace: H and A in coordinate form, and column counts and pointers

      INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: H_row, H_col
      INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: A_row, A_col
      REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: H_val, A_val
      INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: COUNT, PTR
    END TYPE CLARABEL_data_type

!----------------------------------
!   I n t e r f a c e   B l o c k s
!----------------------------------

!  the functions of the C layer galahad_clarabel.c

    INTERFACE
      FUNCTION CLARABEL_c_available( ) RESULT( available )                     &
                 BIND( C, NAME = CLARABEL_AVAILABLE_NAME )
      IMPORT :: C_INT32_T
      INTEGER ( KIND = C_INT32_T ) :: available
      END FUNCTION CLARABEL_c_available

      SUBROUTINE CLARABEL_c_defaults( control )                                &
                   BIND( C, NAME = CLARABEL_DEFAULTS_NAME )
      IMPORT :: CLARABEL_c_control_type
      TYPE ( CLARABEL_c_control_type ), INTENT( INOUT ) :: control
      END SUBROUTINE CLARABEL_c_defaults

      FUNCTION CLARABEL_c_solve( n, m, m_zero, P_colptr, P_rowval, P_nzval,    &
                                 q, A_colptr, A_rowval, A_nzval, b, control,   &
                                 x, z, s, inform ) RESULT( status )            &
                 BIND( C, NAME = CLARABEL_SOLVE_NAME )
      IMPORT :: C_INT32_T, C_INT64_T, ipc_, rpc_,                              &
                CLARABEL_c_control_type, CLARABEL_c_inform_type
      INTEGER ( KIND = C_INT64_T ), VALUE :: n, m, m_zero
      INTEGER ( KIND = ipc_ ), DIMENSION( * ), INTENT( IN ) :: P_colptr
      INTEGER ( KIND = ipc_ ), DIMENSION( * ), INTENT( IN ) :: P_rowval
      REAL ( KIND = rpc_ ), DIMENSION( * ), INTENT( IN ) :: P_nzval, q
      INTEGER ( KIND = ipc_ ), DIMENSION( * ), INTENT( IN ) :: A_colptr
      INTEGER ( KIND = ipc_ ), DIMENSION( * ), INTENT( IN ) :: A_rowval
      REAL ( KIND = rpc_ ), DIMENSION( * ), INTENT( IN ) :: A_nzval, b
      TYPE ( CLARABEL_c_control_type ), INTENT( IN ) :: control
      REAL ( KIND = rpc_ ), DIMENSION( * ), INTENT( OUT ) :: x, z, s
      TYPE ( CLARABEL_c_inform_type ), INTENT( OUT ) :: inform
      INTEGER ( KIND = C_INT32_T ) :: status
      END FUNCTION CLARABEL_c_solve
    END INTERFACE

  CONTAINS

!-*-*-*-*-   C L A R A B E L _ I N I T I A L I Z E   S U B R O U T I N E  -*-*-

      SUBROUTINE CLARABEL_initialize( data, control, inform )

!  Default control data for Clarabel. This routine should be called before
!  CLARABEL_solve

!  Arguments:

!  data     private internal data
!  control  a structure containing control information. Components are
!           given in the type CLARABEL_control_type above, with Clarabel's
!           own defaults replacing those for the components shared with it,
!           except that the gap and feasibility tolerances (and their
!           reduced counterparts) are at least EPSILON**0.75
!  inform   a structure containing output information. status is
!           GALAHAD_unavailable_solver (-199) if Clarabel is not
!           available (and the dummy version has been linked, or the
!           precision is quadruple), and GALAHAD_ok otherwise

!  Dummy arguments

      TYPE ( CLARABEL_data_type ), INTENT( INOUT ) :: data
      TYPE ( CLARABEL_control_type ), INTENT( OUT ) :: control
      TYPE ( CLARABEL_inform_type ), INTENT( OUT ) :: inform

!  Local variables

      TYPE ( CLARABEL_c_control_type ) :: c_control

      data%n = 0 ; data%m = 0

!  if Clarabel is not available, retain the defaults above

      IF ( CLARABEL_c_available( ) == 0 ) THEN
        inform%status = GALAHAD_unavailable_solver ; RETURN
      END IF

!  use Clarabel's defaults

      CALL CLARABEL_controls_to_c( control, c_control )
      CALL CLARABEL_c_defaults( c_control )
      control%maxit = INT( c_control%max_iter, KIND = ip_ )
      control%equilibrate_max_iter                                             &
        = INT( c_control%equilibrate_max_iter, KIND = ip_ )
      control%max_threads = INT( c_control%max_threads, KIND = ip_ )
      control%tol_gap_abs                                                      &
        = MAX( REAL( c_control%tol_gap_abs, KIND = rp_ ), tol_min )
      control%tol_gap_rel                                                      &
        = MAX( REAL( c_control%tol_gap_rel, KIND = rp_ ), tol_min )
      control%tol_feas                                                         &
        = MAX( REAL( c_control%tol_feas, KIND = rp_ ), tol_min )
      control%tol_infeas_abs = REAL( c_control%tol_infeas_abs, KIND = rp_ )
      control%tol_infeas_rel = REAL( c_control%tol_infeas_rel, KIND = rp_ )
      control%tol_ktratio = REAL( c_control%tol_ktratio, KIND = rp_ )
      control%reduced_tol_gap_abs                                              &
        = MAX( REAL( c_control%reduced_tol_gap_abs, KIND = rp_ ), tol_min )
      control%reduced_tol_gap_rel                                              &
        = MAX( REAL( c_control%reduced_tol_gap_rel, KIND = rp_ ), tol_min )
      control%reduced_tol_feas                                                 &
        = MAX( REAL( c_control%reduced_tol_feas, KIND = rp_ ), tol_min )
      control%reduced_tol_infeas_abs                                           &
        = REAL( c_control%reduced_tol_infeas_abs, KIND = rp_ )
      control%reduced_tol_infeas_rel                                           &
        = REAL( c_control%reduced_tol_infeas_rel, KIND = rp_ )
      control%reduced_tol_ktratio                                              &
        = REAL( c_control%reduced_tol_ktratio, KIND = rp_ )
      control%static_regularization_constant                                   &
        = REAL( c_control%static_regularization_constant, KIND = rp_ )
      control%equilibrate = c_control%equilibrate_enable /= 0
      control%presolve = c_control%presolve_enable /= 0
      control%static_regularization                                            &
        = c_control%static_regularization_enable /= 0
      control%dynamic_regularization                                           &
        = c_control%dynamic_regularization_enable /= 0
      control%iterative_refinement                                             &
        = c_control%iterative_refinement_enable /= 0
      inform%status = GALAHAD_ok
      RETURN

!  End of subroutine CLARABEL_initialize

      END SUBROUTINE CLARABEL_initialize

!-*-*-*-*-*-*-*-   C L A R A B E L _ S O L V E   S U B R O U T I N E  -*-*-*-*-

      SUBROUTINE CLARABEL_solve( prob, data, control, inform )

!  Solve the quadratic program stored in prob using Clarabel

!  Arguments:

!  prob     the problem, stored as a QPT_problem_type. The components n, m,
!           G, f, X_l, X_u, C_l, C_u, X, H and A must be set (only general
!           Hessians, i.e., prob%Hessian_kind < 0, are supported). Only the
!           lower triangle of H is stored, and H must be positive
!           semi-definite. On exit, X holds the solution, and C, Y and Z
!           (if allocated) the constraint values, Lagrange multipliers and
!           dual variables
!  data     private internal data, which must not be altered between calls
!  control  a structure containing control information. See
!           CLARABEL_initialize
!  inform   a structure containing output information. On exit, status
!           has one of the values
!
!     0 (GALAHAD_ok) the solution has been found.
!     2 (GALAHAD_warning_inaccurate_solution) a solution has been found,
!       but only to the reduced accuracy given by the reduced_tol_*
!       controls
!    -1 (GALAHAD_error_allocate) an allocation error occurred. See
!       alloc_status and bad_alloc
!    -2 (GALAHAD_error_deallocate) a deallocation error occurred.
!    -3 (GALAHAD_error_restrictions) n < 1, m < 0, or an unsupported
!       Hessian kind
!    -5 (GALAHAD_error_primal_infeasible) the problem appears to be
!       infeasible
!    -7 (GALAHAD_error_unbounded) the problem appears to be unbounded
!   -16 (GALAHAD_error_ill_conditioned) Clarabel encountered numerical
!       difficulties, or made insufficient progress
!   -18 (GALAHAD_error_max_iterations) the iteration limit was reached
!   -19 (GALAHAD_error_cpu_limit) the time limit was reached
!   -90 (GALAHAD_error_unknown_storage) the storage scheme of H or A is
!       not recognised
!  -113 (GALAHAD_error_clarabel) Clarabel failed to set up the problem,
!       or returned an unexpected status
!  -199 (GALAHAD_unavailable_solver) Clarabel is not available (the dummy
!       version has been linked, or the precision is quadruple)
!
!           clarabel_status holds the solver status from Clarabel

!  Dummy arguments

      TYPE ( QPT_problem_type ), INTENT( INOUT ) :: prob
      TYPE ( CLARABEL_data_type ), INTENT( INOUT ) :: data
      TYPE ( CLARABEL_control_type ), INTENT( IN ) :: control
      TYPE ( CLARABEL_inform_type ), INTENT( INOUT ) :: inform

!  Local variables

      INTEGER ( KIND = ip_ ) :: i, j, k, l, row, col, nnz_p, nnz_a, c_status
      REAL ( KIND = rp_ ) :: val
      CHARACTER ( LEN = 80 ) :: array_name
      TYPE ( CLARABEL_c_control_type ) :: c_control
      TYPE ( CLARABEL_c_inform_type ) :: c_inform

      inform%status = GALAHAD_ok ; inform%alloc_status = 0
      inform%bad_alloc = REPEAT( ' ', 80 ) ; inform%clarabel_status = 0
      inform%iter = 0

!  check that Clarabel is available

      IF ( CLARABEL_c_available( ) == 0 ) THEN
        IF ( control%error > 0 .AND. control%print_level > 0 )                 &
          WRITE( control%error, "( ' CLARABEL_solve: Clarabel is not',         &
         &  ' available' )" )
        inform%status = GALAHAD_unavailable_solver ; GO TO 900
      END IF

!  check that the problem makes sense

      IF ( prob%n < 1 .OR. prob%m < 0 .OR. prob%Hessian_kind >= 0 ) THEN
        inform%status = GALAHAD_error_restrictions ; GO TO 900
      END IF
      data%n = prob%n ; data%m = prob%m

!  allocate the row maps

      array_name = 'clarabel: data%c_eq_row'
      CALL SPACE_resize_array( data%m, data%c_eq_row,                          &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

      array_name = 'clarabel: data%c_ub_row'
      CALL SPACE_resize_array( data%m, data%c_ub_row,                          &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

      array_name = 'clarabel: data%c_lb_row'
      CALL SPACE_resize_array( data%m, data%c_lb_row,                          &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

      array_name = 'clarabel: data%x_eq_row'
      CALL SPACE_resize_array( data%n, data%x_eq_row,                          &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

      array_name = 'clarabel: data%x_ub_row'
      CALL SPACE_resize_array( data%n, data%x_ub_row,                          &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

      array_name = 'clarabel: data%x_lb_row'
      CALL SPACE_resize_array( data%n, data%x_lb_row,                          &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

      data%c_eq_row = - 1 ; data%c_ub_row = - 1 ; data%c_lb_row = - 1
      data%x_eq_row = - 1 ; data%x_ub_row = - 1 ; data%x_lb_row = - 1

!  (a) zero cone: equality constraints and fixed variables

      row = 0
      DO i = 1, data%m
        IF ( prob%C_l( i ) == prob%C_u( i ) .AND.                              &
             ABS( prob%C_l( i ) ) < control%infinity ) THEN
          data%c_eq_row( i ) = row ; row = row + 1
        END IF
      END DO
      DO j = 1, data%n
        IF ( prob%X_l( j ) == prob%X_u( j ) .AND.                              &
             ABS( prob%X_l( j ) ) < control%infinity ) THEN
          data%x_eq_row( j ) = row ; row = row + 1
        END IF
      END DO
      data%m_zero = row

!  (b) nonnegative cone: the finite bounds of the remaining constraints and
!  variables

      DO i = 1, data%m
        IF ( data%c_eq_row( i ) < 0 ) THEN
          IF ( prob%C_u( i ) < control%infinity ) THEN
            data%c_ub_row( i ) = row ; row = row + 1
          END IF
          IF ( prob%C_l( i ) > - control%infinity ) THEN
            data%c_lb_row( i ) = row ; row = row + 1
          END IF
        END IF
      END DO
      DO j = 1, data%n
        IF ( data%x_eq_row( j ) < 0 ) THEN
          IF ( prob%X_u( j ) < control%infinity ) THEN
            data%x_ub_row( j ) = row ; row = row + 1
          END IF
          IF ( prob%X_l( j ) > - control%infinity ) THEN
            data%x_lb_row( j ) = row ; row = row + 1
          END IF
        END IF
      END DO
      data%m_c = row

!  assemble q and b

      array_name = 'clarabel: data%b_c'
      CALL SPACE_resize_array( MAX( data%m_c, 1_ip_ ), data%b_c,               &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

      array_name = 'clarabel: data%q_c'
      CALL SPACE_resize_array( data%n, data%q_c,                               &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

      data%b_c = 0.0_rpc_
      data%q_c( : data%n ) = REAL( prob%G( : data%n ), KIND = rpc_ )
      DO i = 1, data%m
        IF ( data%c_eq_row( i ) >= 0 ) data%b_c( data%c_eq_row( i ) + 1 )      &
          = REAL( prob%C_l( i ), KIND = rpc_ )
        IF ( data%c_ub_row( i ) >= 0 ) data%b_c( data%c_ub_row( i ) + 1 )      &
          = REAL( prob%C_u( i ), KIND = rpc_ )
        IF ( data%c_lb_row( i ) >= 0 ) data%b_c( data%c_lb_row( i ) + 1 )      &
          = REAL( - prob%C_l( i ), KIND = rpc_ )
      END DO
      DO j = 1, data%n
        IF ( data%x_eq_row( j ) >= 0 ) data%b_c( data%x_eq_row( j ) + 1 )      &
          = REAL( prob%X_l( j ), KIND = rpc_ )
        IF ( data%x_ub_row( j ) >= 0 ) data%b_c( data%x_ub_row( j ) + 1 )      &
          = REAL( prob%X_u( j ), KIND = rpc_ )
        IF ( data%x_lb_row( j ) >= 0 ) data%b_c( data%x_lb_row( j ) + 1 )      &
          = REAL( - prob%X_l( j ), KIND = rpc_ )
      END DO

!  workspace for column counts and pointers

      array_name = 'clarabel: data%COUNT'
      CALL SPACE_resize_array( data%n, data%COUNT,                             &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

      array_name = 'clarabel: data%PTR'
      CALL SPACE_resize_array( data%n, data%PTR,                               &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

!  build the upper triangle of P = H in 0-based CSC form. As H is stored by
!  its lower triangle, the entry (i,j), i >= j, is stored in column i

      CALL CLARABEL_coordinate_form( data%n, data%n, prob%H, .TRUE.,           &
                                     data%h_ne, data%H_row, data%H_col,        &
                                     data%H_val, 'H', control, inform )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

      data%COUNT = 0
      DO l = 1, data%h_ne
        col = MAX( data%H_row( l ), data%H_col( l ) )
        data%COUNT( col ) = data%COUNT( col ) + 1
      END DO
      nnz_p = SUM( data%COUNT )

      array_name = 'clarabel: data%P_p'
      CALL SPACE_resize_array( data%n + 1, data%P_p,                           &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

      array_name = 'clarabel: data%P_i'
      CALL SPACE_resize_array( MAX( nnz_p, 1_ip_ ), data%P_i,                  &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

      array_name = 'clarabel: data%P_x'
      CALL SPACE_resize_array( MAX( nnz_p, 1_ip_ ), data%P_x,                  &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

      data%P_p( 1 ) = 0
      DO j = 1, data%n
        data%P_p( j + 1 ) = data%P_p( j ) + data%COUNT( j )
      END DO
      data%PTR( : data%n ) = INT( data%P_p( : data%n ), KIND = ip_ ) + 1
      DO l = 1, data%h_ne
        row = MIN( data%H_row( l ), data%H_col( l ) )
        col = MAX( data%H_row( l ), data%H_col( l ) )
        k = data%PTR( col )
        data%P_i( k ) = INT( row - 1, KIND = ipc_ )
        data%P_x( k ) = REAL( data%H_val( l ), KIND = rpc_ )
        data%PTR( col ) = k + 1
      END DO
      CALL CLARABEL_sort_and_merge_csc( data%n, data%P_p, data%P_i, data%P_x )

!  build A_c in 0-based CSC form

      CALL CLARABEL_coordinate_form( data%m, data%n, prob%A, .FALSE.,          &
                                     data%a_ne, data%A_row, data%A_col,        &
                                     data%A_val, 'A', control, inform )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

      data%COUNT = 0
      DO l = 1, data%a_ne
        i = data%A_row( l ) ; j = data%A_col( l )
        IF ( data%c_eq_row( i ) >= 0 ) data%COUNT( j ) = data%COUNT( j ) + 1
        IF ( data%c_ub_row( i ) >= 0 ) data%COUNT( j ) = data%COUNT( j ) + 1
        IF ( data%c_lb_row( i ) >= 0 ) data%COUNT( j ) = data%COUNT( j ) + 1
      END DO
      DO j = 1, data%n
        IF ( data%x_eq_row( j ) >= 0 ) data%COUNT( j ) = data%COUNT( j ) + 1
        IF ( data%x_ub_row( j ) >= 0 ) data%COUNT( j ) = data%COUNT( j ) + 1
        IF ( data%x_lb_row( j ) >= 0 ) data%COUNT( j ) = data%COUNT( j ) + 1
      END DO
      nnz_a = SUM( data%COUNT )

      array_name = 'clarabel: data%A_p'
      CALL SPACE_resize_array( data%n + 1, data%A_p,                           &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

      array_name = 'clarabel: data%A_i'
      CALL SPACE_resize_array( MAX( nnz_a, 1_ip_ ), data%A_i,                  &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

      array_name = 'clarabel: data%A_x'
      CALL SPACE_resize_array( MAX( nnz_a, 1_ip_ ), data%A_x,                  &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

      data%A_p( 1 ) = 0
      DO j = 1, data%n
        data%A_p( j + 1 ) = data%A_p( j ) + data%COUNT( j )
      END DO
      data%PTR( : data%n ) = INT( data%A_p( : data%n ), KIND = ip_ ) + 1
      DO l = 1, data%a_ne
        i = data%A_row( l ) ; j = data%A_col( l ) ; val = data%A_val( l )
        IF ( data%c_eq_row( i ) >= 0 )                                         &
          CALL CLARABEL_add_entry( j, data%c_eq_row( i ), val )
        IF ( data%c_ub_row( i ) >= 0 )                                         &
          CALL CLARABEL_add_entry( j, data%c_ub_row( i ), val )
        IF ( data%c_lb_row( i ) >= 0 )                                         &
          CALL CLARABEL_add_entry( j, data%c_lb_row( i ), - val )
      END DO

!  fixed variables give rows x_j = x_l_j, and bounded variables the rows
!  x_j <= x_u_j and - x_j <= - x_l_j

      DO j = 1, data%n
        IF ( data%x_eq_row( j ) >= 0 )                                         &
          CALL CLARABEL_add_entry( j, data%x_eq_row( j ), one )
        IF ( data%x_ub_row( j ) >= 0 )                                         &
          CALL CLARABEL_add_entry( j, data%x_ub_row( j ), one )
        IF ( data%x_lb_row( j ) >= 0 )                                         &
          CALL CLARABEL_add_entry( j, data%x_lb_row( j ), - one )
      END DO
      CALL CLARABEL_sort_and_merge_csc( data%n, data%A_p, data%A_i, data%A_x )

!  space for the solution

      array_name = 'clarabel: data%x_sol'
      CALL SPACE_resize_array( data%n, data%x_sol,                             &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

      array_name = 'clarabel: data%z_sol'
      CALL SPACE_resize_array( MAX( data%m_c, 1_ip_ ), data%z_sol,             &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

      array_name = 'clarabel: data%s_sol'
      CALL SPACE_resize_array( MAX( data%m_c, 1_ip_ ), data%s_sol,             &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

!  solve the problem

      CALL CLARABEL_controls_to_c( control, c_control )
      c_status = INT( CLARABEL_c_solve( INT( data%n, KIND = C_INT64_T ),       &
                        INT( data%m_c, KIND = C_INT64_T ),                     &
                        INT( data%m_zero, KIND = C_INT64_T ),                  &
                        data%P_p, data%P_i, data%P_x, data%q_c,                &
                        data%A_p, data%A_i, data%A_x, data%b_c, c_control,     &
                        data%x_sol, data%z_sol, data%s_sol, c_inform ),        &
                      KIND = ip_ )
      IF ( c_status == GALAHAD_unavailable_solver ) THEN
        inform%status = GALAHAD_unavailable_solver ; GO TO 900
      ELSE IF ( c_status == GALAHAD_error_restrictions ) THEN
        inform%status = GALAHAD_error_restrictions ; GO TO 900
      ELSE IF ( c_status /= GALAHAD_ok ) THEN
        IF ( control%error > 0 .AND. control%print_level > 0 )                 &
          WRITE( control%error, "( ' CLARABEL_solve: Clarabel failed to',      &
         &  ' set up the problem, status = ', I0 )" ) c_status
        inform%status = GALAHAD_error_clarabel ; GO TO 900
      END IF

!  record the solution, constraint values, multipliers and dual variables.
!  Clarabel's dual satisfies P x + q + A_c^T z = 0, while GALAHAD's satisfies
!  H x + g = A^T y + z

      prob%X( : data%n ) = REAL( data%x_sol( : data%n ), KIND = rp_ )
      IF ( ALLOCATED( prob%C ) ) THEN
        prob%C( : data%m ) = zero
        DO l = 1, data%a_ne
          i = data%A_row( l )
          prob%C( i ) = prob%C( i )                                            &
            + data%A_val( l ) * prob%X( data%A_col( l ) )
        END DO
      END IF
      IF ( ALLOCATED( prob%Y ) ) THEN
        prob%Y( : data%m ) = zero
        DO i = 1, data%m
          IF ( data%c_eq_row( i ) >= 0 ) prob%Y( i )                           &
            = - REAL( data%z_sol( data%c_eq_row( i ) + 1 ), KIND = rp_ )
          IF ( data%c_ub_row( i ) >= 0 ) prob%Y( i ) = prob%Y( i )             &
            - REAL( data%z_sol( data%c_ub_row( i ) + 1 ), KIND = rp_ )
          IF ( data%c_lb_row( i ) >= 0 ) prob%Y( i ) = prob%Y( i )             &
            + REAL( data%z_sol( data%c_lb_row( i ) + 1 ), KIND = rp_ )
        END DO
      END IF
      IF ( ALLOCATED( prob%Z ) ) THEN
        prob%Z( : data%n ) = zero
        DO j = 1, data%n
          IF ( data%x_eq_row( j ) >= 0 ) prob%Z( j )                           &
            = - REAL( data%z_sol( data%x_eq_row( j ) + 1 ), KIND = rp_ )
          IF ( data%x_ub_row( j ) >= 0 ) prob%Z( j ) = prob%Z( j )             &
            - REAL( data%z_sol( data%x_ub_row( j ) + 1 ), KIND = rp_ )
          IF ( data%x_lb_row( j ) >= 0 ) prob%Z( j ) = prob%Z( j )             &
            + REAL( data%z_sol( data%x_lb_row( j ) + 1 ), KIND = rp_ )
        END DO
      END IF

!  record the remaining information

      inform%clarabel_status = INT( c_inform%status, KIND = ip_ )
      inform%iter = INT( c_inform%iterations, KIND = ip_ )
      inform%obj = REAL( c_inform%obj_val, KIND = rp_ ) + prob%f
      inform%dobj = REAL( c_inform%obj_val_dual, KIND = rp_ ) + prob%f
      inform%primal_infeasibility = REAL( c_inform%r_prim, KIND = rp_ )
      inform%dual_infeasibility = REAL( c_inform%r_dual, KIND = rp_ )
      inform%primal_infeasibility_certificate                                  &
        = REAL( c_inform%res_primal_inf, KIND = rp_ )
      inform%dual_infeasibility_certificate                                    &
        = REAL( c_inform%res_dual_inf, KIND = rp_ )
      inform%duality_gap = REAL( c_inform%gap_abs, KIND = rp_ )
      inform%relative_duality_gap = REAL( c_inform%gap_rel, KIND = rp_ )
      inform%solve_time = REAL( c_inform%solve_time, KIND = rp_ )

      SELECT CASE ( inform%clarabel_status )
      CASE ( clarabel_solved )
        inform%status = GALAHAD_ok
      CASE ( clarabel_almost_solved )
        inform%status = GALAHAD_warning_inaccurate_solution
      CASE ( clarabel_primal_infeasible, clarabel_almost_primal_infeasible )
        inform%status = GALAHAD_error_primal_infeasible
      CASE ( clarabel_dual_infeasible, clarabel_almost_dual_infeasible )
        inform%status = GALAHAD_error_unbounded
      CASE ( clarabel_max_iterations )
        inform%status = GALAHAD_error_max_iterations
      CASE ( clarabel_max_time )
        inform%status = GALAHAD_error_cpu_limit
      CASE ( clarabel_numerical_error, clarabel_insufficient_progress )
        inform%status = GALAHAD_error_ill_conditioned
      CASE DEFAULT
        inform%status = GALAHAD_error_clarabel
      END SELECT

  900 CONTINUE
      RETURN

!  internal procedure

      CONTAINS

!-*-*-*-*-*-   C L A R A B E L _ A D D _ E N T R Y   S U B R O U T I N E  -*-*-

        SUBROUTINE CLARABEL_add_entry( j, row, val )

!  add the entry val in (0-based) row row of column j of A_c

!  Dummy arguments

        INTEGER ( KIND = ip_ ), INTENT( IN ) :: j, row
        REAL ( KIND = rp_ ), INTENT( IN ) :: val

!  Local variables

        INTEGER ( KIND = ip_ ) :: k

        k = data%PTR( j )
        data%A_i( k ) = INT( row, KIND = ipc_ )
        data%A_x( k ) = REAL( val, KIND = rpc_ )
        data%PTR( j ) = k + 1
        RETURN

!  End of subroutine CLARABEL_add_entry

        END SUBROUTINE CLARABEL_add_entry

!  End of subroutine CLARABEL_solve

      END SUBROUTINE CLARABEL_solve

!-*-*-   C L A R A B E L _ C O N T R O L S _ T O _ C   S U B R O U T I N E   -*-

      SUBROUTINE CLARABEL_controls_to_c( control, c_control )

!  copy the controls into the form used by the C layer

!  Dummy arguments

      TYPE ( CLARABEL_control_type ), INTENT( IN ) :: control
      TYPE ( CLARABEL_c_control_type ), INTENT( OUT ) :: c_control

      IF ( control%cpu_time_limit > zero ) THEN
        c_control%time_limit = REAL( control%cpu_time_limit, KIND = C_DOUBLE )
      ELSE
        c_control%time_limit = 0.0_C_DOUBLE
      END IF
      c_control%tol_gap_abs = REAL( control%tol_gap_abs, KIND = C_DOUBLE )
      c_control%tol_gap_rel = REAL( control%tol_gap_rel, KIND = C_DOUBLE )
      c_control%tol_feas = REAL( control%tol_feas, KIND = C_DOUBLE )
      c_control%tol_infeas_abs = REAL( control%tol_infeas_abs, KIND = C_DOUBLE )
      c_control%tol_infeas_rel = REAL( control%tol_infeas_rel, KIND = C_DOUBLE )
      c_control%tol_ktratio = REAL( control%tol_ktratio, KIND = C_DOUBLE )
      c_control%reduced_tol_gap_abs                                            &
        = REAL( control%reduced_tol_gap_abs, KIND = C_DOUBLE )
      c_control%reduced_tol_gap_rel                                            &
        = REAL( control%reduced_tol_gap_rel, KIND = C_DOUBLE )
      c_control%reduced_tol_feas                                               &
        = REAL( control%reduced_tol_feas, KIND = C_DOUBLE )
      c_control%reduced_tol_infeas_abs                                         &
        = REAL( control%reduced_tol_infeas_abs, KIND = C_DOUBLE )
      c_control%reduced_tol_infeas_rel                                         &
        = REAL( control%reduced_tol_infeas_rel, KIND = C_DOUBLE )
      c_control%reduced_tol_ktratio                                            &
        = REAL( control%reduced_tol_ktratio, KIND = C_DOUBLE )
      c_control%static_regularization_constant                                 &
        = REAL( control%static_regularization_constant, KIND = C_DOUBLE )
      c_control%max_iter = INT( control%maxit, KIND = C_INT32_T )
      c_control%verbose = MERGE( 1_C_INT32_T, 0_C_INT32_T,                     &
                                 control%print_level > 0 )
      c_control%equilibrate_enable = MERGE( 1_C_INT32_T, 0_C_INT32_T,          &
                                            control%equilibrate )
      c_control%equilibrate_max_iter                                           &
        = INT( control%equilibrate_max_iter, KIND = C_INT32_T )
      c_control%presolve_enable = MERGE( 1_C_INT32_T, 0_C_INT32_T,             &
                                         control%presolve )
      c_control%static_regularization_enable                                   &
        = MERGE( 1_C_INT32_T, 0_C_INT32_T, control%static_regularization )
      c_control%dynamic_regularization_enable                                  &
        = MERGE( 1_C_INT32_T, 0_C_INT32_T, control%dynamic_regularization )
      c_control%iterative_refinement_enable                                    &
        = MERGE( 1_C_INT32_T, 0_C_INT32_T, control%iterative_refinement )
      c_control%max_threads = INT( control%max_threads, KIND = C_INT32_T )
      c_control%padding = 0_C_INT32_T
      RETURN

!  End of subroutine CLARABEL_controls_to_c

      END SUBROUTINE CLARABEL_controls_to_c

!-*-*-  C L A R A B E L _ C O O R D I N A T E _ F O R M   S U B R O U T I N E  -

      SUBROUTINE CLARABEL_coordinate_form( m, n, MAT, symmetric, ne, ROW, COL, &
                                           VAL, name, control, inform )

!  copy the m by n matrix MAT, stored in one of the GALAHAD SMT schemes, into
!  coordinate form. If symmetric is .TRUE., only the lower triangle of MAT
!  is stored (as for the Hessian in QPT)

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: m, n
      TYPE ( SMT_type ), INTENT( IN ) :: MAT
      LOGICAL, INTENT( IN ) :: symmetric
      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: ne
      INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: ROW, COL
      REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: VAL
      CHARACTER ( LEN = 1 ), INTENT( IN ) :: name
      TYPE ( CLARABEL_control_type ), INTENT( IN ) :: control
      TYPE ( CLARABEL_inform_type ), INTENT( INOUT ) :: inform

!  Local variables

      INTEGER ( KIND = ip_ ) :: i, j, l
      CHARACTER ( LEN = 80 ) :: array_name
      CHARACTER ( LEN = 30 ) :: storage

!  find the storage scheme

      IF ( .NOT. ALLOCATED( MAT%type ) ) THEN
        IF ( control%error > 0 .AND. control%print_level > 0 )                 &
          WRITE( control%error, "( ' CLARABEL_solve: the storage type of ',    &
         &  A, ' is not set' )" ) name
        inform%status = GALAHAD_error_unknown_storage ; RETURN
      END IF
      storage = SMT_get( MAT%type )

!  find the number of entries

      SELECT CASE ( TRIM( storage ) )
      CASE ( 'COORDINATE' )
        ne = MAT%ne
      CASE ( 'SPARSE_BY_ROWS' )
        ne = MAT%ptr( m + 1 ) - 1
      CASE ( 'SPARSE_BY_COLUMNS' )
        ne = MAT%ptr( n + 1 ) - 1
      CASE ( 'DENSE', 'DENSE_BY_ROWS', 'DENSE_BY_COLUMNS' )
        IF ( symmetric ) THEN
          ne = ( n * ( n + 1 ) ) / 2
        ELSE
          ne = m * n
        END IF
      CASE ( 'DIAGONAL', 'SCALED_IDENTITY', 'IDENTITY' )
        ne = MIN( m, n )
      CASE ( 'ZERO', 'NONE' )
        ne = 0
      CASE DEFAULT
        IF ( control%error > 0 .AND. control%print_level > 0 )                 &
          WRITE( control%error, "( ' CLARABEL_solve: the storage type ', A,    &
         &  ' of ', A, ' is not supported' )" ) TRIM( storage ), name
        inform%status = GALAHAD_error_unknown_storage ; RETURN
      END SELECT

!  allocate space

      array_name = 'clarabel: data%' // name // '_row'
      CALL SPACE_resize_array( MAX( ne, 1_ip_ ), ROW,                          &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      array_name = 'clarabel: data%' // name // '_col'
      CALL SPACE_resize_array( MAX( ne, 1_ip_ ), COL,                          &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      array_name = 'clarabel: data%' // name // '_val'
      CALL SPACE_resize_array( MAX( ne, 1_ip_ ), VAL,                          &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) RETURN

!  copy the entries

      SELECT CASE ( TRIM( storage ) )
      CASE ( 'COORDINATE' )
        ROW( : ne ) = MAT%row( : ne ) ; COL( : ne ) = MAT%col( : ne )
        VAL( : ne ) = MAT%val( : ne )
      CASE ( 'SPARSE_BY_ROWS' )
        DO i = 1, m
          DO l = MAT%ptr( i ), MAT%ptr( i + 1 ) - 1
            ROW( l ) = i ; COL( l ) = MAT%col( l ) ; VAL( l ) = MAT%val( l )
          END DO
        END DO
      CASE ( 'SPARSE_BY_COLUMNS' )
        DO j = 1, n
          DO l = MAT%ptr( j ), MAT%ptr( j + 1 ) - 1
            ROW( l ) = MAT%row( l ) ; COL( l ) = j ; VAL( l ) = MAT%val( l )
          END DO
        END DO
      CASE ( 'DENSE', 'DENSE_BY_ROWS' )
        l = 0
        DO i = 1, m
          IF ( symmetric ) THEN
            DO j = 1, i
              l = l + 1 ; ROW( l ) = i ; COL( l ) = j ; VAL( l ) = MAT%val( l )
            END DO
          ELSE
            DO j = 1, n
              l = l + 1 ; ROW( l ) = i ; COL( l ) = j ; VAL( l ) = MAT%val( l )
            END DO
          END IF
        END DO
      CASE ( 'DENSE_BY_COLUMNS' )
        l = 0
        DO j = 1, n
          IF ( symmetric ) THEN
            DO i = j, n
              l = l + 1 ; ROW( l ) = i ; COL( l ) = j ; VAL( l ) = MAT%val( l )
            END DO
          ELSE
            DO i = 1, m
              l = l + 1 ; ROW( l ) = i ; COL( l ) = j ; VAL( l ) = MAT%val( l )
            END DO
          END IF
        END DO
      CASE ( 'DIAGONAL' )
        DO i = 1, ne
          ROW( i ) = i ; COL( i ) = i ; VAL( i ) = MAT%val( i )
        END DO
      CASE ( 'SCALED_IDENTITY' )
        DO i = 1, ne
          ROW( i ) = i ; COL( i ) = i ; VAL( i ) = MAT%val( 1 )
        END DO
      CASE ( 'IDENTITY' )
        DO i = 1, ne
          ROW( i ) = i ; COL( i ) = i ; VAL( i ) = one
        END DO
      END SELECT
      inform%status = GALAHAD_ok
      RETURN

!  End of subroutine CLARABEL_coordinate_form

      END SUBROUTINE CLARABEL_coordinate_form

!-   C L A R A B E L _ S O R T _ A N D _ M E R G E _ C S C   S U B R O U T I N E

      SUBROUTINE CLARABEL_sort_and_merge_csc( n, PTR, ROW, VAL )

!  sort the (0-based) row indices of each column of the n-column CSC matrix
!  (PTR, ROW, VAL) into increasing order, sum any duplicate entries, and
!  compress the matrix accordingly

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: n
      INTEGER ( KIND = ipc_ ), INTENT( INOUT ), DIMENSION( n + 1 ) :: PTR
      INTEGER ( KIND = ipc_ ), INTENT( INOUT ), DIMENSION( : ) :: ROW
      REAL ( KIND = rpc_ ), INTENT( INOUT ), DIMENSION( : ) :: VAL

!  Local variables

      INTEGER ( KIND = ip_ ) :: j, k, l, k_start, k_end, next
      INTEGER ( KIND = ipc_ ) :: row_k
      REAL ( KIND = rpc_ ) :: val_k

      next = 0 ; k_end = 0
      DO j = 1, n
        k_start = k_end + 1 ; k_end = INT( PTR( j + 1 ), KIND = ip_ )

!  insertion sort of the entries in column j (columns are short)

        DO k = k_start + 1, k_end
          row_k = ROW( k ) ; val_k = VAL( k )
          l = k - 1
          DO
            IF ( l < k_start ) EXIT
            IF ( ROW( l ) <= row_k ) EXIT
            ROW( l + 1 ) = ROW( l ) ; VAL( l + 1 ) = VAL( l )
            l = l - 1
          END DO
          ROW( l + 1 ) = row_k ; VAL( l + 1 ) = val_k
        END DO

!  merge duplicates while compressing

        DO k = k_start, k_end
          IF ( k > k_start ) THEN
            IF ( ROW( k ) == ROW( next ) ) THEN
              VAL( next ) = VAL( next ) + VAL( k )
              CYCLE
            END IF
          END IF
          next = next + 1
          ROW( next ) = ROW( k ) ; VAL( next ) = VAL( k )
        END DO
        PTR( j + 1 ) = INT( next, KIND = ipc_ )
      END DO
      RETURN

!  End of subroutine CLARABEL_sort_and_merge_csc

      END SUBROUTINE CLARABEL_sort_and_merge_csc

!-*-*-*-*-   C L A R A B E L _ T E R M I N A T E   S U B R O U T I N E   -*-*-*-

      SUBROUTINE CLARABEL_terminate( data, control, inform )

!  Deallocate all internal private storage

!  Arguments: see CLARABEL_initialize and CLARABEL_solve

!  Dummy arguments

      TYPE ( CLARABEL_data_type ), INTENT( INOUT ) :: data
      TYPE ( CLARABEL_control_type ), INTENT( IN ) :: control
      TYPE ( CLARABEL_inform_type ), INTENT( INOUT ) :: inform

!  Local variables

      CHARACTER ( LEN = 80 ) :: array_name

      inform%status = GALAHAD_ok

      array_name = 'clarabel: data%P_p'
      CALL SPACE_dealloc_array( data%P_p,                                      &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'clarabel: data%P_i'
      CALL SPACE_dealloc_array( data%P_i,                                      &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'clarabel: data%A_p'
      CALL SPACE_dealloc_array( data%A_p,                                      &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'clarabel: data%A_i'
      CALL SPACE_dealloc_array( data%A_i,                                      &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'clarabel: data%P_x'
      CALL SPACE_dealloc_array( data%P_x,                                      &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'clarabel: data%A_x'
      CALL SPACE_dealloc_array( data%A_x,                                      &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'clarabel: data%q_c'
      CALL SPACE_dealloc_array( data%q_c,                                      &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'clarabel: data%b_c'
      CALL SPACE_dealloc_array( data%b_c,                                      &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'clarabel: data%x_sol'
      CALL SPACE_dealloc_array( data%x_sol,                                    &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'clarabel: data%z_sol'
      CALL SPACE_dealloc_array( data%z_sol,                                    &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'clarabel: data%s_sol'
      CALL SPACE_dealloc_array( data%s_sol,                                    &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'clarabel: data%c_eq_row'
      CALL SPACE_dealloc_array( data%c_eq_row,                                 &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'clarabel: data%c_ub_row'
      CALL SPACE_dealloc_array( data%c_ub_row,                                 &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'clarabel: data%c_lb_row'
      CALL SPACE_dealloc_array( data%c_lb_row,                                 &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'clarabel: data%x_eq_row'
      CALL SPACE_dealloc_array( data%x_eq_row,                                 &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'clarabel: data%x_ub_row'
      CALL SPACE_dealloc_array( data%x_ub_row,                                 &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'clarabel: data%x_lb_row'
      CALL SPACE_dealloc_array( data%x_lb_row,                                 &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'clarabel: data%H_row'
      CALL SPACE_dealloc_array( data%H_row,                                    &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'clarabel: data%H_col'
      CALL SPACE_dealloc_array( data%H_col,                                    &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'clarabel: data%H_val'
      CALL SPACE_dealloc_array( data%H_val,                                    &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'clarabel: data%A_row'
      CALL SPACE_dealloc_array( data%A_row,                                    &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'clarabel: data%A_col'
      CALL SPACE_dealloc_array( data%A_col,                                    &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'clarabel: data%A_val'
      CALL SPACE_dealloc_array( data%A_val,                                    &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'clarabel: data%COUNT'
      CALL SPACE_dealloc_array( data%COUNT,                                    &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'clarabel: data%PTR'
      CALL SPACE_dealloc_array( data%PTR,                                      &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      data%n = 0 ; data%m = 0 ; data%m_c = 0 ; data%m_zero = 0
      RETURN

!  End of subroutine CLARABEL_terminate

      END SUBROUTINE CLARABEL_terminate

  END MODULE GALAHAD_QPT_CLARABEL_precision
