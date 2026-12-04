! THIS VERSION: GALAHAD 5.6 - 2026-12-04 AT 07:27 GMT.

#include "galahad_modules.h"

!-*-*-*-*-*-*-*-*-  G A L A H A D _ Q P T _ S C S   M O D U L E  -*-*-*-*-*-*-

!  Solve the convex quadratic program

!    minimize     q(x) = 1/2 x^T H x + g^T x + f
!    subject to   c_l <= A x <= c_u and x_l <= x <= x_u,

!  stored as a GALAHAD QPT_problem_type, using the conic solver SCS

!  Copyright reserved, GALAHAD productions
!  Principal authors: Alexis Montoison, Nick Gould and their pet AIs

!  History -
!   originally released in GALAHAD Version 5.6. December 1st 2026

  MODULE GALAHAD_QPT_SCS_precision

!  The QP is posed as the SCS cone program

!    minimize 1/2 x^T P x + c^T x  subject to  A_s x + s = b, s in K,

!  with P = H (upper triangle), c = g, and the rows of A_s and b ordered as
!  the cones in K:

!  (a) zero cone: equality constraints a_i^T x = c_l_i and fixed variables
!      x_j = x_l_j
!  (b) positive orthant: a_i^T x <= c_u_i and -a_i^T x <= -c_l_i for the
!      finite bounds of the remaining constraints
!  (c) box cone: (t, x_B), with t = 1 and x_l_B <= x_B <= x_u_B for the
!      variables with at least one finite bound

!  The Lagrange multipliers y and dual variables z are then recovered in
!  GALAHAD's convention H x + g = A^T y + z

    USE GALAHAD_KINDS_precision, ONLY: ip_, rp_, ipc_, rpc_
    USE, INTRINSIC :: ISO_C_BINDING, ONLY: C_PTR, C_NULL_PTR, C_NULL_CHAR,     &
                                           C_LOC, C_ASSOCIATED
    USE, INTRINSIC :: IEEE_ARITHMETIC, ONLY: IEEE_VALUE, IEEE_POSITIVE_INF
    USE GALAHAD_SYMBOLS, ONLY: GALAHAD_ok, GALAHAD_error_allocate,             &
                               GALAHAD_error_deallocate,                       &
                               GALAHAD_error_restrictions,                     &
                               GALAHAD_error_primal_infeasible,                &
                               GALAHAD_error_unbounded,                        &
                               GALAHAD_error_ill_conditioned,                  &
                               GALAHAD_warning_inaccurate_solution,            &
                               GALAHAD_error_max_iterations,                   &
                               GALAHAD_error_unknown_storage,                  &
                               GALAHAD_unavailable_solver
    USE GALAHAD_SPACE_precision, ONLY: SPACE_resize_array, SPACE_dealloc_array
    USE GALAHAD_SMT_precision, ONLY: SMT_type, SMT_get
    USE GALAHAD_QPT_precision, ONLY: QPT_problem_type
    USE SCS_TYPES_precision, ONLY: ScsMatrix, ScsSettings, ScsData, ScsCone,   &
                                   ScsSolution, ScsInfo, SCS_SOLVED,           &
                                   SCS_SOLVED_INACCURATE, SCS_INFEASIBLE,      &
                                   SCS_INFEASIBLE_INACCURATE, SCS_UNBOUNDED,   &
                                   SCS_UNBOUNDED_INACCURATE, SCS_UNFINISHED
    USE GALAHAD_SCS_precision, ONLY:                                           &
      SCS_c_init => scs_init, SCS_c_solve => scs_solve,                        &
      SCS_c_finish => scs_finish, SCS_c_version => scs_version,                &
      SCS_c_set_default_settings => scs_set_default_settings

    IMPLICIT NONE ( TYPE, EXTERNAL )

    PRIVATE
    PUBLIC :: SCS_initialize, SCS_solve, SCS_terminate

!----------------------
!   P a r a m e t e r s
!----------------------

    REAL ( KIND = rp_ ), PARAMETER :: zero = 0.0_rp_
    REAL ( KIND = rp_ ), PARAMETER :: one = 1.0_rp_
    REAL ( KIND = rp_ ), PARAMETER :: ten = 10.0_rp_

!-------------------------------------------------
!  D e r i v e d   t y p e   d e f i n i t i o n s
!-------------------------------------------------

!  - - - - - - - - - - - - - - - - - - - - - - - -
!   control derived type with component defaults
!  - - - - - - - - - - - - - - - - - - - - - - - -

    TYPE, PUBLIC :: SCS_control_type

!  error and warning diagnostics occur on stream error

      INTEGER ( KIND = ip_ ) :: error = 6

!  general output occurs on stream out (not yet used; SCS writes to stdout)

      INTEGER ( KIND = ip_ ) :: out = 6

!  the level of output required. <= 0 gives no output, >= 1 asks SCS to
!  report its progress

      INTEGER ( KIND = ip_ ) :: print_level = 0

!  the maximum number of iterations allowed

      INTEGER ( KIND = ip_ ) :: maxit = 100000

!  the number of previous iterates used for Anderson acceleration (0 = none)

      INTEGER ( KIND = ip_ ) :: acceleration_lookback = 10

!  the absolute, relative and infeasibility convergence tolerances

      REAL ( KIND = rp_ ) :: eps_abs = ten ** ( - 4 )
      REAL ( KIND = rp_ ) :: eps_rel = ten ** ( - 4 )
      REAL ( KIND = rp_ ) :: eps_infeas = ten ** ( - 7 )

!  the Douglas-Rachford relaxation parameter

      REAL ( KIND = rp_ ) :: alpha = 1.5_rp_

!  the primal constraint scaling factor

      REAL ( KIND = rp_ ) :: rho_x = ten ** ( - 6 )

!  the initial dual scaling factor

      REAL ( KIND = rp_ ) :: scale = 0.1_rp_

!  the maximum CPU time allowed (-ve means infinite)

      REAL ( KIND = rp_ ) :: cpu_time_limit = - one

!  any bound larger than infinity in modulus will be regarded as infinite

      REAL ( KIND = rp_ ) :: infinity = ten ** 19

!  should the data be rescaled heuristically before the solve?

      LOGICAL :: normalize = .TRUE.

!  should the dual scaling factor be updated adaptively?

      LOGICAL :: adaptive_scale = .TRUE.

!  should the values in prob%X be used as a warm start?

      LOGICAL :: warm_start = .FALSE.

!  if space_critical is true, every effort will be made to use as little
!  space as possible. This may result in longer computation time

      LOGICAL :: space_critical = .FALSE.

!  if deallocate_error_fatal is true, any array/pointer deallocation error
!  will terminate execution. Otherwise, computation will continue

      LOGICAL :: deallocate_error_fatal = .FALSE.
    END TYPE SCS_control_type

!  - - - - - - - - - - - - - - - - - - - - - - -
!   inform derived type with component defaults
!  - - - - - - - - - - - - - - - - - - - - - - -

    TYPE, PUBLIC :: SCS_inform_type

!  return status. See SCS_solve for details

      INTEGER ( KIND = ip_ ) :: status = GALAHAD_ok

!  the status of the last attempted allocation/deallocation

      INTEGER ( KIND = ip_ ) :: alloc_status = 0

!  the exit flag returned by SCS (see SCS_TYPES)

      INTEGER ( KIND = ip_ ) :: scs_status = 0

!  the number of iterations performed

      INTEGER ( KIND = ip_ ) :: iter = 0

!  the primal and dual objective function values

      REAL ( KIND = rp_ ) :: obj = zero
      REAL ( KIND = rp_ ) :: dobj = zero

!  the primal and dual residuals and the duality gap reported by SCS

      REAL ( KIND = rp_ ) :: primal_infeasibility = zero
      REAL ( KIND = rp_ ) :: dual_infeasibility = zero
      REAL ( KIND = rp_ ) :: duality_gap = zero

!  the name of the array for which an allocation/deallocation error occurred

      CHARACTER ( LEN = 80 ) :: bad_alloc = REPEAT( ' ', 80 )

!  the status string reported by SCS

      CHARACTER ( LEN = 80 ) :: status_msg = REPEAT( ' ', 80 )

!  further information reported by SCS

      TYPE ( ScsInfo ) :: scs_info
    END TYPE SCS_inform_type

!  - - - - - - - - - -
!   data derived type
!  - - - - - - - - - -

    TYPE, PUBLIC :: SCS_data_type
      TYPE ( C_PTR ) :: workspace = C_NULL_PTR
      TYPE ( ScsData ) :: d
      TYPE ( ScsCone ) :: cone
      TYPE ( ScsSettings ) :: stgs
      TYPE ( ScsSolution ) :: sol
      TYPE ( ScsMatrix ) :: A_mat, P_mat
      INTEGER ( KIND = ip_ ) :: n = 0, m = 0, m_scs = 0
      INTEGER ( KIND = ip_ ) :: z_cnt = 0, l_cnt = 0, n_box = 0
      INTEGER ( KIND = ip_ ) :: h_ne = 0, a_ne = 0

!  arrays passed to SCS (0-based compressed-sparse-column matrices P and A_s,
!  and the vectors b, c, the box bounds, and the solution x, y and s)

      INTEGER ( KIND = ipc_ ), ALLOCATABLE, DIMENSION( : ) :: P_p, P_i
      INTEGER ( KIND = ipc_ ), ALLOCATABLE, DIMENSION( : ) :: A_p, A_i
      REAL ( KIND = rpc_ ), ALLOCATABLE, DIMENSION( : ) :: P_x, A_x
      REAL ( KIND = rpc_ ), ALLOCATABLE, DIMENSION( : ) :: b_scs, c_scs
      REAL ( KIND = rpc_ ), ALLOCATABLE, DIMENSION( : ) :: bl_scs, bu_scs
      REAL ( KIND = rpc_ ), ALLOCATABLE, DIMENSION( : ) :: x_sol, y_sol, s_sol

!  the rows of A_s (0-based, -1 if none) associated with each constraint and
!  variable bound

      INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: c_eq_row
      INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: c_ub_row
      INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: c_lb_row
      INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: x_eq_row
      INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: x_box_row

!  workspace: H and A in coordinate form, and column counts and pointers

      INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: H_row, H_col
      INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: A_row, A_col
      REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: H_val, A_val
      INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: COUNT, PTR
    END TYPE SCS_data_type

  CONTAINS

!-*-*-*-*-*-*-   S C S _ I N I T I A L I Z E   S U B R O U T I N E  -*-*-*-*-*-

      SUBROUTINE SCS_initialize( data, control, inform )

!  Default control data for SCS. This routine should be called before
!  SCS_solve

!  Arguments:

!  data     private internal data
!  control  a structure containing control information. Components are
!           given in the type SCS_control_type above, with the SCS values
!           replacing those for the components shared with SCS
!  inform   a structure containing output information. status is
!           GALAHAD_unavailable_solver (-199) if SCS is not
!           installed, and
!           GALAHAD_ok otherwise

!  Dummy arguments

      TYPE ( SCS_data_type ), INTENT( INOUT ) :: data
      TYPE ( SCS_control_type ), INTENT( OUT ) :: control
      TYPE ( SCS_inform_type ), INTENT( OUT ) :: inform

!  Local variables

      TYPE ( ScsSettings ) :: default_stgs

!  release any workspace left from a previous solve

      IF ( C_ASSOCIATED( data%workspace ) ) THEN
        CALL SCS_c_finish( data%workspace )
        data%workspace = C_NULL_PTR
      END IF

!  if SCS is not installed (and the dummy SCS functions have been linked),
!  retain the defaults above

      IF ( .NOT. C_ASSOCIATED( SCS_c_version( ) ) ) THEN
        inform%status = GALAHAD_unavailable_solver ; RETURN
      END IF

!  use the SCS defaults

      CALL SCS_c_set_default_settings( default_stgs )
      control%maxit = INT( default_stgs%max_iters, KIND = ip_ )
      control%eps_abs = REAL( default_stgs%eps_abs, KIND = rp_ )
      control%eps_rel = REAL( default_stgs%eps_rel, KIND = rp_ )
      control%eps_infeas = REAL( default_stgs%eps_infeas, KIND = rp_ )
      control%alpha = REAL( default_stgs%alpha, KIND = rp_ )
      control%rho_x = REAL( default_stgs%rho_x, KIND = rp_ )
      control%scale = REAL( default_stgs%scale, KIND = rp_ )
      control%normalize = default_stgs%normalize /= 0
      control%adaptive_scale = default_stgs%adaptive_scale /= 0
      control%acceleration_lookback                                            &
        = INT( default_stgs%acceleration_lookback, KIND = ip_ )
      inform%status = GALAHAD_ok
      RETURN

!  End of subroutine SCS_initialize

      END SUBROUTINE SCS_initialize

!-*-*-*-*-*-*-*-*-   S C S _ S O L V E   S U B R O U T I N E  -*-*-*-*-*-*-*-

      SUBROUTINE SCS_solve( prob, data, control, inform )

!  Solve the quadratic program stored in prob using SCS

!  Arguments:

!  prob     the problem, stored as a QPT_problem_type. The components n, m,
!           G, f, X_l, X_u, C_l, C_u, X, H and A must be set (only general
!           Hessians, i.e., prob%Hessian_kind < 0, are supported). Only the
!           lower triangle of H is stored, and H must be positive
!           semi-definite. On exit, X holds the solution, and C, Y and Z
!           (if allocated) the constraint values, Lagrange multipliers and
!           dual variables
!  data     private internal data, which must not be altered between calls
!  control  a structure containing control information. See SCS_initialize
!  inform   a structure containing output information. On exit, status
!           has one of the values
!
!     0 (GALAHAD_ok) the solution has been found.
!     2 (GALAHAD_warning_inaccurate_solution) a solution has been found,
!       but SCS reports that it is inaccurate
!    -1 (GALAHAD_error_allocate) an allocation error occurred. See
!       alloc_status and bad_alloc
!    -2 (GALAHAD_error_deallocate) a deallocation error occurred.
!    -3 (GALAHAD_error_restrictions) n < 1, m < 0, an unsupported Hessian
!       kind, or SCS failed to initialize (the data may be invalid)
!    -5 (GALAHAD_error_primal_infeasible) the problem appears to be
!       infeasible
!    -7 (GALAHAD_error_unbounded) the problem appears to be unbounded
!   -16 (GALAHAD_error_ill_conditioned) SCS failed
!   -18 (GALAHAD_error_max_iterations) the iteration limit was reached
!   -90 (GALAHAD_error_unknown_storage) the storage scheme of H or A is
!       not recognised
!  -199 (GALAHAD_unavailable_solver) SCS is not installed (the dummy SCS
!       functions have been linked)
!
!           scs_status holds the exit flag from SCS

!  Dummy arguments

      TYPE ( QPT_problem_type ), INTENT( INOUT ) :: prob
      TYPE ( SCS_data_type ), TARGET, INTENT( INOUT ) :: data
      TYPE ( SCS_control_type ), INTENT( IN ) :: control
      TYPE ( SCS_inform_type ), INTENT( INOUT ) :: inform

!  Local variables

      INTEGER ( KIND = ip_ ) :: i, j, k, l, row, col, nnz_p, nnz_a
      INTEGER ( KIND = ipc_ ) :: warm_flag
      REAL ( KIND = rp_ ) :: scs_inf, val
      LOGICAL :: finite_l, finite_u
      CHARACTER ( LEN = 80 ) :: array_name

      inform%status = GALAHAD_ok ; inform%alloc_status = 0
      inform%bad_alloc = REPEAT( ' ', 80 )

!  release any workspace left from a previous solve

      IF ( C_ASSOCIATED( data%workspace ) ) THEN
        CALL SCS_c_finish( data%workspace )
        data%workspace = C_NULL_PTR
      END IF

!  check that SCS is installed

      IF ( .NOT. C_ASSOCIATED( SCS_c_version( ) ) ) THEN
        IF ( control%error > 0 .AND. control%print_level > 0 )                 &
          WRITE( control%error, "( ' SCS_solve: SCS is not installed' )" )
        inform%status = GALAHAD_unavailable_solver ; GO TO 900
      END IF

!  check that the problem makes sense

      IF ( prob%n < 1 .OR. prob%m < 0 .OR. prob%Hessian_kind >= 0 ) THEN
        inform%status = GALAHAD_error_restrictions ; GO TO 900
      END IF
      data%n = prob%n ; data%m = prob%m
      scs_inf = IEEE_VALUE( one, IEEE_POSITIVE_INF )

!  allocate the row maps

      array_name = 'scs: data%c_eq_row'
      CALL SPACE_resize_array( data%m, data%c_eq_row,                          &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

      array_name = 'scs: data%c_ub_row'
      CALL SPACE_resize_array( data%m, data%c_ub_row,                          &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

      array_name = 'scs: data%c_lb_row'
      CALL SPACE_resize_array( data%m, data%c_lb_row,                          &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

      array_name = 'scs: data%x_eq_row'
      CALL SPACE_resize_array( data%n, data%x_eq_row,                          &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

      array_name = 'scs: data%x_box_row'
      CALL SPACE_resize_array( data%n, data%x_box_row,                         &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

      data%c_eq_row = - 1 ; data%c_ub_row = - 1 ; data%c_lb_row = - 1
      data%x_eq_row = - 1 ; data%x_box_row = - 1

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
      data%z_cnt = row

!  (b) positive orthant: the finite bounds of the remaining constraints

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
      data%l_cnt = row - data%z_cnt

!  (c) box cone: the variables that have a finite bound. The first row of
!  the cone is for its scale t (= 1)

      data%n_box = 0
      DO j = 1, data%n
        IF ( data%x_eq_row( j ) < 0 .AND.                                      &
             ( prob%X_l( j ) > - control%infinity .OR.                         &
               prob%X_u( j ) < control%infinity ) )                            &
          data%n_box = data%n_box + 1
      END DO

      IF ( data%n_box > 0 ) THEN
        array_name = 'scs: data%bl_scs'
        CALL SPACE_resize_array( data%n_box, data%bl_scs,                      &
               inform%status, inform%alloc_status, array_name = array_name,    &
               deallocate_error_fatal = control%deallocate_error_fatal,        &
               exact_size = control%space_critical,                            &
               bad_alloc = inform%bad_alloc, out = control%error )
        IF ( inform%status /= GALAHAD_ok ) GO TO 900

        array_name = 'scs: data%bu_scs'
        CALL SPACE_resize_array( data%n_box, data%bu_scs,                      &
               inform%status, inform%alloc_status, array_name = array_name,    &
               deallocate_error_fatal = control%deallocate_error_fatal,        &
               exact_size = control%space_critical,                            &
               bad_alloc = inform%bad_alloc, out = control%error )
        IF ( inform%status /= GALAHAD_ok ) GO TO 900

        row = row + 1 ; k = 0
        DO j = 1, data%n
          finite_l = prob%X_l( j ) > - control%infinity
          finite_u = prob%X_u( j ) < control%infinity
          IF ( data%x_eq_row( j ) < 0 .AND. ( finite_l .OR. finite_u ) ) THEN
            k = k + 1
            data%x_box_row( j ) = row ; row = row + 1
            IF ( finite_l ) THEN
              data%bl_scs( k ) = prob%X_l( j )
            ELSE
              data%bl_scs( k ) = - scs_inf
            END IF
            IF ( finite_u ) THEN
              data%bu_scs( k ) = prob%X_u( j )
            ELSE
              data%bu_scs( k ) = scs_inf
            END IF
          END IF
        END DO
      END IF
      data%m_scs = row

!  assemble b and c

      array_name = 'scs: data%b_scs'
      CALL SPACE_resize_array( MAX( data%m_scs, 1_ip_ ), data%b_scs,           &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

      array_name = 'scs: data%c_scs'
      CALL SPACE_resize_array( data%n, data%c_scs,                             &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

      data%b_scs = 0.0_rpc_
      data%c_scs( : data%n ) = prob%G( : data%n )
      DO i = 1, data%m
        IF ( data%c_eq_row( i ) >= 0 )                                         &
          data%b_scs( data%c_eq_row( i ) + 1 ) = prob%C_l( i )
        IF ( data%c_ub_row( i ) >= 0 )                                         &
          data%b_scs( data%c_ub_row( i ) + 1 ) = prob%C_u( i )
        IF ( data%c_lb_row( i ) >= 0 )                                         &
          data%b_scs( data%c_lb_row( i ) + 1 ) = - prob%C_l( i )
      END DO
      DO j = 1, data%n
        IF ( data%x_eq_row( j ) >= 0 )                                         &
          data%b_scs( data%x_eq_row( j ) + 1 ) = prob%X_l( j )
      END DO
      IF ( data%n_box > 0 ) data%b_scs( data%z_cnt + data%l_cnt + 1 ) = 1.0_rpc_

!  workspace for column counts and pointers

      array_name = 'scs: data%COUNT'
      CALL SPACE_resize_array( data%n, data%COUNT,                             &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

      array_name = 'scs: data%PTR'
      CALL SPACE_resize_array( data%n, data%PTR,                               &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

!  build the upper triangle of P = H in 0-based CSC form. As H is stored by
!  its lower triangle, the entry (i,j), i >= j, is stored in column i

      CALL SCS_coordinate_form( data%n, data%n, prob%H, .TRUE., data%h_ne,     &
                                data%H_row, data%H_col, data%H_val,            &
                                'H', control, inform )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

      data%COUNT = 0
      DO l = 1, data%h_ne
        col = MAX( data%H_row( l ), data%H_col( l ) )
        data%COUNT( col ) = data%COUNT( col ) + 1
      END DO
      nnz_p = SUM( data%COUNT )

      array_name = 'scs: data%P_p'
      CALL SPACE_resize_array( data%n + 1, data%P_p,                           &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

      array_name = 'scs: data%P_i'
      CALL SPACE_resize_array( MAX( nnz_p, 1_ip_ ), data%P_i,                  &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

      array_name = 'scs: data%P_x'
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
      data%PTR( : data%n ) = data%P_p( : data%n ) + 1
      DO l = 1, data%h_ne
        row = MIN( data%H_row( l ), data%H_col( l ) )
        col = MAX( data%H_row( l ), data%H_col( l ) )
        k = data%PTR( col )
        data%P_i( k ) = row - 1 ; data%P_x( k ) = data%H_val( l )
        data%PTR( col ) = k + 1
      END DO
      CALL SCS_sort_and_merge_csc( data%n, data%P_p, data%P_i, data%P_x )
      nnz_p = data%P_p( data%n + 1 )

!  build A_s in 0-based CSC form

      CALL SCS_coordinate_form( data%m, data%n, prob%A, .FALSE., data%a_ne,    &
                                data%A_row, data%A_col, data%A_val,            &
                                'A', control, inform )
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
        IF ( data%x_box_row( j ) >= 0 ) data%COUNT( j ) = data%COUNT( j ) + 1
      END DO
      nnz_a = SUM( data%COUNT )

      array_name = 'scs: data%A_p'
      CALL SPACE_resize_array( data%n + 1, data%A_p,                           &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

      array_name = 'scs: data%A_i'
      CALL SPACE_resize_array( MAX( nnz_a, 1_ip_ ), data%A_i,                  &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

      array_name = 'scs: data%A_x'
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
      data%PTR( : data%n ) = data%A_p( : data%n ) + 1
      DO l = 1, data%a_ne
        i = data%A_row( l ) ; j = data%A_col( l ) ; val = data%A_val( l )
        IF ( data%c_eq_row( i ) >= 0 )                                         &
          CALL SCS_add_entry( j, data%c_eq_row( i ), val )
        IF ( data%c_ub_row( i ) >= 0 )                                         &
          CALL SCS_add_entry( j, data%c_ub_row( i ), val )
        IF ( data%c_lb_row( i ) >= 0 )                                         &
          CALL SCS_add_entry( j, data%c_lb_row( i ), - val )
      END DO

!  fixed variables give rows x_j = x_l_j, and the box rows s_j = x_j

      DO j = 1, data%n
        IF ( data%x_eq_row( j ) >= 0 )                                         &
          CALL SCS_add_entry( j, data%x_eq_row( j ), one )
        IF ( data%x_box_row( j ) >= 0 )                                        &
          CALL SCS_add_entry( j, data%x_box_row( j ), - one )
      END DO
      CALL SCS_sort_and_merge_csc( data%n, data%A_p, data%A_i, data%A_x )

!  set up the SCS structures. P is passed as C_NULL_PTR if it is zero

      data%P_mat = ScsMatrix( x = C_LOC( data%P_x ), i = C_LOC( data%P_i ),    &
                              p = C_LOC( data%P_p ),                           &
                              m = INT( data%n, KIND = ipc_ ),                  &
                              n = INT( data%n, KIND = ipc_ ) )
      data%A_mat = ScsMatrix( x = C_LOC( data%A_x ), i = C_LOC( data%A_i ),    &
                              p = C_LOC( data%A_p ),                           &
                              m = INT( data%m_scs, KIND = ipc_ ),              &
                              n = INT( data%n, KIND = ipc_ ) )
      data%d%m = INT( data%m_scs, KIND = ipc_ )
      data%d%n = INT( data%n, KIND = ipc_ )
      data%d%A = C_LOC( data%A_mat )
      IF ( nnz_p > 0 ) THEN
        data%d%P = C_LOC( data%P_mat )
      ELSE
        data%d%P = C_NULL_PTR
      END IF
      data%d%b = C_LOC( data%b_scs )
      data%d%c = C_LOC( data%c_scs )

      data%cone%z = INT( data%z_cnt, KIND = ipc_ )
      data%cone%l = INT( data%l_cnt, KIND = ipc_ )
      IF ( data%n_box > 0 ) THEN
        data%cone%bu = C_LOC( data%bu_scs )
        data%cone%bl = C_LOC( data%bl_scs )
        data%cone%bsize = INT( data%n_box + 1, KIND = ipc_ )
      ELSE
        data%cone%bu = C_NULL_PTR ; data%cone%bl = C_NULL_PTR
        data%cone%bsize = 0
      END IF
      data%cone%q = C_NULL_PTR ; data%cone%qsize = 0
      data%cone%s = C_NULL_PTR ; data%cone%ssize = 0
      data%cone%cs = C_NULL_PTR ; data%cone%cssize = 0
      data%cone%ep = 0 ; data%cone%ed = 0
      data%cone%p = C_NULL_PTR ; data%cone%psize = 0

!  transfer the control parameters

      CALL SCS_c_set_default_settings( data%stgs )
      data%stgs%max_iters = INT( control%maxit, KIND = ipc_ )
      data%stgs%eps_abs = REAL( control%eps_abs, KIND = rpc_ )
      data%stgs%eps_rel = REAL( control%eps_rel, KIND = rpc_ )
      data%stgs%eps_infeas = REAL( control%eps_infeas, KIND = rpc_ )
      data%stgs%alpha = REAL( control%alpha, KIND = rpc_ )
      data%stgs%rho_x = REAL( control%rho_x, KIND = rpc_ )
      data%stgs%scale = REAL( control%scale, KIND = rpc_ )
      data%stgs%normalize = MERGE( 1_ipc_, 0_ipc_, control%normalize )
      data%stgs%adaptive_scale                                                 &
        = MERGE( 1_ipc_, 0_ipc_, control%adaptive_scale )
      data%stgs%warm_start = MERGE( 1_ipc_, 0_ipc_, control%warm_start )
      data%stgs%verbose = MERGE( 1_ipc_, 0_ipc_, control%print_level > 0 )
      data%stgs%acceleration_lookback                                          &
        = INT( control%acceleration_lookback, KIND = ipc_ )
      IF ( control%cpu_time_limit > zero )                                     &
        data%stgs%time_limit_secs = REAL( control%cpu_time_limit, KIND = rpc_ )

!  space for the solution

      array_name = 'scs: data%x_sol'
      CALL SPACE_resize_array( data%n, data%x_sol,                             &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

      array_name = 'scs: data%y_sol'
      CALL SPACE_resize_array( MAX( data%m_scs, 1_ip_ ), data%y_sol,           &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

      array_name = 'scs: data%s_sol'
      CALL SPACE_resize_array( MAX( data%m_scs, 1_ip_ ), data%s_sol,           &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

!  only x is available for a warm start; y and s start from zero

      data%x_sol = 0.0_rpc_ ; data%y_sol = 0.0_rpc_ ; data%s_sol = 0.0_rpc_
      IF ( control%warm_start .AND. ALLOCATED( prob%X ) )                      &
        data%x_sol( : data%n ) = prob%X( : data%n )
      data%sol = ScsSolution( x = C_LOC( data%x_sol ), y = C_LOC( data%y_sol ),&
                              s = C_LOC( data%s_sol ) )

!  initialize and solve

      data%workspace = SCS_c_init( data%d, data%cone, data%stgs )
      IF ( .NOT. C_ASSOCIATED( data%workspace ) ) THEN
        IF ( control%error > 0 .AND. control%print_level > 0 )                 &
          WRITE( control%error, "( ' SCS_solve: scs_init failed' )" )
        inform%status = GALAHAD_error_restrictions ; GO TO 900
      END IF

      warm_flag = MERGE( 1_ipc_, 0_ipc_, control%warm_start )
      inform%scs_status                                                        &
        = INT( SCS_c_solve( data%workspace, data%sol, inform%scs_info,         &
                            warm_flag ), KIND = ip_ )

!  record the solution, constraint values, multipliers and dual variables.
!  SCS's dual satisfies P x + c + A_s^T y_s = 0, while GALAHAD's satisfies
!  H x + g = A^T y + z

      prob%X( : data%n ) = data%x_sol( : data%n )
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
          IF ( data%c_eq_row( i ) >= 0 )                                       &
            prob%Y( i ) = - data%y_sol( data%c_eq_row( i ) + 1 )
          IF ( data%c_ub_row( i ) >= 0 )                                       &
            prob%Y( i ) = prob%Y( i ) - data%y_sol( data%c_ub_row( i ) + 1 )
          IF ( data%c_lb_row( i ) >= 0 )                                       &
            prob%Y( i ) = prob%Y( i ) + data%y_sol( data%c_lb_row( i ) + 1 )
        END DO
      END IF

!  the row of A_s for x_j fixed is e_j^T, and that for x_j in the box is
!  - e_j^T

      IF ( ALLOCATED( prob%Z ) ) THEN
        prob%Z( : data%n ) = zero
        DO j = 1, data%n
          IF ( data%x_eq_row( j ) >= 0 )                                       &
            prob%Z( j ) = - data%y_sol( data%x_eq_row( j ) + 1 )
          IF ( data%x_box_row( j ) >= 0 )                                      &
            prob%Z( j ) = data%y_sol( data%x_box_row( j ) + 1 )
        END DO
      END IF

!  record the remaining information

      inform%iter = INT( inform%scs_info%iter, KIND = ip_ )
      inform%obj = REAL( inform%scs_info%pobj, KIND = rp_ ) + prob%f
      inform%dobj = REAL( inform%scs_info%dobj, KIND = rp_ ) + prob%f
      inform%primal_infeasibility = REAL( inform%scs_info%res_pri, KIND = rp_ )
      inform%dual_infeasibility = REAL( inform%scs_info%res_dual, KIND = rp_ )
      inform%duality_gap = REAL( inform%scs_info%gap, KIND = rp_ )
      inform%status_msg = REPEAT( ' ', 80 )
      DO k = 1, MIN( LEN( inform%status_msg ),                                 &
                     SIZE( inform%scs_info%status ) )
        IF ( inform%scs_info%status( k ) == C_NULL_CHAR ) EXIT
        inform%status_msg( k : k ) = inform%scs_info%status( k )
      END DO

      SELECT CASE ( inform%scs_status )
      CASE ( SCS_SOLVED )
        inform%status = GALAHAD_ok
      CASE ( SCS_INFEASIBLE, SCS_INFEASIBLE_INACCURATE )
        inform%status = GALAHAD_error_primal_infeasible
      CASE ( SCS_UNBOUNDED, SCS_UNBOUNDED_INACCURATE )
        inform%status = GALAHAD_error_unbounded
      CASE ( SCS_UNFINISHED )
        inform%status = GALAHAD_error_max_iterations
      CASE ( SCS_SOLVED_INACCURATE )
        inform%status = GALAHAD_warning_inaccurate_solution
      CASE DEFAULT
        inform%status = GALAHAD_error_ill_conditioned
      END SELECT

  900 CONTINUE
      RETURN

!  internal procedure

      CONTAINS

!-*-*-*-*-*-*-   S C S _ A D D _ E N T R Y   S U B R O U T I N E  -*-*-*-*-*-*-

        SUBROUTINE SCS_add_entry( j, row, val )

!  add the entry val in (0-based) row row of column j of A_s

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

!  End of subroutine SCS_add_entry

        END SUBROUTINE SCS_add_entry

!  End of subroutine SCS_solve

      END SUBROUTINE SCS_solve

!-*-*-*-   S C S _ C O O R D I N A T E _ F O R M   S U B R O U T I N E  -*-*-*-

      SUBROUTINE SCS_coordinate_form( m, n, MAT, symmetric, ne, ROW, COL,      &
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
      TYPE ( SCS_control_type ), INTENT( IN ) :: control
      TYPE ( SCS_inform_type ), INTENT( INOUT ) :: inform

!  Local variables

      INTEGER ( KIND = ip_ ) :: i, j, l
      CHARACTER ( LEN = 80 ) :: array_name
      CHARACTER ( LEN = 30 ) :: storage

!  find the storage scheme

      IF ( .NOT. ALLOCATED( MAT%type ) ) THEN
        IF ( control%error > 0 .AND. control%print_level > 0 )                 &
          WRITE( control%error, "( ' SCS_solve: the storage type of ', A,      &
         &  ' is not set' )" ) name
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
          WRITE( control%error, "( ' SCS_solve: the storage type ', A,         &
         &  ' of ', A, ' is not supported' )" ) TRIM( storage ), name
        inform%status = GALAHAD_error_unknown_storage ; RETURN
      END SELECT

!  allocate space

      array_name = 'scs: data%' // name // '_row'
      CALL SPACE_resize_array( MAX( ne, 1_ip_ ), ROW,                          &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      array_name = 'scs: data%' // name // '_col'
      CALL SPACE_resize_array( MAX( ne, 1_ip_ ), COL,                          &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) RETURN

      array_name = 'scs: data%' // name // '_val'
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

!  End of subroutine SCS_coordinate_form

      END SUBROUTINE SCS_coordinate_form

!-*-   S C S _ S O R T _ A N D _ M E R G E _ C S C   S U B R O U T I N E  -*-

      SUBROUTINE SCS_sort_and_merge_csc( n, PTR, ROW, VAL )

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
        k_start = k_end + 1 ; k_end = PTR( j + 1 )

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

!  End of subroutine SCS_sort_and_merge_csc

      END SUBROUTINE SCS_sort_and_merge_csc

!-*-*-*-*-*-*-   S C S _ T E R M I N A T E   S U B R O U T I N E  -*-*-*-*-*-*-

      SUBROUTINE SCS_terminate( data, control, inform )

!  Deallocate all internal private storage

!  Arguments: see SCS_initialize and SCS_solve

!  Dummy arguments

      TYPE ( SCS_data_type ), INTENT( INOUT ) :: data
      TYPE ( SCS_control_type ), INTENT( IN ) :: control
      TYPE ( SCS_inform_type ), INTENT( INOUT ) :: inform

!  Local variables

      CHARACTER ( LEN = 80 ) :: array_name

      inform%status = GALAHAD_ok

!  release the SCS workspace

      IF ( C_ASSOCIATED( data%workspace ) ) THEN
        CALL SCS_c_finish( data%workspace )
        data%workspace = C_NULL_PTR
      END IF

!  deallocate all allocated arrays

      array_name = 'scs: data%P_p'
      CALL SPACE_dealloc_array( data%P_p,                                      &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'scs: data%P_i'
      CALL SPACE_dealloc_array( data%P_i,                                      &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'scs: data%P_x'
      CALL SPACE_dealloc_array( data%P_x,                                      &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'scs: data%A_p'
      CALL SPACE_dealloc_array( data%A_p,                                      &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'scs: data%A_i'
      CALL SPACE_dealloc_array( data%A_i,                                      &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'scs: data%A_x'
      CALL SPACE_dealloc_array( data%A_x,                                      &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'scs: data%b_scs'
      CALL SPACE_dealloc_array( data%b_scs,                                    &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'scs: data%c_scs'
      CALL SPACE_dealloc_array( data%c_scs,                                    &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'scs: data%bl_scs'
      CALL SPACE_dealloc_array( data%bl_scs,                                   &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'scs: data%bu_scs'
      CALL SPACE_dealloc_array( data%bu_scs,                                   &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'scs: data%x_sol'
      CALL SPACE_dealloc_array( data%x_sol,                                    &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'scs: data%y_sol'
      CALL SPACE_dealloc_array( data%y_sol,                                    &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'scs: data%s_sol'
      CALL SPACE_dealloc_array( data%s_sol,                                    &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'scs: data%c_eq_row'
      CALL SPACE_dealloc_array( data%c_eq_row,                                 &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'scs: data%c_ub_row'
      CALL SPACE_dealloc_array( data%c_ub_row,                                 &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'scs: data%c_lb_row'
      CALL SPACE_dealloc_array( data%c_lb_row,                                 &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'scs: data%x_eq_row'
      CALL SPACE_dealloc_array( data%x_eq_row,                                 &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'scs: data%x_box_row'
      CALL SPACE_dealloc_array( data%x_box_row,                                &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'scs: data%H_row'
      CALL SPACE_dealloc_array( data%H_row,                                    &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'scs: data%H_col'
      CALL SPACE_dealloc_array( data%H_col,                                    &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'scs: data%H_val'
      CALL SPACE_dealloc_array( data%H_val,                                    &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'scs: data%A_row'
      CALL SPACE_dealloc_array( data%A_row,                                    &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'scs: data%A_col'
      CALL SPACE_dealloc_array( data%A_col,                                    &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'scs: data%A_val'
      CALL SPACE_dealloc_array( data%A_val,                                    &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'scs: data%COUNT'
      CALL SPACE_dealloc_array( data%COUNT,                                    &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'scs: data%PTR'
      CALL SPACE_dealloc_array( data%PTR,                                      &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      RETURN

!  End of subroutine SCS_terminate

      END SUBROUTINE SCS_terminate

!  End of module GALAHAD_QPT_SCS

  END MODULE GALAHAD_QPT_SCS_precision
