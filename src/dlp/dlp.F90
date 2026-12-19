! THIS VERSION: GALAHAD 5.6 - 2026-12-19 AT 14:34 GMT.
! SPDX-License-Identifier: BSD-3-Clause

#include "galahad_modules.h"

!-*-*-*-*-*-*-*-*-*-  G A L A H A D _ D L P    M O D U L E  -*-*-*-*-*-*-*-*-

!  Copyright reserved, Gould/Orban/Toint, for GALAHAD productions
!  Principal author: Nick Gould

!  History -
!   originally released with GALAHAD Version 2.6. January 30th 2015

!  For full documentation, see
!   http://galahad.rl.ac.uk/galahad-www/specs.html

    MODULE GALAHAD_DLP_precision

!      ------------------------------------------------------
!     |                                                      |
!     | Minimize the linear objective function               |
!     |                                                      |
!     |                    g^T x + f                         |
!     |                                                      |
!     | subject to the linear constraints and bounds         |
!     |                                                      |
!     |                 c_l <= A x <= c_u                    |
!     |                 x_l <=  x <= x_u                     |
!     |                                                      |
!     | using a dual gradient-projection method              |
!     |                                                      |
!     | Optionally, minimize instead the penalty function    |
!     |                                                      |
!     |   g^T x + rho || min( A x - c_l, c_u - A x, 0 )||_1  |
!     |                                                      |
!     | subject to the bound constraints x_l <= x <= x_u     |
!     |                                                      |
!      ------------------------------------------------------

      USE GALAHAD_KINDS_precision
!$    USE omp_lib
      USE GALAHAD_CLOCK
      USE GALAHAD_SYMBOLS
      USE GALAHAD_STRING, ONLY: STRING_pleural, STRING_verb_pleural,           &
                                       STRING_ies, STRING_are, STRING_ordinal, &
                                       STRING_their, STRING_integer_6,  &
                                       STRING_upper_case
      USE GALAHAD_SPACE_precision
      USE GALAHAD_SMT_precision
      USE GALAHAD_QPT_precision
      USE GALAHAD_SPECFILE_precision
      USE GALAHAD_QPP_precision, DLP_dims_type => QPT_dimensions_type
      USE GALAHAD_QPD_precision, DLP_data_type => QPD_data_type,               &
                                 DLP_AX => QPD_AX, DLP_HX => QPD_HX,           &
                                 DLP_abs_AX => QPD_abs_AX,                     &
                                 DLP_abs_HX => QPD_abs_HX
      USE GALAHAD_SORT_precision, ONLY: SORT_inverse_permute
      USE GALAHAD_FDC_precision
      USE GALAHAD_SLS_precision
      USE GALAHAD_SCU_precision
      USE GALAHAD_SBLS_precision
      USE GALAHAD_GLTR_precision
      USE GALAHAD_NORMS_precision, ONLY: TWO_norm
      USE GALAHAD_CQP_precision, ONLY: CQP_control_type, CQP_inform_type,      &
                                       CQP_pounce_multipliers,                 &
                                       CQP_pounce_terminate
      USE GALAHAD_DQP_precision, DLP_control_type => DQP_control_type,         &
                                 DLP_time_type => DQP_time_type,               &
                                 DLP_inform_type => DQP_inform_type
      IMPLICIT NONE

      PRIVATE
      PUBLIC :: DLP_initialize, DLP_read_specfile, DLP_solve,                  &
                DLP_next_perturbation, DLP_pounce, DLP_pounce_terminate,       &
                DLP_terminate, DLP_full_initialize, DLP_full_terminate,        &
                DLP_import, DLP_reset_control, DLP_solve_lp, DLP_information,  &
                QPT_problem_type,                                              &
                SMT_type, SMT_put, SMT_get, DLP_Ax, DLP_data_type,             &
                DLP_dims_type, DLP_control_type, DLP_time_type, DLP_inform_type

!----------------------
!   I n t e r f a c e s
!----------------------

     INTERFACE DLP_initialize
       MODULE PROCEDURE DLP_initialize, DLP_full_initialize
     END INTERFACE DLP_initialize

     INTERFACE DLP_terminate
       MODULE PROCEDURE DLP_terminate, DLP_full_terminate
     END INTERFACE DLP_terminate

!----------------------
!   P a r a m e t e r s
!----------------------

      REAL ( KIND = rp_ ), PARAMETER :: zero = 0.0_rp_
      REAL ( KIND = rp_ ), PARAMETER :: half = 0.5_rp_
      REAL ( KIND = rp_ ), PARAMETER :: one = 1.0_rp_
      REAL ( KIND = rp_ ), PARAMETER :: two = 2.0_rp_
      REAL ( KIND = rp_ ), PARAMETER :: ten = 10.0_rp_
      REAL ( KIND = rp_ ), PARAMETER :: thousand = 1000.0_rp_
      REAL ( KIND = rp_ ), PARAMETER :: infinity = HUGE( one )
      REAL ( KIND = rp_ ), PARAMETER :: epsmch = EPSILON( one )
      REAL ( KIND = rp_ ), PARAMETER :: teneps = ten * epsmch
      REAL ( KIND = rp_ ), PARAMETER :: relative_pivot_default = 0.01_rp_
      REAL ( KIND = rp_ ), PARAMETER :: gzero = ten ** ( - 10 )
      REAL ( KIND = rp_ ), PARAMETER :: hzero = ten ** ( - 10 )

!  the extrapolated solution is accepted if it remains valid for all
!  perturbations larger than accept_rel_tol times the current one

      REAL ( KIND = rp_ ), PARAMETER :: accept_rel_tol = epsmch ** 0.5_rp_

!  a component of x or Ax is regarded as unchanged along the extrapolation
!  if it changes by at most a tolerance skip_tol. The computed change in a
!  component that is actually unchanged is of the order of the residual
!  r_a of the active constraints and bounds at the current point, while
!  the genuine changes are usually much larger. Except in single precision,
!  skip_tol is therefore the larger of skip_rel_tol relative to the size of
!  the component and skip_kappa times r_a, but at most skip_cap relative to
!  the size of the component. In single precision, the two cannot be
!  separated reliably, and skip_tol is 1000 EPSILON

#ifndef REAL_32
      REAL ( KIND = rp_ ), PARAMETER :: skip_rel_tol = epsmch ** 0.75_rp_
      REAL ( KIND = rp_ ), PARAMETER :: skip_cap = epsmch ** 0.5_rp_
      REAL ( KIND = rp_ ), PARAMETER :: skip_kappa = 100.0_rp_
#endif

!  the trust-region radius for the subspace step; any finite value is
!  allowed by the theory, and it is smaller in single precision to limit the
!  size of the quantities computed within it

#ifdef REAL_32
      REAL ( KIND = rp_ ), PARAMETER :: big_radius = ten ** 4
#else
      REAL ( KIND = rp_ ), PARAMETER :: big_radius = ten ** 10
#endif
      REAL ( KIND = rp_ ), PARAMETER :: alpha_search = one
      REAL ( KIND = rp_ ), PARAMETER :: beta_search = half
      REAL ( KIND = rp_ ), PARAMETER :: mu_search = 0.1_rp_
      REAL ( KIND = rp_ ), PARAMETER :: obj_unbounded = - epsmch ** ( - 2 )

!-------------------------------------------------
!  D e r i v e d   t y p e   d e f i n i t i o n s
!-------------------------------------------------

!  workspace for DLP_pounce. This is held in the component dlp_pounce (of
!  CLASS(*), as QPD lies below DLP) of the data structure, rather than as
!  local variables, so that the large SLS and CQP structures are not put on
!  the stack. cqp_pounce is the workspace for CQP_pounce_multipliers

      TYPE, PUBLIC :: DLP_pounce_data_type
        TYPE ( SMT_type ) :: K_pounce
        TYPE ( SLS_data_type ) :: sls_data
        TYPE ( SLS_control_type ) :: sls_control
        TYPE ( SLS_inform_type ) :: sls_inform
        TYPE ( CQP_control_type ) :: cqp_control
        TYPE ( CQP_inform_type ) :: cqp_inform
        CLASS ( * ), ALLOCATABLE :: cqp_pounce
      END TYPE DLP_pounce_data_type

!  - - - - - - - - - - - -
!   full_data derived type
!  - - - - - - - - - - - -

      TYPE, PUBLIC :: DLP_full_data_type
        LOGICAL :: f_indexing = .TRUE.
        TYPE ( DLP_data_type ) :: DLP_data
        TYPE ( DLP_control_type ) :: DLP_control
        TYPE ( DLP_inform_type ) :: DLP_inform
        TYPE ( QPT_problem_type ) :: prob
      END TYPE DLP_full_data_type

    CONTAINS

!-*-*-*-*-*-   D L P _ I N I T I A L I Z E   S U B R O U T I N E   -*-*-*-*-*

      SUBROUTINE DLP_initialize( data, control, inform )

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-
!
!  Default control data for DLP. This routine should be called before
!  DLP_solve
!
!  ---------------------------------------------------------------------------
!
!  Arguments:
!
!  data     private internal data
!  control  a structure containing control information. See preamble for
!           DQP, except that the default primal accuracies stop_abs_p and
!           stop_rel_p are EPSILON^0.5 rather than EPSILON^0.33
!  inform   a structure containing output information. See preamble for DQP
!
! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Dummy arguments

      TYPE ( DLP_data_type ), INTENT( INOUT ) :: data
      TYPE ( DLP_control_type ), INTENT( OUT ) :: control
      TYPE ( DLP_inform_type ), INTENT( OUT ) :: inform

      CALL DQP_initialize( data, control, inform )

!  the solutions of the perturbed problems must be more accurate than DQP's
!  default EPSILON^0.33 if their active sets are to identify that of the
!  linear program reliably in single precision, so tighten the primal
!  accuracies (the only ones used by DQP's stopping rule)

      control%stop_abs_p = epsmch ** 0.5_rp_
      control%stop_rel_p = epsmch ** 0.5_rp_

!  use names for the SIF and QPLIB files that identify DLP

      control%sif_file_name = 'DLPPROB.SIF'
      control%qplib_file_name = 'DLPPROB.qplib'
      RETURN

!  End of DLP_initialize

      END SUBROUTINE DLP_initialize

!- G A L A H A D -  D L P _ F U L L _ I N I T I A L I Z E  S U B R O U T I N E -

     SUBROUTINE DLP_full_initialize( data, control, inform )

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!   Provide default values for DLP controls

!   Arguments:

!   data     private internal data
!   control  a structure containing control information. See preamble
!   inform   a structure containing output information. See preamble

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( DLP_full_data_type ), INTENT( INOUT ) :: data
     TYPE ( DLP_control_type ), INTENT( OUT ) :: control
     TYPE ( DLP_inform_type ), INTENT( OUT ) :: inform

     CALL DLP_initialize( data%dlp_data, control, inform )

     RETURN

!  End of subroutine DLP_full_initialize

     END SUBROUTINE DLP_full_initialize

!-*-*-*-*-   D L P _ R E A D _ S P E C F I L E  S U B R O U T I N E   -*-*-*-

      SUBROUTINE DLP_read_specfile( control, device, alt_specname )

!  Reads the content of a specification file, and performs the assignment of
!  values associated with given keywords to the corresponding control parameters

!  The default values as given by DLP_initialize could (roughly)
!  have been set as:

! BEGIN DLP SPECIFICATIONS (DEFAULT)
!  error-printout-device                             6
!  printout-device                                   6
!  print-level                                       0
!  start-print                                       -1
!  stop-print                                        -1
!  iterations-between-printing                       1
!  maximum-number-of-iterations                      1000
!  maximum-dimension-of-schur-complement             100
!  cauchy-only-until-change-level                    -1
!  maximum-number-of-steps-per-arc-search            -1
!  maximum-number-of-cg-iterations-per-iteration     1000
!  explore-optimal-subspace                          0
!  restore-problem-on-output                         2
!  dual-starting-point                               0
!  sif-file-device                                   52
!  qplib-file-device                                 53
!  penalty-weight                                    0.0D+0
!  infinity-value                                    1.0D+19
!  absolute-primal-accuracy                          1.5D-8
!  relative-primal-accuracy                          1.5D-8
!  absolute-dual-accuracy                            6.8D-6
!  relative-dual-accuracy                            6.8D-6
!  absolute-complementary-slackness-accuracy         6.8D-6
!  relative-complementary-slackness-accuracy         6.8D-6
!  initial-perturbation                              0.1
!  perturbation-reduction-factor                     0.1
!  final-perturbation                                1.0D-6
!  cg-relative-accuracy-required                     0.01
!  cg-absolute-accuracy-required                     2.2D-16
!  cg-zero-curvature-threshold                       2.2D-15
!  maximum-growth-before-refactorization             1.0D+7
!  identical-bounds-tolerance                        2.2D-16
!  maximum-cpu-time-limit                            -1.0
!  maximum-clock-time-limit                          -1.0
!  remove-linear-dependencies                        T
!  treat-zero-bounds-as-general                      F
!  direct-solution-of-subspace-problem               F
!  alternate-solution-of-subspace-problem            F
!  perform-exact-arc-search                          T
!  perform-subspace-arc-search                       T
!  space-critical                                    F
!  deallocate-error-fatal                            F
!  symmetric-linear-equation-solver                  slblt
!  definite-linear-equation-solver                   slblt
!  unsymmetric-linear-equation-solver                gls
!  generate-sif-file                                 F
!  generate-qplib-file                               F
!  sif-file-name                                     DLPPROB.SIF
!  qplib-file-name                                   DLPPROB.qplib
!  output-line-prefix                                ""
! END DLP SPECIFICATIONS (DEFAULT)

!  Dummy arguments

      TYPE ( DLP_control_type ), INTENT( INOUT ) :: control
      INTEGER ( KIND = ip_ ), INTENT( IN ) :: device
      CHARACTER( LEN = * ), OPTIONAL :: alt_specname

!  Programming: Nick Gould and Ph. Toint, January 2002.

!  Local variables

      CHARACTER( LEN = 3 ), PARAMETER :: specname = 'DLP'

      IF ( PRESENT( alt_specname ) ) THEN
        CALL DQP_read_specfile( control, device,                               &
                                alt_specname = TRIM( alt_specname ) )
      ELSE
        CALL DQP_read_specfile( control, device, main_specname = specname )
      END IF

      RETURN

      END SUBROUTINE DLP_read_specfile

!-*-*-*-*-*-*-*-*-*-   D L P _ S O L V E  S U B R O U T I N E   -*-*-*-*-*-*-*

      SUBROUTINE DLP_solve( prob, data, control, inform, C_stat, X_stat )

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-
!
!  Minimize the linear objective
!
!                      g^T x + f
!
!  where
!
!             (c_l)_i <= (Ax)_i <= (c_u)_i , i = 1, .... , m,
!
!  and        (x_l)_i <=   x_i  <= (x_u)_i , i = 1, .... , n,
!
!  where x is a vector of n components ( x_1, .... , x_n ),
!  A is an m by n matrix, and any of the bounds (c_l)_i, (c_u)_i
!  (x_l)_i, (x_u)_i may be infinite, using a dual gradient-projection
!  method. The subroutine is particularly appropriate when A is sparse.
!
!  Optionally, minimize instead the penalty function
!
!    g^T x + f + rho || min( A x - c_l, c_u - A x, 0 )||_1
!
!  subject to the bound constraints x_l <= x <= x_u
!
! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-
!
!  Arguments:
!
!  prob is a structure of type QPT_problem_type, whose components hold
!   information about the problem on input, and its solution on output.
!   The following components must be set:
!
!   %new_problem_structure is a LOGICAL variable, which must be set to
!    .TRUE. by the user if this is the first problem with this "structure"
!    to be solved since the last call to DLP_initialize, and .FALSE. if
!    a previous call to a problem with the same "structure" (but different
!    numerical data) was made.
!
!   %n is an INTEGER variable, which must be set by the user to the
!    number of optimization parameters, n.  RESTRICTION: %n >= 1
!
!   %m is an INTEGER variable, which must be set by the user to the
!    number of general linear constraints, m. RESTRICTION: %m >= 0
!
!   %gradient_kind is an INTEGER variable which defines the type of linear
!    term of the objective function to be used. Possible values are
!
!     0  the linear term g will be zero, and the analytic centre of the
!        feasible region will be found. %G (see below) need not be set
!
!     1  each component of the linear terms g will be one.
!        %G (see below) need not be set
!
!     any other value - the gradients will be those given by %G (see below)
!
!   %G is a REAL array, which need only be set if %gradient_kind is not 0
!    or 1. If this is so, it must be of length at least %n, and contain the
!    linear terms g for the objective function.
!
!   %f is a REAL variable, which must be set by the user to the value of
!    the constant term f in the objective function. On exit, it may have
!    been changed to reflect variables which have been fixed.
!
!   %A is a structure of type SMT_type used to hold the matrix A.
!    Three storage formats are permitted:
!
!    i) sparse, co-ordinate
!
!       In this case, the following must be set:
!
!       A%type( 1 : 10 ) = TRANSFER( 'COORDINATE', A%type )
!       A%val( : )   the values of the components of A
!       A%row( : )   the row indices of the components of A
!       A%col( : )   the column indices of the components of A
!       A%ne         the number of nonzeros used to store A
!
!    ii) sparse, by rows
!
!       In this case, the following must be set:
!
!       A%type( 1 : 14 ) = TRANSFER( 'SPARSE_BY_ROWS', A%type )
!       A%val( : )   the values of the components of A, stored row by row
!       A%col( : )   the column indices of the components of A
!       A%ptr( : )   pointers to the start of each row, and past the end of
!                    the last row
!
!    iii) dense, by rows
!
!       In this case, the following must be set:
!
!       A%type( 1 : 5 ) = TRANSFER( 'DENSE', A%type )
!       A%val( : )   the values of the components of A, stored row by row,
!                    with each the entries in each row in order of
!                    increasing column indicies.
!
!    On exit, the components will most likely have been reordered.
!    The output  matrix will be stored by rows, according to scheme (ii) above.
!    However, if scheme (i) is used for input, the output A%row will contain
!    the row numbers corresponding to the values in A%val, and thus in this
!    case the output matrix will be available in both formats (i) and (ii).
!
!   %C is a REAL array of length %m, which is used to store the values of
!    A x. It need not be set on entry. On exit, it will have been filled
!    with appropriate values.
!
!   %X is a REAL array of length %n, which must be set by the user
!    to estimaes of the solution, x. On successful exit, it will contain
!    the required solution, x.
!
!   %C_l, %C_u are REAL arrays of length %n, which must be set by the user
!    to the values of the arrays c_l and c_u of lower and upper bounds on A x.
!    Any bound c_l_i or c_u_i larger than or equal to control%infinity in
!    absolute value will be regarded as being infinite (see the entry
!    control%infinity). Thus, an infinite lower bound may be specified by
!    setting the appropriate component of %C_l to a value smaller than
!    -control%infinity, while an infinite upper bound can be specified by
!    setting the appropriate element of %C_u to a value larger than
!    control%infinity. On exit, %C_l and %C_u will most likely have been
!    reordered.
!
!   %Y is a REAL array of length %m, which must be set by the user to
!    appropriate estimates of the values of the Lagrange multipliers
!    corresponding to the general constraints c_l <= A x <= c_u.
!    On successful exit, it will contain the required vector of Lagrange
!    multipliers.
!
!   %X_l, %X_u are REAL arrays of length %n, which must be set by the user
!    to the values of the arrays x_l and x_u of lower and upper bounds on x.
!    Any bound x_l_i or x_u_i larger than or equal to control%infinity in
!    absolute value will be regarded as being infinite (see the entry
!    control%infinity). Thus, an infinite lower bound may be specified by
!    setting the appropriate component of %X_l to a value smaller than
!    -control%infinity, while an infinite upper bound can be specified by
!    setting the appropriate element of %X_u to a value larger than
!    control%infinity. On exit, %X_l and %X_u will most likely have been
!    reordered.
!
!   %Z is a REAL array of length %n, which must be set by the user to
!    appropriate estimates of the values of the dual variables
!    (Lagrange multipliers corresponding to the simple bound constraints
!    x_l <= x <= x_u). On successful exit, it will contain
!   the required vector of dual variables.
!
!  data is a structure of type DLP_data_type which holds private internal data
!
!  control is a structure of type DLP_control_type that controls the
!   execution of the subroutine and must be set by the user. Default values for
!   the elements may be set by a call to DLP_initialize. See the preamble
!   of DQP for details
!
!  inform is a structure of type DLP_inform_type that provides
!    information on exit from DLP_solve. The component status
!    has possible values:
!
!     0 Normal termination with a locally optimal solution.
!
!    -1 An allocation error occured; the status is given in the component
!       alloc_status.
!
!    -2 A deallocation error occured; the status is given in the component
!       alloc_status.
!
!   - 3 one of the restrictions
!        prob%n     >=  1
!        prob%m     >=  0
!        prob%A%type in { 'DENSE', 'DENSE_BY_ROWS', 'DENSE_BY_COLUMNS',
!                         'SPARSE_BY_ROWS', 'SPARSE_BY_COLUMNS', 'COORDINATE' }
!       has been violated.
!
!    -4 The constraints are inconsistent.
!
!    -5 The constraints appear to have no feasible point.
!
!    -7 The objective function appears to be unbounded from below on the
!       feasible set.
!
!    -8 The analytic center appears to be unbounded.
!
!    -9 The analysis phase of the factorization failed; the return status
!       from the factorization package is given in the component factor_status.
!
!   -10 The factorization failed; the return status from the factorization
!       package is given in the component factor_status.
!
!   -11 The solve of a required linear system failed; the return status from
!       the factorization package is given in the component factor_status.
!
!   -16 The problem is so ill-conditoned that further progress is impossible.
!
!   -17 The step is too small to make further impact.
!
!   -18 Too many iterations have been performed. This may happen if
!       control%maxit is too small, but may also be symptomatic of
!       a badly scaled problem.
!
!   -19 Too much time has passed. This may happen if control%cpu_time_limit or
!       control%clock_time_limit is too small, but may also be symptomatic of
!       a badly scaled problem.
!
!  On exit from DLP_solve, other components of inform are given in the
!   preamble for DQP
!
!  C_stat is an optional INTEGER array of length m, which if present will be
!   set on exit to indicate the likely ultimate status of the constraints.
!   Possible values are
!   C_stat( i ) < 0, the i-th constraint is likely in the active set,
!                    on its lower bound,
!               > 0, the i-th constraint is likely in the active set
!                    on its upper bound, and
!               = 0, the i-th constraint is likely not in the active set
!
!  X_stat is an optional  INTEGER array of length m, which if present will be
!   set on exit to indicate the likely ultimate status of the simple bound
!   constraints. Possible values are
!   X_stat( i ) < 0, the i-th bound constraint is likely in the active set,
!                    on its lower bound,
!               > 0, the i-th bound constraint is likely in the active set
!                    on its upper bound, and
!               = 0, the i-th bound constraint is likely not in the active set
!
! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Dummy arguments

      TYPE ( QPT_problem_type ), INTENT( INOUT ) :: prob
      TYPE ( DLP_data_type ), INTENT( INOUT ) :: data
      TYPE ( DLP_control_type ), INTENT( IN ) :: control
      TYPE ( DLP_inform_type ), INTENT( OUT ) :: inform
      INTEGER ( KIND = ip_ ), INTENT( OUT ), OPTIONAL,                         &
                                             DIMENSION( prob%m ) :: C_stat
      INTEGER ( KIND = ip_ ), INTENT( OUT ), OPTIONAL,                         &
                                             DIMENSION( prob%n ) :: X_stat

!  Local variables

      INTEGER ( KIND = ip_ ) :: i, j, n_depen, nzc, nv, lbd, dual_starting_point
      REAL :: time_start, time_record, time_now
      REAL ( KIND = rp_ ) :: time_analyse, time_factorize
      REAL ( KIND = rp_ ) :: clock_start, clock_record, clock_now
      REAL ( KIND = rp_ ) :: clock_analyse, clock_factorize
      REAL ( KIND = rp_ ) :: av_bnd, perturbation
!     REAL ( KIND = rp_ ) :: fixed_sum, xi
      REAL ( KIND = rp_ ), DIMENSION( 1 ) :: H_val
      LOGICAL :: composite_g, diagonal_h, identity_h, scaled_identity_h
      LOGICAL :: printi, remap_freed, reset_bnd, stat_required
      LOGICAL :: extrapolation_ok, initial, pounced, perturbation_exhausted
      INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: C_stat_pounce
      INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: X_stat_pounce
      CHARACTER ( LEN = 80 ) :: array_name
      TYPE ( DLP_control_type ) :: dqp_control

!  functions


!  prefix for all output

      CHARACTER ( LEN = LEN( TRIM( control%prefix ) ) - 2 ) :: prefix
      IF ( LEN( TRIM( control%prefix ) ) > 2 )                                 &
        prefix = control%prefix( 2 : LEN( TRIM( control%prefix ) ) - 1 )

      IF ( control%out > 0 .AND. control%print_level >= 5 )                    &
        WRITE( control%out, "( A, ' entering DLP_solve ' )" ) prefix

! -------------------------------------------------------------------
!  If desired, generate a SIF file for problem passed

      IF ( control%generate_sif_file ) THEN
        CALL QPD_SIF( prob, control%sif_file_name, control%sif_file_device,    &
                      control%infinity, .TRUE. )
      END IF

!  SIF file generated
! -------------------------------------------------------------------

!  initialize time

      CALL CPU_TIME( time_start ) ; CALL CLOCK_time( clock_start )

!  initialize counts

      inform%status = GALAHAD_ok
      inform%alloc_status = 0 ; inform%bad_alloc = ''
      inform%factorization_status = 0
      inform%iter = - 1 ; inform%nfacts = - 1
      inform%factorization_integer = - 1 ; inform%factorization_real = - 1
      inform%obj = - one
      inform%non_negligible_pivot = zero
      inform%feasible = .FALSE.
!$    inform%threads = INT( OMP_GET_MAX_THREADS( ), KIND = ip_ )
      stat_required = PRESENT( C_stat ) .AND. PRESENT( X_stat )

!  basic single line of output per iteration

      printi = control%out > 0 .AND. control%print_level >= 1

!  ensure that input parameters are within allowed ranges

      IF ( prob%n < 1 .OR. prob%m < 0 .OR.                                     &
           .NOT. QPT_keyword_A( prob%A%type ) ) THEN
        inform%status = GALAHAD_error_restrictions
        IF ( control%error > 0 .AND. control%print_level > 0 )                 &
          WRITE( control%error, 2010 ) prefix, inform%status
        GO TO 800
      END IF

!  if required, write out problem

      IF ( control%out > 0 .AND. control%print_level >= 20 ) THEN
        WRITE( control%out, "( ' n, m = ', I0, 1X, I0 )" ) prob%n, prob%m
        WRITE( control%out, "( ' f = ', ES12.4 )" ) prob%f
        IF ( prob%gradient_kind == 0 ) THEN
          WRITE( control%out, "( ' G = zeros' )" )
        ELSE IF ( prob%gradient_kind == 1 ) THEN
          WRITE( control%out, "( ' G = ones' )" )
        ELSE
          WRITE( control%out, "( ' G = ', /, ( 5ES12.4 ) )" )                  &
            prob%G( : prob%n )
        END IF
        WRITE( control%out, "( ' X_l = ', /, ( 5ES12.4 ) )" )                  &
          prob%X_l( : prob%n )
        WRITE( control%out, "( ' X_u = ', /, ( 5ES12.4 ) )" )                  &
          prob%X_u( : prob%n )
        IF ( SMT_get( prob%A%type ) == 'DENSE' .OR.                            &
             SMT_get( prob%A%type ) == 'DENSE_BY_ROWS' ) THEN
          WRITE( control%out, "( ' A (dense) = ', /, ( 5ES12.4 ) )" )          &
            prob%A%val( : prob%n * prob%m )
        ELSE IF ( SMT_get( prob%A%type ) == 'DENSE_BY_COLUMNS' ) THEN
          WRITE( control%out, "( ' A (dense by columns) = ', /,                &
         &  ( 5ES12.4 ) )" )                                                   &
            prob%A%val( : prob%n * prob%m )
        ELSE IF ( SMT_get( prob%A%type ) == 'SPARSE_BY_ROWS' ) THEN
          WRITE( control%out, "( ' A (row-wise) = ' )" )
          DO i = 1, prob%m
            WRITE( control%out, "( ( 2( 2I8, ES12.4 ) ) )" )                   &
              ( i, prob%A%col( j ), prob%A%val( j ),                           &
                j = prob%A%ptr( i ), prob%A%ptr( i + 1 ) - 1 )
          END DO
        ELSE IF ( SMT_get( prob%A%type ) == 'SPARSE_BY_COLUMNS' ) THEN
          WRITE( control%out, "( ' A (column-wise) = ' )" )
          DO j = 1, prob%n
            WRITE( control%out, "( ( 2( 2I8, ES12.4 ) ) )" )                   &
              ( prob%A%row( i ), j, prob%A%val( i ),                           &
                i = prob%A%ptr( j ), prob%A%ptr( j + 1 ) - 1 )
          END DO
        ELSE
          WRITE( control%out, "( ' A (co-ordinate) = ' )" )
          WRITE( control%out, "( ( 2( 2I8, ES12.4 ) ) )" )                     &
          ( prob%A%row( i ), prob%A%col( i ), prob%A%val( i ), i = 1, prob%A%ne)
        END IF
        WRITE( control%out, "( ' C_l = ', /, ( 5ES12.4 ) )" )                  &
          prob%C_l( : prob%m )
        WRITE( control%out, "( ' C_u = ', /, ( 5ES12.4 ) )" )                  &
          prob%C_u( : prob%m )
      END IF

!  check that problem bounds are consistent; reassign any pair of bounds
!  that are "essentially" the same

      reset_bnd = .FALSE.
      DO i = 1, prob%n
        IF ( prob%X_l( i ) - prob%X_u( i ) > control%identical_bounds_tol ) THEN
          inform%status = GALAHAD_error_bad_bounds
          IF ( control%error > 0 .AND. control%print_level > 0 )               &
            WRITE( control%error, 2010 ) prefix, inform%status
          GO TO 800
        ELSE IF ( prob%X_u( i ) == prob%X_l( i )  ) THEN
        ELSE IF ( prob%X_u( i ) - prob%X_l( i )                                &
                  <= control%identical_bounds_tol ) THEN
          av_bnd = half * ( prob%X_l( i ) + prob%X_u( i ) )
          prob%X_l( i ) = av_bnd ; prob%X_u( i ) = av_bnd
          reset_bnd = .TRUE.
        END IF
      END DO
      IF ( reset_bnd .AND. printi ) WRITE( control%out,                        &
        "( /, A, '   **  Warning: one or more variable bounds reset ' )" )     &
         prefix

      reset_bnd = .FALSE.
      DO i = 1, prob%m
        IF ( prob%C_l( i ) - prob%C_u( i ) > control%identical_bounds_tol ) THEN
          inform%status = GALAHAD_error_bad_bounds
          IF ( control%error > 0 .AND. control%print_level > 0 )               &
            WRITE( control%error, 2010 ) prefix, inform%status
          GO TO 800
        ELSE IF ( prob%C_u( i ) == prob%C_l( i ) ) THEN
        ELSE IF ( prob%C_u( i ) - prob%C_l( i )                                &
                  <= control%identical_bounds_tol ) THEN
          av_bnd = half * ( prob%C_l( i ) + prob%C_u( i ) )
          prob%C_l( i ) = av_bnd ; prob%C_u( i ) = av_bnd
          reset_bnd = .TRUE.
        END IF
      END DO
      IF ( reset_bnd .AND. printi ) WRITE( control%out,                        &
        "( A, /, '   **  Warning: one or more constraint bounds reset ' )" )   &
          prefix

!  ===========================
!  Preprocess the problem data
!  ===========================

      IF ( data%save_structure ) THEN
        data%new_problem_structure = prob%new_problem_structure
        data%save_structure = .FALSE.
      END IF

!  store the problem dimensions

      IF ( prob%new_problem_structure ) THEN
        SELECT CASE ( SMT_get( prob%A%type ) )
        CASE ( 'DENSE', 'DENSE_BY_ROWS', 'DENSE_BY_COLUMNS' )
          data%a_ne = prob%m * prob%n
        CASE ( 'SPARSE_BY_ROWS' )
          data%a_ne = prob%A%ptr( prob%m + 1 ) - 1
        CASE ( 'SPARSE_BY_COLUMNS' )
          data%a_ne = prob%A%ptr( prob%n + 1 ) - 1
        CASE DEFAULT
          data%a_ne = prob%A%ne
        END SELECT
        prob%Hessian_kind = 0
        data%h_ne = 0
      END IF

!  if the problem has no general constraints, so is a bound-constrained LP,
!  and can be solved explicitly

      IF ( data%a_ne <= 0 ) THEN
        IF ( printi ) WRITE( control%out,                                      &
          "( /, A, ' Solving bound-constrained LP -' )" ) prefix
        CALL QPD_solve_separable_BQP( prob, control%infinity,                  &
                                      obj_unbounded,  inform%obj,              &
                                      inform%feasible, inform%status,          &
                                      B_stat = X_stat( : prob%n ) )
        IF ( printi ) THEN
          CALL CLOCK_time( clock_now )
          WRITE( control%out,                                                  &
             "( A, ' On exit from QPD_solve_separable_BQP: status = ',         &
          &   I0, ', time = ', F0.2, /, A, ' objective value =', ES12.4 )",    &
            advance = 'no' ) prefix, inform%status, inform%time%clock_total    &
              + clock_now - clock_start, prefix, inform%obj
          IF ( PRESENT( X_stat ) ) THEN
            WRITE( control%out, "( ', active bounds: ', I0, ' from ', I0 )" )  &
              COUNT( X_stat( : prob%n ) /= 0 ), prob%n
          ELSE
            WRITE( control%out, "( '' )" )
          END IF
        END IF
        inform%iter = 0 ; inform%non_negligible_pivot = zero
        inform%factorization_integer = 0 ; inform%factorization_real = 0

        IF ( printi ) then
          SELECT CASE( inform%status )
            CASE( GALAHAD_error_restrictions  ) ; WRITE( control%out,          &
              "( /, A, '  Warning - input paramters incorrect' )" ) prefix
            CASE( GALAHAD_error_primal_infeasible ) ; WRITE( control%out,      &
              "( /, A, '  Warning - the constraints appear to be',             &
             &   ' inconsistent' )" ) prefix
            CASE( GALAHAD_error_unbounded ) ; WRITE( control%out,              &
              "( /, A, '  Warning - problem appears to be unbounded from',     &
             & ' below' )") prefix
          END SELECT
        END IF
        IF ( inform%status /= GALAHAD_ok ) RETURN
        GO TO 800
      END IF

!  perform the preprocessing

      IF ( prob%new_problem_structure ) THEN
        IF ( printi ) WRITE( control%out,                                      &
               "( /, A, ' problem dimensions before preprocessing: ', /,  A,   &
     &         ' n = ', I8, ' m = ', I8, ' a_ne = ', I8, ' h_ne = ', I8 )" )   &
               prefix, prefix, prob%n, prob%m, data%a_ne, data%h_ne

        CALL QPP_initialize( data%QPP_map, data%QPP_control )
        data%QPP_control%infinity = control%infinity
        data%QPP_control%treat_zero_bounds_as_general =                        &
          control%treat_zero_bounds_as_general

        CALL CPU_TIME( time_record ) ; CALL CLOCK_time( clock_record )
        CALL QPP_reorder( data%QPP_map, data%QPP_control,                      &
                          data%QPP_inform, data%dims, prob,                    &
                          .FALSE., .FALSE., .FALSE. )
        CALL CPU_TIME( time_now ) ; CALL CLOCK_time( clock_now )
        inform%time%preprocess =                                               &
          inform%time%preprocess + REAL( time_now - time_record, rp_ )
        inform%time%clock_preprocess =                                         &
          inform%time%clock_preprocess + clock_now - clock_record

!  test for satisfactory termination

        IF ( data%QPP_inform%status /= GALAHAD_ok ) THEN
          inform%status = data%QPP_inform%status
          IF ( control%out > 0 .AND. control%print_level >= 5 )                &
            WRITE( control%out, "( A, ' status ', I0, ' after QPP_reorder')" ) &
             prefix, data%QPP_inform%status
          IF ( control%error > 0 .AND. control%print_level > 0 )               &
            WRITE( control%error, 2010 ) prefix, inform%status
          CALL QPP_terminate( data%QPP_map, data%QPP_control, data%QPP_inform )
          GO TO 800
        END IF

!  record array lengths

        SELECT CASE ( SMT_get( prob%A%type ) )
        CASE ( 'DENSE', 'DENSE_BY_ROWS', 'DENSE_BY_COLUMNS' )
          data%a_ne = prob%m * prob%n
        CASE ( 'SPARSE_BY_ROWS' )
          data%a_ne = prob%A%ptr( prob%m + 1 ) - 1
        CASE ( 'SPARSE_BY_COLUMNS' )
          data%a_ne = prob%A%ptr( prob%n + 1 ) - 1
        CASE DEFAULT
          data%a_ne = prob%A%ne
        END SELECT

        IF ( printi ) WRITE( control%out,                                      &
               "(  A, ' problem dimensions after preprocessing: ', /,  A,      &
     &         ' n = ', I8, ' m = ', I8, ' a_ne = ', I8, ' h_ne = ', I8 )" )   &
               prefix, prefix, prob%n, prob%m, data%a_ne, data%h_ne

        prob%new_problem_structure = .FALSE.
        data%trans = 1

!  recover the problem dimensions after preprocessing

      ELSE
        IF ( data%trans == 0 ) THEN
          CALL CPU_TIME( time_record ) ; CALL CLOCK_time( clock_record )
          CALL QPP_apply( data%QPP_map, data%QPP_inform,                       &
                          prob, get_all = .TRUE. )
          CALL CPU_TIME( time_now ) ; CALL CLOCK_time( clock_now )
          inform%time%preprocess =                                             &
            inform%time%preprocess + REAL( time_now - time_record, rp_ )
          inform%time%clock_preprocess =                                       &
            inform%time%clock_preprocess + clock_now - clock_record

!  test for satisfactory termination

          IF ( data%QPP_inform%status /= GALAHAD_ok ) THEN
            inform%status = data%QPP_inform%status
            IF ( control%out > 0 .AND. control%print_level >= 5 )              &
              WRITE( control%out, "( A, ' status ', I0, ' after QPP_apply')" ) &
               prefix, data%QPP_inform%status
            IF ( control%error > 0 .AND. control%print_level > 0 )             &
              WRITE( control%error, 2010 ) prefix, inform%status
            CALL QPP_terminate( data%QPP_map, data%QPP_control, data%QPP_inform)
            GO TO 800
          END IF
        END IF
        data%trans = data%trans + 1
      END IF

!  =================================================================
!  Check to see if the equality constraints are linearly independent
!  =================================================================

      time_analyse = inform%FDC_inform%time%analyse
      clock_analyse = inform%FDC_inform%time%clock_analyse
      time_factorize = inform%FDC_inform%time%factorize
      clock_factorize = inform%FDC_inform%time%clock_factorize

      IF ( prob%m > 0 .AND.                                                    &
           ( .NOT. data%tried_to_remove_deps .AND.                             &
              control%remove_dependencies ) ) THEN
        IF ( control%out > 0 .AND. control%print_level >= 1 )                  &
          WRITE( control%out,                                                  &
           "( /, A, 1X, I0, ' equalit', A, ' from ', I0, ' constraint', A )" ) &
              prefix, data%dims%c_equality,                                    &
              TRIM( STRING_ies( data%dims%c_equality ) ),                      &
              prob%m, TRIM( STRING_pleural( prob%m ) )

!  set control parameters

        data%FDC_control = control%FDC_control
        data%FDC_control%max_infeas = control%stop_abs_p

!  find any dependent rows

        nzc = prob%A%ptr( data%dims%c_equality + 1 ) - 1
        CALL CPU_TIME( time_record ) ; CALL CLOCK_time( clock_record )
        CALL FDC_find_dependent( prob%n, data%dims%c_equality,                 &
                                 prob%A%val( : nzc ),                          &
                                 prob%A%col( : nzc ),                          &
                                 prob%A%ptr( : data%dims%c_equality + 1 ),     &
                                 prob%C_l, n_depen, data%Index_C_freed,        &
                                 data%FDC_data, data%FDC_control,              &
                                 inform%FDC_inform )
        CALL CPU_TIME( time_now ) ; CALL CLOCK_time( clock_now )
        inform%time%find_dependent =                                           &
          inform%time%find_dependent + REAL( time_now - time_record, rp_ )
        inform%time%clock_find_dependent =                                     &
          inform%time%clock_find_dependent + clock_now - clock_record

!  record output parameters

        inform%status = inform%FDC_inform%status
        inform%non_negligible_pivot = inform%FDC_inform%non_negligible_pivot
        inform%alloc_status = inform%FDC_inform%alloc_status
        inform%factorization_status = inform%FDC_inform%factorization_status
        inform%factorization_integer = inform%FDC_inform%factorization_integer
        inform%factorization_real = inform%FDC_inform%factorization_real
        inform%bad_alloc = inform%FDC_inform%bad_alloc
        inform%nfacts = 1

        IF ( ( control%cpu_time_limit >= zero .AND.                            &
             REAL( time_now - time_start, rp_ ) > control%cpu_time_limit )     &
             .OR. ( control%clock_time_limit >= zero .AND.                     &
               clock_now - clock_start > control%clock_time_limit ) ) THEN
          inform%status = GALAHAD_error_cpu_limit
          IF ( control%error > 0 .AND. control%print_level > 0 )               &
            WRITE( control%error, 2010 ) prefix, inform%status
          GO TO 800
        END IF

        IF ( printi .AND. inform%non_negligible_pivot < thousand *             &
          control%FDC_control%SLS_control%absolute_pivot_tolerance )           &
            WRITE( control%out, "(                                             &
       &  /, A, 1X, 26 ( '*' ), ' WARNING ', 26 ( '*' ), /, A,                 &
       &  ' ***  smallest allowed pivot =', ES11.4,' may be too small ***',    &
       &  /, A, ' ***  perhaps increase',                                      &
       &     ' FDC_control%SLS_control%absolute_pivot_tolerance from',         &
       &    ES11.4,'  ***', /, A, 1X, 26 ( '*' ), ' WARNING ', 26 ('*') )" )   &
           prefix, prefix, inform%non_negligible_pivot, prefix,                &
           control%FDC_control%SLS_control%absolute_pivot_tolerance, prefix

!  check for error exits

        IF ( inform%status /= 0 ) THEN

!  print details of the error exit

          IF ( control%error > 0 .AND. control%print_level >= 1 ) THEN
            WRITE( control%error, "( ' ' )" )
            IF ( inform%status /= GALAHAD_ok ) WRITE( control%error,           &
                 "( A, '    ** Error return ', I0, ' from ', A )" )            &
               prefix, inform%status, 'FDC_dependent'
          END IF
          GO TO 700
        END IF

        IF ( control%out > 0 .AND. control%print_level >= 2 .AND. n_depen > 0 )&
          WRITE( control%out, "(/, A, ' The following ', I0, ' constraint',    &
         &  A, ' appear', A, ' to be dependent', /, ( 4X, 8I8 ) )" )           &
              prefix, n_depen, TRIM( STRING_pleural( n_depen ) ),              &
              TRIM( STRING_verb_pleural( n_depen ) ), data%Index_C_freed

        remap_freed = n_depen > 0 .AND. prob%n > 0

!  special case: no free variables

        IF ( prob%n == 0 ) THEN
          prob%Y( : prob%m ) = zero
          prob%Z( : prob%n ) = zero
          prob%C( : prob%m ) = zero
          CALL DLP_AX( prob%m, prob%C( : prob%m ), prob%m,                     &
                       prob%A%ptr( prob%m + 1 ) - 1, prob%A%val,               &
                       prob%A%col, prob%A%ptr, prob%n, prob%X, '+ ')
          GO TO 700
        END IF
        data%tried_to_remove_deps = .TRUE.
      ELSE
        remap_freed = .FALSE.
        inform%nfacts = 0
      END IF

      IF ( remap_freed ) THEN

!  some of the current constraints will be removed by freeing them

        IF ( control%out > 0 .AND. control%print_level >= 1 )                  &
          WRITE( control%out, "( /, A, ' -> ', I0, ' constraint', A, ' ', A,   &
         & ' dependent and will be temporarily removed' )" ) prefix, n_depen,  &
           TRIM( STRING_pleural( n_depen ) ), TRIM( STRING_are( n_depen ) )

!  allocate arrays to indicate which constraints have been freed

          array_name = 'DLP: data%C_freed'
          CALL SPACE_resize_array( n_depen, data%C_freed,                      &
                 inform%status, inform%alloc_status, array_name = array_name,  &
                 deallocate_error_fatal = control%deallocate_error_fatal,      &
                 exact_size = control%space_critical,                          &
                 bad_alloc = inform%bad_alloc, out = control%error )
          IF ( inform%status /= GALAHAD_ok ) GO TO 900

!  free the constraint bounds as required

        DO i = 1, n_depen
          j = data%Index_c_freed( i )
          data%C_freed( i ) = prob%C_l( j )
          prob%C_l( j ) = - control%infinity
          prob%C_u( j ) = control%infinity
          prob%Y( j ) = zero
        END DO

        CALL QPP_initialize( data%QPP_map_freed, data%QPP_control )
        data%QPP_control%infinity = control%infinity
        data%QPP_control%treat_zero_bounds_as_general =                        &
          control%treat_zero_bounds_as_general

!  store the problem dimensions

        data%dims_save_freed = data%dims
        data%a_ne = prob%A%ne

        IF ( printi ) WRITE( control%out,                                      &
               "( /, A, ' problem dimensions before removal of dependecies: ', &
              &   /, A, ' n = ', I8, ' m = ', I8, ' a_ne = ', I8 )" )          &
               prefix, prefix, prob%n, prob%m, data%a_ne

!  perform the preprocessing

        CALL CPU_TIME( time_record )  ; CALL CLOCK_time( clock_record )
        CALL QPP_reorder( data%QPP_map_freed, data%QPP_control,                &
                          data%QPP_inform, data%dims, prob,                    &
                          .FALSE., .FALSE., .FALSE. )
        CALL CPU_TIME( time_now ) ; CALL CLOCK_time( clock_now )
        inform%time%preprocess =                                               &
          inform%time%preprocess + REAL( time_now - time_record, rp_ )
        inform%time%clock_preprocess =                                         &
          inform%time%clock_preprocess + clock_now - clock_record

        data%dims%nc = data%dims%c_u_end - data%dims%c_l_start + 1
        data%dims%x_s = 1 ; data%dims%x_e = prob%n
        data%dims%c_s = data%dims%x_e + 1
        data%dims%c_e = data%dims%x_e + data%dims%nc
        data%dims%c_b = data%dims%c_e - prob%m
        data%dims%y_s = data%dims%c_e + 1
        data%dims%y_e = data%dims%c_e + prob%m
        data%dims%y_i = data%dims%c_s + prob%m
        data%dims%v_e = data%dims%y_e

!  test for satisfactory termination

        IF ( data%QPP_inform%status /= GALAHAD_ok ) THEN
          inform%status = data%QPP_inform%status
          IF ( control%out > 0 .AND. control%print_level >= 5 )                &
            WRITE( control%out, "( A, ' status ', I0, ' after QPP_reorder')" ) &
             prefix, data%QPP_inform%status
          IF ( control%error > 0 .AND. control%print_level > 0 )               &
            WRITE( control%error, 2010 ) prefix, inform%status
          CALL QPP_terminate( data%QPP_map_freed, data%QPP_control,            &
                              data%QPP_inform )
          CALL QPP_terminate( data%QPP_map, data%QPP_control, data%QPP_inform )
          GO TO 800
        END IF

!  record revised array lengths

        SELECT CASE ( SMT_get( prob%A%type ) )
        CASE ( 'DENSE', 'DENSE_BY_ROWS', 'DENSE_BY_COLUMNS' )
          data%a_ne = prob%m * prob%n
        CASE ( 'SPARSE_BY_ROWS' )
          data%a_ne = prob%A%ptr( prob%m + 1 ) - 1
        CASE ( 'SPARSE_BY_COLUMNS' )
          data%a_ne = prob%A%ptr( prob%n + 1 ) - 1
        CASE DEFAULT
          data%a_ne = prob%A%ne
        END SELECT

        IF ( printi ) WRITE( control%out,                                      &
               "( /, A, ' problem dimensions after removal of dependencies: ', &
             &    /, A, ' n = ', I8, ' m = ', I8, ' a_ne = ', I8 )" )          &
               prefix, prefix, prob%n, prob%m, data%a_ne
      END IF

!  compute the dimension of the KKT system

      data%dims%nc = data%dims%c_u_end - data%dims%c_l_start + 1

!  arrays containing data relating to the composite vector ( x  c  y )
!  are partitioned as follows:

!   <---------- n --------->  <---- nc ------>  <-------- m --------->
!                             <-------- m --------->
!                        <-------- m --------->
!   -------------------------------------------------------------------
!   |                   |    |                 |    |                 |
!   |         x              |       c         |          y           |
!   |                   |    |                 |    |                 |
!   -------------------------------------------------------------------
!    ^                 ^    ^ ^               ^ ^    ^               ^
!    |                 |    | |               | |    |               |
!   x_s                |    |c_s              |y_s  y_i             y_e = v_e
!                      |    |                 |
!                     c_b  x_e               c_e

      data%dims%x_s = 1 ; data%dims%x_e = prob%n
      data%dims%c_s = data%dims%x_e + 1
      data%dims%c_e = data%dims%x_e + data%dims%nc
      data%dims%c_b = data%dims%c_e - prob%m
      data%dims%y_s = data%dims%c_e + 1
      data%dims%y_e = data%dims%c_e + prob%m
      data%dims%y_i = data%dims%c_s + prob%m
      data%dims%v_e = data%dims%y_e

!  ----------------
!  set up workspace
!  ----------------

      composite_g = prob%gradient_kind == 0 .OR. prob%gradient_kind == 1

      diagonal_h = .TRUE. ; identity_h = .FALSE. ; scaled_identity_h = .TRUE.

      CALL DQP_workspace( prob%m, prob%n, data%dims, prob%A, prob%H,           &
                          composite_g, diagonal_h,                             &
                          identity_h, scaled_identity_h, nv, lbd,              &
                          data%C_status, data%NZ_p, data%IUSED, data%INDEX_r,  &
                          data%INDEX_w, data%X_status, data%V_status,          &
                          data%X_status_old, data%C_status_old, data%C_active, &
                          data%X_active, data%CHANGES, data%ACTIVE_list,       &
                          data%ACTIVE_status, data%SOL, data%RHS, data%RES,    &
                          data%H_s, data%Y_l, data%Y_u, data%Z_l, data%Z_u,    &
                          data%VECTOR, data%BREAK_points, data%YC_l,           &
                          data%YC_u, data%ZC_l, data%ZC_u, data%GY_l,          &
                          data%GY_u, data%GZ_l, data%GZ_u, data%V0, data%VT,   &
                          data%GV, data%G, data%PV, data%HPV,                  &
                          data%DV, data%V_bnd,                                 &
                          data%H_sbls, data%A_sbls, data%SCU_mat,              &
                          control, inform )

!  ===================================
!  Solve the problem as a perturbed QP
!  ===================================

      H_val( 1 ) = control%initial_perturbation
      dual_starting_point = control%dual_starting_point
      initial = .TRUE.
      dqp_control = control
!     dqp_control%rho = one
      dqp_control%factor_optimal_matrix = .TRUE.

!  loop over a sequence of decreasing perturbations until optimal

      perturbation_exhausted = .FALSE.
      DO
        IF ( printi ) WRITE( control%out, "( /,  A, 2X, 25( '-' ),             &
       &  ' perturbation = ', ES7.1, 1X, 25( '-' ) )" ) prefix, H_val( 1 )
        IF ( prob%gradient_kind == 0 .OR. prob%gradient_kind == 1 ) THEN
          CALL DQP_solve_main( prob%n, prob%m, data%dims, prob%A%val,          &
                               prob%A%col, prob%A%ptr, prob%C_l, prob%C_u,     &
                               prob%X_l, prob%X_u, prob%X, prob%Y, prob%Z,     &
                               prob%C, prob%f, prefix, dqp_control, inform,    &
                               - 1_ip_, prob%gradient_kind,                    &
                               nv, lbd, data%m_ref, dual_starting_point,       &
                               data%clock_total, data%cpu_total,               &
                               data%SBLS_data, data%SLS_data,                  &
                               data%SCU_data, data%GLTR_data,                  &
                               data%SLS_control, data% SBLS_control,           &
                               data%GLTR_control, data%C_status,               &
                               data%NZ_p, data%IUSED, data%INDEX_r,            &
                               data%INDEX_w, data%X_status, data%V_status,     &
                               data%X_status_old, data%C_status_old,           &
                               data%refactor, data%m_active, data%n_active,    &
                               data%C_active, data%X_active, data%CHANGES,     &
                               data%ACTIVE_list, data%ACTIVE_status,           &
                               data%SOL, data%RHS, data%RES, data%H_s,         &
                               data%Y_l, data%Y_u, data%Z_l, data%Z_u,         &
                               data%VECTOR, data%BREAK_points, data%YC_l,      &
                               data%YC_u, data%ZC_l, data%ZC_u, data%GY_l,     &
                               data%GY_u, data%GZ_l, data%GZ_u, data%V0,       &
                               data%VT, data%GV, data%G, data%PV,              &
                               data%HPV, data%DV,                              &
                               data%V_bnd, data%H_sbls, data%A_sbls,           &
                               data%C_sbls, data%SCU_mat, H_val = H_val,       &
                               C_stat = C_stat, X_stat = X_stat,               &
                               initial = initial )
        ELSE
          CALL DQP_solve_main( prob%n, prob%m, data%dims, prob%A%val,          &
                               prob%A%col, prob%A%ptr, prob%C_l, prob%C_u,     &
                               prob%X_l, prob%X_u, prob%X, prob%Y, prob%Z,     &
                               prob%C, prob%f, prefix, dqp_control, inform,    &
                               - 1_ip_, prob%gradient_kind,                    &
                               nv, lbd, data%m_ref, dual_starting_point,       &
                               data%clock_total, data%cpu_total,               &
                               data%SBLS_data, data%SLS_data,                  &
                               data%SCU_data, data%GLTR_data,                  &
                               data%SLS_control, data% SBLS_control,           &
                               data%GLTR_control, data%C_status,               &
                               data%NZ_p, data%IUSED, data%INDEX_r,            &
                               data%INDEX_w, data%X_status, data%V_status,     &
                               data%X_status_old, data%C_status_old,           &
                               data%refactor, data%m_active, data%n_active,    &
                               data%C_active, data%X_active, data%CHANGES,     &
                               data%ACTIVE_list, data%ACTIVE_status,           &
                               data%SOL, data%RHS, data%RES, data%H_s,         &
                               data%Y_l, data%Y_u, data%Z_l, data%Z_u,         &
                               data%VECTOR, data%BREAK_points, data%YC_l,      &
                               data%YC_u, data%ZC_l, data%ZC_u, data%GY_l,     &
                               data%GY_u, data%GZ_l, data%GZ_u, data%V0,       &
                               data%VT, data%GV, data%G, data%PV,              &
                               data%HPV, data%DV,                              &
                               data%V_bnd, data%H_sbls, data%A_sbls,           &
                               data%C_sbls, data%SCU_mat,                      &
                               H_val = H_val, G = prob%G,                      &
                               C_stat = C_stat, X_stat = X_stat,               &
                               initial = initial )
        END IF
!write(6,"( A, ( 5ES12.4 ) )" ) ' X ', prob%X
!write(6,"( A, ( 10I4 ) )" ) ' X_stat ', X_stat
!write(6,"( A, ( 10I4 ) )" ) ' C_stat ', C_stat
        IF ( inform%status /= GALAHAD_ok ) EXIT

!  try to find the solution of the LP directly from that of the perturbed
!  problem (this is not available for an l_1 penalty problem)

        IF ( dqp_control%rho == zero ) THEN
          IF ( stat_required ) THEN
            CALL DLP_pounce( prob%n, prob%m, data%dims, prob%A%val,            &
                             prob%A%col, prob%A%ptr, prob%C_l, prob%C_u,       &
                             prob%X_l, prob%X_u, prob%X, prob%Y, prob%Z,       &
                             prob%C, prob%gradient_kind, C_stat, X_stat,       &
                             data%dlp_pounce, dqp_control, inform, pounced,    &
                             G = prob%G )

!  otherwise, recover the active set from DQP's internal record of it

          ELSE
            ALLOCATE( C_stat_pounce( prob%m ), X_stat_pounce( prob%n ),        &
                      STAT = inform%alloc_status )
            IF ( inform%alloc_status /= 0 ) THEN
              inform%status = GALAHAD_error_allocate
              inform%bad_alloc = 'dlp: pounce status' ; EXIT
            END IF
            DO i = 1, prob%n
              IF ( data%X_status( i ) == 1 .OR. data%X_status( i ) == 3 ) THEN
                X_stat_pounce( i ) = - 1
              ELSE IF ( data%X_status( i ) > 0 ) THEN
                X_stat_pounce( i ) = 1
              ELSE
                X_stat_pounce( i ) = 0
              END IF
            END DO
            DO i = 1, prob%m
              IF ( data%C_status( i ) == - 1 .OR. data%C_status( i ) == 1 .OR. &
                   data%C_status( i ) == 3 ) THEN
                C_stat_pounce( i ) = - 1
              ELSE IF ( data%C_status( i ) > 0 ) THEN
                C_stat_pounce( i ) = 1
              ELSE
                C_stat_pounce( i ) = 0
              END IF
            END DO
            CALL DLP_pounce( prob%n, prob%m, data%dims, prob%A%val,            &
                             prob%A%col, prob%A%ptr, prob%C_l, prob%C_u,       &
                             prob%X_l, prob%X_u, prob%X, prob%Y, prob%Z,       &
                             prob%C, prob%gradient_kind, C_stat_pounce,        &
                             X_stat_pounce, data%dlp_pounce, dqp_control,      &
                             inform, pounced,                                  &
                             G = prob%G )
            DEALLOCATE( C_stat_pounce, STAT = inform%alloc_status )
            DEALLOCATE( X_stat_pounce, STAT = inform%alloc_status )
          END IF
          IF ( inform%status /= GALAHAD_ok ) EXIT
          IF ( pounced ) THEN
            IF ( printi ) WRITE( control%out, "( /, A, ' pounce successful,',  &
           &   ' optimal solution found' )" ) prefix
            IF ( prob%gradient_kind == 0 ) THEN
              inform%obj = prob%f
            ELSE IF ( prob%gradient_kind == 1 ) THEN
              inform%obj = prob%f + SUM( prob%X( : prob%n ) )
            ELSE
              inform%obj = prob%f +                                            &
                DOT_PRODUCT( prob%G( : prob%n ), prob%X( : prob%n ) )
            END IF
            EXIT
          END IF
        END IF

!  reduce the perturbation, and prepare to warm start if the value is above
!  its lower limit

        perturbation = H_val( 1 )
        CALL DLP_next_perturbation( prob%n, prob%m, data%dims, prob%A%val,     &
                                    prob%A%col, prob%A%ptr, prob%C_l,          &
                                    prob%C_u, prob%X_l, prob%X_u, prob%X,      &
                                    prob%Y, prob%Z, prob%C, prob%f, prefix,    &
                                    dqp_control, inform,                       &
                                    extrapolation_ok, perturbation,            &
                                    prob%gradient_kind, nv, data%m_ref,        &
                                    data%SBLS_data, data%SCU_data,             &
                                    data%GLTR_data, data% SBLS_control,        &
                                    data%GLTR_control, data%refactor,          &
                                    data%m_active, data%n_active,              &
                                    data%C_active, data%X_active,              &
                                    data%ACTIVE_status, data%SOL, data%RHS,    &
                                    data%RES, data%Y_l, data%Y_u, data%Z_l,    &
                                    data%Z_u, data%VECTOR, data%VT, data%GV,   &
                                    data%PV, data%DV, data%A_sbls,             &
                                    data%C_sbls, data%SCU_mat,                 &
                                    G = prob%G, C_stat = C_stat,               &
                                    X_stat = X_stat )

!  stop if the extrapolation failed

        IF ( inform%status /= GALAHAD_ok ) EXIT

!  exit if the extrapolation leads to the optimal solution

        IF ( extrapolation_ok ) THEN
          IF ( printi ) WRITE( control%out,                                    &
               "( /, A, ' Extrapolated solution is optimal' )" ) prefix
          EXIT

!  the extrapolation is infeasible, so reduce the perturbation so the new
!  perturbed problem lies on a different face of the dual fesaible set

        ELSE
          H_val( 1 ) = MIN( H_val( 1 ) * control%perturbation_reduction,       &
                            0.99_rp_ * perturbation )
!         H_val( 1 ) = perturbation * control%perturbation_reduction

!  don't allow the perturbation to be too small. The solution found is then
!  only that of a perturbed problem, and may be far from that of the LP

          IF ( H_val( 1 ) <= control%final_perturbation ) THEN
            perturbation_exhausted = .TRUE. ; EXIT
          END IF
          dual_starting_point = 0
          initial = .FALSE.
        END IF

      END DO

!  if the perturbations were exhausted before the solution of the LP was
!  found, report failure (the point returned is the extrapolation of the
!  solution of the last perturbed problem to the next perturbation at which
!  its active set changes)

      IF ( perturbation_exhausted .AND. inform%status == GALAHAD_ok ) THEN
        inform%status = GALAHAD_error_tiny_step
        IF ( printi ) WRITE( control%out, "( /, A, ' the perturbation',        &
       &  ' reached its lower limit before the solution was found' )" ) prefix
      END IF

!  record the times taken

      inform%time%analyse = inform%time%analyse +                              &
        inform%FDC_inform%time%analyse - time_analyse
      inform%time%clock_analyse = inform%time%clock_analyse +                  &
        inform%FDC_inform%time%clock_analyse - clock_analyse
      inform%time%factorize = inform%time%factorize +                          &
        inform%FDC_inform%time%factorize - time_factorize
      inform%time%clock_factorize = inform%time%clock_factorize +              &
        inform%FDC_inform%time%clock_factorize - clock_factorize

!  if some of the constraints were freed during the computation, refix them now

      IF ( remap_freed ) THEN
        CALL CPU_TIME( time_record ) ; CALL CLOCK_time( clock_record )
        IF ( stat_required ) THEN
          C_stat( prob%m + 1 : data%QPP_map_freed%m ) = 0
          CALL SORT_inverse_permute( data%QPP_map_freed%m,                     &
                                     data%QPP_map_freed%c_map,                 &
                                     IX = C_stat( : data%QPP_map_freed%m ) )
          X_stat( prob%n + 1 : data%QPP_map_freed%n ) = - 1
          CALL SORT_inverse_permute( data%QPP_map_freed%n,                     &
                                     data%QPP_map_freed%x_map,                 &
                                     IX = X_stat( : data%QPP_map_freed%n ) )
        END IF
        CALL QPP_restore( data%QPP_map_freed, data%QPP_inform, prob,           &
                          get_all = .TRUE.)
        CALL CPU_TIME( time_now ) ; CALL CLOCK_time( clock_now )
        inform%time%preprocess =                                               &
          inform%time%preprocess + REAL( time_now - time_record, rp_ )
        inform%time%clock_preprocess =                                         &
          inform%time%clock_preprocess + clock_now - clock_record
        data%dims = data%dims_save_freed

!  fix the temporarily freed constraint bounds

        DO i = 1, n_depen
          j = data%Index_c_freed( i )
          prob%C_l( j ) = data%C_freed( i )
          prob%C_u( j ) = data%C_freed( i )
        END DO
      END IF
      data%tried_to_remove_deps = .FALSE.

!  retore the problem to its original form

  700 CONTINUE
      data%trans = data%trans - 1
      IF ( data%trans == 0 ) THEN
        CALL CPU_TIME( time_record ) ; CALL CLOCK_time( clock_record )
        IF ( stat_required ) THEN
          C_stat( prob%m + 1 : data%QPP_map%m ) = 0
          CALL SORT_inverse_permute( data%QPP_map%m, data%QPP_map%c_map,       &
                                     IX = C_stat( : data%QPP_map%m ) )
          X_stat( prob%n + 1 : data%QPP_map%n ) = - 1
          CALL SORT_inverse_permute( data%QPP_map%n, data%QPP_map%x_map,       &
                                     IX = X_stat( : data%QPP_map%n ) )
        END IF

!  full restore

        IF ( control%restore_problem >= 2 .OR. stat_required ) THEN
          CALL QPP_restore( data%QPP_map, data%QPP_inform, prob,               &
                            get_all = .TRUE. )

!  restore vectors and scalars

        ELSE IF ( control%restore_problem == 1 ) THEN
          CALL QPP_restore( data%QPP_map, data%QPP_inform, prob,               &
                            get_f = .TRUE., get_g = .TRUE.,                    &
                            get_x = .TRUE., get_x_bounds = .TRUE.,             &
                            get_y = .TRUE., get_z = .TRUE.,                    &
                            get_c = .TRUE., get_c_bounds = .TRUE. )

!  recover solution

        ELSE
          CALL QPP_restore( data%QPP_map, data%QPP_inform, prob,               &
                            get_x = .TRUE., get_y = .TRUE.,                    &
                            get_z = .TRUE., get_c = .TRUE. )
        END IF

        CALL CPU_TIME( time_now ) ; CALL CLOCK_time( clock_now )
        inform%time%preprocess =                                               &
          inform%time%preprocess + REAL( time_now - time_record, rp_ )
        inform%time%clock_preprocess =                                         &
          inform%time%clock_preprocess + clock_now - clock_record
        prob%new_problem_structure = data%new_problem_structure
        data%save_structure = .TRUE.
      END IF

!  compute total time

  800 CONTINUE
      IF ( control%error > 0 .AND. control%print_level >= 1 )                 &
        CALL SYMBOLS_status( inform%status, control%error, prefix, 'DLP' )
      CALL CPU_time( time_now ) ; CALL CLOCK_time( clock_now )
      inform%time%total = inform%time%total + REAL( time_now - time_start, rp_ )
      inform%time%clock_total =                                                &
        inform%time%clock_total + clock_now - clock_start

      IF ( printi ) WRITE( control%out,                                        &
     "( /, A, 3X, ' =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=',    &
    &             '-=-=-=-=-=-=-=',                                            &
    &   /, A, 3X, ' =                          DLP total time            ',    &
    &             '             =',                                            &
    &   /, A, 3X, ' =', 24X, 0P, F12.2, 29x, '='                               &
    &   /, A, 3X, ' =    preprocess    analyse    factorize     solve    ',    &
    &             '   search    =',                                            &
    &   /, A, 3X, ' =', 5F12.2, 5X, '=',                                       &
    &   /, A, 3X, ' =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=',    &
    &             '-=-=-=-=-=-=-=') ")                                         &
        prefix, prefix, prefix, inform%time%clock_total, prefix, prefix,       &
        inform%time%clock_preprocess, inform%time%clock_analyse,               &
        inform%time%clock_factorize, inform%time%clock_solve,                  &
        inform%time%clock_search, prefix

      IF ( control%out > 0 .AND. control%print_level >= 5 )                    &
        WRITE( control%out, "( A, ' leaving DLP_solve ' )" ) prefix
      RETURN

!  allocation error

  900 CONTINUE
      inform%status = GALAHAD_error_allocate
      CALL CPU_TIME( time_now ) ; CALL CLOCK_time( clock_now )
      inform%time%total = inform%time%total + REAL( time_now - time_start, rp_ )
      inform%time%clock_total =                                                &
        inform%time%clock_total + clock_now - clock_start
      IF ( printi ) WRITE( control%out,                                        &
        "( A, ' ** Message from -DLP_solve-', /,  A,                           &
       &      ' Allocation error, for ', A, /, A, ' status = ', I0 ) " )       &
        prefix, prefix, inform%bad_alloc, inform%alloc_status

      IF ( control%out > 0 .AND. control%print_level >= 5 )                    &
        WRITE( control%out, "( A, ' leaving DLP_solve ' )" ) prefix
      RETURN

!  non-executable statements

 2010 FORMAT( ' ', /, A, '    ** Error return ', I0, ' from DLP ' )

!  End of DLP_solve

      END SUBROUTINE DLP_solve

!-*-*-*-*-*-*-   D L P _ T E R M I N A T E   S U B R O U T I N E   -*-*-*-*-*

      SUBROUTINE DLP_terminate( data, control, inform )

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!      ..............................................
!      .                                            .
!      .  Deallocate internal arrays at the end     .
!      .  of the computation                        .
!      .                                            .
!      ..............................................

!  Arguments:
!
!   data    see Subroutine DLP_initialize
!   control see Subroutine DLP_initialize
!   inform  see Subroutine DLP_solve

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Dummy arguments

      TYPE ( DLP_data_type ), INTENT( INOUT ) :: data
      TYPE ( DLP_control_type ), INTENT( IN ) :: control
      TYPE ( DLP_inform_type ), INTENT( INOUT ) :: inform

      CALL DQP_terminate( data, control, inform )

!  deallocate the workspace used when pouncing

      CALL DLP_pounce_terminate( data%dlp_pounce, inform%status,               &
                                 inform%alloc_status )
      IF ( inform%status /= GALAHAD_ok )                                       &
        inform%bad_alloc = 'dlp: data%dlp_pounce'
      RETURN

!  End of subroutine DLP_terminate

      END SUBROUTINE DLP_terminate

! -  G A L A H A D -  D L P _ f u l l _ t e r m i n a t e  S U B R O U T I N E -

     SUBROUTINE DLP_full_terminate( data, control, inform )

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!   Deallocate all private storage

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( DLP_full_data_type ), INTENT( INOUT ) :: data
     TYPE ( DLP_control_type ), INTENT( IN ) :: control
     TYPE ( DLP_inform_type ), INTENT( INOUT ) :: inform

!-----------------------------------------------
!   L o c a l   V a r i a b l e s
!-----------------------------------------------

     CHARACTER ( LEN = 80 ) :: array_name

!  deallocate workspace

     CALL DLP_terminate( data%dlp_data, control, inform )

!  deallocate any internal problem arrays

     array_name = 'dlp: data%prob%X'
     CALL SPACE_dealloc_array( data%prob%X,                                    &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'dlp: data%prob%X_l'
     CALL SPACE_dealloc_array( data%prob%X_l,                                  &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'dlp: data%prob%X_u'
     CALL SPACE_dealloc_array( data%prob%X_u,                                  &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'dlp: data%prob%G'
     CALL SPACE_dealloc_array( data%prob%G,                                    &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'dlp: data%prob%Y'
     CALL SPACE_dealloc_array( data%prob%Y,                                    &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'dlp: data%prob%Z'
     CALL SPACE_dealloc_array( data%prob%Z,                                    &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'dlp: data%prob%C'
     CALL SPACE_dealloc_array( data%prob%C,                                    &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'dlp: data%prob%C_l'
     CALL SPACE_dealloc_array( data%prob%C_l,                                  &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'dlp: data%prob%C_u'
     CALL SPACE_dealloc_array( data%prob%C_u,                                  &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'dlp: data%prob%A'
     CALL SPACE_dealloc_smt_type( data%prob%A,                                 &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     RETURN

!  End of subroutine DLP_full_terminate

     END SUBROUTINE DLP_full_terminate

!-*-*-*- D L P _ N E X T _ P E R T U R B A T I O N   S U B R O U T I N E  -*-*-

      SUBROUTINE DLP_next_perturbation( n, m, dims, A_val, A_col, A_ptr,       &
                                        C_l, C_u, X_l, X_u, X, Y, Z, C, f,     &
                                        prefix, control, inform,               &
                                        extrapolation_ok, perturbation,        &
                                        gradient_kind, nv, m_ref,              &
                                        SBLS_data, SCU_data, GLTR_data,        &
                                        SBLS_control,GLTR_control,             &
                                        refactor, m_active, n_active,          &
                                        C_active, X_active,                    &
                                        ACTIVE_status, SOL, RHS, RES,          &
                                        Y_l, Y_u, Z_l, Z_u, VECTOR, VT, GV,    &
                                        PV, DV, A_sbls, C_sbls, SCU_mat,       &
                                        G, C_stat, X_stat )

! -=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  given a vector v_current = v(sigma), for sigma = sigma_current, where

!    ( sigma I  J_F^T ) (  x(sigma)  ) = ( - g  )                      (*)
!    (   J_F      0   ) ( - v(sigma) )   (  b_F )

!  find the smallest 0 <= sigma <= sigma_current for which y(sigma)
!  satisfies (*) and also has the correct "sign"

!  Note that (*) may be rewritten as

!    (  I   J_F^T ) ( sigma x(sigma) ) = (   - g     )
!    ( J_F    0   ) (   - v(sigma)   )   ( sigma b_F )

!  and thus that

!    x(sigma) = dx + ( sigma_current / sigma ) . ( x_current - dx ) and
!    v(sigma) = v_current - dv + ( sigma / sigma_current ) dv ,

!  where

!    ( sigma_current I   J_F^T ) (   dx ) = (  0  )                 (**)
!    (         J_F         0   ) ( - dv )   ( b_F )

!  Thus it remains to solve (**) using the current factorization, and to look
!  for sign changes to y(sigma) as sigma decreases from sigma_current, and
!  also to check that x(sigma) is itself feasible

! -=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: n, m, gradient_kind, nv
      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: m_ref
      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: m_active, n_active
      TYPE ( DQP_dims_type ), INTENT( IN ) :: dims
      REAL ( KIND = rp_ ), INTENT( IN ) :: f
      REAL ( KIND = rp_ ), INTENT( INOUT ) :: perturbation
      LOGICAL, INTENT( INOUT ) :: refactor
      LOGICAL, INTENT( OUT ) :: extrapolation_ok
      INTEGER ( KIND = ip_ ), INTENT( INOUT ), DIMENSION( * ) :: X_active
      INTEGER ( KIND = ip_ ), INTENT( INOUT ), DIMENSION( * ) :: C_active
      INTEGER ( KIND = ip_ ), INTENT( INOUT ), DIMENSION( * ) :: ACTIVE_status
      INTEGER ( KIND = ip_ ), INTENT( IN ), DIMENSION( m + 1 ) :: A_ptr
      INTEGER ( KIND = ip_ ), INTENT( IN ),                                    &
                              DIMENSION( A_ptr( m + 1 ) - 1 ) :: A_col
      REAL ( KIND = rp_ ), INTENT( IN ),                                       &
                           DIMENSION( A_ptr( m + 1 ) - 1 ) :: A_val
      REAL ( KIND = rp_ ), INTENT( INOUT ), DIMENSION( m ) :: C_l, C_u
      REAL ( KIND = rp_ ), INTENT( IN ), DIMENSION( n ) :: X_l, X_u
      REAL ( KIND = rp_ ), INTENT( INOUT ), DIMENSION( n ) :: X
      REAL ( KIND = rp_ ), INTENT( INOUT ), DIMENSION( m ) :: Y
      REAL ( KIND = rp_ ), INTENT( INOUT ), DIMENSION( n ) :: Z
      REAL ( KIND = rp_ ), INTENT( INOUT ), DIMENSION( m ) :: C
      REAL ( KIND = rp_ ), INTENT( INOUT ), DIMENSION( : ) :: SOL
      REAL ( KIND = rp_ ), INTENT( INOUT ), DIMENSION( : ) :: RES
      REAL ( KIND = rp_ ), INTENT( INOUT ), DIMENSION( : ) :: RHS
      REAL ( KIND = rp_ ), INTENT( INOUT ),                                    &
                           DIMENSION( 1 : dims%c_l_end ) :: Y_l
      REAL ( KIND = rp_ ), INTENT( INOUT ),                                    &
                           DIMENSION( dims%c_u_start : dims%c_u_end ) :: Y_u
      REAL ( KIND = rp_ ), INTENT( INOUT ),                                    &
                           DIMENSION( dims%x_free + 1:dims%x_l_end ) :: Z_l
      REAL ( KIND = rp_ ), INTENT( INOUT ),                                    &
                           DIMENSION( dims%x_u_start : n ) :: Z_u
      REAL ( KIND = rp_ ), INTENT( INOUT ), DIMENSION( * ) :: VECTOR
      REAL ( KIND = rp_ ), INTENT( INOUT ), DIMENSION( * ) :: VT
      REAL ( KIND = rp_ ), INTENT( INOUT ), DIMENSION( nv ) :: GV
      REAL ( KIND = rp_ ), INTENT( INOUT ), DIMENSION( nv ) :: PV
      REAL ( KIND = rp_ ), INTENT( INOUT ), DIMENSION( nv ) :: DV
      CHARACTER ( LEN = * ), INTENT( IN ) :: prefix
      TYPE ( DLP_control_type ), INTENT( IN ) :: control
      TYPE ( DLP_inform_type ), INTENT( INOUT ) :: inform
      TYPE ( SBLS_data_type ), INTENT( INOUT ) :: SBLS_data
      TYPE ( SCU_data_type ), INTENT( INOUT ) :: SCU_data
      TYPE ( GLTR_data_type ), INTENT( INOUT ) :: GLTR_data
      TYPE ( SBLS_control_type ), INTENT( INOUT ) :: SBLS_control
      TYPE ( GLTR_control_type ), INTENT( INOUT ) :: GLTR_control
      TYPE ( SMT_type ), INTENT( INOUT ) :: A_sbls
      TYPE ( SMT_type ), INTENT( INOUT ) :: C_sbls
      TYPE ( SCU_matrix_type ), INTENT( INOUT ) :: SCU_mat
      INTEGER ( KIND = ip_ ), INTENT( OUT ), OPTIONAL, DIMENSION( m ) :: C_stat
      INTEGER ( KIND = ip_ ), INTENT( OUT ), OPTIONAL, DIMENSION( n ) :: X_stat
      REAL ( KIND = rp_ ), INTENT( IN ), DIMENSION( n ), OPTIONAL :: G

!  Local variables

      INTEGER ( KIND = ip_ ) :: i, ii, j, l, out
      REAL ( KIND = rp_ ) :: d_v, d_x, vc, xc, pxd, qt, obj, rho, ratio
      REAL ( KIND = rp_ ) :: new_perturbation, this_perturbation, r_a
      LOGICAL :: printi, printt, printp, printd
      LOGICAL :: c_stat_required, x_stat_required, penalty_objective, skip
      LOGICAL :: direct_step

      out = control%out
      printi = out > 0 .AND. control%print_level >= 1
      printt = out > 0 .AND. control%print_level >= 2
      printp = out > 0 .AND. control%print_level >= 3
      printd = out > 0 .AND. control%print_level >= 5

      penalty_objective = control%rho > zero
      IF ( penalty_objective ) rho = control%rho

!  parts extracted and modified from DQP_solve_main

      IF ( printp ) WRITE( out, "( /, A, ' ** entrering DLP_next_perturbation',&
     &  ' with perturbation =', ES12.4 )" ) prefix, perturbation

      extrapolation_ok = .FALSE.

!  use a direct method
!  . . . . . . . . . .

      direct_step = control%subspace_direct
      IF ( direct_step ) THEN
        IF ( refactor ) THEN

!  form the vector of primal-active right-hand sides of (S) in sol

          RHS( : n ) = zero

!  components from the general constraints

          ii = n
          DO j = 1, m_active
            ii = ii + 1 ; i = C_active( j )
            IF ( i < 0 ) THEN
              RHS( ii ) = C_l( - i )
            ELSE
              RHS( ii ) = C_u( i )
            END IF
          END DO

!  components from the simple bounds

          DO i = 1, n_active
            ii = ii + 1 ; j = X_active( i )
            IF ( j < 0 ) THEN
              RHS( ii ) = X_l( - j )
            ELSE
              RHS( ii ) = X_u( j )
            END IF
          END DO

!  find the Fredholm Alternative for the linear system (S); the solution will
!  be in sol

          SOL( : n + A_sbls%m ) = RHS( : n + A_sbls%m )
          IF ( printd ) WRITE( out, "( /, A, ' Fredholm rhs = ', ES12.4 )" )   &
            prefix, MAXVAL( ABS( RHS( : n + A_sbls%m ) ) )
          CALL SBLS_fredholm_alternative( n, A_sbls%m, A_sbls,                 &
                                          SBLS_data%efactors, SBLS_control,    &
                                          inform%SBLS_inform, SOL )

!  if the linear solver cannot provide the Fredholm alternative, use the
!  iterative method instead

          IF ( inform%SBLS_inform%sls_solve_status ==                          &
                 GALAHAD_unavailable_option ) THEN
            IF ( printt ) WRITE( out, "( A, ' Fredholm alternative',           &
           &  ' unavailable, so the iterative method is used' )" ) prefix
            direct_step = .FALSE.
            GO TO 110
          END IF
          IF ( inform%SBLS_inform%status < 0 ) THEN
            IF ( printi ) WRITE( out,                                          &
               "( A, ' SBLS_fredholm_alternative, status = ', I0 )" )          &
                 prefix, inform%SBLS_inform%status
            inform%status = inform%SBLS_inform%status
            GO TO 900
          END IF

!  check if the system is inconsistent

          IF ( inform%SBLS_inform%alternative ) THEN
            IF ( printp ) WRITE( out,                                          &
               "( A, ' SBLS_fredholm_alternative, inconsistent' )" ) prefix

!  the system is consistent

          ELSE
            IF ( printp ) WRITE( out, "( A, ' consistent solution',            &
           &       ' to perturbation reduction problem found ' )" ) prefix

!  if required, check the residuals

            IF ( printd ) THEN
              RES( : n + A_sbls%m ) = - RHS( : n + A_sbls%m )
              RES( : n ) = RES( : n ) + perturbation * SOL( : n )
              DO l = 1, A_sbls%ne
                i = n + A_sbls%ROW( l ) ; j = A_sbls%COL( l )
                RES( j ) = RES( j ) + A_sbls%VAL( l ) * SOL( i )
                RES( i ) = RES( i ) + A_sbls%VAL( l ) * SOL( j )
              END DO
              WRITE( out, "( A, ' Fredholm residual ', ES12.4 )" )             &
                prefix, MAXVAL( ABS( RES( : n + A_sbls%m ) ) )
            END IF

!  as sol contains - dv_F, replace sol by dv_F

            SOL( n + 1 : n + A_sbls%m ) = - SOL( n + 1 : n + A_sbls%m )
          END IF

!  alteratively ... try updating the existing factorization using the
!  Schur-complement method. That is, given the reference matrix, we form

!    K = ( K_0  K_+^T )
!        ( K_+    0   )

!  for suitably chosen K_+, and solve systems with K using factors of K_0
!  and the Schur complement K_+ K_0^{1} K_+^T of K_0 in K

        ELSE

!  form the vector of primal-active right-hand sides of (S) in sol

          RHS( : SCU_mat%n + SCU_mat%m ) = zero

!  components from the general constraints

          DO j = 1, m_active
            i = C_active( j )
            ii = n + ACTIVE_status( ABS( i ) )
            IF ( i < 0 ) THEN
              RHS( ii ) = C_l( - i )
            ELSE
              RHS( ii ) = C_u( i )
            END IF
          END DO

!  components from the simple bounds

          DO i = 1, n_active
            j = X_active( i )
            ii = n + ACTIVE_status( m + ABS( j ) )
            IF ( j < 0 ) THEN
              RHS( ii ) = X_l( - j )
            ELSE
              RHS( ii ) = X_u( j )
            END IF
          END DO

!  now solve (S)

          inform%scu_status = 1
          DO
            CALL SCU_solve( SCU_mat, SCU_data, RHS, SOL,                       &
                            VECTOR( : SCU_mat%n ), inform%scu_status )
            IF ( inform%scu_status <= 0 ) EXIT
            CALL SBLS_solve( n, m_ref, A_sbls, C_sbls, SBLS_data,              &
                             SBLS_control, inform%SBLS_inform,                 &
                             VECTOR( : SCU_mat%n ) )
            IF ( inform%SBLS_inform%status < 0 ) THEN
              IF ( printi ) WRITE( out, "( A, ' SBLS_solve, status = ', I0 )" )&
                prefix, inform%SBLS_inform%status
              inform%status = inform%SBLS_inform%status
              GO TO 900
            END IF
          END DO

!  untangle the dv_F component by copying it into RHS (and then back)

          l = n
          DO j = 1, m_active
            i = ABS( C_active( j ) )
            ii = n + ACTIVE_status( i )
            l = l + 1
            RHS( l ) = - SOL( ii )
          END DO
          DO i = 1, n_active
            j = ABS( X_active( i ) )
            ii = n + ACTIVE_status( m + j )
            l = l + 1
            RHS( l ) = - SOL( ii )
          END DO
          SOL( n + 1 : n + A_sbls%m ) = RHS( n + 1 : n + A_sbls%m )

!  regenerate the b_F component of RHS

          ii = n
          DO j = 1, m_active
            ii = ii + 1 ; i = C_active( j )
            IF ( i < 0 ) THEN
              RHS( ii ) = C_l( - i )
            ELSE
              RHS( ii ) = C_u( i )
            END IF
          END DO
          DO i = 1, n_active
            ii = ii + 1 ; j = X_active( i )
            IF ( j < 0 ) THEN
              RHS( ii ) = X_l( - j )
            ELSE
              RHS( ii ) = X_u( j )
            END IF
          END DO

!  if required, check the residuals

          IF ( printd ) THEN
            RES( : n + A_sbls%m ) = - RHS( : n + A_sbls%m )
            RES( : n ) = RES( : n ) + perturbation * SOL( : n )
            DO l = 1, A_sbls%ne
              i = n + A_sbls%ROW( l ) ; j = A_sbls%COL( l )
              RES( j ) = RES( j ) - A_sbls%VAL( l ) * SOL( i )
              RES( i ) = RES( i ) + A_sbls%VAL( l ) * SOL( j )
            END DO
            WRITE( out, "( A, ' Fredholm residual ', ES12.4 )" )               &
              prefix, MAXVAL( ABS( RES( : n + A_sbls%m ) ) )
          END IF
        END IF

  110 END IF

!  use an iterative method (this is also used if the direct method cannot
!  provide the Fredholm alternative)
!  . . . . . . . . . . . .

      IF ( .NOT. direct_step ) THEN

!  record the dual gradient gc^d_k = b_F_k of q_k^d(y_F)

!  set the components of b_F_k from the general constraints

        l = 0
        DO j = 1, m_active
          l = l + 1 ; i = C_active( j )
          IF ( i < 0 ) THEN
            GV( l ) = C_l( - i )
          ELSE
            GV( l ) = C_u( i )
          END IF
        END DO

!  and the components from the simple bounds

        DO i = 1, n_active
          l = l + 1 ; j = X_active( i )
          IF ( j < 0 ) THEN
            GV( l ) = X_l( - j )
          ELSE
            GV( l ) = X_u( j )
          END IF
        END DO

!  make a copy of the dual gradient

        GV( : A_sbls%m ) = - GV( : A_sbls%m )
        DV( : A_sbls%m ) = GV( : A_sbls%m )

        GLTR_control = control%GLTR_control
!       GLTR_control%print_level = 1
        GLTR_control%f_0 = zero
        inform%GLTR_inform%status = 1

!  iteration to find the minimizer

        DO
          CALL GLTR_solve( A_sbls%m, big_radius, qt,                           &
                           SOL( n + 1 : n + A_sbls%m ), GV, PV, GLTR_data,     &
                           GLTR_control, inform%GLTR_inform )

!  branch as a result of inform%status

          SELECT CASE( inform%GLTR_inform%status )

!  form the preconditioned gradient

!         CASE( 2, 6 )

!  form the matrix-vector product

          CASE ( 3, 7 )

!  compute pv -> A A^T pv / sigma_current
!  ... first store the vector A^T pv in vt ...

            VT( : n ) = zero
            DO l = 1, A_sbls%ne
              i = A_sbls%row( l ) ; j = A_sbls%col( l )
              VT( j ) = VT( j ) + A_sbls%val( l ) * PV( i )
            END DO

!  ... then overwrite vt with vt / sigma_current ...

            VT( : n ) = VT( : n ) / perturbation

!  ... and finally compute pv = A vt

            PV( : A_sbls%m ) = zero
            DO l = 1, A_sbls%ne
              i = A_sbls%row( l ) ; j = A_sbls%col( l )
              PV( i ) = PV( i ) + A_sbls%val( l ) * VT( j )
            END DO

!  restart

          CASE ( 5 )
             GV( : A_sbls%m ) = DV( : A_sbls%m )

!  successful return

          CASE ( - 30, 0 )

!  compute J^T dv / sigma_current

            SOL( : n ) = zero
            DO l = 1, A_sbls%ne
              i = A_sbls%row( l ) ; j = A_sbls%col( l )
              SOL( j ) = SOL( j ) + A_sbls%val( l ) * SOL( n + i )
            END DO
            SOL( : n ) = SOL( : n ) / perturbation

            EXIT

!  error returns

          CASE DEFAULT
            IF ( printt ) WRITE( out, "( A, ' GLTR_solve exit status = ',      &
           &  I0 ) " ) prefix, inform%GLTR_inform%status
            EXIT
          END SELECT
        END DO
      END IF

!  find the largest sigma in [0, sigma_current ] for which
!    v(sigma) = v_current + ( sigma / sigma_current - 1 ) d_v is in
!  D = { v: (y_l,z_l) >= 0 & (y_u,z_u) <= 0 },
!  or, in the penalty case,
!  D = { v: 0 <= y_l <= rho, - rho <= y_u <= 0, z_l >= 0 & z_u <= 0 }

      new_perturbation = zero

!  components from the general constraints

      obj = zero
      l = n
      DO j = 1, m_active
        l = l + 1 ; i = C_active( j ) ; d_v = SOL( l )
        IF ( ABS( i ) <= dims%c_equality ) THEN
           IF ( i < 0 ) THEN
              obj = obj + ( Y_l( - i ) - d_v ) * C_l( - i )
            ELSE
              obj = obj + ( Y_l( i ) - d_v ) * C_l( i )
            END IF
          CYCLE
        END IF
        IF ( i < 0 ) THEN
          vc = Y_l( - i )
          obj = obj + ( vc - d_v ) * C_l( - i )
          IF ( penalty_objective ) THEN
            IF ( vc < d_v ) THEN
              this_perturbation = perturbation * ( d_v - vc ) / d_v
              IF ( this_perturbation < perturbation )                          &
                new_perturbation = MAX( new_perturbation, this_perturbation )
            ELSE IF ( vc - rho > d_v ) THEN
              this_perturbation = perturbation * ( d_v + rho - vc ) / d_v
              IF ( this_perturbation < perturbation )                          &
                new_perturbation = MAX( new_perturbation, this_perturbation )
            END IF
          ELSE
            IF ( vc < d_v ) THEN
              this_perturbation = perturbation * ( d_v - vc ) / d_v
              IF ( this_perturbation < perturbation )                          &
                new_perturbation = MAX( new_perturbation, this_perturbation )
            END IF
          END IF
        ELSE
          vc = Y_u( i )
          obj = obj + ( vc - d_v ) * C_u( i )
          IF ( penalty_objective ) THEN
            IF ( vc > d_v ) THEN
              this_perturbation = perturbation * ( d_v - vc ) / d_v
              IF ( this_perturbation < perturbation )                          &
                new_perturbation = MAX( new_perturbation, this_perturbation )
            ELSE IF ( vc - rho < d_v ) THEN
              this_perturbation = perturbation * ( d_v + rho - vc ) / d_v
              IF ( this_perturbation < perturbation )                          &
                new_perturbation = MAX( new_perturbation, this_perturbation )
            END IF
          ELSE
            IF ( vc > d_v ) THEN
              this_perturbation = perturbation * ( d_v - vc ) / d_v
              IF ( this_perturbation < perturbation )                          &
                new_perturbation = MAX( new_perturbation, this_perturbation )
            END IF
          END IF
        END IF
      END DO

!  components from the simple bounds

      DO i = 1, n_active
        l = l + 1 ; j = X_active( i ) ; d_v = SOL( l )
        IF ( j < 0 ) THEN
          vc = Z_l( - j )
          obj = obj + ( vc - d_v ) * X_l( - j )
          IF ( vc < d_v ) THEN
            this_perturbation = perturbation * ( d_v - vc ) / d_v
            IF ( this_perturbation < perturbation )                            &
              new_perturbation = MAX( new_perturbation, this_perturbation )
          END IF
        ELSE
          vc = Z_u( j )
          obj = obj + ( vc - d_v ) * X_u( j )
          IF ( d_v < vc ) THEN
            this_perturbation = perturbation * ( d_v - vc ) / d_v
            IF ( this_perturbation < perturbation )                            &
              new_perturbation = MAX( new_perturbation, this_perturbation )
          END IF
        END IF
      END DO

!  find the largest sigma in [0, sigma_current ] for which
!    x(sigma) = d_x + ( sigma_current / sigma ) . ( x_current - d_x ) is in
!  P = { x:  x_l <= x <= x & c_l <= A x <= c_u }
!  or, in the penalty case,
!  P = { x:  x_l <= x <= x }

!  compute the residual r_a of the active constraints and bounds at the
!  current point; the variables before x_l_start and after x_u_end have
!  bounds of zero

      r_a = zero
      DO ii = 1, m_active
        i = C_active( ii )
        IF ( i < 0 ) THEN
          r_a = MAX( r_a, ABS( C( - i ) - C_l( - i ) ) )
        ELSE
          r_a = MAX( r_a, ABS( C( i ) - C_u( i ) ) )
        END IF
      END DO
      DO ii = 1, n_active
        j = X_active( ii )
        IF ( j < 0 ) THEN
          IF ( - j < dims%x_l_start ) THEN
            r_a = MAX( r_a, ABS( X( - j ) ) )
          ELSE
            r_a = MAX( r_a, ABS( X( - j ) - X_l( - j ) ) )
          END IF
        ELSE
          IF ( j > dims%x_u_end ) THEN
            r_a = MAX( r_a, ABS( X( j ) ) )
          ELSE
            r_a = MAX( r_a, ABS( X( j ) - X_u( j ) ) )
          END IF
        END IF
      END DO

!  the general constraints need only be checked if some component of x
!  changes along the extrapolation. The free variables have no bounds, but
!  a change in one of them may lead to a constraint becoming violated

      skip = .TRUE.
      DO j = 1, dims%x_free
        IF ( ABS( X( j ) - SOL( j ) ) > skip_tol( X( j ) ) ) THEN
          skip = .FALSE. ; EXIT
        END IF
      END DO

!  components from the simple bounds

      DO j = dims%x_free + 1, n
        xc = X( j ) ; d_x = SOL( j )
        IF ( ABS( xc - d_x ) > skip_tol( xc ) ) THEN
          skip = .FALSE.
          pxd = perturbation * ( xc - d_x )
          IF ( j <= dims%x_l_start - 1 ) THEN
            IF ( - d_x /= zero ) THEN
              this_perturbation = pxd / ( - d_x )
              IF ( this_perturbation < perturbation )                          &
                new_perturbation = MAX( new_perturbation, this_perturbation )
            END IF
          ELSE IF ( j <= dims%x_u_start - 1 ) THEN
            IF ( X_l( j ) - d_x /= zero ) THEN
              this_perturbation = pxd / ( X_l( j ) - d_x )
              IF ( this_perturbation < perturbation )                          &
                new_perturbation = MAX( new_perturbation, this_perturbation )
            END IF
          ELSE IF ( j <= dims%x_l_end ) THEN
            IF ( X_l( j ) - d_x /= zero ) THEN
              this_perturbation = pxd / ( X_l( j ) - d_x )
              IF ( this_perturbation < perturbation )                          &
                new_perturbation = MAX( new_perturbation, this_perturbation )
            END IF
            IF ( X_u( j ) - d_x /= zero ) THEN
              this_perturbation = pxd / ( X_u( j ) - d_x )
              IF ( this_perturbation < perturbation )                          &
                new_perturbation = MAX( new_perturbation, this_perturbation )
            END IF
          ELSE IF ( j <= dims%x_u_end ) THEN
            IF ( X_u( j ) - d_x /= zero ) THEN
              this_perturbation = pxd / ( X_u( j ) - d_x )
              IF ( this_perturbation < perturbation )                          &
                new_perturbation = MAX( new_perturbation, this_perturbation )
            END IF
          ELSE
            IF ( - d_x /= zero ) THEN
              this_perturbation = pxd / ( - d_x )
              IF ( this_perturbation < perturbation )                          &
                new_perturbation = MAX( new_perturbation, this_perturbation )
            END IF
          END IF
        END IF
      END DO

!  components from the general constraints

      IF ( .NOT. skip ) THEN
        DO i = dims%c_equality + 1, m
          xc = C( i ) ; d_x = zero
          DO l = A_ptr( i ) , A_ptr( i + 1 ) - 1
            d_x = d_x + A_val( l ) * SOL( A_col( l ) )
          END DO
          IF ( ABS( xc - d_x ) > skip_tol( xc ) ) THEN
            pxd = perturbation * ( xc - d_x )
            IF ( i <= dims%c_l_end ) THEN
              IF ( C_l( i ) - d_x /= zero ) THEN
                this_perturbation = pxd / ( C_l( i ) - d_x )
                IF ( this_perturbation < perturbation )                        &
                  new_perturbation = MAX( new_perturbation, this_perturbation )
              END IF
            END IF
            IF ( i >= dims%c_u_start ) THEN
              IF ( C_u( i ) - d_x /= zero ) THEN
                this_perturbation = pxd / ( C_u( i ) - d_x )
                IF ( this_perturbation < perturbation )                        &
                  new_perturbation = MAX( new_perturbation, this_perturbation )
              END IF
            END IF
          END IF
        END DO
      END IF

!  record the optimal solution if we have found it

      IF ( printi ) WRITE( out, "( /, A, '  new quadratic perturbation ',      &
     &   'should be no larger than', ES9.2 )" ) prefix, new_perturbation

!  record whether the optional status arrays are present (they are used in
!  both of the following cases)

      c_stat_required = PRESENT( C_stat )
      x_stat_required = PRESENT( X_stat )

      IF ( new_perturbation <= accept_rel_tol * perturbation ) THEN
        extrapolation_ok = .TRUE.
        perturbation = zero
        IF ( x_stat_required ) X_stat  = 0
        IF ( c_stat_required ) THEN
          C_stat( : dims%c_equality ) = - 1
          C_stat( dims%c_equality + 1 : ) = 0
        END IF

!  compute the new X, Y and Z

        Y( : m ) = zero ; Z( : n ) = zero
        l = n
        DO j = 1, m_active
          l = l + 1 ; i = C_active( j )
          IF ( i < 0 ) THEN
            Y( - i ) = Y_l( - i ) - SOL( l )
            IF ( c_stat_required ) C_stat( - i ) = - 1
          ELSE
            Y( i ) = Y_u( i ) - SOL( l )
            IF ( c_stat_required ) C_stat( i ) = 1
          END IF
        END DO

        DO i = 1, n_active
          l = l + 1 ; j = X_active( i )
          IF ( j < 0 ) THEN
            Z( - j ) = Z_l( - j ) - SOL( l )
            IF ( - j < dims%x_l_start ) THEN
              X( - j ) = zero
            ELSE
              X( - j ) = X_l( - j )
            END IF
            IF ( x_stat_required ) X_stat( - j ) = - 1
          ELSE
            Z( j ) = Z_u( j ) - SOL( l )
            IF ( j > dims%x_u_end ) THEN
              X( j ) = zero
            ELSE
              X( j ) = X_u( j )
            END IF
            IF ( x_stat_required ) X_stat( j ) = 1
          END IF
        END DO

!  the solution at sigma = 0 is infeasible

      ELSE

!  compute the new x = d_x + ( sigma_current / sigma ) . ( x_current - d_x )

        ratio = perturbation / new_perturbation
        DO j = dims%x_free + 1, n
          X( j ) = SOL( j ) + ratio * ( X( j ) - SOL( j ) )
        END DO

!  compute the new v = v_current + ( sigma / sigma_current - 1 ) d_v

        ratio = new_perturbation / perturbation - one

!  components from the general constraints

        l = n
        DO j = 1, m_active
          l = l + 1 ; i = C_active( j )
          IF ( ABS( i ) <= dims%c_equality ) CYCLE
          IF ( i < 0 ) THEN
            Y_l( - i ) = Y_l( - i ) + ratio * SOL( l )
            Y( - i ) = Y_l( - i )
            IF ( c_stat_required ) C_stat( - i ) = - 1
          ELSE
            Y_u( i ) = Y_u( i ) + ratio * SOL( l )
            Y( i ) = Y_u( i )
            IF ( c_stat_required ) C_stat( i ) = 1
          END IF
        END DO

!  components from the simple bounds

        DO i = 1, n_active
          l = l + 1 ; j = X_active( i )
          IF ( j < 0 ) THEN
            Z_l( - j ) = Z_l( - j ) + ratio * SOL( l )
            Z( - j ) = Z_l( - j )
            IF ( x_stat_required ) X_stat( - j ) = - 1
          ELSE
            Z_u( j ) = Z_u( j ) + ratio * SOL( l )
            Z( j ) = Z_u( j )
            IF ( x_stat_required ) X_stat( j ) = 1
          END IF
        END DO

!  record the new maximum perturbation

        perturbation = new_perturbation
      END IF

!  compute the new C

      C = zero
      CALL DQP_AX( m, C, m, A_ptr( m + 1 ) - 1, A_val, A_col, A_ptr,           &
                   n, X, '+ ')

!  compute the objective function value

      IF ( gradient_kind == 0 ) THEN
        inform%obj = f
      ELSE IF ( gradient_kind == 1 ) THEN
        inform%obj = f + SUM( X )
      ELSE
        inform%obj = f + DOT_PRODUCT( X, G )
      END IF
      IF ( penalty_objective ) THEN
        DO i = 1, dims%c_equality
          inform%obj = inform%obj + rho * ABS( C( i ) -  C_l( i ) )
        END DO
        DO i = dims%c_equality + 1, dims%c_l_end
          inform%obj = inform%obj + rho * MAX( zero, C_l( i ) - C( i ) )
        END DO
        DO i = dims%c_u_start, dims%c_u_end
          inform%obj = inform%obj + rho * MAX( zero, C( i ) - C_u( i ) )
        END DO
      END IF

      IF ( printp ) WRITE( out, "( /, A, ' ** leaving DLP_next_perturbation',  &
     &  ' with perturbation =', ES12.4 )" ) prefix, perturbation

      inform%status = GALAHAD_ok

  900 CONTINUE
      RETURN

!  internal function

      CONTAINS

!  the tolerance below which a change in a component of size v is regarded
!  as the effect of rounding errors

        FUNCTION skip_tol( v )
        REAL ( KIND = rp_ ) :: skip_tol
        REAL ( KIND = rp_ ), INTENT( IN ) :: v
#ifdef REAL_32
        skip_tol = thousand * epsmch
#else
        skip_tol = MIN( MAX( skip_rel_tol * ( one + ABS( v ) ),                &
                             skip_kappa * r_a ),                               &
                        skip_cap * ( one + ABS( v ) ) )
#endif
        END FUNCTION skip_tol

!  end of subroutine DLP_next_perturbation

      END SUBROUTINE DLP_next_perturbation

!-*-*-*-*-*-*-*-    D L P _ P O U N C E   S U B R O U T I N E    -*-*-*-*-*-*-*-

      SUBROUTINE DLP_pounce( n, m, dims, A_val, A_col, A_ptr, C_l, C_u,        &
                             X_l, X_u, X, Y, Z, C, gradient_kind, C_stat,      &
                             X_stat, pounce_data, control, inform, optimal, G )

!  Try to find the solution of the LP directly from an approximate solution
!  of the perturbed LP and its active set, as described in DLP_pounce_main.
!  The workspace required is held in pounce_data, which is allocated (as a
!  DLP_pounce_data_type) on first use

!  Arguments:

!  pounce_data is the workspace, which should be the component dlp_pounce of
!   the data structure. It is allocated if it is not already, and should be
!   deallocated by DLP_pounce_terminate
!  the remaining arguments are as for DLP_pounce_main

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: n, m, gradient_kind
      TYPE ( DLP_dims_type ), INTENT( IN ) :: dims
      INTEGER ( KIND = ip_ ), INTENT( IN ), DIMENSION( m + 1 ) :: A_ptr
      INTEGER ( KIND = ip_ ), INTENT( IN ), DIMENSION( A_ptr( m + 1 ) - 1 ) :: &
                                            A_col
      REAL ( KIND = rp_ ), INTENT( IN ), DIMENSION( A_ptr( m + 1 ) - 1 ) ::    &
                                         A_val
      REAL ( KIND = rp_ ), INTENT( IN ), DIMENSION( m ) :: C_l, C_u
      REAL ( KIND = rp_ ), INTENT( IN ), DIMENSION( n ) :: X_l, X_u
      REAL ( KIND = rp_ ), INTENT( INOUT ), DIMENSION( n ) :: X, Z
      REAL ( KIND = rp_ ), INTENT( INOUT ), DIMENSION( m ) :: Y, C
      INTEGER ( KIND = ip_ ), INTENT( INOUT ), DIMENSION( m ) :: C_stat
      INTEGER ( KIND = ip_ ), INTENT( INOUT ), DIMENSION( n ) :: X_stat
      CLASS ( * ), ALLOCATABLE, INTENT( INOUT ) :: pounce_data
      TYPE ( DLP_control_type ), INTENT( IN ) :: control
      TYPE ( DLP_inform_type ), INTENT( INOUT ) :: inform
      LOGICAL, INTENT( OUT ) :: optimal
      REAL ( KIND = rp_ ), INTENT( IN ), OPTIONAL, DIMENSION( n ) :: G

      optimal = .FALSE.

!  allocate the workspace if necessary

      IF ( .NOT. ALLOCATED( pounce_data ) ) THEN
        CALL DLP_pounce_allocate( pounce_data, inform%alloc_status )
        IF ( inform%alloc_status /= 0 ) THEN
          inform%status = GALAHAD_error_allocate
          inform%bad_alloc = 'dlp: data%dlp_pounce'
          RETURN
        END IF
      END IF

!  pounce

      SELECT TYPE ( pounce_data )
      TYPE IS ( DLP_pounce_data_type )
        CALL DLP_pounce_main( n, m, dims, A_val, A_col, A_ptr, C_l, C_u,       &
                              X_l, X_u, X, Y, Z, C, gradient_kind, C_stat,     &
                              X_stat, pounce_data%K_pounce,                    &
                              pounce_data%sls_data, pounce_data%sls_control,   &
                              pounce_data%sls_inform, pounce_data%cqp_control, &
                              pounce_data%cqp_inform, pounce_data%cqp_pounce,  &
                              control, inform, optimal, G = G )
      END SELECT
      RETURN

!  end of subroutine DLP_pounce

      END SUBROUTINE DLP_pounce

!-*-*-*-   D L P _ P O U N C E _ A L L O C A T E   S U B R O U T I N E   -*-*-*-

      SUBROUTINE DLP_pounce_allocate( pounce_data, alloc_status )
#if !defined( __GNUC__ ) || __GNUC__ >= 12
!GCC$ ATTRIBUTES NOINLINE :: DLP_pounce_allocate
#endif

!  Allocate pounce_data as a DLP_pounce_data_type. gfortran builds a default-
!  initialized copy of the type on the stack to do so, and this is kept in a
!  separate (not inlined) procedure so that the copy only occupies the stack
!  while the allocation takes place

!  Dummy arguments

      CLASS ( * ), ALLOCATABLE, INTENT( INOUT ) :: pounce_data
      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: alloc_status

      ALLOCATE( DLP_pounce_data_type :: pounce_data, STAT = alloc_status )
      RETURN

!  end of subroutine DLP_pounce_allocate

      END SUBROUTINE DLP_pounce_allocate

!-*-*-    D L P _ P O U N C E _ T E R M I N A T E   S U B R O U T I N E    -*-*-

      SUBROUTINE DLP_pounce_terminate( pounce_data, status, alloc_status )

!  Deallocate the workspace pounce_data used by DLP_pounce

!  Arguments:

!  pounce_data is the workspace, which should be the component dlp_pounce of
!   the data structure
!  status is set to GALAHAD_ok if the deallocation succeeds, and to
!   GALAHAD_error_deallocate otherwise
!  alloc_status is the status returned by the last deallocation

!  Dummy arguments

      CLASS ( * ), ALLOCATABLE, INTENT( INOUT ) :: pounce_data
      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status, alloc_status

!  Local variables

      INTEGER ( KIND = ip_ ) :: dstat

      status = GALAHAD_ok ; alloc_status = 0
      IF ( .NOT. ALLOCATED( pounce_data ) ) RETURN

!  SLS and K_pounce are normally cleared after each use, but make sure

      SELECT TYPE ( pounce_data )
      TYPE IS ( DLP_pounce_data_type )
        CALL SLS_terminate( pounce_data%sls_data, pounce_data%sls_control,     &
                            pounce_data%sls_inform )
        CALL SPACE_dealloc_smt_type( pounce_data%K_pounce, dstat, alloc_status )
        CALL CQP_pounce_terminate( pounce_data%cqp_pounce, status,             &
                                   alloc_status )
        IF ( status /= GALAHAD_ok ) RETURN
      END SELECT
      DEALLOCATE( pounce_data, STAT = alloc_status )
      IF ( alloc_status /= 0 ) status = GALAHAD_error_deallocate
      RETURN

!  end of subroutine DLP_pounce_terminate

      END SUBROUTINE DLP_pounce_terminate

!-*-*-*-*-*-*-*-*-   D L P _ P O U N C E   S U B R O U T I N E   -*-*-*-*-*-*-*-

      SUBROUTINE DLP_pounce_main( n, m, dims, A_val, A_col, A_ptr, C_l, C_u,   &
                                  X_l, X_u, X, Y, Z, C, gradient_kind, C_stat, &
                                  X_stat, K_pounce, sls_data, sls_control,     &
                                  sls_inform, cqp_control, cqp_inform,         &
                                  cqp_pounce, control, inform, optimal, G )

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-
!
!  Given an approximate solution (x,y,z) of the perturbed LP
!
!    minimize g^T x + 1/2 sigma ||x||^2 s.t. c_l <= A x <= c_u, x_l <= x <= x_u
!
!  together with its active set, try to find the solution of the LP itself
!  (sigma = 0) directly, rather than by extrapolation along a fixed active set
!  (as in DLP_next_perturbation), which may fail when constraints or bounds
!  lie on their bounds without being in the active set. As sigma decreases to
!  zero, the solution of the perturbed problem converges to the solution of
!  the LP of least norm, and this is predicted as follows.
!
!  The predicted active set A comprises the constraints and bounds in the
!  active set, together with those that lie on their bounds to within a
!  small tolerance, and the predicted solution is the point of least norm
!  that satisfies the constraints and bounds in A as equations, i.e.,
!
!    x_B = (the active bounds) and ( I    A_AF^T ) ( x_F ) = (      0       )
!                                   ( A_AF   0   ) ( -w  )   ( b_A - A_AB x_B ),
!
!  where B and F are the fixed and free variables. If x is feasible, the
!  multipliers y_A and dual variables z_B of the correct signs that best
!  satisfy the stationarity condition A_A^T y_A + z_B = g are found (by
!  CQP_pounce_multipliers), and x is accepted as the solution if the
!  stationarity residual is small
!
!  Arguments:
!
!  n, m, dims, A_val, A_col, A_ptr, C_l, C_u, X_l, X_u, X, Y, Z, C,
!   gradient_kind and G are as for DLP_next_perturbation, and X, Y, Z and C
!   hold the solution of the perturbed problem. If optimal is .TRUE., they
!   will have been replaced by the solution of the LP
!  C_stat and X_stat are INTEGER arrays of lengths m and n that hold the
!   active set of the perturbed problem (as described for DLP_solve). If
!   optimal is .TRUE., they will have been replaced by that of the LP
!  control and inform are as for DLP_solve. inform%status will be set to a
!   nonzero value only if an allocation or deallocation error occurs
!  optimal is set .TRUE. if the solution of the LP has been found, and
!   .FALSE. otherwise
!
! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: n, m, gradient_kind
      TYPE ( DLP_dims_type ), INTENT( IN ) :: dims
      INTEGER ( KIND = ip_ ), INTENT( IN ), DIMENSION( m + 1 ) :: A_ptr
      INTEGER ( KIND = ip_ ), INTENT( IN ), DIMENSION( A_ptr( m + 1 ) - 1 ) :: &
                                            A_col
      REAL ( KIND = rp_ ), INTENT( IN ), DIMENSION( A_ptr( m + 1 ) - 1 ) ::    &
                                         A_val
      REAL ( KIND = rp_ ), INTENT( IN ), DIMENSION( m ) :: C_l, C_u
      REAL ( KIND = rp_ ), INTENT( IN ), DIMENSION( n ) :: X_l, X_u
      REAL ( KIND = rp_ ), INTENT( INOUT ), DIMENSION( n ) :: X, Z
      REAL ( KIND = rp_ ), INTENT( INOUT ), DIMENSION( m ) :: Y, C
      INTEGER ( KIND = ip_ ), INTENT( INOUT ), DIMENSION( m ) :: C_stat
      INTEGER ( KIND = ip_ ), INTENT( INOUT ), DIMENSION( n ) :: X_stat
      TYPE ( DLP_control_type ), INTENT( IN ) :: control
      TYPE ( DLP_inform_type ), INTENT( INOUT ) :: inform
      LOGICAL, INTENT( OUT ) :: optimal
      REAL ( KIND = rp_ ), INTENT( IN ), OPTIONAL, DIMENSION( n ) :: G
      TYPE ( SMT_type ), INTENT( INOUT ) :: K_pounce
      TYPE ( SLS_data_type ), INTENT( INOUT ) :: sls_data
      TYPE ( SLS_control_type ), INTENT( INOUT ) :: sls_control
      TYPE ( SLS_inform_type ), INTENT( INOUT ) :: sls_inform
      TYPE ( CQP_control_type ), INTENT( INOUT ) :: cqp_control
      TYPE ( CQP_inform_type ), INTENT( INOUT ) :: cqp_inform
      CLASS ( * ), ALLOCATABLE, INTENT( INOUT ) :: cqp_pounce

!  Local variables

      INTEGER ( KIND = ip_ ) :: i, j, k, l, n_free, m_active, ne, smt_stat
      INTEGER ( KIND = ip_ ) :: alloc_status
      REAL ( KIND = rp_ ) :: bound, c_i, g_max, r_max, tol
      LOGICAL :: success
      INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: C_stat_p
      INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: X_stat_p, FREE
      REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: X_p, C_p, Y_p, Z_p
      REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: GRAD, SOL

!  the relative tolerances used to identify constraints and bounds that lie
!  on their bounds, and to accept the stationarity residual (as for CQP's
!  pounce). The multipliers are computed by BLLS, whose subspace steps are
!  stabilised by a proximal term of weight 100 EPSILON times the square of
!  the largest entry of A (see CQP_pounce_multipliers); BLLS stalls if asked
!  for a projected gradient below that level, so the stationarity tolerance
!  is at least ten times as large (this floor only matters in single
!  precision). Rounding in the multipliers leaves stationarity residuals
!  of order 10^5 EPSILON for problems with a few hundred variables, so
!  the stationarity tolerance is EPSILON^0.6 rather than the EPSILON^0.75
!  used for the active constraints and bounds

      REAL ( KIND = rp_ ), PARAMETER :: tol_act = epsmch ** 0.75_rp_
      REAL ( KIND = rp_ ), PARAMETER ::                                        &
        tol_stat = MAX( epsmch ** 0.6_rp_, thousand * epsmch )

      optimal = .FALSE.
      ALLOCATE( C_stat_p( m ), X_stat_p( n ), FREE( n ), X_p( n ), C_p( m ),   &
                Y_p( m ), Z_p( n ), GRAD( n ), STAT = alloc_status )
      IF ( alloc_status /= 0 ) THEN
        inform%status = GALAHAD_error_allocate
        inform%alloc_status = alloc_status
        inform%bad_alloc = 'dlp: pounce workspace' ; RETURN
      END IF

!  predict the active constraints: equality constraints, those in the active
!  set, and those that lie on one of their bounds

      DO i = 1, m
        c_i = C( i ) ; tol = tol_act * ( one + ABS( c_i ) )
        C_stat_p( i ) = 0
        IF ( i <= dims%c_equality ) THEN
          C_stat_p( i ) = - 1
        ELSE
          IF ( i <= dims%c_l_end ) THEN
            IF ( C_stat( i ) < 0 .OR. c_i - C_l( i ) <= tol )                  &
              C_stat_p( i ) = - 1
          END IF
          IF ( C_stat_p( i ) == 0 .AND. i >= dims%c_u_start ) THEN
            IF ( C_stat( i ) > 0 .OR. C_u( i ) - c_i <= tol )                  &
              C_stat_p( i ) = 1
          END IF
        END IF
      END DO

!  and likewise the active bounds; record the free variables

      n_free = 0
      DO j = 1, n
        tol = tol_act * ( one + ABS( X( j ) ) )
        X_stat_p( j ) = 0
        IF ( j > dims%x_free .AND. j <= dims%x_l_end ) THEN
          IF ( j < dims%x_l_start ) THEN
            bound = zero
          ELSE
            bound = X_l( j )
          END IF
          IF ( X_stat( j ) < 0 .OR. X( j ) - bound <= tol ) THEN
            X_stat_p( j ) = - 1 ; X_p( j ) = bound
          END IF
        END IF
        IF ( X_stat_p( j ) == 0 .AND. j >= dims%x_u_start ) THEN
          IF ( j > dims%x_u_end ) THEN
            bound = zero
          ELSE
            bound = X_u( j )
          END IF
          IF ( X_stat( j ) > 0 .OR. bound - X( j ) <= tol ) THEN
            X_stat_p( j ) = 1 ; X_p( j ) = bound
          END IF
        END IF
        IF ( X_stat_p( j ) == 0 ) THEN
          n_free = n_free + 1 ; FREE( j ) = n_free
        ELSE
          FREE( j ) = 0
        END IF
      END DO

!  count the number of entries in the matrix ( I  A_AF^T ; A_AF  0 )

      m_active = COUNT( C_stat_p /= 0 )
      ne = n_free
      DO i = 1, m
        IF ( C_stat_p( i ) == 0 ) CYCLE
        DO l = A_ptr( i ), A_ptr( i + 1 ) - 1
          IF ( FREE( A_col( l ) ) > 0 ) ne = ne + 1
        END DO
      END DO

!  if there are no free variables, the active bounds determine x

      IF ( n_free > 0 ) THEN
        K_pounce%n = n_free + m_active ; K_pounce%ne = ne
        CALL SMT_put( K_pounce%type, 'COORDINATE', smt_stat )
        ALLOCATE( K_pounce%row( ne ), K_pounce%col( ne ), K_pounce%val( ne ),  &
                  SOL( K_pounce%n ), STAT = alloc_status )
        IF ( alloc_status /= 0 ) THEN
          inform%status = GALAHAD_error_allocate
          inform%alloc_status = alloc_status
          inform%bad_alloc = 'dlp: pounce matrix' ; GO TO 900
        END IF

!  the identity block, and the right-hand side

        DO j = 1, n_free
          K_pounce%row( j ) = j ; K_pounce%col( j ) = j
          K_pounce%val( j ) = one
        END DO
        SOL( : n_free ) = zero
        ne = n_free ; k = n_free
        DO i = 1, m
          IF ( C_stat_p( i ) == 0 ) CYCLE
          k = k + 1
          IF ( C_stat_p( i ) < 0 ) THEN
            SOL( k ) = C_l( i )
          ELSE
            SOL( k ) = C_u( i )
          END IF
          DO l = A_ptr( i ), A_ptr( i + 1 ) - 1
            j = A_col( l )
            IF ( FREE( j ) > 0 ) THEN
              ne = ne + 1
              K_pounce%row( ne ) = k ; K_pounce%col( ne ) = FREE( j )
              K_pounce%val( ne ) = A_val( l )
            ELSE
              SOL( k ) = SOL( k ) - A_val( l ) * X_p( j )
            END IF
          END DO
        END DO

!  solve the system

        CALL SLS_initialize( control%symmetric_linear_solver, sls_data,        &
                             sls_control, sls_inform )
        sls_control%error = - 1 ; sls_control%out = - 1
        sls_control%print_level = 0
        CALL SLS_analyse( K_pounce, sls_data, sls_control, sls_inform )
        IF ( sls_inform%status == GALAHAD_ok )                                 &
          CALL SLS_factorize( K_pounce, sls_data, sls_control, sls_inform )
        IF ( sls_inform%status == GALAHAD_ok )                                 &
          CALL SLS_solve( K_pounce, SOL, sls_data, sls_control, sls_inform )
        success = sls_inform%status == GALAHAD_ok
        CALL SLS_terminate( sls_data, sls_control, sls_inform )
        IF ( .NOT. success ) GO TO 900
        DO j = 1, n
          IF ( FREE( j ) > 0 ) X_p( j ) = SOL( FREE( j ) )
        END DO
      END IF

!  check that x is feasible

      DO j = 1, n
        tol = tol_act * ( one + ABS( X_p( j ) ) )
        IF ( j > dims%x_free .AND. j <= dims%x_l_end ) THEN
          IF ( j < dims%x_l_start ) THEN
            bound = zero
          ELSE
            bound = X_l( j )
          END IF
          IF ( X_p( j ) < bound - tol ) GO TO 900
        END IF
        IF ( j >= dims%x_u_start ) THEN
          IF ( j > dims%x_u_end ) THEN
            bound = zero
          ELSE
            bound = X_u( j )
          END IF
          IF ( X_p( j ) > bound + tol ) GO TO 900
        END IF
      END DO
      DO i = 1, m
        c_i = zero
        DO l = A_ptr( i ), A_ptr( i + 1 ) - 1
          c_i = c_i + A_val( l ) * X_p( A_col( l ) )
        END DO
        C_p( i ) = c_i ; tol = tol_act * ( one + ABS( c_i ) )
        IF ( i <= dims%c_equality ) THEN
          IF ( ABS( c_i - C_l( i ) ) > tol ) GO TO 900
        ELSE
          IF ( i <= dims%c_l_end ) THEN
            IF ( c_i < C_l( i ) - tol ) GO TO 900
          END IF
          IF ( i >= dims%c_u_start ) THEN
            IF ( c_i > C_u( i ) + tol ) GO TO 900
          END IF
        END IF
      END DO

!  find the multipliers and dual variables of the correct signs that best
!  satisfy A_A^T y_A + z_B = g

      IF ( gradient_kind == 0 ) THEN
        GRAD = zero
      ELSE IF ( gradient_kind == 1 ) THEN
        GRAD = one
      ELSE
        GRAD = G( : n )
      END IF
      g_max = MAXVAL( ABS( GRAD ) )
      cqp_control%error = control%error ; cqp_control%out = control%out
      cqp_control%print_level = 0
      cqp_control%space_critical = control%space_critical
      cqp_control%deallocate_error_fatal = control%deallocate_error_fatal
      Y_p = zero ; Z_p = zero
      CALL CQP_pounce_multipliers( n, m, A_val, A_col, A_ptr, C_l, C_u,        &
                                   X_l, X_u, C_stat_p, X_stat_p, GRAD, Y, Z,   &
                                   Y_p, Z_p, tol_stat * ( one + g_max ),       &
                                   cqp_pounce, cqp_control, cqp_inform,        &
                                   success )
      IF ( cqp_inform%status /= GALAHAD_ok ) THEN
        inform%status = cqp_inform%status
        inform%alloc_status = cqp_inform%alloc_status
        inform%bad_alloc = cqp_inform%bad_alloc ; GO TO 900
      END IF
      IF ( .NOT. success ) GO TO 900

!  check that the stationarity residual g - A^T y - z is small

      GRAD = GRAD - Z_p
      DO i = 1, m
        IF ( Y_p( i ) == zero ) CYCLE
        DO l = A_ptr( i ), A_ptr( i + 1 ) - 1
          GRAD( A_col( l ) ) = GRAD( A_col( l ) ) - A_val( l ) * Y_p( i )
        END DO
      END DO
      r_max = MAXVAL( ABS( GRAD ) )
      IF ( r_max > tol_stat * ( one + g_max ) ) GO TO 900

!  the pounce has succeeded

      X = X_p ; C = C_p ; Y = Y_p ; Z = Z_p
      C_stat = C_stat_p ; X_stat = X_stat_p
      optimal = .TRUE.

!  deallocate workspace

  900 CONTINUE
      DEALLOCATE( C_stat_p, STAT = alloc_status )
      DEALLOCATE( X_stat_p, STAT = alloc_status )
      DEALLOCATE( FREE, STAT = alloc_status )
      DEALLOCATE( X_p, STAT = alloc_status )
      DEALLOCATE( C_p, STAT = alloc_status )
      DEALLOCATE( Y_p, STAT = alloc_status )
      DEALLOCATE( Z_p, STAT = alloc_status )
      DEALLOCATE( GRAD, STAT = alloc_status )
      IF ( ALLOCATED( SOL ) ) DEALLOCATE( SOL, STAT = alloc_status )
      IF ( ALLOCATED( K_pounce%row ) )                                         &
        DEALLOCATE( K_pounce%row, STAT = alloc_status )
      IF ( ALLOCATED( K_pounce%col ) )                                         &
        DEALLOCATE( K_pounce%col, STAT = alloc_status )
      IF ( ALLOCATED( K_pounce%val ) )                                         &
        DEALLOCATE( K_pounce%val, STAT = alloc_status )
      IF ( ALLOCATED( K_pounce%type ) )                                        &
        DEALLOCATE( K_pounce%type, STAT = alloc_status )
      RETURN

!  end of subroutine DLP_pounce_main

      END SUBROUTINE DLP_pounce_main

! -----------------------------------------------------------------------------
! =============================================================================
! -----------------------------------------------------------------------------
!              specific interfaces to make calls from C easier
! -----------------------------------------------------------------------------
! =============================================================================
! -----------------------------------------------------------------------------

!-*-*-*-*-  G A L A H A D -  D L P _ i m p o r t _ S U B R O U T I N E -*-*-*-*-

     SUBROUTINE DLP_import( control, data, status, n, m,                       &
                            A_type, A_ne, A_row, A_col, A_ptr )

!  import fixed problem data into internal storage prior to solution.
!  Arguments are as follows:

!  control is a derived type whose components are described in the leading
!   comments to DLP_solve
!
!  data is a scalar variable of type DLP_full_data_type used for internal data
!
!  status is a scalar variable of type default integer that indicates the
!   success or otherwise of the import. Possible values are:
!
!    0. The import was successful, and the package is ready for the solve phase
!
!   -1. An allocation error occurred. A message indicating the offending
!       array is written on unit control.error, and the returned allocation
!       status and a string containing the name of the offending array
!       are held in inform.alloc_status and inform.bad_alloc respectively.
!   -2. A deallocation error occurred.  A message indicating the offending
!       array is written on unit control.error and the returned allocation
!       status and a string containing the name of the offending array
!       are held in inform.alloc_status and inform.bad_alloc respectively.
!  -79. An optional array required by the chosen storage scheme (for example
!       A_ptr for 'SPARSE_BY_ROWS') has not been provided.
!  -90. A storage type does not contain one of the relevant strings 'DENSE',
!       'DENSE_BY_ROWS', 'DENSE_BY_COLUMNS', 'COORDINATE', 'SPARSE_BY_ROWS' or
!       'SPARSE_BY_COLUMNS'.
!
!  n is a scalar variable of type default integer, that holds the number of
!   variables
!
!  m is a scalar variable of type default integer, that holds the number of
!   general linear constraints
!
!  A_type is a character string that specifies the constraint matrix storage
!   scheme used. It should be one of 'coordinate', 'sparse_by_rows',
!   'sparse_by_columns', 'dense', 'dense_by_rows' or 'dense_by_columns';
!   lower or upper case variants are allowed
!
!  A_ne is a scalar variable of type default integer, that holds the number of
!   entries in A in the sparse co-ordinate storage scheme. It need not be set
!  for any of the other schemes.
!
!  A_row is a rank-one array of type default integer, that holds the row
!   indices of A in the sparse co-ordinate storage scheme. It need not be set
!   for any of the other schemes, and in this case can be of length 0
!
!  A_col is a rank-one array of type default integer, that holds the column
!   indices of A in either the sparse co-ordinate, or the sparse row-wise
!   storage scheme. It need not be set when the dense scheme is used, and
!   in this case can be of length 0
!
!  A_ptr is a rank-one array of dimension m+1 and type default integer,
!   that holds the starting position of each row of A, as well as the total
!   number of entries plus one, in the sparse row-wise storage scheme.
!   It need not be set when the other schemes are used, and in this case
!   can be of length 0
!
!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( DLP_control_type ), INTENT( INOUT ) :: control
     TYPE ( DLP_full_data_type ), INTENT( INOUT ) :: data
     INTEGER ( KIND = ip_ ), INTENT( IN ) :: n, m, A_ne
     INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status
     CHARACTER ( LEN = * ), INTENT( IN ) :: A_type
     INTEGER ( KIND = ip_ ), DIMENSION( : ), OPTIONAL, INTENT( IN ) :: A_row
     INTEGER ( KIND = ip_ ), DIMENSION( : ), OPTIONAL, INTENT( IN ) :: A_col
     INTEGER ( KIND = ip_ ), DIMENSION( : ), OPTIONAL, INTENT( IN ) :: A_ptr

!  local variables

     INTEGER ( KIND = ip_ ) :: error
     LOGICAL :: deallocate_error_fatal, space_critical
     CHARACTER ( LEN = 80 ) :: array_name

!  copy control to data

     WRITE( control%out, "( '' )", ADVANCE = 'no') ! prevents ifort bug
     data%dlp_control = control

     error = data%dlp_control%error
     space_critical = data%dlp_control%space_critical
     deallocate_error_fatal = data%dlp_control%deallocate_error_fatal

!  allocate vector space if required

     array_name = 'dlp: data%prob%X'
     CALL SPACE_resize_array( n, data%prob%X,                                  &
            data%dlp_inform%status, data%dlp_inform%alloc_status,              &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%dlp_inform%bad_alloc, out = error )
     IF ( data%dlp_inform%status /= 0 ) GO TO 900

     array_name = 'dlp: data%prob%X_l'
     CALL SPACE_resize_array( n, data%prob%X_l,                                &
            data%dlp_inform%status, data%dlp_inform%alloc_status,              &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%dlp_inform%bad_alloc, out = error )
     IF ( data%dlp_inform%status /= 0 ) GO TO 900

     array_name = 'dlp: data%prob%X_u'
     CALL SPACE_resize_array( n, data%prob%X_u,                                &
            data%dlp_inform%status, data%dlp_inform%alloc_status,              &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%dlp_inform%bad_alloc, out = error )
     IF ( data%dlp_inform%status /= 0 ) GO TO 900

     array_name = 'dlp: data%prob%Z'
     CALL SPACE_resize_array( n, data%prob%Z,                                  &
            data%dlp_inform%status, data%dlp_inform%alloc_status,              &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%dlp_inform%bad_alloc, out = error )
     IF ( data%dlp_inform%status /= 0 ) GO TO 900

     array_name = 'dlp: data%prob%C'
     CALL SPACE_resize_array( m, data%prob%C,                                  &
            data%dlp_inform%status, data%dlp_inform%alloc_status,              &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%dlp_inform%bad_alloc, out = error )
     IF ( data%dlp_inform%status /= 0 ) GO TO 900

     array_name = 'dlp: data%prob%C_l'
     CALL SPACE_resize_array( m, data%prob%C_l,                                &
            data%dlp_inform%status, data%dlp_inform%alloc_status,              &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%dlp_inform%bad_alloc, out = error )
     IF ( data%dlp_inform%status /= 0 ) GO TO 900

     array_name = 'dlp: data%prob%C_u'
     CALL SPACE_resize_array( m, data%prob%C_u,                                &
            data%dlp_inform%status, data%dlp_inform%alloc_status,              &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%dlp_inform%bad_alloc, out = error )
     IF ( data%dlp_inform%status /= 0 ) GO TO 900

     array_name = 'dlp: data%prob%Y'
     CALL SPACE_resize_array( m, data%prob%Y,                                  &
            data%dlp_inform%status, data%dlp_inform%alloc_status,              &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%dlp_inform%bad_alloc, out = error )
     IF ( data%dlp_inform%status /= 0 ) GO TO 900

!  put data into the required components of the qpt storage type

     data%prob%n = n ; data%prob%m = m

!  set A appropriately in the qpt storage type

     SELECT CASE ( STRING_upper_case( A_type ) )
     CASE ( 'coordinate', 'COORDINATE' )
       IF ( .NOT. ( PRESENT( A_row ) .AND. PRESENT( A_col ) ) ) THEN
         data%dlp_inform%status = GALAHAD_error_optional
         GO TO 900
       END IF
       CALL SMT_put( data%prob%A%type, 'COORDINATE',                           &
                     data%dlp_inform%alloc_status )
       IF ( data%dlp_inform%alloc_status /= 0 ) THEN
         data%dlp_inform%status = GALAHAD_error_allocate
         data%dlp_inform%bad_alloc = 'dlp: data%prob%A%type'
         GO TO 900
       END IF
       data%prob%A%n = n ; data%prob%A%m = m
       data%prob%A%ne = A_ne

       array_name = 'dlp: data%prob%A%row'
       CALL SPACE_resize_array( data%prob%A%ne, data%prob%A%row,               &
              data%dlp_inform%status, data%dlp_inform%alloc_status,            &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%dlp_inform%bad_alloc, out = error )
       IF ( data%dlp_inform%status /= 0 ) GO TO 900

       array_name = 'dlp: data%prob%A%col'
       CALL SPACE_resize_array( data%prob%A%ne, data%prob%A%col,               &
              data%dlp_inform%status, data%dlp_inform%alloc_status,            &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%dlp_inform%bad_alloc, out = error )
       IF ( data%dlp_inform%status /= 0 ) GO TO 900

       array_name = 'dlp: data%prob%A%val'
       CALL SPACE_resize_array( data%prob%A%ne, data%prob%A%val,               &
              data%dlp_inform%status, data%dlp_inform%alloc_status,            &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%dlp_inform%bad_alloc, out = error )
       IF ( data%dlp_inform%status /= 0 ) GO TO 900

       IF ( data%f_indexing ) THEN
         data%prob%A%row( : data%prob%A%ne ) = A_row( : data%prob%A%ne )
         data%prob%A%col( : data%prob%A%ne ) = A_col( : data%prob%A%ne )
       ELSE
         data%prob%A%row( : data%prob%A%ne ) = A_row( : data%prob%A%ne ) + 1
         data%prob%A%col( : data%prob%A%ne ) = A_col( : data%prob%A%ne ) + 1
       END IF

     CASE ( 'sparse_by_rows', 'SPARSE_BY_ROWS' )
       IF ( .NOT. ( PRESENT( A_ptr ) .AND. PRESENT( A_col ) ) ) THEN
         data%dlp_inform%status = GALAHAD_error_optional
         GO TO 900
       END IF
       CALL SMT_put( data%prob%A%type, 'SPARSE_BY_ROWS',                       &
                     data%dlp_inform%alloc_status )
       IF ( data%dlp_inform%alloc_status /= 0 ) THEN
         data%dlp_inform%status = GALAHAD_error_allocate
         data%dlp_inform%bad_alloc = 'dlp: data%prob%A%type'
         GO TO 900
       END IF
       data%prob%A%n = n ; data%prob%A%m = m
       IF ( data%f_indexing ) THEN
         data%prob%A%ne = A_ptr( m + 1 ) - 1
       ELSE
         data%prob%A%ne = A_ptr( m + 1 )
       END IF
       array_name = 'dlp: data%prob%A%ptr'
       CALL SPACE_resize_array( m + 1, data%prob%A%ptr,                        &
              data%dlp_inform%status, data%dlp_inform%alloc_status,            &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%dlp_inform%bad_alloc, out = error )
       IF ( data%dlp_inform%status /= 0 ) GO TO 900

       array_name = 'dlp: data%prob%A%col'
       CALL SPACE_resize_array( data%prob%A%ne, data%prob%A%col,               &
              data%dlp_inform%status, data%dlp_inform%alloc_status,            &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%dlp_inform%bad_alloc, out = error )
       IF ( data%dlp_inform%status /= 0 ) GO TO 900

       array_name = 'dlp: data%prob%A%val'
       CALL SPACE_resize_array( data%prob%A%ne, data%prob%A%val,               &
              data%dlp_inform%status, data%dlp_inform%alloc_status,            &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%dlp_inform%bad_alloc, out = error )
       IF ( data%dlp_inform%status /= 0 ) GO TO 900

       IF ( data%f_indexing ) THEN
         data%prob%A%ptr( : m + 1 ) = A_ptr( : m + 1 )
         data%prob%A%col( : data%prob%A%ne ) = A_col( : data%prob%A%ne )
       ELSE
         data%prob%A%ptr( : m + 1 ) = A_ptr( : m + 1 ) + 1
         data%prob%A%col( : data%prob%A%ne ) = A_col( : data%prob%A%ne ) + 1
       END IF

     CASE ( 'SPARSE_BY_COLUMNS' )
       IF ( .NOT. ( PRESENT( A_ptr ) .AND. PRESENT( A_row ) ) ) THEN
         data%dlp_inform%status = GALAHAD_error_optional
         GO TO 900
       END IF
       CALL SMT_put( data%prob%A%type, 'SPARSE_BY_COLUMNS',                    &
                     data%dlp_inform%alloc_status )
       IF ( data%dlp_inform%alloc_status /= 0 ) THEN
         data%dlp_inform%status = GALAHAD_error_allocate
         data%dlp_inform%bad_alloc = 'dlp: data%prob%A%type'
         GO TO 900
       END IF
       data%prob%A%n = n ; data%prob%A%m = m
       IF ( data%f_indexing ) THEN
         data%prob%A%ne = A_ptr( n + 1 ) - 1
       ELSE
         data%prob%A%ne = A_ptr( n + 1 )
       END IF
       array_name = 'dlp: data%prob%A%ptr'
       CALL SPACE_resize_array( n + 1, data%prob%A%ptr,                        &
              data%dlp_inform%status, data%dlp_inform%alloc_status,            &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%dlp_inform%bad_alloc, out = error )
       IF ( data%dlp_inform%status /= 0 ) GO TO 900

       array_name = 'dlp: data%prob%A%row'
       CALL SPACE_resize_array( data%prob%A%ne, data%prob%A%row,               &
              data%dlp_inform%status, data%dlp_inform%alloc_status,            &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%dlp_inform%bad_alloc, out = error )
       IF ( data%dlp_inform%status /= 0 ) GO TO 900

       array_name = 'dlp: data%prob%A%val'
       CALL SPACE_resize_array( data%prob%A%ne, data%prob%A%val,               &
              data%dlp_inform%status, data%dlp_inform%alloc_status,            &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%dlp_inform%bad_alloc, out = error )
       IF ( data%dlp_inform%status /= 0 ) GO TO 900

       IF ( data%f_indexing ) THEN
         data%prob%A%ptr( : n + 1 ) = A_ptr( : n + 1 )
         data%prob%A%row( : data%prob%A%ne ) = A_row( : data%prob%A%ne )
       ELSE
         data%prob%A%ptr( : n + 1 ) = A_ptr( : n + 1 ) + 1
         data%prob%A%row( : data%prob%A%ne ) = A_row( : data%prob%A%ne ) + 1
       END IF

     CASE ( 'dense', 'DENSE', 'DENSE_BY_ROWS' )
       CALL SMT_put( data%prob%A%type, 'DENSE',                                &
                     data%dlp_inform%alloc_status )
       IF ( data%dlp_inform%alloc_status /= 0 ) THEN
         data%dlp_inform%status = GALAHAD_error_allocate
         data%dlp_inform%bad_alloc = 'dlp: data%prob%A%type'
         GO TO 900
       END IF
       data%prob%A%n = n ; data%prob%A%m = m
       data%prob%A%ne = m * n

       array_name = 'dlp: data%prob%A%val'
       CALL SPACE_resize_array( data%prob%A%ne, data%prob%A%val,               &
              data%dlp_inform%status, data%dlp_inform%alloc_status,            &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%dlp_inform%bad_alloc, out = error )
       IF ( data%dlp_inform%status /= 0 ) GO TO 900

     CASE ( 'DENSE_BY_COLUMNS' )
       CALL SMT_put( data%prob%A%type, 'DENSE_BY_COLUMNS',                     &
                     data%dlp_inform%alloc_status )
       IF ( data%dlp_inform%alloc_status /= 0 ) THEN
         data%dlp_inform%status = GALAHAD_error_allocate
         data%dlp_inform%bad_alloc = 'dlp: data%prob%A%type'
         GO TO 900
       END IF
       data%prob%A%n = n ; data%prob%A%m = m
       data%prob%A%ne = m * n

       array_name = 'dlp: data%prob%A%val'
       CALL SPACE_resize_array( data%prob%A%ne, data%prob%A%val,               &
              data%dlp_inform%status, data%dlp_inform%alloc_status,            &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%dlp_inform%bad_alloc, out = error )
       IF ( data%dlp_inform%status /= 0 ) GO TO 900

     CASE DEFAULT
       data%dlp_inform%status = GALAHAD_error_unknown_storage
       GO TO 900
     END SELECT

     status = GALAHAD_ok
     RETURN

!  error returns

 900 CONTINUE
     status = data%dlp_inform%status
     RETURN

!  End of subroutine DLP_import

     END SUBROUTINE DLP_import

!-  G A L A H A D -  D L P _ r e s e t _ c o n t r o l   S U B R O U T I N E  -

     SUBROUTINE DLP_reset_control( control, data, status )

!  reset control parameters after import if required.
!  See DLP_solve for a description of the required arguments

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( DLP_control_type ), INTENT( IN ) :: control
     TYPE ( DLP_full_data_type ), INTENT( INOUT ) :: data
     INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status

!  set control in internal data

     data%dlp_control = control

!  flag a successful call

     status = GALAHAD_ok
     RETURN

!  end of subroutine DLP_reset_control

     END SUBROUTINE DLP_reset_control

!-*-*-*-  G A L A H A D -  D L P _ s o l v e _ q p  S U B R O U T I N E  -*-*-*-

     SUBROUTINE DLP_solve_lp( data, status, G, f, A_val, C_l, C_u,             &
                              X_l, X_u, X, C, Y, Z, X_stat, C_stat )

!  solve the linear programming problem whose structure was previously
!  imported. See DLP_solve for a description of the required arguments.

!--------------------------------
!   D u m m y   A r g u m e n t s
!--------------------------------

!  X is a rank-one array of dimension n and type default
!   real, that holds the vector of the primal variables, x.
!   The j-th component of X, j = 1, ... , n, contains (x)_j.
!
!  G is a rank-one array of dimension n and type default
!   real, that holds the vector of linear terms of the objective, g.
!   The j-th component of G, j = 1, ... , n, contains (g)_j.

     INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status
     TYPE ( DLP_full_data_type ), INTENT( INOUT ) :: data
     REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( IN ) :: G
     REAL ( KIND = rp_ ), INTENT( IN ) :: f
     REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( IN ) :: A_val
     REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( IN ) :: C_l, C_u
     REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( IN ) :: X_l, X_u
     REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( INOUT ) :: X, Y, Z
     REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( OUT ) :: C
     INTEGER ( KIND = ip_ ), INTENT( OUT ), OPTIONAL, DIMENSION( : ) :: C_stat
     INTEGER ( KIND = ip_ ), INTENT( OUT ), OPTIONAL, DIMENSION( : ) :: X_stat

!  local variables

     INTEGER ( KIND = ip_ ) :: m, n
     CHARACTER ( LEN = 80 ) :: array_name

!  recover the dimensions

     m = data%prob%m ; n = data%prob%n

!  save the constant term of the objective function

     data%prob%f = f

!  save the linear term of the objective function

     IF ( COUNT( G( : n ) == zero ) == n ) THEN
       data%prob%gradient_kind = 0
     ELSE IF ( COUNT( G( : n ) == one ) == n ) THEN
       data%prob%gradient_kind = 1
     ELSE
       data%prob%gradient_kind = 2
       array_name = 'dlp: data%prob%G'
       CALL SPACE_resize_array( n, data%prob%G,                                &
              data%dlp_inform%status, data%dlp_inform%alloc_status,            &
              array_name = array_name,                                         &
              deallocate_error_fatal =                                         &
                data%dlp_control%deallocate_error_fatal,                       &
              exact_size = data%dlp_control%space_critical,                    &
              bad_alloc = data%dlp_inform%bad_alloc,                           &
              out = data%dlp_control%error )
       IF ( data%dlp_inform%status /= 0 ) GO TO 900
       data%prob%G( : n ) = G( : n )
     END IF

!  save the lower and upper simple bounds

     data%prob%X_l( : n ) = X_l( : n )
     data%prob%X_u( : n ) = X_u( : n )

!  save the lower and upper constraint bounds

     data%prob%C_l( : m ) = C_l( : m )
     data%prob%C_u( : m ) = C_u( : m )

!  save the initial primal and dual variables and Lagrange multipliers

     data%prob%X( : n ) = X( : n )
     data%prob%Z( : n ) = Z( : n )
     data%prob%Y( : m ) = Y( : m )

!  save the constraint Jacobian entries

     IF ( data%prob%A%ne > 0 )                                                 &
       data%prob%A%val( : data%prob%A%ne ) = A_val( : data%prob%A%ne )

!  call the solver

     CALL DLP_solve( data%prob, data%dlp_data, data%dlp_control,               &
                     data%dlp_inform, C_stat = C_stat, X_stat = X_stat )

!  recover the optimal primal and dual variables, Lagrange multipliers and
!  constraint values

     X( : n ) = data%prob%X( : n )
     Z( : n ) = data%prob%Z( : n )
     Y( : m ) = data%prob%Y( : m )
     C( : m ) = data%prob%C( : m )

     status = data%dlp_inform%status
     RETURN

!  error returns

 900 CONTINUE
     status = data%dlp_inform%status
     RETURN

!  End of subroutine DLP_solve_lp

     END SUBROUTINE DLP_solve_lp

!-  G A L A H A D -  D L P _ i n f o r m a t i o n   S U B R O U T I N E  -

     SUBROUTINE DLP_information( data, inform, status )

!  return solver information during or after solution by DLP
!  See DLP_solve for a description of the required arguments

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( DLP_full_data_type ), INTENT( INOUT ) :: data
     TYPE ( DLP_inform_type ), INTENT( OUT ) :: inform
     INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status

!  recover inform from internal data

     inform = data%dlp_inform

!  flag a successful call

     status = GALAHAD_ok
     RETURN

!  end of subroutine DLP_information

     END SUBROUTINE DLP_information
!  end of module DLP

    END MODULE GALAHAD_DLP_precision
