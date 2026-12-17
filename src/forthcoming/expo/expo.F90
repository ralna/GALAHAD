! THIS VERSION: GALAHAD 5.6 - 2026-12-16 AT 14:34 GMT.

#include "galahad_modules.h"

!-*-*-*-*-*-*-*-*-  G A L A H A D _ E X P O   M O D U L E  *-*-*-*-*-*-*-*-*-*-

!  Copyright reserved, Fowkes/Gould/Montoison/Orban, for GALAHAD productions
!  Principal author: Nick Gould

!  History -
!   originally released as EPF, GALAHAD Version 5.1. May 9th 2024
!   renamed EXPO, GALAHAD Version 5.3. June 15th 2025

!  For full documentation, see
!   http://galahad.rl.ac.uk/galahad-www/specs.html

   MODULE GALAHAD_EXPO_precision

!     --------------------------------------------------------------------
!    |                                                                    |
!    | EXPO, an EXponential Penalty function algorithm for                |
!    |       nonlinearly-constrained Optimization                         |
!    |                                                                    |
!    |   Aim: find a (local) minimizer of the objective f(x)              |
!    |        subject to x^l <= x <= x^u and c^l <= c(x) <= c^u           |
!    |                                                                    |
!    |   by minimizing the exponential penalty/multiplier function        |
!    |                                                                    |
!    |    phi(x,mu) = f(x) + mu sum_j=1^n [ z_j^l(x,mu) + z_j^u(x,mu) ] + |
!    |                     + mu sum_i=1^m [ w_i^l(x,mu) + w_i^u(x,mu) ]   |
!    |                                                                    |
!    |   where z_j^l(x,mu) = v_j^l e^((x_j^l-x_j)/mu)                     |
!    |         z_j^u(x,mu) = v_j^u e^((x_j-x_j^u)/mu)                     |
!    |         y_i^l(x,mu) = w_i^l e^((c_i^l-c_i(x))/mu)                  |
!    |   and   y_i^u(x,mu) = w_i^u e^((c_i(x)-c_i^u)/mu)                  |
!    |                                                                    |
!    |   for a suitable sequence of (mu,v^l,v^u,w^l,w^u) > 0              |
!    |                                                                    |
!     --------------------------------------------------------------------

     USE GALAHAD_CLOCK
     USE GALAHAD_SYMBOLS
     USE GALAHAD_NLPT_precision, ONLY: NLPT_problem_type
     USE GALAHAD_USERDATA_precision
     USE GALAHAD_SPECFILE_precision
     USE GALAHAD_SPACE_precision
     USE GALAHAD_NORMS_precision, ONLY: TWO_NORM, INFINITY_NORM
     USE GALAHAD_STRING, ONLY: STRING_integer_6
     USE GALAHAD_SMT_precision
     USE GALAHAD_BSC_precision
     USE GALAHAD_MOP_precision, ONLY: MOP_Ax
     USE GALAHAD_TRU_precision
     USE GALAHAD_SSLS_precision
!    USE GALAHAD_PSLS_precision

     IMPLICIT NONE

     PRIVATE
     PUBLIC :: EXPO_initialize, EXPO_read_specfile, EXPO_solve,                &
               EXPO_terminate, NLPT_problem_type, USERDATA_type,       &
               EXPO_full_initialize, EXPO_full_terminate, EXPO_import,         &
               EXPO_information, EXPO_solve_hessian_direct, EXPO_reset_control,&
!              EXPO_solve_hessprod_direct, EXPO_solve_hessian_reverse,         &
!              EXPO_solve_hessprod_reverse,                                    &
               SMT_type, SMT_put

!----------------------
!   I n t e r f a c e s
!----------------------

     INTERFACE EXPO_initialize
       MODULE PROCEDURE EXPO_initialize, EXPO_full_initialize
     END INTERFACE EXPO_initialize

     INTERFACE EXPO_terminate
       MODULE PROCEDURE EXPO_terminate, EXPO_full_terminate
     END INTERFACE EXPO_terminate

!----------------------
!   P a r a m e t e r s
!----------------------

     REAL ( KIND = rp_ ), PARAMETER :: zero = 0.0_rp_
     REAL ( KIND = rp_ ), PARAMETER :: half = 0.5_rp_
     REAL ( KIND = rp_ ), PARAMETER :: one = 1.0_rp_
     REAL ( KIND = rp_ ), PARAMETER :: three = 3.0_rp_
     REAL ( KIND = rp_ ), PARAMETER :: ten = 10.0_rp_
     REAL ( KIND = rp_ ), PARAMETER :: point1 = 0.1_rp_

     INTEGER ( KIND = ip_ ), PARAMETER :: iter_advanced_max = 5
     REAL ( KIND = rp_ ), PARAMETER :: epsmch = EPSILON( one )
     REAL ( KIND = rp_ ), PARAMETER :: teeny = TINY( one )
     REAL ( KIND = rp_ ), PARAMETER :: giant = HUGE( one )
     REAL ( KIND = rp_ ), PARAMETER :: exp_arg_tiny = LOG( teeny )
     REAL ( KIND = rp_ ), PARAMETER :: exp_arg_huge = LOG( giant )
     REAL ( KIND = rp_ ), PARAMETER :: infinity = giant

     LOGICAL :: use_cosh = .FALSE.
!    LOGICAL :: use_cosh = .TRUE.
!    LOGICAL :: DEBUG = .FALSE.

!--------------------------------------
!   G l o b a l   P a r a m e t e r s
!--------------------------------------

     LOGICAL, PUBLIC, PROTECTED :: EXPO_available = .TRUE.

!-------------------------------------------------
!  D e r i v e d   t y p e   d e f i n i t i o n s
!-------------------------------------------------

!  - - - - - - - - - - - - - - - - - - - - - - -
!   control derived type with component defaults
!  - - - - - - - - - - - - - - - - - - - - - - -

     TYPE, PUBLIC :: EXPO_control_type

!   error and warning diagnostics occur on stream error

       INTEGER ( KIND = ip_ ) :: error = 6

!   general output occurs on stream out

       INTEGER ( KIND = ip_ ) :: out = 6

!   the level of output required. <= 0 gives no output, = 1 gives a one-line
!    summary for every iteration, = 2 gives a summary of the inner iteration
!    for each iteration, >= 3 gives increasingly verbose (debugging) output

       INTEGER ( KIND = ip_ ) :: print_level = 0

!   any printing will start on this iteration

       INTEGER ( KIND = ip_ ) :: start_print = - 1

!   any printing will stop on this iteration

       INTEGER ( KIND = ip_ ) :: stop_print = - 1

!   the number of iterations between printing

       INTEGER ( KIND = ip_ ) :: print_gap = 1

!   the maximum number of iterations permitted

       INTEGER ( KIND = ip_ ) :: max_it = 100

!   the maximum number of function evaluations permitted

       INTEGER ( KIND = ip_ ) :: max_eval = 10000

!   removal of the file alive_file from unit alive_unit terminates execution

       INTEGER ( KIND = ip_ ) :: alive_unit = 40
       CHARACTER ( LEN = 30 ) :: alive_file = 'ALIVE.d'

!   update the Lagrange multipliers/dual variables from iteration
!    update_multipliers_itmin (<0 means never) and once the primal
!    infeasibility is below update_multipliers_tol

       INTEGER ( KIND = ip_ ) :: update_multipliers_itmin = 0
       REAL ( KIND = rp_ ) :: update_multipliers_tol = infinity

!   any bound larger than infinity in modulus will be regarded as infinite

       REAL ( KIND = rp_ ) :: infinity = ten ** 19

!   the required absolute and relative accuracies for the primal infeasibility

       REAL ( KIND = rp_ ) :: stop_abs_p = epsmch ** ( one / three )
       REAL ( KIND = rp_ ) :: stop_rel_p = epsmch ** ( one / three )

!   the required absolute and relative accuracies for the dual infeasibility

       REAL ( KIND = rp_ ) :: stop_abs_d = epsmch ** ( one / three )
       REAL ( KIND = rp_ ) :: stop_rel_d = epsmch ** ( one / three )

!   the required absolute and relative accuracies for the complementarity

       REAL ( KIND = rp_ ) :: stop_abs_c = epsmch ** ( one / three )
       REAL ( KIND = rp_ ) :: stop_rel_c = epsmch ** ( one / three )

!   the smallest the norm of the step can be before termination

       REAL ( KIND = rp_ ) :: stop_s = epsmch

!   the subproblem minimization that uses GALAHAD TRU will be stopped as 
!    soon as the relative decrease in the subproblem gradient falls below 
!    stop_subproblem_rel. If stop_subproblem_rel is 1.0 or bigger or 0.0 
!    or smaller, this value will be ignored, and the choice of stopping 
!    rule delegated to control_tru%stop_g_relative

       REAL ( KIND = rp_ ) :: stop_subproblem_rel = - one

!   the initial value of the penalty parameter (non-positive sets automatically)

!      REAL ( KIND = rp_ ) :: initial_mu = point1
       REAL ( KIND = rp_ ) :: initial_mu = - one

!   the amount by which the penalty parameter is decreased

       REAL ( KIND = rp_ ) :: mu_reduce = half

!   the smallest value the objective function may take before the problem
!    is marked as unbounded

       REAL ( KIND = rp_ ) :: obj_unbounded = - epsmch ** ( - 2 )

!   try an advanced start at the end of every iteration when the KKT
!    residuals are smaller than %try_advanced_start (-ve means never)

       REAL ( KIND = rp_ ) :: try_advanced_start = ten ** ( - 2 )

!   try an advanced SQP start at the end of every iteration when the KKT
!    residuals are smaller than %try_sqp_start (-ve means never)

       REAL ( KIND = rp_ ) :: try_sqp_start = ten ** ( - 4 )

!  stop the advanced start search once the residuals are sufficientl small

       REAL ( KIND = rp_ ) :: stop_advanced_start = ten ** ( - 8 )

!   the maximum CPU time allowed (-ve means infinite)

       REAL ( KIND = rp_ ) :: cpu_time_limit = - one

!   the maximum elapsed clock time allowed (-ve means infinite)

       REAL ( KIND = rp_ ) :: clock_time_limit = - one

!   is the Hessian matrix of second derivatives available or is access only
!    via matrix-vector products (coming soon)?

       LOGICAL :: hessian_available = .TRUE.

!   use a direct (factorization) or (preconditioned) iterative method
!    (coming soon) to find the search direction

       LOGICAL :: subproblem_direct = .TRUE.

!   if %space_critical true, every effort will be made to use as little
!    space as possible. This may result in longer computation time

       LOGICAL :: space_critical = .FALSE.

!   if %deallocate_error_fatal is true, any array/pointer deallocation error
!    will terminate execution. Otherwise, computation will continue

       LOGICAL :: deallocate_error_fatal = .FALSE.

!  all output lines will be prefixed by %prefix(2:LEN(TRIM(%prefix))-1)
!   where %prefix contains the required string enclosed in
!   quotes, e.g. "string" or 'string'

       CHARACTER ( LEN = 30 ) :: prefix = '""                            '

!  control parameters for BSC

       TYPE ( BSC_control_type ) :: BSC_control

!  control parameters for TRU

       TYPE ( TRU_control_type ) :: TRU_control

!  control parameters for SSLS

       TYPE ( SSLS_control_type ) :: SSLS_control

     END TYPE EXPO_control_type

!  - - - - - - - - - - - - - - - - - - - - - -
!   time derived type with component defaults
!  - - - - - - - - - - - - - - - - - - - - - -

     TYPE, PUBLIC :: EXPO_time_type

!  the total CPU time spent in the package

       REAL ( KIND = sp_ ) :: total = 0.0

!  the CPU time spent preprocessing the problem

       REAL ( KIND = sp_ ) :: preprocess = 0.0

!  the CPU time spent analysing the required matrices prior to factorization

       REAL ( KIND = sp_ ) :: analyse = 0.0

!  the CPU time spent factorizing the required matrices

       REAL ( KIND = sp_ ) :: factorize = 0.0

!  the CPU time spent computing the search direction

       REAL ( KIND = sp_ ) :: solve = 0.0

!  the total clock time spent in the package

       REAL ( KIND = rp_ ) :: clock_total = 0.0

!  the clock time spent preprocessing the problem

       REAL ( KIND = rp_ ) :: clock_preprocess = 0.0

!  the clock time spent analysing the required matrices prior to factorization

       REAL ( KIND = rp_ ) :: clock_analyse = 0.0

!  the clock time spent factorizing the required matrices

       REAL ( KIND = rp_ ) :: clock_factorize = 0.0

!  the clock time spent computing the search direction

       REAL ( KIND = rp_ ) :: clock_solve = 0.0

     END TYPE

!  - - - - - - - - - - - - - - - - - - - - - - -
!   inform derived type with component defaults
!  - - - - - - - - - - - - - - - - - - - - - - -

     TYPE, PUBLIC :: EXPO_inform_type

!  return status. See EXPO_solve for details

       INTEGER ( KIND = ip_ ) :: status = GALAHAD_ok

!  the status of the last attempted allocation/deallocation

       INTEGER ( KIND = ip_ ) :: alloc_status = GALAHAD_ok

!  the name of the array for which an allocation/deallocation error ocurred

       CHARACTER ( LEN = 80 ) :: bad_alloc = REPEAT( ' ', 80 )

!  the name of the user-supplied evaluation routine for which an error ocurred

       CHARACTER ( LEN = 12 ) :: bad_eval = REPEAT( ' ', 12 )

!  the total number of iterations performed

       INTEGER ( KIND = ip_ ) :: iter = 0

!  the total number of evaluations of the objective/constraint functions

       INTEGER ( KIND = ip_ ) :: fc_eval = 0

!  the total number of evaluations of the gradients of the objective/constraints

       INTEGER ( KIND = ip_ ) :: gj_eval = 0

!  the total number of evaluations of the Hessian of the Lagrangian function

       INTEGER ( KIND = ip_ ) :: hl_eval = 0

!  the value of the objective function at the best estimate of the solution
!   determined by EXPO_solve

       REAL ( KIND = rp_ ) :: obj = HUGE( one )

!  the norm of the primal infeasibility at the best estimate of the solution
!    determined by EXPO_solve

       REAL ( KIND = rp_ ) :: primal_infeasibility = HUGE( one )

!  the norm of the dual infeasibility at the best estimate of the solution
!    determined by EXPO_solve

       REAL ( KIND = rp_ ) :: dual_infeasibility = HUGE( one )

!  the norm of the complementary slackness at the best estimate of the solution
!    determined by EXPO_solve

       REAL ( KIND = rp_ ) :: complementary_slackness = HUGE( one )

!  timings (see above)

       TYPE ( EXPO_time_type ) :: time

!  inform parameters for BSC

       TYPE ( BSC_inform_type ) :: BSC_inform

!  inform parameters for TRU

       TYPE ( TRU_inform_type ) :: TRU_inform

!  inform parameters for SSLS

       TYPE ( SSLS_inform_type ) :: SSLS_inform

     END TYPE EXPO_inform_type

!  - - - - - - - - - -
!   data derived type
!  - - - - - - - - - -

     TYPE, PUBLIC :: EXPO_data_type
       INTEGER ( KIND = ip_ ) :: branch = 1
       INTEGER ( KIND = ip_ ) :: eval_status, out, start_print, stop_print
       INTEGER ( KIND = ip_ ) :: print_level, print_gap, jumpto, iter_advanced
       INTEGER ( KIND = ip_ ) :: h_ne, j_ne, jtdzj_ne, np1, npm, npma
       INTEGER ( KIND = ip_ ) :: ne_b, ne_c
       INTEGER ( KIND = ip_ ) :: n_c_l, n_c_u, n_x_l, n_x_u, n_c
       INTEGER ( KIND = ip_ ) :: n_j_l, n_j_u, n_i_l, n_i_u, n_b

       REAL :: time_start, time_record, time_now
       REAL ( KIND = rp_ ) :: clock_start, clock_record, clock_now
       REAL ( KIND = rp_ ) :: mu, max_mu, stop_p, stop_d, stop_c, f_old
       REAL ( KIND = rp_ ) :: old_primal_infeasibility, rnorm, rnorm_old
       REAL ( KIND = rp_ ) :: f_0, c_0, clock_0

       LOGICAL :: printi, printt, printm, printw, printd
       LOGICAL :: print_iteration_header, print_1st_header
       LOGICAL :: set_printi, set_printt, set_printm, set_printw, set_printd
       LOGICAL :: reverse_fc, reverse_gj, reverse_hl
       LOGICAL :: reverse_hprod, reverse_prec
       LOGICAL :: constrained, map_h_to_jtj, no_bounds, header, update_vw
       LOGICAL :: eval_fc, eval_gj, eval_hl, initialize_munu, update_munu
       LOGICAL :: use_advanced, try_sqp, use_sqp, got_fc_0

       CHARACTER ( LEN = 1 ) :: negcur, bndry, perturb, hard, adv

!  workspace arrays

       INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: X_status
       INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: C_status
       INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: X_index
       INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: C_index
       INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: H_map
       INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: Dz_map
       REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: Dy
       REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: Dz
       REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: W
       REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: V_l
       REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: V_u
       REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: W_l
       REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: W_u
       REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: Y_l
       REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: Y_u
       REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: Z_l
       REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: Z_u
       REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: MU_l
       REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: MU_u
       REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: NU_l
       REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: NU_u

       REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: R
       REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: X_old
       REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: C_old
       REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: G_old
       REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: Y_l_old
       REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: Y_u_old
       REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: Z_l_old
       REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: Z_u_old
       REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: J_old
       REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: H_old

!  local copy of control parameters

       TYPE ( EXPO_control_type ) :: control

!  penalty-function problem data

       TYPE ( NLPT_problem_type ) :: expo

!  J(transpose) if required

       TYPE ( SMT_type ) :: JT

!  data for BSC

       TYPE ( BSC_data_type ) :: BSC_data

!  data for TRU

       TYPE ( TRU_data_type ) :: TRU_data

!  SSLS_data

       TYPE ( SMT_type ) :: B_ssls
       TYPE ( SMT_type ) :: C_ssls
       TYPE ( SSLS_data_type ) :: SSLS_data

     END TYPE EXPO_data_type

     TYPE, PUBLIC :: EXPO_full_data_type
       LOGICAL :: f_indexing = .TRUE.
       TYPE ( EXPO_data_type ) :: EXPO_data
       TYPE ( EXPO_control_type ) :: EXPO_control
       TYPE ( EXPO_inform_type ) :: EXPO_inform
       TYPE ( NLPT_problem_type ) :: nlp
       TYPE ( USERDATA_type ) :: userdata
     END TYPE EXPO_full_data_type

   CONTAINS

!-*-*-  G A L A H A D -  E X P O _ I N I T I A L I Z E  S U B R O U T I N E  -*-

     SUBROUTINE EXPO_initialize( data, control, inform )

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!   Provide default values for EXPO controls

!   Arguments:

!   data     private internal data
!   control  a structure containing control information. See preamble
!   inform   a structure containing output information. See preamble

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( EXPO_data_type ), INTENT( INOUT ) :: data
     TYPE ( EXPO_control_type ), INTENT( OUT ) :: control
     TYPE ( EXPO_inform_type ), INTENT( OUT ) :: inform

!-----------------------------------------------
!   L o c a l   V a r i a b l e s
!-----------------------------------------------

     TYPE ( EXPO_inform_type ) :: inform_initial

!  initialize inform

     inform = inform_initial

!  initalize BSC components

     CALL BSC_initialize( data%BSC_data, control%BSC_control,                  &
                          inform%BSC_inform )
     control%BSC_control%prefix = '" - BSC:"                     '

!  initalize TRU components

     CALL TRU_initialize( data%TRU_data, control%TRU_control,                  &
                          inform%TRU_inform )
     control%TRU_control%prefix = '" - TRU:"                     '

!  initial private data. Set branch for initial entry

     data%branch = 1

     RETURN

!  End of subroutine EXPO_initialize

     END SUBROUTINE EXPO_initialize

!- G A L A H A D -  E X P O _ F U L L _ I N I T I A L I Z E  S U B R O U T I N E

     SUBROUTINE EXPO_full_initialize( data, control, inform )

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!   Provide default values for EXPO controls

!   Arguments:

!   data     private internal data
!   control  a structure containing control information. See preamble
!   inform   a structure containing output information. See preamble

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( EXPO_full_data_type ), INTENT( INOUT ) :: data
     TYPE ( EXPO_control_type ), INTENT( OUT ) :: control
     TYPE ( EXPO_inform_type ), INTENT( OUT ) :: inform

     CALL EXPO_initialize( data%expo_data, control, inform )

!  copy inform to data

     data%expo_inform = inform

     RETURN

!  End of subroutine EXPO_full_initialize

     END SUBROUTINE EXPO_full_initialize

!-*-*-*-*-   E X P O _ R E A D _ S P E C F I L E  S U B R O U T I N E  -*-*-*-*-

     SUBROUTINE EXPO_read_specfile( control, device, alt_specname )

!  Reads the content of a specification file, and performs the assignment of
!  values associated with given keywords to the corresponding control parameters

!  The default values as given by EXPO_initialize could (roughly)
!  have been set as:

! BEGIN EXPO SPECIFICATIONS (DEFAULT)
!  error-printout-device                           6
!  printout-device                                 6
!  alive-device                                    40
!  print-level                                     0
!  start-print                                     -1
!  stop-print                                      -1
!  iterations-between-printing                     1
!  maximum-number-of-iterations                    100
!  maximum-number-of-evaluations                   10000
!  update-multipliers-from-iteration               0
!  infinity-value                                  1.0D+19
!  absolute-primal-accuracy                        6.0555D-6
!  relative-primal-accuracy                        6.0555D-6
!  absolute-dual-accuracy                          6.0555D-6
!  relative-dual-accuracy                          6.0555D-6
!  absolute-complementary-slackness-accuracy       6.0555D-6
!  relative-complementary-slackness-accuracy       6.0555D-6
!  minimum-step-allowed                            2.0D-16
!  relative-subproblem-accuracy                    -1.0
!  initial-penalty-parameter                       1.0D-1
!  penalty-parameter-reduction-factor              0.5
!  update-multipliers-feasibility-tolerance        1.0D+20
!  minimum-objective-before-unbounded              -1.0D+32
!  try-advanced-start-tolerance                    1.0D-2
!  try-sqp-start-tolerance                         1.0D-4
!  stop-advanced-start-tolerance                   1.0D-8
!  maximum-cpu-time-limit                          -1.0
!  maximum-clock-time-limit                        -1.0
!  hessian-available                               yes
!  sub-problem-direct                              no
!  space-critical                                  no
!  deallocate-error-fatal                          no
!  alive-filename                                  ALIVE.d
! END EXPO SPECIFICATIONS

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( EXPO_control_type ), INTENT( INOUT ) :: control
     INTEGER ( KIND = ip_ ), INTENT( IN ) :: device
     CHARACTER( LEN = * ), OPTIONAL :: alt_specname

!  Programming: Nick Gould and Ph. Toint, January 2002.

!-----------------------------------------------
!   L o c a l   V a r i a b l e s
!-----------------------------------------------

     INTEGER ( KIND = ip_ ), PARAMETER :: error = 1
     INTEGER ( KIND = ip_ ), PARAMETER :: out = error + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: print_level = out + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: start_print = print_level + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: stop_print = start_print + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: print_gap = stop_print + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: max_it = print_gap + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: max_eval = max_it + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: update_multipliers_itmin             &
                                            = max_eval + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: alive_unit                           &
                                            = update_multipliers_itmin + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: infinity = alive_unit + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: stop_abs_p = infinity + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: stop_rel_p = stop_abs_p + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: stop_abs_d = stop_rel_p + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: stop_rel_d = stop_abs_d + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: stop_abs_c = stop_rel_d + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: stop_rel_c = stop_abs_c + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: stop_s = stop_rel_c + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: stop_subproblem_rel = stop_s + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: initial_mu = stop_subproblem_rel + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: mu_reduce = initial_mu + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: update_multipliers_tol               &
                                            = mu_reduce + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: obj_unbounded                        &
                                            = update_multipliers_tol + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: try_advanced_start                   &
                                            = obj_unbounded + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: try_sqp_start = try_advanced_start + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: stop_advanced_start                  &
                                            = try_sqp_start + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: cpu_time_limit                       &
                                            = stop_advanced_start + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: clock_time_limit = cpu_time_limit + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: hessian_available                    &
                                            = clock_time_limit + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: subproblem_direct                    &
                                            = hessian_available + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: space_critical = subproblem_direct + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: deallocate_error_fatal               &
                                            = space_critical + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: alive_file                           &
                                            = deallocate_error_fatal + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: prefix = alive_file + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: lspec = prefix
     CHARACTER( LEN = 4 ), PARAMETER :: specname = 'EXPO'
     TYPE ( SPECFILE_item_type ), DIMENSION( lspec ) :: spec

!  Define the keywords

     spec%keyword = ''

!  Integer key-words

     spec( error )%keyword = 'error-printout-device'
     spec( out )%keyword = 'printout-device'
     spec( print_level )%keyword = 'print-level'
     spec( start_print )%keyword = 'start-print'
     spec( stop_print )%keyword = 'stop-print'
     spec( print_gap )%keyword = 'iterations-between-printing'
     spec( max_it )%keyword = 'maximum-number-of-iterations'
     spec( max_eval )%keyword = 'maximum-number-of-evaluations'
     spec( update_multipliers_itmin )%keyword                                  &
       = 'update-multipliers-from-iteration'
     spec( alive_unit )%keyword = 'alive-device'

!  Real key-words

     spec( infinity )%keyword = 'infinity-value'
     spec( stop_abs_p )%keyword = 'absolute-primal-accuracy'
     spec( stop_rel_p )%keyword = 'relative-primal-accuracy'
     spec( stop_abs_d )%keyword = 'absolute-dual-accuracy'
     spec( stop_rel_d )%keyword = 'relative-dual-accuracy'
     spec( stop_abs_c )%keyword = 'absolute-complementary-slackness-accuracy'
     spec( stop_rel_c )%keyword = 'relative-complementary-slackness-accuracy'
     spec( stop_s )%keyword = 'minimum-steplength-allowed'
     spec( stop_subproblem_rel )%keyword = 'relative-subproblem-accuracy'
     spec( initial_mu )%keyword = 'initial-penalty-parameter'
     spec( mu_reduce )%keyword = 'penalty-parameter-reduction-factor'
     spec( update_multipliers_tol )%keyword                                    &
       = 'update-multipliers-feasibility-tolerance'
     spec( obj_unbounded )%keyword = 'minimum-objective-before-unbounded'
     spec( try_advanced_start )%keyword = 'try-advanced-start-tolerance'
     spec( try_sqp_start )%keyword = 'try-sqp-start-tolerance'
     spec( stop_advanced_start )%keyword = 'stop-advanced-start-tolerance'
     spec( cpu_time_limit )%keyword = 'maximum-cpu-time-limit'
     spec( clock_time_limit )%keyword = 'maximum-clock-time-limit'

!  Logical key-words

     spec( hessian_available )%keyword = 'hessian-available'
     spec( subproblem_direct )%keyword = 'sub-problem-direct'
     spec( space_critical )%keyword = 'space-critical'
     spec( deallocate_error_fatal )%keyword = 'deallocate-error-fatal'

!  Character key-words

     spec( alive_file )%keyword = 'alive-filename'
     spec( prefix )%keyword = 'output-line-prefix'

!  Read the specfile

     IF ( PRESENT( alt_specname ) ) THEN
       CALL SPECFILE_read( device, alt_specname, spec, lspec, control%error )
     ELSE
       CALL SPECFILE_read( device, specname, spec, lspec, control%error )
     END IF

!  Interpret the result

!  Set integer values

     CALL SPECFILE_assign_value( spec( error ),                                &
                                 control%error,                                &
                                 control%error )
     CALL SPECFILE_assign_value( spec( out ),                                  &
                                 control%out,                                  &
                                 control%error )
     CALL SPECFILE_assign_value( spec( print_level ),                          &
                                 control%print_level,                          &
                                 control%error )
     CALL SPECFILE_assign_value( spec( start_print ),                          &
                                 control%start_print,                          &
                                 control%error )
     CALL SPECFILE_assign_value( spec( stop_print ),                           &
                                 control%stop_print,                           &
                                 control%error )
     CALL SPECFILE_assign_value( spec( print_gap ),                            &
                                 control%print_gap,                            &
                                 control%error )
     CALL SPECFILE_assign_value( spec( max_it ),                               &
                                 control%max_it,                               &
                                 control%error )
     CALL SPECFILE_assign_value( spec( max_eval ),                             &
                                 control%max_eval,                             &
                                 control%error )
     CALL SPECFILE_assign_value( spec( update_multipliers_itmin ),             &
                                 control%update_multipliers_itmin,             &
                                 control%error )
     CALL SPECFILE_assign_value( spec( alive_unit ),                           &
                                 control%alive_unit,                           &
                                 control%error )

!  Set real values

     CALL SPECFILE_assign_value( spec( infinity ),                             &
                                 control%infinity,                             &
                                 control%error )
     CALL SPECFILE_assign_value( spec( stop_abs_p ),                           &
                                 control%stop_abs_p,                           &
                                 control%error )
     CALL SPECFILE_assign_value( spec( stop_rel_p ),                           &
                                 control%stop_rel_p,                           &
                                 control%error )
     CALL SPECFILE_assign_value( spec( stop_abs_d ),                           &
                                 control%stop_abs_d,                           &
                                 control%error )
     CALL SPECFILE_assign_value( spec( stop_rel_d ),                           &
                                 control%stop_rel_d,                           &
                                 control%error )
     CALL SPECFILE_assign_value( spec( stop_abs_c ),                           &
                                 control%stop_abs_c,                           &
                                 control%error )
     CALL SPECFILE_assign_value( spec( stop_rel_c ),                           &
                                 control%stop_rel_c,                           &
                                 control%error )
     CALL SPECFILE_assign_value( spec( stop_s ),                               &
                                 control%stop_s,                               &
                                 control%error )
     CALL SPECFILE_assign_value( spec( stop_subproblem_rel ),                  &
                                 control%stop_subproblem_rel,                  &
                                 control%error )
     CALL SPECFILE_assign_value( spec( initial_mu ),                           &
                                 control%initial_mu,                           &
                                 control%error )
     CALL SPECFILE_assign_value( spec( mu_reduce ),                            &
                                 control%mu_reduce,                            &
                                 control%error )
     CALL SPECFILE_assign_value( spec( update_multipliers_tol ),               &
                                 control%update_multipliers_tol,               &
                                 control%error )
     CALL SPECFILE_assign_value( spec( obj_unbounded ),                        &
                                 control%obj_unbounded,                        &
                                 control%error )
     CALL SPECFILE_assign_value( spec( try_advanced_start ),                   &
                                 control%try_advanced_start,                   &
                                 control%error )
     CALL SPECFILE_assign_value( spec( try_sqp_start ),                        &
                                 control%try_sqp_start,                        &
                                 control%error )
     CALL SPECFILE_assign_value( spec( stop_advanced_start ),                  &
                                 control%stop_advanced_start,                  &
                                 control%error )
     CALL SPECFILE_assign_value( spec( cpu_time_limit ),                       &
                                 control%cpu_time_limit,                       &
                                 control%error )
     CALL SPECFILE_assign_value( spec( clock_time_limit ),                     &
                                 control%clock_time_limit,                     &
                                 control%error )

!  Set logical values

     CALL SPECFILE_assign_value( spec( hessian_available ),                    &
                                 control%hessian_available,                    &
                                 control%error )
     CALL SPECFILE_assign_value( spec( subproblem_direct ),                    &
                                 control%subproblem_direct,                    &
                                 control%error )
     CALL SPECFILE_assign_value( spec( space_critical ),                       &
                                 control%space_critical,                       &
                                 control%error )
     CALL SPECFILE_assign_value( spec( deallocate_error_fatal ),               &
                                 control%deallocate_error_fatal,               &
                                 control%error )

!  Set character values

     CALL SPECFILE_assign_value( spec( alive_file ),                           &
                                 control%alive_file,                           &
                                 control%error )
     CALL SPECFILE_assign_value( spec( prefix ),                               &
                                 control%prefix,                               &
                                 control%error )

!  read the controls for any auxiliary modules used

     IF ( PRESENT( alt_specname ) ) THEN
       CALL BSC_read_specfile( control%BSC_control, device,                    &
              alt_specname = TRIM( alt_specname ) // '-BSC' )
       CALL TRU_read_specfile( control%TRU_control, device,                    &
              alt_specname = TRIM( alt_specname ) // '-TRU' )
       CALL SSLS_read_specfile( control%SSLS_control, device,                  &
             alt_specname = TRIM( alt_specname ) // '-SSLS' )
     ELSE
       CALL BSC_read_specfile( control%BSC_control, device )
       CALL TRU_read_specfile( control%TRU_control, device )
       CALL SSLS_read_specfile( control%SSLS_control, device )
     END IF

     RETURN

!  End of subroutine EXPO_read_specfile

     END SUBROUTINE EXPO_read_specfile

!-*-*-*-  G A L A H A D -  E X P O _ s o l v e  S U B R O U T I N E  -*-*-*-

     SUBROUTINE EXPO_solve( nlp, control, inform, data, userdata,              &
                            eval_FC, eval_GJ, eval_HL, eval_HLPROD, eval_PREC )

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!  EXPO_solve, an exponential penalty function algorithm to find a local
!    minimizer of a given objective where the variables are required to
!    satisfy (nonlinear) constraints

!  *-*-*-*-*-*-*-*-*-*-*-*-  A R G U M E N T S  -*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*
!
!  For full details see the specification sheet for GALAHAD_EXPO.
!
!  ** NB. default real/complex means double precision real/complex in
!  ** GALAHAD_EXPO_precision
!
! nlp is a scalar variable of type NLPT_problem_type that is used to
!  hold data about the objective function. Relevant components are
!
!  n is a scalar variable of type default integer, that holds the number of
!   variables
!
!  m is a scalar variable of type default integer, that holds the number of
!   general constraints
!
!  H is scalar variable of type SMT_TYPE that holds the Hessian matrix H
!   of the Lagrangian, H(x) - sum_{i=1}^m y_i H_i(x) fof given x and y.
!   The following components are used here:
!
!   H%type is an allocatable array of rank one and type default character, that
!    is used to indicate the storage scheme used. If the dense storage scheme
!    is used, the first five components of H%type must contain the string DENSE.
!    For the sparse co-ordinate scheme, the first ten components of H%type must
!    contain the string COORDINATE, for the sparse row-wise storage scheme, the
!    first fourteen components of H%type must contain the string SPARSE_BY_ROWS,
!    and for the diagonal storage scheme, the first eight components of H%type
!    must contain the string DIAGONAL.
!
!    For convenience, the procedure SMT_put may be used to allocate sufficient
!    space and insert the required keyword into H%type. For example, if nlp is
!    of derived type packagename_problem_type and involves a Hessian we wish to
!    store using the co-ordinate scheme, we may simply
!
!         CALL SMT_put( nlp%H%type, 'COORDINATE' )
!
!    See the documentation for the galahad package SMT for further details on
!    the use of SMT_put.

!   H%ne is a scalar variable of type default integer, that holds the number of
!    entries in the  lower triangular part of H in the sparse co-ordinate
!    storage scheme. It need not be set for any of the other three schemes.
!
!   H%val is a rank-one allocatable array of type default real, that holds
!    the values of the entries of the lower triangular part of the Hessian
!    matrix H in any of the available storage schemes.
!
!   H%row is a rank-one allocatable array of type default integer, that holds
!    the row indices of the lower triangular part of H in the sparse
!    co-ordinate storage scheme. It need not be allocated for any of the other
!    three schemes.
!
!   H%col is a rank-one allocatable array variable of type default integer,
!    that holds the column indices of the lower triangular part of H in either
!    the sparse co-ordinate, or the sparse row-wise storage scheme. It need not
!    be allocated when the dense or diagonal storage schemes are used.
!
!   H%ptr is a rank-one allocatable array of dimension n+1 and type default
!    integer, that holds the starting position of  each row of the lower
!    triangular part of H, as well as the total number of entries plus one,
!    in the sparse row-wise storage scheme. It need not be allocated when the
!    other schemes are used.
!
!  G is a rank-one allocatable array of dimension n and type default real,
!   that holds the gradient g of the objective function. The j-th component of
!   G, j = 1,  ... ,  n, contains g_j.
!
!  f is a scalar variable of type default real, that holds the value of
!   the objective function.
!
!  J is scalar variable of type SMT_TYPE that holds the Jacobian matrix
!   J(x) = nabla c(x), i.e., J_i,j(x) = d r_i(x) / d x_j. The following
!   components are used here:
!
!   J%type is an allocatable array of rank one and type default character, that
!    is used to indicate the storage scheme used. If the dense storage scheme
!    is used, the first five components of J%type must contain the string DENSE.
!    For the sparse co-ordinate scheme, the first ten components of J%type must
!    contain the string COORDINATE, and for the sparse row-wise storage scheme,
!    the first fourteen components of J%type must contain the string
!    SPARSE_BY_ROWS.
!
!    For convenience, the procedure SMT_put may be used to allocate sufficient
!    space and insert the required keyword into J%type. For example, if nlp is
!    of derived type packagename_problem_type and involves a Jacobian we wish
!    to store using the co-ordinate scheme, we may simply
!
!         CALL SMT_put( nlp%J%type, 'COORDINATE', stat )
!
!    See the documentation for the galahad package SMT for further details on
!    the use of SMT_put.

!   J%ne is a scalar variable of type default integer, that holds the number
!    of entries in the Jacobian J(x) in the sparse co-ordinate storage scheme.
!    It need not be set for any of the other two schemes.
!
!   J%val is a rank-one allocatable array of type default real, that holds
!    the values of the entries in the Jacobian J(x) in any of the available
!    storage schemes.
!
!   J%row is a rank-one allocatable array of type default integer, that holds
!    the row indices in the Jacobian J(x) in the sparse co-ordinate storage
!    scheme. It need not be allocated for any of the other two schemes.
!
!   J%col is a rank-one allocatable array variable of type default integer,
!    that holds the column indices of the Jacobian J(x) in either
!    the sparse co-ordinate, or the sparse row-wise storage scheme.
!    It need not be allocated when the dense scheme is used.
!
!   J%ptr is a rank-one allocatable array of dimension m+1 and type default
!    integer, that holds the starting position of each row of Jacobian J(x),
!    as well as J%ptr(m+1) = the total number of entries plus one, in the
!    sparse row-wise storage scheme. It need not be allocated when the other
!    schemes are used.
!
!  X_l is a rank-one allocatable array of dimension n and type default real,
!   that holds the values x_l of the lower bounds on the optimization
!   variables x. The j-th component of X_l, j = 1, ... , n, contains (x_l)j.
!
!  X_u is a rank-one allocatable array of dimension n and type default real,
!   that holds the values x_u of the upper bounds on the optimization
!   variables x. The j-th component of X_u, j = 1, ... , n, contains (x_u)j.
!
!  C_l is a rank-one allocatable array of dimension m and type default real,
!   that holds the values c_l of the lower bounds on the constraint functions
!   c(x). The i-th component of C_l, i = 1, ... , m, contains (c_l)i.
!
!  C_u is a rank-one allocatable array of dimension m and type default real,
!   that holds the values c_u of the upper bounds on the constraint functions
!   c(x). The i-th component of C_u, i = 1, ... , m, contains (c_u)i.
!
!  C is a rank-one allocatable array of dimension m and type default real,
!   that holds the values c(x) of the constraints. 
!   The i-th component of C, i = 1, ... , m, contains c_i(x).
!
!  X is a rank-one allocatable array of dimension n and type default real,
!   that holds the values x of the optimization variables. 
!   The j-th component of X, j = 1, ... , n, contains x_j.
!
!  Y is a rank-one allocatable array of dimension m and type default real,
!   that holds the values y of the Lagrange multipliers. 
!   The i-th component of Y, i = 1, ... , m, contains y_i.
!
!  Z is a rank-one allocatable array of dimension n and type default real,
!   that holds the values z of the duall optimization variables. 
!   The j-th component of Z, j = 1, ... , n, contains z_j.
!
!  GL is a rank-one allocatable array of dimension n and type default real,
!   that holds the gradient gL of the Lagrangian function. The j-th component 
!   of GL, j = 1,  ... ,  n, contains gL_j.
!
!  pname is a scalar variable of type default character and length 10, which
!   contains the ``name'' of the problem for printing. The default ``empty''
!   string is provided.
!
!  VNAMES is a rank-one allocatable array of dimension n and type default
!   character and length 10, whose j-th entry contains the ``name'' of the j-th
!   variable for printing. This is only used  if ``debug''printing
!   control%print_level > 4) is requested, and will be ignored if the array is
!   not allocated.
!
!  CNAMES is a rank-one allocatable array of dimension m and type default
!   character and length 10, whose i-th entry contains the ``name'' of the i-th
!   constraint for printing. This is only used  if ``debug''printing
!   control%print_level > 4) is requested, and will be ignored if the array is
!   not allocated.
!
! control is a scalar variable of type EXPO_control_type. See EXPO_control_type
!  in the module specification statements above for details
!
! inform is a scalar variable of type EXPO_inform_type. See EXPO_inform_type
!  in the module specification statements above for details.
!
!  On initial entry, inform%status should be set to 1. On exit, the following
!   inform%status will have been set as follows:
!
!     0. The run was succesful
!
!    -1. An allocation error occurred. A message indicating the offending
!        array is written on unit control%error, and the returned allocation
!        status and a string containing the name of the offending array
!        are held in inform%alloc_status and inform%bad_alloc respectively.
!    -2. A deallocation error occurred.  A message indicating the offending
!        array is written on unit control%error and the returned allocation
!        status and a string containing the name of the offending array
!        are held in inform%alloc_status and inform%bad_alloc respectively.
!    -3. The restriction nlp%n > 0 or requirement that prob%H_type contains
!        its relevant string 'DENSE', 'COORDINATE', 'SPARSE_BY_ROWS'
!          or 'DIAGONAL' has been violated.
!    -4. One or more of the simple bound restrictions (x_l)_i <= (x_u)_i
!        is violated.
!    -7. The objective function appears to be unbounded from below
!    -9. The analysis phase of the factorization failed; the return status
!        from the factorization package is given in the component
!        inform%factor_status
!   -10. The factorization failed; the return status from the factorization
!        package is given in the component inform%factor_status.
!   -11. The solution of a set of linear equations using factors from the
!        factorization package failed; the return status from the factorization
!        package is given in the component inform%factor_status.
!   -16. The problem is so ill-conditioned that further progress is impossible.
!   -18. Too many iterations have been performed. This may happen if
!        control%max_it is too small, but may also be symptomatic of
!        a badly scaled problem.
!   -19. The CPU time limit has been reached. This may happen if
!        control%cpu_time_limit is too small, but may also be symptomatic of
!        a badly scaled problem.
!   -40. The user has forced termination of solver by removing the file named
!        control%alive_file from unit unit control%alive_unit.
!   -84. Too many evaluations have been performed. This may happen if
!        control%max_it is too small, but may also be symptomatic of
!        a badly scaled problem.
!
!     2. The user should compute the objective function value f(x) and the
!        constraint function values c(x) at the point x indicated in nlp%X
!        and then re-enter the subroutine. The required values should be set in
!        nlp%f and nlp%C respectively, and data%eval_status should be set to 0.
!        If the user is unable to evaluate f(x) and/or c(x)  - for instance, if
!        any of the functions is undefined at x - the user need not set nlp%f
!        or nlp%C, but should then set data%eval_status to a non-zero value.
!     3. The user should compute the gradient of the objective function
!        nabla_x f(x) at the point x indicated in nlp%X  and the Jacobian of
!        the constraints nabla_x c(x) and then re-enter the subroutine. The
!        value of the i-th component of the gradient should be set in nlp%G(i),
!        for i = 1, ..., n, while the nonzeros of the Jacobian should be set
!        in nlp%J%val in the same order as in the storage scheme already
!        established in nlp%J,, and data%eval_status should be set to 0. If the
!        user is unable to evaluate any of the components of the gradient or
!        Jacobian - for instance if a component of the gradient or Jacobian
!        is undefined at x - the user need not set nlp%G or nlp%J%val, but
!        should then set data%eval_status to a non-zero value.
!     4. The user should compute the Hessian of the Lagrangian function
!        nabla_xx f(x) - sum_i=1^m y_i c_i(x) at the point x indicated in nlp%X
!        and y = - nlp%Y (note the sign) and then re-enter the subroutine. The
!        nonzeros of the Hessian should be set in nlp%H%val in the same order
!        as in the storage scheme already established in nlp%H, and
!        data%eval_status should be set to 0. If the user is unable to
!        evaluate a component of the Hessian
!        - for instance, if a component of the Hessian is undefined at x - the
!        user need not set nlp%H%val, but should then set data%eval_status to
!        a non-zero value.
!     5. The user should compute each of the gradient, Jacobian and Hessian
!        as described in 3 and 4 above, and then re-enter the subroutine
!        with data%eval_status set to 0. If the user is unable to evaluate
!        any of this data, nlp%G, nlp%J%val and nlp%H%val need not be set but
!        then data%eval_status should be set to a non-zero value.
!     6. The user should compute the product
!        ( nabla_xx f(x) - sum_i=1^m y_i c_i(x) ) v of the Hessian of the
!        Lagrangian function nabla_xx f(x) - sum_i=1^m y_i c_i(x) at the point
!        x indicated in nlp%X with the vector v, and add the result to the
!        vector u and then re-enter the subroutine. The vectors u and v are
!        given in data%U and data%V respectively, the resulting vector u +
!        nabla_xx f(x)v should be set in data%U and  data%eval_status should
!        be set to 0. If the user is unable to evaluate the product - for
!        instance, if a component of the Hessian is undefined at x - the user
!        need not alter data%U, but should then set data%eval_status to a
!        non-zero value.
!    [7. The user should compute the product u = P(x)v of their preconditioner
!        P(x) at the point x indicated in nlp%X with the vector v and then
!        re-enter the subroutine. The vectors v is given in data%V, the
!        resulting vector u = P(x)v should be set in data%U and
!        data%eval_status should be set to 0. If the user is unable to evaluate
!        the product - for instance, if a component of the preconditioner is
!        undefined at x - the user need not set data%U, but should then set
!        data%eval_status to a non-zero value. *** IGNORE - NOT IMPLEMENTED ***]
!
!  data is a scalar variable of type EXPO_data_type used for internal data.
!
!  userdata is a scalar variable of type USERDATA_type which may be
!   used to pass user data to and from the eval_* subroutines (see below)
!   Available components which may be allocated as required are:
!
!    integer is a rank-one allocatable array of type default integer.
!    real is a rank-one allocatable array of type default real
!    complex is a rank-one allocatable array of type default comple.
!    character is a rank-one allocatable array of type default character.
!    logical is a rank-one allocatable array of type default logical.
!    integer_pointer is a rank-one pointer array of type default integer.
!    real_pointer is a rank-one pointer array of type default  real
!    complex_pointer is a rank-one pointer array of type default complex.
!    character_pointer is a rank-one pointer array of type default character.
!    logical_pointer is a rank-one pointer array of type default logical.
!
!  eval_FC is an optional subroutine which if present must have the arguments
!   given below (see the interface blocks). The value of the objective
!   function f(x) evaluated at x=X must be returned in f, and the status
!   variable set to 0. If C is present, the values of the constraint functions
!   c(x) evaluated at x=X must be returned in C, and the status variable set
!   to 0. If the evaluation is impossible at X, status should
!   be set to a nonzero value. If eval_FC is not present, EXPO_solve will
!   return to the user with inform%status = 2 each time an evaluation is
!   required.
!
!  eval_GJ is an optional subroutine which if present must have the arguments
!   given below (see the interface blocks). If G is present, the components of
!   the gradient nabla_x f(x) of the objective function evaluated at x=X
!   must be returned in G. If GJ is present, the nonzeros of the Jacobian
!   nabla_x c(x) evaluated at x=X must be returned in J_val in the same
!   order as presented in nlp%J, and the status variable set to 0.
!   If the evaluation is impossible at x=X, status should be set to a
!   nonzero value. If eval_GJ is not present, EXPO_solve will return to the
!   user with inform%status = 3 or 5 each time an evaluation is required.
!
!  eval_HL is an optional subroutine which if present must have the arguments
!   given below (see the interface blocks). The nonzeros of the Hessian
!   nabla_xx f(x) - sum_i=1^m y_i c_i(x) of the Lagrangian function evaluated
!   at x=X and y=Y must be returned in H_val in the same order as presented in
!   nlp%H, and the status variable set to 0. If the evaluation is impossible
!   at X and Y, status should be set to a nonzero value. If eval_HL is not 
!   present, EXPO_solve will return to the user with inform%status = 4 or 5 
!   each time an evaluation is required. If the optional argument no_f is
!   PRESENT and .TRUE., the nonzeros of the Hessian of the objective function
!   should not be included, i.e., only - sum_i=1^m y_i nabla_xx c_i(x) should
!   be included
!
!  eval_GL is an optional subroutine which if present must have the arguments
!   given below (see the interface blocks). The gradient 
!   nabla_x f(x) - sum_i=1^m y_i c_i(x) of the Lagrangian function evaluated
!   at x=X and y=Y must be returned in GL, and the status variable set to 0. 
!   If the evaluation is impossible at X, status should be set to a nonzero 
!   value. If eval_GL is not present, EXPO_solve will return to the user with 
!   inform%status = xx or yy each time an evaluation is required.
!
!  eval_JPROD is an optional subroutine which if present must have the
!   arguments given below (see the interface blocks). The sum u + J(x) v,
!   (when transpose=.FALSE.) or u + J^T(x) v (when transpose=.TRUE.)
!   of the Jacobian (or its transpose) evaluated  at x=X with the vector v=V
!   and the vector u=U must be returned in U, and the status variable set to 0.
!   If the evaluation is impossible at X, status should be set to a nonzero
!   value. If eval_JPROD is not present, EXPO_solve will return to the user
!   with inform%status = zz each time an evaluation is required. The Jacobian
!   has already been evaluated or used at x=X if got_j is .TRUE.
!
!  eval_HLPROD is an optional subroutine which if present must have
!   the arguments given below (see the interface blocks). The sum
!   u + nabla_xx ( f(x) - sum_i=1^m y_i c_i(x) ) v of the product of the Hessian
!   nabla_xx f(x) + sum_i=1^m y_i c_i(x) of the Lagrangian function evaluated
!   at x=X and y=Y with the vector v=V and the vector u=U must be returned in U,
!   and the status variable set to 0. If the evaluation is impossible at X,
!   status should be set to a nonzero value. If eval_HPROD is not present,
!   EXPO_solve will return to the user with inform%status = 6 each time an
!   evaluation is required.
!
!  eval_PREC is an optional subroutine which if present must have the arguments
!   given below (see the interface blocks). The product u = P(x) v of the
!   user's preconditioner P(x) evaluated at x=X with the vector v=V, the result
!   u must be retured in U, and the status variable set to 0. If the evaluation
!   is impossible at X, status should be set to a nonzero value. If eval_PREC
!   is not present, EXPO_solve will return to the user with inform%status = 7
!   each time an evaluation is required.
!
!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( NLPT_problem_type ), INTENT( INOUT ) :: nlp
     TYPE ( EXPO_control_type ), INTENT( IN ) :: control
     TYPE ( EXPO_inform_type ), INTENT( INOUT ) :: inform
     TYPE ( EXPO_data_type ), INTENT( INOUT ) :: data
     TYPE ( USERDATA_type ), INTENT( INOUT ) :: userdata
     OPTIONAL :: eval_FC, eval_GJ, eval_HL, eval_HLPROD, eval_PREC

!----------------------------------
!   I n t e r f a c e   B l o c k s
!----------------------------------

     INTERFACE
       SUBROUTINE eval_FC( status, X, userdata, f, C )
       USE GALAHAD_USERDATA_precision
       INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status
       REAL ( kind = rp_ ), DIMENSION( : ), INTENT( IN ) :: X
       REAL ( kind = rp_ ), OPTIONAL, INTENT( OUT ) :: f
       REAL ( kind = rp_ ), DIMENSION( : ), OPTIONAL, INTENT( OUT ) :: C
       TYPE ( USERDATA_type ), INTENT( INOUT ) :: userdata
       END SUBROUTINE eval_FC

       SUBROUTINE eval_GJ( status, X, userdata, G, J_val )
       USE GALAHAD_USERDATA_precision
       INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status
       REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( IN ) :: X
       REAL ( KIND = rp_ ), DIMENSION( : ), OPTIONAL, INTENT( OUT ) :: G
       REAL ( KIND = rp_ ), DIMENSION( : ), OPTIONAL, INTENT( OUT ) :: J_val
       TYPE ( USERDATA_type ), INTENT( INOUT ) :: userdata
       END SUBROUTINE eval_GJ

       SUBROUTINE eval_HL( status, X, Y, userdata, H_val )
       USE GALAHAD_USERDATA_precision
       INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status
       REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( IN ) :: X, Y
       REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( OUT ) :: H_val
       TYPE ( USERDATA_type ), INTENT( INOUT ) :: userdata
       END SUBROUTINE eval_HL

       SUBROUTINE eval_HLPROD( status, X, Y, userdata, U, V, got_h )
       USE GALAHAD_USERDATA_precision
       INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status
       REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( IN ) :: X, Y
       REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( INOUT ) :: U
       REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( IN ) :: V
       TYPE ( USERDATA_type ), INTENT( INOUT ) :: userdata
       LOGICAL, OPTIONAL, INTENT( IN ) :: got_h
       END SUBROUTINE eval_HLPROD

       SUBROUTINE eval_PREC( status, X, userdata, U, V )
       USE GALAHAD_USERDATA_precision
       INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status
       REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( OUT ) :: U
       REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( IN ) :: V, X
       TYPE ( USERDATA_type ), INTENT( INOUT ) :: userdata
       END SUBROUTINE eval_PREC
     END INTERFACE

!-----------------------------------------------
!   L o c a l   V a r i a b l e s
!-----------------------------------------------

     INTEGER ( KIND = ip_ ) :: i, ii, ic, ir, j, k, l
     REAL ( KIND = rp_ ) :: penalty_term, arg, exp_arg, vcosh, wcosh
     REAL ( KIND = rp_ ) :: primal, dual, primal_infeasibility, mu_init
     REAL ( KIND = rp_ ) :: dual_infeasibility, complementary_slackness
     LOGICAL :: alive, negval
     CHARACTER ( LEN = 80 ) :: array_name

!  prefix for all output

     CHARACTER ( LEN = LEN( TRIM( control%prefix ) ) - 2 ) :: prefix
     IF ( LEN( TRIM( control%prefix ) ) > 2 )                                  &
       prefix = control%prefix( 2 : LEN( TRIM( control%prefix ) ) - 1 )

!  branch to different sections of the code depending on input status

     IF ( inform%status < 1 ) THEN
       CALL CPU_time( data%time_start ) ; CALL CLOCK_time( data%clock_start )
       GO TO 990
     END IF
     IF ( inform%status == 1 ) data%branch = 10

     SELECT CASE ( data%branch )
     CASE ( 10 )  ! initialization
       GO TO 10
     CASE ( 210 ) ! function and derivative evaluations
       GO TO 210
     CASE ( 420 ) ! Hessian evaluation
       GO TO 420
     CASE ( 430 ) ! objective and constraint evaluation
       GO TO 430
     CASE ( 440 ) ! gradient and Jacobian evaluation
       GO TO 440
     END SELECT

!  =================
!  0. Initialization
!  =================

  10 CONTINUE
     CALL CPU_time( data%time_start ) ; CALL CLOCK_time( data%clock_start )

!  ensure that input parameters are within allowed ranges

     IF ( nlp%n <= 0 .OR. nlp%m < 0 ) THEN
       inform%status = GALAHAD_error_restrictions
       GO TO 990
     END IF

!  is the problem constrained?

     data%constrained = nlp%m > 0

!  check that the simple bounds are consistent

     DO i = 1, nlp%n
       IF ( nlp%X_l( i ) > nlp%X_u( i ) ) THEN
         inform%status = GALAHAD_error_bad_bounds
         GO TO 990
       END IF
     END DO

     IF ( data%constrained ) THEN
       DO i = 1, nlp%m
         IF ( nlp%C_l( i ) > nlp%C_u( i ) ) THEN
           inform%status = GALAHAD_error_bad_bounds
           GO TO 990
         END IF
       END DO
     END IF

!  set the initial penalty parameter

     data%mu = MAX( control%initial_mu, epsmch )

!  has the problem bounds?

     data%n_c_l = COUNT( nlp%C_l >= - control%infinity )
     data%n_c_u = COUNT( nlp%C_u <= control%infinity )
     data%n_x_l = COUNT( nlp%X_l >= - control%infinity )
     data%n_x_u = COUNT( nlp%X_u <= control%infinity )
     data%n_c = data%n_c_l + data%n_c_u + data%n_x_l + data%n_x_u
     data%no_bounds = data%n_c == 0
     data%np1 = nlp%n + 1 ; data%npm = nlp%n + data%n_c

!  allocate workspace for the problem:

     data%expo%n = nlp%n
     data%expo%pname = 'EXPO      '

!  dual variable estimates for the simple-bound constraints

     array_name = 'EXPO: data%Z_l'
     CALL SPACE_resize_array( nlp%n, data%Z_l, inform%status,                  &
            inform%alloc_status, array_name = array_name,                      &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            bad_alloc = inform%bad_alloc, out = control%error )
     IF ( inform%status /= 0 ) GO TO 980

     array_name = 'EXPO: data%Z_u'
     CALL SPACE_resize_array( nlp%n, data%Z_u, inform%status,                  &
            inform%alloc_status, array_name = array_name,                      &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            bad_alloc = inform%bad_alloc, out = control%error )
     IF ( inform%status /= 0 ) GO TO 980

     array_name = 'EXPO: data%NU_l'
     CALL SPACE_resize_array( nlp%n, data%NU_l, inform%status,                 &
            inform%alloc_status, array_name = array_name,                      &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            bad_alloc = inform%bad_alloc, out = control%error )
     IF ( inform%status /= 0 ) GO TO 980

     array_name = 'EXPO: data%NU_u'
     CALL SPACE_resize_array( nlp%n, data%NU_u, inform%status,                 &
            inform%alloc_status, array_name = array_name,                      &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            bad_alloc = inform%bad_alloc, out = control%error )
     IF ( inform%status /= 0 ) GO TO 980

     array_name = 'EXPO: data%V_l'
     CALL SPACE_resize_array( nlp%n, data%V_l, inform%status,                  &
            inform%alloc_status, array_name = array_name,                      &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            bad_alloc = inform%bad_alloc, out = control%error )
     IF ( inform%status /= 0 ) GO TO 980

     array_name = 'EXPO: data%V_u'
     CALL SPACE_resize_array( nlp%n, data%V_u, inform%status,                  &
            inform%alloc_status, array_name = array_name,                      &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            bad_alloc = inform%bad_alloc, out = control%error )
     IF ( inform%status /= 0 ) GO TO 980

     array_name = 'EXPO: nlp%Z'
     CALL SPACE_resize_array( nlp%n, nlp%Z, inform%status,                     &
            inform%alloc_status, array_name = array_name,                      &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            bad_alloc = inform%bad_alloc, out = control%error )
     IF ( inform%status /= 0 ) GO TO 980

     array_name = 'EXPO: data%Dz'
     CALL SPACE_resize_array( nlp%n, data%Dz, inform%status,                   &
            inform%alloc_status, array_name = array_name,                      &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            bad_alloc = inform%bad_alloc, out = control%error )
     IF ( inform%status /= 0 ) GO TO 980

!  Lagrange multiplier estimates for the general constraints

     array_name = 'EXPO: data%Y_l'
     CALL SPACE_resize_array( nlp%m, data%Y_l, inform%status,                  &
            inform%alloc_status, array_name = array_name,                      &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            bad_alloc = inform%bad_alloc, out = control%error )
     IF ( inform%status /= 0 ) GO TO 980

     array_name = 'EXPO: data%Y_u'
     CALL SPACE_resize_array( nlp%m, data%Y_u, inform%status,                  &
            inform%alloc_status, array_name = array_name,                      &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            bad_alloc = inform%bad_alloc, out = control%error )
     IF ( inform%status /= 0 ) GO TO 980

     array_name = 'EXPO: data%MU_l'
     CALL SPACE_resize_array( nlp%m, data%MU_l, inform%status,                 &
            inform%alloc_status, array_name = array_name,                      &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            bad_alloc = inform%bad_alloc, out = control%error )
     IF ( inform%status /= 0 ) GO TO 980

     array_name = 'EXPO: data%MU_u'
     CALL SPACE_resize_array( nlp%m, data%MU_u, inform%status,                 &
            inform%alloc_status, array_name = array_name,                      &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            bad_alloc = inform%bad_alloc, out = control%error )
     IF ( inform%status /= 0 ) GO TO 980

     array_name = 'EXPO: data%W_l'
     CALL SPACE_resize_array( nlp%m, data%W_l, inform%status,                  &
            inform%alloc_status, array_name = array_name,                      &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            bad_alloc = inform%bad_alloc, out = control%error )
     IF ( inform%status /= 0 ) GO TO 980

     array_name = 'EXPO: data%W_u'
     CALL SPACE_resize_array( nlp%m, data%W_u, inform%status,                  &
            inform%alloc_status, array_name = array_name,                      &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            bad_alloc = inform%bad_alloc, out = control%error )
     IF ( inform%status /= 0 ) GO TO 980

     array_name = 'EXPO: nlp%Y'
     CALL SPACE_resize_array( nlp%m, nlp%Y, inform%status,                     &
            inform%alloc_status, array_name = array_name,                      &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            bad_alloc = inform%bad_alloc, out = control%error )
     IF ( inform%status /= 0 ) GO TO 980

     array_name = 'EXPO: data%Dy'
     CALL SPACE_resize_array( nlp%m, data%Dy, inform%status,                   &
            inform%alloc_status, array_name = array_name,                      &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            bad_alloc = inform%bad_alloc, out = control%error )
     IF ( inform%status /= 0 ) GO TO 980

     array_name = 'EXPO: data%expo%X'
     CALL SPACE_resize_array( nlp%n, data%expo%X, inform%status,               &
            inform%alloc_status, array_name = array_name,                      &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            bad_alloc = inform%bad_alloc, out = control%error )
     IF ( inform%status /= 0 ) GO TO 980

     array_name = 'EXPO: data%expo%G'
     CALL SPACE_resize_array( nlp%n, data%expo%G, inform%status,               &
            inform%alloc_status, array_name = array_name,                      &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            bad_alloc = inform%bad_alloc, out = control%error )
     IF ( inform%status /= 0 ) GO TO 980

     array_name = 'EXPO: nlp%gL'
     CALL SPACE_resize_array( nlp%n, nlp%gL, inform%status,                    &
            inform%alloc_status, array_name = array_name,                      &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            bad_alloc = inform%bad_alloc, out = control%error )
     IF ( inform%status /= 0 ) GO TO 980

!  X_status( j ), j = 1, ..., n, will contain the status of the
!  j-th variable as the current iteration progresses. Possible values
!  are 0 if the variable lies away from its bounds, 1 and 2 if it lies
!  on its lower or upper bounds (respectively) - these may be problem
!  bounds or trust-region bounds, and 3 or 4 if the variable is fixed

     array_name = 'EXPO: data%X_status'
     CALL SPACE_resize_array( nlp%n, data%X_status, inform%status,             &
            inform%alloc_status, array_name = array_name,                      &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            bad_alloc = inform%bad_alloc, out = control%error )
     IF ( inform%status /= 0 ) GO TO 980

!  C_status( i ), i = 1, ..., m, will contain the status of the
!  i-th constraiunt as the current iteration progresses. Possible values
!  are 0 if the constraint lies away from its bounds, 1 and 2 if it lies
!  on its lower or upper bounds (respectively), and 3 if the constraint 
!  is fixed

     array_name = 'EXPO: data%C_status'
     CALL SPACE_resize_array( nlp%m, data%C_status, inform%status,             &
            inform%alloc_status, array_name = array_name,                      &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            bad_alloc = inform%bad_alloc, out = control%error )
     IF ( inform%status /= 0 ) GO TO 980

!  choose starting values for the dual variables and Lagrange multipliers
!  (to do properly!)

     data%Z_l( : nlp%n ) = one ; data%Z_u( : nlp%n ) = one
     data%Y_l( : nlp%m ) = one ; data%Y_u( : nlp%m ) = one

!  ensure that the data is consistent

     data%control = control

!  decide how much reverse communication is required

!    IF ( data%constrained ) THEN
       data%reverse_fc = .NOT. PRESENT( eval_FC )
       data%reverse_gj = .NOT. PRESENT( eval_GJ )
       IF ( data%control%hessian_available ) THEN
         data%reverse_hl = .NOT. PRESENT( eval_HL )
       ELSE
         data%control%subproblem_direct = .FALSE.
         data%reverse_hl = .FALSE.
       END IF
       data%reverse_hprod = .NOT. PRESENT( eval_HLPROD )
!    END IF
     data%reverse_prec = .NOT. PRESENT( eval_PREC )
     data%map_h_to_jtj = data%control%hessian_available

!  control the output printing

     IF ( data%control%start_print < 0 ) THEN
       data%start_print = - 1
     ELSE
       data%start_print = data%control%start_print
     END IF

     IF ( data%control%stop_print < 0 ) THEN
       data%stop_print = data%control%max_it + 1
     ELSE
       data%stop_print = data%control%stop_print
     END IF

     IF ( control%print_gap < 2 ) THEN
       data%print_gap = 1
     ELSE
       data%print_gap = control%print_gap
     END IF

     data%out = data%control%out
     data%print_1st_header = .TRUE.

!  basic single line of output per iteration

     data%set_printi = data%out > 0 .AND. data%control%print_level >= 1

!  as per printi, but with additional timings for various operations

     data%set_printt = data%out > 0 .AND. data%control%print_level >= 2

!  as per printt with a few more scalars

     data%set_printm = data%out > 0 .AND. data%control%print_level >= 3

!  as per printw with a few vectors

     data%set_printw = data%out > 0 .AND. data%control%print_level >= 4

!  full debug printing

     data%set_printd = data%out > 0 .AND. data%control%print_level > 10

!  set iteration-specific print controls

     IF ( inform%iter >= data%start_print .AND.                                &
          inform%iter < data%stop_print .AND.                                  &
          MOD( inform%iter + 1 - data%start_print, data%print_gap ) == 0 ) THEN
       data%printi = data%set_printi ; data%printt = data%set_printt
       data%printm = data%set_printm ; data%printw = data%set_printw
       data%printd = data%set_printd
       data%print_level = data%control%print_level
     ELSE
       data%printi = .FALSE. ; data%printt = .FALSE.
       data%printm = .FALSE. ; data%printw = .FALSE. ; data%printd = .FALSE.
       data%print_level = 0
     END IF

!  create a file which the user may subsequently remove to cause
!  immediate termination of a run

     IF ( control%alive_unit > 0 ) THEN
      INQUIRE( FILE = control%alive_file, EXIST = alive )
      IF ( .NOT. alive ) THEN
         OPEN( control%alive_unit, FILE = control%alive_file,                  &
               FORM = 'FORMATTED', STATUS = 'REPLACE' )
         REWIND control%alive_unit
         WRITE( control%alive_unit, "( ' GALAHAD rampages onwards ' )" )
         CLOSE( control%alive_unit )
       END IF
     END IF

!  make sure that the supplied sqp start control is no larger than the
!  advanced start one

     data%control%try_sqp_start = MIN( data%control%try_sqp_start,             &
                                       data%control%try_advanced_start )

!  record the number of nonzeros in the lower triangle of the Hessian (there
!  are none if the Hessian is only available via products)

     IF ( data%control%hessian_available ) THEN
       SELECT CASE ( SMT_get( nlp%H%type ) )
       CASE ( 'COORDINATE' )
         data%h_ne = nlp%H%ne
       CASE ( 'SPARSE_BY_ROWS' )
         data%h_ne = nlp%H%PTR( nlp%n + 1 ) - 1
       CASE ( 'DENSE' )
         data%h_ne = nlp%n * ( nlp%n + 1 ) / 2
       CASE DEFAULT
         data%h_ne = nlp%n
       END SELECT
     ELSE
       data%h_ne = 0
     END IF

!  record the number of nonzeros in the constraint Jacobian

     SELECT CASE ( SMT_get( nlp%J%type ) )
     CASE ( 'COORDINATE' )
       data%J_ne = nlp%J%ne
     CASE ( 'SPARSE_BY_ROWS' )
       data%J_ne = nlp%J%ptr( nlp%m + 1 ) - 1
     CASE ( 'DENSE' )
       data%J_ne = nlp%m * nlp%n
     END SELECT

     nlp%H%m = nlp%n ; nlp%H%n = nlp%n ; nlp%H%ne = data%h_ne

!  set up data structure to record the assembled Hessian of the penalty
!  function, if required. Firstly, compute the number of nonzeros in J(x)

     IF ( data%control%subproblem_direct ) THEN
       nlp%J%n = nlp%n ; nlp%J%m = nlp%m
       SELECT CASE ( SMT_get( nlp%J%type ) )
       CASE ( 'DENSE' )
         nlp%J%ne = nlp%J%m * nlp%J%n
       CASE ( 'SPARSE_BY_ROWS' )
         nlp%J%ne = nlp%J%ptr( nlp%m + 1 ) - 1
       END SELECT

!  provide J(transpose) = JT in coordinate form

       data%JT%n = nlp%m ; data%JT%m = nlp%n ; data%JT%ne = nlp%J%ne
       CALL SMT_put( data%JT%type, 'COORDINATE', inform%alloc_status )
       IF ( inform%alloc_status /= 0 ) THEN
         inform%status = GALAHAD_error_allocate ; GO TO 980 ; END IF

       array_name = 'expo: data%JT%row'
       CALL SPACE_resize_array( data%JT%ne, data%JT%row, inform%status,        &
              inform%alloc_status, array_name = array_name,                    &
              deallocate_error_fatal = data%control%deallocate_error_fatal,    &
              exact_size = data%control%space_critical,                        &
              bad_alloc = inform%bad_alloc, out = data%control%error )
       IF ( inform%status /= 0 ) GO TO 980

       array_name = 'expo: data%JT%col'
       CALL SPACE_resize_array( data%JT%ne, data%JT%col, inform%status,        &
              inform%alloc_status, array_name = array_name,                    &
              deallocate_error_fatal = data%control%deallocate_error_fatal,    &
              exact_size = data%control%space_critical,                        &
              bad_alloc = inform%bad_alloc, out = data%control%error )
       IF ( inform%status /= 0 ) GO TO 980

       array_name = 'expo: data%JT%val'
       CALL SPACE_resize_array( data%JT%ne, data%JT%val, inform%status,        &
              inform%alloc_status, array_name = array_name,                    &
              deallocate_error_fatal = data%control%deallocate_error_fatal,    &
              exact_size = data%control%space_critical,                        &
              bad_alloc = inform%bad_alloc, out = data%control%error )
       IF ( inform%status /= 0 ) GO TO 980

!  assign the row and column indices of JT, leaving the values of JT ordered
!  as in J

       SELECT CASE ( SMT_get( nlp%J%type ) )
       CASE ( 'DENSE' )
         l = 0
         DO i = 1, nlp%m
           DO j = 1, nlp%n
             l = l + 1
             data%JT%row( l ) = j ; data%JT%col( l ) = i
           END DO
         END DO
       CASE ( 'SPARSE_BY_ROWS' )
         DO i = 1, nlp%m
           DO l = nlp%J%ptr( i ), nlp%J%ptr( i + 1 ) - 1
             data%JT%row( l ) = nlp%J%col( l ) ; data%JT%col( l ) = i
           END DO
         END DO
       CASE ( 'COORDINATE' )
         DO l = 1, nlp%J%ne
           data%JT%row( l ) = nlp%J%col( l )
           data%JT%col( l ) = nlp%J%row( l )
         END DO
       END SELECT

!  record the sparsity pattern of J^T D_y J in data%expo%H

       data%control%BSC_control%new_a = 3
       data%control%BSC_control%extra_space_s = 0
       data%control%BSC_control%s_also_by_column = data%map_h_to_jtj
       CALL BSC_form( nlp%n, nlp%m, data%JT, data%expo%H, data%BSC_data,       &
                      data%control%BSC_control, inform%BSC_inform )
       data%control%BSC_control%new_a = 1
       data%jtdzj_ne = data%expo%H%ne

!   if required, find a mapping for the entries of H(x,y) and D_z into the
!   existing structure in data%expo%H for J^T D_y J, expanding the structure
!   as necessary

       IF ( data%map_h_to_jtj ) THEN
         array_name = 'expo: data%H_map'
         CALL SPACE_resize_array( data%h_ne, data%H_map, inform%status,        &
                inform%alloc_status, array_name = array_name,                  &
                deallocate_error_fatal = data%control%deallocate_error_fatal,  &
                exact_size = data%control%space_critical,                      &
                bad_alloc = inform%bad_alloc, out = data%control%error )
         IF ( inform%status /= 0 ) GO TO 980

         array_name = 'expo: data%Dz_map'
         CALL SPACE_resize_array( nlp%n, data%Dz_map, inform%status,           &
                inform%alloc_status, array_name = array_name,                  &
                deallocate_error_fatal = data%control%deallocate_error_fatal,  &
                exact_size = data%control%space_critical,                      &
                bad_alloc = inform%bad_alloc, out = data%control%error )
         IF ( inform%status /= 0 ) GO TO 980

         DO j = 1, nlp%n
           IF ( nlp%X_l( j ) >= - control%infinity .OR.                        &
                nlp%X_u( j ) <= control%infinity ) THEN
             data%Dz_map( j ) = 1
           ELSE
             data%Dz_map( j ) = 0
           END IF
         END DO
         CALL EXPO_map_set( data%expo%H, nlp%H, data%Dz_map, data%H_map,       &
                           inform%status, inform%alloc_status )
         IF ( inform%status /= 0 ) GO TO 980
       END IF
     ELSE
write(data%out,*) ' No indirect subproblem option as yet'
stop
     END IF

!  ensure that the initial point is feasible

     nlp%X( : nlp%n ) = EXPO_projection( nlp%n, nlp%X, nlp%X_l, nlp%X_u )

!  find the initial active set for x

     DO i = 1, nlp%n
       IF ( nlp%X_u( i ) * ( one - SIGN( epsmch, nlp%X_u( i ) ) ) <=           &
            nlp%X_l( i ) * ( one + SIGN( epsmch, nlp%X_l( i ) ) ) ) THEN
         data%X_status( i ) = 3
         nlp%X( i ) = half * ( nlp%X_l( i ) + nlp%X_u( i ) )
       ELSE IF ( nlp%X( i ) <=                                                 &
                 nlp%X_l( i ) * ( one + SIGN( epsmch, nlp%X_l( i ) ) ) ) THEN
         data%X_status( i ) = 1
       ELSE IF ( nlp%X( i ) >=                                                 &
                 nlp%X_u( i ) * ( one - SIGN( epsmch, nlp%X_u( i ) ) ) ) THEN
         data%X_status( i ) = 2
       ELSE
         data%X_status( i ) = 0
       END IF
     END DO

!  set initial estimates of the dual variables ...

     data%V_l = zero ; data%V_u = zero
     DO j = 1, nlp%n
       IF ( nlp%X_l( j ) >= - control%infinity ) data%V_l( j ) = one
       IF ( nlp%X_u( j ) <= control%infinity )  data%V_u( j ) = one
     END DO

!  ... and Lagrange multipliers

     data%W_l = zero ; data%W_u = zero
     DO i = 1, nlp%m
       IF ( nlp%C_l( i ) >= - control%infinity ) data%W_l( i ) = one
       IF ( nlp%C_u( i ) <= control%infinity ) data%W_u( i ) = one
     END DO

!  set space for matrices and vectors required for advanced start if necessary

     IF ( data%control%try_advanced_start > zero ) THEN
       data%use_advanced = .FALSE.
!      data%np1 = nlp%n + 1 ; data%npm = nlp%n + nlp%m

!  assign row numbers in B for J(x) block. For i = 1,...,m,
!    C_index( i ) =  l row i of J(x) occurs in row l of B (single sided bound)
!                      or in rows l and l+1 of B (double bounds)

       array_name = 'colt: data%C_index'
       CALL SPACE_resize_array( nlp%m, data%C_index,                           &
              inform%status, inform%alloc_status, array_name = array_name,     &
              deallocate_error_fatal = data%control%deallocate_error_fatal,    &
              exact_size = data%control%space_critical,                        &
              bad_alloc = inform%bad_alloc, out = data%control%error )
       IF ( inform%status /= 0 ) GO TO 980

!  assign row numbers in B for I block. For j = 1,...,n,
!    X_index( j ) =  l row j of I occurs in row l of B (single sided bound)
!                      or in rows l and l+1 of B (double bounds)

       array_name = 'colt: data%X_index'
       CALL SPACE_resize_array( nlp%n, data%X_index,                           &
              inform%status, inform%alloc_status, array_name = array_name,     &
              deallocate_error_fatal = data%control%deallocate_error_fatal,    &
              exact_size = data%control%space_critical,                        &
              bad_alloc = inform%bad_alloc, out = data%control%error )
       IF ( inform%status /= 0 ) GO TO 980

       array_name = 'colt: data%R'
       CALL SPACE_resize_array( data%npm, data%R,                              &
              inform%status, inform%alloc_status, array_name = array_name,     &
              deallocate_error_fatal = data%control%deallocate_error_fatal,    &
              exact_size = data%control%space_critical,                        &
              bad_alloc = inform%bad_alloc, out = data%control%error )
       IF ( inform%status /= 0 ) GO TO 980

       array_name = 'colt: data%X_old'
       CALL SPACE_resize_array( nlp%n, data%X_old,                             &
              inform%status, inform%alloc_status, array_name = array_name,     &
              deallocate_error_fatal = data%control%deallocate_error_fatal,    &
              exact_size = data%control%space_critical,                        &
              bad_alloc = inform%bad_alloc, out = data%control%error )
       IF ( inform%status /= 0 ) GO TO 980

       array_name = 'colt: data%Y_l_old'
       CALL SPACE_resize_array( nlp%m, data%Y_l_old,                           &
              inform%status, inform%alloc_status, array_name = array_name,     &
              deallocate_error_fatal = data%control%deallocate_error_fatal,    &
              exact_size = data%control%space_critical,                        &
              bad_alloc = inform%bad_alloc, out = data%control%error )
       IF ( inform%status /= 0 ) GO TO 980

       array_name = 'colt: data%Y_u_old'
       CALL SPACE_resize_array( nlp%m, data%Y_u_old,                           &
              inform%status, inform%alloc_status, array_name = array_name,     &
              deallocate_error_fatal = data%control%deallocate_error_fatal,    &
              exact_size = data%control%space_critical,                        &
              bad_alloc = inform%bad_alloc, out = data%control%error )
       IF ( inform%status /= 0 ) GO TO 980

       array_name = 'colt: data%Z_l_old'
       CALL SPACE_resize_array( nlp%n, data%Z_l_old,                           &
              inform%status, inform%alloc_status, array_name = array_name,     &
              deallocate_error_fatal = data%control%deallocate_error_fatal,    &
              exact_size = data%control%space_critical,                        &
              bad_alloc = inform%bad_alloc, out = data%control%error )
       IF ( inform%status /= 0 ) GO TO 980

       array_name = 'colt: data%Z_u_old'
       CALL SPACE_resize_array( nlp%n, data%Z_u_old,                           &
              inform%status, inform%alloc_status, array_name = array_name,     &
              deallocate_error_fatal = data%control%deallocate_error_fatal,    &
              exact_size = data%control%space_critical,                        &
              bad_alloc = inform%bad_alloc, out = data%control%error )
       IF ( inform%status /= 0 ) GO TO 980

       array_name = 'colt: data%C_old'
       CALL SPACE_resize_array( nlp%m, data%C_old,                             &
              inform%status, inform%alloc_status, array_name = array_name,     &
              deallocate_error_fatal = data%control%deallocate_error_fatal,    &
              exact_size = data%control%space_critical,                        &
              bad_alloc = inform%bad_alloc, out = data%control%error )
       IF ( inform%status /= 0 ) GO TO 980

       array_name = 'colt: data%G_old'
       CALL SPACE_resize_array( nlp%n, data%G_old,                             &
              inform%status, inform%alloc_status, array_name = array_name,     &
              deallocate_error_fatal = data%control%deallocate_error_fatal,    &
              exact_size = data%control%space_critical,                        &
              bad_alloc = inform%bad_alloc, out = data%control%error )
       IF ( inform%status /= 0 ) GO TO 980

       array_name = 'colt: data%J_old'
       CALL SPACE_resize_array( data%J_ne, data%J_old,                         &
              inform%status, inform%alloc_status, array_name = array_name,     &
              deallocate_error_fatal = data%control%deallocate_error_fatal,    &
              exact_size = data%control%space_critical,                        &
              bad_alloc = inform%bad_alloc, out = data%control%error )
       IF ( inform%status /= 0 ) GO TO 980

       array_name = 'colt: data%H_old'
       CALL SPACE_resize_array( data%H_ne, data%H_old,                         &
              inform%status, inform%alloc_status, array_name = array_name,     &
              deallocate_error_fatal = data%control%deallocate_error_fatal,    &
              exact_size = data%control%space_critical,                        &
              bad_alloc = inform%bad_alloc, out = data%control%error )
       IF ( inform%status /= 0 ) GO TO 980

!  advanced starts will require access to the matrices
!
!   B = ( - J(x) ) (with rows from blocks 1 & 2 and 3 & 4 intertwined) and
!       (   J(x) )
!       ( -  I   )
!       (    I   )
!
!   C = diag( - mu Y_l^-1  - mu Y_u^-1  - mu Z_l^-1  - mu Z_u^-1 )

!  discover how much space is needed for the B block

       data%n_j_l = 0 ; data%n_j_u = 0 ; data%n_i_l = 0 ; data%n_i_u = 0

       SELECT CASE ( SMT_get( nlp%J%type ) )
       CASE ( 'DENSE' )
         l = 0
         DO i = 1, nlp%m
           IF ( nlp%C_l( i ) >= - control%infinity )                           &
             data%n_j_l = data%n_j_l + nlp%n
           IF ( nlp%C_u( i ) <= control%infinity )                             &
             data%n_j_u = data%n_j_u + nlp%n
         END DO
       CASE ( 'SPARSE_BY_ROWS' )
         DO i = 1, nlp%m
           IF ( nlp%C_l( i ) >= - control%infinity )                           &
             data%n_j_l = data%n_j_l + nlp%J%ptr( i + 1 ) - nlp%J%ptr( i )
           IF ( nlp%C_u( i ) <= control%infinity )                             &
             data%n_j_u = data%n_j_u + nlp%J%ptr( i + 1 ) - nlp%J%ptr( i )
         END DO
       CASE ( 'COORDINATE' )
         DO l = 1, nlp%J%ne
           i = nlp%J%row( l )
           IF ( nlp%C_l( i ) >= - control%infinity )                           &
             data%n_j_l = data%n_j_l + 1
           IF ( nlp%C_u( i ) <= control%infinity )                             &
             data%n_j_u = data%n_j_u + 1
          END DO
       END SELECT

       data%n_b = data%n_j_l + data%n_j_u + data%n_x_l + data%n_x_u

!  set space for the B block

       data%B_ssls%m = data%n_c ; data%B_ssls%n = nlp%n
       data%B_ssls%ne = data%n_b
       CALL SMT_put( data%B_ssls%type, 'COORDINATE', inform%alloc_status )

       array_name = 'colt: data%B%row'
       CALL SPACE_resize_array( data%B_ssls%ne, data%B_ssls%row,               &
              inform%status, inform%alloc_status, array_name = array_name,     &
              deallocate_error_fatal = data%control%deallocate_error_fatal,    &
              exact_size = data%control%space_critical,                        &
              bad_alloc = inform%bad_alloc, out = data%control%error )
       IF ( inform%status /= 0 ) GO TO 980

       array_name = 'colt: data%B%col'
       CALL SPACE_resize_array( data%B_ssls%ne, data%B_ssls%col,               &
              inform%status, inform%alloc_status, array_name = array_name,     &
              deallocate_error_fatal = data%control%deallocate_error_fatal,    &
              exact_size = data%control%space_critical,                        &
              bad_alloc = inform%bad_alloc, out = data%control%error )
       IF ( inform%status /= 0 ) GO TO 980

       array_name = 'colt: data%B%val'
       CALL SPACE_resize_array( data%B_ssls%ne, data%B_ssls%val,               &
              inform%status, inform%alloc_status, array_name = array_name,     &
              deallocate_error_fatal = data%control%deallocate_error_fatal,    &
              exact_size = data%control%space_critical,                        &
              bad_alloc = inform%bad_alloc, out = data%control%error )
       IF ( inform%status /= 0 ) GO TO 980

!  [--------------- not needed ------------

       IF ( .FALSE. ) THEN

!  set up the structure of the B block. First insert the J(x) blocks

       k = 1
       SELECT CASE ( SMT_get( nlp%J%type ) )
       CASE ( 'DENSE' )
         DO i = 1, nlp%m
           ir = data%C_index( i )
           DO j = 1, nlp%n
             ii = ir
             IF ( nlp%C_l( i ) >= - control%infinity ) THEN
               data%B_ssls%row( k ) = ii ; data%B_ssls%col( k ) = j
               k = k + 1 ; ii = ii + 1
             END IF
             IF ( nlp%C_u( i ) <= control%infinity ) THEN
               data%B_ssls%row( k ) = ii ; data%B_ssls%col( k ) = j
               k = k + 1
             END IF
           END DO
         END DO
       CASE ( 'SPARSE_BY_ROWS' )
         DO i = 1, nlp%m
           ir = data%C_index( i )
           DO l = nlp%J%ptr( i ), nlp%J%ptr( i + 1 ) - 1
             j = nlp%J%col( l ) ; ii = ir
             IF ( nlp%C_l( i ) >= - control%infinity ) THEN
               data%B_ssls%row( k ) = ii ; data%B_ssls%col( k ) = j
               k = k + 1 ; ii = ii + 1
             END IF
             IF ( nlp%C_u( i ) <= control%infinity ) THEN
               data%B_ssls%row( k ) = ii ; data%B_ssls%col( k ) = j
               k = k + 1
             END IF
           END DO
         END DO
       CASE ( 'COORDINATE' )
         DO l = 1, nlp%J%ne
           i = nlp%J%row( l ) ; ii = data%C_index( i ) ; j = nlp%J%col( l )
           IF ( nlp%C_l( i ) >= - control%infinity ) THEN
             data%B_ssls%row( k ) = ii ; data%B_ssls%col( k ) = j
             k = k + 1 ; ii = ii + 1
           END IF
           IF ( nlp%C_u( i ) <= control%infinity ) THEN
             data%B_ssls%row( k ) = ii ; data%B_ssls%col( k ) = j
             k = k + 1
           END IF
         END DO
       END SELECT

!  now insert the I blocks, including their (constant) values

       DO j = 1, nlp%n
         ir = ii
         IF ( nlp%X_l( j ) >= - control%infinity ) THEN
           data%B_ssls%row( k ) = ii ; data%B_ssls%col( k ) = j
           data%B_ssls%val( k ) = - one
           k = k + 1 ; ii = ii + 1
         END IF
         IF ( nlp%X_u( j ) <= control%infinity ) THEN
           data%B_ssls%row( k ) = ii ; data%B_ssls%col( k ) = j
           data%B_ssls%val( k ) = one
           k = k + 1
         END IF
       END DO
!write(data%out,"( ' B ' )" )
!do l = 1, data%B_ssls%ne
!write(data%out,"( ' row, col ', 2i7 )" ) data%B_ssls%row( l ), data%B_ssls%col( l )
!end do

!  --------------- end of not needed ------------ ]

       END IF

!  record whether an advanced SQP start will be attempted

       data%try_sqp = data%control%try_sqp_start > zero

!  set space for the C block

       data%C_ssls%n = data%n_c ; data%C_ssls%m = data%n_c
       data%C_ssls%ne = data%n_c
       CALL SMT_put( data%C_ssls%type, 'DIAGONAL', inform%alloc_status )

       array_name = 'colt: data%C%val'
       CALL SPACE_resize_array( data%C_ssls%ne, data%C_ssls%val,               &
              inform%status, inform%alloc_status, array_name = array_name,     &
              deallocate_error_fatal = data%control%deallocate_error_fatal,    &
              exact_size = data%control%space_critical,                        &
              bad_alloc = inform%bad_alloc, out = data%control%error )
       IF ( inform%status /= 0 ) GO TO 980

!  set up and analyse the data structures for the matrix required for the
!  advanced start

       IF ( .FALSE. )                                                          &
       CALL SSLS_analyse( nlp%n, data%n_c, nlp%H, data%B_ssls, data%C_ssls,    &
                          data%SSLS_data, data%control%SSLS_control,           &
                          inform%SSLS_inform )
     END IF
!stop

!  ensure that the function values and derivatives are evaluated initially

     data%eval_fc = .TRUE. ; data%eval_gj = .TRUE. ; data%eval_hl = .TRUE.

!  initialize control parameters

    data%control%tru_control%hessian_available = .TRUE.
!   data%initialize_munu = .FALSE.
    data%initialize_munu = .TRUE.
    IF ( data%control%update_multipliers_itmin < 0 )                           &
      data%control%update_multipliers_itmin = data%control%max_it + 1

    data%expo%X( : nlp%n ) = nlp%X( : nlp%n )
    inform%iter = 0
    data%got_fc_0 = .FALSE.

!  compute stopping tolerances

!   data%stop_p = MAX( control%stop_abs_p,                                     &
!                      control%stop_rel_p * inform%primal_infeasibility )
!   data%stop_d = MAX( control%stop_abs_d,                                     &
!                      control%stop_rel_d * inform%dual_infeasibility )
!   data%stop_c = MAX( control%stop_abs_c,                                     &
!                      control%stop_rel_c * inform%complementary_slackness )

    data%stop_p = control%stop_abs_p
    data%stop_d = control%stop_abs_d
    data%stop_c = control%stop_abs_c

!   IF ( data%printi .AND. data%print_iteration_header )                       &
!      WRITE( data%out, 2010) prefix
!   IF ( data%print_iteration_header ) data%print_1st_header = .FALSE.

!  ---------------------------------------------------------
!  1. outer iteration (set and adjust penalty function) loop
!  ---------------------------------------------------------

 100 CONTINUE

!  control%print_level = 1

!  check to see if we are still "alive"

       IF ( data%control%alive_unit > 0 ) THEN
         INQUIRE( FILE = data%control%alive_file, EXIST = alive )
         IF ( .NOT. alive ) THEN
           inform%status = GALAHAD_error_alive ; GO TO 800
         END IF
       END IF

!  check to see if the iteration limit has been exceeded

       inform%iter = inform%iter + 1
       IF ( inform%iter > data%control%max_it ) THEN
         inform%status = GALAHAD_error_max_iterations ; GO TO 800
       END IF

!  check to see if the time limit has been exceeded

       CALL CPU_time( data%time_now ) ; CALL CLOCK_time( data%clock_now )
       data%time_now = data%time_now - data%time_start
       data%clock_now = data%clock_now - data%clock_start
       IF ( data%printt ) WRITE( data%out, "( /, A, ' Time so far = ', 0P,     &
      &    F12.2,  ' seconds' )" ) prefix, data%clock_now
       IF ( ( data%control%cpu_time_limit >= zero .AND.                        &
              data%time_now > data%control%cpu_time_limit ) .OR.               &
            ( data%control%clock_time_limit >= zero .AND.                      &
              data%clock_now > data%control%clock_time_limit ) ) THEN
         inform%status = GALAHAD_error_cpu_limit ; GO TO 800
       END IF

!  control printing

       IF ( inform%iter >= data%start_print .AND.                              &
            inform%iter < data%stop_print .AND.                                &
            MOD( inform%iter + 1 - data%start_print, data%print_gap ) == 0 )   &
           THEN
         data%printi = data%set_printi ; data%printt = data%set_printt
         data%printm = data%set_printm ; data%printw = data%set_printw
         data%printd = data%set_printd
         data%print_level = data%control%print_level
!         data%control%GLTR_control%print_level = data%print_level_gltr
         data%control%TRU_control%print_level = control%TRU_control%print_level
       ELSE
         data%printi = .FALSE. ; data%printt = .FALSE.
         data%printm = .FALSE. ; data%printw = .FALSE. ; data%printd = .FALSE.
         data%print_level = 0
!         data%control%GLTR_control%print_level = 0
         data%control%TRU_control%print_level = 0
       END IF
       data%print_iteration_header                                             &
         = data%print_level > 1 .OR. data%print_1st_header .OR.                &
           data%control%TRU_control%print_level > 0

!  -----------------------------------------------------------------
!  2. start the inner-iteration (minimize the penalty function) loop
!  -----------------------------------------------------------------

       inform%tru_inform%status = 1
       inform%tru_inform%iter = 0
       data%control%tru_control%maxit = MIN( control%tru_control%maxit,        &
         data%control%max_eval - inform%fc_eval )
       data%control%tru_control%error = 0
       IF ( data%control%stop_subproblem_rel > zero .AND.                      &
            data%control%stop_subproblem_rel < one )                           &
         data%control%tru_control%stop_g_relative                              &
           = data%control%stop_subproblem_rel
       IF (data%printi .AND.  data%control%TRU_control%print_level > 0 )       &
         WRITE( data%out, "( '' )" )

 200   CONTINUE

!  solve the problem using a trust-region method

         CALL TRU_solve( data%expo, data%control%tru_control,                  &
                         inform%tru_inform, data%tru_data, userdata )

!  reverse communication request for more information

         SELECT CASE ( inform%tru_inform%status )

!  evaluate the objective and constraint functions
!  -----------------------------------------------

         CASE ( 2 )
           IF ( data%eval_fc ) THEN
             IF ( data%reverse_fc ) THEN
               nlp%X( : nlp%n ) = data%expo%X( : nlp%n )
               data%branch = 210 ; inform%status = 2 ; RETURN
             ELSE
               CALL eval_FC( data%eval_status, data%expo%X( : nlp%n ),         &
                             userdata, f = nlp%f, C = nlp%C( : nlp%m ) )
             END IF
           END IF

!  evaluate the gradient and Jacobian values
!  .........................................

         CASE ( 3 )
           IF ( data%eval_gj ) THEN
             IF ( data%reverse_gj ) THEN
               nlp%X( : nlp%n ) = data%expo%X( : nlp%n )
               data%branch = 210 ; inform%status = 3 ; RETURN
             ELSE
               CALL eval_GJ( data%eval_status, data%expo%X( : nlp%n ),         &
                             userdata, G = nlp%G( : nlp%n ),                   &
                             J_val = nlp%J%val( 1 : nlp%J%ne ) )
             END IF
           END IF

!  obtain the values of Hessian of the Lagrangian
!  ..............................................

         CASE ( 4 )
           IF ( data%eval_hl .AND. data%control%subproblem_direct ) THEN
             IF ( data%reverse_hl ) THEN
               nlp%X( : nlp%n ) = data%expo%X( : nlp%n )
               data%branch = 210 ; inform%status = 4 ; RETURN
             ELSE
               CALL eval_HL( data%eval_status, data%expo%X( : nlp%n ),         &
                             - nlp%Y( : nlp%m ), userdata,                     &
                             nlp%H%val( : nlp%H%ne ) )
             END IF
           END IF

!  error exit from inner-iteration loop
!  ....................................

         CASE ( : - 1 )
           nlp%X( : nlp%n ) = data%expo%X( : nlp%n )
           GO TO 300

!  terminal exit from inner-iteration loop
!  .......................................

         CASE DEFAULT
           nlp%X( : nlp%n ) = data%expo%X( : nlp%n )

!  note that the function and first derivatives have been recorded at
!  the terminating point

           data%eval_fc = .FALSE. ; data%eval_gj = .FALSE.
           GO TO 300
         END SELECT

!  return from reverse communication with the function or derivative information

 210     CONTINUE
         SELECT CASE ( inform%tru_inform%status )

!  obtain the value of the penalty function
!  ........................................

         CASE ( 2 )

!  record the objective value

           IF ( data%eval_fc ) THEN
             inform%obj = nlp%f
             inform%fc_eval = inform%fc_eval + 1

!  compute the (infinity-) norm of the infeasibility

             inform%primal_infeasibility                                       &
               = MAX( EXPO_infeasibility( nlp%n, data%expo%X, nlp%X_l, nlp%X_u,&
                                         control%infinity ),                   &
                      EXPO_infeasibility( nlp%m, nlp%C, nlp%C_l, nlp%C_u,      &
                                         control%infinity ) )

!  save the original objective and infeasibility values for printing later

             IF ( .NOT. data%got_fc_0 .AND. data%printi ) THEN
               data%f_0 = inform%obj ; data%c_0 = inform%primal_infeasibility
               CALL CLOCK_time( data%clock_0 )
               data%clock_0 = data%clock_0 - data%clock_start
               data%got_fc_0 = .TRUE.
             END IF
           ELSE
             data%eval_fc = .TRUE.
           END IF
!          WRITE( data%out, "( ' f, ||c|| = ', 2ES12.4 )" )                    &
!            inform%obj, inform%primal_infeasibility

!  initialize the penalty parameters at the start of the first major iteration

           IF ( data%initialize_munu ) THEN
             data%initialize_munu = .FALSE.

!  initialize the penalty parameters to equilibrate the constraints

             IF ( control%initial_mu <= zero ) THEN
               mu_init = 1.0_rp_
!              mu_init = 0.5_rp_

!  for the simple bound constraints

               DO j = 1, nlp%n
                 IF ( nlp%X_l( j ) >= - control%infinity ) THEN
                   data%NU_l( j )                                              &
                     = mu_init * MAX( one, ( nlp%X_l( j ) - data%expo%X( j ) ) )
                 ELSE
                   data%NU_l( j ) = zero
                 END IF
                 IF ( nlp%X_u( j ) <= control%infinity ) THEN
                   data%NU_u( j )                                              &
                     = mu_init * MAX( one, ( nlp%X_u( j ) - data%expo%X( j ) ) )
                 ELSE
                   data%NU_u( j ) = zero
                 END IF
               END DO

!  for the general constraints

               DO i = 1, nlp%m
                 IF ( nlp%C_l( i ) >= - control%infinity ) THEN
                   data%MU_l( i )                                              &
                     = mu_init * MAX( one, ABS( nlp%C_l( i ) - nlp%C( i ) ) )
                 ELSE
                   data%MU_l( i ) = zero
                 END IF
                 IF ( nlp%C_u( i ) <= control%infinity ) THEN
                   data%MU_u( i )                                              &
                     = mu_init * MAX( one, ABS( nlp%C_u( i ) - nlp%C( i ) ) )
                 ELSE
                   data%MU_u( i ) = zero
                 END IF
               END DO

!  initialize the penalty parameters to the default value

             ELSE

!  for the simple bound constraints

               DO j = 1, nlp%n
                 IF ( nlp%X_l( j ) >= - control%infinity ) THEN
                   data%NU_l( j ) = control%initial_mu
                 ELSE
                   data%NU_l( j ) = zero
                 END IF
                 IF ( nlp%X_u( j ) <= control%infinity ) THEN
                   data%NU_u( j ) = control%initial_mu
                 ELSE
                   data%NU_u( j ) = zero
                 END IF
               END DO

!  for the general constraints

               DO i = 1, nlp%m
                 IF ( nlp%C_l( i ) >= - control%infinity ) THEN
                   data%MU_l( i ) = control%initial_mu
                 ELSE
                   data%MU_l( i ) = zero
                 END IF
                 IF ( nlp%C_u( i ) <= control%infinity ) THEN
                   data%MU_u( i ) = control%initial_mu
                 ELSE
                   data%MU_u( i ) = zero
                 END IF
               END DO
             END IF

!  record the largest value

             data%max_mu = MAX( MAXVAL( data%NU_l( : nlp%n ) ),                &
                                MAXVAL( data%NU_u( : nlp%n ) ) )
             IF ( nlp%m > 0 ) data%max_mu = MAX( data%max_mu,                  &
                                MAXVAL( data%MU_l( : nlp%m ) ),                &
                                MAXVAL( data%MU_u( : nlp%m ) ) )
           END IF

!  compute the individual and combined dual-variable

!    z_j^l(x,nu) = v_j^l e^((x_j^l-x_j)/nu^l_j)
!    z_j^u(x,uu) = v_j^u e^((x_j-x_j^u)/nu^u_j)
!    z_j(x,nu) = - z_j^l(x,nu^l_j) + z_j^u(x,nu^u_j)
!    Dz_jj(x,nu) = z_j^l(x,nu^l_j)/nu^l_j + z_j^u(x,nu^u_j)/nu^u_j

!  & Lagrange-multiplier estimates,

!    y_i^l(x,mu) = w_i^l e^((c_i^l-c_i(x))/mu^l_i)
!    y_i^u(x,mu) = w_i^u e^((c_i(x)-c_i^u)/mu^u_i)
!    y_i(x,mu) = - y_i^l(x,mu^l_i) + y_i^u(x,mu^u_i)
!    Dy_ii(x,mu) = y_i^l(x,mu^l_i)/mu^l_i + y_i^u(x,mu^u_i)/mu^u_i

!  and the total penalty term

!    sum_j=1^n [z_j^l(x,nu^l_j) + z_j^u(x,nu^u_j)] +
!    sum_i=1^m [y_i^l(x,mu^l_i) + y_i^u(x,mu^u_i)]

!  N.B. for fixed variables, i.e., those for which x_j^l = x_j^u, use instead

!    vcosh =  v_j^l cosh((x_j^l-x_j)/nu^l_j)
!    z_j^l(x,nu) = v_j^l sinh((x_j^l-x_j)/nu^l_j)
!    z_j(x,nu) = z_j^l(x,nu^l_j)
!    Dz_jj(x,nu) = vcosh/nu^l_j)

!  and equality constraints, i.e., those for which c_i^l = c_i^u,

!    wcosh = w_i^l cosh((c_i^l-c_i(x))/mu^l_i)
!    y_i^l(x,mu) = w_i^l sinh((c_i^l-c_i(x))/mu^l_i)
!    y_i(x,mu) = y_i^l(x,mu^l_i)
!    Dy_ii(x,mu) = wcosh/mu^l_i

!  and the penalty term includes

!    vcosh * nu^l_j + wcosh * mu^l_i

!  (the z_j^u and y_i^u are not used in this case)

           data%tru_data%eval_status = 0
           penalty_term = zero
           DO j = 1, nlp%n
             IF ( use_cosh .AND. nlp%X_l( j ) == nlp%X_u( j ) ) THEN
               arg = ( data%expo%X( j ) - nlp%X_l( j ) ) / data%NU_l( j )
               IF ( ABS( arg ) > exp_arg_huge ) THEN
                 data%tru_data%eval_status = 1
                 EXIT
               END IF
               vcosh = data%V_l( j ) * COSH( arg )
               data%Z_l( j ) = data%V_l( j ) * SINH( arg )
!              data%Z_u( j ) = data%V_l( j ) * EXP( arg )
               nlp%Z( j ) = data%Z_l( j )
               data%Dz( j ) = vcosh / data%NU_l( j )
               penalty_term = penalty_term + vcosh * data%NU_l( j )
               CYCLE
             END IF
             IF ( nlp%X_l( j ) >= - control%infinity ) THEN
               exp_arg = ( nlp%X_l( j ) - data%expo%X( j ) ) / data%NU_l( j )
               IF ( exp_arg > exp_arg_huge ) THEN
                 data%tru_data%eval_status = 2
                 EXIT
               ELSE IF ( exp_arg > exp_arg_tiny ) THEN
                 data%Z_l( j ) = data%V_l( j ) * EXP( exp_arg )
               ELSE
                 data%Z_l( j ) = zero
               END IF
               nlp%Z( j ) = - data%Z_l( j )
               data%Dz( j ) = data%Z_l( j ) / data%NU_l( j )
               penalty_term = penalty_term + data%NU_l( j ) * data%Z_l( j )
             ELSE
               nlp%Z( j ) = zero
               data%Dz( j ) = zero
             END IF
             IF ( nlp%X_u( j ) <= control%infinity ) THEN
               exp_arg = ( data%expo%X( j ) - nlp%X_u( j ) ) / data%NU_u( j )
               IF ( exp_arg > exp_arg_huge ) THEN
                 data%tru_data%eval_status = 3
                 EXIT
               ELSE IF ( exp_arg > exp_arg_tiny ) THEN
                 data%Z_u( j ) = data%V_u( j ) * EXP( exp_arg )
               ELSE
                 data%Z_u( j ) = zero
               END IF
               nlp%Z( j ) = nlp%Z( j ) + data%Z_u( j )
               data%Dz( j ) = data%Dz( j ) + data%Z_u( j ) / data%NU_u( j )
               penalty_term = penalty_term + data%NU_u( j ) * data%Z_u( j )
             END IF
           END DO

!  check that all exponential arguments are "in range"

           IF ( data%tru_data%eval_status /= 0 ) GO TO 200

!  for the Lagrange multipliers:

           DO i = 1, nlp%m
             IF ( use_cosh .AND. nlp%C_l( i ) == nlp%C_u( i ) ) THEN
               arg = ( nlp%C( i ) - nlp%C_l( i ) ) / data%MU_l( i )
               IF ( ABS( arg ) > exp_arg_huge ) THEN
                 data%tru_data%eval_status = 4
                 EXIT
               END IF
               wcosh = data%W_l( i ) * COSH( arg )
               data%Y_l( i ) = data%W_l( i ) * SINH( arg )
!              data%Y_u( i ) = data%W_l( i ) * EXP( arg )
               nlp%Y( i ) = data%Y_l( i )
               data%Dy( i ) = wcosh / data%MU_l( i )
               penalty_term = penalty_term + wcosh * data%MU_l( i )
               CYCLE
             END IF
             IF ( nlp%C_l( i ) >= - control%infinity ) THEN
               exp_arg = ( nlp%C_l( i ) - nlp%C( i ) ) / data%MU_l( i )
               IF ( exp_arg > exp_arg_huge ) THEN
                 data%tru_data%eval_status = 5
                 EXIT
               ELSE IF ( exp_arg > exp_arg_tiny ) THEN
                 data%Y_l( i ) = data%W_l( i ) * EXP( exp_arg )
               ELSE
                 data%Y_l( i ) = zero
               END IF
               nlp%Y( i ) = - data%Y_l( i )
               data%Dy( i ) = data%Y_l( i ) / data%MU_l( i )
               penalty_term = penalty_term + data%MU_l( i ) * data%Y_l( i )
             ELSE
               nlp%Y( i ) = zero
               data%Dy( i ) = zero
             END IF
             IF ( nlp%C_u( i ) <= control%infinity ) THEN
               exp_arg = ( nlp%C( i ) - nlp%C_u( i ) ) / data%MU_u( i )
               IF ( exp_arg > exp_arg_huge ) THEN
                 data%tru_data%eval_status = 6
                 EXIT
               ELSE IF ( exp_arg > exp_arg_tiny ) THEN
                 data%Y_u( i ) = data%W_u( i ) * EXP( exp_arg )
               ELSE
                 data%Y_u( i ) = zero
               END IF
               nlp%Y( i ) = nlp%Y( i ) + data%Y_u( i )
               data%Dy( i ) = data%Dy( i ) + data%Y_u( i ) / data%MU_u( i )
               penalty_term = penalty_term + data%MU_u( i ) * data%Y_u( i )
             END IF
           END DO

!  check that all exponential arguments are "in range"

           IF ( data%tru_data%eval_status /= 0 ) GO TO 200

           IF ( data%printd ) THEN
             WRITE( data%out, "( ' new x ', 3ES22.14, :/, ( 4X, 3ES22.14 ) )") &
               data%expo%X( : nlp%n )
             IF ( nlp%m > 0 ) WRITE( data%out, "( ' new y ', 3ES22.14,         &
            &  :/, ( 4X, 3ES22.14 ) )" )  nlp%Y( : nlp%m )
             WRITE( data%out, "( ' new z ', 3ES22.14, :/, ( 4X, 3ES22.14 ) )") &
               nlp%Z( : nlp%n )
           END IF

!  compute the value of the penalty function

!    phi(x,mu) = f(x) + sum_j=1^n [ nu^y_i z_j^l(x,nu) + nu^u_i z_j^u(x,nu) ] +
!                     + sum_i=1^m [ mu^l_i w_i^l(x,mu) + mu^u_i w_i^u(x,mu) ]

           data%expo%f = nlp%f + penalty_term
           IF ( data%printd )                                                  &
             WRITE( data%out, "( ' penalty value =', ES22.14 )" ) data%expo%f

!  test to see if the penalty function appears to be unbounded from below

           IF ( data%expo%f < control%obj_unbounded ) THEN
             inform%status = GALAHAD_error_unbounded ; GO TO 990
           END IF

!  obtain the value of the gradient of the penalty function
!  ........................................................

         CASE ( 3 )
           IF ( data%eval_gj ) THEN
             inform%gj_eval = inform%gj_eval + 1
           ELSE
             data%eval_gj = .TRUE.
           END IF

!  compute the gradient of the penalty function:

!    nabla phi(x,mu,nu) = g(x) - z(x,nu) - J^T(x) y(x,mu)

           data%expo%G( : nlp%n ) = nlp%G( : nlp%n ) + nlp%Z( : nlp%n )
           CALL MOP_Ax( one, nlp%J, nlp%Y( : nlp%m ), one,                     &
                        data%expo%G( : nlp%n ), transpose = .TRUE.,            &
                        m_matrix = nlp%m, n_matrix = nlp%n )
           IF ( data%printd ) WRITE( data%out,                                 &
             "( ' penalty gradient =', /, ( 4ES20.12 ) )" )                    &
               data%expo%G( : nlp%n )

!  if required, print details of the current point

!          IF ( data%printd ) THEN
!            WRITE ( data%out, 2210 ) prefix
!            DO i = 1, nlp%n
!              WRITE( data%out, 2230 ) prefix, i,                              &
!                nlp%X_l( i ), data%expo%X( i ), nlp%X_u( i ), nlp%G( i )
!            END DO
!          END IF

!  obtain the value of the Hessian of the penalty function
!  .......................................................

         CASE ( 4 )

!  if required, form the Hessian of the penalty function
!
!    Hess phi = H(x,y(x,mu,nu)) + J^T(x) Dy(x,mu) J(x) + Dx(x,nu)
!
!  where H(x,y) is the Hessian of the Lagrangian

           IF ( data%control%subproblem_direct ) THEN
             IF ( data%eval_hl ) THEN
               inform%hl_eval = inform%hl_eval + 1
             ELSE
               data%eval_hl = .TRUE.
             END IF

!  start by recording the transpose of the Jacobian, J^T(x)

             data%JT%val( : data%JT%ne ) = nlp%J%val( : data%JT%ne )

!  insert the values of J(x)^T D(x,mu) J(x) into Hess_phi

             CALL BSC_form( nlp%n, nlp%m, data%JT, data%expo%H, data%BSC_data, &
                            data%control%BSC_control, inform%BSC_inform,       &
                            D = data%Dy( : nlp%m ) )

             data%expo%H%val( data%jtdzj_ne + 1 : data%expo%H%ne ) = zero

!  append the values of H(x,y(x,mu)) if they are required

             DO l = 1, nlp%H%ne
               j = data%H_map( l )
               data%expo%H%val( j ) = data%expo%H%val( j ) + nlp%H%val( l )
             END DO

!  and those from Dz(x,mu)

             DO j = 1, nlp%n
               IF ( nlp%X_l( j ) >= - control%infinity .OR.                    &
                    nlp%X_u( j ) <= control%infinity ) THEN
                 i = data%Dz_map( j )
                 data%expo%H%val( i ) = data%expo%H%val( i ) + data%Dz( j )
               END IF
             END DO

!  debug printing for H

             IF ( data%printd ) THEN
!            IF ( data%printi ) THEN
               WRITE( data%out, "( A, ' penalty Hessian =' )" ) prefix
               WRITE( data%out, "( SS, ( A, : , 2( 2I7, ES20.12, : ) ) )" )    &
                 ( prefix, ( data%expo%H%row( l + j ), data%expo%H%col( l + j ), &
                    data%expo%H%val( l + j ), j = 0,                            &
                      MIN( 1, data%expo%H%ne - l ) ), l = 1, data%expo%H%ne, 2 )
             END IF
           END IF
         END SELECT

!  record successful evaluation

         data%tru_data%eval_status = 0
         GO TO 200

!  ---------------------------
!  end of inner-iteration loop
!  ---------------------------

 300   CONTINUE
!      WRITE( 33, "( ( 5ES16.8 ) )" ) nlp%X( : nlp%n )

!  compute the dual infeasibility

       inform%dual_infeasibility = TWO_NORM( data%expo%G( : nlp%n ) )

!      IF ( inform%iter > 2 )                                                  &
!        WRITE(data%out, "( ' feas / old_feas =', ES12.4 ) ")                  &
!        inform%primal_infeasibility /  data%old_primal_infeasibility
       data%old_primal_infeasibility = inform%primal_infeasibility

!  update the Lagrange multipliers and dual variables

       data%update_vw =                                                        &
         inform%primal_infeasibility <= data%control%update_multipliers_tol    &
         .AND. inform%iter > data%control%update_multipliers_itmin

!      data%update_vw = .TRUE.
!      data%update_vw = .FALSE.
       IF ( data%update_vw ) THEN

!  for the dual variables:

         DO j = 1, nlp%n
           IF ( use_cosh .AND. nlp%X_l( j ) == nlp%X_u( j ) ) THEN
!            data%V_l( j ) = ABS( data%Z_l( j ) )
!data%V_l( j ) = ABS( data%Z_u( j ) )
             CYCLE
           END IF
           IF ( nlp%X_l( j ) >= - control%infinity )                           &
             data%V_l( j ) = data%Z_l( j )
           IF ( nlp%X_u( j ) <= control%infinity )                             &
             data%V_u( j ) = data%Z_u( j )
         END DO

!  for the Lagrange multipliers:

         DO i = 1, nlp%m
           IF ( use_cosh .AND. nlp%C_l( i ) == nlp%C_u( i ) ) THEN
!            data%W_l( i ) = ABS( data%Y_l( i ) )
!data%W_l( i ) = ABS( data%Y_u( i ) )
             CYCLE
           END IF
           IF ( nlp%C_l( i ) >= - control%infinity )                           &
             data%W_l( i ) = data%Y_l( i )
           IF ( nlp%C_u( i ) <= control%infinity )                             &
             data%W_u( i ) = data%Y_u( i )
         END DO

!  if required, print the new Lagrange multiplier and dual variable estimates

         IF ( data%printd ) THEN
           WRITE( data%out, 2250 ) 'X  ', nlp%X
           WRITE( data%out, 2250 ) 'V_l', data%V_l
           WRITE( data%out, 2250 ) 'V_u', data%V_u
           IF ( nlp%m > 0 ) THEN
             WRITE( data%out, 2250 ) 'W_l', data%W_l
             WRITE( data%out, 2250 ) 'W_u', data%W_u
           END IF
         END IF
       END IF

!  compute the complemntary slackness

       inform%complementary_slackness                                          &
         = MAX( EXPO_complementarity( nlp%n, nlp%X, nlp%X_l, nlp%X_u,          &
                                     data%Z_l, data%Z_u, control%infinity ),   &
                EXPO_complementarity( nlp%m, nlp%C, nlp%C_l, nlp%C_u,          &
                                     data%Y_l, data%Y_u, control%infinity ) )

!  if required, print details of the latest major iteration

       IF ( data%printi ) THEN
         IF ( inform%iter == 1 )                                               &
           WRITE( data%out, "( /, A, '  Problem: ', A, ' (n = ', I0, ', m = ', &
          &  I0, '):', /, '  EXPO stopping tolerance =', ES11.4, / )" )        &
             prefix, TRIM( nlp%pname ), nlp%n, nlp%m, data%stop_d
         IF ( data%print_iteration_header ) THEN
           WRITE( data%out, 2010 ) prefix
           data%print_1st_header = .FALSE.
         END IF

         CALL CLOCK_time( data%clock_now )
         data%clock_now = data%clock_now - data%clock_start
         IF ( data%printi ) THEN
           IF ( inform%iter == 1 ) WRITE( data%out, "( A, I6, 1X, ES16.8,      &
            &  ES8.1, 3( '    -   ' ), 2( '     -'), F9.2 )" )                 &
             prefix, 0, data%f_0, data%c_0, data%clock_0
           WRITE( data%out, "( A, I6, 1X, ES16.8, 4ES8.1, 2I6, F9.2 )" )       &
             prefix, inform%iter, inform%obj, inform%primal_infeasibility,     &
             inform%dual_infeasibility, inform%complementary_slackness,        &
             data%max_mu, inform%tru_inform%iter, inform%tru_inform%status,    &
             data%clock_now
         END IF

         IF ( data%printm ) WRITE( data%out,                                   &
           "( A, ' objective value      = ', ES22.14, /,                       &
          &   A, ' current gradient     = ', ES12.4, /,                        &
          &   A, ' primal infeasibility = ', ES12.4, /,                        &
          &   A, ' dual infeasibility   = ', ES12.4, /,                        &
          &   A, ' complementarity      = ', ES12.4 )" )                       &
            prefix, inform%obj, prefix, inform%dual_infeasibility,             &
            prefix, inform%primal_infeasibility,                               &
            prefix, inform%dual_infeasibility,                                 &
            prefix, inform%complementary_slackness
       END IF

       IF ( inform%primal_infeasibility <= data%stop_p .AND.                   &
            inform%dual_infeasibility <= data%stop_d .AND.                     &
            inform%complementary_slackness <= data%stop_c ) THEN
         inform%status = GALAHAD_ok ; GO TO 800
       END IF

!  update the penalty parameters

       data%update_munu = .TRUE.
       IF ( data%update_munu ) THEN

!  for the simple-bound constraints:

         DO j = 1, nlp%n
           IF ( nlp%X_l( j ) >= - control%infinity )                           &
             data%NU_l( j ) = control%mu_reduce * data%NU_l( j )
           IF ( nlp%X_u( j ) <= control%infinity )                             &
             data%NU_u( j ) = control%mu_reduce * data%NU_u( j )
         END DO

!  for the general constraints:

         DO i = 1, nlp%m
           IF ( nlp%C_l( i ) >= - control%infinity )                           &
             data%MU_l( i ) = control%mu_reduce * data%MU_l( i )
           IF ( nlp%C_u( i ) <= control%infinity )                             &
             data%MU_u( i ) = control%mu_reduce * data%MU_u( i )
         END DO

!  record the largest value

         data%max_mu = MAX( MAXVAL( data%NU_l( : nlp%n ) ),                    &
                            MAXVAL( data%NU_u( : nlp%n ) ) )
         IF ( nlp%m > 0 ) data%max_mu = MAX( data%max_mu,                      &
                            MAXVAL( data%MU_l( : nlp%m ) ),                    &
                            MAXVAL( data%MU_u( : nlp%m ) ) )
       END IF

       IF ( data%control%try_advanced_start <= zero ) GO TO 500

!  -----------------------------------------------
!  3. Find an advanced starting point when needed
!  -----------------------------------------------

!  To find an "advanced" starting point for the next major iteration, let

!   r(x,y_l,y_u,z_l,z_u) = ( g(x) - J^T (x) y_l + J^T (x) y_u - z_l + z_u )
!                          (      c_l-c(x) - mu ( log y_l - log w_l )     )
!                          (      c(x)-c_u - mu ( log y_u - log w_u )     )
!                          (        x_l-x  - mu ( log z_l - log v_l )     )
!                          (        x-x_u  - mu ( log z_u - log v_u )     )

!  Then apply Newton's method to find a solution to

!   ( H_L(x,y_u-y_l)  - J^T (x)   J^T (x)   - I        I     ) (  dx  )
!   (    - J(x)    - mu Y_l^-1                               ) ( dy_l )
!   (      J(x)              - mu Y_u^-1                     ) ( dy_u ) = - r,
!   (    -  I                          - mu Z_l^-1           ) ( dz_l )
!   (       I                                    - mu Z_u^-1 ) ( dz_l )

!  update (x,y_l,y_u,z_l,z_u) <- (x,y_l,y_u,z_l,z_u) + (dx,dy_l,dy_u,dz_l,dz_u)
!  and recur until ||r_+|| > ||r||

!  Note that, in the notation of GALAHAD's SSLS package,

!   A = H_L(x,y_u-y_l)
!   B = ( - J(x) )
!       (   J(x) )
!       ( -  I   )
!       (    I   )

!  and

!   C = diag( mu Y_l^-1  mu Y_u^-1  mu Z_l^-1  mu Z_u^-1 )

!  compute the gradient of the Lagrangian

       nlp%gL( : nlp%n ) = nlp%G( : nlp%n ) + nlp%Z( : nlp%n )
       CALL mop_AX( one, nlp%J, nlp%Y, one, nlp%gL, transpose = .TRUE.,        &
                    m_matrix = nlp%m, n_matrix = nlp%n )

!  for each constraint, record its status (0=free,1=lower,2=upper,3=both)
!  and its index (position in r, 0=not present). Consider a constraint 
!  active if y_l >= mu_l or y_u >= mu_u

       data%n_c = 0
       DO i = 1, nlp%m
         data%C_status( i ) = 0 ; data%C_index( i ) = 0
         IF ( nlp%C_l( i ) >= - control%infinity ) THEN
!write(6, "( ' y_l, mu_l(', I0, ') = ', 2ES12.4 )" ) &
! i, data%Y_l( i ), data%MU_l( i )
           IF ( data%Y_l( i ) >= data%MU_l( i ) ) THEN
             data%n_c = data%n_c + 1
             data%C_status( i ) = data%C_status( i ) + 1
             data%C_index( i ) = data%n_c
           END IF
         END IF
         IF ( nlp%C_u( i ) <= control%infinity ) THEN
!write(6, "( ' y_u, mu_l(', I0, ') = ', 2ES12.4 )" ) &
! i, data%Y_l( i ), data%MU_u( i )
           IF ( data%Y_u( i ) >= data%MU_u( i ) ) THEN
             data%n_c = data%n_c + 1
             data%C_status( i ) = data%C_status( i ) + 2
             IF ( data%C_index( i ) == 0 ) data%C_index( i ) = data%n_c
           END IF
         END IF
       END DO

!  for each variable, record its status (0=free,1=lower,2=upper,3=both)
!  and its index (position in r, 0=not present). Consider a bound
!  active if z_l >= nu_l or z_u >= nu_u

       DO j = 1, nlp%n
         data%X_status( j ) = 0 ; data%X_index( j ) = 0
         IF ( nlp%X_l( j ) >= - control%infinity ) THEN
!write(6, "( ' z_l, nu_l(', I0, ') = ', 2ES12.4 )" ) &
! j, data%Z_l( j ), data%NU_l( j )
           IF ( data%Z_l( j ) >= data%NU_l( j ) ) THEN
             data%n_c = data%n_c + 1
             data%X_status( j ) = data%X_status( j ) + 1
             data%X_index( j ) = data%n_c
           END IF
         END IF
         IF ( nlp%X_u( j ) <= control%infinity ) THEN
!write(6, "( ' z_u, nu_u(', I0, ') = ', 2ES12.4 )" ) &
! j, data%Z_u( j ), data%NU_u( j )
           IF ( data%Z_u( j ) >= data%NU_u( j ) ) THEN
             data%n_c = data%n_c + 1
             data%X_status( j ) = data%X_status( j ) + 2
             IF ( data%X_index( j ) == 0 ) data%X_index( j ) = data%n_c
           END IF
         END IF
       END DO

!  compute minus the new residuals, - r(x,y,z). Start with the gradient term ...

       data%R( : nlp%n ) = - nlp%Gl( : nlp%n )

!  see if it is prudent to use an advanced start based on the SQP residuals

       IF ( data%try_sqp ) THEN

!  ... add the terms corresponding to the genmeral constraints ...

         data%npma = nlp%n
         DO i = 1, nlp%m
           IF ( nlp%C_l( i ) >= - control%infinity ) THEN
             IF ( data%Y_l( i ) >= data%MU_l( i ) ) THEN
               data%npma = data%npma + 1
               data%R( data%npma ) = nlp%C( i ) - nlp%C_l( i )
             END IF
           END IF
           IF ( nlp%C_u( i ) <= control%infinity ) THEN
             IF ( data%Y_u( i ) >= data%MU_u( i ) ) THEN
               data%npma = data%npma + 1
               data%R( data%npma ) = nlp%C_u( i ) - nlp%C( i )
             END IF
           END IF
         END DO

!  ... and the simple bound constraints

         DO j = 1, nlp%n
           IF ( nlp%X_l( j ) >= - control%infinity ) THEN
             IF ( data%Z_l( j ) >= data%NU_l( j ) ) THEN
               data%npma = data%npma + 1
               data%R( data%npma ) = nlp%X( j ) - nlp%X_l( j )
             END IF
           END IF
           IF ( nlp%X_u( j ) <= control%infinity ) THEN
             IF ( data%Z_u( j ) >= data%NU_u( j ) ) THEN
               data%npma = data%npma + 1
               data%R( data%npma ) = nlp%X_u( j ) - nlp%X( j )
             END IF
           END IF
         END DO

!  compute the norm of the residual

         data%rnorm = TWO_NORM( data%R( : data%npma ) )
         IF ( data%printd )                                                    &
           WRITE( data%out, "( ' ||r(n+m)_sqp|| =', ES11.4 )" ) data%rnorm

!  flag whether to start an advanced SQP search

         data%use_sqp = data%rnorm <= data%control%try_sqp_start
       ELSE
         data%use_sqp = .FALSE.
       END IF

!  an advanced SQP search will be attempted

       IF ( data%use_sqp ) THEN
         data%adv = 'q'

!  an advanced SQP search is not yet advised. See if a search using the 
!  penalty function residuals is warranted

       ELSE
         data%adv = 'a'

!  replace the terms corresponding to the genmeral constraints ...

         data%npma = nlp%n
         DO i = 1, nlp%m
           IF ( nlp%C_l( i ) >= - control%infinity ) THEN
             IF ( data%Y_l( i ) >= data%MU_l( i ) ) THEN
               data%npma = data%npma + 1
               data%R( data%npma ) = data%R( data%npma ) +                     &
                 data%MU_l( i ) * ( LOG( data%Y_l( i ) ) - LOG( data%W_l( i ) ))
             END IF
           END IF
           IF ( nlp%C_u( i ) <= control%infinity ) THEN
             IF ( data%Y_u( i ) >= data%MU_u( i ) ) THEN
               data%npma = data%npma + 1
               data%R( data%npma ) = data%R( data%npma ) +                     &
                 data%MU_u( i ) * ( LOG( data%Y_u( i ) ) - LOG( data%W_u( i ) ))
             END IF
           END IF
         END DO

!  ... and the simple bound constraints

         DO j = 1, nlp%n
           IF ( nlp%X_l( j ) >= - control%infinity ) THEN
             IF ( data%Z_l( j ) >= data%NU_l( j ) ) THEN
               data%npma = data%npma + 1
               data%R( data%npma ) = data%R( data%npma ) +                     &
                 data%NU_l( j ) * ( LOG( data%Z_l( j ) ) - LOG( data%V_l( j ) ))
             END IF
           END IF
           IF ( nlp%X_u( j ) <= control%infinity ) THEN
             IF ( data%Z_u( j ) >= data%NU_u( j ) ) THEN
               data%npma = data%npma + 1
               data%R( data%npma ) = data%R( data%npma ) +                     &
                 data%NU_u( j ) * ( LOG( data%Z_u( j ) ) - LOG( data%V_u( j ) ))
             END IF
           END IF
         END DO
       END IF

!  ---------------------------------------------------------------
!  find an advanced starting point if the residual is small enough
!  ---------------------------------------------------------------

!write(6, "(' ||r|| = ', ES12.4 )" ) data%rnorm
       IF ( data%rnorm > data%control%try_advanced_start ) GO TO 500
       IF ( .NOT. data%use_advanced ) THEN
         IF ( data%printt ) WRITE( data%out, "( 10( ' - ' ),                   &
        &  ' advanced start', 10( ' - ' ) )" )
         data%use_advanced = .TRUE.
       END IF

!  set up the structures for the matrices B and C. First, discover how much 
!  space is needed for the B and C blocks

!      data%n_j_l = 0 ; data%n_j_u = 0 ; data%n_i_l = 0 ; data%n_i_u = 0
       data%ne_b = 0

       SELECT CASE ( SMT_get( nlp%J%type ) )
       CASE ( 'DENSE' )
         l = 0
         DO i = 1, nlp%m
           IF ( data%C_status( i ) == 1 .OR. data%C_status( i ) == 3 )         &
             data%ne_b = data%ne_b + nlp%n
           IF ( data%C_status( i ) == 2 .OR. data%C_status( i ) == 3 )         &
             data%ne_b = data%ne_b + nlp%n
         END DO
       CASE ( 'SPARSE_BY_ROWS' )
         DO i = 1, nlp%m
           IF ( data%C_status( i ) == 1 .OR. data%C_status( i ) == 3 )         &
             data%ne_b = data%ne_b + nlp%J%ptr( i + 1 ) - nlp%J%ptr( i )
           IF ( data%C_status( i ) == 2 .OR. data%C_status( i ) == 3 )         &
             data%ne_b = data%ne_b + nlp%J%ptr( i + 1 ) - nlp%J%ptr( i )
         END DO
       CASE ( 'COORDINATE' )
         DO l = 1, nlp%J%ne
           i = nlp%J%row( l )
           IF ( data%C_status( i ) == 1 .OR. data%C_status( i ) == 3 )         &
             data%ne_b = data%ne_b + 1
           IF ( data%C_status( i ) == 2 .OR. data%C_status( i ) == 3 )         &
             data%ne_b = data%ne_b + 1
         END DO
       END SELECT

       data%ne_c = 0
       DO i = 1, nlp%m
         IF ( data%printd ) WRITE( data%out,                                   &
           "(' C_status(', I0, ') = ', I0 )" ) i, data%C_status( i )
         IF ( data%C_status( i ) == 1 .OR. data%C_status( i ) == 3 )           &
           data%ne_c = data%ne_c + 1
         IF ( data%C_status( i ) == 2 .OR. data%C_status( i ) == 3 )           &
           data%ne_c = data%ne_c + 1
       END DO

       DO j = 1, nlp%n
         IF ( data%printd ) WRITE( data%out,                                   &
           "(' X_status(', I0, ') = ', I0 )" ) j , data%X_status( j )
         IF ( data%X_status( j ) == 1 .OR. data%X_status( j ) == 3 ) THEN      
           data%ne_b = data%ne_b + 1 ; data%ne_c = data%ne_c + 1
         END IF
         IF ( data%X_status( j ) == 2 .OR. data%X_status( j ) == 3 ) THEN
           data%ne_b = data%ne_b + 1 ; data%ne_c = data%ne_c + 1
         END IF
       END DO

!  set space for the B block

       data%B_ssls%m = data%n_c ; data%B_ssls%n = nlp%n
       data%B_ssls%ne = data%ne_b
       IF ( data%printd ) WRITE( data%out, "(' B_ne = ', I0 )" ) data%B_ssls%ne
       CALL SMT_put( data%B_ssls%type, 'COORDINATE', inform%alloc_status )

       array_name = 'colt: data%B%row'
       CALL SPACE_resize_array( data%B_ssls%ne, data%B_ssls%row,               &
              inform%status, inform%alloc_status, array_name = array_name,     &
              deallocate_error_fatal = data%control%deallocate_error_fatal,    &
              exact_size = data%control%space_critical,                        &
              bad_alloc = inform%bad_alloc, out = data%control%error )
       IF ( inform%status /= 0 ) GO TO 980

       array_name = 'colt: data%B%col'
       CALL SPACE_resize_array( data%B_ssls%ne, data%B_ssls%col,               &
              inform%status, inform%alloc_status, array_name = array_name,     &
              deallocate_error_fatal = data%control%deallocate_error_fatal,    &
              exact_size = data%control%space_critical,                        &
              bad_alloc = inform%bad_alloc, out = data%control%error )
       IF ( inform%status /= 0 ) GO TO 980

       array_name = 'colt: data%B%val'
       CALL SPACE_resize_array( data%B_ssls%ne, data%B_ssls%val,               &
              inform%status, inform%alloc_status, array_name = array_name,     &
              deallocate_error_fatal = data%control%deallocate_error_fatal,    &
              exact_size = data%control%space_critical,                        &
              bad_alloc = inform%bad_alloc, out = data%control%error )
       IF ( inform%status /= 0 ) GO TO 980

!  set up the structure of the B block. First insert the J(x) blocks

       k = 1
       SELECT CASE ( SMT_get( nlp%J%type ) )
       CASE ( 'DENSE' )
         DO i = 1, nlp%m
           ir = data%C_index( i )
           DO j = 1, nlp%n
             ii = ir
             IF ( data%C_status( i ) == 1 .OR. data%C_status( i ) == 3 ) THEN
               data%B_ssls%row( k ) = ii ; data%B_ssls%col( k ) = j
               k = k + 1 ; ii = ii + 1
             END IF
             IF ( data%C_status( i ) == 2 .OR. data%C_status( i ) == 3 ) THEN
               data%B_ssls%row( k ) = ii ; data%B_ssls%col( k ) = j
               k = k + 1
             END IF
           END DO
         END DO
       CASE ( 'SPARSE_BY_ROWS' )
         DO i = 1, nlp%m
           ir = data%C_index( i )
           DO l = nlp%J%ptr( i ), nlp%J%ptr( i + 1 ) - 1
             j = nlp%J%col( l ) ; ii = ir
             IF ( data%C_status( i ) == 1 .OR. data%C_status( i ) == 3 ) THEN
               data%B_ssls%row( k ) = ii ; data%B_ssls%col( k ) = j
               k = k + 1 ; ii = ii + 1
             END IF
             IF ( data%C_status( i ) == 2 .OR. data%C_status( i ) == 3 ) THEN
               data%B_ssls%row( k ) = ii ; data%B_ssls%col( k ) = j
               k = k + 1
             END IF
           END DO
         END DO
       CASE ( 'COORDINATE' )
         DO l = 1, nlp%J%ne
           i = nlp%J%row( l ) ; ii = data%C_index( i ) ; j = nlp%J%col( l )
           IF ( data%C_status( i ) == 1 .OR. data%C_status( i ) == 3 ) THEN
             data%B_ssls%row( k ) = ii ; data%B_ssls%col( k ) = j
             k = k + 1 ; ii = ii + 1
           END IF
           IF ( data%C_status( i ) == 2 .OR. data%C_status( i ) == 3 ) THEN
             data%B_ssls%row( k ) = ii ; data%B_ssls%col( k ) = j
             k = k + 1
           END IF
         END DO
       END SELECT

!  now insert the I blocks, including their (constant) values

       DO j = 1, nlp%n
         ii = data%X_index( j )
         IF ( data%X_status( j ) == 1 .OR. data%X_status( j ) == 3 ) THEN
           data%B_ssls%row( k ) = ii ; data%B_ssls%col( k ) = j
           data%B_ssls%val( k ) = - one
           k = k + 1 ; ii = ii + 1
         END IF
         IF ( data%X_status( j ) == 2 .OR. data%X_status( j ) == 3 ) THEN
           data%B_ssls%row( k ) = ii ; data%B_ssls%col( k ) = j
           data%B_ssls%val( k ) = one
           k = k + 1
         END IF
       END DO

!  set space for the C block. In the SQP case, set C to be zero

       IF ( data%use_sqp ) THEN
         CALL SMT_put( data%C_ssls%type, 'ZERO', inform%alloc_status )
       ELSE
         data%C_ssls%n = data%n_c ; data%C_ssls%m = data%n_c
         data%C_ssls%ne = data%n_c
         CALL SMT_put( data%C_ssls%type, 'DIAGONAL', inform%alloc_status )

         array_name = 'colt: data%C%val'
         CALL SPACE_resize_array( data%C_ssls%ne, data%C_ssls%val,             &
                inform%status, inform%alloc_status, array_name = array_name,   &
                deallocate_error_fatal = data%control%deallocate_error_fatal,  &
                exact_size = data%control%space_critical,                      &
                bad_alloc = inform%bad_alloc, out = data%control%error )
         IF ( inform%status /= 0 ) GO TO 980
       END IF

!  set up and analyse the data structures for the matrix required for the
!  advanced start

       CALL SSLS_analyse( nlp%n, data%n_c, nlp%H, data%B_ssls, data%C_ssls,    &
                          data%SSLS_data, data%control%SSLS_control,           &
                          inform%SSLS_inform )

!  ---------------------------------------------
!  loop to search for an advanced starting point
!  ---------------------------------------------

       IF ( data%printd ) THEN
         WRITE( data%out, "( ' x ', 3ES22.14, :/, ( 4X, 3ES22.14 ) )" )        &
           nlp%X( : nlp%n )
         IF ( nlp%m > 0 ) WRITE( data%out, "( ' y ', 3ES22.14,                 &
        &  :/, ( 4X, 3ES22.14 ) )" )  nlp%Y( : nlp%m )
         WRITE( data%out, "( ' z ', 3ES22.14, :/, ( 4X, 3ES22.14 ) )" )        &
           nlp%Z( : nlp%n )
       END IF

       data%iter_advanced = 1
  410  CONTINUE

!IF ( data%printd ) write(data%out,*) ' iter = ', data%iter_advanced

!  obtain the Hessian of the Lagrangian H(x,y)

         IF ( data%reverse_hl ) THEN
           data%branch = 420 ; inform%status = 4 ; RETURN
         ELSE
           CALL eval_HL( data%eval_status, nlp%X, - nlp%Y, userdata, nlp%H%val )
           IF ( data%printd )                                                  &
             WRITE( data%out,"( ' expo%H', / ( 3( 2I6, ES12.4 ) ) )" )         &
            ( nlp%H%row( i ), nlp%H%col( i ), nlp%H%val( i ), i = 1, nlp%H%ne )
         END IF

!  insert the latest values into B and C

  420    CONTINUE

!  first insert the values from J(x) into the B block

         k = 1
         SELECT CASE ( SMT_get( nlp%J%type ) )
         CASE ( 'DENSE' )
           l = 1
           DO i = 1, nlp%m
             ir = data%C_index( i )
             DO j = 1, nlp%n
               IF ( data%C_status( i ) == 1 .OR. data%C_status( i ) == 3 ) THEN
                 data%B_ssls%val( k ) = - nlp%J%val( l )
                 k = k + 1
               END IF
               IF ( data%C_status( i ) == 2 .OR. data%C_status( i ) == 3 ) THEN
                 data%B_ssls%val( k ) = nlp%J%val( l )
                 k = k + 1
               END IF
               l = l + 1
             END DO
           END DO
         CASE ( 'SPARSE_BY_ROWS' )
           DO i = 1, nlp%m
             DO l = nlp%J%ptr( i ), nlp%J%ptr( i + 1 ) - 1
               j = nlp%J%col( l ) ; ii = ir
               IF ( data%C_status( i ) == 1 .OR. data%C_status( i ) == 3 ) THEN
                 data%B_ssls%val( k ) = - nlp%J%val( l )
                 k = k + 1
               END IF
               IF ( data%C_status( i ) == 2 .OR. data%C_status( i ) == 3 ) THEN
                 data%B_ssls%val( k ) = nlp%J%val( l )
                 k = k + 1
               END IF
             END DO
           END DO
         CASE ( 'COORDINATE' )
           DO l = 1, nlp%J%ne
             i = nlp%J%row( l )
             IF ( data%C_status( i ) == 1 .OR. data%C_status( i ) == 3 ) THEN
               data%B_ssls%val( k ) = - nlp%J%val( l )
               k = k + 1
             END IF
             IF ( data%C_status( i ) == 2 .OR. data%C_status( i ) == 3 ) THEN
               data%B_ssls%val( k ) = nlp%J%val( l )
               k = k + 1
             END IF
           END DO
         END SELECT

!  now insert the values into the C block, if necessary

         IF ( .NOT. data%use_sqp ) THEN
           k = 1
           DO i = 1, nlp%m
             IF ( data%C_status( i ) == 1 .OR. data%C_status( i ) == 3 ) THEN
               data%C_ssls%val( k ) = data%MU_l( i ) / data%Y_l( i )
               k = k + 1
             END IF
             IF ( data%C_status( i ) == 2 .OR. data%C_status( i ) == 3 ) THEN
               data%C_ssls%val( k ) = data%MU_u( i ) / data%Y_u( i )
               k = k + 1
             END IF
           END DO
           DO j = 1, nlp%n
             IF ( data%X_status( j ) == 1 .OR. data%X_status( j ) == 3 ) THEN
               data%C_ssls%val( k ) = data%NU_l( j ) / data%Z_l( j )
               k = k + 1
             END IF
             IF ( data%X_status( j ) == 2 .OR. data%X_status( j ) == 3 ) THEN
               data%C_ssls%val( k ) = data%NU_u( j ) / data%Z_u( j )
               k = k + 1
             END IF
           END DO
         END IF

!  form and factorize the matrix

!    ( H(x,y)  B^T(x) )
!    (  B(x)   - C(x) )

         CALL SSLS_factorize( nlp%n, data%n_c, nlp%H, data%B_ssls,             &
                              data%C_ssls, data%SSLS_data,                     &
                              data%control%SSLS_control, inform%SSLS_inform )
         IF ( inform%SSLS_inform%status < 0 ) THEN
           WRITE( data%out, "( ' ** warning ** ssls status = ', I0 )" )        &
             inform%SSLS_inform%status
         END IF

         IF ( data%printd ) THEN
           WRITE( data%out, "( ' H = ')" )
           WRITE( data%out,"( 3( 2I7, ES12.4, : ) )" )                         &
             ( nlp%H%row( i ), nlp%H%col( i ), nlp%H%val( i ), i = 1, nlp%H%ne )
           WRITE( data%out, "( ' B = ')" )
           WRITE( data%out,"( 3( 2I7, ES12.4, : ) )" )                         &
             ( data%B_ssls%row( i ), data%B_ssls%col( i ),                     &
               data%B_ssls%val( i ), i = 1, data%B_ssls%ne )
           IF ( data%use_sqp ) THEN
             WRITE( data%out, "( ' C = 0')" )
           ELSE
             WRITE( data%out, "( ' C = ')" )
             WRITE( data%out,"( 4( I7, ES12.4, : ) )" )                        &
               ( i, data%C_ssls%val( i ), i = 1, data%C_ssls%n )
           END IF
         END IF

!  solve the system ( H(x,y)  B^T(x) ) ( dx ) = r, where
!                   (  B(x)   - C(x) ) ( dy )
!  ( dx, dy ) are returned in r

         IF ( data%printd ) THEN
           WRITE( data%out, "( ' n_c = ',  I0, ', npma = ',  I0 )" )           &
             data%n_c, data%npma
           WRITE( data%out, "( ' ||r|| =', ES12.4 )" )                         &
             TWO_NORM( data%R( : data%npma ) )
           WRITE( data%out, "( ' rhs ', 3ES22.14, :, /, ( 5X, 3ES22.14 ) )" )  &
             data%R( : data%npma )
         END IF

         CALL SSLS_solve( nlp%n, data%n_c, data%R, data%SSLS_data,             &
                          data%control%SSLS_control,inform%SSLS_inform )

         IF ( data%printd ) THEN
           WRITE( data%out, "( ' sol ', 3ES22.14, :, /, ( 5X, 3ES22.14 ) )" )  &
             data%R( : data%npma )
           WRITE( data%out, "( ' ||dz||, ||v||, ||g|| =', 3ES11.4 )" )         &
             TWO_NORM( data%R( : data%npma ) ), TWO_NORM( data%R( : nlp%n ) ), &
             TWO_NORM( nlp%G( : nlp%n ) )
         END IF

!  make a copy of x, y, z, c, g, J and H in case the advanced starting point
!  is poor

         data%f_old = nlp%f
         data%X_old( : nlp%n ) = nlp%X( : nlp%n )
         data%Y_l_old( : nlp%m ) = data%Y_l( : nlp%m )
         data%Y_u_old( : nlp%m ) = data%Y_u( : nlp%m )
         data%Z_l_old( : nlp%n ) = data%Z_l( : nlp%n )
         data%Z_u_old( : nlp%n ) = data%Z_u( : nlp%n )
         data%C_old( : nlp%m ) = nlp%C( : nlp%m )
         data%G_old( : nlp%n ) = nlp%G( : nlp%n )
         data%J_old( : data%J_ne ) = nlp%J%val( : data%J_ne )
         data%H_old( : data%H_ne ) = nlp%H%val( : data%H_ne )

!  compute the trial ( x, y ) <- ( x + dx, y + dy )

         nlp%X( : nlp%n ) = nlp%X( : nlp%n ) + data%R( : nlp%n )

         negval = .FALSE.
         k = nlp%n + 1
         DO i = 1, nlp%m
           IF ( data%C_status( i ) == 1 .OR. data%C_status( i ) == 3 ) THEN
             data%Y_l( i ) = data%Y_l( i ) + data%R( k )
             IF ( data%Y_l( i ) <= zero ) THEN
               IF ( data%printd ) WRITE( data%out,                             &
                 "(' warning - new y_l(', I0, ') = ', ES12.4, ' <= 0' )" )     &
                   i, data%Y_l( i )
!              data%Y_l( i ) = teeny
               negval = .TRUE. ; EXIT
             END IF
             nlp%Y( i ) = - data%Y_l( i )
             k = k + 1
           ELSE
             nlp%Y( i ) = zero
           END IF
           IF ( data%C_status( i ) == 2 .OR. data%C_status( i ) == 3 ) THEN
             data%Y_u( i ) = data%Y_u( i ) + data%R( k )
             IF ( data%Y_u( i ) <= zero ) THEN
               IF ( data%printd ) WRITE( data%out,                             &
                 "(' warning - new y_u(', I0, ') = ', ES12.4, ' <= 0' )" )     &
                   i, data%Y_u( i )
!              data%Y_u( i ) = teeny
               negval = .TRUE. ; EXIT
             END IF
             nlp%Y( i ) = nlp%Y( i ) + data%Y_u( i )
             k = k + 1
           END IF
         END DO
         DO j = 1, nlp%n
           IF ( data%X_status( j ) == 1 .OR. data%X_status( j ) == 3 ) THEN
             data%Z_l( j ) = data%Z_l( j ) + data%R( k )
             IF ( data%Z_l( j ) <= zero ) THEN
               IF ( data%printd ) WRITE( data%out,                             &
                 "(' warning - new z_u(', I0, ') = ', ES12.4, ' <= 0' )" )     &
                   i, data%Z_l( j )
!              data%Z_l( j ) = teeny
               negval = .TRUE. ; EXIT
             END IF
             nlp%Z( j ) = - data%Z_l( j )
             k = k + 1
           ELSE
             nlp%Z( j ) = zero
           END IF
           IF ( data%X_status( j ) == 2 .OR. data%X_status( j ) == 3 ) THEN
             data%Z_u( j ) = data%Z_u( j ) + data%R( k )
             IF ( data%Z_u( j ) <= zero ) THEN
               IF ( data%printd ) WRITE( data%out,                             &
                 "(' warning - new z_u(', I0, ') = ', ES12.4, ' <= 0' )" )     &
                   i, data%Z_u( j )
!              data%Z_u( j ) = teeny
               negval = .TRUE. ; EXIT
             END IF
             nlp%Z( j ) = nlp%Z( j ) + data%Z_u( j )
             k = k + 1
           END IF
         END DO

!  if any new Lagrange multiplier or dual variable is negative, exit

         IF ( negval ) THEN
           nlp%X( : nlp%n )  = data%X_old( : nlp%n )  
           data%Y_l( : nlp%m ) = data%Y_l_old( : nlp%m )
           data%Y_u( : nlp%m ) = data%Y_u_old( : nlp%m )
           data%Z_l( : nlp%n ) = data%Z_l_old( : nlp%n )
           data%Z_u( : nlp%n ) = data%Z_u_old( : nlp%n )
           GO TO 500
         END IF

         IF ( data%printd ) THEN
           WRITE( data%out, "( ' new x ', 3ES22.14, :/, ( 4X, 3ES22.14 ) )" )  &
             nlp%X( : nlp%n )
           IF ( nlp%m > 0 ) WRITE( data%out, "( ' new y ', 3ES22.14,           &
          &  :/, ( 4X, 3ES22.14 ) )" )  nlp%Y( : nlp%m )
           WRITE( data%out, "( ' new z ', 3ES22.14, :/, ( 4X, 3ES22.14 ) )" )  &
             nlp%Z( : nlp%n )
         END IF

!  compute the new objective and constraint values

         IF ( data%reverse_fc ) THEN
           data%branch = 430 ; inform%status = 2 ; RETURN
         ELSE
           CALL eval_FC( data%eval_status, nlp%X, userdata, f = nlp%f,         &
                         C = nlp%C )
         END IF

!  compute the new gradient and Jacobian values

  430    CONTINUE
         IF ( data%reverse_gj ) THEN
           data%branch = 440 ; inform%status = 3 ; RETURN
         ELSE
           CALL eval_GJ( data%eval_status, nlp%X, userdata, G = nlp%G,         &
                         J_val = nlp%J%val )
         END IF

!  compute the gradient gL of the Lagrangian

  440    CONTINUE
         nlp%gL( : nlp%n ) = nlp%G( : nlp%n ) + nlp%Z( : nlp%n )
         CALL mop_AX( one, nlp%J, nlp%Y, one, nlp%gL, transpose = .TRUE.,      &
                      m_matrix = nlp%m, n_matrix = nlp%n )
         IF ( data%printd ) WRITE( data%out,                                   &
             "( ' dual = ', ES11.4 )" ) TWO_NORM( nlp%gL( : nlp%n ) )

!  compute minus the new residuals, - r(x,y,z)

         data%R( : nlp%n ) = - nlp%gL( : nlp%n )

!  compute the SQP residuals

         IF ( data%use_sqp ) THEN
           data%npma = nlp%n
           DO i = 1, nlp%m
             IF ( data%C_status( i ) == 1 .OR. data%C_status( i ) == 3 ) THEN
               data%npma = data%npma + 1
               data%R( data%npma ) = nlp%C( i ) - nlp%C_l( i )
             END IF
             IF ( data%C_status( i ) == 2 .OR. data%C_status( i ) == 3 ) THEN
               data%npma = data%npma + 1 
               data%R( data%npma ) = nlp%C_u( i ) - nlp%C( i )
             END IF
           END DO
           DO j = 1, nlp%n
             IF ( data%X_status( j ) == 1 .OR. data%X_status( j ) == 3 ) THEN   
               data%npma = data%npma + 1
               data%R( data%npma ) = nlp%X( j ) - nlp%X_l( j )
             END IF
             IF ( data%X_status( j ) == 2 .OR. data%X_status( j ) == 3 ) THEN
               data%npma = data%npma + 1
               data%R( data%npma ) = nlp%X_u( j )  - nlp%X( j )
             END IF
           END DO

!  record the norm of the residuals

           data%rnorm_old = data%rnorm
           data%rnorm = TWO_NORM( data%R( : data%npma ) )
!write(6, "(' ||r|| = ', ES12.4 )" ) data%rnorm

!  compute the primal infeasibility & complementary_slackness after the SQP step

           primal_infeasibility = zero
           complementary_slackness = zero
           DO j = 1, nlp%n
             IF ( nlp%X_l( j ) >= - control%infinity ) THEN
               primal = nlp%X_l( j ) - nlp%X( j )
               dual = data%Z_l( j )
               primal_infeasibility = MAX( primal_infeasibility, primal )
               complementary_slackness                                         &
                 = MAX( complementary_slackness, ABS( primal * dual ) )
             END IF
             IF ( nlp%X_u( j ) <= control%infinity ) THEN
               primal = nlp%X( j ) - nlp%X_u( j )
               dual = data%Z_u( j )
               primal_infeasibility = MAX( primal_infeasibility, primal )
               complementary_slackness                                         &
                 = MAX( complementary_slackness, ABS( primal * dual ) )
             END IF
           END DO
           DO i = 1, nlp%m
             IF ( nlp%C_l( i ) >= - control%infinity ) THEN
               primal = nlp%C_l( i ) - nlp%C( i )
               dual = data%Y_l( i )
               primal_infeasibility = MAX( primal_infeasibility, primal )
               complementary_slackness                                         &
                 = MAX( complementary_slackness, ABS( primal * dual ) )
             END IF
             IF ( nlp%C_u( i ) <= control%infinity ) THEN
               primal = nlp%C( i ) - nlp%C_u( i )
               dual = data%Y_u( i )
               primal_infeasibility = MAX( primal_infeasibility, primal )
               complementary_slackness                                         &
                 = MAX( complementary_slackness, ABS( primal * dual ) )
             END IF
           END DO
           dual_infeasibility = TWO_NORM( nlp%gL( : nlp%n ) )
           IF ( data%printd )                                                  &
             WRITE( data%out,"( ' primal, dual, comp =', 3ES11.4 )" )          &
               primal_infeasibility, dual_infeasibility, complementary_slackness

!  check for termination of the SQP iteration

           IF ( primal_infeasibility <= data%stop_p .AND.                      &
                dual_infeasibility <= data%stop_d .AND.                        &
                complementary_slackness <= data%stop_c ) THEN
             inform%obj = nlp%f
             inform%primal_infeasibility = primal_infeasibility
             inform%dual_infeasibility = dual_infeasibility
             inform%complementary_slackness = complementary_slackness

!  if required, print details of the SQP advanced start

             IF ( data%printi ) THEN
!              IF ( data%print_iteration_header ) THEN
!                WRITE( data%out, 2010 ) prefix
!                data%print_1st_header = .FALSE.
!              END IF
               CALL CLOCK_time( data%clock_now )
               data%clock_now = data%clock_now - data%clock_start
               IF ( data%printi ) WRITE( data%out,                             &
                 "( A, I6, A1, ES16.8, 4ES8.1, 2I6, F9.2 )" ) prefix,          &
                   inform%iter + 1, data%adv, nlp%f, primal_infeasibility,     &
                   dual_infeasibility, complementary_slackness,                &
                   data%max_mu, data%iter_advanced, 0, data%clock_now
             END IF
             inform%status = GALAHAD_ok ; GO TO 800
           END IF

!  compute the advanced-start residuals

         ELSE
           data%npma = nlp%n
           DO i = 1, nlp%m
             IF ( data%C_status( i ) == 1 .OR. data%C_status( i ) == 3 ) THEN
               data%npma = data%npma + 1
               data%R( data%npma ) = nlp%C( i ) - nlp%C_l( i ) +               &
                 data%MU_l( i ) * ( LOG( data%Y_l( i ) ) - LOG( data%W_l( i ) ))
             END IF
             IF ( data%C_status( i ) == 2 .OR. data%C_status( i ) == 3 ) THEN
               data%npma = data%npma + 1 
               data%R( data%npma ) = nlp%C_u( i ) - nlp%C( i ) +               &
                 data%MU_u( i ) * ( LOG( data%Y_u( i ) ) - LOG( data%W_u( i ) ))
             END IF
           END DO
           DO j = 1, nlp%n
             IF ( data%X_status( j ) == 1 .OR. data%X_status( j ) == 3 ) THEN   
               data%npma = data%npma + 1
               data%R( data%npma ) = nlp%X( j ) - nlp%X_l( j ) +               &
                 data%NU_l( j ) * ( LOG( data%Z_l( j ) ) - LOG( data%V_l( j ) ))
             END IF
             IF ( data%X_status( j ) == 2 .OR. data%X_status( j ) == 3 ) THEN
               data%npma = data%npma + 1
               data%R( data%npma ) = nlp%X_u( j )  - nlp%X( j ) +              &
                 data%NU_u( j ) * ( LOG( data%Z_u( j ) ) - LOG( data%V_u( j ) ))
             END IF
           END DO

!  record the norm of the residuals

           data%rnorm_old = data%rnorm
           data%rnorm = TWO_NORM( data%R( : data%npma ) )
!          WRITE( data%out, "( ' r_new ', 3ES22.14, :, /, ( 5X, 3ES22.14 ) )" )&
!            data%R( : data%npma )
! write(6, "(' ||r|| = ', ES12.4 )" ) data%rnorm

!  compute the primal infeasibility & complementary_slackness after the 
!  advanced-starting step, and the exponential-penalty dual variables and
!  Lagrange multipliers

           primal_infeasibility = zero
           complementary_slackness = zero
           DO j = 1, nlp%n
             data%DZ( j ) = zero
             IF ( nlp%X_l( j ) >= - control%infinity ) THEN
               primal = nlp%X_l( j ) - nlp%X( j )
               primal_infeasibility = MAX( primal_infeasibility, primal )
               exp_arg = primal / data%NU_l( j )
               IF ( exp_arg > exp_arg_tiny ) THEN
                 dual = - data%V_l( j ) * EXP( exp_arg )
                 data%DZ( j ) = dual
                 complementary_slackness                                       &
                   = MAX( complementary_slackness, ABS( primal * dual ) )
               END IF
             END IF
             IF ( nlp%X_u( j ) <= control%infinity ) THEN
               primal = nlp%X( j ) - nlp%X_u( j )
               primal_infeasibility = MAX( primal_infeasibility, primal )
               exp_arg = primal / data%NU_u( j )
               IF ( exp_arg > exp_arg_tiny ) THEN
                 dual = data%V_u( j ) * EXP( exp_arg )
                 data%DZ( j ) = data%DZ( j ) + dual
                 complementary_slackness                                       &
                   = MAX( complementary_slackness, ABS( primal * dual ) )
               END IF
             END IF
           END DO
           DO i = 1, nlp%m
             data%DY( i ) = zero
             IF ( nlp%C_l( i ) >= - control%infinity ) THEN
               primal = nlp%C_l( i ) - nlp%C( i )
               primal_infeasibility = MAX( primal_infeasibility, primal )
               exp_arg = primal / data%MU_l( i )
               IF ( exp_arg > exp_arg_tiny ) THEN
                 dual = - data%W_l( i ) * EXP( exp_arg )
                 data%DY( i ) = dual
                 complementary_slackness                                       &
                   = MAX( complementary_slackness, ABS( primal * dual ) )
               END IF
             END IF
             IF ( nlp%C_u( i ) <= control%infinity ) THEN
               primal = nlp%C( i ) - nlp%C_u( i )
               primal_infeasibility = MAX( primal_infeasibility, primal )
               exp_arg = primal / data%MU_u( i )
               IF ( exp_arg > exp_arg_tiny ) THEN
                 dual = data%W_u( i ) * EXP( exp_arg )
                 data%DY( i ) = data%DY( i ) + dual
                 complementary_slackness                                       &
                   = MAX( complementary_slackness, ABS( primal * dual ) )
               END IF
             END IF
           END DO

!  compute the gradient of the penalty function:

           data%expo%G( : nlp%n ) = nlp%G( : nlp%n ) + data%DZ( : nlp%n )
           CALL MOP_Ax( one, nlp%J, data%DY( : nlp%m ), one,                   &
                        data%expo%G( : nlp%n ), transpose = .TRUE.,            &
                        m_matrix = nlp%m, n_matrix = nlp%n )
           dual_infeasibility = TWO_NORM( data%expo%G( : nlp%n ) )
!          WRITE( data%out,                                                    &
           IF ( data%printd ) WRITE( data%out,                                 &
             "( ' primal, dual, comp = ', 3ES11.4 )" ) primal_infeasibility,   &
             dual_infeasibility, complementary_slackness

!  check to see if the residuals are sufficiently small

           IF ( data%rnorm < data%control%stop_advanced_start ) THEN
             IF ( data%printd ) write( data%out, "( ' converged ' )" )   
             data%expo%X( : nlp%n ) = nlp%X( : nlp%n )
             inform%obj = nlp%f
             inform%primal_infeasibility = primal_infeasibility
             inform%dual_infeasibility = dual_infeasibility
             inform%complementary_slackness = complementary_slackness
             GO TO 490
           END IF
         END IF  

         IF ( data%printd ) THEN
           WRITE( data%out, "( ' ||r|| =', ES11.4 )" ) data%rnorm
           WRITE( data%out, "( ' ||r||, old, stop =', 3ES11.4 )" )             &
             data%rnorm, data%rnorm_old, data%control%stop_advanced_start 
         end if

!  check to see if the residuals have increased

         IF ( data%rnorm_old < data%rnorm ) THEN

!  make a copy of f, x, y, c, g & J in case the advanced starting point is poor

           nlp%f = data%f_old
           nlp%X( : nlp%n ) = data%X_old( : nlp%n )
           data%Y_l( : nlp%m ) = data%Y_l_old( : nlp%m )
           data%Y_u( : nlp%m ) = data%Y_u_old( : nlp%m )
           data%Z_l( : nlp%n ) = data%Z_l_old( : nlp%n )
           data%Z_u( : nlp%n ) = data%Z_u_old( : nlp%n )
           nlp%C( : nlp%m ) = data%C_old( : nlp%m )
           nlp%G( : nlp%n ) = data%G_old( : nlp%n )
           nlp%J%val( : data%J_ne ) = data%J_old( : data%J_ne )
           nlp%H%val( : data%H_ne ) = data%H_old( : data%H_ne )
           GO TO 490

!  check to see if the advanced start iteration limit has been reasched

         ELSE
           IF ( data%iter_advanced > iter_advanced_max ) GO TO 490
         END IF

!  perform another iteration of the loop

         data%iter_advanced = data%iter_advanced + 1
         GO TO 410

  490  CONTINUE

!  if required, print details of the advanced start

       IF ( data%printi ) THEN
!        IF ( data%print_iteration_header ) THEN
!          WRITE( data%out, 2010 ) prefix
!          data%print_1st_header = .FALSE.
!        END IF
         CALL CLOCK_time( data%clock_now )
         data%clock_now = data%clock_now - data%clock_start
         IF ( data%printi ) WRITE( data%out,                                   &
           "( A, I6, A1, ES16.8, 4ES8.1, 2I6, F9.2 )" ) prefix,                &
             inform%iter + 1, data%adv, nlp%f, primal_infeasibility,           &
             dual_infeasibility, complementary_slackness,                      &
             data%max_mu, data%iter_advanced, 0, data%clock_now
       END IF

!  ------------------------------------------
!  end of advanced starting point search loop
!  ------------------------------------------

  500  CONTINUE

!  ---------------------------
!  end of outer-iteration loop
!  ---------------------------

       inform%tru_inform%status = 1
       GO TO 100

!  prepare to exit

 800 CONTINUE

!  debug printing for X and G

     IF ( data%out > 0 .AND. data%print_level > 4 ) THEN
       WRITE ( data%out, 2000 ) prefix, TRIM( nlp%pname ), nlp%n
       WRITE ( data%out, 2200 ) prefix, inform%fc_eval,                       &
         prefix, inform%gj_eval, prefix, inform%hl_eval, prefix, inform%iter, &
         prefix, inform%obj, prefix, inform%dual_infeasibility
       WRITE ( data%out, 2210 ) prefix
!      l = nlp%n
       l = 2
       DO j = 1, 2
          IF ( j == 1 ) THEN
             ir = 1 ; ic = MIN( l, nlp%n )
          ELSE
             IF ( ic < nlp%n - l ) WRITE( data%out, 2240 ) prefix
             ir = MAX( ic + 1, nlp%n - ic + 1 ) ; ic = nlp%n
          END IF
          IF ( ALLOCATED( nlp%vnames ) ) THEN
            DO i = ir, ic
               WRITE( data%out, 2220 ) prefix, nlp%vnames( i ),                &
                 nlp%X_l( i ), nlp%X( i ), nlp%X_u( i ), data%expo%G( i )
            END DO
          ELSE
            DO i = ir, ic
               WRITE( data%out, 2230 ) prefix, i,                              &
                 nlp%X_l( i ), nlp%X( i ), nlp%X_u( i ), data%expo%G( i )
            END DO
          END IF
       END DO
     END IF

!  record the time

     CALL CPU_time( data%time_record ) ; CALL CLOCK_time( data%clock_record )
     inform%time%total = data%time_record - data%time_start
     inform%time%clock_total = data%clock_record - data%clock_start

     IF ( data%printi ) THEN
!      WRITE ( data%out, 2000 ) nlp%pname, nlp%n
       WRITE ( data%out, 2200 ) prefix, inform%fc_eval, prefix,                &
                                inform%gj_eval, prefix, inform%hl_eval,        &
                                prefix, inform%iter, prefix, inform%obj,       &
                                prefix, inform%dual_infeasibility
!      WRITE ( data%out, 2210 )
!      IF ( data%print_level > 3 ) THEN
!         l = nlp%n
!      ELSE
!         l = 2
!      END IF
!      DO j = 1, 2
!         IF ( j == 1 ) THEN
!            ir = 1 ; ic = MIN( l, nlp%n )
!         ELSE
!            IF ( ic < nlp%n - l ) WRITE( data%out, 2240 )
!            ir = MAX( ic + 1, nlp%n - ic + 1 ) ; ic = nlp%n
!         END IF
!         DO i = ir, ic
!            WRITE ( data%out, 2220 ) nlp%vnames( i ), nlp%X_l( i ),
!              nlp%X( i ), nlp%X_u( i ), data%expo%G( i )
!         END DO
!      END DO
!!$    IF ( .NOT. data%monotone ) WRITE( data%out,                             &
!!$        "( A, '  Non-monotone method used (history = ', I0, ')' )" ) prefix,&
!!$      data%non_monotone_history
    IF ( data%no_bounds .AND. data%control%subproblem_direct ) THEN
!!$      IF ( inform%TRS_inform%dense_factorization ) THEN
!!$        WRITE( data%out,                                                    &
!!$        "( A, '  Direct solution (eigen solver SYSV',                       &
!!$       &      ') of the trust-region sub-problem' )" ) prefix
!!$      ELSE
!!$        WRITE( data%out,                                                    &
!!$        "( A, '  Direct solution (solver ', A,                              &
!!$       &      ') of the trust-region sub-problem' )" )                      &
!!$           prefix, TRIM( data%control%TRS_control%definite_linear_solver )
!!$      END IF
!!$      WRITE( data%out, "( A, '  Number of factorization = ', I0,            &
!!$     &     ', factorization time = ', F0.2, ' seconds'  )" ) prefix,        &
!!$        inform%TRS_inform%factorizations,                                   &
!!$        inform%TRS_inform%time%clock_factorize
!!$      IF ( TRIM( data%control%TRS_control%definite_linear_solver ) ==       &
!!$           'pbtr' ) THEN
!!$        WRITE( data%out, "( A, '  Max entries in factors = ', I0,           &
!!$       & ', semi-bandwidth = ', I0  )" ) prefix, inform%max_entries_factors,&
!!$           inform%TRS_inform%SLS_inform%semi_bandwidth
!!$      ELSE
!!$        WRITE( data%out, "( A, '  Max entries in factors = ', I0 )" )       &
!!$          prefix, inform%max_entries_factors
!!$      END IF
!!$    ELSE
!!$      IF ( data%nprec > 0 )                                                 &
!!$        WRITE( data%out, "( A, '  Final Hessian semi-bandwidth (original,', &
!!$       &     ' re-ordered) = ', I0, ', ', I0 )" ) prefix,                   &
!!$          inform%PSLS_inform%semi_bandwidth,                                &
!!$          inform%PSLS_inform%reordered_semi_bandwidth
!!$      IF ( data%no_bounds ) THEN
!!$        SELECT CASE ( data%nprec )
!!$        CASE ( - 3 )
!!$          WRITE( data%out, "( A, '  User-defined norm used' )" )            &
!!$            prefix
!!$        CASE ( - 2 )
!!$          WRITE( data%out, "( A, 2X, I0, '-step Limited Memory ',           &
!!$         &  'norm used' )" ) prefix, data%lbfgs_mem
!!$        CASE ( - 1 )
!!$          WRITE( data%out, "( A, '  Two-norm used' )" ) prefix
!!$        CASE ( 1 )
!!$          WRITE( data%out, "( A, '  Diagonal norm used' )" ) prefix
!!$        CASE ( 2 )
!!$          WRITE( data%out, "( A, '  Band norm (semi-bandwidth ',            &
!!$         &   I0, ') used' )" ) prefix, inform%PSLS_inform%semi_bandwidth_used
!!$        CASE ( 3 )
!!$          WRITE( data%out, "( A, '  Re-ordered band norm (semi-bandwidth ', &
!!$         &   I0, ') used' )" ) prefix, inform%PSLS_inform%semi_bandwidth_used
!!$        CASE ( 4 )
!!$          WRITE( data%out, "( A, '  SE (solver ', A, ') full norm used' )" )&
!!$            prefix, TRIM( data%control%PSLS_control%definite_linear_solver )
!!$        CASE ( 5 )
!!$          WRITE( data%out, "( A, '  GMPS (solver ', A, ') full norm used')")&
!!$            prefix, TRIM( data%control%PSLS_control%symmetric_linear_solver )
!!$        CASE ( 6 )
!!$          WRITE( data%out, "(A,'  Lin-More''(', I0, ') incomplete Cholesky',&
!!$         &  ' factorization used ' )" ) prefix, data%control%icfs_vectors
!!$        END SELECT
!!$      ELSE
!!$        SELECT CASE ( data%nprec )
!!$        CASE ( - 3 )
!!$          WRITE( data%out, "( A, '  User-defined preconditioner used' )" )  &
!!$            prefix
!!$        CASE ( - 2 )
!!$          WRITE( data%out, "( A, 2X, I0, '-step Limited Memory ',           &
!!$         &  'preconditioner used' )" ) prefix, data%lbfgs_mem
!!$        CASE ( - 1 )
!!$          WRITE( data%out, "( A, '  No preconditioner used' )" ) prefix
!!$        CASE ( 1 )
!!$          WRITE( data%out, "( A, '  Diagonal preconditioner used' )" ) prefix
!!$        CASE ( 2 )
!!$          WRITE( data%out, "( A, '  Band preconditioner (semi-bandwidth ',  &
!!$         &   I0, ') used' )" ) prefix, inform%PSLS_inform%semi_bandwidth_used
!!$        CASE ( 3 )
!!$          WRITE( data%out, "( A, '  Re-ordered band preconditioner',        &
!!$         &   ' (semi-bandwidth ', I0, ') used' )" )                         &
!!$            prefix, inform%PSLS_inform%semi_bandwidth_used
!!$        CASE ( 4 )
!!$          WRITE( data%out, "( A, '  SE (solver ', A,                        &
!!$         &   ') full preconditioner used' )" )                              &
!!$            prefix, TRIM( data%control%PSLS_control%definite_linear_solver )
!!$        CASE ( 5 )
!!$          WRITE( data%out, "( A, '  GMPS (solver ', A,                      &
!!$         &   ') full preconditioner used' )" )                              &
!!$            prefix, TRIM( data%control%PSLS_control%symmetric_linear_solver )
!!$        CASE ( 6 )
!!$          WRITE( data%out, "(A,'  Lin-More''(', I0, ') incomplete Cholesky',&
!!$         &  ' factorization used ' )" ) prefix, data%control%icfs_vectors
!!$        END SELECT
!!$      END IF
!!$      IF ( data%control%renormalize_radius ) WRITE( data%out,               &
!!$         "( A, '  Radius renormalized' )" ) prefix
       END IF
       WRITE ( data%out, "( A, ' Total time = ', 0P, F0.2, ' seconds', / )" )  &
         prefix, inform%time%clock_total
     END IF
     IF ( inform%status /= GALAHAD_OK ) GO TO 990
     RETURN

!  -------------
!  Error returns
!  -------------

 980 CONTINUE
     CALL CPU_time( data%time_record ) ; CALL CLOCK_time( data%clock_record )
     inform%time%total = data%time_record - data%time_start
     inform%time%clock_total = data%clock_record - data%clock_start
     RETURN

 990 CONTINUE
     CALL CPU_time( data%time_record ) ; CALL CLOCK_time( data%clock_record )
     inform%time%total = data%time_record - data%time_start
     inform%time%clock_total = data%clock_record - data%clock_start
     IF ( data%printi ) THEN
       CALL SYMBOLS_status( inform%status, data%out, prefix, 'EXPO_solve' )
       WRITE( data%out, "( ' ' )" )
     END IF
     RETURN

!  Non-executable statements

 2000 FORMAT( /, A, ' Problem: ', A, ' n = ', I0 )
 2010 FORMAT( A, '  iter     objective    pr-feas du-feas cmp-slk ',           &
              ' max mu inner  stop cpu time' )
 2200 FORMAT( /, A, ' # function evaluations = ', I0,                          &
              /, A, ' # gradient evaluations = ', I0,                          &
              /, A, ' # Hessian evaluations  = ', I0,                          &
              /, A, ' # major iterations     = ', I0,                          &
             //, A, ' Terminal objective value =', ES22.14,                    &
              /, A, ' Terminal gradient norm   =', ES12.4 )
 2210 FORMAT( /, A, ' name             X_l        X         X_u         G ' )
 2220 FORMAT(  A, 1X, A10, 4ES12.4 )
 2230 FORMAT(  A, 1X, I10, 4ES12.4 )
 2240 FORMAT( A, ' .          ........... ...........' )
 2250 FORMAT( ' ', A3, ' =      ', 5ES12.4, :/ ( 6ES12.4, : ) )

 !  End of subroutine EXPO_solve

     END SUBROUTINE EXPO_solve

!-*-*-*-  G A L A H A D -  E X P O _ p r o j e c t i o n   F U N C T I O N -*-*-

     FUNCTION EXPO_projection( n, X, X_l, X_u )

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!  Compute the projection of x into the set x_l <= x <= x_u

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     INTEGER ( KIND = ip_ ), INTENT( IN ) :: n
     REAL ( KIND = rp_ ), INTENT( IN ), DIMENSION( n ) :: X, X_l, X_u
     REAL ( KIND = rp_ ), DIMENSION( n ) :: EXPO_projection

!  compute the projection

     EXPO_projection = MAX( X_l, MIN( X, X_u ) )
     RETURN

 !  End of function EXPO_projection

     END FUNCTION EXPO_projection

!-*-  G A L A H A D -  E X P O _ i n f e a s i b i l i t y   F U N C T I O N -*-

     FUNCTION EXPO_infeasibility( n, X, X_l, X_u, infinity )
     REAL ( KIND = rp_ ) :: EXPO_infeasibility

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!  Compute the infinity norm of the infeasiblity of x wrt the set
!  x_l <= x <= x_u, where any bound with absolute value > infinity is absent

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     INTEGER ( KIND = ip_ ), INTENT( IN ) :: n
     REAL ( KIND = rp_ ), INTENT( IN ) :: infinity
     REAL ( KIND = rp_ ), INTENT( IN ), DIMENSION( n ) :: X, X_l, X_u

!-----------------------------------------------
!   L o c a l   V a r i a b l e s
!-----------------------------------------------

     INTEGER ( KIND = ip_ ) :: j

!  compute the infeasibility

     EXPO_infeasibility = zero
     DO j = 1, n
       IF ( X_l( j ) >= - infinity )                                           &
         EXPO_infeasibility = MAX( EXPO_infeasibility, X_l( j ) - X( j ) )
       IF ( X_u( j ) <= infinity )                                             &
         EXPO_infeasibility = MAX( EXPO_infeasibility, X( j ) - X_u( j ) )
     END DO
     RETURN

 !  End of function EXPO_infeasibility

     END FUNCTION EXPO_infeasibility

!-  G A L A H A D -  E X P O _ c o m p l e m e n t a r i t y   F U N C T I O N -

     FUNCTION EXPO_complementarity( n, X, X_l, X_u, Z_l, Z_u, infinity )
     REAL ( KIND = rp_ ) :: EXPO_complementarity

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!  Compute the complementarity of (x,z) wrt the set x_l <= x <= x_u,
!  where any bound with absolute value > infinity is absent

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     INTEGER ( KIND = ip_ ), INTENT( IN ) :: n
     REAL ( KIND = rp_ ), INTENT( IN ) :: infinity
     REAL ( KIND = rp_ ), INTENT( IN ), DIMENSION( n ) :: X, X_l, X_u
     REAL ( KIND = rp_ ), INTENT( IN ), DIMENSION( n ) :: Z_l, Z_u

!-----------------------------------------------
!   L o c a l   V a r i a b l e s
!-----------------------------------------------

     INTEGER ( KIND = ip_ ) :: j

!  compute the infeasibility

     EXPO_complementarity = zero
     DO j = 1, n
       IF ( X_l( j ) >= - infinity )                                           &
         EXPO_complementarity = MAX( EXPO_complementarity,                     &
                                    ( X( j ) - X_l( j ) ) * Z_l( j ) )
       IF ( X_u( j ) <= infinity )                                             &
         EXPO_complementarity = MAX( EXPO_complementarity,                     &
                                    - ( X( j ) - X_u( j ) ) * Z_u( j ) )
     END DO
     RETURN

 !  End of function EXPO_complementarity

     END FUNCTION EXPO_complementarity

!-*-*-  E X P O _ r e d u c e d  _ g r a d i e n t _ n o r m  F U C T I O N  -*-

     FUNCTION EXPO_reduced_gradient_norm( n, X, G, X_l, X_u )
     REAL ( KIND = rp_ ) :: EXPO_reduced_gradient_norm

!  Compute the norm of the reduced gradient in the feasible box

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     INTEGER ( KIND = ip_ ), INTENT( IN ) ::  n
     REAL ( KIND = rp_ ), INTENT( IN  ), DIMENSION( n ) :: X, G, X_l, X_u

!-----------------------------------------------
!   L o c a l   V a r i a b l e s
!-----------------------------------------------

     INTEGER ( KIND = ip_ ) :: i
     REAL ( KIND = rp_ ) :: gi, reduced_gradient_norm

     reduced_gradient_norm = zero
     DO i = 1, n
       gi = G( i )
       IF ( gi == zero ) CYCLE

!  Compute the projection of the gradient within the box

       IF ( gi < zero ) THEN
         gi = - MIN( ABS( X_u( i ) - X( i ) ), - gi )
       ELSE
         gi = MIN( ABS( X_l( i ) - X( i ) ), gi )
       END IF
       reduced_gradient_norm = MAX( reduced_gradient_norm, ABS( gi ) )
     END DO
     EXPO_reduced_gradient_norm = reduced_gradient_norm

     RETURN

!  End of EXPO_reduced_gradient_norm

     END FUNCTION EXPO_reduced_gradient_norm

!-*-*-*-*-*-*-*-*-*-*-  E X P O _ a c t i v e  F U C T I O N  -*-*-*-*-*-*-*-*-

     FUNCTION EXPO_active( n, X, X_l, X_u )
     INTEGER ( KIND = ip_ ) :: EXPO_active

!  Count the number of active bounds

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     INTEGER ( KIND = ip_ ), INTENT( IN ) ::  n
     REAL ( KIND = rp_ ), INTENT( IN  ), DIMENSION( n ) :: X, X_l, X_u

!-----------------------------------------------
!   L o c a l   V a r i a b l e s
!-----------------------------------------------

     INTEGER ( KIND = ip_ ) :: i, n_active

     n_active = 0
     DO i = 1, n
       IF ( ABS( X( i ) - X_l( i ) ) <= epsmch ) THEN
         n_active = n_active + 1
       ELSE IF ( ABS( X( i ) - X_u( i ) ) <= epsmch ) THEN
         n_active = n_active + 1
       END IF
     END DO
     EXPO_active = n_active

     RETURN

!  End of EXPO_active

     END FUNCTION EXPO_active

!-*-*-*-  G A L A H A D -  E X P O _ m a p _ s e t   S U B R O U T I N E  -*-*-*

     SUBROUTINE EXPO_map_set( A, B, MAP_D, MAP_B, status, alloc_status )

!  find a mapping of the entries of the matrix B and the diagonal matrix D
!  into A. A should be stored by columns (either as a sparse or dense matrix)
!  while B can be in any supported GALAHAD format. The entries of MAP_D(i)
!  should be set to 0 (entry i is a zero) or 1 (it isn't a zero); on exit
!  the 1s will be replaced by the position in A, and A will have been expanded
!  to include entries in B and D that were missing; in that case A will no
!  longer be arranged by columns, but will still be in coordianate form

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( SMT_type ), INTENT( INOUT ) :: A
     TYPE ( SMT_type ), INTENT( IN ) :: B
     INTEGER ( KIND = ip_ ), INTENT( INOUT ), DIMENSION( B%n ) :: MAP_D
     INTEGER ( KIND = ip_ ), INTENT( OUT ), DIMENSION( B%ne ) :: MAP_B
     INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status, alloc_status

!-----------------------------------------------
!   L o c a l   V a r i a b l e s
!-----------------------------------------------

     INTEGER ( KIND = ip_ ) :: i, j, l, ll, new_entries, a_ne, buffer
     LOGICAL :: diagonal
     INTEGER ( KIND = ip_ ), DIMENSION( B%m ) :: IW
     INTEGER ( KIND = ip_ ), DIMENSION( B%n + 1 ) :: PTR
     INTEGER ( KIND = ip_ ), DIMENSION( B%ne ) :: ROW, ORDER

!  count the numbers of entries in each column of B

     SELECT CASE ( SMT_get( B%type ) )
     CASE ( 'DENSE' )
       DO j = 1, B%n
         PTR( j + 1 ) = B%n + 1 - j
       END DO
     CASE ( 'SPARSE_BY_ROWS' )
       PTR( 2 : B%n + 1 ) = 0
       DO i = 1, B%n
         DO l = B%ptr( i ), B%ptr( i + 1 ) - 1
           j = B%col( l ) + 1
           PTR( j ) = PTR( j ) + 1
         END DO
       END DO
     CASE ( 'COORDINATE' )
       PTR( 2 : B%n + 1 ) = 0
       DO l = 1, B%ne
         j = B%col( l ) + 1
         PTR( j ) = PTR( j ) + 1
       END DO
     CASE ( 'DIAGONAL', 'SCALED_IDENTITY', 'IDENTITY' )
       PTR( 2 : B%n + 1 ) = 1
     END SELECT

!  set the starting addresses for each column of B

     PTR( 1 ) = 1
     DO i = 2, B%n + 1
       PTR( i ) = PTR( i ) + PTR( i - 1 )
     END DO

!  compute the column ordering of B

     SELECT CASE ( SMT_get( B%type ) )
     CASE ( 'DENSE' )
       l = 0
       DO i = 1, B%n
         DO j = 1, i
           l = l + 1
           ll = PTR( j )
           ROW( ll ) = i
           ORDER( ll ) = l
           PTR( j ) = ll + 1
         END DO
       END DO
     CASE ( 'SPARSE_BY_ROWS' )
       DO i = 1, B%n
         DO l = B%ptr( i ), B%ptr( i + 1 ) - 1
           j = B%col( l )
           ll = PTR( j )
           ROW( ll ) = i
           ORDER( ll ) = l
           PTR( j ) = ll + 1
         END DO
       END DO
     CASE ( 'COORDINATE' )
       DO l = 1, B%ne
         j = B%col( l )
         ll = PTR( j )
         ROW( ll ) = B%row( l )
         ORDER( ll ) = l
         PTR( j ) = ll + 1
       END DO
     CASE ( 'DIAGONAL', 'SCALED_IDENTITY', 'IDENTITY' )
       DO l = 1, B%n
         j = l
         ll = PTR( j )
         ROW( ll ) = j
         ORDER( ll ) = l
         PTR( j ) = ll + 1
       END DO
     END SELECT

!  reset the starting addresses for each column of B

     DO i = B%n, 1, - 1
       PTR( i + 1 ) = PTR( i )
     END DO
     PTR( 1 ) = 1

!  for each column in turn, find the position in A of each entry of B if it
!  exists; count any that aren't in A in preparation for a second pass.

     IW( : B%m ) = 0 ; new_entries = 0
     IF ( SMT_get( A%type ) == 'SPARSE_BY_COLUMNS' .OR.                        &
          SMT_get( A%type ) == 'COORDINATE' ) THEN
       DO j = 1, A%n

!  flag all entries in the j-th column of A by setting the component of IW > 0

         DO l = A%ptr( j ), A%ptr( j + 1 ) - 1
           IW( A%row( l ) ) = l
         END DO

!  record whether the matrix D has an entry in this column

         diagonal = MAP_D( j ) == 1

!  march through the entries in the j-th column of B and D trying to match
!  them to A; record the number that do not occur in A

         DO l = PTR( j ), PTR( j + 1 ) - 1
           i =  ROW( l )
           IF ( IW( i ) > 0 ) THEN
             MAP_B( ORDER( l ) ) = IW( i )
             IF ( diagonal .AND. i == j ) THEN
               diagonal = .FALSE.
               MAP_D( j ) = IW( i )
             END IF
           ELSE
             IF ( diagonal .AND. i == j ) diagonal = .FALSE.
             new_entries = new_entries + 1
           END IF
         END DO
         IF ( diagonal ) new_entries = new_entries + 1

!  reset IW to 0 before processing the next column

         DO l = A%ptr( j ), A%ptr( j + 1 ) - 1
           IW( A%row( l ) ) = 0
         END DO
       END DO
     ELSE ! dense A
       ll = 0
       DO j = 1, A%n
         MAP_D( j ) = ll + 1
         DO i = 1, A%m
           ll = ll + 1
           IW( i ) = ll
         END DO
         DO l = PTR( j ), PTR( j + 1 ) - 1
           MAP_B( ORDER( l ) ) = IW( ROW( l ) )
         END DO
         IW( : A%m ) = 0
       END DO
     END IF

!  if B has entries that do not occur in A, perform a second pass

     IF ( new_entries > 0 ) THEN

!  extend the list of row and column indices and values in A

       a_ne = A%ptr( A%n + 1 ) - 1 ; A%ne = a_ne + new_entries
       OPEN( newunit = buffer, STATUS = 'SCRATCH' )
       CALL SPACE_extend_array( A%row, a_ne, a_ne, A%ne, A%ne, buffer,         &
                                status, alloc_status )
       IF ( status /= GALAHAD_ok ) RETURN
       CALL SPACE_extend_array( A%col, a_ne, a_ne, A%ne, A%ne, buffer,         &
                                status, alloc_status )
       IF ( status /= GALAHAD_ok ) RETURN
       CALL SPACE_extend_array( A%val, a_ne, a_ne, A%ne, A%ne, buffer,         &
                                status, alloc_status )
       IF ( status /= GALAHAD_ok ) RETURN
       CLOSE( buffer )

!  insert the entries from B that weren't in A

       new_entries = 0
       DO j = 1, A%n

!  again flag all entries in the j-th column by setting the component of IW > 0
!  and record whether the matrix D has an entry in this column


         DO l = A%ptr( j ), A%ptr( j + 1 ) - 1
           IW( A%row( l ) ) = l
         END DO
         diagonal = MAP_D( j ) == 1
!if(DEBUG) write(6,*) j, diagonal, ' MAP_D', MAP_D( j )

!  march through the entries in the j-th column of B and D processing those
!  that do not occur in A

         DO l = PTR( j ), PTR( j + 1 ) - 1
           i =  ROW( l )
           IF ( IW( i ) > 0 ) THEN
             IF ( diagonal .AND. i == j ) diagonal = .FALSE.
           ELSE
             new_entries = new_entries + 1
             a_ne = a_ne + 1
!if(DEBUG) write(6,*) ' a a_ne ', a_ne
             A%row( a_ne ) = ROW( l )
             A%col( a_ne ) = j
!if(DEBUG) write(6,*) ' row, col ', A%row( a_ne ), A%col( a_ne )
             MAP_B( ORDER( l ) ) = a_ne
!if(DEBUG) write(6,*) '  MAP_B(', ORDER( l ), ') = ', a_ne
             IF ( diagonal .AND. i == j ) THEN
               diagonal = .FALSE.
!if(DEBUG) write(6,*) '  MAP_D(', j, ') = ', a_ne
               MAP_D( j ) = a_ne
             END IF
           END IF
         END DO
         IF ( diagonal ) THEN
           new_entries = new_entries + 1
           a_ne = a_ne + 1
           A%row( a_ne ) = j
           A%col( a_ne ) = j
!if(DEBUG) write(6,*) ' row, col ', A%row( a_ne ), A%col( a_ne )
!if(DEBUG) write(6,*) '  MAP_D(', j, ') = ', a_ne
           MAP_D( j ) = a_ne
         END IF

!  reset IW to 0 before processing the next column

         DO l = A%ptr( j ), A%ptr( j + 1 ) - 1
           IW( A%row( l ) ) = 0
         END DO
       END DO
     END IF

     status = GALAHAD_ok
     RETURN

!  end of subroutine EXPO_map_set

     END SUBROUTINE EXPO_map_set

!-*-*-  G A L A H A D -  E X P O _ t e r m i n a t e  S U B R O U T I N E -*-*-

     SUBROUTINE EXPO_terminate( data, control, inform )

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!   Deallocate all private storage

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( EXPO_data_type ), INTENT( INOUT ) :: data
     TYPE ( EXPO_control_type ), INTENT( IN ) :: control
     TYPE ( EXPO_inform_type ), INTENT( INOUT ) :: inform

!-----------------------------------------------
!   L o c a l   V a r i a b l e s
!-----------------------------------------------

     LOGICAL :: alive
     CHARACTER ( LEN = 80 ) :: array_name

!  Deallocate all remaining allocated arrays

     array_name = 'EXPO: data%C_status'
     CALL SPACE_dealloc_array( data%C_status,                                  &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'EXPO: data%X_status'
     CALL SPACE_dealloc_array( data%X_status,                                  &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'EXPO: data%C_index'
     CALL SPACE_dealloc_array( data%C_index,                                   &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'EXPO: data%X_index'
     CALL SPACE_dealloc_array( data%X_index,                                   &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'EXPO: data%H_map'
     CALL SPACE_dealloc_array( data%H_map,                                     &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'EXPO: data%Dz_map'
     CALL SPACE_dealloc_array( data%Dz_map,                                    &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'EXPO: data%Dy'
     CALL SPACE_dealloc_array( data%Dy,                                        &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'EXPO: data%Dz'
     CALL SPACE_dealloc_array( data%Dz,                                        &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'EXPO: data%V_l'
     CALL SPACE_dealloc_array( data%V_l,                                       &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'EXPO: data%V_u'
     CALL SPACE_dealloc_array( data%V_u,                                       &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'EXPO: data%W_l'
     CALL SPACE_dealloc_array( data%W_l,                                       &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'EXPO: data%W_u'
     CALL SPACE_dealloc_array( data%W_u,                                       &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'EXPO: data%Y_l'
     CALL SPACE_dealloc_array( data%Y_l,                                       &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'EXPO: data%Y_u'
     CALL SPACE_dealloc_array( data%Y_u,                                       &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'EXPO: data%Z_l'
     CALL SPACE_dealloc_array( data%Z_l,                                       &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'EXPO: data%Z_u'
     CALL SPACE_dealloc_array( data%Z_u,                                       &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'EXPO: data%MU_l'
     CALL SPACE_dealloc_array( data%MU_l,                                      &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'EXPO: data%MU_u'
     CALL SPACE_dealloc_array( data%MU_u,                                      &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'EXPO: data%NU_l'
     CALL SPACE_dealloc_array( data%NU_l,                                      &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'EXPO: data%NU_u'
     CALL SPACE_dealloc_array( data%NU_u,                                      &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'EXPO: data%JT%row'
     CALL SPACE_dealloc_array( data%JT%row,                                    &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'EXPO: data%JT%col'
     CALL SPACE_dealloc_array( data%JT%col,                                    &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'EXPO: data%JT%val'
     CALL SPACE_dealloc_array( data%JT%val,                                    &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'EXPO: data%expo%G'
     CALL SPACE_dealloc_array( data%expo%G,                                    &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'EXPO: data%expo%H%row'
     CALL SPACE_dealloc_array( data%expo%H%row,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'EXPO: data%expo%H%col'
     CALL SPACE_dealloc_array( data%expo%H%col,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'EXPO: data%expo%H%val'
     CALL SPACE_dealloc_array( data%expo%H%val,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'EXPO: data%X_old'
     CALL SPACE_dealloc_array( data%X_old,                                     &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'EXPO: data%Y_l_old'
     CALL SPACE_dealloc_array( data%Y_l_old,                                   &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'EXPO: data%Y_u_old'
     CALL SPACE_dealloc_array( data%Y_u_old,                                   &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'EXPO: data%Z_l_old'
     CALL SPACE_dealloc_array( data%Z_l_old,                                   &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'EXPO: data%Z_u_old'
     CALL SPACE_dealloc_array( data%Z_u_old,                                   &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'EXPO: data%G_old'
     CALL SPACE_dealloc_array( data%G_old,                                     &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'EXPO: data%C_old'
     CALL SPACE_dealloc_array( data%C_old,                                     &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'EXPO: data%J_old'
     CALL SPACE_dealloc_array( data%J_old,                                     &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'EXPO: data%H_old'
     CALL SPACE_dealloc_array( data%H_old,                                     &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

!  Deallocate all arrays allocated within BSC

     CALL BSC_terminate( data%BSC_data, data%control%BSC_control,              &
                          inform%BSC_inform )
     inform%status = inform%BSC_inform%status
     IF ( inform%status /= 0 ) THEN
       inform%alloc_status = inform%BSC_inform%alloc_status
       inform%bad_alloc = inform%BSC_inform%bad_alloc
       IF ( control%deallocate_error_fatal ) RETURN
     END IF

!  Deallocate all arrays allocated within SSLS

     CALL SSLS_terminate( data%SSLS_data, data%control%SSLS_control,           &
                          inform%SSLS_inform )
     inform%status = inform%SSLS_inform%status
     IF ( inform%status /= 0 ) THEN
       inform%alloc_status = inform%SSLS_inform%alloc_status
       inform%bad_alloc = inform%SSLS_inform%bad_alloc
       IF ( control%deallocate_error_fatal ) RETURN
     END IF

!  Deallocate all components of the remaining internal matrices

     array_name = 'EXPO: data%JT'
     CALL SPACE_dealloc_smt_type( data%JT,                                     &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'EXPO: data%B_ssls'
     CALL SPACE_dealloc_smt_type( data%B_ssls,                                 &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'EXPO: data%C_ssls'
     CALL SPACE_dealloc_smt_type( data%C_ssls,                                 &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'EXPO: data%expo%H'
     CALL SPACE_dealloc_smt_type( data%expo%H,                                 &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

!  Close and delete 'alive' file

     IF ( control%alive_unit > 0 ) THEN
       INQUIRE( FILE = control%alive_file, EXIST = alive )
       IF ( alive .AND. control%alive_unit > 0 ) THEN
         OPEN( control%alive_unit, FILE = control%alive_file,                  &
               FORM = 'FORMATTED', STATUS = 'UNKNOWN' )
         REWIND control%alive_unit
         CLOSE( control%alive_unit, STATUS = 'DELETE' )
       END IF
     END IF

     RETURN

!  End of subroutine EXPO_terminate

     END SUBROUTINE EXPO_terminate

! - G A L A H A D -  E X P O _ f u l l _ t e r m i n a t e  S U B R O U T I N E-

     SUBROUTINE EXPO_full_terminate( data, control, inform )

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!   Deallocate all private storage

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( EXPO_full_data_type ), INTENT( INOUT ) :: data
     TYPE ( EXPO_control_type ), INTENT( IN ) :: control
     TYPE ( EXPO_inform_type ), INTENT( INOUT ) :: inform

!-----------------------------------------------
!   L o c a l   V a r i a b l e s
!-----------------------------------------------

     CHARACTER ( LEN = 80 ) :: array_name

!  deallocate workspace

     CALL EXPO_terminate( data%expo_data, control, inform )

!  deallocate any internal problem arrays

     array_name = 'expo: data%nlp%X'
     CALL SPACE_dealloc_array( data%nlp%X,                                     &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'expo: data%nlp%Y'
     CALL SPACE_dealloc_array( data%nlp%Y,                                     &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'expo: data%nlp%Z'
     CALL SPACE_dealloc_array( data%nlp%Z,                                     &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'expo: data%nlp%C'
     CALL SPACE_dealloc_array( data%nlp%C,                                     &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'expo: data%nlp%G'
     CALL SPACE_dealloc_array( data%nlp%G,                                     &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'expo: data%nlp%X_l'
     CALL SPACE_dealloc_array( data%nlp%X_l,                                   &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'expo: data%nlp%X_u'
     CALL SPACE_dealloc_array( data%nlp%X_u,                                   &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'expo: data%nlp%C_l'
     CALL SPACE_dealloc_array( data%nlp%C_l,                                   &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'expo: data%nlp%C_u'
     CALL SPACE_dealloc_array( data%nlp%C_u,                                   &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'expo: data%nlp%GL'
     CALL SPACE_dealloc_array( data%nlp%GL,                                    &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'expo: data%nlp%J%row'
     CALL SPACE_dealloc_array( data%nlp%J%row,                                 &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'expo: data%nlp%J%col'
     CALL SPACE_dealloc_array( data%nlp%J%col,                                 &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'expo: data%nlp%J%ptr'
     CALL SPACE_dealloc_array( data%nlp%J%ptr,                                 &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'expo: data%nlp%J%val'
     CALL SPACE_dealloc_array( data%nlp%J%val,                                 &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'expo: data%nlp%J%type'
     CALL SPACE_dealloc_array( data%nlp%J%type,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'expo: data%nlp%H%row'
     CALL SPACE_dealloc_array( data%nlp%H%row,                                 &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'expo: data%nlp%H%col'
     CALL SPACE_dealloc_array( data%nlp%H%col,                                 &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'expo: data%nlp%H%ptr'
     CALL SPACE_dealloc_array( data%nlp%H%ptr,                                 &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'expo: data%nlp%H%val'
     CALL SPACE_dealloc_array( data%nlp%H%val,                                 &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'expo: data%nlp%H%type'
     CALL SPACE_dealloc_array( data%nlp%H%type,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     RETURN

!  End of subroutine EXPO_full_terminate

     END SUBROUTINE EXPO_full_terminate

! -----------------------------------------------------------------------------
! =============================================================================
! -----------------------------------------------------------------------------
!              specific interfaces to make calls from C easier
! -----------------------------------------------------------------------------
! =============================================================================
! -----------------------------------------------------------------------------

!-*-*-*-  G A L A H A D -  E X P O _ i m p o r t _ S U B R O U T I N E -*-*-*-

     SUBROUTINE EXPO_import( control, data, status, n, m,                      &
                             J_type, J_ne, J_row, J_col, J_ptr,                &
                             H_type, H_ne, H_row, H_col, H_ptr )

!  import fixed problem data into internal storage prior to solution.
!  Arguments are as follows:

!  control is a derived type whose components are described in the leading
!   comments to EXPO_solve
!
!  data is a scalar variable of type EXPO_full_data_type used for internal data
!
!  status is a scalar variable of type default intege that indicates the
!   success or otherwise of the import. Possible values are:
!
!    1. The import was succesful, and the package is ready for the solve phase
!
!   -1. An allocation error occurred. A message indicating the offending
!       array is written on unit control.error, and the returned allocation
!       status and a string containing the name of the offending array
!       are held in inform.alloc_status and inform.bad_alloc respectively.
!   -2. A deallocation error occurred.  A message indicating the offending
!       array is written on unit control.error and the returned allocation
!       status and a string containing the name of the offending array
!       are held in inform.alloc_status and inform.bad_alloc respectively.
!  -79. An optional array required by storage type H_type or P_type is missing
!  -90. A storage type does not contain one of the relevant strings 'DENSE',
!       'COORDINATE', 'SPARSE_BY_ROWS' or 'DIAGONAL'.
!
!  n is a scalar variable of type default integer, that holds the number of
!   variables
!
!  m is a scalar variable of type default integer, that holds the number of
!   residuals
!
!  J_type is a character string that specifies the Jacobian storage scheme
!   used. It should be one of 'coordinate', 'sparse_by_rows', 'dense'
!   or 'absent', the latter if access to the Jacobian is via matrix-vector
!   products; lower or upper case variants are allowed
!
!  J_ne is a scalar variable of type default integer, that holds the number of
!   entries in J in the sparse co-ordinate storage scheme. It need not be set
!  for any of the other schemes.
!
!  J_row is a rank-one array of type default integer, that holds the row
!   indices J in the sparse co-ordinate storage scheme. It need not be set
!   for any of the other schemes, and in this case can be of length 0
!
!  J_col is a rank-one array of type default integer, that holds the column
!   indices of J in either the sparse co-ordinate, or the sparse row-wise
!   storage scheme. It need not be set when the dense scheme is used, and
!   in this case can be of length 0
!
!  J_ptr is a rank-one array of dimension n+1 and type default integer,
!   that holds the starting position of each row of J, as well as the total
!   number of entries plus one, in the sparse row-wise storage scheme.
!   It need not be set when the other schemes are used, and in this case
!   can be of length 0
!
!  H_type is a character string that specifies the Hessian storage scheme
!   used. It should be one of 'coordinate', 'sparse_by_rows', 'dense'
!   'diagonal' or 'absent', the latter if access to the Hessian is via
!   matrix-vector products; lower or upper case variants are allowed.
!
!  H_ne is a scalar variable of type default integer, that holds the number of
!   entries in the lower triangular part of H in the sparse co-ordinate
!   storage scheme. It need not be set for any of the other three schemes.
!
!  H_row is a rank-one array of type default integer, that holds
!   the row indices of the lower triangular part of H in the sparse
!   co-ordinate storage scheme. It need not be set for any of the other
!   three schemes, and in this case can be of length 0
!
!  H_col is a rank-one array of type default integer,
!   that holds the column indices of the lower triangular part of H in either
!   the sparse co-ordinate, or the sparse row-wise storage scheme. It need not
!   be set when the dense or diagonal storage schemes are used, and in this
!   case can be of length 0
!
!  H_ptr is a rank-one array of dimension n+1 and type default
!   integer, that holds the starting position of  each row of the lower
!   triangular part of H, as well as the total number of entries plus one,
!   in the sparse row-wise storage scheme. It need not be set when the
!   other schemes are used, and in this case can be of length 0
!
!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( EXPO_control_type ), INTENT( INOUT ) :: control
     TYPE ( EXPO_full_data_type ), INTENT( INOUT ) :: data
     INTEGER ( KIND = ip_ ), INTENT( IN ) :: n, m, J_ne, H_ne
     INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status
     CHARACTER ( LEN = * ), INTENT( IN ) :: J_type, H_type
     INTEGER ( KIND = ip_ ), DIMENSION( : ), OPTIONAL, INTENT( IN ) :: J_row
     INTEGER ( KIND = ip_ ), DIMENSION( : ), OPTIONAL, INTENT( IN ) :: J_col
     INTEGER ( KIND = ip_ ), DIMENSION( : ), OPTIONAL, INTENT( IN ) :: J_ptr
     INTEGER ( KIND = ip_ ), DIMENSION( : ), OPTIONAL, INTENT( IN ) :: H_row
     INTEGER ( KIND = ip_ ), DIMENSION( : ), OPTIONAL, INTENT( IN ) :: H_col
     INTEGER ( KIND = ip_ ), DIMENSION( : ), OPTIONAL, INTENT( IN ) :: H_ptr

!  local variables

     INTEGER ( KIND = ip_ ) :: error
     LOGICAL :: deallocate_error_fatal, space_critical
     CHARACTER ( LEN = 80 ) :: array_name

!  copy control to data

     data%expo_control = control

     error = data%expo_control%error
     space_critical = data%expo_control%space_critical
     deallocate_error_fatal = data%expo_control%deallocate_error_fatal

!  allocate space if required

     array_name = 'expo: data%nlp%X_l'
     CALL SPACE_resize_array( n, data%nlp%X_l,                                 &
            data%expo_inform%status, data%expo_inform%alloc_status,            &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%expo_inform%bad_alloc, out = error )
     IF ( data%expo_inform%status /= 0 ) GO TO 900

     array_name = 'expo: data%nlp%X_u'
     CALL SPACE_resize_array( n, data%nlp%X_u,                                 &
            data%expo_inform%status, data%expo_inform%alloc_status,            &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%expo_inform%bad_alloc, out = error )
     IF ( data%expo_inform%status /= 0 ) GO TO 900

     array_name = 'expo: data%nlp%C_l'
     CALL SPACE_resize_array( m, data%nlp%C_l,                                 &
            data%expo_inform%status, data%expo_inform%alloc_status,            &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%expo_inform%bad_alloc, out = error )
     IF ( data%expo_inform%status /= 0 ) GO TO 900

     array_name = 'expo: data%nlp%C_u'
     CALL SPACE_resize_array( m, data%nlp%C_u,                                 &
            data%expo_inform%status, data%expo_inform%alloc_status,            &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%expo_inform%bad_alloc, out = error )
     IF ( data%expo_inform%status /= 0 ) GO TO 900

     array_name = 'expo: data%nlp%X'
     CALL SPACE_resize_array( n, data%nlp%X,                                   &
            data%expo_inform%status, data%expo_inform%alloc_status,            &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%expo_inform%bad_alloc, out = error )
     IF ( data%expo_inform%status /= 0 ) GO TO 900

     array_name = 'expo: data%nlp%Y'
     CALL SPACE_resize_array( m, data%nlp%Y,                                   &
            data%expo_inform%status, data%expo_inform%alloc_status,            &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%expo_inform%bad_alloc, out = error )
     IF ( data%expo_inform%status /= 0 ) GO TO 900

     array_name = 'expo: data%nlp%Z'
     CALL SPACE_resize_array( n, data%nlp%Z,                                   &
            data%expo_inform%status, data%expo_inform%alloc_status,            &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%expo_inform%bad_alloc, out = error )
     IF ( data%expo_inform%status /= 0 ) GO TO 900

     array_name = 'expo: data%nlp%C'
     CALL SPACE_resize_array( m, data%nlp%C,                                   &
            data%expo_inform%status, data%expo_inform%alloc_status,            &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%expo_inform%bad_alloc, out = error )
     IF ( data%expo_inform%status /= 0 ) GO TO 900

     array_name = 'expo: data%nlp%G'
     CALL SPACE_resize_array( n, data%nlp%G,                                   &
            data%expo_inform%status, data%expo_inform%alloc_status,            &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%expo_inform%bad_alloc, out = error )
     IF ( data%expo_inform%status /= 0 ) GO TO 900

     array_name = 'expo: data%nlp%GL'
     CALL SPACE_resize_array( n, data%nlp%GL,                                  &
            data%expo_inform%status, data%expo_inform%alloc_status,            &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%expo_inform%bad_alloc, out = error )
     IF ( data%expo_inform%status /= 0 ) GO TO 900

!  put data into the required components of the nlpt storage type

     data%nlp%n = n ; data%nlp%m = m

!  set J appropriately in the nlpt storage type

     SELECT CASE ( J_type )
     CASE ( 'coordinate', 'COORDINATE' )
       IF ( .NOT. ( PRESENT( J_row ) .AND. PRESENT( J_col ) ) ) THEN
         data%expo_inform%status = GALAHAD_error_optional
         GO TO 900
       END IF
       CALL SMT_put( data%nlp%J%type, 'COORDINATE',                            &
                     data%expo_inform%alloc_status )
       data%nlp%J%n = n ; data%nlp%J%m = m
       data%nlp%J%ne = J_ne

       array_name = 'expo: data%nlp%J%row'
       CALL SPACE_resize_array( data%nlp%J%ne, data%nlp%J%row,                 &
              data%expo_inform%status, data%expo_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%expo_inform%bad_alloc, out = error )
       IF ( data%expo_inform%status /= 0 ) GO TO 900

       array_name = 'expo: data%nlp%J%col'
       CALL SPACE_resize_array( data%nlp%J%ne, data%nlp%J%col,                 &
              data%expo_inform%status, data%expo_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%expo_inform%bad_alloc, out = error )
       IF ( data%expo_inform%status /= 0 ) GO TO 900

       array_name = 'expo: data%nlp%J%val'
       CALL SPACE_resize_array( data%nlp%J%ne, data%nlp%J%val,                 &
              data%expo_inform%status, data%expo_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%expo_inform%bad_alloc, out = error )
       IF ( data%expo_inform%status /= 0 ) GO TO 900

       IF ( data%f_indexing ) THEN
         data%nlp%J%row( : data%nlp%J%ne ) = J_row( : data%nlp%J%ne )
         data%nlp%J%col( : data%nlp%J%ne ) = J_col( : data%nlp%J%ne )
       ELSE
         data%nlp%J%row( : data%nlp%J%ne ) = J_row( : data%nlp%J%ne ) + 1
         data%nlp%J%col( : data%nlp%J%ne ) = J_col( : data%nlp%J%ne ) + 1
       END IF

     CASE ( 'sparse_by_rows', 'SPARSE_BY_ROWS' )
       IF ( .NOT. ( PRESENT( J_col ) .AND. PRESENT( J_ptr ) ) ) THEN
         data%expo_inform%status = GALAHAD_error_optional
         GO TO 900
       END IF
       CALL SMT_put( data%nlp%J%type, 'SPARSE_BY_ROWS',                        &
                     data%expo_inform%alloc_status )
       data%nlp%J%n = n ; data%nlp%J%m = m
       IF ( data%f_indexing ) THEN
         data%nlp%J%ne = J_ptr( m + 1 ) - 1
       ELSE
         data%nlp%J%ne = J_ptr( m + 1 )
       END IF

       array_name = 'expo: data%nlp%J%ptr'
       CALL SPACE_resize_array( m + 1, data%nlp%J%ptr,                         &
              data%expo_inform%status, data%expo_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%expo_inform%bad_alloc, out = error )
       IF ( data%expo_inform%status /= 0 ) GO TO 900

       array_name = 'expo: data%nlp%J%col'
       CALL SPACE_resize_array( data%nlp%J%ne, data%nlp%J%col,                 &
              data%expo_inform%status, data%expo_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%expo_inform%bad_alloc, out = error )
       IF ( data%expo_inform%status /= 0 ) GO TO 900

       array_name = 'expo: data%nlp%J%val'
       CALL SPACE_resize_array( data%nlp%J%ne, data%nlp%J%val,                 &
              data%expo_inform%status, data%expo_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%expo_inform%bad_alloc, out = error )
       IF ( data%expo_inform%status /= 0 ) GO TO 900

       IF ( data%f_indexing ) THEN
         data%nlp%J%ptr( : m + 1 ) = J_ptr( : m + 1 )
         data%nlp%J%col( : data%nlp%J%ne ) = J_col( : data%nlp%J%ne )
       ELSE
         data%nlp%J%ptr( : m + 1 ) = J_ptr( : m + 1 ) + 1
         data%nlp%J%col( : data%nlp%J%ne ) = J_col( : data%nlp%J%ne ) + 1
       END IF

     CASE ( 'dense', 'DENSE' )
       CALL SMT_put( data%nlp%J%type, 'DENSE',                                 &
                     data%expo_inform%alloc_status )
       data%nlp%J%n = n ; data%nlp%J%m = m
       data%nlp%J%ne = m * n

       array_name = 'expo: data%nlp%J%val'
       CALL SPACE_resize_array( data%nlp%J%ne, data%nlp%J%val,                 &
              data%expo_inform%status, data%expo_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%expo_inform%bad_alloc, out = error )
       IF ( data%expo_inform%status /= 0 ) GO TO 900

     CASE DEFAULT
       data%expo_inform%status = GALAHAD_error_unknown_storage
       GO TO 900
     END SELECT

!  set H appropriately in the nlpt storage type

     SELECT CASE ( H_type )
     CASE ( 'coordinate', 'COORDINATE' )
       IF ( .NOT. ( PRESENT( H_row ) .AND. PRESENT( H_col ) ) ) THEN
         data%expo_inform%status = GALAHAD_error_optional
         GO TO 900
       END IF
       CALL SMT_put( data%nlp%H%type, 'COORDINATE',                            &
                     data%expo_inform%alloc_status )
       data%nlp%H%n = n
       data%nlp%H%ne = H_ne

       array_name = 'expo: data%nlp%H%row'
       CALL SPACE_resize_array( data%nlp%H%ne, data%nlp%H%row,                 &
              data%expo_inform%status, data%expo_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%expo_inform%bad_alloc, out = error )
       IF ( data%expo_inform%status /= 0 ) GO TO 900

       array_name = 'expo: data%nlp%H%col'
       CALL SPACE_resize_array( data%nlp%H%ne, data%nlp%H%col,                 &
              data%expo_inform%status, data%expo_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%expo_inform%bad_alloc, out = error )
       IF ( data%expo_inform%status /= 0 ) GO TO 900

       array_name = 'expo: data%nlp%H%val'
       CALL SPACE_resize_array( data%nlp%H%ne, data%nlp%H%val,                 &
              data%expo_inform%status, data%expo_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%expo_inform%bad_alloc, out = error )
       IF ( data%expo_inform%status /= 0 ) GO TO 900

       IF ( data%f_indexing ) THEN
         data%nlp%H%row( : data%nlp%H%ne ) = H_row( : data%nlp%H%ne )
         data%nlp%H%col( : data%nlp%H%ne ) = H_col( : data%nlp%H%ne )
       ELSE
         data%nlp%H%row( : data%nlp%H%ne ) = H_row( : data%nlp%H%ne ) + 1
         data%nlp%H%col( : data%nlp%H%ne ) = H_col( : data%nlp%H%ne ) + 1
       END IF

     CASE ( 'sparse_by_rows', 'SPARSE_BY_ROWS' )
       IF ( .NOT. ( PRESENT( H_ptr ) .AND. PRESENT( H_col ) ) ) THEN
         data%expo_inform%status = GALAHAD_error_optional
         GO TO 900
       END IF
       CALL SMT_put( data%nlp%H%type, 'SPARSE_BY_ROWS',                        &
                     data%expo_inform%alloc_status )
       data%nlp%H%n = n
       IF ( data%f_indexing ) THEN
         data%nlp%H%ne = H_ptr( n + 1 ) - 1
       ELSE
         data%nlp%H%ne = H_ptr( n + 1 )
       END IF

       array_name = 'expo: data%nlp%H%ptr'
       CALL SPACE_resize_array( n + 1, data%nlp%H%ptr,                         &
              data%expo_inform%status, data%expo_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%expo_inform%bad_alloc, out = error )
       IF ( data%expo_inform%status /= 0 ) GO TO 900

       array_name = 'expo: data%nlp%H%col'
       CALL SPACE_resize_array( data%nlp%H%ne, data%nlp%H%col,                 &
              data%expo_inform%status, data%expo_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%expo_inform%bad_alloc, out = error )
       IF ( data%expo_inform%status /= 0 ) GO TO 900

       array_name = 'expo: data%nlp%H%val'
       CALL SPACE_resize_array( data%nlp%H%ne, data%nlp%H%val,                 &
              data%expo_inform%status, data%expo_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%expo_inform%bad_alloc, out = error )
       IF ( data%expo_inform%status /= 0 ) GO TO 900

       IF ( data%f_indexing ) THEN
         data%nlp%H%ptr( : n + 1 ) = H_ptr( : n + 1 )
         data%nlp%H%col( : data%nlp%H%ne ) = H_col( : data%nlp%H%ne )
       ELSE
         data%nlp%H%ptr( : n + 1 ) = H_ptr( : n + 1 ) + 1
         data%nlp%H%col( : data%nlp%H%ne ) = H_col( : data%nlp%H%ne ) + 1
       END IF

     CASE ( 'dense', 'DENSE' )
       CALL SMT_put( data%nlp%H%type, 'DENSE',                                 &
                     data%expo_inform%alloc_status )
       data%nlp%H%n = n
       data%nlp%H%ne = ( n * ( n + 1 ) ) / 2

       array_name = 'expo: data%nlp%H%val'
       CALL SPACE_resize_array( data%nlp%H%ne, data%nlp%H%val,                 &
              data%expo_inform%status, data%expo_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%expo_inform%bad_alloc, out = error )
       IF ( data%expo_inform%status /= 0 ) GO TO 900

     CASE ( 'diagonal', 'DIAGONAL' )
       CALL SMT_put( data%nlp%H%type, 'DIAGONAL',                              &
                     data%expo_inform%alloc_status )
       data%nlp%H%n = n
       data%nlp%H%ne = n

       array_name = 'expo: data%nlp%H%val'
       CALL SPACE_resize_array( data%nlp%H%ne, data%nlp%H%val,                 &
              data%expo_inform%status, data%expo_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%expo_inform%bad_alloc, out = error )
       IF ( data%expo_inform%status /= 0 ) GO TO 900

     CASE DEFAULT
       data%expo_inform%status = GALAHAD_error_unknown_storage
       GO TO 900
     END SELECT


     status = GALAHAD_ready_to_solve
     RETURN

!  error returns

 900 CONTINUE
     status = data%expo_inform%status
     RETURN

!  End of subroutine EXPO_import

     END SUBROUTINE EXPO_import

!-  G A L A H A D -  E X P O _ r e s e t _ c o n t r o l   S U B R O U T I N E -

     SUBROUTINE EXPO_reset_control( control, data, status )

!  reset control parameters after import if required.
!  See EXPO_solve for a description of the required arguments

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( EXPO_control_type ), INTENT( IN ) :: control
     TYPE ( EXPO_full_data_type ), INTENT( INOUT ) :: data
     INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status

!  set control in internal data

     data%expo_control = control

!  flag a successful call

     status = GALAHAD_ready_to_solve
     RETURN

!  end of subroutine EXPO_reset_control

     END SUBROUTINE EXPO_reset_control

!- G A L A H A D -  E X P O _ s o l v e _ h e s s i a n _ d i r e c t  S U B -

     SUBROUTINE EXPO_solve_hessian_direct( data, userdata, status,             &
                                           C_l, C_u, X_l, X_u, X, Y, Z, C, GL, &
                                           eval_FC, eval_GJ, eval_HL )

!  solve the constrained optimization problem previously imported when access
!  to function, gradient, and Hessian operations are available via subroutine 
!  calls. See EXPO_solve for a  description of the required arguments. 
!  The variable status is a proxy for inform%status
!
!  Arguments are as follows:
!
!  C_l is a rank-one array of dimension m and type default real, that holds
!   the values c_l of the lower bounds on the optimization constraints c(x). 
!   The i-th component of C_l, i = 1, ... , m, contains (c_l)j.
!
!  C_u is a rank-one array of dimension m and type default real, that holds
!   the values c_u of the lower bounds on the optimization constraints c(x). 
!   The i-th component of C_u, i = 1, ... , m, contains (c_u)j.
!
!  X_l is a rank-one array of dimension n and type default real, that holds 
!   the values x_l of the lower bounds on the optimization variables x. 
!   The j-th component of X_l, j = 1, ... , n, contains (x_l)j.
!
!  X_u is a rank-one array of dimension n and type default real, that holds
!   the values x_u of the upper bounds on the optimization variables x. 
!   The j-th component of X_u, j = 1, ... , n, contains (x_u)j.
!
!  X is a rank-one array of dimension n and type default real, that holds 
!   the values x of the optimization variables x. It should be set to
!   an initial estimate of the minimizer on entry, and will return an
!   approximation of the minimizer on a successful exit.
!   The j-th component of X, j = 1, ... , n, contains (x)j.
!
!  Y is a rank-one array of dimension m and type default real, that holds the
!   values y of the Lagrange multiliers y. It need not be set on initial entry,
!   but will return an approximation of the Lagrange multiplers on a 
!   successful exit. The i-th component of Y, i = 1, ... , m, contains (y)i,
!   the multiplier for the i-th general constraint.
!
!  Z is a rank-one array of dimension n and type default real, that holds the
!   values z of the dual variables z. It need not be set on initial entry,
!   but will return an approximation of the dual variables on a 
!   successful exit. The j-th component of Z, j = 1, ... , n, contains (z)j,
!   the multiplier for the j-th simple-bound constraint.
!
!  C is a rank-one array of dimension m and type default real, that holds the
!   values c(x) of the constraints. It need not be set on initial entry,
!   but will return an approximation of c(x) at the approximation of the
!   minimizer x on a successful exit. 
!   The i-th component of C, i = 1, ... , m, contains (c(x))i.
!
!  GL is a rank-one array of dimension n and type default real, that holds the
!   values gl(x,y,z) of the gradient of the Lagrangian. It need not be set on 
!   initial entry,  but will return an approximation of the gradient of the
!   Lagrangian on a successful exit. 
!   The j-th component of GL, j = 1, ... , n, contains (gl)j.
!
!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: status
     TYPE ( EXPO_full_data_type ), INTENT( INOUT ) :: data
     TYPE ( USERDATA_type ), INTENT( INOUT ) :: userdata
     REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( IN ) :: C_l, C_u
     REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( IN ) :: X_l, X_u
     REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( INOUT ) :: X
     REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( OUT ) :: Y
     REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( OUT ) :: Z
     REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( OUT ) :: C
     REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( OUT ) :: GL
     EXTERNAL :: eval_FC, eval_GJ, eval_HL

     data%expo_inform%status = status

!  copy input data

     IF ( data%expo_inform%status == 1 ) THEN
       data%nlp%X( : data%nlp%n ) = X( : data%nlp%n )
       data%nlp%X_l( : data%nlp%n ) = X_l( : data%nlp%n )
       data%nlp%X_u( : data%nlp%n ) = X_u( : data%nlp%n )
       data%nlp%C_l( : data%nlp%m ) = C_l( : data%nlp%m )
       data%nlp%C_u( : data%nlp%m ) = C_u( : data%nlp%m )
     END IF

!  call the solver

     CALL EXPO_solve( data%nlp, data%expo_control, data%expo_inform,           &
                      data%expo_data, userdata, eval_FC = eval_FC,             &
                      eval_GJ = eval_GJ, eval_HL = eval_HL )

     X( : data%nlp%n ) = data%nlp%X( : data%nlp%n )
     Y( : data%nlp%m ) = data%nlp%Y( : data%nlp%m )
     Z( : data%nlp%n ) = data%nlp%Z( : data%nlp%n )
     C( : data%nlp%m ) = data%nlp%C( : data%nlp%m )
     GL( : data%nlp%n ) = data%nlp%GL( : data%nlp%n )

!  record return status

     status = data%expo_inform%status
     RETURN

!  end of subroutine EXPO_solve_hessian_direct

     END SUBROUTINE EXPO_solve_hessian_direct

!-  G A L A H A D -  E X P O _ i n f o r m a t i o n   S U B R O U T I N E  -

     SUBROUTINE EXPO_information( data, inform, status )

!  return solver information during or after solution by EXPO
!  See EXPO_solve for a description of the required arguments

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( EXPO_full_data_type ), INTENT( INOUT ) :: data
     TYPE ( EXPO_inform_type ), INTENT( OUT ) :: inform
     INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status

!  recover inform from internal data

     inform = data%expo_inform

!  flag a successful call

     status = GALAHAD_ok
     RETURN

!  end of subroutine EXPO_information

     END SUBROUTINE EXPO_information

!  End of module GALAHAD_EXPO

   END MODULE GALAHAD_EXPO_precision
