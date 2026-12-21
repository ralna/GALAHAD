! THIS VERSION: GALAHAD 5.6 - 2026-12-20 AT 16:58 GMT.
! SPDX-License-Identifier: BSD-3-Clause

#include "galahad_modules.h"

!-*-*-*-*-*-*-*-*-  G A L A H A D _ L 1 Q P    M O D U L E  -*-*-*-*-*-*-*-*-

!  Copyright reserved, Gould/Orban/Toint, for GALAHAD productions
!  Principal author: Nick Gould

!  History -
!   originally released in GALAHAD Version 3.0. June 28th 2017

!  For full documentation, see
!   http://galahad.rl.ac.uk/galahad-www/specs.html

   MODULE GALAHAD_L1QP_precision

!     ----------------------------------------------------------
!     |                                                        |
!     | Minimize the l_1 penalty function                      |
!     |                                                        |
!     |    q(x) + rho || min( A x - c_l, c_u - A x, 0 )||_1    |
!     |                                                        |
!     | or                                                     |
!     |                                                        |
!     |    s(x) + rho || min( A x - c_l, c_u - A x, 0 )||_1    |
!     |                                                        |
!     | subject to the bound constraints x_l <= x <= x_u.      |
!     |                                                        |
!     | Here q(x) is the quadratic function                    |
!     |                                                        |
!     |         q(x) = 1/2 x^T H x + g^T x + f                 |
!     |                                                        |
!     | and s(x) is the linear/seprable function               |
!     |                                                        |
!     |     s(x) = 1/2 || W * ( x - x^0 ) ||_2^2 + g^T x + f   |
!     |                                                        |
!     ----------------------------------------------------------

      USE GALAHAD_KINDS_precision
!$    USE omp_lib
      USE GALAHAD_CLOCK
      USE GALAHAD_SYMBOLS
      USE GALAHAD_SPACE_precision
      USE GALAHAD_SPECFILE_precision
      USE GALAHAD_STRING, ONLY: STRING_upper_case
      USE GALAHAD_QPT_precision
      USE GALAHAD_QPD_precision, L1QP_data_type => QPD_data_type,              &
                                 L1QP_AX => QPD_AX, L1QP_HX => QPD_HX,         &
                                 L1QP_abs_AX => QPD_abs_AX,                    &
                                 L1QP_abs_HX => QPD_abs_HX
      USE GALAHAD_QPP_precision
      USE GALAHAD_SORT_precision, ONLY: SORT_inverse_permute,                  &
                                        SORT_inplace_permute
      USE GALAHAD_CRO_precision
      USE GALAHAD_LPQP_precision
      USE GALAHAD_CQP_precision
      USE GALAHAD_DQP_precision
      USE GALAHAD_DLP_precision, ONLY: DLP_control_type, DLP_read_specfile,    &
                                       DLP_next_perturbation, DLP_pounce,      &
                                       DLP_initialize, DLP_pounce_terminate
      USE GALAHAD_RPD_precision, ONLY: RPD_inform_type,                        &
                                       RPD_write_qp_problem_data
      USE GALAHAD_ROOTS_precision, ONLY: ROOTS_terminate
      USE GALAHAD_FIT_precision, ONLY: FIT_terminate
      USE GALAHAD_GLTR_precision, ONLY: GLTR_terminate
      USE GALAHAD_SBLS_precision, ONLY: SBLS_terminate
      USE GALAHAD_SLS_precision, ONLY: SLS_terminate
      USE GALAHAD_SCU_precision, ONLY: SCU_terminate

      IMPLICIT NONE

      PRIVATE
      PUBLIC :: L1QP_initialize, L1QP_read_specfile, L1QP_solve,               &
                L1QP_terminate, QPT_problem_type, SMT_type, SMT_put, SMT_get,  &
                L1QP_data_type, L1QP_full_initialize, L1QP_full_terminate,     &
                L1QP_import, L1QP_solve_qp, L1QP_reset_control,                &
                L1QP_information

!----------------------
!   I n t e r f a c e s
!----------------------

      INTERFACE L1QP_initialize
        MODULE PROCEDURE L1QP_initialize, L1QP_full_initialize
      END INTERFACE L1QP_initialize

      INTERFACE L1QP_terminate
        MODULE PROCEDURE L1QP_terminate, L1QP_full_terminate
      END INTERFACE L1QP_terminate

!----------------------
!   P a r a m e t e r s
!----------------------

      REAL ( KIND = rp_ ), PARAMETER :: zero = 0.0_rp_
      REAL ( KIND = rp_ ), PARAMETER :: half = 0.5_rp_
      REAL ( KIND = rp_ ), PARAMETER :: one = 1.0_rp_
      REAL ( KIND = rp_ ), PARAMETER :: two = 2.0_rp_
      REAL ( KIND = rp_ ), PARAMETER :: ten = 10.0_rp_
      REAL ( KIND = rp_ ), PARAMETER :: infinity = HUGE( one )
      REAL ( KIND = rp_ ), PARAMETER :: epsmch = EPSILON( one )

!-------------------------------------------------
!  D e r i v e d   t y p e   d e f i n i t i o n s
!-------------------------------------------------

!  - - - - - - - - - - - - - - - - - - - - - - -
!   control derived type with component defaults
!  - - - - - - - - - - - - - - - - - - - - - - -

      TYPE, PUBLIC :: L1QP_control_type

!   error and warning diagnostics occur on stream error

        INTEGER ( KIND = ip_ ) :: error = 6

!   general output occurs on stream out

        INTEGER ( KIND = ip_ ) :: out = 6

!   the level of output required is specified by print_level

        INTEGER ( KIND = ip_ ) :: print_level = 0

!   indicate whether and how much of the input problem
!    should be restored on output. Possible values are

!      0 nothing restored
!      1 scalar and vector parameters
!      2 all parameters

        INTEGER ( KIND = ip_ ) :: restore_problem = 2

!    specifies the unit number to write generated SIF file describing the
!     current problem

        INTEGER ( KIND = ip_ ) :: sif_file_device = 52

!    specifies the unit number to write generated QPLIB file describing the
!     current problem

        INTEGER ( KIND = ip_ ) :: qplib_file_device = 53

!    specifies the unit number to write generated SIF file describing the
!     converted problem

        INTEGER ( KIND = ip_ ) :: converted_sif_file_device = 54

!    specifies the unit number to write generated QPLIB file describing the
!     converted problem

        INTEGER ( KIND = ip_ ) :: converted_qplib_file_device = 55

!   any bound larger than infinity in modulus will be regarded as infinite

        REAL ( KIND = rp_ ) :: infinity = ten ** 19

!   the required absolute and relative accuracies for the primal infeasibility

#ifdef REAL_32
        REAL ( KIND = rp_ ) :: stop_abs_p = ten ** ( - 3 )
#else
        REAL ( KIND = rp_ ) :: stop_abs_p = ten ** ( - 5 )
#endif
        REAL ( KIND = rp_ ) :: stop_rel_p = epsmch

!   the required absolute and relative accuracies for the dual infeasibility

#ifdef REAL_32
        REAL ( KIND = rp_ ) :: stop_abs_d = ten ** ( - 3 )
#else
        REAL ( KIND = rp_ ) :: stop_abs_d = ten ** ( - 5 )
#endif
        REAL ( KIND = rp_ ) :: stop_rel_d = epsmch

!   the required absolute and relative accuracies for the complementarity

#ifdef REAL_32
        REAL ( KIND = rp_ ) :: stop_abs_c = ten ** ( - 3 )
#else
        REAL ( KIND = rp_ ) :: stop_abs_c = ten ** ( - 5 )
#endif
        REAL ( KIND = rp_ ) :: stop_rel_c = epsmch

!   any pair of constraint bounds (c_l,c_u) or (x_l,x_u) that are closer than
!    identical_bounds_tol will be reset to the average of their values

        REAL ( KIND = rp_ ) :: identical_bounds_tol = epsmch

!    the penalty weight, rho. The general constraints are not enforced
!     explicitly, but instead included in the objective as a penalty term
!     weighted by rho when rho > 0. If rho <= 0, the general constraints are
!     explicit (that is, there is no penalty term in the objective function)

        REAL ( KIND = rp_ ) :: rho = zero

!   the maximum CPU time allowed (-ve means infinite)

        REAL ( KIND = rp_ ) :: cpu_time_limit = - one

!   the maximum elapsed clock time allowed (-ve means infinite)

        REAL ( KIND = rp_ ) :: clock_time_limit = - one

!    any problem bound with the value zero will be treated as if it were a
!     general value if true

        LOGICAL :: treat_zero_bounds_as_general = .FALSE.

!  if %crossover is true, cross over the solution to one defined by
!   linearly-independent constraints if possible
!
        LOGICAL :: crossover = .TRUE.

!  if %refine is true, apply the dual projected-gradient method to refine
!   the solution
!
        LOGICAL :: refine = .FALSE.

!   if %space_critical true, every effort will be made to use as little
!     space as possible. This may result in longer computation time

        LOGICAL :: space_critical = .FALSE.

!   if %deallocate_error_fatal is true, any array/pointer deallocation error
!     will terminate execution. Otherwise, computation will continue

        LOGICAL :: deallocate_error_fatal = .FALSE.

!   if %generate_sif_file is .true. if a SIF file describing the current
!    problem is to be generated

        LOGICAL :: generate_sif_file = .FALSE.

!   if %generate_qplib_file is .true. if a QPLIB file describing the current
!    problem is to be generated

        LOGICAL :: generate_qplib_file = .FALSE.

!   if %generate_converted_sif_file is .true. if a SIF file describing the
!    converted problem is to be generated

        LOGICAL :: generate_converted_sif_file = .FALSE.

!   if %generate_converted_qplib_file is .true. if a QPLIB file describing the
!    converted problem is to be generated

        LOGICAL :: generate_converted_qplib_file = .FALSE.

!  name of generated SIF file containing input problem

        CHARACTER ( LEN = 30 ) :: sif_file_name =                              &
         "L1QPPROB.SIF"  // REPEAT( ' ', 18 )

!  name of generated QPLIB file containing input problem

        CHARACTER ( LEN = 30 ) :: qplib_file_name =                            &
         "L1QPPROB.qplib"  // REPEAT( ' ', 16 )

!  name of generated SIF file containing converted problem

        CHARACTER ( LEN = 30 ) :: converted_sif_file_name =                    &
         "L1QPCPROB.SIF"  // REPEAT( ' ', 17 )

!  name of generated QPLIB file containing converted problem

        CHARACTER ( LEN = 30 ) :: converted_qplib_file_name =                  &
         "L1QPCPROB.qplib"  // REPEAT( ' ', 15 )

!  all output lines will be prefixed by %prefix(2:LEN(TRIM(%prefix))-1)
!   where %prefix contains the required string enclosed in
!   quotes, e.g. "string" or 'string'

        CHARACTER ( LEN = 30 ) :: prefix = '""                            '

!  control parameters for LPQP

        TYPE ( LPQP_control_type ) :: LPQP_control

!  control parameters for CQP

        TYPE ( CQP_control_type ) :: CQP_control

!  control parameters for CRO

        TYPE ( CRO_control_type ) :: CRO_control

!  control parameters for DLP

        TYPE ( DLP_control_type ) :: DLP_control

!  control parameters for DQP

        TYPE ( DQP_control_type ) :: DQP_control
      END TYPE

!  - - - - - - - - - - - - - - - - - - - - - -
!   time derived type with component defaults
!  - - - - - - - - - - - - - - - - - - - - - -

      TYPE, PUBLIC :: L1QP_time_type

!  the total CPU time spent in the package

        REAL ( KIND = rp_ ) :: total = 0.0

!  the CPU time spent preprocessing the problem

        REAL ( KIND = rp_ ) :: preprocess = 0.0

!  the CPU time spent detecting linear dependencies

        REAL ( KIND = rp_ ) :: find_dependent = 0.0

!  the CPU time spent analysing the required matrices prior to factorization

        REAL ( KIND = rp_ ) :: analyse = 0.0

!  the CPU time spent factorizing the required matrices

        REAL ( KIND = rp_ ):: factorize = 0.0

!  the CPU time spent computing the search direction

        REAL ( KIND = rp_ ) :: solve = 0.0

!  the total clock time spent in the package

        REAL ( KIND = rp_ ) :: clock_total = 0.0

!  the clock time spent preprocessing the problem

        REAL ( KIND = rp_ ) :: clock_preprocess = 0.0

!  the clock time spent detecting linear dependencies

        REAL ( KIND = rp_ ) :: clock_find_dependent = 0.0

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

      TYPE, PUBLIC :: L1QP_inform_type

!  return status. See L1QP_solve for details

        INTEGER ( KIND = ip_ ) :: status = 0

!  the status of the last attempted allocation/deallocation

        INTEGER ( KIND = ip_ ) :: alloc_status = 0

!  the name of the array for which an allocation/deallocation error ocurred

        CHARACTER ( LEN = 80 ) :: bad_alloc = REPEAT( ' ', 80 )

!  the return status from the factorization

        INTEGER ( KIND = ip_ ) :: factorization_status = 0

!  the total integer workspace required for the factorization

        INTEGER ( KIND = long_ ) :: factorization_integer = - 1

!  the total real workspace required for the factorization

        INTEGER ( KIND = long_ ) :: factorization_real = - 1

!  the number of threads used

        INTEGER ( KIND = ip_ ) :: threads = 1

!  the value of the objective function at the best estimate of the solution
!   determined by L1QP_solve

        REAL ( KIND = rp_ ) :: obj = HUGE( one )

!  the value of the primal infeasibility

        REAL ( KIND = rp_ ) :: primal_infeasibility = HUGE( one )

!  the value of the dual infeasibility

        REAL ( KIND = rp_ ) :: dual_infeasibility = HUGE( one )

!  the value of the complementary slackness

        REAL ( KIND = rp_ ) :: complementary_slackness = HUGE( one )

!  is the returned "solution" feasible?

        LOGICAL :: feasible = .FALSE.

!  timings (see above)

        TYPE ( L1QP_time_type ) :: time

!  inform parameters for LPQP

        TYPE ( LPQP_inform_type ) :: LPQP_inform

!  inform parameters for CQP

        TYPE ( CQP_inform_type ) :: CQP_inform

!  inform parameters for DLP/DQP

        TYPE ( DQP_inform_type ) :: DQP_inform

!  inform parameters for CRO

        TYPE ( CRO_inform_type ) :: CRO_inform

!  inform parameters for RPD

        TYPE ( RPD_inform_type ) :: RPD_inform
      END TYPE

!  - - - - - - - - - - - -
!   full_data derived type
!  - - - - - - - - - - - -

      TYPE, PUBLIC :: L1QP_full_data_type
        LOGICAL :: f_indexing = .TRUE.
        INTEGER ( KIND = ip_ ) :: h_ne = 0
        INTEGER ( KIND = ip_ ) :: a_ne = 0
        INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: H_row_import
        INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: H_col_import
        INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: H_ptr_import
        INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: A_row_import
        INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: A_col_import
        INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: A_ptr_import
        TYPE ( L1QP_data_type ) :: L1QP_data
        TYPE ( L1QP_control_type ) :: L1QP_control
        TYPE ( L1QP_inform_type ) :: L1QP_inform
        TYPE ( QPT_problem_type ) :: prob
      END TYPE L1QP_full_data_type

   CONTAINS

!-*-*-*-*-*-   L 1 Q P _ I N I T I A L I Z E   S U B R O U T I N E   -*-*-*-*-*

      SUBROUTINE L1QP_initialize( data, control, inform )

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-
!
!  Default control data for L1QP. This routine should be called before
!  L1QP_solve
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

      TYPE ( L1QP_data_type ), INTENT( INOUT ) :: data
      TYPE ( L1QP_control_type ), INTENT( OUT ) :: control
      TYPE ( L1QP_inform_type ), INTENT( OUT ) :: inform

!  Set control parameters

      CALL LPQP_initialize( control%LPQP_control )
      control%LPQP_control%prefix = '" -LPQP:"                     '
      CALL CQP_initialize( data, control%CQP_control, inform%CQP_inform )
      control%CQP_control%prefix = '" - CQP:"                     '
      control%CQP_control%stop_abs_p = - one
      control%CQP_control%stop_rel_p = - one
      control%CQP_control%stop_abs_c = - one
      control%CQP_control%stop_rel_c = - one
      control%CQP_control%stop_abs_d = - one
      control%CQP_control%stop_rel_d = - one
      CALL DLP_initialize( data, control%DLP_control, inform%DQP_inform )
      control%DLP_control%prefix = '" - DLP:"                     '

!  the primal accuracies set by DLP_initialize are kept: they are the only
!  ones used by DQP's stopping rule, and asking for more (for example the
!  accuracy achieved by CQP) may not be achievable when refining the solution

      control%DLP_control%stop_abs_c = - one
      control%DLP_control%stop_rel_c = - one
      control%DLP_control%stop_abs_d = - one
      control%DLP_control%stop_rel_d = - one
      CALL DQP_initialize( data, control%DQP_control, inform%DQP_inform )
      control%DQP_control%prefix = '" - DQP:"                     '
      control%DQP_control%stop_abs_p = - one
      control%DQP_control%stop_rel_p = - one
      control%DQP_control%stop_abs_c = - one
      control%DQP_control%stop_rel_c = - one
      control%DQP_control%stop_abs_d = - one
      control%DQP_control%stop_rel_d = - one
      CALL CRO_initialize( data%CRO_data, control%CRO_control,                 &
                           inform%CRO_inform )
      control%CRO_control%prefix = '" - CRO:"                     '

      inform%status = GALAHAD_ok

      RETURN

!  End of L1QP_initialize

      END SUBROUTINE L1QP_initialize

!-  L 1 Q P _ F U L L _ I N I T I A L I Z E   S U B R O U T I N E  -*-*-*-*-*-

     SUBROUTINE L1QP_full_initialize( data, control, inform )

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!   Provide default values for L1QP controls

!   Arguments:

!   data     private internal data
!   control  a structure containing control information. See preamble
!   inform   a structure containing output information. See preamble

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( L1QP_full_data_type ), INTENT( INOUT ) :: data
     TYPE ( L1QP_control_type ), INTENT( OUT ) :: control
     TYPE ( L1QP_inform_type ), INTENT( OUT ) :: inform

     CALL L1QP_initialize( data%l1qp_data, control, inform )

     RETURN

!  End of subroutine L1QP_full_initialize

     END SUBROUTINE L1QP_full_initialize

!-*-*-*-*-   L 1 Q P _ R E A D _ S P E C F I L E  S U B R O U T I N E   -*-*-*-

      SUBROUTINE L1QP_read_specfile( control, device, alt_specname )

!  Reads the content of a specification file, and performs the assignment of
!  values associated with given keywords to the corresponding control parameters

!  The defauly values as given by L1QP_initialize could (roughly)
!  have been set as:

! BEGIN L1QP SPECIFICATIONS (DEFAULT)
!  error-printout-device                             6
!  printout-device                                   6
!  print-level                                       0
!  restore-problem-on-output                         2
!  sif-file-device                                   52
!  qplib-file-device                                 53
!  converted-sif-file-device                         54
!  converted-qplib-file-device                       55
!  infinity-value                                    1.0D+19
!  identical-bounds-tolerance                        2.2D-16
!  absolute-primal-accuracy                          1.0D-5
!  relative-primal-accuracy                          2.2D-16
!  absolute-dual-accuracy                            1.0D-5
!  relative-dual-accuracy                            2.2D-16
!  absolute-complementary-slackness-accuracy         1.0D-5
!  relative-complementary-slackness-accuracy         2.2D-16
!  penalty-weight                                    0.0D+0
!  maximum-cpu-time-limit                            -1.0
!  maximum-clock-time-limit                          -1.0
!  cross-over-solution                               T
!  refine-solution                                   F
!  treat-zero-bounds-as-general                      F
!  space-critical                                    F
!  deallocate-error-fatal                            F
!  generate-sif-file                                 F
!  generate-qplib-file                               F
!  generate-converted-sif-file                       F
!  generate-converted-qplib-file                     F
!  sif-file-name                                     L1QPPROB.SIF
!  qplib-file-name                                   L1QPPROB.qplib
!  converted-sif-file-name                           L1QPCPROB.SIF
!  converted-qplib-file-name                         L1QPCPROB.qplib
!  output-line-prefix                                ""
! END L1QP SPECIFICATIONS

!  Dummy arguments

      TYPE ( L1QP_control_type ), INTENT( INOUT ) :: control
      INTEGER ( KIND = ip_ ), INTENT( IN ) :: device
      CHARACTER( LEN = * ), OPTIONAL :: alt_specname


!  Programming: Nick Gould and Ph. Toint, January 2002.

!  Local variables

      INTEGER ( KIND = ip_ ), PARAMETER :: error = 1
      INTEGER ( KIND = ip_ ), PARAMETER :: out = error + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: print_level = out + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: restore_problem = print_level + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: sif_file_device = restore_problem + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: qplib_file_device                   &
                                             = sif_file_device + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: converted_sif_file_device           &
                                             = qplib_file_device + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: converted_qplib_file_device         &
                                             = converted_sif_file_device + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: infinity &
                                             = converted_qplib_file_device + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: stop_abs_p = infinity + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: stop_rel_p = stop_abs_p + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: stop_abs_d = stop_rel_p + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: stop_rel_d = stop_abs_d + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: stop_abs_c = stop_rel_d + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: stop_rel_c = stop_abs_c + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: rho = stop_rel_c + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: identical_bounds_tol = rho + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: cpu_time_limit                      &
                                             = identical_bounds_tol + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: clock_time_limit = cpu_time_limit + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: crossover = clock_time_limit + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: refine = crossover + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: treat_zero_bounds_as_general        &
                                             = refine + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: space_critical                      &
                                             = treat_zero_bounds_as_general + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: deallocate_error_fatal              &
                                             = space_critical + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: generate_sif_file                   &
                                             = deallocate_error_fatal + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: generate_qplib_file                 &
                                             = generate_sif_file + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: generate_converted_sif_file         &
                                             = generate_qplib_file + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: generate_converted_qplib_file       &
                                             = generate_converted_sif_file + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: sif_file_name                       &
                                             = generate_converted_qplib_file + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: qplib_file_name = sif_file_name + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: converted_sif_file_name             &
                                             = qplib_file_name + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: converted_qplib_file_name           &
                                             = converted_sif_file_name + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: prefix                              &
                                             = converted_qplib_file_name + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: lspec = prefix
      CHARACTER( LEN = 4 ), PARAMETER :: specname = 'L1QP'
      TYPE ( SPECFILE_item_type ), DIMENSION( lspec ) :: spec

!  Define the keywords

!  Integer key-words

      spec( error )%keyword = 'error-printout-device'
      spec( out )%keyword = 'printout-device'
      spec( print_level )%keyword = 'print-level'
      spec( restore_problem )%keyword = 'restore-problem-on-output'
      spec( sif_file_device )%keyword = 'sif-file-device'
      spec( qplib_file_device )%keyword = 'qplib-file-device'
      spec( converted_sif_file_device )%keyword = 'converted-sif-file-device'
      spec( converted_qplib_file_device )%keyword                              &
        = 'converted-qplib-file-device'

!  Real key-words

      spec( infinity )%keyword = 'infinity-value'
      spec( stop_abs_p )%keyword = 'absolute-primal-accuracy'
      spec( stop_rel_p )%keyword = 'relative-primal-accuracy'
      spec( stop_abs_d )%keyword = 'absolute-dual-accuracy'
      spec( stop_rel_d )%keyword = 'relative-dual-accuracy'
      spec( stop_abs_c )%keyword = 'absolute-complementary-slackness-accuracy'
      spec( stop_rel_c )%keyword = 'relative-complementary-slackness-accuracy'
      spec( rho )%keyword = 'penalty-weight'
      spec( identical_bounds_tol )%keyword = 'identical-bounds-tolerance'
      spec( cpu_time_limit )%keyword = 'maximum-cpu-time-limit'
      spec( clock_time_limit )%keyword = 'maximum-clock-time-limit'

!  Logical key-words

      spec( crossover )%keyword = 'cross-over-solution'
      spec( refine )%keyword = 'refine-solution'
      spec( treat_zero_bounds_as_general )%keyword =                           &
        'treat-zero-bounds-as-general'
      spec( space_critical )%keyword = 'space-critical'
      spec( deallocate_error_fatal )%keyword = 'deallocate-error-fatal'
      spec( generate_sif_file )%keyword = 'generate-sif-file'
      spec( generate_qplib_file )%keyword = 'generate-qplib-file'
      spec( generate_converted_sif_file )%keyword =                            &
        'generate-converted-sif-file'
      spec( generate_converted_qplib_file )%keyword =                          &
        'generate-converted-qplib-file'

!  Character key-words

      spec( sif_file_name )%keyword = 'sif-file-name'
      spec( qplib_file_name )%keyword = 'qplib-file-name'
      spec( converted_sif_file_name )%keyword = 'converted-sif-file-name'
      spec( converted_qplib_file_name )%keyword = 'converted-qplib-file-name'
      spec( prefix )%keyword = 'output-line-prefix'

!     IF ( PRESENT( alt_specname ) ) WRITE(6,*) ' liqp: ', alt_specname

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
     CALL SPECFILE_assign_value( spec( restore_problem ),                      &
                                 control%restore_problem,                      &
                                 control%error )
     CALL SPECFILE_assign_value( spec( sif_file_device ),                      &
                                 control%sif_file_device,                      &
                                 control%error )
     CALL SPECFILE_assign_value( spec( qplib_file_device ),                    &
                                 control%qplib_file_device,                    &
                                 control%error )
     CALL SPECFILE_assign_value( spec( converted_sif_file_device ),            &
                                 control%converted_sif_file_device,            &
                                 control%error )
     CALL SPECFILE_assign_value( spec( converted_qplib_file_device ),          &
                                 control%converted_qplib_file_device,          &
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
     CALL SPECFILE_assign_value( spec( rho ),                                  &
                                 control%rho,                                  &
                                 control%error )
     CALL SPECFILE_assign_value( spec( identical_bounds_tol ),                 &
                                 control%identical_bounds_tol,                 &
                                 control%error )
     CALL SPECFILE_assign_value( spec( cpu_time_limit ),                       &
                                 control%cpu_time_limit,                       &
                                 control%error )
     CALL SPECFILE_assign_value( spec( clock_time_limit ),                     &
                                 control%clock_time_limit,                     &
                                 control%error )

!  Set logical values

     CALL SPECFILE_assign_value( spec( crossover ),                            &
                                 control%crossover,                            &
                                 control%error )
     CALL SPECFILE_assign_value( spec( refine ),                               &
                                 control%refine,                               &
                                 control%error )
     CALL SPECFILE_assign_value( spec( treat_zero_bounds_as_general ),         &
                                 control%treat_zero_bounds_as_general,         &
                                 control%error )
     CALL SPECFILE_assign_value( spec( space_critical ),                       &
                                 control%space_critical,                       &
                                 control%error )
     CALL SPECFILE_assign_value( spec( deallocate_error_fatal ),               &
                                 control%deallocate_error_fatal,               &
                                 control%error )
     CALL SPECFILE_assign_value( spec( generate_sif_file ),                    &
                                 control%generate_sif_file,                    &
                                 control%error )
     CALL SPECFILE_assign_value( spec( generate_qplib_file ),                  &
                                 control%generate_qplib_file,                  &
                                 control%error )
     CALL SPECFILE_assign_value( spec( generate_converted_sif_file ),          &
                                 control%generate_converted_sif_file,          &
                                 control%error )
     CALL SPECFILE_assign_value( spec( generate_converted_qplib_file ),        &
                                 control%generate_converted_qplib_file,        &
                                 control%error )

!  Set character values

     CALL SPECFILE_assign_value( spec( sif_file_name ),                        &
                                 control%sif_file_name,                        &
                                 control%error )
     CALL SPECFILE_assign_value( spec( qplib_file_name ),                      &
                                 control%qplib_file_name,                      &
                                 control%error )
     CALL SPECFILE_assign_value( spec( converted_sif_file_name ),              &
                                 control%converted_sif_file_name,              &
                                 control%error )
     CALL SPECFILE_assign_value( spec( converted_qplib_file_name ),            &
                                 control%converted_qplib_file_name,            &
                                 control%error )
     CALL SPECFILE_assign_value( spec( prefix ),                               &
                                 control%prefix,                               &
                                 control%error )

!  Make sure that inifinity is set consistently

      control%LPQP_control%infinity = control%infinity
      control%CQP_control%infinity = control%infinity
      control%DLP_control%infinity = control%infinity
      control%DQP_control%infinity = control%infinity

!  Read the specfiles for LPQP, CQP, DLP and DQP

      IF ( PRESENT( alt_specname ) ) THEN
        CALL LPQP_read_specfile( control%LPQP_control, device,                 &
                                alt_specname = TRIM( alt_specname ) // '-LPQP' )
        CALL CQP_read_specfile( control%CQP_control, device,                   &
                                alt_specname = TRIM( alt_specname ) // '-CQP' )
        CALL DLP_read_specfile( control%DLP_control, device,                   &
                                alt_specname = TRIM( alt_specname ) // '-DLP' )
        CALL DQP_read_specfile( control%DQP_control, device,                   &
                                alt_specname = TRIM( alt_specname ) // '-DQP' )
      ELSE
        CALL LPQP_read_specfile( control%LPQP_control, device )
        CALL CQP_read_specfile( control%CQP_control, device )
        CALL DLP_read_specfile( control%DLP_control, device )
        CALL DQP_read_specfile( control%DQP_control, device )
      END IF

      RETURN

!  End of L1QP_read_specfile

      END SUBROUTINE L1QP_read_specfile

!-*-*-*-*-*-*-*-*-  L 1 Q P _ S O L V E  S U B R O U T I N E   -*-*-*-*-*-*-*

      SUBROUTINE L1QP_solve( prob, data, control, inform, C_stat, X_stat )

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Minimize the l_1 penalty function
!
!      q(x) + rho || min( A x - c_l, c_u - A x, 0 )||_1
!
!  or
!
!      s(x) + rho || min( A x - c_l, c_u - A x, 0 )||_1
!
!  subject to the bound constraints x_l <= x <= x_u.
!
!  Here q(x) is the quadratic function
!
!           q(x) = 1/2 x^T H x + g^T x + f,
!
!  s(x) is the linear/seprable function
!
!       s(x) = 1/2 || W * ( x - x^0 ) ||_2^2 + g^T x + f
!
!  and x is a vector of n components ( x_1, .... , x_n ),
!  A is an m by n matrix, and any of the bounds (c_l)_i, (c_u)_i
!  (x_l)_i, (x_u)_i may be infinite. The subroutine is particularly
!  appropriate when H and/or A are sparse.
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
!    to be solved since the last call to L1QP_initialize, and .FALSE. if
!    a previous call to a problem with the same "structure" (but different
!    numerical data) was made.
!
!   %n is an INTEGER variable, which must be set by the user to the
!    number of optimization parameters, n.  RESTRICTION: %n >= 1
!
!   %m is an INTEGER variable, which must be set by the user to the
!    number of general linear constraints, m. RESTRICTION: %m >= 0
!
!   %Hessian_kind is an INTEGER variable which defines the type of objective
!    function to be used. Possible values are
!
!     0  all the weights will be zero, and the analytic centre of the
!        feasible region (if gradient_kind = 0) or the the minimizer of
!        the L1LP
!           g^T x + f + rho || min( A x - c_l, c_u - A x, 0 )||_1
!        (if gradient kind /= 0) will be found. %WEIGHT (see below)
!        need not be set
!
!     1  all the weights will be one. %WEIGHT (see below) need not be set
!
!     2  the weights will be those given by %WEIGHT (see below)
!
!    <0  the Hessian H will be used
!
!   %H is a structure of type SMT_type used to hold the LOWER TRIANGULAR part
!    of H (except for the L-BFGS case). Eight storage formats are permitted:
!
!    i) sparse, co-ordinate
!
!       In this case, the following must be set:
!
!       H%type( 1 : 10 ) = TRANSFER( 'COORDINATE', H%type )
!       H%val( : )   the values of the components of H
!       H%row( : )   the row indices of the components of H
!       H%col( : )   the column indices of the components of H
!       H%ne         the number of nonzeros used to store
!                    the LOWER TRIANGULAR part of H
!
!    ii) sparse, by rows
!
!       In this case, the following must be set:
!
!       H%type( 1 : 14 ) = TRANSFER( 'SPARSE_BY_ROWS', H%type )
!       H%val( : )   the values of the components of H, stored row by row
!       H%col( : )   the column indices of the components of H
!       H%ptr( : )   pointers to the start of each row, and past the end of
!                    the last row
!
!    iii) dense, by rows
!
!       In this case, the following must be set:
!
!       H%type( 1 : 5 ) = TRANSFER( 'DENSE', H%type )
!       H%val( : )   the values of the components of H, stored row by row,
!                    with each the entries in each row in order of
!                    increasing column indicies.
!
!    iv) diagonal
!
!       In this case, the following must be set:
!
!       H%type( 1 : 8 ) = TRANSFER( 'DIAGONAL', H%type )
!       H%val( : )   the values of the diagonals of H, stored in order
!
!   v) scaled identity
!
!       In this case, the following must be set:
!
!       H%type( 1 : 15 ) = 'SCALED_IDENTITY'
!       H%val( 1 )  the value assigned to each diagonal of H
!
!   vi) identity
!
!       In this case, the following must be set:
!
!       H%type( 1 : 8 ) = 'IDENTITY'
!
!   vii) no Hessian
!
!       In this case, the following must be set:
!
!       H%type( 1 : 4 ) = 'ZERO' or 'NONE'
!
!   viii) L-BFGS Hessian
!
!       In this case, the following must be set:
!
!       H%type( 1 : 5 ) = 'LBFGS'
!
!       The Hessian in this case is available via the component %H_lm below
!
!    On exit, the components will most likely have been reordered.
!    The output  matrix will be stored by rows, according to scheme (ii) above,
!    except for scheme (ix), for which a permutation will be set within H_lm.
!    However, if scheme (i) is used for input, the output H%row will contain
!    the row numbers corresponding to the values in H%val, and thus in this
!    case the output matrix will be available in both formats (i) and (ii).
!
!   %H_lm is a structure of type LMS_data_type, whose components hold the
!     L-BFGS Hessian. Access to this structure is via the module GALAHAD_LMS,
!     and this component needs only be set if %H%type( 1 : 5 ) = 'LBFGS.'
!
!   %WEIGHT is a REAL array, which need only be set if %Hessian_kind is larger
!    than 1. If this is so, it must be of length at least %n, and contain the
!    weights W for the objective function.
!
!   %target_kind is an INTEGER variable which defines possible special
!     targets X0. Possible values are
!
!     0  X0 will be a vector of zeros.
!        %X0 (see below) need not be set
!
!     1  X0 will be a vector of ones.
!        %X0 (see below) need not be set
!
!     any other value - the values of X0 will be those given by %X0 (see below)
!
!   %X0 is a REAL array, which need only be set if %Hessian_kind is larger
!    that 0 and %target_kind /= 0,1. If this is so, it must be of length at
!    least %n, and contain the targets X^0 for the objective function.
!
!   %gradient_kind is an INTEGER variable which defines the type of linear
!    term of the objective function to be used. Possible values are
!
!     0  the linear term g will be zero, and the analytic centre of the
!        feasible region will be found if in addition %Hessian_kind is 0.
!        %G (see below) need not be set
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
!   %C_l, %C_u are REAL arrays of length %m, which must be set by the user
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
!   If control%rho is positive, the allocatable array components of prob
!   (such as %X, %C, %Y, %Z, %G, the bounds and the matrix components) may
!   be enlarged to accommodate the l_1 penalty reformulation of the problem.
!   On exit, %n and %m are restored, and only the leading %n (or %m, or the
!   original number of matrix entries) components are meaningful. The user
!   may reallocate these arrays to their original sizes before a further
!   call. If %new_problem_structure is .FALSE. but control%rho has changed
!   between zero and positive since the structure was last set up, the
!   problem is treated as having a new structure. %new_problem_structure is
!   returned unchanged.
!
!  data is a structure of type L1QP_data_type which holds private internal data
!
!  control is a structure of type L1QP_control_type that controls the
!   execution of the subroutine and must be set by the user. Default values for
!   the elements may be set by a call to L1QP_initialize. See L1QP_initialize
!   for details
!
!  inform is a structure of type L1QP_inform_type that provides
!    information on exit from L1QP_solve. The component status
!    has possible values:
!
!     0 Normal termination with a locally optimal solution.
!
!     2 The refinement of the solution of a linear program (control%refine)
!       failed, so the less accurate solution of the perturbed problem that
!       was found before it has been returned.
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
!   -18 Too many iterations have been performed.
!
!   -19 Too much elapsed CPU or system clock time has passed.
!
!  C_stat is an optional INTEGER array of length m, which if present will be
!   set on exit to indicate the likely ultimate status of the constraints.
!   Possible values are
!   C_stat( i ) < 0, the i-th constraint is likely in the active set,
!                    on its lower bound (-1 on bound, < -1 violated below bound)
!               > 0, the i-th constraint is likely in the active set
!                    on its upper bound (1 on bound, > 1 violated above bound)
!               = 0, the i-th constraint is likely not in the active set
!
!  X_stat is an optional INTEGER array of length n, which if present will be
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
      TYPE ( L1QP_data_type ), INTENT( INOUT ) :: data
      TYPE ( L1QP_control_type ), INTENT( IN ) :: control
      TYPE ( L1QP_inform_type ), INTENT( OUT ) :: inform
      INTEGER ( KIND = ip_ ), INTENT( OUT ), OPTIONAL,                         &
                                             DIMENSION( prob%m ) :: C_stat
      INTEGER ( KIND = ip_ ), INTENT( OUT ), OPTIONAL,                         &
                                             DIMENSION( prob%n ) :: X_stat

!  Local variables

      INTEGER ( KIND = ip_ ) :: i, j, l, nv, lbd, n_ones
      INTEGER ( KIND = ip_ ) :: a_ne, h_ne, dual_starting_point
      REAL :: time_start, time_record, time_now
      REAL ( KIND = rp_ ) :: time_analyse, time_factorize, time_solve
      REAL ( KIND = rp_ ) :: clock_start, clock_record, clock_now, clock_solve
      REAL ( KIND = rp_ ) :: clock_analyse, clock_factorize, cro_clock_matrix
      REAL ( KIND = rp_ ) :: av_bnd
      REAL ( KIND = rp_ ) :: perturbation
!     REAL ( KIND = rp_ ) :: fixed_sum, xi
      REAL ( KIND = rp_ ) :: H_val( 1 )
      LOGICAL :: printi, printa, printe, reset_bnd, stat_required
      LOGICAL :: composite_g, diagonal_h, identity_h, scaled_identity_h
      LOGICAL :: separable_bqp, lbfgs, extrapolation_ok, initial
      LOGICAL :: perturbation_exhausted, pounced
      LOGICAL :: saved
      INTEGER ( KIND = ip_ ) :: status_save, save_status
      REAL ( KIND = rp_ ) :: obj_save, pinf_save, dinf_save, comp_save
      LOGICAL :: feasible_save
      INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: X_stat_save
      INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: C_stat_save
      REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: X_save, Z_save
      REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: H_val_save
      INTEGER ( KIND = ip_ ) :: hessian_kind_save, h_ne_save
      CHARACTER ( LEN = 30 ) :: h_type_save
      LOGICAL :: h_replaced, h_val_allocated, new_structure_on_entry
      REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: Y_save, C_save
      CHARACTER ( LEN = 80 ) :: array_name
      TYPE ( CQP_control_type ) :: CQP_control
      TYPE ( DQP_control_type ) :: DQP_control

!  functions


!  prefix for all output

      CHARACTER ( LEN = LEN( TRIM( control%prefix ) ) - 2 ) :: prefix
      IF ( LEN( TRIM( control%prefix ) ) > 2 )                                 &
        prefix = control%prefix( 2 : LEN( TRIM( control%prefix ) ) - 1 )

      IF ( control%out > 0 .AND. control%print_level >= 5 )                    &
        WRITE( control%out, "( A, ' entering L1QP_solve ' )" ) prefix

!  record new_problem_structure, so that it may be returned unchanged

      new_structure_on_entry = prob%new_problem_structure

!  see if the problem is an LP

      h_replaced = .FALSE.
      data%is_lp = .FALSE.
      IF ( prob%Hessian_kind < 0 ) THEN
        SELECT CASE ( SMT_get( prob%H%type ) )
        CASE ( 'NONE', 'ZERO' )
          data%is_lp = .TRUE.
        CASE ( 'SPARSE_BY_ROWS', 'SPARSE_BY_COLUMNS' )
          data%is_lp = COUNT( prob%H%val( : prob%H%ptr( prob%n + 1 ) - 1 )     &
                              /= zero ) == 0
        CASE ( 'COORDINATE' )
          data%is_lp = COUNT( prob%H%val( : prob%H%ne ) /= zero ) == 0
        CASE ( 'DENSE', 'DENSE_BY_ROWS', 'DENSE_BY_COLUMNS' )
          data%is_lp = COUNT( prob%H%val( : ( prob%n * ( prob%n + 1 ) ) / 2 )  &
                              /= zero ) == 0
        CASE ( 'DIAGONAL' )
          data%is_lp = COUNT( prob%H%val( : prob%n ) /= zero ) == 0
        CASE ( 'SCALED_IDENTITY' )
          data%is_lp = prob%H%val( 1 ) == zero
        END SELECT
      ELSE IF ( prob%Hessian_kind == 0 ) THEN
        data%is_lp = .TRUE.
      END IF

! -------------------------------------------------------------------
!  If desired, generate a SIF file for problem passed

      IF ( control%generate_sif_file ) THEN
        CALL QPD_SIF( prob, control%sif_file_name, control%sif_file_device,    &
                      control%infinity, .NOT. data%is_lp )
      END IF

!  SIF file generated
! -------------------------------------------------------------------

! -------------------------------------------------------------------
!  If desired, generate a QPLIB file for problem passed

      IF ( control%generate_qplib_file ) THEN
        CALL RPD_write_qp_problem_data( prob, control%qplib_file_name,         &
                   control%qplib_file_device, inform%rpd_inform )
      END IF

!  QPLIB file generated
! -------------------------------------------------------------------

!  initialize time

      CALL CPU_TIME( time_start ) ; CALL CLOCK_time( clock_start )

!  initialize counts

      inform%status = GALAHAD_ok
      inform%alloc_status = 0 ; inform%bad_alloc = ''
      inform%obj = - one
!$    inform%threads = INT( OMP_GET_MAX_THREADS( ), KIND = ip_ )
      stat_required = PRESENT( C_stat ) .AND. PRESENT( X_stat )
      cro_clock_matrix = 0.0_rp_

!  basic single line of output per iteration

      printe = control%error > 0 .AND. control%print_level >= 1
      printi = control%out > 0 .AND. control%print_level >= 1
      printa = control%out > 0 .AND. control%print_level >= 101

!  ensure that input parameters are within allowed ranges

      IF ( prob%n < 1 .OR. prob%m < 0 .OR.                                     &
           .NOT. QPT_keyword_A( prob%A%type ) ) THEN
        inform%status = GALAHAD_error_restrictions
        IF ( control%error > 0 .AND. control%print_level > 0 )                 &
          WRITE( control%error, 2010 ) prefix, inform%status
        GO TO 800
      END IF

!  assign CQP control parameters

      CQP_control = control%CQP_control

!  if required, write out problem

      IF ( prob%Hessian_kind < 0 ) THEN
        lbfgs = SMT_get( prob%H%type ) == 'LBFGS'
      ELSE
        lbfgs = .FALSE.
      END IF
      IF ( control%out > 0 .AND. control%print_level >= 20 )                   &
        CALL QPT_summarize_problem( control%out, prob )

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

!  the problem passed to the inner solvers has a different structure when
!  rho is positive, so a structure set up with rho zero cannot be reused
!  with rho positive, or vice versa. In this case, treat the problem as new

      IF ( ( control%rho > zero ) .NEQV. data%penalty_structure )              &
        prob%new_problem_structure = .TRUE.
      IF ( prob%new_problem_structure )                                        &
        data%penalty_structure = control%rho > zero

!  store the problem dimensions

!write(6,*) '  Hessian_kind ',  prob%Hessian_kind
      IF ( prob%new_problem_structure ) THEN
        SELECT CASE ( SMT_get( prob%A%type ) )
        CASE ( 'DENSE', 'DENSE_BY_ROWS', 'DENSE_BY_COLUMNS' )
          data%a_ne = prob%m * prob%n
        CASE ( 'SPARSE_BY_ROWS' )
          data%a_ne = prob%A%ptr( prob%m + 1 ) - 1
        CASE ( 'SPARSE_BY_COLUMNS' )
          data%a_ne = prob%A%ptr( prob%n + 1 ) - 1
        CASE ( 'COORDINATE' )
          data%a_ne = prob%A%ne
        END SELECT

        IF ( prob%Hessian_kind < 0 ) THEN
!write(6,*) ' new structure h_type ', SMT_get( prob%H%type )
          SELECT CASE ( SMT_get( prob%H%type ) )
          CASE ( 'NONE', 'ZERO' )
            data%h_ne = 0
          CASE ( 'IDENTITY' )
            data%h_ne = 0
          CASE ( 'SCALED_IDENTITY' )
            data%h_ne = 1
          CASE ( 'DIAGONAL' )
            data%h_ne = prob%n
          CASE ( 'DENSE', 'DENSE_BY_ROWS', 'DENSE_BY_COLUMNS' )
            data%h_ne = ( prob%n * ( prob%n + 1 ) ) / 2
          CASE ( 'SPARSE_BY_ROWS', 'SPARSE_BY_COLUMNS' )
            data%h_ne = prob%H%ptr( prob%n + 1 ) - 1
          CASE ( 'COORDINATE' )
            data%h_ne = prob%H%ne
          CASE ( 'LBFGS' )
            data%h_ne = 0
          END SELECT
        END IF
      END IF

!  for an LP to be refined, CQP solves the LP perturbed by a multiple of the
!  identity; CQP requires this to be given as a diagonal matrix. Record the
!  user's (zero) Hessian, so that it may be restored on exit

      h_replaced = data%is_lp .AND. control%refine
      IF ( h_replaced ) THEN
        hessian_kind_save = prob%Hessian_kind ; h_ne_save = prob%H%ne
        h_type_save = REPEAT( ' ', 30 )
        IF ( ALLOCATED( prob%H%type ) ) h_type_save = SMT_get( prob%H%type )
        h_val_allocated = ALLOCATED( prob%H%val )
        IF ( h_val_allocated ) THEN
          ALLOCATE( H_val_save( SIZE( prob%H%val ) ),                          &
                    STAT = inform%alloc_status )
          IF ( inform%alloc_status /= 0 ) THEN
            inform%bad_alloc = 'l1qp: H_val_save' ; h_replaced = .FALSE.
            GO TO 900
          END IF
          H_val_save = prob%H%val
        END IF
        prob%Hessian_kind = - 1
        CALL SMT_put( prob%H%type, 'DIAGONAL', i )
        array_name = 'l1qp: prob%H%val'
        CALL SPACE_resize_array( prob%n, prob%H%val,                           &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
        IF ( inform%status /= GALAHAD_ok ) GO TO 900
        prob%H%val( : prob%n ) = control%DLP_control%initial_perturbation
      END IF

!  if the problem has no general constraints, check to see if it is separable

      IF ( data%a_ne <= 0 ) THEN
        separable_bqp = .TRUE.
        SELECT CASE ( SMT_get( prob%H%type ) )
        CASE ( 'NONE', 'ZERO', 'IDENTITY', 'SCALED_IDENTITY', 'DIAGONAL' )
        CASE ( 'DENSE', 'DENSE_BY_ROWS' )
          l = 0
          DO i = 1, prob%n
            DO j = 1, i
              l = l + 1
              IF ( i /= j .AND. prob%H%val( l ) /= zero ) THEN
                separable_bqp = .FALSE. ; GO TO 10
              END IF
            END DO
          END DO
        CASE ( 'DENSE_BY_COLUMNS' )
          l = 0
          DO j = 1, prob%n
            DO i = j, prob%n
              l = l + 1
              IF ( i /= j .AND. prob%H%val( l ) /= zero ) THEN
                separable_bqp = .FALSE. ; GO TO 10
              END IF
            END DO
          END DO
        CASE ( 'SPARSE_BY_ROWS' )
          DO i = 1, prob%n
            DO l = prob%H%ptr( i ), prob%H%ptr( i + 1 ) - 1
              j = prob%H%col( l )
              IF ( i /= j .AND. prob%H%val( l ) /= zero ) THEN
                separable_bqp = .FALSE. ; GO TO 10
              END IF
            END DO
          END DO
        CASE ( 'SPARSE_BY_COLUMNS' )
          DO j = 1, prob%n
            DO l = prob%H%ptr( j ), prob%H%ptr( j + 1 ) - 1
              i = prob%H%row( l )
              IF ( i /= j .AND. prob%H%val( l ) /= zero ) THEN
                separable_bqp = .FALSE. ; GO TO 10
              END IF
            END DO
          END DO
        CASE ( 'COORDINATE' )
          DO l = 1, prob%H%ne
            i = prob%H%row( l ) ; j = prob%H%col( l )
            IF ( i /= j .AND. prob%H%val( l ) /= zero ) THEN
              separable_bqp = .FALSE. ; GO TO 10
            END IF
          END DO
        CASE ( 'LBFGS' )
          separable_bqp = .FALSE.
        END SELECT
 10     CONTINUE

!  the problem is a separable bound-constrained QP. Solve it explicitly

        IF ( separable_bqp ) THEN
          IF ( printi ) WRITE( control%out,                                    &
            "( /, A, ' Solving separable bound-constrained QP -' )" ) prefix
          IF ( PRESENT( X_stat ) ) THEN
            CALL QPD_solve_separable_BQP( prob, control%infinity,              &
                                          control%CQP_control%obj_unbounded,   &
                                          inform%obj,                          &
                                          inform%feasible, inform%status,      &
                                          B_stat = X_stat( : prob%n ) )
          ELSE
            CALL QPD_solve_separable_BQP( prob, control%infinity,              &
                                          control%CQP_control%obj_unbounded,   &
                                          inform%obj,                          &
                                          inform%feasible, inform%status )
          END IF
          IF ( printi ) THEN
            CALL CLOCK_time( clock_now )
            WRITE( control%out,                                                &
               "( A, ' On exit from QPD_solve_separable_BQP: status = ',       &
            &   I0, ', time = ', F0.2, /, A, ' objective value =', ES12.4 )",  &
              advance = 'no' ) prefix, inform%status, inform%time%clock_total  &
                + clock_now - clock_start, prefix, inform%obj
            IF ( PRESENT( X_stat ) ) THEN
              WRITE( control%out, "( ', active bounds: ', I0, ' from ', I0 )" )&
                COUNT( X_stat( : prob%n ) /= 0 ), prob%n
            ELSE
              WRITE( control%out, "( '' )" )
            END IF
          END IF
          inform%factorization_integer = 0 ; inform%factorization_real = 0

          IF ( printi ) then
            SELECT CASE( inform%status )
              CASE( GALAHAD_error_restrictions  ) ; WRITE( control%out,        &
                "( /, A, '  Warning - input paramters incorrect' )" ) prefix
              CASE( GALAHAD_error_primal_infeasible ) ; WRITE( control%out,    &
                "( /, A, '  Warning - the constraints appear to be',           &
               &   ' inconsistent' )" ) prefix
              CASE( GALAHAD_error_unbounded ) ; WRITE( control%out,            &
                "( /, A, '  Warning - problem appears to be unbounded from',   &
               & ' below' )") prefix
            END SELECT
          END IF
          IF ( inform%status /= GALAHAD_ok ) THEN
            prob%new_problem_structure = new_structure_on_entry
            CALL L1QP_restore_hessian( )
            RETURN
          END IF
          GO TO 800
        END IF
      END IF

!  convert the QP problem into an l_1 QP

      IF ( control%rho > zero ) THEN
        IF ( printi ) WRITE( control%out, "( /, A, ' l1_weight = ', ES9.2 )" ) &
           prefix, control%rho

        data%LPQP_control = control%LPQP_control
        data%LPQP_control%h_output_format = 'COORDINATE'
        IF ( data%is_lp ) data%LPQP_control%h_output_format = 'DIAGONAL'
        CALL LPQP_formulate( prob, control%rho, .TRUE.,                        &
                             data%LPQP_data, data%LPQP_control,                &
                             inform%LPQP_inform )

! -------------------------------------------------------------------
!  If desired, generate a SIF file for the converted problem

        IF ( control%generate_converted_sif_file ) THEN
          CALL QPD_SIF( prob, control%converted_sif_file_name,                 &
                        control%converted_sif_file_device,                     &
                        control%infinity, .NOT. data%is_lp .OR. control%refine )
        END IF

!  SIF file generated
! -------------------------------------------------------------------

! -------------------------------------------------------------------
!  If desired, generate a QPLIB file for the converted problem

        IF ( control%generate_converted_qplib_file ) THEN
          CALL RPD_write_qp_problem_data( prob,                                &
                     control%converted_qplib_file_name,                        &
                     control%converted_qplib_file_device, inform%rpd_inform )
        END IF

!  QPLIB file generated
! -------------------------------------------------------------------

        IF ( inform%LPQP_inform%status /= 0 ) THEN
          IF ( printe )                                                        &
            WRITE( control%error, "( ' On exit from LPQP_formulate',           &
           & ', status = ', I0 )" ) inform%LPQP_inform%status
          inform%status = GALAHAD_error_qp_solve ; GO TO 800
        END IF

        SELECT CASE ( SMT_get( prob%A%type ) )
        CASE ( 'DENSE', 'DENSE_BY_ROWS', 'DENSE_BY_COLUMNS' )
          data%a_ne = prob%m * prob%n
        CASE ( 'SPARSE_BY_ROWS' )
          data%a_ne = prob%A%ptr( prob%m + 1 ) - 1
        CASE ( 'SPARSE_BY_COLUMNS' )
          data%a_ne = prob%A%ptr( prob%n + 1 ) - 1
        CASE ( 'COORDINATE' )
          data%a_ne = prob%A%ne
        END SELECT

        IF ( prob%Hessian_kind < 0 ) THEN
          SELECT CASE ( SMT_get( prob%H%type ) )
          CASE ( 'NONE', 'ZERO', 'IDENTITY' )
            data%h_ne = 0
          CASE ( 'SCALED_IDENTITY' )
            data%h_ne = 1
          CASE ( 'DIAGONAL' )
            data%h_ne = prob%n
          CASE ( 'DENSE', 'DENSE_BY_ROWS', 'DENSE_BY_COLUMNS' )
            data%h_ne = ( prob%n * ( prob%n + 1 ) ) / 2
          CASE ( 'SPARSE_BY_ROWS', 'SPARSE_BY_COLUMNS' )
            data%h_ne = prob%H%ptr( prob%n + 1 ) - 1
          CASE ( 'COORDINATE' )
            data%h_ne = prob%H%ne
          CASE ( 'LBFGS' )
            data%h_ne = 0
          END SELECT
!write(6,*) ' l1qp structure h_type ', SMT_get( prob%H%type ),  data%h_ne
        END IF
      END IF

!  perform the preprocessing by computing suitable maps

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
        CASE ( 'COORDINATE' )
          data%a_ne = prob%A%ne
        END SELECT

        IF ( prob%Hessian_kind < 0 ) THEN
          SELECT CASE ( SMT_get( prob%H%type ) )
          CASE ( 'NONE', 'ZERO', 'IDENTITY' )
            data%h_ne = 0
          CASE ( 'SCALED_IDENTITY' )
            data%h_ne = 1
          CASE ( 'DIAGONAL' )
            data%h_ne = prob%n
          CASE ( 'DENSE', 'DENSE_BY_ROWS', 'DENSE_BY_COLUMNS' )
            data%h_ne = ( prob%n * ( prob%n + 1 ) ) / 2
          CASE ( 'SPARSE_BY_ROWS', 'SPARSE_BY_COLUMNS' )
            data%h_ne = prob%H%ptr( prob%n + 1 ) - 1
          CASE ( 'COORDINATE' )
            data%h_ne = prob%H%ne
          CASE ( 'LBFGS' )
            data%h_ne = 0
          END SELECT
        END IF
!write(6,*) ' h_ne = ',  data%h_ne
        IF ( printi ) WRITE( control%out,                                      &
               "(  A, ' problem dimensions after preprocessing: ', /,  A,      &
     &         ' n = ', I8, ' m = ', I8, ' a_ne = ', I8, ' h_ne = ', I8 )" )   &
               prefix, prefix, prob%n, prob%m, data%a_ne, data%h_ne

!       prob%new_problem_structure = .FALSE.
        data%trans = 1

!  preprocss the problem using the existing maps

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

!  special case: no free variables

      IF ( prob%n == 0 ) THEN
        prob%Y( : prob%m ) = zero
        prob%Z( : prob%n ) = zero
        prob%C( : prob%m ) = zero
        CALL L1QP_AX( prob%m, prob%C( : prob%m ), prob%m,                      &
                      prob%A%ptr( prob%m + 1 ) - 1, prob%A%val,                &
                      prob%A%col, prob%A%ptr, prob%n, prob%X, '+ ')

!  restore the original L1QP formulation from the preprocessed version

        data%trans = data%trans - 1
        IF ( data%trans == 0 ) THEN
          CALL CPU_TIME( time_record ) ; CALL CLOCK_time( clock_record )

!  full restore

          IF ( control%restore_problem >= 2 ) THEN
            CALL QPP_restore( data%QPP_map, data%QPP_inform, prob,             &
                              get_all = .TRUE. )

!  restore vectors and scalars

          ELSE IF ( control%restore_problem == 1 ) THEN
            CALL QPP_restore( data%QPP_map, data%QPP_inform, prob,             &
                              get_f = .TRUE., get_g = .TRUE.,                  &
                              get_x = .TRUE., get_x_bounds = .TRUE.,           &
                              get_y = .TRUE., get_z = .TRUE.,                  &
                              get_c = .TRUE., get_c_bounds = .TRUE. )

!  recover solution

          ELSE
            CALL QPP_restore( data%QPP_map, data%QPP_inform, prob,             &
                              get_x = .TRUE., get_y = .TRUE.,                  &
                              get_z = .TRUE., get_c = .TRUE. )
          END IF

          CALL CPU_TIME( time_now ) ; CALL CLOCK_time( clock_now )
          inform%time%preprocess =                                             &
            inform%time%preprocess + REAL( time_now - time_record, rp_ )
          inform%time%clock_preprocess =                                       &
            inform%time%clock_preprocess + clock_now - clock_record
          prob%new_problem_structure = data%new_problem_structure
          data%save_structure = .TRUE.
        END IF

!  assign the output status if required

        IF ( stat_required ) THEN
          DO i = 1, prob%n
            IF ( prob%X( i ) < prob%X_l( i ) - control%stop_abs_p ) THEN
              X_stat( i ) = - 2
            ELSE IF ( prob%X( i ) > prob%X_u( i ) + control%stop_abs_p ) THEN
               X_stat( i ) = 2
            ELSE IF ( prob%X( i ) < prob%X_l( i ) + control%stop_abs_p ) THEN
               X_stat( i ) = - 1
            ELSE IF ( prob%X( i ) > prob%X_u( i ) - control%stop_abs_p ) THEN
               X_stat( i ) = 1
            ELSE
               X_stat( i ) = 0
            END IF
          END DO

          DO i = 1, prob%m
            IF ( prob%C( i ) < prob%C_l( i ) - control%stop_abs_p ) THEN
              C_stat( i ) = - 2
            ELSE IF ( prob%C( i ) > prob%C_u( i ) + control%stop_abs_p ) THEN
               C_stat( i ) = 2
            ELSE IF ( prob%C( i ) < prob%C_l( i ) + control%stop_abs_p ) THEN
               C_stat( i ) = - 1
            ELSE IF ( prob%C( i ) > prob%C_u( i ) - control%stop_abs_p ) THEN
               C_stat( i ) = 1
            ELSE
               C_stat( i ) = 0
            END IF
          END DO
        END IF
        GO TO 800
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

      IF ( data%is_lp ) data%h_ne = prob%n
      CALL CQP_workspace( prob%m, prob%n, data%dims, data%a_ne, data%h_ne,     &
!                         prob%Hessian_kind, lbfgs, stat_required, data%order, &
                          prob%Hessian_kind, lbfgs, .TRUE., data%order,        &
                          data%GRAD_L, data%DIST_X_l, data%DIST_X_u, data%Z_l, &
                          data%Z_u, data%BARRIER_X, data%Y_l, data%DIST_C_l,   &
                          data%Y_u, data%DIST_C_u, data%C, data%BARRIER_C,     &
                          data%SCALE_C, data%RHS, data%OPT_alpha,              &
                          data%OPT_merit, data%BINOMIAL, data%CS_coef,         &
                          data%COEF, data%ROOTS, data%DX_zh, data%DY_zh,       &
                          data%DC_zh, data%DY_l_zh, data%DY_u_zh,              &
                          data%DZ_l_zh, data%DZ_u_zh, data%X_coef,             &
                          data%C_coef, data%Y_coef, data%Y_l_coef,             &
                          data%Y_u_coef, data%Z_l_coef, data%Z_u_coef,         &
                          data%H_s, data%A_s, data%Y_last, data%Z_last,        &
                          data%A_sbls, data%H_sbls, CQP_control%error,         &
                          CQP_control%series_order,                            &
                          CQP_control%deallocate_error_fatal,                  &
                          CQP_control%space_critical,                          &
                          inform%CQP_inform%status,                            &
                          inform%CQP_inform%alloc_status,                      &
                          inform%CQP_inform%bad_alloc )

!  allocate integer workspace

      array_name = 'l1qp: data%X_stat'
      CALL SPACE_resize_array( data%QPP_map%n, data%X_stat,                    &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

      array_name = 'l1qp: data%C_stat'
      CALL SPACE_resize_array( data%QPP_map%m, data%C_stat,                    &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

!  workspace used by CQP's pounce

      array_name = 'l1qp: data%X_free'
      CALL SPACE_resize_array( prob%n, data%X_free,                            &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

!  ===========================
!  Solve the problem using CQP
!  ===========================

!  assign CQP control parameters

      CALL CPU_TIME( time_now ) ; time_record = time_now - time_start
      IF ( control%cpu_time_limit >= zero ) THEN
        IF ( CQP_control%cpu_time_limit < zero ) THEN
          CQP_control%cpu_time_limit = control%cpu_time_limit - time_record
        ELSE
          CQP_control%cpu_time_limit = MIN( CQP_control%cpu_time_limit,        &
            control%cpu_time_limit ) - REAL( time_record, rp_ )
        END IF
      END IF
      CALL CLOCK_time( clock_now ) ; clock_record = clock_now - clock_start
      IF ( control%clock_time_limit >= zero ) THEN
        IF ( CQP_control%clock_time_limit < zero ) THEN
          CQP_control%clock_time_limit = control%clock_time_limit - clock_record
        ELSE
          CQP_control%clock_time_limit = MIN( CQP_control%clock_time_limit,    &
                control%clock_time_limit ) - clock_record
        END IF
      END IF

!  overwrite CQP stopping tolerances if required

      IF ( CQP_control%stop_abs_p < zero )                                     &
        CQP_control%stop_abs_p = control%stop_abs_p
      IF ( CQP_control%stop_rel_p < zero )                                     &
        CQP_control%stop_rel_p = control%stop_rel_p
      IF ( CQP_control%stop_abs_d < zero )                                     &
        CQP_control%stop_abs_d = control%stop_abs_d
      IF ( CQP_control%stop_rel_d < zero )                                     &
        CQP_control%stop_rel_d = control%stop_rel_d
      IF ( CQP_control%stop_abs_c < zero )                                     &
        CQP_control%stop_abs_c = control%stop_abs_c
      IF ( CQP_control%stop_rel_c < zero )                                     &
        CQP_control%stop_rel_c = control%stop_rel_c

      time_analyse = inform%CQP_inform%time%analyse
      clock_analyse = inform%CQP_inform%time%clock_analyse
      time_factorize = inform%CQP_inform%time%factorize
      clock_factorize = inform%CQP_inform%time%clock_factorize
      time_solve = inform%CQP_inform%time%solve
      clock_solve = inform%CQP_inform%time%clock_solve

!  solve the problem using an infeasible primal-dual interior-point method

      CALL CPU_TIME( time_record )  ; CALL CLOCK_time( clock_record )
!     IF ( prob%Hessian_kind == 0 ) THEN
      IF ( data%is_lp ) THEN
        IF ( control%refine ) THEN
          IF ( prob%gradient_kind == 0 .OR. prob%gradient_kind == 1 ) THEN
            CALL CQP_solve_main( data%dims, prob%n, prob%m,                    &
                                 prob%A%val, prob%A%col, prob%A%ptr,           &
                                 prob%C_l, prob%C_u, prob%X_l, prob%X_u,       &
                                 prob%C, prob%X, prob%Y, prob%Z,               &
                                 data%GRAD_L, data%DIST_X_l, data%DIST_X_u,    &
                                 data%Z_l, data%Z_u, data%BARRIER_X,           &
                                 data%Y_l, data%DIST_C_l, data%Y_u,            &
                                 data%DIST_C_u, data%C, data%BARRIER_C,        &
                                 data%SCALE_C, data%RHS, prob%f,               &
                                 data%H_sbls, data%A_sbls, data%C_sbls,        &
                                 data%order, data%X_coef, data%C_coef,         &
                                 data%Y_coef, data%Y_l_coef, data%Y_u_coef,    &
                                 data%Z_l_coef, data%Z_u_coef, data%BINOMIAL,  &
                                 data%CS_coef, data%COEF,                      &
                                 data%ROOTS, data%ROOTS_data,                  &
                                 data%DX_zh, data%DC_zh,                       &
                                 data%DY_zh, data%DY_l_zh,                     &
                                 data%DY_u_zh, data%DZ_l_zh,                   &
                                 data%DZ_u_zh,                                 &
                                 data%OPT_alpha, data%OPT_merit,               &
                                 data%SBLS_data, prefix,                       &
                                 CQP_control, inform%CQP_inform,               &
!                                prob%Hessian_kind, prob%gradient_kind,        &
                                 - 1_ip_, prob%gradient_kind,                  &
                                 prob%target_kind, H_val = prob%H%val,         &
                                 C_last = data%A_s, X_last = data%H_s,         &
                                 Y_last = data%Y_last, Z_last = data%Z_last,   &
                                 C_stat = data%C_stat, B_Stat = data%X_stat,   &
                                 H_free = data%H_free,                         &
                                 A_active = data%A_active,                     &
                                 X_free = data%X_free,                         &
                                 SOL_pounce = data%SOL_pounce,                 &
                                 SBLS_pounce_data = data%SBLS_pounce_data,     &
                                 pounce_data = data%cqp_pounce )
          ELSE
            CALL CQP_solve_main( data%dims, prob%n, prob%m,                    &
                                 prob%A%val, prob%A%col, prob%A%ptr,           &
                                 prob%C_l, prob%C_u, prob%X_l, prob%X_u,       &
                                 prob%C, prob%X, prob%Y, prob%Z,               &
                                 data%GRAD_L, data%DIST_X_l, data%DIST_X_u,    &
                                 data%Z_l, data%Z_u, data%BARRIER_X,           &
                                 data%Y_l, data%DIST_C_l, data%Y_u,            &
                                 data%DIST_C_u, data%C, data%BARRIER_C,        &
                                 data%SCALE_C, data%RHS, prob%f,               &
                                 data%H_sbls, data%A_sbls, data%C_sbls,        &
                                 data%order, data%X_coef, data%C_coef,         &
                                 data%Y_coef, data%Y_l_coef, data%Y_u_coef,    &
                                 data%Z_l_coef, data%Z_u_coef, data%BINOMIAL,  &
                                 data%CS_coef, data%COEF,                      &
                                 data%ROOTS, data%ROOTS_data,                  &
                                 data%DX_zh, data%DC_zh,                       &
                                 data%DY_zh, data%DY_l_zh,                     &
                                 data%DY_u_zh, data%DZ_l_zh,                   &
                                 data%DZ_u_zh,                                 &
                                 data%OPT_alpha, data%OPT_merit,               &
                                 data%SBLS_data, prefix,                       &
                                 CQP_control, inform%CQP_inform,               &
!                                prob%Hessian_kind, prob%gradient_kind,        &
                                 - 1_ip_, prob%gradient_kind,                  &
                                 prob%target_kind,                             &
                                 H_val = prob%H%val, G = prob%G,               &
                                 C_last = data%A_s, X_last = data%H_s,         &
                                 Y_last = data%Y_last, Z_last = data%Z_last,   &
                                 C_stat = data%C_stat, B_Stat = data%X_stat,   &
                                 H_free = data%H_free,                         &
                                 A_active = data%A_active,                     &
                                 X_free = data%X_free,                         &
                                 SOL_pounce = data%SOL_pounce,                 &
                                 SBLS_pounce_data = data%SBLS_pounce_data,     &
                                 pounce_data = data%cqp_pounce )
          END IF
        ELSE
          IF ( prob%gradient_kind == 0 .OR. prob%gradient_kind == 1 ) THEN
            CALL CQP_solve_main( data%dims, prob%n, prob%m,                    &
                                 prob%A%val, prob%A%col, prob%A%ptr,           &
                                 prob%C_l, prob%C_u, prob%X_l, prob%X_u,       &
                                 prob%C, prob%X, prob%Y, prob%Z,               &
                                 data%GRAD_L, data%DIST_X_l, data%DIST_X_u,    &
                                 data%Z_l, data%Z_u, data%BARRIER_X,           &
                                 data%Y_l, data%DIST_C_l, data%Y_u,            &
                                 data%DIST_C_u, data%C, data%BARRIER_C,        &
                                 data%SCALE_C, data%RHS, prob%f,               &
                                 data%H_sbls, data%A_sbls, data%C_sbls,        &
                                 data%order, data%X_coef, data%C_coef,         &
                                 data%Y_coef, data%Y_l_coef, data%Y_u_coef,    &
                                 data%Z_l_coef, data%Z_u_coef, data%BINOMIAL,  &
                                 data%CS_coef, data%COEF,                      &
                                 data%ROOTS, data%ROOTS_data,                  &
                                 data%DX_zh, data%DC_zh,                       &
                                 data%DY_zh, data%DY_l_zh,                     &
                                 data%DY_u_zh, data%DZ_l_zh,                   &
                                 data%DZ_u_zh,                                 &
                                 data%OPT_alpha, data%OPT_merit,               &
                                 data%SBLS_data, prefix,                       &
                                 CQP_control, inform%CQP_inform,               &
!                                prob%Hessian_kind, prob%gradient_kind,        &
                                 0_ip_, prob%gradient_kind, prob%target_kind,  &
                                 C_last = data%A_s, X_last = data%H_s,         &
                                 Y_last = data%Y_last, Z_last = data%Z_last,   &
                                 C_stat = data%C_stat, B_Stat = data%X_stat,   &
                                 H_free = data%H_free,                         &
                                 A_active = data%A_active,                     &
                                 X_free = data%X_free,                         &
                                 SOL_pounce = data%SOL_pounce,                 &
                                 SBLS_pounce_data = data%SBLS_pounce_data,     &
                                 pounce_data = data%cqp_pounce )
          ELSE
            CALL CQP_solve_main( data%dims, prob%n, prob%m,                    &
                                 prob%A%val, prob%A%col, prob%A%ptr,           &
                                 prob%C_l, prob%C_u, prob%X_l, prob%X_u,       &
                                 prob%C, prob%X, prob%Y, prob%Z,               &
                                 data%GRAD_L, data%DIST_X_l, data%DIST_X_u,    &
                                 data%Z_l, data%Z_u, data%BARRIER_X,           &
                                 data%Y_l, data%DIST_C_l, data%Y_u,            &
                                 data%DIST_C_u, data%C, data%BARRIER_C,        &
                                 data%SCALE_C, data%RHS, prob%f,               &
                                 data%H_sbls, data%A_sbls, data%C_sbls,        &
                                 data%order, data%X_coef, data%C_coef,         &
                                 data%Y_coef, data%Y_l_coef, data%Y_u_coef,    &
                                 data%Z_l_coef, data%Z_u_coef, data%BINOMIAL,  &
                                 data%CS_coef, data%COEF,                      &
                                 data%ROOTS, data%ROOTS_data,                  &
                                 data%DX_zh, data%DC_zh,                       &
                                 data%DY_zh, data%DY_l_zh,                     &
                                 data%DY_u_zh, data%DZ_l_zh,                   &
                                 data%DZ_u_zh,                                 &
                                 data%OPT_alpha, data%OPT_merit,               &
                                 data%SBLS_data, prefix,                       &
                                 CQP_control, inform%CQP_inform,               &
!                                prob%Hessian_kind, prob%gradient_kind,        &
                                 0_ip_, prob%gradient_kind, prob%target_kind,  &
                                 G = prob%G,                                   &
                                 C_last = data%A_s, X_last = data%H_s,         &
                                 Y_last = data%Y_last, Z_last = data%Z_last,   &
                                 C_stat = data%C_stat, B_Stat = data%X_stat,   &
                                 H_free = data%H_free,                         &
                                 A_active = data%A_active,                     &
                                 X_free = data%X_free,                         &
                                 SOL_pounce = data%SOL_pounce,                 &
                                 SBLS_pounce_data = data%SBLS_pounce_data,     &
                                 pounce_data = data%cqp_pounce )
          END IF
        END IF
      ELSE IF ( prob%Hessian_kind == 1 ) THEN
        IF ( prob%gradient_kind == 0 .OR. prob%gradient_kind == 1 ) THEN
          CALL CQP_solve_main( data%dims, prob%n, prob%m,                      &
                               prob%A%val, prob%A%col, prob%A%ptr,             &
                               prob%C_l, prob%C_u, prob%X_l, prob%X_u,         &
                               prob%C, prob%X, prob%Y, prob%Z,                 &
                               data%GRAD_L, data%DIST_X_l, data%DIST_X_u,      &
                               data%Z_l, data%Z_u, data%BARRIER_X,             &
                               data%Y_l, data%DIST_C_l, data%Y_u,              &
                               data%DIST_C_u, data%C, data%BARRIER_C,          &
                               data%SCALE_C, data%RHS, prob%f,                 &
                               data%H_sbls, data%A_sbls, data%C_sbls,          &
                               data%order, data%X_coef, data%C_coef,           &
                               data%Y_coef, data%Y_l_coef, data%Y_u_coef,      &
                               data%Z_l_coef, data%Z_u_coef, data%BINOMIAL,    &
                               data%CS_coef, data%COEF,                        &
                               data%ROOTS, data%ROOTS_data,                    &
                               data%DX_zh, data%DC_zh,                         &
                               data%DY_zh, data%DY_l_zh,                       &
                               data%DY_u_zh, data%DZ_l_zh,                     &
                               data%DZ_u_zh,                                   &
                               data%OPT_alpha, data%OPT_merit,                 &
                               data%SBLS_data, prefix,                         &
                               CQP_control, inform%CQP_inform,                 &
                               prob%Hessian_kind, prob%gradient_kind,          &
                               prob%target_kind, X0 = prob%X0,                 &
                               C_last = data%A_s, X_last = data%H_s,           &
                               Y_last = data%Y_last, Z_last = data%Z_last,     &
                               C_stat = data%C_stat, B_Stat = data%X_stat,     &
                               H_free = data%H_free, A_active = data%A_active, &
                               X_free = data%X_free,                           &
                               SOL_pounce = data%SOL_pounce,                   &
                               SBLS_pounce_data = data%SBLS_pounce_data,       &
                               pounce_data = data%cqp_pounce )
        ELSE
          CALL CQP_solve_main( data%dims, prob%n, prob%m,                      &
                               prob%A%val, prob%A%col, prob%A%ptr,             &
                               prob%C_l, prob%C_u, prob%X_l, prob%X_u,         &
                               prob%C, prob%X, prob%Y, prob%Z,                 &
                               data%GRAD_L, data%DIST_X_l, data%DIST_X_u,      &
                               data%Z_l, data%Z_u, data%BARRIER_X,             &
                               data%Y_l, data%DIST_C_l, data%Y_u,              &
                               data%DIST_C_u, data%C, data%BARRIER_C,          &
                               data%SCALE_C, data%RHS, prob%f,                 &
                               data%H_sbls, data%A_sbls, data%C_sbls,          &
                               data%order, data%X_coef, data%C_coef,           &
                               data%Y_coef, data%Y_l_coef, data%Y_u_coef,      &
                               data%Z_l_coef, data%Z_u_coef, data%BINOMIAL,    &
                               data%CS_coef, data%COEF,                        &
                               data%ROOTS, data%ROOTS_data,                    &
                               data%DX_zh, data%DC_zh,                         &
                               data%DY_zh, data%DY_l_zh,                       &
                               data%DY_u_zh, data%DZ_l_zh,                     &
                               data%DZ_u_zh,                                   &
                               data%OPT_alpha, data%OPT_merit,                 &
                               data%SBLS_data, prefix,                         &
                               CQP_control, inform%CQP_inform,                 &
                               prob%Hessian_kind, prob%gradient_kind,          &
                               prob%target_kind,                               &
                               X0 = prob%X0, G = prob%G,                       &
                               C_last = data%A_s, X_last = data%H_s,           &
                               Y_last = data%Y_last, Z_last = data%Z_last,     &
                               C_stat = data%C_stat, B_Stat = data%X_stat,     &
                               H_free = data%H_free, A_active = data%A_active, &
                               X_free = data%X_free,                           &
                               SOL_pounce = data%SOL_pounce,                   &
                               SBLS_pounce_data = data%SBLS_pounce_data,       &
                               pounce_data = data%cqp_pounce )
        END IF
      ELSE IF ( prob%Hessian_kind == 2 ) THEN
        IF ( prob%gradient_kind == 0 .OR. prob%gradient_kind == 1 ) THEN
          CALL CQP_solve_main( data%dims, prob%n, prob%m,                      &
                               prob%A%val, prob%A%col, prob%A%ptr,             &
                               prob%C_l, prob%C_u, prob%X_l, prob%X_u,         &
                               prob%C, prob%X, prob%Y, prob%Z,                 &
                               data%GRAD_L, data%DIST_X_l, data%DIST_X_u,      &
                               data%Z_l, data%Z_u, data%BARRIER_X,             &
                               data%Y_l, data%DIST_C_l, data%Y_u,              &
                               data%DIST_C_u, data%C, data%BARRIER_C,          &
                               data%SCALE_C, data%RHS, prob%f,                 &
                               data%H_sbls, data%A_sbls, data%C_sbls,          &
                               data%order, data%X_coef, data%C_coef,           &
                               data%Y_coef, data%Y_l_coef, data%Y_u_coef,      &
                               data%Z_l_coef, data%Z_u_coef, data%BINOMIAL,    &
                               data%CS_coef, data%COEF,                        &
                               data%ROOTS, data%ROOTS_data,                    &
                               data%DX_zh, data%DC_zh,                         &
                               data%DY_zh, data%DY_l_zh,                       &
                               data%DY_u_zh, data%DZ_l_zh,                     &
                               data%DZ_u_zh,                                   &
                               data%OPT_alpha, data%OPT_merit,                 &
                               data%SBLS_data, prefix,                         &
                               CQP_control, inform%CQP_inform,                 &
                               prob%Hessian_kind, prob%gradient_kind,          &
                               prob%target_kind,                               &
                               WEIGHT = prob%WEIGHT, X0 = prob%X0,             &
                               C_last = data%A_s, X_last = data%H_s,           &
                               Y_last = data%Y_last, Z_last = data%Z_last,     &
                               C_stat = data%C_stat, B_Stat = data%X_stat,     &
                               H_free = data%H_free, A_active = data%A_active, &
                               X_free = data%X_free,                           &
                               SOL_pounce = data%SOL_pounce,                   &
                               SBLS_pounce_data = data%SBLS_pounce_data,       &
                               pounce_data = data%cqp_pounce )
        ELSE
          CALL CQP_solve_main( data%dims, prob%n, prob%m,                      &
                               prob%A%val, prob%A%col, prob%A%ptr,             &
                               prob%C_l, prob%C_u, prob%X_l, prob%X_u,         &
                               prob%C, prob%X, prob%Y, prob%Z,                 &
                               data%GRAD_L, data%DIST_X_l, data%DIST_X_u,      &
                               data%Z_l, data%Z_u, data%BARRIER_X,             &
                               data%Y_l, data%DIST_C_l, data%Y_u,              &
                               data%DIST_C_u, data%C, data%BARRIER_C,          &
                               data%SCALE_C, data%RHS, prob%f,                 &
                               data%H_sbls, data%A_sbls, data%C_sbls,          &
                               data%order, data%X_coef, data%C_coef,           &
                               data%Y_coef, data%Y_l_coef, data%Y_u_coef,      &
                               data%Z_l_coef, data%Z_u_coef, data%BINOMIAL,    &
                               data%CS_coef, data%COEF,                        &
                               data%ROOTS, data%ROOTS_data,                    &
                               data%DX_zh, data%DC_zh,                         &
                               data%DY_zh, data%DY_l_zh,                       &
                               data%DY_u_zh, data%DZ_l_zh,                     &
                               data%DZ_u_zh,                                   &
                               data%OPT_alpha, data%OPT_merit,                 &
                               data%SBLS_data, prefix,                         &
                               CQP_control, inform%CQP_inform,                 &
                               prob%Hessian_kind, prob%gradient_kind,          &
                               prob%target_kind,                               &
                               WEIGHT = prob%WEIGHT, X0 = prob%X0,             &
                               G = prob%G,                                     &
                               C_last = data%A_s, X_last = data%H_s,           &
                               Y_last = data%Y_last, Z_last = data%Z_last,     &
                               C_stat = data%C_stat, B_Stat = data%X_stat,     &
                               H_free = data%H_free, A_active = data%A_active, &
                               X_free = data%X_free,                           &
                               SOL_pounce = data%SOL_pounce,                   &
                               SBLS_pounce_data = data%SBLS_pounce_data,       &
                               pounce_data = data%cqp_pounce )
        END IF
      ELSE
        IF ( prob%gradient_kind == 0 .OR. prob%gradient_kind == 1 ) THEN
          IF ( lbfgs ) THEN
            CALL CQP_solve_main( data%dims, prob%n, prob%m,                    &
                                 prob%A%val, prob%A%col, prob%A%ptr,           &
                                 prob%C_l, prob%C_u, prob%X_l, prob%X_u,       &
                                 prob%C, prob%X, prob%Y, prob%Z,               &
                                 data%GRAD_L, data%DIST_X_l, data%DIST_X_u,    &
                                 data%Z_l, data%Z_u, data%BARRIER_X,           &
                                 data%Y_l, data%DIST_C_l, data%Y_u,            &
                                 data%DIST_C_u, data%C, data%BARRIER_C,        &
                                 data%SCALE_C, data%RHS, prob%f,               &
                                 data%H_sbls, data%A_sbls, data%C_sbls,        &
                                 data%order, data%X_coef, data%C_coef,         &
                                 data%Y_coef, data%Y_l_coef, data%Y_u_coef,    &
                                 data%Z_l_coef, data%Z_u_coef,                 &
                                 data%BINOMIAL, data%CS_coef, data%COEF,       &
                                 data%ROOTS, data%ROOTS_data,                  &
                                 data%DX_zh, data%DC_zh,                       &
                                 data%DY_zh, data%DY_l_zh,                     &
                                 data%DY_u_zh, data%DZ_l_zh,                   &
                                 data%DZ_u_zh,                                 &
                                 data%OPT_alpha, data%OPT_merit,               &
                                 data%SBLS_data, prefix,                       &
                                 CQP_control, inform%CQP_inform,               &
                                 prob%Hessian_kind, prob%gradient_kind,        &
                                 prob%target_kind,                             &
                                 H_lm = prob%H_lm,                             &
                                 C_last = data%A_s, X_last = data%H_s,         &
                                 Y_last = data%Y_last,                         &
                                 Z_last = data%Z_last,                         &
                                 C_stat = data%C_stat, B_Stat = data%X_stat,   &
                                 H_free = data%H_free,                         &
                                 A_active = data%A_active,                     &
                                 X_free = data%X_free,                         &
                                 SOL_pounce = data%SOL_pounce,                 &
                                 SBLS_pounce_data = data%SBLS_pounce_data,     &
                                 pounce_data = data%cqp_pounce )
          ELSE
            CALL CQP_solve_main( data%dims, prob%n, prob%m,                    &
                                 prob%A%val, prob%A%col, prob%A%ptr,           &
                                 prob%C_l, prob%C_u, prob%X_l, prob%X_u,       &
                                 prob%C, prob%X, prob%Y, prob%Z,               &
                                 data%GRAD_L, data%DIST_X_l, data%DIST_X_u,    &
                                 data%Z_l, data%Z_u, data%BARRIER_X,           &
                                 data%Y_l, data%DIST_C_l, data%Y_u,            &
                                 data%DIST_C_u, data%C, data%BARRIER_C,        &
                                 data%SCALE_C, data%RHS, prob%f,               &
                                 data%H_sbls, data%A_sbls, data%C_sbls,        &
                                 data%order, data%X_coef, data%C_coef,         &
                                 data%Y_coef, data%Y_l_coef, data%Y_u_coef,    &
                                 data%Z_l_coef, data%Z_u_coef,                 &
                                 data%BINOMIAL, data%CS_coef, data%COEF,       &
                                 data%ROOTS, data%ROOTS_data,                  &
                                 data%DX_zh, data%DC_zh,                       &
                                 data%DY_zh, data%DY_l_zh,                     &
                                 data%DY_u_zh, data%DZ_l_zh,                   &
                                 data%DZ_u_zh,                                 &
                                 data%OPT_alpha, data%OPT_merit,               &
                                 data%SBLS_data, prefix,                       &
                                 CQP_control, inform%CQP_inform,               &
                                 prob%Hessian_kind, prob%gradient_kind,        &
                                 prob%target_kind,                             &
                                 H_val = prob%H%val, H_col = prob%H%col,       &
                                 H_ptr = prob%H%ptr,                           &
                                 C_last = data%A_s, X_last = data%H_s,         &
                                 Y_last = data%Y_last,                         &
                                 Z_last = data%Z_last,                         &
                                 C_stat = data%C_stat, B_Stat = data%X_stat,   &
                                 H_free = data%H_free,                         &
                                 A_active = data%A_active,                     &
                                 X_free = data%X_free,                         &
                                 SOL_pounce = data%SOL_pounce,                 &
                                 SBLS_pounce_data = data%SBLS_pounce_data,     &
                                 pounce_data = data%cqp_pounce )
          END IF
        ELSE
          IF ( lbfgs ) THEN
            CALL CQP_solve_main( data%dims, prob%n, prob%m,                    &
                                 prob%A%val, prob%A%col, prob%A%ptr,           &
                                 prob%C_l, prob%C_u, prob%X_l, prob%X_u,       &
                                 prob%C, prob%X, prob%Y, prob%Z,               &
                                 data%GRAD_L, data%DIST_X_l, data%DIST_X_u,    &
                                 data%Z_l, data%Z_u, data%BARRIER_X,           &
                                 data%Y_l, data%DIST_C_l, data%Y_u,            &
                                 data%DIST_C_u, data%C, data%BARRIER_C,        &
                                 data%SCALE_C, data%RHS, prob%f,               &
                                 data%H_sbls, data%A_sbls, data%C_sbls,        &
                                 data%order, data%X_coef, data%C_coef,         &
                                 data%Y_coef, data%Y_l_coef, data%Y_u_coef,    &
                                 data%Z_l_coef, data%Z_u_coef,                 &
                                 data%BINOMIAL, data%CS_coef, data%COEF,       &
                                 data%ROOTS, data%ROOTS_data,                  &
                                 data%DX_zh, data%DC_zh,                       &
                                 data%DY_zh, data%DY_l_zh,                     &
                                 data%DY_u_zh, data%DZ_l_zh,                   &
                                 data%DZ_u_zh,                                 &
                                 data%OPT_alpha, data%OPT_merit,               &
                                 data%SBLS_data, prefix,                       &
                                 CQP_control, inform%CQP_inform,               &
                                 prob%Hessian_kind, prob%gradient_kind,        &
                                 prob%target_kind,                             &
                                 H_lm = prob%H_lm, G = prob%G,                 &
                                 C_last = data%A_s, X_last = data%H_s,         &
                                 Y_last = data%Y_last,                         &
                                 Z_last = data%Z_last,                         &
                                 C_stat = data%C_stat, B_Stat = data%X_stat,   &
                                 H_free = data%H_free,                         &
                                 A_active = data%A_active,                     &
                                 X_free = data%X_free,                         &
                                 SOL_pounce = data%SOL_pounce,                 &
                                 SBLS_pounce_data = data%SBLS_pounce_data,     &
                                 pounce_data = data%cqp_pounce )
          ELSE
            CALL CQP_solve_main( data%dims, prob%n, prob%m,                    &
                                 prob%A%val, prob%A%col, prob%A%ptr,           &
                                 prob%C_l, prob%C_u, prob%X_l, prob%X_u,       &
                                 prob%C, prob%X, prob%Y, prob%Z,               &
                                 data%GRAD_L, data%DIST_X_l, data%DIST_X_u,    &
                                 data%Z_l, data%Z_u, data%BARRIER_X,           &
                                 data%Y_l, data%DIST_C_l, data%Y_u,            &
                                 data%DIST_C_u, data%C, data%BARRIER_C,        &
                                 data%SCALE_C, data%RHS, prob%f,               &
                                 data%H_sbls, data%A_sbls, data%C_sbls,        &
                                 data%order, data%X_coef, data%C_coef,         &
                                 data%Y_coef, data%Y_l_coef, data%Y_u_coef,    &
                                 data%Z_l_coef, data%Z_u_coef,                 &
                                 data%BINOMIAL, data%CS_coef, data%COEF,       &
                                 data%ROOTS, data%ROOTS_data,                  &
                                 data%DX_zh, data%DC_zh,                       &
                                 data%DY_zh, data%DY_l_zh,                     &
                                 data%DY_u_zh, data%DZ_l_zh,                   &
                                 data%DZ_u_zh,                                 &
                                 data%OPT_alpha, data%OPT_merit,               &
                                 data%SBLS_data, prefix,                       &
                                 CQP_control, inform%CQP_inform,               &
                                 prob%Hessian_kind, prob%gradient_kind,        &
                                 prob%target_kind,                             &
                                 H_val = prob%H%val, H_col = prob%H%col,       &
                                 H_ptr = prob%H%ptr, G = prob%G,               &
                                 C_last = data%A_s, X_last = data%H_s,         &
                                 Y_last = data%Y_last,                         &
                                 Z_last = data%Z_last,                         &
                                 C_stat = data%C_stat, B_Stat = data%X_stat,   &
                                 H_free = data%H_free,                         &
                                 A_active = data%A_active,                     &
                                 X_free = data%X_free,                         &
                                 SOL_pounce = data%SOL_pounce,                 &
                                 SBLS_pounce_data = data%SBLS_pounce_data,     &
                                 pounce_data = data%cqp_pounce )
          END IF
        END IF
      END IF

      CALL CPU_TIME( time_now ) ; CALL CLOCK_time( clock_now )
      inform%CQP_inform%time%total = REAL( time_now - time_record, rp_ )
      inform%CQP_inform%time%clock_total = clock_now - clock_record

!  record output statistics

      inform%status = inform%CQP_inform%status
      inform%alloc_status = inform%CQP_inform%alloc_status
      inform%bad_alloc = inform%CQP_inform%bad_alloc
      inform%factorization_status = inform%CQP_inform%factorization_status
      inform%factorization_integer = inform%CQP_inform%factorization_integer
      inform%factorization_real = inform%CQP_inform%factorization_real
      inform%obj = inform%CQP_inform%obj
      inform%primal_infeasibility = inform%CQP_inform%primal_infeasibility
      inform%dual_infeasibility = inform%CQP_inform%dual_infeasibility
      inform%complementary_slackness = inform%CQP_inform%complementary_slackness
      inform%feasible = inform%CQP_inform%feasible
      inform%time%analyse = inform%time%analyse +                              &
        inform%CQP_inform%time%analyse - time_analyse
      inform%time%factorize = inform%time%factorize +                          &
         inform%CQP_inform%time%factorize - time_factorize
      inform%time%solve = inform%time%solve +                                  &
         inform%CQP_inform%time%solve - time_solve
      inform%time%clock_analyse = inform%time%clock_analyse +                  &
        inform%CQP_inform%time%clock_analyse - clock_analyse
      inform%time%clock_factorize = inform%time%clock_factorize +              &
         inform%CQP_inform%time%clock_factorize - clock_factorize
      inform%time%clock_solve = inform%time%clock_solve +                      &
         inform%CQP_inform%time%clock_solve - clock_solve

      IF ( printi ) WRITE( control%out,                                        &
        "( /, A, ' on exit from CQP, status = ', I0 )" ) prefix, inform%status

!  check if the solution has been found

      IF ( inform%status /= GALAHAD_ok ) THEN

!  if not, restore the original L1QP formulation from the preprocessed version

        data%trans = data%trans - 1
        IF ( data%trans == 0 ) THEN
          CALL CPU_TIME( time_record ) ; CALL CLOCK_time( clock_record )
          data%C_stat( prob%m + 1 : data%QPP_map%m ) = 0
          CALL SORT_inverse_permute( data%QPP_map%m, data%QPP_map%c_map,       &
                                     IX = data%C_stat( : data%QPP_map%m ) )
          data%X_stat( prob%n + 1 : data%QPP_map%n ) = - 1
          CALL SORT_inverse_permute( data%QPP_map%n, data%QPP_map%x_map,       &
                                     IX = data%X_stat( : data%QPP_map%n ) )
          CALL QPP_restore( data%QPP_map, data%QPP_inform, prob,               &
                            get_all = .TRUE. )
          CALL CPU_TIME( time_now ) ; CALL CLOCK_time( clock_now )
          inform%time%preprocess =                                             &
            inform%time%preprocess + REAL( time_now - time_record, rp_ )
          inform%time%clock_preprocess =                                       &
            inform%time%clock_preprocess + clock_now - clock_record
!         prob%new_problem_structure = data%new_problem_structure
          data%save_structure = .TRUE.
        END IF

!  ... and restore the original problem and solution from the L1QP formulation

        IF ( control%rho > zero ) CALL LPQP_restore( prob, data%LPQP_data,     &
                                                     C_stat = data%C_stat )
        GO TO 600
      END IF

!  ==============================
!  crossover solution if required
!  ==============================

      IF ( control%crossover .AND. inform%status == GALAHAD_ok ) THEN
!write(6,*) ' n_active, m_active ',  &
!  COUNT( data%X_stat( : prob%n ) /= 0 ), COUNT( data%C_stat( : prob%m ) /= 0 )
         IF ( printa ) THEN
          WRITE( control%out, "( A, ' Before crossover:`' )" ) prefix
          WRITE( control%out, "( /, A, '      i       X_l             X   ',   &
         &   '          X_u            Z        st' )" ) prefix
          DO i = 1, prob%n
            WRITE( control%out, "( A, I7, 4ES15.7, I3 )" ) prefix, i,          &
            prob%X_l( i ), prob%X( i ), prob%X_u( i ), prob%Z( i ),            &
            data%X_stat( i )
          END DO

          IF ( prob%m > 0 ) THEN
            WRITE( control%out, "( /, A, '      i       C_l             C ',   &
           &   '            C_u            Y        st' )" ) prefix
            DO i = 1, prob%m
              WRITE( control%out, "( A, I7, 4ES15.7, I3 )" ) prefix, i,        &
                prob%C_l( i ), prob%C( i ), prob%C_u( i ), prob%Y( i ),        &
                data%C_stat( i )
            END DO
          END IF
        END IF
        data%CRO_control = control%CRO_control
        data%CRO_control%feasibility_tolerance =                               &
          MAX( inform%primal_infeasibility, inform%dual_infeasibility,         &
               inform%complementary_slackness,                                 &
               control%CRO_control%feasibility_tolerance )
        IF ( data%CRO_control%feasibility_tolerance < infinity / two ) THEN
          data%CRO_control%feasibility_tolerance =                             &
            two * data%CRO_control%feasibility_tolerance
        ELSE
          data%CRO_control%feasibility_tolerance = infinity
        END IF
!data%CRO_control%print_level = 101
        IF ( printi ) WRITE( control%out,                                      &
          "( /, A, ' compute crossover solution' )" ) prefix
        time_analyse = inform%CRO_inform%time%analyse
        clock_analyse = inform%CRO_inform%time%clock_analyse
        time_factorize = inform%CRO_inform%time%factorize
        clock_factorize = inform%CRO_inform%time%clock_factorize
        IF ( lbfgs ) THEN
          CALL CRO_crossover( prob%n, prob%m, data%dims%c_equality,            &
                              prob%H_lm, prob%A%val,                           &
                              prob%A%col, prob%A%ptr, prob%G, prob%C_l,        &
                              prob%C_u, prob%X_l, prob%X_u, prob%C, prob%X,    &
                              prob%Y, prob%Z, data%C_stat, data%X_stat,        &
                              data%CRO_data, data%CRO_control,                 &
                              inform%CRO_inform )
        ELSE IF ( prob%Hessian_kind == 0 ) THEN
          CALL CRO_crossover( prob%n, prob%m, data%dims%c_equality,            &
                              prob%A%val, prob%A%col, prob%A%ptr, prob%G,      &
                              prob%C_l, prob%C_u, prob%X_l, prob%X_u, prob%C,  &
                              prob%X, prob%Y, prob%Z, data%C_stat,             &
                              data%X_stat, data%CRO_data, data%CRO_control,    &
                              inform%CRO_inform )
        ELSE
          CALL CRO_crossover( prob%n, prob%m, data%dims%c_equality,            &
                              prob%H%val, prob%H%col, prob%H%ptr, prob%A%val,  &
                              prob%A%col, prob%A%ptr, prob%G, prob%C_l,        &
                              prob%C_u, prob%X_l, prob%X_u, prob%C, prob%X,    &
                              prob%Y, prob%Z, data%C_stat, data%X_stat,        &
                              data%CRO_data, data%CRO_control,                 &
                              inform%CRO_inform )
        END IF
        inform%time%analyse = inform%time%analyse +                            &
          inform%CRO_inform%time%analyse - time_analyse
        inform%time%clock_analyse = inform%time%clock_analyse +                &
          inform%CRO_inform%time%clock_analyse - clock_analyse
        inform%time%factorize = inform%time%factorize +                        &
          inform%CRO_inform%time%factorize - time_factorize
        inform%time%clock_factorize = inform%time%clock_factorize +            &
          inform%CRO_inform%time%clock_factorize - clock_factorize
        cro_clock_matrix =                                                     &
          inform%CRO_inform%time%clock_analyse - clock_analyse +               &
          inform%CRO_inform%time%clock_factorize - clock_factorize

       IF ( printa ) THEN
          WRITE( control%out, "( A, ' After crossover:' )" ) prefix
          WRITE( control%out, "( /, A, '      i       X_l             X   ',   &
         &   '          X_u            Z        st' )" ) prefix
          DO i = 1, prob%n
            WRITE( control%out, "( A, I7, 4ES15.7, I3 )" ) prefix, i,          &
            prob%X_l( i ), prob%X( i ), prob%X_u( i ), prob%Z( i ),            &
            data%X_stat( i )
          END DO

          IF ( prob%m > 0 ) THEN
            WRITE( control%out, "( /, A, '      i       C_l             C ',   &
           &   '            C_u            Y        st' )" ) prefix
            DO i = 1, prob%m
              WRITE( control%out, "( A, I7, 4ES15.7, I3 )" ) prefix, i,        &
                prob%C_l( i ), prob%C( i ), prob%C_u( i ), prob%Y( i ),        &
                data%C_stat( i )
            END DO
          END IF
        END IF
      END IF

!  restore the original L1QP formulation from the preprocessed version

      data%trans = data%trans - 1
      IF ( data%trans == 0 ) THEN
!       data%IW( : prob%n + 1 ) = 0
        CALL CPU_TIME( time_record ) ; CALL CLOCK_time( clock_record )
        data%C_stat( prob%m + 1 : data%QPP_map%m ) = 0
        CALL SORT_inverse_permute( data%QPP_map%m, data%QPP_map%c_map,         &
                                   IX = data%C_stat( : data%QPP_map%m ) )
        data%X_stat( prob%n + 1 : data%QPP_map%n ) = - 1
        CALL SORT_inverse_permute( data%QPP_map%n, data%QPP_map%x_map,         &
                                   IX = data%X_stat( : data%QPP_map%n ) )
        CALL QPP_restore( data%QPP_map, data%QPP_inform, prob,                 &
                          get_all = .TRUE. )
        CALL CPU_TIME( time_now ) ; CALL CLOCK_time( clock_now )
        inform%time%preprocess =                                               &
          inform%time%preprocess + REAL( time_now - time_record, rp_ )
        inform%time%clock_preprocess =                                         &
          inform%time%clock_preprocess + clock_now - clock_record
!       prob%new_problem_structure = data%new_problem_structure
        data%save_structure = .TRUE.
      END IF

!  restore the original problem and solution from the L1QP formulation

      IF ( control%rho > zero ) CALL LPQP_restore( prob, data%LPQP_data,       &
                                                   C_stat = data%C_stat )

!  ==============================================================
!  refine solution by applying a dual gradient projection method
!  ==============================================================

      IF ( .NOT. control%refine ) GO TO 600
      IF ( printi ) WRITE( control%out, "( /, A, ' refine solution' )" ) prefix

!  preprocess the problem data

      IF ( data%save_structure_dqp ) THEN
        data%new_problem_structure_dqp = prob%new_problem_structure
        data%save_structure_dqp = .FALSE.
      END IF

!  perform the preprocessing by computing suitable maps

      IF ( prob%new_problem_structure ) THEN

        SELECT CASE ( SMT_get( prob%A%type ) )
        CASE ( 'DENSE', 'DENSE_BY_ROWS', 'DENSE_BY_COLUMNS' )
          a_ne = prob%m * prob%n
        CASE ( 'SPARSE_BY_ROWS' )
          a_ne = prob%A%ptr( prob%m + 1 ) - 1
        CASE ( 'SPARSE_BY_COLUMNS' )
          a_ne = prob%A%ptr( prob%n + 1 ) - 1
        CASE ( 'COORDINATE' )
          a_ne = prob%A%ne
        END SELECT

        IF ( prob%Hessian_kind < 0 ) THEN
          SELECT CASE ( SMT_get( prob%H%type ) )
          CASE ( 'NONE', 'ZERO', 'IDENTITY' )
            h_ne = 0
          CASE ( 'SCALED_IDENTITY' )
            h_ne = 1
          CASE ( 'DIAGONAL' )
            h_ne = prob%n
          CASE ( 'DENSE', 'DENSE_BY_ROWS', 'DENSE_BY_COLUMNS' )
            h_ne = ( prob%n * ( prob%n + 1 ) ) / 2
          CASE ( 'SPARSE_BY_ROWS', 'SPARSE_BY_COLUMNS' )
            h_ne = prob%H%ptr( prob%n + 1 ) - 1
          CASE ( 'COORDINATE' )
            h_ne = prob%H%ne
          CASE ( 'LBFGS' )
            h_ne = 0
          END SELECT
        END IF

        IF ( printi ) WRITE( control%out,                                      &
               "( /, A, ' problem dimensions before preprocessing: ', /,  A,   &
     &         ' n = ', I8, ' m = ', I8, ' a_ne = ', I8, ' h_ne = ', I8 )" )   &
               prefix, prefix, prob%n, prob%m, a_ne, h_ne

        CALL QPP_initialize( data%QPP_map_dqp, data%QPP_control )
        data%QPP_control%infinity = control%infinity
        data%QPP_control%treat_zero_bounds_as_general =                        &
          control%treat_zero_bounds_as_general

        CALL CPU_TIME( time_record ) ; CALL CLOCK_time( clock_record )
        CALL QPP_reorder( data%QPP_map_dqp, data%QPP_control,                  &
                          data%QPP_inform, data%dims_dqp, prob,                &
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
          CALL QPP_terminate( data%QPP_map_dqp, data%QPP_control,              &
                              data%QPP_inform )
          GO TO 800
        END IF

!  record array lengths

        SELECT CASE ( SMT_get( prob%A%type ) )
        CASE ( 'DENSE', 'DENSE_BY_ROWS', 'DENSE_BY_COLUMNS' )
          a_ne = prob%m * prob%n
        CASE ( 'SPARSE_BY_ROWS' )
          a_ne = prob%A%ptr( prob%m + 1 ) - 1
        CASE ( 'SPARSE_BY_COLUMNS' )
          a_ne = prob%A%ptr( prob%n + 1 ) - 1
        CASE ( 'COORDINATE' )
          a_ne = prob%A%ne
        END SELECT

        IF ( prob%Hessian_kind < 0 ) THEN
          SELECT CASE ( SMT_get( prob%H%type ) )
          CASE ( 'NONE', 'ZERO', 'IDENTITY' )
            h_ne = 0
          CASE ( 'SCALED_IDENTITY' )
            h_ne = 1
          CASE ( 'DIAGONAL' )
            h_ne = prob%n
          CASE ( 'DENSE', 'DENSE_BY_ROWS', 'DENSE_BY_COLUMNS' )
            h_ne = ( prob%n * ( prob%n + 1 ) ) / 2
          CASE ( 'SPARSE_BY_ROWS', 'SPARSE_BY_COLUMNS' )
            h_ne = prob%H%ptr( prob%n + 1 ) - 1
          CASE ( 'COORDINATE' )
            h_ne = prob%H%ne
          CASE ( 'LBFGS' )
            h_ne = 0
          END SELECT
        END IF

        IF ( printi ) WRITE( control%out,                                      &
               "(  A, ' problem dimensions after preprocessing: ', /,  A,      &
     &         ' n = ', I8, ' m = ', I8, ' a_ne = ', I8, ' h_ne = ', I8 )" )   &
               prefix, prefix, prob%n, prob%m, a_ne, h_ne

        prob%new_problem_structure = .FALSE.
        data%trans = 1

!  preprocss the problem using the existing maps

      ELSE
        IF ( data%trans == 0 ) THEN
          CALL CPU_TIME( time_record ) ; CALL CLOCK_time( clock_record )
          CALL QPP_apply( data%QPP_map_dqp, data%QPP_inform,                   &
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
            CALL QPP_terminate( data%QPP_map_dqp, data%QPP_control,            &
                                data%QPP_inform)
            GO TO 800
          END IF
        END IF
        data%trans = data%trans + 1
      END IF

!  the statuses found by CQP refer to the original order of the variables
!  and constraints, but DQP uses the order of the problem just preprocessed.
!  Permute them to match; they are permuted back when the problem is
!  restored to its original form on exit

      IF ( data%trans == 1 ) THEN
        CALL SORT_inplace_permute( data%QPP_map_dqp%m, data%QPP_map_dqp%c_map, &
                                   IX = data%C_stat( : data%QPP_map_dqp%m ) )
        CALL SORT_inplace_permute( data%QPP_map_dqp%n, data%QPP_map_dqp%x_map, &
                                   IX = data%X_stat( : data%QPP_map_dqp%n ) )
      END IF

!write(6,*) ' n_active, m_active ',  &
!  COUNT( data%X_stat( : prob%n ) /= 0 ), COUNT( data%C_stat( : prob%m ) /= 0 )

!  =============================
!  Refine the solution using DQP
!  =============================

!  ----------------
!  set up workspace
!  ----------------

!  N.B. to save on storage, arrays used for CQP will be reused (and re-allocated
!  if necessary) for DQP. The exact mapping for data% is as follows:

!  CQP           DQP     CQP            DQP             CQP          DQP
!  ---           ---     ---            ---             ---          ---
!  GRAD_L    <-  G       DY_u_zh    <-  GY_u            SCALE_C  <-  VT
!  DIST_X_l  <-  ZC_l    DZ_l_zh    <-  GZ_l            DX_zh    <-  SOL
!  DIST_X_u  <-  ZC_u    DZ_u_zh    <-  GZ_u            DY_zh    <-  RES
!  DIST_C_l  <-  YC_l    C          <-  VECTOR          A_s      <-  GV
!  DIST_C_u  <-  YC_u    BARRIER_X  <-  BREAK_points    Y_last   <-  PV
!  DY_l_zh   <-  GY_l    BARRIER_C  <-  V0              Z_last   <-  DV

      IF ( prob%Hessian_kind >= 1 ) THEN
        composite_g = prob%target_kind /= 0
      ELSE
        composite_g = prob%gradient_kind == 0 .OR. prob%gradient_kind == 1
      END IF

      IF ( data%is_lp ) THEN
        diagonal_h = .TRUE. ; identity_h = .FALSE. ; scaled_identity_h = .TRUE.
      ELSE
        diagonal_h = .TRUE. ; identity_h = .TRUE.
        scaled_identity_h = SMT_get( prob%H%type ) == 'SCALED_IDENTITY'
        IF ( prob%Hessian_kind < 0 ) THEN
          n_ones = 0
H_loop: DO i = 1, prob%n
            DO l = prob%H%ptr( i ), prob%H%ptr( i + 1 ) - 1
              j = prob%H%col( l )
              IF ( i /= j .AND. prob%H%val( l ) /= zero ) THEN
                diagonal_h = .FALSE. ; EXIT H_loop
              END IF
              IF ( i == j ) THEN
                IF ( prob%H%val( l ) == one ) THEN
                  n_ones = n_ones + 1
                ELSE
                  identity_h = .FALSE.
                END IF
              END IF
            END DO
          END DO H_loop

!  H is the identity only if each of its diagonal entries is present

          IF ( n_ones < prob%n ) identity_h = .FALSE.
        END IF
      END IF

      CALL DQP_workspace( prob%m, prob%n, data%dims_dqp, prob%A, prob%H,       &
                          composite_g, diagonal_h, identity_h,                 &
                          scaled_identity_h, nv, lbd,                          &
                          data%C_status, data%NZ_p, data%IUSED, data%INDEX_r,  &
                          data%INDEX_w, data%X_status, data%V_status,          &
                          data%X_status_old, data%C_status_old, data%C_active, &
                          data%X_active, data%CHANGES, data%ACTIVE_list,       &
                          data%ACTIVE_status, data%DX_zh, data%RHS,            &
                          data%DY_zh, data%H_s, data%Y_l, data%Y_u, data%Z_l,  &
                          data%Z_u, data%C, data%BARRIER_X, data%DIST_C_l,     &
                          data%DIST_C_u, data%DIST_X_l, data%DIST_X_u,         &
                          data%DY_l_zh, data%DY_u_zh, data%DZ_l_zh,            &
                          data%DZ_u_zh, data%BARRIER_C, data%SCALE_C,          &
                          data%A_s, data%GRAD_L, data%Y_last, data%HPV,        &
                          data%Z_last, data%V_bnd,                             &
                          data%H_sbls, data%A_sbls, data%SCU_mat,              &
                          DQP_control, inform%DQP_inform )

!  assign DQP control parameters

      IF ( data%is_lp ) THEN
        DQP_control = control%DLP_control
      ELSE
        DQP_control = control%DQP_control
      END IF
      CALL CPU_TIME( time_now ) ; time_record = time_now - time_start
      IF ( control%cpu_time_limit >= zero ) THEN
        IF ( DQP_control%cpu_time_limit < zero ) THEN
          DQP_control%cpu_time_limit =                                         &
            control%cpu_time_limit - REAL( time_record, rp_ )
        ELSE
          DQP_control%cpu_time_limit = MIN( DQP_control%cpu_time_limit,        &
            control%cpu_time_limit ) - REAL( time_record, rp_ )
        END IF
      END IF
      CALL CLOCK_time( clock_now ) ; clock_record = clock_now - clock_start
      IF ( control%clock_time_limit >= zero ) THEN
        IF ( DQP_control%clock_time_limit < zero ) THEN
          DQP_control%clock_time_limit = control%clock_time_limit - clock_record
        ELSE
          DQP_control%clock_time_limit = MIN( DQP_control%clock_time_limit,    &
                control%clock_time_limit ) - clock_record
        END IF
      END IF

!  ensure that the relative decrease in the criticality measures are
!  relative to the initial values from CQP not DQP

!     DQP_control%stop_abs_p = MAX( DQP_control%stop_abs_p,                    &
!       DQP_control%stop_rel_p * inform%CQP_inform%init_primal_infeasibility )
!     DQP_control%stop_abs_d = MAX( DQP_control%stop_abs_d,                    &
!        DQP_control%stop_rel_d * inform%CQP_inform%init_dual_infeasibility )
!     DQP_control%stop_abs_c = MAX( DQP_control%stop_abs_c,                    &
!       DQP_control%stop_rel_d * inform%CQP_inform%init_complementary_slackness)
!     DQP_control%stop_abs_p = MAX( DQP_control%stop_abs_p,                    &
!       half * inform%CQP_inform%primal_infeasibility )
!     DQP_control%stop_abs_d = MAX( DQP_control%stop_abs_d,                    &
!       half * inform%CQP_inform%dual_infeasibility )
!     DQP_control%stop_abs_c = MAX( DQP_control%stop_abs_c,                    &
!        half * inform%CQP_inform%complementary_slackness )

!  overwrite DQP stopping tolerances if required

      IF ( DQP_control%stop_abs_p < zero )                                     &
        DQP_control%stop_abs_p = half * inform%CQP_inform%primal_infeasibility
      IF ( DQP_control%stop_rel_p < zero )                                     &
        DQP_control%stop_rel_p = control%stop_rel_p
      IF ( DQP_control%stop_abs_d < zero )                                     &
        DQP_control%stop_abs_d = half * inform%CQP_inform%dual_infeasibility
      IF ( DQP_control%stop_rel_d < zero )                                     &
        DQP_control%stop_rel_d = control%stop_rel_d
      IF ( DQP_control%stop_abs_c < zero )                                     &
        DQP_control%stop_abs_c = half *inform%CQP_inform%complementary_slackness
      IF ( DQP_control%stop_rel_c < zero )                                     &
        DQP_control%stop_rel_c = control%stop_rel_c
      dual_starting_point = - 1

!  record the solution found so far, so that it may be restored if the
!  refinement fails (for example, if H is not positive definite)

      ALLOCATE( X_save( prob%n ), Z_save( prob%n ), X_stat_save( prob%n ),     &
                Y_save( prob%m ), C_save( prob%m ), C_stat_save( prob%m ),     &
                STAT = save_status )
      saved = save_status == 0
      IF ( saved ) THEN
        X_save = prob%X( : prob%n ) ; Z_save = prob%Z( : prob%n )
        Y_save = prob%Y( : prob%m ) ; C_save = prob%C( : prob%m )
        X_stat_save = data%X_stat( : prob%n )
        C_stat_save = data%C_stat( : prob%m )
        status_save = inform%status ; obj_save = inform%obj
        pinf_save = inform%primal_infeasibility
        dinf_save = inform%dual_infeasibility
        comp_save = inform%complementary_slackness
        feasible_save = inform%feasible
      END IF

!  solve the problem using a dual projected-gradient method

      CALL CPU_TIME( time_record )  ; CALL CLOCK_time( clock_record )
      time_analyse = inform%DQP_inform%time%analyse
      clock_analyse = inform%DQP_inform%time%clock_analyse
      time_factorize = inform%DQP_inform%time%factorize
      clock_factorize = inform%DQP_inform%time%clock_factorize
      time_solve = inform%DQP_inform%time%solve
      clock_solve = inform%DQP_inform%time%clock_solve

!  the problem is an L1LP. Solve as a perturbed QP

      perturbation_exhausted = .FALSE.
      IF ( data%is_lp ) THEN
        H_val( 1 ) = dqp_control%initial_perturbation
        initial = .TRUE.
        dqp_control%rho = control%rho
        dqp_control%factor_optimal_matrix = .TRUE.

!  loop over a sequence of decreasing perturbations until optimal

        DO
          IF ( printi ) WRITE( control%out, "( /,  A, 2X, 20( '-' ),           &
         &  ' quadratic perturbation = ', ES7.1, 1X, 20( '-' ) )" )            &
                prefix, H_val( 1 )
          IF ( prob%gradient_kind == 0 .OR. prob%gradient_kind == 1 ) THEN
            CALL DQP_solve_main( prob%n, prob%m, data%dims_dqp, prob%A%val,    &
                                 prob%A%col, prob%A%ptr, prob%C_l, prob%C_u,   &
                                 prob%X_l, prob%X_u, prob%X, prob%Y, prob%Z,   &
                                 prob%C, prob%f, prefix, dqp_control,          &
                                 inform%DQP_inform,                            &
                                 - 1_ip_, prob%gradient_kind,                  &
                                 nv, lbd, data%m_ref, dual_starting_point,     &
                                 data%clock_total, data%cpu_total,             &
                                 data%SBLS_data, data%SLS_data,                &
                                 data%SCU_data, data%GLTR_data,                &
                                 data%SLS_control, data% SBLS_control,         &
                                 data%GLTR_control, data%C_status,             &
                                 data%NZ_p, data%IUSED, data%INDEX_r,          &
                                 data%INDEX_w, data%X_status, data%V_status,   &
                                 data%X_status_old, data%C_status_old,         &
                                 data%refactor, data%m_active, data%n_active,  &
                                 data%C_active, data%X_active, data%CHANGES,   &
                                 data%ACTIVE_list, data%ACTIVE_status,         &
                                 data%DX_zh, data%RHS, data%DY_zh, data%H_s,   &
                                 data%Y_l, data%Y_u, data%Z_l, data%Z_u,       &
                                 data%C, data%BARRIER_X, data%DIST_C_l,        &
                                 data%DIST_C_u, data%DIST_X_l, data%DIST_X_u,  &
                                 data%DY_l_zh, data%DY_u_zh, data%DZ_l_zh,     &
                                 data%DZ_u_zh, data%BARRIER_C, data%SCALE_C,   &
                                 data%A_s, data%GRAD_L,                        &
                                 data%Y_last, data%HPV, data%Z_last,           &
                                 data%V_bnd, data%H_sbls, data%A_sbls,         &
                                 data%C_sbls, data%SCU_mat, H_val = H_val,     &
                                 C_stat = data%C_stat, X_stat = data%X_stat,   &
                                 initial = initial )
          ELSE
            CALL DQP_solve_main( prob%n, prob%m, data%dims_dqp, prob%A%val,    &
                                 prob%A%col, prob%A%ptr, prob%C_l, prob%C_u,   &
                                 prob%X_l, prob%X_u, prob%X, prob%Y, prob%Z,   &
                                 prob%C, prob%f, prefix, dqp_control,          &
                                 inform%DQP_inform,                            &
                                 - 1_ip_, prob%gradient_kind,                  &
                                 nv, lbd, data%m_ref, dual_starting_point,     &
                                 data%clock_total, data%cpu_total,             &
                                 data%SBLS_data, data%SLS_data,                &
                                 data%SCU_data, data%GLTR_data,                &
                                 data%SLS_control, data% SBLS_control,         &
                                 data%GLTR_control, data%C_status,             &
                                 data%NZ_p, data%IUSED, data%INDEX_r,          &
                                 data%INDEX_w, data%X_status, data%V_status,   &
                                 data%X_status_old, data%C_status_old,         &
                                 data%refactor, data%m_active, data%n_active,  &
                                 data%C_active, data%X_active, data%CHANGES,   &
                                 data%ACTIVE_list, data%ACTIVE_status,         &
                                 data%DX_zh, data%RHS, data%DY_zh, data%H_s,   &
                                 data%Y_l, data%Y_u, data%Z_l, data%Z_u,       &
                                 data%C, data%BARRIER_X, data%DIST_C_l,        &
                                 data%DIST_C_u, data%DIST_X_l, data%DIST_X_u,  &
                                 data%DY_l_zh, data%DY_u_zh, data%DZ_l_zh,     &
                                 data%DZ_u_zh, data%BARRIER_C, data%SCALE_C,   &
                                 data%A_s, data%GRAD_L,                        &
                                 data%Y_last, data%HPV, data%Z_last,           &
                                 data%V_bnd, data%H_sbls, data%A_sbls,         &
                                 data%C_sbls, data%SCU_mat,                    &
                                 H_val = H_val, G = prob%G,                    &
                                 C_stat = data%C_stat, X_stat = data%X_stat,   &
                                 initial = initial )
          END IF
!write(6,"( A, ( 5ES12.4 ) )" ) ' X ', prob%X
!write(6,"( A, ( 10I4 ) )" ) ' X_stat ', X_stat
!write(6,"( A, ( 10I4 ) )" ) ' C_stat ', C_stat

!  stop if DQP failed, as its solution may then be far from that of the
!  perturbed problem (the refinement is then abandoned)

          IF ( inform%DQP_inform%status /= GALAHAD_ok ) EXIT

!  try to find the solution of the LP directly from that of the perturbed
!  problem (this is not available for an l_1 penalty problem)

          IF ( control%rho == zero ) THEN
            CALL DLP_pounce( prob%n, prob%m, data%dims_dqp, prob%A%val,        &
                             prob%A%col, prob%A%ptr, prob%C_l, prob%C_u,       &
                             prob%X_l, prob%X_u, prob%X, prob%Y, prob%Z,       &
                             prob%C, prob%gradient_kind,                       &
                             data%C_stat( : prob%m ), data%X_stat( : prob%n ), &
                             data%dlp_pounce, dqp_control, inform%DQP_inform,  &
                             pounced,                                          &
                             G = prob%G )
            IF ( inform%DQP_inform%status /= GALAHAD_ok ) EXIT
            IF ( pounced ) THEN
              IF ( printi ) WRITE( control%out, "( /, A, ' pounce successful,',&
             &   ' optimal solution found' )" ) prefix
              IF ( prob%gradient_kind == 0 ) THEN
                inform%DQP_inform%obj = prob%f
              ELSE IF ( prob%gradient_kind == 1 ) THEN
                inform%DQP_inform%obj = prob%f + SUM( prob%X( : prob%n ) )
              ELSE
                inform%DQP_inform%obj = prob%f +                               &
                  DOT_PRODUCT( prob%G( : prob%n ), prob%X( : prob%n ) )
              END IF
              EXIT
            END IF
          END IF

!  reduce the perturbation, and prepare to warm start if the value is above
!  its lower limit

          perturbation = H_val( 1 )
          CALL DLP_next_perturbation( prob%n, prob%m, data%dims_dqp,           &
                                      prob%A%val,                              &
                                      prob%A%col, prob%A%ptr, prob%C_l,        &
                                      prob%C_u, prob%X_l, prob%X_u, prob%X,    &
                                      prob%Y, prob%Z, prob%C, prob%f, prefix,  &
                                      dqp_control, inform%DQP_inform,          &
                                      extrapolation_ok, perturbation,          &
                                      prob%gradient_kind, nv, data%m_ref,      &
                                      data%SBLS_data, data%SCU_data,           &
                                      data%GLTR_data, data% SBLS_control,      &
                                      data%GLTR_control, data%refactor,        &
                                      data%m_active, data%n_active,            &
                                      data%C_active, data%X_active,            &
                                      data%ACTIVE_status,  data%DX_zh,         &
                                      data%RHS, data%DY_zh, data%Y_l,          &
                                      data%Y_u, data%Z_l, data%Z_u, data%C,    &
                                      data%SCALE_C, data%A_s, data%Y_last,     &
                                      data%Z_last, data%A_sbls, data%C_sbls,   &
                                      data%SCU_mat, G = prob%G,                &
                                      C_stat = data%C_stat,                    &
                                      X_stat = data%X_stat )

!  stop if the extrapolation failed (the refinement is then abandoned)

          IF ( inform%DQP_inform%status /= GALAHAD_ok ) EXIT

!  exit if the extrapolation leads to the optimal solution

          IF ( extrapolation_ok ) THEN
            IF ( printi ) WRITE( control%out,                                  &
                 "( /, A, ' Extrapolated solution is optimal' )" ) prefix
            EXIT

!  the extrapolation is infeasible, so reduce the perturbation so the new
!  perturbed problem lies on a different face of the dual fesaible set

          ELSE
            H_val( 1 ) = MIN( H_val( 1 ) * dqp_control%perturbation_reduction, &
                              0.99_rp_ * perturbation )
!           H_val( 1 ) = perturbation * dqp_control%perturbation_reduction

!  don't allow the perturbation to be too small. The solution found is then
!  only that of a perturbed problem, and may be far from that of the LP

            IF ( H_val( 1 ) <= dqp_control%final_perturbation ) THEN
              perturbation_exhausted = .TRUE. ; EXIT
            END IF
            dual_starting_point = 0
            initial = .FALSE.
          END IF
        END DO

!  the problem is an L1QP

      ELSE
        dqp_control%rho = control%rho
        IF ( prob%Hessian_kind == 1 ) THEN
          IF ( prob%target_kind == 0 .OR. prob%target_kind == 1 ) THEN
            IF ( prob%gradient_kind == 0 .OR. prob%gradient_kind == 1 ) THEN
              CALL DQP_solve_main( prob%n, prob%m, data%dims_dqp, prob%A%val,  &
                                   prob%A%col, prob%A%ptr, prob%C_l, prob%C_u, &
                                   prob%X_l, prob%X_u, prob%X, prob%Y, prob%Z, &
                                   prob%C, prob%f, prefix,                     &
                                   DQP_control, inform%DQP_inform,             &
                                   prob%Hessian_kind, prob%gradient_kind,      &
                                   nv, lbd, data%m_ref, dual_starting_point,   &
                                   data%clock_total, data%cpu_total,           &
                                   data%SBLS_data, data%SLS_data,              &
                                   data%SCU_data, data%GLTR_data,              &
                                   data%SLS_control, data% SBLS_control,       &
                                   data%GLTR_control, data%C_status,           &
                                   data%NZ_p, data%IUSED, data%INDEX_r,        &
                                   data%INDEX_w, data%X_status, data%V_status, &
                                   data%X_status_old, data%C_status_old,       &
                                   data%refactor, data%m_active, data%n_active,&
                                   data%C_active, data%X_active, data%CHANGES, &
                                   data%ACTIVE_list, data%ACTIVE_status,       &
                                   data%DX_zh, data%RHS, data%DY_zh, data%H_s, &
                                   data%Y_l, data%Y_u, data%Z_l, data%Z_u,     &
                                   data%C, data%BARRIER_X, data%DIST_C_l,      &
                                   data%DIST_C_u, data%DIST_X_l, data%DIST_X_u,&
                                   data%DY_l_zh, data%DY_u_zh, data%DZ_l_zh,   &
                                   data%DZ_u_zh, data%BARRIER_C, data%SCALE_C, &
                                   data%A_s, data%GRAD_L,                      &
                                   data%Y_last, data%HPV, data%Z_last,         &
                                   data%V_bnd, data%H_sbls, data%A_sbls,       &
                                   data%C_sbls, data%SCU_mat,                  &
                                   target_kind = prob%target_kind,             &
                                   C_stat = data%C_stat, X_Stat = data%X_stat )
            ELSE
              CALL DQP_solve_main( prob%n, prob%m, data%dims_dqp, prob%A%val,  &
                                   prob%A%col, prob%A%ptr, prob%C_l, prob%C_u, &
                                   prob%X_l, prob%X_u, prob%X, prob%Y, prob%Z, &
                                   prob%C, prob%f, prefix,                     &
                                   DQP_control, inform%DQP_inform,             &
                                   prob%Hessian_kind, prob%gradient_kind,      &
                                   nv, lbd, data%m_ref, dual_starting_point,   &
                                   data%clock_total, data%cpu_total,           &
                                   data%SBLS_data, data%SLS_data,              &
                                   data%SCU_data, data%GLTR_data,              &
                                   data%SLS_control, data% SBLS_control,       &
                                   data%GLTR_control, data%C_status,           &
                                   data%NZ_p, data%IUSED, data%INDEX_r,        &
                                   data%INDEX_w, data%X_status, data%V_status, &
                                   data%X_status_old, data%C_status_old,       &
                                   data%refactor, data%m_active, data%n_active,&
                                   data%C_active, data%X_active, data%CHANGES, &
                                   data%ACTIVE_list, data%ACTIVE_status,       &

                                   data%DX_zh, data%RHS, data%DY_zh, data%H_s, &
                                   data%Y_l, data%Y_u, data%Z_l, data%Z_u,     &
                                   data%C, data%BARRIER_X, data%DIST_C_l,      &
                                   data%DIST_C_u, data%DIST_X_l, data%DIST_X_u,&
                                   data%DY_l_zh, data%DY_u_zh, data%DZ_l_zh,   &
                                   data%DZ_u_zh, data%BARRIER_C, data%SCALE_C, &
                                   data%A_s, data%GRAD_L,                      &
                                   data%Y_last, data%HPV, data%Z_last,         &
                                   data%V_bnd, data%H_sbls, data%A_sbls,       &
                                   data%C_sbls, data%SCU_mat,                  &

                                   target_kind = prob%target_kind, G = prob%G, &
                                   C_stat = data%C_stat, X_Stat = data%X_stat )
            END IF
          ELSE
            IF ( prob%gradient_kind == 0 .OR. prob%gradient_kind == 1 ) THEN
              CALL DQP_solve_main( prob%n, prob%m, data%dims_dqp, prob%A%val,  &
                                   prob%A%col, prob%A%ptr, prob%C_l, prob%C_u, &
                                   prob%X_l, prob%X_u, prob%X, prob%Y, prob%Z, &
                                   prob%C, prob%f, prefix,                     &
                                   DQP_control, inform%DQP_inform,             &
                                   prob%Hessian_kind, prob%gradient_kind,      &
                                   nv, lbd, data%m_ref, dual_starting_point,   &
                                   data%clock_total, data%cpu_total,           &
                                   data%SBLS_data, data%SLS_data,              &
                                   data%SCU_data, data%GLTR_data,              &
                                   data%SLS_control, data% SBLS_control,       &
                                   data%GLTR_control, data%C_status,           &
                                   data%NZ_p, data%IUSED, data%INDEX_r,        &
                                   data%INDEX_w, data%X_status, data%V_status, &
                                   data%X_status_old, data%C_status_old,       &
                                   data%refactor, data%m_active, data%n_active,&
                                   data%C_active, data%X_active, data%CHANGES, &
                                   data%ACTIVE_list, data%ACTIVE_status,       &
                                   data%DX_zh, data%RHS, data%DY_zh, data%H_s, &
                                   data%Y_l, data%Y_u, data%Z_l, data%Z_u,     &
                                   data%C, data%BARRIER_X, data%DIST_C_l,      &
                                   data%DIST_C_u, data%DIST_X_l, data%DIST_X_u,&
                                   data%DY_l_zh, data%DY_u_zh, data%DZ_l_zh,   &
                                   data%DZ_u_zh, data%BARRIER_C, data%SCALE_C, &
                                   data%A_s, data%GRAD_L,                      &
                                   data%Y_last, data%HPV, data%Z_last,         &
                                   data%V_bnd, data%H_sbls, data%A_sbls,       &
                                   data%C_sbls, data%SCU_mat,                  &
                                   target_kind = prob%target_kind,             &
                                   X0 = prob%X0,                               &
                                   C_stat = data%C_stat, X_Stat = data%X_stat )
            ELSE
              CALL DQP_solve_main( prob%n, prob%m, data%dims_dqp, prob%A%val,  &
                                   prob%A%col, prob%A%ptr, prob%C_l, prob%C_u, &
                                   prob%X_l, prob%X_u, prob%X, prob%Y, prob%Z, &
                                   prob%C, prob%f, prefix,                     &
                                   DQP_control, inform%DQP_inform,             &
                                   prob%Hessian_kind, prob%gradient_kind,      &
                                   nv, lbd, data%m_ref, dual_starting_point,   &
                                   data%clock_total, data%cpu_total,           &
                                   data%SBLS_data, data%SLS_data,              &
                                   data%SCU_data, data%GLTR_data,              &
                                   data%SLS_control, data% SBLS_control,       &
                                   data%GLTR_control, data%C_status,           &
                                   data%NZ_p, data%IUSED, data%INDEX_r,        &
                                   data%INDEX_w, data%X_status, data%V_status, &
                                   data%X_status_old, data%C_status_old,       &
                                   data%refactor, data%m_active, data%n_active,&
                                   data%C_active, data%X_active, data%CHANGES, &
                                   data%ACTIVE_list, data%ACTIVE_status,       &
                                   data%DX_zh, data%RHS, data%DY_zh, data%H_s, &
                                   data%Y_l, data%Y_u, data%Z_l, data%Z_u,     &
                                   data%C, data%BARRIER_X, data%DIST_C_l,      &
                                   data%DIST_C_u, data%DIST_X_l, data%DIST_X_u,&
                                   data%DY_l_zh, data%DY_u_zh, data%DZ_l_zh,   &
                                   data%DZ_u_zh, data%BARRIER_C, data%SCALE_C, &
                                   data%A_s, data%GRAD_L,                      &
                                   data%Y_last, data%HPV, data%Z_last,         &
                                   data%V_bnd, data%H_sbls, data%A_sbls,       &
                                   data%C_sbls, data%SCU_mat,                  &
                                   target_kind = prob%target_kind,             &
                                   X0 = prob%X0, G = prob%G,                   &
                                   C_stat = data%C_stat, X_Stat = data%X_stat )
            END IF
          END IF
        ELSE IF ( prob%Hessian_kind == 2 ) THEN
          IF ( prob%target_kind == 0 .OR. prob%target_kind == 1 ) THEN
            IF ( prob%gradient_kind == 0 .OR. prob%gradient_kind == 1 ) THEN
              CALL DQP_solve_main( prob%n, prob%m, data%dims_dqp, prob%A%val,  &
                                   prob%A%col, prob%A%ptr, prob%C_l, prob%C_u, &
                                   prob%X_l, prob%X_u, prob%X, prob%Y, prob%Z, &
                                   prob%C, prob%f, prefix,                     &
                                   DQP_control, inform%DQP_inform,             &
                                   prob%Hessian_kind, prob%gradient_kind,      &
                                   nv, lbd, data%m_ref, dual_starting_point,   &
                                   data%clock_total, data%cpu_total,           &
                                   data%SBLS_data, data%SLS_data,              &
                                   data%SCU_data, data%GLTR_data,              &
                                   data%SLS_control, data% SBLS_control,       &
                                   data%GLTR_control, data%C_status,           &
                                   data%NZ_p, data%IUSED, data%INDEX_r,        &
                                   data%INDEX_w, data%X_status, data%V_status, &
                                   data%X_status_old, data%C_status_old,       &
                                   data%refactor, data%m_active, data%n_active,&
                                   data%C_active, data%X_active, data%CHANGES, &
                                   data%ACTIVE_list, data%ACTIVE_status,       &
                                   data%DX_zh, data%RHS, data%DY_zh, data%H_s, &
                                   data%Y_l, data%Y_u, data%Z_l, data%Z_u,     &
                                   data%C, data%BARRIER_X, data%DIST_C_l,      &
                                   data%DIST_C_u, data%DIST_X_l, data%DIST_X_u,&
                                   data%DY_l_zh, data%DY_u_zh, data%DZ_l_zh,   &
                                   data%DZ_u_zh, data%BARRIER_C, data%SCALE_C, &
                                   data%A_s, data%GRAD_L,                      &
                                   data%Y_last, data%HPV, data%Z_last,         &
                                   data%V_bnd, data%H_sbls, data%A_sbls,       &
                                   data%C_sbls, data%SCU_mat,                  &
                                   target_kind = prob%target_kind,             &
                                   WEIGHT = prob%WEIGHT,                       &
                                   C_stat = data%C_stat, X_Stat = data%X_stat )
            ELSE
              CALL DQP_solve_main( prob%n, prob%m, data%dims_dqp, prob%A%val,  &
                                   prob%A%col, prob%A%ptr, prob%C_l, prob%C_u, &
                                   prob%X_l, prob%X_u, prob%X, prob%Y, prob%Z, &
                                   prob%C, prob%f, prefix,                     &
                                   DQP_control, inform%DQP_inform,             &
                                   prob%Hessian_kind, prob%gradient_kind,      &
                                   nv, lbd, data%m_ref, dual_starting_point,   &
                                   data%clock_total, data%cpu_total,           &
                                   data%SBLS_data, data%SLS_data,              &
                                   data%SCU_data, data%GLTR_data,              &
                                   data%SLS_control, data% SBLS_control,       &
                                   data%GLTR_control, data%C_status,           &
                                   data%NZ_p, data%IUSED, data%INDEX_r,        &
                                   data%INDEX_w, data%X_status, data%V_status, &
                                   data%X_status_old, data%C_status_old,       &
                                   data%refactor, data%m_active, data%n_active,&
                                   data%C_active, data%X_active, data%CHANGES, &
                                   data%ACTIVE_list, data%ACTIVE_status,       &
                                   data%DX_zh, data%RHS, data%DY_zh, data%H_s, &
                                   data%Y_l, data%Y_u, data%Z_l, data%Z_u,     &
                                   data%C, data%BARRIER_X, data%DIST_C_l,      &
                                   data%DIST_C_u, data%DIST_X_l, data%DIST_X_u,&
                                   data%DY_l_zh, data%DY_u_zh, data%DZ_l_zh,   &
                                   data%DZ_u_zh, data%BARRIER_C, data%SCALE_C, &
                                   data%A_s, data%GRAD_L,                      &
                                   data%Y_last, data%HPV, data%Z_last,         &
                                   data%V_bnd, data%H_sbls, data%A_sbls,       &
                                   data%C_sbls, data%SCU_mat,                  &
                                   target_kind = prob%target_kind,             &
                                   WEIGHT = prob%WEIGHT, G = prob%G,           &
                                   C_stat = data%C_stat, X_Stat = data%X_stat )
            END IF
          ELSE
            IF ( prob%gradient_kind == 0 .OR. prob%gradient_kind == 1 ) THEN
              CALL DQP_solve_main( prob%n, prob%m, data%dims_dqp, prob%A%val,  &
                                   prob%A%col, prob%A%ptr, prob%C_l, prob%C_u, &
                                   prob%X_l, prob%X_u, prob%X, prob%Y, prob%Z, &
                                   prob%C, prob%f, prefix,                     &
                                   DQP_control, inform%DQP_inform,             &
                                   prob%Hessian_kind, prob%gradient_kind,      &
                                   nv, lbd, data%m_ref, dual_starting_point,   &
                                   data%clock_total, data%cpu_total,           &
                                   data%SBLS_data, data%SLS_data,              &
                                   data%SCU_data, data%GLTR_data,              &
                                   data%SLS_control, data% SBLS_control,       &
                                   data%GLTR_control, data%C_status,           &
                                   data%NZ_p, data%IUSED, data%INDEX_r,        &
                                   data%INDEX_w, data%X_status, data%V_status, &
                                   data%X_status_old, data%C_status_old,       &
                                   data%refactor, data%m_active, data%n_active,&
                                   data%C_active, data%X_active, data%CHANGES, &
                                   data%ACTIVE_list, data%ACTIVE_status,       &
                                   data%DX_zh, data%RHS, data%DY_zh, data%H_s, &
                                   data%Y_l, data%Y_u, data%Z_l, data%Z_u,     &
                                   data%C, data%BARRIER_X, data%DIST_C_l,      &
                                   data%DIST_C_u, data%DIST_X_l, data%DIST_X_u,&
                                   data%DY_l_zh, data%DY_u_zh, data%DZ_l_zh,   &
                                   data%DZ_u_zh, data%BARRIER_C, data%SCALE_C, &
                                   data%A_s, data%GRAD_L,                      &
                                   data%Y_last, data%HPV, data%Z_last,         &
                                   data%V_bnd, data%H_sbls, data%A_sbls,       &
                                   data%C_sbls, data%SCU_mat,                  &
                                   target_kind = prob%target_kind,             &
                                   WEIGHT = prob%WEIGHT, X0 = prob%X0,         &
                                   C_stat = data%C_stat, X_Stat = data%X_stat )
            ELSE
              CALL DQP_solve_main( prob%n, prob%m, data%dims_dqp, prob%A%val,  &
                                   prob%A%col, prob%A%ptr, prob%C_l, prob%C_u, &
                                   prob%X_l, prob%X_u, prob%X, prob%Y, prob%Z, &
                                   prob%C, prob%f, prefix,                     &
                                   DQP_control, inform%DQP_inform,             &
                                   prob%Hessian_kind, prob%gradient_kind,      &
                                   nv, lbd, data%m_ref, dual_starting_point,   &
                                   data%clock_total, data%cpu_total,           &
                                   data%SBLS_data, data%SLS_data,              &
                                   data%SCU_data, data%GLTR_data,              &
                                   data%SLS_control, data% SBLS_control,       &
                                   data%GLTR_control, data%C_status,           &
                                   data%NZ_p, data%IUSED, data%INDEX_r,        &
                                   data%INDEX_w, data%X_status, data%V_status, &
                                   data%X_status_old, data%C_status_old,       &
                                   data%refactor, data%m_active, data%n_active,&
                                   data%C_active, data%X_active, data%CHANGES, &
                                   data%ACTIVE_list, data%ACTIVE_status,       &
                                   data%DX_zh, data%RHS, data%DY_zh, data%H_s, &
                                   data%Y_l, data%Y_u, data%Z_l, data%Z_u,     &
                                   data%C, data%BARRIER_X, data%DIST_C_l,      &
                                   data%DIST_C_u, data%DIST_X_l, data%DIST_X_u,&
                                   data%DY_l_zh, data%DY_u_zh, data%DZ_l_zh,   &
                                   data%DZ_u_zh, data%BARRIER_C, data%SCALE_C, &
                                   data%A_s, data%GRAD_L,                      &
                                   data%Y_last, data%HPV, data%Z_last,         &
                                   data%V_bnd, data%H_sbls, data%A_sbls,       &
                                   data%C_sbls, data%SCU_mat,                  &
                                   target_kind = prob%target_kind,             &
                                   WEIGHT = prob%WEIGHT, X0 = prob%X0,         &
                                   G = prob%G,                                 &
                                   C_stat = data%C_stat, X_Stat = data%X_stat )
            END IF
          END IF
        ELSE IF ( prob%Hessian_kind /= 0 ) THEN
          IF ( prob%gradient_kind == 0 .OR. prob%gradient_kind == 1 ) THEN
            CALL DQP_solve_main( prob%n, prob%m, data%dims_dqp, prob%A%val,    &
                                 prob%A%col, prob%A%ptr, prob%C_l, prob%C_u,   &
                                 prob%X_l, prob%X_u, prob%X, prob%Y, prob%Z,   &
                                 prob%C, prob%f, prefix,                       &
                                 DQP_control, inform%DQP_inform,               &
                                 prob%Hessian_kind, prob%gradient_kind,        &
                                 nv, lbd, data%m_ref, dual_starting_point,     &
                                 data%clock_total, data%cpu_total,             &
                                 data%SBLS_data, data%SLS_data,                &
                                 data%SCU_data, data%GLTR_data,                &
                                 data%SLS_control, data% SBLS_control,         &
                                 data%GLTR_control, data%C_status,             &
                                 data%NZ_p, data%IUSED, data%INDEX_r,          &
                                 data%INDEX_w, data%X_status, data%V_status,   &
                                 data%X_status_old, data%C_status_old,         &
                                 data%refactor, data%m_active, data%n_active,  &
                                 data%C_active, data%X_active, data%CHANGES,   &
                                 data%ACTIVE_list, data%ACTIVE_status,         &
                                 data%DX_zh, data%RHS, data%DY_zh, data%H_s,   &
                                 data%Y_l, data%Y_u, data%Z_l, data%Z_u,       &
                                 data%C, data%BARRIER_X, data%DIST_C_l,        &
                                 data%DIST_C_u, data%DIST_X_l, data%DIST_X_u,  &
                                 data%DY_l_zh, data%DY_u_zh, data%DZ_l_zh,     &
                                 data%DZ_u_zh, data%BARRIER_C, data%SCALE_C,   &
                                 data%A_s, data%GRAD_L,                        &
                                 data%Y_last, data%HPV, data%Z_last,           &
                                 data%V_bnd, data%H_sbls, data%A_sbls,         &
                                 data%C_sbls, data%SCU_mat,                    &
                                 H_val = prob%H%val, H_col = prob%H%col,       &
                                 H_ptr = prob%H%ptr,                           &
                                 C_stat = data%C_stat, X_Stat = data%X_stat )
          ELSE
            CALL DQP_solve_main( prob%n, prob%m, data%dims_dqp, prob%A%val,    &
                                 prob%A%col, prob%A%ptr, prob%C_l, prob%C_u,   &
                                 prob%X_l, prob%X_u, prob%X, prob%Y, prob%Z,   &
                                 prob%C, prob%f, prefix,                       &
                                 DQP_control, inform%DQP_inform,               &
                                 prob%Hessian_kind, prob%gradient_kind,        &
                                 nv, lbd, data%m_ref, dual_starting_point,     &
                                 data%clock_total, data%cpu_total,             &
                                 data%SBLS_data, data%SLS_data,                &
                                 data%SCU_data, data%GLTR_data,                &
                                 data%SLS_control, data% SBLS_control,         &
                                 data%GLTR_control, data%C_status,             &
                                 data%NZ_p, data%IUSED, data%INDEX_r,          &
                                 data%INDEX_w, data%X_status, data%V_status,   &
                                 data%X_status_old, data%C_status_old,         &
                                 data%refactor, data%m_active, data%n_active,  &
                                 data%C_active, data%X_active, data%CHANGES,   &
                                 data%ACTIVE_list, data%ACTIVE_status,         &
                                 data%DX_zh, data%RHS, data%DY_zh, data%H_s,   &
                                 data%Y_l, data%Y_u, data%Z_l, data%Z_u,       &
                                 data%C, data%BARRIER_X, data%DIST_C_l,        &
                                 data%DIST_C_u, data%DIST_X_l, data%DIST_X_u,  &
                                 data%DY_l_zh, data%DY_u_zh, data%DZ_l_zh,     &
                                 data%DZ_u_zh, data%BARRIER_C, data%SCALE_C,   &
                                 data%A_s, data%GRAD_L,                        &
                                 data%Y_last, data%HPV, data%Z_last,           &
                                 data%V_bnd, data%H_sbls, data%A_sbls,         &
                                 data%C_sbls, data%SCU_mat,                    &
                                 H_val = prob%H%val, H_col = prob%H%col,       &
                                 H_ptr = prob%H%ptr, G = prob%G,               &
                                 C_stat = data%C_stat, X_Stat = data%X_stat )
          END IF
        END IF
      END IF

      CALL CPU_TIME( time_now ) ; CALL CLOCK_time( clock_now )
      inform%DQP_inform%time%total = REAL( time_now - time_record, rp_ )
      inform%DQP_inform%time%clock_total = clock_now - clock_record

!  record output statistics. If the perturbations were exhausted before an
!  extrapolated solution of the LP was found, the refinement has failed

      inform%status = inform%DQP_inform%status
      IF ( perturbation_exhausted .AND. inform%status == GALAHAD_ok ) THEN
        inform%status = GALAHAD_error_tiny_step
        IF ( printi ) WRITE( control%out, "( /, A, ' the quadratic',           &
       &  ' perturbation reached its lower limit without an optimal',          &
       &  ' extrapolation' )" ) prefix
      END IF
      inform%alloc_status = inform%DQP_inform%alloc_status
      inform%bad_alloc = inform%DQP_inform%bad_alloc
      inform%factorization_status = inform%DQP_inform%factorization_status
      inform%factorization_integer = MAX( inform%factorization_integer,        &
        inform%DQP_inform%factorization_integer )
      inform%factorization_real = MAX( inform%factorization_real,              &
        inform%DQP_inform%factorization_real )
      inform%obj = inform%DQP_inform%obj
      inform%primal_infeasibility = inform%DQP_inform%primal_infeasibility
      inform%dual_infeasibility = inform%DQP_inform%dual_infeasibility
      inform%complementary_slackness = inform%DQP_inform%complementary_slackness
      inform%feasible = inform%DQP_inform%feasible
      inform%time%analyse = inform%time%analyse +                              &
        inform%DQP_inform%time%analyse - time_analyse
      inform%time%factorize = inform%time%factorize +                          &
         inform%DQP_inform%time%factorize - time_factorize
      inform%time%solve = inform%time%solve +                                  &
         inform%DQP_inform%time%solve - time_solve
      inform%time%clock_analyse = inform%time%clock_analyse +                  &
        inform%DQP_inform%time%clock_analyse - clock_analyse
      inform%time%clock_factorize = inform%time%clock_factorize +              &
         inform%DQP_inform%time%clock_factorize - clock_factorize
      inform%time%clock_solve = inform%time%clock_solve +                      &
         inform%DQP_inform%time%clock_solve - clock_solve
      IF ( printi ) WRITE( control%out,                                        &
        "( /, A, ' on exit from DQP, status = ', I0 )" ) prefix, inform%status

!  if the refinement failed, restore the solution found before it

      IF ( saved ) THEN
        IF ( inform%status /= GALAHAD_ok ) THEN
          prob%X( : prob%n ) = X_save ; prob%Z( : prob%n ) = Z_save
          prob%Y( : prob%m ) = Y_save ; prob%C( : prob%m ) = C_save
          data%X_stat( : prob%n ) = X_stat_save
          data%C_stat( : prob%m ) = C_stat_save
          inform%status = status_save ; inform%obj = obj_save
          inform%primal_infeasibility = pinf_save
          inform%dual_infeasibility = dinf_save
          inform%complementary_slackness = comp_save
          inform%feasible = feasible_save

!  the retained solution is that of the perturbed problem solved by CQP,
!  and so is less accurate than the refined one would have been

          IF ( inform%status == GALAHAD_ok )                                   &
            inform%status = GALAHAD_warning_inaccurate_solution
          IF ( printi ) WRITE( control%out, "( A, ' refinement failed, so',    &
         &  ' the less accurate solution found before it is retained' )" )     &
            prefix
        END IF
        DEALLOCATE( X_save, Z_save, X_stat_save, Y_save, C_save, C_stat_save, &
                    STAT = save_status )
      END IF

      IF ( inform%status == GALAHAD_ok ) THEN
!write(6,*) ' n_active, m_active ',  &
!  COUNT( data%X_stat( : prob%n ) /= 0 ), COUNT( data%C_stat( : prob%m ) /= 0 )
         IF ( printa ) THEN
          WRITE( control%out, "( A, ' After DLP/DQP:`' )" ) prefix
          WRITE( control%out, "( /, A, '      i       X_l             X   ',   &
         &   '          X_u            Z        st' )" ) prefix
          DO i = 1, prob%n
            WRITE( control%out, "( A, I7, 4ES15.7, I3 )" ) prefix, i,          &
            prob%X_l( i ), prob%X( i ), prob%X_u( i ), prob%Z( i ),            &
            data%X_stat( i )
          END DO

          IF ( prob%m > 0 ) THEN
            WRITE( control%out, "( /, A, '      i       C_l             C ',   &
           &   '            C_u            Y        st' )" ) prefix
            DO i = 1, prob%m
              WRITE( control%out, "( A, I7, 4ES15.7, I3 )" ) prefix, i,        &
                prob%C_l( i ), prob%C( i ), prob%C_u( i ), prob%Y( i ),        &
                data%C_stat( i )
            END DO
          END IF
        END IF
      END IF

!  restore the problem to its original form from the version preprocessed
!  for DQP. This is skipped by the jumps to label 600, which are taken when
!  DQP has not been used, so that the problem has not been preprocessed

      data%trans = data%trans - 1
      IF ( data%trans == 0 ) THEN
!       data%IW( : prob%n + 1 ) = 0
        CALL CPU_TIME( time_record ) ; CALL CLOCK_time( clock_record )
        data%C_stat( prob%m + 1 : data%QPP_map_dqp%m ) = 0
        CALL SORT_inverse_permute( data%QPP_map_dqp%m, data%QPP_map_dqp%c_map, &
                                   IX = data%C_stat( : data%QPP_map_dqp%m ) )
        data%X_stat( prob%n + 1 : data%QPP_map_dqp%n ) = - 1
        CALL SORT_inverse_permute( data%QPP_map_dqp%n, data%QPP_map_dqp%x_map, &
                                   IX = data%X_stat( : data%QPP_map_dqp%n ) )

!  full restore

        IF ( control%restore_problem >= 2 ) THEN
          CALL QPP_restore( data%QPP_map_dqp, data%QPP_inform, prob,           &
                            get_all = .TRUE. )

!  restore vectors and scalars

        ELSE IF ( control%restore_problem == 1 ) THEN
          CALL QPP_restore( data%QPP_map_dqp, data%QPP_inform, prob,           &
                            get_f = .TRUE., get_g = .TRUE.,                    &
                            get_x = .TRUE., get_x_bounds = .TRUE.,             &
                            get_y = .TRUE., get_z = .TRUE.,                    &
                            get_c = .TRUE., get_c_bounds = .TRUE. )

!  recover solution

        ELSE
          CALL QPP_restore( data%QPP_map_dqp, data%QPP_inform, prob,           &
                            get_x = .TRUE., get_y = .TRUE.,                    &
                            get_z = .TRUE., get_c = .TRUE. )
        END IF

        CALL CPU_TIME( time_now ) ; CALL CLOCK_time( clock_now )
        inform%time%preprocess =                                               &
          inform%time%preprocess + REAL( time_now - time_record, rp_ )
        inform%time%clock_preprocess =                                         &
          inform%time%clock_preprocess + clock_now - clock_record
        prob%new_problem_structure = data%new_problem_structure_dqp
        data%save_structure_dqp = .TRUE.
      END IF

!  if required, record the variable and constraint status

  600 CONTINUE

      IF ( stat_required ) THEN
        X_stat( : prob%n ) = data%X_stat( : prob%n )
        C_stat( : prob%m ) = data%C_stat( : prob%m )
      END IF

!  compute total time

  800 CONTINUE
      prob%new_problem_structure = new_structure_on_entry
      CALL L1QP_restore_hessian( )
      CALL CPU_time( time_now ) ; CALL CLOCK_time( clock_now )
      inform%time%total = inform%time%total + REAL( time_now - time_start, rp_ )
      inform%time%clock_total =                                                &
        inform%time%clock_total + clock_now - clock_start

      IF ( printi ) WRITE( control%out,                                        &
     "( /, A, 3X, ' =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=',    &
    &             '-=-=-=-=-=-=-=',                                            &
    &   /, A, 3X, ' =                          L1QP total time           ',    &
    &             '             =',                                            &
    &   /, A, 3X, ' =', 24X, 0P, F12.2, 29x, '='                               &
    &   /, A, 3X, ' =    preprocess    analyse    factorize     solve    ',    &
    &             ' crossover   =',                                            &
    &   /, A, 3X, ' =', 5F12.2, 5x, '=',                                       &
    &   /, A, 3X, ' =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=',    &
    &             '-=-=-=-=-=-=-=') ")                                         &
        prefix, prefix, prefix, inform%time%clock_total, prefix, prefix,       &
        inform%time%clock_preprocess, inform%time%clock_analyse,               &
        inform%time%clock_factorize, inform%time%clock_solve,                  &
        inform%CRO_inform%time%clock_total - cro_clock_matrix, prefix

      IF ( control%out > 0 .AND. control%print_level >= 5 )                    &
        WRITE( control%out, "( A, ' leaving L1QP_solve ' )" ) prefix
      RETURN

!  allocation error

  900 CONTINUE
      prob%new_problem_structure = new_structure_on_entry
      CALL L1QP_restore_hessian( )
      inform%status = GALAHAD_error_allocate
      CALL CPU_TIME( time_now ) ; CALL CLOCK_time( clock_now )
      inform%time%total = inform%time%total + REAL( time_now - time_start, rp_ )
      inform%time%clock_total =                                                &
        inform%time%clock_total + clock_now - clock_start
      IF ( printi ) WRITE( control%out,                                        &
        "( A, ' ** Message from -L1QP_solve-', /,  A,                          &
       &      ' Allocation error, for ', A, /, A, ' status = ', I0 ) " )       &
        prefix, prefix, inform%bad_alloc, inform%alloc_status

      IF ( control%out > 0 .AND. control%print_level >= 5 )                    &
        WRITE( control%out, "( A, ' leaving L1QP_solve ' )" ) prefix
      RETURN

!  non-executable statements

 2010 FORMAT( ' ', /, A, '    ** Error return ', I0, ' from L1QP ' )

      RETURN

!  internal procedure

      CONTAINS

!-*-*-   L 1 Q P _ r e s t o r e _ h e s s i a n   S U B R O U T I N E   -*-*-

        SUBROUTINE L1QP_restore_hessian( )

!  restore the user's (zero) Hessian, if it was replaced by the perturbation
!  used when refining the solution of an LP

        INTEGER ( KIND = ip_ ) :: smt_status

        IF ( .NOT. h_replaced ) RETURN
        prob%Hessian_kind = hessian_kind_save ; prob%H%ne = h_ne_save
        IF ( LEN_TRIM( h_type_save ) > 0 ) THEN
          CALL SMT_put( prob%H%type, TRIM( h_type_save ), smt_status )
        ELSE IF ( ALLOCATED( prob%H%type ) ) THEN
          DEALLOCATE( prob%H%type, STAT = smt_status )
        END IF
        IF ( ALLOCATED( prob%H%val ) )                                         &
          DEALLOCATE( prob%H%val, STAT = smt_status )
        IF ( h_val_allocated ) THEN
          CALL MOVE_ALLOC( H_val_save, prob%H%val )
        END IF
        h_replaced = .FALSE.
        RETURN

!  End of subroutine L1QP_restore_hessian

        END SUBROUTINE L1QP_restore_hessian

!  End of L1QP_solve

      END SUBROUTINE L1QP_solve

!-*-*-*-*-*-   L 1 Q P _ T E R M I N A T E   S U B R O U T I N E   -*-*-*-*-

      SUBROUTINE L1QP_terminate( data, control, inform )

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!      ..............................................
!      .                                            .
!      .  Deallocate internal arrays at the end     .
!      .  of the computation                        .
!      .                                            .
!      ..............................................

!  Arguments:
!
!   data    see Subroutine QP_initialize
!   control see Subroutine QP_initialize
!   inform  see Subroutine QP_solve

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Dummy arguments

      TYPE ( L1QP_data_type ), INTENT( INOUT ) :: data
      TYPE ( L1QP_control_type ), INTENT( IN ) :: control
      TYPE ( L1QP_inform_type ), INTENT( INOUT ) :: inform

!  Local variables

      INTEGER ( KIND = ip_ ) :: scu_status
      CHARACTER ( LEN = 80 ) :: array_name

!  Deallocate all arrays allocated by LPQP, CQP and DQP

      CALL LPQP_terminate( data%LPQP_data, control%LPQP_control,               &
                           inform%LPQP_inform )
      IF ( inform%LPQP_inform%status /= GALAHAD_ok ) THEN
        inform%status = GALAHAD_error_deallocate
        inform%alloc_status = inform%LPQP_inform%alloc_status
        IF ( control%deallocate_error_fatal ) RETURN
      END IF

      CALL CQP_terminate( data, control%CQP_control,                           &
                          inform%CQP_inform )
      IF ( inform%CQP_inform%status /= GALAHAD_ok )                            &
        inform%status = inform%CQP_inform%status
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      CALL DQP_terminate( data, control%DQP_control,                           &
                          inform%DQP_inform )
      IF ( inform%DQP_inform%status /= GALAHAD_ok )                            &
        inform%status = inform%DQP_inform%status
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

!  Deallocate the workspace used by DLP_pounce

      CALL DLP_pounce_terminate( data%dlp_pounce, inform%DQP_inform%status,    &
                                 inform%DQP_inform%alloc_status )
      IF ( inform%DQP_inform%status /= GALAHAD_ok ) THEN
        inform%status = inform%DQP_inform%status
        inform%alloc_status = inform%DQP_inform%alloc_status
        inform%bad_alloc = 'l1qp: data%dlp_pounce'
        IF ( control%deallocate_error_fatal ) RETURN
      END IF

!  Deallocate all arrays allocated by CRO

      CALL CRO_terminate( data%CRO_data, control%CRO_control,                  &
                          inform%CRO_inform )
      IF ( inform%CRO_inform%status /= GALAHAD_ok )                            &
        inform%status = inform%CRO_inform%status
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

!  Deallocate FIT internal arrays

      CALL FIT_terminate( data%FIT_data, control%CQP_control%FIT_control,      &
                          inform%CQP_inform%FIT_inform )
      IF ( inform%CQP_inform%FIT_inform%status /= GALAHAD_ok )                 &
        inform%status = inform%CQP_inform%FIT_inform%status
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

!  Deallocate ROOTS internal arrays

      CALL ROOTS_terminate( data%ROOTS_data,                                   &
                            control%CQP_control%ROOTS_control,                 &
                            inform%CQP_inform%ROOTS_inform )
      IF ( inform%CQP_inform%ROOTS_inform%status /= GALAHAD_ok )               &
        inform%status = inform%CQP_inform%ROOTS_inform%status
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

!  Deallocate all arrays allocated within SLS

      CALL SLS_terminate( data%SLS_data, control%DQP_control%SLS_control,      &
                          inform%DQP_inform%SLS_inform )
      inform%status = inform%DQP_inform%SLS_inform%status
      IF ( inform%status /= 0 ) THEN
        inform%status = GALAHAD_error_deallocate
        inform%bad_alloc = 'DQP: data%SLS'
        IF ( control%deallocate_error_fatal ) RETURN
      END IF

!  Deallocate all arrays allocated within SBLS

      CALL SBLS_terminate( data%SBLS_data, control%DQP_control%SBLS_control,   &
                           inform%DQP_inform%SBLS_inform )
      inform%status = inform%DQP_inform%SBLS_inform%status
      IF ( inform%status /= 0 ) THEN
        inform%status = GALAHAD_error_deallocate
        inform%bad_alloc = 'DQP: data%SBLS'
        IF ( control%deallocate_error_fatal ) RETURN
      END IF

!  Deallocate GLTR internal arrays

      CALL GLTR_terminate( data%GLTR_data, control%DQP_control%GLTR_control,   &
                           inform%DQP_inform%GLTR_inform )
      IF ( inform%DQP_inform%GLTR_inform%status /= GALAHAD_ok )                &
        inform%status = inform%DQP_inform%GLTR_inform%status
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

!  Deallocate SCU internal arrays

      CALL SCU_terminate( data%SCU_data, scu_status,                           &
                          inform%DQP_inform%SCU_inform )
      IF ( scu_status /= GALAHAD_ok ) inform%status = GALAHAD_error_deallocate
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

!  Deallocate QPP internal arrays

      CALL QPP_terminate( data%QPP_map, data%QPP_control, data%QPP_inform )
      IF ( data%QPP_inform%status /= GALAHAD_ok ) THEN
        inform%status = GALAHAD_error_deallocate
        inform%alloc_status = data%QPP_inform%alloc_status
        inform%bad_alloc = data%QPP_inform%bad_alloc
        IF ( control%deallocate_error_fatal ) RETURN
      END IF

      CALL QPP_terminate( data%QPP_map_dqp, data%QPP_control, data%QPP_inform )
      IF ( data%QPP_inform%status /= 0 ) THEN
        inform%status = GALAHAD_error_deallocate
        inform%alloc_status = data%QPP_inform%alloc_status
        inform%bad_alloc = 'l1qp: data%QPP'
        IF ( control%deallocate_error_fatal ) RETURN
      END IF

!  Deallocate all remaing allocated arrays

      array_name = 'l1qp: data%INDEX_C_freed'
      CALL SPACE_dealloc_array( data%INDEX_C_freed,                            &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%GRAD_L'
      CALL SPACE_dealloc_array( data%GRAD_L,                                   &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%DIST_X_l'
      CALL SPACE_dealloc_array( data%DIST_X_l,                                 &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%DIST_X_u'
      CALL SPACE_dealloc_array( data%DIST_X_u,                                 &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%Z_l'
      CALL SPACE_dealloc_array( data%Z_l,                                      &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%Z_u'
      CALL SPACE_dealloc_array( data%Z_u,                                      &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%BARRIER_X'
      CALL SPACE_dealloc_array( data%BARRIER_X,                                &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%Y_l'
      CALL SPACE_dealloc_array( data%Y_l,                                      &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%DY_l'
      CALL SPACE_dealloc_array( data%DY_l,                                     &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%DIST_C_l'
      CALL SPACE_dealloc_array( data%DIST_C_l,                                 &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%Y_u'
      CALL SPACE_dealloc_array( data%Y_u,                                      &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%DY_u'
      CALL SPACE_dealloc_array( data%DY_u,                                     &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%DIST_C_u'
      CALL SPACE_dealloc_array( data%DIST_C_u,                                 &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%C'
      CALL SPACE_dealloc_array( data%C,                                        &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%BARRIER_C'
      CALL SPACE_dealloc_array( data%BARRIER_C,                                &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%SCALE_C'
      CALL SPACE_dealloc_array( data%SCALE_C,                                  &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%RHS'
      CALL SPACE_dealloc_array( data%RHS,                                      &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%H_s'
      CALL SPACE_dealloc_array( data%H_s,                                      &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%A_s'
      CALL SPACE_dealloc_array( data%A_s,                                      &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%X_last'
      CALL SPACE_dealloc_array( data%X_last,                                   &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%Y_last'
      CALL SPACE_dealloc_array( data%Y_last,                                   &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%Z_last'
      CALL SPACE_dealloc_array( data%Z_last,                                   &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%OPT_alpha'
      CALL SPACE_dealloc_array( data%OPT_alpha,                                &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%OPT_merit'
      CALL SPACE_dealloc_array( data%OPT_merit,                                &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%X_coef'
      CALL SPACE_dealloc_array( data%X_coef,                                   &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%C_coef'
      CALL SPACE_dealloc_array( data%C_coef,                                   &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%Y_coef'
      CALL SPACE_dealloc_array( data%Y_coef,                                   &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%Y_l_coef'
      CALL SPACE_dealloc_array( data%Y_l_coef,                                 &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%Y_u_coef'
      CALL SPACE_dealloc_array( data%Y_u_coef,                                 &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%Z_l_coef'
      CALL SPACE_dealloc_array( data%Z_l_coef,                                 &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%Z_u_coef'
      CALL SPACE_dealloc_array( data%Z_u_coef,                                 &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%BINOMIAL'
      CALL SPACE_dealloc_array( data%BINOMIAL,                                 &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%DX_zh'
      CALL SPACE_dealloc_array( data%DX_zh,                                    &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%DC_zh'
      CALL SPACE_dealloc_array( data%DC_zh,                                    &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%DY_zh'
      CALL SPACE_dealloc_array( data%DY_zh,                                    &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%DY_l_zh'
      CALL SPACE_dealloc_array( data%DY_l_zh,                                  &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%DY_u_zh'
      CALL SPACE_dealloc_array( data%DY_u_zh,                                  &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%DZ_l_zh'
      CALL SPACE_dealloc_array( data%DZ_l_zh,                                  &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%DZ_u_zh'
      CALL SPACE_dealloc_array( data%DZ_u_zh,                                  &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%A_sbls%row'
      CALL SPACE_dealloc_array( data%A_sbls%row,                               &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%A_sbls%col'
      CALL SPACE_dealloc_array( data%A_sbls%col,                               &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%A_sbls%val'
      CALL SPACE_dealloc_array( data%A_sbls%val,                               &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%H_sbls%ptr'
      CALL SPACE_dealloc_array( data%H_sbls%ptr,                               &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%H_sbls%row'
      CALL SPACE_dealloc_array( data%H_sbls%row,                               &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%H_sbls%col'
      CALL SPACE_dealloc_array( data%H_sbls%col,                               &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%H_sbls%val'
      CALL SPACE_dealloc_array( data%H_sbls%val,                               &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%X_status'
      CALL SPACE_dealloc_array( data%X_status,                                 &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%C_status'
      CALL SPACE_dealloc_array( data%C_status,                                 &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%V_status'
      CALL SPACE_dealloc_array( data%V_status,                                 &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%X_status_old'
      CALL SPACE_dealloc_array( data%X_status_old,                             &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%C_status_old'
      CALL SPACE_dealloc_array( data%C_status_old,                             &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%X_active'
      CALL SPACE_dealloc_array( data%X_active,                                 &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%C_active'
      CALL SPACE_dealloc_array( data%C_active,                                 &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%CHANGES'
      CALL SPACE_dealloc_array( data%CHANGES,                                  &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%ACTIVE_list'
      CALL SPACE_dealloc_array( data%ACTIVE_list,                              &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%ACTIVE_status'
      CALL SPACE_dealloc_array( data%ACTIVE_status,                            &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%NZ_p'
      CALL SPACE_dealloc_array( data%NZ_p,                                     &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%IUSED'
      CALL SPACE_dealloc_array( data%IUSED,                                    &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%INDEX_r'
      CALL SPACE_dealloc_array( data%INDEX_r,                                  &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%INDEX_w'
      CALL SPACE_dealloc_array( data%INDEX_w,                                  &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'l1qp: data%V_bnd'
      CALL SPACE_dealloc_array( data%V_bnd,                                    &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'cdqp: data%X_stat'
      CALL SPACE_dealloc_array( data%X_stat,                                   &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'cdqp: data%C_stat'
      CALL SPACE_dealloc_array( data%C_stat,                                   &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

!  End of subroutine L1QP_terminate

      END SUBROUTINE L1QP_terminate

!-*-*-  L 1 Q P _ F U L L _ T E R M I N A T E   S U B R O U T I N E  -*-*-*-*-

     SUBROUTINE L1QP_full_terminate( data, control, inform )

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!   Deallocate all private storage

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( L1QP_full_data_type ), INTENT( INOUT ) :: data
     TYPE ( L1QP_control_type ), INTENT( IN ) :: control
     TYPE ( L1QP_inform_type ), INTENT( INOUT ) :: inform

!-----------------------------------------------
!   L o c a l   V a r i a b l e s
!-----------------------------------------------

     CHARACTER ( LEN = 80 ) :: array_name

!  deallocate workspace

     CALL L1QP_terminate( data%l1qp_data, control, inform )

!  deallocate any internal problem arrays

     array_name = 'l1qp: data%prob%X'
     CALL SPACE_dealloc_array( data%prob%X,                                    &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'l1qp: data%prob%X_l'
     CALL SPACE_dealloc_array( data%prob%X_l,                                  &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'l1qp: data%prob%X_u'
     CALL SPACE_dealloc_array( data%prob%X_u,                                  &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'l1qp: data%prob%G'
     CALL SPACE_dealloc_array( data%prob%G,                                    &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'l1qp: data%prob%Y'
     CALL SPACE_dealloc_array( data%prob%Y,                                    &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'l1qp: data%prob%Z'
     CALL SPACE_dealloc_array( data%prob%Z,                                    &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'l1qp: data%prob%C'
     CALL SPACE_dealloc_array( data%prob%C,                                    &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'l1qp: data%prob%C_l'
     CALL SPACE_dealloc_array( data%prob%C_l,                                  &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'l1qp: data%prob%C_u'
     CALL SPACE_dealloc_array( data%prob%C_u,                                  &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'l1qp: data%prob%WEIGHT'
     CALL SPACE_dealloc_array( data%prob%WEIGHT,                               &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'l1qp: data%prob%X0'
     CALL SPACE_dealloc_array( data%prob%X0,                                   &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'l1qp: data%prob%H%type'
     CALL SPACE_dealloc_array( data%prob%H%type,                               &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'l1qp: data%prob%H%ptr'
     CALL SPACE_dealloc_array( data%prob%H%ptr,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'l1qp: data%prob%H%row'
     CALL SPACE_dealloc_array( data%prob%H%row,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'l1qp: data%prob%H%col'
     CALL SPACE_dealloc_array( data%prob%H%col,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'l1qp: data%prob%H%val'
     CALL SPACE_dealloc_array( data%prob%H%val,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'l1qp: data%prob%A%type'
     CALL SPACE_dealloc_array( data%prob%A%type,                               &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'l1qp: data%prob%A%ptr'
     CALL SPACE_dealloc_array( data%prob%A%ptr,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'l1qp: data%prob%A%row'
     CALL SPACE_dealloc_array( data%prob%A%row,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'l1qp: data%prob%A%col'
     CALL SPACE_dealloc_array( data%prob%A%col,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'l1qp: data%prob%A%val'
     CALL SPACE_dealloc_array( data%prob%A%val,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'l1qp: data%H_row_import'
     CALL SPACE_dealloc_array( data%H_row_import,                              &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'l1qp: data%H_col_import'
     CALL SPACE_dealloc_array( data%H_col_import,                              &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'l1qp: data%H_ptr_import'
     CALL SPACE_dealloc_array( data%H_ptr_import,                              &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'l1qp: data%A_row_import'
     CALL SPACE_dealloc_array( data%A_row_import,                              &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'l1qp: data%A_col_import'
     CALL SPACE_dealloc_array( data%A_col_import,                              &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'l1qp: data%A_ptr_import'
     CALL SPACE_dealloc_array( data%A_ptr_import,                              &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     RETURN

!  End of subroutine L1QP_full_terminate

     END SUBROUTINE L1QP_full_terminate

! -----------------------------------------------------------------------------
! =============================================================================
! -----------------------------------------------------------------------------
!              specific interfaces to make calls from C easier
! -----------------------------------------------------------------------------
! =============================================================================
! -----------------------------------------------------------------------------

!*-*-*-*-  G A L A H A D -  L 1 Q P _ i m p o r t _ S U B R O U T I N E -*-*-*-*

     SUBROUTINE L1QP_import( control, data, status, n, m,                      &
                            H_type, H_ne, H_row, H_col, H_ptr,                 &
                            A_type, A_ne, A_row, A_col, A_ptr )

!  import fixed problem data into internal storage prior to solution.
!  Arguments are as follows:

!  control is a derived type whose components are described in the leading
!   comments to L1QP_solve
!
!  data is a scalar variable of type L1QP_full_data_type used for internal data
!
!  status is a scalar variable of type default intege that indicates the
!   success or otherwise of the import. Possible values are:
!
!    0. The import was succesful, and the package is ready for the solve phase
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
!       H_ptr for 'SPARSE_BY_ROWS') has not been provided.
!  -90. A storage type does not contain one of the relevant strings 'DENSE',
!       'DENSE_BY_ROWS', 'DENSE_BY_COLUMNS', 'COORDINATE', 'SPARSE_BY_ROWS',
!       'SPARSE_BY_COLUMNS', 'DIAGONAL', 'SCALED_IDENTITY', 'IDENTITY', 'ZERO'
!       or 'NONE'.
!
!  n is a scalar variable of type default integer, that holds the number of
!   variables
!
!  m is a scalar variable of type default integer, that holds the number of
!   residuals
!
!  H_type is a character string that specifies the Hessian storage scheme
!   used. It should be one of 'coordinate', 'sparse_by_rows',
!   'sparse_by_columns', 'dense' (or 'dense_by_rows'), 'dense_by_columns',
!   'diagonal' 'scaled_identity', 'identity', 'zero' or 'none'.
!   Lower or upper case variants are allowed.
!
!  H_ne is a scalar variable of type default integer, that holds the number of
!   entries in the lower triangular part of H in the sparse co-ordinate
!   storage scheme. It need not be set for any of the other schemes.
!
!  H_row is a rank-one array of type default integer, that holds
!   the row indices of the lower triangular part of H in the sparse
!   co-ordinate storage scheme. It need not be set for any of the other
!   three schemes, and in this case can be of length 0
!
!  H_col is a rank-one array of type default integer,
!   that holds the column indices of the lower triangular part of H in either
!   the sparse co-ordinate, or the sparse row-wise storage scheme. It need not
!   be set when the dense, diagonal, scaled identity, identity or zero schemes
!   are used, and in this case can be of length 0
!
!  H_ptr is a rank-one array of dimension n+1 and type default
!   integer, that holds the starting position of each row of the lower
!   triangular part of H, as well as the total number of entries plus one,
!   in the sparse row-wise storage scheme. It need not be set when the
!   other schemes are used, and in this case can be of length 0
!
!  A_type is a character string that specifies the Jacobian storage scheme
!   used. It should be one of 'coordinate', 'sparse_by_rows', 'dense'
!   or 'absent', the latter if m = 0; lower or upper case variants are allowed
!
!  A_ne is a scalar variable of type default integer, that holds the number of
!   entries in J in the sparse co-ordinate storage scheme. It need not be set
!  for any of the other schemes.
!
!  A_row is a rank-one array of type default integer, that holds the row
!   indices J in the sparse co-ordinate storage scheme. It need not be set
!   for any of the other schemes, and in this case can be of length 0
!
!  A_col is a rank-one array of type default integer, that holds the column
!   indices of J in either the sparse co-ordinate, or the sparse row-wise
!   storage scheme. It need not be set when the dense scheme is used, and
!   in this case can be of length 0
!
!  A_ptr is a rank-one array of dimension n+1 and type default integer,
!   that holds the starting position of each row of J, as well as the total
!   number of entries plus one, in the sparse row-wise storage scheme.
!   It need not be set when the other schemes are used, and in this case
!   can be of length 0
!
!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( L1QP_control_type ), INTENT( INOUT ) :: control
     TYPE ( L1QP_full_data_type ), INTENT( INOUT ) :: data
     INTEGER ( KIND = ip_ ), INTENT( IN ) :: n, m, A_ne, H_ne
     INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status
     CHARACTER ( LEN = * ), INTENT( IN ) :: H_type
     INTEGER ( KIND = ip_ ), DIMENSION( : ), OPTIONAL, INTENT( IN ) :: H_row
     INTEGER ( KIND = ip_ ), DIMENSION( : ), OPTIONAL, INTENT( IN ) :: H_col
     INTEGER ( KIND = ip_ ), DIMENSION( : ), OPTIONAL, INTENT( IN ) :: H_ptr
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
     data%l1qp_control = control

     error = data%l1qp_control%error
     space_critical = data%l1qp_control%space_critical
     deallocate_error_fatal = data%l1qp_control%deallocate_error_fatal

!  allocate vector space if required

     array_name = 'l1qp: data%prob%X'
     CALL SPACE_resize_array( n, data%prob%X,                                  &
            data%l1qp_inform%status, data%l1qp_inform%alloc_status,            &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%l1qp_inform%bad_alloc, out = error )
     IF ( data%l1qp_inform%status /= 0 ) GO TO 900

     array_name = 'l1qp: data%prob%X_l'
     CALL SPACE_resize_array( n, data%prob%X_l,                                &
            data%l1qp_inform%status, data%l1qp_inform%alloc_status,            &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%l1qp_inform%bad_alloc, out = error )
     IF ( data%l1qp_inform%status /= 0 ) GO TO 900

     array_name = 'l1qp: data%prob%X_u'
     CALL SPACE_resize_array( n, data%prob%X_u,                                &
            data%l1qp_inform%status, data%l1qp_inform%alloc_status,            &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%l1qp_inform%bad_alloc, out = error )
     IF ( data%l1qp_inform%status /= 0 ) GO TO 900

     array_name = 'l1qp: data%prob%Z'
     CALL SPACE_resize_array( n, data%prob%Z,                                  &
            data%l1qp_inform%status, data%l1qp_inform%alloc_status,            &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%l1qp_inform%bad_alloc, out = error )
     IF ( data%l1qp_inform%status /= 0 ) GO TO 900

     array_name = 'l1qp: data%prob%C'
     CALL SPACE_resize_array( m, data%prob%C,                                  &
            data%l1qp_inform%status, data%l1qp_inform%alloc_status,            &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%l1qp_inform%bad_alloc, out = error )
     IF ( data%l1qp_inform%status /= 0 ) GO TO 900

     array_name = 'l1qp: data%prob%C_l'
     CALL SPACE_resize_array( m, data%prob%C_l,                                &
            data%l1qp_inform%status, data%l1qp_inform%alloc_status,            &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%l1qp_inform%bad_alloc, out = error )
     IF ( data%l1qp_inform%status /= 0 ) GO TO 900

     array_name = 'l1qp: data%prob%C_u'
     CALL SPACE_resize_array( m, data%prob%C_u,                                &
            data%l1qp_inform%status, data%l1qp_inform%alloc_status,            &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%l1qp_inform%bad_alloc, out = error )
     IF ( data%l1qp_inform%status /= 0 ) GO TO 900

     array_name = 'l1qp: data%prob%Y'
     CALL SPACE_resize_array( m, data%prob%Y,                                  &
            data%l1qp_inform%status, data%l1qp_inform%alloc_status,            &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%l1qp_inform%bad_alloc, out = error )
     IF ( data%l1qp_inform%status /= 0 ) GO TO 900

!  put data into the required components of the qpt storage type

     data%prob%n = n ; data%prob%m = m

!  set H appropriately in the qpt storage type

     SELECT CASE ( STRING_upper_case( H_type ) )
     CASE ( 'coordinate', 'COORDINATE' )
       IF ( .NOT. ( PRESENT( H_row ) .AND. PRESENT( H_col ) ) ) THEN
         data%l1qp_inform%status = GALAHAD_error_optional
         GO TO 900
       END IF
       CALL SMT_put( data%prob%H%type, 'COORDINATE',                           &
                     data%l1qp_inform%alloc_status )
       data%prob%H%n = n
       data%prob%H%ne = H_ne
       data%prob%Hessian_kind = - 1

       array_name = 'l1qp: data%prob%H%row'
       CALL SPACE_resize_array( data%prob%H%ne, data%prob%H%row,               &
              data%l1qp_inform%status, data%l1qp_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%l1qp_inform%bad_alloc, out = error )
       IF ( data%l1qp_inform%status /= 0 ) GO TO 900

       array_name = 'l1qp: data%prob%H%col'
       CALL SPACE_resize_array( data%prob%H%ne, data%prob%H%col,               &
              data%l1qp_inform%status, data%l1qp_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%l1qp_inform%bad_alloc, out = error )
       IF ( data%l1qp_inform%status /= 0 ) GO TO 900

       array_name = 'l1qp: data%prob%H%val'
       CALL SPACE_resize_array( data%prob%H%ne, data%prob%H%val,               &
              data%l1qp_inform%status, data%l1qp_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%l1qp_inform%bad_alloc, out = error )
       IF ( data%l1qp_inform%status /= 0 ) GO TO 900

       IF ( data%f_indexing ) THEN
         data%prob%H%row( : data%prob%H%ne ) = H_row( : data%prob%H%ne )
         data%prob%H%col( : data%prob%H%ne ) = H_col( : data%prob%H%ne )
       ELSE
         data%prob%H%row( : data%prob%H%ne ) = H_row( : data%prob%H%ne ) + 1
         data%prob%H%col( : data%prob%H%ne ) = H_col( : data%prob%H%ne ) + 1
       END IF

     CASE ( 'sparse_by_rows', 'SPARSE_BY_ROWS' )
       IF ( .NOT. ( PRESENT( H_ptr ) .AND. PRESENT( H_col ) ) ) THEN
         data%l1qp_inform%status = GALAHAD_error_optional
         GO TO 900
       END IF
       CALL SMT_put( data%prob%H%type, 'SPARSE_BY_ROWS',                       &
                     data%l1qp_inform%alloc_status )
       data%prob%H%n = n
       IF ( data%f_indexing ) THEN
         data%prob%H%ne = H_ptr( n + 1 ) - 1
       ELSE
         data%prob%H%ne = H_ptr( n + 1 )
       END IF
       data%prob%Hessian_kind = - 1

       array_name = 'l1qp: data%prob%H%ptr'
       CALL SPACE_resize_array( n + 1, data%prob%H%ptr,                        &
              data%l1qp_inform%status, data%l1qp_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%l1qp_inform%bad_alloc, out = error )
       IF ( data%l1qp_inform%status /= 0 ) GO TO 900

       array_name = 'l1qp: data%prob%H%col'
       CALL SPACE_resize_array( data%prob%H%ne, data%prob%H%col,               &
              data%l1qp_inform%status, data%l1qp_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%l1qp_inform%bad_alloc, out = error )
       IF ( data%l1qp_inform%status /= 0 ) GO TO 900

       array_name = 'l1qp: data%prob%H%val'
       CALL SPACE_resize_array( data%prob%H%ne, data%prob%H%val,               &
              data%l1qp_inform%status, data%l1qp_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%l1qp_inform%bad_alloc, out = error )
       IF ( data%l1qp_inform%status /= 0 ) GO TO 900

       IF ( data%f_indexing ) THEN
         data%prob%H%ptr( : n + 1 ) = H_ptr( : n + 1 )
         data%prob%H%col( : data%prob%H%ne ) = H_col( : data%prob%H%ne )
       ELSE
         data%prob%H%ptr( : n + 1 ) = H_ptr( : n + 1 ) + 1
         data%prob%H%col( : data%prob%H%ne ) = H_col( : data%prob%H%ne ) + 1
       END IF

     CASE ( 'SPARSE_BY_COLUMNS' )
       IF ( .NOT. ( PRESENT( H_ptr ) .AND. PRESENT( H_row ) ) ) THEN
         data%l1qp_inform%status = GALAHAD_error_optional
         GO TO 900
       END IF
       CALL SMT_put( data%prob%H%type, 'SPARSE_BY_COLUMNS',                    &
                     data%l1qp_inform%alloc_status )
       data%prob%H%n = n
       IF ( data%f_indexing ) THEN
         data%prob%H%ne = H_ptr( n + 1 ) - 1
       ELSE
         data%prob%H%ne = H_ptr( n + 1 )
       END IF
       data%prob%Hessian_kind = - 1

       array_name = 'l1qp: data%prob%H%ptr'
       CALL SPACE_resize_array( n + 1, data%prob%H%ptr,                        &
              data%l1qp_inform%status, data%l1qp_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%l1qp_inform%bad_alloc, out = error )
       IF ( data%l1qp_inform%status /= 0 ) GO TO 900

       array_name = 'l1qp: data%prob%H%row'
       CALL SPACE_resize_array( data%prob%H%ne, data%prob%H%row,               &
              data%l1qp_inform%status, data%l1qp_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%l1qp_inform%bad_alloc, out = error )
       IF ( data%l1qp_inform%status /= 0 ) GO TO 900

       array_name = 'l1qp: data%prob%H%val'
       CALL SPACE_resize_array( data%prob%H%ne, data%prob%H%val,               &
              data%l1qp_inform%status, data%l1qp_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%l1qp_inform%bad_alloc, out = error )
       IF ( data%l1qp_inform%status /= 0 ) GO TO 900

       IF ( data%f_indexing ) THEN
         data%prob%H%ptr( : n + 1 ) = H_ptr( : n + 1 )
         data%prob%H%row( : data%prob%H%ne ) = H_row( : data%prob%H%ne )
       ELSE
         data%prob%H%ptr( : n + 1 ) = H_ptr( : n + 1 ) + 1
         data%prob%H%row( : data%prob%H%ne ) = H_row( : data%prob%H%ne ) + 1
       END IF

     CASE ( 'dense', 'DENSE', 'DENSE_BY_ROWS' )
       CALL SMT_put( data%prob%H%type, 'DENSE',                                &
                     data%l1qp_inform%alloc_status )
       data%prob%H%n = n
       data%prob%H%ne = ( n * ( n + 1 ) ) / 2
       data%prob%Hessian_kind = - 1

       array_name = 'l1qp: data%prob%H%val'
       CALL SPACE_resize_array( data%prob%H%ne, data%prob%H%val,               &
              data%l1qp_inform%status, data%l1qp_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%l1qp_inform%bad_alloc, out = error )
       IF ( data%l1qp_inform%status /= 0 ) GO TO 900

     CASE ( 'DENSE_BY_COLUMNS' )
       CALL SMT_put( data%prob%H%type, 'DENSE_BY_COLUMNS',                     &
                     data%l1qp_inform%alloc_status )
       data%prob%H%n = n
       data%prob%H%ne = ( n * ( n + 1 ) ) / 2
       data%prob%Hessian_kind = - 1

       array_name = 'l1qp: data%prob%H%val'
       CALL SPACE_resize_array( data%prob%H%ne, data%prob%H%val,               &
              data%l1qp_inform%status, data%l1qp_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%l1qp_inform%bad_alloc, out = error )
       IF ( data%l1qp_inform%status /= 0 ) GO TO 900

     CASE ( 'diagonal', 'DIAGONAL' )
       CALL SMT_put( data%prob%H%type, 'DIAGONAL',                             &
                     data%l1qp_inform%alloc_status )
       data%prob%H%n = n
       data%prob%H%ne = n
       data%prob%Hessian_kind = - 1

       array_name = 'l1qp: data%prob%H%val'
       CALL SPACE_resize_array( data%prob%H%ne, data%prob%H%val,               &
              data%l1qp_inform%status, data%l1qp_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%l1qp_inform%bad_alloc, out = error )
       IF ( data%l1qp_inform%status /= 0 ) GO TO 900

     CASE ( 'scaled_identity', 'SCALED_IDENTITY' )
       CALL SMT_put( data%prob%H%type, 'SCALED_IDENTITY',                      &
                     data%l1qp_inform%alloc_status )
       data%prob%H%n = n
       data%prob%H%ne = 1
       data%prob%Hessian_kind = - 1

       array_name = 'l1qp: data%prob%H%val'
       CALL SPACE_resize_array( data%prob%H%ne, data%prob%H%val,               &
              data%l1qp_inform%status, data%l1qp_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%l1qp_inform%bad_alloc, out = error )
       IF ( data%l1qp_inform%status /= 0 ) GO TO 900

     CASE ( 'identity', 'IDENTITY' )
       CALL SMT_put( data%prob%H%type, 'IDENTITY',                             &
                     data%l1qp_inform%alloc_status )
       data%prob%H%n = n
       data%prob%H%ne = 0
       data%prob%Hessian_kind = - 1

     CASE ( 'zero', 'ZERO', 'none', 'NONE' )
       CALL SMT_put( data%prob%H%type, 'ZERO',                                 &
                     data%l1qp_inform%alloc_status )
       data%prob%H%n = n
       data%prob%H%ne = 0
       data%prob%Hessian_kind = 0
     CASE DEFAULT
       data%l1qp_inform%status = GALAHAD_error_unknown_storage
       GO TO 900
     END SELECT

!  set A appropriately in the qpt storage type

     SELECT CASE ( STRING_upper_case( A_type ) )
     CASE ( 'coordinate', 'COORDINATE' )
       IF ( .NOT. ( PRESENT( A_row ) .AND. PRESENT( A_col ) ) ) THEN
         data%l1qp_inform%status = GALAHAD_error_optional
         GO TO 900
       END IF
       CALL SMT_put( data%prob%A%type, 'COORDINATE',                           &
                     data%l1qp_inform%alloc_status )
       data%prob%A%n = n ; data%prob%A%m = m
       data%prob%A%ne = A_ne

       array_name = 'l1qp: data%prob%A%row'
       CALL SPACE_resize_array( data%prob%A%ne, data%prob%A%row,               &
              data%l1qp_inform%status, data%l1qp_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%l1qp_inform%bad_alloc, out = error )
       IF ( data%l1qp_inform%status /= 0 ) GO TO 900

       array_name = 'l1qp: data%prob%A%col'
       CALL SPACE_resize_array( data%prob%A%ne, data%prob%A%col,               &
              data%l1qp_inform%status, data%l1qp_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%l1qp_inform%bad_alloc, out = error )
       IF ( data%l1qp_inform%status /= 0 ) GO TO 900

       array_name = 'l1qp: data%prob%A%val'
       CALL SPACE_resize_array( data%prob%A%ne, data%prob%A%val,               &
              data%l1qp_inform%status, data%l1qp_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%l1qp_inform%bad_alloc, out = error )
       IF ( data%l1qp_inform%status /= 0 ) GO TO 900

       IF ( data%f_indexing ) THEN
         data%prob%A%row( : data%prob%A%ne ) = A_row( : data%prob%A%ne )
         data%prob%A%col( : data%prob%A%ne ) = A_col( : data%prob%A%ne )
       ELSE
         data%prob%A%row( : data%prob%A%ne ) = A_row( : data%prob%A%ne ) + 1
         data%prob%A%col( : data%prob%A%ne ) = A_col( : data%prob%A%ne ) + 1
       END IF

     CASE ( 'sparse_by_rows', 'SPARSE_BY_ROWS' )
       IF ( .NOT. ( PRESENT( A_ptr ) .AND. PRESENT( A_col ) ) ) THEN
         data%l1qp_inform%status = GALAHAD_error_optional
         GO TO 900
       END IF
       CALL SMT_put( data%prob%A%type, 'SPARSE_BY_ROWS',                       &
                     data%l1qp_inform%alloc_status )
       data%prob%A%n = n ; data%prob%A%m = m
       IF ( data%f_indexing ) THEN
         data%prob%A%ne = A_ptr( m + 1 ) - 1
       ELSE
         data%prob%A%ne = A_ptr( m + 1 )
       END IF
       array_name = 'l1qp: data%prob%A%ptr'
       CALL SPACE_resize_array( m + 1, data%prob%A%ptr,                        &
              data%l1qp_inform%status, data%l1qp_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%l1qp_inform%bad_alloc, out = error )
       IF ( data%l1qp_inform%status /= 0 ) GO TO 900

       array_name = 'l1qp: data%prob%A%col'
       CALL SPACE_resize_array( data%prob%A%ne, data%prob%A%col,               &
              data%l1qp_inform%status, data%l1qp_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%l1qp_inform%bad_alloc, out = error )
       IF ( data%l1qp_inform%status /= 0 ) GO TO 900

       array_name = 'l1qp: data%prob%A%val'
       CALL SPACE_resize_array( data%prob%A%ne, data%prob%A%val,               &
              data%l1qp_inform%status, data%l1qp_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%l1qp_inform%bad_alloc, out = error )
       IF ( data%l1qp_inform%status /= 0 ) GO TO 900

       IF ( data%f_indexing ) THEN
         data%prob%A%ptr( : m + 1 ) = A_ptr( : m + 1 )
         data%prob%A%col( : data%prob%A%ne ) = A_col( : data%prob%A%ne )
       ELSE
         data%prob%A%ptr( : m + 1 ) = A_ptr( : m + 1 ) + 1
         data%prob%A%col( : data%prob%A%ne ) = A_col( : data%prob%A%ne ) + 1
       END IF

     CASE ( 'SPARSE_BY_COLUMNS' )
       IF ( .NOT. ( PRESENT( A_ptr ) .AND. PRESENT( A_row ) ) ) THEN
         data%l1qp_inform%status = GALAHAD_error_optional
         GO TO 900
       END IF
       CALL SMT_put( data%prob%A%type, 'SPARSE_BY_COLUMNS',                    &
                     data%l1qp_inform%alloc_status )
       data%prob%A%n = n ; data%prob%A%m = m
       IF ( data%f_indexing ) THEN
         data%prob%A%ne = A_ptr( n + 1 ) - 1
       ELSE
         data%prob%A%ne = A_ptr( n + 1 )
       END IF
       array_name = 'l1qp: data%prob%A%ptr'
       CALL SPACE_resize_array( n + 1, data%prob%A%ptr,                        &
              data%l1qp_inform%status, data%l1qp_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%l1qp_inform%bad_alloc, out = error )
       IF ( data%l1qp_inform%status /= 0 ) GO TO 900

       array_name = 'l1qp: data%prob%A%row'
       CALL SPACE_resize_array( data%prob%A%ne, data%prob%A%row,               &
              data%l1qp_inform%status, data%l1qp_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%l1qp_inform%bad_alloc, out = error )
       IF ( data%l1qp_inform%status /= 0 ) GO TO 900

       array_name = 'l1qp: data%prob%A%val'
       CALL SPACE_resize_array( data%prob%A%ne, data%prob%A%val,               &
              data%l1qp_inform%status, data%l1qp_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%l1qp_inform%bad_alloc, out = error )
       IF ( data%l1qp_inform%status /= 0 ) GO TO 900

       IF ( data%f_indexing ) THEN
         data%prob%A%ptr( : n + 1 ) = A_ptr( : n + 1 )
         data%prob%A%row( : data%prob%A%ne ) = A_row( : data%prob%A%ne )
       ELSE
         data%prob%A%ptr( : n + 1 ) = A_ptr( : n + 1 ) + 1
         data%prob%A%row( : data%prob%A%ne ) = A_row( : data%prob%A%ne ) + 1
       END IF

     CASE ( 'dense', 'DENSE', 'DENSE_BY_ROWS' )
       CALL SMT_put( data%prob%A%type, 'DENSE',                                &
                     data%l1qp_inform%alloc_status )
       data%prob%A%n = n ; data%prob%A%m = m
       data%prob%A%ne = m * n

       array_name = 'l1qp: data%prob%A%val'
       CALL SPACE_resize_array( data%prob%A%ne, data%prob%A%val,               &
              data%l1qp_inform%status, data%l1qp_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%l1qp_inform%bad_alloc, out = error )
       IF ( data%l1qp_inform%status /= 0 ) GO TO 900

     CASE ( 'DENSE_BY_COLUMNS' )
       CALL SMT_put( data%prob%A%type, 'DENSE_BY_COLUMNS',                     &
                     data%l1qp_inform%alloc_status )
       data%prob%A%n = n ; data%prob%A%m = m
       data%prob%A%ne = m * n

       array_name = 'l1qp: data%prob%A%val'
       CALL SPACE_resize_array( data%prob%A%ne, data%prob%A%val,               &
              data%l1qp_inform%status, data%l1qp_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%l1qp_inform%bad_alloc, out = error )
       IF ( data%l1qp_inform%status /= 0 ) GO TO 900

     CASE DEFAULT
       data%l1qp_inform%status = GALAHAD_error_unknown_storage
       GO TO 900
     END SELECT

!  record the numbers of entries in H and A, as the solver may change
!  data%prob%H%ne and data%prob%A%ne

     data%h_ne = data%prob%H%ne
     data%a_ne = data%prob%A%ne

!  record the sparsity patterns of H and A, as the penalty reformulation
!  used when control%rho > 0 returns them with their entries reordered

     CALL L1QP_record_pattern( data%prob%H, n, n, data%h_ne,                   &
                               data%H_row_import, data%H_col_import,           &
                               data%H_ptr_import, 'H', data )
     IF ( data%l1qp_inform%status /= 0 ) GO TO 900
     CALL L1QP_record_pattern( data%prob%A, m, n, data%a_ne,                   &
                               data%A_row_import, data%A_col_import,           &
                               data%A_ptr_import, 'A', data )
     IF ( data%l1qp_inform%status /= 0 ) GO TO 900
     status = GALAHAD_ok
     RETURN

!  error returns

 900 CONTINUE
     status = data%l1qp_inform%status
     RETURN

!  End of subroutine L1QP_import

     END SUBROUTINE L1QP_import

!-  G A L A H A D -  L 1 Q P _ r e s e t _ c o n t r o l  S U B R O U T I N E -

     SUBROUTINE L1QP_reset_control( control, data, status )

!  reset control parameters after import if required.
!  See L1QP_solve for a description of the required arguments

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( L1QP_control_type ), INTENT( IN ) :: control
     TYPE ( L1QP_full_data_type ), INTENT( INOUT ) :: data
     INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status

!  set control in internal data

     data%l1qp_control = control

!  flag a successful call

     status = GALAHAD_ok
     RETURN

!  end of subroutine L1QP_reset_control

     END SUBROUTINE L1QP_reset_control

!*-*-*-  G A L A H A D -  L 1 Q P _ s o l v e _ q p  S U B R O U T I N E  -*-*-*

     SUBROUTINE L1QP_solve_qp( data, status, H_val, G, f, A_val, C_l, C_u,     &
                              X_l, X_u, X, C, Y, Z, X_stat, C_stat )

!  solve the quadratic programming problem whose structure was previously
!  imported. See L1QP_solve for a description of the required arguments.

!--------------------------------
!   D u m m y   A r g u m e n t s
!--------------------------------

!  data is a scalar variable of type L1QP_full_data_type used for internal data
!
!  status is a scalar variable of type default intege that indicates the
!   success or otherwise of the import. If status = 0, the solve was succesful.
!   For other values see, l1qp_solve above.
!
!  H_val is a rank-one array of type default real, that holds the values
!   of the  lower triangular part of the Hessian H in the storage scheme
!   specified in l1qp_import.
!
!  G is a rank-one array of dimension n and type default
!   real, that holds the vector of linear terms of the objective, g.
!   The j-th component of G, j = 1, ... , n, contains (g)_j.
!
!  f is a scalar of type default real, that holds the constant term, f,
!   of the objective.
!
!  A_val is a rank-one array of type default real, that holds the values
!   of the Jacobian A in the storage scheme specified in l1qp_import.
!
!  C_l, C_u are rank-one arrays of dimension m, that hold the values of
!   the lower and upper bounds, c_l and c_u, on the general linear constraints.
!   Any bound c_l(i) or c_u(i) larger than or equal to control%infinity in
!   absolute value will be regarded as being infinite (see the entry
!   control%infinity). Thus, an infinite lower bound may be specified by
!   setting the appropriate component of C_l to a value smaller than
!   -control%infinity, while an infinite upper bound can be specified by
!   setting the appropriate element of C_u to a value larger than
!   control%infinity.
!
!  X_l, X_u are rank-one arrays of dimension n, that hold the values of
!   the lower and upper bounds, c_l and c_u, on the variables x.
!   Any bound x_l(i) or x_u(i) larger than or equal to control%infinity in
!   absolute value will be regarded as being infinite (see the entry
!   control%infinity). Thus, an infinite lower bound may be specified by
!   setting the appropriate component of X_l to a value smaller than
!   -control%infinity, while an infinite upper bound can be specified by
!   setting the appropriate element of X_u to a value larger than
!   control%infinity.
!
!  X is a rank-one array of dimension n and type default
!   real, that holds the vector of the primal variables, x.
!   The j-th component of X, j = 1, ... , n, contains (x)_j.
!
!  Y is a rank-one array of dimension m and type default
!   real, that holds the vector of the Lagrange multipliers, y.
!   The i-th component of Y, i = 1, ... , m, contains (y)_i.
!
!  Z is a rank-one array of dimension n and type default
!   real, that holds the vector of the dual variables, z.
!   The j-th component of Z, j = 1, ... , n, contains (z)_j.
!
!  X_stat is a rank-one array of dimension n and type default integer,
!   that may be set by the user on entry to indicate which of the variables
!   are to be included in the initial working set. If this facility is
!   required, the component control%cold_start must be set to 0 on entry;
!   X_stat need not be set if control%cold_start is nonzero. On exit,
!   X_stat will indicate which constraints are in the final working set.
!   Possible entry/exit values are
!   X_stat( i ) < 0, the i-th bound constraint is in the working set,
!                    on its lower bound,
!               > 0, the i-th bound constraint is in the working set
!                    on its upper bound, and
!               = 0, the i-th bound constraint is not in the working set
!
!  C_stat is a rank-one array of dimension m and type default integer,
!   that may be set by the user on entry to indicate which of the constraints
!   are to be included in the initial working set. If this facility is
!   required, the component control%cold_start must be set to 0 on entry;
!   C_stat need not be set if control%cold_start is nonzero. On exit,
!   C_stat will indicate which constraints are in the final working set.
!   Possible entry/exit values are
!   C_stat( i ) < 0, the i-th constraint is in the working set,
!                    on its lower bound,
!               > 0, the i-th constraint is in the working set
!                    on its upper bound, and
!               = 0, the i-th constraint is not in the working set

     INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status
     TYPE ( L1QP_full_data_type ), INTENT( INOUT ) :: data
     REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( IN ) :: H_val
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

     IF ( COUNT( G( : n ) == 0.0_rp_ ) == n ) THEN
       data%prob%gradient_kind = 0
     ELSE IF ( COUNT( G( : n ) == 1.0_rp_ ) == n ) THEN
       data%prob%gradient_kind = 1
     ELSE
       data%prob%gradient_kind = 2
       array_name = 'l1qp: data%prob%G'
       CALL SPACE_resize_array( n, data%prob%G,                                &
              data%l1qp_inform%status, data%l1qp_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal =                                         &
                data%l1qp_control%deallocate_error_fatal,                      &
              exact_size = data%l1qp_control%space_critical,                   &
              bad_alloc = data%l1qp_inform%bad_alloc,                          &
              out = data%l1qp_control%error )
       IF ( data%l1qp_inform%status /= 0 ) GO TO 900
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

!  restore the sparsity patterns of H and A recorded by L1QP_import, so
!  that the entries are in the order in which their values are given

     CALL L1QP_restore_pattern( data%prob%H, n, n, data%h_ne,                  &
                                data%H_row_import, data%H_col_import,          &
                                data%H_ptr_import )
     CALL L1QP_restore_pattern( data%prob%A, m, n, data%a_ne,                  &
                                data%A_row_import, data%A_col_import,          &
                                data%A_ptr_import )

!  save the Hessian entries

     data%prob%H%ne = data%h_ne
     IF ( data%h_ne > 0 ) data%prob%H%val( : data%h_ne ) = H_val( : data%h_ne )

!  save the constraint Jacobian entries

     data%prob%A%ne = data%a_ne
     IF ( data%a_ne > 0 ) data%prob%A%val( : data%a_ne ) = A_val( : data%a_ne )

!  call the solver

     CALL L1QP_solve( data%prob, data%l1qp_data, data%l1qp_control,            &
                      data%l1qp_inform, C_stat = C_stat, X_stat = X_stat )

!  recover the optimal primal and dual variables, Lagrange multipliers and
!  constraint values

     X( : n ) = data%prob%X( : n )
     Z( : n ) = data%prob%Z( : n )
     Y( : m ) = data%prob%Y( : m )
     C( : m ) = data%prob%C( : m )

     status = data%l1qp_inform%status
     RETURN

!  error returns

 900 CONTINUE
     status = data%l1qp_inform%status
     RETURN

!  End of subroutine L1QP_solve_qp

     END SUBROUTINE L1QP_solve_qp

!-*-*-*-   L 1 Q P _ R E C O R D _ P A T T E R N   S U B R O U T I N E   -*-*-*-

     SUBROUTINE L1QP_record_pattern( MAT, m, n, ne, ROW, COL, PTR, name,       &
                                     data )

!  record the row indices, column indices and starting addresses that
!  define the sparsity pattern of the m by n matrix MAT, with ne entries,
!  as stored by L1QP_import. Nothing is recorded for dense, diagonal or
!  other matrices that have no explicit pattern

!  Dummy arguments

     TYPE ( SMT_type ), INTENT( IN ) :: MAT
     INTEGER ( KIND = ip_ ), INTENT( IN ) :: m, n, ne
     INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: ROW, COL, PTR
     CHARACTER ( LEN = 1 ), INTENT( IN ) :: name
     TYPE ( L1QP_full_data_type ), INTENT( INOUT ) :: data

!  Local variables

     LOGICAL :: row_needed, col_needed
     INTEGER ( KIND = ip_ ) :: lptr
     CHARACTER ( LEN = 80 ) :: array_name

     data%l1qp_inform%status = GALAHAD_ok
     SELECT CASE ( SMT_get( MAT%type ) )
     CASE ( 'COORDINATE' )
       row_needed = .TRUE. ; col_needed = .TRUE. ; lptr = 0
     CASE ( 'SPARSE_BY_ROWS' )
       row_needed = .FALSE. ; col_needed = .TRUE. ; lptr = m + 1
     CASE ( 'SPARSE_BY_COLUMNS' )
       row_needed = .TRUE. ; col_needed = .FALSE. ; lptr = n + 1
     CASE DEFAULT
       RETURN
     END SELECT

     IF ( row_needed .AND. ne > 0 ) THEN
       array_name = 'l1qp: data%' // name // '_row_import'
       CALL SPACE_resize_array( ne, ROW,                                       &
              data%l1qp_inform%status, data%l1qp_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal =                                         &
                data%l1qp_control%deallocate_error_fatal,                      &
              exact_size = data%l1qp_control%space_critical,                   &
              bad_alloc = data%l1qp_inform%bad_alloc,                          &
              out = data%l1qp_control%error )
       IF ( data%l1qp_inform%status /= 0 ) RETURN
       ROW( : ne ) = MAT%row( : ne )
     END IF

     IF ( col_needed .AND. ne > 0 ) THEN
       array_name = 'l1qp: data%' // name // '_col_import'
       CALL SPACE_resize_array( ne, COL,                                       &
              data%l1qp_inform%status, data%l1qp_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal =                                         &
                data%l1qp_control%deallocate_error_fatal,                      &
              exact_size = data%l1qp_control%space_critical,                   &
              bad_alloc = data%l1qp_inform%bad_alloc,                          &
              out = data%l1qp_control%error )
       IF ( data%l1qp_inform%status /= 0 ) RETURN
       COL( : ne ) = MAT%col( : ne )
     END IF

     IF ( lptr > 0 ) THEN
       array_name = 'l1qp: data%' // name // '_ptr_import'
       CALL SPACE_resize_array( lptr, PTR,                                     &
              data%l1qp_inform%status, data%l1qp_inform%alloc_status,          &
              array_name = array_name,                                         &
              deallocate_error_fatal =                                         &
                data%l1qp_control%deallocate_error_fatal,                      &
              exact_size = data%l1qp_control%space_critical,                   &
              bad_alloc = data%l1qp_inform%bad_alloc,                          &
              out = data%l1qp_control%error )
       IF ( data%l1qp_inform%status /= 0 ) RETURN
       PTR( : lptr ) = MAT%ptr( : lptr )
     END IF
     RETURN

!  End of subroutine L1QP_record_pattern

     END SUBROUTINE L1QP_record_pattern

!-*-*-*-  L 1 Q P _ R E S T O R E _ P A T T E R N   S U B R O U T I N E  -*-*-*-

     SUBROUTINE L1QP_restore_pattern( MAT, m, n, ne, ROW, COL, PTR )

!  restore the sparsity pattern of the m by n matrix MAT, with ne entries,
!  from the row indices, column indices and starting addresses recorded by
!  L1QP_record_pattern. The arrays of MAT are at least as long as when the
!  pattern was recorded

!  Dummy arguments

     TYPE ( SMT_type ), INTENT( INOUT ) :: MAT
     INTEGER ( KIND = ip_ ), INTENT( IN ) :: m, n, ne
     INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: ROW, COL, PTR

     SELECT CASE ( SMT_get( MAT%type ) )
     CASE ( 'COORDINATE' )
       IF ( ne > 0 ) THEN
         MAT%row( : ne ) = ROW( : ne )
         MAT%col( : ne ) = COL( : ne )
       END IF
     CASE ( 'SPARSE_BY_ROWS' )
       MAT%ptr( : m + 1 ) = PTR( : m + 1 )
       IF ( ne > 0 ) MAT%col( : ne ) = COL( : ne )
     CASE ( 'SPARSE_BY_COLUMNS' )
       MAT%ptr( : n + 1 ) = PTR( : n + 1 )
       IF ( ne > 0 ) MAT%row( : ne ) = ROW( : ne )
     END SELECT
     RETURN

!  End of subroutine L1QP_restore_pattern

     END SUBROUTINE L1QP_restore_pattern

!-*-  G A L A H A D -  L 1 Q P _ i n f o r m a t i o n  S U B R O U T I N E  -*-

     SUBROUTINE L1QP_information( data, inform, status )

!  return solver information during or after solution by L1QP
!  See L1QP_solve for a description of the required arguments

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( L1QP_full_data_type ), INTENT( INOUT ) :: data
     TYPE ( L1QP_inform_type ), INTENT( OUT ) :: inform
     INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status

!  recover inform from internal data

     inform = data%l1qp_inform

!  flag a successful call

     status = GALAHAD_ok
     RETURN

!  end of subroutine L1QP_information

     END SUBROUTINE L1QP_information

!  End of module L1QP

   END MODULE GALAHAD_L1QP_precision
