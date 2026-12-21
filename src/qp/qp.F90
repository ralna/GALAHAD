! THIS VERSION: GALAHAD 5.6 - 2026-12-21 AT 16:08 GMT.
! SPDX-License-Identifier: BSD-3-Clause

#include "galahad_modules.h"

!-*-*-*-*-*-*-*-*-*-*-  G A L A H A D _ Q P    M O D U L E  -*-*-*-*-*-*-*-*-*-

!  Copyright reserved, Gould/Orban/Toint, for GALAHAD productions
!  Principal author: Nick Gould

!  History -
!   originally released in GALAHAD Version 2.4. January 5th 2011
!   expanded to handle multiple external solvers, Version 5.6, July 28th 2026

!  For full documentation, see
!   http://galahad.rl.ac.uk/galahad-www/specs.html

   MODULE GALAHAD_QP_precision

!     ------------------------------------------------
!     |                                              |
!     | Minimize the quadratic objective function    |
!     |                                              |
!     |  1/2 x^T H x + g^T x + f                     |
!     |                                              |
!     | or linear/seprable objective function        |
!     |                                              |
!     |  1/2 || W * ( x - x^0 ) ||_2^2 + g^T x + f   |
!     |                                              |
!     | subject to the linear constraints and bounds |
!     |                                              |
!     |          c_l <= A x <= c_u                   |
!     |          x_l <=  x <= x_u                    |
!     |                                              |
!     | for some posibly indefinite Hessian H or     |
!     | (possibly zero) diagonal matrix W using a    |
!     | variety of methods. This provides a generic  |
!     | interface to all GALAHAD and many other      |
!     | external (if they are available) QP routines |
!     |                                              |
!     ------------------------------------------------

      USE GALAHAD_KINDS_precision, ONLY: i4_, ip_, rp_
      USE GALAHAD_CLOCK, ONLY: CLOCK_time
      USE GALAHAD_STRING, ONLY: STRING_lower_word, STRING_upper_case
      USE GALAHAD_SYMBOLS, ONLY: ACTIVE => GALAHAD_ACTIVE,                     &
                                 GALAHAD_ok,                                   &
                                 GALAHAD_error_allocate,                       &
                                 GALAHAD_error_deallocate,                     &
                                 GALAHAD_error_restrictions,                   &
                                 GALAHAD_error_optional,                       &
                                 GALAHAD_error_unknown_storage,                &
                                 GALAHAD_error_primal_infeasible,              &
                                 GALAHAD_error_factorization,                  &
                                 GALAHAD_error_unbounded,                      &
                                 GALAHAD_error_ill_conditioned,                &
                                 GALAHAD_no_progress,                          &
                                 GALAHAD_error_tiny_step,                      &
                                 GALAHAD_error_max_iterations,                 &
                                 GALAHAD_error_inertia,                        &
                                 GALAHAD_error_scale,                          &
                                 GALAHAD_error_real_ws,                        &
                                 GALAHAD_error_presolve,                       &
                                 GALAHAD_error_qpa,                            &
                                 GALAHAD_error_qpb,                            &
                                 GALAHAD_error_qpc,                            &
                                 GALAHAD_error_cqp,                            &
                                 GALAHAD_error_dqp,                            &
                                 GALAHAD_error_cdqp,                           &
                                 GALAHAD_error_unknown_solver,                 &
                                 GALAHAD_error_file,                           &
                                 GALAHAD_error_io,                             &
                                 GALAHAD_error_bpmpd,                          &
                                 GALAHAD_error_bqpd,                           &
                                 GALAHAD_error_clarabel,                       &
                                 GALAHAD_error_highs,                          &
                                 GALAHAD_error_naglib,                         &
                                 GALAHAD_error_osqp,                           &
                                 GALAHAD_error_qpalm,                          &
                                 GALAHAD_error_qpoases,                        &
                                 GALAHAD_error_scs,                            &
                                 GALAHAD_warning_inaccurate_solution,          &
                                 GALAHAD_unavailable_solver,                   &
                                 GALAHAD_no_licence 
      USE GALAHAD_SPACE_precision, ONLY: SPACE_resize_array, SPACE_dealloc_array
      USE GALAHAD_SPECFILE_precision, ONLY: SPECFILE_item_type, SPECFILE_read, &
                                            SPECFILE_assign_value
      USE GALAHAD_SMT_precision, ONLY: SMT_type, SMT_get, SMT_put
      USE GALAHAD_QPT_precision, ONLY: QPT_problem_type, QPT_keyword_A,        &
                                       QPT_keyword_H, QPT_summarize_problem
      USE GALAHAD_QPD_precision, ONLY: QPD_data_type, QPD_SIF
      USE GALAHAD_SORT_precision, ONLY: SORT_reorder_by_rows
      USE GALAHAD_SCALE_precision, ONLY: SCALE_control_type,                   &
                                         SCALE_inform_type,                    &
                                         SCALE_initialize,                     &
                                         SCALE_read_specfile,                  &
                                         SCALE_get, SCALE_apply,               &
                                         SCALE_recover, SCALE_terminate
      USE GALAHAD_PRESOLVE_precision, ONLY: PRESOLVE_control_type,             &
                                            PRESOLVE_inform_type,              &
                                            PRESOLVE_initialize,               &
                                            PRESOLVE_read_specfile,            &
                                            PRESOLVE_apply, PRESOLVE_restore,  &
                                            PRESOLVE_terminate
      USE GALAHAD_MOP_precision, ONLY: mop_AX
      USE GALAHAD_CONVERT_precision
      USE GALAHAD_QPA_precision, ONLY: QPA_control_type, QPA_inform_type,      &
                                       QPA_initialize, QPA_read_specfile,      &
                                       QPA_solve, QPA_terminate
      USE GALAHAD_QPB_precision, ONLY: QPB_control_type, QPB_inform_type,      &
                                       QPB_initialize, QPB_read_specfile,      &
                                       QPB_solve, QPB_terminate
      USE GALAHAD_QPC_precision, ONLY: QPC_control_type, QPC_inform_type,      &
                                       QPC_initialize, QPC_read_specfile,      &
                                       QPC_solve, QPC_terminate
      USE GALAHAD_CQP_precision, ONLY: CQP_control_type, CQP_inform_type,      &
                                       CQP_initialize, CQP_read_specfile,      &
                                       CQP_solve, CQP_terminate
      USE GALAHAD_DQP_precision, ONLY: DQP_control_type, DQP_inform_type,      &
                                       DQP_initialize, DQP_read_specfile,      &
                                       DQP_solve, DQP_terminate
      USE GALAHAD_CDQP_precision, ONLY: CDQP_control_type, CDQP_inform_type,   &
                                        CDQP_initialize, CDQP_read_specfile,   &
                                        CDQP_solve, CDQP_terminate
      USE GALAHAD_LMS_precision, ONLY: LMS_apply_lbfgs
      USE GALAHAD_BPMPD_precision, ONLY: BPMPD_data_type, BPMPD_control_type,  &
                                        BPMPD_inform_type, BPMPD_initialize,   &
                                        BPMPD_solve, BPMPD_terminate
      USE GALAHAD_BQPD_precision, ONLY: BQPD_data_type, BQPD_control_type,     &
                                        BQPD_inform_type, BQPD_initialize,     &
                                        BQPD_solve, BQPD_terminate
      USE GALAHAD_HIGHS_precision, ONLY: HIGHS_data_type, HIGHS_control_type,  &
                                         HIGHS_inform_type, HIGHS_initialize,  &
                                         HIGHS_solve, HIGHS_terminate
      USE GALAHAD_NAGLIB_precision, ONLY: E04NQF_control_type,                 &
                                          E04NQF_inform_type,                  &
                                          E04NQF_data_type, E04NQF_initialize, &
                                          E04NQF_solve, E04NQF_terminate
!                                          E04NPF, E04NQF, E04NRF, E04NTF,     &
!                                          X04AAF, X04ACF, X04ADF,             &
!                                          E04NQF_transfer_control
      USE GALAHAD_OSQP_precision, ONLY: OSQP_data_type, OSQP_control_type,     &
                                        OSQP_inform_type, OSQP_initialize,     &
                                        OSQP_solve, OSQP_terminate
      USE GALAHAD_QPALM_precision, ONLY: QPALM_data_type, QPALM_control_type,  &
                                         QPALM_inform_type, QPALM_initialize,  &
                                         QPALM_solve, QPALM_terminate
      USE GALAHAD_QPOASES_precision, ONLY: QPOASES_data_type,                  &
                                           QPOASES_control_type,               &
                                           QPOASES_inform_type,                &
                                           QPOASES_initialize,                 &
                                           QPOASES_solve, QPOASES_terminate
      USE GALAHAD_QPT_CLARABEL_precision, ONLY: CLARABEL_data_type,            &
                                                CLARABEL_control_type,         &
                                                CLARABEL_inform_type,          &
                                                CLARABEL_initialize,           &
                                                CLARABEL_solve,                &
                                                CLARABEL_terminate
      USE GALAHAD_QPT_SCS_precision, ONLY: SCS_data_type, SCS_control_type,    &
                                           SCS_inform_type, SCS_initialize,    &
                                           SCS_solve, SCS_terminate
      USE GALAHAD_CLP_precision, ONLY: CLP_data_type, CLP_control_type,        &
                                       CLP_inform_type, CLP_initialize,        &
                                       CLP_solve, CLP_terminate
      USE GALAHAD_PIQP_precision, ONLY: PIQP_data_type, PIQP_control_type,     &
                                        PIQP_inform_type, PIQP_initialize,     &
                                        PIQP_solve, PIQP_terminate

      IMPLICIT NONE ( TYPE, EXTERNAL )

      PRIVATE 
      PUBLIC :: QP_initialize, QP_read_specfile, QP_solve,                     &
                QP_terminate, QPT_problem_type, SMT_type, SMT_get, SMT_put,    &
                QP_full_initialize, QP_full_terminate, QP_import,              &
                QP_solve_qp, QP_reset_control, QP_information

!----------------------
!   P a r a m e t e r s
!----------------------

      INTEGER ( KIND = ip_ ), PARAMETER :: len_solver = 20
      REAL ( KIND = rp_ ), PARAMETER :: zero = 0.0_rp_
      REAL ( KIND = rp_ ), PARAMETER :: half = 0.5_rp_
      REAL ( KIND = rp_ ), PARAMETER :: one = 1.0_rp_
      REAL ( KIND = rp_ ), PARAMETER :: two = 2.0_rp_
      REAL ( KIND = rp_ ), PARAMETER :: ten = 10.0_rp_
      REAL ( KIND = rp_ ), PARAMETER :: infinity = HUGE( one )
      REAL ( KIND = rp_ ), PARAMETER :: epsmch = EPSILON( one )
      REAL ( KIND = rp_ ), PARAMETER :: f_min = - ten ** 20

!-------------------------------------------------
!  D e r i v e d   t y p e   d e f i n i t i o n s
!-------------------------------------------------

!  - - - - - - - - - - - - - - - - - - - - - - -
!   control derived type with component defaults
!  - - - - - - - - - - - - - - - - - - - - - - -

      TYPE, PUBLIC :: QP_control_type

!   error and warning diagnostics occur on stream error

        INTEGER ( KIND = ip_ ) :: error = 6

!   general output occurs on stream out

        INTEGER ( KIND = ip_ ) :: out = 6

!   the level of output required is specified by print_level

        INTEGER ( KIND = ip_ ) :: print_level = 0

!   scaling is controled by scale. Possible values are:
!     0  no scaling
!     1  scale to try to map all variables and constraints to [0,1]
!     2  normalize rows of K = ( H A(transpose) ) using Curtis and Reid'
!                              ( A      0       )  symmetric method
!     3  normalize rows & columns of A uing Curtis and Reid' unsymmetric method
!     4  normalize rows of A so that each has one-norm close to 1
!     5  normalize rows of K (cf 2) then normalize rows of A (cf 4)
!     6  normalize rows & columns of A (cf 3) then normalize rows of A (cf 4)
!     7  normalize rows & columns using Sinkhorn-Knopp equilibration
!    <0  apply -(scale = 1-7) above but before trying presolve

        INTEGER ( KIND = ip_ ) :: scale = 0

!    specifies the unit number to write generated SIF file describing the
!     current problem

        INTEGER ( KIND = ip_ ) :: sif_file_device = 52

!   any bound larger than infinity in modulus will be regarded as infinite

        REAL ( KIND = rp_ ) :: infinity = ten ** 19

!   if %presolve true, the problem will be simplified by calling GALAHAD's
!     presolve package

        LOGICAL :: presolve = .FALSE.

!   if %convex is true, the problem is known to be convex, and the solver
!     'default' will use CQP rather than QPB. The problem is convex if
!     the Hessian is positive semi-definite. N.B. if %convex is true for a
!     nonconvex problem, CQP may return a point that is not a local minimizer
!     without warning

        LOGICAL :: convex = .FALSE.

!   if %space_critical true, every effort will be made to use as little
!     space as possible. This may result in longer computation time

        LOGICAL :: space_critical = .FALSE.

!   if %deallocate_error_fatal is true, any array/pointer deallocation error
!     will terminate execution. Otherwise, computation will continue

        LOGICAL :: deallocate_error_fatal = .FALSE.

!   if %generate_sif_file is .true. if a SIF file describing the current
!    problem is to be generated

        LOGICAL :: generate_sif_file = .FALSE.

!  name of generated SIF file containing input problem

        CHARACTER ( LEN = 30 ) :: sif_file_name =                              &
         "QPPROB.SIF"  // REPEAT( ' ', 19 )

!  all output lines will be prefixed by %prefix(2:LEN(TRIM(%prefix))-1)
!   where %prefix contains the required string enclosed in
!   quotes, e.g. "string" or 'string'

        CHARACTER ( LEN = 30 ) :: prefix = '""                            '

!  control parameters for SCALE

        TYPE ( SCALE_control_type ) :: SCALE_control

!  control parameters for PRESOLVE

        TYPE ( PRESOLVE_control_type ) :: PRESOLVE_control

!  control parameters for QPA

        TYPE ( QPA_control_type ) :: QPA_control

!  control parameters for QPB

        TYPE ( QPB_control_type ) :: QPB_control

!  control parameters for QPC

        TYPE ( QPC_control_type ) :: QPC_control

!  control parameters for CQP

        TYPE ( CQP_control_type ) :: CQP_control

!  control parameters for DQP

        TYPE ( DQP_control_type ) :: DQP_control

!  control parameters for CDQP

        TYPE ( CDQP_control_type ) :: CDQP_control

!  control parameters for BPMPD

        TYPE ( BPMPD_control_type ) :: BPMPD_control

!  control parameters for BQPD

        TYPE ( BQPD_control_type ) :: BQPD_control

!  control parameters for E04NQF

        TYPE ( E04NQF_control_type ) :: E04NQF_control

!  control parameters for HIGHS

        TYPE ( HIGHS_control_type ) :: HIGHS_control

!  control parameters for OSQP

        TYPE ( OSQP_control_type ) :: OSQP_control

!  control parameters for QPALM

        TYPE ( QPALM_control_type ) :: QPALM_control

!  control parameters for QPOASES

        TYPE ( QPOASES_control_type ) :: QPOASES_control

!  control parameters for CLARABEL

        TYPE ( CLARABEL_control_type ) :: CLARABEL_control

!  control parameters for SCS

        TYPE ( SCS_control_type ) :: SCS_control

!  control parameters for CLP

        TYPE ( CLP_control_type ) :: CLP_control
!  control parameters for PIQP

        TYPE ( PIQP_control_type ) :: PIQP_control

      END TYPE QP_control_type

!  - - - - - - - - - - - - - - - - - - - - - -
!   time derived type with component defaults
!  - - - - - - - - - - - - - - - - - - - - - -

      TYPE, PUBLIC :: QP_time_type

!  the total cpu time spent in the package

        REAL ( KIND = rp_ ) :: total = 0.0

!  the cpu time spent presolving the problem

        REAL ( KIND = rp_ ) :: presolve = 0.0

!  the cpu time spent scaling the problem

        REAL ( KIND = rp_ ) :: scale = 0.0

!  the cpu time spent in the optimization

        REAL ( KIND = rp_ ) :: solve = 0.0

!  the total clock time spent in the package

        REAL ( KIND = rp_ ) :: clock_total = 0.0

!  the clock time spent presolving the problem

        REAL ( KIND = rp_ ) :: clock_presolve = 0.0

!  the clock time spent scaling the problem

        REAL ( KIND = rp_ ) :: clock_scale = 0.0

!  the clock time spent in the optimization

        REAL ( KIND = rp_ ) :: clock_solve = 0.0

      END TYPE QP_time_type

!  - - - - - - - - - - - - - - - - - - - - - - -
!   inform derived type with component defaults
!  - - - - - - - - - - - - - - - - - - - - - - -

      TYPE, PUBLIC :: QP_inform_type

!  return status. See QP_solve for details

        INTEGER ( KIND = ip_ ) :: status = 0

!  the status of the last attempted allocation/deallocation

        INTEGER ( KIND = ip_ ) :: alloc_status = 0

!  the name of the array for which an allocation/deallocation error ocurred

        CHARACTER ( LEN = 80 ) :: bad_alloc = REPEAT( ' ', 80 )

!  the value of the objective function at the best estimate of the solution
!   determined by QP_solve

        REAL ( KIND = rp_ ) :: obj = HUGE( one )

!  the value of the primal infeasibility

        REAL ( KIND = rp_ ) :: primal_infeasibility = HUGE( one )

!  the value of the dual infeasibility

        REAL ( KIND = rp_ ) :: dual_infeasibility = HUGE( one )

!  the value of the complementary slackness

        REAL ( KIND = rp_ ) :: complementary_slackness = HUGE( one )

!  the number of "iterations" required by the selected solver. For QPC and
!  CDQP, this is the sum of the iterations performed by their component
!  solvers (QPA, QPB and CQP for QPC, CQP and DQP for CDQP)

        INTEGER ( KIND = ip_ ) :: iter = - 1

!  timings (see above)

        TYPE ( QP_time_type ) :: time

!  inform parameters for SCALE

        TYPE ( SCALE_inform_type ) :: SCALE_inform

!  inform parameters for PRESOLVE

        TYPE ( PRESOLVE_inform_type ) :: PRESOLVE_inform

!  inform parameters for QPA

        TYPE ( QPA_inform_type ) :: QPA_inform

!  inform parameters for QPB

        TYPE ( QPB_inform_type ) :: QPB_inform

!  inform parameters for QPC

        TYPE ( QPC_inform_type ) :: QPC_inform

!  inform parameters for CQP

        TYPE ( CQP_inform_type ) :: CQP_inform

!  inform parameters for DQP

        TYPE ( DQP_inform_type ) :: DQP_inform

!  inform parameters for CDQP

        TYPE ( CDQP_inform_type ) :: CDQP_inform

!  inform parameters for BPMPD

        TYPE ( BPMPD_inform_type ) :: BPMPD_inform

!  inform parameters for BQPD

        TYPE ( BQPD_inform_type ) :: BQPD_inform

!  inform parameters for E04NQF

        TYPE ( E04NQF_inform_type ) :: E04NQF_inform

!  inform parameters for HiGHS

        TYPE ( HIGHS_inform_type ) :: HIGHS_inform

!  inform parameters for OSQP

        TYPE ( OSQP_inform_type ) :: OSQP_inform

!  inform parameters for QPALM

        TYPE ( QPALM_inform_type ) :: QPALM_inform

!  inform parameters for QPOASES

        TYPE ( QPOASES_inform_type ) :: QPOASES_inform

!  inform parameters for CLARABEL

        TYPE ( CLARABEL_inform_type ) :: CLARABEL_inform

!  inform parameters for SCS

        TYPE ( SCS_inform_type ) :: SCS_inform

!  inform parameters for CLP

        TYPE ( CLP_inform_type ) :: CLP_inform
!  inform parameters for PIQP

        TYPE ( PIQP_inform_type ) :: PIQP_inform

      END TYPE QP_inform_type

!  - - - - - - - - - - - - - - - - - - - - --
!   extended data derived type for CLARABEL
!  - - - - - - - - - - - - - - - - - - - - -

      TYPE, PUBLIC :: QP_CLARABEL_data_type
        LOGICAL :: original_a, original_h
        LOGICAL :: new_structure = .TRUE.
        TYPE ( SMT_type ) :: A, H
      END TYPE QP_CLARABEL_data_type

!  - - - - - - - - - - - - - - - - - -
!   extended data derived type for SCS
!  - - - - - - - - - - - - - - - - - -

      TYPE, PUBLIC :: QP_SCS_data_type
        LOGICAL :: original_a, original_h
        LOGICAL :: new_structure = .TRUE.
        TYPE ( SMT_type ) :: A, H
      END TYPE QP_SCS_data_type

!  - - - - - - - - - - - - - - - - - - - - - - 
!   data derived type with component defaults
!  - - - - - - - - - - - - - - - - - - - - - -

      TYPE, PUBLIC :: QP_data_type
        CHARACTER ( LEN = 20 ) :: qp_solver = "qpc" // REPEAT( ' ', 17 )
!       CHARACTER ( LEN = 30 ) :: a_format = "COORDINATE" // REPEAT( ' ', 20 )
!       CHARACTER ( LEN = 30 ) :: h_format = "COORDINATE" // REPEAT( ' ', 20 )

!  name of linear solver used

        INTEGER ( KIND = ip_ ) :: len_solver = len_solver
        CHARACTER ( LEN = len_solver ) :: solver = REPEAT( ' ', len_solver )
        TYPE ( QPD_data_type ) :: QPD_data
        TYPE ( BPMPD_data_type ) :: BPMPD_data
        TYPE ( BQPD_data_type ) :: BQPD_data
        TYPE ( E04NQF_data_type ) :: E04NQF_data
        TYPE ( HIGHS_data_type ) :: HIGHS_data
        TYPE ( OSQP_data_type ) :: OSQP_data
        TYPE ( QPALM_data_type ) :: QPALM_data
        TYPE ( QPOASES_data_type ) :: QPOASES_data
        TYPE ( CLARABEL_data_type ) :: CLARABEL_data
        TYPE ( SCS_data_type ) :: SCS_data
        TYPE ( CLP_data_type ) :: CLP_data
        TYPE ( PIQP_data_type ) :: PIQP_data
        REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: G_user
      END TYPE QP_data_type

!  - - - - - - - - - - - -
!   full_data derived type
!  - - - - - - - - - - - -

      TYPE, PUBLIC :: QP_full_data_type
        LOGICAL :: f_indexing = .TRUE.
        TYPE ( QP_data_type ) :: QP_data
        TYPE ( QP_control_type ) :: QP_control
        TYPE ( QP_inform_type ) :: QP_inform
        TYPE ( QPT_problem_type ) :: prob
      END TYPE QP_full_data_type

   CONTAINS

!-*-*-*-*-*-   Q P _ I N I T I A L I Z E   S U B R O U T I N E   -*-*-*-*-*

      SUBROUTINE QP_initialize( solver, data, control, inform )

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-
!
!  Default control data for QP. This routine should be called before QP_solve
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

      CHARACTER ( LEN = * ), INTENT( IN ) :: solver
      TYPE ( QP_data_type ), INTENT( INOUT ) :: data
      TYPE ( QP_control_type ), INTENT( OUT ) :: control
      TYPE ( QP_inform_type ), INTENT( OUT ) :: inform

!  Set control parameters

      CALL SCALE_initialize( data%QPD_data%SCALE_data, control%SCALE_control,  &
                             inform%SCALE_inform )
      control%SCALE_control%prefix    = '" - SCALE:"                   '
      CALL PRESOLVE_initialize( control%PRESOLVE_control,                      &
                                inform%PRESOLVE_inform,                        &
                                data%QPD_data%PRESOLVE_data )
!     control%PRESOLVE_control%prefix = '" - PRESOLVE:"                '

!  initialize solver-specific controls

!  record the name of the solver, in lower case so that it may be given
!  in either case

      data%len_solver = MIN( LEN_TRIM( solver ), len_solver )
      data%solver = REPEAT( ' ', len_solver )
      data%solver( 1 : data%len_solver ) = solver( 1 : data%len_solver )
      CALL STRING_lower_word( data%solver )
      SELECT CASE( TRIM( data%solver ) )

!  = default: CQP or QPB, chosen when the problem is known =

      CASE ( 'default', '' )
        CALL QPB_initialize( data%QPD_data, control%QPB_control,               &
                             inform%QPB_inform )
        control%QPB_control%prefix = '" - QPB:"                     '
        CALL CQP_initialize( data%QPD_data, control%CQP_control,               &
                             inform%CQP_inform  )
        control%CQP_control%prefix = '" - CQP:"                     '

!  = QPA =

      CASE ( 'qpa', 'QPA' )
        CALL QPA_initialize( data%QPD_data, control%QPA_control,               &
                             inform%QPA_inform )
        control%QPA_control%prefix = '" - QPA:"                     '
      
!  = QPB =

      CASE ( 'qpb', 'QPB' )
        CALL QPB_initialize( data%QPD_data, control%QPB_control,               &
                             inform%QPB_inform )
        control%QPB_control%prefix = '" - QPB:"                     '

!  = QPC =

      CASE ( 'qpc', 'QPC' )
        CALL QPC_initialize( data%QPD_data, control%QPC_control,               &
                             inform%QPC_inform  )
        control%QPC_control%prefix = '" - QPC:"                     '

!  = CQP =

      CASE ( 'cqp', 'CQP' )
        CALL CQP_initialize( data%QPD_data, control%CQP_control,               &
                             inform%CQP_inform  )
        control%CQP_control%prefix = '" - CQP:"                     '

!  = DQP =

      CASE ( 'dqp', 'DQP' )
        CALL DQP_initialize( data%QPD_data, control%DQP_control,               &
                             inform%DQP_inform  )
        control%DQP_control%prefix = '" - DQP:"                     '

!  = CDQP =

      CASE ( 'cdqp', 'CDQP' )
        CALL CDQP_initialize( data%QPD_data, control%CDQP_control,             &
                              inform%CDQP_inform  )
        control%CDQP_control%prefix = '" - CDQP:"                    '

!  == BPMPD ==

      CASE ( 'bpmpd', 'BPMPD' )
        CALL BPMPD_initialize( data%BPMPD_data, control%BPMPD_control,         &
                               inform%BPMPD_inform )

!  == BQPD ==

      CASE ( 'bqpd', 'BQPD' )
        CALL BQPD_initialize( data%BQPD_data, control%BQPD_control,            &
                              inform%BQPD_inform )

!  == E04NQF ==

      CASE ( 'e04nqf', 'E04NQF' )
        CALL E04NQF_initialize( data%E04NQF_data, control%E04NQF_control,      &
                                inform%E04NQF_inform )

!  == HIGHS ==

      CASE ( 'highs', 'HIGHS', 'HiGHS' )
        CALL HIGHS_initialize( data%HIGHS_data, control%HIGHS_control,         &
                              inform%HIGHS_inform )

!  == OSQP ==

      CASE ( 'osqp', 'OSQP' )
        CALL OSQP_initialize( data%OSQP_data, control%OSQP_control,            &
                              inform%OSQP_inform )
        control%OSQP_control%settings%verbose = 0
        control%OSQP_control%settings%linsys_solver = 1

!  == QPALM ==

      CASE ( 'qpalm', 'QPALM' )
        CALL QPALM_initialize( data%QPALM_data, control%QPALM_control,         &
                               inform%QPALM_inform )
        control%QPALM_control%settings%verbose = 0

!  == QPOASES ==

      CASE ( 'qpoases', 'QPOASES' )
        CALL QPOASES_initialize( data%QPOASES_data, control%QPOASES_control,   &
                                 inform%QPOASES_inform )

!  == CLARABEL ==

      CASE ( 'clarabel', 'CLARABEL', 'Clarabel' )
        CALL CLARABEL_initialize( data%CLARABEL_data,                          &
                                  control%CLARABEL_control,                    &
                                  inform%CLARABEL_inform )

!  == SCS ==

      CASE ( 'scs', 'SCS' )
        CALL SCS_initialize( data%SCS_data, control%SCS_control,               &
                             inform%SCS_inform )

!  == CLP ==

      CASE ( 'clp', 'CLP' )
        CALL CLP_initialize( data%CLP_data, control%CLP_control,               &
                             inform%CLP_inform )
!  == PIQP ==

      CASE ( 'piqp', 'PIQP' )
        CALL PIQP_initialize( data%PIQP_data, control%PIQP_control,            &
                              inform%PIQP_inform )

!  = unknown solver =

      CASE DEFAULT
        inform%status = GALAHAD_error_unknown_solver
        RETURN
      END SELECT

      inform%status = GALAHAD_ok

      RETURN

!  End of QP_initialize

      END SUBROUTINE QP_initialize

!-*-*-*-*-   Q P _ R E A D _ S P E C F I L E  S U B R O U T I N E   -*-*-*-

      SUBROUTINE QP_read_specfile( control, device, alt_specname )

!  Reads the content of a specification file, and performs the assignment of
!  values associated with given keywords to the corresponding control parameters

!  The defauly values as given by QP_initialize could (roughly)
!  have been set as:

! BEGIN QP SPECIFICATIONS (DEFAULT)
!  error-printout-device                             6
!  printout-device                                   6
!  print-level                                       0
!  scale-problem                                     0
!  sif-file-device                                   52
!  infinity-value                                    1.0D+19
!  pre-solve-problem                                 F
!  convex-problem                                    F
!  space-critical                                    F
!  deallocate-error-fatal                            F
!  generate-sif-file                                 F
!  sif-file-name                                     QPPROB.SIF
!  output-line-prefix                                ""
! END QP SPECIFICATIONS (DEFAULT)

!  Dummy arguments

      TYPE ( QP_control_type ), INTENT( INOUT ) :: control
      INTEGER ( KIND = ip_ ), INTENT( IN ) :: device
      CHARACTER( LEN = * ), OPTIONAL :: alt_specname


!  Programming: Nick Gould and Ph. Toint, January 2002.

!  Local variables

      INTEGER ( KIND = ip_ ), PARAMETER :: error = 1
      INTEGER ( KIND = ip_ ), PARAMETER :: out = error + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: print_level = out + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: scale = print_level + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: sif_file_device = scale + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: infinity = sif_file_device + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: presolve = infinity + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: convex = presolve + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: space_critical = convex + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: deallocate_error_fatal              &
                                             = space_critical + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: generate_sif_file                   &
                                             = deallocate_error_fatal + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: sif_file_name = generate_sif_file + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: prefix = sif_file_name + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: lspec = prefix
      CHARACTER( LEN = 4 ), PARAMETER :: specname = 'QP'
      TYPE ( SPECFILE_item_type ), DIMENSION( lspec ) :: spec
      TYPE ( PRESOLVE_inform_type ) :: PRESOLVE_inform

!  Define the keywords

!  Integer key-words

      spec( error )%keyword = 'error-printout-device'
      spec( out )%keyword = 'printout-device'
      spec( print_level )%keyword = 'print-level'
      spec( scale )%keyword = 'scale-problem'
      spec( sif_file_device )%keyword = 'sif-file-device'

!  Real key-words

      spec( infinity )%keyword = 'infinity-value'

!  Logical key-words

      spec( presolve )%keyword = 'pre-solve-problem'
      spec( convex )%keyword = 'convex-problem'
      spec( space_critical )%keyword = 'space-critical'
      spec( deallocate_error_fatal )%keyword = 'deallocate-error-fatal'
      spec( generate_sif_file )%keyword = 'generate-sif-file'

!  Character key-words

      spec( sif_file_name )%keyword = 'sif-file-name'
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
     CALL SPECFILE_assign_value( spec( scale ),                                &
                                 control%scale,                                &
                                 control%error )
     CALL SPECFILE_assign_value( spec( sif_file_device ),                      &
                                 control%sif_file_device,                      &
                                 control%error )

!  Set real values

     CALL SPECFILE_assign_value( spec( infinity ),                             &
                                 control%infinity,                             &
                                 control%error )
!  Set logical values

     CALL SPECFILE_assign_value( spec( presolve ),                             &
                                 control%presolve,                             &
                                 control%error )
     CALL SPECFILE_assign_value( spec( convex ),                               &
                                 control%convex,                               &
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

!  Set character values

     CALL SPECFILE_assign_value( spec( sif_file_name ),                        &
                                 control%sif_file_name,                        &
                                 control%error )
     CALL SPECFILE_assign_value( spec( prefix ),                               &
                                 control%prefix,                               &
                                 control%error )


!  Make sure that inifinity is set consistently

      control%PRESOLVE_control%infinity = control%infinity
      control%QPA_control%infinity = control%infinity
      control%QPB_control%infinity = control%infinity
      control%QPC_control%infinity = control%infinity
      control%CQP_control%infinity = control%infinity
      control%DQP_control%infinity = control%infinity
      control%CDQP_control%infinity = control%infinity

!  Read the specfiles for PRESOLVE, QPA, QPB, QPC, CQP and DQP

      IF ( PRESENT( alt_specname ) ) THEN
        CALL SCALE_read_specfile( control%SCALE_control, device,               &
                              alt_specname = TRIM( alt_specname ) // '-SCALE' )
        CALL PRESOLVE_read_specfile( device, control%PRESOLVE_control,         &
                                     PRESOLVE_inform, alt_specname =           &
                                     TRIM( alt_specname ) // '-PRESOLVE' )
        CALL QPA_read_specfile( control%QPA_control, device,                   &
                                alt_specname = TRIM( alt_specname ) // '-QPA' )
        CALL QPB_read_specfile( control%QPB_control, device,                   &
                                alt_specname = TRIM( alt_specname ) // '-QPB' )
        CALL QPC_read_specfile( control%QPC_control, device,                   &
                                alt_specname = TRIM( alt_specname ) // '-QPC' )
        CALL CQP_read_specfile( control%CQP_control, device,                   &
                                alt_specname = TRIM( alt_specname ) // '-CQP' )
        CALL DQP_read_specfile( control%DQP_control, device,                   &
                                alt_specname = TRIM( alt_specname ) // '-DQP' )
        CALL CDQP_read_specfile( control%CDQP_control, device,                 &
                                alt_specname = TRIM( alt_specname ) // '-CDQP' )
      ELSE
        CALL SCALE_read_specfile( control%SCALE_control, device )
        CALL PRESOLVE_read_specfile( device, control%PRESOLVE_control,         &
                                     PRESOLVE_inform )
        CALL QPA_read_specfile( control%QPA_control, device )
        CALL QPB_read_specfile( control%QPB_control, device )
        CALL QPC_read_specfile( control%QPC_control, device )
        CALL CQP_read_specfile( control%CQP_control, device )
        CALL DQP_read_specfile( control%DQP_control, device )
        CALL CDQP_read_specfile( control%CDQP_control, device )
      END IF

      RETURN

!  End of QP_read_specfile

      END SUBROUTINE QP_read_specfile

!-*-*-*-*-*-*-*-*-*-   Q P _ S O L V E  S U B R O U T I N E   -*-*-*-*-*-*-*

      SUBROUTINE QP_solve( prob, data, control, inform, C_stat, B_stat )

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-
!
!  Minimize the quadratic
!
!        1/2 x^T H x + g^T x + f
!
!  or linear/separable objective
!
!        1/2 || W * ( x - x^0 ) ||_2^2 + g^T x + f
!
!  where
!
!             (c_l)_i <= (Ax)_i <= (c_u)_i , i = 1, .... , m,
!
!  and        (x_l)_i <=   x_i  <= (x_u)_i , i = 1, .... , n,
!
!  where x is a vector of n components ( x_1, .... , x_n ),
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
!    to be solved since the last call to QP_initialize, and .FALSE. if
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
!        feasible region will be found. %WEIGHT (see below) need not be set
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
!       H%type( 1 : 15) = 'SCALED_IDENTITY'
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
!    Four storage formats are permitted:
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
!    ii) sparse, by columns
!
!       In this case, the following must be set:
!
!       A%type( 1 : 14 ) = TRANSFER( 'SPARSE_BY_COLUMS', A%type )
!       A%val( : )   the values of the components of A, stored column by column
!       A%row( : )   the row indices of the components of A
!       A%ptr( : )   pointers to the start of each colum, and past the end of
!                    the last column
!
!    iv) dense, by rows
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
!    However, if scheme (i) is used for input, the output A%row (resp. A%col)
!    will contain the row (resp. column) numbers corresponding to the values in 
!    A%val, and thus in this case the output matrix will be available in both 
!    formats (i) and (ii) or (i) and (iii)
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
!  data is a structure of type QP_data_type which holds private internal data
!
!  control is a structure of type QP_control_type that controls the
!   execution of the subroutine and must be set by the user. Default values for
!   the elements may be set by a call to QP_initialize. See QP_initialize
!   for details
!
!  inform is a structure of type QP_inform_type that provides
!    information on exit from QP_solve. The component status
!    has possible values:
!
!     0 Normal termination with a locally optimal solution.
!
!     2 A solution has been found, but only to reduced accuracy (only for
!       the external solvers Clarabel and SCS).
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
!        prob%A%type in { 'DENSE', 'SPARSE_BY_ROWS', 'COORDINATE' }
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
!                    on its lower bound,
!               > 0, the i-th constraint is likely in the active set
!                    on its upper bound, and
!               = 0, the i-th constraint is likely not in the active set
!
!  B_stat is an optional INTEGER array of length n, which if present will be
!   set on exit to indicate the likely ultimate status of the simple bound
!   constraints. Possible values are
!   B_stat( i ) < 0, the i-th bound constraint is likely in the active set,
!                    on its lower bound,
!               > 0, the i-th bound constraint is likely in the active set
!                    on its upper bound, and
!               = 0, the i-th bound constraint is likely not in the active set
!
! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Dummy arguments

      TYPE ( QPT_problem_type ), INTENT( INOUT ) :: prob
      TYPE ( QP_data_type ), INTENT( INOUT ) :: data
      TYPE ( QP_control_type ), INTENT( IN ) :: control
      TYPE ( QP_inform_type ), INTENT( OUT ) :: inform
      INTEGER ( KIND = ip_ ), INTENT( OUT ), OPTIONAL,                         &
                                             DIMENSION( prob%m ) :: C_stat
      INTEGER ( KIND = ip_ ), INTENT( OUT ), OPTIONAL,                         &
                                             DIMENSION( prob%n ) :: B_stat

!  Local variables

      INTEGER ( KIND = ip_ ) :: i, scale, gradient_kind
      REAL :: time_start, time_now, time_end
      REAL ( KIND = rp_ ) :: clock_start, clock_now, clock_end
      REAL ( KIND = rp_ ) :: val
      LOGICAL :: printi, stat_required, presolve, lbfgs, inaccurate, swap_g
      CHARACTER ( LEN = 80 ) :: array_name
      CHARACTER ( LEN = len_solver ) :: solver
!     CHARACTER ( LEN = 30 ) :: a_format, h_format
      TYPE ( QPA_control_type ) :: QPA_control

!  prefix for all output

      CHARACTER ( LEN = LEN( TRIM( control%prefix ) ) - 2 ) :: prefix
      IF ( LEN( TRIM( control%prefix ) ) > 2 )                                 &
        prefix = control%prefix( 2 : LEN( TRIM( control%prefix ) ) - 1 )

      IF ( control%out > 0 .AND. control%print_level >= 5 )                    &
        WRITE( control%out, "( A, ' entering QP_solve ' )" ) prefix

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

      inform%status = GALAHAD_ok ; inaccurate = .FALSE. ; swap_g = .FALSE.
      stat_required = PRESENT( C_stat ) .AND. PRESENT( B_stat )

!  basic single line of output per iteration

      printi = control%out > 0 .AND. control%print_level >= 1

!  ensure that input parameters are within allowed ranges

      IF ( prob%n < 1 .OR. prob%m < 0 .OR.                                     &
           .NOT. QPT_keyword_A( prob%A%type ) .OR.                             &
           .NOT. QPT_keyword_H( prob%H%type ) ) THEN
        inform%status = GALAHAD_error_restrictions
        IF ( control%error > 0 .AND. control%print_level > 0 )                 &
          WRITE( control%error,                                                &
           "( ' ', /, A, '   **  Error return ', I0, ' from QP ' )" )          &
          prefix, inform%status
        GO TO 800
      END IF

!  if the default solver is required, use CQP if the problem is known to be
!  convex, either because the user says so or because of the structure of
!  its Hessian, and QPB otherwise

      solver = data%solver
      IF ( TRIM( solver ) == 'default' .OR. LEN_TRIM( solver ) == 0 ) THEN
        IF ( control%convex .OR. QP_convex_hessian( prob ) ) THEN
          solver = 'cqp'
        ELSE
          solver = 'qpb'
        END IF
        IF ( printi ) WRITE( control%out,                                      &
          "( A, ' default solver: ', A, ' chosen' )" ) prefix, TRIM( solver )
      END IF

!  is an L-BFGS Hessian used?

      lbfgs = SMT_get( prob%H%type ) == 'LBFGS'

!  record matrix dimensions

      prob%A%m = prob%m ; prob%A%n = prob%n
      prob%H%m = prob%n ; prob%H%n = prob%n

      IF ( SMT_get( prob%H%type ) == 'NONE' .OR.                               &
           SMT_get( prob%H%type ) == 'ZERO' .OR.                               &
           SMT_get( prob%H%type ) == 'IDENTITY' ) THEN
        prob%H%ne = 0
      ELSE IF ( SMT_get( prob%H%type ) == 'SCALED_IDENTITY' ) THEN
        prob%H%ne = 1
      ELSE IF ( SMT_get( prob%H%type ) == 'DIAGONAL' ) THEN
        prob%H%ne = prob%n
      ELSE IF ( SMT_get( prob%H%type ) == 'DENSE' ) THEN
        prob%H%ne = ( prob%n * ( prob%n + 1 ) ) / 2
      ELSE IF ( SMT_get( prob%H%type ) == 'SPARSE_BY_ROWS' ) THEN
        prob%H%ne = prob%H%ptr( prob%n + 1 ) - 1
      END IF
      IF ( SMT_get( prob%A%type ) == 'DENSE' ) THEN
        prob%A%ne = prob%m * prob%n
      ELSE IF ( SMT_get( prob%A%type ) == 'SPARSE_BY_ROWS' ) THEN
        prob%A%ne = prob%A%ptr( prob%m + 1 ) - 1
      END IF

!  if required, write out problem

      IF ( control%out > 0 .AND. control%print_level >= 20 )                   &
        CALL QPT_summarize_problem( control%out, prob )

!  allocate workspace

      array_name = 'qp: data%QPD_data%SH'
      CALL SPACE_resize_array( prob%n, data%QPD_data%SH, inform%status,        &
             inform%alloc_status, array_name = array_name,                     &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

!  -----------------------------
!  scale the problem if required
!  -----------------------------
!write(6,*) ' - scale ', control%scale

      IF ( lbfgs ) THEN ! to do: remove restriction
        scale = 0
      ELSE
        scale = control%scale
      END IF

!  the scaling routines and the external solvers require the gradient to be
!  given explicitly. If it is zero or one, %G is replaced by an appropriate
!  vector for the solve, and the user's %G (and %gradient_kind) are restored
!  on exit

      gradient_kind = prob%gradient_kind
      IF ( gradient_kind == 0 .OR. gradient_kind == 1 ) THEN
        SELECT CASE( TRIM( solver ) )
        CASE ( 'qpa', 'QPA', 'qpb', 'QPB', 'qpc', 'QPC', 'cqp', 'CQP',         &
               'dqp', 'DQP', 'cdqp', 'CDQP' )
          swap_g = scale /= 0
        CASE DEFAULT
          swap_g = .TRUE.
        END SELECT
      END IF
      IF ( swap_g ) THEN
        CALL MOVE_ALLOC( prob%G, data%G_user )
        ALLOCATE( prob%G( prob%n ), STAT = inform%alloc_status )
        IF ( inform%alloc_status /= 0 ) THEN
          CALL MOVE_ALLOC( data%G_user, prob%G ) ; swap_g = .FALSE.
          inform%bad_alloc = 'qp: prob%G' ; GO TO 900
        END IF
        IF ( gradient_kind == 0 ) THEN
          prob%G( : prob%n ) = zero
        ELSE
          prob%G( : prob%n ) = one
        END IF
        prob%gradient_kind = 2
      END IF
      IF ( scale < 0 ) THEN
        CALL CPU_TIME( time_now ) ; CALL CLOCK_time( clock_now )
        CALL SCALE_get( prob, - control%scale,                                 &
                        data%QPD_data%SCALE_trans, data%QPD_data%SCALE_data,   &
                        control%SCALE_control, inform%SCALE_inform )
        IF ( inform%SCALE_inform%status < 0 ) THEN
          IF ( printi ) WRITE( control%out,                                    &
            "( A, '  ERROR return from SCALE (status =', I0, ')' )" )          &
               prefix, inform%SCALE_inform%status
          CALL CPU_TIME( time_end ) ; CALL CLOCK_time( clock_end )
          inform%time%scale = inform%time%scale + time_end - time_now
          inform%time%clock_scale =                                            &
            inform%time%clock_scale + clock_end - clock_now
          inform%status = GALAHAD_error_scale ; GO TO 800
        END IF
        CALL SCALE_apply( prob, data%QPD_data%SCALE_trans,                     &
                          data%QPD_data%SCALE_data,                            &
                          control%SCALE_control, inform%SCALE_inform )
        CALL CPU_TIME( time_end ) ; CALL CLOCK_time( clock_end )
        inform%time%scale = inform%time%scale + time_end - time_now
        inform%time%clock_scale =                                              &
          inform%time%clock_scale + clock_end - clock_now
        IF ( inform%SCALE_inform%status < 0 ) THEN
          IF ( printi ) WRITE( control%out,                                    &
            "( A, '  ERROR return from SCALE (status =', I0, ')' )" )          &
               prefix, inform%SCALE_inform%status
          inform%status = GALAHAD_error_scale ; GO TO 800
        END IF
      END IF

!  if the presolver is to be used, allocate sufficient space

! to do: remove LBFGS restriction
      presolve = control%presolve .AND. .NOT. lbfgs
      IF ( presolve ) THEN
        array_name = 'qp: prob%X_status'
        CALL SPACE_resize_array( prob%n, prob%X_status, inform%status,         &
               inform%alloc_status, array_name = array_name,                   &
               deallocate_error_fatal = control%deallocate_error_fatal,        &
               exact_size = control%space_critical,                            &
               bad_alloc = inform%bad_alloc, out = control%error )
        IF ( inform%status /= GALAHAD_ok ) GO TO 900

        array_name = 'qp: prob%C_status'
        CALL SPACE_resize_array( prob%m, prob%C_status, inform%status,         &
               inform%alloc_status, array_name = array_name,                   &
               deallocate_error_fatal = control%deallocate_error_fatal,        &
               exact_size = control%space_critical,                            &
               bad_alloc = inform%bad_alloc, out = control%error )
        IF ( inform%status /= GALAHAD_ok ) GO TO 900

        array_name = 'qp: prob%Z_l'
        CALL SPACE_resize_array( prob%n, prob%Z_l, inform%status,              &
               inform%alloc_status, array_name = array_name,                   &
               deallocate_error_fatal = control%deallocate_error_fatal,        &
               exact_size = control%space_critical,                            &
               bad_alloc = inform%bad_alloc, out = control%error )
        IF ( inform%status /= GALAHAD_ok ) GO TO 900

        array_name = 'qp: prob%Z_u'
        CALL SPACE_resize_array( prob%n, prob%Z_u, inform%status,              &
               inform%alloc_status, array_name = array_name,                   &
               deallocate_error_fatal = control%deallocate_error_fatal,        &
               exact_size = control%space_critical,                            &
               bad_alloc = inform%bad_alloc, out = control%error )
        IF ( inform%status /= GALAHAD_ok ) GO TO 900

        array_name = 'qp: prob%Y_l'
        CALL SPACE_resize_array( prob%m, prob%Y_l, inform%status,              &
               inform%alloc_status, array_name = array_name,                   &
               deallocate_error_fatal = control%deallocate_error_fatal,        &
               exact_size = control%space_critical,                            &
               bad_alloc = inform%bad_alloc, out = control%error )
        IF ( inform%status /= GALAHAD_ok ) GO TO 900

        array_name = 'qp: prob%Y_u'
        CALL SPACE_resize_array( prob%m, prob%Y_u, inform%status,              &
               inform%alloc_status, array_name = array_name,                   &
               deallocate_error_fatal = control%deallocate_error_fatal,        &
               exact_size = control%space_critical,                            &
               bad_alloc = inform%bad_alloc, out = control%error )
        IF ( inform%status /= GALAHAD_ok ) GO TO 900

        prob%X_status = ACTIVE
        prob%C_status = ACTIVE
        prob%Z_l( : prob%n ) = - control%infinity
        prob%Z_u( : prob%n ) =   control%infinity
        prob%Y_l( : prob%m ) = - control%infinity
        prob%Y_u( : prob%m ) =   control%infinity

!  --------------------
!  presolve if required
!  --------------------

        IF ( printi ) WRITE( control%out,                                      &
         "( A, ' dimensions prior to presolve:',                               &
       &    ' n = ', I0, ', m = ', I0, ', a_ne = ', I0, ', h_ne = ', I0 )" )   &
            prefix, prob%n, prob%m, MAX( 0, prob%A%ne ), MAX( 0, prob%H%ne )

!  overide some defaults

!        control%PRESOLVE_control%c_accuracy =                                 &
!          ten * QP_control%QPB_control%stop_p
!        control%PRESOLVE_control%z_accuracy =                                 &
!          ten * QP_control%QPB_control%stop_d

!  ensure that data will be restored after the presolve

        data%QPD_data%PRESOLVE_control = control%PRESOLVE_control
        data%QPD_data%PRESOLVE_control%get_q = .TRUE.
        data%QPD_data%PRESOLVE_control%get_f = .TRUE.
        data%QPD_data%PRESOLVE_control%get_g = .TRUE.
        data%QPD_data%PRESOLVE_control%get_H = .TRUE.
        data%QPD_data%PRESOLVE_control%get_A = .TRUE.
        data%QPD_data%PRESOLVE_control%get_x = .TRUE.
        data%QPD_data%PRESOLVE_control%get_x_bounds = .TRUE.
        data%QPD_data%PRESOLVE_control%get_z = .TRUE.
        data%QPD_data%PRESOLVE_control%get_z_bounds = .TRUE.
        data%QPD_data%PRESOLVE_control%get_c = .TRUE.
        data%QPD_data%PRESOLVE_control%get_c_bounds = .TRUE.
        data%QPD_data%PRESOLVE_control%get_y = .TRUE.
        data%QPD_data%PRESOLVE_control%get_y_bounds = .TRUE.

!  call the presolver

        CALL CPU_TIME( time_now ) ; CALL CLOCK_time( clock_now )
        CALL PRESOLVE_initialize( data%QPD_data%PRESOLVE_control,              &
                                  inform%PRESOLVE_inform,                      &
                                  data%QPD_data%PRESOLVE_data )
        IF ( inform%PRESOLVE_inform%status < 0 ) THEN
          IF ( printi ) WRITE( control%out,                                    &
            "( A, '  ERROR return from PRESOLVE (status =', I0, ')' )" )       &
               prefix, inform%PRESOLVE_inform%status
          inform%status = GALAHAD_error_presolve ; GO TO 800
        END IF
        CALL PRESOLVE_apply( prob, data%QPD_data%PRESOLVE_control,             &
                             inform%PRESOLVE_inform,                           &
                             data%QPD_data%PRESOLVE_data )
        CALL CPU_TIME( time_end ) ; CALL CLOCK_time( clock_end )
        inform%time%presolve = inform%time%presolve + time_end - time_now
        inform%time%clock_presolve =                                           &
            inform%time%clock_presolve + clock_end - clock_now
        IF ( inform%PRESOLVE_inform%status < 0 ) THEN
          IF ( printi ) WRITE( control%out,                                    &
            "( A, '  ERROR return from PRESOLVE (status =', I0, ')' )" )       &
               prefix, inform%PRESOLVE_inform%status
          inform%status = GALAHAD_error_presolve ; GO TO 800
        END IF

        IF ( SMT_get( prob%H%type ) == 'NONE' .OR.                             &
             SMT_get( prob%H%type ) == 'ZERO' .OR.                             &
             SMT_get( prob%H%type ) == 'IDENTITY' ) THEN
          prob%H%ne = 0
        ELSE IF ( SMT_get( prob%H%type ) == 'SCALED_IDENTITY' ) THEN
          prob%H%ne = 1
        ELSE IF ( SMT_get( prob%H%type ) == 'DIAGONAL' ) THEN
          prob%H%ne = prob%n
        ELSE IF ( SMT_get( prob%H%type ) == 'DENSE' ) THEN
          prob%H%ne = ( prob%n * ( prob%n + 1 ) ) / 2
        ELSE IF ( SMT_get( prob%H%type ) == 'SPARSE_BY_ROWS' ) THEN
          prob%H%ne = prob%H%ptr( prob%n + 1 ) - 1
        END IF

        IF ( SMT_get( prob%A%type ) == 'DENSE' ) THEN
          prob%A%ne = prob%m * prob%n
        ELSE IF ( SMT_get( prob%A%type ) == 'SPARSE_BY_ROWS' ) THEN
          prob%A%ne = prob%A%ptr( prob%m + 1 ) - 1
        END IF

        IF ( printi ) WRITE( control%out,                                      &
          "( A, ' updated dimensions:  n = ', I0,                              &
       &    ', m = ', I0, ', a_ne = ', I0, ', h_ne = ', I0, /,                 &
       &    A, ' preprocessing time = ', F0.2,                                 &
       &    ', number of transformations = ', I0, / )" )                       &
            prefix, prob%n, prob%m, MAX( 0, prob%A%ne ), MAX( 0, prob%H%ne ),  &
            prefix, time_end - time_now, inform%PRESOLVE_inform%nbr_transforms
      END IF

      IF ( prob%n > 0 ) THEN

!  -----------------------------
!  scale the problem if required
!  -----------------------------

        IF ( scale > 0 ) THEN
          CALL CPU_TIME( time_now ) ; CALL CLOCK_time( clock_now )
          CALL SCALE_get( prob, control%scale,                                 &
                          data%QPD_data%SCALE_trans, data%QPD_data%SCALE_data, &
                          control%SCALE_control, inform%SCALE_inform )
          IF ( inform%SCALE_inform%status < 0 ) THEN
            IF ( printi ) WRITE( control%out,                                  &
              "( A, '  ERROR return from SCALE (status =', I0, ')' )" )        &
                 prefix, inform%SCALE_inform%status
            CALL CPU_TIME( time_end ) ; CALL CLOCK_time( clock_end )
            inform%time%scale = inform%time%scale + time_end - time_now
            inform%time%clock_scale =                                          &
              inform%time%clock_scale + clock_end - clock_now
            inform%status = GALAHAD_error_scale ; GO TO 800
          END IF
          CALL SCALE_apply( prob, data%QPD_data%SCALE_trans,                   &
                            data%QPD_data%SCALE_data,                          &
                            control%SCALE_control, inform%SCALE_inform )
          CALL CPU_TIME( time_end ) ; CALL CLOCK_time( clock_end )
          inform%time%scale = inform%time%scale + time_end - time_now
          inform%time%clock_scale =                                            &
            inform%time%clock_scale + clock_end - clock_now
          IF ( inform%SCALE_inform%status < 0 ) THEN
            IF ( printi ) WRITE( control%out,                                  &
              "( A, '  ERROR return from SCALE (status =', I0, ')' )" )        &
                 prefix, inform%SCALE_inform%status
            inform%status = GALAHAD_error_scale ; GO TO 800
          END IF
        END IF

!  ------------------
!  call the optimizer
!  ------------------

!  allocate additional workspace

        IF ( .NOT. stat_required ) THEN
          SELECT CASE( TRIM( solver ) )
          CASE ( 'qpa', 'QPA', 'qpc', 'QPC' )
            array_name = 'qp: data%QPD_data%C_stat'
            CALL SPACE_resize_array( prob%m, data%QPD_data%C_stat,             &
               inform%status, inform%alloc_status, array_name = array_name,    &
               deallocate_error_fatal = control%deallocate_error_fatal,        &
               exact_size = control%space_critical,                            &
               bad_alloc = inform%bad_alloc, out = control%error )
            IF ( inform%status /= GALAHAD_ok ) GO TO 900

            array_name = 'qp: data%QPD_data%B_stat'
            CALL SPACE_resize_array( prob%n, data%QPD_data%B_stat,             &
               inform%status, inform%alloc_status, array_name = array_name,    &
               deallocate_error_fatal = control%deallocate_error_fatal,        &
               exact_size = control%space_critical,                            &
               bad_alloc = inform%bad_alloc, out = control%error )
            IF ( inform%status /= GALAHAD_ok ) GO TO 900
          END SELECT
        END IF

!  apply the slected solver

        CALL CPU_TIME( time_now ) ; CALL CLOCK_time( clock_now )
        SELECT CASE( TRIM( solver ) )

!  == QPA ==

        CASE ( 'qpa', 'QPA' )
          IF ( printi ) WRITE( control%out,                                    &
              "( A, ' ** GALAHAD QPA solver used **' )" ) prefix
          QPA_control = control%QPA_control
          QPA_control%solve_qp = .TRUE.
          IF ( stat_required ) THEN
            CALL QPA_solve( prob, C_stat, B_stat, data%QPD_data,               &
                            QPA_control, inform%QPA_inform )
          ELSE
            CALL QPA_solve( prob, data%QPD_data%C_stat, data%QPD_data%B_stat,  &
                            data%QPD_data, QPA_control, inform%QPA_inform )
          END IF
          IF ( inform%QPA_inform%status /= GALAHAD_ok .AND.                    &
               inform%QPA_inform%status /= GALAHAD_error_ill_conditioned .AND. &
               inform%QPA_inform%status /= GALAHAD_error_tiny_step ) THEN
            IF ( printi ) WRITE( control%out,                                  &
              "( A, ' GALAHAD QPA solve error status = ', I0 )" ) prefix,      &
              inform%QPA_inform%status
            inform%status = GALAHAD_error_qpa ; GO TO 700
          END IF
          inform%iter = inform%QPA_inform%iter

!  == QPB ==

        CASE ( 'qpb', 'QPB' )
          IF ( printi ) WRITE( control%out,                                    &
              "( A, ' ** GALAHAD QPB solver used **' )" ) prefix
          CALL QPB_solve( prob, data%QPD_data, control%QPB_control,            &
                          inform%QPB_inform, C_stat, B_stat )
          IF ( inform%QPB_inform%status /= GALAHAD_ok .AND.                    &
               inform%QPB_inform%status /= GALAHAD_error_ill_conditioned .AND. &
               inform%QPB_inform%status /= GALAHAD_error_tiny_step ) THEN
            IF ( printi ) WRITE( control%out,                                  &
              "( A, ' GALAHAD QPB solve error status = ', I0 )" ) prefix,      &
              inform%QPB_inform%status
            inform%status = GALAHAD_error_qpb ; GO TO 700
          END IF
          inform%iter = inform%QPB_inform%iter

!  == QPC ==

        CASE ( 'qpc', 'QPC' )
          IF ( printi ) WRITE( control%out,                                    &
              "( A, ' ** GALAHAD QPC solver used **' )" ) prefix
          IF ( stat_required ) THEN
            CALL QPC_solve( prob, C_stat, B_stat, data%QPD_data,               &
                            control%QPC_control, inform%QPC_inform )
          ELSE
            CALL QPC_solve( prob, data%QPD_data%C_stat, data%QPD_data%B_stat,  &
                            data%QPD_data, control%QPC_control,                &
                            inform%QPC_inform )
          END IF
          IF ( inform%QPC_inform%status /= GALAHAD_ok .AND.                    &
               inform%QPC_inform%status /= GALAHAD_error_ill_conditioned .AND. &
               inform%QPC_inform%status /= GALAHAD_error_tiny_step ) THEN
            IF ( printi ) WRITE( control%out,                                  &
              "( A, ' GALAHAD QPC solve error status = ', I0 )" ) prefix,      &
              inform%QPC_inform%status
            inform%status = GALAHAD_error_qpc ; GO TO 700
          END IF
          inform%iter = MAX( 0, inform%QPC_inform%QPA_inform%iter ) +          &
                        MAX( 0, inform%QPC_inform%QPB_inform%iter ) +          &
                        MAX( 0, inform%QPC_inform%CQP_inform%iter )

!  == CQP ==

        CASE ( 'cqp', 'CQP' )
          IF ( printi ) WRITE( control%out,                                    &
              "( A, ' ** GALAHAD CQP solver used **' )" ) prefix
          CALL CQP_solve( prob, data%QPD_data, control%CQP_control,            &
                          inform%CQP_inform, C_stat, B_stat )
          IF ( inform%CQP_inform%status /= GALAHAD_ok .AND.                    &
               inform%CQP_inform%status /= GALAHAD_error_ill_conditioned .AND. &
               inform%CQP_inform%status /= GALAHAD_error_tiny_step ) THEN
            IF ( printi ) WRITE( control%out,                                  &
              "( A, ' GALAHAD CQP solve error status = ', I0 )" ) prefix,      &
              inform%CQP_inform%status
            inform%status = GALAHAD_error_cqp ; GO TO 700
          END IF
          inform%iter = inform%CQP_inform%iter

!  == DQP ==

        CASE ( 'dqp', 'DQP' )
          IF ( printi ) WRITE( control%out,                                    &
              "( A, ' ** GALAHAD DQP solver used **' )" ) prefix
          CALL DQP_solve( prob, data%QPD_data, control%DQP_control,            &
                          inform%DQP_inform, C_stat, B_stat )
          IF ( inform%DQP_inform%status /= GALAHAD_ok .AND.                    &
               inform%DQP_inform%status /= GALAHAD_error_ill_conditioned .AND. &
               inform%DQP_inform%status /= GALAHAD_error_tiny_step ) THEN
            IF ( printi ) WRITE( control%out,                                  &
              "( A, ' GALAHAD DQP solve error status = ', I0 )" ) prefix,      &
              inform%DQP_inform%status
            inform%status = GALAHAD_error_dqp ; GO TO 700
          END IF
          inform%iter = inform%DQP_inform%iter

!  == CDQP ==

        CASE ( 'cdqp', 'CDQP' )
          IF ( printi ) WRITE( control%out,                                    &
              "( A, ' ** GALAHAD CDQP solver used **' )" ) prefix
          CALL CDQP_solve( prob, data%QPD_data, control%CDQP_control,          &
                           inform%CDQP_inform, C_stat, B_stat )
          IF ( inform%CDQP_inform%status /= GALAHAD_ok .AND.                   &
               inform%CDQP_inform%status /= GALAHAD_error_ill_conditioned .AND.&
               inform%CDQP_inform%status /= GALAHAD_error_tiny_step ) THEN
            IF ( printi ) WRITE( control%out,                                  &
              "( A, ' GALAHAD CDQP solve error status = ', I0 )" ) prefix,     &
              inform%CDQP_inform%status
            inform%status = GALAHAD_error_cdqp ; GO TO 700
          END IF
          inform%iter = MAX( 0, inform%CDQP_inform%CQP_inform%iter ) +         &
                        MAX( 0, inform%CDQP_inform%DQP_inform%iter )

!  == BPMPD ==

        CASE ( 'bpmpd', 'BPMPD' )
          IF ( printi ) WRITE( control%out,                                    &
              "( A, ' ** BPMPD solver used **' )" ) prefix
          CALL BPMPD_solve( prob, data%BPMPD_data, control%BPMPD_control,      &
                            inform%BPMPD_inform )
          inform%iter = inform%BPMPD_inform%iter
          inform%obj = inform%BPMPD_inform%obj
          inform%status = inform%BPMPD_inform%status
          IF ( inform%status /= GALAHAD_ok ) THEN
            IF ( printi ) WRITE( control%out, "( A,                            &
           &  ' BPMPD solve error status = ', I0 )" ) prefix, inform%status
            GO TO 700
          END IF

!  == BQPD ==

        CASE ( 'bqpd', 'BQPD' )
          IF ( printi ) WRITE( control%out,                                    &
              "( A, ' ** BQPD solver used **' )" ) prefix
          CALL BQPD_solve( prob, data%BQPD_data, control%BQPD_control,         &
                           inform%BQPD_inform )
          inform%status = inform%BQPD_inform%status
          inform%iter = inform%BQPD_inform%iter
          inform%obj = inform%BQPD_inform%obj
          IF ( inform%status /= GALAHAD_ok ) THEN
            IF ( printi ) WRITE( control%out, "( A,                            &
           &  ' BQPD solve error status = ', I0 )" ) prefix, inform%status
            GO TO 700
          END IF

!  == Clarabel ==

        CASE ( 'clarabel', 'CLARABEL', 'Clarabel' )
          IF ( printi ) WRITE( control%out,                                    &
              "( A, ' ** CLARABEL solver used **' )" ) prefix
          CALL CLARABEL_solve( prob, data%CLARABEL_data,                       &
                               control%CLARABEL_control,                       &
                               inform%CLARABEL_inform )
          inform%status = inform%CLARABEL_inform%status
          inform%iter = inform%CLARABEL_inform%iter
          inform%obj = inform%CLARABEL_inform%obj

!  a solution of reduced accuracy is post-processed as usual, and flagged
!  on exit

          IF ( inform%status == GALAHAD_warning_inaccurate_solution ) THEN
            inaccurate = .TRUE.
          ELSE IF ( inform%status /= GALAHAD_ok ) THEN
            IF ( printi ) WRITE( control%out, "( A,                            &
           &  ' CLARABEL solve error status = ', I0 )" ) prefix, inform%status
            GO TO 700
          END IF

!  == E04NQF ==

        CASE ( 'e04nqf', 'E04NQF' )
          i = control%out
          CALL E04NQF_solve( prob, data%E04NQF_data, control%E04NQF_control,   &
                             inform%E04NQF_inform )
          inform%obj = inform%E04NQF_inform%obj
          inform%iter = inform%E04NQF_inform%iter
          inform%status = inform%E04NQF_inform%status
          IF ( inform%status /= GALAHAD_ok ) THEN
            IF ( printi ) WRITE( control%out, "( A,                            &
           &  ' E04NQF solve error status = ', I0 )" ) prefix, inform%status
            GO TO 700
          END IF

!  == HiGHS ==

        CASE ( 'highs', 'HIGHS', 'HiGHS' )

          IF ( printi ) WRITE( control%out,                                    &
              "( A, ' ** HIGHS solver used **' )" ) prefix
          CALL HIGHS_solve( prob, data%HIGHS_data, control%HIGHS_control,      &
                           inform%HIGHS_inform )
          inform%status = inform%HIGHS_inform%status
          inform%iter = inform%HIGHS_inform%iter
          inform%obj = inform%HIGHS_inform%obj
          inform%primal_infeasibility = inform%HIGHS_inform%primal_infeasibility
          inform%dual_infeasibility = inform%HIGHS_inform%dual_infeasibility
!         inform%complementary_slackness = inform%HIGHS_inform%info%duality_gap
          IF ( inform%status /= GALAHAD_ok ) THEN
            IF ( printi ) WRITE( control%out, "( A,                            &
           &  ' HIGHS solve error status = ', I0 )" ) prefix, inform%status
            GO TO 700
          END IF

!  == OSQP ==

        CASE ( 'osqp', 'OSQP' )
          IF ( printi ) WRITE( control%out,                                    &
              "( A, ' ** OSQP solver used **' )" ) prefix
          CALL OSQP_solve( prob, data%OSQP_data, control%OSQP_control,         &
                           inform%OSQP_inform )
          inform%status = inform%OSQP_inform%status
          inform%iter = inform%OSQP_inform%iter
          inform%obj = inform%OSQP_inform%obj
          inform%primal_infeasibility = inform%OSQP_inform%info%prim_res
          inform%dual_infeasibility = inform%OSQP_inform%info%dual_res
          inform%complementary_slackness = inform%OSQP_inform%info%duality_gap
          IF ( inform%status /= GALAHAD_ok ) THEN
            IF ( printi ) WRITE( control%out, "( A,                            &
           &  ' OSQP solve error status = ', I0 )" ) prefix, inform%status
            GO TO 700
          END IF

!  == QPALM ==

        CASE ( 'qpalm', 'QPALM' )
          IF ( printi ) WRITE( control%out,                                    &
              "( A, ' ** QPALM solver used **' )" ) prefix
          CALL QPALM_solve( prob, data%QPALM_data, control%QPALM_control,      &
                            inform%QPALM_inform )
          inform%status = inform%QPALM_inform%status
          inform%iter = inform%QPALM_inform%iter
          inform%obj = inform%QPALM_inform%obj
          inform%primal_infeasibility = inform%QPALM_inform%info%pri_res_norm
          inform%dual_infeasibility = inform%QPALM_inform%info%dua_res_norm
!         inform%complementary_slackness = inform%QPALM_inform%info%duality_gap
          IF ( inform%status /= GALAHAD_ok ) THEN
            IF ( printi ) WRITE( control%out, "( A,                            &
           &  ' QPALM solve error status = ', I0 )" ) prefix, inform%status
            GO TO 700
          END IF

!  == qpOASES ==

        CASE ( 'qpoases', 'QPOASES', 'qpOASES' )
          IF ( printi ) WRITE( control%out,                                    &
              "( A, ' ** QPOASES solver used **' )" ) prefix
          CALL QPOASES_solve( prob, data%QPOASES_data,                         &
                              control%QPOASES_control,                         &
                              inform%QPOASES_inform )
          inform%status = inform%QPOASES_inform%status
          inform%iter = inform%QPOASES_inform%iter
          inform%obj = inform%QPOASES_inform%obj
          IF ( inform%status /= GALAHAD_ok ) THEN
            IF ( printi ) WRITE( control%out, "( A,                            &
           &  ' QPOASES solve error status = ', I0 )" ) prefix, inform%status
            GO TO 700
          END IF

!  == SCS ==

        CASE ( 'scs', 'SCS' )
          IF ( printi ) WRITE( control%out,                                    &
              "( A, ' ** SCS solver used **' )" ) prefix
          CALL SCS_solve( prob, data%SCS_data, control%SCS_control,            &
                          inform%SCS_inform )
          inform%status = inform%SCS_inform%status
          inform%iter = inform%SCS_inform%iter
          inform%obj = inform%SCS_inform%obj

!  a solution of reduced accuracy is post-processed as usual, and flagged
!  on exit

          IF ( inform%status == GALAHAD_warning_inaccurate_solution ) THEN
            inaccurate = .TRUE.
          ELSE IF ( inform%status /= GALAHAD_ok ) THEN
            IF ( printi ) WRITE( control%out, "( A,                            &
           &  ' SCS solve error status = ', I0 )" ) prefix, inform%status
            GO TO 700
          END IF

!  == CLP ==

        CASE ( 'clp', 'CLP' )
          IF ( printi ) WRITE( control%out,                                    &
              "( A, ' ** CLP solver used **' )" ) prefix
          CALL CLP_solve( prob, data%CLP_data, control%CLP_control,            &
                          inform%CLP_inform )
          inform%status = inform%CLP_inform%status
          inform%iter = inform%CLP_inform%iter
          inform%obj = inform%CLP_inform%obj
          IF ( inform%status /= GALAHAD_ok ) THEN
            IF ( printi ) WRITE( control%out, "( A,                            &
           &  ' CLP solve error status = ', I0 )" ) prefix, inform%status
            GO TO 700
          END IF
!  == PIQP ==

        CASE ( 'piqp', 'PIQP' )
          IF ( printi ) WRITE( control%out,                                    &
              "( A, ' ** PIQP solver used **' )" ) prefix
          CALL PIQP_solve( prob, data%PIQP_data, control%PIQP_control,         &
                           inform%PIQP_inform )
          inform%status = inform%PIQP_inform%status
          inform%iter = inform%PIQP_inform%iter
          inform%obj = inform%PIQP_inform%obj
          IF ( inform%status /= GALAHAD_ok ) THEN
            IF ( printi ) WRITE( control%out, "( A,                            &
           &  ' PIQP solve error status = ', I0 )" ) prefix, inform%status
            GO TO 700
          END IF

!  = unavailable solver =

        CASE DEFAULT
          inform%status = GALAHAD_error_unknown_solver ; GO TO 700
        END SELECT

        inform%status = GALAHAD_ok

!  if the solver failed, the problem must still be unscaled and restored from
!  presolve, so that prob is returned as it was given

  700   CONTINUE
        CALL CPU_TIME( time_end ) ; CALL CLOCK_time( clock_end )
        inform%time%solve = inform%time%solve + time_end - time_now
        inform%time%clock_solve =                                              &
            inform%time%clock_solve + clock_end - clock_now

!  ---------------------
!  post-process the data
!  ---------------------

!  if the problem was scaled, unscale it

        IF ( scale > 0 ) THEN
          CALL CPU_TIME( time_now ) ; CALL CLOCK_time( clock_now )
          CALL SCALE_recover( prob, data%QPD_data%SCALE_trans,                 &
                              data%QPD_data%SCALE_data,                        &
                              control%SCALE_control, inform%SCALE_inform )
          CALL CPU_TIME( time_end ) ; CALL CLOCK_time( clock_end )
          inform%time%scale = inform%time%scale + time_end - time_now
          inform%time%clock_scale =                                            &
            inform%time%clock_scale + clock_end - clock_now
          IF ( inform%SCALE_inform%status < 0 ) THEN
            IF ( printi ) WRITE( control%out,                                  &
              "( A, '  ERROR return from SCALE (status =', I0, ')' )" )        &
                prefix, inform%SCALE_inform%status
            inform%status = GALAHAD_error_scale ; GO TO 800
          END IF
        END IF
      ELSE
        inform%status = GALAHAD_ok
        inform%obj = prob%f
      END IF

!  restore from presolve

      IF ( presolve ) THEN
        CALL CPU_TIME( time_now ) ; CALL CLOCK_time( clock_now )
        CALL PRESOLVE_restore( prob, data%QPD_data%PRESOLVE_control,           &
                               inform%PRESOLVE_inform,                         &
                               data%QPD_data%PRESOLVE_data )
        IF ( inform%PRESOLVE_inform%status /= 0 .AND. printi )                 &
          WRITE( control%out, " ( /, A, ' Warning: status following',          &
       &  ' PRESOLVE_restore is ', I0, / )" )                                  &
           prefix, inform%PRESOLVE_inform%status
        CALL PRESOLVE_terminate( data%QPD_data%PRESOLVE_control,               &
                                 inform%PRESOLVE_inform,                       &
                                 data%QPD_data%PRESOLVE_data )
        IF ( inform%PRESOLVE_inform%status /= 0 .AND. printi )                 &
          WRITE( control%out, " ( /, A, ' Warning: status following',          &
       &    ' PRESOLVE_terminate is ', I5, / ) " )                             &
          prefix, inform%PRESOLVE_inform%status
        CALL CPU_TIME( time_end ) ; CALL CLOCK_time( clock_end )
        inform%time%presolve = inform%time%presolve + time_end - time_now
        inform%time%clock_presolve =                                           &
          inform%time%clock_presolve + clock_end - clock_now
        IF ( printi ) WRITE( control%out,                                      &
         "( /, A, ' postprocessing time = ', F0.2)") prefix, time_end - time_now
      END IF

!  if the problem was scaled, unscale it

      IF ( scale < 0 ) THEN
        CALL CPU_TIME( time_now ) ; CALL CLOCK_time( clock_now )
        CALL SCALE_recover( prob, data%QPD_data%SCALE_trans,                   &
                            data%QPD_data%SCALE_data,                          &
                            control%SCALE_control, inform%SCALE_inform )
        CALL CPU_TIME( time_end ) ; CALL CLOCK_time( clock_end )
        inform%time%scale = inform%time%scale + time_end - time_now
        inform%time%clock_scale =                                              &
          inform%time%clock_scale + clock_end - clock_now
        IF ( inform%SCALE_inform%status < 0 ) THEN
          IF ( printi ) WRITE( control%out,                                    &
            "( A, '  ERROR return from SCALE (status =', I0, ')' )" )          &
              prefix, inform%SCALE_inform%status
          inform%status = GALAHAD_error_scale ; GO TO 800
        END IF
      END IF

!  compute the constraint residuals

      CALL mop_AX( one, prob%A, prob%X( : prob%n ), zero, prob%C( : prob%m ),  &
                   symmetric = .FALSE., transpose = .FALSE. )

!  compute maximum contraint residual and complementary slackness

      inform%primal_infeasibility = zero ; inform%complementary_slackness = zero
      DO i = 1, prob%m
        val = prob%C( i )
        inform%primal_infeasibility = MAX( inform%primal_infeasibility,        &
           MAX( zero, prob%C_l( i ) - val,  val - prob%C_u( i ) ) )
        IF ( prob%C_l( i ) > - control%infinity ) THEN
          IF ( prob%C_u( i ) < control%infinity ) THEN
            inform%complementary_slackness =                                   &
              MAX( inform%complementary_slackness,                             &
                 MIN( ABS( ( prob%C_l( i ) - val ) * prob%Y( i ) ),            &
                      ABS( ( prob%C_u( i ) - val ) * prob%Y( i ) ) ) )
          ELSE
            inform%complementary_slackness =                                   &
              MAX( inform%complementary_slackness,                             &
                   ABS( ( prob%C_l( i ) - val ) * prob%Y( i ) ) )
          END IF
        ELSE IF ( prob%C_u( i ) < control%infinity ) THEN
          inform%complementary_slackness =                                     &
           MAX( inform%complementary_slackness,                                &
                ABS( ( prob%C_u( i ) - val ) * prob%Y( i ) ) )
        END IF
      END DO

      DO i = 1, prob%n
        val = prob%X( i )
        IF ( prob%X_l( i ) > - control%infinity ) THEN
          IF ( prob%X_u( i ) < control%infinity ) THEN
            inform%complementary_slackness =                                   &
              MAX( inform%complementary_slackness,                             &
                 MIN( ABS( ( prob%X_l( i ) - val ) * prob%Z( i ) ),            &
                      ABS( ( prob%X_u( i ) - val ) * prob%Z( i ) ) ) )
          ELSE
            inform%complementary_slackness =                                   &
              MAX( inform%complementary_slackness,                             &
                   ABS( ( prob%X_l( i ) - val ) * prob%Z( i ) ) )
          END IF
        ELSE IF ( prob%X_u( i ) < control%infinity ) THEN
          inform%complementary_slackness =                                     &
            MAX( inform%complementary_slackness,                               &
                 ABS( ( prob%X_u( i ) - val ) * prob%Z( i ) ) )
        END IF
      END DO

!  compute H * x

      IF ( lbfgs ) THEN
        CALL LMS_apply_lbfgs( prob%X( : prob%n ), prob%H_lm, i,                &
                              RESULT = data%QPD_data%SH( : prob%n ) )
      ELSE
        CALL mop_AX( one, prob%H, prob%X( : prob%n ), zero,                    &
                     data%QPD_data%SH( : prob%n ), symmetric = .TRUE.,         &
                     transpose = .FALSE. )
!                    transpose = .FALSE. , print_level = 3 )
      END IF

!  compute the objective function g^T x + 1/2 x^T H x + f and the dual
!  residual H x + g - A^T y - z, where g is zero, one or given by prob%G

      inform%obj = half * DOT_PRODUCT( prob%X( : prob%n ),                     &
                                       data%QPD_data%SH( : prob%n ) ) + prob%f
      SELECT CASE ( prob%gradient_kind )
      CASE ( 0 )
        data%QPD_data%SH( : prob%n )                                           &
          = data%QPD_data%SH( : prob%n ) - prob%Z( : prob%n )
      CASE ( 1 )
        inform%obj = inform%obj + SUM( prob%X( : prob%n ) )
        data%QPD_data%SH( : prob%n )                                           &
          = data%QPD_data%SH( : prob%n ) + one - prob%Z( : prob%n )
      CASE DEFAULT
        inform%obj = inform%obj                                                &
          + DOT_PRODUCT( prob%X( : prob%n ), prob%G( : prob%n ) )
        data%QPD_data%SH( : prob%n ) = data%QPD_data%SH( : prob%n )            &
          + prob%G( : prob%n ) - prob%Z( : prob%n )
      END SELECT
      CALL mop_AX( - one, prob%A, prob%Y( : prob%m ), one,                     &
                   data%QPD_data%SH( : prob%n ), symmetric = .FALSE.,          &
                   transpose = .TRUE. )

      inform%dual_infeasibility = MAXVAL( ABS( data%QPD_data%SH( : prob%n ) ) )

!  flag a solution that has only been found to reduced accuracy

      IF ( inaccurate ) inform%status = GALAHAD_warning_inaccurate_solution

!  return

  800 CONTINUE

!  restore the user's gradient

      IF ( swap_g ) THEN
        DEALLOCATE( prob%G, STAT = i )
        CALL MOVE_ALLOC( data%G_user, prob%G )
        prob%gradient_kind = gradient_kind
      END IF
      CALL CPU_TIME( time_end ) ; CALL CLOCK_time( clock_end )
      inform%time%total = inform%time%total + time_end - time_start
      inform%time%clock_total                                                  &
        = inform%time%clock_total + clock_end - clock_start
      IF ( control%out > 0 .AND. control%print_level >= 5 )                    &
        WRITE( control%out, "( A, ' leaving QP_solve ' )" ) prefix

      RETURN

!  allocation error

  900 CONTINUE
      inform%status = GALAHAD_error_allocate
!     CALL CPU_TIME( time_now ) ; inform%time%total = time_now - time_start
      IF ( printi ) WRITE( control%out,                                        &
        "( A, ' ** Message from -QP_solve-', /,  A,                            &
       &      ' Allocation error, for ', A, /, A, ' status = ', I0 ) " )       &
        prefix, prefix, inform%bad_alloc, inform%alloc_status
      IF ( control%out > 0 .AND. control%print_level >= 5 )                    &
        WRITE( control%out, "( A, ' leaving QP_solve ' )" ) prefix

      RETURN

!  End of QP_solve

      END SUBROUTINE QP_solve

!!$!-*-*-*-*-   Q P _ c l a r a b e l _ S O L V E   S U B R O U T I N E   -*-*-*-*-
!!$
!!$      SUBROUTINE QP_clarabel_solve( prob, data, settings, info, out )
!!$
!!$!  solve the quadratic program using the Clarabel package
!!$
!!$!  dummy arguments
!!$
!!$      TYPE ( QPT_problem_type ), INTENT( INOUT ) :: prob
!!$      TYPE ( QP_Clarabel_data_type ), INTENT( INOUT ) :: data
!!$      TYPE ( clarabel_control_type ), INTENT( IN ) :: control
!!$      TYPE ( clarabel_inform_type ), INTENT( OUT ) :: inform
!!$      INTEGER ( KIND = ip_ ), INTENT( IN ) :: out
!!$
!!$!  local variables
!!$
!!$      RETURN
!!$
!!$!  End of QP_clarabel_solve
!!$
!!$      END SUBROUTINE QP_clarabel_solve
!!$
!!$!-*-*-*-*-*-*-   Q P _ S C S _ S O L V E   S U B R O U T I N E   -*-*-*-*-*-*-
!!$
!!$      SUBROUTINE QP_SCS_solve( prob, data, settings, info, out )
!!$
!!$!  solve the quadratic program using the SCS package
!!$
!!$!  dummy arguments
!!$
!!$      TYPE ( QPT_problem_type ), INTENT( INOUT ) :: prob
!!$      TYPE ( QP_SCS_data_type ), INTENT( INOUT ) :: data
!!$      TYPE ( SCS_control_type ), INTENT( IN ) :: control
!!$      TYPE ( SCS_inform_type ), INTENT( OUT ) :: inform
!!$      INTEGER ( KIND = ip_ ), INTENT( IN ) :: out
!!$
!!$!  local variables
!!$
!!$      RETURN
!!$
!!$!  End of QP_SCS_solve
!!$
!!$      END SUBROUTINE QP_SCS_solve

!-*-*-*-*-*-*-   Q P _ T E R M I N A T E   S U B R O U T I N E   -*-*-*-*-*

      SUBROUTINE QP_terminate( data, control, inform )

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

      TYPE ( QP_data_type ), INTENT( INOUT ) :: data
      TYPE ( QP_control_type ), INTENT( IN ) :: control
      TYPE ( QP_inform_type ), INTENT( INOUT ) :: inform

!  Local variables

      CHARACTER ( LEN = 80 ) :: array_name

!  Deallocate all arrays allocated by SCALE and PRESOLVE

      CALL SCALE_terminate( data%QPD_data%SCALE_data, control%SCALE_control,   &
                            inform%SCALE_inform,                               &
                            trans = data%QPD_data%SCALE_trans )
      IF ( inform%SCALE_inform%status /= GALAHAD_ok ) THEN
        inform%status = GALAHAD_error_deallocate
        inform%alloc_status = inform%SCALE_inform%alloc_status
        IF ( control%deallocate_error_fatal ) RETURN
      END IF

      CALL PRESOLVE_terminate( data%QPD_data%PRESOLVE_control,                 &
                               inform%PRESOLVE_inform,                         &
                               data%QPD_data%PRESOLVE_data )
      IF ( inform%PRESOLVE_inform%status /= GALAHAD_ok ) THEN
        inform%status = GALAHAD_error_deallocate
!       inform%alloc_status = inform%PRESOLVE_inform%alloc_status
        IF ( control%deallocate_error_fatal ) RETURN
      END IF

!  Deallocate all arrays allocated by the supported QP solvers

      SELECT CASE( TRIM( data%solver ) )

!  = default: both CQP and QPB may have been used =

      CASE ( 'default', '' )
        CALL QPB_terminate( data%QPD_data, control%QPB_control,                &
                            inform%QPB_inform )
        IF ( inform%QPB_inform%status /= GALAHAD_ok ) THEN
          inform%status = GALAHAD_error_deallocate
          inform%alloc_status = inform%QPB_inform%alloc_status
          IF ( control%deallocate_error_fatal ) RETURN
        END IF
        CALL CQP_terminate( data%QPD_data, control%CQP_control,                &
                            inform%CQP_inform )
        IF ( inform%CQP_inform%status /= GALAHAD_ok ) THEN
          inform%status = GALAHAD_error_deallocate
          inform%alloc_status = inform%CQP_inform%alloc_status
          IF ( control%deallocate_error_fatal ) RETURN
        END IF

!  == QPA ==

      CASE ( 'qpa', 'QPA' )
        CALL QPA_terminate( data%QPD_data, control%QPA_control,                &
                            inform%QPA_inform )
        IF ( inform%QPA_inform%status /= GALAHAD_ok ) THEN
          inform%status = GALAHAD_error_deallocate
          inform%alloc_status = inform%QPA_inform%alloc_status
          IF ( control%deallocate_error_fatal ) RETURN
        END IF

!  == QPB ==

      CASE ( 'qpb', 'QPB' )
        CALL QPB_terminate( data%QPD_data, control%QPB_control,                &
                            inform%QPB_inform )
        IF ( inform%QPB_inform%status /= GALAHAD_ok ) THEN
          inform%status = GALAHAD_error_deallocate
          inform%alloc_status = inform%QPB_inform%alloc_status
          IF ( control%deallocate_error_fatal ) RETURN
        END IF

!  == QPC ==

      CASE ( 'qpc', 'QPC' )
        CALL QPC_terminate( data%QPD_data, control%QPC_control,                &
                            inform%QPC_inform )
        IF ( inform%QPC_inform%status /= GALAHAD_ok ) THEN
          inform%status = GALAHAD_error_deallocate
          inform%alloc_status = inform%QPC_inform%alloc_status
          IF ( control%deallocate_error_fatal ) RETURN
        END IF

!  == CQP ==

      CASE ( 'cqp', 'CQP' )
        CALL CQP_terminate( data%QPD_data, control%CQP_control,                &
                            inform%CQP_inform )
        IF ( inform%CQP_inform%status /= GALAHAD_ok ) THEN
          inform%status = GALAHAD_error_deallocate
          inform%alloc_status = inform%CQP_inform%alloc_status
          IF ( control%deallocate_error_fatal ) RETURN
        END IF

!  == DQP ==

      CASE ( 'dqp', 'DQP' )
        CALL DQP_terminate( data%QPD_data, control%DQP_control,                &
                            inform%DQP_inform )
        IF ( inform%DQP_inform%status /= GALAHAD_ok ) THEN
          inform%status = GALAHAD_error_deallocate
          inform%alloc_status = inform%DQP_inform%alloc_status
          IF ( control%deallocate_error_fatal ) RETURN
        END IF

!  == CDQP ==

      CASE ( 'cdqp', 'CDQP' )
        CALL CDQP_terminate( data%QPD_data, control%CDQP_control,              &
                             inform%CDQP_inform )
        IF ( inform%CDQP_inform%status /= GALAHAD_ok ) THEN
          inform%status = GALAHAD_error_deallocate
          inform%alloc_status = inform%CDQP_inform%alloc_status
          IF ( control%deallocate_error_fatal ) RETURN
        END IF

!  == BPMPD ==

      CASE ( 'bpmpd', 'BPMPD' )
        CALL BPMPD_terminate( data%BPMPD_data, control%BPMPD_control,          &
                             inform%BPMPD_inform )
        IF ( inform%BPMPD_inform%status == GALAHAD_error_deallocate ) THEN
          inform%status = GALAHAD_error_deallocate
          inform%alloc_status = inform%BPMPD_inform%alloc_status
          inform%bad_alloc = inform%BPMPD_inform%bad_alloc
        END IF

!  == BQPD ==

      CASE ( 'bqpd', 'BQPD' )
        CALL BQPD_terminate( data%BQPD_data, control%BQPD_control,             &
                             inform%BQPD_inform )
        IF ( inform%BQPD_inform%status == GALAHAD_error_deallocate ) THEN
          inform%status = GALAHAD_error_deallocate
          inform%alloc_status = inform%BQPD_inform%alloc_status
          inform%bad_alloc = inform%BQPD_inform%bad_alloc
        END IF

!  == Clarabel ==

      CASE ( 'clarabel', 'CLARABEL', 'Clarabel' )
        CALL CLARABEL_terminate( data%CLARABEL_data,                           &
                                 control%CLARABEL_control,                     &
                                 inform%CLARABEL_inform )
        IF ( inform%CLARABEL_inform%status == GALAHAD_error_deallocate ) THEN
          inform%status = GALAHAD_error_deallocate
          inform%alloc_status = inform%CLARABEL_inform%alloc_status
          inform%bad_alloc = inform%CLARABEL_inform%bad_alloc
        END IF

!  == E04NQF ==

      CASE ( 'e04nqf', 'E04NQF' )
        CALL E04NQF_terminate( data%E04NQF_data, control%E04NQF_control,       &
                               inform%E04NQF_inform )
        IF ( inform%E04NQF_inform%status == GALAHAD_error_deallocate ) THEN
          inform%status = GALAHAD_error_deallocate
          inform%alloc_status = inform%E04NQF_inform%alloc_status
          inform%bad_alloc = inform%E04NQF_inform%bad_alloc
        END IF

!  == HiGHS ==

      CASE ( 'highs', 'HIGHS', 'HiGHS' )
        CALL HIGHS_terminate( data%HIGHS_data, control%HIGHS_control,          &
                              inform%HIGHS_inform )
        IF ( inform%HIGHS_inform%status == GALAHAD_error_deallocate ) THEN
          inform%status = GALAHAD_error_deallocate
          inform%alloc_status = inform%HIGHS_inform%alloc_status
          inform%bad_alloc = inform%HIGHS_inform%bad_alloc
        END IF

!  == OSQP ==

      CASE ( 'osqp', 'OSQP' )
        CALL OSQP_terminate( data%OSQP_data, control%OSQP_control,             &
                             inform%OSQP_inform )
        IF ( inform%OSQP_inform%status == GALAHAD_error_deallocate ) THEN
          inform%status = GALAHAD_error_deallocate
          inform%alloc_status = inform%OSQP_inform%alloc_status
          inform%bad_alloc = inform%OSQP_inform%bad_alloc
        END IF

!  == QPALM ==

      CASE ( 'qpalm', 'QPALM' )
        CALL QPALM_terminate( data%QPALM_data, control%QPALM_control,          &
                              inform%QPALM_inform )
        IF ( inform%QPALM_inform%status == GALAHAD_error_deallocate ) THEN
          inform%status = GALAHAD_error_deallocate
          inform%alloc_status = inform%QPALM_inform%alloc_status
          inform%bad_alloc = inform%QPALM_inform%bad_alloc
        END IF

!  == qpOASES ==

      CASE ( 'qpoases', 'QPOASES', 'qpOASES' )
        CALL QPOASES_terminate( data%QPOASES_data, control%QPOASES_control,    &
                                inform%QPOASES_inform )
        IF ( inform%QPOASES_inform%status == GALAHAD_error_deallocate ) THEN
          inform%status = GALAHAD_error_deallocate
          inform%alloc_status = inform%QPOASES_inform%alloc_status
          inform%bad_alloc = inform%QPOASES_inform%bad_alloc
        END IF

!  == SCS ==

      CASE ( 'scs', 'SCS' )
        CALL SCS_terminate( data%SCS_data, control%SCS_control,                &
                            inform%SCS_inform )
        IF ( inform%SCS_inform%status == GALAHAD_error_deallocate ) THEN
          inform%status = GALAHAD_error_deallocate
          inform%alloc_status = inform%SCS_inform%alloc_status
          inform%bad_alloc = inform%SCS_inform%bad_alloc
        END IF

!  == CLP ==

      CASE ( 'clp', 'CLP' )
        CALL CLP_terminate( data%CLP_data, control%CLP_control,                &
                            inform%CLP_inform )
        IF ( inform%CLP_inform%status == GALAHAD_error_deallocate ) THEN
          inform%status = GALAHAD_error_deallocate
          inform%alloc_status = inform%CLP_inform%alloc_status
          inform%bad_alloc = inform%CLP_inform%bad_alloc
        END IF
!  == PIQP ==

      CASE ( 'piqp', 'PIQP' )
        CALL PIQP_terminate( data%PIQP_data, control%PIQP_control,             &
                             inform%PIQP_inform )
        IF ( inform%PIQP_inform%status == GALAHAD_error_deallocate ) THEN
          inform%status = GALAHAD_error_deallocate
          inform%alloc_status = inform%PIQP_inform%alloc_status
          inform%bad_alloc = inform%PIQP_inform%bad_alloc
        END IF

!  = unknown solver (rejected by QP_initialize): nothing solver-specific to
!    deallocate =

      CASE DEFAULT
      END SELECT

!  Deallocate all remaing allocated arrays

      array_name = 'qp: data%SH'
      CALL SPACE_dealloc_array( data%QPD_data%SH,                              &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'qp: data%G_user'
      CALL SPACE_dealloc_array( data%G_user,                                   &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'qp: data%QPD_data%C_stat'
      CALL SPACE_dealloc_array( data%QPD_data%C_stat,                          &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'qp: data%QPD_data%B_stat'
      CALL SPACE_dealloc_array( data%QPD_data%B_stat,                          &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'qp: data%QPD_data%X_status'
      CALL SPACE_dealloc_array( data%QPD_data%X_status,                        &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'qp: data%QPD_data%C_status'
      CALL SPACE_dealloc_array( data%QPD_data%C_status,                        &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      RETURN

!  End of subroutine QP_terminate

      END SUBROUTINE QP_terminate

!-*-*-*-*-*-   Q P _ C O N V E X _ H E S S I A N   F U N C T I O N   -*-*-*-*-

      FUNCTION QP_convex_hessian( prob )

!  Is the Hessian of the objective function of the problem positive
!  semi-definite by construction? This is so if the objective is a (weighted)
!  least-distance function, or if the Hessian is zero, the identity, or a
!  scaled identity or diagonal matrix with nonnegative entries. Other Hessians
!  are not examined, and are reported as not known to be convex

!  Dummy arguments

      LOGICAL :: QP_convex_hessian
      TYPE ( QPT_problem_type ), INTENT( IN ) :: prob

      IF ( prob%Hessian_kind >= 0 ) THEN
        QP_convex_hessian = .TRUE.
      ELSE
        SELECT CASE ( SMT_get( prob%H%type ) )
        CASE ( 'ZERO', 'NONE', 'IDENTITY' )
          QP_convex_hessian = .TRUE.
        CASE ( 'SCALED_IDENTITY' )
          QP_convex_hessian = prob%H%val( 1 ) >= zero
        CASE ( 'DIAGONAL' )
          QP_convex_hessian = ALL( prob%H%val( : prob%n ) >= zero )
        CASE DEFAULT
          QP_convex_hessian = .FALSE.
        END SELECT
      END IF

      RETURN

!  End of function QP_convex_hessian

      END FUNCTION QP_convex_hessian

! -----------------------------------------------------------------------------
! =============================================================================
! -----------------------------------------------------------------------------
!              specific interfaces to make calls from C easier
! -----------------------------------------------------------------------------
! =============================================================================
! -----------------------------------------------------------------------------

!- G A L A H A D -  Q P _ F U L L _ I N I T I A L I Z E  S U B R O U T I N E -

     SUBROUTINE QP_full_initialize( solver, data, control, inform )

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!   Provide default values for QP controls

!   Arguments:

!   solver   the name of the solver to be used (see QP_initialize)
!   data     private internal data
!   control  a structure containing control information. See preamble
!   inform   a structure containing output information. See preamble

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     CHARACTER ( LEN = * ), INTENT( IN ) :: solver
     TYPE ( QP_full_data_type ), INTENT( INOUT ) :: data
     TYPE ( QP_control_type ), INTENT( OUT ) :: control
     TYPE ( QP_inform_type ), INTENT( OUT ) :: inform

     CALL QP_initialize( solver, data%qp_data, control, inform )

     RETURN

!  End of subroutine QP_full_initialize

     END SUBROUTINE QP_full_initialize

! -  G A L A H A D -  Q P _ f u l l _ t e r m i n a t e  S U B R O U T I N E -

     SUBROUTINE QP_full_terminate( data, control, inform )

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!   Deallocate all private storage

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( QP_full_data_type ), INTENT( INOUT ) :: data
     TYPE ( QP_control_type ), INTENT( IN ) :: control
     TYPE ( QP_inform_type ), INTENT( INOUT ) :: inform

!-----------------------------------------------
!   L o c a l   V a r i a b l e s
!-----------------------------------------------

     CHARACTER ( LEN = 80 ) :: array_name

!  deallocate workspace

     CALL QP_terminate( data%qp_data, control, inform )

!  deallocate any internal problem arrays

     array_name = 'qp: data%prob%X'
     CALL SPACE_dealloc_array( data%prob%X,                                    &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'qp: data%prob%X_l'
     CALL SPACE_dealloc_array( data%prob%X_l,                                  &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'qp: data%prob%X_u'
     CALL SPACE_dealloc_array( data%prob%X_u,                                  &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'qp: data%prob%G'
     CALL SPACE_dealloc_array( data%prob%G,                                    &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'qp: data%prob%Y'
     CALL SPACE_dealloc_array( data%prob%Y,                                    &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'qp: data%prob%Z'
     CALL SPACE_dealloc_array( data%prob%Z,                                    &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'qp: data%prob%C'
     CALL SPACE_dealloc_array( data%prob%C,                                    &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'qp: data%prob%C_l'
     CALL SPACE_dealloc_array( data%prob%C_l,                                  &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'qp: data%prob%C_u'
     CALL SPACE_dealloc_array( data%prob%C_u,                                  &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'qp: data%prob%WEIGHT'
     CALL SPACE_dealloc_array( data%prob%WEIGHT,                               &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'qp: data%prob%X0'
     CALL SPACE_dealloc_array( data%prob%X0,                                   &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'qp: data%prob%H%type'
     CALL SPACE_dealloc_array( data%prob%H%type,                               &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'qp: data%prob%H%ptr'
     CALL SPACE_dealloc_array( data%prob%H%ptr,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'qp: data%prob%H%row'
     CALL SPACE_dealloc_array( data%prob%H%row,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'qp: data%prob%H%col'
     CALL SPACE_dealloc_array( data%prob%H%col,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'qp: data%prob%H%val'
     CALL SPACE_dealloc_array( data%prob%H%val,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'qp: data%prob%A%type'
     CALL SPACE_dealloc_array( data%prob%A%type,                               &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'qp: data%prob%A%ptr'
     CALL SPACE_dealloc_array( data%prob%A%ptr,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'qp: data%prob%A%row'
     CALL SPACE_dealloc_array( data%prob%A%row,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'qp: data%prob%A%col'
     CALL SPACE_dealloc_array( data%prob%A%col,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'qp: data%prob%A%val'
     CALL SPACE_dealloc_array( data%prob%A%val,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     RETURN

!  End of subroutine QP_full_terminate

     END SUBROUTINE QP_full_terminate

!-*-*-*-*-  G A L A H A D -  Q P _ i m p o r t _ S U B R O U T I N E -*-*-*-*-

     SUBROUTINE QP_import( control, data, status, n, m,                        &
                            H_type, H_ne, H_row, H_col, H_ptr,                 &
                            A_type, A_ne, A_row, A_col, A_ptr )

!  import fixed problem data into internal storage prior to solution.
!  Arguments are as follows:

!  control is a derived type whose components are described in the leading
!   comments to QP_solve
!
!  data is a scalar variable of type QP_full_data_type used for internal data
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
!       'SPARSE_BY_COLUMNS', 'DIAGONAL', 'SCALED_IDENTITY', 'IDENTITY', 'ZERO',
!       or 'NONE'.
!
!  n is a scalar variable of type default integer, that holds the number of
!   variables
!
!  m is a scalar variable of type default integer, that holds the number of
!   residuals
!
!  H_type is a character string that specifies the Hessian storage scheme
!   used. It should be one of 'coordinate', 'sparse_by_rows', 'dense'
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

     TYPE ( QP_control_type ), INTENT( INOUT ) :: control
     TYPE ( QP_full_data_type ), INTENT( INOUT ) :: data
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
     data%qp_control = control

     error = data%qp_control%error
     space_critical = data%qp_control%space_critical
     deallocate_error_fatal = data%qp_control%deallocate_error_fatal

!  allocate vector space if required

     array_name = 'qp: data%prob%X'
     CALL SPACE_resize_array( n, data%prob%X,                                  &
            data%qp_inform%status, data%qp_inform%alloc_status,                &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%qp_inform%bad_alloc, out = error )
     IF ( data%qp_inform%status /= 0 ) GO TO 900

     array_name = 'qp: data%prob%X_l'
     CALL SPACE_resize_array( n, data%prob%X_l,                                &
            data%qp_inform%status, data%qp_inform%alloc_status,                &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%qp_inform%bad_alloc, out = error )
     IF ( data%qp_inform%status /= 0 ) GO TO 900

     array_name = 'qp: data%prob%X_u'
     CALL SPACE_resize_array( n, data%prob%X_u,                                &
            data%qp_inform%status, data%qp_inform%alloc_status,                &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%qp_inform%bad_alloc, out = error )
     IF ( data%qp_inform%status /= 0 ) GO TO 900

     array_name = 'qp: data%prob%Z'
     CALL SPACE_resize_array( n, data%prob%Z,                                  &
            data%qp_inform%status, data%qp_inform%alloc_status,                &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%qp_inform%bad_alloc, out = error )
     IF ( data%qp_inform%status /= 0 ) GO TO 900

     array_name = 'qp: data%prob%C'
     CALL SPACE_resize_array( m, data%prob%C,                                  &
            data%qp_inform%status, data%qp_inform%alloc_status,                &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%qp_inform%bad_alloc, out = error )
     IF ( data%qp_inform%status /= 0 ) GO TO 900

     array_name = 'qp: data%prob%C_l'
     CALL SPACE_resize_array( m, data%prob%C_l,                                &
            data%qp_inform%status, data%qp_inform%alloc_status,                &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%qp_inform%bad_alloc, out = error )
     IF ( data%qp_inform%status /= 0 ) GO TO 900

     array_name = 'qp: data%prob%C_u'
     CALL SPACE_resize_array( m, data%prob%C_u,                                &
            data%qp_inform%status, data%qp_inform%alloc_status,                &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%qp_inform%bad_alloc, out = error )
     IF ( data%qp_inform%status /= 0 ) GO TO 900

     array_name = 'qp: data%prob%Y'
     CALL SPACE_resize_array( m, data%prob%Y,                                  &
            data%qp_inform%status, data%qp_inform%alloc_status,                &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%qp_inform%bad_alloc, out = error )
     IF ( data%qp_inform%status /= 0 ) GO TO 900

!  put data into the required components of the qpt storage type

     data%prob%n = n ; data%prob%m = m

!  set H appropriately in the qpt storage type

     SELECT CASE ( STRING_upper_case( H_type ) )
     CASE ( 'coordinate', 'COORDINATE' )
       IF ( .NOT. ( PRESENT( H_row ) .AND. PRESENT( H_col ) ) ) THEN
         data%qp_inform%status = GALAHAD_error_optional
         GO TO 900
       END IF
       CALL SMT_put( data%prob%H%type, 'COORDINATE',                           &
                     data%qp_inform%alloc_status )
       data%prob%H%n = n
       data%prob%H%ne = H_ne
       data%prob%Hessian_kind = - 1

       array_name = 'qp: data%prob%H%row'
       CALL SPACE_resize_array( data%prob%H%ne, data%prob%H%row,               &
              data%qp_inform%status, data%qp_inform%alloc_status,              &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%qp_inform%bad_alloc, out = error )
       IF ( data%qp_inform%status /= 0 ) GO TO 900

       array_name = 'qp: data%prob%H%col'
       CALL SPACE_resize_array( data%prob%H%ne, data%prob%H%col,               &
              data%qp_inform%status, data%qp_inform%alloc_status,              &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%qp_inform%bad_alloc, out = error )
       IF ( data%qp_inform%status /= 0 ) GO TO 900

       array_name = 'qp: data%prob%H%val'
       CALL SPACE_resize_array( data%prob%H%ne, data%prob%H%val,               &
              data%qp_inform%status, data%qp_inform%alloc_status,              &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%qp_inform%bad_alloc, out = error )
       IF ( data%qp_inform%status /= 0 ) GO TO 900

       IF ( data%f_indexing ) THEN
         data%prob%H%row( : data%prob%H%ne ) = H_row( : data%prob%H%ne )
         data%prob%H%col( : data%prob%H%ne ) = H_col( : data%prob%H%ne )
       ELSE
         data%prob%H%row( : data%prob%H%ne ) = H_row( : data%prob%H%ne ) + 1
         data%prob%H%col( : data%prob%H%ne ) = H_col( : data%prob%H%ne ) + 1
       END IF

     CASE ( 'sparse_by_rows', 'SPARSE_BY_ROWS' )
       IF ( .NOT. ( PRESENT( H_ptr ) .AND. PRESENT( H_col ) ) ) THEN
         data%qp_inform%status = GALAHAD_error_optional
         GO TO 900
       END IF
       CALL SMT_put( data%prob%H%type, 'SPARSE_BY_ROWS',                       &
                     data%qp_inform%alloc_status )
       data%prob%H%n = n
       IF ( data%f_indexing ) THEN
         data%prob%H%ne = H_ptr( n + 1 ) - 1
       ELSE
         data%prob%H%ne = H_ptr( n + 1 )
       END IF
       data%prob%Hessian_kind = - 1

       array_name = 'qp: data%prob%H%ptr'
       CALL SPACE_resize_array( n + 1, data%prob%H%ptr,                        &
              data%qp_inform%status, data%qp_inform%alloc_status,              &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%qp_inform%bad_alloc, out = error )
       IF ( data%qp_inform%status /= 0 ) GO TO 900

       array_name = 'qp: data%prob%H%col'
       CALL SPACE_resize_array( data%prob%H%ne, data%prob%H%col,               &
              data%qp_inform%status, data%qp_inform%alloc_status,              &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%qp_inform%bad_alloc, out = error )
       IF ( data%qp_inform%status /= 0 ) GO TO 900

       array_name = 'qp: data%prob%H%val'
       CALL SPACE_resize_array( data%prob%H%ne, data%prob%H%val,               &
              data%qp_inform%status, data%qp_inform%alloc_status,              &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%qp_inform%bad_alloc, out = error )
       IF ( data%qp_inform%status /= 0 ) GO TO 900

       IF ( data%f_indexing ) THEN
         data%prob%H%ptr( : n + 1 ) = H_ptr( : n + 1 )
         data%prob%H%col( : data%prob%H%ne ) = H_col( : data%prob%H%ne )
       ELSE
         data%prob%H%ptr( : n + 1 ) = H_ptr( : n + 1 ) + 1
         data%prob%H%col( : data%prob%H%ne ) = H_col( : data%prob%H%ne ) + 1
       END IF

     CASE ( 'SPARSE_BY_COLUMNS' )
       IF ( .NOT. ( PRESENT( H_ptr ) .AND. PRESENT( H_row ) ) ) THEN
         data%qp_inform%status = GALAHAD_error_optional
         GO TO 900
       END IF
       CALL SMT_put( data%prob%H%type, 'SPARSE_BY_COLUMNS',                    &
                     data%qp_inform%alloc_status )
       data%prob%H%n = n
       IF ( data%f_indexing ) THEN
         data%prob%H%ne = H_ptr( n + 1 ) - 1
       ELSE
         data%prob%H%ne = H_ptr( n + 1 )
       END IF
       data%prob%Hessian_kind = - 1

       array_name = 'qp: data%prob%H%ptr'
       CALL SPACE_resize_array( n + 1, data%prob%H%ptr,                        &
              data%qp_inform%status, data%qp_inform%alloc_status,              &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%qp_inform%bad_alloc, out = error )
       IF ( data%qp_inform%status /= 0 ) GO TO 900

       array_name = 'qp: data%prob%H%row'
       CALL SPACE_resize_array( data%prob%H%ne, data%prob%H%row,               &
              data%qp_inform%status, data%qp_inform%alloc_status,              &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%qp_inform%bad_alloc, out = error )
       IF ( data%qp_inform%status /= 0 ) GO TO 900

       array_name = 'qp: data%prob%H%val'
       CALL SPACE_resize_array( data%prob%H%ne, data%prob%H%val,               &
              data%qp_inform%status, data%qp_inform%alloc_status,              &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%qp_inform%bad_alloc, out = error )
       IF ( data%qp_inform%status /= 0 ) GO TO 900

       IF ( data%f_indexing ) THEN
         data%prob%H%ptr( : n + 1 ) = H_ptr( : n + 1 )
         data%prob%H%row( : data%prob%H%ne ) = H_row( : data%prob%H%ne )
       ELSE
         data%prob%H%ptr( : n + 1 ) = H_ptr( : n + 1 ) + 1
         data%prob%H%row( : data%prob%H%ne ) = H_row( : data%prob%H%ne ) + 1
       END IF

     CASE ( 'dense', 'DENSE', 'DENSE_BY_ROWS' )
       CALL SMT_put( data%prob%H%type, 'DENSE',                                &
                     data%qp_inform%alloc_status )
       data%prob%H%n = n
       data%prob%H%ne = ( n * ( n + 1 ) ) / 2
       data%prob%Hessian_kind = - 1

       array_name = 'qp: data%prob%H%val'
       CALL SPACE_resize_array( data%prob%H%ne, data%prob%H%val,               &
              data%qp_inform%status, data%qp_inform%alloc_status,              &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%qp_inform%bad_alloc, out = error )
       IF ( data%qp_inform%status /= 0 ) GO TO 900

     CASE ( 'DENSE_BY_COLUMNS' )
       CALL SMT_put( data%prob%H%type, 'DENSE_BY_COLUMNS',                     &
                     data%qp_inform%alloc_status )
       data%prob%H%n = n
       data%prob%H%ne = ( n * ( n + 1 ) ) / 2
       data%prob%Hessian_kind = - 1

       array_name = 'qp: data%prob%H%val'
       CALL SPACE_resize_array( data%prob%H%ne, data%prob%H%val,               &
              data%qp_inform%status, data%qp_inform%alloc_status,              &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%qp_inform%bad_alloc, out = error )
       IF ( data%qp_inform%status /= 0 ) GO TO 900

     CASE ( 'diagonal', 'DIAGONAL' )
       CALL SMT_put( data%prob%H%type, 'DIAGONAL',                             &
                     data%qp_inform%alloc_status )
       data%prob%H%n = n
       data%prob%H%ne = n
       data%prob%Hessian_kind = - 1

       array_name = 'qp: data%prob%H%val'
       CALL SPACE_resize_array( data%prob%H%ne, data%prob%H%val,               &
              data%qp_inform%status, data%qp_inform%alloc_status,              &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%qp_inform%bad_alloc, out = error )
       IF ( data%qp_inform%status /= 0 ) GO TO 900

     CASE ( 'scaled_identity', 'SCALED_IDENTITY' )
       CALL SMT_put( data%prob%H%type, 'SCALED_IDENTITY',                      &
                     data%qp_inform%alloc_status )
       data%prob%H%n = n
       data%prob%H%ne = 1
       data%prob%Hessian_kind = - 1

       array_name = 'qp: data%prob%H%val'
       CALL SPACE_resize_array( data%prob%H%ne, data%prob%H%val,               &
              data%qp_inform%status, data%qp_inform%alloc_status,              &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%qp_inform%bad_alloc, out = error )
       IF ( data%qp_inform%status /= 0 ) GO TO 900

     CASE ( 'identity', 'IDENTITY' )
       CALL SMT_put( data%prob%H%type, 'IDENTITY',                             &
                     data%qp_inform%alloc_status )
       data%prob%H%n = n
       data%prob%H%ne = 0
       data%prob%Hessian_kind = - 1

     CASE ( 'zero', 'ZERO', 'none', 'NONE' )
       CALL SMT_put( data%prob%H%type, 'ZERO',                                 &
                     data%qp_inform%alloc_status )
       data%prob%H%n = n
       data%prob%H%ne = 0
       data%prob%Hessian_kind = 0
     CASE DEFAULT
       data%qp_inform%status = GALAHAD_error_unknown_storage
       GO TO 900
     END SELECT

!  set A appropriately in the qpt storage type

     SELECT CASE ( STRING_upper_case( A_type ) )
     CASE ( 'coordinate', 'COORDINATE' )
       IF ( .NOT. ( PRESENT( A_row ) .AND. PRESENT( A_col ) ) ) THEN
         data%qp_inform%status = GALAHAD_error_optional
         GO TO 900
       END IF
       CALL SMT_put( data%prob%A%type, 'COORDINATE',                           &
                     data%qp_inform%alloc_status )
       data%prob%A%n = n ; data%prob%A%m = m
       data%prob%A%ne = A_ne

       array_name = 'qp: data%prob%A%row'
       CALL SPACE_resize_array( data%prob%A%ne, data%prob%A%row,               &
              data%qp_inform%status, data%qp_inform%alloc_status,              &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%qp_inform%bad_alloc, out = error )
       IF ( data%qp_inform%status /= 0 ) GO TO 900

       array_name = 'qp: data%prob%A%col'
       CALL SPACE_resize_array( data%prob%A%ne, data%prob%A%col,               &
              data%qp_inform%status, data%qp_inform%alloc_status,              &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%qp_inform%bad_alloc, out = error )
       IF ( data%qp_inform%status /= 0 ) GO TO 900

       array_name = 'qp: data%prob%A%val'
       CALL SPACE_resize_array( data%prob%A%ne, data%prob%A%val,               &
              data%qp_inform%status, data%qp_inform%alloc_status,              &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%qp_inform%bad_alloc, out = error )
       IF ( data%qp_inform%status /= 0 ) GO TO 900

       IF ( data%f_indexing ) THEN
         data%prob%A%row( : data%prob%A%ne ) = A_row( : data%prob%A%ne )
         data%prob%A%col( : data%prob%A%ne ) = A_col( : data%prob%A%ne )
       ELSE
         data%prob%A%row( : data%prob%A%ne ) = A_row( : data%prob%A%ne ) + 1
         data%prob%A%col( : data%prob%A%ne ) = A_col( : data%prob%A%ne ) + 1
       END IF

     CASE ( 'sparse_by_rows', 'SPARSE_BY_ROWS' )
       IF ( .NOT. ( PRESENT( A_ptr ) .AND. PRESENT( A_col ) ) ) THEN
         data%qp_inform%status = GALAHAD_error_optional
         GO TO 900
       END IF
       CALL SMT_put( data%prob%A%type, 'SPARSE_BY_ROWS',                       &
                     data%qp_inform%alloc_status )
       data%prob%A%n = n ; data%prob%A%m = m
       IF ( data%f_indexing ) THEN
         data%prob%A%ne = A_ptr( m + 1 ) - 1
       ELSE
         data%prob%A%ne = A_ptr( m + 1 )
       END IF
       array_name = 'qp: data%prob%A%ptr'
       CALL SPACE_resize_array( m + 1, data%prob%A%ptr,                        &
              data%qp_inform%status, data%qp_inform%alloc_status,              &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%qp_inform%bad_alloc, out = error )
       IF ( data%qp_inform%status /= 0 ) GO TO 900

       array_name = 'qp: data%prob%A%col'
       CALL SPACE_resize_array( data%prob%A%ne, data%prob%A%col,               &
              data%qp_inform%status, data%qp_inform%alloc_status,              &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%qp_inform%bad_alloc, out = error )
       IF ( data%qp_inform%status /= 0 ) GO TO 900

       array_name = 'qp: data%prob%A%val'
       CALL SPACE_resize_array( data%prob%A%ne, data%prob%A%val,               &
              data%qp_inform%status, data%qp_inform%alloc_status,              &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%qp_inform%bad_alloc, out = error )
       IF ( data%qp_inform%status /= 0 ) GO TO 900

       IF ( data%f_indexing ) THEN
         data%prob%A%ptr( : m + 1 ) = A_ptr( : m + 1 )
         data%prob%A%col( : data%prob%A%ne ) = A_col( : data%prob%A%ne )
       ELSE
         data%prob%A%ptr( : m + 1 ) = A_ptr( : m + 1 ) + 1
         data%prob%A%col( : data%prob%A%ne ) = A_col( : data%prob%A%ne ) + 1
       END IF

     CASE ( 'SPARSE_BY_COLUMNS' )
       IF ( .NOT. ( PRESENT( A_ptr ) .AND. PRESENT( A_row ) ) ) THEN
         data%qp_inform%status = GALAHAD_error_optional
         GO TO 900
       END IF
       CALL SMT_put( data%prob%A%type, 'SPARSE_BY_COLUMNS',                    &
                     data%qp_inform%alloc_status )
       data%prob%A%n = n ; data%prob%A%m = m
       IF ( data%f_indexing ) THEN
         data%prob%A%ne = A_ptr( n + 1 ) - 1
       ELSE
         data%prob%A%ne = A_ptr( n + 1 )
       END IF
       array_name = 'qp: data%prob%A%ptr'
       CALL SPACE_resize_array( n + 1, data%prob%A%ptr,                        &
              data%qp_inform%status, data%qp_inform%alloc_status,              &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%qp_inform%bad_alloc, out = error )
       IF ( data%qp_inform%status /= 0 ) GO TO 900

       array_name = 'qp: data%prob%A%row'
       CALL SPACE_resize_array( data%prob%A%ne, data%prob%A%row,               &
              data%qp_inform%status, data%qp_inform%alloc_status,              &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%qp_inform%bad_alloc, out = error )
       IF ( data%qp_inform%status /= 0 ) GO TO 900

       array_name = 'qp: data%prob%A%val'
       CALL SPACE_resize_array( data%prob%A%ne, data%prob%A%val,               &
              data%qp_inform%status, data%qp_inform%alloc_status,              &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%qp_inform%bad_alloc, out = error )
       IF ( data%qp_inform%status /= 0 ) GO TO 900

       IF ( data%f_indexing ) THEN
         data%prob%A%ptr( : n + 1 ) = A_ptr( : n + 1 )
         data%prob%A%row( : data%prob%A%ne ) = A_row( : data%prob%A%ne )
       ELSE
         data%prob%A%ptr( : n + 1 ) = A_ptr( : n + 1 ) + 1
         data%prob%A%row( : data%prob%A%ne ) = A_row( : data%prob%A%ne ) + 1
       END IF

     CASE ( 'dense', 'DENSE', 'DENSE_BY_ROWS' )
       CALL SMT_put( data%prob%A%type, 'DENSE',                                &
                     data%qp_inform%alloc_status )
       data%prob%A%n = n ; data%prob%A%m = m
       data%prob%A%ne = m * n

       array_name = 'qp: data%prob%A%val'
       CALL SPACE_resize_array( data%prob%A%ne, data%prob%A%val,               &
              data%qp_inform%status, data%qp_inform%alloc_status,              &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%qp_inform%bad_alloc, out = error )
       IF ( data%qp_inform%status /= 0 ) GO TO 900

     CASE ( 'DENSE_BY_COLUMNS' )
       CALL SMT_put( data%prob%A%type, 'DENSE_BY_COLUMNS',                     &
                     data%qp_inform%alloc_status )
       data%prob%A%n = n ; data%prob%A%m = m
       data%prob%A%ne = m * n

       array_name = 'qp: data%prob%A%val'
       CALL SPACE_resize_array( data%prob%A%ne, data%prob%A%val,               &
              data%qp_inform%status, data%qp_inform%alloc_status,              &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%qp_inform%bad_alloc, out = error )
       IF ( data%qp_inform%status /= 0 ) GO TO 900

     CASE DEFAULT
       data%qp_inform%status = GALAHAD_error_unknown_storage
       GO TO 900
     END SELECT

     status = GALAHAD_ok
     RETURN

!  error returns

 900 CONTINUE
     status = data%qp_inform%status
     RETURN

!  End of subroutine QP_import

     END SUBROUTINE QP_import

!-  G A L A H A D -  Q P _ r e s e t _ c o n t r o l   S U B R O U T I N E  -

     SUBROUTINE QP_reset_control( control, data, status )

!  reset control parameters after import if required.
!  See QP_solve for a description of the required arguments

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( QP_control_type ), INTENT( IN ) :: control
     TYPE ( QP_full_data_type ), INTENT( INOUT ) :: data
     INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status

!  set control in internal data

     data%qp_control = control

!  flag a successful call

     status = GALAHAD_ok
     RETURN

!  end of subroutine QP_reset_control

     END SUBROUTINE QP_reset_control

!-*-*-*-  G A L A H A D -  Q P _ s o l v e _ q p  S U B R O U T I N E  -*-*-*-

     SUBROUTINE QP_solve_qp( data, status, H_val, G, f, A_val, C_l, C_u,       &
                              X_l, X_u, X, C, Y, Z, X_stat, C_stat )

!  solve the quadratic programming problem whose structure was previously
!  imported. See QP_solve for a description of the required arguments.

!--------------------------------
!   D u m m y   A r g u m e n t s
!--------------------------------

!  data is a scalar variable of type QP_full_data_type used for internal data
!
!  status is a scalar variable of type default intege that indicates the
!   success or otherwise of the import. If status = 0, the solve was succesful.
!   For other values see, qp_solve above.
!
!  H_val is a rank-one array of type default real, that holds the values
!   of the  lower triangular part of the Hessian H in the storage scheme
!   specified in qp_import.
!
!  G is a rank-one array of dimension n and type default
!   real, that holds the vector of linear terms of the objective, g.
!   The j-th component of G, j = 1, ... , n, contains (g)_j.
!
!  f is a scalar of type default real, that holds the constant term, f,
!   of the objective.
!
!  A_val is a rank-one array of type default real, that holds the values
!   of the Jacobian A in the storage scheme specified in qp_import.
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
!  X_stat is an optional rank-one array of dimension n and type default
!   integer, which if present will be set on exit to indicate the likely
!   ultimate status of the simple bound constraints. Possible values are
!   X_stat( i ) < 0, the i-th bound constraint is likely in the active set,
!                    on its lower bound,
!               > 0, the i-th bound constraint is likely in the active set
!                    on its upper bound, and
!               = 0, the i-th bound constraint is likely not in the active set
!   X_stat and C_stat are only set if both are present
!
!  C_stat is an optional rank-one array of dimension m and type default
!   integer, which if present will be set on exit to indicate the likely
!   ultimate status of the constraints. Possible values are
!   C_stat( i ) < 0, the i-th constraint is likely in the active set,
!                    on its lower bound,
!               > 0, the i-th constraint is likely in the active set
!                    on its upper bound, and
!               = 0, the i-th constraint is likely not in the active set

     INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status
     TYPE ( QP_full_data_type ), INTENT( INOUT ) :: data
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
       array_name = 'qp: data%prob%G'
       CALL SPACE_resize_array( n, data%prob%G,                                &
              data%qp_inform%status, data%qp_inform%alloc_status,              &
              array_name = array_name,                                         &
              deallocate_error_fatal =                                         &
                data%qp_control%deallocate_error_fatal,                        &
              exact_size = data%qp_control%space_critical,                     &
              bad_alloc = data%qp_inform%bad_alloc,                            &
              out = data%qp_control%error )
       IF ( data%qp_inform%status /= 0 ) GO TO 900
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

!  save the Hessian entries

     IF ( data%prob%H%ne > 0 )                                                 &
       data%prob%H%val( : data%prob%H%ne ) = H_val( : data%prob%H%ne )

!  save the constraint Jacobian entries

     IF ( data%prob%A%ne > 0 )                                                 &
       data%prob%A%val( : data%prob%A%ne ) = A_val( : data%prob%A%ne )

!  call the solver

     CALL QP_solve( data%prob, data%qp_data, data%qp_control,                  &
                     data%qp_inform, C_stat = C_stat, B_stat = X_stat )

!  recover the optimal primal and dual variables, Lagrange multipliers and
!  constraint values

     X( : n ) = data%prob%X( : n )
     Z( : n ) = data%prob%Z( : n )
     Y( : m ) = data%prob%Y( : m )
     C( : m ) = data%prob%C( : m )

     status = data%qp_inform%status
     RETURN

!  error returns

 900 CONTINUE
     status = data%qp_inform%status
     RETURN

!  End of subroutine QP_solve_qp

     END SUBROUTINE QP_solve_qp

!-  G A L A H A D -  Q P _ i n f o r m a t i o n   S U B R O U T I N E  -

     SUBROUTINE QP_information( data, inform, status )

!  return solver information during or after solution by QP
!  See QP_solve for a description of the required arguments

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( QP_full_data_type ), INTENT( INOUT ) :: data
     TYPE ( QP_inform_type ), INTENT( OUT ) :: inform
     INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status

!  recover inform from internal data

     inform = data%qp_inform

!  flag a successful call

     status = GALAHAD_ok
     RETURN

!  end of subroutine QP_information

     END SUBROUTINE QP_information

!  End of module QP

   END MODULE GALAHAD_QP_precision
