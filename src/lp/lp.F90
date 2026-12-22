! THIS VERSION: GALAHAD 5.6 - 2026-12-21 AT 16:08 GMT.
! SPDX-License-Identifier: BSD-3-Clause

#include "galahad_modules.h"

!-*-*-*-*-*-*-*-*-*-*-  G A L A H A D _ L P    M O D U L E  -*-*-*-*-*-*-*-*-*-

!  Copyright reserved, Gould/Orban/Toint, for GALAHAD productions
!  Principal author: Nick Gould

!  History -
!   originally released in GALAHAD Version 5.6. December 19th 2026

!  For full documentation, see
!   http://galahad.rl.ac.uk/galahad-www/specs.html

   MODULE GALAHAD_LP_precision

!     ------------------------------------------------
!     |                                              |
!     | Minimize the linear objective function       |
!     |                                              |
!     |                g^T x + f                     |
!     |                                              |
!     | subject to the linear constraints and bounds |
!     |                                              |
!     |          c_l <= A x <= c_u                   |
!     |          x_l <=  x <= x_u                    |
!     |                                              |
!     | using a variety of methods. This provides a  |
!     | generic interface to all GALAHAD and many    |
!     | other external (if they are available) LP    |
!     | routines                                     |
!     |                                              |
!     ------------------------------------------------

      USE GALAHAD_KINDS_precision, ONLY: ip_, rp_
      USE GALAHAD_CLOCK, ONLY: CLOCK_time
      USE GALAHAD_STRING, ONLY: STRING_lower_word, STRING_upper_case
      USE GALAHAD_SYMBOLS, ONLY: ACTIVE => GALAHAD_ACTIVE,                     &
                                 GALAHAD_ok,                                   &
                                 GALAHAD_error_allocate,                       &
                                 GALAHAD_error_deallocate,                     &
                                 GALAHAD_error_restrictions,                   &
                                 GALAHAD_error_optional,                       &
                                 GALAHAD_error_unknown_storage,                &
                                 GALAHAD_error_ill_conditioned,                &
                                 GALAHAD_error_tiny_step,                      &
                                 GALAHAD_error_scale,                          &
                                 GALAHAD_error_presolve,                       &
                                 GALAHAD_error_lpa,                            &
                                 GALAHAD_error_lpb,                            &
                                 GALAHAD_error_dlp,                            &
                                 GALAHAD_error_unknown_solver,                 &
                                 GALAHAD_warning_inaccurate_solution
      USE GALAHAD_SPACE_precision, ONLY: SPACE_resize_array, SPACE_dealloc_array
      USE GALAHAD_SPECFILE_precision, ONLY: SPECFILE_item_type, SPECFILE_read, &
                                            SPECFILE_assign_value
      USE GALAHAD_SMT_precision, ONLY: SMT_type, SMT_get, SMT_put
      USE GALAHAD_QPT_precision, ONLY: QPT_problem_type, QPT_keyword_A,        &
                                       QPT_summarize_problem
      USE GALAHAD_QPD_precision, ONLY: QPD_data_type, QPD_SIF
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
      USE GALAHAD_LPA_precision, ONLY: LPA_data_type, LPA_control_type,        &
                                       LPA_inform_type, LPA_initialize,        &
                                       LPA_read_specfile, LPA_solve,           &
                                       LPA_terminate
      USE GALAHAD_LPB_precision, ONLY: LPB_control_type, LPB_inform_type,      &
                                       LPB_initialize, LPB_read_specfile,      &
                                       LPB_solve, LPB_terminate
      USE GALAHAD_DLP_precision, ONLY: DLP_control_type, DLP_inform_type,      &
                                       DLP_initialize, DLP_read_specfile,      &
                                       DLP_solve, DLP_terminate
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
      USE GALAHAD_SOPLEX_precision, ONLY: SOPLEX_data_type,                    &
                                          SOPLEX_control_type,                 &
                                          SOPLEX_inform_type,                  &
                                          SOPLEX_initialize, SOPLEX_solve,     &
                                          SOPLEX_terminate

      IMPLICIT NONE ( TYPE, EXTERNAL )

      PRIVATE
      PUBLIC :: LP_initialize, LP_read_specfile, LP_solve,                     &
                LP_terminate, QPT_problem_type, SMT_type, SMT_get, SMT_put,    &
                LP_full_initialize, LP_full_terminate, LP_import,              &
                LP_solve_lp, LP_reset_control, LP_information

!----------------------
!   P a r a m e t e r s
!----------------------

      INTEGER ( KIND = ip_ ), PARAMETER :: len_solver = 20
      REAL ( KIND = rp_ ), PARAMETER :: zero = 0.0_rp_
      REAL ( KIND = rp_ ), PARAMETER :: one = 1.0_rp_
      REAL ( KIND = rp_ ), PARAMETER :: ten = 10.0_rp_

!-------------------------------------------------
!  D e r i v e d   t y p e   d e f i n i t i o n s
!-------------------------------------------------

!  - - - - - - - - - - - - - - - - - - - - - - -
!   control derived type with component defaults
!  - - - - - - - - - - - - - - - - - - - - - - -

      TYPE, PUBLIC :: LP_control_type

!   error and warning diagnostics occur on stream error

        INTEGER ( KIND = ip_ ) :: error = 6

!   general output occurs on stream out

        INTEGER ( KIND = ip_ ) :: out = 6

!   the level of output required is specified by print_level

        INTEGER ( KIND = ip_ ) :: print_level = 0

!   scaling is controled by scale. Possible values are:
!     0  no scaling
!     1  scale to try to map all variables and constraints to [0,1]
!     2  normalize rows of K = ( 0 A(transpose) ) using Curtis and Reid'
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
         "LPPROB.SIF"  // REPEAT( ' ', 20 )

!  all output lines will be prefixed by %prefix(2:LEN(TRIM(%prefix))-1)
!   where %prefix contains the required string enclosed in
!   quotes, e.g. "string" or 'string'

        CHARACTER ( LEN = 30 ) :: prefix = '""                            '

!  control parameters for SCALE

        TYPE ( SCALE_control_type ) :: SCALE_control

!  control parameters for PRESOLVE

        TYPE ( PRESOLVE_control_type ) :: PRESOLVE_control

!  control parameters for LPA

        TYPE ( LPA_control_type ) :: LPA_control

!  control parameters for LPB

        TYPE ( LPB_control_type ) :: LPB_control

!  control parameters for DLP

        TYPE ( DLP_control_type ) :: DLP_control

!  control parameters for BPMPD

        TYPE ( BPMPD_control_type ) :: BPMPD_control

!  control parameters for BQPD

        TYPE ( BQPD_control_type ) :: BQPD_control

!  control parameters for E04NQF

        TYPE ( E04NQF_control_type ) :: E04NQF_control

!  control parameters for HIGHS

        TYPE ( HIGHS_control_type ) :: HIGHS_control

!  control parameters for CLARABEL

        TYPE ( CLARABEL_control_type ) :: CLARABEL_control

!  control parameters for SCS

        TYPE ( SCS_control_type ) :: SCS_control

!  control parameters for CLP

        TYPE ( CLP_control_type ) :: CLP_control
!  control parameters for PIQP

        TYPE ( PIQP_control_type ) :: PIQP_control

!  control parameters for SoPlex

        TYPE ( SOPLEX_control_type ) :: SOPLEX_control

      END TYPE LP_control_type

!  - - - - - - - - - - - - - - - - - - - - - -
!   time derived type with component defaults
!  - - - - - - - - - - - - - - - - - - - - - -

      TYPE, PUBLIC :: LP_time_type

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
      END TYPE LP_time_type

!  - - - - - - - - - - - - - - - - - - - - - - -
!   inform derived type with component defaults
!  - - - - - - - - - - - - - - - - - - - - - - -

      TYPE, PUBLIC :: LP_inform_type

!  return status. See LP_solve for details

        INTEGER ( KIND = ip_ ) :: status = 0

!  the status of the last attempted allocation/deallocation

        INTEGER ( KIND = ip_ ) :: alloc_status = 0

!  the name of the array for which an allocation/deallocation error ocurred

        CHARACTER ( LEN = 80 ) :: bad_alloc = REPEAT( ' ', 80 )

!  the value of the objective function at the best estimate of the solution
!   determined by LP_solve

        REAL ( KIND = rp_ ) :: obj = HUGE( one )

!  the value of the primal infeasibility

        REAL ( KIND = rp_ ) :: primal_infeasibility = HUGE( one )

!  the value of the dual infeasibility

        REAL ( KIND = rp_ ) :: dual_infeasibility = HUGE( one )

!  the value of the complementary slackness

        REAL ( KIND = rp_ ) :: complementary_slackness = HUGE( one )

!  the number of "iterations" required by the selected solver

        INTEGER ( KIND = ip_ ) :: iter = - 1

!  timings (see above)

        TYPE ( LP_time_type ) :: time

!  inform parameters for SCALE

        TYPE ( SCALE_inform_type ) :: SCALE_inform

!  inform parameters for PRESOLVE

        TYPE ( PRESOLVE_inform_type ) :: PRESOLVE_inform

!  inform parameters for LPA

        TYPE ( LPA_inform_type ) :: LPA_inform

!  inform parameters for LPB

        TYPE ( LPB_inform_type ) :: LPB_inform

!  inform parameters for DLP

        TYPE ( DLP_inform_type ) :: DLP_inform

!  inform parameters for BPMPD

        TYPE ( BPMPD_inform_type ) :: BPMPD_inform

!  inform parameters for BQPD

        TYPE ( BQPD_inform_type ) :: BQPD_inform

!  inform parameters for E04NQF

        TYPE ( E04NQF_inform_type ) :: E04NQF_inform

!  inform parameters for HiGHS

        TYPE ( HIGHS_inform_type ) :: HIGHS_inform

!  inform parameters for CLARABEL

        TYPE ( CLARABEL_inform_type ) :: CLARABEL_inform

!  inform parameters for SCS

        TYPE ( SCS_inform_type ) :: SCS_inform

!  inform parameters for CLP

        TYPE ( CLP_inform_type ) :: CLP_inform
!  inform parameters for PIQP

        TYPE ( PIQP_inform_type ) :: PIQP_inform

!  inform parameters for SoPlex

        TYPE ( SOPLEX_inform_type ) :: SOPLEX_inform
      END TYPE LP_inform_type

!  - - - - - - - - - - - - - - - - - - - - - -
!   data derived type with component defaults
!  - - - - - - - - - - - - - - - - - - - - - -

      TYPE, PUBLIC :: LP_data_type

!  name of the solver used, in lower case

        INTEGER ( KIND = ip_ ) :: len_solver = len_solver
        CHARACTER ( LEN = len_solver ) :: solver = REPEAT( ' ', len_solver )

!  the user's gradient, held while a vector of zeros or ones replaces it

        REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: G_user

!  copies of the controls of the GALAHAD solvers, with the value of
!  infinity set by LP

        TYPE ( LPA_control_type ) :: LPA_control
        TYPE ( LPB_control_type ) :: LPB_control
        TYPE ( DLP_control_type ) :: DLP_control

!  data for the solvers (LPB and DLP share the QPD data with SCALE and
!  PRESOLVE)

        TYPE ( QPD_data_type ) :: QPD_data
        TYPE ( LPA_data_type ) :: LPA_data
        TYPE ( BPMPD_data_type ) :: BPMPD_data
        TYPE ( BQPD_data_type ) :: BQPD_data
        TYPE ( E04NQF_data_type ) :: E04NQF_data
        TYPE ( HIGHS_data_type ) :: HIGHS_data
        TYPE ( CLARABEL_data_type ) :: CLARABEL_data
        TYPE ( SCS_data_type ) :: SCS_data
        TYPE ( CLP_data_type ) :: CLP_data
        TYPE ( PIQP_data_type ) :: PIQP_data
        TYPE ( SOPLEX_data_type ) :: SOPLEX_data
      END TYPE LP_data_type

!  - - - - - - - - - - - -
!   full_data derived type
!  - - - - - - - - - - - -

      TYPE, PUBLIC :: LP_full_data_type
        LOGICAL :: f_indexing = .TRUE.
        TYPE ( LP_data_type ) :: LP_data
        TYPE ( LP_control_type ) :: LP_control
        TYPE ( LP_inform_type ) :: LP_inform
        TYPE ( QPT_problem_type ) :: prob
      END TYPE LP_full_data_type

   CONTAINS

!-*-*-*-*-*-   L P _ I N I T I A L I Z E   S U B R O U T I N E   -*-*-*-*-*

      SUBROUTINE LP_initialize( solver, data, control, inform )

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-
!
!  Default control data for LP. This routine should be called before LP_solve
!
!  ---------------------------------------------------------------------------
!
!  Arguments:
!
!  solver   the name of the solver to be used. Possible values are
!           'default' (or ''), which selects 'lpb', and 'lpa', 'lpb', 'dlp',
!           'bpmpd', 'bqpd', 'clarabel', 'clp', 'e04nqf', 'highs', 'piqp',
!           'scs' and 'soplex' (in either case). The external solvers bpmpd,
!           bqpd, clarabel, clp, e04nqf, highs, piqp, scs and soplex are only
!           available if they have been installed. Any other name gives an
!           error (see inform%status)
!  data     private internal data
!  control  a structure containing control information. See preamble
!  inform   a structure containing output information. See preamble.
!           inform%status is GALAHAD_ok (0) on success, and
!           GALAHAD_error_unknown_solver (-26) if the solver is unknown
!
! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Dummy arguments

      CHARACTER ( LEN = * ), INTENT( IN ) :: solver
      TYPE ( LP_data_type ), INTENT( INOUT ) :: data
      TYPE ( LP_control_type ), INTENT( OUT ) :: control
      TYPE ( LP_inform_type ), INTENT( OUT ) :: inform

!  Set control parameters

      CALL SCALE_initialize( data%QPD_data%SCALE_data, control%SCALE_control,  &
                             inform%SCALE_inform )
      control%SCALE_control%prefix    = '" - SCALE:"                   '
      CALL PRESOLVE_initialize( control%PRESOLVE_control,                      &
                                inform%PRESOLVE_inform,                        &
                                data%QPD_data%PRESOLVE_data )

!  record the name of the solver, in lower case so that it may be given
!  in either case

      data%len_solver = MIN( LEN_TRIM( solver ), len_solver )
      data%solver = REPEAT( ' ', len_solver )
      data%solver( 1 : data%len_solver ) = solver( 1 : data%len_solver )
      CALL STRING_lower_word( data%solver )

!  initialize solver-specific controls

      SELECT CASE( TRIM( data%solver ) )

!  = default: LPB =

      CASE ( 'default', '', 'lpb' )
        CALL LPB_initialize( data%QPD_data, control%LPB_control,               &
                             inform%LPB_inform )
        control%LPB_control%prefix = '" - LPB:"                     '

!  = LPA =

      CASE ( 'lpa' )
        CALL LPA_initialize( data%LPA_data, control%LPA_control,               &
                             inform%LPA_inform )
        control%LPA_control%prefix = '" - LPA:"                     '

!  = DLP =

      CASE ( 'dlp' )
        CALL DLP_initialize( data%QPD_data, control%DLP_control,               &
                             inform%DLP_inform )
        control%DLP_control%prefix = '" - DLP:"                     '

!  == BPMPD ==

      CASE ( 'bpmpd' )
        CALL BPMPD_initialize( data%BPMPD_data, control%BPMPD_control,         &
                               inform%BPMPD_inform )

!  == BQPD ==

      CASE ( 'bqpd' )
        CALL BQPD_initialize( data%BQPD_data, control%BQPD_control,            &
                              inform%BQPD_inform )

!  == E04NQF ==

      CASE ( 'e04nqf' )
        CALL E04NQF_initialize( data%E04NQF_data, control%E04NQF_control,      &
                                inform%E04NQF_inform )

!  == HIGHS ==

      CASE ( 'highs' )
        CALL HIGHS_initialize( data%HIGHS_data, control%HIGHS_control,         &
                              inform%HIGHS_inform )

!  == CLARABEL ==

      CASE ( 'clarabel' )
        CALL CLARABEL_initialize( data%CLARABEL_data,                          &
                                  control%CLARABEL_control,                    &
                                  inform%CLARABEL_inform )

!  == SCS ==

      CASE ( 'scs' )
        CALL SCS_initialize( data%SCS_data, control%SCS_control,               &
                             inform%SCS_inform )

!  == CLP ==

      CASE ( 'clp' )
        CALL CLP_initialize( data%CLP_data, control%CLP_control,               &
                             inform%CLP_inform )
!  == PIQP ==

      CASE ( 'piqp' )
        CALL PIQP_initialize( data%PIQP_data, control%PIQP_control,            &
                              inform%PIQP_inform )

!  == SoPlex ==

      CASE ( 'soplex' )
        CALL SOPLEX_initialize( data%SOPLEX_data, control%SOPLEX_control,      &
                                inform%SOPLEX_inform )

!  = unknown solver =

      CASE DEFAULT
        inform%status = GALAHAD_error_unknown_solver
        RETURN
      END SELECT

      inform%status = GALAHAD_ok

      RETURN

!  End of LP_initialize

      END SUBROUTINE LP_initialize

!-*-*-*-*-   L P _ R E A D _ S P E C F I L E  S U B R O U T I N E   -*-*-*-

      SUBROUTINE LP_read_specfile( control, device, alt_specname )

!  Reads the content of a specification file, and performs the assignment of
!  values associated with given keywords to the corresponding control parameters

!  The defauly values as given by LP_initialize could (roughly)
!  have been set as:

! BEGIN LP SPECIFICATIONS (DEFAULT)
!  error-printout-device                             6
!  printout-device                                   6
!  print-level                                       0
!  scale-problem                                     0
!  sif-file-device                                   52
!  infinity-value                                    1.0D+19
!  pre-solve-problem                                 F
!  space-critical                                    F
!  deallocate-error-fatal                            F
!  generate-sif-file                                 F
!  sif-file-name                                     LPPROB.SIF
!  output-line-prefix                                ""
! END LP SPECIFICATIONS (DEFAULT)

!  Dummy arguments

      TYPE ( LP_control_type ), INTENT( INOUT ) :: control
      INTEGER ( KIND = ip_ ), INTENT( IN ) :: device
      CHARACTER( LEN = * ), OPTIONAL :: alt_specname

!  Local variables

      INTEGER ( KIND = ip_ ), PARAMETER :: error = 1
      INTEGER ( KIND = ip_ ), PARAMETER :: out = error + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: print_level = out + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: scale = print_level + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: sif_file_device = scale + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: infinity = sif_file_device + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: presolve = infinity + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: space_critical = presolve + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: deallocate_error_fatal              &
                                             = space_critical + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: generate_sif_file                   &
                                             = deallocate_error_fatal + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: sif_file_name = generate_sif_file + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: prefix = sif_file_name + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: lspec = prefix
      CHARACTER( LEN = 4 ), PARAMETER :: specname = 'LP'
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

      CALL SPECFILE_assign_value( spec( error ),                               &
                                  control%error,                               &
                                  control%error )
      CALL SPECFILE_assign_value( spec( out ),                                 &
                                  control%out,                                 &
                                  control%error )
      CALL SPECFILE_assign_value( spec( print_level ),                         &
                                  control%print_level,                         &
                                  control%error )
      CALL SPECFILE_assign_value( spec( scale ),                               &
                                  control%scale,                               &
                                  control%error )
      CALL SPECFILE_assign_value( spec( sif_file_device ),                     &
                                  control%sif_file_device,                     &
                                  control%error )

!  Set real values

      CALL SPECFILE_assign_value( spec( infinity ),                            &
                                  control%infinity,                            &
                                  control%error )

!  Set logical values

      CALL SPECFILE_assign_value( spec( presolve ),                            &
                                  control%presolve,                            &
                                  control%error )
      CALL SPECFILE_assign_value( spec( space_critical ),                      &
                                  control%space_critical,                      &
                                  control%error )
      CALL SPECFILE_assign_value( spec( deallocate_error_fatal ),              &
                                  control%deallocate_error_fatal,              &
                                  control%error )
      CALL SPECFILE_assign_value( spec( generate_sif_file ),                   &
                                  control%generate_sif_file,                   &
                                  control%error )

!  Set character values

      CALL SPECFILE_assign_value( spec( sif_file_name ),                       &
                                  control%sif_file_name,                       &
                                  control%error )
      CALL SPECFILE_assign_value( spec( prefix ),                              &
                                  control%prefix,                              &
                                  control%error )

!  Make sure that inifinity is set consistently

      control%PRESOLVE_control%infinity = control%infinity
      control%LPA_control%infinity = control%infinity
      control%LPB_control%infinity = control%infinity
      control%DLP_control%infinity = control%infinity

!  Read the specfiles for SCALE, PRESOLVE, LPA, LPB and DLP

      IF ( PRESENT( alt_specname ) ) THEN
        CALL SCALE_read_specfile( control%SCALE_control, device,               &
                              alt_specname = TRIM( alt_specname ) // '-SCALE' )
        CALL PRESOLVE_read_specfile( device, control%PRESOLVE_control,         &
                                     PRESOLVE_inform, alt_specname =           &
                                     TRIM( alt_specname ) // '-PRESOLVE' )
        CALL LPA_read_specfile( control%LPA_control, device,                   &
                                alt_specname = TRIM( alt_specname ) // '-LPA' )
        CALL LPB_read_specfile( control%LPB_control, device,                   &
                                alt_specname = TRIM( alt_specname ) // '-LPB' )
        CALL DLP_read_specfile( control%DLP_control, device,                   &
                                alt_specname = TRIM( alt_specname ) // '-DLP' )
      ELSE
        CALL SCALE_read_specfile( control%SCALE_control, device )
        CALL PRESOLVE_read_specfile( device, control%PRESOLVE_control,         &
                                     PRESOLVE_inform )
        CALL LPA_read_specfile( control%LPA_control, device )
        CALL LPB_read_specfile( control%LPB_control, device )
        CALL DLP_read_specfile( control%DLP_control, device )
      END IF

      RETURN

!  End of LP_read_specfile

      END SUBROUTINE LP_read_specfile

!-*-*-*-*-*-*-*-*-*-   L P _ S O L V E  S U B R O U T I N E   -*-*-*-*-*-*-*-*-

      SUBROUTINE LP_solve( prob, data, control, inform, C_stat, X_stat )

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-
!
!  Minimize the linear objective
!
!                   g^T x + f
!
!  where
!
!        (c_l)_i <= (Ax)_i <= (c_u)_i , i = 1, .... , m,
!
!  and   (x_l)_i <=   x_i  <= (x_u)_i , i = 1, .... , n,
!
!  where x is a vector of n components ( x_1, .... , x_n ),
!  A is an m by n matrix, and any of the bounds (c_l)_i, (c_u)_i
!  (x_l)_i, (x_u)_i may be infinite, using the solver selected when
!  LP_initialize was called.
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
!    to be solved since the last call to LP_initialize, and .FALSE. if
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
!     0  the linear term g will be zero. %G (see below) need not be set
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
!
!   %H is ignored, as are %Hessian_kind, %WEIGHT and %X0. Any values they
!    have on entry are restored on exit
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
!    control%infinity.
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
!    control%infinity.
!
!   %Z is a REAL array of length %n, which must be set by the user to
!    appropriate estimates of the values of the dual variables
!    (Lagrange multipliers corresponding to the simple bound constraints
!    x_l <= x <= x_u). On successful exit, it will contain
!   the required vector of dual variables.
!
!  data is a structure of type LP_data_type which holds private internal data
!
!  control is a structure of type LP_control_type that controls the
!   execution of the subroutine and must be set by the user. Default values for
!   the elements may be set by a call to LP_initialize. See the preamble
!   for details
!
!  inform is a structure of type LP_inform_type that provides
!    information on exit from LP_solve. The component status
!    has possible values:
!
!     0 Normal termination with a locally optimal solution.
!
!     2 The solver found a solution, but only to reduced accuracy.
!
!    -1 An allocation error occured; the status is given in the component
!       alloc_status.
!
!    -2 A deallocation error occured; the status is given in the component
!       alloc_status.
!
!    -3 one of the restrictions
!        prob%n     >=  1
!        prob%m     >=  0
!        prob%A%type in { 'DENSE', 'SPARSE_BY_ROWS', 'COORDINATE' }
!       has been violated.
!
!   -26 The requested solver is not known.
!
!   -61 SCALE failed; its return status is given in inform%SCALE_inform%status
!
!   -62 PRESOLVE failed; its return status is given in
!       inform%PRESOLVE_inform%status
!
!  -100 LPA failed; its return status is given in inform%LPA_inform%status
!
!  -101 LPB failed; its return status is given in inform%LPB_inform%status
!
!  -102 DLP failed; its return status is given in inform%DLP_inform%status
!
!  < -110 One of the external solvers failed, or is unavailable; the status
!       is that returned by the solver, and its own inform component
!       gives details
!
!  C_stat is an optional INTEGER array of length m, which if present will be
!   set on exit to indicate the likely ultimate status of the constraints
!   (only by the GALAHAD solvers LPA, LPB and DLP). Possible values are
!   C_stat( i ) < 0, the i-th constraint is likely in the active set,
!                    on its lower bound,
!               > 0, the i-th constraint is likely in the active set
!                    on its upper bound, and
!               = 0, the i-th constraint is likely not in the active set
!
!  X_stat is an optional  INTEGER array of length n, which if present will be
!   set on exit to indicate the likely ultimate status of the simple bound
!   constraints (only by the GALAHAD solvers LPA, LPB and DLP). Possible
!   values are
!   X_stat( i ) < 0, the i-th bound constraint is likely in the active set,
!                    on its lower bound,
!               > 0, the i-th bound constraint is likely in the active set
!                    on its upper bound, and
!               = 0, the i-th bound constraint is likely not in the active set
!
! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Dummy arguments

      TYPE ( QPT_problem_type ), INTENT( INOUT ) :: prob
      TYPE ( LP_data_type ), INTENT( INOUT ) :: data
      TYPE ( LP_control_type ), INTENT( IN ) :: control
      TYPE ( LP_inform_type ), INTENT( OUT ) :: inform
      INTEGER ( KIND = ip_ ), INTENT( OUT ), OPTIONAL,                         &
                                             DIMENSION( prob%m ) :: C_stat
      INTEGER ( KIND = ip_ ), INTENT( OUT ), OPTIONAL,                         &
                                             DIMENSION( prob%n ) :: X_stat

!  Local variables

      INTEGER ( KIND = ip_ ) :: h_ne, hessian_kind, gradient_kind, alloc_status
      LOGICAL :: h_type_set, swap_g
      CHARACTER ( LEN = 30 ) :: h_type

!  the objective is linear, so the Hessian is replaced by the zero matrix
!  for the solve, and the user's Hessian information (%H%type, %H%ne and
!  %Hessian_kind) is restored afterwards

      h_type_set = ALLOCATED( prob%H%type )
      IF ( h_type_set ) h_type = SMT_get( prob%H%type )
      h_ne = prob%H%ne ; hessian_kind = prob%Hessian_kind
      CALL SMT_put( prob%H%type, 'ZERO', alloc_status )
      IF ( alloc_status /= 0 ) THEN
        inform%status = GALAHAD_error_allocate
        inform%alloc_status = alloc_status
        inform%bad_alloc = 'lp: prob%H%type'
        GO TO 800
      END IF
      prob%H%ne = 0

!  the GALAHAD solvers treat the objective as linear when %Hessian_kind is
!  0, while the external solvers require a general (here zero) Hessian,
!  indicated by %Hessian_kind < 0. The external solvers also require the
!  gradient to be given explicitly. If it is zero or one, %G is replaced
!  by an appropriate vector for the solve, and the user's %G (and
!  %gradient_kind) are restored afterwards

      gradient_kind = prob%gradient_kind
      SELECT CASE( TRIM( data%solver ) )
      CASE ( 'default', '', 'lpa', 'lpb', 'dlp' )
        prob%Hessian_kind = 0
        swap_g = .FALSE.
      CASE DEFAULT
        prob%Hessian_kind = - 1
        swap_g = gradient_kind == 0 .OR. gradient_kind == 1
      END SELECT
      IF ( swap_g ) THEN
        CALL MOVE_ALLOC( prob%G, data%G_user )
        ALLOCATE( prob%G( prob%n ), STAT = alloc_status )
        IF ( alloc_status /= 0 ) THEN
          CALL MOVE_ALLOC( data%G_user, prob%G )
          inform%status = GALAHAD_error_allocate
          inform%alloc_status = alloc_status
          inform%bad_alloc = 'lp: prob%G'
          GO TO 700
        END IF
        IF ( gradient_kind == 0 ) THEN
          prob%G( : prob%n ) = zero
        ELSE
          prob%G( : prob%n ) = one
        END IF
        prob%gradient_kind = 2
      END IF

!  solve the problem

      CALL LP_solve_main( prob, data, control, inform, C_stat, X_stat )

!  restore the user's gradient

      IF ( swap_g ) THEN
        DEALLOCATE( prob%G, STAT = alloc_status )
        CALL MOVE_ALLOC( data%G_user, prob%G )
        prob%gradient_kind = gradient_kind
      END IF

!  restore the user's Hessian information

  700 CONTINUE
      IF ( h_type_set ) THEN
        CALL SMT_put( prob%H%type, TRIM( h_type ), alloc_status )
      ELSE
        DEALLOCATE( prob%H%type, STAT = alloc_status )
      END IF
      prob%H%ne = h_ne ; prob%Hessian_kind = hessian_kind

  800 CONTINUE
      RETURN

!  End of LP_solve

      END SUBROUTINE LP_solve

!-*-*-*-*-*-*-*-   L P _ S O L V E _ M A I N  S U B R O U T I N E   -*-*-*-*-*-

      SUBROUTINE LP_solve_main( prob, data, control, inform, C_stat, X_stat )

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-
!
!  Solve the linear program described in LP_solve. On entry, the Hessian
!  of prob is the zero matrix, and if an external solver is used, prob%G
!  holds the gradient. Arguments are as for LP_solve
!
! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Dummy arguments

      TYPE ( QPT_problem_type ), INTENT( INOUT ) :: prob
      TYPE ( LP_data_type ), INTENT( INOUT ) :: data
      TYPE ( LP_control_type ), INTENT( IN ) :: control
      TYPE ( LP_inform_type ), INTENT( INOUT ) :: inform
      INTEGER ( KIND = ip_ ), INTENT( OUT ), OPTIONAL,                         &
                                             DIMENSION( prob%m ) :: C_stat
      INTEGER ( KIND = ip_ ), INTENT( OUT ), OPTIONAL,                         &
                                             DIMENSION( prob%n ) :: X_stat

!  Local variables

      INTEGER ( KIND = ip_ ) :: i
      REAL :: time_start, time_now, time_end
      REAL ( KIND = rp_ ) :: clock_start, clock_now, clock_end
      REAL ( KIND = rp_ ) :: val
      LOGICAL :: printi, presolve, inaccurate
      CHARACTER ( LEN = 80 ) :: array_name
      CHARACTER ( LEN = len_solver ) :: solver

!  prefix for all output

      CHARACTER ( LEN = LEN( TRIM( control%prefix ) ) - 2 ) :: prefix
      IF ( LEN( TRIM( control%prefix ) ) > 2 )                                 &
        prefix = control%prefix( 2 : LEN( TRIM( control%prefix ) ) - 1 )

      IF ( control%out > 0 .AND. control%print_level >= 5 )                    &
        WRITE( control%out, "( A, ' entering LP_solve ' )" ) prefix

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

      inform%status = GALAHAD_ok ; inaccurate = .FALSE.

!  basic single line of output per iteration

      printi = control%out > 0 .AND. control%print_level >= 1

!  ensure that input parameters are within allowed ranges

      IF ( prob%n < 1 .OR. prob%m < 0 .OR.                                     &
           .NOT. QPT_keyword_A( prob%A%type ) ) THEN
        inform%status = GALAHAD_error_restrictions
        IF ( control%error > 0 .AND. control%print_level > 0 )                 &
          WRITE( control%error,                                                &
           "( ' ', /, A, '   **  Error return ', I0, ' from LP ' )" )          &
          prefix, inform%status
        GO TO 800
      END IF

!  the default solver is LPB

      solver = data%solver
      IF ( TRIM( solver ) == 'default' .OR. LEN_TRIM( solver ) == 0 )          &
        solver = 'lpb'

!  record matrix dimensions

      prob%A%m = prob%m ; prob%A%n = prob%n
      prob%H%m = prob%n ; prob%H%n = prob%n
      IF ( SMT_get( prob%A%type ) == 'DENSE' ) THEN
        prob%A%ne = prob%m * prob%n
      ELSE IF ( SMT_get( prob%A%type ) == 'SPARSE_BY_ROWS' ) THEN
        prob%A%ne = prob%A%ptr( prob%m + 1 ) - 1
      END IF

!  if required, write out problem

      IF ( control%out > 0 .AND. control%print_level >= 20 )                   &
        CALL QPT_summarize_problem( control%out, prob )

!  allocate workspace

      array_name = 'lp: data%QPD_data%SH'
      CALL SPACE_resize_array( prob%n, data%QPD_data%SH, inform%status,        &
             inform%alloc_status, array_name = array_name,                     &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

!  -----------------------------
!  scale the problem if required
!  -----------------------------

      IF ( control%scale < 0 ) THEN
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

      presolve = control%presolve
      IF ( presolve ) THEN
        array_name = 'lp: prob%X_status'
        CALL SPACE_resize_array( prob%n, prob%X_status, inform%status,         &
               inform%alloc_status, array_name = array_name,                   &
               deallocate_error_fatal = control%deallocate_error_fatal,        &
               exact_size = control%space_critical,                            &
               bad_alloc = inform%bad_alloc, out = control%error )
        IF ( inform%status /= GALAHAD_ok ) GO TO 900

        array_name = 'lp: prob%C_status'
        CALL SPACE_resize_array( prob%m, prob%C_status, inform%status,         &
               inform%alloc_status, array_name = array_name,                   &
               deallocate_error_fatal = control%deallocate_error_fatal,        &
               exact_size = control%space_critical,                            &
               bad_alloc = inform%bad_alloc, out = control%error )
        IF ( inform%status /= GALAHAD_ok ) GO TO 900

        array_name = 'lp: prob%Z_l'
        CALL SPACE_resize_array( prob%n, prob%Z_l, inform%status,              &
               inform%alloc_status, array_name = array_name,                   &
               deallocate_error_fatal = control%deallocate_error_fatal,        &
               exact_size = control%space_critical,                            &
               bad_alloc = inform%bad_alloc, out = control%error )
        IF ( inform%status /= GALAHAD_ok ) GO TO 900

        array_name = 'lp: prob%Z_u'
        CALL SPACE_resize_array( prob%n, prob%Z_u, inform%status,              &
               inform%alloc_status, array_name = array_name,                   &
               deallocate_error_fatal = control%deallocate_error_fatal,        &
               exact_size = control%space_critical,                            &
               bad_alloc = inform%bad_alloc, out = control%error )
        IF ( inform%status /= GALAHAD_ok ) GO TO 900

        array_name = 'lp: prob%Y_l'
        CALL SPACE_resize_array( prob%m, prob%Y_l, inform%status,              &
               inform%alloc_status, array_name = array_name,                   &
               deallocate_error_fatal = control%deallocate_error_fatal,        &
               exact_size = control%space_critical,                            &
               bad_alloc = inform%bad_alloc, out = control%error )
        IF ( inform%status /= GALAHAD_ok ) GO TO 900

        array_name = 'lp: prob%Y_u'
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
       &    ' n = ', I0, ', m = ', I0, ', a_ne = ', I0 )" )                    &
            prefix, prob%n, prob%m, MAX( 0, prob%A%ne )

!  ensure that data will be restored after the presolve

        data%QPD_data%PRESOLVE_control = control%PRESOLVE_control
        data%QPD_data%PRESOLVE_control%infinity = control%infinity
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
          inform%status = GALAHAD_error_presolve ; GO TO 650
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
          inform%status = GALAHAD_error_presolve ; GO TO 650
        END IF

!  record the presolved matrix dimensions (the Hessian remains zero)

        prob%H%ne = 0
        IF ( SMT_get( prob%H%type ) == 'SPARSE_BY_ROWS' ) THEN
          IF ( ALLOCATED( prob%H%ptr ) ) THEN
            IF ( SIZE( prob%H%ptr ) > prob%n )                                 &
              prob%H%ne = prob%H%ptr( prob%n + 1 ) - 1
          END IF
        END IF
        IF ( SMT_get( prob%A%type ) == 'DENSE' ) THEN
          prob%A%ne = prob%m * prob%n
        ELSE IF ( SMT_get( prob%A%type ) == 'SPARSE_BY_ROWS' ) THEN
          prob%A%ne = prob%A%ptr( prob%m + 1 ) - 1
        END IF

        IF ( printi ) WRITE( control%out,                                      &
          "( A, ' updated dimensions:  n = ', I0,                              &
       &    ', m = ', I0, ', a_ne = ', I0, /,                                  &
       &    A, ' preprocessing time = ', F0.2,                                 &
       &    ', number of transformations = ', I0, / )" )                       &
            prefix, prob%n, prob%m, MAX( 0, prob%A%ne ),                       &
            prefix, time_end - time_now, inform%PRESOLVE_inform%nbr_transforms
      END IF

      IF ( prob%n > 0 ) THEN

!  -----------------------------
!  scale the problem if required
!  -----------------------------

        IF ( control%scale > 0 ) THEN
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
            inform%status = GALAHAD_error_scale ; GO TO 600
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
            inform%status = GALAHAD_error_scale ; GO TO 600
          END IF
        END IF

!  ------------------
!  call the optimizer
!  ------------------

        CALL CPU_TIME( time_now ) ; CALL CLOCK_time( clock_now )
        SELECT CASE( TRIM( solver ) )

!  == LPA ==

        CASE ( 'lpa' )
          IF ( printi ) WRITE( control%out,                                    &
              "( A, ' ** GALAHAD LPA solver used **' )" ) prefix
          data%LPA_control = control%LPA_control
          data%LPA_control%infinity = control%infinity
          CALL LPA_solve( prob, data%LPA_data, data%LPA_control,               &
                          inform%LPA_inform, C_stat, X_stat )
          inform%iter = inform%LPA_inform%iter
          IF ( inform%LPA_inform%status /= GALAHAD_ok ) THEN
            IF ( printi ) WRITE( control%out,                                  &
              "( A, ' GALAHAD LPA solve error status = ', I0 )" ) prefix,      &
              inform%LPA_inform%status
            inform%status = GALAHAD_error_lpa ; GO TO 700
          END IF

!  == LPB ==

        CASE ( 'lpb' )
          IF ( printi ) WRITE( control%out,                                    &
              "( A, ' ** GALAHAD LPB solver used **' )" ) prefix
          data%LPB_control = control%LPB_control
          data%LPB_control%infinity = control%infinity
          CALL LPB_solve( prob, data%QPD_data, data%LPB_control,               &
                          inform%LPB_inform, C_stat, X_stat )
          inform%iter = inform%LPB_inform%iter
          IF ( inform%LPB_inform%status /= GALAHAD_ok .AND.                    &
               inform%LPB_inform%status /= GALAHAD_error_ill_conditioned .AND. &
               inform%LPB_inform%status /= GALAHAD_error_tiny_step ) THEN
            IF ( printi ) WRITE( control%out,                                  &
              "( A, ' GALAHAD LPB solve error status = ', I0 )" ) prefix,      &
              inform%LPB_inform%status
            inform%status = GALAHAD_error_lpb ; GO TO 700
          END IF

!  == DLP ==

        CASE ( 'dlp' )
          IF ( printi ) WRITE( control%out,                                    &
              "( A, ' ** GALAHAD DLP solver used **' )" ) prefix
          data%DLP_control = control%DLP_control
          data%DLP_control%infinity = control%infinity
          CALL DLP_solve( prob, data%QPD_data, data%DLP_control,               &
                          inform%DLP_inform, C_stat, X_stat )
          inform%iter = inform%DLP_inform%iter
          IF ( inform%DLP_inform%status /= GALAHAD_ok ) THEN
            IF ( printi ) WRITE( control%out,                                  &
              "( A, ' GALAHAD DLP solve error status = ', I0 )" ) prefix,      &
              inform%DLP_inform%status
            inform%status = GALAHAD_error_dlp ; GO TO 700
          END IF

!  == BPMPD ==

        CASE ( 'bpmpd' )
          IF ( printi ) WRITE( control%out,                                    &
              "( A, ' ** BPMPD solver used **' )" ) prefix
          CALL BPMPD_solve( prob, data%BPMPD_data, control%BPMPD_control,      &
                            inform%BPMPD_inform )
          inform%iter = inform%BPMPD_inform%iter
          inform%status = inform%BPMPD_inform%status
          IF ( inform%status /= GALAHAD_ok ) THEN
            IF ( printi ) WRITE( control%out, "( A,                            &
           &  ' BPMPD solve error status = ', I0 )" ) prefix, inform%status
            GO TO 700
          END IF

!  == BQPD ==

        CASE ( 'bqpd' )
          IF ( printi ) WRITE( control%out,                                    &
              "( A, ' ** BQPD solver used **' )" ) prefix
          CALL BQPD_solve( prob, data%BQPD_data, control%BQPD_control,         &
                           inform%BQPD_inform )
          inform%iter = inform%BQPD_inform%iter
          inform%status = inform%BQPD_inform%status
          IF ( inform%status /= GALAHAD_ok ) THEN
            IF ( printi ) WRITE( control%out, "( A,                            &
           &  ' BQPD solve error status = ', I0 )" ) prefix, inform%status
            GO TO 700
          END IF

!  == Clarabel ==

        CASE ( 'clarabel' )
          IF ( printi ) WRITE( control%out,                                    &
              "( A, ' ** CLARABEL solver used **' )" ) prefix
          CALL CLARABEL_solve( prob, data%CLARABEL_data,                       &
                               control%CLARABEL_control,                       &
                               inform%CLARABEL_inform )
          inform%status = inform%CLARABEL_inform%status
          inform%iter = inform%CLARABEL_inform%iter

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

        CASE ( 'e04nqf' )
          IF ( printi ) WRITE( control%out,                                    &
              "( A, ' ** E04NQF solver used **' )" ) prefix
          CALL E04NQF_solve( prob, data%E04NQF_data, control%E04NQF_control,   &
                             inform%E04NQF_inform )
          inform%iter = inform%E04NQF_inform%iter
          inform%status = inform%E04NQF_inform%status
          IF ( inform%status /= GALAHAD_ok ) THEN
            IF ( printi ) WRITE( control%out, "( A,                            &
           &  ' E04NQF solve error status = ', I0 )" ) prefix, inform%status
            GO TO 700
          END IF

!  == HiGHS ==

        CASE ( 'highs' )
          IF ( printi ) WRITE( control%out,                                    &
              "( A, ' ** HIGHS solver used **' )" ) prefix
          CALL HIGHS_solve( prob, data%HIGHS_data, control%HIGHS_control,      &
                            inform%HIGHS_inform )
          inform%iter = inform%HIGHS_inform%iter
          inform%status = inform%HIGHS_inform%status
          IF ( inform%status /= GALAHAD_ok ) THEN
            IF ( printi ) WRITE( control%out, "( A,                            &
           &  ' HIGHS solve error status = ', I0 )" ) prefix, inform%status
            GO TO 700
          END IF

!  == SCS ==

        CASE ( 'scs' )
          IF ( printi ) WRITE( control%out,                                    &
              "( A, ' ** SCS solver used **' )" ) prefix
          CALL SCS_solve( prob, data%SCS_data, control%SCS_control,            &
                          inform%SCS_inform )
          inform%status = inform%SCS_inform%status
          inform%iter = inform%SCS_inform%iter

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

        CASE ( 'clp' )
          IF ( printi ) WRITE( control%out,                                    &
              "( A, ' ** CLP solver used **' )" ) prefix
          CALL CLP_solve( prob, data%CLP_data, control%CLP_control,            &
                          inform%CLP_inform )
          inform%iter = inform%CLP_inform%iter
          inform%status = inform%CLP_inform%status
          IF ( inform%status /= GALAHAD_ok ) THEN
            IF ( printi ) WRITE( control%out, "( A,                            &
           &  ' CLP solve error status = ', I0 )" ) prefix, inform%status
            GO TO 700
          END IF
!  == PIQP ==

        CASE ( 'piqp' )
          IF ( printi ) WRITE( control%out,                                    &
              "( A, ' ** PIQP solver used **' )" ) prefix
          CALL PIQP_solve( prob, data%PIQP_data, control%PIQP_control,         &
                           inform%PIQP_inform )
          inform%iter = inform%PIQP_inform%iter
          inform%status = inform%PIQP_inform%status
          IF ( inform%status /= GALAHAD_ok ) THEN
            IF ( printi ) WRITE( control%out, "( A,                            &
           &  ' PIQP solve error status = ', I0 )" ) prefix, inform%status
            GO TO 700
          END IF

!  == SoPlex ==

        CASE ( 'soplex' )
          IF ( printi ) WRITE( control%out,                                    &
              "( A, ' ** SoPlex solver used **' )" ) prefix
          CALL SOPLEX_solve( prob, data%SOPLEX_data, control%SOPLEX_control,   &
                             inform%SOPLEX_inform )
          inform%iter = inform%SOPLEX_inform%iter
          inform%status = inform%SOPLEX_inform%status
          IF ( inform%status /= GALAHAD_ok ) THEN
            IF ( printi ) WRITE( control%out, "( A,                            &
           &  ' SoPlex solve error status = ', I0 )" ) prefix, inform%status
            GO TO 700
          END IF

!  = unknown solver (LP_initialize will already have reported this) =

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

        IF ( control%scale > 0 ) THEN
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
            IF ( inform%status == GALAHAD_ok )                                 &
              inform%status = GALAHAD_error_scale
          END IF
        END IF
      ELSE
        inform%status = GALAHAD_ok
        inform%obj = prob%f
      END IF

!  restore from presolve

  600 CONTINUE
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

  650 CONTINUE
      IF ( control%scale < 0 ) THEN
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
          IF ( inform%status == GALAHAD_ok )                                   &
            inform%status = GALAHAD_error_scale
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
        inform%primal_infeasibility = MAX( inform%primal_infeasibility,        &
           MAX( zero, prob%X_l( i ) - val,  val - prob%X_u( i ) ) )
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

!  compute the objective function g^T x + f and the dual residual
!  g - A^T y - z, where g is zero, one or given by prob%G

      SELECT CASE ( prob%gradient_kind )
      CASE ( 0 )
        inform%obj = prob%f
        data%QPD_data%SH( : prob%n ) = - prob%Z( : prob%n )
      CASE ( 1 )
        inform%obj = SUM( prob%X( : prob%n ) ) + prob%f
        data%QPD_data%SH( : prob%n ) = one - prob%Z( : prob%n )
      CASE DEFAULT
        inform%obj = DOT_PRODUCT( prob%X( : prob%n ), prob%G( : prob%n ) )     &
                       + prob%f
        data%QPD_data%SH( : prob%n ) = prob%G( : prob%n ) - prob%Z( : prob%n )
      END SELECT
      CALL mop_AX( - one, prob%A, prob%Y( : prob%m ), one,                     &
                   data%QPD_data%SH( : prob%n ), symmetric = .FALSE.,          &
                   transpose = .TRUE. )
      inform%dual_infeasibility = MAXVAL( ABS( data%QPD_data%SH( : prob%n ) ) )

!  flag a solution that has only been found to reduced accuracy

      IF ( inaccurate .AND. inform%status == GALAHAD_ok )                      &
        inform%status = GALAHAD_warning_inaccurate_solution

!  return

  800 CONTINUE
      CALL CPU_TIME( time_end ) ; CALL CLOCK_time( clock_end )
      inform%time%total = inform%time%total + time_end - time_start
      inform%time%clock_total                                                  &
        = inform%time%clock_total + clock_end - clock_start
      IF ( control%out > 0 .AND. control%print_level >= 5 )                    &
        WRITE( control%out, "( A, ' leaving LP_solve ' )" ) prefix
      RETURN

!  allocation error

  900 CONTINUE
      inform%status = GALAHAD_error_allocate
      IF ( printi ) WRITE( control%out,                                        &
        "( A, ' ** Message from -LP_solve-', /,  A,                            &
       &      ' Allocation error, for ', A, /, A, ' status = ', I0 ) " )       &
        prefix, prefix, inform%bad_alloc, inform%alloc_status
      IF ( control%out > 0 .AND. control%print_level >= 5 )                    &
        WRITE( control%out, "( A, ' leaving LP_solve ' )" ) prefix
      RETURN

!  End of LP_solve_main

      END SUBROUTINE LP_solve_main

!-*-*-*-*-*-*-   L P _ T E R M I N A T E   S U B R O U T I N E   -*-*-*-*-*

      SUBROUTINE LP_terminate( data, control, inform )

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-
!
!      ..............................................
!      .                                            .
!      .  Deallocate internal arrays at the end     .
!      .  of the computation                        .
!      .                                            .
!      ..............................................
!
!  Arguments:
!
!   data    see Subroutine LP_initialize
!   control see Subroutine LP_initialize
!   inform  see Subroutine LP_solve
!
! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Dummy arguments

      TYPE ( LP_data_type ), INTENT( INOUT ) :: data
      TYPE ( LP_control_type ), INTENT( IN ) :: control
      TYPE ( LP_inform_type ), INTENT( INOUT ) :: inform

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
        IF ( control%deallocate_error_fatal ) RETURN
      END IF

!  Deallocate all arrays allocated by the supported LP solvers

      SELECT CASE( TRIM( data%solver ) )

!  == LPA ==

      CASE ( 'lpa' )
        CALL LPA_terminate( data%LPA_data, control%LPA_control,                &
                            inform%LPA_inform )
        IF ( inform%LPA_inform%status /= GALAHAD_ok ) THEN
          inform%status = GALAHAD_error_deallocate
          inform%alloc_status = inform%LPA_inform%alloc_status
          IF ( control%deallocate_error_fatal ) RETURN
        END IF

!  == LPB (the default) ==

      CASE ( 'default', '', 'lpb' )
        CALL LPB_terminate( data%QPD_data, control%LPB_control,                &
                            inform%LPB_inform )
        IF ( inform%LPB_inform%status /= GALAHAD_ok ) THEN
          inform%status = GALAHAD_error_deallocate
          inform%alloc_status = inform%LPB_inform%alloc_status
          IF ( control%deallocate_error_fatal ) RETURN
        END IF

!  == DLP ==

      CASE ( 'dlp' )
        CALL DLP_terminate( data%QPD_data, control%DLP_control,                &
                            inform%DLP_inform )
        IF ( inform%DLP_inform%status /= GALAHAD_ok ) THEN
          inform%status = GALAHAD_error_deallocate
          inform%alloc_status = inform%DLP_inform%alloc_status
          IF ( control%deallocate_error_fatal ) RETURN
        END IF

!  == BPMPD ==

      CASE ( 'bpmpd' )
        CALL BPMPD_terminate( data%BPMPD_data, control%BPMPD_control,          &
                             inform%BPMPD_inform )
        IF ( inform%BPMPD_inform%status == GALAHAD_error_deallocate ) THEN
          inform%status = GALAHAD_error_deallocate
          inform%alloc_status = inform%BPMPD_inform%alloc_status
          inform%bad_alloc = inform%BPMPD_inform%bad_alloc
        END IF

!  == BQPD ==

      CASE ( 'bqpd' )
        CALL BQPD_terminate( data%BQPD_data, control%BQPD_control,             &
                             inform%BQPD_inform )
        IF ( inform%BQPD_inform%status == GALAHAD_error_deallocate ) THEN
          inform%status = GALAHAD_error_deallocate
          inform%alloc_status = inform%BQPD_inform%alloc_status
          inform%bad_alloc = inform%BQPD_inform%bad_alloc
        END IF

!  == Clarabel ==

      CASE ( 'clarabel' )
        CALL CLARABEL_terminate( data%CLARABEL_data,                           &
                                 control%CLARABEL_control,                     &
                                 inform%CLARABEL_inform )
        IF ( inform%CLARABEL_inform%status == GALAHAD_error_deallocate ) THEN
          inform%status = GALAHAD_error_deallocate
          inform%alloc_status = inform%CLARABEL_inform%alloc_status
          inform%bad_alloc = inform%CLARABEL_inform%bad_alloc
        END IF

!  == E04NQF ==

      CASE ( 'e04nqf' )
        CALL E04NQF_terminate( data%E04NQF_data, control%E04NQF_control,       &
                               inform%E04NQF_inform )
        IF ( inform%E04NQF_inform%status == GALAHAD_error_deallocate ) THEN
          inform%status = GALAHAD_error_deallocate
          inform%alloc_status = inform%E04NQF_inform%alloc_status
          inform%bad_alloc = inform%E04NQF_inform%bad_alloc
        END IF

!  == HiGHS ==

      CASE ( 'highs' )
        CALL HIGHS_terminate( data%HIGHS_data, control%HIGHS_control,          &
                              inform%HIGHS_inform )
        IF ( inform%HIGHS_inform%status == GALAHAD_error_deallocate ) THEN
          inform%status = GALAHAD_error_deallocate
          inform%alloc_status = inform%HIGHS_inform%alloc_status
          inform%bad_alloc = inform%HIGHS_inform%bad_alloc
        END IF

!  == SCS ==

      CASE ( 'scs' )
        CALL SCS_terminate( data%SCS_data, control%SCS_control,                &
                            inform%SCS_inform )
        IF ( inform%SCS_inform%status == GALAHAD_error_deallocate ) THEN
          inform%status = GALAHAD_error_deallocate
          inform%alloc_status = inform%SCS_inform%alloc_status
          inform%bad_alloc = inform%SCS_inform%bad_alloc
        END IF

!  == CLP ==

      CASE ( 'clp' )
        CALL CLP_terminate( data%CLP_data, control%CLP_control,                &
                            inform%CLP_inform )
        IF ( inform%CLP_inform%status == GALAHAD_error_deallocate ) THEN
          inform%status = GALAHAD_error_deallocate
          inform%alloc_status = inform%CLP_inform%alloc_status
          inform%bad_alloc = inform%CLP_inform%bad_alloc
        END IF
!  == PIQP ==

      CASE ( 'piqp' )
        CALL PIQP_terminate( data%PIQP_data, control%PIQP_control,             &
                             inform%PIQP_inform )
        IF ( inform%PIQP_inform%status == GALAHAD_error_deallocate ) THEN
          inform%status = GALAHAD_error_deallocate
          inform%alloc_status = inform%PIQP_inform%alloc_status
          inform%bad_alloc = inform%PIQP_inform%bad_alloc
        END IF

!  == SoPlex ==

      CASE ( 'soplex' )
        CALL SOPLEX_terminate( data%SOPLEX_data, control%SOPLEX_control,       &
                               inform%SOPLEX_inform )
        IF ( inform%SOPLEX_inform%status == GALAHAD_error_deallocate ) THEN
          inform%status = GALAHAD_error_deallocate
          inform%alloc_status = inform%SOPLEX_inform%alloc_status
          inform%bad_alloc = inform%SOPLEX_inform%bad_alloc
        END IF
      END SELECT

!  Deallocate the workspace allocated by LP

      array_name = 'lp: data%QPD_data%SH'
      CALL SPACE_dealloc_array( data%QPD_data%SH,                              &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'lp: data%G_user'
      CALL SPACE_dealloc_array( data%G_user,                                   &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      RETURN

!  End of subroutine LP_terminate

      END SUBROUTINE LP_terminate

!- G A L A H A D -  L P _ F U L L _ I N I T I A L I Z E  S U B R O U T I N E -

     SUBROUTINE LP_full_initialize( solver, data, control, inform )

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!   Provide default values for LP controls

!   Arguments:

!   solver   the name of the solver to be used (see LP_initialize)
!   data     private internal data
!   control  a structure containing control information. See preamble
!   inform   a structure containing output information. See preamble

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     CHARACTER ( LEN = * ), INTENT( IN ) :: solver
     TYPE ( LP_full_data_type ), INTENT( INOUT ) :: data
     TYPE ( LP_control_type ), INTENT( OUT ) :: control
     TYPE ( LP_inform_type ), INTENT( OUT ) :: inform

     CALL LP_initialize( solver, data%lp_data, control, inform )

     RETURN

!  End of subroutine LP_full_initialize

     END SUBROUTINE LP_full_initialize

! -  G A L A H A D -  L P _ f u l l _ t e r m i n a t e  S U B R O U T I N E -

     SUBROUTINE LP_full_terminate( data, control, inform )

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!   Deallocate all private storage

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( LP_full_data_type ), INTENT( INOUT ) :: data
     TYPE ( LP_control_type ), INTENT( IN ) :: control
     TYPE ( LP_inform_type ), INTENT( INOUT ) :: inform

!-----------------------------------------------
!   L o c a l   V a r i a b l e s
!-----------------------------------------------

     CHARACTER ( LEN = 80 ) :: array_name

!  deallocate workspace

     CALL LP_terminate( data%lp_data, control, inform )

!  deallocate any internal problem arrays

     array_name = 'lp: data%prob%X'
     CALL SPACE_dealloc_array( data%prob%X,                                    &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'lp: data%prob%X_l'
     CALL SPACE_dealloc_array( data%prob%X_l,                                  &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'lp: data%prob%X_u'
     CALL SPACE_dealloc_array( data%prob%X_u,                                  &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'lp: data%prob%G'
     CALL SPACE_dealloc_array( data%prob%G,                                    &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'lp: data%prob%Y'
     CALL SPACE_dealloc_array( data%prob%Y,                                    &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'lp: data%prob%Z'
     CALL SPACE_dealloc_array( data%prob%Z,                                    &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'lp: data%prob%C'
     CALL SPACE_dealloc_array( data%prob%C,                                    &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'lp: data%prob%C_l'
     CALL SPACE_dealloc_array( data%prob%C_l,                                  &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'lp: data%prob%C_u'
     CALL SPACE_dealloc_array( data%prob%C_u,                                  &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'lp: data%prob%H%type'
     CALL SPACE_dealloc_array( data%prob%H%type,                               &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'lp: data%prob%A%type'
     CALL SPACE_dealloc_array( data%prob%A%type,                               &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'lp: data%prob%A%ptr'
     CALL SPACE_dealloc_array( data%prob%A%ptr,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'lp: data%prob%A%row'
     CALL SPACE_dealloc_array( data%prob%A%row,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'lp: data%prob%A%col'
     CALL SPACE_dealloc_array( data%prob%A%col,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'lp: data%prob%A%val'
     CALL SPACE_dealloc_array( data%prob%A%val,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     RETURN

!  End of subroutine LP_full_terminate

     END SUBROUTINE LP_full_terminate

! -----------------------------------------------------------------------------
! =============================================================================
! -----------------------------------------------------------------------------
!              specific interfaces to make calls from C easier
! -----------------------------------------------------------------------------
! =============================================================================
! -----------------------------------------------------------------------------

!-*-*-*-*-  G A L A H A D -  L P _ i m p o r t _ S U B R O U T I N E -*-*-*-*-*-

     SUBROUTINE LP_import( control, data, status, n, m,                        &
                            A_type, A_ne, A_row, A_col, A_ptr )

!  import fixed problem data into internal storage prior to solution.
!  Arguments are as follows:

!  control is a derived type whose components are described in the leading
!   comments to LP_solve
!
!  data is a scalar variable of type LP_full_data_type used for internal data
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
!       A_ptr for 'SPARSE_BY_ROWS') has not been provided.
!  -90. A storage type does not contain one of the relevant strings 'DENSE',
!       'DENSE_BY_ROWS', 'DENSE_BY_COLUMNS', 'COORDINATE', 'SPARSE_BY_ROWS' or
!       'SPARSE_BY_COLUMNS'.
!
!  n is a scalar variable of type default integer, that holds the number of
!   variables
!
!  m is a scalar variable of type default integer, that holds the number of
!   residuals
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

     TYPE ( LP_control_type ), INTENT( INOUT ) :: control
     TYPE ( LP_full_data_type ), INTENT( INOUT ) :: data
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
     data%lp_control = control

     error = data%lp_control%error
     space_critical = data%lp_control%space_critical
     deallocate_error_fatal = data%lp_control%deallocate_error_fatal

!  allocate vector space if required

     array_name = 'lp: data%prob%X'
     CALL SPACE_resize_array( n, data%prob%X,                                  &
            data%lp_inform%status, data%lp_inform%alloc_status,                &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%lp_inform%bad_alloc, out = error )
     IF ( data%lp_inform%status /= 0 ) GO TO 900

     array_name = 'lp: data%prob%X_l'
     CALL SPACE_resize_array( n, data%prob%X_l,                                &
            data%lp_inform%status, data%lp_inform%alloc_status,                &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%lp_inform%bad_alloc, out = error )
     IF ( data%lp_inform%status /= 0 ) GO TO 900

     array_name = 'lp: data%prob%X_u'
     CALL SPACE_resize_array( n, data%prob%X_u,                                &
            data%lp_inform%status, data%lp_inform%alloc_status,                &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%lp_inform%bad_alloc, out = error )
     IF ( data%lp_inform%status /= 0 ) GO TO 900

     array_name = 'lp: data%prob%Z'
     CALL SPACE_resize_array( n, data%prob%Z,                                  &
            data%lp_inform%status, data%lp_inform%alloc_status,                &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%lp_inform%bad_alloc, out = error )
     IF ( data%lp_inform%status /= 0 ) GO TO 900

     array_name = 'lp: data%prob%C'
     CALL SPACE_resize_array( m, data%prob%C,                                  &
            data%lp_inform%status, data%lp_inform%alloc_status,                &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%lp_inform%bad_alloc, out = error )
     IF ( data%lp_inform%status /= 0 ) GO TO 900

     array_name = 'lp: data%prob%C_l'
     CALL SPACE_resize_array( m, data%prob%C_l,                                &
            data%lp_inform%status, data%lp_inform%alloc_status,                &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%lp_inform%bad_alloc, out = error )
     IF ( data%lp_inform%status /= 0 ) GO TO 900

     array_name = 'lp: data%prob%C_u'
     CALL SPACE_resize_array( m, data%prob%C_u,                                &
            data%lp_inform%status, data%lp_inform%alloc_status,                &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%lp_inform%bad_alloc, out = error )
     IF ( data%lp_inform%status /= 0 ) GO TO 900

     array_name = 'lp: data%prob%Y'
     CALL SPACE_resize_array( m, data%prob%Y,                                  &
            data%lp_inform%status, data%lp_inform%alloc_status,                &
            array_name = array_name,                                           &
            deallocate_error_fatal = deallocate_error_fatal,                   &
            exact_size = space_critical,                                       &
            bad_alloc = data%lp_inform%bad_alloc, out = error )
     IF ( data%lp_inform%status /= 0 ) GO TO 900

!  put data into the required components of the qpt storage type

     data%prob%n = n ; data%prob%m = m

!  set A appropriately in the qpt storage type

     SELECT CASE ( STRING_upper_case( A_type ) )
     CASE ( 'coordinate', 'COORDINATE' )
       IF ( .NOT. ( PRESENT( A_row ) .AND. PRESENT( A_col ) ) ) THEN
         data%lp_inform%status = GALAHAD_error_optional
         GO TO 900
       END IF
       CALL SMT_put( data%prob%A%type, 'COORDINATE',                           &
                     data%lp_inform%alloc_status )
       data%prob%A%n = n ; data%prob%A%m = m
       data%prob%A%ne = A_ne

       array_name = 'lp: data%prob%A%row'
       CALL SPACE_resize_array( data%prob%A%ne, data%prob%A%row,               &
              data%lp_inform%status, data%lp_inform%alloc_status,              &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%lp_inform%bad_alloc, out = error )
       IF ( data%lp_inform%status /= 0 ) GO TO 900

       array_name = 'lp: data%prob%A%col'
       CALL SPACE_resize_array( data%prob%A%ne, data%prob%A%col,               &
              data%lp_inform%status, data%lp_inform%alloc_status,              &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%lp_inform%bad_alloc, out = error )
       IF ( data%lp_inform%status /= 0 ) GO TO 900

       array_name = 'lp: data%prob%A%val'
       CALL SPACE_resize_array( data%prob%A%ne, data%prob%A%val,               &
              data%lp_inform%status, data%lp_inform%alloc_status,              &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%lp_inform%bad_alloc, out = error )
       IF ( data%lp_inform%status /= 0 ) GO TO 900

       IF ( data%f_indexing ) THEN
         data%prob%A%row( : data%prob%A%ne ) = A_row( : data%prob%A%ne )
         data%prob%A%col( : data%prob%A%ne ) = A_col( : data%prob%A%ne )
       ELSE
         data%prob%A%row( : data%prob%A%ne ) = A_row( : data%prob%A%ne ) + 1
         data%prob%A%col( : data%prob%A%ne ) = A_col( : data%prob%A%ne ) + 1
       END IF

     CASE ( 'sparse_by_rows', 'SPARSE_BY_ROWS' )
       IF ( .NOT. ( PRESENT( A_ptr ) .AND. PRESENT( A_col ) ) ) THEN
         data%lp_inform%status = GALAHAD_error_optional
         GO TO 900
       END IF
       CALL SMT_put( data%prob%A%type, 'SPARSE_BY_ROWS',                       &
                     data%lp_inform%alloc_status )
       data%prob%A%n = n ; data%prob%A%m = m
       IF ( data%f_indexing ) THEN
         data%prob%A%ne = A_ptr( m + 1 ) - 1
       ELSE
         data%prob%A%ne = A_ptr( m + 1 )
       END IF
       array_name = 'lp: data%prob%A%ptr'
       CALL SPACE_resize_array( m + 1, data%prob%A%ptr,                        &
              data%lp_inform%status, data%lp_inform%alloc_status,              &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%lp_inform%bad_alloc, out = error )
       IF ( data%lp_inform%status /= 0 ) GO TO 900

       array_name = 'lp: data%prob%A%col'
       CALL SPACE_resize_array( data%prob%A%ne, data%prob%A%col,               &
              data%lp_inform%status, data%lp_inform%alloc_status,              &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%lp_inform%bad_alloc, out = error )
       IF ( data%lp_inform%status /= 0 ) GO TO 900

       array_name = 'lp: data%prob%A%val'
       CALL SPACE_resize_array( data%prob%A%ne, data%prob%A%val,               &
              data%lp_inform%status, data%lp_inform%alloc_status,              &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%lp_inform%bad_alloc, out = error )
       IF ( data%lp_inform%status /= 0 ) GO TO 900

       IF ( data%f_indexing ) THEN
         data%prob%A%ptr( : m + 1 ) = A_ptr( : m + 1 )
         data%prob%A%col( : data%prob%A%ne ) = A_col( : data%prob%A%ne )
       ELSE
         data%prob%A%ptr( : m + 1 ) = A_ptr( : m + 1 ) + 1
         data%prob%A%col( : data%prob%A%ne ) = A_col( : data%prob%A%ne ) + 1
       END IF

     CASE ( 'SPARSE_BY_COLUMNS' )
       IF ( .NOT. ( PRESENT( A_ptr ) .AND. PRESENT( A_row ) ) ) THEN
         data%lp_inform%status = GALAHAD_error_optional
         GO TO 900
       END IF
       CALL SMT_put( data%prob%A%type, 'SPARSE_BY_COLUMNS',                    &
                     data%lp_inform%alloc_status )
       data%prob%A%n = n ; data%prob%A%m = m
       IF ( data%f_indexing ) THEN
         data%prob%A%ne = A_ptr( n + 1 ) - 1
       ELSE
         data%prob%A%ne = A_ptr( n + 1 )
       END IF
       array_name = 'lp: data%prob%A%ptr'
       CALL SPACE_resize_array( n + 1, data%prob%A%ptr,                        &
              data%lp_inform%status, data%lp_inform%alloc_status,              &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%lp_inform%bad_alloc, out = error )
       IF ( data%lp_inform%status /= 0 ) GO TO 900

       array_name = 'lp: data%prob%A%row'
       CALL SPACE_resize_array( data%prob%A%ne, data%prob%A%row,               &
              data%lp_inform%status, data%lp_inform%alloc_status,              &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%lp_inform%bad_alloc, out = error )
       IF ( data%lp_inform%status /= 0 ) GO TO 900

       array_name = 'lp: data%prob%A%val'
       CALL SPACE_resize_array( data%prob%A%ne, data%prob%A%val,               &
              data%lp_inform%status, data%lp_inform%alloc_status,              &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%lp_inform%bad_alloc, out = error )
       IF ( data%lp_inform%status /= 0 ) GO TO 900

       IF ( data%f_indexing ) THEN
         data%prob%A%ptr( : n + 1 ) = A_ptr( : n + 1 )
         data%prob%A%row( : data%prob%A%ne ) = A_row( : data%prob%A%ne )
       ELSE
         data%prob%A%ptr( : n + 1 ) = A_ptr( : n + 1 ) + 1
         data%prob%A%row( : data%prob%A%ne ) = A_row( : data%prob%A%ne ) + 1
       END IF

     CASE ( 'dense', 'DENSE', 'DENSE_BY_ROWS' )
       CALL SMT_put( data%prob%A%type, 'DENSE',                                &
                     data%lp_inform%alloc_status )
       data%prob%A%n = n ; data%prob%A%m = m
       data%prob%A%ne = m * n

       array_name = 'lp: data%prob%A%val'
       CALL SPACE_resize_array( data%prob%A%ne, data%prob%A%val,               &
              data%lp_inform%status, data%lp_inform%alloc_status,              &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%lp_inform%bad_alloc, out = error )
       IF ( data%lp_inform%status /= 0 ) GO TO 900

     CASE ( 'DENSE_BY_COLUMNS' )
       CALL SMT_put( data%prob%A%type, 'DENSE_BY_COLUMNS',                     &
                     data%lp_inform%alloc_status )
       data%prob%A%n = n ; data%prob%A%m = m
       data%prob%A%ne = m * n

       array_name = 'lp: data%prob%A%val'
       CALL SPACE_resize_array( data%prob%A%ne, data%prob%A%val,               &
              data%lp_inform%status, data%lp_inform%alloc_status,              &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%lp_inform%bad_alloc, out = error )
       IF ( data%lp_inform%status /= 0 ) GO TO 900

     CASE DEFAULT
       data%lp_inform%status = GALAHAD_error_unknown_storage
       GO TO 900
     END SELECT

!  the objective is linear, so the Hessian is zero

     CALL SMT_put( data%prob%H%type, 'ZERO', data%lp_inform%alloc_status )
     data%prob%H%n = n ; data%prob%H%m = n ; data%prob%H%ne = 0

     status = GALAHAD_ok
     RETURN

!  error returns

 900 CONTINUE
     status = data%lp_inform%status
     RETURN

!  End of subroutine LP_import

     END SUBROUTINE LP_import

!-  G A L A H A D -  L P _ r e s e t _ c o n t r o l   S U B R O U T I N E  -

     SUBROUTINE LP_reset_control( control, data, status )

!  reset control parameters after import if required.
!  See LP_solve for a description of the required arguments

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( LP_control_type ), INTENT( IN ) :: control
     TYPE ( LP_full_data_type ), INTENT( INOUT ) :: data
     INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status

!  set control in internal data

     data%lp_control = control

!  flag a successful call

     status = GALAHAD_ok
     RETURN

!  end of subroutine LP_reset_control

     END SUBROUTINE LP_reset_control

!-*-*-*-  G A L A H A D -  L P _ s o l v e _ l p  S U B R O U T I N E  -*-*-*-

     SUBROUTINE LP_solve_lp( data, status, G, f, A_val, C_l, C_u,              &
                              X_l, X_u, X, C, Y, Z, X_stat, C_stat )

!  solve the linear programming problem whose structure was previously
!  imported. See LP_solve for a description of the required arguments.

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
     TYPE ( LP_full_data_type ), INTENT( INOUT ) :: data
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
       array_name = 'lp: data%prob%G'
       CALL SPACE_resize_array( n, data%prob%G,                                &
              data%lp_inform%status, data%lp_inform%alloc_status,              &
              array_name = array_name,                                         &
              deallocate_error_fatal =                                         &
                data%lp_control%deallocate_error_fatal,                        &
              exact_size = data%lp_control%space_critical,                     &
              bad_alloc = data%lp_inform%bad_alloc,                            &
              out = data%lp_control%error )
       IF ( data%lp_inform%status /= 0 ) GO TO 900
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

     CALL LP_solve( data%prob, data%lp_data, data%lp_control,                  &
                     data%lp_inform, C_stat = C_stat, X_stat = X_stat )

!  recover the optimal primal and dual variables, Lagrange multipliers and
!  constraint values

     X( : n ) = data%prob%X( : n )
     Z( : n ) = data%prob%Z( : n )
     Y( : m ) = data%prob%Y( : m )
     C( : m ) = data%prob%C( : m )

     status = data%lp_inform%status
     RETURN

!  error returns

 900 CONTINUE
     status = data%lp_inform%status
     RETURN

!  End of subroutine LP_solve_lp

     END SUBROUTINE LP_solve_lp

!-  G A L A H A D -  L P _ i n f o r m a t i o n   S U B R O U T I N E  -

     SUBROUTINE LP_information( data, inform, status )

!  return solver information during or after solution by LP
!  See LP_solve for a description of the required arguments

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( LP_full_data_type ), INTENT( INOUT ) :: data
     TYPE ( LP_inform_type ), INTENT( OUT ) :: inform
     INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status

!  recover inform from internal data

     inform = data%lp_inform

!  flag a successful call

     status = GALAHAD_ok
     RETURN

!  end of subroutine LP_information

     END SUBROUTINE LP_information
   END MODULE GALAHAD_LP_precision
