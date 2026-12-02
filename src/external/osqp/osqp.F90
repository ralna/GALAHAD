! THIS VERSION: GALAHAD 5.6 - 2026-11-30 AT 15:30 GMT.

#include "galahad_modules.h"

!-*-*-*-*-*-*-*-*-*-*-  G A L A H A D _ O S Q P   M O D U L E  -*-*-*-*-*-*-*-*-

!  Copyright reserved, Gould/Orban/Toint, for GALAHAD productions
!  Principal author: Nick Gould

!  History -
!   originally released in GALAHAD Version 5.6. October 6th 2026

!  For full documentation, see
!   http://galahad.rl.ac.uk/galahad-www/specs.html

   MODULE GALAHAD_OSQP_precision

!     ------------------------------------------------
!     |                                              |
!     | Minimize the quadratic objective function    |
!     |                                              |
!     |         1/2 x^T H x + g^T x + f              |
!     |                                              |
!     | subject to the linear constraints and bounds |
!     |                                              |
!     |          c_l <= A x <= c_u                   |
!     |          x_l <=  x <= x_u                    |
!     |                                              |
!     | for some positive definite Hessian using     |
!     | the OSQP package (which must be provided     |
!     | externally). See README.osqp for details     |
!     | of how this is possible                      |
!     |                                              |
!     ------------------------------------------------

      USE GALAHAD_KINDS_precision, ONLY: i4_, ip_, rp_
      USE GALAHAD_CLOCK, ONLY: CLOCK_time
      USE GALAHAD_SYMBOLS, ONLY: GALAHAD_ok,                                   &
                                 GALAHAD_error_primal_infeasible,              &
                                 GALAHAD_no_progress,                          &
                                 GALAHAD_error_max_iterations,                 &
                                 GALAHAD_error_inertia,                        &
                                 GALAHAD_unavailable_solver,                   &
                                 GALAHAD_error_osqp
      USE GALAHAD_SPACE_precision, ONLY: SPACE_resize_array, SPACE_dealloc_array
      USE GALAHAD_SPECFILE_precision, ONLY: SPECFILE_item_type, SPECFILE_read, &
                                            SPECFILE_assign_value
      USE GALAHAD_SMT_precision, ONLY: SMT_type, SMT_get, SMT_put
      USE GALAHAD_QPT_precision, ONLY: QPT_problem_type, QPT_keyword_A,        &
                                       QPT_keyword_H, QPT_summarize_problem
      USE GALAHAD_QPD_precision, ONLY: QPD_data_type, QPD_SIF
      USE GALAHAD_CONVERT_precision, ONLY: CONVERT_control_type,               &
                                          CONVERT_inform_type,                 &
                                          CONVERT_to_sparse_column_format,     &
                                          CONVERT_to_symmetric_sparse_row_format
      USE OSQP, ONLY: OSQP_settings_type, OSQP_info_type, OSQP_settings,       &
                      OSQP_internal_data_type => OSQP_data_type,               &
                      OSQP_solve_internal => OSQP_solve, OSQP_cleanup

      IMPLICIT NONE ( TYPE, EXTERNAL )

      PRIVATE
      PUBLIC :: OSQP_initialize, OSQP_read_specfile, OSQP_solve,               &
                OSQP_terminate, QPT_problem_type, SMT_type, SMT_get, SMT_put

!----------------------
!   I n t e r f a c e s
!----------------------

     INTERFACE OSQP_initialize
       MODULE PROCEDURE OSQP_initialize, OSQP_full_initialize
     END INTERFACE OSQP_initialize

     INTERFACE OSQP_terminate
       MODULE PROCEDURE OSQP_terminate, OSQP_full_terminate
     END INTERFACE OSQP_terminate

!----------------------
!   P a r a m e t e r s
!----------------------

      REAL ( KIND = rp_ ), PARAMETER :: zero = 0.0_rp_
      REAL ( KIND = rp_ ), PARAMETER :: one = 1.0_rp_
      REAL ( KIND = rp_ ), PARAMETER :: ten = 10.0_rp_
      REAL ( KIND = rp_ ), PARAMETER :: infinity = HUGE( one )
      REAL ( KIND = rp_ ), PARAMETER :: epsmch = EPSILON( one )

!-------------------------------------------------
!  D e r i v e d   t y p e   d e f i n i t i o n s
!-------------------------------------------------

!  - - - - - - - - - - - - - - - - - - - - - - - - - - - -
!   extended control derived type with component defaults
!  - - - - - - - - - - - - - - - - - - - - - - - - - - - -

      TYPE, PUBLIC :: OSQP_control_type

!  OSQP_control derived type

         TYPE ( OSQP_settings_type ) :: settings

!   error and warning diagnostics occur on stream error

        INTEGER ( KIND = ip_ ) :: error = 6

!   general output occurs on stream out

        INTEGER ( KIND = ip_ ) :: out = 6

!   the level of output required is specified by print_level

        INTEGER ( KIND = ip_ ) :: print_level = 0

!   any bound larger than infinity in modulus will be regarded as infinite

        REAL ( KIND = rp_ ) :: infinity = ten ** 19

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

     END TYPE OSQP_control_type

!  - - - - - - - - - - - - - - - - - - - - - -
!   extended inform derived type with defaults
!  - - - - - - - - - - - - - - - - - - - - - -

      TYPE, PUBLIC :: OSQP_inform_type

!  OSQP_info derived type

         TYPE ( OSQP_info_type ) :: info

!  return status

        INTEGER ( KIND = ip_ ) :: status = 0

!  the status of the last attempted allocation/deallocation

        INTEGER ( KIND = ip_ ) :: alloc_status = 0

!  the name of the array for which an allocation/deallocation error ocurred

        CHARACTER ( LEN = 80 ) :: bad_alloc = REPEAT( ' ', 80 )

!  the total number of iterations required

        INTEGER ( KIND = ip_ ) :: iter = - 1

!  the value of the objective function at the best estimate of the solution
!   determined by OSQP_solve

        REAL ( KIND = rp_ ) :: obj = HUGE( one )

      END TYPE OSQP_inform_type

!  - - - - - - - - - - - - - -
!   data derived type for OSQP
!  - - - - - - - - - - - - - -

      TYPE, PUBLIC :: OSQP_data_type
        INTEGER ( KIND = ip_ ) :: n, m, h_ne, a_m, a_n, a_ne, a_ne_qp
        INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: A_row, A_ptr
        INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: H_col, H_ptr
        REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: A_val, H_val
        REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: B_l, B_u, Y
        LOGICAL :: new_structure = .TRUE.
        TYPE ( OSQP_internal_data_type ) :: OSQP_internal_data
      END TYPE OSQP_data_type

!  - - - - - - - - - - - -
!   full_data derived type
!  - - - - - - - - - - - -

      TYPE, PUBLIC :: OSQP_full_data_type
        LOGICAL :: f_indexing = .TRUE.
        TYPE ( OSQP_data_type ) :: OSQP_data
        TYPE ( OSQP_control_type ) :: OSQP_control
        TYPE ( OSQP_inform_type ) :: OSQP_inform
        TYPE ( QPT_problem_type ) :: prob
      END TYPE OSQP_full_data_type

   CONTAINS

!-*-*-*-*-*-   O S Q P _ I N I T I A L I Z E   S U B R O U T I N E   -*-*-*-*-*

      SUBROUTINE OSQP_initialize( data, control, inform )

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-
!
!  Default control data for OSQP. This routine should be called before
!  OSQP_solve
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

      USE ISO_C_BINDING, ONLY: C_NULL_PTR
      TYPE ( OSQP_data_type ), INTENT( INOUT ) :: data
      TYPE ( OSQP_control_type ), INTENT( OUT ) :: control
      TYPE ( OSQP_inform_type ), INTENT( OUT ) :: inform

      inform%status = GALAHAD_ok
      data%OSQP_internal_data%c_solver = C_NULL_PTR
      data%OSQP_internal_data%c_settings = C_NULL_PTR

      RETURN

!  End of OSQP_initialize

      END SUBROUTINE OSQP_initialize

!- G A L A H A D -  O S Q P _ F U L L _ I N I T I A L I Z E  S U B R O U T I N E

     SUBROUTINE OSQP_full_initialize( data, control, inform )

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!   Provide default values for OSQP controls

!   Arguments:

!   data     private internal data
!   control  a structure containing control information. See preamble
!   inform   a structure containing output information. See preamble

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( OSQP_full_data_type ), INTENT( INOUT ) :: data
     TYPE ( OSQP_control_type ), INTENT( OUT ) :: control
     TYPE ( OSQP_inform_type ), INTENT( OUT ) :: inform

     CALL OSQP_initialize( data%OSQP_data, control, inform )

     RETURN

!  End of subroutine OSQP_full_initialize

     END SUBROUTINE OSQP_full_initialize

!-*-*-*-*-   O S Q P _ R E A D _ S P E C F I L E  S U B R O U T I N E   -*-*-*-

      SUBROUTINE OSQP_read_specfile( control, device, alt_specname )

!  Reads the content of a specification file, and performs the assignment of
!  values associated with given keywords to the corresponding control parameters

!  The defauly values as given by OSQP_initialize could (roughly)
!  have been set as:

! BEGIN OSQP SPECIFICATIONS (DEFAULT)
!  error-printout-device                             6
!  printout-device                                   6
!  print-level                                       0
!  device-identifier                                 0
!  linear-solver                                     1
!  allocate-solution-in-setup                        1
!  write-progres                                     1
!  profiler-level                                    0
!  warm-start                                        1
!  scaling-iterations                                10
!  polish-solution                                   0
!  rho-scalar                                        1
!  max-cg-per-solve                                  20
!  tolerance-halving-limit                           10
!  preconditioner                                    1
!  adaptive-step-rho                                 1
!  rho-adaptation-interval                           0
!  use-scaled-termination                            0
!  check-termination-interval                        25
!  use-duality-gap-termination                       1
!  polish-refinement-steps                           3
!  infinity-value                                    1.0D+19
!  penalty-parameter                                 0.1
!  step-parameter                                    0.000001
!  relaxation-parameter                              1.6
!  cg-tolerance                                      0.15
!  proportion-rho-adaptation                         0.4
!  tolerance-rho-adaptation                          5.0
!  maximum-iterations                                4000
!  absolute-convergence-tolerance                    0.001
!  relative-convergence-tolerance                    0.001
!  primal-infeasibility-tolerance                    0.0001
!  dual-infeasibility-tolerance                      0.0001
!  maximum-time                                      1.0E+10
!  polish-regularization-parameter                   0.000001
!  space-critical                                    F
!  deallocate-error-fatal                            F
!  output-line-prefix                                ""
! END OSQP SPECIFICATIONS (DEFAULT)

!  Dummy arguments

      TYPE ( OSQP_control_type ), INTENT( INOUT ) :: control
      INTEGER ( KIND = ip_ ), INTENT( IN ) :: device
      CHARACTER( LEN = * ), OPTIONAL :: alt_specname

!  Programming: Nick Gould and Ph. Toint, January 2002.

!  Local variables

      INTEGER ( KIND = ip_ ), PARAMETER :: error = 1
      INTEGER ( KIND = ip_ ), PARAMETER :: out = error + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: print_level = out + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: device_identifier = print_level + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: linsys_solver = device_identifier + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: allocate_solution = linsys_solver + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: verbose = allocate_solution + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: profiler_level = verbose + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: warm_starting = profiler_level + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: scaling = warm_starting + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: polishing = scaling + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: rho_is_vec = polishing + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: cg_max_iter = rho_is_vec + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: cg_tol_reduction = cg_max_iter + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: cg_precond = cg_tol_reduction + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: adaptive_rho = cg_precond + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: adaptive_rho_interval               &
                                             = adaptive_rho + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: max_iter = adaptive_rho_interval + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: scaled_termination = max_iter + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: check_termination                   &
                                             = scaled_termination + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: check_dualgap = check_termination + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: polish_refine_iter                  &
                                             = check_dualgap + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: infinity = polish_refine_iter + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: rho = infinity + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: sigma = rho + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: alpha = sigma + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: cg_tol_fraction = alpha + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: adaptive_rho_fraction               &
                                             = cg_tol_fraction + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: adaptive_rho_tolerance              &
                                            = adaptive_rho_fraction + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: eps_abs = adaptive_rho_tolerance + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: eps_rel = eps_abs + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: eps_prim_inf = eps_rel + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: eps_dual_inf = eps_prim_inf + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: time_limit = eps_dual_inf + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: delta = time_limit + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: space_critical = delta + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: deallocate_error_fatal              &
                                             = space_critical + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: prefix = deallocate_error_fatal + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: lspec = prefix
      CHARACTER( LEN = 4 ), PARAMETER :: specname = 'OSQP'
      TYPE ( SPECFILE_item_type ), DIMENSION( lspec ) :: spec

!  Define the keywords

!  Integer key-words

      spec( error )%keyword = 'error-printout-device'
      spec( out )%keyword = 'printout-device'
      spec( print_level )%keyword = 'print-level'
      spec( device_identifier )%keyword = 'device-identifier'
      spec( linsys_solver )%keyword = 'linear-solver'
      spec( allocate_solution )%keyword = 'allocate-solution-in-setup'
      spec( verbose )%keyword = 'write-progres'
      spec( profiler_level )%keyword = 'profiler-level'
      spec( warm_starting )%keyword = 'warm-start'
      spec( scaling )%keyword = 'scaling-iterations'
      spec( polishing )%keyword = 'polish-solution'
      spec( rho_is_vec )%keyword = 'rho-scalar'
      spec( cg_max_iter )%keyword = 'max-cg-per-solve'
      spec( cg_tol_reduction )%keyword = 'tolerance-halving-limit'
      spec( cg_precond )%keyword = 'preconditioner'
      spec( adaptive_rho )%keyword = 'adaptive-step-rho'
      spec( adaptive_rho_interval )%keyword = 'rho-adaptation-interval'
      spec( max_iter )%keyword = 'maximum-iterations'
      spec( scaled_termination )%keyword = 'use-scaled-termination'
      spec( check_termination )%keyword = 'check-termination-interval'
      spec( check_dualgap )%keyword = 'use-duality-gap-termination'
      spec( polish_refine_iter )%keyword = 'polish-refinement-steps'

!  Real key-words

      spec( infinity )%keyword = 'infinity-value'
      spec( rho )%keyword = 'penalty parameter'
      spec( sigma )%keyword = 'step-parameter'
      spec( alpha )%keyword = 'relaxation-parameter'
      spec( cg_tol_fraction )%keyword = 'cg-tolerance'
      spec( adaptive_rho_fraction )%keyword = 'proportion-rho-adaptation'
      spec( adaptive_rho_tolerance )%keyword = 'tolerance-rho-adaptation'
      spec( eps_abs )%keyword = 'absolute-convergence-tolerance'
      spec( eps_rel )%keyword = 'relative-convergence-tolerance'
      spec( eps_prim_inf )%keyword = 'primal-infeasibility-tolerance'
      spec( eps_dual_inf )%keyword = 'dual-infeasibility-tolerance'
      spec( time_limit )%keyword = 'maximum-time'
      spec( delta )%keyword = 'polish-regularization-parameter'

!  Logical key-words

      spec( space_critical )%keyword = 'space-critical'
      spec( deallocate_error_fatal )%keyword = 'deallocate-error-fatal'

!  Character key-words

      spec( prefix )%keyword = 'output-line-prefix'

!     IF ( PRESENT( alt_specname ) ) WRITE(6,*) ' osqp: ', alt_specname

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
     CALL SPECFILE_assign_value( spec( device_identifier ),                    &
                                 control%settings%device,                      &
                                 control%error )
     CALL SPECFILE_assign_value( spec( linsys_solver ),                        &
                                 control%settings%linsys_solver,               &
                                 control%error )
     CALL SPECFILE_assign_value( spec( allocate_solution ),                    &
                                 control%settings%allocate_solution,           &
                                 control%error )
     CALL SPECFILE_assign_value( spec( verbose ),                              &
                                 control%settings%verbose,                     &
                                 control%error )
     CALL SPECFILE_assign_value( spec( profiler_level ),                       &
                                 control%settings%profiler_level,              &
                                 control%error )
     CALL SPECFILE_assign_value( spec( warm_starting ),                        &
                                 control%settings%warm_starting,               &
                                 control%error )
     CALL SPECFILE_assign_value( spec( scaling ),                              &
                                 control%settings%scaling,                     &
                                 control%error )
     CALL SPECFILE_assign_value( spec( polishing ),                            &
                                 control%settings%polishing,                   &
                                 control%error )
     CALL SPECFILE_assign_value( spec( rho_is_vec ),                           &
                                 control%settings%rho_is_vec,                  &
                                 control%error )
     CALL SPECFILE_assign_value( spec( cg_max_iter ),                          &
                                 control%settings%cg_max_iter,                 &
                                 control%error )
     CALL SPECFILE_assign_value( spec( cg_tol_reduction ),                     &
                                 control%settings%cg_tol_reduction,            &
                                 control%error )
     CALL SPECFILE_assign_value( spec( cg_precond ),                           &
                                 control%settings%cg_precond,                  &
                                 control%error )
     CALL SPECFILE_assign_value( spec( adaptive_rho ),                         &
                                 control%settings%adaptive_rho,                &
                                 control%error )
     CALL SPECFILE_assign_value( spec( adaptive_rho_interval ),                &
                                 control%settings%adaptive_rho_interval,       &
                                 control%error )
     CALL SPECFILE_assign_value( spec( max_iter ),                             &
                                 control%settings%max_iter,                    &
                                 control%error )
     CALL SPECFILE_assign_value( spec( scaled_termination ),                   &
                                 control%settings%scaled_termination,          &
                                 control%error )
     CALL SPECFILE_assign_value( spec( check_termination ),                    &
                                 control%settings%check_termination,           &
                                 control%error )
     CALL SPECFILE_assign_value( spec( check_dualgap ),                        &
                                 control%settings%check_dualgap,               &
                                 control%error )
     CALL SPECFILE_assign_value( spec( polish_refine_iter ),                   &
                                 control%settings%polish_refine_iter,          &
                                 control%error )

!  Set real values

     CALL SPECFILE_assign_value( spec( infinity ),                             &
                                 control%infinity,                             &
                                 control%error )
     CALL SPECFILE_assign_value( spec( rho ),                                  &
                                 control%settings%rho,                         &
                                 control%error )
     CALL SPECFILE_assign_value( spec( sigma ),                                &
                                 control%settings%sigma,                       &
                                 control%error )
     CALL SPECFILE_assign_value( spec( alpha ),                                &
                                 control%settings%alpha,                       &
                                 control%error )
     CALL SPECFILE_assign_value( spec( cg_tol_fraction ),                      &
                                 control%settings%cg_tol_fraction,             &
                                 control%error )
     CALL SPECFILE_assign_value( spec( adaptive_rho_fraction ),                &
                                 control%settings%adaptive_rho_fraction,       &
                                 control%error )
     CALL SPECFILE_assign_value( spec( adaptive_rho_tolerance ),               &
                                 control%settings%adaptive_rho_tolerance,      &
                                 control%error )
     CALL SPECFILE_assign_value( spec( eps_abs ),                              &
                                 control%settings%eps_abs,                     &
                                 control%error )
     CALL SPECFILE_assign_value( spec( eps_rel ),                              &
                                 control%settings%eps_rel,                     &
                                 control%error )
     CALL SPECFILE_assign_value( spec( eps_prim_inf ),                         &
                                 control%settings%eps_prim_inf,                &
                                 control%error )
     CALL SPECFILE_assign_value( spec( eps_dual_inf ),                         &
                                 control%settings%eps_dual_inf,                &
                                 control%error )
     CALL SPECFILE_assign_value( spec( time_limit ),                           &
                                 control%settings%time_limit,                  &
                                 control%error )
     CALL SPECFILE_assign_value( spec( delta ),                                &
                                 control%settings%delta,                       &
                                 control%error )

!  Set logical values

     CALL SPECFILE_assign_value( spec( space_critical ),                       &
                                 control%space_critical,                       &
                                 control%error )
     CALL SPECFILE_assign_value( spec( deallocate_error_fatal ),               &
                                 control%deallocate_error_fatal,               &
                                 control%error )

!  Set character values

     CALL SPECFILE_assign_value( spec( prefix ),                               &
                                 control%prefix,                               &
                                 control%error )
      RETURN

      END SUBROUTINE OSQP_read_specfile

!-*-*-*-*-*-*-*-*-*-   O S Q P _ S O L V E   S U B R O U T I N E   -*-*-*-*-*-*-

      SUBROUTINE OSQP_solve( prob, data, control, inform )

!  solve the quadratic program using the OSQP package

!  A - by (row-ordered) columns
!  H - upper triangle by (row-ordered) columns 
!      (=> lower triangle (column-ordered) by rows)

!  dummy arguments

      TYPE ( QPT_problem_type ), INTENT( INOUT ) :: prob
      TYPE ( OSQP_data_type ), INTENT( INOUT ) :: data
      TYPE ( OSQP_control_type ), INTENT( IN ) :: control
      TYPE ( OSQP_inform_type ), INTENT( OUT ) :: inform

!  local variables

      INTEGER ( KIND = ip_ ) :: i, iend, istart, j, k, l, m, n, n_bnds, status
!     INTEGER ( KIND = ip_ ) :: a_ne, h_ne
      TYPE ( CONVERT_control_type ) :: control_convert
      TYPE ( CONVERT_inform_type ) :: inform_convert
      CHARACTER ( LEN = SIZE( inform%info%status ) ) :: info_status
      CHARACTER ( LEN = 80 ) :: array_name

!  transfer the data into OSQP's QP format

      n = prob%n ; m = prob%m
      n_bnds = COUNT( prob%X_l > - control%infinity .OR.                       &
                      prob%X_u < control%infinity )
      data%m = m + n_bnds

!  find the number of nonzeros in A

      SELECT CASE ( SMT_get( prob%A%type ) )
      CASE ( 'DENSE', 'DENSE_BY_ROWS', 'DENSE_BY_COLUMNS' )
        data%a_ne = m * n
      CASE ( 'SPARSE_BY_ROWS' )
        data%a_ne = prob%A%ptr( m + 1 ) - 1
      CASE ( 'SPARSE_BY_COLUMNS' )
        data%a_ne = prob%A%ptr( n + 1 ) - 1
      CASE ( 'COORDINATE' )
        data%a_ne = prob%A%ne
      CASE DEFAULT
        data%a_ne = 0
      END SELECT

!  add extra space for the nonzeros for simple bounds

      data%a_ne_qp = data%a_ne + n_bnds

!  allocate other arrays needed by OSQP

      IF ( data%new_structure ) THEN
        array_name = 'osqp: data%A_val'
        CALL SPACE_resize_array( data%a_ne_qp, data%A_val, inform%status,      &
               inform%alloc_status, array_name = array_name,                   &
               deallocate_error_fatal = control%deallocate_error_fatal,        &
               exact_size = control%space_critical,                            &
               bad_alloc = inform%bad_alloc )
        IF ( inform%status /= GALAHAD_ok ) RETURN

        array_name = 'osqp: data%A_row'
        CALL SPACE_resize_array( data%a_ne_qp, data%A_row, inform%status,      &
               inform%alloc_status, array_name = array_name,                   &
               deallocate_error_fatal = control%deallocate_error_fatal,        &
               exact_size = control%space_critical,                            &
               bad_alloc = inform%bad_alloc )
        IF ( inform%status /= GALAHAD_ok ) RETURN

        array_name = 'osqp: data%A_ptr'
        CALL SPACE_resize_array( n + 1, data%A_ptr, inform%status,             &
               inform%alloc_status, array_name = array_name,                   &
               deallocate_error_fatal = control%deallocate_error_fatal,        &
               exact_size = control%space_critical,                            &
               bad_alloc = inform%bad_alloc )
        IF ( inform%status /= GALAHAD_ok ) RETURN

        array_name = 'osqp: data%B_l'
        CALL SPACE_resize_array( data%m, data%B_l, inform%status,              &
               inform%alloc_status, array_name = array_name,                   &
               deallocate_error_fatal = control%deallocate_error_fatal,        &
               exact_size = control%space_critical,                            &
               bad_alloc = inform%bad_alloc )
        IF ( inform%status /= GALAHAD_ok ) RETURN

        array_name = 'osqp: data%B_u'
        CALL SPACE_resize_array( data%m, data%B_u, inform%status,              &
               inform%alloc_status, array_name = array_name,                   &
               deallocate_error_fatal = control%deallocate_error_fatal,        &
               exact_size = control%space_critical,                            &
               bad_alloc = inform%bad_alloc )
        IF ( inform%status /= GALAHAD_ok ) RETURN

        array_name = 'osqp: data%Y'
        CALL SPACE_resize_array( data%m, data%Y, inform%status,                &
               inform%alloc_status, array_name = array_name,                   &
               deallocate_error_fatal = control%deallocate_error_fatal,        &
               exact_size = control%space_critical,                            &
               bad_alloc = inform%bad_alloc )
        IF ( inform%status /= GALAHAD_ok ) RETURN
      END IF

!  convert the input A into by sparse-column format with columns ordered by
!  increasing row indices

      prob%A%m = m ; prob%A%n = n
      control_convert%order = .TRUE.
      CALL CONVERT_to_sparse_column_format( prob%A, data%a_m, data%a_n,        &
                                            data%a_ne, data%A_val,             &
                                            data%A_row, data%A_ptr,            &
                                            control_convert, inform_convert )
      data%a_ne_qp = data%a_ne + n_bnds

!  reset problem constraint data, appending a row for each bounded variable.
!  Work backwards so that entries can be moved within the same arrays

      data%B_l( : m ) = prob%C_l( : m ) ; data%B_u( : m ) = prob%C_u( : m )
      l = data%a_ne_qp ; k = data%m
      iend = data%A_ptr( n + 1 ) - 1
      data%A_ptr( n + 1 ) = data%a_ne_qp + 1
      DO j = n, 1, - 1
        IF ( prob%X_l( j ) > - control%infinity .OR.                           &
             prob%X_u( j ) < control%infinity ) THEN
          data%A_row( l ) = k ; data%A_val( l ) = 1.0_rp_
          data%B_l( k ) = prob%X_l( j ) ; data%B_u( k ) = prob%X_u( j )
          l = l - 1 ; k = k - 1
        END IF
        istart = data%A_ptr( j )
        DO i = iend, istart, - 1
          data%A_row( l ) = data%A_row( i )
          data%A_val( l ) = data%A_val( i )
          l = l - 1
        END DO
        iend = istart - 1
        data%A_ptr( j ) = l + 1
      END DO

!write(6,*) ' data%A_ptr ', data%A_ptr
!write(6,*) ' data%A_row ', data%A_row( : data%a_ne_qp )
!write(6,*) ' data%A_val ', data%A_val( : data%a_ne_qp )

!!$!  old (incorrect) version, updated by Claude 2.1 above, saved for posterity
!!$!  reset problem constraint data (NB 1-based integer index arrays)
!!$
!!$      data%B_l( : m ) = prob%C_l( : m ) ; data%B_u( : m ) = prob%C_u( : m )
!!$      l = 1 ; k = m
!!$      DO j = 1, n
!!$        data%A_ptr( j ) = l
!!$        IF ( data%original_a ) THEN
!!$          DO i = prob%A%ptr( j ), prob%A%ptr( j + 1 ) - 1
!!$            data%A_row( l ) = prob%A%row( i )
!!$            data%A_val( l ) = prob%A%val( i )
!!$            l = l + 1
!!$          END DO
!!$        ELSE
!!$          DO i = data%A_ptr( j ), data%A_ptr( j + 1 ) - 1
!!$            data%A_row( l ) = data%A_row( i )
!!$            data%A_val( l ) = data%A_val( i )
!!$            l = l + 1
!!$          END DO
!!$        END IF
!!$        IF ( prob%X_l( j ) > - control%infinity .OR.                        &
!!$             prob%X_u( j ) < control%infinity ) THEN
!!$          k = k + 1
!!$          data%A_row( l ) = k
!!$          data%A_val( l ) = 1.0_rp_
!!$          l = l + 1
!!$          data%B_l( k ) = prob%X_l( j ) ; data%B_u( k ) = prob%X_u( j )
!!$        END IF
!!$      END DO
!!$      data%A_ptr( n + 1 ) = l

!write(6,*) ' a_ptr ', data%A_ptr
!write(6,*) ' a_col ', data%A_row
!write(6,*) ' a_val ', data%A_val

!  convert the input H into by sparse-row format with rows ordered by
!  increasing column indices

      prob%H%m = n ; prob%H%n = n
      control_convert%order = .TRUE.
      CALL CONVERT_to_symmetric_sparse_row_format( prob%H, n, data%H_ne,       &
                                                   data%H_val, data%H_col,     &
                                                   data%H_ptr,                 &
                                                   control_convert,            &
                                                   inform_convert )

!  establish the control settings

      CALL OSQP_settings( control%settings, data%osqp_internal_data, status )

!  make sure that OSQP is available

      IF ( status /= 0 ) THEN
        inform%status = GALAHAD_unavailable_solver
        IF ( control%out > 0 .AND. control%print_level > 0 )                   &
          WRITE( control%out,                                                  &
                 "( ' OSQP_settings status = ', I0, ' stopping' )" ) status
        RETURN
      END IF

!  solve the problem

!write(6,*) '  ** n, m', n, data%m
!write(6,*) ' h_ptr ', data%H_ptr
!write(6,*) ' H_col ', data%H_col( : data%H_ne )
!write(6,*) ' h_val ', data%H_val( : data%H_ne )
!write(6,*) ' g ', prob%G
!write(6,*) ' A_ptr ', data%A_ptr
!write(6,*) ' A_row ', data%A_row( : data%a_ne_qp )
!write(6,*) ' A_val ', data%A_val( : data%a_ne_qp )
!write(6,*) ' b_l ', data%B_l
!write(6,*) ' b_u ', data%B_u

      CALL OSQP_solve_internal( n, data%m, data%H_ptr, data%H_col,             &
                                data%H_val, prob%G, data%A_ptr, data%A_row,    &
                                data%A_val, data%B_l, data%B_u,                &
                                prob%X, data%Y, inform%info,                   &
                                data%osqp_internal_data, status )

!  record the exit status

      SELECT CASE ( inform%info%status_val )
      CASE ( 1 )
        inform%status = GALAHAD_ok
      CASE ( 2 )
        inform%status = GALAHAD_no_progress
      CASE ( 3 )
        inform%status = GALAHAD_error_primal_infeasible
      CASE ( 7 )
        inform%status = GALAHAD_error_max_iterations
      CASE ( 9 )
        inform%status = GALAHAD_error_inertia
      CASE ( - 199 )
        inform%status = GALAHAD_unavailable_solver
      CASE DEFAULT
        inform%status = GALAHAD_error_osqp
      END SELECT
      inform%obj = inform%info%obj_val + prob%f
      inform%iter = inform%info%iter

!  recover the solution

      IF ( status == 0 ) THEN
        array_name = 'osqp: prob%Y'
        CALL SPACE_resize_array( m, prob%Y, inform%status,                     &
               inform%alloc_status, array_name = array_name,                   &
               deallocate_error_fatal = control%deallocate_error_fatal,        &
               exact_size = control%space_critical,                            &
               bad_alloc = inform%bad_alloc )
        IF ( inform%status /= GALAHAD_ok ) RETURN

        array_name = 'osqp: prob%Z'
        CALL SPACE_resize_array( n, prob%Z, inform%status,                     &
               inform%alloc_status, array_name = array_name,                   &
               deallocate_error_fatal = control%deallocate_error_fatal,        &
               exact_size = control%space_critical,                            &
               bad_alloc = inform%bad_alloc )
        IF ( inform%status /= GALAHAD_ok ) RETURN

        prob%Y( : m ) = data%Y( : m )
        k = m
        DO j = 1, n
          IF ( prob%X_l( j ) > - control%infinity .OR.                         &
               prob%X_u( j ) < control%infinity ) THEN
            k = k + 1
            prob%Z( j ) = data%Y( k )
          ELSE
            prob%Z( j ) = zero
          END IF
        END DO
        prob%q = inform%info%obj_val + prob%f

!  print details, if required

        IF ( control%out > 0 .AND. control%print_level > 0 ) THEN
          WRITE( control%out, "( /, ' OSQP - Fortran interface' )" )
          WRITE( control%out, "( ' objective function:', ES16.8 )" ) prob%q
          WRITE( control%out, "( ' primal & dual residuals:', 2ES16.8 )" )     &
            inform%info%prim_res, inform%info%dual_res
          WRITE( control%out, "( ' x:', ( 5ES16.8 ) )" ) prob%X
          WRITE( control%out, "( ' y:', ( 5ES16.8 ) )" ) prob%Y
          WRITE( control%out, "( ' z:', ( 5ES16.8 ) )" ) prob%Z
          WRITE( control%out, "( 1X, I0, ' iterations' ) ") inform%info%iter
          WRITE( control%out,                                                  &
              "( ' status ', A , ' (status value = ', I0, ')' )" )             &
              TRIM( TRANSFER( inform%info%status, info_status ) ),             &
              inform%info%status_val
        END IF
      ELSE
        IF ( inform%info%status_val /= 1 .AND. control%out > 0 .AND.           &
             control%print_level > 0 ) WRITE( control%out,                     &
               "( ' Error. Problem not solved to optimality' )" )
      END IF

!  ensure that the existing structure remains for subsequent calls until
!  OSQP_terminate removes it

      data%new_structure = .FALSE.

      RETURN

!  End of OSQP_solve

      END SUBROUTINE OSQP_solve

!-*-*-*-*-*-*-   O S Q P _ T E R M I N A T E   S U B R O U T I N E   -*-*-*-*-*

      SUBROUTINE OSQP_terminate( data, control, inform )

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!      ..............................................
!      .                                            .
!      .  Deallocate internal arrays at the end     .
!      .  of the computation                        .
!      .                                            .
!      ..............................................

!  Arguments:
!
!   data    see Subroutine OSQP_initialize
!   control see Subroutine OSQP_initialize
!   inform  see Subroutine OSQP_solve

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Dummy arguments

      TYPE ( OSQP_data_type ), INTENT( INOUT ) :: data
      TYPE ( OSQP_control_type ), INTENT( IN ) :: control
      TYPE ( OSQP_inform_type ), INTENT( INOUT ) :: inform

!  Local variables

      CHARACTER ( LEN = 80 ) :: array_name

!  clean up internal osqp data

      CALL OSQP_cleanup( data%osqp_internal_data, inform%status )

!  deallocate arrays

      array_name = 'osqp: data%B_l'
      CALL SPACE_dealloc_array( data%B_l, inform%status,                       &
             inform%alloc_status, array_name = array_name,                     &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'osqp: data%B_u'
      CALL SPACE_dealloc_array( data%B_u, inform%status,                       &
             inform%alloc_status, array_name = array_name,                     &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'osqp: data%Y'
      CALL SPACE_dealloc_array( data%Y, inform%status,                         &
             inform%alloc_status, array_name = array_name,                     &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'osqp: data%A_val'
      CALL SPACE_dealloc_array( data%A_val, inform%status,                     &
             inform%alloc_status, array_name = array_name,                     &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'osqp: data%A_row'
      CALL SPACE_dealloc_array( data%A_row, inform%status,                     &
             inform%alloc_status, array_name = array_name,                     &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'osqp: data%A_ptr'
      CALL SPACE_dealloc_array( data%A_ptr, inform%status,                     &
             inform%alloc_status, array_name = array_name,                     &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'osqp: data%H_ptr'
      CALL SPACE_dealloc_array( data%H_ptr, inform%status,                     &
             inform%alloc_status, array_name = array_name,                     &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'osqp: data%H_col'
      CALL SPACE_dealloc_array( data%H_col, inform%status,                     &
             inform%alloc_status, array_name = array_name,                     &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'osqp: data%H_val'
      CALL SPACE_dealloc_array( data%H_val, inform%status,                     &
             inform%alloc_status, array_name = array_name,                     &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

!  ensure that the structure will be re-initialised on any subsequent call

      data%new_structure = .TRUE.
      RETURN

!  End of subroutine OSQP_terminate

      END SUBROUTINE OSQP_terminate

! - G A L A H A D -  O S Q P _ f u l l _ t e r m i n a t e  S U B R O U T I N E

     SUBROUTINE OSQP_full_terminate( data, control, inform )

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!   Deallocate all private storage

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( OSQP_full_data_type ), INTENT( INOUT ) :: data
     TYPE ( OSQP_control_type ), INTENT( IN ) :: control
     TYPE ( OSQP_inform_type ), INTENT( INOUT ) :: inform

!-----------------------------------------------
!   L o c a l   V a r i a b l e s
!-----------------------------------------------

     CHARACTER ( LEN = 80 ) :: array_name

!  deallocate workspace

     CALL OSQP_terminate( data%osqp_data, control, inform )

!  deallocate any internal problem arrays

     array_name = 'osqp: data%prob%X'
     CALL SPACE_dealloc_array( data%prob%X,                                    &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'osqp: data%prob%X_l'
     CALL SPACE_dealloc_array( data%prob%X_l,                                  &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'osqp: data%prob%X_u'
     CALL SPACE_dealloc_array( data%prob%X_u,                                  &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'osqp: data%prob%G'
     CALL SPACE_dealloc_array( data%prob%G,                                    &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'osqp: data%prob%Y'
     CALL SPACE_dealloc_array( data%prob%Y,                                    &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'osqp: data%prob%Z'
     CALL SPACE_dealloc_array( data%prob%Z,                                    &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'osqp: data%prob%C'
     CALL SPACE_dealloc_array( data%prob%C,                                    &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'osqp: data%prob%C_l'
     CALL SPACE_dealloc_array( data%prob%C_l,                                  &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'osqp: data%prob%C_u'
     CALL SPACE_dealloc_array( data%prob%C_u,                                  &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'osqp: data%prob%H%type'
     CALL SPACE_dealloc_array( data%prob%H%type,                               &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'osqp: data%prob%H%ptr'
     CALL SPACE_dealloc_array( data%prob%H%ptr,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'osqp: data%prob%H%row'
     CALL SPACE_dealloc_array( data%prob%H%row,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'osqp: data%prob%H%col'
     CALL SPACE_dealloc_array( data%prob%H%col,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'osqp: data%prob%H%val'
     CALL SPACE_dealloc_array( data%prob%H%val,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'osqp: data%prob%A%type'
     CALL SPACE_dealloc_array( data%prob%A%type,                               &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'osqp: data%prob%A%ptr'
     CALL SPACE_dealloc_array( data%prob%A%ptr,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'osqp: data%prob%A%row'
     CALL SPACE_dealloc_array( data%prob%A%row,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'osqp: data%prob%A%col'
     CALL SPACE_dealloc_array( data%prob%A%col,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'osqp: data%prob%A%val'
     CALL SPACE_dealloc_array( data%prob%A%val,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     RETURN

!  End of subroutine OSQP_full_terminate

     END SUBROUTINE OSQP_full_terminate

!  End of module OSQP

   END MODULE GALAHAD_OSQP_precision
