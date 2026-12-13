! THIS VERSION: GALAHAD 5.6 - 2026-12-01 AT 11:30 GMT

#include "galahad_modules.h"

!-*-*-*-*-*-*-*-*-*-  G A L A H A D _ Q P A L M   M O D U L E  -*-*-*-*-*-*-*-*-

!  Copyright reserved, Gould/Orban/Toint, for GALAHAD productions
!  Principal author: Nick Gould

!  History -
!   originally released in GALAHAD Version 5.6. November 2nd 2026

!  For full documentation, see
!   http://galahad.rl.ac.uk/galahad-www/specs.html

   MODULE GALAHAD_QPALM_precision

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
!     | the QPALM package (which must be provided    |
!     | externally). See README.qpalm for details    |
!     | of how this is possible                      |
!     |                                              |
!     ------------------------------------------------

      USE GALAHAD_KINDS_precision, ONLY: i4_, ip_, rp_
      USE GALAHAD_CLOCK, ONLY: CLOCK_time
      USE GALAHAD_SYMBOLS, ONLY: GALAHAD_ok,                                   &
                                 GALAHAD_error_primal_infeasible,              &
                                 GALAHAD_error_dual_infeasible,                &
                                 GALAHAD_no_progress,                          &
                                 GALAHAD_error_max_iterations,                 &
                                 GALAHAD_error_time_limit,                     &
                                 GALAHAD_error_alive,                          &
                                 GALAHAD_unavailable_solver,                   &
                                 GALAHAD_error_qpalm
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
      USE QPALM_fiface, ONLY: QPALM_settings, QPALM_info, QPALM_fortran

      IMPLICIT NONE ( TYPE, EXTERNAL )

      PRIVATE
      PUBLIC :: QPALM_initialize, QPALM_read_specfile, QPALM_solve,            &
                QPALM_terminate, QPT_problem_type, SMT_type, SMT_get, SMT_put

!----------------------
!   I n t e r f a c e s
!----------------------

     INTERFACE QPALM_initialize
       MODULE PROCEDURE QPALM_initialize, QPALM_full_initialize
     END INTERFACE QPALM_initialize

     INTERFACE QPALM_terminate
       MODULE PROCEDURE QPALM_terminate, QPALM_full_terminate
     END INTERFACE QPALM_terminate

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

      TYPE, PUBLIC :: QPALM_control_type

!  QPALM_control derived type

         TYPE ( QPALM_settings ) :: settings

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

     END TYPE QPALM_control_type

!  - - - - - - - - - - - - - - - - - - - - - -
!   extended inform derived type with defaults
!  - - - - - - - - - - - - - - - - - - - - - -

      TYPE, PUBLIC :: QPALM_inform_type

!  QPALM_info derived type

         TYPE ( QPALM_info ) :: info

!  return status

        INTEGER ( KIND = ip_ ) :: status = 0

!  the status of the last attempted allocation/deallocation

        INTEGER ( KIND = ip_ ) :: alloc_status = 0

!  the name of the array for which an allocation/deallocation error ocurred

        CHARACTER ( LEN = 80 ) :: bad_alloc = REPEAT( ' ', 80 )

!  the total number of iterations required

        INTEGER ( KIND = ip_ ) :: iter = - 1

!  the value of the objective function at the best estimate of the solution
!   determined by QPALM_solve

        REAL ( KIND = rp_ ) :: obj = HUGE( one )

      END TYPE QPALM_inform_type

!  - - - - - - - - - - - - - -
!   data derived type for QPALM
!  - - - - - - - - - - - - - -

      TYPE, PUBLIC :: QPALM_data_type
        INTEGER ( KIND = ip_ ) :: n, m, h_ne, a_m, a_n, a_ne, a_ne_qp
        INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: A_row, A_ptr
        INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: H_col, H_ptr
        REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: A_val, H_val
        REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: B_l, B_u, Y
        LOGICAL :: original_a, original_h
        LOGICAL :: new_structure = .TRUE.
!       TYPE ( QPALM_internal_data_type ) :: QPALM_internal_data
      END TYPE QPALM_data_type

!  - - - - - - - - - - - -
!   full_data derived type
!  - - - - - - - - - - - -

      TYPE, PUBLIC :: QPALM_full_data_type
        LOGICAL :: f_indexing = .TRUE.
        TYPE ( QPALM_data_type ) :: QPALM_data
        TYPE ( QPALM_control_type ) :: QPALM_control
        TYPE ( QPALM_inform_type ) :: QPALM_inform
        TYPE ( QPT_problem_type ) :: prob
      END TYPE QPALM_full_data_type

   CONTAINS

!-*-*-*-*-*-   Q P A L M _ I N I T I A L I Z E   S U B R O U T I N E   -*-*-*-*-

      SUBROUTINE QPALM_initialize( data, control, inform )

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-
!
!  Default control data for QPALM. This routine should be called before
!  QPALM_solve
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

      TYPE ( QPALM_data_type ), INTENT( INOUT ) :: data
      TYPE ( QPALM_control_type ), INTENT( OUT ) :: control
      TYPE ( QPALM_inform_type ), INTENT( OUT ) :: inform

      inform%status = GALAHAD_ok

      RETURN

!  End of QPALM_initialize

      END SUBROUTINE QPALM_initialize

! G A L A H A D - Q P A L M _ F U L L _ I N I T I A L I Z E  S U B R O U T I N E

     SUBROUTINE QPALM_full_initialize( data, control, inform )

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!   Provide default values for QPALM controls

!   Arguments:

!   data     private internal data
!   control  a structure containing control information. See preamble
!   inform   a structure containing output information. See preamble

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( QPALM_full_data_type ), INTENT( INOUT ) :: data
     TYPE ( QPALM_control_type ), INTENT( OUT ) :: control
     TYPE ( QPALM_inform_type ), INTENT( OUT ) :: inform

     CALL QPALM_initialize( data%QPALM_data, control, inform )

     RETURN

!  End of subroutine QPALM_full_initialize

     END SUBROUTINE QPALM_full_initialize

!-*-*-*-   Q P A L M _ R E A D _ S P E C F I L E  S U B R O U T I N E   -*-*-*-

      SUBROUTINE QPALM_read_specfile( control, device, alt_specname )

!  Reads the content of a specification file, and performs the assignment of
!  values associated with given keywords to the corresponding control parameters

!  The defauly values as given by QPALM_initialize could (roughly)
!  have been set as:

! BEGIN QPALM SPECIFICATIONS (DEFAULT)
!  error-printout-device                             6
!  printout-device                                   6
!  print-level                                       0
!  max-iter                                          10000
!  inner-max-iter                                    100
!  proximal                                          1
!  scaling                                           10
!  nonconvex                                         0
!  verbose                                           1
!  print-iter                                        1
!  warm-start                                        0
!  reset-newton-iter                                 10000
!  enable-dual-termination                           0
!  ordering                                          1
!  factorization-method                              2
!  max-rank-update                                   160
!  infinity-value                                    1.0D+19
!  eps-abs                                           0.0001
!  eps-rel                                           0.0001
!  eps-abs-in                                        1.0
!  eps-rel-in                                        1.0
!  rho                                               0.1
!  eps-prim-inf                                      0.00001
!  eps-dual-inf                                      0.00001
!  theta                                             0.25
!  delta                                             100.0
!  sigma-max                                         1.0E+9
!  sigma-init                                        20.0
!  gamma-init                                        1.0E+7
!  gamma-upd                                         10.0
!  gamma-max                                         1.0E+7
!  dual-objective-limit                              1.0E+20
!  time-limit                                        1.0E+20
!  max-rank-update-fraction                          0.1
!  space-critical                                    F
!  deallocate-error-fatal                            F
!  output-line-prefix                                ""
! END QPALM SPECIFICATIONS (DEFAULT)

!  Dummy arguments

      TYPE ( QPALM_control_type ), INTENT( INOUT ) :: control
      INTEGER ( KIND = ip_ ), INTENT( IN ) :: device
      CHARACTER( LEN = * ), OPTIONAL :: alt_specname

!  Programming: Nick Gould and Ph. Toint, January 2002.

!  Local variables

      INTEGER ( KIND = ip_ ), PARAMETER :: error = 1
      INTEGER ( KIND = ip_ ), PARAMETER :: out = error + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: print_level = out + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: max_iter = print_level + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: inner_max_iter = max_iter + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: proximal = inner_max_iter + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: scaling = proximal + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: nonconvex = scaling + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: verbose = nonconvex + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: print_iter = verbose + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: warm_start = print_iter + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: reset_newton_iter = warm_start + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: enable_dual_termination             &
                                             = reset_newton_iter + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: ordering                            &
                                             = enable_dual_termination + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: factorization_method = ordering + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: max_rank_update                     &
                                             = factorization_method + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: infinity = max_rank_update + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: eps_abs = infinity + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: eps_rel = eps_abs + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: eps_abs_in = eps_rel + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: eps_rel_in = eps_abs_in + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: rho = eps_rel_in + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: eps_prim_inf = rho + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: eps_dual_inf = eps_prim_inf + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: theta = eps_dual_inf + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: delta = theta + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: sigma_max = delta + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: sigma_init = sigma_max + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: gamma_init = sigma_init + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: gamma_upd = gamma_init + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: gamma_max = gamma_upd + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: dual_objective_limit                &
                                             = gamma_max + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: time_limit                          &
                                             = dual_objective_limit + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: max_rank_update_fraction            &
                                             = time_limit + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: space_critical                      &
                                             = max_rank_update_fraction + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: deallocate_error_fatal              &
                                             = space_critical + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: prefix = deallocate_error_fatal + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: lspec = prefix
      CHARACTER( LEN = 5 ), PARAMETER :: specname = 'QPALM'
      TYPE ( SPECFILE_item_type ), DIMENSION( lspec ) :: spec

!  Define the keywords

!  Integer key-words

      spec( error )%keyword = 'error-printout-device'
      spec( out )%keyword = 'printout-device'
      spec( print_level )%keyword = 'print-level'
      spec( max_iter )%keyword = 'max-iter'
      spec( inner_max_iter )%keyword = 'inner-max-iter'
      spec( proximal )%keyword = 'proximal'
      spec( scaling )%keyword = 'scaling'
      spec( nonconvex )%keyword = 'nonconvex'
      spec( verbose )%keyword = 'verbose'
      spec( print_iter )%keyword = 'print-iter'
      spec( warm_start )%keyword = 'warm-start'
      spec( reset_newton_iter )%keyword = 'reset-newton-iter'
      spec( enable_dual_termination )%keyword = 'enable-dual-termination'
      spec( ordering )%keyword = 'ordering'
      spec( factorization_method )%keyword = 'factorization-method'
      spec( max_rank_update )%keyword = 'max-rank-update'

!  Real key-words

      spec( infinity )%keyword = 'infinity-value'
      spec( eps_abs )%keyword = 'eps-abs'
      spec( eps_rel )%keyword = 'eps-rel'
      spec( eps_abs_in )%keyword = 'eps-abs-in'
      spec( eps_rel_in )%keyword = 'eps-rel-in'
      spec( rho )%keyword = 'rho'
      spec( eps_prim_inf )%keyword = 'eps-prim-inf'
      spec( eps_dual_inf )%keyword = 'eps-dual-inf'
      spec( theta )%keyword = 'theta'
      spec( delta )%keyword = 'delta'
      spec( sigma_max )%keyword = 'sigma-max'
      spec( sigma_init )%keyword = 'sigma-init'
      spec( gamma_init )%keyword = 'gamma-init'
      spec( gamma_upd )%keyword = 'gamma-upd'
      spec( gamma_max  )%keyword = 'gamma-max'
      spec( dual_objective_limit )%keyword = 'dual-objective-limit'
      spec( time_limit )%keyword = 'time-limit'
      spec( max_rank_update_fraction )%keyword = 'max-rank-update-fraction'

!  Logical key-words

      spec( space_critical )%keyword = 'space-critical'
      spec( deallocate_error_fatal )%keyword = 'deallocate-error-fatal'

!  Character key-words

      spec( prefix )%keyword = 'output-line-prefix'

!     IF ( PRESENT( alt_specname ) ) WRITE(6,*) ' qpalm: ', alt_specname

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
     CALL SPECFILE_assign_value( spec( max_iter ),                             &
                                 control%settings%max_iter,                    &
                                 control%error )
     CALL SPECFILE_assign_value( spec( inner_max_iter ),                       &
                                 control%settings%inner_max_iter,              &
                                 control%error )
     CALL SPECFILE_assign_value( spec( proximal ),                             &
                                 control%settings%proximal,                    &
                                 control%error )
     CALL SPECFILE_assign_value( spec( scaling ),                              &
                                 control%settings%scaling,                     &
                                 control%error )
     CALL SPECFILE_assign_value( spec( nonconvex ),                            &
                                 control%settings%nonconvex,                   &
                                 control%error )
     CALL SPECFILE_assign_value( spec( verbose ),                              &
                                 control%settings%verbose,                     &
                                 control%error )
     CALL SPECFILE_assign_value( spec( print_iter ),                           &
                                 control%settings%print_iter,                  &
                                 control%error )
     CALL SPECFILE_assign_value( spec( warm_start ),                           &
                                 control%settings%warm_start,                  &
                                 control%error )
     CALL SPECFILE_assign_value( spec( reset_newton_iter ),                    &
                                 control%settings%reset_newton_iter,           &
                                 control%error )
     CALL SPECFILE_assign_value( spec( enable_dual_termination ),              &
                                 control%settings%enable_dual_termination,     &
                                 control%error )
     CALL SPECFILE_assign_value( spec( ordering ),                             &
                                 control%settings%ordering,                    &
                                 control%error )
     CALL SPECFILE_assign_value( spec( factorization_method ),                 &
                                 control%settings%factorization_method,        &
                                 control%error )
     CALL SPECFILE_assign_value( spec( max_rank_update ),                      &
                                 control%settings%max_rank_update,             &
                                 control%error )

!  Set real values

     CALL SPECFILE_assign_value( spec( infinity ),                             &
                                 control%infinity,                             &
                                 control%error )
     CALL SPECFILE_assign_value( spec( eps_abs ),                              &
                                 control%settings%eps_abs,                     &
                                 control%error )
     CALL SPECFILE_assign_value( spec( eps_rel ),                              &
                                 control%settings%eps_rel,                     &
                                 control%error )
     CALL SPECFILE_assign_value( spec( eps_abs_in ),                           &
                                 control%settings%eps_abs_in,                  &
                                 control%error )
     CALL SPECFILE_assign_value( spec( eps_rel_in ),                           &
                                 control%settings%eps_rel_in,                  &
                                 control%error )
     CALL SPECFILE_assign_value( spec( rho ),                                  &
                                 control%settings%rho,                         &
                                 control%error )
     CALL SPECFILE_assign_value( spec( eps_prim_inf ),                         &
                                 control%settings%eps_prim_inf,                &
                                 control%error )
     CALL SPECFILE_assign_value( spec( eps_dual_inf ),                         &
                                 control%settings%eps_dual_inf,                &
                                 control%error )
     CALL SPECFILE_assign_value( spec( theta ),                                &
                                 control%settings%theta,                       &
                                 control%error )
     CALL SPECFILE_assign_value( spec( delta ),                                &
                                 control%settings%delta,                       &
                                 control%error )
     CALL SPECFILE_assign_value( spec( sigma_max ),                            &
                                 control%settings%sigma_max,                   &
                                 control%error )
     CALL SPECFILE_assign_value( spec( sigma_init ),                           &
                                 control%settings%sigma_init,                  &
                                 control%error )
     CALL SPECFILE_assign_value( spec( gamma_init ),                           &
                                 control%settings%gamma_init,                  &
                                 control%error )
     CALL SPECFILE_assign_value( spec( gamma_upd ),                            &
                                 control%settings%gamma_upd,                   &
                                 control%error )
     CALL SPECFILE_assign_value( spec( gamma_max ),                            &
                                 control%settings%gamma_max,                   &
                                 control%error )
     CALL SPECFILE_assign_value( spec( dual_objective_limit ),                 &
                                 control%settings%dual_objective_limit,        &
                                 control%error )
     CALL SPECFILE_assign_value( spec( time_limit ),                           &
                                 control%settings%time_limit,                  &
                                 control%error )
     CALL SPECFILE_assign_value( spec( max_rank_update_fraction ),             &
                                 control%settings%max_rank_update_fraction,    &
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

      END SUBROUTINE QPALM_read_specfile

!-*-*-*-*-*-*-*-*-   Q P A L M _ S O L V E   S U B R O U T I N E   -*-*-*-*-*-*-

      SUBROUTINE QPALM_solve( prob, data, control, inform )

!  solve the quadratic program using the QPALM package

!  A - by columns
!  H - upper triangle by columns (=> lower triangle by rows)

!  dummy arguments

      TYPE ( QPT_problem_type ), INTENT( INOUT ) :: prob
      TYPE ( QPALM_data_type ), INTENT( INOUT ) :: data
      TYPE ( QPALM_control_type ), INTENT( IN ) :: control
      TYPE ( QPALM_inform_type ), INTENT( OUT ) :: inform

!  local variables

      INTEGER ( KIND = ip_ ) :: i, iend, istart, j, k, l, m, n, n_bnds
!     INTEGER ( KIND = ip_ ) :: a_ne, h_ne
      TYPE ( CONVERT_control_type ) :: control_convert
      TYPE ( CONVERT_inform_type ) :: inform_convert
      CHARACTER ( LEN = SIZE( inform%info%status ) ) :: info_status
      CHARACTER ( LEN = 80 ) :: array_name

!  transfer the data into QPALM's QP format. First, record the number
!  of rows and columns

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

!  find the number of nonzeros in H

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

!  allocate arrays needed by QPALM

      IF ( data%new_structure ) THEN
        array_name = 'qpalm: data%A_val'
        CALL SPACE_resize_array( data%a_ne_qp, data%A_val, inform%status,      &
               inform%alloc_status, array_name = array_name,                   &
               deallocate_error_fatal = control%deallocate_error_fatal,        &
               exact_size = control%space_critical,                            &
               bad_alloc = inform%bad_alloc )
        IF ( inform%status /= GALAHAD_ok ) RETURN

        array_name = 'qpalm: data%A_row'
        CALL SPACE_resize_array( data%a_ne_qp, data%A_row, inform%status,      &
               inform%alloc_status, array_name = array_name,                   &
               deallocate_error_fatal = control%deallocate_error_fatal,        &
               exact_size = control%space_critical,                            &
               bad_alloc = inform%bad_alloc )
        IF ( inform%status /= GALAHAD_ok ) RETURN

        array_name = 'qpalm: data%A_ptr'
        CALL SPACE_resize_array( n + 1, data%A_ptr, inform%status,             &
               inform%alloc_status, array_name = array_name,                   &
               deallocate_error_fatal = control%deallocate_error_fatal,        &
               exact_size = control%space_critical,                            &
               bad_alloc = inform%bad_alloc )
        IF ( inform%status /= GALAHAD_ok ) RETURN

        array_name = 'qpalm: data%B_l'
        CALL SPACE_resize_array( data%m, data%B_l, inform%status,              &
               inform%alloc_status, array_name = array_name,                   &
               deallocate_error_fatal = control%deallocate_error_fatal,        &
               exact_size = control%space_critical,                            &
               bad_alloc = inform%bad_alloc )
        IF ( inform%status /= GALAHAD_ok ) RETURN

        array_name = 'qpalm: data%B_u'
        CALL SPACE_resize_array( data%m, data%B_u, inform%status,              &
               inform%alloc_status, array_name = array_name,                   &
               deallocate_error_fatal = control%deallocate_error_fatal,        &
               exact_size = control%space_critical,                            &
               bad_alloc = inform%bad_alloc )
        IF ( inform%status /= GALAHAD_ok ) RETURN

        array_name = 'qpalm: data%Y'
        CALL SPACE_resize_array( data%m, data%Y, inform%status,                &
               inform%alloc_status, array_name = array_name,                   &
               deallocate_error_fatal = control%deallocate_error_fatal,        &
               exact_size = control%space_critical,                            &
               bad_alloc = inform%bad_alloc )
        IF ( inform%status /= GALAHAD_ok ) RETURN
      END IF

!  if necessary, convert the input A into by sparse-column format

      data%original_a = SMT_get( prob%A%type ) == 'SPARSE_BY_COLUMNS'
      IF ( .NOT. data%original_a ) THEN
        prob%A%m = m ; prob%A%n = n
        CALL CONVERT_to_sparse_column_format( prob%A, data%a_m, data%a_n,      &
                                              data%a_ne, data%A_val,           &
                                              data%A_row, data%A_ptr,          &
                                              control_convert, inform_convert )
        data%a_ne_qp = data%a_ne + n_bnds
      END IF

!  reset problem constraint data, appending a row for each bounded variable.
!  Work backwards so that entries can be moved within the same arrays

      data%B_l( : m ) = prob%C_l( : m ) ; data%B_u( : m ) = prob%C_u( : m )
      l = data%a_ne_qp ; k = data%m
      IF ( .NOT. data%original_a ) iend = data%A_ptr( n + 1 ) - 1
      data%A_ptr( n + 1 ) = data%a_ne_qp + 1
      DO j = n, 1, - 1
        IF ( prob%X_l( j ) > - control%infinity .OR.                           &
             prob%X_u( j ) < control%infinity ) THEN
          data%A_row( l ) = k ; data%A_val( l ) = 1.0_rp_
          data%B_l( k ) = prob%X_l( j ) ; data%B_u( k ) = prob%X_u( j )
          l = l - 1 ; k = k - 1
        END IF
        IF ( data%original_a ) THEN
          DO i = prob%A%ptr( j + 1 ) - 1, prob%A%ptr( j ), - 1
            data%A_row( l ) = prob%A%row( i )
            data%A_val( l ) = prob%A%val( i )
            l = l - 1
          END DO
        ELSE
          istart = data%A_ptr( j )
          DO i = iend, istart, - 1
            data%A_row( l ) = data%A_row( i )
            data%A_val( l ) = data%A_val( i )
            l = l - 1
          END DO
          iend = istart - 1
        END IF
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

!  if necessary, convert the input H into by sparse-row format

      data%original_h = SMT_get( prob%H%type ) == 'SPARSE_BY_ROWS'
      IF ( .NOT. data%original_h ) THEN
        prob%H%m = n ; prob%H%n = n
        CALL CONVERT_to_symmetric_sparse_row_format( prob%H, n, data%H_ne,     &
                                                     data%H_val, data%H_col,   &
                                                     data%H_ptr,               &
                                                     control_convert,          &
                                                     inform_convert )
!write(6,*) ' h_ptr ', data%H_ptr
!write(6,*) ' h_col ', data%H_col( : data%H_ne )
!write(6,*) ' h_val ', data%H_val( : data%H_ne )
      ELSE
!write(6,*) ' h_ptr ', prob%H%ptr
!write(6,*) ' h_col ', prob%H%row
!write(6,*) ' h_val ', prob%H%val
      END IF

!  establish the control settings

!     CALL QPALM_settings( control%settings, data%qpalm_internal_data, status )

!  make sure that QPALM is available

!     IF ( status /= 0 ) THEN
!       inform%status = GALAHAD_unavailable_solver
!       WRITE( control%out,                                                    &
!                "( ' QPALM_settings status = ', I0, ' stopping' )" ) status
!       RETURN
!     END IF

!  solve the problem

!write(6,*) ' n, m ', n, data%m
!write(6,*) ' h_ne, a_ne ', data%h_ne, data%a_ne_qp
      IF ( data%original_h ) THEN
!write(6,*) ' H_ptr ', prob%H%ptr
!write(6,*) ' h_col ', prob%H%row
!write(6,*) ' H_val ', prob%H%val
!write(6,*) ' g ', prob%g
!write(6,*) ' f ', prob%f
!write(6,*) ' A_ptr ', data%A_ptr
!write(6,*) ' A_row ', data%A_row
!write(6,*) ' A_val ', data%A_val
!write(6,*) ' B_l ', data%B_l
!write(6,*) ' B_u ', data%B_u
!write(6,*) ' settings ', control%settings
        CALL qpalm_fortran( n, data%m, data%h_ne, prob%H%ptr, prob%H%col,      &
                            prob%H%val, prob%g, prob%f,                        &
                            data%a_ne_qp, data%A_ptr, data%A_row, data%A_val,  &
                            data%B_l, data%B_u, control%settings,              &
                            prob%X, data%Y, inform%info )
      ELSE
        CALL qpalm_fortran( n, data%m, data%h_ne, data%H_ptr, data%H_col,      &
                            data%H_val, prob%g, prob%f,                        &
                            data%a_ne_qp, data%A_ptr, data%A_row, data%A_val,  &
                            data%B_l, data%B_u, control%settings,              &
                            prob%X, data%Y, inform%info )
      END IF

!  record the exit status

      SELECT CASE ( inform%info%status_val )
      CASE ( 0, 1, 2 )
        inform%status = GALAHAD_ok
      CASE ( - 2 )
        inform%status = GALAHAD_error_max_iterations
      CASE ( - 3 )
        inform%status = GALAHAD_error_primal_infeasible
      CASE ( - 4 )
        inform%status = GALAHAD_error_dual_infeasible
      CASE ( - 5 )
        inform%status = GALAHAD_error_time_limit
      CASE ( - 6 )
        inform%status = GALAHAD_error_alive
      CASE ( - 199 )
        inform%status = GALAHAD_unavailable_solver
      CASE DEFAULT
        inform%status = GALAHAD_error_qpalm
      END SELECT
      inform%obj = inform%info%objective
      inform%iter = inform%info%iter

!  recover the solution

      IF ( inform%status == 0 ) THEN
        array_name = 'qpalm: prob%Y'
        CALL SPACE_resize_array( m, prob%Y, inform%status,                     &
               inform%alloc_status, array_name = array_name,                   &
               deallocate_error_fatal = control%deallocate_error_fatal,        &
               exact_size = control%space_critical,                            &
               bad_alloc = inform%bad_alloc )
        IF ( inform%status /= GALAHAD_ok ) RETURN

        array_name = 'qpalm: prob%Z'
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
        prob%q = inform%info%objective

!  print details, if required

        IF ( control%print_level > 0 ) THEN
          WRITE( control%out, "( /, ' QPALM - Fortran interface' )" )
          WRITE( control%out, "( ' objective function:', ES16.8 )" ) prob%q
          WRITE( control%out, "( ' primal & dual residuals:', 2ES16.8 )" )     &
            inform%info%pri_res_norm, inform%info%dua_res_norm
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
!  QPALM_terminate removes it

      data%new_structure = .FALSE.

      RETURN

!  End of QPALM_solve

      END SUBROUTINE QPALM_solve

!-*-*-*-*-*-   Q P A L M _ T E R M I N A T E   S U B R O U T I N E   -*-*-*-*-*

      SUBROUTINE QPALM_terminate( data, control, inform )

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!      ..............................................
!      .                                            .
!      .  Deallocate internal arrays at the end     .
!      .  of the computation                        .
!      .                                            .
!      ..............................................

!  Arguments:
!
!   data    see Subroutine QPALM_initialize
!   control see Subroutine QPALM_initialize
!   inform  see Subroutine QPALM_solve

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Dummy arguments

      TYPE ( QPALM_data_type ), INTENT( INOUT ) :: data
      TYPE ( QPALM_control_type ), INTENT( IN ) :: control
      TYPE ( QPALM_inform_type ), INTENT( INOUT ) :: inform

!  Local variables

      CHARACTER ( LEN = 80 ) :: array_name

!  clean up internal qpalm data

!     CALL QPALM_cleanup( data%qpalm_internal_data, inform%status )

!  deallocate arrays

      array_name = 'qpalm: data%A_val'
      CALL SPACE_dealloc_array( data%A_val, inform%status,                     &
             inform%alloc_status, array_name = array_name,                     &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'qpalm: data%A_row'
      CALL SPACE_dealloc_array( data%A_row, inform%status,                     &
             inform%alloc_status, array_name = array_name,                     &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'qpalm: data%A_ptr'
      CALL SPACE_dealloc_array( data%A_ptr, inform%status,                     &
             inform%alloc_status, array_name = array_name,                     &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'qpalm: data%B_l'
      CALL SPACE_dealloc_array( data%B_l, inform%status,                       &
             inform%alloc_status, array_name = array_name,                     &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'qpalm: data%B_u'
      CALL SPACE_dealloc_array( data%B_u, inform%status,                       &
             inform%alloc_status, array_name = array_name,                     &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'qpalm: data%Y'
      CALL SPACE_dealloc_array( data%Y, inform%status,                         &
             inform%alloc_status, array_name = array_name,                     &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'qpalm: data%A_ptr'
      CALL SPACE_dealloc_array( data%A_ptr, inform%status,                   &
             inform%alloc_status, array_name = array_name,                   &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'qpalm: data%A_row'
      CALL SPACE_dealloc_array( data%A_row, inform%status,                   &
             inform%alloc_status, array_name = array_name,                   &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'qpalm: data%A_val'
      CALL SPACE_dealloc_array( data%A_val, inform%status,                   &
             inform%alloc_status, array_name = array_name,                   &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      IF ( .NOT. data%original_h ) THEN
        array_name = 'qpalm: data%H_ptr'
        CALL SPACE_dealloc_array( data%H_ptr, inform%status,                   &
               inform%alloc_status, array_name = array_name,                   &
               bad_alloc = inform%bad_alloc, out = control%error )
        IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

        array_name = 'qpalm: data%H_col'
        CALL SPACE_dealloc_array( data%H_col, inform%status,                   &
               inform%alloc_status, array_name = array_name,                   &
               bad_alloc = inform%bad_alloc, out = control%error )
        IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

        array_name = 'qpalm: data%H_val'
        CALL SPACE_dealloc_array( data%H_val, inform%status,                   &
               inform%alloc_status, array_name = array_name,                   &
               bad_alloc = inform%bad_alloc, out = control%error )
        IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN
      END IF

!  ensure that the structure will be re-initialised on any subsequent call

      data%new_structure = .TRUE.
      RETURN

!  End of subroutine QPALM_terminate

      END SUBROUTINE QPALM_terminate

! G A L A H A D -  Q P A L M _ f u l l _ t e r m i n a t e  S U B R O U T I N E

     SUBROUTINE QPALM_full_terminate( data, control, inform )

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!   Deallocate all private storage

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( QPALM_full_data_type ), INTENT( INOUT ) :: data
     TYPE ( QPALM_control_type ), INTENT( IN ) :: control
     TYPE ( QPALM_inform_type ), INTENT( INOUT ) :: inform

!-----------------------------------------------
!   L o c a l   V a r i a b l e s
!-----------------------------------------------

     CHARACTER ( LEN = 80 ) :: array_name

!  deallocate workspace

     CALL QPALM_terminate( data%qpalm_data, control, inform )

!  deallocate any internal problem arrays

     array_name = 'qpalm: data%prob%X'
     CALL SPACE_dealloc_array( data%prob%X,                                    &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'qpalm: data%prob%X_l'
     CALL SPACE_dealloc_array( data%prob%X_l,                                  &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'qpalm: data%prob%X_u'
     CALL SPACE_dealloc_array( data%prob%X_u,                                  &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'qpalm: data%prob%G'
     CALL SPACE_dealloc_array( data%prob%G,                                    &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'qpalm: data%prob%Y'
     CALL SPACE_dealloc_array( data%prob%Y,                                    &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'qpalm: data%prob%Z'
     CALL SPACE_dealloc_array( data%prob%Z,                                    &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'qpalm: data%prob%C'
     CALL SPACE_dealloc_array( data%prob%C,                                    &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'qpalm: data%prob%C_l'
     CALL SPACE_dealloc_array( data%prob%C_l,                                  &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'qpalm: data%prob%C_u'
     CALL SPACE_dealloc_array( data%prob%C_u,                                  &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'qpalm: data%prob%H%type'
     CALL SPACE_dealloc_array( data%prob%H%type,                               &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'qpalm: data%prob%H%ptr'
     CALL SPACE_dealloc_array( data%prob%H%ptr,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'qpalm: data%prob%H%row'
     CALL SPACE_dealloc_array( data%prob%H%row,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'qpalm: data%prob%H%col'
     CALL SPACE_dealloc_array( data%prob%H%col,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'qpalm: data%prob%H%val'
     CALL SPACE_dealloc_array( data%prob%H%val,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'qpalm: data%prob%A%type'
     CALL SPACE_dealloc_array( data%prob%A%type,                               &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'qpalm: data%prob%A%ptr'
     CALL SPACE_dealloc_array( data%prob%A%ptr,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'qpalm: data%prob%A%row'
     CALL SPACE_dealloc_array( data%prob%A%row,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'qpalm: data%prob%A%col'
     CALL SPACE_dealloc_array( data%prob%A%col,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'qpalm: data%prob%A%val'
     CALL SPACE_dealloc_array( data%prob%A%val,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     RETURN

!  End of subroutine QPALM_full_terminate

     END SUBROUTINE QPALM_full_terminate

!  End of module QPALM

   END MODULE GALAHAD_QPALM_precision
