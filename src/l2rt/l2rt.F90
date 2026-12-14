! THIS VERSION: GALAHAD 5.6 - 2026-12-10 AT 12:59 GMT.

#include "galahad_modules.h"

!-*-*-*-*-*-*-*-*-*-  G A L A H A D _ L 2 R T   M O D U L E  *-*-*-*-*-*-*-*-*-

!  Copyright reserved, Gould/Orban/Toint, for GALAHAD productions
!  Principal authors: Nick Gould and Margherita Porcelli

!  History -
!   originally released with GALAHAD Version 2.1, Januray 22nd, 2008
!   extended for mu > 0  GALAHAD Version 2.2, May 30th, 2008

!  For full documentation, see
!   http://galahad.rl.ac.uk/galahad-www/specs.html

   MODULE GALAHAD_L2RT_precision

!      -------------------------------------------------------
!      |                                                     |
!      | Solve the regularised least l_2-norm problem        |
!      |                                                     |
!      |    minimize  sqrt(|| A x - b ||^2 + mu || x ||^2)   |
!      |               + 1/p sigma || x ||^p                 |
!      |                                                     |
!      | for given sigma, mu >= 0 and and p >= 2 using a     |
!      ! Lanczos bi-diagonalisation method                   |
!      |                                                     |
!      -------------------------------------------------------

      USE GALAHAD_KINDS_precision
      USE GALAHAD_CLOCK
      USE GALAHAD_SYMBOLS
      USE GALAHAD_SPACE_precision
      USE GALAHAD_SPECFILE_precision
      USE GALAHAD_NORMS_precision, ONLY: TWO_NORM
      USE GALAHAD_BLAS_inter_precision, ONLY: ROTG
      USE GALAHAD_LSTR_precision, ONLY:                                        &
        L2RT_transform_bidiagonal => LSTR_transform_bidiagonal,                &
        L2RT_backsolve_bidiagonal => LSTR_backsolve_bidiagonal

      IMPLICIT NONE

      PRIVATE
      PUBLIC :: L2RT_initialize, L2RT_read_specfile, L2RT_solve,               &
                L2RT_terminate, L2RT_full_initialize, L2RT_full_terminate,     &
                L2RT_import_control, L2RT_solve_problem, L2RT_information

!----------------------
!   I n t e r f a c e s
!----------------------

      INTERFACE L2RT_initialize
        MODULE PROCEDURE L2RT_initialize, L2RT_full_initialize
      END INTERFACE L2RT_initialize

      INTERFACE L2RT_terminate
        MODULE PROCEDURE L2RT_terminate, L2RT_full_terminate
      END INTERFACE L2RT_terminate

!----------------------
!   P a r a m e t e r s
!----------------------

      REAL ( KIND = rp_ ), PARAMETER :: zero = 0.0_rp_
      REAL ( KIND = rp_ ), PARAMETER :: one = 1.0_rp_
      REAL ( KIND = rp_ ), PARAMETER :: two = 2.0_rp_
      REAL ( KIND = rp_ ), PARAMETER :: three = 3.0_rp_
      REAL ( KIND = rp_ ), PARAMETER :: ten = 10.0_rp_
      REAL ( KIND = rp_ ), PARAMETER :: epsmch = EPSILON( one )
      REAL ( KIND = rp_ ), PARAMETER :: biginf = HUGE( one )

      REAL ( KIND = rp_ ), PARAMETER :: error_tol = ten ** ( - 12 )
      REAL ( KIND = rp_ ), PARAMETER :: lambda_start = ten ** ( - 12 )

!--------------------------
!  Derived type definitions
!--------------------------

!  - - - - - - - - - - - - - - - - - - - - - - -
!   control derived type with component defaults
!  - - - - - - - - - - - - - - - - - - - - - - -

      TYPE, PUBLIC :: L2RT_control_type

!   error and warning diagnostics occur on stream error

        INTEGER ( KIND = ip_ ) :: error = 6

!   general output occurs on stream out

        INTEGER ( KIND = ip_ ) :: out = 6

!   the level of output required is specified by print_level

        INTEGER ( KIND = ip_ ) :: print_level = 0

!   any printing will start on this iteration

       INTEGER ( KIND = ip_ ) :: start_print = - 1

!   any printing will stop on this iteration

       INTEGER ( KIND = ip_ ) :: stop_print = - 1

!   the number of iterations between printing

       INTEGER ( KIND = ip_ ) :: print_gap = 1

!   the minimum number of iterations allowed (-ve = no bound)

        INTEGER ( KIND = ip_ ) :: itmin = - 1

!   the maximum number of iterations allowed (-ve = no bound)

        INTEGER ( KIND = ip_ ) :: itmax = - 1

!   the maximum number of Newton inner iterations per outer iteration allowed
!    (-ve = no bound)

        INTEGER ( KIND = ip_ ) :: bitmax = - 1

!   the number of extra work vectors of length n used

        INTEGER ( KIND = ip_ ) :: extra_vectors = 0

!   the stopping rule used: 0=1.0, 1=norm step, 2=norm step/sigma     (NOT USED)

        INTEGER ( KIND = ip_ ) :: stopping_rule = 1

!   frequency for solving the reduced tri-diagonal problem            (NOT USED)

        INTEGER ( KIND = ip_ ) :: freq = 1

!   the iteration stops successfully when ||A^Tr|| is less than
!     max( stop_relative * ||A^Tr initial ||, stop_absolute )

        REAL ( KIND = rp_ ) :: stop_relative = epsmch
        REAL ( KIND = rp_ ) :: stop_absolute = zero

!   an estimate of the solution that gives at least %fraction_opt times
!    the optimal objective value will be found

        REAL ( KIND = rp_ ) :: fraction_opt = one

!   the maximum elapsed time allowed (-ve means infinite)

        REAL ( KIND = rp_ ) :: time_limit = - one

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
      END TYPE

!  - - - - - - - - - - - - - - - - - - - - - - -
!   inform derived type with component defaults
!  - - - - - - - - - - - - - - - - - - - - - - -

      TYPE, PUBLIC :: L2RT_inform_type

!  return status. See L2RT_solve for details

        INTEGER ( KIND = ip_ ) :: status = 0

!  the status of the last attempted allocation/deallocation

        INTEGER ( KIND = ip_ ) :: alloc_status = 0

!  the name of the array for which an allocation/deallocation error ocurred

        CHARACTER ( LEN = 80 ) :: bad_alloc = REPEAT( ' ', 80 )

!  the total number of iterations required

        INTEGER ( KIND = ip_ ) :: iter = - 1

!  the total number of pass-2 iterations required

        INTEGER ( KIND = ip_ ) :: iter_pass2 = - 1

!  the total number of inner iterations performed

        INTEGER ( KIND = ip_ ) :: biters = - 1

!  the smallest number of inner iterations performed during an outer iteration

        INTEGER ( KIND = ip_ ) :: biter_min = - 1

!  the largest number of inner iterations performed during an outer iteration

        INTEGER ( KIND = ip_ ) :: biter_max = - 1

!  the value of the objective function

        REAL ( KIND = rp_ ) :: obj = biginf

!  the multiplier, mu + sigma * ||x||^(p-2) * sqrt(||Ax-b||^2 + mu ||x||^2)

        REAL ( KIND = rp_ ) :: multiplier = zero

!  the Euclidean norm of x

        REAL ( KIND = rp_ ) :: x_norm = zero

!  the Euclidean norm of Ax-b

        REAL ( KIND = rp_ ) :: r_norm = biginf

!  the Euclidean norm of A^T (Ax-b) + multiplier * x

        REAL ( KIND = rp_ ) :: Atr_norm = biginf

!  the average number of inner iterations performed during an outer iteration

        REAL ( KIND = rp_ ) :: biter_mean = - one
      END TYPE

!  - - - - - - - - - - - - - - - - - - - - - -
!   data derived type with private components
!  - - - - - - - - - - - - - - - - - - - - - -

      TYPE, PUBLIC :: L2RT_data_type
        PRIVATE
        INTEGER ( KIND = ip_ ) :: iter, itmin, itmax, end_pass2
        INTEGER ( KIND = ip_ ) :: switch, bitmax, bstatus, biter
        INTEGER ( KIND = ip_ ) :: branch, freq, extra_vectors
        INTEGER ( KIND = ip_ ) :: start_print, stop_print, print_gap
        REAL ( KIND = rp_ ) :: obj_0, alpha_kp1, beta_kp1, beta_1, g_norm2
        REAL ( KIND = rp_ ) :: rho_k, rho_bar, phi_k, phi_bar, theta_kp1
        REAL ( KIND = rp_ ) :: s, c, s_w, c_w, zeta_bar, gamma, z_norm
        REAL ( KIND = rp_ ) :: eta_bar, lambda_km1, lambda_bar, ww, sigma2
        REAL ( KIND = rp_ ) :: error_tol, stop, decrease_st, omega
        REAL :: time_start, time_now
        REAL ( KIND = rp_ ) :: clock_start, clock_now
        LOGICAL :: set_printi, printi, set_printd, printd
        LOGICAL :: header, use_old, try_warm, save_vectors, one_pass
        REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: B_diag
        REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: B_offdiag
        REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: DECREASE
        REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: LAMBDA
        REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: R_diag
        REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: R_offdiag
        REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: Y
        REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: X_sub
        REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: W
        REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: F
        REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: G
        REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: H
        REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: RES
        REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: U_extra
        REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : , : ) :: V_extra
      END TYPE

      TYPE, PUBLIC :: L2RT_full_data_type
        LOGICAL :: f_indexing = .TRUE.
        TYPE ( L2RT_data_type ) :: L2RT_data
        TYPE ( L2RT_control_type ) :: L2RT_control
        TYPE ( L2RT_inform_type ) :: L2RT_inform
      END TYPE L2RT_full_data_type

    CONTAINS

!-*-*-*-*-*-  L 2 R T _ I N I T I A L I Z E   S U B R O U T I N E   -*-*-*-*-*-

      SUBROUTINE L2RT_initialize( data, control, inform )

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-
!
!  .  Set initial values for the L2RT control parameters  .
!
!  Argument:
!  =========
!
!   data     private internal data
!   control  a structure containing control information. See preamble
!   inform   a structure containing output information. See preamble
!
! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!-----------------------------------------------
!   D u m m y   A r g u m e n t
!-----------------------------------------------

      TYPE ( L2RT_data_type ), INTENT( INOUT ) :: data
      TYPE ( L2RT_control_type ), INTENT( OUT ) :: control
      TYPE ( L2RT_inform_type ), INTENT( OUT ) :: inform

      inform%status = GALAHAD_ok

!  Set initial control parameter values

      control%stop_relative = SQRT( epsmch )
      data%branch = 1

      RETURN

!  End of subroutine L2RT_initialize

      END SUBROUTINE L2RT_initialize

! G A L A H A D - L 2 R T _ F U L L _ I N I T I A L I Z E   S U B R O U T I N E

     SUBROUTINE L2RT_full_initialize( data, control, inform )

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!   Provide default values for L2RT controls

!   Arguments:

!   data     private internal data
!   control  a structure containing control information. See preamble
!   inform   a structure containing output information. See preamble

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( L2RT_full_data_type ), INTENT( INOUT ) :: data
     TYPE ( L2RT_control_type ), INTENT( OUT ) :: control
     TYPE ( L2RT_inform_type ), INTENT( OUT ) :: inform

     CALL L2RT_initialize( data%l2rt_data, control, inform )

     RETURN

!  End of subroutine L2RT_full_initialize

     END SUBROUTINE L2RT_full_initialize

!-*-*-*-*-   L 2 R T _ R E A D _ S P E C F I L E  S U B R O U T I N E   -*-*-*-

      SUBROUTINE L2RT_read_specfile( control, device, alt_specname )

!  Reads the content of a specification file, and performs the assignment of
!  values associated with given keywords to the corresponding control parameters

!  The default values as given by L2RT_initialize could (roughly)
!  have been set as:

!  BEGIN L2RT SPECIFICATIONS (DEFAULT)
!   error-printout-device                           6
!   printout-device                                 6
!   print-level                                     0
!   start-print                                     -1
!   stop-print                                      -1
!   iterations-between-printing                     1
!   minimum-number-of-iterations                    -1
!   maximum-number-of-iterations                    -1
!   maximum-number-of-inner-iterations              -1
!   bi-diagonal-solve-frequency                     1
!   stopping-rule                                   1
!   number-extra-n-vectors-used                     0
!   relative-accuracy-required                      1.5D-8
!   absolute-accuracy-required                      0.0
!   fraction-optimality-required                    1.0
!   maximum-time-limit                              -1.0
!   space-critical                                  F
!   deallocate-error-fatal                          F
!   output-line-prefix                              ""
!  END L2RT SPECIFICATIONS

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

      TYPE ( L2RT_control_type ), INTENT( INOUT ) :: control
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
      INTEGER ( KIND = ip_ ), PARAMETER :: stop_print  = start_print + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: print_gap = stop_print + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: itmin = print_gap + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: itmax = itmin + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: bitmax = itmax + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: extra_vectors = bitmax + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: stopping_rule = extra_vectors + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: freq = stopping_rule + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: stop_relative = freq + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: stop_absolute = stop_relative + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: fraction_opt = stop_absolute + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: time_limit = fraction_opt + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: space_critical = time_limit + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: deallocate_error_fatal              &
                                             = space_critical + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: prefix = deallocate_error_fatal + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: lspec = prefix
      CHARACTER( LEN = 4 ), PARAMETER :: specname = 'L2RT'
      TYPE ( SPECFILE_item_type ), DIMENSION( lspec ) :: spec

!  define the keywords

      spec%keyword = ''

!  integer key-words

      spec( error )%keyword = 'error-printout-device'
      spec( out )%keyword = 'printout-device'
      spec( print_level )%keyword = 'print-level'
      spec( start_print )%keyword = 'start-print'
      spec( stop_print  )%keyword = 'stop-print'
      spec( print_gap )%keyword = 'iterations-between-printing'
      spec( itmin )%keyword = 'minimum-number-of-iterations'
      spec( itmax )%keyword = 'maximum-number-of-iterations'
      spec( bitmax )%keyword = 'maximum-number-of-inner-iterations'
      spec( extra_vectors )%keyword = 'number-extra-n-vectors-used'
      spec( stopping_rule )%keyword = 'stopping-rule'
      spec( freq )%keyword = 'bi-diagonal-solve-frequency'

!  real key-words

      spec( stop_relative )%keyword = 'relative-accuracy-required'
      spec( stop_absolute )%keyword = 'absolute-accuracy-required'
      spec( fraction_opt )%keyword = 'fraction-optimality-required'
      spec( time_limit )%keyword = 'maximum-time-limit'

!  logical key-words

      spec( space_critical )%keyword = 'space-critical'
      spec( deallocate_error_fatal )%keyword = 'deallocate-error-fatal'

!  character key-words

      spec( prefix )%keyword = 'output-line-prefix'

!  read the specfile

      IF ( PRESENT( alt_specname ) ) THEN
        CALL SPECFILE_read( device, alt_specname, spec, lspec, control%error )
      ELSE
        CALL SPECFILE_read( device, specname, spec, lspec, control%error )
      END IF

!  interpret the result

!  set integer values

      CALL SPECFILE_assign_value( spec( error ),                               &
                                  control%error,                               &
                                  control%error )
      CALL SPECFILE_assign_value( spec( out ),                                 &
                                  control%out,                                 &
                                  control%error )
      CALL SPECFILE_assign_value( spec( print_level ),                         &
                                  control%print_level,                         &
                                  control%error )
      CALL SPECFILE_assign_value( spec( start_print ),                         &
                                  control%start_print,                         &
                                  control%error )
      CALL SPECFILE_assign_value( spec( stop_print  ),                         &
                                  control%stop_print ,                         &
                                  control%error )
      CALL SPECFILE_assign_value( spec( print_gap ),                           &
                                  control%print_gap,                           &
                                  control%error )
      CALL SPECFILE_assign_value( spec( itmin ),                               &
                                  control%itmin,                               &
                                  control%error )
      CALL SPECFILE_assign_value( spec( itmax ),                               &
                                  control%itmax,                               &
                                  control%error )
      CALL SPECFILE_assign_value( spec( bitmax ),                              &
                                  control%bitmax,                              &
                                  control%error )
      CALL SPECFILE_assign_value( spec( extra_vectors ),                       &
                                  control%extra_vectors,                       &
                                  control%error )
      CALL SPECFILE_assign_value( spec( stopping_rule ),                       &
                                  control%stopping_rule,                       &
                                  control%error )
      CALL SPECFILE_assign_value( spec( freq ),                                &
                                  control%freq,                                &
                                  control%error )

!  set real values

      CALL SPECFILE_assign_value( spec( stop_relative ),                       &
                                  control%stop_relative,                       &
                                  control%error )
      CALL SPECFILE_assign_value( spec( stop_absolute ),                       &
                                  control%stop_absolute,                       &
                                  control%error )
      CALL SPECFILE_assign_value( spec( fraction_opt ),                        &
                                  control%fraction_opt,                        &
                                  control%error )
      CALL SPECFILE_assign_value( spec( time_limit ),                          &
                                  control%time_limit,                          &
                                  control%error )

!  Set logical values

      CALL SPECFILE_assign_value( spec( space_critical ),                      &
                                  control%space_critical,                      &
                                  control%error )
      CALL SPECFILE_assign_value( spec( deallocate_error_fatal ),              &
                                  control%deallocate_error_fatal,              &
                                  control%error )

!  Set charcter values

      CALL SPECFILE_assign_value( spec( prefix ),                              &
                                  control%prefix,                              &
                                  control%error )

      RETURN

      END SUBROUTINE L2RT_read_specfile

!-*-*-*-*-*-*-*-*-*-*  L 2 R T _ S O L V E   S U B R O U T I N E  -*-*-*-*-*-*-*

      SUBROUTINE L2RT_solve( m, n, p, sigma, mu, X, U, V, data, control, inform)

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-
!
!  Arguments:
!  =========
!
!   m        number of equations (= number of rows of A) > 0
!   n        number of unknowns (= number of columns of A) > 0
!   p        order of regularisation >= 2
!   sigma    regularisation weight
!   mu       shift
!   X        the vector of unknowns. Need not be set on entry.
!            On exit, the best value found so far
!   U        see inform%status = 2-4. On initial entry this must contain b
!   V        see inform%status = 2-4
!   data     private internal data
!   control  a structure containing control information. See L2RT_initialize
!   inform   a structure containing information. The component
!             %status is the input/output status. This must be set to 1 on
!              initial entry or 5 on a re-entry when only sigma has
!              been reduced since the last entry. Other values are
!               2 on exit, the product A with V must be added to U with
!                   the result kept in U, and the subroutine re-entered.
!               3 on exit, the product A^T with U must be added to V with
!                   the result kept in V, and the subroutine re-entered.
!               4 The iteration will be restarted. Reset R to c and re-enter.
!               0 the solution has been found
!              -1 an array allocation has failed
!              -2 an array deallocation has failed
!              -3 m <= 0 and/or n <= 0 and/or sigma < 0 and/or p < 2
!              -18 the iteration limit has been exceeded
!              -25 status is not > 0 on entry
!             the remaining components are described in the preamble
!
! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-
!
!  A description of LSQR and the notation used here is based on the papers
!
!    C. C. Paige and M. A. Saunders,
!    "LSQR: an algorithm for sparse linear equations & least squares problems",
!    ACM Transactions on Mathematical Software, Vol 8, No 1 (1982), pp 43-71,
!
!  and
!
!    C. C. Paige and M. A. Saunders,
!    "Algorithm 583. LSQR: sparse linear equations and least squares problems",
!    ACM Transactions on Mathematical Software, Vol 8, No 2 (1982), pp 195-209.
!
!  The bi-diagonalisation is due to Golub and Kahan (SIMUM 2, 1965, pp 205-224)
!  (normalisation ||u_k|| = 1 = ||v_k||, 2-norm throughout).
!
!    Bi-diagonalisation initialization -
!
!       beta_1 u_1 = b   and
!      alpha_1 v_1 = A^T u_1
!
!    Bi-diagonalisation iteration (k = 1,2, ... ) -
!
!       beta_k+1 u_k+1 = A v_k - alpha_k u_k  and
!      alpha_k+1 v_k+1 = A^T u_k+1 - beta_k+1 v_k
!
!  This leads to
!
!    U_k+1^T A V_k = B_k  and  U_k+1^T b = beta_1 e_1 = ||b|| e_1 ,
!
!  where U_k = ( u_1 u_2 ... u_k ), V_k = ( v_1 v_2 ... v_k ) and
!
!         ( alpha_1                              )
!         (  beta_2  alpha_2                     )
!   B_k = (             .        .               )
!         (                    beta_k   alpha_k  )
!         (                             beta_k+1 )
!
!  To solve min srqt(|| A x - b ||^2 + sigma ||x||^2) + 1/p sigma ||x||^p,
!  find an approximation in the expanding subspace x = V_k y
!  => find y_k = arg min sqrt(|| B_k y - beta_1 e_1 ||^2 + mu ||y||^2)
!                        + 1/p sigma ||y||^p
!  and then recover x_k = V_k y_k in a second pass
!
! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!---------------------------------
!   D u m m y   A r g u m e n t s
!---------------------------------

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: m, n
      REAL ( KIND = rp_ ), INTENT( IN ) :: p, sigma, mu
      REAL ( KIND = rp_ ), INTENT( INOUT ), DIMENSION( n ) :: X, V
      REAL ( KIND = rp_ ), INTENT( INOUT ), DIMENSION( m ) :: U
      TYPE ( L2RT_data_type ), INTENT( INOUT ) :: data
      TYPE ( L2RT_control_type ), INTENT( IN ) :: control
      TYPE ( L2RT_inform_type ), INTENT( INOUT ) :: inform

!---------------------------------
!   L o c a l   V a r i a b l e s
!---------------------------------

      INTEGER ( KIND = ip_ ) :: i
      REAL ( KIND = rp_ ) :: alpha_1, dec_tol, rho_tilde, phi_tilde
      REAL ( KIND = rp_ ) :: num, rat, x_kp1_norm, zeta, twoobj, rbiters
      CHARACTER ( LEN = 80 ) :: array_name

!  prefix for all output

      CHARACTER ( LEN = LEN( TRIM( control%prefix ) ) - 2 ) :: prefix
      IF ( LEN( TRIM( control%prefix ) ) > 2 )                                 &
        prefix = control%prefix( 2 : LEN( TRIM( control%prefix ) ) - 1 )

!  Branch to different sections of the code depending on input status

      IF ( inform%status < 1 ) GO TO 930
      IF ( inform%status == 1 ) data%branch = 1

      SELECT CASE ( data%branch )
      CASE ( 1 )
        GO TO 100
      CASE ( 2 )
        GO TO 200
      CASE ( 3 )
        GO TO 300
      CASE ( 4 )
        GO TO 400
      CASE ( 5 )
        GO TO 500
      CASE ( 6 )
        GO TO 600
      CASE ( 7 )
        GO TO 700
      END SELECT

!  On initial entry, set constants

  100 CONTINUE

!  Check for obvious errors

      IF ( n <= 0 .OR. m < 0 ) GO TO 940
      IF ( sigma < zero ) GO TO 950
      IF ( mu < zero ) GO TO 970
      IF ( p < two ) GO TO 980
      data%one_pass = sigma == zero .AND. mu == zero

!  record the initial time

      CALL CPU_time( data%time_start ) ; CALL CLOCK_time( data%clock_start )

!  Set iteration limits

      data%itmin = control%itmin
      IF ( control%itmax >= 0 ) THEN
        data%itmax = control%itmax
      ELSE
        data%itmax = MAX( m, n ) + 10
      END IF

      IF ( control%bitmax >= 0 ) THEN
        data%bitmax = control%bitmax
      ELSE
        data%bitmax = 30
      END IF

!  =====================
!  Array (re)allocations
!  =====================

      IF ( .NOT. data%one_pass ) THEN

!  Allocate space for the solution, y, in the subspace x = V_k y

        array_name = 'gltr: Y'
        CALL SPACE_resize_array( data%itmax, data%Y,                           &
            inform%status, inform%alloc_status, array_name = array_name,       &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            bad_alloc = inform%bad_alloc, out = control%error )
        IF ( inform%status /= 0 ) GO TO 960

!  Allocate space for the Lanczos bidiagonal, B_k

        array_name = 'gltr: B_diag'
        CALL SPACE_resize_array( data%itmax + 1, data%B_diag,                  &
            inform%status, inform%alloc_status, array_name = array_name,       &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            bad_alloc = inform%bad_alloc, out = control%error )
        IF ( inform%status /= 0 ) GO TO 960

        array_name = 'gltr: B_offdiag'
        CALL SPACE_resize_array( data%itmax, data%B_offdiag,                   &
            inform%status, inform%alloc_status, array_name = array_name,       &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            bad_alloc = inform%bad_alloc, out = control%error )
        IF ( inform%status /= 0 ) GO TO 960

!  Allocate space for the Cholesky factor R_k of B_k^T B_k

        array_name = 'gltr: R_diag'
        CALL SPACE_resize_array( data%itmax, data%R_diag,                      &
            inform%status, inform%alloc_status, array_name = array_name,       &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            bad_alloc = inform%bad_alloc, out = control%error )
        IF ( inform%status /= 0 ) GO TO 960

        array_name = 'gltr: R_offdiag'
        CALL SPACE_resize_array( data%itmax - 1, data%R_offdiag,               &
            inform%status, inform%alloc_status, array_name = array_name,       &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            bad_alloc = inform%bad_alloc, out = control%error )
        IF ( inform%status /= 0 ) GO TO 960

!  Allocate worspace for the bi-diagonal solves

        array_name = 'gltr: F'
        CALL SPACE_resize_array( data%itmax, data%F,                           &
            inform%status, inform%alloc_status, array_name = array_name,       &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            bad_alloc = inform%bad_alloc, out = control%error )
        IF ( inform%status /= 0 ) GO TO 960

        array_name = 'gltr: G'
        CALL SPACE_resize_array( 0_ip_, data%itmax, data%G,                    &
            inform%status, inform%alloc_status, array_name = array_name,       &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            bad_alloc = inform%bad_alloc, out = control%error )
        IF ( inform%status /= 0 ) GO TO 960

        array_name = 'gltr: H'
        CALL SPACE_resize_array( data%itmax, data%H,                           &
            inform%status, inform%alloc_status, array_name = array_name,       &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            bad_alloc = inform%bad_alloc, out = control%error )
        IF ( inform%status /= 0 ) GO TO 960

        array_name = 'gltr: RES'
        CALL SPACE_resize_array( data%itmax + 1, data%RES,                     &
            inform%status, inform%alloc_status, array_name = array_name,       &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            bad_alloc = inform%bad_alloc, out = control%error )
        IF ( inform%status /= 0 ) GO TO 960

!  Allocate workspace for the sequence of smallest function values & multiplis

        array_name = 'gltr: DECREASE'
        CALL SPACE_resize_array( data%itmax, data%DECREASE,                    &
            inform%status, inform%alloc_status, array_name = array_name,       &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            bad_alloc = inform%bad_alloc, out = control%error )
        IF ( inform%status /= 0 ) GO TO 960

        array_name = 'gltr: LAMBDA'
        CALL SPACE_resize_array( data%itmax, data%LAMBDA,                      &
            inform%status, inform%alloc_status, array_name = array_name,       &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            bad_alloc = inform%bad_alloc, out = control%error )
        IF ( inform%status /= 0 ) GO TO 960

!  If required allocate extra space to store U and V in case of a second pass

        data%extra_vectors = control%extra_vectors
        IF ( data%extra_vectors > 0 ) THEN
          array_name = 'gltr: U_extra'
          CALL SPACE_resize_array( m, data%U_extra,                            &
              inform%status, inform%alloc_status, array_name = array_name,     &
              deallocate_error_fatal = control%deallocate_error_fatal,         &
              exact_size = control%space_critical,                             &
              bad_alloc = inform%bad_alloc, out = control%error )
          IF ( inform%status == 0 ) THEN
            array_name = 'gltr: V_extra'
            CALL SPACE_resize_array( n, data%extra_vectors, data%V_extra,      &
                inform%status, inform%alloc_status, array_name = array_name,   &
                deallocate_error_fatal = control%deallocate_error_fatal,       &
                exact_size = control%space_critical,                           &
                bad_alloc = inform%bad_alloc, out = control%error )
            IF ( inform%status /= 0 ) THEN
              array_name = 'l2rt: U_extra'
              CALL SPACE_dealloc_array( data%U_extra,                          &
                inform%status, inform%alloc_status, array_name = array_name,   &
                bad_alloc = inform%bad_alloc, out = control%error )
              IF ( inform%status /= 0 ) GO TO 960
              data%extra_vectors = 0
            END IF
          ELSE
            data%extra_vectors = 0
          END IF
        END IF

!  Special case when sigma and mu are both zero

      ELSE

!  Allocate space to store the search direction W

        array_name = 'gltr: W'
        CALL SPACE_resize_array( n, data%W,                                    &
            inform%status, inform%alloc_status, array_name = array_name,       &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            bad_alloc = inform%bad_alloc, out = control%error )
        IF ( inform%status /= 0 ) GO TO 960

        data%extra_vectors = 0
        data%omega = SQRT( sigma )
        data%g_norm2 = zero
        X = zero
      END IF

!  initialization (x = 0 is the solution if b or A^T b is zero)

      inform%iter = 0 ; inform%iter_pass2 = 0
      X = zero
      inform%x_norm = zero ; data%z_norm = zero
      inform%multiplier = zero
      inform%biters = 0
      inform%biter_min = 0 ; inform%biter_max = 0 ; inform%biter_mean = zero

      data%error_tol = error_tol
      data%try_warm = .FALSE.
      data%freq = MAX( 1, control%freq )
      data%save_vectors = data%extra_vectors > 0

!  print level shorthands

      IF ( control%start_print < 0 ) THEN
        data%start_print = 0
      ELSE
        data%start_print = control%start_print
      END IF
      IF ( control%stop_print < 0 ) THEN
        data%stop_print = data%itmax + 1
      ELSE
        data%stop_print = control%stop_print
      END IF
      IF ( control%print_gap < 2 ) THEN
         data%print_gap = 1
       ELSE
         data%print_gap = control%print_gap
       END IF

!  basic single line of output per iteration

      data%set_printi = control%out > 0 .AND. control%print_level >= 1

!  full debugging printing with significant arrays printed

      data%set_printd = control%out > 0 .AND. control%print_level >= 2

!  set print agenda for the first iteration

     IF ( inform%iter >= data%start_print .AND.                                &
          inform%iter < data%stop_print ) THEN
       data%printi = data%set_printi ; data%printd = data%set_printd
     ELSE
       data%printi = .FALSE. ; data%printd = .FALSE.
     END IF

!  Recur the bi-diagonalisation vectors in u (= u_k) and v (= v_k)
!
!  Bi-diagonalisation initialization: beta_1 u_1 = b

      V = zero

!  Normalize u_1

      data%beta_1 = TWO_NORM( U )
      IF ( data%beta_1 > zero ) THEN
        U = U / data%beta_1

!  ** Return ** to obtain the product v <- v + A^T * u

        data%branch = 2 ; inform%status = 3
        RETURN
      END IF

!  Continue bi-diagonalisation initialization: alpha_1 v_1 = A^T u_1

  200 CONTINUE

!  Normalize v_1 and initialize w

      alpha_1 = TWO_NORM( V )
      IF ( .NOT. data%one_pass ) data%B_diag( 1 ) = alpha_1
      IF ( alpha_1 > zero ) THEN
        V = V / alpha_1
        IF ( data%one_pass ) data%W( : n ) = V
      END IF
      data%ww = one

!  Initialize ||r_1|| and ||A^T r_1|| , where the residual r_1 = b - A x_1

      inform%r_norm  = data%beta_1
      inform%ATr_norm = alpha_1 * data%beta_1
      data%obj_0 = inform%r_norm ; inform%obj = data%obj_0

!  Check for convergence

      IF ( ABS( inform%ATr_norm ) <= control%stop_absolute .AND.               &
           inform%iter >= data%itmin ) GO TO 900

!   Compute the stopping tolerance

      data%stop = MAX( control%stop_relative * inform%ATr_norm,                &
                       control%stop_absolute )

!  Initialize R_1 and f_1

      data%rho_bar = alpha_1
      data%phi_bar = data%beta_1

!  Print initial information

      IF ( data%printi ) THEN
        IF ( data%one_pass ) THEN
          WRITE( control%out, 2010 ) prefix
          WRITE( control%out, "( A, I7, 2ES16.8, 2ES9.2 )" ) prefix,           &
             inform%iter, inform%obj, inform%r_norm, inform%ATr_norm,          &
             inform%x_norm
        ELSE
          WRITE( control%out, 2000 ) prefix
          WRITE( control%out, "( A, I7, 2ES16.8, 2ES9.2 )" )                   &
             prefix, inform%iter, inform%obj, inform%r_norm, inform%ATr_norm,  &
             inform%x_norm
        END IF
      END IF

!  ===========================
!  Start of the main iteration
!  ===========================

      data%alpha_kp1 = alpha_1

  290   CONTINUE

!  Check that the iteration bound has not been exceeded

        IF ( inform%iter + 1 > data%itmax ) THEN

!  a single pass has no subspace solution to recover; x is already the
!  best point in the current subspace

          IF ( data%one_pass .AND. inform%iter > 0 ) GO TO 900
          GO TO 490
        END IF
        inform%iter = inform%iter + 1
        data%header = data%printd .OR. MOD( inform%iter, 25 ) == 0

!  check that the time limit has not been exceeded

        CALL CPU_time( data%time_now ) ; CALL CLOCK_time( data%clock_now )
        data%time_now = data%time_now - data%time_start
        data%clock_now = data%clock_now - data%clock_start

        IF ( control%time_limit > zero .AND.                                   &
              data%clock_now > control%time_limit ) THEN
          IF ( data%printi )                                                   &
            WRITE( control%out, "( /, A, ' Time limit exceeded ' )" ) prefix
          inform%status = GALAHAD_error_time_limit ; RETURN
        END IF

!  set printing agenda for the next iteration

        IF ( inform%iter >= data%start_print .AND.                             &
             inform%iter < data%stop_print .AND.                               &
             MOD( inform%iter - data%start_print, data%print_gap ) == 0 ) THEN
          data%printi = data%set_printi ; data%printd = data%set_printd
        ELSE
          data%printi = .FALSE. ; data%printd = .FALSE.
        END IF

!  If the user has asked to save vectors, save v and possibly u

        IF ( data%save_vectors ) THEN
          IF ( inform%iter <= data%extra_vectors )                             &
            data%V_extra( : n , inform%iter ) = V
          IF ( inform%iter == data%extra_vectors + 1 )                         &
            data%U_extra( : m ) = U
        END IF

!  Bi-diagonalisation iteration:
!    beta_k+1 u_k+1 = A v_k - alpha_k u_k

!  ** Return ** to obtain the product u <- u + A * v

        U = - data%alpha_kp1 * U
        data%branch = 3 ; inform%status = 2
        RETURN

!  Normalize u

  300   CONTINUE
        data%beta_kp1 = TWO_NORM( U )
        IF ( .NOT. data%one_pass ) data%B_offdiag( inform%iter ) = data%beta_kp1

        IF ( data%beta_kp1 > zero ) THEN
          U = U / data%beta_kp1

!  Continue bi-diagonalisation iteration:
!    alpha_k+1 v_k+1 = A^T u_k+1 - beta_k+1 v_k

!  ** Return ** to obtain the product v <- v + A^T * u

          V = - data%beta_kp1 * V
          data%branch = 4 ; inform%status = 3
          RETURN
        END IF

!  Normalize v

  400   CONTINUE
        data%alpha_kp1 = TWO_NORM( V )
        IF ( data%alpha_kp1 > zero ) THEN
          V = V / data%alpha_kp1
        END IF

!  general case

        IF ( .NOT. data%one_pass ) THEN
          data%B_diag( inform%iter + 1 ) = data%alpha_kp1

!  Find the solution on the boundary in the subspace x = V_k y

          IF ( data%try_warm ) THEN
            IF ( inform%iter > 2 ) THEN
              IF ( data%LAMBDA( inform%iter - 1 ) >                            &
                   data%LAMBDA( inform%iter - 2 ) ) THEN
                data%LAMBDA( inform%iter ) = data%LAMBDA( inform%iter - 1 )
              ELSE
!               data%LAMBDA( inform%iter ) =                                   &
!                 0.9_rp_ * data%LAMBDA( inform%iter - 1 )
                data%LAMBDA( inform%iter ) = data%LAMBDA( inform%iter - 1 )
              END IF
            ELSE
              data%LAMBDA( inform%iter ) = data%LAMBDA( inform%iter - 1 )
            END IF
          END IF
          CALL L2RT_solve_bidiagonal( inform%iter,                             &
            data%B_diag( : inform%iter ), data%B_offdiag( : inform%iter ),     &
            data%beta_1, p, sigma, mu, data%LAMBDA( inform%iter ),             &
            data%Y( : inform%iter ), data%H( : inform%iter ), inform%x_norm,   &
            data%RES( : inform%iter + 1 ),                                     &
            data%R_diag( : inform%iter ), data%R_offdiag( : inform%iter - 1 ), &
            data%F( : inform%iter ), data%G( : inform%iter ), data%error_tol,  &
            data%try_warm, control%print_level, control%out, prefix,           &
            data%bitmax, data%biter, data%bstatus )

!  Record statistics about the number of inner iterations performed

          IF ( INFORM%biters > 0 ) THEN
            rbiters = REAL( inform%biters, KIND = rp_ )
            inform%biters = inform%biters + 1
            inform%biter_min = MIN( inform%biter_min, data%biter )
            inform%biter_max = MAX( inform%biter_max, data%biter )
            inform%biter_mean = ( rbiters / ( rbiters + one ) ) *              &
              ( inform%biter_mean + REAL( data%biter, KIND = rp_ ) / rbiters )
          ELSE
            inform%biters = 1
            inform%biter_min = data%biter
            inform%biter_max = data%biter
            inform%biter_mean = REAL( data%biter, KIND = rp_ )
          END IF

!  Compute the norms ||r_k|| and ||A^T r_k||

          data%try_warm = .TRUE.
          inform%r_norm = SQRT( ABS( DOT_PRODUCT( data%G( : inform%iter ),     &
                                                  data%G( : inform%iter ) ) -  &
                        data%LAMBDA( inform%iter ) * ( inform%x_norm ** 2 ) ) )
          inform%ATr_norm = ABS( data%alpha_kp1 * data%B_offdiag( inform%iter )&
                                 * data%Y( inform%iter ) )
          inform%obj = SQRT( inform%r_norm ** 2 + mu * inform%x_norm ** 2 ) +  &
                         ( sigma / p ) * inform%x_norm ** p
          data%DECREASE( inform%iter ) = data%obj_0 - inform%obj

!  Print progress

          IF ( data%printi ) THEN
            IF ( data%header ) WRITE( control%out, 2000 ) prefix
            WRITE( control%out, "( A, I7, 2ES16.8, 3ES9.2, I7 )" ) prefix,     &
               inform%iter, inform%obj, inform%r_norm, inform%ATr_norm,        &
               inform%x_norm, data%LAMBDA( inform%iter ), data%biter
          END IF

!  Check for termination

          IF ( inform%ATr_norm < data%stop .AND.                               &
               inform%iter >= data%itmin ) GO TO 490

!  p = 2 case

        ELSE

!  Columns k, (k+1) and (n+1) contain entries

!       (  rho_bar     0      phi_bar )
!       ( beta_k+1 alpha_k+1     0    )
!       (  omega       0         0    )

!  in rows k, (k+1) and (n+1). Proceed as in Paige and Saunders,
!  ACM TOMS, Vol 8, No 2 (1982), pp 195-209, Section 2

          rho_tilde = data%rho_bar
          phi_tilde = data%phi_bar

!  Construct a plane rotation Q to eliminate b from ( r_diag_tilde b )
!  to create ( r_diag 0 )

          CALL ROTG( rho_tilde, data%beta_kp1, data%c, data%s )
          data%rho_k = rho_tilde

!  Apply the rotation Q to ( phi_tilde 0 ) to create ( f_k phi_bar )

          data%phi_k = data%c * phi_tilde
          data%phi_bar = data%s * phi_tilde

!  Construct a plane rotation W to remove the super-diagonal entry theta_k from
!  R_k (and thus incrementally turn R_k into a lower-bidiagonal matrix L_k)

          IF ( inform%iter > 1 ) THEN
            data%lambda_km1 = data%lambda_bar
            CALL ROTG( data%lambda_km1, data%theta_kp1, data%c_w, data%s_w )
            zeta = data%zeta_bar * ( data%lambda_bar ) / data%lambda_km1
            data%z_norm = ROOT_SUM_SQUARES( data%z_norm, zeta )

!  Apply the rotation W to the vector ( 0 rho_k )

            data%gamma = data%s_w * data%rho_k
            data%lambda_bar = data%c_w * data%rho_k

!  Compute the norm of ||x_k|| - see Paige and Saunders ACM TOMS 8(1) 1982,
!  Sec 5.2 for a brief summary

            num = data%phi_k - data%gamma * zeta
            data%zeta_bar = num / data%lambda_bar
            x_kp1_norm = ROOT_SUM_SQUARES( data%z_norm, data%zeta_bar )
          ELSE
            data%lambda_bar = data%rho_k
            data%z_norm = zero
            data%zeta_bar = data%phi_k / data%lambda_bar
            x_kp1_norm = ABS( data%zeta_bar )
          END IF
          inform%x_norm = x_kp1_norm

!  Apply the rotation Q to the forthcoming column ( 0 alpha_k+1 )
!  in B to create ( r_offdiag r_diag_bar )

          data%theta_kp1 = data%s * data%alpha_kp1
          data%rho_bar = - data%c * data%alpha_kp1

!  Update the approximate solution x and the correction vector w

          X = X + ( data%phi_k / data%rho_k ) * data%W( : n )
          rat =  data%theta_kp1 / data%rho_k
          data%W( : n ) = V - rat * data%W( : n )

!  Update the square of the norm of w

          data%ww = one + data%ww * rat ** 2

!  Compute the norms ||r_k|| and ||A^T r_k|| - see Paige and Saunders
!  ACM TOMS 8(1) 1982, Sec 5.1

          twoobj = data%phi_bar ** 2 + data%g_norm2
          inform%r_norm = SQRT( twoobj - sigma * inform%x_norm ** 2 )
          inform%obj = inform%r_norm
          inform%ATr_norm = ABS( data%alpha_kp1 * data%c * data%phi_bar )

!  Print progress

          IF ( data%printi ) THEN
            IF ( data%header ) WRITE( control%out, 2010 ) prefix
            WRITE( control%out, "( A, I7, 2ES16.8, 2ES9.2 )" ) prefix,         &
              inform%iter, inform%obj, inform%r_norm, inform%ATr_norm,         &
              inform%x_norm
          END IF

!  Check for termination

          IF ( inform%ATr_norm < data%stop .AND.                               &
               inform%iter >= data%itmin ) GO TO 900
        END IF

!  =========================
!  End of the main iteration
!  =========================

      GO TO 290

!  Termination has occured. Determine at which iteration a fraction,
!  fraction_opt, of the optimal solution was found

  490 CONTINUE

      IF ( inform%iter == 0 ) THEN
        X = zero
        GO TO 920
      END IF

      IF ( control%fraction_opt < one ) THEN
        dec_tol = data%DECREASE( inform%iter ) * control%fraction_opt

!  Examine subsequent iterates

        DO i = 1, inform%iter
          data%end_pass2 = i
          IF ( data%DECREASE( data%end_pass2 ) >= dec_tol ) EXIT
        END DO
      ELSE
        data%end_pass2 = inform%iter
      END IF

!  Recover the solution on the boundary in the subspace x = V_pass2 y

      CALL L2RT_solve_bidiagonal( data%end_pass2,                              &
        data%B_diag( : data%end_pass2 ),                                       &
        data%B_offdiag( : data%end_pass2 ),                                    &
        data%beta_1, p, sigma, mu, data%LAMBDA( data%end_pass2 ),              &
        data%Y( : data%end_pass2 ), data%H( : data%end_pass2 ), inform%x_norm, &
        data%RES( : data%end_pass2 + 1 ), data%R_diag( : data%end_pass2 ),     &
        data%R_offdiag( : data%end_pass2 - 1 ),                                &
        data%F( : data%end_pass2 ), data%G( : data%end_pass2 ),                &
        data%error_tol, .TRUE., control%print_level, control%out, prefix,      &
        data%bitmax, data%biter, data%bstatus )

!  Compute the norms ||r_pass2|| and ||A^T r_pass2|| and the Lagrange multiplier

      inform%multiplier = data%LAMBDA( data%end_pass2 )
      inform%r_norm = SQRT( ABS( DOT_PRODUCT( data%G( : data%end_pass2 ),      &
                                              data%G( : data%end_pass2 ) ) -   &
                     data%LAMBDA( data%end_pass2 ) * ( inform%x_norm ** 2 ) ) )
      inform%ATr_norm = ABS( data%B_diag( data%end_pass2 + 1 ) *               &
              data%B_offdiag( data%end_pass2 ) * data%Y( data%end_pass2 ) )
      inform%obj = SQRT( inform%r_norm ** 2 + mu * inform%x_norm ** 2 ) +      &
                         ( sigma / p ) * inform%x_norm ** p

!  Restart to compute x_pass2

      IF ( data%extra_vectors == 0 ) THEN
        data%branch = 5 ; inform%status = 4
        RETURN
      END IF

!  =================================================
!  Second pass to recover the solution x_k = V_k y_k
!  from the vectors V_k = ( v_1 : ... : v_k )
!  =================================================

  500 CONTINUE

      IF ( data%extra_vectors == 0 ) THEN
        X = zero
        inform%iter_pass2 = 0

!  Reentry with no saved vectors: Normalize u_1 and initialize v_1

        U = U / data%beta_1
        V = zero
      ELSE

!  Reentry with  data%extra_vectors saved vectors: loop over saved v_i to
!  update x_k = sum_i v_i y_i

        inform%iter_pass2 = MIN( data%end_pass2, data%extra_vectors )
        X = MATMUL( data%V_extra( : n, : inform%iter_pass2 ),                  &
                    data%Y( : inform%iter_pass2 ) )

!  Check to see if the solution has been recovered

        IF ( inform%iter_pass2 >= data%end_pass2 ) GO TO 900

!  Initialize u_k and - beta_k v_k-1

        U = data%U_extra( : m )
        V = - data%B_offdiag( inform%iter_pass2 ) *                            &
                data%V_extra( : n, inform%iter_pass2 )
      END IF

!  ===============================
!  Iterate over the columns of V_k
!  ===============================

  590   CONTINUE

!  Bi-diagonalisation iteration:
!    alpha_k v_k = A^T u_k - beta_k v_k-1

!  ** Return ** to obtain the product v <- v + A^T * u

        data%branch = 6 ; inform%status = 3
        RETURN

!  Normalize v_k

  600   CONTINUE
        inform%iter_pass2 = inform%iter_pass2 + 1
        V = V / data%B_diag( inform%iter_pass2 )

!  Update x_k

        X = X + data%Y( inform%iter_pass2 ) * V

!  Check to see if the solution has been recovered

        IF ( inform%iter_pass2 >= data%end_pass2 ) GO TO 900

!  Bi-diagonalisation iteration:
!    beta_k+1 u_k+1 = A v_k - alpha_k u_k

!  ** Return ** to obtain the product u <- u + A * v

        U = - data%B_diag( inform%iter_pass2 ) * U
        data%branch = 7 ; inform%status = 2
        RETURN

!  Normalize u_k+1 and scale v_k

  700   CONTINUE
        U = U / data%B_offdiag( inform%iter_pass2 )
        V = - data%B_offdiag( inform%iter_pass2 ) * V

!  ======================
!  End of the second pass
!  ======================

      GO TO 590

!  Successful returns

  900 CONTINUE
      inform%status = 0
      RETURN

!  Too many iterations

  920 CONTINUE
      IF ( data%printi )                                                       &
        WRITE( control%out, "( /, A, ' Iteration limit exceeded ' ) " ) prefix
      inform%status = GALAHAD_error_max_iterations
      RETURN

!  Inappropriate entry status

  930 CONTINUE
      inform%status = GALAHAD_error_input_status
      RETURN

!  Inappropriate dimension

  940 CONTINUE
      IF ( control%error > 0 .AND. control%print_level > 0 )                   &
        WRITE( control%error,                                                  &
         "( A, ' n = ', I0, ' or m = ', I0, ' is too small ' )" ) prefix, n, m
      inform%status = GALAHAD_error_restrictions
      RETURN

!  Negative regularisation weight

  950 CONTINUE
      IF ( control%error > 0 .AND. control%print_level > 0 )                   &
        WRITE( control%error,                                                  &
         "( A, ' sigma ', ES12.4 , ' is negative ' )" ) prefix, sigma
      inform%status = GALAHAD_error_restrictions
      RETURN

!  Allocation or deallocation errors

  960 CONTINUE
      RETURN

!  Regularisation order to small

  970 CONTINUE
      IF ( control%error > 0 .AND. control%print_level > 0 )                   &
        WRITE( control%error,                                                  &
         "( A, ' s ', ES12.4 , ' is negative ' )" ) prefix, mu
      inform%status = GALAHAD_error_restrictions
      RETURN

!  Regularisation order to small

  980 CONTINUE
      IF ( control%error > 0 .AND. control%print_level > 0 )                   &
        WRITE( control%error,                                                  &
         "( A, ' p ', ES12.4 , ' is smaller than 2.0 ' )" ) prefix, p
      inform%status = GALAHAD_error_restrictions
      RETURN

!  Non-executable statement

 2000 FORMAT( /, A, '   Iter        obj          ||Ax-b||  ',                  &
                    '  ||A^Tr||   ||x||   lambda  Newton' )
 2010 FORMAT( /, A, '   Iter        obj          ||Ax-b||    ||A^Tr||   ||x||' )

      CONTAINS

! -*-*- R O O T _ S U M _ S Q U A R E S    I N T E R N A L   F U N C T I O N -*-

        FUNCTION ROOT_SUM_SQUARES( a, b )

!  Evaluates the square root of the sum of squares of a and b

!  Dummy arguments

        REAL ( KIND = rp_ ) :: ROOT_SUM_SQUARES
        REAL ( KIND = rp_ ), INTENT( IN ) :: a, b

!  Local variable

        REAL ( KIND = rp_ ) :: s

!  Take precautions to try to prevent overflow and underflow

        s = ABS( a ) + ABS( b )
        IF ( s == zero ) THEN
           ROOT_SUM_SQUARES = zero
        ELSE
           ROOT_SUM_SQUARES = s * SQRT( ( a / s ) ** 2 + ( b / s ) ** 2 )
        END IF

!  End of function ROOT_SUM_SQUARES

        RETURN
        END FUNCTION ROOT_SUM_SQUARES

!  End of subroutine L2RT_solve

      END SUBROUTINE L2RT_solve

!-*-*-*-*-*-  L 2 R T _ T E R M I N A T E   S U B R O U T I N E   -*-*-*-*-*-*-

      SUBROUTINE L2RT_terminate( data, control, inform )

!  ..............................................
!  .                                            .
!  .  Deallocate arrays at end of L2RT_solve    .
!  .                                            .
!  ..............................................

!  Arguments:
!  =========
!
!   data    private internal data
!   control see Subroutine L2RT_initialize
!   inform    see Subroutine L2RT_solve

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

      TYPE ( L2RT_data_type ), INTENT( INOUT ) :: data
      TYPE ( L2RT_control_type ), INTENT( IN ) :: control
      TYPE ( L2RT_inform_type ), INTENT( INOUT ) :: inform

!-----------------------------------------------
!   L o c a l   V a r i a b l e
!-----------------------------------------------

      CHARACTER ( LEN = 80 ) :: array_name

!  Deallocate all internal arrays

      array_name = 'l2rt: Y'
      CALL SPACE_dealloc_array( data%Y,                                        &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'l2rt: F'
      CALL SPACE_dealloc_array( data%F,                                        &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'l2rt: G'
      CALL SPACE_dealloc_array( data%G,                                        &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'l2rt: H'
      CALL SPACE_dealloc_array( data%H,                                        &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'l2rt: RES'
      CALL SPACE_dealloc_array( data%RES,                                      &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'l2rt: LAMBDA'
      CALL SPACE_dealloc_array( data%LAMBDA,                                   &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'l2rt: B_diag'
      CALL SPACE_dealloc_array( data%B_diag,                                   &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'l2rt: B_offdiag'
      CALL SPACE_dealloc_array( data%B_offdiag,                                &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'l2rt: DECREASE'
      CALL SPACE_dealloc_array( data%DECREASE,                                 &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'l2rt: R_diag'
      CALL SPACE_dealloc_array( data%R_diag,                                   &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'l2rt: R_offdiag'
      CALL SPACE_dealloc_array( data%R_offdiag,                                &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'l2rt: U_extra'
      CALL SPACE_dealloc_array( data%U_extra,                                  &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      array_name = 'l2rt: V_extra'
      CALL SPACE_dealloc_array( data%V_extra,                                  &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      RETURN

!  End of subroutine L2RT_terminate

      END SUBROUTINE L2RT_terminate

!   G A L A H A D -  L 2 R T _ f u l l _ t e r m i n a t e  S U B R O U T I N E

     SUBROUTINE L2RT_full_terminate( data, control, inform )

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!   Deallocate all private storage

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( L2RT_full_data_type ), INTENT( INOUT ) :: data
     TYPE ( L2RT_control_type ), INTENT( IN ) :: control
     TYPE ( L2RT_inform_type ), INTENT( INOUT ) :: inform

!  deallocate workspace

     CALL L2RT_terminate( data%l2rt_data, control, inform )
     RETURN

!  End of subroutine L2RT_full_terminate

     END SUBROUTINE L2RT_full_terminate

!-*-*-*-  L 2 R T _ S O L V E _ B I D I A G O N A L   S U B R O U T I N E  *-*-

      SUBROUTINE L2RT_solve_bidiagonal( n, B_diag, B_offdiag, beta, p, sigma,  &
                                        mu, lambda, Y, H, y_norm, RES, R_diag, &
                                        R_offdiag, F, G, error_tol, try_warm,  &
                                        print_level, out, prefix, itmax, iter, &
                                        status )

! ---------------------------------------------------------------------------
!
!  Solve min  sqrt(|| B_k y - beta_1 e_1 ||^2 + mu ||y||^2) + 1/p sigma ||y||^p
!
!  where
!           (  diag_1                              )
!           ( offdiag_1  diag_2                    )
!     B   = (              .       .               )  is (n+1) by n
!           (                   offdiag_n  diag_n  )
!           (                            offdiag_n )
!
!  The optimality conditions are that y(lambda) solves the weighted problem
!
!     min || B y( lambda ) - beta e_1 ||^2 + lambda || y(lambda) ||^2
!
!  or equivalently
!
!     min || (        B       ) y( lambda ) - beta e_1 ||^2                (*)
!         || ( srqt(lambda) I )                        ||
!
!  and where
!
!     sqrt(|| B y(lambda) - beta e_1 ||^2 + mu ||y(lambda)||^2 ) *
!       || y(lambda) ||^(p-2) = (lambda-mu) / sigma                      (**)
!
!  So pick lambda to define y(lambda) via (*) and adjust it to enforce
!  the scalar equation (**) or variants using Newton's method. This
!  requires that we can solve (*), which we do by reducing
!
!      (        B         beta e_1 ) -> ( R  f )
!      ( srqt(lambda) I      0     )    ( 0  g )
!
!  to n by n upper bi-diagonal form by pre-multiplying by plane rotations.
!  In this case R y(lambda) = f
!
!  Alternative secular functions (**) considered
!
!    phi = (|| y(lambda) ||^(p-2) *  sqrt(|| B y(lambda) - beta e_1 ||^2
!            + mu ||y(lambda)||^2 ) / lambda )^power
!          - ( (lambda - mu ) / sigma * lambda)^power and
!    psi = ( sqrt(|| B y(lambda) - beta e_1 ||^2 + mu ||y(lambda)||^2 )
!            / lambda )^power
!           - ( (lambda - mu) / sigma * lambda * || y(lambda) ||^(p-2) )^power
!
! ---------------------------------------------------------------------------
!
! If p=2 & mu >0 the secular function considered is
!
!   phi = sigma * (||By-beta e_1||/lambda) + mu / lambda - 1
!
! ---------------------------------------------------------------------------

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: n, itmax, out, print_level
      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status, iter
      LOGICAL, INTENT( IN ) :: try_warm
      REAL ( KIND = rp_ ), INTENT( IN ) :: p, sigma, mu, beta, error_tol
      REAL ( KIND = rp_ ), INTENT( INOUT ) :: lambda, y_norm
      REAL ( KIND = rp_ ), INTENT( IN ), DIMENSION( n ) :: B_diag, B_offdiag
      REAL ( KIND = rp_ ), INTENT( OUT ), DIMENSION( n - 1 ) :: R_offdiag
      REAL ( KIND = rp_ ), INTENT( OUT ), DIMENSION( n ) :: R_diag, Y, H, F
      REAL ( KIND = rp_ ), INTENT( OUT ), DIMENSION( 0 : n ) :: G
      REAL ( KIND = rp_ ), INTENT( OUT ), DIMENSION( n + 1 ) :: RES
      CHARACTER ( LEN = * ), INTENT( IN ) :: prefix

!-----------------------------------------------
!   L o c a l   V a r i a b l e s
!-----------------------------------------------

      INTEGER ( KIND = ip_ ) :: it1
      LOGICAL :: printm, printd
      REAL ( KIND = rp_ ) :: h_norm, error, power
      REAL ( KIND = rp_ ) :: phi, phi_prime, psi, psi_prime, dl_phi, dl_psi
      REAL ( KIND = rp_ ) :: pi, pi_prime, nu, nu_prime, omega, prod

      printm = out > 0 .AND. print_level >= 2
      printd = out > 0 .AND. print_level >= 3

      IF ( printm ) THEN
         WRITE( out, "( /, A, '   Bi-diagonal subproblem - ' )" ) prefix
         WRITE( out, 2000 ) prefix
      END IF

      power = - one / ( p - one )

!  Choose starting lambda ... a warm start

      IF ( try_warm ) THEN
        lambda = MAX( mu + lambda_start, lambda )
        it1 = 2

!  Transform the bi-diagonal subproblem to upper-traingular form R(lambda)
!  for the current lambda

        CALL L2RT_transform_bidiagonal( n, B_diag, B_offdiag, beta,            &
                                        SQRT( lambda ), R_diag, R_offdiag, F, G)

!  Compute the solution y(lambda) to the bi-diagonal subproblem

        CALL L2RT_backsolve_bidiagonal( n, R_diag, R_offdiag, F, Y, .FALSE. )

!  Compute the residual B y(lambda) - beta e_1

        RES( 1 : n ) = B_diag * Y
        RES( n + 1 ) = zero
        RES( 1 ) = RES( 1 ) - beta
        RES( 2 : n + 1 ) = RES( 2 : n + 1 ) + B_offdiag * Y

!  Compute pi = || y(lambda) ||
!  and nu = sqrt( || B y(lambda) - beta e_1 ||^2 + mu || y(lambda) ||^2 )

        y_norm = TWO_NORM( Y )
        pi = y_norm

        IF ( p > two ) THEN
          nu = SQRT( TWO_NORM( RES ) ** 2 + mu * pi ** 2 )
          omega = pi ** ( p - two )
          error = sigma * omega * ( nu / ( lambda - mu ) ) - one
        ELSE
          IF ( mu > zero ) THEN
            nu = SQRT( TWO_NORM( RES ) ** 2 + mu *  pi ** 2 )
            error = sigma * ( nu / lambda ) - one + mu / lambda
          ELSE
            nu = TWO_NORM( RES )
            error = sigma * ( nu / lambda ) - one
          END IF
        END IF
        IF ( printm ) WRITE( out, "( A, I7, ES22.14, 2ES12.4 )" )              &
          prefix, 1, error, lambda, pi

!  Test for convergence

        IF ( ABS( error ) < error_tol ) THEN
          iter = 1 ; status = 0
          RETURN
        END IF

!  Compute the solution R^T(lambda) v = y

        CALL L2RT_backsolve_bidiagonal( n, R_diag, R_offdiag, Y, H, .TRUE. )
        h_norm = TWO_NORM( H )

        IF ( p > two ) THEN

!  Compute the derivatives of pi and nu

          pi_prime = - ( h_norm / y_norm ) * h_norm
          nu_prime = ( lambda - mu ) * ( h_norm / nu ) * h_norm
          prod = omega * ( nu / ( lambda - mu ) )

!  Compute phi and its Newton correction

          phi = prod ** power - ( one / sigma ) ** power
          phi_prime = power * ( prod ** ( power - one ) ) *                    &
            ( nu_prime * omega / ( lambda - mu )                               &
              + ( p - two ) * ( pi ** ( p - three ) ) *                        &
                  pi_prime * nu / ( lambda - mu )                              &
              - ( nu * omega / ( ( lambda - mu ) ** 2 ) ) )
        ELSE

!  Compute the derivatives of pi and nu

          nu_prime = ( lambda - mu ) * ( h_norm / nu ) * h_norm
          prod = nu / lambda

!  Compute phi and its Newton correction

          IF ( mu > zero ) THEN
            phi = sigma * prod + mu / lambda -  one
            phi_prime = sigma *  nu_prime /  lambda                            &
                 - sigma * nu / lambda ** 2 - mu / lambda ** 2
          ELSE
            phi = prod ** power - ( one / sigma ) ** power
            phi_prime = power * ( prod ** ( power - one ) ) *                  &
                 ( nu_prime / lambda - ( nu / ( lambda ** 2 ) ) )
          END IF
        END IF

!  Compute the Newton correction

        dl_phi = - phi / phi_prime

!  Is this a suitable starting point?

        IF ( error > zero ) THEN

!  Alternatives are Newton corrections to the functions given in the TRR paper

          IF ( printd ) THEN
            IF ( p > two ) THEN

!  Compute psi and its Newton correction

              prod = nu / ( lambda - mu )
              psi = prod ** power - one / ( sigma * omega ) ** power
              psi_prime = power * ( prod ** ( power - one ) *                  &
                  ( nu_prime / ( lambda - mu ) - nu / ( lambda - mu ) ** 2 )   &
                - ( one / ( sigma * omega ) ** ( power-one ) ) *               &
                  ( ( two - p ) * pi_prime / ( sigma * pi ** ( p - one ) ) ) )
              dl_psi = - psi / psi_prime
              WRITE( out, 2010 ) prefix, dl_phi, dl_psi
            ELSE
              WRITE( out, 2020 ) prefix, dl_phi
            END IF
          END IF

!  Compute the Newton update

          lambda = lambda + dl_phi

!  The warm start failed - revert to a cautious starting guess

        ELSE
          lambda = MAX( mu + lambda_start, lambda + dl_phi )
        END IF

!  Choose starting lambda ... a cold start

      ELSE
        it1 = 1
        lambda = mu + lambda_start
      END IF

!  Newton iteration

      DO iter = it1, itmax

!  Transform the bi-diagonal subproblem to upper-traingular form R(lambda)
!  for the current lambda

        CALL L2RT_transform_bidiagonal( n, B_diag, B_offdiag, beta,            &
                                        SQRT( lambda ), R_diag, R_offdiag, F, G)

!  Compute the solution y(lambda) to the bi-diagonal subproblem

        CALL L2RT_backsolve_bidiagonal( n, R_diag, R_offdiag, F, Y, .FALSE. )

!  Compute the residual B y(lambda) - beta e_1

        RES( 1 : n ) = B_diag * Y
        RES( n + 1 ) = zero
        RES( 1 ) = RES( 1 ) - beta
        RES( 2 : n + 1 ) = RES( 2 : n + 1 ) + B_offdiag * Y

!  Compute pi = || y(lambda) ||
!      and nu = sqrt( || B y(lambda) - beta e_1 ||^2 + mu || y(lambda) ||^2 )

        y_norm = TWO_NORM( Y )
        pi = y_norm

        IF ( p > two ) THEN
          nu = SQRT( TWO_NORM( RES ) ** 2 + mu * pi ** 2 )
          omega = pi ** ( p - two )
          error = sigma * omega * ( nu / ( lambda - mu ) ) - one
        ELSE
          IF ( mu > zero ) THEN
            nu = SQRT( TWO_NORM( RES ) ** 2 + mu *  pi ** 2 )
            error = sigma * ( nu / lambda ) - one + mu / lambda
          ELSE
            nu = TWO_NORM( RES )
            error = sigma * ( nu / lambda ) - one
          END IF
        END IF

        IF ( printd ) WRITE( out, 2000 ) prefix
        IF ( printm ) WRITE( out, "( A, I7, ES22.14, 2ES12.4 )" )              &
          prefix, iter, error, lambda, pi

!  Test for convergence

        IF ( ABS( error ) < error_tol ) THEN
          status = 0 ; RETURN
        END IF

!  Test for exceptional convergence ( B y = beta e_1 ). Set lambda to zero

        IF ( error < error_tol ) THEN
          lambda = zero
!         lambda = EPSILON( one ) ** 2

!  Transform the bi-diagonal subproblem to upper-traingular form R(lambda)
!  for the current lambda

          CALL L2RT_transform_bidiagonal( n, B_diag, B_offdiag, beta,          &
                                          zero, R_diag, R_offdiag, F, G )
!                                         SQRT( lambda ), R_diag, R_offdiag,F,G)

!  Compute the solution y(lambda) to the bi-diagonal subproblem

          CALL L2RT_backsolve_bidiagonal( n, R_diag, R_offdiag, F, Y, .FALSE. )

!  Compute the residual B y(lambda) - beta e_1

          RES( 1 : n ) = B_diag * Y
          RES( n + 1 ) = zero
          RES( 1 ) = RES( 1 ) - beta
          RES( 2 : n + 1 ) = RES( 2 : n + 1 ) + B_offdiag * Y

!  Compute pi = || y(lambda) ||

          y_norm = TWO_NORM( Y )
          status = 0 ; RETURN
        END IF

!  Compute the solution R^T(lambda) v = y

        CALL L2RT_backsolve_bidiagonal( n, R_diag, R_offdiag, Y, H, .TRUE. )
        h_norm = TWO_NORM( H )

        IF ( p > two ) THEN

!  Compute the derivatives of pi and nu

          pi_prime = - ( h_norm / y_norm ) * h_norm
          nu_prime = ( lambda - mu ) * ( h_norm / nu ) * h_norm
          prod = omega * ( nu / ( lambda - mu ) )

!  Compute phi and its Newton correction

          phi = prod ** power - ( one / sigma ) ** power
          phi_prime = power * ( prod ** ( power - one ) ) *                    &
            ( nu_prime * omega / ( lambda - mu )                               &
              + ( p - two ) * ( pi ** ( p - three ) ) *                        &
                  pi_prime * nu / ( lambda - mu )                              &
              - ( nu * omega / ( ( lambda - mu ) ** 2 ) ) )
        ELSE

!  Compute the derivatives of pi and nu

          nu_prime = ( lambda - mu ) * ( h_norm / nu ) * h_norm
          prod = nu / lambda

!  Compute phi and its Newton correction

          IF ( mu > 0 ) THEN

             phi = sigma * prod + mu / lambda -  one
             phi_prime = sigma *  nu_prime /  lambda                           &
                  - sigma * nu / lambda ** 2                                   &
                  - mu / lambda ** 2
          ELSE

             phi = prod ** power - ( one / sigma ) ** power
             phi_prime = power * ( prod ** ( power - one ) ) *                 &
                  ( nu_prime / lambda - ( nu / ( lambda ** 2 ) ) )

          END IF

       END IF

!  Compute the Newton correction

        dl_phi = - phi / phi_prime

!  Alternatives are Newton corrections to the functions given in the TRR paper

        IF ( printd ) THEN
          IF ( p > two ) THEN

!  Compute psi and its Newton correction

            prod = nu / ( lambda - mu )
            psi = prod ** power - one / ( sigma * omega ) ** power
            psi_prime = power * ( prod ** ( power - one ) *                    &
                ( nu_prime / ( lambda - mu ) - nu / ( lambda - mu ) ** 2 )     &
              - ( one / ( sigma * omega ) ** ( power-one ) ) *                 &
                ( ( two - p ) * pi_prime / ( sigma * pi ** ( p - one ) ) ) )
            dl_psi = - psi / psi_prime
            WRITE( out, 2010 ) prefix, dl_phi, dl_psi
          ELSE
            WRITE( out, 2020 ) prefix, dl_phi
          END IF
        END IF

!  Compute the Newton-like update

        lambda = lambda + dl_phi
      END DO

      status = 1
      RETURN

!  Non-executable statement

 2000 FORMAT( /, A, '   Iter          phi            lambda       ||y||' )
 2010 FORMAT( A, ' corrections: phi ', ES16.8, ' psi ', ES16.8 )
 2020 FORMAT( A, ' correction: phi ', ES16.8 )

!  End of subroutine L2RT_solve_bidiagonal

      END SUBROUTINE L2RT_solve_bidiagonal

! -----------------------------------------------------------------------------
! =============================================================================
! -----------------------------------------------------------------------------
!              specific interfaces to make calls from C easier
! -----------------------------------------------------------------------------
! =============================================================================
! -----------------------------------------------------------------------------

!-  G A L A H A D -  L 2 R T _ i m p o r t _ c o n t r o l  S U B R O U T I N E

     SUBROUTINE L2RT_import_control( control, data, status )

!  import control parameters prior to solution. Arguments are as follows:

!  control is a derived type whose components are described in the leading
!   comments to L2RT_solve
!
!  data is a scalar variable of type L2RT_full_data_type used for internal data
!
!  status is a scalar variable of type default intege that indicates the
!   success or otherwise of the import. Possible values are:
!
!    1. The import was succesful, and the package is ready for the solve phase

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( L2RT_control_type ), INTENT( INOUT ) :: control
     TYPE ( L2RT_full_data_type ), INTENT( INOUT ) :: data
     INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status

!  copy control to internal data

     data%l2rt_control = control

     status = GALAHAD_ready_to_solve
     RETURN

!  End of subroutine L2RT_import_control

     END SUBROUTINE L2RT_import_control

!-  G A L A H A D -  L 2 R T _ s o l v e _ p r o b l e m  S U B R O U T I N E  -

     SUBROUTINE L2RT_solve_problem( data, status, m, n, power, weight, shift,  &
                                    X, U, V )

!  solve the regularization subproblem. Arguments are as follows:

!  data is a scalar variable of type L2RT_full_data_type used for internal data
!
!  status is a scalar variable of type default intege that indicates the
!   success or otherwise of the solve.
!
!   This must be set to
!      1 on initial entry. Set U (below) to b for this entry
!
!   Possible exit values are:
!      0 the solution has been found
!      2 The user must perform the operation u := u + A v, and re-enter the
!        subroutine. The vectors u and v are available in the arrays U and V
!        (below) respectively, and the result u must overwrite the content of
!        U. No argument except U should be altered before re-entering the
!        subroutine
!      3 The user must perform the operation v := v + A^T u, and re-enter the
!        subroutine. The vectors u and v are available in the arrays U and V
!        (below) respectively, and the result v must overwrite the content of
!        V. No argument except V should be altered before re-entering the
!        subroutine
!      4 The user must reset U (below) to b, and re-eneter the subroutine
!        without changing the other arguments
!     -1 an array allocation has failed
!     -2 an array deallocation has failed
!     -3 m, n and/or radius are not positive
!    -18 the iteration limit has been exceeded
!    -25 status is not between 1 and 5 on entry
!
!  m is a scalar variable of type default intege that holds the number
!   of equations (i.e., rows of A) . m must be positive
!
!  n is a scalar variable of type default intege that holds the number
!   of variables (i.e., columns of A) . n must be positive
!
!  power is a scalar of type default real, that holds the positive value
!   of the regularization power, p
!
!  weight is a scalar of type default real, that holds the positive value
!   of the regularization weight, sigma
!
!  shift is a scalar of type default real, that holds the positive value
!   of the shift, mu
!
!  X is a rank-one array of dimension n and type default real
!   that holds the vector of the primal variables, x.
!   The j-th component of X, j = 1, ... , n, contains (x)_j. X need
!   not be set on entry, but should be preserved between calls.
!
!  U is a rank-one array of dimension m and type default real
!   that must be set appropriately on entry (status = 1, 5) and re-entry
!   (status = 2, 3, 4). See status above.
!
!  V is a rank-one array of dimension n and type default real
!   that must be set appropriately on re-entry
!   (status = 2, 3, 4). See status above.

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( L2RT_full_data_type ), INTENT( INOUT ) :: data
     INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: status
     INTEGER ( KIND = ip_ ), INTENT( IN ) :: m, n
     REAL ( KIND = rp_ ), INTENT( IN ) :: power, weight, shift
     REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( INOUT ) :: X
     REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( INOUT ) :: U
     REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( INOUT ) :: V

     WRITE( data%l2rt_control%out, "( '' )", ADVANCE = 'no')! prevents ifort bug

!  recover data from reverse communication

     data%l2rt_inform%status = status

!  call the solver

     CALL L2RT_solve( m, n, power, weight, shift, X, U, V,                     &
                      data%l2rt_data, data%l2rt_control, data%l2rt_inform )

!  collect data for reverse communication

     status = data%l2rt_inform%status
     RETURN

!  End of subroutine L2RT_solve_problem

     END SUBROUTINE L2RT_solve_problem

!-  G A L A H A D -  L 2 R T _ i n f o r m a t i o n   S U B R O U T I N E  -

     SUBROUTINE L2RT_information( data, inform, status )

!  return solver information during or after solution by L2RT
!  See L2RT_solve for a description of the required arguments

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( L2RT_full_data_type ), INTENT( INOUT ) :: data
     TYPE ( L2RT_inform_type ), INTENT( OUT ) :: inform
     INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status

!  recover inform from internal data

     inform = data%l2rt_inform

!  flag a successful call

     status = GALAHAD_ok
     RETURN

!  end of subroutine L2RT_information

     END SUBROUTINE L2RT_information

!-*-*-*-*-*-  End of G A L A H A D _ L 2 R T  double  M O D U L E  *-*-*-*-*-*-

   END MODULE GALAHAD_L2RT_precision
