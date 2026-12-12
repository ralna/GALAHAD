! THIS VERSION: GALAHAD 5.6 - 2026-12-10 AT 11:11 GMT.

#include "galahad_modules.h"

!-*-*-*-*-*-*-*-*-  G A L A H A D _ L U S O L   M O D U L E  -*-*-*-*-*-*-*-*-

!  (c) 2016 Systems Optimization Laboratory, Stanford, see ./LICENCE for details

!  Principal author of LUSOL: Michael Saunders (Systems Optimization
!  Laboratory, Stanford University), building on the original LUSOL of
!  Philip Gill, Walter Murray, Michael Saunders and Margaret Wright, with
!  later contributions from Ding Ma and others (see the history below).
!  GALAHAD version and interface: Nick Gould

!  History -
!   LUSOL f90 version 20 Jan 2016, distributed at https://github.com/nwh/lusol
!   (file src/lusol.f90, commit e35b66d23729936bd475b31d933feca2b0021a13)
!   GALAHAD version originally released with GALAHAD Version 5.6.
!    December 10th 2026

!  For full documentation, see
!   http://galahad.rl.ac.uk/galahad-www/specs.html

!  The GALAHAD version differs from LUSOL as follows:
!
!  * the source has been restyled to follow GALAHAD conventions, by a script
!    that was checked to leave the compiled code unchanged; integer and real
!    kinds are GALAHAD's, and the module name depends on the precision
!  * the LUSOL arrays luparm and parmlu are hidden; LUSOL is called through
!    the derived types LUSOL_control_type, LUSOL_inform_type and
!    LUSOL_data_type, and the subroutines LUSOL_initialize,
!    LUSOL_read_specfile, LUSOL_factorize, LUSOL_solve, LUSOL_enquire,
!    LUSOL_replace_column and LUSOL_terminate
!  * pivots that lu1fac (or lu8rpc) judges to be singular, but that lie
!    within the computed rank, are treated as zero when solving with the
!    factors (lu6U, lu6Ut), rather than being divided by. What is left of
!    the right-hand side for such a pivot counts towards the residual
!  * lu7rnk returns an error rather than stopping when it detects an
!    internal inconsistency, and lu8rpc then reports inform = 10
!  * the unused subroutine lu1mCP has been removed, and implicit integer to
!    real conversions have been made explicit

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
!  The history of LUSOL's file lusol.f90 follows:
!
!  File:       lusol.f90
!
!  Contains    lu1fac   lu1fad   lu1gau   lu1mar   lu1mRP   lu1mCP   lu1mSP
!  Contains    lu1pen   lu1mxc   lu1mxr   lu1or1   lu1or2   lu1or3   lu1or4
!  Contains    lu1pq1   lu1pq2   lu1pq3   lu1rec   lu1slk
!              lu1ful   lu1DPP   lu1DCP
!  Contains    Hbuild   Hchange  Hdelete  Hdown    Hinsert  Hup
!  Contains    lu6sol   lu6L     lu6Lt    lu6U     Lu6Ut    lu6LD    lu6chk
!  Contains    lu7add   lu7cyc   lu7elm   lu7for   lu7rnk   lu7zap
!  Contains    lu8rpc
!
!  Contains    jdamax
!
!  This file is an f90 version of most parts of the f77 sparse LU package LUSOL
!  (the parts needed by MINOS, SQOPT and SNOPT).  The parts included are
!
!     lusol1.f    Factor a given matrix A from scratch (lu1fac).
!     lusol2.f    Heap-management routines for lu1fac.
!     lusol6a.f   Solve with the current LU factors.
!     lusol7a.f   Utilities for all update routines.
!     lusol8a.f   Replace a column (Bartels-Golub update).
!
!  10 Jan 2010: First f90 version.
!  12 Dec 2011: Had to change ip, iq to p, q to avoid clash with ip, rp.
!  17 Dec 2011: BLAS idamax replaced by private jdamax (taken from
!    sn17util.f90).
!               Note: jdamax( lencol, a(k,k), 1 ) has to become
!                     jdamax( lencol,a(k:m,k),1 )
!  03 Feb 2012: It's ok to have a(k,k) above, but a(k:m) is more illuminating.
!  03 Feb 2012: Bug fixed in lu1DPP and lu1DCP (translation of call daxpy).
!  09 Mar 2013: Begin project for improving efficiency of TRP.
!               Mostly this needs a new version of lu1mxr.
!               Ding Ma and Michael Saunders, Stanford University.
!  03 Apr 2013: New lu1mxr finds max element Amaxr(i) in each modified row i
!               much more efficiently.  Three new local arrays needed:
!               markc(n) and markr(m) in lu1fad, and cols(n) in lu1mxr.
!               This is easy in f90.
!  28 Sep 2015: lu1fad: Change 2 * lenD to 3 * lenD for safety.
!  13 Nov 2015: lu6chk: Remove resetting of Utol1 for TRP
!               to prevent slacks replacing slacks when DUmax is big.
!  12 Dec 2015: lu1slk called before lu1fad to set nslack.
!               lu1fad grabs slacks first during Utri.
!  13 Dec 2015: lu1mxc now handles empty columns correctly.
!  20 Dec 2015: lu1rec returns ilast as output parameter.
!  21 Dec 2015: lu1DCP exits if aijmax <= small.
!  20 Jan 2016: sn28lusol.f90 updated to match sn27lu.f of 21 Dec 2015.
!  25 Jan 2016: Module snConstants replaced by local zero, one, i1.
!  27 Jan 2016: i2 is another local constant.
!               NOTE: Local function jdamax is like a BLAS routine,
!               but no BLAS routines are used in this f90 version of LUSOL.
!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

   MODULE GALAHAD_LUSOL_precision

     USE GALAHAD_KINDS_precision, ONLY: ip_, rp_, long_
     USE GALAHAD_SYMBOLS, ONLY: GALAHAD_ok, GALAHAD_error_allocate,            &
           GALAHAD_error_deallocate, GALAHAD_error_restrictions,               &
           GALAHAD_error_factorization, GALAHAD_error_ill_conditioned,         &
           GALAHAD_error_inertia, GALAHAD_error_call_order,                    &
           GALAHAD_error_real_ws, GALAHAD_error_unknown_storage,               &
           GALAHAD_unavailable_option
     USE GALAHAD_SPACE_precision, ONLY: SPACE_resize_array,                    &
                                        SPACE_dealloc_array
     USE GALAHAD_SPECFILE_precision, ONLY: SPECFILE_item_type,                 &
                                           SPECFILE_read,                      &
                                           SPECFILE_assign_value
     USE GALAHAD_SMT_precision, ONLY: SMT_type, SMT_put, SMT_get
     USE GALAHAD_STRING, ONLY: STRING_get

     IMPLICIT NONE ( TYPE, EXTERNAL )

     PRIVATE
     PUBLIC :: LUSOL_initialize, LUSOL_read_specfile, LUSOL_factorize,         &
               LUSOL_solve, LUSOL_enquire, LUSOL_replace_column,               &
               LUSOL_terminate, SMT_type, SMT_put, SMT_get

     INTRINSIC :: ABS, INT, MAX, MIN, REAL

!----------------------
!   P a r a m e t e r s
!----------------------

     INTEGER ( KIND = ip_ ), PARAMETER :: i1 = 1, i2 = 2
     REAL ( KIND = rp_ ), PARAMETER :: zero = 0.0_rp_, one = 1.0_rp_
     REAL ( KIND = rp_ ), PARAMETER :: two = 2.0_rp_, ten = 10.0_rp_
     REAL ( KIND = rp_ ), PARAMETER :: half = 0.5_rp_
     REAL ( KIND = rp_ ), PARAMETER :: epsmch = EPSILON( one )

!  the lengths of LUSOL's parameter arrays luparm and parmlu

     INTEGER ( KIND = ip_ ), PARAMETER :: lparm = 30

!  LUSOL's print levels: errors only, statistics, and debug output

     INTEGER ( KIND = ip_ ), PARAMETER :: lusol_print_none = - 1
     INTEGER ( KIND = ip_ ), PARAMETER :: lusol_print_errors = 0
     INTEGER ( KIND = ip_ ), PARAMETER :: lusol_print_statistics = 10
     INTEGER ( KIND = ip_ ), PARAMETER :: lusol_print_debug = 50

!  LUSOL's return codes from lu1fac, lu6sol and lu8rpc

     INTEGER ( KIND = ip_ ), PARAMETER :: lusol_rank_decreased = - 1
     INTEGER ( KIND = ip_ ), PARAMETER :: lusol_ok = 0
     INTEGER ( KIND = ip_ ), PARAMETER :: lusol_singular = 1
     INTEGER ( KIND = ip_ ), PARAMETER :: lusol_unstable = 2
     INTEGER ( KIND = ip_ ), PARAMETER :: lusol_out_of_range = 3
     INTEGER ( KIND = ip_ ), PARAMETER :: lusol_duplicates = 4
     INTEGER ( KIND = ip_ ), PARAMETER :: lusol_insufficient_space = 7
     INTEGER ( KIND = ip_ ), PARAMETER :: lusol_fatal = 8
     INTEGER ( KIND = ip_ ), PARAMETER :: lusol_not_definite = 9
     INTEGER ( KIND = ip_ ), PARAMETER :: lusol_fatal_other = 10

!  lu6sol modes: solve A w = v and A^T v = w

     INTEGER ( KIND = ip_ ), PARAMETER :: lusol_solve_a = 5
     INTEGER ( KIND = ip_ ), PARAMETER :: lusol_solve_at = 6

!-------------------------------------------------
!  D e r i v e d   t y p e   d e f i n i t i o n s
!-------------------------------------------------

!  - - - - - - - - - - - - - - - - - - - - - - -
!   control derived type with component defaults
!  - - - - - - - - - - - - - - - - - - - - - - -

     TYPE, PUBLIC :: LUSOL_control_type

!  unit for error messages

       INTEGER ( KIND = ip_ ) :: error = 6

!  unit for monitor output

       INTEGER ( KIND = ip_ ) :: out = 6

!  controls level of diagnostic output: <= 0 gives no output, 1 gives
!  LUSOL's error messages, 2 adds statistics about the factors, and >= 3
!  adds debug output for each elimination step

       INTEGER ( KIND = ip_ ) :: print_level = 0

!  the pivoting strategy used: 1 = threshold partial pivoting (TPP),
!  2 = threshold rook pivoting (TRP), 3 = threshold complete pivoting (TCP),
!  4 = threshold symmetric pivoting (TSP, for symmetric matrices that are
!  definite or quasi-definite). TRP and TCP are more expensive than TPP,
!  but more stable and better at revealing rank. Any other value gives TPP

       INTEGER ( KIND = ip_ ) :: pivot_control = 1

!  the maximum number of columns searched in the Markowitz-type search for
!  each pivot (for some of the factorization, max_col - 1 rows are also
!  searched)

       INTEGER ( KIND = ip_ ) :: max_col = 5

!  the arrays that hold the factors initially have length at least
!  initial_fill_in_factor times the number of entries in A (and at least
!  10 times the number of rows and of columns)

       INTEGER ( KIND = ip_ ) :: initial_fill_in_factor = 2

!  the minimum length of the arrays that hold the factors

       INTEGER ( KIND = ip_ ) :: min_factor_size = 10000

!  the maximum length of the arrays that hold the factors

       INTEGER ( KIND = ip_ ) :: max_factor_size = HUGE( 1_ip_ )

!  the factor by which the arrays that hold the factors are increased if
!  they turn out to be too small (they are increased to at least the
!  length recommended by LUSOL)

       REAL ( KIND = rp_ ) :: array_increase_factor = two

!  the largest multiplier (entry of L) allowed during the factorization.
!  Typical values are 10.0 or 100.0 for TPP, 4.0 or 10.0 for TRP, 5.0 or
!  10.0 for TCP and 4.0 or 10.0 for TSP. Values less than 10.0 may be
!  needed to obtain a reliable rank-revealing factorization, but values
!  less than 25.0 may be expensive with TRP and TCP on badly scaled data

       REAL ( KIND = rp_ ) :: l_tol1 = ten

!  the largest multiplier allowed when a column is replaced

       REAL ( KIND = rp_ ) :: l_tol2 = ten

!  entries of A, and of the matrices that arise during the factorization,
!  of absolute value at most small are treated as zero

       REAL ( KIND = rp_ ) :: small = epsmch ** 0.8_rp_

!  a diagonal of U of absolute value at most u_tol1 is flagged as singular

       REAL ( KIND = rp_ ) :: u_tol1 = epsmch ** 0.67_rp_

!  a diagonal of U of absolute value at most u_tol2 times the largest entry
!  in its column of U is flagged as singular. With TRP, a diagonal is also
!  flagged if it is at most u_tol2 times the largest diagonal of U

       REAL ( KIND = rp_ ) :: u_tol2 = epsmch ** 0.67_rp_

!  the row and column lists are compressed when their length exceeds
!  u_space times the length of either list after the previous compression

       REAL ( KIND = rp_ ) :: u_space = 3.0_rp_

!  the density at which the Markowitz strategy searches max_col columns
!  and no rows

       REAL ( KIND = rp_ ) :: dens1 = 0.3_rp_

!  the density at which the Markowitz strategy searches only one column,
!  or, if there is enough storage, at which the remaining rows and columns
!  are factorized by dense code

       REAL ( KIND = rp_ ) :: dens2 = 0.5_rp_

!  a system is judged to be incompatible if the residual after a solve
!  exceeds incompatibility_tolerance times ( ||b||_1 + amax ||x||_1 ),
!  where amax is the largest entry of A in absolute value

       REAL ( KIND = rp_ ) :: incompatibility_tolerance = epsmch ** half

!  if keep_lu is .FALSE., only the permutations and the diagonals of U are
!  kept, and the factors cannot be used to solve systems

       LOGICAL :: keep_lu = .TRUE.

!  if space_critical is .TRUE., every effort will be made to use as little
!  space as possible. This may result in longer computation time

       LOGICAL :: space_critical = .FALSE.

!  if deallocate_error_fatal is .TRUE., any array deallocation error
!  will terminate execution. Otherwise, computation will continue

       LOGICAL :: deallocate_error_fatal = .FALSE.

!  all output lines will be prefixed by prefix(2:LEN(TRIM(prefix))-1)
!  where prefix contains the required string enclosed in quotes,
!  e.g. "string" or 'string'

       CHARACTER ( LEN = 30 ) :: prefix = '""                            '
     END TYPE LUSOL_control_type

!  - - - - - - - - - - - - - - - - - - - - - - - -
!   inform derived type with component defaults
!  - - - - - - - - - - - - - - - - - - - - - - - -

     TYPE, PUBLIC :: LUSOL_inform_type

!  return status. See LUSOL_factorize for details

       INTEGER ( KIND = ip_ ) :: status = GALAHAD_ok

!  the status of the last attempted allocation/deallocation

       INTEGER ( KIND = ip_ ) :: alloc_status = 0

!  the name of the array for which an allocation/deallocation error
!  occurred

       CHARACTER ( LEN = 80 ) :: bad_alloc = REPEAT( ' ', 80 )

!  the return code from the last call to a LUSOL routine (lu1fac, lu6sol
!  or lu8rpc), see the documentation for details

       INTEGER ( KIND = ip_ ) :: lusol_info = 0

!  the number of duplicate entries in A (these are summed)

       INTEGER ( KIND = ip_ ) :: duplicates = 0

!  the number of entries of A with row or column indices out of range
!  (these are ignored)

       INTEGER ( KIND = ip_ ) :: out_of_range = 0

!  the estimated rank of A, that is n minus the number of columns flagged
!  as singular

       INTEGER ( KIND = ip_ ) :: rank = - 1

!  the number of columns flagged as singular

       INTEGER ( KIND = ip_ ) :: nsing = 0

!  the index of the last column flagged as singular (0 if there is none)

       INTEGER ( KIND = ip_ ) :: jsing = 0

!  the minimum length of the arrays that hold the factors recommended by
!  LUSOL

       INTEGER ( KIND = ip_ ) :: minlen = 0

!  the number of nonempty rows of U

       INTEGER ( KIND = ip_ ) :: nrank = 0

!  the number of entries in L

       INTEGER ( KIND = ip_ ) :: lenl = 0

!  the number of entries in U

       INTEGER ( KIND = ip_ ) :: lenu = 0

!  the number of compressions of the data structures that hold the factors

       INTEGER ( KIND = ip_ ) :: compressions = 0

!  the number of columns replaced since the last factorization

       INTEGER ( KIND = ip_ ) :: n_updates = 0

!  the length of the arrays that hold the factors

       INTEGER ( KIND = ip_ ) :: factor_size = 0

!  the largest entry of A in absolute value

       REAL ( KIND = rp_ ) :: amax = zero

!  the largest multiplier (entry of L) in absolute value

       REAL ( KIND = rp_ ) :: lmax = zero

!  the largest entry of U in absolute value

       REAL ( KIND = rp_ ) :: umax = zero

!  the largest diagonal of U in absolute value

       REAL ( KIND = rp_ ) :: dumax = zero

!  the smallest nonzero diagonal of U in absolute value

       REAL ( KIND = rp_ ) :: dumin = zero

!  the largest entry generated at any stage of the factorization in
!  absolute value (TRP, TCP and TSP only)

       REAL ( KIND = rp_ ) :: akmax = zero

!  the growth factor, umax / amax for TPP, and akmax / amax otherwise

       REAL ( KIND = rp_ ) :: growth = zero

!  the residual (the sum of the absolute values of the components of the
!  right-hand side that could not be satisfied) after the last solve.
!  It is only nonzero if A is singular, and the system is judged to be
!  incompatible if it exceeds control%incompatibility_tolerance times
!  ( ||b||_1 + amax ||x||_1 )

       REAL ( KIND = rp_ ) :: resid = zero
     END TYPE LUSOL_inform_type

!  - - - - - - - - - -
!   data derived type
!  - - - - - - - - - -

     TYPE, PUBLIC :: LUSOL_data_type
       PRIVATE

!  the dimensions of A

       INTEGER ( KIND = ip_ ) :: m = 0
       INTEGER ( KIND = ip_ ) :: n = 0

!  the length of the arrays a, indc and indr that hold the factors

       INTEGER ( KIND = ip_ ) :: lena = 0

!  are the factors available, and have they been kept?

       LOGICAL :: factorized = .FALSE.
       LOGICAL :: keep_lu = .TRUE.

!  LUSOL's integer and real parameters

       INTEGER ( KIND = ip_ ), DIMENSION( lparm ) :: luparm = 0
       REAL ( KIND = rp_ ), DIMENSION( lparm ) :: parmlu = zero

!  the factors and associated data (see lu1fac)

       INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: indc, indr
       INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: p, q
       INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: lenc, lenr
       INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: locc, locr
       REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: a

!  w(j) <= 0 if column j has been flagged as singular

       REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: w

!  workspace

       INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: iploc, iqloc
       INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: ipinv, iqinv
       INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: ptr
       REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: v, x
     END TYPE LUSOL_data_type

   CONTAINS

!-*-*-*-*-*-  L U S O L _ I N I T I A L I Z E   S U B R O U T I N E  *-*-*-*-*-*

     SUBROUTINE LUSOL_initialize( data, control, inform )

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Default control data for LUSOL

!  Arguments:

!   data     private internal data
!   control  a structure containing control information. See preamble
!   inform   a structure containing output information. See preamble

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Dummy arguments

     TYPE ( LUSOL_data_type ), INTENT( INOUT ) :: data
     TYPE ( LUSOL_control_type ), INTENT( OUT ) :: control
     TYPE ( LUSOL_inform_type ), INTENT( OUT ) :: inform

     data%factorized = .FALSE.
     inform%status = GALAHAD_ok
     RETURN

!  End of subroutine LUSOL_initialize

     END SUBROUTINE LUSOL_initialize

!-*-*-*-*  L U S O L _ R E A D _ S P E C F I L E   S U B R O U T I N E  *-*-*-*-

     SUBROUTINE LUSOL_read_specfile( control, device, alt_specname )

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Reads the content of a specification file, and performs the assignment of
!  values associated with given keywords to the corresponding control parameters

!  The default values as given by LUSOL_initialize could (roughly)
!  have been set as:

! BEGIN LUSOL SPECIFICATIONS (DEFAULT)
!  error-printout-device                             6
!  printout-device                                   6
!  print-level                                       0
!  pivot-control                                     1
!  pivot-search-limit                                5
!  initial-fill-in-factor                            2
!  minimum-factor-size                               10000
!  maximum-factor-size                               2147483647
!  array-increase-factor                             2.0
!  maximum-multiplier-in-factorization               10.0
!  maximum-multiplier-in-update                      10.0
!  zero-tolerance                                    3.0D-13
!  absolute-singularity-tolerance                    3.7D-11
!  relative-singularity-tolerance                    3.7D-11
!  compression-space-factor                          3.0
!  column-search-density                             0.3
!  dense-switch-density                              0.5
!  relative-incompatibility-tolerance                1.5D-8
!  keep-factors                                      YES
!  space-critical                                    NO
!  deallocate-error-fatal                            NO
!  output-line-prefix                                ""
! END LUSOL SPECIFICATIONS

!  Arguments:

!   control  a structure containing control information. See preamble
!   device   the unit number of the specification file
!   alt_specname  an alternative name for the specification section

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Dummy arguments

     TYPE ( LUSOL_control_type ), INTENT( INOUT ) :: control
     INTEGER ( KIND = ip_ ), INTENT( IN ) :: device
     CHARACTER( LEN = * ), OPTIONAL :: alt_specname

!  Local variables

     INTEGER ( KIND = ip_ ), PARAMETER :: error = 1
     INTEGER ( KIND = ip_ ), PARAMETER :: out = error + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: print_level = out + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: pivot_control = print_level + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: max_col = pivot_control + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: initial_fill_in_factor = max_col + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: min_factor_size                      &
                                            = initial_fill_in_factor + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: max_factor_size = min_factor_size + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: array_increase_factor                &
                                            = max_factor_size + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: l_tol1 = array_increase_factor + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: l_tol2 = l_tol1 + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: small = l_tol2 + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: u_tol1 = small + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: u_tol2 = u_tol1 + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: u_space = u_tol2 + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: dens1 = u_space + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: dens2 = dens1 + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: incompatibility_tolerance            &
                                            = dens2 + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: keep_lu                              &
                                            = incompatibility_tolerance + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: space_critical = keep_lu + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: deallocate_error_fatal               &
                                            = space_critical + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: prefix = deallocate_error_fatal + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: lspec = prefix
     CHARACTER( LEN = 5 ), PARAMETER :: specname = 'LUSOL'
     TYPE ( SPECFILE_item_type ), DIMENSION( lspec ) :: spec

!  define the keywords

     spec%keyword = ''

!  integer key-words

     spec( error )%keyword = 'error-printout-device'
     spec( out )%keyword = 'printout-device'
     spec( print_level )%keyword = 'print-level'
     spec( pivot_control )%keyword = 'pivot-control'
     spec( max_col )%keyword = 'pivot-search-limit'
     spec( initial_fill_in_factor )%keyword = 'initial-fill-in-factor'
     spec( min_factor_size )%keyword = 'minimum-factor-size'
     spec( max_factor_size )%keyword = 'maximum-factor-size'

!  real key-words

     spec( array_increase_factor )%keyword = 'array-increase-factor'
     spec( l_tol1 )%keyword = 'maximum-multiplier-in-factorization'
     spec( l_tol2 )%keyword = 'maximum-multiplier-in-update'
     spec( small )%keyword = 'zero-tolerance'
     spec( u_tol1 )%keyword = 'absolute-singularity-tolerance'
     spec( u_tol2 )%keyword = 'relative-singularity-tolerance'
     spec( u_space )%keyword = 'compression-space-factor'
     spec( dens1 )%keyword = 'column-search-density'
     spec( dens2 )%keyword = 'dense-switch-density'
     spec( incompatibility_tolerance )%keyword                                 &
       = 'relative-incompatibility-tolerance'

!  logical key-words

     spec( keep_lu )%keyword = 'keep-factors'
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

     CALL SPECFILE_assign_value( spec( error ), control%error,                 &
                                 control%error )
     CALL SPECFILE_assign_value( spec( out ), control%out,                     &
                                 control%error )
     CALL SPECFILE_assign_value( spec( print_level ), control%print_level,     &
                                 control%error )
     CALL SPECFILE_assign_value( spec( pivot_control ),                        &
                                 control%pivot_control,                        &
                                 control%error )
     CALL SPECFILE_assign_value( spec( max_col ), control%max_col,             &
                                 control%error )
     CALL SPECFILE_assign_value( spec( initial_fill_in_factor ),               &
                                 control%initial_fill_in_factor,               &
                                 control%error )
     CALL SPECFILE_assign_value( spec( min_factor_size ),                      &
                                 control%min_factor_size,                      &
                                 control%error )
     CALL SPECFILE_assign_value( spec( max_factor_size ),                      &
                                 control%max_factor_size,                      &
                                 control%error )

!  set real values

     CALL SPECFILE_assign_value( spec( array_increase_factor ),                &
                                 control%array_increase_factor,                &
                                 control%error )
     CALL SPECFILE_assign_value( spec( l_tol1 ), control%l_tol1,               &
                                 control%error )
     CALL SPECFILE_assign_value( spec( l_tol2 ), control%l_tol2,               &
                                 control%error )
     CALL SPECFILE_assign_value( spec( small ), control%small,                 &
                                 control%error )
     CALL SPECFILE_assign_value( spec( u_tol1 ), control%u_tol1,               &
                                 control%error )
     CALL SPECFILE_assign_value( spec( u_tol2 ), control%u_tol2,               &
                                 control%error )
     CALL SPECFILE_assign_value( spec( u_space ), control%u_space,             &
                                 control%error )
     CALL SPECFILE_assign_value( spec( dens1 ), control%dens1,                 &
                                 control%error )
     CALL SPECFILE_assign_value( spec( dens2 ), control%dens2,                 &
                                 control%error )
     CALL SPECFILE_assign_value( spec( incompatibility_tolerance ),            &
                                 control%incompatibility_tolerance,            &
                                 control%error )

!  set logical values

     CALL SPECFILE_assign_value( spec( keep_lu ), control%keep_lu,             &
                                 control%error )
     CALL SPECFILE_assign_value( spec( space_critical ),                       &
                                 control%space_critical,                       &
                                 control%error )
     CALL SPECFILE_assign_value( spec( deallocate_error_fatal ),               &
                                 control%deallocate_error_fatal,               &
                                 control%error )

!  set character values

     CALL SPECFILE_assign_value( spec( prefix ), control%prefix,               &
                                 control%error )
     RETURN

!  End of subroutine LUSOL_read_specfile

     END SUBROUTINE LUSOL_read_specfile

!-*-*-*-*-*-*  L U S O L _ F A C T O R I Z E   S U B R O U T I N E  *-*-*-*-*-*-

     SUBROUTINE LUSOL_factorize( matrix, data, control, inform )

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Factorize the m by n matrix A as P L P^T P U Q, where P and Q are
!  permutation matrices, P L P^T is unit lower triangular and P U Q is upper
!  trapezoidal. Duplicate entries in A are summed, and entries with row or
!  column indices out of range are ignored

!  Arguments:

!   matrix   the matrix A, stored in one of the schemes COORDINATE,
!            SPARSE_BY_ROWS or DENSE (by rows)
!   data     private internal data
!   control  a structure containing control information. See preamble
!   inform   a structure containing output information. See preamble.
!            On exit, inform%status has one of the values
!
!       0  the factorization succeeded. The matrix may be singular;
!          inform%rank gives its estimated rank
!      -1  an allocation error occurred; inform%alloc_status and
!          inform%bad_alloc give details
!      -3  m < 1, n < 1 or ne < 0
!     -10  LUSOL reported a fatal error; inform%lusol_info gives details
!     -20  threshold symmetric pivoting found no acceptable diagonal pivot;
!          A is not sufficiently definite or quasi-definite
!     -29  threshold diagonal pivoting (pivot_control = 5) was requested;
!          it is not available
!     -33  the arrays that hold the factors would have to be longer than
!          control%max_factor_size
!     -90  the storage scheme for A is not recognised

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Dummy arguments

     TYPE ( SMT_type ), INTENT( IN ) :: matrix
     TYPE ( LUSOL_data_type ), INTENT( INOUT ) :: data
     TYPE ( LUSOL_control_type ), INTENT( IN ) :: control
     TYPE ( LUSOL_inform_type ), INTENT( INOUT ) :: inform

!  Local variables

     INTEGER ( KIND = ip_ ) :: m, n, ne, nelem, info
     INTEGER ( KIND = long_ ) :: lena, lena_max
     CHARACTER ( LEN = 80 ) :: array_name

!  prefix for all output

     CHARACTER ( LEN = LEN( TRIM( control%prefix ) ) - 2 ) :: prefix
     IF ( LEN( TRIM( control%prefix ) ) > 2 )                                  &
       prefix = control%prefix( 2 : LEN( TRIM( control%prefix ) ) - 1 )

     data%factorized = .FALSE.
     inform%lusol_info = 0
     inform%duplicates = 0
     inform%out_of_range = 0
     inform%rank = - 1

!  check the input data

     m = matrix%m ; n = matrix%n
     IF ( m < 1 .OR. n < 1 ) THEN
       inform%status = GALAHAD_error_restrictions ; GO TO 900
     END IF
     SELECT CASE ( STRING_get( matrix%type ) )
     CASE ( 'COORDINATE' )
       ne = matrix%ne
     CASE ( 'SPARSE_BY_ROWS' )
       ne = matrix%PTR( m + 1 ) - 1
     CASE ( 'DENSE' )
       ne = m * n
     CASE DEFAULT
       inform%status = GALAHAD_error_unknown_storage ; GO TO 900
     END SELECT
     IF ( ne < 0 ) THEN
       inform%status = GALAHAD_error_restrictions ; GO TO 900
     END IF
     IF ( control%pivot_control == 5 ) THEN
       inform%status = GALAHAD_unavailable_option ; GO TO 900
     END IF
     data%m = m ; data%n = n

!  set LUSOL's parameters from the controls

     CALL LUSOL_control_to_luparm( control, data%luparm, data%parmlu )
     data%keep_lu = control%keep_lu

!  allocate workspace

     array_name = 'lusol: data%p'
     CALL SPACE_resize_array( m, data%p, inform%status, inform%alloc_status,   &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            array_name = array_name, bad_alloc = inform%bad_alloc,             &
            out = control%error )
     IF ( inform%status /= GALAHAD_ok ) GO TO 900

     array_name = 'lusol: data%q'
     CALL SPACE_resize_array( n, data%q, inform%status, inform%alloc_status,   &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            array_name = array_name, bad_alloc = inform%bad_alloc,             &
            out = control%error )
     IF ( inform%status /= GALAHAD_ok ) GO TO 900

     array_name = 'lusol: data%lenc'
     CALL SPACE_resize_array( n, data%lenc, inform%status,                     &
            inform%alloc_status,                                               &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            array_name = array_name, bad_alloc = inform%bad_alloc,             &
            out = control%error )
     IF ( inform%status /= GALAHAD_ok ) GO TO 900

     array_name = 'lusol: data%lenr'
     CALL SPACE_resize_array( m, data%lenr, inform%status,                     &
            inform%alloc_status,                                               &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            array_name = array_name, bad_alloc = inform%bad_alloc,             &
            out = control%error )
     IF ( inform%status /= GALAHAD_ok ) GO TO 900

     array_name = 'lusol: data%locc'
     CALL SPACE_resize_array( n, data%locc, inform%status,                     &
            inform%alloc_status,                                               &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            array_name = array_name, bad_alloc = inform%bad_alloc,             &
            out = control%error )
     IF ( inform%status /= GALAHAD_ok ) GO TO 900

     array_name = 'lusol: data%locr'
     CALL SPACE_resize_array( m, data%locr, inform%status,                     &
            inform%alloc_status,                                               &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            array_name = array_name, bad_alloc = inform%bad_alloc,             &
            out = control%error )
     IF ( inform%status /= GALAHAD_ok ) GO TO 900

     array_name = 'lusol: data%iploc'
     CALL SPACE_resize_array( n, data%iploc, inform%status,                    &
            inform%alloc_status,                                               &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            array_name = array_name, bad_alloc = inform%bad_alloc,             &
            out = control%error )
     IF ( inform%status /= GALAHAD_ok ) GO TO 900

     array_name = 'lusol: data%iqloc'
     CALL SPACE_resize_array( m, data%iqloc, inform%status,                    &
            inform%alloc_status,                                               &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            array_name = array_name, bad_alloc = inform%bad_alloc,             &
            out = control%error )
     IF ( inform%status /= GALAHAD_ok ) GO TO 900

     array_name = 'lusol: data%ipinv'
     CALL SPACE_resize_array( m, data%ipinv, inform%status,                    &
            inform%alloc_status,                                               &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            array_name = array_name, bad_alloc = inform%bad_alloc,             &
            out = control%error )
     IF ( inform%status /= GALAHAD_ok ) GO TO 900

     array_name = 'lusol: data%iqinv'
     CALL SPACE_resize_array( n, data%iqinv, inform%status,                    &
            inform%alloc_status,                                               &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            array_name = array_name, bad_alloc = inform%bad_alloc,             &
            out = control%error )
     IF ( inform%status /= GALAHAD_ok ) GO TO 900

     array_name = 'lusol: data%ptr'
     CALL SPACE_resize_array( m + 1, data%ptr, inform%status,                  &
            inform%alloc_status,                                               &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            array_name = array_name, bad_alloc = inform%bad_alloc,             &
            out = control%error )
     IF ( inform%status /= GALAHAD_ok ) GO TO 900

     array_name = 'lusol: data%w'
     CALL SPACE_resize_array( n, data%w, inform%status, inform%alloc_status,   &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            array_name = array_name, bad_alloc = inform%bad_alloc,             &
            out = control%error )
     IF ( inform%status /= GALAHAD_ok ) GO TO 900

     array_name = 'lusol: data%v'
     CALL SPACE_resize_array( m, data%v, inform%status, inform%alloc_status,   &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            array_name = array_name, bad_alloc = inform%bad_alloc,             &
            out = control%error )
     IF ( inform%status /= GALAHAD_ok ) GO TO 900

     array_name = 'lusol: data%x'
     CALL SPACE_resize_array( n, data%x, inform%status, inform%alloc_status,   &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            array_name = array_name, bad_alloc = inform%bad_alloc,             &
            out = control%error )
     IF ( inform%status /= GALAHAD_ok ) GO TO 900

!  the length of the arrays that hold the factors. LUSOL recommends
!  lena > max( 2 nelem, 10 m, 10 n, 10000 )

     lena_max = INT( control%max_factor_size, long_ )
     lena = MAX( INT( control%initial_fill_in_factor, long_ )                  &
                   * INT( ne, long_ ),                                         &
                 10_long_ * INT( m, long_ ), 10_long_ * INT( n, long_ ),       &
                 INT( control%min_factor_size, long_ ),                        &
                 INT( ne, long_ ) + 2_long_ * ( INT( m, long_ )                &
                   + INT( n, long_ ) ) )
     lena = MIN( lena, lena_max )
     IF ( .NOT. control%space_critical )                                       &
       lena = MAX( lena, INT( data%lena, long_ ) )

!  the arrays must be long enough to hold the entries of A

     IF ( INT( ne, long_ ) >= lena ) THEN
       inform%status = GALAHAD_error_real_ws ; GO TO 900
     END IF

!  factorize, increasing the size of the arrays if necessary

     DO
       IF ( lena /= INT( data%lena, long_ ) .OR. .NOT. ALLOCATED( data%a ) )   &
           THEN
         data%lena = INT( lena, ip_ )
         array_name = 'lusol: data%a'
         CALL SPACE_resize_array( data%lena, data%a, inform%status,            &
                inform%alloc_status,                                           &
                deallocate_error_fatal = control%deallocate_error_fatal,       &
                exact_size = .TRUE.,                                           &
                array_name = array_name, bad_alloc = inform%bad_alloc,         &
                out = control%error )
         IF ( inform%status /= GALAHAD_ok ) GO TO 900

         array_name = 'lusol: data%indc'
         CALL SPACE_resize_array( data%lena, data%indc, inform%status,         &
                inform%alloc_status,                                           &
                deallocate_error_fatal = control%deallocate_error_fatal,       &
                exact_size = .TRUE.,                                           &
                array_name = array_name, bad_alloc = inform%bad_alloc,         &
                out = control%error )
         IF ( inform%status /= GALAHAD_ok ) GO TO 900

         array_name = 'lusol: data%indr'
         CALL SPACE_resize_array( data%lena, data%indr, inform%status,         &
                inform%alloc_status,                                           &
                deallocate_error_fatal = control%deallocate_error_fatal,       &
                exact_size = .TRUE.,                                           &
                array_name = array_name, bad_alloc = inform%bad_alloc,         &
                out = control%error )
         IF ( inform%status /= GALAHAD_ok ) GO TO 900
       END IF

!  copy the matrix into the arrays a, indc and indr (lu1fac overwrites them)

       CALL LUSOL_load( matrix, data, nelem, inform )
       data%w( : n ) = zero
       CALL lu1fac( m, n, nelem, data%lena, data%luparm, data%parmlu,          &
                    data%a, data%indc, data%indr, data%p, data%q, data%lenc,   &
                    data%lenr, data%locc, data%locr, data%iploc, data%iqloc,   &
                    data%ipinv, data%iqinv, data%w, info )
       IF ( info /= lusol_insufficient_space ) EXIT

!  the arrays are too small. Increase their length to at least the minimum
!  length luparm(13) recommended by LUSOL

       IF ( lena >= lena_max ) THEN
         inform%lusol_info = info
         inform%status = GALAHAD_error_real_ws ; GO TO 900
       END IF
       lena = MAX( INT( data%luparm( 13 ), long_ ),                            &
                   INT( control%array_increase_factor                          &
                          * REAL( lena, KIND = rp_ ), long_ ),                 &
                   lena + 1_long_ )
       lena = MIN( lena, lena_max )
       IF ( control%print_level > 1 .AND. control%out > 0 )                    &
         WRITE( control%out, "( A, ' LUSOL arrays increased to length ',       &
        &  I0 )" ) prefix, lena
     END DO

!  record the results

     CALL LUSOL_luparm_to_inform( data%luparm, data%parmlu, inform )
     inform%lusol_info = info
     inform%factor_size = data%lena
     SELECT CASE ( info )

!  success, possibly with a singular matrix

     CASE ( lusol_ok, lusol_singular )
       inform%status = GALAHAD_ok
       inform%rank = n - inform%nsing
       data%factorized = .TRUE.

!  indices out of range or duplicated (this should not happen, as the
!  matrix has been checked by LUSOL_load)

     CASE ( lusol_out_of_range, lusol_duplicates )
       inform%status = GALAHAD_error_restrictions

!  threshold symmetric pivoting failed

     CASE ( lusol_not_definite )
       inform%status = GALAHAD_error_inertia

!  other failures

     CASE DEFAULT
       inform%status = GALAHAD_error_factorization
     END SELECT

 900 CONTINUE
     IF ( inform%status /= GALAHAD_ok .AND. control%print_level > 0 .AND.      &
          control%error > 0 ) WRITE( control%error,                            &
         "( A, ' LUSOL_factorize: error exit, status = ', I0,                  &
        &   ', LUSOL info = ', I0 )" ) prefix, inform%status, inform%lusol_info
     RETURN

!  End of subroutine LUSOL_factorize

     END SUBROUTINE LUSOL_factorize

!-*-*-*-*-*-*-*-*-  L U S O L _ L O A D   S U B R O U T I N E  *-*-*-*-*-*-*-*-*

     SUBROUTINE LUSOL_load( matrix, data, nelem, inform )

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Copy the entries of A into the arrays a, indc and indr (as required by
!  lu1fac), summing duplicates and ignoring out-of-range entries

!  Arguments:

!   matrix   the matrix A
!   data     private internal data
!   nelem    the number of entries copied
!   inform   a structure containing output information. See preamble

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Dummy arguments

     TYPE ( SMT_type ), INTENT( IN ) :: matrix
     TYPE ( LUSOL_data_type ), INTENT( INOUT ) :: data
     INTEGER ( KIND = ip_ ), INTENT( OUT ) :: nelem
     TYPE ( LUSOL_inform_type ), INTENT( INOUT ) :: inform

!  Local variables

     INTEGER ( KIND = ip_ ) :: i, j, k, l, m, n, row_start, next

     m = data%m ; n = data%n
     inform%out_of_range = 0
     inform%duplicates = 0

!  count the entries in each row i, and store the count in ptr(i+1)

     data%ptr( : m + 1 ) = 0
     SELECT CASE ( STRING_get( matrix%type ) )
     CASE ( 'COORDINATE' )
       DO l = 1, matrix%ne
         i = matrix%row( l ) ; j = matrix%col( l )
         IF ( i >= 1 .AND. i <= m .AND. j >= 1 .AND. j <= n ) THEN
           data%ptr( i + 1 ) = data%ptr( i + 1 ) + 1
         ELSE
           inform%out_of_range = inform%out_of_range + 1
         END IF
       END DO
     CASE ( 'SPARSE_BY_ROWS' )
       DO i = 1, m
         DO l = matrix%ptr( i ), matrix%ptr( i + 1 ) - 1
           j = matrix%col( l )
           IF ( j >= 1 .AND. j <= n ) THEN
             data%ptr( i + 1 ) = data%ptr( i + 1 ) + 1
           ELSE
             inform%out_of_range = inform%out_of_range + 1
           END IF
         END DO
       END DO
     CASE ( 'DENSE' )
       data%ptr( 2 : m + 1 ) = n
     END SELECT

!  set ptr(i) to the position of the first entry in row i

     data%ptr( 1 ) = 1
     DO i = 1, m
       data%ptr( i + 1 ) = data%ptr( i + 1 ) + data%ptr( i )
     END DO

!  copy the entries row by row; on exit, ptr(i) is the position of the
!  first entry in row i+1

     SELECT CASE ( STRING_get( matrix%type ) )
     CASE ( 'COORDINATE' )
       DO l = 1, matrix%ne
         i = matrix%row( l ) ; j = matrix%col( l )
         IF ( i >= 1 .AND. i <= m .AND. j >= 1 .AND. j <= n ) THEN
           k = data%ptr( i )
           data%indr( k ) = j
           data%a( k ) = matrix%val( l )
           data%ptr( i ) = k + 1
         END IF
       END DO
     CASE ( 'SPARSE_BY_ROWS' )
       DO i = 1, m
         DO l = matrix%ptr( i ), matrix%ptr( i + 1 ) - 1
           j = matrix%col( l )
           IF ( j >= 1 .AND. j <= n ) THEN
             k = data%ptr( i )
             data%indr( k ) = j
             data%a( k ) = matrix%val( l )
             data%ptr( i ) = k + 1
           END IF
         END DO
       END DO
     CASE ( 'DENSE' )
       l = 0
       DO i = 1, m
         DO j = 1, n
           l = l + 1
           data%indr( l ) = j
           data%a( l ) = matrix%val( l )
         END DO
         data%ptr( i ) = l + 1
       END DO
     END SELECT

!  remove duplicates, by adding them to the first entry in the same
!  position. iqinv(j) holds the position of the latest entry in column j

     data%iqinv( : n ) = 0
     nelem = 0 ; next = 1
     DO i = 1, m
       row_start = nelem + 1
       DO k = next, data%ptr( i ) - 1
         j = data%indr( k )
         l = data%iqinv( j )
         IF ( l >= row_start ) THEN
           data%a( l ) = data%a( l ) + data%a( k )
           inform%duplicates = inform%duplicates + 1
         ELSE
           nelem = nelem + 1
           data%a( nelem ) = data%a( k )
           data%indr( nelem ) = j
           data%indc( nelem ) = i
           data%iqinv( j ) = nelem
         END IF
       END DO
       next = data%ptr( i )
     END DO
     RETURN

!  End of subroutine LUSOL_load

     END SUBROUTINE LUSOL_load

!-*-*-*-*-*-*-*-*  L U S O L _ S O L V E   S U B R O U T I N E  *-*-*-*-*-*-*-*-

     SUBROUTINE LUSOL_solve( RHS, X, data, control, inform, trans )

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Solve A x = b or A^T x = b using the factors of A. If A is singular,
!  the components of x for the columns (A x = b) or rows (A^T x = b) of A
!  that correspond to pivots flagged as singular are set to zero, and the
!  remaining equations for these pivots are ignored. The sum of the
!  absolute values of what is left of b for the ignored equations is
!  returned in inform%resid. The system is judged to be incompatible, and
!  then inform%lusol_info = 1, if inform%resid exceeds
!  control%incompatibility_tolerance * ( ||b||_1 + amax ||x||_1 ), where
!  amax is the largest entry of A in absolute value

!  Arguments:

!   RHS      the right-hand side b, of length m (A x = b) or n (A^T x = b)
!   X        the solution x, of length n (A x = b) or m (A^T x = b)
!   data     private internal data
!   control  a structure containing control information. See preamble
!   inform   a structure containing output information. See preamble.
!            On exit, inform%status has one of the values
!
!       0  the solve succeeded
!     -31  the factors are not available, either because LUSOL_factorize
!          has not been called successfully, or because the factors were
!          not kept (control%keep_lu = .FALSE.)
!   trans    .TRUE. if A^T x = b is to be solved, .FALSE. for A x = b

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Dummy arguments

     REAL ( KIND = rp_ ), INTENT( IN ), DIMENSION( : ) :: RHS
     REAL ( KIND = rp_ ), INTENT( INOUT ), DIMENSION( : ) :: X
     TYPE ( LUSOL_data_type ), INTENT( INOUT ) :: data
     TYPE ( LUSOL_control_type ), INTENT( IN ) :: control
     TYPE ( LUSOL_inform_type ), INTENT( INOUT ) :: inform
     LOGICAL, INTENT( IN ) :: trans

!  Local variables

     INTEGER ( KIND = ip_ ) :: m, n, info
     REAL ( KIND = rp_ ) :: scale

!  prefix for all output

     CHARACTER ( LEN = LEN( TRIM( control%prefix ) ) - 2 ) :: prefix
     IF ( LEN( TRIM( control%prefix ) ) > 2 )                                  &
       prefix = control%prefix( 2 : LEN( TRIM( control%prefix ) ) - 1 )

!  check that the factors are available

     IF ( .NOT. ( data%factorized .AND. data%keep_lu ) ) THEN
       inform%status = GALAHAD_error_call_order
       IF ( control%print_level > 0 .AND. control%error > 0 )                  &
         WRITE( control%error, "( A, ' LUSOL_solve: the factors are not',      &
        &  ' available' )" ) prefix
       RETURN
     END IF
     m = data%m ; n = data%n

!  solve A^T x = b: lu6sol's mode 6 solves A^T v = w, and overwrites w

     IF ( trans ) THEN
       data%x( : n ) = RHS( : n )
       CALL lu6sol( lusol_solve_at, m, n, data%v, data%x, data%lena,           &
                    data%luparm, data%parmlu, data%a, data%indc, data%indr,    &
                    data%p, data%q, data%lenc, data%lenr, data%locc,           &
                    data%locr, info, data%w )
       X( : m ) = data%v( : m )

!  solve A x = b: lu6sol's mode 5 solves A w = v, and overwrites v

     ELSE
       data%v( : m ) = RHS( : m )
       CALL lu6sol( lusol_solve_a, m, n, data%v, data%x, data%lena,            &
                    data%luparm, data%parmlu, data%a, data%indc, data%indr,    &
                    data%p, data%q, data%lenc, data%lenr, data%locc,           &
                    data%locr, info, data%w )
       X( : n ) = data%x( : n )
     END IF

!  record the outcome. lu6sol returns info = 1 when the residual is
!  positive and A x = b is solved, but not when A^T x = b is solved, as its
!  final call to lu6Lt resets info to 0. Rather than relying on info, judge
!  the system to be incompatible if the residual is large relative to the
!  data and the solution, to allow for rounding errors; parmlu(10) holds the
!  largest entry of A in absolute value

     inform%resid = data%parmlu( 20 )
     IF ( trans ) THEN
       scale = SUM( ABS( RHS( : n ) ) )                                        &
                 + data%parmlu( 10 ) * SUM( ABS( X( : m ) ) )
     ELSE
       scale = SUM( ABS( RHS( : m ) ) )                                        &
                 + data%parmlu( 10 ) * SUM( ABS( X( : n ) ) )
     END IF
     IF ( inform%resid > control%incompatibility_tolerance * scale ) THEN
       inform%lusol_info = lusol_singular
     ELSE IF ( info == lusol_singular ) THEN
       inform%lusol_info = lusol_ok
     ELSE
       inform%lusol_info = info
     END IF
     inform%status = GALAHAD_ok
     RETURN

!  End of subroutine LUSOL_solve

     END SUBROUTINE LUSOL_solve

!-*-*-*-*-*-*-*  L U S O L _ E N Q U I R E   S U B R O U T I N E  *-*-*-*-*-*-*-

     SUBROUTINE LUSOL_enquire( data, inform, ROWS, COLS )

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Find the rows and columns of A that were used for the pivots that were
!  not flagged as singular. On exit, ROWS(:rank) and COLS(:rank) contain
!  these rows and columns, in pivot order, followed by the remaining rows
!  and columns, also in pivot order, where rank is output in inform%rank

!  Arguments:

!   data     private internal data
!   inform   a structure containing output information. See preamble.
!            On exit, inform%status has one of the values
!
!       0  the call succeeded
!     -31  LUSOL_factorize has not been called successfully
!   ROWS     the rows of A, of length at least m
!   COLS     the columns of A, of length at least n

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Dummy arguments

     TYPE ( LUSOL_data_type ), INTENT( INOUT ) :: data
     TYPE ( LUSOL_inform_type ), INTENT( INOUT ) :: inform
     INTEGER ( KIND = ip_ ), INTENT( OUT ), DIMENSION( : ) :: ROWS
     INTEGER ( KIND = ip_ ), INTENT( OUT ), DIMENSION( : ) :: COLS

!  Local variables

     INTEGER ( KIND = ip_ ) :: i, j, k, m, n, rank, nrows, ncols

!  check that the matrix has been factorized

     IF ( .NOT. data%factorized ) THEN
       inform%status = GALAHAD_error_call_order ; RETURN
     END IF
     m = data%m ; n = data%n

!  the k-th pivot is in row p(k) and column q(k). Column j is flagged as
!  singular if w(j) <= 0. ipinv and iqinv are used to mark the rows and
!  columns with pivots that are not flagged

     data%ipinv( : m ) = 0
     data%iqinv( : n ) = 0
     rank = 0
     DO k = 1, MIN( m, n )
       j = data%q( k )
       IF ( data%w( j ) > zero ) THEN
         i = data%p( k )
         rank = rank + 1
         ROWS( rank ) = i ; COLS( rank ) = j
         data%ipinv( i ) = 1 ; data%iqinv( j ) = 1
       END IF
     END DO

!  append the remaining rows and columns, in pivot order

     nrows = rank
     DO k = 1, m
       i = data%p( k )
       IF ( data%ipinv( i ) == 0 ) THEN
         nrows = nrows + 1
         ROWS( nrows ) = i
       END IF
     END DO
     ncols = rank
     DO k = 1, n
       j = data%q( k )
       IF ( data%iqinv( j ) == 0 ) THEN
         ncols = ncols + 1
         COLS( ncols ) = j
       END IF
     END DO
     inform%rank = rank
     inform%status = GALAHAD_ok
     RETURN

!  End of subroutine LUSOL_enquire

     END SUBROUTINE LUSOL_enquire

!-*-*-*-  L U S O L _ R E P L A C E _ C O L U M N   S U B R O U T I N E  *-*-*-*

     SUBROUTINE LUSOL_replace_column( j, COL, data, control, inform )

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Update the factors of A when column j of A is replaced by a new column,
!  using LUSOL's sparse Bartels-Golub update (lu8rpc). The columns flagged
!  as singular are then found afresh, as in LUSOL_factorize

!  Arguments:

!   j        the index of the column to be replaced
!   COL      the new column, of length m (this is overwritten)
!   data     private internal data
!   control  a structure containing control information. See preamble
!   inform   a structure containing output information. See preamble.
!            On exit, inform%lusol_info is -1, 0 or 1 if the rank of U
!            decreased by one, stayed the same or increased by one, and
!            inform%status has one of the values
!
!       0  the update succeeded
!      -3  j < 1 or j > n
!     -10  LUSOL reported a fatal error. The factors are no longer
!          available
!     -16  the update appears to be unstable. The factors have been
!          updated, but it would be better to refactorize
!     -31  the factors are not available, either because LUSOL_factorize
!          has not been called successfully, or because the factors were
!          not kept (control%keep_lu = .FALSE.)
!     -33  the arrays that hold the factors are not long enough. The
!          factors are no longer available, and A must be refactorized

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Dummy arguments

     INTEGER ( KIND = ip_ ), INTENT( IN ) :: j
     REAL ( KIND = rp_ ), INTENT( INOUT ), DIMENSION( : ) :: COL
     TYPE ( LUSOL_data_type ), INTENT( INOUT ) :: data
     TYPE ( LUSOL_control_type ), INTENT( IN ) :: control
     TYPE ( LUSOL_inform_type ), INTENT( INOUT ) :: inform

!  Local variables

     INTEGER ( KIND = ip_ ) :: m, n, info, info_chk
     REAL ( KIND = rp_ ) :: diag, vnorm

!  prefix for all output

     CHARACTER ( LEN = LEN( TRIM( control%prefix ) ) - 2 ) :: prefix
     IF ( LEN( TRIM( control%prefix ) ) > 2 )                                  &
       prefix = control%prefix( 2 : LEN( TRIM( control%prefix ) ) - 1 )

!  check that the factors are available

     IF ( .NOT. ( data%factorized .AND. data%keep_lu ) ) THEN
       inform%status = GALAHAD_error_call_order ; GO TO 900
     END IF
     m = data%m ; n = data%n
     IF ( j < 1 .OR. j > n ) THEN
       inform%status = GALAHAD_error_restrictions ; GO TO 900
     END IF

!  update the factors; mode1 = 1 as the old column need not be zero, and
!  mode2 = 1 as COL holds the new column

     data%v( : m ) = COL( : m )
     CALL lu8rpc( i1, i1, m, n, j, data%v, data%x, data%lena, data%luparm,     &
                  data%parmlu, data%a, data%indc, data%indr, data%p, data%q,   &
                  data%lenc, data%lenr, data%locc, data%locr, info, diag,      &
                  vnorm )
     inform%lusol_info = info

     SELECT CASE ( info )
     CASE ( lusol_rank_decreased, lusol_ok, lusol_singular, lusol_unstable )

!  flag the singular columns afresh. lu6chk also resets nsing, jsing and
!  the largest entries of L and U and the extreme diagonals of U

       data%w( : n ) = zero
       CALL lu6chk( i1, m, n, 0_ip_, data%w, data%lena, data%luparm,           &
                    data%parmlu, data%a, data%indc, data%indr, data%p, data%q, &
                    data%lenc, data%lenr, data%locc, data%locr, info_chk )
       data%luparm( 10 ) = info

!  parmlu(10) holds the largest entry of A in absolute value, used to judge
!  incompatibility in LUSOL_solve. lu8rpc does not update it, so allow for
!  the entries of the new column; the result is an upper bound

       data%parmlu( 10 ) = MAX( data%parmlu( 10 ), MAXVAL( ABS( COL( : m ) ) ) )
       CALL LUSOL_luparm_to_inform( data%luparm, data%parmlu, inform )
       inform%rank = n - inform%nsing
       IF ( info == lusol_unstable ) THEN
         inform%status = GALAHAD_error_ill_conditioned
       ELSE
         inform%status = GALAHAD_ok
       END IF

!  the arrays that hold the factors are too small

     CASE ( lusol_insufficient_space )
       data%factorized = .FALSE.
       inform%status = GALAHAD_error_real_ws

!  j is out of range (this should not happen, as it has been checked)

     CASE ( lusol_fatal )
       inform%status = GALAHAD_error_restrictions

!  other failures

     CASE DEFAULT
       data%factorized = .FALSE.
       inform%status = GALAHAD_error_factorization
     END SELECT

 900 CONTINUE
     IF ( inform%status /= GALAHAD_ok .AND. control%print_level > 0 .AND.      &
          control%error > 0 ) WRITE( control%error,                            &
         "( A, ' LUSOL_replace_column: error exit, status = ', I0 )" )         &
           prefix, inform%status
     RETURN

!  End of subroutine LUSOL_replace_column

     END SUBROUTINE LUSOL_replace_column

!-*-*-*-*-*-*  L U S O L _ T E R M I N A T E   S U B R O U T I N E  *-*-*-*-*-*-

     SUBROUTINE LUSOL_terminate( data, control, inform )

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Deallocate all private storage

!  Arguments:

!   data     private internal data
!   control  a structure containing control information. See preamble
!   inform   a structure containing output information. See preamble

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Dummy arguments

     TYPE ( LUSOL_data_type ), INTENT( INOUT ) :: data
     TYPE ( LUSOL_control_type ), INTENT( IN ) :: control
     TYPE ( LUSOL_inform_type ), INTENT( INOUT ) :: inform

!  Local variables

     CHARACTER ( LEN = 80 ) :: array_name

     inform%status = GALAHAD_ok

     array_name = 'lusol: data%a'
     CALL SPACE_dealloc_array( data%a, inform%status, inform%alloc_status,     &
            array_name = array_name, bad_alloc = inform%bad_alloc,             &
            out = control%error )
     IF ( control%deallocate_error_fatal .AND.                                 &
          inform%status /= GALAHAD_ok ) RETURN

     array_name = 'lusol: data%indc'
     CALL SPACE_dealloc_array( data%indc, inform%status, inform%alloc_status,  &
            array_name = array_name, bad_alloc = inform%bad_alloc,             &
            out = control%error )
     IF ( control%deallocate_error_fatal .AND.                                 &
          inform%status /= GALAHAD_ok ) RETURN

     array_name = 'lusol: data%indr'
     CALL SPACE_dealloc_array( data%indr, inform%status, inform%alloc_status,  &
            array_name = array_name, bad_alloc = inform%bad_alloc,             &
            out = control%error )
     IF ( control%deallocate_error_fatal .AND.                                 &
          inform%status /= GALAHAD_ok ) RETURN

     array_name = 'lusol: data%p'
     CALL SPACE_dealloc_array( data%p, inform%status, inform%alloc_status,     &
            array_name = array_name, bad_alloc = inform%bad_alloc,             &
            out = control%error )
     IF ( control%deallocate_error_fatal .AND.                                 &
          inform%status /= GALAHAD_ok ) RETURN

     array_name = 'lusol: data%q'
     CALL SPACE_dealloc_array( data%q, inform%status, inform%alloc_status,     &
            array_name = array_name, bad_alloc = inform%bad_alloc,             &
            out = control%error )
     IF ( control%deallocate_error_fatal .AND.                                 &
          inform%status /= GALAHAD_ok ) RETURN

     array_name = 'lusol: data%lenc'
     CALL SPACE_dealloc_array( data%lenc, inform%status, inform%alloc_status,  &
            array_name = array_name, bad_alloc = inform%bad_alloc,             &
            out = control%error )
     IF ( control%deallocate_error_fatal .AND.                                 &
          inform%status /= GALAHAD_ok ) RETURN

     array_name = 'lusol: data%lenr'
     CALL SPACE_dealloc_array( data%lenr, inform%status, inform%alloc_status,  &
            array_name = array_name, bad_alloc = inform%bad_alloc,             &
            out = control%error )
     IF ( control%deallocate_error_fatal .AND.                                 &
          inform%status /= GALAHAD_ok ) RETURN

     array_name = 'lusol: data%locc'
     CALL SPACE_dealloc_array( data%locc, inform%status, inform%alloc_status,  &
            array_name = array_name, bad_alloc = inform%bad_alloc,             &
            out = control%error )
     IF ( control%deallocate_error_fatal .AND.                                 &
          inform%status /= GALAHAD_ok ) RETURN

     array_name = 'lusol: data%locr'
     CALL SPACE_dealloc_array( data%locr, inform%status, inform%alloc_status,  &
            array_name = array_name, bad_alloc = inform%bad_alloc,             &
            out = control%error )
     IF ( control%deallocate_error_fatal .AND.                                 &
          inform%status /= GALAHAD_ok ) RETURN

     array_name = 'lusol: data%w'
     CALL SPACE_dealloc_array( data%w, inform%status, inform%alloc_status,     &
            array_name = array_name, bad_alloc = inform%bad_alloc,             &
            out = control%error )
     IF ( control%deallocate_error_fatal .AND.                                 &
          inform%status /= GALAHAD_ok ) RETURN

     array_name = 'lusol: data%iploc'
     CALL SPACE_dealloc_array( data%iploc, inform%status, inform%alloc_status, &
            array_name = array_name, bad_alloc = inform%bad_alloc,             &
            out = control%error )
     IF ( control%deallocate_error_fatal .AND.                                 &
          inform%status /= GALAHAD_ok ) RETURN

     array_name = 'lusol: data%iqloc'
     CALL SPACE_dealloc_array( data%iqloc, inform%status, inform%alloc_status, &
            array_name = array_name, bad_alloc = inform%bad_alloc,             &
            out = control%error )
     IF ( control%deallocate_error_fatal .AND.                                 &
          inform%status /= GALAHAD_ok ) RETURN

     array_name = 'lusol: data%ipinv'
     CALL SPACE_dealloc_array( data%ipinv, inform%status, inform%alloc_status, &
            array_name = array_name, bad_alloc = inform%bad_alloc,             &
            out = control%error )
     IF ( control%deallocate_error_fatal .AND.                                 &
          inform%status /= GALAHAD_ok ) RETURN

     array_name = 'lusol: data%iqinv'
     CALL SPACE_dealloc_array( data%iqinv, inform%status, inform%alloc_status, &
            array_name = array_name, bad_alloc = inform%bad_alloc,             &
            out = control%error )
     IF ( control%deallocate_error_fatal .AND.                                 &
          inform%status /= GALAHAD_ok ) RETURN

     array_name = 'lusol: data%ptr'
     CALL SPACE_dealloc_array( data%ptr, inform%status, inform%alloc_status,   &
            array_name = array_name, bad_alloc = inform%bad_alloc,             &
            out = control%error )
     IF ( control%deallocate_error_fatal .AND.                                 &
          inform%status /= GALAHAD_ok ) RETURN

     array_name = 'lusol: data%v'
     CALL SPACE_dealloc_array( data%v, inform%status, inform%alloc_status,     &
            array_name = array_name, bad_alloc = inform%bad_alloc,             &
            out = control%error )
     IF ( control%deallocate_error_fatal .AND.                                 &
          inform%status /= GALAHAD_ok ) RETURN

     array_name = 'lusol: data%x'
     CALL SPACE_dealloc_array( data%x, inform%status, inform%alloc_status,     &
            array_name = array_name, bad_alloc = inform%bad_alloc,             &
            out = control%error )
     IF ( control%deallocate_error_fatal .AND.                                 &
          inform%status /= GALAHAD_ok ) RETURN

     data%lena = 0
     data%m = 0 ; data%n = 0
     data%factorized = .FALSE.
     RETURN

!  End of subroutine LUSOL_terminate

     END SUBROUTINE LUSOL_terminate

!-*-*  L U S O L _ C O N T R O L _ T O _ L U P A R M   S U B R O U T I N E  *-*-

     SUBROUTINE LUSOL_control_to_luparm( control, luparm, parmlu )

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Set the input parameters in LUSOL's arrays luparm and parmlu from the
!  components of control

!  Arguments:

!   control  a structure containing control information. See preamble
!   luparm   LUSOL's integer parameters
!   parmlu   LUSOL's real parameters

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Dummy arguments

     TYPE ( LUSOL_control_type ), INTENT( IN ) :: control
     INTEGER ( KIND = ip_ ), INTENT( OUT ), DIMENSION( lparm ) :: luparm
     REAL ( KIND = rp_ ), INTENT( OUT ), DIMENSION( lparm ) :: parmlu

     luparm = 0
     parmlu = zero

!  luparm(1) = nout, the unit for output, and luparm(2) = lprint, the
!  print level (< 0 none, 0 errors, >= 10 statistics, >= 50 debug)

     IF ( control%print_level == 1 .AND. control%error > 0 ) THEN
       luparm( 1 ) = control%error
       luparm( 2 ) = lusol_print_errors
     ELSE IF ( control%print_level == 2 .AND. control%out > 0 ) THEN
       luparm( 1 ) = control%out
       luparm( 2 ) = lusol_print_statistics
     ELSE IF ( control%print_level > 2 .AND. control%out > 0 ) THEN
       luparm( 1 ) = control%out
       luparm( 2 ) = lusol_print_debug
     ELSE
       luparm( 1 ) = 0
       luparm( 2 ) = lusol_print_none
     END IF

!  luparm(3) = maxcol, the maximum number of columns searched

     luparm( 3 ) = MAX( control%max_col, 1_ip_ )

!  luparm(6), the pivoting strategy (0 TPP, 1 TRP, 2 TCP, 3 TSP)

     SELECT CASE ( control%pivot_control )
     CASE ( 2, 3, 4 )
       luparm( 6 ) = control%pivot_control - 1
     CASE DEFAULT
       luparm( 6 ) = 0
     END SELECT

!  luparm(8) = keepLU, whether the factors are kept

     IF ( control%keep_lu ) THEN
       luparm( 8 ) = 1
     ELSE
       luparm( 8 ) = 0
     END IF

!  parmlu(1) = Ltol1 and parmlu(2) = Ltol2, the largest multipliers allowed
!  during the factorization and when a column is replaced

     parmlu( 1 ) = control%l_tol1
     parmlu( 2 ) = control%l_tol2

!  parmlu(3) = small, the zero tolerance, and parmlu(4) = Utol1 and
!  parmlu(5) = Utol2, the absolute and relative singularity tolerances

     parmlu( 3 ) = control%small
     parmlu( 4 ) = control%u_tol1
     parmlu( 5 ) = control%u_tol2

!  parmlu(6) = Uspace, parmlu(7) = dens1 and parmlu(8) = dens2

     parmlu( 6 ) = control%u_space
     parmlu( 7 ) = control%dens1
     parmlu( 8 ) = control%dens2
     RETURN

!  End of subroutine LUSOL_control_to_luparm

     END SUBROUTINE LUSOL_control_to_luparm

!-*-*-  L U S O L _ L U P A R M _ T O _ I N F O R M   S U B R O U T I N E  *-*-*

     SUBROUTINE LUSOL_luparm_to_inform( luparm, parmlu, inform )

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Set the components of inform from the output parameters in LUSOL's
!  arrays luparm and parmlu

!  Arguments:

!   luparm   LUSOL's integer parameters
!   parmlu   LUSOL's real parameters
!   inform   a structure containing output information. See preamble

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Dummy arguments

     INTEGER ( KIND = ip_ ), INTENT( IN ), DIMENSION( lparm ) :: luparm
     REAL ( KIND = rp_ ), INTENT( IN ), DIMENSION( lparm ) :: parmlu
     TYPE ( LUSOL_inform_type ), INTENT( INOUT ) :: inform

     inform%lusol_info = luparm( 10 )
     inform%nsing = luparm( 11 )
     inform%jsing = luparm( 12 )
     inform%minlen = luparm( 13 )
     inform%n_updates = luparm( 15 )
     inform%nrank = luparm( 16 )
     inform%lenl = luparm( 23 )
     inform%lenu = luparm( 24 )
     inform%compressions = luparm( 26 )
     inform%amax = parmlu( 10 )
     inform%lmax = parmlu( 11 )
     inform%umax = parmlu( 12 )
     inform%dumax = parmlu( 13 )
     inform%dumin = parmlu( 14 )
     inform%akmax = parmlu( 15 )
     inform%growth = parmlu( 16 )
     inform%resid = parmlu( 20 )
     RETURN

!  End of subroutine LUSOL_luparm_to_inform

     END SUBROUTINE LUSOL_luparm_to_inform

!  The LUSOL subroutines follow

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
!  History from lusol1.f
!
!  26 Apr 2002: TCP implemented using heap data structure.
!  01 May 2002: lu1DCP implemented.
!  07 May 2002: lu1mxc must put 0.0 at top of empty columns.
!  09 May 2002: lu1mCP implements Markowitz with cols searched
!               in heap order.
!               Often faster (searching 20 or 40 cols) but more dense.
!  11 Jun 2002: TRP implemented.
!               lu1mRP implements Markowitz with Threshold Rook Pivoting.
!               lu1mxc maintains max col elements.  (Previously lu1max.)
!               lu1mxr maintains max row elements.
!  12 Jun 2002: lu1mCP seems too slow on big problems (e.g. memplus).
!               Disabled it for the moment.  (Use lu1mar + TCP.)
!  14 Dec 2002: TSP implemented.
!               lu1mSP implements Markowitz with
!               Threshold Symmetric Pivoting.
!  07 Mar 2003: character*1, character*2 changed to f90 form.
!               Comments changed from * in column to ! in column 1.
!               Comments kept within column 72 to avoid compiler warning.
!  19 Dec 2004: Hdelete(...) has new input argument Hlenin.
!  21 Dec 2004: Print Ltol and Lmax with e10.2 instead of e10.1.
!  26 Mar 2006: lu1fad: Ignore nsing from lu1ful.
!               lu1DPP: nsing redefined (but not used by lu1fad).
!               lu1DCP: nsing redefined (but not used by lu1fad).
!  13 Dec 2015: lu1mxc bug on empty cols (setting a(lc) = 0.0).
!               TRO11X3 starts with col 57 containing two nonzeros = 1e-18.
!               col 58 is already empty, so col 59 (a slack -1.0) got
!                 incorrectly
!               changed to 0.0.  This explains Matlab error on data with empty
!                 cols.
!               lu1mxc fixed.  TRP and TCP ok now on TRO11X3.
!  20 Jan 2016: Current version of lusol1.f90.
!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*-  L U 1 F A C   S U B R O U T I N E  *-*-*-*-*-*-*-*-*-*-*

     SUBROUTINE lu1fac( m, n, nelem, lena, luparm, parmlu, a, indc, indr, p,   &
                        q, lenc, lenr, locc, locr, iploc, iqloc, ipinv, iqinv, &
                        w, inform )

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: m, n, nelem, lena

      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: luparm( 30 )
      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: indc( lena ), indr( lena ),   &
                p( m ), q( n ), lenc( n ), lenr( m ), iploc( n ), iqloc( m ),  &
                ipinv( m ), iqinv( n ), locc( n ), locr( m )
      REAL ( KIND = rp_ ), INTENT( INOUT ) :: parmlu( 30 ), a( lena ), w( n )

      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: inform

!-----------------------------------------------------------------------------
!  lu1fac computes a factorization A = L*U, where A is a sparse
!  matrix with m rows and n columns, P*L*P' is lower triangular
!  and P*U*Q is upper triangular for certain permutations P, Q
!  (which are returned in the arrays p, q).
!  Stability is ensured by limiting the size of the elements of L.
!
!  The nonzeros of A are input via the parallel arrays a, indc, indr,
!  which should contain nelem entries of the form    aij,    i,    j
!  in any order.  There should be no duplicate pairs         i,    j.
!
!  ******************************************************************
!  *        Beware !!!   The row indices i must be in indc,         *
!  *              and the column indices j must be in indr.         *
!  *              (Not the other way round!)                        *
!  ******************************************************************
!
!  It does not matter if some of the entries in a(*) are zero.
!  Entries satisfying  abs( a(i) ) .le. parmlu(3)  are ignored.
!  Other parameters in luparm and parmlu are described below.
!
!  The matrix A may be singular.  On exit, nsing = luparm(11) gives
!  the number of apparent singularities.  This is the number of
!  "small" diagonals of the permuted factor U, as judged by
!  the input tolerances Utol1 = parmlu(4) and  Utol2 = parmlu(5).
!  The diagonal element diagj associated with column j of A is
!  "small" if
!                  abs( diagj ) .le. Utol1
!  or
!                  abs( diagj ) .le. Utol2 * max( uj ),
!
!  where max( uj ) is the maximum element in the j-th column of U.
!  The position of such elements is returned in w(*).  In general,
!  w(j) = + max( uj ),  but if column j is a singularity,
!  w(j) = - max( uj ).  Thus, w(j) .le. 0 if column j appears to be
!  dependent on the other columns of A.
!
!  NOTE: lu1fac (like certain other sparse LU packages) does not
!  treat dense columns efficiently.  This means it will be slow
!  on "arrow matrices" of the form
!                   A = (x       a)
!                       (  x     b)
!                       (    x   c)
!                       (      x d)
!                       (x x x x e)
!  if the numerical values in the dense column allow it to be
!  chosen LATE in the pivot order.
!
!  With TPP (Threshold Partial Pivoting), the dense column is
!  likely to be chosen late.
!
!  With TCP (Threshold Complete Pivoting), if any of a,b,c,d
!  is significantly larger than other elements of A, it will
!  be chosen as the first pivot and the dense column will be
!  eliminated, giving reasonably sparse factors.
!  However, if element e is so big that TCP chooses it, the factors
!  will become dense.  (It's hard to win on these examples!)
!=============================================================================
!
!
!  Notes on the array names
!  ------------------------
!
!  During the LU factorization, the sparsity pattern of the matrix
!  being factored is stored twice: in a column list and a row list.
!
!  The column list is ( a, indc, locc, lenc )
!  where
!        a(*)    holds the nonzeros,
!        indc(*) holds the indices for the column list,
!        locc(j) points to the start of column j in a(*) and indc(*),
!        lenc(j) is the number of nonzeros in column j.
!
!  The row list is    (    indr, locr, lenr )
!  where
!        indr(*) holds the indices for the row list,
!        locr(i) points to the start of row i in indr(*),
!        lenr(i) is the number of nonzeros in row i.
!
!
!  At all stages of the LU factorization, p contains a complete
!  row permutation.  At the start of stage k,  p(1), ..., p(k-1)
!  are the first k-1 rows of the final row permutation P.
!  The remaining rows are stored in an ordered list
!                     ( p, iploc, ipinv )
!  where
!        iploc(nz) points to the start in p(*) of the set of rows
!                  that currently contain nz nonzeros,
!        ipinv(i)  points to the position of row i in p(*).
!
!  For example,
!        iploc(1) = k   (and this is where rows of length 1 begin),
!        iploc(2) = k+p  if there are p rows of length 1
!                       (and this is where rows of length 2 begin).
!
!  Similarly for q, iqloc, iqinv.
!=============================================================================
!
!
!  00 Jun 1983  Original version.
!  00 Jul 1987  nrank  saved in luparm(16).
!  12 Apr 1989  ipinv, iqinv added as workspace.
!  26 Apr 1989  maxtie replaced by maxcol in Markowitz search.
!  16 Mar 1992  jumin  saved in luparm(19).
!  10 Jun 1992  lu1fad has to move empty rows and cols to the bottom
!               (via lu1pq3) before doing the dense LU.
!  12 Jun 1992  Deleted dense LU (lu1ful, lu1vlu).
!  25 Oct 1993  keepLU implemented.
!  07 Feb 1994  Added new dense LU (lu1ful, lu1den).
!  21 Dec 1994  Bugs fixed in lu1fad (nrank) and lu1ful (ipvt).
!  08 Aug 1995  Use p instead of w as parameter to lu1or3 (for F90).
!  13 Sep 2000  TPP and TCP options implemented.
!  17 Oct 2000  Fixed troubles due to A = empty matrix (Todd Munson).
!  01 Dec 2000  Save Lmax, Umax, etc. after both lu1fad and lu6chk.
!               lu1fad sets them when keepLU = false.
!               lu6chk sets them otherwise, and includes items
!               from the dense LU.
!  11 Mar 2001  lu6chk now looks at diag(U) when keepLU = false.
!  26 Apr 2002  New TCP implementation using heap routines to
!               store largest element in each column.
!               New workspace arrays Ha, Hj, Hk required.
!               For compatibility, borrow space from a, indc, indr
!               rather than adding new input parameters.
!  01 May 2002  lu1den changed to lu1DPP (dense partial  pivoting).
!               lu1DCP implemented       (dense complete pivoting).
!               Both TPP and TCP now switch to dense mode and end.
!
!  10 Jan 2010: First f90 version.
!-----------------------------------------------------------------------------
!
!
!   INPUT PARAMETERS
!
!   m      (not altered) is the number of rows in A.
!   n      (not altered) is the number of columns in A.
!   nelem  (not altered) is the number of matrix entries given in
!          the arrays a, indc, indr.
!   lena   (not altered) is the dimension of  a, indc, indr.
!          This should be significantly larger than nelem.
!          Typically one should have
!             lena > max( 2*nelem, 10*m, 10*n, 10000 )
!          but some applications may need more.
!          On machines with virtual memory it is safe to have
!          lena "far bigger than necessary", since not all of the
!          arrays will be used.
!   a      (overwritten) contains entries   Aij  in   a(1:nelem).
!   indc   (overwritten) contains the indices i in indc(1:nelem).
!   indr   (overwritten) contains the indices j in indr(1:nelem).
!
!   luparm input parameters:                                Typical value
!
!   luparm( 1) = nout     File number for printed messages.         6
!
!   luparm( 2) = lprint   Print level.                              0
!                    <  0 suppresses output.
!                    =  0 gives error messages.
!                   >= 10 gives statistics about the LU factors.
!                   >= 50 gives debug output from lu1fac
!                         (the pivot row and column and the
!                         no. of rows and columns involved at
!                         each elimination step).
!
!   luparm( 3) = maxcol   lu1fac: maximum number of columns         5
!                         searched allowed in a Markowitz-type
!                         search for the next pivot element.
!                         For some of the factorization, the
!                         number of rows searched is
!                         maxrow = maxcol - 1.
!
!   luparm( 6) = 0    =>  TPP: Threshold Partial   Pivoting.        0
!              = 1    =>  TRP: Threshold Rook      Pivoting.
!              = 2    =>  TCP: Threshold Complete  Pivoting.
!              = 3    =>  TSP: Threshold Symmetric Pivoting.
!              = 4    =>  TDP: Threshold Diagonal  Pivoting.
!                              (TDP not yet implemented).
!                         TRP and TCP are more expensive than TPP but
!                         more stable and better at revealing rank.
!                         Take care with setting parmlu(1), especially
!                         with TCP.
!                         NOTE: TSP and TDP are for symmetric matrices
!                         that are either definite or quasi-definite.
!                         TSP is effectively TRP for symmetric matrices.
!                         TDP is effectively TCP for symmetric matrices.
!
!   luparm( 8) = keepLU   lu1fac: keepLU = 1 means the numerical    1
!                         factors will be computed if possible.
!                         keepLU = 0 means L and U will be discarded
!                         but other information such as the row and
!                         column permutations will be returned.
!                         The latter option requires less storage.
!
!   parmlu input parameters:                                Typical value
!
!   parmlu( 1) = Ltol1    Max Lij allowed during Factor.
!                                                   TPP     10.0 or 100.0
!                                                   TRP      4.0 or  10.0
!                                                   TCP      5.0 or  10.0
!                                                   TSP      4.0 or  10.0
!                         With TRP and TCP (Rook and Complete Pivoting),
!                         values less than 25.0 may be expensive
!                         on badly scaled data.  However,
!                         values less than 10.0 may be needed
!                         to obtain a reliable rank-revealing
!                         factorization.
!   parmlu( 2) = Ltol2    Max Lij allowed during Updates.            10.0
!                         during updates.
!   parmlu( 3) = small    Absolute tolerance for       eps**0.8 = 3.0d-13
!                         treating reals as zero.
!   parmlu( 4) = Utol1    Absolute tol for flagging    eps**0.67= 3.7d-11
!                         small diagonals of U.
!   parmlu( 5) = Utol2    Relative tol for flagging    eps**0.67= 3.7d-11
!                         small diagonals of U.
!                         (eps = machine precision)
!   parmlu( 6) = Uspace   Factor limiting waste space in  U.      3.0
!                         In lu1fac, the row or column lists
!                         are compressed if their length
!                         exceeds Uspace times the length of
!                         either file after the last compression.
!   parmlu( 7) = dens1    The density at which the Markowitz      0.3
!                         pivot strategy should search maxcol
!                         columns and no rows.
!                         (Use 0.3 unless you are experimenting
!                         with the pivot strategy.)
!   parmlu( 8) = dens2    the density at which the Markowitz      0.5
!                         strategy should search only 1 column,
!                         or (if storage is available)
!                         the density at which all remaining
!                         rows and columns will be processed
!                         by a dense LU code.
!                         For example, if dens2 = 0.1 and lena is
!                         large enough, a dense LU will be used
!                         once more than 10 per cent of the
!                         remaining matrix is nonzero.
!
!
!   OUTPUT PARAMETERS
!
!   a, indc, indr     contain the nonzero entries in the LU factors of A.
!          If keepLU = 1, they are in a form suitable for use
!          by other parts of the LUSOL package, such as lu6sol.
!          U is stored by rows at the start of a, indr.
!          L is stored by cols at the end   of a, indc.
!          If keepLU = 0, only the diagonals of U are stored, at the
!          end of a.
!   p, q   are the row and column permutations defining the
!          pivot order.  For example, row p(1) and column q(1)
!          defines the first diagonal of U.
!   lenc(1:numl0) contains the number of entries in nontrivial
!          columns of L (in pivot order).
!   lenr(1:m) contains the number of entries in each row of U
!          (in original order).
!   locc(1:n) = 0 (ready for the LU update routines).
!   locr(1:m) points to the beginning of the rows of U in a, indr.
!   iploc, iqloc, ipinv, iqinv  are undefined.
!   w      indicates singularity as described above.
!   inform = 0 if the LU factors were obtained successfully.
!          = 1 if U appears to be singular, as judged by lu6chk.
!          = 3 if some index pair indc(l), indr(l) lies outside
!              the matrix dimensions 1:m , 1:n.
!          = 4 if some index pair indc(l), indr(l) duplicates
!              another such pair.
!          = 7 if the arrays a, indc, indr were not large enough.
!              Their length "lena" should be increase to at least
!              the value "minlen" given in luparm(13).
!          = 8 if there was some other fatal error.  (Shouldn't happen!)
!          = 9 if no diagonal pivot could be found with TSP or TDP.
!              The matrix must not be sufficiently definite
!              or quasi-definite.
!          =10 if there was some other fatal error.
!
!   luparm output parameters:
!
!   luparm(10) = inform   Return code from last call to any LU routine.
!   luparm(11) = nsing    No. of singularities marked in the
!                         output array w(*).
!   luparm(12) = jsing    Column index of last singularity.
!   luparm(13) = minlen   Minimum recommended value for  lena.
!   luparm(14) = maxlen   ?
!   luparm(15) = nupdat   No. of updates performed by the lu8 routines.
!   luparm(16) = nrank    No. of nonempty rows of U.
!   luparm(17) = ndens1   No. of columns remaining when the density of
!                         the matrix being factorized reached dens1.
!   luparm(18) = ndens2   No. of columns remaining when the density of
!                         the matrix being factorized reached dens2.
!   luparm(19) = jumin    The column index associated with DUmin.
!   luparm(20) = numL0    No. of columns in initial  L.
!   luparm(21) = lenL0    Size of initial  L  (no. of nonzeros).
!   luparm(22) = lenU0    Size of initial  U.
!   luparm(23) = lenL     Size of current  L.
!   luparm(24) = lenU     Size of current  U.
!   luparm(25) = lrow     Length of row file.
!   luparm(26) = ncp      No. of compressions of LU data structures.
!   luparm(27) = mersum   lu1fac: sum of Markowitz merit counts.
!   luparm(28) = nUtri    lu1fac: triangular rows in U.
!   luparm(29) = nLtri    lu1fac: triangular rows in L.
!   luparm(30) = nslack   lu1fac: no. of unit vectors at start of U. (info only)
!
!
!
!   parmlu output parameters:
!
!   parmlu(10) = Amax     Maximum element in  A.
!   parmlu(11) = Lmax     Maximum multiplier in current  L.
!   parmlu(12) = Umax     Maximum element in current  U.
!   parmlu(13) = DUmax    Maximum diagonal in  U.
!   parmlu(14) = DUmin    Minimum diagonal in  U.
!   parmlu(15) = Akmax    Maximum element generated at any stage
!                         during TCP factorization.
!   parmlu(16) = growth   TPP: Umax/Amax    TRP, TCP, TSP: Akmax/Amax
!   parmlu(17) =
!   parmlu(18) =
!   parmlu(19) =
!   parmlu(20) = resid    lu6sol: residual after solve with U or U'.
!   ...
!   parmlu(30) =
!-----------------------------------------------------------------------------

!  Local variables

      CHARACTER ( len = 1 ) :: mnkey
      CHARACTER ( len = 2 ) :: kpiv( 0 : 3 )
      INTEGER ( KIND = ip_ ) :: i, idummy, j, jsing, jumin, k, l, l2, lena2,   &
                lenh, lenl, lenlk, lenu, lenuk, lerr, ll, llsave, lm, lmaxr,   &
                loch, lprint, lpiv, lrow, ltopl, lu, mersum, minlen, nbump,    &
                ncp, ndens1, ndens2, nltri, nmove, nout, nrank, nsing, numl0,  &
                numnz, nslack, nutri
      LOGICAL :: keeplu, tcp, tpp, trp, tsp
      REAL ( KIND = rp_ ) :: agrwth, akmax, amax, avgmer, condu, delem,        &
             densty, dincr, dm, dn, dumax, dumin, growth, lmax, ltol, small,   &
             ugrwth, umax

!  Grab relevant input parameters.

      nout = luparm( 1 )
      lprint = luparm( 2 )
      lpiv = luparm( 6 )
      keeplu = luparm( 8 ) /= 0

!  Limit on size of Lij

      ltol = parmlu( 1 )

!  Drop tolerance

      small = parmlu( 3 )

!  Threshold Partial   Pivoting (normal).

      tpp = lpiv == 0

!  Threshold Rook      Pivoting

      trp = lpiv == 1

!  Threshold Complete  Pivoting.

      tcp = lpiv == 2

!  Threshold Symmetric Pivoting.

      tsp = lpiv == 3
      kpiv( 0 ) = 'PP'
      kpiv( 1 ) = 'RP'
      kpiv( 2 ) = 'CP'
      kpiv( 3 ) = 'SP'

!  Initialize output parameters.

      inform = 0
      minlen = nelem + 2 * ( m + n )
      numl0 = 0
      lenl = 0
      lenu = 0
      lrow = 0
      mersum = 0
      nutri = m
      nltri = 0
      ndens1 = 0
      ndens2 = 0
      nrank = 0
      nsing = 0
      jsing = 0
      jumin = 0
      nslack = 0

      amax = zero
      lmax = zero
      umax = zero
      dumax = zero
      dumin = zero
      akmax = zero

      IF ( m > n ) THEN
        mnkey = '>'
      ELSE IF ( m == n ) THEN
        mnkey = '='
      ELSE
        mnkey = '<'
      END IF

!  Float version of dimensions.

      dm = REAL( m, KIND = rp_ )
      dn = REAL( n, KIND = rp_ )
      delem = REAL( nelem, KIND = rp_ )

!  Initialize workspace parameters.

!  ncp

      luparm( 26 ) = 0
      IF ( lena < minlen ) GO TO 970

!-----------------------------------------------------------------------------
!  Organize the  aij's  in  a, indc, indr.
!  lu1or1  deletes small entries, tests for illegal  i,j's,
!          and counts the nonzeros in each row and column.
!  lu1or2  reorders the elements of  A  by columns.
!  lu1or3  uses the column list to test for duplicate entries
!          (same indices  i,j).
!  lu1or4  constructs a row list from the column list.
!-----------------------------------------------------------------------------

      CALL lu1or1( m, n, nelem, lena, small, a, indc, indr, lenc, lenr, amax,  &
                   numnz, lerr, inform )

      IF ( nout > 0 .AND. lprint >= 10 ) THEN
        densty = 100.0_rp_ * delem / ( dm * dn )
        WRITE( nout, 1000 ) m, mnkey, n, numnz, amax, densty
      END IF
      IF ( inform /= 0 ) GO TO 930

!  !! nelem  = numnz     !!! Don't change nelem.
!  !! nelem is now numnz below (it might be less than the input value).

      CALL lu1or2( n, numnz, lena, a, indc, indr, lenc, locc )
      CALL lu1or3( m, n, lena, indc, lenc, locc, p, lerr, inform )

      IF ( inform /= 0 ) GO TO 940

      CALL lu1or4( m, n, numnz, lena, indc, indr, lenc, lenr, locc, locr )

!-----------------------------------------------------------------------------
!  Set up lists of rows and columns with equal numbers of nonzeros,
!  using  indc(*)  as workspace.
!  12 Dec 2015: Always call lu1slk here now.
!  This sets nslack and w(j) = 1.0 for slacks, else 0.0.
!-----------------------------------------------------------------------------

      CALL lu1pq1( m, n, lenr, p, iploc, ipinv, indc( numnz + 1 ) )
      CALL lu1pq1( n, m, lenc, q, iqloc, iqinv, indc( numnz + 1 ) )
      CALL lu1slk( m, n, lena, q, iqloc, a, indc, locc, nslack, w )
      luparm( 30 ) = nslack

!-----------------------------------------------------------------------------
!  For TCP, allocate Ha, Hj, Hk at the end of a, indc, indr.
!  Then compute the factorization  A = L*U.
!-----------------------------------------------------------------------------
!  Keep -Wmaybe-uninitialized happy.

      lenh = 0
      lena2 = 0
      loch = 0
      lmaxr = 0
      IF ( tpp .OR. tsp ) THEN
        lenh = 1
        lena2 = lena
        loch = lena
        lmaxr = 1
      ELSE IF ( trp ) THEN

!  Dummy

        lenh = 1

!  Reduced length of      a

        lena2 = lena - m

!  Dummy

        loch = lena

!  Start of Amaxr      in a

        lmaxr = lena2 + 1
      ELSE IF ( tcp ) THEN

!  Length of heap

        lenh = n

!  Reduced length of      a, indc, indr

        lena2 = lena - lenh

!  Start of Ha, Hj, Hk in a, indc, indr

        loch = lena2 + 1

!  Dummy

        lmaxr = 1
      END IF

      CALL lu1fad( m, n, numnz, lena2, luparm, parmlu, a, indc, indr, p, q,    &
                   lenc, lenr, locc, locr, iploc, iqloc, ipinv, iqinv, w,      &
                   lenh, a( loch ), indc( loch ), indr( loch ), a( lmaxr ),    &
                   inform, lenl, lenu, minlen, mersum, nutri, nltri, ndens1,   &
                   ndens2, nrank, nslack, lmax, umax, dumax, dumin, akmax )

      luparm( 16 ) = nrank
      luparm( 23 ) = lenl
      IF ( inform == 7 ) GO TO 970
      IF ( inform == 9 ) GO TO 985
      IF ( inform == 10 ) GO TO 981
      IF ( inform > 0 ) GO TO 980

      IF ( keeplu ) THEN

!-----------------------------------------------------------------------------
!  The LU factors are at the top of  a, indc, indr,
!  with the columns of  L  and the rows of  U  in the order
!
!  ( free )   ... ( u3 ) ( l3 ) ( u2 ) ( l2 ) ( u1 ) ( l1 ).
!
!  Starting with ( l1 ) and ( u1 ), move the rows of  U  to the
!  left and the columns of  L  to the right, giving
!
!  ( u1 ) ( u2 ) ( u3 ) ...   ( free )   ... ( l3 ) ( l2 ) ( l1 ).
!
!  Also, set  numl0 = the number of nonempty columns of L.
!-----------------------------------------------------------------------------

        lu = 0
        ll = lena + 1
        lm = lena2 + 1
        ltopl = ll - lenl - lenu
        lrow = lenu

        DO k = 1, nrank
          i = p( k )
          lenuk = - lenr( i )
          lenr( i ) = lenuk
          j = q( k )
          lenlk = - lenc( j ) - 1
          IF ( lenlk > 0 ) THEN
            numl0 = numl0 + 1
            iqloc( numl0 ) = lenlk
          END IF

          IF ( lu + lenuk < ltopl ) THEN

!=============================================================================
!  There is room to move ( uk ).  Just right-shift ( lk ).
!=============================================================================

            DO idummy = 1, lenlk
              ll = ll - 1
              lm = lm - 1
              a( ll ) = a( lm )
              indc( ll ) = indc( lm )
              indr( ll ) = indr( lm )
            END DO
          ELSE

!=============================================================================
!  There is no room for ( uk ) yet.  We have to
!  right-shift the whole of the remaining LU file.
!  Note that ( lk ) ends up in the correct place.
!=============================================================================

            llsave = ll - lenlk
            nmove = lm - ltopl

            DO idummy = 1, nmove
              ll = ll - 1
              lm = lm - 1
              a( ll ) = a( lm )
              indc( ll ) = indc( lm )
              indr( ll ) = indr( lm )
            END DO

            ltopl = ll
            ll = llsave
            lm = ll
          END IF

!=============================================================================
!  Left-shift ( uk ).
!=============================================================================

          locr( i ) = lu + 1
          l2 = lm - 1
          lm = lm - lenuk

          DO l = lm, l2
            lu = lu + 1
            a( lu ) = a( l )
            indr( lu ) = indr( l )
          END DO
        END DO

!-----------------------------------------------------------------------------
!  Save the lengths of the nonempty columns of  L,
!  and initialize  locc(j)  for the LU update routines.
!-----------------------------------------------------------------------------

        lenc( 1 : numl0 ) = iqloc( 1 : numl0 )
        locc( 1 : n ) = 0

!-----------------------------------------------------------------------------
!  Test for singularity.
!  lu6chk  sets  nsing, jsing, jumin, Lmax, Umax, DUmax, DUmin
!  (including entries from the dense LU).
!  input      i1 = 1 means we're calling lu6chk from LUSOL.
!  output inform = 1 if there are singularities (nsing > 0).
!  12 Dec 2015: nslack is now an input.
!-----------------------------------------------------------------------------

        CALL lu6chk( i1, m, n, nslack, w, lena, luparm, parmlu, a, indc, indr, &
                     p, q, lenc, lenr, locc, locr, inform )
        nsing = luparm( 11 )
        jsing = luparm( 12 )
        jumin = luparm( 19 )
        lmax = parmlu( 11 )
        umax = parmlu( 12 )
        dumax = parmlu( 13 )
        dumin = parmlu( 14 )

      ELSE

!-----------------------------------------------------------------------------
!  keepLU = 0.  L and U were not kept, just the diagonals of U.
!  lu1fac will probably be called again soon with keepLU = .true.
!  11 Mar 2001: lu6chk revised.  We can call it with keepLU = 0,
!               but we want to keep Lmax, Umax from lu1fad.
!  05 May 2002: Allow for TCP with new lu1DCP.  Diag(U) starts
!               below lena2, not lena.  Need lena2 in next line.
!  12 Dec 2015: nslack is now an input.
!-----------------------------------------------------------------------------

        CALL lu6chk( i1, m, n, nslack, w, lena2, luparm, parmlu, a, indc,      &
                     indr, p, q, lenc, lenr, locc, locr, inform )
        nsing = luparm( 11 )
        jsing = luparm( 12 )
        jumin = luparm( 19 )
        dumax = parmlu( 13 )
        dumin = parmlu( 14 )
      END IF

      GO TO 990

!-----------------------------------------------------------------------------
!  Error exits.
!-----------------------------------------------------------------------------

  930 inform = 3
      IF ( lprint >= 0 ) WRITE( nout, 1300 ) lerr, indc( lerr ), indr( lerr )
      GO TO 990

  940 inform = 4
      IF ( lprint >= 0 ) WRITE( nout, 1400 ) lerr, indc( lerr ), indr( lerr )
      GO TO 990

  970 inform = 7
      IF ( lprint >= 0 ) WRITE( nout, 1700 ) lena, minlen
      GO TO 990

  980 inform = 8
      IF ( lprint >= 0 ) WRITE( nout, 1800 )
      GO TO 990

  981 inform = 10
      GO TO 990

  985 inform = 9
      IF ( lprint >= 0 ) WRITE( nout, 1900 )

!  Store output parameters.

  990 luparm( 10 ) = inform
      luparm( 11 ) = nsing
      luparm( 12 ) = jsing
      luparm( 13 ) = minlen
      luparm( 15 ) = 0
      luparm( 16 ) = nrank
      luparm( 17 ) = ndens1
      luparm( 18 ) = ndens2
      luparm( 19 ) = jumin
      luparm( 20 ) = numl0
      luparm( 21 ) = lenl
      luparm( 22 ) = lenu
      luparm( 23 ) = lenl
      luparm( 24 ) = lenu
      luparm( 25 ) = lrow
      luparm( 27 ) = mersum
      luparm( 28 ) = nutri
      luparm( 29 ) = nltri

      parmlu( 10 ) = amax
      parmlu( 11 ) = lmax
      parmlu( 12 ) = umax
      parmlu( 13 ) = dumax
      parmlu( 14 ) = dumin
      parmlu( 15 ) = akmax

      agrwth = akmax / ( amax + 1.0E-20_rp_ )
      ugrwth = umax / ( amax + 1.0E-20_rp_ )
      IF ( tpp ) THEN
        growth = ugrwth

!  TRP or TCP or TSP

      ELSE
        growth = agrwth
      END IF
      parmlu( 16 ) = growth

!-----------------------------------------------------------------------------
!  Print statistics for the LU factors.
!-----------------------------------------------------------------------------

      ncp = luparm( 26 )
      condu = dumax / MAX( dumin, 1.0E-20_rp_ )
      dincr = REAL( lenl + lenu - nelem, KIND = rp_ )
      dincr = dincr * 100.0_rp_ / MAX( delem, one )
      avgmer = REAL( mersum, KIND = rp_ )
      avgmer = avgmer / dm
      nbump = m - nutri - nltri

      IF ( nout > 0 .AND. lprint >= 10 ) THEN
        IF ( tpp ) THEN
          WRITE( nout, 1100 ) avgmer, lenl, lenl + lenu, ncp, dincr, nutri,    &
                 lenu, ltol, umax, ugrwth, nltri, ndens1, lmax

        ELSE
          WRITE( nout, 1120 ) kpiv( lpiv ), avgmer, lenl, lenl + lenu, ncp,    &
                 dincr, nutri, lenu, ltol, umax, ugrwth, nltri, ndens1, lmax,  &
                 akmax, agrwth
        END IF

        WRITE( nout, 1200 ) nbump, ndens2, dumax, dumin, condu
      END IF

      RETURN

 1000 FORMAT( ' m', i12, ' ', a, 'n', i12, '  Elems', i9, '  Amax', es10.1,    &
              '  Density', f7.2 )
 1100 FORMAT( ' Merit', f8.1, '  lenL', i9, '  L+U', i11, '  Cmpressns', i5,   &
              '  Incres', f8.2 / ' Utri', i9, '  lenU', i9, '  Ltol', es10.2,  &
              '  Umax', es10.1, '  Ugrwth', es8.1 / ' Ltri', i9, '  dense1',   &
              i7, '  Lmax', es10.2 )
 1120 FORMAT( ' Mer', a2, f8.1, '  lenL', i9, '  L+U', i11, '  Cmpressns', i5, &
              '  Incres', f8.2 / ' Utri', i9, '  lenU', i9, '  Ltol', es10.2,  &
              '  Umax', es10.1, '  Ugrwth', es8.1 / ' Ltri', i9, '  dense1',   &
              i7, '  Lmax', es10.2, '  Akmax', es9.1, '  Agrwth', es8.1 )
 1200 FORMAT( ' bump', i9, '  dense2', i7, '  DUmax', es9.1, '  DUmin', es9.1, &
              '  condU', es9.1 )
 1300 FORMAT( / ' lu1fac  error...  entry  a(', i8, ')  has an illegal',       &
              ' row or column index' // ' indc, indr =', 2i8 )
 1400 FORMAT( / ' lu1fac  error...  entry  a(', i8, ')  has the same',         &
              ' indices as an earlier entry' // ' indc, indr =', 2i8 )
 1700 FORMAT( / ' lu1fac  error...  insufficient storage' //                   &
              ' Increase  lena  from', i10, '  to at least', i10 )
 1800 FORMAT( / ' lu1fac  error...  fatal bug',                                &
              '   (sorry --- this should never happen)' )
 1900 FORMAT( / ' lu1fac  error...  TSP used but',                             &
              ' diagonal pivot could not be found' )

!  End of subroutine lu1fac

     END SUBROUTINE lu1fac

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*-  L U 1 F A D   S U B R O U T I N E  *-*-*-*-*-*-*-*-*-*-*

     SUBROUTINE lu1fad( m, n, nelem, lena, luparm, parmlu, a, indc, indr, p,   &
                        q, lenc, lenr, locc, locr, iploc, iqloc, ipinv, iqinv, &
                        w, lenh, ha, hj, hk, amaxr, inform, lenl, lenu,        &
                        minlen, mersum, nutri, nltri, ndens1, ndens2, nrank,   &
                        nslack, lmax, umax, dumax, dumin, akmax )

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: m, n, nelem, lena, lenh, nslack
      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: luparm( 30 )
      REAL ( KIND = rp_ ), INTENT( INOUT ) :: parmlu( 30 ), a( lena ),         &
             amaxr( m ), w( n ), ha( lenh )
      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: indc( lena ), indr( lena ),   &
                p( m ), q( n ), lenc( n ), lenr( m ), locc( n ), locr( m ),    &
                iploc( n ), iqloc( m ), ipinv( m ), iqinv( n ), hj( lenh ),    &
                hk( lenh )
      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: inform, lenl, lenu, minlen,     &
                mersum, nutri, nltri, ndens1, ndens2, nrank
      REAL ( KIND = rp_ ), INTENT( OUT ) :: lmax, umax, dumax, dumin, akmax

!-----------------------------------------------------------------------------
!  lu1fad  is a driver for the numerical phase of lu1fac.
!  At each stage it computes a column of  L  and a row of  U,
!  using a Markowitz criterion to select the pivot element,
!  subject to a stability criterion that bounds the elements of  L.
!
!  00 Jan 1986  Version documented in LUSOL paper:
!               Gill, Murray, Saunders and Wright (1987),
!               Maintaining LU factors of a general sparse matrix,
!               Linear algebra and its applications 88/89, 239-270.
!
!  02 Feb 1989  Following Suhl and Aittoniemi (1987), the largest
!               element in each column is now kept at the start of
!               the column, i.e. in position locc(j) of a and indc.
!               This should speed up the Markowitz searches.
!               To save time on highly triangular matrices, we wait
!               until there are no further columns of length 1
!               before setting and maintaining that property.
!
!  12 Apr 1989  ipinv and iqinv added (inverses of p and q)
!               to save searching p and q for rows and columns
!               altered in each elimination step.  (Used in lu1pq2)
!
!  19 Apr 1989  Code segmented to reduce its size.
!               lu1gau does most of the Gaussian elimination work.
!               lu1mar does just the Markowitz search.
!               lu1mxc moves biggest elements to top of columns.
!               lu1pen deals with pending fill-in in the row list.
!               lu1pq2 updates the row and column permutations.
!
!  26 Apr 1989  maxtie replaced by maxcol, maxrow in the Markowitz
!               search.  maxcol, maxrow change as density increases.
!
!  25 Oct 1993  keepLU implemented.
!
!  07 Feb 1994  Exit main loop early to finish off with a dense LU.
!               densLU tells lu1fad whether to do it.
!  21 Dec 1994  Bug fixed.  nrank was wrong after the call to lu1ful.
!  12 Nov 1999  A parallel version of dcopy gave trouble in lu1ful
!               during left-shift of dense matrix D within a(*).
!               Fixed this unexpected problem here in lu1fad
!               by making sure the first and second D don't overlap.
!
!  13 Sep 2000  TCP (Threshold Complete Pivoting) implemented.
!               lu2max added
!               (finds aijmax from biggest elems in each col).
!               Utri, Ltri and Spars1 phases apply.
!               No switch to Dense CP yet.  (Only TPP switches.)
!  14 Sep 2000  imax needed to remember row containing aijmax.
!  22 Sep 2000  For simplicity, lu1mxc always fixes
!               all modified cols.
!               (TPP spars2 used to fix just the first maxcol cols.)
!  08 Nov 2000: Speed up search for aijmax.
!               Don't need to search all columns if the elimination
!               didn't alter the col containing the current aijmax.
!  21 Nov 2000: lu1slk implemented for Utri phase with TCP
!               to guard against deceptive triangular matrices.
!               (Utri used to have aijtol >= 0.9999 to include
!               slacks, but this allows other 1s to be accepted.)
!               Utri now accepts slacks, but applies normal aijtol
!               test to other pivots.
!  28 Nov 2000: TCP with empty cols must call lu1mxc and lu2max
!               with ( lq1, n, ... ), not just ( 1, n, ... ).
!  23 Mar 2001: lu1fad bug with TCP.
!               A col of length 1 might not be accepted as a pivot.
!               Later it appears in a pivot row and temporarily
!               has length 0 (when pivot row is removed
!               but before the column is filled in).  If it is the
!               last column in storage, the preceding col also thinks
!               it is "last".  Trouble arises when the preceding col
!               needs fill-in -- it overlaps the real "last" column.
!               (Very rarely, same trouble might have happened if
!               the drop tolerance caused columns to have length 0.)
!
!               Introduced ilast to record the last row in row file,
!                          jlast to record the last col in col file.
!               lu1rec returns ilast = indr(lrow + 1)
!                           or jlast = indc(lcol + 1).
!         ***   (Should be an output parameter, but didn't want to
!               alter lu1rec's parameter list.)
!               lu1rec also treats empty rows or cols safely.
!               (Doesn't eliminate them!)
!         ***   20 Dec 2015: Made ilast an output as it should be.
!
!  26 Apr 2002: Heap routines added for TCP.
!               lu2max no longer needed.
!               imax, jmax used only for printing.
!  01 May 2002: lu1DCP implemented (dense complete pivoting).
!               Both TPP and TCP now switch to dense LU
!               when density exceeds dens2.
!  06 May 2002: In dense mode, store diag(U) in natural order.
!  09 May 2002: lu1mCP implemented (Markowitz TCP via heap).
!  11 Jun 2002: lu1mRP implemented (Markowitz TRP).
!  28 Jun 2002: Fixed call to lu1mxr.
!  14 Dec 2002: lu1mSP implemented (Markowitz TSP).
!  15 Dec 2002: Both TPP and TSP can grab cols of length 1
!               during Utri.
!  19 Dec 2004: Hdelete(...) has new input argument Hlenin.
!  26 Mar 2006: lu1fad returns nrank  = min( mrank, nrank )
!               and ignores nsing from lu1ful
!
!  10 Jan 2010: First f90 version.
!  03 Apr 2013: lu1mxr recoded to improve efficiency of TRP.
!  12 Dec 2015: nslack is now an input.
!  20 Dec 2015: lu1rec returns ilast as output parameter.
!-----------------------------------------------------------------------------

!  Local variables

      LOGICAL :: utri, ltri, spars1, spars2, dense, denslu, keeplu, tcp, tpp,  &
          trp, tsp
      REAL ( KIND = rp_ ) :: abest, aijmax, aijtol, amax, dens1, dens2, diag,  &
             lij, ltol, small, uspace

!-----------------------------------------------------------------------------
!  Local variables
!-----------------------------------------------------------------------------
!
!  lcol   is the length of the column file.  It points to the last
!         nonzero in the column list.
!  lrow   is the analogous quantity for the row file.
!  lfile  is the file length (lcol or lrow) after the most recent
!         compression of the column list or row list.
!  nrowd  and  ncold  are the number of rows and columns in the
!         matrix defined by the pivot column and row.  They are the
!         dimensions of the submatrix D being altered at this stage.
!  melim  and  nelim  are the number of rows and columns in the
!         same matrix D, excluding the pivot column and row.
!  mleft  and  nleft  are the number of rows and columns
!         still left to be factored.
!  nzchng is the increase in nonzeros in the matrix that remains
!         to be factored after the current elimination
!         (usually negative).
!  nzleft is the number of nonzeros still left to be factored.
!  nspare is the space we leave at the end of the last row or
!         column whenever a row or column is being moved to the end
!         of its file.  nspare = 1 or 2 might help reduce the
!         number of file compressions when storage is tight.
!
!  The row and column ordering permutes A into the form
!
!                         ------------------------
!                          \                     |
!                           \         U1         |
!                            \                   |
!                             --------------------
!                             |\
!                             | \
!                             |  \
!             P A Q   =       |   \
!                             |    \
!                             |     --------------
!                             |     |            |
!                             |     |            |
!                             | L1  |     A2     |
!                             |     |            |
!                             |     |            |
!                             --------------------
!
!  where the block A2 is factored as  A2 = L2 U2.
!  The phases of the factorization are as follows.
!
!  Utri   is true when U1 is being determined.
!         Any column of length 1 is accepted immediately (if TPP).
!
!  Ltri   is true when L1 is being determined.
!         lu1mar exits as soon as an acceptable pivot is found
!         in a row of length 1.
!
!  spars1 is true while the density of the (modified) A2 is less
!         than the parameter dens1 = parmlu(7) = 0.3 say.
!         lu1mar searches maxcol columns and maxrow rows,
!         where  maxcol = luparm(3),  maxrow = maxcol - 1.
!         lu1mxc is used to keep the biggest element at the top
!         of all remaining columns.
!
!  spars2 is true while the density of the modified A2 is less
!         than the parameter dens2 = parmlu(8) = 0.6 say.
!         lu1mar searches maxcol columns and no rows.
!         lu1mxc could fix up only the first maxcol cols (with TPP).
!         22 Sep 2000: For simplicity, lu1mxc fixes all modified cols.
!
!  dense  is true once the density of A2 reaches dens2.
!         lu1mar searches only 1 column (the shortest).
!         lu1mxc could fix up only the first column (with TPP).
!         22 Sep 2000: For simplicity, lu1mxc fixes all modified cols.
!-----------------------------------------------------------------------------

      INTEGER ( KIND = ip_ ) :: hlen, hlenin, hops, h, i, ibest, ilast, imax,  &
                j, jbest, jlast, jmax, lpiv, k, kbest, kk, kslack, l, last,    &
                lc, lc1, lcol, ld, ldiagu, lend, leni, lenj, lfile, lfirst,    &
                lfree, limit, ll, ll1, lpivc, lpivc1, lpivc2, lpivr, lpivr1,   &
                lpivr2, lprint, lq, lq1, lq2, lr, lr1, lrow, ls, lsave, lu,    &
                lu1, mark, maxcol, maxmn, maxrow, mbest, melim, minfre, minmn, &
                mleft, mrank, ncold, nelim, nfill, nfree, nleft, nout, nrowd,  &
                nrowu, nsing, nspare, nzchng, nzleft
      INTEGER ( KIND = ip_ ) :: markc( n ), markr( m )
      REAL ( KIND = rp_ ) :: v

      nout = luparm( 1 )
      lprint = luparm( 2 )
      maxcol = luparm( 3 )
      lpiv = luparm( 6 )
      keeplu = luparm( 8 ) /= 0

!  Threshold Partial   Pivoting (normal).

      tpp = lpiv == 0

!  Threshold Rook      Pivoting

      trp = lpiv == 1

!  Threshold Complete  Pivoting.

      tcp = lpiv == 2

!  Threshold Symmetric Pivoting.

      tsp = lpiv == 3

      denslu = .FALSE.
      maxrow = maxcol - 1

!  Assume row m is last in the row file.

      ilast = m

!  Assume col n is last in the col file.

      jlast = n
      lfile = nelem
      lrow = nelem
      lcol = nelem
      minmn = MIN( m, n )
      maxmn = MAX( m, n )
      nzleft = nelem
      nspare = 1

!  Keep -Wmaybe-uninitialized happy.

      ldiagu = 0

      IF ( keeplu ) THEN
        lu1 = lena + 1

!  Store only the diagonals of U in the top of memory.

      ELSE
        ldiagu = lena - n
        lu1 = ldiagu + 1
      END IF

      ltol = parmlu( 1 )
      small = parmlu( 3 )
      uspace = parmlu( 6 )
      dens1 = parmlu( 7 )
      dens2 = parmlu( 8 )
      utri = .TRUE.
      ltri = .FALSE.
      spars1 = .FALSE.
      spars2 = .FALSE.
      dense = .FALSE.

!  12 Dec 2015: Count slacks accepted during Utri.

      kslack = 0

!  Check parameters.

      ltol = MAX( ltol, 1.0001_rp_ )
      dens1 = MIN( dens1, dens2 )

!  Initialize output parameters.
!  lenL, lenU, minlen, mersum, nUtri, nLtri, ndens1, ndens2, nrank,
!  nslack, are already initialized by lu1fac.

      lenl = 0
      lenu = 0
      minlen = 0
      mersum = 0
      nltri = 0
      nutri = 0
      ndens1 = 0
      ndens2 = 0
      nrank = 0

      lmax = zero
      umax = zero
      dumax = zero
      dumin = 1.0E+20_rp_
      IF ( nelem == 0 ) dumin = zero
      akmax = zero
      hops = 0

!  More initialization.

!  Don't worry yet about lu1mxc.

      IF ( tpp .OR. tsp ) THEN
        aijmax = zero
        aijtol = zero
        hlen = 1

!  TRP or TCP

      ELSE

!  Move biggest element to top of each column.
!  Set w(*) to mark slack columns (unit vectors).
!  12 Dec 2015: lu1fac (lu1slk) sets w(*) before lu1fad.
!  13 Dec 2015: lu1mxc fixed (empty cols caused trouble).

        CALL lu1mxc( i1, n, q, a, indc, lenc, locc )

!  call lu1slk( m, n, lena, q, iqloc, a, locc, w )

      END IF

!  Find biggest element in each row.

      IF ( trp ) THEN
        mark = 0
        CALL lu1mxr( mark, i1, m, m, n, lena, inform, a, indc, lenc, locc,     &
                     indr, lenr, locr, p, markc, markr, amaxr )
        IF ( inform > 0 ) GO TO 981
      END IF

!  Set Ha(1:Hlen) = biggest element in each column,

      IF ( tcp ) THEN

!  Hj(1:Hlen) = corresponding column indices.
!  17 Dec 2015: Allow for empty columns.

        hlen = 0
        DO kk = 1, n
          hlen = hlen + 1
          j = q( kk )
          IF ( lenc( j ) > 0 ) THEN
            lc = locc( j )
            amax = ABS( a( lc ) )
          ELSE
            amax = zero
          END IF
          ha( hlen ) = amax
          hj( hlen ) = j
          hk( j ) = hlen
        END DO

!  Build the heap, creating new Ha, Hj and setting Hk(1:Hlen).

        CALL hbuild( ha, hj, hk, hlen, hlen, hops )
      END IF

!-----------------------------------------------------------------------------
!  Start of main loop.
!-----------------------------------------------------------------------------

      mleft = m + 1
      nleft = n + 1

      DO 800 nrowu = 1, minmn

!  mktime = (nrowu / ntime) + 4
!  eltime = (nrowu / ntime) + 9

        mleft = mleft - 1
        nleft = nleft - 1

!  Bail out if there are no nonzero rows left.

        IF ( iploc( 1 ) > m ) GO TO 900

!  For TCP, the largest Aij is at the top of the heap.

        IF ( tcp ) THEN

!  Marvelously easy !

          aijmax = ha( 1 )
          akmax = MAX( akmax, aijmax )
          aijtol = aijmax / ltol
        END IF

!=============================================================================
!  Find a suitable pivot element.
!=============================================================================

        IF ( utri ) THEN

!-----------------------------------------------------------------------------
!  So far all columns have had length 1.
!  We are still looking for the (backward) triangular part of A
!  that forms the first rows and columns of U.
!  12 Dec 2015: Use nslack and kslack to choose slacks first.
!-----------------------------------------------------------------------------

          lq1 = iqloc( 1 )
          lq2 = n
          IF ( m > 1 ) lq2 = iqloc( 2 ) - 1

          IF ( kslack < nslack ) THEN
            DO lq = lq1, lq2
              j = q( lq )

!  Accept a slack

              IF ( w( j ) > zero ) THEN
                kslack = kslack + 1
                jbest = j
                lc = locc( jbest )
                ibest = indc( lc )
                abest = a( lc )
                mbest = 0
                GO TO 300
              END IF
            END DO

!  DEBUG ERROR
!  write(*,*) 'slack not found'
!  write(*,*) 'kslack, nslack =', kslack, nslack
!  stop

!  Maybe print msg

          ELSE IF ( kslack == nslack ) THEN
            IF ( lprint >= 50 ) THEN
              WRITE( nout, * ) 'Slacks ended.  nslack =', nslack
            END IF

!  So print happens once

            kslack = nslack + 1
          END IF

!  All slacks will be grabbed before we get here.

!  There are more cols of length 1.

          IF ( lq1 <= lq2 ) THEN
            IF ( tpp .OR. tsp ) THEN

!  Grab the first one.

              jbest = q( lq1 )

!  TRP or TCP    ! Scan all columns of length 1.

            ELSE
              jbest = 0

              DO lq = lq1, lq2
                j = q( lq )

!  12 Dec 2015: Slacks grabbed earlier.
!  if (w(j) > zero) then ! Accept a slack
!    jbest  = j
!    go to 250
!  end if

                lc = locc( j )
                amax = ABS( a( lc ) )
                IF ( trp ) THEN
                  i = indc( lc )
                  aijtol = amaxr( i ) / ltol
                END IF

                IF ( amax >= aijtol ) THEN
                  jbest = j
                  GO TO 250
                END IF
              END DO
            END IF

  250       IF ( jbest > 0 ) THEN
              lc = locc( jbest )
              ibest = indc( lc )
              mbest = 0
              GO TO 300
            END IF
          END IF

!  This is the end of the U triangle.
!  We will not return to this part of the code.
!  TPP and TSP call lu1mxc for the first time
!  (to move biggest element to top of each column).

          IF ( lprint >= 50 ) THEN
            WRITE( nout, 1100 ) 'Utri ended.  spars1 = true'
          END IF
          utri = .FALSE.
          ltri = .TRUE.
          spars1 = .TRUE.
          nutri = nrowu - 1
          IF ( tpp .OR. tsp ) THEN
            CALL lu1mxc( lq1, n, q, a, indc, lenc, locc )
          END IF
        END IF

        IF ( spars1 ) THEN

!-----------------------------------------------------------------------------
!  Perform a Markowitz search.
!  Search cols of length 1, then rows of length 1,
!  then   cols of length 2, then rows of length 2, etc.
!-----------------------------------------------------------------------------
!  if (TPP) then ! 12 Jun 2002: Next line disables lu1mCP below

          IF ( tpp .OR. tcp ) THEN
            CALL lu1mar( m, n, lena, maxmn, tcp, aijtol, ltol, maxcol, maxrow, &
                         ibest, jbest, mbest, a, indc, indr, p, q, lenc, lenr, &
                         locc, locr, iploc, iqloc )

          ELSE IF ( trp ) THEN
            CALL lu1mrp( m, n, lena, maxmn, ltol, maxcol, maxrow, ibest,       &
                         jbest, mbest, a, indc, indr, p, q, lenc, lenr, locc,  &
                         locr, iploc, iqloc, amaxr )

!  else if (TCP) then ! Disabled by test above
!  call lu1mCP( m    , n     , lena  , aijtol, &
!               ibest, jbest , mbest ,         &
!               a    , indc  , indr  ,         &
!               lenc , lenr  , locc  ,         &
!               Hlen , Ha    , Hj    )

          ELSE IF ( tsp ) THEN
            CALL lu1msp( m, n, lena, maxmn, ltol, maxcol, ibest, jbest, mbest, &
                         a, indc, q, locc, iqloc )
            IF ( ibest == 0 ) GO TO 990
          END IF

          IF ( ltri ) THEN

!  So far all rows have had length 1.
!  We are still looking for the (forward) triangle of A
!  that forms the first rows and columns of L.

            IF ( mbest > 0 ) THEN
              ltri = .FALSE.
              nltri = nrowu - 1 - nutri
              IF ( lprint >= 50 ) THEN
                WRITE( nout, 1100 ) 'Ltri ended.'
              END IF
            END IF

!  See if what's left is as dense as dens1.

          ELSE

            IF ( REAL( nzleft, KIND = rp_ ) >=                          &
                 ( dens1 * REAL( mleft, KIND = rp_ ) )                    &
                   * REAL( nleft, KIND = rp_ ) ) THEN
              spars1 = .FALSE.
              spars2 = .TRUE.
              ndens1 = nleft
              maxrow = 0
              IF ( lprint >= 50 ) THEN
                WRITE( nout, 1100 ) 'spars1 ended.  spars2 = true'
              END IF
            END IF
          END IF

        ELSE IF ( spars2 .OR. dense ) THEN

!-----------------------------------------------------------------------------
!  Perform a restricted Markowitz search,
!  looking at only the first maxcol columns.  (maxrow = 0.)
!-----------------------------------------------------------------------------
!  if (TPP) then ! 12 Jun 2002: Next line disables lu1mCP below

          IF ( tpp .OR. tcp ) THEN
            CALL lu1mar( m, n, lena, maxmn, tcp, aijtol, ltol, maxcol, maxrow, &
                         ibest, jbest, mbest, a, indc, indr, p, q, lenc, lenr, &
                         locc, locr, iploc, iqloc )

          ELSE IF ( trp ) THEN
            CALL lu1mrp( m, n, lena, maxmn, ltol, maxcol, maxrow, ibest,       &
                         jbest, mbest, a, indc, indr, p, q, lenc, lenr, locc,  &
                         locr, iploc, iqloc, amaxr )

!  else if (TCP) then ! Disabled by test above
!  call lu1mCP( m    , n     , lena  , aijtol, &
!               ibest, jbest , mbest ,         &
!               a    , indc  , indr  ,         &
!               lenc , lenr  , locc  ,         &
!               Hlen , Ha    , Hj    )

          ELSE IF ( tsp ) THEN
            CALL lu1msp( m, n, lena, maxmn, ltol, maxcol, ibest, jbest, mbest, &
                         a, indc, q, locc, iqloc )
            IF ( ibest == 0 ) GO TO 985
          END IF

!  See if what's left is as dense as dens2.

          IF ( spars2 ) THEN
            IF ( REAL( nzleft, KIND = rp_ ) >=                          &
                 ( dens2 * REAL( mleft, KIND = rp_ ) )                    &
                   * REAL( nleft, KIND = rp_ ) ) THEN
              spars2 = .FALSE.
              dense = .TRUE.
              ndens2 = nleft
              maxcol = 1
              IF ( lprint >= 50 ) THEN
                WRITE( nout, 1100 ) 'spars2 ended.  dense = true'
              END IF
            END IF
          END IF
        END IF

!-----------------------------------------------------------------------------
!  See if we can finish quickly.
!-----------------------------------------------------------------------------

        IF ( dense ) THEN
          lend = mleft * nleft
          nfree = lu1 - 1

!  28 Sep 2015: Change 2 to 3 for safety.

          IF ( nfree >= 3 * lend ) THEN

!  There is room to treat the remaining matrix as
!  a dense matrix D.
!  We may have to compress the column file first.
!  12 Nov 1999: D used to be put at the
!               beginning of free storage (lD = lcol + 1).
!               Now put it at the end     (lD = lu1 - lenD)
!               so the left-shift in lu1ful will not
!               involve overlapping storage
!               (fatal with parallel dcopy).

            denslu = .TRUE.
            ndens2 = nleft
            ld = lu1 - lend
            IF ( lcol >= ld ) THEN
              CALL lu1rec( n, .TRUE., luparm, lcol, jlast, lena, a, indc,      &
                           lenc, locc )
              lfile = lcol
            END IF

            GO TO 900
          END IF
        END IF

!=============================================================================
!  The best aij has been found.
!  The pivot row ibest and the pivot column jbest
!  define a dense matrix D of size nrowd x ncold.
!=============================================================================

  300   ncold = lenr( ibest )
        nrowd = lenc( jbest )
        melim = nrowd - 1
        nelim = ncold - 1
        mersum = mersum + mbest
        lenl = lenl + melim
        lenu = lenu + ncold
        IF ( lprint >= 50 ) THEN
          IF ( nrowu == 1 ) THEN
            WRITE( nout, 1100 ) 'lu1fad debug:'
          END IF
          IF ( tpp .OR. trp .OR. tsp ) THEN
            WRITE( nout, 1200 ) nrowu, ibest, jbest, nrowd, ncold

!  TCP

          ELSE
            jmax = hj( 1 )
            imax = indc( locc( jmax ) )
            WRITE( nout, 1200 ) nrowu, ibest, jbest, nrowd, ncold, imax, jmax, &
                   aijmax
          END IF
        END IF

!=============================================================================
!  Allocate storage for the next column of  L  and next row of  U.
!  Initially the top of a, indc, indr are used as follows:
!
!             ncold       melim       ncold        melim
!
!  a      |...........|...........|ujbest..ujn|li1......lim|
!
!  indc   |...........|  lenr(i)  |  lenc(j)  |  markl(i)  |
!
!  indr   |...........| iqloc(i)  |  jfill(j) |  ifill(i)  |
!
!        ^           ^             ^           ^            ^
!        lfree   lsave             lu1         ll1          oldlu1
!
!  Later the correct indices are inserted:
!
!  indc   |           |           |           |i1........im|
!
!  indr   |           |           |jbest....jn|ibest..ibest|
!
!=============================================================================

        IF ( keeplu ) THEN

!  relax

        ELSE

!  Always point to the top spot.
!  Only the current column of L and row of U will
!  take up space, overwriting the previous ones.

          lu1 = ldiagu + 1
        END IF
        ll1 = lu1 - melim
        lu1 = ll1 - ncold
        lsave = lu1 - nrowd
        lfree = lsave - ncold

!  Make sure the column file has room.
!  Also force a compression if its length exceeds a certain limit.

        limit = INT( uspace * REAL( lfile ) ) + m + n + 1000
        minfre = ncold + melim
        nfree = lfree - lcol
        IF ( nfree < minfre .OR. lcol > limit ) THEN
          CALL lu1rec( n, .TRUE., luparm, lcol, jlast, lena, a, indc, lenc,    &
                       locc )
          lfile = lcol
          nfree = lfree - lcol
          IF ( nfree < minfre ) GO TO 970
        END IF

!  Make sure the row file has room.

        minfre = melim + ncold
        nfree = lfree - lrow
        IF ( nfree < minfre .OR. lrow > limit ) THEN
          CALL lu1rec( m, .FALSE., luparm, lrow, ilast, lena, a, indr, lenr,   &
                       locr )
          lfile = lrow
          nfree = lfree - lrow
          IF ( nfree < minfre ) GO TO 970
        END IF

!=============================================================================
!  Move the pivot element to the front of its row
!  and to the top of its column.
!=============================================================================

        lpivr = locr( ibest )
        lpivr1 = lpivr + 1
        lpivr2 = lpivr + nelim

        DO l = lpivr, lpivr2
          IF ( indr( l ) == jbest ) EXIT
        END DO

        indr( l ) = indr( lpivr )
        indr( lpivr ) = jbest

        lpivc = locc( jbest )
        lpivc1 = lpivc + 1
        lpivc2 = lpivc + melim

        DO l = lpivc, lpivc2
          IF ( indc( l ) == ibest ) EXIT
        END DO

        indc( l ) = indc( lpivc )
        indc( lpivc ) = ibest
        abest = a( l )
        a( l ) = a( lpivc )
        a( lpivc ) = abest

        IF ( keeplu ) THEN

!  relax

        ELSE

!  Store just the diagonal of U, in natural order.
!  !!   a(ldiagU + nrowu) = abest ! This was in pivot order.

          a( ldiagu + jbest ) = abest
        END IF

!=============================================================================
!  Delete pivot col from heap.
!  Hk tells us where it is in the heap.
!=============================================================================

        IF ( tcp ) THEN
          kbest = hk( jbest )
          hlenin = hlen
          CALL hdelete( ha, hj, hk, hlenin, hlen, n, kbest, h )
          hops = hops + h
        END IF

!=============================================================================
!  Delete the pivot row from the column file
!  and store it as the next row of  U.
!  Set indr(lu) = 0    to initialize jfill ptrs on columns of D,
!      indc(lu) = lenj to save the original column lengths.
!=============================================================================

        a( lu1 ) = abest
        indr( lu1 ) = jbest
        indc( lu1 ) = nrowd
        lu = lu1

        diag = ABS( abest )
        umax = MAX( umax, diag )
        dumax = MAX( dumax, diag )
        dumin = MIN( dumin, diag )

        DO lr = lpivr1, lpivr2
          lu = lu + 1
          j = indr( lr )
          lenj = lenc( j )
          lenc( j ) = lenj - 1
          lc1 = locc( j )
          last = lc1 + lenc( j )

          DO l = lc1, last
            IF ( indc( l ) == ibest ) EXIT
          END DO

          a( lu ) = a( l )
          indr( lu ) = 0
          indc( lu ) = lenj
          umax = MAX( umax, ABS( a( lu ) ) )
          a( l ) = a( last )
          indc( l ) = indc( last )

!  Free entry

          indc( last ) = 0
          IF ( j == jlast ) lcol = lcol - 1
        END DO

!=============================================================================
!  Delete the pivot column from the row file
!  and store the nonzeros of the next column of  L.
!  Set  indc(ll) = 0      to initialize markl(*) markers,
!  indr(ll) = 0           to initialize ifill(*) row fill-in cntrs,
!  indc(ls) = leni        to save the original row lengths,
!  indr(ls) = iqloc(i)    to save parts of  iqloc(*),
!  iqloc(i) = lsave - ls  to point to the nonzeros of  L
!           = -1, -2, -3, ... in mark(*).
!=============================================================================

        indc( lsave ) = ncold
        IF ( melim == 0 ) GO TO 700

        ll = ll1 - 1
        ls = lsave
        abest = one / abest

        DO lc = lpivc1, lpivc2
          ll = ll + 1
          ls = ls + 1
          i = indc( lc )
          leni = lenr( i )
          lenr( i ) = leni - 1
          lr1 = locr( i )
          last = lr1 + lenr( i )

          DO l = lr1, last
            IF ( indr( l ) == jbest ) EXIT
          END DO

          indr( l ) = indr( last )

!  Free entry

          indr( last ) = 0
          IF ( i == ilast ) lrow = lrow - 1

          a( ll ) = - a( lc ) * abest
          lij = ABS( a( ll ) )
          lmax = MAX( lmax, lij )

!  !!!! DEBUG
!  if (Lij > Ltol) then
!  write( *  ,*) ' Big Lij!!!', nrowu
!  write(nout,*) ' Big Lij!!!', nrowu
!  end if

          indc( ll ) = 0
          indr( ll ) = 0
          indc( ls ) = leni
          indr( ls ) = iqloc( i )
          iqloc( i ) = lsave - ls
        END DO

!=============================================================================
!  Do the Gaussian elimination.
!  This involves adding a multiple of the pivot column
!  to all other columns in the pivot row.
!
!  Sometimes more than one call to lu1gau is needed to allow
!  compression of the column file.
!  lfirst  says which column the elimination should start with.
!  minfre  is a bound on the storage needed for any one column.
!  lu      points to off-diagonals of u.
!  nfill   keeps track of pending fill-in in the row file.
!=============================================================================

        IF ( nelim == 0 ) GO TO 700
        lfirst = lpivr1
        minfre = mleft + nspare
        lu = 1
        nfill = 0

  400   CALL lu1gau( m, melim, ncold, nspare, small, lpivc1, lpivc2, lfirst,   &
                     lpivr2, lfree, minfre, ilast, jlast, lrow, lcol, lu,      &
                     nfill, a, indc, indr, lenc, lenr, locc, locr, iqloc,      &
                     a( ll1 ), indc( ll1 ), a( lu1 ), indr( ll1 ), indr( lu1 ) )

        IF ( lfirst > 0 ) THEN

!  The elimination was interrupted.
!  Compress the column file and try again.
!  lfirst, lu and nfill have appropriate new values.

          CALL lu1rec( n, .TRUE., luparm, lcol, jlast, lena, a, indc, lenc,    &
                       locc )
          lfile = lcol
          lpivc = locc( jbest )
          lpivc1 = lpivc + 1
          lpivc2 = lpivc + melim
          nfree = lfree - lcol
          IF ( nfree < minfre ) GO TO 970
          GO TO 400
        END IF

!=============================================================================
!  The column file has been fully updated.
!  Deal with any pending fill-in in the row file.
!=============================================================================

        IF ( nfill > 0 ) THEN

!  Compress the row file if necessary.
!  lu1gau has set nfill to be the number of pending fill-ins
!  plus the current length of any rows that need to be moved.

          minfre = nfill
          nfree = lfree - lrow
          IF ( nfree < minfre ) THEN
            CALL lu1rec( m, .FALSE., luparm, lrow, ilast, lena, a, indr, lenr, &
                         locr )
            lfile = lrow
            lpivr = locr( ibest )
            lpivr1 = lpivr + 1
            lpivr2 = lpivr + nelim
            nfree = lfree - lrow
            IF ( nfree < minfre ) GO TO 970
          END IF

!  Move rows that have pending fill-in to end of the row file.
!  Then insert the fill-in.

          CALL lu1pen( m, melim, ncold, nspare, ilast, lpivc1, lpivc2, lpivr1, &
                       lpivr2, lrow, lenc, lenr, locc, locr, indc, indr,       &
                       indr( ll1 ), indr( lu1 ) )
        END IF

!=============================================================================
!  Restore the saved values of iqloc.
!  Insert the correct indices for the col of L and the row of U.
!=============================================================================

  700   lenr( ibest ) = 0
        lenc( jbest ) = 0

        ll = ll1 - 1
        ls = lsave

        DO lc = lpivc1, lpivc2
          ll = ll + 1
          ls = ls + 1
          i = indc( lc )
          iqloc( i ) = indr( ls )
          indc( ll ) = i
          indr( ll ) = ibest
        END DO

        lu = lu1 - 1

        DO lr = lpivr, lpivr2
          lu = lu + 1
          indr( lu ) = indr( lr )
        END DO

!=============================================================================
!  Free the space occupied by the pivot row
!  and update the column permutation.
!  Then free the space occupied by the pivot column
!  and update the row permutation.
!
!  nzchng is found in both calls to lu1pq2, but we use it only
!  after the second.
!=============================================================================

        CALL lu1pq2( ncold, nzchng, indr( lpivr ), indc( lu1 ), lenc, iqloc,   &
                     q, iqinv )

        CALL lu1pq2( nrowd, nzchng, indc( lpivc ), indc( lsave ), lenr, iploc, &
                     p, ipinv )

        nzleft = nzleft + nzchng

!=============================================================================
!  lu1mxr resets Amaxr(i) in each modified row i.
!  lu1mxc moves the largest aij to the top of each modified col j.
!  28 Jun 2002: Note that cols of L have an implicit diag of 1.0,
!               so lu1mxr is called with ll1, not ll1+1, whereas
!               lu1mxc is called with             lu1+1.
!=============================================================================

        IF ( utri .AND. tpp ) THEN

!  Relax -- we're not keeping big elements at the top yet.

        ELSE
          IF ( trp .AND. melim > 0 ) THEN

!  Beware: The parts of p that we need are in indc(ll1:ll)
!  28 Sep 2015: inform is now an output.

            mark = mark + 1
            CALL lu1mxr( mark, ll1, ll, m, n, lena, inform, a, indc, lenc,     &
                         locc, indr, lenr, locr, indc, markc, markr, amaxr )

!  ^^^^  Here are the p(k1:k2) needed by lu1mxr.

            IF ( inform > 0 ) GO TO 981
          END IF

          IF ( nelim > 0 ) THEN
            CALL lu1mxc( lu1 + 1, lu, indr, a, indc, lenc, locc )

!  Update modified columns in heap

            IF ( tcp ) THEN

!  20 Dec 2015: Allow for empty columns.

              DO kk = lu1 + 1, lu
                j = indr( kk )
                k = hk( j )
                IF ( lenc( j ) > 0 ) THEN

!  Biggest aij in column j

                  v = ABS( a( locc( j ) ) )
                ELSE
                  v = zero
                END IF
                CALL hchange( ha, hj, hk, hlen, n, k, v, j, h )
                hops = hops + h
              END DO
            END IF
          END IF
        END IF

!=============================================================================
!  Negate lengths of pivot row and column so they will be
!  eliminated during compressions.
!=============================================================================

        lenr( ibest ) = - ncold
        lenc( jbest ) = - nrowd

!  Test for fatal bug: row or column lists overwriting L and U.

        IF ( lrow > lsave ) GO TO 980
        IF ( lcol > lsave ) GO TO 980

!  Reset the file lengths if pivot row or col was at the end.

        IF ( ibest == ilast ) THEN
          lrow = locr( ibest )
        END IF

        IF ( jbest == jlast ) THEN
          lcol = locc( jbest )
        END IF
  800 END DO

!-----------------------------------------------------------------------------
!  End of main loop.
!-----------------------------------------------------------------------------

!-----------------------------------------------------------------------------
!  Normal exit.
!  Move empty rows and cols to the end of p, q.
!  Then finish with a dense LU if necessary.
!-----------------------------------------------------------------------------

  900 inform = 0
      CALL lu1pq3( m, lenr, p, ipinv, mrank )
      CALL lu1pq3( n, lenc, q, iqinv, nrank )
      nrank = MIN( mrank, nrank )

      IF ( denslu ) THEN
        CALL lu1ful( m, n, lena, lend, lu1, tpp, mleft, nleft, nrank, nrowu,   &
                     lenl, lenu, nsing, keeplu, small, a, a( ld ), indc, indr, &
                     p, q, lenc, lenr, locc, ipinv, locr )

!  ***     21 Dec 1994: Bug in next line.
!  ***     nrank  = nrank - nsing.  Changed to next line:
!  ***     nrank  = minmn - nsing

!  ***     26 Mar 2006: Previous line caused bug with m<n and nsing>0.
!  Don't mess with nrank any more.  Let end of lu1fac handle it.

      END IF

      minlen = lenl + lenu + 2 * ( m + n )
      GO TO 990

!  Not enough space free after a compress.
!  Set  minlen  to an estimate of the necessary value of  lena.

  970 inform = 7
      minlen = lena + lfile + 2 * ( m + n )
      GO TO 990

!  Fatal error.  This will never happen!
!  (Famous last words.)

  980 inform = 8
      GO TO 990

!  Fatal error in lu1mxr.  This will never happen!

  981 inform = 10
      GO TO 990

!  Fatal error with TSP.  Diagonal pivot not found.

  985 inform = 9

!  Exit.

  990 RETURN

 1100 FORMAT( / 1x, a )
 1200 FORMAT( ' nrowu', i7, '   i,jbest', 2i7, '   nrowd,ncold', 2i6,          &
              '   i,jmax', 2i7, '   aijmax', es10.2 )

!  End of subroutine lu1fad

     END SUBROUTINE lu1fad

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*-  L U 1 G A U   S U B R O U T I N E  *-*-*-*-*-*-*-*-*-*-*

     SUBROUTINE lu1gau( m, melim, ncold, nspare, small, lpivc1, lpivc2,        &
                        lfirst, lpivr2, lfree, minfre, ilast, jlast, lrow,     &
                        lcol, lu, nfill, a, indc, indr, lenc, lenr, locc,      &
                        locr, mark, al, markl, au, ifill, jfill )

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: m, melim, ncold, nspare, lpivc1, &
                lpivc2, lpivr2, lfree, minfre
      INTEGER ( KIND = ip_ ), INTENT( IN ) :: locr( * ), mark( * )
      REAL ( KIND = rp_ ), INTENT( IN ) :: small
      REAL ( KIND = rp_ ), INTENT( IN ) :: al( melim ), au( ncold )

      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: ilast, jlast, lfirst, lrow,   &
                lcol, lu, nfill
      REAL ( KIND = rp_ ), INTENT( INOUT ) :: a( * )
      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: locc( * ), indc( * ),         &
                indr( * ), lenc( * ), lenr( * ), markl( melim ),               &
                ifill( melim ), jfill( ncold )

!-----------------------------------------------------------------------------
!  lu1gau does most of the work for each step of
!  Gaussian elimination.
!  A multiple of the pivot column is added to each other column j
!  in the pivot row.  The column list is fully updated.
!  The row list is updated if there is room, but some fill-ins may
!  remain, as indicated by ifill and jfill.
!
!  Input:
!  ilast    is the row    at the end of the row    list.
!  jlast    is the column at the end of the column list.
!  lfirst   is the first column to be processed.
!  lu + 1   is the corresponding element of U in au(*).
!  nfill    keeps track of pending fill-in.
!  a(*)     contains the nonzeros for each column j.
!  indc(*)  contains the row indices for each column j.
!  al(*)    contains the new column of L.  A multiple of it is
!           used to modify each column.
!  mark(*)  has been set to -1, -2, -3, ... in the rows
!           corresponding to nonzero 1, 2, 3, ... of the col of L.
!  au(*)    contains the new row of U.  Each nonzero gives the
!           required multiple of the column of L.
!
!  Workspace:
!  markl(*) marks the nonzeros of L actually used.
!           (A different mark, namely j, is used for each column.)
!
!  Output:
!  ilast     New last row    in the row    list.
!  jlast     New last column in the column list.
!  lfirst    = 0 if all columns were completed,
!            > 0 otherwise.
!  lu        returns the position of the last nonzero of U
!            actually used, in case we come back in again.
!  nfill     keeps track of the total extra space needed in the
!            row file.
!  ifill(ll) counts pending fill-in for rows involved in the new
!            column of L.
!  jfill(lu) marks the first pending fill-in stored in columns
!            involved in the new row of U.
!
!  16 Apr 1989: First version of lu1gau.
!  23 Apr 1989: lfirst, lu, nfill are now input and output
!               to allow re-entry if elimination is interrupted.
!  23 Mar 2001: Introduced ilast, jlast.
!  27 Mar 2001: Allow fill-in "in situ" if there is already room
!               up to but NOT INCLUDING the end of the
!               row or column file.
!               Seems safe way to avoid overwriting empty rows/cols
!               at the end.  (May not be needed though, now that we
!               have ilast and jlast.)
!
!  10 Jan 2010: First f90 version.
!  28 Feb 2010: Declare intent and local variables.
!-----------------------------------------------------------------------------

!  Local variables

      LOGICAL :: atend
      INTEGER ( KIND = ip_ ) :: i, j, k, l, l1, l2, last, lc, lc1, lc2, leni,  &
                lenj, ll, lr, lr1, lrep, ndone, ndrop, nfree
      REAL ( KIND = rp_ ) :: aij, uj

      DO 600 lr = lfirst, lpivr2
        j = indr( lr )
        lenj = lenc( j )
        nfree = lfree - lcol
        IF ( nfree < minfre ) GO TO 900

!-----------------------------------------------------------------------------
!  Inner loop to modify existing nonzeros in column  j.
!  The "do l = lc1, lc2" loop performs most of the arithmetic
!  involved in the whole LU factorization.
!  ndone  counts how many multipliers were used.
!  ndrop  counts how many modified nonzeros are negligibly small.
!-----------------------------------------------------------------------------

        lu = lu + 1
        uj = au( lu )
        lc1 = locc( j )
        lc2 = lc1 + lenj - 1
        atend = j == jlast
        ndone = 0
        IF ( lenj == 0 ) GO TO 500

        ndrop = 0

        DO l = lc1, lc2
          i = indc( l )
          ll = - mark( i )
          IF ( ll > 0 ) THEN
            ndone = ndone + 1
            markl( ll ) = j
            a( l ) = a( l ) + al( ll ) * uj
            IF ( ABS( a( l ) ) <= small ) THEN
              ndrop = ndrop + 1
            END IF
          END IF
        END DO

!-----------------------------------------------------------------------------
!  Remove any negligible modified nonzeros from both
!  the column file and the row file.
!-----------------------------------------------------------------------------

        IF ( ndrop == 0 ) GO TO 500
        k = lc1

        DO l = lc1, lc2
          i = indc( l )
          IF ( ABS( a( l ) ) > small ) THEN
            a( k ) = a( l )
            indc( k ) = i
            k = k + 1
            CYCLE
          END IF

!  Delete the nonzero from the row file.

          lenj = lenj - 1
          lenr( i ) = lenr( i ) - 1
          lr1 = locr( i )
          last = lr1 + lenr( i )

          DO lrep = lr1, last
            IF ( indr( lrep ) == j ) EXIT
          END DO

          indr( lrep ) = indr( last )
          indr( last ) = 0
          IF ( i == ilast ) lrow = lrow - 1
        END DO

!  Free the deleted elements from the column file.

        DO l = k, lc2
          indc( l ) = 0
        END DO
        IF ( atend ) lcol = k - 1

!-----------------------------------------------------------------------------
!  Deal with the fill-in in column j.
!-----------------------------------------------------------------------------

  500   IF ( ndone == melim ) GO TO 590

!  See if column j already has room for the fill-in.

        IF ( atend ) GO TO 540
        last = lc1 + lenj - 1
        l1 = last + 1
        l2 = last + ( melim - ndone )

!  27 Mar 2001: Be sure it's not at or past end of the col file.

        IF ( l2 >= lcol ) GO TO 520

        DO l = l1, l2
          IF ( indc( l ) /= 0 ) GO TO 520
        END DO
        GO TO 540

!  We must move column j to the end of the column file.
!  First, leave some spare room at the end of the
!  current last column.
!  14 Jul 2015: (William Gandler) Fix deceptive loop
!               do l = lcol + 1, lcol + nspare
!                  lcol    = l

  520   l1 = lcol + 1
        l2 = lcol + nspare
        DO l = l1, l2

!   lcol    = l
!  Spare space is free.

          indc( l ) = 0
        END DO
        lcol = l2

        atend = .TRUE.
        jlast = j
        l1 = lc1
        lc1 = lcol + 1
        locc( j ) = lc1

        DO l = l1, last
          lcol = lcol + 1
          a( lcol ) = a( l )
          indc( lcol ) = indc( l )

!  Free space.

          indc( l ) = 0
        END DO

!-----------------------------------------------------------------------------
!  Inner loop for the fill-in in column j.
!  This is usually not very expensive.
!-----------------------------------------------------------------------------

  540   last = lc1 + lenj - 1
        ll = 0

        DO lc = lpivc1, lpivc2
          ll = ll + 1
          IF ( markl( ll ) == j ) CYCLE
          aij = al( ll ) * uj
          IF ( ABS( aij ) <= small ) CYCLE
          lenj = lenj + 1
          last = last + 1
          a( last ) = aij
          i = indc( lc )
          indc( last ) = i
          leni = lenr( i )

!  Add 1 fill-in to row i if there is already room.
!  27 Mar 2001: Be sure it's not at or past the end
!  of the row file.

          l = locr( i ) + leni
          IF ( l < lrow .AND. indr( l ) <= 0 ) THEN
            indr( l ) = j
            lenr( i ) = leni + 1
          ELSE

!  Row i does not have room for the fill-in.
!  Increment ifill(ll) to count how often this has
!  happened to row i.  Also, add m to the row index
!  indc(last) in column j to mark it as a fill-in that is
!  still pending.

!  If this is the first pending fill-in for row i,
!  nfill includes the current length of row i
!  (since the whole row has to be moved later).

!  If this is the first pending fill-in for column j,
!  jfill(lu) records the current length of column j
!  (to shorten the search for pending fill-ins later).

            IF ( ifill( ll ) == 0 ) nfill = nfill + leni + nspare
            IF ( jfill( lu ) == 0 ) jfill( lu ) = lenj
            nfill = nfill + 1
            ifill( ll ) = ifill( ll ) + 1
            indc( last ) = m + i
          END IF
        END DO

        IF ( atend ) lcol = last

!  End loop for column  j.  Store its final length.

  590   lenc( j ) = lenj
  600 END DO

!  Successful completion.

      lfirst = 0
      RETURN

!  Interruption.  We have to come back in after the
!  column file is compressed.  Give lfirst a new value.
!  lu and nfill will retain their current values.

  900 lfirst = lr
      RETURN

!  End of subroutine lu1gau

     END SUBROUTINE lu1gau

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*-  L U 1 M A R   S U B R O U T I N E  *-*-*-*-*-*-*-*-*-*-*

     SUBROUTINE lu1mar( m, n, lena, maxmn, tcp, aijtol, ltol, maxcol, maxrow,  &
                        ibest, jbest, mbest, a, indc, indr, p, q, lenc, lenr,  &
                        locc, locr, iploc, iqloc )

!  Dummy arguments

      LOGICAL, INTENT( IN ) :: tcp
      INTEGER ( KIND = ip_ ), INTENT( IN ) :: m, n, lena, maxmn, maxcol, maxrow
      REAL ( KIND = rp_ ), INTENT( IN ) :: aijtol, ltol, a( lena )
      INTEGER ( KIND = ip_ ), INTENT( IN ) :: indc( lena ), indr( lena ),      &
                p( m ), q( n ), lenc( n ), lenr( m ), iploc( n ), iqloc( m ),  &
                locc( n ), locr( m )
      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: ibest, jbest, mbest

!-----------------------------------------------------------------------------
!  lu1mar  uses a Markowitz criterion to select a pivot element
!  for the next stage of a sparse LU factorization,
!  subject to a Threshold Partial Pivoting stability criterion (TPP)
!  that bounds the elements of L.
!
!  00 Jan 1986: Version documented in LUSOL paper:
!               Gill, Murray, Saunders and Wright (1987),
!               "Maintaining LU factors of a general sparse matrix",
!               Linear algebra and its applications 88/89, 239-270.
!
!  02 Feb 1989: Following Suhl and Aittoniemi (1987), the largest
!               element in each column is now kept at the start of
!               the column, i.e. in position locc(j) of a and indc.
!               This should speed up the Markowitz searches.
!
!  26 Apr 1989: Both columns and rows searched during spars1 phase.
!               Only columns searched during spars2 phase.
!               maxtie replaced by maxcol and maxrow.
!  05 Nov 1993: Initializing  "mbest = m * n"  wasn't big enough when
!               m = 10, n = 3, and last column had 7 nonzeros.
!  09 Feb 1994: Realised that "mbest = maxmn * maxmn" might overflow.
!               Changed to    "mbest = maxmn * 1000".
!  27 Apr 2000: On large example from Todd Munson,
!               that allowed  "if (mbest .le. nz1**2) go to 900"
!               to exit before any pivot had been found.
!               Introduced kbest = mbest / nz1.
!               Most pivots can be rejected with no integer(ip) multiply.
!               True merit is evaluated only if it's as good as the
!               best so far (or better).  There should be no danger
!               of integer(ip) overflow unless A is incredibly
!               large and dense.
!
!  10 Sep 2000  TCP, aijtol added for Threshold Complete Pivoting.
!
!  10 Jan 2010: First f90 version.
!  12 Dec 2011: Declare intent.
!-----------------------------------------------------------------------------

!  Local variables

      INTEGER ( KIND = ip_ ) :: i, j, kbest, lc, lc1, lc2, len1, lp, lp1, lp2, &
                lq, lq1, lq2, lr, lr1, lr2, merit, ncol, nrow, nz, nz1
      REAL ( KIND = rp_ ) :: abest, aij, amax, cmax, lbest
      REAL ( KIND = rp_ ), PARAMETER :: gamma = 2.0_rp_

!  gamma  is "gamma" in the tie-breaking rule TB4 in the LUSOL paper.

!-----------------------------------------------------------------------------
!  Search cols of length nz = 1, then rows of length nz = 1,
!  then   cols of length nz = 2, then rows of length nz = 2, etc.
!-----------------------------------------------------------------------------

      abest = zero
      lbest = zero
      ibest = 0
      kbest = maxmn + 1
      mbest = - 1
      ncol = 0
      nrow = 0
      nz1 = 0

      nzs: DO nz = 1, maxmn

!  nz1    = nz - 1
!  if (mbest .le. nz1**2) go to 900

        IF ( kbest <= nz1 ) EXIT nzs
        IF ( ibest > 0 ) THEN
          IF ( ncol >= maxcol ) GO TO 200
        END IF
        IF ( nz > m ) GO TO 200

!-----------------------------------------------------------------------------
!  Search the set of columns of length  nz.
!-----------------------------------------------------------------------------

        lq1 = iqloc( nz )
        lq2 = n
        IF ( nz < m ) lq2 = iqloc( nz + 1 ) - 1

        cols: DO lq = lq1, lq2
          ncol = ncol + 1
          j = q( lq )
          lc1 = locc( j )
          lc2 = lc1 + nz1
          amax = ABS( a( lc1 ) )

!  Test all aijs in this column.
!  amax is the largest element (the first in the column).
!  cmax is the largest multiplier if aij becomes pivot.

          IF ( tcp ) THEN

!  Nothing in whole column

            IF ( amax < aijtol ) CYCLE cols
          END IF

          colj: DO lc = lc1, lc2
            i = indc( lc )
            len1 = lenr( i ) - 1

!  merit  = nz1 * len1
!  if (merit > mbest) cycle

            IF ( len1 > kbest ) CYCLE colj

!  aij  has a promising merit.
!  Apply the stability test.
!  We require  aij  to be sufficiently large compared to
!  all other nonzeros in column  j.  This is equivalent
!  to requiring cmax to be bounded by Ltol.

            IF ( lc == lc1 ) THEN

!  This is the maximum element, amax.
!  Find the biggest element in the rest of the column
!  and hence get cmax.  We know cmax .le. 1, but
!  we still want it exactly in order to break ties.
!  27 Apr 2002: Settle for cmax = 1.

              aij = amax
              cmax = one

!  cmax   = zero
!  do 140 l = lc1 + 1, lc2
!  cmax  = max( cmax, abs( a(l) ) )
!  140            continue
!  cmax   = cmax / amax

            ELSE

!  aij is not the biggest element, so cmax >= 1.
!  Bail out if cmax will be too big.

              aij = ABS( a( lc ) )

!  Absolute test for Complete Pivoting

              IF ( tcp ) THEN
                IF ( aij < aijtol ) CYCLE colj

!  !! TPP

              ELSE
                IF ( aij * ltol < amax ) CYCLE colj
              END IF
              cmax = amax / aij
            END IF

!  aij  is big enough.  Its maximum multiplier is cmax.

            merit = nz1 * len1
            IF ( merit == mbest ) THEN

!  Break ties.
!  (Initializing mbest < 0 prevents getting here if
!  nothing has been found yet.)
!  In this version we minimize cmax
!  but if it is already small we maximize the pivot.

              IF ( lbest <= gamma .AND. cmax <= gamma ) THEN
                IF ( abest >= aij ) CYCLE colj
              ELSE
                IF ( lbest <= cmax ) CYCLE colj
              END IF
            END IF

!  aij  is the best pivot so far.

            ibest = i
            jbest = j
            kbest = len1
            mbest = merit
            abest = aij
            lbest = cmax
            IF ( nz == 1 ) EXIT nzs
          END DO colj

!  Finished with that column.

          IF ( ibest > 0 ) THEN
            IF ( ncol >= maxcol ) EXIT cols
          END IF
        END DO cols

!-----------------------------------------------------------------------------
!  Search the set of rows of length  nz.
!-----------------------------------------------------------------------------
!  200  if (mbest .le. nz*nz1) go to 900

  200   IF ( kbest <= nz ) EXIT nzs
        IF ( ibest > 0 ) THEN
          IF ( nrow >= maxrow ) GO TO 290
        END IF
        IF ( nz > n ) GO TO 290

        lp1 = iploc( nz )
        lp2 = m
        IF ( nz < n ) lp2 = iploc( nz + 1 ) - 1

        rows: DO lp = lp1, lp2
          nrow = nrow + 1
          i = p( lp )
          lr1 = locr( i )
          lr2 = lr1 + nz1

          rowi: DO lr = lr1, lr2
            j = indr( lr )
            len1 = lenc( j ) - 1

!  merit  = nz1 * len1
!  if (merit > mbest) cycle

            IF ( len1 > kbest ) CYCLE rowi

!  aij  has a promising merit.
!  Find where  aij  is in column  j.

            lc1 = locc( j )
            lc2 = lc1 + len1
            amax = ABS( a( lc1 ) )
            DO lc = lc1, lc2
              IF ( indc( lc ) == i ) EXIT
            END DO

!  Apply the same stability test as above.

            aij = ABS( a( lc ) )

!  !! Absolute test for Complete Pivoting

            IF ( tcp ) THEN
              IF ( aij < aijtol ) CYCLE rowi
            END IF

            IF ( lc == lc1 ) THEN

!  This is the maximum element, amax.
!  Find the biggest element in the rest of the column
!  and hence get cmax.  We know cmax .le. 1, but
!  we still want it exactly in order to break ties.
!  27 Apr 2002: Settle for cmax = 1.

              cmax = one

!  cmax   = zero
!      do 240 l = lc1 + 1, lc2
!         cmax  = max( cmax, abs( a(l) ) )
!  240 continue
!  cmax   = cmax / amax

            ELSE

!  aij is not the biggest element, so cmax .ge. 1.
!  Bail out if cmax will be too big.

              IF ( tcp ) THEN

!  relax

              ELSE
                IF ( aij * ltol < amax ) CYCLE rowi
              END IF
              cmax = amax / aij
            END IF

!  aij  is big enough.  Its maximum multiplier is cmax.

            merit = nz1 * len1
            IF ( merit == mbest ) THEN

!  Break ties as before.
!  (Initializing mbest < 0 prevents getting here if
!  nothing has been found yet.)

              IF ( lbest <= gamma .AND. cmax <= gamma ) THEN
                IF ( abest >= aij ) CYCLE rowi
              ELSE
                IF ( lbest <= cmax ) CYCLE rowi
              END IF
            END IF

!  aij  is the best pivot so far.

            ibest = i
            jbest = j
            kbest = len1
            mbest = merit
            abest = aij
            lbest = cmax
            IF ( nz == 1 ) EXIT nzs
          END DO rowi

!  Finished with that row.

          IF ( ibest > 0 ) THEN
            IF ( nrow >= maxrow ) EXIT rows
          END IF
        END DO rows

!  See if it's time to quit.

  290   IF ( ibest > 0 ) THEN
          IF ( nrow >= maxrow .AND. ncol >= maxcol ) EXIT nzs
        END IF

!  Press on with next nz.

        nz1 = nz
        IF ( ibest > 0 ) kbest = mbest / nz1
      END DO nzs

!  End of subroutine lu1mar

     END SUBROUTINE lu1mar

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*-  L U 1 M R P   S U B R O U T I N E  *-*-*-*-*-*-*-*-*-*-*

     SUBROUTINE lu1mrp( m, n, lena, maxmn, ltol, maxcol, maxrow, ibest, jbest, &
                        mbest, a, indc, indr, p, q, lenc, lenr, locc, locr,    &
                        iploc, iqloc, amaxr )

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: m, n, lena, maxmn, maxcol, maxrow
      REAL ( KIND = rp_ ), INTENT( IN ) :: ltol
      INTEGER ( KIND = ip_ ), INTENT( IN ) :: indc( lena ), indr( lena ),      &
                p( m ), q( n ), lenc( n ), lenr( m ), iploc( n ), iqloc( m ),  &
                locc( n ), locr( m )
      REAL ( KIND = rp_ ), INTENT( IN ) :: a( lena ), amaxr( m )
      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: ibest, jbest, mbest

!-----------------------------------------------------------------------------
!  lu1mRP  uses a Markowitz criterion to select a pivot element
!  for the next stage of a sparse LU factorization,
!  subject to a Threshold Rook Pivoting stability criterion (TRP)
!  that bounds the elements of L and U.
!
!  11 Jun 2002: First version of lu1mRP derived from lu1mar.
!  11 Jun 2002: Current version of lu1mRP.
!
!  10 Jan 2010: First f90 version.
!  12 Dec 2011: Declare intent.
!-----------------------------------------------------------------------------

!  Local variables

      INTEGER ( KIND = ip_ ) :: i, j, kbest, lc, lc1, lc2, len1, lp, lp1, lp2, &
                lq, lq1, lq2, lr, lr1, lr2, merit, ncol, nrow, nz, nz1
      REAL ( KIND = rp_ ) :: abest, aij, amax, atoli, atolj

!-----------------------------------------------------------------------------
!  Search cols of length nz = 1, then rows of length nz = 1,
!  then   cols of length nz = 2, then rows of length nz = 2, etc.
!-----------------------------------------------------------------------------

      abest = zero
      ibest = 0
      kbest = maxmn + 1
      mbest = - 1
      ncol = 0
      nrow = 0
      nz1 = 0

      nzs: DO nz = 1, maxmn

!  nz1    = nz - 1
!  if (mbest .le. nz1**2) go to 900

        IF ( kbest <= nz1 ) EXIT nzs
        IF ( ibest > 0 ) THEN
          IF ( ncol >= maxcol ) GO TO 200
        END IF
        IF ( nz > m ) GO TO 200

!-----------------------------------------------------------------------------
!  Search the set of columns of length  nz.
!-----------------------------------------------------------------------------

        lq1 = iqloc( nz )
        lq2 = n
        IF ( nz < m ) lq2 = iqloc( nz + 1 ) - 1

        cols: DO lq = lq1, lq2
          ncol = ncol + 1
          j = q( lq )
          lc1 = locc( j )
          lc2 = lc1 + nz1
          amax = ABS( a( lc1 ) )

!  Min size of pivots in col j

          atolj = amax / ltol

!  Test all aijs in this column.

          colj: DO lc = lc1, lc2
            i = indc( lc )
            len1 = lenr( i ) - 1

!  merit  = nz1 * len1
!  if (merit > mbest) cycle Colj

            IF ( len1 > kbest ) CYCLE colj

!  aij  has a promising merit.
!  Apply the Threshold Rook Pivoting stability test.
!  First we require aij to be sufficiently large
!  compared to other nonzeros in column j.
!  Then  we require aij to be sufficiently large
!  compared to other nonzeros in row    i.

            aij = ABS( a( lc ) )
            IF ( aij < atolj ) CYCLE colj
            IF ( aij * ltol < amaxr( i ) ) CYCLE colj

!  aij  is big enough.

            merit = nz1 * len1
            IF ( merit == mbest ) THEN

!  Break ties.
!  (Initializing mbest < 0 prevents getting here if
!  nothing has been found yet.)

              IF ( abest >= aij ) CYCLE colj
            END IF

!  aij  is the best pivot so far.

            ibest = i
            jbest = j
            kbest = len1
            mbest = merit
            abest = aij
            IF ( nz == 1 ) EXIT nzs
          END DO colj

!  Finished with that column.

          IF ( ibest > 0 ) THEN
            IF ( ncol >= maxcol ) EXIT cols
          END IF
        END DO cols

!-----------------------------------------------------------------------------
!  Search the set of rows of length  nz.
!-----------------------------------------------------------------------------
!  200  if (mbest .le. nz*nz1) go to 900

  200   IF ( kbest <= nz ) EXIT nzs
        IF ( ibest > 0 ) THEN
          IF ( nrow >= maxrow ) GO TO 290
        END IF
        IF ( nz > n ) GO TO 290

        lp1 = iploc( nz )
        lp2 = m
        IF ( nz < n ) lp2 = iploc( nz + 1 ) - 1

        rows: DO lp = lp1, lp2
          nrow = nrow + 1
          i = p( lp )
          lr1 = locr( i )
          lr2 = lr1 + nz1

!  Min size of pivots in row i

          atoli = amaxr( i ) / ltol

          rowi: DO lr = lr1, lr2
            j = indr( lr )
            len1 = lenc( j ) - 1

!  merit  = nz1 * len1
!  if (merit > mbest) cycle

            IF ( len1 > kbest ) CYCLE rowi

!  aij  has a promising merit.
!  Find where  aij  is in column j.

            lc1 = locc( j )
            lc2 = lc1 + len1
            amax = ABS( a( lc1 ) )
            DO lc = lc1, lc2
              IF ( indc( lc ) == i ) EXIT
            END DO

!  Apply the Threshold Rook Pivoting stability test.
!  First we require aij to be sufficiently large
!  compared to other nonzeros in row    i.
!  Then  we require aij to be sufficiently large
!  compared to other nonzeros in column j.

            aij = ABS( a( lc ) )
            IF ( aij < atoli ) CYCLE rowi
            IF ( aij * ltol < amax ) CYCLE rowi

!  aij  is big enough.

            merit = nz1 * len1
            IF ( merit == mbest ) THEN

!  Break ties as before.
!  (Initializing mbest < 0 prevents getting here if
!  nothing has been found yet.)

              IF ( abest >= aij ) CYCLE rowi
            END IF

!  aij  is the best pivot so far.

            ibest = i
            jbest = j
            kbest = len1
            mbest = merit
            abest = aij
            IF ( nz == 1 ) EXIT nzs

!  This was loop 260

          END DO rowi

!  Finished with that row.

          IF ( ibest > 0 ) THEN
            IF ( nrow >= maxrow ) EXIT rows
          END IF
        END DO rows

!  See if it's time to quit.

  290   IF ( ibest > 0 ) THEN
          IF ( nrow >= maxrow .AND. ncol >= maxcol ) EXIT nzs
        END IF

!  Press on with next nz.

        nz1 = nz
        IF ( ibest > 0 ) kbest = mbest / nz1
      END DO nzs

!  End of subroutine lu1mrp

     END SUBROUTINE lu1mrp

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*-  L U 1 M S P   S U B R O U T I N E  *-*-*-*-*-*-*-*-*-*-*

     SUBROUTINE lu1msp( m, n, lena, maxmn, ltol, maxcol, ibest, jbest, mbest,  &
                        a, indc, q, locc, iqloc )

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: m, n, lena, maxmn, maxcol
      REAL ( KIND = rp_ ), INTENT( IN ) :: ltol, a( lena )
      INTEGER ( KIND = ip_ ), INTENT( IN ) :: indc( lena ), q( n ),            &
                iqloc( m ), locc( n )

      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: ibest, jbest, mbest

!-----------------------------------------------------------------------------
!  lu1mSP  is intended for symmetric matrices that are either
!  definite or quasi-definite.
!  lu1mSP  uses a Markowitz criterion to select a pivot element for
!  the next stage of a sparse LU factorization of a symmetric matrix,
!  subject to a Threshold Symmetric Pivoting stability criterion
!  (TSP) restricted to diagonal elements to preserve symmetry.
!  This bounds the elements of L and U and should have rank-revealing
!  properties analogous to Threshold Rook Pivoting for unsymmetric
!  matrices.
!
!  14 Dec 2002: First version of lu1mSP derived from lu1mRP.
!               There is no safeguard to ensure that A is symmetric.
!  14 Dec 2002: Current version of lu1mSP.
!
!  10 Jan 2010: First f90 version.
!  12 Dec 2011: Declare intent.
!-----------------------------------------------------------------------------

!  Local variables

      INTEGER ( KIND = ip_ ) :: i, j, kbest, lc, lc1, lc2, lq, lq1, lq2,       &
                merit, ncol, nz, nz1
      REAL ( KIND = rp_ ) :: abest, aij, amax, atolj

!-----------------------------------------------------------------------------
!  Search cols of length nz = 1, then cols of length nz = 2, etc.
!-----------------------------------------------------------------------------

      abest = zero
      ibest = 0
      kbest = maxmn + 1
      mbest = - 1
      ncol = 0
      nz1 = 0

      nzs: DO nz = 1, maxmn

!  nz1    = nz - 1
!  if (mbest <= nz1**2) exit

        IF ( kbest <= nz1 ) EXIT nzs
        IF ( ibest > 0 ) THEN
          IF ( ncol >= maxcol ) GO TO 200
        END IF
        IF ( nz > m ) GO TO 200

!-----------------------------------------------------------------------------
!  Search the set of columns of length  nz.
!-----------------------------------------------------------------------------

        lq1 = iqloc( nz )
        lq2 = n
        IF ( nz < m ) lq2 = iqloc( nz + 1 ) - 1

        cols: DO lq = lq1, lq2
          ncol = ncol + 1
          j = q( lq )
          lc1 = locc( j )
          lc2 = lc1 + nz1
          amax = ABS( a( lc1 ) )

!  Min size of pivots in col j

          atolj = amax / ltol

!  Test all aijs in this column.
!  Ignore everything except the diagonal.

          colj: DO lc = lc1, lc2
            i = indc( lc )

!  Skip off-diagonals.

            IF ( i /= j ) CYCLE colj

!  merit  = nz1 * nz1
!  if (merit > mbest) cycle

            IF ( nz1 > kbest ) CYCLE colj

!  aij  has a promising merit.
!  Apply the Threshold Partial Pivoting stability test
!  (which is equivalent to Threshold Rook Pivoting for
!  symmetric matrices).
!  We require aij to be sufficiently large
!  compared to other nonzeros in column j.

            aij = ABS( a( lc ) )
            IF ( aij < atolj ) CYCLE colj

!  aij  is big enough.

            merit = nz1 * nz1
            IF ( merit == mbest ) THEN

!  Break ties.
!  (Initializing mbest < 0 prevents getting here if
!  nothing has been found yet.)

              IF ( abest >= aij ) CYCLE colj
            END IF

!  aij  is the best pivot so far.

            ibest = i
            jbest = j
            kbest = nz1
            mbest = merit
            abest = aij
            IF ( nz == 1 ) EXIT nzs
          END DO colj

!  Finished with that column.

          IF ( ibest > 0 ) THEN
            IF ( ncol >= maxcol ) EXIT cols
          END IF
        END DO cols

!  See if it's time to quit.

  200   IF ( ibest > 0 ) THEN
          IF ( ncol >= maxcol ) EXIT nzs
        END IF

!  Press on with next nz.

        nz1 = nz
        IF ( ibest > 0 ) kbest = mbest / nz1
      END DO nzs

!  End of subroutine lu1msp

     END SUBROUTINE lu1msp

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*-  L U 1 P E N   S U B R O U T I N E  *-*-*-*-*-*-*-*-*-*-*

     SUBROUTINE lu1pen( m, melim, ncold, nspare, ilast, lpivc1, lpivc2,        &
                        lpivr1, lpivr2, lrow, lenc, lenr, locc, locr, indc,    &
                        indr, ifill, jfill )

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: m, melim, ncold, nspare, lpivc1, &
                lpivc2, lpivr1, lpivr2
      INTEGER ( KIND = ip_ ), INTENT( IN ) :: locc( * ), ifill( melim ),       &
                jfill( ncold )
      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: lrow
      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: indc( * ), indr( * ),         &
                lenc( * ), lenr( * )
      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: locr( * )
      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: ilast

!-----------------------------------------------------------------------------
!  lu1pen deals with pending fill-in in the row file.
!  ifill(ll) says if a row involved in the new column of L
!  has to be updated.  If positive, it is the total
!  length of the final updated row.
!  jfill(lu) says if a column involved in the new row of U
!  contains any pending fill-ins.  If positive, it points
!  to the first fill-in in the column that has yet to be
!  added to the row file.
!
!  16 Apr 1989: First version of lu1pen.
!  23 Mar 2001: ilast used and updated.
!
!  10 Jan 2010: First f90 version.
!  12 Dec 2011: Declare intent.
!  14 Jul 2015: (William Gandler) Fix deceptive loop
!               do l = lrow + 1, lrow + nspare
!                  lrow    = l
!-----------------------------------------------------------------------------

!  Local variables

      INTEGER ( KIND = ip_ ) :: i, j, l, l1, l2, last, lc, lc1, lc2, ll, lr,   &
                lr1, lr2, lu

      ll = 0

      DO lc = lpivc1, lpivc2
        ll = ll + 1
        IF ( ifill( ll ) == 0 ) CYCLE

!  Another row has pending fill.
!  First, add some spare space at the end
!  of the current last row.
!  14 Jul 2015: (William Gandler) Fix deceptive loop
!               (same as fix in previous comment)

        l1 = lrow + 1
        l2 = lrow + nspare
        DO l = l1, l2

!   lrow    = l

          indr( l ) = 0
        END DO
        lrow = l2

!  Now move row i to the end of the row file.

        i = indc( lc )
        ilast = i
        lr1 = locr( i )
        lr2 = lr1 + lenr( i ) - 1
        locr( i ) = lrow + 1

        DO lr = lr1, lr2
          lrow = lrow + 1
          indr( lrow ) = indr( lr )
          indr( lr ) = 0
        END DO

        lrow = lrow + ifill( ll )
      END DO

!  Scan all columns of  D  and insert the pending fill-in
!  into the row file.

      lu = 1

      DO lr = lpivr1, lpivr2
        lu = lu + 1
        IF ( jfill( lu ) == 0 ) CYCLE
        j = indr( lr )
        lc1 = locc( j ) + jfill( lu ) - 1
        lc2 = locc( j ) + lenc( j ) - 1

        DO lc = lc1, lc2
          i = indc( lc ) - m
          IF ( i > 0 ) THEN
            indc( lc ) = i
            last = locr( i ) + lenr( i )
            indr( last ) = j
            lenr( i ) = lenr( i ) + 1
          END IF
        END DO
      END DO

!  End of subroutine lu1pen

     END SUBROUTINE lu1pen

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*-  L U 1 M X C   S U B R O U T I N E  *-*-*-*-*-*-*-*-*-*-*

     SUBROUTINE lu1mxc( k1, k2, q, a, indc, lenc, locc )

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: k1, k2
      INTEGER ( KIND = ip_ ), INTENT( IN ) :: q( k2 ), lenc( * ), locc( * )
      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: indc( * )
      REAL ( KIND = rp_ ), INTENT( INOUT ) :: a( * )

!-----------------------------------------------------------------------------
!  lu1mxc  moves the largest element in each of columns q(k1:k2)
!  to the top of its column.
!  If k1 > k2, nothing happens.
!
!  06 May 2002: (and earlier)
!               All columns k1:k2 must have one or more elements.
!  07 May 2002: Allow for empty columns.  The heap routines need to
!               find 0.0 as the "largest element".
!
!  10 Jan 2010: First f90 version.
!  12 Dec 2011: Declare intent.
!  13 Dec 2015: BUG!  We can't set a(lc1) = zero for an empty col.
!               We need to fix the heap routines another way.
!               Here, fixed the case lenc(j) = 0.
!-----------------------------------------------------------------------------

!  Local variables

      INTEGER ( KIND = ip_ ) :: i, j, k, l, lc, lc1, lc2
      REAL ( KIND = rp_ ) :: amax

      DO k = k1, k2
        j = q( k )
        lc1 = locc( j )

!  The next 10 lines are equivalent to
!  l      = idamax( lenc(j), a(lc1), 1 )  +  lc1 - 1
!  >>>>>>>>

        lc2 = lc1 + lenc( j ) - 1
        amax = zero
        l = lc1

        DO lc = lc1, lc2
          IF ( amax < ABS( a( lc ) ) ) THEN
            amax = ABS( a( lc ) )
            l = lc
          END IF
        END DO

!  >>>>>>>>

!  Note that empty columns do nothing (l = lc1).

        IF ( l > lc1 ) THEN
          amax = a( l )
          a( l ) = a( lc1 )
          a( lc1 ) = amax
          i = indc( l )
          indc( l ) = indc( lc1 )
          indc( lc1 ) = i
        END IF
      END DO

!  End of subroutine lu1mxc

     END SUBROUTINE lu1mxc

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*-  L U 1 M X R   S U B R O U T I N E  *-*-*-*-*-*-*-*-*-*-*

     SUBROUTINE lu1mxr( mark, k1, k2, m, n, lena, inform, a, indc, lenc, locc, &
                        indr, lenr, locr, p, markc, markr, amaxr )

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: mark, k1, k2, m, n, lena
      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: inform
      INTEGER ( KIND = ip_ ), INTENT( IN ) :: indc( lena ), lenc( n ),         &
                locc( n ), indr( lena ), lenr( m ), locr( m ), p( k2 )
      REAL ( KIND = rp_ ), INTENT( IN ) :: a( lena )

      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: markc( n ), markr( m )
      REAL ( KIND = rp_ ), INTENT( INOUT ) :: amaxr( m )

!-----------------------------------------------------------------------------
!  lu1mxr  finds the largest element in each of rows i = p(k1:k2)
!  and stores it in each Amaxr(i).
!  The nonzeros are stored column-wise in (a,indc,lenc,locc)
!  and their structure is     row-wise in (  indr,lenr,locr).
!
!  11 Jun 2002: First version of lu1mxr.
!               Allow for empty columns.
!  10 Jan 2010: First f90 version.
!  12 Dec 2011: Declare intent.
!  03 Apr 2013: Recoded to improve efficiency.  Need new arrays
!               markc(n), markr(m) and local array cols(n).
!
!               First call:  mark = 0, k1 = 1, k2 = m.
!               Initialize all of markc(n), markr(m), Amaxr(m).
!               Columns are searched only once.
!               cols(n) is not used.
!
!               Later: mark := mark + 1 (greater than for previous call).
!               Cols involved in rows p(k1:k2) are searched only once.
!               cols(n) is local storage.
!               markc(:), markr(:) are marked (= mark) in some places.
!               For next call with new mark,
!               all of markc, markr will initially appear unmarked.
!  28 Sep 2015: inform is now an output to mean i is invalid.
!-----------------------------------------------------------------------------

!  Local variables

      INTEGER ( KIND = ip_ ) :: cols( n )
      INTEGER ( KIND = ip_ ) :: i, j, k, lc, lc1, lc2, lr, lr1, lr2, ncol

      inform = 0

!  First call: Find Amaxr(1:m) for original A.

      IF ( mark == 0 ) THEN
        markr( 1 : m ) = 0
        markc( 1 : n ) = 0
        amaxr( 1 : m ) = zero
        DO j = 1, n
          lc1 = locc( j )
          lc2 = lc1 + lenc( j ) - 1
          DO lc = lc1, lc2
            i = indc( lc )
            amaxr( i ) = MAX( amaxr( i ), ABS( a( lc ) ) )
          END DO
        END DO

!  Later calls: Find Amaxr(i) for rows i = p(k1:k2).

      ELSE

        ncol = 0

!  Search rows to find which cols are involved.

        DO k = k1, k2
          i = p( k )

!  Mark this row

          markr( i ) = mark
          amaxr( i ) = zero
          lr1 = locr( i )
          lr2 = lr1 + lenr( i ) - 1

!  Mark all unmarked cols in this row.

          DO lr = lr1, lr2

!  Build up a list of which ones they are.

            j = indr( lr )
            IF ( markc( j ) /= mark ) THEN
              markc( j ) = mark
              ncol = ncol + 1
              cols( ncol ) = j
            END IF
          END DO
        END DO

!  Search involved columns.

        DO k = 1, ncol
          j = cols( k )
          lc1 = locc( j )
          lc2 = lc1 + lenc( j ) - 1
          DO lc = lc1, lc2
            i = indc( lc )

!  25 Sep 2015: Check for invalid i that would cause a crash.
!  if (i > m) then
!     write(*,*) 'lu1mxr fatal error: i =', i
!     inform = 10
!     return
!  end if

            IF ( markr( i ) == mark ) THEN
              amaxr( i ) = MAX( amaxr( i ), ABS( a( lc ) ) )
            END IF
          END DO
        END DO
      END IF

!  End of subroutine lu1mxr

     END SUBROUTINE lu1mxr

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*-  L U 1 O R 1   S U B R O U T I N E  *-*-*-*-*-*-*-*-*-*-*

     SUBROUTINE lu1or1( m, n, nelem, lena, small, a, indc, indr, lenc, lenr,   &
                        amax, numnz, lerr, inform )

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: m, n, nelem, lena
      REAL ( KIND = rp_ ), INTENT( IN ) :: small

      REAL ( KIND = rp_ ), INTENT( INOUT ) :: a( lena )
      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: indc( lena ), indr( lena )

      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: lerr, inform
      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: lenc( n ), lenr( m )

!-----------------------------------------------------------------------------
!  lu1or1  organizes the elements of an  m by n  matrix  A  as
!  follows.  On entry, the parallel arrays   a, indc, indr,
!  contain  nelem  entries of the form     aij,    i,    j,
!  in any order.  nelem  must be positive.
!
!  Entries not larger than the input parameter  small  are treated as
!  zero and removed from   a, indc, indr.  The remaining entries are
!  defined to be nonzero.  numnz  returns the number of such nonzeros
!  and  Amax  returns the magnitude of the largest nonzero.
!  The arrays  lenc, lenr  return the number of nonzeros in each
!  column and row of  A.
!
!  inform = 0  on exit, except  inform = 1  if any of the indices in
!  indc, indr  imply that the element  aij  lies outside the  m by n
!  dimensions of  A.
!
!  xx Feb 1985: Original version.
!  17 Oct 2000: a, indc, indr now have size lena to allow nelem = 0.
!
!  10 Jan 2010: First f90 version.
!  12 Dec 2011: Declare intent and local variables.
!-----------------------------------------------------------------------------

!  Local variables

      INTEGER ( KIND = ip_ ) :: i, j, l, numnz
      REAL ( KIND = rp_ ) :: amax

      lenr( 1 : m ) = 0
      lenc( 1 : n ) = 0

      lerr = 0
      amax = zero
      numnz = nelem

      DO l = nelem, 1, - 1
        IF ( ABS( a( l ) ) > small ) THEN
          i = indc( l )
          j = indr( l )
          amax = MAX( amax, ABS( a( l ) ) )
          IF ( i < 1 .OR. i > m ) GO TO 910
          IF ( j < 1 .OR. j > n ) GO TO 910
          lenr( i ) = lenr( i ) + 1
          lenc( j ) = lenc( j ) + 1
        ELSE

!  Replace a negligible element by last element.  Since
!  we are going backwards, we know the last element is ok.

          a( l ) = a( numnz )
          indc( l ) = indc( numnz )
          indr( l ) = indr( numnz )
          numnz = numnz - 1
        END IF
      END DO

      inform = 0
      RETURN

  910 lerr = l
      inform = 1
      RETURN

!  End of subroutine lu1or1

     END SUBROUTINE lu1or1

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*-  L U 1 O R 2   S U B R O U T I N E  *-*-*-*-*-*-*-*-*-*-*

     SUBROUTINE lu1or2( n, numa, lena, a, inum, jnum, lenc, locc )

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: n, numa, lena
      INTEGER ( KIND = ip_ ), INTENT( IN ) :: lenc( n )

      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: inum( lena ), jnum( lena )
      REAL ( KIND = rp_ ), INTENT( INOUT ) :: a( lena )

      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: locc( n )

!-----------------------------------------------------------------------------
!  lu1or2  sorts a list of matrix elements  a(i,j)  into column
!  order, given  numa  entries  a(i,j),  i,  j  in the parallel
!  arrays  a, inum, jnum  respectively.  The matrix is assumed
!  to have n columns and an arbitrary number of rows.
!
!  On entry, lenc(*) must contain the length of each column.
!
!  On exit,  a(*) and inum(*)  are sorted,  jnum(*) = 0,  and
!  locc(j)  points to the start of column j.
!
!  lu1or2  is derived from mc20ad, a routine in the Harwell
!  Subroutine Library, author J. K. Reid.

!  xx Feb 1985: Original version.
!  17 Oct 2000: a, inum, jnum now have size lena to allow nelem = 0.
!
!  10 Jan 2010: First f90 version.
!  12 Dec 2011: Declare intent and local variables.
!-----------------------------------------------------------------------------

!  Local variables

      INTEGER ( KIND = ip_ ) :: i, ice, icep, j, ja, jb, jce, jcep, l
      REAL ( KIND = rp_ ) :: ace, acep

!  Set  loc(j)  to point to the beginning of column  j.

      l = 1
      DO j = 1, n
        locc( j ) = l
        l = l + lenc( j )
      END DO

!  Sort the elements into column order.
!  The algorithm is an in-place sort and is of order  numa.

      DO i = 1, numa

!  Establish the current entry.

        jce = jnum( i )
        IF ( jce == 0 ) CYCLE
        ace = a( i )
        ice = inum( i )
        jnum( i ) = 0

!  Chain from current entry.

        DO j = 1, numa

!  The current entry is not in the correct position.
!  Determine where to store it.

          l = locc( jce )
          locc( jce ) = locc( jce ) + 1

!  Save the contents of that location.

          acep = a( l )
          icep = inum( l )
          jcep = jnum( l )

!  Store current entry.

          a( l ) = ace
          inum( l ) = ice
          jnum( l ) = 0

!  If next current entry needs to be processed,
!  copy it into current entry.

          IF ( jcep == 0 ) EXIT
          ace = acep
          ice = icep
          jce = jcep
        END DO
      END DO

!  Reset loc(j) to point to the start of column j.

      ja = 1
      DO j = 1, n
        jb = locc( j )
        locc( j ) = ja
        ja = jb
      END DO

!  End of subroutine lu1or2

     END SUBROUTINE lu1or2

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*-  L U 1 O R 3   S U B R O U T I N E  *-*-*-*-*-*-*-*-*-*-*

     SUBROUTINE lu1or3( m, n, lena, indc, lenc, locc, iw, lerr, inform )

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: m, n, lena
      INTEGER ( KIND = ip_ ), INTENT( IN ) :: indc( lena ), lenc( n ), locc( n )

      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: lerr, inform
      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: iw( m )

!-----------------------------------------------------------------------------
!  lu1or3  looks for duplicate elements in an m by n matrix A
!  defined by the column list  indc, lenc, locc.
!  iw  is used as a work vector of length  m.
!
!  xx Feb 1985: Original version.
!  17 Oct 2000: indc, indr now have size lena to allow nelem = 0.
!
!  10 Jan 2010: First f90 version.
!  12 Dec 2011: Declare intent and local variables.
!-----------------------------------------------------------------------------

!  Local variables

      INTEGER ( KIND = ip_ ) :: i, j, l, l1, l2

      iw( 1 : m ) = 0
      lerr = 0

      DO j = 1, n
        IF ( lenc( j ) > 0 ) THEN
          l1 = locc( j )
          l2 = l1 + lenc( j ) - 1

          DO l = l1, l2
            i = indc( l )
            IF ( iw( i ) == j ) GO TO 910
            iw( i ) = j
          END DO
        END IF
      END DO

      inform = 0
      RETURN

  910 lerr = l
      inform = 1
      RETURN

!  End of subroutine lu1or3

     END SUBROUTINE lu1or3

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*-  L U 1 O R 4   S U B R O U T I N E  *-*-*-*-*-*-*-*-*-*-*

     SUBROUTINE lu1or4( m, n, nelem, lena, indc, indr, lenc, lenr, locc, locr )

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: m, n, nelem, lena
      INTEGER ( KIND = ip_ ), INTENT( IN ) :: indc( lena ), lenc( n ),         &
                locc( n ), lenr( m )
      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: indr( lena ), locr( m )

!-----------------------------------------------------------------------------
!  lu1or4     constructs a row list  indr, locr
!  from a corresponding column list  indc, locc,
!  given the lengths of both columns and rows in  lenc, lenr.
!
!  xx Feb 1985: Original version.
!  17 Oct 2000: indc, indr now have size lena to allow nelem = 0.
!
!  10 Jan 2010: First f90 version.
!  12 Dec 2011: Declare intent and local variables.
!-----------------------------------------------------------------------------

!  Local variables

      INTEGER ( KIND = ip_ ) :: i, j, jdummy, l, l1, l2, lr

!  Initialize  locr(i)  to point just beyond where the
!  last component of row  i  will be stored.

      l = 1
      DO i = 1, m
        l = l + lenr( i )
        locr( i ) = l
      END DO

!  By processing the columns backwards and decreasing  locr(i)
!  each time it is accessed, it will end up pointing to the
!  beginning of row  i  as required.

      l2 = nelem
      j = n + 1

      DO jdummy = 1, n
        j = j - 1
        IF ( lenc( j ) > 0 ) THEN
          l1 = locc( j )

          DO l = l1, l2
            i = indc( l )
            lr = locr( i ) - 1
            locr( i ) = lr
            indr( lr ) = j
          END DO

          l2 = l1 - 1
        END IF
      END DO

!  End of subroutine lu1or4

     END SUBROUTINE lu1or4

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*-  L U 1 P Q 1   S U B R O U T I N E  *-*-*-*-*-*-*-*-*-*-*

     SUBROUTINE lu1pq1( m, n, len, iperm, loc, inv, num )

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: m, n
      INTEGER ( KIND = ip_ ), INTENT( IN ) :: len( m )
      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: iperm( m ), loc( n ), inv( m )

!  workspace

      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: num( n )

!-----------------------------------------------------------------------------
!  lu1pq1  constructs a permutation  iperm  from the array  len.
!
!  On entry:
!  len(i)  holds the number of nonzeros in the i-th row (say)
!          of an m by n matrix.
!  num(*)  can be anything (workspace).
!
!  On exit:
!  iperm   contains a list of row numbers in the order
!          rows of length 0,  rows of length 1,..., rows of length n.
!  loc(nz) points to the first row containing  nz  nonzeros,
!          nz = 1, n.
!  inv(i)  points to the position of row i within iperm(*).
!
!  10 Jan 2010: First f90 version.
!  12 Dec 2011: Declare intent and local variables.
!-----------------------------------------------------------------------------

!  Local variables

      INTEGER ( KIND = ip_ ) :: i, l, nz, nzero

!  Count the number of rows of each length.

      nzero = 0
      num( 1 : n ) = 0
      loc( 1 : n ) = 0

      DO i = 1, m
        nz = len( i )
        IF ( nz == 0 ) THEN
          nzero = nzero + 1
        ELSE
          num( nz ) = num( nz ) + 1
        END IF
      END DO

!  Set starting locations for each length.

      l = nzero + 1
      DO nz = 1, n
        loc( nz ) = l
        l = l + num( nz )
        num( nz ) = 0
      END DO

!  Form the list.

      nzero = 0
      DO i = 1, m
        nz = len( i )
        IF ( nz == 0 ) THEN
          nzero = nzero + 1
          iperm( nzero ) = i
        ELSE
          l = loc( nz ) + num( nz )
          iperm( l ) = i
          num( nz ) = num( nz ) + 1
        END IF
      END DO

!  Define the inverse of iperm.

      DO l = 1, m
        i = iperm( l )
        inv( i ) = l
      END DO

!  End of subroutine lu1pq1

     END SUBROUTINE lu1pq1

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*-  L U 1 P Q 2   S U B R O U T I N E  *-*-*-*-*-*-*-*-*-*-*

     SUBROUTINE lu1pq2( nzpiv, nzchng, indr, lenold, lennew, iqloc, q, iqinv )

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: nzpiv
      INTEGER ( KIND = ip_ ), INTENT( IN ) :: lenold( nzpiv ), lennew( * )
      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: indr( nzpiv ), iqloc( * ),    &
                q( * ), iqinv( * )
      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: nzchng

!=============================================================================
!  lu1pq2 frees the space occupied by the pivot row,
!  and updates the column permutation q.
!
!  Also used to free the pivot column and update the row perm p.
!
!  nzpiv   (input)    is the length of the pivot row (or column).
!  nzchng  (output)   is the net change in total nonzeros.
!
!  14 Apr 1989:  First version.
!
!  10 Jan 2010: First f90 version.
!  12 Dec 2011: Declare intent and local variables.
!=============================================================================

!  Local variables

      INTEGER ( KIND = ip_ ) :: j, jnew, l, lnew, lr, next, nz, nznew

      nzchng = 0

      DO lr = 1, nzpiv
        j = indr( lr )
        indr( lr ) = 0
        nz = lenold( lr )
        nznew = lennew( j )

        IF ( nz /= nznew ) THEN
          l = iqinv( j )
          nzchng = nzchng + ( nznew - nz )

!  l above is the position of column j in q  (so j = q(l)).

!  Column j has to move toward the end of q.

          IF ( nz < nznew ) THEN
  110       next = nz + 1
            lnew = iqloc( next ) - 1
            IF ( lnew /= l ) THEN
              jnew = q( lnew )
              q( l ) = jnew
              iqinv( jnew ) = l
            END IF
            l = lnew
            iqloc( next ) = lnew
            nz = next
            IF ( nz < nznew ) GO TO 110

!  Column j has to move toward the front of q.

          ELSE
  120       lnew = iqloc( nz )
            IF ( lnew /= l ) THEN
              jnew = q( lnew )
              q( l ) = jnew
              iqinv( jnew ) = l
            END IF
            l = lnew
            iqloc( nz ) = lnew + 1
            nz = nz - 1
            IF ( nz > nznew ) GO TO 120
          END IF

          q( lnew ) = j
          iqinv( j ) = lnew
        END IF
      END DO

!  End of subroutine lu1pq2

     END SUBROUTINE lu1pq2

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*-  L U 1 P Q 3   S U B R O U T I N E  *-*-*-*-*-*-*-*-*-*-*

     SUBROUTINE lu1pq3( n, len, iperm, iw, nrank )

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: n
      INTEGER ( KIND = ip_ ), INTENT( IN ) :: len( n )
      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: iperm( n )

!  workspace

      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: iw( n )

!-----------------------------------------------------------------------------
!  lu1pq3  looks at the permutation  iperm(*)  and moves any entries
!  to the end whose corresponding length  len(*)  is zero.
!
!  09 Feb 1994: Added work array iw(*) to improve efficiency.
!
!  10 Jan 2010: First f90 version.
!  12 Dec 2011: Declare intent and local variables.
!-----------------------------------------------------------------------------

!  Local variables

      INTEGER ( KIND = ip_ ) :: i, k, nrank, nzero

      nrank = 0
      nzero = 0

      DO k = 1, n
        i = iperm( k )

        IF ( len( i ) == 0 ) THEN
          nzero = nzero + 1
          iw( nzero ) = i
        ELSE
          nrank = nrank + 1
          iperm( nrank ) = i
        END IF
      END DO

      DO k = 1, nzero
        iperm( nrank + k ) = iw( k )
      END DO

!  End of subroutine lu1pq3

     END SUBROUTINE lu1pq3

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*-  L U 1 R E C   S U B R O U T I N E  *-*-*-*-*-*-*-*-*-*-*

     SUBROUTINE lu1rec( n, reals, luparm, ltop, ilast, lena, a, ind, lenc,     &
                        locc )

!  Dummy arguments

      LOGICAL, INTENT( IN ) :: reals
      INTEGER ( KIND = ip_ ), INTENT( IN ) :: n, lena
      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: ltop
      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: ilast
      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: luparm( 30 ), ind( lena ),    &
                lenc( n ), locc( n )
      REAL ( KIND = rp_ ), INTENT( INOUT ) :: a( lena )

!-----------------------------------------------------------------------------
!  lu1rec recovers space in the column or row lists.
!  00 Jun 1983: Original version of lu1rec followed John Reid's
!               compression routine in LA05.  It recovered space
!               in ind(*) and optionally a(*) by eliminating entries
!               with ind(l) = 0.
!               The elements of ind(*) could not be negative.
!               If len(i) was positive, entry i contained
!               that many elements, starting at  loc(i).
!               Otherwise, entry i was eliminated.
!
!  23 Mar 2001: Realised we could have len(i) = 0 in rare cases!
!               (Mostly during TCP when the pivot row contains
!               a column of length 1 that couldn't be a pivot.)
!               Revised storage scheme to
!                  keep        entries with       ind(l) >  0,
!                  squeeze out entries with -n <= ind(l) <= 0,
!               and to allow len(i) = 0.
!               Empty items are moved to the end of the compressed
!               ind(*) and/or a(*) arrays are given one empty space.
!               Items with len(i) < 0 are still eliminated.
!
!  27 Mar 2001: Decided to use only ind(l) > 0 and = 0 in lu1fad.
!               Still have to keep entries with len(i) = 0.
!
!  On exit:
!  ltop         is the length of useful entries in ind(*), a(*).
!  ind(ltop+1)  is "i=ilast" such that len(i), loc(i) belong to the
!               last item in ind(*), a(*).
!
!  10 Jan 2010: First f90 version.
!  12 Dec 2011: Declare intent and local variables.
!  20 Dec 2015: ilast is output instead of ind(ltop+1).
!-----------------------------------------------------------------------------

!  Local variables

      INTEGER ( KIND = ip_ ) :: i, k, klast, l, leni, lprint, nempty, nout

      nempty = 0

      DO i = 1, n
        leni = lenc( i )
        IF ( leni > 0 ) THEN
          l = locc( i ) + leni - 1
          lenc( i ) = ind( l )
          ind( l ) = - ( n + i )
        ELSE IF ( leni == 0 ) THEN
          nempty = nempty + 1
        END IF
      END DO

      k = 0

!  Previous k

      klast = 0

!  Last entry moved.

      ilast = 0

      DO l = 1, ltop
        i = ind( l )
        IF ( i > 0 ) THEN
          k = k + 1
          ind( k ) = i
          IF ( reals ) a( k ) = a( l )

!  This is the end of entry  i.

        ELSE IF ( i < - n ) THEN
          i = - ( i + n )
          ilast = i
          k = k + 1

          ind( k ) = lenc( i )
          IF ( reals ) a( k ) = a( l )
          locc( i ) = klast + 1
          lenc( i ) = k - klast
          klast = k
        END IF
      END DO

!  Move any empty items to the end, adding 1 free entry for each.

      IF ( nempty > 0 ) THEN
        DO i = 1, n
          IF ( lenc( i ) == 0 ) THEN
            k = k + 1
            locc( i ) = k
            ind( k ) = 0
            ilast = i
          END IF
        END DO
      END IF

      nout = luparm( 1 )
      lprint = luparm( 2 )
      IF ( lprint >= 50 ) WRITE( nout, 1000 ) ltop, k, reals, nempty

!  ncp

      luparm( 26 ) = luparm( 26 ) + 1

!  20 Dec 2015: Return ilast itself instead of ind(ltop + 1).

      ltop = k

!  ind(ltop+1) = ilast

      RETURN

 1000 FORMAT( ' lu1rec.  File compressed from', i10, '   to', i10, l3,         &
              '  nempty =', i8 )

!  End of subroutine lu1rec

     END SUBROUTINE lu1rec

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*-  L U 1 S L K   S U B R O U T I N E  *-*-*-*-*-*-*-*-*-*-*

     SUBROUTINE lu1slk( m, n, lena, q, iqloc, a, indc, locc, nslack, w )

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: m, n, lena
      INTEGER ( KIND = ip_ ), INTENT( IN ) :: q( n ), iqloc( m ),              &
                indc( lena ), locc( n )
      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: nslack
      REAL ( KIND = rp_ ), INTENT( IN ) :: a( lena )
      REAL ( KIND = rp_ ), INTENT( OUT ) :: w( n )

!-----------------------------------------------------------------------------
!  lu1slk  sets w(j) > 0 if column j is a unit vector.
!
!  21 Nov 2000: First version.  lu1fad needs it for TCP.
!               Note that w(*) is nominally an integer(ip) array,
!               but the only spare space is the double array w(*).
!
!  10 Jan 2010: First f90 version.
!  12 Dec 2011: Declare intent and local variables.
!  12 Dec 2015: Always call lu1slk from lu1fac to obtain nslack.
!               Need indc(*) and markr(*) to count 1 slack per row.
!-----------------------------------------------------------------------------

!  Local variables

      INTEGER ( KIND = ip_ ) :: markr( m )
      INTEGER ( KIND = ip_ ) :: i, j, lc1, lq, lq1, lq2

      nslack = 0
      markr( 1 : m ) = 0
      w( 1 : n ) = zero

!  Check all columns of length 1.

      lq1 = iqloc( 1 )
      lq2 = n
      IF ( m > 1 ) lq2 = iqloc( 2 ) - 1

      DO lq = lq1, lq2
        j = q( lq )
        lc1 = locc( j )
        IF ( ABS( a( lc1 ) ) == one ) THEN
          i = indc( lc1 )
          IF ( markr( i ) == 0 ) THEN
            nslack = nslack + 1
            markr( i ) = i
            w( j ) = one
          END IF
        END IF
      END DO

!  End of subroutine lu1slk

     END SUBROUTINE lu1slk

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*-  L U 1 F U L   S U B R O U T I N E  *-*-*-*-*-*-*-*-*-*-*

     SUBROUTINE lu1ful( m, n, lena, lend, lu1, tpp, mleft, nleft, nrank,       &
                        nrowu, lenl, lenu, nsing, keeplu, small, a, d, indc,   &
                        indr, p, q, lenc, lenr, locc, ipinv, ipvt )

!  Dummy arguments

      LOGICAL, INTENT( IN ) :: tpp, keeplu
      INTEGER ( KIND = ip_ ), INTENT( IN ) :: m, n, lena, lend, lu1, mleft,    &
                nleft, nrank, nrowu
      INTEGER ( KIND = ip_ ), INTENT( IN ) :: locc( n )
      REAL ( KIND = rp_ ), INTENT( IN ) :: small

      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: lenl, lenu
      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: indc( lena ), indr( lena ),   &
                p( m ), q( n ), lenc( n ), lenr( m )
      REAL ( KIND = rp_ ), INTENT( INOUT ) :: a( lena )

!  workspace

      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: ipvt( m ), ipinv( m )

!  not used outside

      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: nsing
      REAL ( KIND = rp_ ), INTENT( OUT ) :: d( lend )

!-----------------------------------------------------------------------------
!  lu1ful computes a dense (full) LU factorization of the
!  mleft by nleft matrix that remains to be factored at the
!  beginning of the nrowu-th pass through the main loop of lu1fad.
!
!  02 May 1989: First version.
!  05 Feb 1994: Column interchanges added to lu1DPP.
!  08 Feb 1994: ipinv reconstructed, since lu1pq3 may alter p.
!
!  10 Jan 2010: First f90 version.
!  12 Dec 2011: Declare intent and local variables.
!-----------------------------------------------------------------------------

!  Local variables

      INTEGER ( KIND = ip_ ) :: i, ibest, ipbase, j, jbest, k, l, l1, l2, la,  &
                lc, lc1, lc2, ld, ldbase, ldiagu, lkk, lkn, ll, lq, lu, nrowd, &
                ncold
      REAL ( KIND = rp_ ) :: ai, aj

!-----------------------------------------------------------------------------
!  If lu1pq3 moved any empty rows, reset ipinv = inverse of p.
!-----------------------------------------------------------------------------

      IF ( nrank < m ) THEN
        DO l = 1, m
          i = p( l )
          ipinv( i ) = l
        END DO
      END IF

!-----------------------------------------------------------------------------
!  Copy the remaining matrix into the dense matrix D.
!-----------------------------------------------------------------------------

      d( 1 : lend ) = zero

      ipbase = nrowu - 1
      ldbase = 1 - nrowu

      DO lq = nrowu, n
        j = q( lq )
        lc1 = locc( j )
        lc2 = lc1 + lenc( j ) - 1

        DO lc = lc1, lc2
          i = indc( lc )
          ld = ldbase + ipinv( i )
          d( ld ) = a( lc )
        END DO

        ldbase = ldbase + mleft
      END DO

!-----------------------------------------------------------------------------
!  Call our favorite dense LU factorizer.
!-----------------------------------------------------------------------------

      IF ( tpp ) THEN
        CALL lu1dpp( d, mleft, mleft, nleft, small, nsing, ipvt, q( nrowu ) )
      ELSE
        CALL lu1dcp( d, mleft, mleft, nleft, small, nsing, ipvt, q( nrowu ) )
      END IF

!-----------------------------------------------------------------------------
!  Move D to the beginning of A,
!  and pack L and U at the top of a, indc, indr.
!  In the process, apply the row permutation to p.
!  lkk points to the diagonal of U.
!-----------------------------------------------------------------------------

      a( 1 : lend ) = d( 1 : lend )

      ldiagu = lena - n
      lkk = 1
      lkn = lend - mleft + 1
      lu = lu1

      DO k = 1, MIN( mleft, nleft )
        l1 = ipbase + k
        l2 = ipbase + ipvt( k )
        IF ( l1 /= l2 ) THEN
          i = p( l1 )
          p( l1 ) = p( l2 )
          p( l2 ) = i
        END IF
        ibest = p( l1 )
        jbest = q( l1 )

        IF ( keeplu ) THEN

!=============================================================================
!  Pack the next column of L.
!=============================================================================

          la = lkk
          ll = lu
          nrowd = 1

          DO i = k + 1, mleft
            la = la + 1
            ai = a( la )
            IF ( ABS( ai ) > small ) THEN
              nrowd = nrowd + 1
              ll = ll - 1
              a( ll ) = ai
              indc( ll ) = p( ipbase + i )
              indr( ll ) = ibest
            END IF
          END DO

!=============================================================================
!  Pack the next row of U.
!  We go backwards through the row of D
!  so the diagonal ends up at the front of the row of  U.
!  Beware -- the diagonal may be zero.
!=============================================================================

          la = lkn + mleft
          lu = ll
          ncold = 0

          DO j = nleft, k, - 1
            la = la - mleft
            aj = a( la )
            IF ( ABS( aj ) > small .OR. j == k ) THEN
              ncold = ncold + 1
              lu = lu - 1
              a( lu ) = aj
              indr( lu ) = q( ipbase + j )
            END IF
          END DO

          lenr( ibest ) = - ncold
          lenc( jbest ) = - nrowd
          lenl = lenl + nrowd - 1
          lenu = lenu + ncold
          lkn = lkn + 1

        ELSE

!=============================================================================
!  Store just the diagonal of U, in natural order.
!=============================================================================

          a( ldiagu + jbest ) = a( lkk )
        END IF

        lkk = lkk + mleft + 1
      END DO

!  End of subroutine lu1ful

     END SUBROUTINE lu1ful

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*-  L U 1 D P P   S U B R O U T I N E  *-*-*-*-*-*-*-*-*-*-*

     SUBROUTINE lu1dpp( a, lda, m, n, small, nsing, ipvt, q )

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: lda, m, n
      REAL ( KIND = rp_ ), INTENT( IN ) :: small

      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: q( n )
      REAL ( KIND = rp_ ), INTENT( INOUT ) :: a( lda, n )

!  not used outside

      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: nsing
      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: ipvt( m )

!-----------------------------------------------------------------------------
!  lu1DPP factors a dense m x n matrix A by Gaussian elimination,
!  using row interchanges for stability, as in dgefa from LINPACK.
!  This version also uses column interchanges if all elements in a
!  pivot column are smaller than (or equal to) "small".  Such columns
!  are changed to zero and permuted to the right-hand end.
!
!  As in LINPACK, ipvt(*) keeps track of pivot rows.
!  Rows of U are interchanged, but we don't have to physically
!  permute rows of L.  In contrast, column interchanges are applied
!  directly to the columns of both L and U, and to the column
!  permutation vector q(*).
!
!  02 May 1989: First version derived from dgefa
!               in LINPACK (version dated 08/14/78).
!  05 Feb 1994: Generalized to treat rectangular matrices
!               and use column interchanges when necessary.
!               ipvt is retained, but column permutations are applied
!               directly to q(*).
!  21 Dec 1994: Bug found via example from Steve Dirkse.
!               Loop 100 added to set ipvt(*) for singular rows.
!  26 Mar 2006: nsing redefined (see below).
!               Changed to implicit none.
!
!  10 Jan 2010: First f90 version.  Need to do more f90-ing.
!  12 Dec 2011: Declare intent and local variables.
!  03 Feb 2012: a is intent(inout), not (out).
!               a(kp1:m,j) = t*a(kp1:m,k) + a(kp1:m,j)  needs the last :m
!-----------------------------------------------------------------------------
!
!  On entry:
!
!  a       Array holding the matrix A to be factored.
!  lda     The leading dimension of the array  a.
!  m       The number of rows    in  A.
!  n       The number of columns in  A.
!  small   A drop tolerance.  Must be zero or positive.
!
!  On exit:
!
!  a       An upper triangular matrix and the multipliers
!          which were used to obtain it.
!          The factorization can be written  A = L*U  where
!  L       is a product of permutation and unit lower
!          triangular matrices and  U  is upper triangular.
!  nsing   Number of singularities detected.
!  26 Mar 2006: nsing redefined to be more meaningful.
!               Users may define rankU = n - nsing and regard
!               U as upper-trapezoidal, with the first rankU columns
!               being triangular and the rest trapezoidal.
!               It would be better to return rankU, but we still
!               return nsing for compatibility (even though lu1fad
!               no longer uses it).
!  ipvt    Records the pivot rows.
!  q       A vector to which column interchanges are applied.
!-----------------------------------------------------------------------------

!  Local variables

      INTEGER ( KIND = ip_ ) :: i, j, k, kp1, l, last, lencol, ranku
      REAL ( KIND = rp_ ) :: t

      ranku = 0
      k = 1
      last = n

!-----------------------------------------------------------------------------
!  Start of elimination loop.
!-----------------------------------------------------------------------------

   10 kp1 = k + 1
      lencol = m - k + 1

!  Find l, the pivot row.

      l = jdamax( lencol, a( k : m, k ), i1 ) + k - 1
      ipvt( k ) = l

      IF ( ABS( a( l, k ) ) <= small ) THEN

!=============================================================================
!  Do column interchange, changing old pivot column to zero.
!  Reduce "last" and try again with same k.
!=============================================================================

        j = q( last )
        q( last ) = q( k )
        q( k ) = j

        DO i = 1, k - 1
          t = a( i, last )
          a( i, last ) = a( i, k )
          a( i, k ) = t
        END DO

        DO i = k, m
          t = a( i, last )
          a( i, last ) = zero
          a( i, k ) = t
        END DO

        last = last - 1
        IF ( k <= last ) GO TO 10

      ELSE
        ranku = ranku + 1
        IF ( k < m ) THEN

!=============================================================================
!  Do row interchange if necessary.
!=============================================================================

          IF ( l /= k ) THEN
            t = a( l, k )
            a( l, k ) = a( k, k )
            a( k, k ) = t
          END IF

!=============================================================================
!  Compute multipliers.
!  Do row elimination with column indexing.
!=============================================================================

          t = - one / a( k, k )

!  call dscal ( m-k, t, a(kp1,k), i1 )

          a( kp1 : m, k ) = t * a( kp1 : m, k )

          DO j = kp1, last
            t = a( l, j )
            IF ( l /= k ) THEN
              a( l, j ) = a( k, j )
              a( k, j ) = t
            END IF

!  call daxpy ( m-k, t, a(kp1,k), i1, a(kp1,j), i1 )

            a( kp1 : m, j ) = t * a( kp1 : m, k ) + a( kp1 : m, j )
          END DO

          k = k + 1
          IF ( k <= last ) GO TO 10
        END IF
      END IF

!  Set ipvt(*) for singular rows.

      DO k = last + 1, m
        ipvt( k ) = k
      END DO

      nsing = n - ranku

!  End of subroutine lu1dpp

     END SUBROUTINE lu1dpp

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*-  L U 1 D C P   S U B R O U T I N E  *-*-*-*-*-*-*-*-*-*-*

     SUBROUTINE lu1dcp( a, lda, m, n, small, nsing, ipvt, q )

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: lda, m, n
      REAL ( KIND = rp_ ), INTENT( IN ) :: small

      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: q( n )
      REAL ( KIND = rp_ ), INTENT( INOUT ) :: a( lda, n )

!  not used outside

      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: nsing
      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: ipvt( m )

!-----------------------------------------------------------------------------
!  lu1DCP factors a dense m x n matrix A by Gaussian elimination,
!  using Complete Pivoting (row and column interchanges) for
!  stability.
!  This version also uses column interchanges if all elements in a
!  pivot column are smaller than (or equal to) "small".  Such columns
!  are changed to zero and permuted to the right-hand end.
!
!  As in LINPACK's dgefa, ipvt(*) keeps track of pivot rows.
!  Rows of U are interchanged, but we don't have to physically
!  permute rows of L.  In contrast, column interchanges are applied
!  directly to the columns of both L and U, and to the column
!  permutation vector q(*).
!
!  01 May 2002: First dense Complete Pivoting, derived from lu1DPP.
!  07 May 2002: Another break needed at end of first loop.
!  26 Mar 2006: Cosmetic mods while looking for "nsing" bug when m<n.
!               nsing redefined (see below).
!               Changed to implicit none.
!
!  10 Jan 2010: First f90 version.
!  12 Dec 2011: Declare intent and local variables.
!  03 Feb 2012: a(kp1:m,j) = t*a(kp1:m,k) + a(kp1:m,j)  needs the last :m
!  21 Dec 2015: t = 0 caused divide by zero.
!               Add test to exit if aijmax <= small.
!-----------------------------------------------------------------------------
!
!  On entry:
!  a       Array holding the matrix A to be factored.
!  lda     The leading dimension of the array  a.
!  m       The number of rows    in  A.
!  n       The number of columns in  A.
!  small   A drop tolerance.  Must be zero or positive.
!
!  On exit:
!  a       An upper triangular matrix and the multipliers
!          that were used to obtain it.
!          The factorization can be written A = L*U, where
!          L is a product of permutation and unit lower
!          triangular matrices and U is upper triangular.
!  nsing   Number of singularities detected.
!
!  26 Mar 2006: nsing redefined to be more meaningful.
!               Users may define rankU = n - nsing and regard
!               U as upper-trapezoidal, with the first rankU columns
!               being triangular and the rest trapezoidal.
!               It would be better to return rankU, but we still
!               return nsing for compatibility (even though lu1fad
!               no longer uses it).
!  ipvt    Records the pivot rows.
!  q       A vector to which column interchanges are applied.
!-----------------------------------------------------------------------------

!  Local variables

      REAL ( KIND = rp_ ) :: aijmax, ajmax, t
      INTEGER ( KIND = ip_ ) :: i, imax, j, jlast, jmax, jnew, k, kp1, l,      &
                last, lencol, ranku

      ranku = 0
      lencol = m + 1
      last = n

!-----------------------------------------------------------------------------
!  Start of elimination loop.
!-----------------------------------------------------------------------------

      DO k = 1, n
        kp1 = k + 1
        lencol = lencol - 1

!  Find the biggest aij in row imax and column jmax.

        aijmax = zero
        imax = k
        jmax = k
        jlast = last

        DO j = k, jlast
   10     l = jdamax( lencol, a( k : m, j ), i1 ) + k - 1
          ajmax = ABS( a( l, j ) )

          IF ( ajmax <= small ) THEN

!=============================================================================
!  Do column interchange, changing old column to zero.
!  Reduce "last" and try again with same j.
!=============================================================================

            jnew = q( last )
            q( last ) = q( j )
            q( j ) = jnew

            DO i = 1, k - 1
              t = a( i, last )
              a( i, last ) = a( i, j )
              a( i, j ) = t
            END DO

            DO i = k, m
              t = a( i, last )
              a( i, last ) = zero
              a( i, j ) = t
            END DO

            last = last - 1

!  repeat

            IF ( j <= last ) GO TO 10

!  break

            GO TO 200
          END IF

!  Check if this column has biggest aij so far.

          IF ( aijmax < ajmax ) THEN
            aijmax = ajmax
            imax = l
            jmax = j
          END IF

!  break

          IF ( j >= last ) GO TO 200
        END DO

  200   ipvt( k ) = imax

!  21 Dec 2015: Exit if aijmax is essentially zero.

        IF ( aijmax <= small ) GO TO 500
        ranku = ranku + 1

!  Do column interchange (k and jmax).

        IF ( jmax /= k ) THEN
          jnew = q( jmax )
          q( jmax ) = q( k )
          q( k ) = jnew

          DO i = 1, m
            t = a( i, jmax )
            a( i, jmax ) = a( i, k )
            a( i, k ) = t
          END DO
        END IF

!  Do row interchange if necessary.

        IF ( k < m ) THEN
          t = a( imax, k )
          IF ( imax /= k ) THEN
            a( imax, k ) = a( k, k )
            a( k, k ) = t
          END IF

!=============================================================================
!  Compute multipliers.
!  Do row elimination with column indexing.
!=============================================================================

          t = - one / t

!  call dscal ( m-k, t, a(kp1,k), i1 )

          a( kp1 : m, k ) = t * a( kp1 : m, k )

          DO j = kp1, last
            t = a( imax, j )
            IF ( imax /= k ) THEN
              a( imax, j ) = a( k, j )
              a( k, j ) = t
            END IF

!  call daxpy ( m-k, t, a(kp1,k), i1, a(kp1,j), i1 )

            a( kp1 : m, j ) = t * a( kp1 : m, k ) + a( kp1 : m, j )
          END DO

        ELSE

!  break

          GO TO 500
        END IF

!  break

        IF ( k >= last ) GO TO 500
      END DO

!  Set ipvt(*) for singular rows.

  500 DO k = last + 1, m
        ipvt( k ) = k
      END DO

      nsing = n - ranku

!  End of subroutine lu1dcp

     END SUBROUTINE lu1dcp

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
!  File lusol2.f90
!
!  Hbuild   Hchange  Hdelete  Hdown    Hinsert  Hup
!
!  Heap-management routines for LUSOL's lu1fac.
!  May be useful for other applications.
!
!  11 Feb 2002: MATLAB version derived from "Algorithms" by R. Sedgewick.
!  03 Mar 2002: F77    version derived from MATLAB version.
!  07 May 2002: Safeguard input parameters k, N, Nk.
!               We don't want them to be output!
!  19 Dec 2004: Hdelete: Nin is new input parameter for length of Hj, Ha.
!  12 Dec 2011: First f90 version.
!  19 Dec 2015: Current version of lusol2.f90.
!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
!
!  For LUSOL, the heap structure involves three arrays of length N.
!  N        is the current number of entries in the heap.
!  Ha(1:N)  contains the values that the heap is partially sorting.
!           For LUSOL they are double precision values -- the largest
!           element in each remaining column of the updated matrix.
!           The biggest entry is in Ha(1), the top of the heap.
!  Hj(1:N)  contains column numbers j.
!           Ha(k) is the biggest entry in column j = Hj(k).
!  Hk(1:N)  contains indices within the heap.  It is the
!           inverse of Hj(1:N), so  k = Hk(j)  <=>  j = Hj(k).
!           Column j is entry k in the heap.
!  hops     is the number of heap operations,
!           i.e., the number of times an entry is moved
!           (the number of "hops" up or down the heap).
!  Together, Hj and Hk let us find values inside the heap
!  whenever we want to change one of the values in Ha.
!  For other applications, Ha may need to be some other data type,
!  like the keys that sort routines operate on.
!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*-  H B U I L D   S U B R O U T I N E  *-*-*-*-*-*-*-*-*-*-*

     SUBROUTINE hbuild( ha, hj, hk, n, nk, hops )

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: n, nk
      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: hj( n ), hk( nk )
      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: hops
      REAL ( KIND = rp_ ), INTENT( INOUT ) :: ha( n )

!=============================================================================
!  Hbuild initializes the heap by inserting each element of Ha.
!  Input:  Ha, Hj.
!  Output: Ha, Hj, Hk, hops.
!
!  01 May 2002: Use k for new length of heap, not k-1 for old length.
!  05 May 2002: Use kk in call to stop loop variable k being altered.
!               (Actually Hinsert no longer alters that parameter.)
!  07 May 2002: ftnchek wants us to protect Nk, Ha(k), Hj(k) too.
!  07 May 2002: Current version of Hbuild.
!  12 Dec 2011: First f90 version.
!=============================================================================

!  Local variables

      INTEGER ( KIND = ip_ ) :: h, jv, k, kk, nkk
      REAL ( KIND = rp_ ) :: v

      nkk = nk
      hops = 0
      DO k = 1, n
        kk = k
        v = ha( k )
        jv = hj( k )
        CALL hinsert( ha, hj, hk, kk, nkk, v, jv, h )
        hops = hops + h
      END DO

!  End of subroutine hbuild

     END SUBROUTINE hbuild

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*  H C H A N G E   S U B R O U T I N E  *-*-*-*-*-*-*-*-*-*-

     SUBROUTINE hchange( ha, hj, hk, n, nk, k, v, jv, hops )

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: n, nk, k, jv
      REAL ( KIND = rp_ ), INTENT( IN ) :: v
      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: hj( n ), hk( nk )
      REAL ( KIND = rp_ ), INTENT( INOUT ) :: ha( n )
      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: hops

!=============================================================================
!  Hchange changes Ha(k) to v in heap of length N.
!
!  01 May 2002: Need Nk for length of Hk.
!  07 May 2002: Protect input parameters N, Nk, k.
!  07 May 2002: Current version of Hchange.
!  12 Dec 2011: First f90 version.
!=============================================================================

!  Local variables

      INTEGER ( KIND = ip_ ) :: kx, nx, nkx
      REAL ( KIND = rp_ ) :: v1

      nx = n
      nkx = nk
      kx = k
      v1 = ha( k )
      ha( k ) = v
      hj( k ) = jv
      hk( jv ) = k
      IF ( v1 < v ) THEN
        CALL hup( ha, hj, hk, nx, nkx, kx, hops )
      ELSE
        CALL hdown( ha, hj, hk, nx, nkx, kx, hops )
      END IF

!  End of subroutine hchange

     END SUBROUTINE hchange

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*  H D E L E T E   S U B R O U T I N E  *-*-*-*-*-*-*-*-*-*-

     SUBROUTINE hdelete( ha, hj, hk, nin, n, nk, k, hops )

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: nin, nk, k
      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: n
      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: hj( nin ), hk( nk )
      REAL ( KIND = rp_ ), INTENT( INOUT ) :: ha( nin )
      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: hops

!=============================================================================
!  Hdelete deletes Ha(k) from heap of length N.
!
!  03 Apr 2002: Current version of Hdelete.
!  01 May 2002: Need Nk for length of Hk.
!  07 May 2002: Protect input parameters N, Nk, k.
!  19 Dec 2004: Nin is new input parameter for length of Hj, Ha.
!  19 Dec 2004: Current version of Hdelete.
!  12 Dec 2011: First f90 version.
!=============================================================================

!  Local variables

      INTEGER ( KIND = ip_ ) :: jv, kx, nkx, nx
      REAL ( KIND = rp_ ) :: v

      kx = k
      nkx = nk
      nx = n
      v = ha( n )
      jv = hj( n )
      n = n - 1
      hops = 0
      IF ( k <= n ) THEN
        CALL hchange( ha, hj, hk, nx, nkx, kx, v, jv, hops )
      END IF

!  End of subroutine hdelete

     END SUBROUTINE hdelete

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*-*  H D O W N   S U B R O U T I N E  *-*-*-*-*-*-*-*-*-*-*-

     SUBROUTINE hdown( ha, hj, hk, n, nk, kk, hops )

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: n, nk, kk
      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: hj( n ), hk( nk )
      REAL ( KIND = rp_ ), INTENT( INOUT ) :: ha( n )
      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: hops

!=============================================================================
!  Hdown  updates heap by moving down tree from node k.
!
!  01 May 2002: Need Nk for length of Hk.
!  05 May 2002: Change input parameter k to kk to stop k being output.
!  05 May 2002: Current version of Hdown.
!  12 Dec 2011: First f90 version.
!=============================================================================

!  Local variables

      INTEGER ( KIND = ip_ ) :: j, jj, jv, k, n2
      REAL ( KIND = rp_ ) :: v

      k = kk
      hops = 0
      v = ha( k )
      jv = hj( k )
      n2 = n / 2

      DO
        IF ( k > n2 ) EXIT
        hops = hops + 1
        j = k + k
        IF ( j < n ) THEN
          IF ( ha( j ) < ha( j + 1 ) ) j = j + 1
        END IF
        IF ( v >= ha( j ) ) EXIT
        ha( k ) = ha( j )
        jj = hj( j )
        hj( k ) = jj
        hk( jj ) = k
        k = j
      END DO

      ha( k ) = v
      hj( k ) = jv
      hk( jv ) = k

!  End of subroutine hdown

     END SUBROUTINE hdown

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*  H I N S E R T   S U B R O U T I N E  *-*-*-*-*-*-*-*-*-*-

     SUBROUTINE hinsert( ha, hj, hk, n, nk, v, jv, hops )

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: nk, jv
      REAL ( KIND = rp_ ), INTENT( IN ) :: v
      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: n
      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: hj( n ), hk( nk )
      REAL ( KIND = rp_ ), INTENT( INOUT ) :: ha( n )
      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: hops

!=============================================================================
!  Hinsert inserts (v,jv) into heap of length N-1
!  to make heap of length N.
!
!  03 Apr 2002: First version of Hinsert.
!  01 May 2002: Require N to be final length, not old length.
!               Need Nk for length of Hk.
!  07 May 2002: Protect input parameters N, Nk.
!  07 May 2002: Current version of Hinsert.
!  12 Dec 2011: First f90 version.
!=============================================================================

!  Local variables

      INTEGER ( KIND = ip_ ) :: kk, nkk, nnew

      nnew = n
      nkk = nk
      kk = nnew
      ha( nnew ) = v
      hj( nnew ) = jv
      hk( jv ) = nnew
      CALL hup( ha, hj, hk, nnew, nkk, kk, hops )

!  End of subroutine hinsert

     END SUBROUTINE hinsert

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*-*-*  H U P   S U B R O U T I N E  *-*-*-*-*-*-*-*-*-*-*-*-

     SUBROUTINE hup( ha, hj, hk, n, nk, kk, hops )

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: n, nk, kk
      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: hj( n ), hk( nk )
      REAL ( KIND = rp_ ), INTENT( INOUT ) :: ha( n )
      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: hops

!=============================================================================
!  Hup updates heap by moving up tree from node k.
!
!  01 May 2002: Need Nk for length of Hk.
!  05 May 2002: Change input parameter k to kk to stop k being output.
!  05 May 2002: Current version of Hup.
!  13 Dec 2011: First f90 version.
!=============================================================================

!  Local variables

      INTEGER ( KIND = ip_ ) :: j, jv, k, k2
      REAL ( KIND = rp_ ) :: v

      k = kk
      hops = 0
      v = ha( k )
      jv = hj( k )

      DO
        IF ( k < 2 ) EXIT
        k2 = k / 2
        IF ( v < ha( k2 ) ) EXIT
        hops = hops + 1
        ha( k ) = ha( k2 )
        j = hj( k2 )
        hj( k ) = j
        hk( j ) = k
        k = k2
      END DO

      ha( k ) = v
      hj( k ) = jv
      hk( jv ) = k

!  End of subroutine hup

     END SUBROUTINE hup

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
!  File lusol6a.f90
!
!  lu6sol   lu6L     lu6Lt     lu6U     Lu6Ut   lu6LD    lu6chk
!
!  26 Apr 2002: lu6 routines put into a separate file.
!  15 Dec 2002: lu6sol modularized via lu6L, lu6Lt, lu6U, lu6Ut.
!               lu6LD implemented to allow solves with LDL' or L|D|L'.
!  23 Apr 2004: lu6chk modified.  TRP can judge singularity better
!               by comparing all diagonals to DUmax.
!  27 Jun 2004: lu6chk.  Allow write only if nout > 0 .
!  13 Dec 2011: First f90 version.
!  20 Jan 2016: Current version of lusol6a.f90.
!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*-  L U 6 S O L   S U B R O U T I N E  *-*-*-*-*-*-*-*-*-*-*

     SUBROUTINE lu6sol( mode, m, n, v, w, lena, luparm, parmlu, a, indc, indr, &
                        p, q, lenc, lenr, locc, locr, inform, wchk )

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: mode, m, n, lena
      INTEGER ( KIND = ip_ ), INTENT( IN ) :: indc( lena ), indr( lena ),      &
                p( m ), q( n ), lenc( n ), lenr( m ), locc( n ), locr( m )
      REAL ( KIND = rp_ ), INTENT( IN ) :: a( lena )

      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: luparm( 30 )
      REAL ( KIND = rp_ ), INTENT( INOUT ) :: parmlu( 30 ), v( m ), w( n )

      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: inform
      REAL ( KIND = rp_ ), INTENT( IN ) :: wchk( n )

!-----------------------------------------------------------------------------
!  lu6sol  uses the factorization  A = L U  as follows:
!
!  mode
!   1    v  solves   L v = v(input).   w  is not touched.
!   2    v  solves   L'v = v(input).   w  is not touched.
!   3    w  solves   U w = v.          v  is not altered.
!   4    v  solves   U'v = w.          w  is destroyed.
!   5    w  solves   A w = v.          v  is altered as in 1.
!   6    v  solves   A'v = w.          w  is destroyed.
!
!  If mode = 3,4,5,6, v and w must not be the same arrays.
!
!  If lu1fac has just been used to factorize a symmetric matrix A
!  (which must be definite or quasi-definite), the factors A = L U
!  may be regarded as A = LDL', where D = diag(U).  In such cases,
!
!  mode
!   7    v  solves   A v = L D L'v = v(input).   w  is not touched.
!   8    v  solves       L |D| L'v = v(input).   w  is not touched.
!
!  p(*), q(*)        hold row and column numbers in pivotal order.
!  lenc(k)           is the length of the k-th column of initial L.
!  lenr(i)           is the length of the i-th row of U.
!  locc(*)           is not used.
!  locr(i)           is the start  of the i-th row of U.
!
!  U is assumed to be in upper-trapezoidal form (nrank by n).
!  The first entry for each row is the diagonal element
!  (according to the permutations p, q).  It is stored at
!  location locr(i) in a(*), indr(*).
!
!  On exit, inform = 0 except as follows.
!  If mode = 3,4,5,6 and if U (and hence A) is singular, then
!  inform = 1 if there is a nonzero residual in solving the system
!  involving U.  parmlu(20) returns the norm of the residual.
!
!  GALAHAD: wchk(*) is the array w(*) output by lu1fac (and updated after
!  lu8rpc).  If wchk(j) <= 0, column j has been flagged as singular, and
!  its pivot is treated as zero in the solves with U and U' (modes 3-6),
!  even if it lies within the computed rank.  What is left of the
!  right-hand side for such a pivot counts towards the residual.
!
!  July 1987:   Early version.
!  09 May 1988: f77 version.
!  27 Apr 2000: Abolished the dreaded "computed go to".
!               But hard to change other "go to"s to "if then else".
!  15 Dec 2002: lu6L, lu6Lt, lu6U, lu6Ut added to modularize lu6sol.
!  13 Dec 2011: First f90 version.
!-----------------------------------------------------------------------------

!  Solve  L v(new) = v.

      IF ( mode == 1 ) THEN
        CALL lu6l( inform, m, n, v, lena, luparm, parmlu, a, indc, indr, lenc )

!  Solve  L'v(new) = v.

      ELSE IF ( mode == 2 ) THEN
        CALL lu6lt( inform, m, n, v, lena, luparm, parmlu, a, indc, indr, lenc )

!  Solve  U w = v.

      ELSE IF ( mode == 3 ) THEN
        CALL lu6u( inform, m, n, v, w, lena, luparm, parmlu, a, indr, p, q,    &
                   lenr, locr, wchk )

!  Solve  U'v = w.

      ELSE IF ( mode == 4 ) THEN
        CALL lu6ut( inform, m, n, v, w, lena, luparm, parmlu, a, indr, p, q,   &
                    lenr, locr, wchk )

!  Solve  A w      = v

      ELSE IF ( mode == 5 ) THEN

!  via    L v(new) = v
!  and    U w = v(new).

        CALL lu6l( inform, m, n, v, lena, luparm, parmlu, a, indc, indr, lenc )
        CALL lu6u( inform, m, n, v, w, lena, luparm, parmlu, a, indr, p, q,    &
                   lenr, locr, wchk )

!  Solve  A'v = w

      ELSE IF ( mode == 6 ) THEN

!  via    U'v = w
!  and    L'v(new) = v.

        CALL lu6ut( inform, m, n, v, w, lena, luparm, parmlu, a, indr, p, q,   &
                    lenr, locr, wchk )
        CALL lu6lt( inform, m, n, v, lena, luparm, parmlu, a, indc, indr, lenc )

!  Solve  LDv(bar) = v

      ELSE IF ( mode == 7 ) THEN

!  and    L'v(new) = v(bar).

        CALL lu6ld( inform, i1, m, n, v, lena, luparm, parmlu, a, indc, indr,  &
                    lenc, locr )
        CALL lu6lt( inform, m, n, v, lena, luparm, parmlu, a, indc, indr, lenc )

!  Solve  L|D|v(bar) = v

      ELSE IF ( mode == 8 ) THEN

!  and    L'v(new) = v(bar).

        CALL lu6ld( inform, i2, m, n, v, lena, luparm, parmlu, a, indc, indr,  &
                    lenc, locr )
        CALL lu6lt( inform, m, n, v, lena, luparm, parmlu, a, indc, indr, lenc )
      END IF

!  End of subroutine lu6sol

     END SUBROUTINE lu6sol

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*-*-  L U 6 L   S U B R O U T I N E  *-*-*-*-*-*-*-*-*-*-*-*

     SUBROUTINE lu6l( inform, m, n, v, lena, luparm, parmlu, a, indc, indr,    &
                      lenc )

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: m, n, lena
      INTEGER ( KIND = ip_ ), INTENT( IN ) :: indc( lena ), indr( lena ),      &
                lenc( n )
      REAL ( KIND = rp_ ), INTENT( IN ) :: a( lena )

      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: luparm( 30 )
      REAL ( KIND = rp_ ), INTENT( INOUT ) :: parmlu( 30 ), v( m )

      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: inform

!-----------------------------------------------------------------------------
!  lu6L   solves   L v = v(input).
!
!  15 Dec 2002: First version derived from lu6sol.
!  15 Dec 2002: Current version.
!  13 Dec 2011: First f90 version.
!-----------------------------------------------------------------------------

!  Local variables

      INTEGER ( KIND = ip_ ) :: i, ipiv, j, k, l, l1, ldummy, len, lenl,       &
                lenl0, numl, numl0
      REAL ( KIND = rp_ ) :: small, vpiv

      numl0 = luparm( 20 )
      lenl0 = luparm( 21 )
      lenl = luparm( 23 )
      small = parmlu( 3 )
      inform = 0
      l1 = lena + 1

      DO k = 1, numl0
        len = lenc( k )
        l = l1
        l1 = l1 - len
        ipiv = indr( l1 )
        vpiv = v( ipiv )

        IF ( ABS( vpiv ) > small ) THEN

!  ***** This loop could be coded specially.

          DO ldummy = 1, len
            l = l - 1
            j = indc( l )
            v( j ) = v( j ) + a( l ) * vpiv
          END DO
        END IF
      END DO

      l = lena - lenl0 + 1
      numl = lenl - lenl0

!  ***** This loop could be coded specially.

      DO ldummy = 1, numl
        l = l - 1
        i = indr( l )
        IF ( ABS( v( i ) ) > small ) THEN
          j = indc( l )
          v( j ) = v( j ) + a( l ) * v( i )
        END IF
      END DO

!  Exit.

      luparm( 10 ) = inform

!  End of subroutine lu6l

     END SUBROUTINE lu6l

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*-*  L U 6 L T   S U B R O U T I N E  *-*-*-*-*-*-*-*-*-*-*-

     SUBROUTINE lu6lt( inform, m, n, v, lena, luparm, parmlu, a, indc, indr,   &
                       lenc )

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: m, n, lena
      INTEGER ( KIND = ip_ ), INTENT( IN ) :: indc( lena ), indr( lena ),      &
                lenc( n )
      REAL ( KIND = rp_ ), INTENT( IN ) :: a( lena )
      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: luparm( 30 )
      REAL ( KIND = rp_ ), INTENT( INOUT ) :: parmlu( 30 ), v( m )
      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: inform

!-----------------------------------------------------------------------------
!  lu6Lt  solves   L'v = v(input).
!
!  15 Dec 2002: First version derived from lu6sol.
!  15 Dec 2002: Current version.
!  13 Dec 2011: First f90 version.
!-----------------------------------------------------------------------------

!  Local variables

      INTEGER ( KIND = ip_ ) :: i, ipiv, j, k, l, l1, l2, len, lenl, lenl0,    &
                numl0
      REAL ( KIND = rp_ ) :: small, sum

      numl0 = luparm( 20 )
      lenl0 = luparm( 21 )
      lenl = luparm( 23 )
      small = parmlu( 3 )
      inform = 0
      l1 = lena - lenl + 1
      l2 = lena - lenl0

!  ***** This loop could be coded specially.

      DO l = l1, l2
        j = indc( l )
        IF ( ABS( v( j ) ) > small ) THEN
          i = indr( l )
          v( i ) = v( i ) + a( l ) * v( j )
        END IF
      END DO

      DO k = numl0, 1, - 1
        len = lenc( k )
        sum = zero
        l1 = l2 + 1
        l2 = l2 + len

!  ***** This loop could be coded specially.

        DO l = l1, l2
          j = indc( l )
          sum = sum + a( l ) * v( j )
        END DO

        ipiv = indr( l1 )
        v( ipiv ) = v( ipiv ) + sum
      END DO

!  Exit.

      luparm( 10 ) = inform

!  End of subroutine lu6lt

     END SUBROUTINE lu6lt

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*-*-  L U 6 U   S U B R O U T I N E  *-*-*-*-*-*-*-*-*-*-*-*

     SUBROUTINE lu6u( inform, m, n, v, w, lena, luparm, parmlu, a, indr, p, q, &
                      lenr, locr, wchk )

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: m, n, lena
      INTEGER ( KIND = ip_ ), INTENT( IN ) :: indr( lena ), p( m ), q( n ),    &
                lenr( m ), locr( m )
      REAL ( KIND = rp_ ), INTENT( IN ) :: a( lena )
      REAL ( KIND = rp_ ), INTENT( IN ) :: v( m )

      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: luparm( 30 )
      REAL ( KIND = rp_ ), INTENT( INOUT ) :: parmlu( 30 )

      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: inform
      REAL ( KIND = rp_ ), INTENT( OUT ) :: w( n )
      REAL ( KIND = rp_ ), INTENT( IN ) :: wchk( n )

!-----------------------------------------------------------------------------
!  lu6U   solves   U w = v.          v  is not altered.
!
!  15 Dec 2002: First version derived from lu6sol.
!  15 Dec 2002: Current version.
!  13 Dec 2011: First f90 version.
!-----------------------------------------------------------------------------

!  Local variables

      INTEGER ( KIND = ip_ ) :: i, j, k, klast, l, l1, l2, l3, nrank, nrank1
      REAL ( KIND = rp_ ) :: resid, small, t

      nrank = luparm( 16 )
      small = parmlu( 3 )
      inform = 0
      nrank1 = nrank + 1
      resid = zero

!  Find the first nonzero in v(1:nrank), counting backwards.

      DO klast = nrank, 1, - 1
        i = p( klast )
        IF ( ABS( v( i ) ) > small ) EXIT
      END DO

      DO k = klast + 1, n
        j = q( k )
        w( j ) = zero
      END DO

!  Do the back-substitution, using rows 1:klast of U.

      DO k = klast, 1, - 1
        i = p( k )
        t = v( i )
        l1 = locr( i )
        l2 = l1 + 1
        l3 = l1 + lenr( i ) - 1

!  ***** This loop could be coded specially.

        DO l = l2, l3
          j = indr( l )
          t = t - a( l ) * w( j )
        END DO

        j = q( k )
        IF ( ABS( t ) <= small ) THEN
          w( j ) = zero

!  GALAHAD: a pivot flagged as singular is treated as zero, and what is
!  left of v contributes to the residual.

        ELSE IF ( wchk( j ) <= zero ) THEN
          w( j ) = zero
          resid = resid + ABS( t )
        ELSE
          w( j ) = t / a( l1 )
        END IF
      END DO

!  Compute residual for overdetermined systems.

      DO k = nrank1, m
        i = p( k )
        resid = resid + ABS( v( i ) )
      END DO

!  Exit.

      IF ( resid > zero ) inform = 1
      luparm( 10 ) = inform
      parmlu( 20 ) = resid

!  End of subroutine lu6u

     END SUBROUTINE lu6u

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*-*  L U 6 U T   S U B R O U T I N E  *-*-*-*-*-*-*-*-*-*-*-

     SUBROUTINE lu6ut( inform, m, n, v, w, lena, luparm, parmlu, a, indr, p,   &
                       q, lenr, locr, wchk )

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: m, n, lena
      INTEGER ( KIND = ip_ ), INTENT( IN ) :: indr( lena ), p( m ), q( n ),    &
                lenr( m ), locr( m )
      REAL ( KIND = rp_ ), INTENT( IN ) :: a( lena )
      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: luparm( 30 )
      REAL ( KIND = rp_ ), INTENT( INOUT ) :: parmlu( 30 ), w( n )
      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: inform
      REAL ( KIND = rp_ ), INTENT( OUT ) :: v( m )
      REAL ( KIND = rp_ ), INTENT( IN ) :: wchk( n )

!-----------------------------------------------------------------------------
!  lu6Ut  solves   U'v = w.          w  is destroyed.
!
!  15 Dec 2002: First version derived from lu6sol.
!  15 Dec 2002: Current version.
!  13 Dec 2011: First f90 version.
!-----------------------------------------------------------------------------

!  Local variables

      INTEGER ( KIND = ip_ ) :: i, j, k, l, l1, l2, nrank, nrank1
      REAL ( KIND = rp_ ) :: resid, small, t

      nrank = luparm( 16 )
      small = parmlu( 3 )
      inform = 0
      nrank1 = nrank + 1
      resid = zero

      DO k = nrank1, m
        i = p( k )
        v( i ) = zero
      END DO

!  Do the forward-substitution, skipping columns of U(transpose)
!  when the associated element of w(*) is negligible.

      DO k = 1, nrank
        i = p( k )
        j = q( k )
        t = w( j )
        IF ( ABS( t ) <= small ) THEN
          v( i ) = zero
          CYCLE
        END IF

!  GALAHAD: a pivot flagged as singular is treated as zero, and what is
!  left of w contributes to the residual.

        IF ( wchk( j ) <= zero ) THEN
          v( i ) = zero
          resid = resid + ABS( t )
          CYCLE
        END IF

        l1 = locr( i )
        t = t / a( l1 )
        v( i ) = t
        l2 = l1 + lenr( i ) - 1
        l1 = l1 + 1

!  ***** This loop could be coded specially.

        DO l = l1, l2
          j = indr( l )
          w( j ) = w( j ) - t * a( l )
        END DO
      END DO

!  Compute residual for overdetermined systems.

      DO k = nrank1, n
        j = q( k )
        resid = resid + ABS( w( j ) )
      END DO

!  Exit.

      IF ( resid > zero ) inform = 1
      luparm( 10 ) = inform
      parmlu( 20 ) = resid

!  End of subroutine lu6ut

     END SUBROUTINE lu6ut

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*-*  L U 6 L D   S U B R O U T I N E  *-*-*-*-*-*-*-*-*-*-*-

     SUBROUTINE lu6ld( inform, mode, m, n, v, lena, luparm, parmlu, a, indc,   &
                       indr, lenc, locr )

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: mode, m, n, lena
      INTEGER ( KIND = ip_ ), INTENT( IN ) :: indc( lena ), indr( lena ),      &
                lenc( n ), locr( m )
      REAL ( KIND = rp_ ), INTENT( IN ) :: a( lena )
      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: luparm( 30 )
      REAL ( KIND = rp_ ), INTENT( INOUT ) :: parmlu( 30 ), v( m )
      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: inform

!-----------------------------------------------------------------------------
!  lu6LD  assumes lu1fac has computed factors A = LU of a
!  symmetric definite or quasi-definite matrix A,
!  using Threshold Symmetric Pivoting (TSP),   luparm(6) = 3,
!  or    Threshold Diagonal  Pivoting (TDP),   luparm(6) = 4.
!  It also assumes that no updates have been performed.
!  In such cases,  U = D L', where D = diag(U).
!  lu6LDL returns v as follows:
!
!  mode
!  1    v  solves   L D v = v(input).
!  2    v  solves   L|D|v = v(input).
!
!  15 Dec 2002: First version of lu6LD.
!  15 Dec 2002: Current version.
!  13 Dec 2011: First f90 version.
!-----------------------------------------------------------------------------
!
!  Solve L D v(new) = v  or  L|D|v(new) = v, depending on mode.
!  The code for L is the same as in lu6L,
!  but when a nonzero entry of v arises, we divide by
!  the corresponding entry of D or |D|.

!  Local variables

      INTEGER ( KIND = ip_ ) :: ipiv, j, k, l, l1, ldummy, len, numl0
      REAL ( KIND = rp_ ) :: diag, small, vpiv

      numl0 = luparm( 20 )
      small = parmlu( 3 )
      inform = 0
      l1 = lena + 1

      DO k = 1, numl0
        len = lenc( k )
        l = l1
        l1 = l1 - len
        ipiv = indr( l1 )
        vpiv = v( ipiv )

        IF ( ABS( vpiv ) > small ) THEN

!  ***** This loop could be coded specially.

          DO ldummy = 1, len
            l = l - 1
            j = indc( l )
            v( j ) = v( j ) + a( l ) * vpiv
          END DO

!  Find diag = U(ipiv,ipiv) and divide by diag or |diag|.

          l = locr( ipiv )
          diag = a( l )
          IF ( mode == 2 ) diag = ABS( diag )
          v( ipiv ) = vpiv / diag
        END IF
      END DO

!  End of subroutine lu6ld

     END SUBROUTINE lu6ld

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*-  L U 6 C H K   S U B R O U T I N E  *-*-*-*-*-*-*-*-*-*-*

     SUBROUTINE lu6chk( mode, m, n, nslack, w, lena, luparm, parmlu, a, indc,  &
                        indr, p, q, lenc, lenr, locc, locr, inform )

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: mode, m, n, nslack, lena
      INTEGER ( KIND = ip_ ), INTENT( IN ) :: indc( lena ), indr( lena ),      &
                p( m ), q( n ), lenc( n ), lenr( m ), locc( n ), locr( m )
      REAL ( KIND = rp_ ), INTENT( IN ) :: a( lena )

      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: inform
      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: luparm( 30 )
      REAL ( KIND = rp_ ), INTENT( INOUT ) :: parmlu( 30 )

      REAL ( KIND = rp_ ), INTENT( INOUT ) :: w( n )

!-----------------------------------------------------------------------------
!  lu6chk  looks at the LU factorization  A = L*U.
!
!  If mode = 1, lu6chk is being called by lu1fac.
!  (Other modes not yet implemented.)
!  The important input parameters are
!
!  lprint = luparm(2)
!  luparm(6) = 1 if TRP
!  keepLU = luparm(8)
!  Utol1  = parmlu(4)
!  Utol2  = parmlu(5)
!
!  and the significant output parameters are
!
!  inform = luparm(10)
!  nsing  = luparm(11)
!  jsing  = luparm(12)
!  jumin  = luparm(19)
!  Lmax   = parmlu(11)
!  Umax   = parmlu(12)
!  DUmax  = parmlu(13)
!  DUmin  = parmlu(14)
!  and      w(*).
!
!  Lmax  and Umax  return the largest elements in L and U.
!  DUmax and DUmin return the largest and smallest diagonals of U
!  (excluding diagonals that are exactly zero).
!
!  In general, w(j) is set to the maximum absolute element in
!  the j-th column of U.  However, if the corresponding diagonal
!  of U is small in absolute terms or relative to w(j)
!  (as judged by the parameters Utol1, Utol2 respectively),
!  then w(j) is changed to - w(j).
!
!  Thus, if w(j) is not positive, the j-th column of A
!  appears to be dependent on the other columns of A.
!  The number of such columns, and the position of the last one,
!  are returned as nsing and jsing.
!
!  Note that nrank is assumed to be set already, and is not altered.
!  Typically, nsing will satisfy      nrank + nsing = n,  but if
!  Utol1 and Utol2 are rather large,  nsing > n - nrank   may occur.
!
!  If keepLU = 0,
!               Lmax  and Umax  are already set by lu1fac.
!               The diagonals of U are in the top of A.
!               Only Utol1 is used in the singularity test to set w(*).
!
!  inform = 0  if A appears to have full column rank (nsing = 0).
!  inform = 1  otherwise (nsing > 0).
!
!  00 Jul 1987: Early version.
!  09 May 1988: f77 version.
!  11 Mar 2001: Allow for keepLU = 0.
!  17 Nov 2001: Briefer output for singular factors.
!  05 May 2002: Comma needed in format 1100 (via Kenneth Holmstrom).
!  06 May 2002: With keepLU = 0, diags of U are in natural order.
!               They were not being extracted correctly.
!  23 Apr 2004: TRP can judge singularity better by comparing
!               all diagonals to DUmax.
!  27 Jun 2004: (PEG) Allow write only if nout > 0 .
!  13 Dec 2011: First f90 version.
!  12 Dec 2015: nslack ensures slacks are kept with w(j) > 0.
!-----------------------------------------------------------------------------

!  Local variables

      CHARACTER ( len = 1 ) :: mnkey
      LOGICAL :: keeplu, trp
      INTEGER ( KIND = ip_ ) :: i, j, jsing, jumin, k, l, l1, l2, ldiagu,      &
                lenl, lprint, ndefic, nout, nrank, nsing
      REAL ( KIND = rp_ ) :: aij, diag, dumax, dumin, lmax, umax, utol1, utol2

      nout = luparm( 1 )
      lprint = luparm( 2 )

!  Threshold Rook Pivoting

      trp = luparm( 6 ) == 1
      keeplu = luparm( 8 ) /= 0
      nrank = luparm( 16 )
      lenl = luparm( 23 )
      utol1 = parmlu( 4 )
      utol2 = parmlu( 5 )

      inform = 0
      lmax = zero
      umax = zero
      nsing = 0
      jsing = 0
      jumin = 0
      dumax = zero
      dumin = 1.0E+30_rp_

!  w(j) is already set by lu1slk.
!  w(1:n) = zero

      IF ( keeplu ) THEN

!-----------------------------------------------------------------------------
!  Find  Lmax.
!-----------------------------------------------------------------------------

        DO l = lena + 1 - lenl, lena
          lmax = MAX( lmax, ABS( a( l ) ) )
        END DO

!-----------------------------------------------------------------------------
!  Find Umax and set w(j) = maximum element in j-th column of U.
!-----------------------------------------------------------------------------
!  12 Dec 2015: Allow for nslack.

        DO k = nslack + 1, nrank
          i = p( k )
          l1 = locr( i )
          l2 = l1 + lenr( i ) - 1

          DO l = l1, l2
            j = indr( l )
            aij = ABS( a( l ) )
            w( j ) = MAX( w( j ), aij )
            umax = MAX( umax, aij )
          END DO
        END DO

        parmlu( 11 ) = lmax
        parmlu( 12 ) = umax

!-----------------------------------------------------------------------------
!  Find DUmax and DUmin, the extreme diagonals of U.
!-----------------------------------------------------------------------------
!  12 Dec 2015: Allow for nslack.

        DO k = nslack + 1, nrank
          j = q( k )
          i = p( k )
          l1 = locr( i )
          diag = ABS( a( l1 ) )
          dumax = MAX( dumax, diag )
          IF ( dumin > diag ) THEN
            dumin = diag
            jumin = j
          END IF
        END DO

      ELSE

!-----------------------------------------------------------------------------
!  keepLU = 0.
!  Only diag(U) is stored.  Set w(*) accordingly.
!  Find DUmax and DUmin, the extreme diagonals of U.
!-----------------------------------------------------------------------------

        ldiagu = lena - n

!  12 Dec 2015: Allow for nslack.

        DO k = nslack + 1, nrank
          j = q( k )

!  diag   = abs( a(ldiagU + k) ) ! 06 May 2002: Diags
!  are in natural order

          diag = ABS( a( ldiagu + j ) )
          w( j ) = diag
          dumax = MAX( dumax, diag )
          IF ( dumin > diag ) THEN
            dumin = diag
            jumin = j
          END IF
        END DO
      END IF

!-----------------------------------------------------------------------------
!  Negate w(j) if the corresponding diagonal of U is
!  too small in absolute terms or relative to the other elements
!  in the same column of  U.
!
!  23 Apr 2004: TRP ensures that diags are NOT small relative to
!               other elements in their own column.
!               Much better, we can compare all diags to DUmax.
!  13 Nov 2015: This causes slacks to replace slacks when DUmax
!               is big.  It seems better to leave Utol1 alone.
!  12 Dec 2015: Allow for nslack.
!               DUmax now excludes slack rows, so we can
!               reset Utol1 again for TRP.
!-----------------------------------------------------------------------------

      IF ( mode == 1 .AND. trp ) THEN
        utol1 = MAX( utol1, utol2 * dumax )
      END IF

      IF ( keeplu ) THEN

!  12 Dec 2015: Allow for nslack.

        DO k = nslack + 1, n
          j = q( k )
          IF ( k > nrank ) THEN
            diag = zero
          ELSE
            i = p( k )
            l1 = locr( i )
            diag = ABS( a( l1 ) )
          END IF

          IF ( diag <= utol1 .OR. diag <= utol2 * w( j ) ) THEN
            nsing = nsing + 1
            jsing = j
            w( j ) = - w( j )
          END IF
        END DO

!  keepLU = 0

      ELSE

!  12 Dec 2015: Allow for nslack.

        DO k = nslack + 1, n
          j = q( k )
          diag = w( j )

          IF ( diag <= utol1 ) THEN
            nsing = nsing + 1
            jsing = j
            w( j ) = - w( j )
          END IF
        END DO
      END IF

!-----------------------------------------------------------------------------
!  Set output parameters.
!-----------------------------------------------------------------------------

      IF ( jumin == 0 ) dumin = zero
      luparm( 11 ) = nsing
      luparm( 12 ) = jsing
      luparm( 19 ) = jumin
      parmlu( 13 ) = dumax
      parmlu( 14 ) = dumin

!  The matrix has been judged singular.

      IF ( nsing > 0 ) THEN
        inform = 1
        ndefic = n - nrank
        IF ( nout > 0 .AND. lprint >= 0 ) THEN
          IF ( m > n ) THEN
            mnkey = '>'
          ELSE IF ( m == n ) THEN
            mnkey = '='
          ELSE
            mnkey = '<'
          END IF
          WRITE( nout, 1100 ) mnkey, nrank, ndefic, nsing
        END IF
      END IF

!  Exit.

      luparm( 10 ) = inform
      RETURN

 1100 FORMAT( ' Singular(m', a, 'n)', '  rank', i9, '  n-rank', i8, '  nsing', &
              i9 )

!  End of subroutine lu6chk

     END SUBROUTINE lu6chk

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
!  File lusol7a.f90
!
!  lu7add   lu7cyc   lu7elm   lu7for   lu7rnk   lu7zap
!  Utilities for LUSOL's update routines.
!  lu7for is the most important -- the forward sweep.
!
!  01 May 2002: Derived from LUSOL's original lu7a.f file.
!  13 Dec 2011: First f90 version.
!  20 Jan 2016: Current version of lusol7a.f90.
!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*-  L U 7 A D D   S U B R O U T I N E  *-*-*-*-*-*-*-*-*-*-*

     SUBROUTINE lu7add( m, n, jadd, v, lena, luparm, parmlu, lenl, lenu, lrow, &
                        nrank, a, indr, p, lenr, locr, inform, klast, vnorm )

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: m, n, jadd, lena, nrank, p( m )
      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: luparm( 30 ), lenl, lenu,     &
                lrow, indr( lena ), lenr( m ), locr( m )
      REAL ( KIND = rp_ ), INTENT( INOUT ) :: parmlu( 30 ), a( lena ), v( m )
      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: inform, klast
      REAL ( KIND = rp_ ), INTENT( OUT ) :: vnorm

!-----------------------------------------------------------------------------
!  lu7add  inserts the first nrank elements of the vector v(*)
!  as column jadd of U.  We assume that U does not yet have any
!  entries in this column.
!  Elements no larger than parmlu(3) are treated as zero.
!  klast  will be set so that the last row to be affected
!  (in pivotal order) is row p(klast).
!
!  09 May 1988: First f77 version.
!  13 Dec 2011: First f90 version.
!  20 Dec 2015: ilast is now output by lu1rec.
!-----------------------------------------------------------------------------

!  Local variables

      INTEGER ( KIND = ip_ ) :: i, ilast, j, k, leni, l, lr1, lr2, minfre, nfree
      REAL ( KIND = rp_ ) :: small

      small = parmlu( 3 )
      vnorm = zero
      klast = 0

      DO k = 1, nrank
        i = p( k )
        IF ( ABS( v( i ) ) <= small ) CYCLE
        klast = k
        vnorm = vnorm + ABS( v( i ) )
        leni = lenr( i )

!  Compress row file if necessary.

        minfre = leni + 1
        nfree = lena - lenl - lrow
        IF ( nfree < minfre ) THEN
          CALL lu1rec( m, .TRUE., luparm, lrow, ilast, lena, a, indr, lenr,    &
                       locr )
          nfree = lena - lenl - lrow
          IF ( nfree < minfre ) GO TO 970
        END IF

!  Move row i to the end of the row file,
!  unless it is already there.
!  No need to move if there is a gap already.

        IF ( leni == 0 ) locr( i ) = lrow + 1
        lr1 = locr( i )
        lr2 = lr1 + leni - 1
        IF ( lr2 == lrow ) GO TO 150
        IF ( indr( lr2 + 1 ) == 0 ) GO TO 180
        locr( i ) = lrow + 1

        DO l = lr1, lr2
          lrow = lrow + 1
          a( lrow ) = a( l )
          j = indr( l )
          indr( l ) = 0
          indr( lrow ) = j
        END DO

  150   lr2 = lrow
        lrow = lrow + 1

!  Add the element of  v.

  180   lr2 = lr2 + 1
        a( lr2 ) = v( i )
        indr( lr2 ) = jadd
        lenr( i ) = leni + 1
        lenu = lenu + 1
      END DO

!  Normal exit.

      inform = 0
      GO TO 990

!  Not enough storage.

  970 inform = 7

  990 RETURN

!  End of subroutine lu7add

     END SUBROUTINE lu7add

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*-  L U 7 C Y C   S U B R O U T I N E  *-*-*-*-*-*-*-*-*-*-*

     SUBROUTINE lu7cyc( kfirst, klast, p )

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: kfirst, klast
      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: p( klast )

!-----------------------------------------------------------------------------
!  lu7cyc performs a cyclic permutation on the row or column ordering
!  stored in p, moving entry kfirst down to klast.
!  If kfirst .ge. klast, lu7cyc should not be called.
!  Sometimes klast = 0 and nothing should happen.
!
!  09 May 1988: First f77 version.
!  13 Dec 2011: First f90 version.
!-----------------------------------------------------------------------------

!  Local variables

      INTEGER ( KIND = ip_ ) :: ifirst, k

      IF ( kfirst < klast ) THEN
        ifirst = p( kfirst )

        DO k = kfirst, klast - 1
          p( k ) = p( k + 1 )
        END DO

        p( klast ) = ifirst
      END IF

!  End of subroutine lu7cyc

     END SUBROUTINE lu7cyc

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*-  L U 7 E L M   S U B R O U T I N E  *-*-*-*-*-*-*-*-*-*-*

     SUBROUTINE lu7elm( m, n, jelm, v, lena, luparm, parmlu, lenl, lenu, lrow, &
                        nrank, a, indc, indr, p, q, lenr, locc, locr, inform,  &
                        diag )

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: m, n, jelm, lena, nrank

!  not used

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: lenu, q( n )
      REAL ( KIND = rp_ ), INTENT( IN ) :: v( m )
      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: luparm( 30 ), lenl, lrow,     &
                indc( lena ), indr( lena ), p( m ), lenr( m ), locc( n ),      &
                locr( m )
      REAL ( KIND = rp_ ), INTENT( INOUT ) :: parmlu( 30 ), a( lena )

      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: inform
      REAL ( KIND = rp_ ), INTENT( OUT ) :: diag

!-----------------------------------------------------------------------------
!  lu7elm  eliminates the subdiagonal elements of a vector  v(*),
!  where  L*v = y  for some vector y.
!  If  jelm > 0,  y  has just become column  jelm  of the matrix  A.
!  lu7elm  should not be called unless  m  is greater than  nrank.
!
!  inform = 0 if y contained no subdiagonal nonzeros to eliminate.
!  inform = 1 if y contained at least one nontrivial subdiagonal.
!  inform = 7 if there is insufficient storage.
!
!  09 May 1988: First f77 version.
!               No longer calls lu7for at end.  lu8rpc, lu8mod do so.
!  13 Dec 2011: First f90 version.
!  20 Dec 2015: ilast is now output by lu1rec.
!-----------------------------------------------------------------------------

!  Local variables

      INTEGER ( KIND = ip_ ) :: i, ilast, imax, k, kmax, l, l1, l2, lmax,      &
                minfre, nfree, nrank1
      REAL ( KIND = rp_ ) :: small, vi, vmax

      small = parmlu( 3 )
      nrank1 = nrank + 1
      diag = zero

!  Compress row file if necessary.

      minfre = m - nrank
      nfree = lena - lenl - lrow
      IF ( nfree < minfre ) THEN
        CALL lu1rec( m, .TRUE., luparm, lrow, ilast, lena, a, indr, lenr, locr )
        nfree = lena - lenl - lrow
        IF ( nfree < minfre ) GO TO 970
      END IF

!  Pack the subdiagonals of  v  into  L,  and find the largest.

      vmax = zero
      kmax = 0
      l = lena - lenl + 1

      DO k = nrank1, m
        i = p( k )
        vi = ABS( v( i ) )
        IF ( vi <= small ) CYCLE
        l = l - 1
        a( l ) = v( i )
        indc( l ) = i
        IF ( vmax >= vi ) CYCLE
        vmax = vi
        kmax = k
        lmax = l
      END DO

      IF ( kmax == 0 ) GO TO 900

!-----------------------------------------------------------------------------
!  Remove  vmax  by overwriting it with the last packed  v(i).
!  Then set the multipliers in  L  for the other elements.
!-----------------------------------------------------------------------------

      imax = p( kmax )
      vmax = a( lmax )
      a( lmax ) = a( l )
      indc( lmax ) = indc( l )
      l1 = l + 1
      l2 = lena - lenl
      lenl = lenl + ( l2 - l )

      DO l = l1, l2
        a( l ) = - a( l ) / vmax
        indr( l ) = imax
      END DO

!  Move the row containing vmax to pivotal position nrank + 1.

      p( kmax ) = p( nrank1 )
      p( nrank1 ) = imax
      diag = vmax

!-----------------------------------------------------------------------------
!  If jelm is positive, insert  vmax  into a new row of  U.
!  This is now the only subdiagonal element.
!-----------------------------------------------------------------------------

      IF ( jelm > 0 ) THEN
        lrow = lrow + 1
        locr( imax ) = lrow
        lenr( imax ) = 1
        a( lrow ) = vmax
        indr( lrow ) = jelm
      END IF

      inform = 1
      GO TO 990

!  No elements to eliminate.

  900 inform = 0
      GO TO 990

!  Not enough storage.

  970 inform = 7

  990 RETURN

!  End of subroutine lu7elm

     END SUBROUTINE lu7elm

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*-  L U 7 F O R   S U B R O U T I N E  *-*-*-*-*-*-*-*-*-*-*

     SUBROUTINE lu7for( m, n, kfirst, klast, lena, luparm, parmlu, lenl, lenu, &
                        lrow, a, indc, indr, p, q, lenr, locc, locr, inform,   &
                        diag )

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: m, n, kfirst, klast, lena
      INTEGER ( KIND = ip_ ), INTENT( IN ) :: q( n )
      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: luparm( 30 ), lenl, lenu, lrow
      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: indc( lena ), indr( lena ),   &
                p( m ), lenr( m ), locc( n ), locr( m )
      REAL ( KIND = rp_ ), INTENT( INOUT ) :: parmlu( 30 ), a( lena )

      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: inform
      REAL ( KIND = rp_ ), INTENT( OUT ) :: diag

!-----------------------------------------------------------------------------
!  lu7for  (forward sweep) updates the LU factorization A = L*U
!  when row iw = p(klast) of U is eliminated by a forward
!  sweep of stabilized row operations, leaving p*U*q upper triangular.
!
!  The row permutation p is updated to preserve stability and/or
!  sparsity.  The column permutation q is not altered.
!
!  kfirst  is such that row p(kfirst) is the first row involved
!  in eliminating row  iw.  (Hence,  kfirst  marks the first nonzero
!  in row  iw  in pivotal order.)  If  kfirst  is unknown it may be
!  input as  1.
!
!  klast   is such that row p(klast) is the row being eliminated.
!  klast   is not altered.
!
!  lu7for  should be called only if  kfirst .le. klast.
!  If  kfirst = klast,  there are no nonzeros to eliminate, but the
!  diagonal element of row p(klast) may need to be moved to the
!  front of the row.
!
!  On entry,  locc(*)  must be zero.
!
!  On exit:
!  inform = 0  if row iw has a nonzero diagonal (could be small).
!  inform = 1  if row iw has no diagonal.
!  inform = 7  if there is not enough storage to finish the update.
!
!  On a successful exit (inform le 1),  locc(*)  will again be zero.
!
!     Jan 1985: Final f66 version.
!  09 May 1988: First f77 version.
!  13 Dec 2011: First f90 version.
!  20 Dec 2015: ilast is now output by lu1rec.
!-----------------------------------------------------------------------------

!  Local variables

      LOGICAL :: swappd
      INTEGER ( KIND = ip_ ) :: ilast, iv, iw, j, jfirst, jlast, jv, k,        &
                kbegin, kstart, kstop, l, ldiag, lenv, lenw, lfirst, limit,    &
                lv, lv1, lv2, lv3, lw, lw1, lw2, minfre, nfree
      REAL ( KIND = rp_ ) :: amult, ltol, uspace, small, vj, wj

      ltol = parmlu( 2 )
      small = parmlu( 3 )
      uspace = parmlu( 6 )
      kbegin = kfirst
      swappd = .FALSE.

!  We come back here from below if a row interchange is performed.

  100 iw = p( klast )
      lenw = lenr( iw )
      IF ( lenw == 0 ) GO TO 910
      lw1 = locr( iw )
      lw2 = lw1 + lenw - 1
      jfirst = q( kbegin )
      IF ( kbegin >= klast ) GO TO 700

!  Make sure there is room at the end of the row file
!  in case row  iw  is moved there and fills in completely.

      minfre = n + 1
      nfree = lena - lenl - lrow
      IF ( nfree < minfre ) THEN
        CALL lu1rec( m, .TRUE., luparm, lrow, ilast, lena, a, indr, lenr, locr )
        lw1 = locr( iw )
        lw2 = lw1 + lenw - 1
        nfree = lena - lenl - lrow
        IF ( nfree < minfre ) GO TO 970
      END IF

!  Set markers on row iw.

      DO l = lw1, lw2
        j = indr( l )
        locc( j ) = l
      END DO

!=============================================================================
!  Main elimination loop.
!=============================================================================

      kstart = kbegin
      kstop = MIN( klast, n )

      DO k = kstart, kstop
        jfirst = q( k )
        lfirst = locc( jfirst )
        IF ( lfirst == 0 ) GO TO 490

!  Row  iw  has its first element in column  jfirst.

        wj = a( lfirst )
        IF ( k == klast ) GO TO 490

!-----------------------------------------------------------------------------
!  We are about to use the first element of row iv
!  to eliminate the first element of row iw.
!  However, we may wish to interchange the rows instead,
!  to preserve stability and/or sparsity.
!-----------------------------------------------------------------------------

        iv = p( k )
        lenv = lenr( iv )
        lv1 = locr( iv )
        vj = zero
        IF ( lenv == 0 ) GO TO 150
        IF ( indr( lv1 ) /= jfirst ) GO TO 150
        vj = a( lv1 )
        IF ( swappd ) GO TO 200
        IF ( ltol * ABS( wj ) < ABS( vj ) ) GO TO 200
        IF ( ltol * ABS( vj ) < ABS( wj ) ) GO TO 150
        IF ( lenv <= lenw ) GO TO 200

!-----------------------------------------------------------------------------
!  Interchange rows iv and iw.
!-----------------------------------------------------------------------------

  150   p( klast ) = iv
        p( k ) = iw
        kbegin = k
        swappd = .TRUE.
        GO TO 600

!-----------------------------------------------------------------------------
!  Delete the eliminated element from row iw
!  by overwriting it with the last element.
!-----------------------------------------------------------------------------

  200   a( lfirst ) = a( lw2 )
        jlast = indr( lw2 )
        indr( lfirst ) = jlast
        indr( lw2 ) = 0
        locc( jlast ) = lfirst
        locc( jfirst ) = 0
        lenw = lenw - 1
        lenu = lenu - 1
        IF ( lrow == lw2 ) lrow = lrow - 1
        lw2 = lw2 - 1

!-----------------------------------------------------------------------------
!  Form the multiplier and store it in the L file.
!-----------------------------------------------------------------------------

        IF ( ABS( wj ) <= small ) GO TO 490
        amult = - wj / vj
        l = lena - lenl
        a( l ) = amult
        indr( l ) = iv
        indc( l ) = iw
        lenl = lenl + 1

!-----------------------------------------------------------------------------
!  Add the appropriate multiple of row iv to row iw.
!  We use two different inner loops.  The first one is for the
!  case where row iw is not at the end of storage.
!-----------------------------------------------------------------------------

        IF ( lenv == 1 ) GO TO 490
        lv2 = lv1 + 1
        lv3 = lv1 + lenv - 1
        IF ( lw2 == lrow ) GO TO 400

!  ...............................................................
!  This inner loop will be interrupted only if
!  fill-in occurs enough to bump into the next row.
!  ...............................................................

        DO lv = lv2, lv3
          jv = indr( lv )
          lw = locc( jv )

!  No fill-in.

          IF ( lw > 0 ) THEN
            a( lw ) = a( lw ) + amult * a( lv )

!  Delete small computed element.

            IF ( ABS( a( lw ) ) <= small ) THEN
              a( lw ) = a( lw2 )
              j = indr( lw2 )
              indr( lw ) = j
              indr( lw2 ) = 0
              locc( j ) = lw
              locc( jv ) = 0
              lenu = lenu - 1
              lenw = lenw - 1
              lw2 = lw2 - 1
            END IF

!  Row iw doesn't have an element in column jv yet

          ELSE

!  so there is a fill-in.

            IF ( indr( lw2 + 1 ) /= 0 ) GO TO 360
            lenu = lenu + 1
            lenw = lenw + 1
            lw2 = lw2 + 1
            a( lw2 ) = amult * a( lv )
            indr( lw2 ) = jv
            locc( jv ) = lw2
          END IF
        END DO

        GO TO 490

!  Fill-in interrupted the previous loop.
!  Move row  iw  to the end of the row file.

  360   lv2 = lv
        locr( iw ) = lrow + 1

        DO l = lw1, lw2
          lrow = lrow + 1
          a( lrow ) = a( l )
          j = indr( l )
          indr( l ) = 0
          indr( lrow ) = j
          locc( j ) = lrow
        END DO

        lw1 = locr( iw )
        lw2 = lrow

!  ...............................................................
!  Inner loop with row iw at the end of storage.
!  ...............................................................

  400   DO lv = lv2, lv3
          jv = indr( lv )
          lw = locc( jv )

!  No fill-in

          IF ( lw > 0 ) THEN
            a( lw ) = a( lw ) + amult * a( lv )

!  Delete small computed element

            IF ( ABS( a( lw ) ) <= small ) THEN
              a( lw ) = a( lw2 )
              j = indr( lw2 )
              indr( lw ) = j
              indr( lw2 ) = 0
              locc( j ) = lw
              locc( jv ) = 0
              lenu = lenu - 1
              lenw = lenw - 1
              lw2 = lw2 - 1
            END IF

!  Row iw doesn't have an element in column jv yet

          ELSE

!  so there is a fill-in

            lenu = lenu + 1
            lenw = lenw + 1
            lw2 = lw2 + 1
            a( lw2 ) = amult * a( lv )
            indr( lw2 ) = jv
            locc( jv ) = lw2
          END IF
        END DO

        lrow = lw2

!  The k-th element of row iw has been processed.
!  Reset swappd before looking at the next element.

  490   swappd = .FALSE.
      END DO

!=============================================================================
!  End of main elimination loop.
!=============================================================================

!  Cancel markers on row iw.

  600 lenr( iw ) = lenw
      IF ( lenw == 0 ) GO TO 910
      DO l = lw1, lw2
        j = indr( l )
        locc( j ) = 0
      END DO

!  Move the diagonal element to the front of row iw.
!  At this stage, lenw > 0 and klast <= n.

  700 DO l = lw1, lw2
        ldiag = l

!  not exit !!!

        IF ( indr( l ) == jfirst ) GO TO 730
      END DO
      GO TO 910

  730 diag = a( ldiag )
      a( ldiag ) = a( lw1 )
      a( lw1 ) = diag
      indr( ldiag ) = indr( lw1 )
      indr( lw1 ) = jfirst

!  If an interchange is needed, repeat from the beginning with the
!  new row iw, knowing that the opposite interchange cannot occur.

      IF ( swappd ) GO TO 100
      inform = 0
      GO TO 950

!  Singular

  910 diag = zero
      inform = 1

!  Force a compression if the file for U is much longer than the
!  no. of nonzeros in U (i.e. if lrow is much bigger than lenU).
!  This should prevent memory fragmentation when there is far more
!  memory than necessary (i.e. when lena is huge).

  950 limit = INT( uspace * REAL( lenu ) ) + m + n + 1000
      IF ( lrow > limit ) THEN
        CALL lu1rec( m, .TRUE., luparm, lrow, ilast, lena, a, indr, lenr, locr )
      END IF
      GO TO 990

!  Not enough storage.

  970 inform = 7

!  Exit.

  990 RETURN

!  End of subroutine lu7for

     END SUBROUTINE lu7for

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*-  L U 7 R N K   S U B R O U T I N E  *-*-*-*-*-*-*-*-*-*-*

     SUBROUTINE lu7rnk( m, n, jsing, lena, parmlu, lenl, lenu, lrow, nrank, a, &
                        indc, indr, p, q, lenr, locc, locr, inform, diag )

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: m, n, jsing, lena, p( m )
      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: lenl, lenu, lrow, nrank,      &
                indc( lena ), indr( lena ), q( n ), lenr( m ), locc( n ),      &
                locr( m )

!  not used

      REAL ( KIND = rp_ ), INTENT( INOUT ) :: parmlu( 30 )
      REAL ( KIND = rp_ ), INTENT( INOUT ) :: a( lena )
      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: inform
      REAL ( KIND = rp_ ), INTENT( OUT ) :: diag

!-----------------------------------------------------------------------------
!  lu7rnk (check rank) assumes U is currently nrank by n
!  and determines if row nrank contains an acceptable pivot.
!  If not, the row is deleted and nrank is decreased by 1.

!  jsing is an input parameter (not altered).  If jsing is positive,
!  column jsing has already been judged dependent.  A substitute
!  (if any) must be some other column.
!
!  On exit,
!  inform = -1 if nrank decreases by 1
!         =  0 if nrank stays the same
!         =  1 if there's a fatal error.  (GALAHAD: we return rather
!              than stop, and lu8rpc then returns inform = 10.)
!
!  -- Jul 1987: First version.
!  09 May 1988: First f77 version.
!  13 Dec 2011: First f90 version.
!  01 Jan 2012: luparm not used.
!-----------------------------------------------------------------------------

!  Local variables

      INTEGER ( KIND = ip_ ) :: iw, jmax, kmax, l, l1, l2, lenw, lmax
      REAL ( KIND = rp_ ) :: umax, utol1

      utol1 = parmlu( 4 )
      diag = zero

!  Find Umax, the largest element in row nrank.

      iw = p( nrank )
      lenw = lenr( iw )
      IF ( lenw == 0 ) GO TO 400
      l1 = locr( iw )
      l2 = l1 + lenw - 1
      umax = zero
      lmax = l1

      DO l = l1, l2
        IF ( umax < ABS( a( l ) ) ) THEN
          umax = ABS( a( l ) )
          lmax = l
        END IF
      END DO

!  Find which column that guy is in (in pivotal order).
!  Interchange him with column nrank, then move him to be
!  the new diagonal at the front of row nrank.

      diag = a( lmax )
      jmax = indr( lmax )
      l = 0

      DO kmax = nrank, n
        IF ( q( kmax ) == jmax ) THEN

!  l allows check below for fatal error

          l = kmax
          EXIT
        END IF
      END DO

!  Fatal error

      IF ( l == 0 ) GO TO 800

      q( kmax ) = q( nrank )
      q( nrank ) = jmax
      a( lmax ) = a( l1 )
      a( l1 ) = diag
      indr( lmax ) = indr( l1 )
      indr( l1 ) = jmax

!  See if the new diagonal is big enough.

      IF ( umax <= utol1 ) GO TO 400
      IF ( jmax == jsing ) GO TO 400

!-----------------------------------------------------------------------------
!  The rank stays the same.
!-----------------------------------------------------------------------------

      inform = 0
      GO TO 900

!-----------------------------------------------------------------------------
!  The rank decreases by one.
!-----------------------------------------------------------------------------

  400 inform = - 1
      nrank = nrank - 1

!  Delete row nrank from U.

      IF ( lenw > 0 ) THEN
        lenu = lenu - lenw
        lenr( iw ) = 0
        DO l = l1, l2
          indr( l ) = 0
        END DO

        IF ( l2 == lrow ) THEN

!  This row was at the end of the data structure.
!  We have to reset lrow.
!  Preceding rows might already have been deleted, so we
!  have to be prepared to go all the way back to 1.

          DO l = 1, l2
            IF ( indr( lrow ) > 0 ) GO TO 900
            lrow = lrow - 1
          END DO
        END IF
      END IF
      GO TO 900

!  15 Dec 2011: Fatal error (should never happen!).
!  This is a safeguard during work on the f90 version.

  800 inform = 1

  900 RETURN

!  End of subroutine lu7rnk

     END SUBROUTINE lu7rnk

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*-  L U 7 Z A P   S U B R O U T I N E  *-*-*-*-*-*-*-*-*-*-*

     SUBROUTINE lu7zap( m, n, jzap, kzap, lena, lenu, lrow, nrank, a, indr, p, &
                        q, lenr, locr )

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: m, n, jzap, lena, nrank, p( m )
      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: lenu, lrow, indr( lena ),     &
                q( n ), lenr( m ), locr( m )
      REAL ( KIND = rp_ ), INTENT( INOUT ) :: a( lena )
      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: kzap

!-----------------------------------------------------------------------------
!  lu7zap  eliminates all nonzeros in column  jzap  of  U.
!  It also sets  kzap  to the position of  jzap  in pivotal order.
!  Thus, on exit we have  q(kzap) = jzap.
!
!  -- Jul 1987: nrank added.
!  10 May 1988: First f77 version.
!  13 Dec 2011: First f90 version.
!-----------------------------------------------------------------------------

!  Local variables

      INTEGER ( KIND = ip_ ) :: i, k, leni, l, lr1, lr2

      DO k = 1, nrank
        i = p( k )
        leni = lenr( i )
        IF ( leni == 0 ) GO TO 90
        lr1 = locr( i )
        lr2 = lr1 + leni - 1
        DO l = lr1, lr2
          IF ( indr( l ) == jzap ) GO TO 60
        END DO
        GO TO 90

!  Delete the old element.

   60   a( l ) = a( lr2 )
        indr( l ) = indr( lr2 )
        indr( lr2 ) = 0
        lenr( i ) = leni - 1
        lenu = lenu - 1

!  Stop if we know there are no more rows containing  jzap.

   90   kzap = k
        IF ( q( k ) == jzap ) GO TO 800
      END DO

!  nrank must be smaller than n because we haven't found kzap yet.

      DO k = nrank + 1, n
        kzap = k
        IF ( q( k ) == jzap ) EXIT
      END DO

!  See if we zapped the last element in the file.

  800 IF ( lrow > 0 ) THEN
        IF ( indr( lrow ) == 0 ) lrow = lrow - 1
      END IF

!  End of subroutine lu7zap

     END SUBROUTINE lu7zap

!*****************************************************************************
!  File lusol8a.f90
!
!  lu8rpc
!
!  Sparse LU update: Replace Column
!  LUSOL's sparse implementation of the Bartels-Golub update.
!
!  01 May 2002: Derived from LUSOL's original lu8a.f file.
!  01 May 2002: Current version of lusol8a.f.
!  15 Sep 2004: Test nout. gt. 0 to protect write statements.
!  13 Dec 2011: First f90 version.
!  20 Jan 2016: Current version of lusol8a.f90.
!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*-  L U 8 R P C   S U B R O U T I N E  *-*-*-*-*-*-*-*-*-*-*

     SUBROUTINE lu8rpc( mode1, mode2, m, n, jrep, v, w, lena, luparm, parmlu,  &
                        a, indc, indr, p, q, lenc, lenr, locc, locr, inform,   &
                        diag, vnorm )

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: mode1, mode2, m, n, jrep, lena
      INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: luparm( 30 ), indc( lena ),   &
                indr( lena ), p( m ), q( n ), lenc( n ), lenr( m ), locc( n ), &
                locr( m )

!  not used

      REAL ( KIND = rp_ ), INTENT( INOUT ) :: parmlu( 30 ), a( lena ), v( m ), &
             w( n )
      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: inform
      REAL ( KIND = rp_ ), INTENT( OUT ) :: diag, vnorm

!-----------------------------------------------------------------------------
!  lu8rpc  updates the LU factorization A = L*U when column jrep
!  is replaced by some vector v = a(new).
!
!  lu8rpc  is an implementation of the Bartels-Golub update,
!  designed for the case where A is rectangular and/or singular.
!  L is a product of stabilized eliminations (m x m, nonsingular).
!  P U Q is upper trapezoidal (m x n, rank nrank).
!
!  If  mode1 = 0,  the old column is taken to be zero
!  (so it does not have to be removed from U).
!
!  If  mode1 = 1,  the old column need not have been zero.
!
!  If  mode2 = 0,  the new column is taken to be zero.
!                  v(*) is not used or altered.
!
!  If  mode2 = 1,  v(*) must contain the new column a(new).
!  On exit,  v(*)  will satisfy L*v = a(new).
!
!  If  mode2 = 2,  v(*) must satisfy L*v = a(new).
!
!  The array w(*) is not used or altered.
!
!  On entry, all elements of locc are assumed to be zero.
!  On a successful exit (inform /= 7), this will again be true.
!
!  On exit:
!  inform = -1  if the rank of U decreased by 1.
!  inform =  0  if the rank of U stayed the same.
!  inform =  1  if the rank of U increased by 1.
!  inform =  2  if the update seemed to be unstable
!               (diag much bigger than vnorm).
!  inform =  7  if the update was not completed (lack of storage).
!  inform =  8  if jrep is not between 1 and n.
!  inform = 10  (GALAHAD) if lu7rnk found an internal inconsistency.
!
!  -- Jan 1985: Original F66 version.
!  -- Jul 1987: Modified to maintain U in trapezoidal form.
!  10 May 1988: First f77 version.
!  16 Oct 2000: Added test for instability (inform = 2).
!  13 Dec 2011: First f90 version.
!-----------------------------------------------------------------------------

!  Local variables

      LOGICAL :: singlr
      INTEGER ( KIND = ip_ ) :: iw, j1, jsing, klast, krep, l1, lenl, lenu,    &
                lprint, lrow, nout, nrank, nrank0
      REAL ( KIND = rp_ ) :: utol1, utol2

      nout = luparm( 1 )
      lprint = luparm( 2 )
      nrank = luparm( 16 )
      lenl = luparm( 23 )
      lenu = luparm( 24 )
      lrow = luparm( 25 )
      utol1 = parmlu( 4 )
      utol2 = parmlu( 5 )
      nrank0 = nrank
      diag = zero
      vnorm = zero
      IF ( jrep < 1 ) GO TO 980
      IF ( jrep > n ) GO TO 980

!-----------------------------------------------------------------------------
!  If mode1 = 0, there are no elements to be removed from  U
!  but we still have to set  krep  (using a backward loop).
!  Otherwise, use lu7zap to remove column  jrep  from  U
!  and set  krep  at the same time.
!-----------------------------------------------------------------------------

      IF ( mode1 == 0 ) THEN
        krep = n + 1

   10   krep = krep - 1
        IF ( q( krep ) /= jrep ) GO TO 10
      ELSE
        CALL lu7zap( m, n, jrep, krep, lena, lenu, lrow, nrank, a, indr, p, q, &
                     lenr, locr )
      END IF

!-----------------------------------------------------------------------------
!  Insert a new column of u and find klast.
!-----------------------------------------------------------------------------

      IF ( mode2 == 0 ) THEN
        klast = 0
      ELSE
        IF ( mode2 == 1 ) THEN

!  Transform v = a(new) to satisfy  L*v = a(new).

          CALL lu6sol( i1, m, n, v, w, lena, luparm, parmlu, a, indc, indr, p, &
                       q, lenc, lenr, locc, locr, inform, w )
        END IF

!  Insert into U any nonzeros in the top of v.
!  row p(klast) will contain the last nonzero in pivotal order.
!  Note that klast will be in the range ( 0, nrank ).

        CALL lu7add( m, n, jrep, v, lena, luparm, parmlu, lenl, lenu, lrow,    &
                     nrank, a, indr, p, lenr, locr, inform, klast, vnorm )
        IF ( inform == 7 ) GO TO 970
      END IF

!-----------------------------------------------------------------------------
!  In general, the new column causes U to look like this:
!
!                  krep        n                 krep  n
!
!                 ....a.........          ..........a...
!                  .  a        .           .        a  .
!                   . a        .            .       a  .
!                    .a        .             .      a  .
!         P U Q =     a        .    or        .     a  .
!                     b.       .               .    a  .
!                     b .      .                .   a  .
!                     b  .     .                 .  a  .
!                     b   ......                  ..a...  nrank
!                     c                             c
!                     c                             c
!                     c                             c     m
!
!      klast points to the last nonzero "a" or "b".
!      klast = 0 means all "a" and "b" entries are zero.
!-----------------------------------------------------------------------------

      IF ( mode2 == 0 ) THEN
        IF ( krep > nrank ) GO TO 900
      ELSE IF ( nrank < m ) THEN

!  Eliminate any "c"s (in either case).
!  Row nrank + 1 may end up containing one nonzero.

        CALL lu7elm( m, n, jrep, v, lena, luparm, parmlu, lenl, lenu, lrow,    &
                     nrank, a, indc, indr, p, q, lenr, locc, locr, inform,     &
                     diag )
        IF ( inform == 7 ) GO TO 970

        IF ( inform == 1 ) THEN

!  The nonzero is apparently significant.
!  Increase nrank by 1 and make klast point to the bottom.

          nrank = nrank + 1
          klast = nrank
        END IF
      END IF

      IF ( nrank < n ) THEN

!  The column rank is low.
!
!  In the first case, we want the new column to end up in
!  position nrank, so the trapezoidal columns will have a chance
!  later on (in lu7rnk) to pivot in that position.
!
!  Otherwise the new column is not part of the triangle.  We
!  swap it into position nrank so we can judge it for singularity.
!  lu7rnk might choose some other trapezoidal column later.

        IF ( krep < nrank ) THEN
          klast = nrank
        ELSE
          q( krep ) = q( nrank )
          q( nrank ) = jrep
          krep = nrank
        END IF
      END IF

!-----------------------------------------------------------------------------
!  If krep < klast, there are some "b"s to eliminate:
!
!                   krep
!
!                 ....a.........
!                  .  a        .
!                   . a        .
!                    .a        .
!         P U Q =     a        .  krep
!                     b.       .
!                     b .      .
!                     b  .     .
!                     b   ......  nrank
!
!      If krep == klast, there are no "b"s, but the last "a" still
!      has to be moved to the front of row krep (by lu7for).
!-----------------------------------------------------------------------------

      IF ( krep <= klast ) THEN

!  Perform a cyclic permutation on the current pivotal order,
!  and eliminate the resulting row spike.  krep becomes klast.
!  The final diagonal (if any) will be correctly positioned at
!  the front of the new krep-th row.  nrank stays the same.

        CALL lu7cyc( krep, klast, p )
        CALL lu7cyc( krep, klast, q )

        CALL lu7for( m, n, krep, klast, lena, luparm, parmlu, lenl, lenu,      &
                     lrow, a, indc, indr, p, q, lenr, locc, locr, inform, diag )
        IF ( inform == 7 ) GO TO 970
        krep = klast

!  Test for instability (diag much bigger than vnorm).

        singlr = vnorm < utol2 * ABS( diag )
        IF ( singlr ) GO TO 920
      END IF

!-----------------------------------------------------------------------------
!  Test for singularity in column krep (where krep .le. nrank).
!-----------------------------------------------------------------------------

      diag = zero
      iw = p( krep )
      singlr = lenr( iw ) == 0

      IF ( .NOT. singlr ) THEN
        l1 = locr( iw )
        j1 = indr( l1 )
        singlr = j1 /= jrep

        IF ( .NOT. singlr ) THEN
          diag = a( l1 )
          singlr = ABS( diag ) <= utol1 .OR. ABS( diag ) <= utol2 * vnorm
        END IF
      END IF

      IF ( singlr .AND. krep < nrank ) THEN

!  Perform cyclic permutations to move column jrep to the end.
!  Move the corresponding row to position nrank
!  then eliminate the resulting row spike.

        CALL lu7cyc( krep, nrank, p )
        CALL lu7cyc( krep, n, q )

        CALL lu7for( m, n, krep, nrank, lena, luparm, parmlu, lenl, lenu,      &
                     lrow, a, indc, indr, p, q, lenr, locc, locr, inform, diag )
        IF ( inform == 7 ) GO TO 970
      END IF

!  Find the best column to be in position nrank.
!  If singlr, it can't be the new column, jrep.
!  If nothing satisfactory exists, nrank will be decreased.

      IF ( singlr .OR. nrank < n ) THEN
        jsing = 0
        IF ( singlr ) jsing = jrep

        CALL lu7rnk( m, n, jsing, lena, parmlu, lenl, lenu, lrow, nrank, a,    &
                     indc, indr, p, q, lenr, locc, locr, inform, diag )

!  GALAHAD: lu7rnk found an internal inconsistency

        IF ( inform == 1 ) GO TO 985
      END IF

!-----------------------------------------------------------------------------
!  Set inform for exit.
!-----------------------------------------------------------------------------

  900 IF ( nrank == nrank0 ) THEN
        inform = 0
      ELSE IF ( nrank < nrank0 ) THEN
        inform = - 1
        IF ( nrank0 == n ) THEN
          IF ( nout > 0 .AND. lprint >= 0 ) WRITE( nout, 1100 ) jrep, diag
        END IF
      ELSE
        inform = 1
      END IF
      GO TO 990

!  Instability.

  920 inform = 2
      IF ( nout > 0 .AND. lprint >= 0 ) WRITE( nout, 1200 ) jrep, diag
      GO TO 990

!  Not enough storage.

  970 inform = 7
      IF ( nout > 0 .AND. lprint >= 0 ) WRITE( nout, 1700 ) lena
      GO TO 990

!  jrep  is out of range.

  980 inform = 8
      IF ( nout > 0 .AND. lprint >= 0 ) WRITE( nout, 1800 ) m, n, jrep
      GO TO 990

!  GALAHAD: fatal error in lu7rnk.

  985 inform = 10
      IF ( nout > 0 .AND. lprint >= 0 ) WRITE( nout, 1900 ) jrep

!  Exit.

  990 luparm( 10 ) = inform
      luparm( 15 ) = luparm( 15 ) + 1
      luparm( 16 ) = nrank
      luparm( 23 ) = lenl
      luparm( 24 ) = lenu
      luparm( 25 ) = lrow
      RETURN

 1100 FORMAT( / ' lu8rpc  warning.  Singularity after replacing column.',      &
              '    jrep =', i8, '    diag =', es12.2 )
 1200 FORMAT( / ' lu8rpc  warning.  Instability after replacing column.',      &
              '    jrep =', i8, '    diag =', es12.2 )
 1700 FORMAT( / ' lu8rpc  error...  Insufficient storage.', '    lena =', i8 )
 1900 FORMAT( / ' lu8rpc  error...  lu7rnk failed.', '    jrep =', i8 )
 1800 FORMAT( / ' lu8rpc  error...  jrep  is out of range.', '    m =', i8,    &
              '    n =', i8, '    jrep =', i8 )

!  End of subroutine lu8rpc

     END SUBROUTINE lu8rpc

!+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

!-*-*-*-*-*-*-*-*-*-*-*-  J D A M A X   F U N C T I O N  *-*-*-*-*-*-*-*-*-*-*-*

     FUNCTION jdamax( n, x, incx ) RESULT ( iamax )

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: n, incx
      REAL ( KIND = rp_ ), INTENT( IN ) :: x( : )

!  Local variables

      INTEGER ( KIND = ip_ ) :: iamax

!=============================================================================
!  jdamax does the same as idamax in most cases.
!  jdamax > 0 if x contains normal values.
!  jdamax = 0 if n = 0.
!  jdamax < 0 means x(-jdamax) contains the first NaN or Inf.
!
!  29 Jul 2003: First version of jdamax implemented for s5setx.
!  29 Jul 2003: Current version of jdamax
!  15 Mar 2008: First f90 version.
!=============================================================================

      INTRINSIC :: HUGE
      INTEGER ( KIND = ip_ ) :: i, ix, kmax
      REAL ( KIND = rp_ ) :: dmax, xi
      REAL ( KIND = rp_ ), PARAMETER :: realmax = HUGE( realmax )

      IF ( n < 1 ) THEN
        iamax = 0
        RETURN
      END IF

      dmax = zero
      ix = 1
      kmax = 1

      DO i = 1, n
        xi = ABS( x( ix ) )

!  false if xi = Nan or Inf

        IF ( xi <= realmax ) THEN
          IF ( dmax < xi ) THEN
            dmax = xi
            kmax = ix
          END IF
        ELSE
          GO TO 800
        END IF
        ix = ix + incx
      END DO

      iamax = kmax
      RETURN

  800 iamax = - ix

!  End of function jdamax

     END FUNCTION jdamax

   END MODULE GALAHAD_LUSOL_precision
