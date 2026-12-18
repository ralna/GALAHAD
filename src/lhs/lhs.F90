! THIS VERSION: GALAHAD 5.6 - 2026-12-18 AT 13:59 GMT.

#include "galahad_modules.h"

!-*-*-*-*-*-*-*-*-  G A L A H A D _ L H S   M O D U L E  *-*-*-*-*-*-*-*-*-*-

!  Copyright reserved, Gould/Orban/Toint, for GALAHAD productions
!  Principal author: Nick Gould

!  History -
!   originally released GALAHAD Version 2.8. June 29th 2016
!   re-implemented from the description of the algorithm in
!    B. Beachkofski and R. Grandhi, "Improved distributed hypercube
!    sampling", AIAA Paper 2002-1274, GALAHAD Version 5.6, December 2026

  MODULE GALAHAD_LHS_precision

     USE GALAHAD_KINDS_precision, ONLY: ip_, rp_, long_

!     --------------------------------------------------
!    |                                                  |
!    | LHS, compute an array of Latin Hypercube Samples |
!    |                                                  |
!     --------------------------------------------------

     USE GALAHAD_SYMBOLS, ONLY: GALAHAD_ok, GALAHAD_error_restrictions
     USE GALAHAD_SPECFILE_precision, ONLY: SPECFILE_item_type, SPECFILE_read,  &
                                           SPECFILE_assign_value
     USE GALAHAD_SPACE_precision, ONLY: SPACE_resize_array, SPACE_dealloc_array
     USE GALAHAD_NORMS_precision, ONLY: TWO_NORM
     USE GALAHAD_RAND_precision, ONLY: RAND_seed, RAND_set_seed,               &
                                       RAND_get_seed, RAND_random_integer

     IMPLICIT NONE ( TYPE, EXTERNAL )

     PRIVATE
     PUBLIC :: LHS_initialize, LHS_read_specfile, LHS_ihs, LHS_get_seed,       &
               LHS_terminate, LHS_full_initialize, LHS_full_terminate,         &
                LHS_information

!----------------------
!   I n t e r f a c e s
!----------------------

     INTERFACE LHS_initialize
       MODULE PROCEDURE LHS_initialize, LHS_full_initialize
     END INTERFACE LHS_initialize

     INTERFACE LHS_terminate
       MODULE PROCEDURE LHS_terminate, LHS_full_terminate
     END INTERFACE LHS_terminate

!----------------------
!   P a r a m e t e r s
!----------------------

     REAL ( KIND = rp_ ), PARAMETER :: one = 1.0_rp_
     REAL ( KIND = rp_ ), PARAMETER :: infinity = HUGE( one )

!  the random-number generator works modulo 2**31 - 1

     INTEGER ( KIND = ip_ ), PARAMETER :: rand_modulus = 2147483647_ip_

!-------------------------------------------------
!  D e r i v e d   t y p e   d e f i n i t i o n s
!-------------------------------------------------

!  - - - - - - - - - - - - - - - - - - - - - - -
!   control derived type with component defaults
!  - - - - - - - - - - - - - - - - - - - - - - -

     TYPE, PUBLIC :: LHS_control_type

!   error and warning diagnostics occur on stream error

       INTEGER ( KIND = ip_ ) :: error = 6

!   general output occurs on stream out

       INTEGER ( KIND = ip_ ) :: out = 6

!   the level of output required. <= 0 gives no output, >0 debugging

       INTEGER ( KIND = ip_ ) :: print_level = 0

!   the duplication factor. This must be at least 1, a value of 5 is reasonable
!
       INTEGER ( KIND = ip_ ) :: duplication = 5

!   if %space_critical true, every effort will be made to use as little
!    space as possible. This may result in longer computation time

       LOGICAL :: space_critical = .FALSE.

!   if %deallocate_error_fatal is true, any array/pointer deallocation error
!     will terminate execution. Otherwise, computation will continue

       LOGICAL :: deallocate_error_fatal = .FALSE.

!  all output lines will be prefixed by %prefix(2:LEN(TRIM(%prefix))-1)
!   where %prefix contains the required string enclosed in
!   quotes, e.g. "string" or 'string'

       CHARACTER ( LEN = 30 ) :: prefix = '""                            '

     END TYPE LHS_control_type

!  - - - - - - - - - - - - - - - - - - - - - - -
!   inform derived type with component defaults
!  - - - - - - - - - - - - - - - - - - - - - - -

     TYPE, PUBLIC :: LHS_inform_type

!  return status. 0 = success, /= 0 failure

       INTEGER ( KIND = ip_ ) :: status = 0

!  the status of the last attempted allocation/deallocation

       INTEGER ( KIND = ip_ ) :: alloc_status = 0

!  the name of the array for which an allocation/deallocation error ocurred

       CHARACTER ( LEN = 80 ) :: bad_alloc = REPEAT( ' ', 80 )

     END TYPE LHS_inform_type

!  - - - - - - - - - -
!   data derived type
!  - - - - - - - - - -

     TYPE, PUBLIC :: LHS_data_type
       INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: POOL
       INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : , : ) :: TRIAL
       INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : , : ) :: FREE
       REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: DIFF
     END TYPE LHS_data_type

!  - - - - - - - - - - - -
!   full_data derived type
!  - - - - - - - - - - - -

      TYPE, PUBLIC :: LHS_full_data_type
        TYPE ( LHS_data_type ) :: LHS_data
        TYPE ( LHS_control_type ) :: LHS_control
        TYPE ( LHS_inform_type ) :: LHS_inform
      END TYPE LHS_full_data_type

   CONTAINS

!-*-*-  G A L A H A D -  L H S _ I N I T I A L I Z E  S U B R O U T I N E  -*-

     SUBROUTINE LHS_initialize( data, control, inform )

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!   Provide default values for LHS controls

!   Arguments:

!   data     private internal data
!   control  a structure containing control information. See preamble
!   inform   a structure containing output information. See preamble

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( LHS_data_type ), INTENT( INOUT ) :: data
     TYPE ( LHS_control_type ), INTENT( OUT ) :: control
     TYPE ( LHS_inform_type ), INTENT( OUT ) :: inform

!-----------------------------------------------
!   L o c a l   V a r i a b l e s
!-----------------------------------------------

     inform%status = GALAHAD_ok

     RETURN

!  End of subroutine LHS_initialize

     END SUBROUTINE LHS_initialize

!- G A L A H A D -  L H S _ F U L L _ I N I T I A L I Z E  S U B R O U T I N E -

     SUBROUTINE LHS_full_initialize( data, control, inform )

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!   Provide default values for LHS controls

!   Arguments:

!   data     private internal data
!   control  a structure containing control information. See preamble
!   inform   a structure containing output information. See preamble

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( LHS_full_data_type ), INTENT( INOUT ) :: data
     TYPE ( LHS_control_type ), INTENT( OUT ) :: control
     TYPE ( LHS_inform_type ), INTENT( OUT ) :: inform

     CALL LHS_initialize( data%lhs_data, control, inform )

     RETURN

!  End of subroutine LHS_full_initialize

     END SUBROUTINE LHS_full_initialize

!-*-*-*-*-   L H S _ R E A D _ S P E C F I L E  S U B R O U T I N E  -*-*-*-*-

     SUBROUTINE LHS_read_specfile( control, device, alt_specname )

!  Reads the content of a specification file, and performs the assignment of
!  values associated with given keywords to the corresponding control parameters

!  The default values as given by LHS_initialize could (roughly)
!  have been set as:

! BEGIN LHS SPECIFICATIONS (DEFAULT)
!  error-printout-device                           6
!  printout-device                                 6
!  print-level                                     0
!  duplication-factor                              5
!  space-critical                                  no
!  deallocate-error-fatal                          no
!  output-line-prefix                              ""
! END LHS SPECIFICATIONS

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( LHS_control_type ), INTENT( INOUT ) :: control
     INTEGER ( KIND = ip_ ), INTENT( IN ) :: device
     CHARACTER( LEN = * ), OPTIONAL :: alt_specname

!  Programming: Nick Gould and Ph. Toint, January 2002.

!-----------------------------------------------
!   L o c a l   V a r i a b l e s
!-----------------------------------------------

     INTEGER ( KIND = ip_ ), PARAMETER :: error = 1
     INTEGER ( KIND = ip_ ), PARAMETER :: out = error + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: print_level = out + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: duplication = print_level + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: space_critical = duplication + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: deallocate_error_fatal               &
                                            = space_critical + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: prefix = deallocate_error_fatal + 1
     INTEGER ( KIND = ip_ ), PARAMETER :: lspec = prefix
     CHARACTER( LEN = 4 ), PARAMETER :: specname = 'LHS '
     TYPE ( SPECFILE_item_type ), DIMENSION( lspec ) :: spec

!  Define the keywords

     spec%keyword = ''

!  Integer key-words

     spec( error )%keyword = 'error-printout-device'
     spec( out )%keyword = 'printout-device'
     spec( print_level )%keyword = 'print-level'
     spec( duplication )%keyword = 'duplication-factor'

!  Logical key-words

     spec( space_critical )%keyword = 'space-critical'
     spec( deallocate_error_fatal )%keyword = 'deallocate-error-fatal'

!  Character key-words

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
     CALL SPECFILE_assign_value( spec( duplication ),                          &
                                 control%duplication,                          &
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

     END SUBROUTINE LHS_read_specfile

!-*-*-*-*-*-  G A L A H A D -  L H S _ I H S   S U B R O U T I N E  -*-*-*-*-*-

     SUBROUTINE LHS_ihs( n_dimen, n_points, seed, X, control, inform, data )

!  find n_points points in an n_dimen-dimensional Latin hypercube using the
!  improved distributed hypercube sampling (IHS) algorithm of

!    B. Beachkofski and R. Grandhi, "Improved distributed hypercube sampling",
!    American Institute of Aeronautics and Astronautics Paper 2002-1274

!  Each coordinate takes the values 1, ..., n_points, and no two points share
!  a value in any coordinate. Within this restriction, the points are spread
!  out as evenly as possible: they are chosen one at a time, each from a set
!  of %duplication * (number of points still to be chosen) random candidates
!  formed from the coordinate values still available, as the candidate whose
!  distance to its nearest previously-chosen point is closest to the optimal
!  spacing n_points / n_points ** ( 1 / n_dimen )

!  Arguments:

!   n_dimen   (IN) the dimension of the space (n_dimen >= 1)
!   n_points  (IN) the number of points required (n_points >= 1)
!   seed      (INOUT) the seed for the random-number generator. It must be
!             nonzero; on exit it has been updated, so that it may be used
!             for a further independent sample
!   X         (OUT) X(:,j) gives the coordinates of the j-th point
!   control, inform, data - see LHS_initialize. On exit, inform%status is
!             GALAHAD_ok for success, GALAHAD_error_restrictions if n_dimen,
!             n_points or seed is invalid, and GALAHAD_error_allocate if
!             workspace could not be allocated

!  Dummy arguments

     INTEGER ( KIND = ip_ ), INTENT( IN ) :: n_dimen, n_points
     INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: seed
     INTEGER ( KIND = ip_ ), INTENT( INOUT ),                                  &
                             DIMENSION( n_dimen, n_points ) :: X
     TYPE ( LHS_control_type ), INTENT( IN ) :: control
     TYPE ( LHS_inform_type ), INTENT( INOUT ) :: inform
     TYPE ( LHS_data_type ), INTENT( INOUT ) :: data

!  Local variables

     INTEGER ( KIND = ip_ ) :: coord, placed, pos, cand, chosen, next, copies
     INTEGER ( KIND = ip_ ) :: n_free, n_trial, start, held
     TYPE ( RAND_seed ) :: generator
     REAL ( KIND = rp_ ) :: spacing, separation, nearest, misfit, least_misfit
     CHARACTER ( LEN = 80 ) :: array_name

!  check the input data

     IF ( n_dimen < 1 .OR. n_points < 1 .OR. seed == 0 ) THEN
       IF ( control%error > 0 .AND. control%print_level > 0 )                  &
         WRITE( control%error, "( A, ' LHS_ihs error: n_dimen = ', I0,         &
        &  ', n_points = ', I0, ' and seed = ', I0, ' violate n_dimen >= 1,',  &
        &  ' n_points >= 1 and seed /= 0' )" )                                 &
           TRIM( control%prefix( 2 : LEN( TRIM( control%prefix ) ) - 1 ) ),    &
           n_dimen, n_points, seed
       inform%status = GALAHAD_error_restrictions ; RETURN
     END IF

!  start the random-number generator from the seed, mapped into the range
!  [1, rand_modulus - 1]

     start = MOD( seed, rand_modulus )
     IF ( start < 0 ) start = start + rand_modulus
     IF ( start == 0 ) start = 1
     CALL RAND_set_seed( generator, start )

!  allocate workspace: FREE(coord,1:n_free) holds the values still free for
!  coordinate coord, TRIAL(:,cand) the cand-th candidate point, POOL the
!  values from which the candidates' coordinates are drawn, and DIFF the
!  difference between two points

     copies = MAX( control%duplication, 1_ip_ )

     array_name = 'lhs: data%FREE'
     CALL SPACE_resize_array( n_dimen, n_points, data%FREE,                    &
            inform%status, inform%alloc_status, array_name = array_name,       &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            bad_alloc = inform%bad_alloc, out = control%error )
     IF ( inform%status /= GALAHAD_ok ) RETURN

     array_name = 'lhs: data%TRIAL'
     CALL SPACE_resize_array( n_dimen, copies * n_points, data%TRIAL,          &
            inform%status, inform%alloc_status, array_name = array_name,       &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            bad_alloc = inform%bad_alloc, out = control%error )
     IF ( inform%status /= GALAHAD_ok ) RETURN

     array_name = 'lhs: data%POOL'
     CALL SPACE_resize_array( copies * n_points, data%POOL,                    &
            inform%status, inform%alloc_status, array_name = array_name,       &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            bad_alloc = inform%bad_alloc, out = control%error )
     IF ( inform%status /= GALAHAD_ok ) RETURN

     array_name = 'lhs: data%DIFF'
     CALL SPACE_resize_array( n_dimen, data%DIFF,                              &
            inform%status, inform%alloc_status, array_name = array_name,       &
            deallocate_error_fatal = control%deallocate_error_fatal,           &
            exact_size = control%space_critical,                               &
            bad_alloc = inform%bad_alloc, out = control%error )
     IF ( inform%status /= GALAHAD_ok ) RETURN

!  the optimal spacing between points

     spacing = REAL( n_points, KIND = rp_ ) /                                  &
           REAL( n_points, KIND = rp_ ) ** ( one / REAL( n_dimen, KIND = rp_ ) )

!  initially every value is available for every coordinate

     DO placed = 1, n_points
       data%FREE( : n_dimen, placed ) = placed
     END DO
     n_free = n_points

!  the last point is chosen at random

     DO coord = 1, n_dimen
       CALL RAND_random_integer( generator, n_free, pos )
       X( coord, n_points ) = data%FREE( coord, pos )
       data%FREE( coord, pos ) = data%FREE( coord, n_free )
     END DO
     n_free = n_free - 1

!  choose the points next = n_points - 1, ..., 2 in turn

     DO next = n_points - 1, 2, - 1

!  form the candidates. For each coordinate, every available value appears
!  copies times among the candidates, in a random order

       n_trial = copies * n_free
       DO coord = 1, n_dimen
         DO cand = 1, n_trial
           data%POOL( cand ) = data%FREE( coord, MOD( cand - 1, n_free ) + 1 )
         END DO
         DO cand = 1, n_trial
           CALL RAND_random_integer( generator, n_trial - cand + 1, pos )
           pos = pos + cand - 1
           held = data%POOL( pos )
           data%POOL( pos ) = data%POOL( cand )
           data%TRIAL( coord, cand ) = held
         END DO
       END DO

!  pick the candidate whose distance to its nearest chosen point is closest
!  to the optimal spacing

       chosen = 1 ; least_misfit = infinity
       DO cand = 1, n_trial
         nearest = infinity
         DO placed = next + 1, n_points
           data%DIFF( : n_dimen ) = REAL( data%TRIAL( : n_dimen, cand )        &
                                         - X( : n_dimen, placed ), KIND = rp_ )
           separation = TWO_NORM( data%DIFF( : n_dimen ) )
           nearest = MIN( nearest, separation )
         END DO
         misfit = ABS( nearest - spacing )
         IF ( misfit < least_misfit ) THEN
           chosen = cand ; least_misfit = misfit
         END IF
       END DO
       X( : n_dimen, next ) = data%TRIAL( : n_dimen, chosen )

!  the coordinates of the chosen point are no longer available

       DO coord = 1, n_dimen
         DO pos = 1, n_free
           IF ( data%FREE( coord, pos ) == X( coord, next ) ) THEN
             data%FREE( coord, pos ) = data%FREE( coord, n_free )
             EXIT
           END IF
         END DO
       END DO
       n_free = n_free - 1
     END DO

!  the first point takes the values that remain

     IF ( n_points > 1 ) X( : n_dimen, 1 ) = data%FREE( : n_dimen, 1 )

!  return the updated seed

     CALL RAND_get_seed( generator, seed )
     inform%status = GALAHAD_ok
     RETURN

!  End of subroutine LHS_ihs

     END SUBROUTINE LHS_ihs

!-*-*-*-  G A L A H A D -  L H S _ g e t _ s e e d  S U B R O U T I N E  -*-*-*-

     SUBROUTINE LHS_get_seed( seed )

!  return a seed for LHS_ihs that depends on the current date and time, to
!  the nearest millisecond

!  Arguments:

!   seed (OUT) the seed, in the range [1, 2**31 - 2]

!  Dummy arguments

     INTEGER ( KIND = ip_ ), INTENT( OUT ) :: seed

!  Local variables

     INTEGER ( KIND = ip_ ) :: turn, discard
     INTEGER ( KIND = long_ ) :: ticks, tick_rate, tick_max, stamp
     INTEGER, DIMENSION( 8 ) :: now
     TYPE ( RAND_seed ) :: generator

!  now = (year, month, day, time zone, hour, minute, second, millisecond);
!  any discard that is unavailable is returned as - HUGE( 0 ), and taken as 0

     CALL DATE_AND_TIME( VALUES = now )
     now = MAX( now, 0 ) ; now( 2 : 3 ) = MAX( now( 2 : 3 ), 1 )

!  ticks the milliseconds since the start of the year (approximately)

     stamp = INT( now( 8 ), KIND = long_ ) + 1000_long_ *                      &
             ( INT( now( 7 ), KIND = long_ ) + 60_long_ *                      &
             ( INT( now( 6 ), KIND = long_ ) + 60_long_ *                      &
             ( INT( now( 5 ), KIND = long_ ) + 24_long_ *                      &
             ( INT( now( 3 ) - 1, KIND = long_ ) + 31_long_ *                  &
               INT( now( 2 ) - 1, KIND = long_ ) ) ) ) )

!  add the processor clock ticks, if there is one

     CALL SYSTEM_CLOCK( ticks, tick_rate, tick_max )
     IF ( tick_max > 0 ) stamp = stamp + ticks
     stamp = MOD( stamp, INT( rand_modulus, KIND = long_ ) )
     IF ( stamp <= 0 ) stamp = 1

!  scramble it by advancing the random-number generator a few times

     CALL RAND_set_seed( generator, INT( stamp, KIND = ip_ ) )
     DO turn = 1, 3
       CALL RAND_random_integer( generator, 2_ip_, discard )
     END DO
     CALL RAND_get_seed( generator, seed )
     RETURN

!  End of subroutine LHS_get_seed

     END SUBROUTINE LHS_get_seed

!-*-*-  G A L A H A D -  L H S _ t e r m i n a t e  S U B R O U T I N E -*-*-

      SUBROUTINE LHS_terminate( data, control, inform )

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!   Deallocate all private storage

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

      TYPE ( LHS_data_type ), INTENT( INOUT ) :: data
      TYPE ( LHS_control_type ), INTENT( IN ) :: control
      TYPE ( LHS_inform_type ), INTENT( INOUT ) :: inform

!  Local variables

      CHARACTER ( LEN = 80 ) :: array_name

!  Deallocate all remaining allocated arrays

      array_name = 'lhs: data%POOL'
      CALL SPACE_dealloc_array( data%POOL, inform%status,                      &
             inform%alloc_status, array_name = array_name,                     &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'lhs: data%TRIAL'
      CALL SPACE_dealloc_array( data%TRIAL, inform%status,                     &
             inform%alloc_status, array_name = array_name,                     &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'lhs: data%FREE'
      CALL SPACE_dealloc_array( data%FREE, inform%status,                      &
             inform%alloc_status, array_name = array_name,                     &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'lhs: data%DIFF'
      CALL SPACE_dealloc_array( data%DIFF, inform%status,                      &
             inform%alloc_status, array_name = array_name,                     &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      RETURN

!  end of subroutine LHS_terminate

      END SUBROUTINE LHS_terminate

! -  G A L A H A D -  L H S _ f u l l _ t e r m i n a t e  S U B R O U T I N E -

     SUBROUTINE LHS_full_terminate( data, control, inform )

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!   Deallocate all private storage

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( LHS_full_data_type ), INTENT( INOUT ) :: data
     TYPE ( LHS_control_type ), INTENT( IN ) :: control
     TYPE ( LHS_inform_type ), INTENT( INOUT ) :: inform

!  deallocate workspace

     CALL LHS_terminate( data%lhs_data, control, inform )
     RETURN

!  End of subroutine LHS_full_terminate

     END SUBROUTINE LHS_full_terminate

! -----------------------------------------------------------------------------
! =============================================================================
! -----------------------------------------------------------------------------
!              specific interfaces to make calls from C easier
! -----------------------------------------------------------------------------
! =============================================================================
! -----------------------------------------------------------------------------

!-*-  G A L A H A D -  L H S _ i n f o r m a t i o n   S U B R O U T I N E  -*-

     SUBROUTINE LHS_information( data, inform, status )

!  return solver information during or after solution by LHS
!  See LHS_solve for a description of the required arguments

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( LHS_full_data_type ), INTENT( INOUT ) :: data
     TYPE ( LHS_inform_type ), INTENT( OUT ) :: inform
     INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status

!  recover inform from internal data

     inform = data%lhs_inform

!  flag a successful call

     status = GALAHAD_ok
     RETURN

!  end of subroutine LHS_information

     END SUBROUTINE LHS_information

!  end of module GALAHAD_LHS

  END MODULE GALAHAD_LHS_precision
