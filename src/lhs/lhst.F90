! THIS VERSION: GALAHAD 5.6 - 2026-12-18 AT 13:36 GMT.
#include "galahad_modules.h"
   PROGRAM GALAHAD_LHS_TEST
   USE GALAHAD_KINDS_precision
   USE GALAHAD_SYMBOLS
   USE GALAHAD_LHS_precision
   IMPLICIT NONE
   TYPE ( LHS_control_type ) :: control
   TYPE ( LHS_inform_type ) :: inform
   TYPE ( LHS_data_type ) :: data
   INTEGER ( KIND = ip_ ), PARAMETER :: n_dimen = 7    ! dimension
   INTEGER ( KIND = ip_ ), PARAMETER :: n_points = 2   ! # points required
   INTEGER ( KIND = ip_ ) :: X( n_dimen, n_points )    ! points
   INTEGER ( KIND = ip_ ) :: j, seed

!  the dimensions and numbers of points of the further tests

   INTEGER ( KIND = ip_ ), PARAMETER :: n_tests = 6
   INTEGER ( KIND = ip_ ), PARAMETER, DIMENSION( n_tests ) ::                  &
     dimens = (/ 1, 4, 2, 3, 5, 2 /), points = (/ 4, 1, 10, 20, 40, 50 /)
   INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : , : ) :: Y, Z
   INTEGER ( KIND = ip_ ) :: failures, i, k, seed_y, seed_z, t

   CALL LHS_initialize( data, control, inform )             ! set controls

!  LHS_get_seed gives a seed that depends on the time, so check only that it
!  is valid, and use a fixed seed to make the test repeatable

   failures = 0
   CALL LHS_get_seed( seed )
   IF ( seed < 1 ) THEN
     WRITE( 6, "( ' FAILED: LHS_get_seed gives seed = ', I0 )" ) seed
     failures = failures + 1
   END IF
   seed = 1
   CALL LHS_ihs( n_dimen, n_points, seed, X,                                   &
                 control, inform, data )                    ! generate points
   IF ( inform%status == 0 ) THEN                           ! Successful return
    DO j = 1, n_points
      WRITE( 6, "( ' point ', I0, ' =', 7I3 )" ) j, X( : , j )
    END DO
   ELSE                                                      ! Error returns
     WRITE( 6, "( ' LHS_ihs exit status = ', I6 ) " ) inform%status
   END IF

!  check that the samples form a Latin hypercube, that is that each
!  coordinate is a permutation of 1, ..., n_points, and that the same seed
!  gives the same samples

   IF ( inform%status /= GALAHAD_ok ) failures = failures + 1
   DO t = 1, n_tests
     ALLOCATE( Y( dimens( t ), points( t ) ), Z( dimens( t ), points( t ) ) )
     seed_y = 3 * t ; seed_z = seed_y
     CALL LHS_ihs( dimens( t ), points( t ), seed_y, Y, control, inform, data )
     IF ( inform%status /= GALAHAD_ok ) THEN
       WRITE( 6, "( ' FAILED: n_dimen = ', I0, ', n_points = ', I0,            &
      &  ', status = ', I0 )" ) dimens( t ), points( t ), inform%status
       failures = failures + 1
     ELSE
       DO i = 1, dimens( t )
         DO k = 1, points( t )
           IF ( COUNT( Y( i, : ) == k ) /= 1 ) THEN
             WRITE( 6, "( ' FAILED: n_dimen = ', I0, ', n_points = ', I0,      &
            &  ', coordinate ', I0, ' is not a permutation' )" )               &
               dimens( t ), points( t ), i
             failures = failures + 1
             EXIT
           END IF
         END DO
       END DO
       CALL LHS_ihs( dimens( t ), points( t ), seed_z, Z, control, inform,     &
                     data )
       IF ( ANY( Y /= Z ) .OR. seed_y /= seed_z ) THEN
         WRITE( 6, "( ' FAILED: n_dimen = ', I0, ', n_points = ', I0,          &
        &  ', the same seed gives different samples' )" )                      &
           dimens( t ), points( t )
         failures = failures + 1
       END IF
     END IF
     DEALLOCATE( Y, Z )
   END DO

!  check the error exits for invalid data

   seed = 0
   CALL LHS_ihs( n_dimen, n_points, seed, X, control, inform, data )
   IF ( inform%status /= GALAHAD_error_restrictions ) THEN
     WRITE( 6, "( ' FAILED: seed = 0 gives status ', I0 )" ) inform%status
     failures = failures + 1
   END IF
   seed = 1
   CALL LHS_ihs( 0_ip_, n_points, seed, X, control, inform, data )
   IF ( inform%status /= GALAHAD_error_restrictions ) THEN
     WRITE( 6, "( ' FAILED: n_dimen = 0 gives status ', I0 )" ) inform%status
     failures = failures + 1
   END IF

   CALL LHS_terminate( data, control, inform )    ! deallocate workspace arrays
   IF ( failures > 0 ) THEN
     WRITE( 6, "( 1X, I0, ' tests FAILED' )" ) failures
     STOP 1
   END IF
   WRITE( 6, "( ' tests completed' )" )
   END PROGRAM GALAHAD_LHS_TEST
