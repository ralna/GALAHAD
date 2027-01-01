! THIS VERSION: GALAHAD 5.6 - 2027-01-01 AT 07:35 GMT.
! SPDX-License-Identifier: BSD-3-Clause
#include "galahad_modules.h"
   PROGRAM GALAHAD_FDC_test    !! to be expanded
   USE GALAHAD_KINDS_precision
   USE GALAHAD_FDC_precision
   USE GALAHAD_SYMBOLS, ONLY: GALAHAD_ok, GALAHAD_error_unknown_solver,       &
                              GALAHAD_unavailable_option
   IMPLICIT NONE
   INTEGER ( KIND = ip_ ), PARAMETER :: n = 4, m = 3, a_ne = 10
   INTEGER ( KIND = ip_ ) :: A_ptr( m + 1 ), A_col( a_ne )
   REAL ( KIND = rp_ ) :: A_val( a_ne ), B( m )
   INTEGER ( KIND = ip_ ), ALLOCATABLE :: DEPEN( : )
   INTEGER ( KIND = ip_ ) :: n_depen
   TYPE ( FDC_data_type ) :: data
   TYPE ( FDC_control_type ) :: control
   TYPE ( FDC_inform_type ) :: inform
   INTEGER ( KIND = long_ ) :: seed = 12345
   INTEGER ( KIND = ip_ ) :: failures = 0
   A_val = (/ 1.0_rp_, 2.0_rp_, 3.0_rp_, 4.0_rp_, 2.0_rp_, -4.0_rp_, 6.0_rp_,  &
             -8.0_rp_, 5.0_rp_, 10.0_rp_ /)
   A_col = (/ 1, 2, 3, 4, 1, 2, 3, 4, 2, 4 /)
   A_ptr = (/ 1, 5, 9, 11 /)
   B = (/ 5.0_rp_, 10.0_rp_, 0.0_rp_ /)
   CALL FDC_initialize( data, control, inform )  ! Initialize control parameters
!  control%print_level = 1
   control%use_sls = .TRUE.
   control%symmetric_linear_solver = 'sytr'
!  control%symmetric_linear_solver = 'ma57'
   control%symmetric_linear_solver = 'slblt'
   CALL FDC_find_dependent( n, m, A_val, A_col, A_ptr, B, n_depen, DEPEN,      &
                            data, control, inform ) ! Check for dependencies
   WRITE( 6, "( ' linear solver used: ', A )" ) inform%SLS_inform%solver
   IF ( inform%status == 0 ) THEN              ! Successful return
     IF ( n_depen == 0 ) THEN
       WRITE( 6, "( ' FDC_find_dependent - no dependencies ' )" )
     ELSE
       WRITE( 6, "( ' FDC_find_dependent -',                                   &
      &  ' indices of dependent constraint(s):', 3I3 )") DEPEN( : n_depen )
     END IF
   ELSE                                        !  Error returns
     WRITE( 6, "( ' FDC_find_dependent exit status = ', I6 ) " ) inform%status
   END IF
   CALL FDC_terminate( data, control, inform, DEPEN ) ! Delete workspace

!  consistent systems with dependent rows

   CALL DEPENDENT_TESTS( 'sytr' )
   CALL DEPENDENT_TESTS( 'slblt' )

!  the same with the factorization scaled by SLS, which FDC should ignore

   CALL DEPENDENT_TESTS( 'slblt', - 1_ip_ )
   CALL DEPENDENT_TESTS( 'slblt', - 2_ip_ )
   IF ( failures > 0 ) STOP 1

   CONTAINS

!-*-*-*-*-  D E P E N D E N T _ T E S T S   S U B R O U T I N E  -*-*-*-*-

     SUBROUTINE DEPENDENT_TESTS( solver, scaling )

!  generate random consistent systems A x = c with n = 20 and m = 10, in
!  which the last five rows are combinations of the first five, and check
!  that FDC finds the five dependent rows and judges the system consistent.
!  If scaling is present, it is used as the SLS scaling

!  Dummy arguments

     CHARACTER ( LEN = * ), INTENT( IN ) :: solver
     INTEGER ( KIND = ip_ ), OPTIONAL, INTENT( IN ) :: scaling

!  Local variables

     INTEGER ( KIND = ip_ ), PARAMETER :: nd = 20, md = 10, mr = 5
     INTEGER ( KIND = ip_ ), PARAMETER :: trials = 100
     INTEGER ( KIND = ip_ ) :: i, j, trial, ne, fails
     INTEGER ( KIND = ip_ ) :: Ad_ptr( md + 1 ), Ad_col( md * nd )
     REAL ( KIND = rp_ ) :: Ad_val( md * nd ), Cd( md ), X( nd )
     REAL ( KIND = rp_ ) :: Ad( md, nd )

     fails = 0
     DO trial = 1, trials

!  the first mr rows are sparse and random, the remainder are combinations

       Ad = 0.0_rp_
       DO i = 1, mr
         DO j = 1, nd
           IF ( RAND( ) < 0.2_rp_ ) Ad( i, j ) = 2.0_rp_ * RAND( ) - 1.0_rp_
         END DO
         IF ( COUNT( Ad( i, : ) /= 0.0_rp_ ) == 0 ) Ad( i, i ) = 1.0_rp_
       END DO
       DO i = mr + 1, md
         Ad( i, : ) = Ad( i - mr, : )                                          &
                     + 0.5_rp_ * Ad( MAX( 1_ip_, i - mr - 1 ), : )
       END DO

!  a consistent right-hand side

       DO j = 1, nd
         X( j ) = 2.0_rp_ * RAND( ) - 1.0_rp_
       END DO
       Cd = MATMUL( Ad, X )

!  store A by rows

       ne = 0
       Ad_ptr( 1 ) = 1
       DO i = 1, md
         DO j = 1, nd
           IF ( Ad( i, j ) /= 0.0_rp_ ) THEN
             ne = ne + 1 ; Ad_col( ne ) = j ; Ad_val( ne ) = Ad( i, j )
           END IF
         END DO
         Ad_ptr( i + 1 ) = ne + 1
       END DO

       CALL FDC_initialize( data, control, inform )
       control%use_sls = .TRUE.
       control%symmetric_linear_solver = solver
       IF ( PRESENT( scaling ) ) control%SLS_control%scaling = scaling
       CALL FDC_find_dependent( nd, md, Ad_val( : ne ), Ad_col( : ne ),        &
                                Ad_ptr, Cd, n_depen, DEPEN,                    &
                                data, control, inform )
       IF ( inform%status == GALAHAD_error_unknown_solver .OR.                 &
            inform%status == GALAHAD_unavailable_option ) THEN
         CALL FDC_terminate( data, control, inform, DEPEN )
         WRITE( 6, "( 1X, A, ' unavailable, dependent tests skipped' )" ) solver
         RETURN
       END IF
       IF ( inform%status /= GALAHAD_ok .OR. n_depen /= md - mr ) THEN
         fails = fails + 1
         IF ( fails <= 5 ) WRITE( 6, "( 1X, A, ' trial ', I0, ' status ', I0,  &
        &  ' dependencies ', I0 )" ) solver, trial, inform%status, n_depen
       END IF
       CALL FDC_terminate( data, control, inform, DEPEN )
     END DO
     IF ( PRESENT( scaling ) ) THEN
       WRITE( 6, "( 1X, A, ' (SLS scaling ', I0, '): ', I0, ' of ', I0,        &
      &  ' dependent systems correctly analysed' )" )                          &
         solver, scaling, trials - fails, trials
     ELSE
       WRITE( 6, "( 1X, A, ': ', I0, ' of ', I0, ' dependent systems',         &
      &  ' correctly analysed' )" ) solver, trials - fails, trials
     END IF
     failures = failures + fails

!  End of subroutine DEPENDENT_TESTS

     END SUBROUTINE DEPENDENT_TESTS

!-*-*-*-*-*-*-*-*-*-*-*-   R A N D   F U N C T I O N  -*-*-*-*-*-*-*-*-*-*-*-

     FUNCTION RAND( )

!  uniform random number in [0,1) (Park-Miller minimal standard generator)

     REAL ( KIND = rp_ ) :: RAND
     seed = MOD( 16807_long_ * seed, 2147483647_long_ )
     RAND = REAL( seed, rp_ ) / 2147483647.0_rp_

!  End of function RAND

     END FUNCTION RAND

   END PROGRAM GALAHAD_FDC_test

