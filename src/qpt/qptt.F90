! THIS VERSION: GALAHAD 5.6 - 2026-12-15 AT 11:54 GMT.
#include "galahad_modules.h"
   PROGRAM GALAHAD_QPT_test_deck
   USE GALAHAD_KINDS_precision
   USE GALAHAD_QPT_precision
   USE, INTRINSIC :: IEEE_ARITHMETIC, ONLY: IEEE_VALUE, IEEE_QUIET_NAN,        &
                                            IEEE_POSITIVE_INF
   IMPLICIT NONE
   REAL ( KIND = rp_ ), PARAMETER :: infinity = 10.0_rp_ ** 20 !solver-dependent
   TYPE ( QPT_problem_type ) :: p
   INTEGER ( KIND = ip_ ), PARAMETER :: n = 3, m = 2, h_ne = 4, a_ne = 4
! start problem data
   ALLOCATE( p%name( 6 ) )
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y( m ), p%Z( n ) )
   p%name = TRANSFER( 'QPprob', p%name )      ! name
   p%new_problem_structure = .TRUE.           ! new structure
   p%Hessian_kind = - 1 ; p%gradient_kind = - 1 ! generic quadratic program
   p%n = n ; p%m = m ; p%f = 1.0_rp_           ! dimensions & objective constant
   p%G = (/ 0.0_rp_,  2.0_rp_,  0.0_rp_ /)         ! objective gradient
   p%C_l = (/ 1.0_rp_,  2.0_rp_ /)               ! constraint lower bound
   p%C_u = (/ 2.0_rp_,  2.0_rp_ /)               ! constraint upper bound
   p%X_l = (/ - 1.0_rp_,  - infinity, - infinity /) ! variable lower bound
   p%X_u = (/ 1.0_rp_,  infinity, 2.0_rp_ /)     ! variable upper bound
   p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_ ! start from zero
!  sparse co-ordinate storage format
   CALL QPT_put_H( p%H%type, 'COORDINATE' )  ! Specify co-ordinate
   CALL QPT_put_A( p%A%type, 'COORDINATE' )  ! storage for H and A
   ALLOCATE( p%H%val( h_ne ), p%H%row( h_ne ), p%H%col( h_ne ) )
   ALLOCATE( p%A%val( a_ne ), p%A%row( a_ne ), p%A%col( a_ne ) )
   p%H%val = (/ 1.0_rp_,  2.0_rp_,  3.0_rp_,  4.0_rp_ /) ! Hessian H
   p%H%row = (/ 1, 2, 3, 3 /)                     ! NB lower triangle
   p%H%col = (/ 1, 2, 3, 1 /) ; p%H%ne = h_ne
   p%A%val = (/ 2.0_rp_,  1.0_rp_,  1.0_rp_,  1.0_rp_ /) ! Jacobian A
   p%A%row = (/ 1, 1, 2, 2 /)
   p%A%col = (/ 1, 2, 2, 3 /) ; p%A%ne = a_ne
! problem data complete
! now call minimizer ....
! ...
! ... minimization call completed.

!  check that QPT_find_non_finite finds the first non-finite data

   CALL FINITE_TESTS( p )

!  Deallocate arrays

   DEALLOCATE( p%name, p%G, p%X_l, p%X_u, p%C, p%C_l, p%C_u, p%X, p%Y, p%Z )
   DEALLOCATE( p%H%val, p%H%row, p%H%col, p%H%type )
   DEALLOCATE( p%A%val, p%A%row, p%A%col, p%A%type )

!  check that QPT_put_H and QPT_put_A accept the storage keywords in any case,
!  store them in upper case, and reject unknown keywords with inform = - 2

   CALL KEYWORD_TESTS( )
   WRITE( 6, "( ' run terminated successfully ' )" )

   CONTAINS

!-*-*-*-*-*-*-*-   F I N I T E _ T E S T S   S U B R O U T I N E   -*-*-*-*-*-*-

     SUBROUTINE FINITE_TESTS( p )

!  Poison each component of the problem p in turn with a NaN or an infinity,
!  and check that QPT_find_non_finite reports the right component and entry

!  Dummy arguments

     TYPE ( QPT_problem_type ), INTENT( INOUT ) :: p

!  Local variables

     INTEGER ( KIND = ip_ ) :: failures
     REAL ( KIND = rp_ ) :: nan, inf, save
     REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: h_save

     nan = IEEE_VALUE( nan, IEEE_QUIET_NAN )
     inf = IEEE_VALUE( inf, IEEE_POSITIVE_INF )
     failures = 0

!  the original data, with some infinite bounds, are finite

     CALL CHECK( p, failures, 'clean', ' ', 0_ip_ )

!  the objective constant, gradient and starting point

     save = p%f
     p%f = nan
     CALL CHECK( p, failures, 'f', 'f', 0_ip_ )
     p%f = save
     save = p%G( 2 ) ; p%G( 2 ) = inf
     CALL CHECK( p, failures, 'G', 'G', 2_ip_ )
     p%gradient_kind = 0 ; CALL CHECK( p, failures, 'G unused', ' ', 0_ip_ )
     p%gradient_kind = - 1 ; p%G( 2 ) = save
     save = p%X( 3 )
     p%X( 3 ) = - inf
     CALL CHECK( p, failures, 'X', 'X', 3_ip_ )
     p%X( 3 ) = save

!  the Hessian in co-ordinate, sparse-by-rows and dense formats

     save = p%H%val( 3 ) ; p%H%val( 3 ) = nan
     CALL CHECK( p, failures, 'H coordinate', 'H', 3_ip_ )
     p%Hessian_kind = 0 ; CALL CHECK( p, failures, 'H unused', ' ', 0_ip_ )
     p%Hessian_kind = - 1
     p%H%ne = 2
     CALL CHECK( p, failures, 'H beyond ne', ' ', 0_ip_ )
     p%H%ne = h_ne
     CALL QPT_put_H( p%H%type, 'SPARSE_BY_ROWS' )
     ALLOCATE( p%H%ptr( n + 1 ) ) ; p%H%ptr = (/ 1, 2, 3, 5 /)
     CALL CHECK( p, failures, 'H sparse by rows', 'H', 3_ip_ )
     DEALLOCATE( p%H%ptr )
     p%H%val( 3 ) = save
     ALLOCATE( h_save( h_ne ) ) ; h_save = p%H%val ; DEALLOCATE( p%H%val )
     ALLOCATE( p%H%val( ( n * ( n + 1 ) ) / 2 ) )
     CALL QPT_put_H( p%H%type, 'DENSE' )
     p%H%val = 1.0_rp_ ; p%H%val( 6 ) = inf
     CALL CHECK( p, failures, 'H dense', 'H', 6_ip_ )
     DEALLOCATE( p%H%val ) ; ALLOCATE( p%H%val( h_ne ) ) ; p%H%val = h_save
     DEALLOCATE( h_save )
     CALL QPT_put_H( p%H%type, 'COORDINATE' )

!  the Jacobian

     save = p%A%val( 4 ) ; p%A%val( 4 ) = nan
     CALL CHECK( p, failures, 'A', 'A', 4_ip_ ) ; p%A%val( 4 ) = save

!  the bounds may be infinite, but not NaN

     save = p%X_l( 1 ) ; p%X_l( 1 ) = - inf
     CALL CHECK( p, failures, 'X_l infinite', ' ', 0_ip_ )
     p%X_l( 1 ) = nan
     CALL CHECK( p, failures, 'X_l', 'X_l', 1_ip_ )
     p%X_l( 1 ) = save
     save = p%X_u( 2 ) ; p%X_u( 2 ) = nan
     CALL CHECK( p, failures, 'X_u', 'X_u', 2_ip_ ) ; p%X_u( 2 ) = save
     save = p%C_l( 2 ) ; p%C_l( 2 ) = nan
     CALL CHECK( p, failures, 'C_l', 'C_l', 2_ip_ ) ; p%C_l( 2 ) = save
     save = p%C_u( 1 ) ; p%C_u( 1 ) = inf
     CALL CHECK( p, failures, 'C_u infinite', ' ', 0_ip_ )
     p%C_u( 1 ) = nan
     CALL CHECK( p, failures, 'C_u', 'C_u', 1_ip_ )
     p%C_u( 1 ) = save

     IF ( failures > 0 ) STOP 1
     WRITE( 6, "( ' finite-data tests: all passed' )" )
     RETURN

!  End of subroutine FINITE_TESTS

     END SUBROUTINE FINITE_TESTS

!-*-*-*-*-*-*-*-*-*-*   C H E C K   S U B R O U T I N E   -*-*-*-*-*-*-*-*-*-*-*

     SUBROUTINE CHECK( p, failures, case, expected_component, expected_index )

!  Check that QPT_find_non_finite reports expected_component and
!  expected_index for the problem p, and count a failure if not

!  Dummy arguments

     TYPE ( QPT_problem_type ), INTENT( IN ) :: p
     INTEGER ( KIND = ip_ ), INTENT( INOUT ) :: failures
     CHARACTER ( LEN = * ), INTENT( IN ) :: case, expected_component
     INTEGER ( KIND = ip_ ), INTENT( IN ) :: expected_index

!  Local variables

     INTEGER ( KIND = ip_ ) :: index
     CHARACTER ( LEN = 6 ) :: component

     CALL QPT_find_non_finite( p, component, index )
     IF ( component /= expected_component .OR. index /= expected_index ) THEN
       WRITE( 6, "( 1X, A, ': component ', A, ', entry ', I0, ' FAILED' )" )   &
         case, TRIM( component ), index
       failures = failures + 1
     END IF

!  End of subroutine CHECK

     END SUBROUTINE CHECK

!-*-*-*-*-*-*-   K E Y W O R D _ T E S T S   S U B R O U T I N E   -*-*-*-*-*-*-

     SUBROUTINE KEYWORD_TESTS( )

!  Local variables

     INTEGER ( KIND = ip_ ) :: i, inform, failures
     CHARACTER ( LEN = 17 ), DIMENSION( 7 ), PARAMETER ::                      &
       a_types = (/ 'dense            ', 'Dense_By_Rows    ',                  &
                    'dense_by_columns ', 'Sparse_By_Rows   ',                  &
                    'sparse_by_columns', 'coordinate       ',                  &
                    'diagonal         ' /)
     CHARACTER ( LEN = 15 ), DIMENSION( 5 ), PARAMETER ::                      &
       h_types = (/ 'diagonal       ', 'Scaled_Identity', 'identity       ',   &
                    'zero           ', 'lbfgs          ' /)
     CHARACTER, ALLOCATABLE, DIMENSION( : ) :: t_string

!  the first six types are valid for A and H, the seventh only for H

     failures = 0
     DO i = 1, 7
       CALL QPT_put_A( t_string, TRIM( a_types( i ) ), inform = inform )
       IF ( ( i <= 6 .AND. inform /= 0 ) .OR. ( i == 7 .AND. inform /= - 2 )   &
            .OR. SMT_get( t_string ) /= UPPER( TRIM( a_types( i ) ) ) ) THEN
         WRITE( 6, "( ' QPT_put_A( ', A, ' ): inform = ', I0, ' FAILED' )" )   &
           TRIM( a_types( i ) ), inform
         failures = failures + 1
       END IF
       CALL QPT_put_H( t_string, TRIM( a_types( i ) ), inform = inform )
       IF ( inform /= 0 .OR.                                                   &
            SMT_get( t_string ) /= UPPER( TRIM( a_types( i ) ) ) ) THEN
         WRITE( 6, "( ' QPT_put_H( ', A, ' ): inform = ', I0, ' FAILED' )" )   &
           TRIM( a_types( i ) ), inform
         failures = failures + 1
       END IF
     END DO
     DO i = 1, 5
       CALL QPT_put_H( t_string, TRIM( h_types( i ) ), inform = inform )
       IF ( inform /= 0 .OR.                                                   &
            SMT_get( t_string ) /= UPPER( TRIM( h_types( i ) ) ) ) THEN
         WRITE( 6, "( ' QPT_put_H( ', A, ' ): inform = ', I0, ' FAILED' )" )   &
           TRIM( h_types( i ) ), inform
         failures = failures + 1
       END IF
     END DO
     CALL QPT_put_H( t_string, 'by_diagonals', inform = inform )
     IF ( inform /= - 2 ) THEN
       WRITE( 6, "( ' QPT_put_H( by_diagonals ): inform = ', I0,               &
      &            ' FAILED' )" ) inform
       failures = failures + 1
     END IF
     DEALLOCATE( t_string )
     IF ( failures > 0 ) STOP 1
     WRITE( 6, "( ' keyword tests: all passed' )" )

!  End of subroutine KEYWORD_TESTS

     END SUBROUTINE KEYWORD_TESTS

!-*-*-*-*-*-*-*-*-*-*-*-   U P P E R   F U N C T I O N   -*-*-*-*-*-*-*-*-*-*-*-

     FUNCTION UPPER( string )

!  Return string converted to upper case

!  Dummy arguments

     CHARACTER ( LEN = * ), INTENT( IN ) :: string
     CHARACTER ( LEN = LEN( string ) ) :: UPPER

!  Local variables

     INTEGER ( KIND = ip_ ) :: i, j

     UPPER = string
     DO i = 1, LEN( string )
       j = INDEX( 'abcdefghijklmnopqrstuvwxyz', string( i : i ) )
       IF ( j > 0 ) UPPER( i : i ) = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'( j : j )
     END DO

!  End of function UPPER

     END FUNCTION UPPER

   END PROGRAM GALAHAD_QPT_test_deck
