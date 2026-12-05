! THIS VERSION: GALAHAD 5.6 - 2026-12-04 AT 11:57 GMT.
#include "galahad_modules.h"
   PROGRAM GALAHAD_QPT_test_deck
   USE GALAHAD_KINDS_precision
   USE GALAHAD_QPT_precision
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
! ... minimization call completed. Deallocate arrays
   DEALLOCATE( p%name, p%G, p%X_l, p%X_u, p%C, p%C_l, p%C_u, p%X, p%Y, p%Z )
   DEALLOCATE( p%H%val, p%H%row, p%H%col, p%H%type )
   DEALLOCATE( p%A%val, p%A%row, p%A%col, p%A%type )

!  check that QPT_put_H and QPT_put_A accept the storage keywords in any case,
!  store them in upper case, and reject unknown keywords with inform = - 2

   CALL KEYWORD_TESTS( )
   WRITE( 6, "( ' run terminated successfully ' )" )

   CONTAINS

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
