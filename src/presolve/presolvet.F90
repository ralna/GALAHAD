! THIS VERSION: GALAHAD 5.6 - 2026-12-05 AT 09:00 GMT.
#include "galahad_modules.h"
   PROGRAM GALAHAD_PRESOLVE_TEST  ! needs to be improved !!
   USE GALAHAD_KINDS_precision
   USE GALAHAD_QPT_precision
   USE GALAHAD_PRESOLVE_precision
   USE GALAHAD_SYMBOLS
   IMPLICIT NONE
   REAL ( KIND = rp_ ), PARAMETER  :: r0 = 0.0_rp_, r1 = 1.0_rp_
   REAL ( KIND = rp_ ), PARAMETER  :: r2 = 2.0_rp_, r3 = 3.0_rp_
   TYPE ( QPT_problem_type )      :: problem
   TYPE ( PRESOLVE_control_type ) :: control
   TYPE ( PRESOLVE_inform_type )  :: inform
   TYPE ( PRESOLVE_data_type )    :: data
   INTEGER ( KIND = ip_ ) :: j, n, m, h_ne, a_ne, s, i, data_storage_type
   CHARACTER ( LEN = 17 ), DIMENSION( 0 : 3 ), PARAMETER :: FORMATS =         &
     (/ 'COORDINATE       ', 'DENSE_BY_ROWS    ', 'DENSE_BY_COLUMNS ',         &
        'SPARSE_BY_COLUMNS' /)
! start problem data
   DO i = 0, 2
     data_storage_type = - i
     n = 6; m = 5; h_ne = 1; a_ne = 8
     problem%new_problem_structure = .TRUE.
     problem%n   = n; problem%m = m; problem%f = r1
     ALLOCATE( problem%G( n )  , problem%X_l( n ), problem%X_u( n ) )
     ALLOCATE( problem%C_l( m ), problem%C_u( m ) )
     problem%gradient_kind = 1
     problem%C_l = (/  r0, r0, r2, r1, r3  /)
     problem%C_u = (/  r1, r1, r3, r3, r3  /)
     problem%X_l = (/ -r3, r0, r0, r0, r0, r0 /)
     problem%X_u = (/  r3, r1, r1, r1, r1, r1 /)
! sparse coordinate format
     IF ( data_storage_type == 0 ) THEN
       WRITE( 6, "( ' -- sparse coordinate data_storage' )" )
       CALL SMT_put( problem%H%type, 'COORDINATE', s )
       CALL SMT_put( problem%A%type, 'COORDINATE', s )
       ALLOCATE( problem%H%val( h_ne ) )
       ALLOCATE( problem%H%col( h_ne ), problem%H%row( h_ne ) )
       ALLOCATE( problem%A%val( a_ne ) )
       ALLOCATE( problem%A%col( a_ne ), problem%A%row( a_ne ) )
       problem%H%val = (/ r1  /)
       problem%H%row = (/ 1   /)
       problem%H%col = (/ 1   /)
       problem%A%val = (/ r1, r1, r1, r1, r1, r1, r1, r1 /)
       problem%A%row = (/  3,  3,  3,  4,  4,  5,  5,  5 /)
       problem%A%col = (/  3,  4,  5,  3,  6,  4,  5,  6 /)
       problem%A%ne  = a_ne; problem%H%ne = h_ne
! sparse row-wise storage format
     ELSE IF ( data_storage_type == - 1 ) THEN
       WRITE( 6, "( /, ' -- sparse row-wise data_storage' )" )
       CALL SMT_put( problem%H%type, 'SPARSE_BY_ROWS', s )
       CALL SMT_put( problem%A%type, 'SPARSE_BY_ROWS', s )
       ALLOCATE( problem%H%val( h_ne ), problem%H%col( h_ne ) )
       ALLOCATE( problem%H%ptr( n+1 ) )
       ALLOCATE( problem%A%val( a_ne ), problem%A%col( a_ne ) )
       ALLOCATE( problem%A%ptr( m+1 ) )
       problem%H%val = (/ r1  /)
       problem%H%ptr = (/  1,  2,  2,  2,  2,  2,  2 /)
       problem%H%col = (/  1  /)
       problem%A%val = (/ r1, r1, r1, r1, r1, r1, r1, r1 /)
       problem%A%ptr = (/  1,  1,  1,  4,  6,  9 /)
       problem%A%col = (/  3,  4,  5,  3,  6,  4,  5,  6 /)
! dense storage format
     ELSE IF ( data_storage_type == - 2 ) THEN
       WRITE( 6, "( /, ' -- dense data_storage' )" )
       CALL SMT_put( problem%H%type, 'DENSE', s )
       CALL SMT_put( problem%A%type, 'DENSE', s )
       ALLOCATE( problem%H%val( n*(n+1)/2 ) )
       ALLOCATE( problem%A%val( n*m ) )
       problem%H%val = (/ r1,                           &
                          r0, r0,                       &
                          r0, r0, r0,                   &
                          r0, r0, r0, r0,               &
                          r0, r0, r0, r0, r0,           &
                          r0, r0, r0, r0, r0, r0  /)
       problem%A%val = (/ r0, r0, r0, r0, r0, r0,       &
                          r0, r0, r0, r0, r0, r0,       &
                          r0, r0, r1, r1, r1, r0,       &
                          r0, r0, r1, r0, r0, r1,       &
                          r0, r0, r0, r1, r1, r1  /)
     END IF
! problem data complete
! write the original formulation
     CALL QPT_write_problem( 6_ip_, problem )
! set the default PRESOLVE control parameters
     CALL PRESOLVE_initialize( control, inform, data )
     IF ( inform%status /= 0 ) STOP
     control%print_level = - 1
     control%out = 0
     control%errout = 0
! apply presolving to reduce the problem
     CALL PRESOLVE_apply( problem, control, inform, data )
     IF ( inform%status /= 0 ) STOP
! write the reduced problem
     CALL QPT_write_problem( 6_ip_, problem )
! solve the reduced problem
   ! CALL QPSOLVER (unnecessary here, because the reduced problem has a
   ! single feasible point in this example)
! restore the solved reduced problem to the original formulation
     CALL PRESOLVE_restore( problem, control, inform, data )
     IF ( inform%status /= 0 ) STOP
! write the final solution in the original variables
     WRITE( 6, * ) '  The problem solution X is'
     DO j = 1, n
        WRITE( 6, '(3x,''x('',I1,'') = '', ES12.4)' ) j, problem%X( j )
     END DO
! deallocate internal workspace
     CALL PRESOLVE_terminate( control, inform, data )
     DEALLOCATE( problem%G, problem%X_l, problem%X_u )
     DEALLOCATE( problem%C_l, problem%C_u )
     DEALLOCATE( problem%H%val, problem%A%val, problem%H%type, problem%A%type )
     IF ( data_storage_type == 0 ) THEN
       DEALLOCATE( problem%H%col, problem%H%row, problem%A%col, problem%A%row )
     ELSE IF ( data_storage_type == - 1 ) THEN
       DEALLOCATE( problem%H%col, problem%H%ptr, problem%A%col, problem%A%ptr )
     END IF
   END DO
   CALL FORMAT_TESTS( )
   WRITE( 6, "( /, ' far from comprehensive !!' )" )

   CONTAINS

!-*-*-*-*-*-*-   F O R M A T _ T E S T S   S U B R O U T I N E   -*-*-*-*-*-*-*-

     SUBROUTINE FORMAT_TESTS( )

!  Check that H and A may be stored by columns (sparse or dense) or as
!  DENSE_BY_ROWS. The problem above is presolved and restored with H and A
!  both stored by co-ordinates (k = 0), dense by rows (k = 1), dense by
!  columns (k = 2) or sparse by columns (k = 3). The dimensions of the
!  reduced problem and the restored solution must agree with those when
!  k = 0, and the restored H and A must be those given, stored in the
!  same way

!  Local variables

     INTEGER ( KIND = ip_ ), PARAMETER :: nf = 6, mf = 5
     INTEGER ( KIND = ip_ ) :: k, n_red, m_red
     REAL ( KIND = rp_ ) :: tol
     LOGICAL :: wrong
     REAL ( KIND = rp_ ), DIMENSION( nf ) :: X_ref
     REAL ( KIND = rp_ ), DIMENSION( nf, nf ) :: H_full
     REAL ( KIND = rp_ ), DIMENSION( mf, nf ) :: A_full
     REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : , : ) :: AD, HD
     TYPE ( QPT_problem_type ) :: pf
     TYPE ( PRESOLVE_control_type ) :: controlf
     TYPE ( PRESOLVE_inform_type ) :: informf
     TYPE ( PRESOLVE_data_type ), SAVE :: dataf

     WRITE( 6, "( /, ' storage format tests', / )" )
     tol = SQRT( EPSILON( 1.0_rp_ ) )
     H_full = r0 ; H_full( 1, 1 ) = r1
     A_full = r0
     A_full( 3, 3 ) = r1 ; A_full( 3, 4 ) = r1 ; A_full( 3, 5 ) = r1
     A_full( 4, 3 ) = r1 ; A_full( 4, 6 ) = r1
     A_full( 5, 4 ) = r1 ; A_full( 5, 5 ) = r1 ; A_full( 5, 6 ) = r1
     DO k = 0, 3
       pf%new_problem_structure = .TRUE.
       pf%n = nf ; pf%m = mf ; pf%f = r1 ; pf%gradient_kind = 1
       ALLOCATE( pf%G( nf ), pf%X_l( nf ), pf%X_u( nf ), pf%C_l( mf ),         &
                 pf%C_u( mf ), pf%X( nf ), pf%Z( nf ), pf%C( mf ), pf%Y( mf ) )
       pf%C_l = (/  r0, r0, r2, r1, r3  /)
       pf%C_u = (/  r1, r1, r3, r3, r3  /)
       pf%X_l = (/ - r3, r0, r0, r0, r0, r0 /)
       pf%X_u = (/  r3, r1, r1, r1, r1, r1 /)
       pf%X = r0 ; pf%Z = r0 ; pf%C = r0 ; pf%Y = r0
       CALL SET_MATRIX( pf%H, k, nf, nf, H_full, .TRUE. )
       CALL SET_MATRIX( pf%A, k, mf, nf, A_full, .FALSE. )
       CALL PRESOLVE_initialize( controlf, informf, dataf )
       controlf%print_level = - 1 ; controlf%out = 0 ; controlf%errout = 0
       CALL PRESOLVE_apply( pf, controlf, informf, dataf )
       IF ( informf%status /= 0 ) THEN
         WRITE( 6, "( ' format test ', A, ': PRESOLVE_apply status ', I0,     &
        &             ' FAILED' )" ) TRIM( FORMATS( k ) ), informf%status
         STOP 1
       END IF
       IF ( k == 0 ) THEN
         n_red = pf%n ; m_red = pf%m
         wrong = .FALSE.
       ELSE
         wrong = pf%n /= n_red .OR. pf%m /= m_red
       END IF
       CALL PRESOLVE_restore( pf, controlf, informf, dataf )
       IF ( informf%status /= 0 ) THEN
         WRITE( 6, "( ' format test ', A, ': PRESOLVE_restore status ', I0,   &
        &             ' FAILED' )" ) TRIM( FORMATS( k ) ), informf%status
         STOP 1
       END IF
       IF ( k == 0 ) THEN
         X_ref = pf%X( : nf )
       ELSE
         wrong = wrong .OR. MAXVAL( ABS( pf%X( : nf ) - X_ref ) ) > tol
       END IF
       wrong = wrong .OR. SMT_get( pf%H%type ) /= FORMATS( k ) .OR.            &
                          SMT_get( pf%A%type ) /= FORMATS( k )
       IF ( .NOT. wrong ) THEN
         CALL DENSE_MATRIX( pf%H, nf, nf, .TRUE., HD )
         CALL DENSE_MATRIX( pf%A, mf, nf, .FALSE., AD )
         wrong = MAXVAL( ABS( HD - H_full ) ) > tol .OR.                       &
                 MAXVAL( ABS( AD - A_full ) ) > tol
       END IF
       IF ( wrong ) THEN
         WRITE( 6, "( ' format test ', A, ': wrong FAILED' )" )                &
           TRIM( FORMATS( k ) )
         STOP 1
       END IF
       WRITE( 6, "( ' format test ', A, ': correct' )" ) TRIM( FORMATS( k ) )
       CALL PRESOLVE_terminate( controlf, informf, dataf )
       DEALLOCATE( pf%G, pf%X_l, pf%X_u, pf%C_l, pf%C_u, pf%X, pf%Z, pf%C,     &
                   pf%Y )
       DEALLOCATE( pf%H%val, pf%H%type, pf%A%val, pf%A%type )
       IF ( ALLOCATED( pf%H%row ) ) DEALLOCATE( pf%H%row )
       IF ( ALLOCATED( pf%H%col ) ) DEALLOCATE( pf%H%col )
       IF ( ALLOCATED( pf%H%ptr ) ) DEALLOCATE( pf%H%ptr )
       IF ( ALLOCATED( pf%A%row ) ) DEALLOCATE( pf%A%row )
       IF ( ALLOCATED( pf%A%col ) ) DEALLOCATE( pf%A%col )
       IF ( ALLOCATED( pf%A%ptr ) ) DEALLOCATE( pf%A%ptr )
     END DO
     DEALLOCATE( AD, HD )

!  End of subroutine FORMAT_TESTS

     END SUBROUTINE FORMAT_TESTS

!-*-*-*-*-*-*-*-*-   S E T _ M A T R I X   S U B R O U T I N E   -*-*-*-*-*-*-*-

     SUBROUTINE SET_MATRIX( M, k, nr, nc, D, sym )

!  store the nr by nc matrix D in M by co-ordinates (k = 0), dense by rows
!  (k = 1), dense by columns (k = 2) or sparse by columns (k = 3). Only the
!  lower triangle is stored if sym is .TRUE.

!  Dummy arguments

     TYPE ( SMT_type ), INTENT( INOUT ) :: M
     INTEGER ( KIND = ip_ ), INTENT( IN ) :: k, nr, nc
     REAL ( KIND = rp_ ), INTENT( IN ), DIMENSION( nr, nc ) :: D
     LOGICAL, INTENT( IN ) :: sym

!  Local variables

     INTEGER ( KIND = ip_ ) :: i, j, l, i_start, stat

     CALL SMT_put( M%type, FORMATS( k ), stat )
     M%m = nr ; M%n = nc
     IF ( k == 1 .OR. k == 2 ) THEN
       IF ( sym ) THEN
         M%ne = ( nr * ( nr + 1 ) ) / 2
       ELSE
         M%ne = nr * nc
       END IF
       ALLOCATE( M%val( M%ne ) )
     ELSE
       M%ne = 0
       DO j = 1, nc
         i_start = 1 ; IF ( sym ) i_start = j
         M%ne = M%ne + COUNT( D( i_start : nr, j ) /= 0.0_rp_ )
       END DO
       ALLOCATE( M%row( M%ne ), M%val( M%ne ) )
       IF ( k == 0 ) THEN
         ALLOCATE( M%col( M%ne ) )
       ELSE
         ALLOCATE( M%ptr( nc + 1 ) )
       END IF
     END IF

     l = 0
     IF ( k == 1 ) THEN
       DO i = 1, nr
         DO j = 1, nc
           IF ( sym .AND. j > i ) EXIT
           l = l + 1 ; M%val( l ) = D( i, j )
         END DO
       END DO
     ELSE
       DO j = 1, nc
         IF ( k == 3 ) M%ptr( j ) = l + 1
         i_start = 1 ; IF ( sym ) i_start = j
         DO i = i_start, nr
           IF ( k == 2 ) THEN
             l = l + 1 ; M%val( l ) = D( i, j )
           ELSE IF ( D( i, j ) /= 0.0_rp_ ) THEN
             l = l + 1 ; M%row( l ) = i ; M%val( l ) = D( i, j )
             IF ( k == 0 ) M%col( l ) = j
           END IF
         END DO
       END DO
       IF ( k == 3 ) M%ptr( nc + 1 ) = l + 1
     END IF

!  End of subroutine SET_MATRIX

     END SUBROUTINE SET_MATRIX

!-*-*-*-*-*-*-*-   D E N S E _ M A T R I X   S U B R O U T I N E   -*-*-*-*-*-*-

     SUBROUTINE DENSE_MATRIX( M, nr, nc, sym, D )

!  the nr by nc dense matrix D whose entries are stored in M. If sym is
!  .TRUE., M holds the lower triangle of a symmetric matrix

!  Dummy arguments

     TYPE ( SMT_type ), INTENT( IN ) :: M
     INTEGER ( KIND = ip_ ), INTENT( IN ) :: nr, nc
     LOGICAL, INTENT( IN ) :: sym
     REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : , : ) :: D

!  Local variables

     INTEGER ( KIND = ip_ ) :: i, j, l

     IF ( ALLOCATED( D ) ) DEALLOCATE( D )
     ALLOCATE( D( nr, nc ) )
     D = 0.0_rp_
     SELECT CASE ( SMT_get( M%type ) )
     CASE ( 'COORDINATE' )
       DO l = 1, M%ne
         CALL ADD_ENTRY( D, sym, M%row( l ), M%col( l ), M%val( l ) )
       END DO
     CASE ( 'SPARSE_BY_ROWS' )
       DO i = 1, nr
         DO l = M%ptr( i ), M%ptr( i + 1 ) - 1
           CALL ADD_ENTRY( D, sym, i, M%col( l ), M%val( l ) )
         END DO
       END DO
     CASE ( 'SPARSE_BY_COLUMNS' )
       DO j = 1, nc
         DO l = M%ptr( j ), M%ptr( j + 1 ) - 1
           CALL ADD_ENTRY( D, sym, M%row( l ), j, M%val( l ) )
         END DO
       END DO
     CASE ( 'DENSE_BY_ROWS' )
       l = 0
       DO i = 1, nr
         DO j = 1, nc
           IF ( sym .AND. j > i ) EXIT
           l = l + 1 ; CALL ADD_ENTRY( D, sym, i, j, M%val( l ) )
         END DO
       END DO
     CASE ( 'DENSE_BY_COLUMNS' )
       l = 0
       DO j = 1, nc
         DO i = 1, nr
           IF ( sym .AND. i < j ) CYCLE
           l = l + 1 ; CALL ADD_ENTRY( D, sym, i, j, M%val( l ) )
         END DO
       END DO
     END SELECT

!  End of subroutine DENSE_MATRIX

     END SUBROUTINE DENSE_MATRIX

!-*-*-*-*-*-*-*-*-   A D D _ E N T R Y   S U B R O U T I N E   -*-*-*-*-*-*-*-*-

     SUBROUTINE ADD_ENTRY( D, sym, i, j, val )

!  add val to D( i, j ), and to D( j, i ) if D is symmetric

!  Dummy arguments

     REAL ( KIND = rp_ ), INTENT( INOUT ), DIMENSION( : , : ) :: D
     LOGICAL, INTENT( IN ) :: sym
     INTEGER ( KIND = ip_ ), INTENT( IN ) :: i, j
     REAL ( KIND = rp_ ), INTENT( IN ) :: val

     D( i, j ) = D( i, j ) + val
     IF ( sym .AND. i /= j ) D( j, i ) = D( j, i ) + val

!  End of subroutine ADD_ENTRY

     END SUBROUTINE ADD_ENTRY

   END PROGRAM GALAHAD_PRESOLVE_TEST
