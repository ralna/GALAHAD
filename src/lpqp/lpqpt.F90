! THIS VERSION: GALAHAD 5.6 - 2026-12-04 AT 15:01 GMT.

#include "galahad_modules.h"

!  test the reformulation of a linear program as an equivalent l_1 penalty
!  problem by LPQP, and its restoration

   PROGRAM GALAHAD_LPQP_TEST
   USE GALAHAD_KINDS_precision
   USE GALAHAD_QPT_precision
   USE GALAHAD_LPQP_precision
   USE GALAHAD_SYMBOLS
   IMPLICIT NONE
   REAL ( KIND = rp_ ), PARAMETER :: rho = 10.0_rp_
   TYPE ( QPT_problem_type ) :: p
   TYPE ( LPQP_data_type ) :: data
   TYPE ( LPQP_control_type ) :: control
   TYPE ( LPQP_inform_type ) :: inform
   INTEGER ( KIND = ip_ ) :: n, m, smt_stat, test, i, j, l, k, out
   INTEGER ( KIND = ip_ ) :: n_ref, m_ref, bounds
   LOGICAL :: wrong
   CHARACTER ( LEN = 17 ), DIMENSION( 0 : 3 ), PARAMETER :: FORMATS =          &
     (/ 'COORDINATE       ', 'DENSE_BY_ROWS    ', 'DENSE_BY_COLUMNS ',         &
        'SPARSE_BY_COLUMNS' /)
   REAL ( KIND = rp_ ), DIMENSION( 3, 3 ), PARAMETER :: H_full = RESHAPE(      &
     (/ 4.0_rp_, 1.0_rp_, 0.0_rp_, 1.0_rp_, 3.0_rp_, 1.0_rp_,                  &
        0.0_rp_, 1.0_rp_, 2.0_rp_ /), (/ 3, 3 /) )
   REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : , : ) :: AD, HD
   REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : , : ) :: A_ref, H_ref
   REAL ( KIND = rp_ ), DIMENSION( 6 ), PARAMETER :: A_dense =                 &
     (/ 2.0_rp_, 1.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_, 1.0_rp_ /)
   REAL ( KIND = rp_ ), DIMENSION( 2 ) :: C_l, C_u

!  minimize 2 x_1 + x_2 + 2 x_3 subject to c_l <= ( x_1 + x_2, x_2 + x_3 )
!  <= c_u and 0 <= x <= 10. In the first test the constraints are bounded
!  on both sides, and the restored problem must have the original bounds.
!  In the second, the first constraint is inconsistent, which must be
!  reported

   n = 3 ; m = 2
   DO test = 1, 2
     IF ( test == 1 ) THEN
       C_l = (/ 1.0_rp_, 1.0_rp_ /) ; C_u = (/ 2.0_rp_, 3.0_rp_ /)
     ELSE
       C_l = (/ 2.0_rp_, 1.0_rp_ /) ; C_u = (/ 1.0_rp_, 3.0_rp_ /)
     END IF
     ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ), p%C( m ), p%C_l( m ),         &
               p%C_u( m ), p%X( n ), p%Y( m ), p%Z( n ) )
     p%n = n ; p%m = m ; p%f = 0.0_rp_
     p%gradient_kind = GALAHAD_GENERAL
     p%G = (/ 2.0_rp_, 1.0_rp_, 2.0_rp_ /)
     p%X_l = 0.0_rp_ ; p%X_u = 10.0_rp_
     p%C_l = C_l ; p%C_u = C_u
     p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_ ; p%C = 0.0_rp_
     CALL SMT_put( p%A%type, 'COORDINATE', smt_stat ) ; p%A%ne = 4
     ALLOCATE( p%A%row( 4 ), p%A%col( 4 ), p%A%val( 4 ) )
     p%A%row = (/ 1, 1, 2, 2 /) ; p%A%col = (/ 1, 2, 2, 3 /)
     p%A%val = 1.0_rp_
     CALL SMT_put( p%H%type, 'COORDINATE', smt_stat ) ; p%H%ne = 0
     ALLOCATE( p%H%row( 0 ), p%H%col( 0 ), p%H%val( 0 ) )

     CALL LPQP_initialize( control )
     CALL LPQP_formulate( p, rho, .TRUE., data, control, inform )
     IF ( test == 1 ) THEN
       IF ( inform%status /= GALAHAD_ok ) THEN
         WRITE( 6, "( ' range constraint test: LPQP_formulate status = ',      &
        &             I0, ' FAILED' )" ) inform%status
         STOP 1
       END IF
       CALL LPQP_restore( p, data )
       IF ( ANY( p%C_l( : m ) /= C_l ) .OR. ANY( p%C_u( : m ) /= C_u ) ) THEN
         WRITE( 6, "( ' range constraint test: bounds not restored,',          &
        &             ' c_l = ', 2ES9.1, ' c_u = ', 2ES9.1, ' FAILED' )" )     &
           p%C_l( : m ), p%C_u( : m )
         STOP 1
       END IF
       WRITE( 6, "( ' range constraint test: bounds restored' )" )
     ELSE
       IF ( inform%status /= GALAHAD_error_primal_infeasible ) THEN
         WRITE( 6, "( ' inconsistent constraint test: LPQP_formulate',         &
        &             ' status = ', I0, ' FAILED' )" ) inform%status
         STOP 1
       END IF
       WRITE( 6, "( ' inconsistent constraint test: infeasibility',            &
      &           ' reported' )" )
     END IF
     CALL LPQP_terminate( data, control, inform )
     DEALLOCATE( p%G, p%X_l, p%X_u, p%C, p%C_l, p%C_u, p%X, p%Y, p%Z )
     DEALLOCATE( p%A%row, p%A%col, p%A%val, p%A%type )
     DEALLOCATE( p%H%row, p%H%col, p%H%val, p%H%type )
     IF ( ALLOCATED( p%A%ptr ) ) DEALLOCATE( p%A%ptr )
     IF ( ALLOCATED( p%H%ptr ) ) DEALLOCATE( p%H%ptr )
   END DO

!  reformulate the same problem with A = ( 2 1 0 / 0 1 1 ) stored as a dense
!  (test 3) or sparse row-wise (test 4) matrix, and the reformulated
!  Jacobian required in co-ordinate form. The entries from the original
!  Jacobian must be in the correct rows and columns, and the dimensions
!  of the reformulated Jacobian must be those of the reformulated problem

   DO test = 3, 4
     ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ), p%C( m ), p%C_l( m ),         &
               p%C_u( m ), p%X( n ), p%Y( m ), p%Z( n ) )
     p%n = n ; p%m = m ; p%f = 0.0_rp_
     p%gradient_kind = GALAHAD_GENERAL
     p%G = (/ 2.0_rp_, 1.0_rp_, 2.0_rp_ /)
     p%X_l = 0.0_rp_ ; p%X_u = 10.0_rp_
     p%C_l = (/ 1.0_rp_, 1.0_rp_ /) ; p%C_u = (/ 1.0_rp_, 1.0_rp_ /)
     p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_ ; p%C = 0.0_rp_
     IF ( test == 3 ) THEN
       CALL SMT_put( p%A%type, 'DENSE', smt_stat )
       ALLOCATE( p%A%val( m * n ) )
       p%A%val = A_dense
     ELSE
       CALL SMT_put( p%A%type, 'SPARSE_BY_ROWS', smt_stat )
       ALLOCATE( p%A%col( 4 ), p%A%ptr( m + 1 ), p%A%val( 4 ) )
       p%A%col = (/ 1, 2, 2, 3 /) ; p%A%ptr = (/ 1, 3, 5 /)
       p%A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
     END IF
     CALL SMT_put( p%H%type, 'COORDINATE', smt_stat ) ; p%H%ne = 0
     ALLOCATE( p%H%row( 0 ), p%H%col( 0 ), p%H%val( 0 ) )

     CALL LPQP_initialize( control )
     control%a_output_format = 'COORDINATE'
     CALL LPQP_formulate( p, rho, .TRUE., data, control, inform )
     IF ( inform%status /= GALAHAD_ok ) THEN
       WRITE( 6, "( ' co-ordinate output test ', I0, ': LPQP_formulate',       &
      &             ' status = ', I0, ' FAILED' )" ) test, inform%status
       STOP 1
     END IF
     wrong = p%A%m /= p%m .OR. p%A%n /= p%n
     DO l = 1, p%A%ne
       i = p%A%row( l ) ; j = p%A%col( l )
       IF ( i < 1 .OR. i > p%m .OR. j < 1 .OR. j > p%n ) THEN
         wrong = .TRUE.
       ELSE IF ( j <= n ) THEN
         wrong = wrong .OR. p%A%val( l ) /= A_dense( n * ( i - 1 ) + j )
       END IF
     END DO
     IF ( wrong ) THEN
       WRITE( 6, "( ' co-ordinate output test ', I0, ': Jacobian wrong',       &
      &             ' FAILED' )" ) test
       STOP 1
     END IF
     WRITE( 6, "( ' co-ordinate output test ', I0, ': Jacobian correct' )" )   &
       test
     CALL LPQP_restore( p, data )
     CALL LPQP_terminate( data, control, inform )
     DEALLOCATE( p%G, p%X_l, p%X_u, p%C, p%C_l, p%C_u, p%X, p%Y, p%Z )
     DEALLOCATE( p%A%val, p%A%type )
     IF ( ALLOCATED( p%A%row ) ) DEALLOCATE( p%A%row )
     IF ( ALLOCATED( p%A%col ) ) DEALLOCATE( p%A%col )
     IF ( ALLOCATED( p%A%ptr ) ) DEALLOCATE( p%A%ptr )
     DEALLOCATE( p%H%row, p%H%col, p%H%val, p%H%type )
     IF ( ALLOCATED( p%H%ptr ) ) DEALLOCATE( p%H%ptr )
   END DO

!  reformulate a quadratic program with A = ( 2 1 0 / 0 1 1 ) and
!  H = ( 4 1 0 / 1 3 1 / 0 1 2 ), both stored by co-ordinates (k = 0),
!  dense by rows (k = 1), dense by columns (k = 2) or sparse by columns
!  (k = 3), with the reformulated A and H required by rows (out = 1) or
!  by co-ordinates (out = 2). The reformulated problem must agree with
!  that when k = 0, and the restored A and H must be those on input,
!  stored in the same way. The constraints are ranges (bounds = 1), when
!  the reformulated A has more rows than columns, or equalities
!  (bounds = 2), when it has fewer, and arrays are allocated with exactly
!  the space needed; restoring A stored by columns then needs a larger
!  array of column pointers than the reformulation

   DO bounds = 1, 2
     DO out = 1, 2
       DO k = 0, 3
         ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ), p%C( m ), p%C_l( m ),     &
                   p%C_u( m ), p%X( n ), p%Y( m ), p%Z( n ) )
         p%n = n ; p%m = m ; p%f = 0.0_rp_
         p%gradient_kind = GALAHAD_GENERAL ; p%Hessian_kind = - 1
         p%G = (/ 2.0_rp_, 1.0_rp_, 2.0_rp_ /)
         p%X_l = 0.0_rp_ ; p%X_u = 10.0_rp_
         p%C_l = (/ 1.0_rp_, 1.0_rp_ /)
         IF ( bounds == 1 ) THEN
           p%C_u = (/ 2.0_rp_, 3.0_rp_ /)
         ELSE
           p%C_u = p%C_l
         END IF
         p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_ ; p%C = 0.0_rp_
         CALL SET_MATRIX( p%A, k, m, n,                                        &
                          TRANSPOSE( RESHAPE( A_dense, (/ n, m /) ) ), .FALSE. )
         CALL SET_MATRIX( p%H, k, n, n, H_full, .TRUE. )

         CALL LPQP_initialize( control )
         control%space_critical = bounds == 2
         IF ( out == 2 ) THEN
           control%a_output_format = 'COORDINATE'
           control%h_output_format = 'COORDINATE'
         END IF
         CALL LPQP_formulate( p, rho, .TRUE., data, control, inform )
         IF ( inform%status /= GALAHAD_ok ) THEN
           WRITE( 6, "( ' format test ', A, 1X, I0, ': LPQP_formulate',        &
          &             ' status = ', I0, ' FAILED' )" )                       &
             TRIM( FORMATS( k ) ), out, inform%status
           STOP 1
         END IF
         CALL DENSE_MATRIX( p%A, p%m, p%n, .FALSE., AD )
         CALL DENSE_MATRIX( p%H, p%n, p%n, .TRUE., HD )
         IF ( k == 0 ) THEN
           n_ref = p%n ; m_ref = p%m ; A_ref = AD ; H_ref = HD
           wrong = .FALSE.
         ELSE
           wrong = p%n /= n_ref .OR. p%m /= m_ref
           IF ( .NOT. wrong )                                                  &
             wrong = ANY( AD /= A_ref ) .OR. ANY( HD /= H_ref )
         END IF
         IF ( wrong ) THEN
           WRITE( 6, "( ' format test ', A, 1X, I0, ': reformulation wrong',   &
          &             ' FAILED' )" ) TRIM( FORMATS( k ) ), out
           STOP 1
         END IF

         CALL LPQP_restore( p, data )
         wrong = SMT_get( p%A%type ) /= FORMATS( k ) .OR.                      &
                 SMT_get( p%H%type ) /= FORMATS( k ) .OR.                      &
                 p%n /= n .OR. p%m /= m
         IF ( .NOT. wrong ) THEN
           CALL DENSE_MATRIX( p%A, m, n, .FALSE., AD )
           CALL DENSE_MATRIX( p%H, n, n, .TRUE., HD )
           wrong = ANY( AD /= TRANSPOSE( RESHAPE( A_dense, (/ n, m /) ) ) )    &
                   .OR. ANY( HD /= H_full )
         END IF
         IF ( wrong ) THEN
           WRITE( 6, "( ' format test ', A, 1X, I0, ': restoration wrong',     &
          &             ' FAILED' )" ) TRIM( FORMATS( k ) ), out
           STOP 1
         END IF
         WRITE( 6, "( ' format test ', A, 2( 1X, I0 ), ': correct' )" )        &
           TRIM( FORMATS( k ) ), out, bounds

         CALL LPQP_terminate( data, control, inform )
         DEALLOCATE( p%G, p%X_l, p%X_u, p%C, p%C_l, p%C_u, p%X, p%Y, p%Z )
         DEALLOCATE( p%A%val, p%A%type, p%H%val, p%H%type )
         IF ( ALLOCATED( p%A%row ) ) DEALLOCATE( p%A%row )
         IF ( ALLOCATED( p%A%col ) ) DEALLOCATE( p%A%col )
         IF ( ALLOCATED( p%A%ptr ) ) DEALLOCATE( p%A%ptr )
         IF ( ALLOCATED( p%H%row ) ) DEALLOCATE( p%H%row )
         IF ( ALLOCATED( p%H%col ) ) DEALLOCATE( p%H%col )
         IF ( ALLOCATED( p%H%ptr ) ) DEALLOCATE( p%H%ptr )
       END DO
     END DO
   END DO
   DEALLOCATE( AD, HD, A_ref, H_ref )
   WRITE( 6, "( /, ' tests completed' )" )

   CONTAINS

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

   END PROGRAM GALAHAD_LPQP_TEST
