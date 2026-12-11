   PROGRAM GALAHAD_LUSOL_example  ! GALAHAD 5.6 - 2026-12-10 AT 10:31 GMT.
   USE GALAHAD_LUSOL_DOUBLE
   IMPLICIT NONE
   INTEGER, PARAMETER :: wp = KIND( 1.0D+0 )
   INTEGER :: info
   INTEGER, PARAMETER :: m = 4
   INTEGER, PARAMETER :: n = 3
   INTEGER, PARAMETER :: ne = 9
   TYPE ( SMT_type ) :: matrix
   TYPE ( LUSOL_data_type ) :: data
   TYPE ( LUSOL_control_type ) control
   TYPE ( LUSOL_inform_type ) :: inform
   INTEGER :: ROWS( m ), COLS( n )
   REAL ( KIND = wp ) :: X( n ), B( m )
!  Record matrix dimensions and number of entries
   matrix%m = m ; matrix%n = n ; matrix%ne = ne
! Allocate and set matrix (row 3 is row 1 + row 2, and row 4 is 2 * row 1)
   CALL SMT_put( matrix%type, 'COORDINATE', info )   ! Specify co-ordinate
   ALLOCATE( matrix%val( ne ),  matrix%row( ne ),  matrix%col( ne ) )
   matrix%row( : ne ) = (/ 1, 1, 2, 2, 3, 3, 3, 4, 4 /)
   matrix%col( : ne ) = (/ 1, 2, 2, 3, 1, 2, 3, 1, 2 /)
   matrix%val( : ne ) = (/ 1.0_wp, 2.0_wp, 1.0_wp, 1.0_wp, 1.0_wp, 3.0_wp,    &
                           1.0_wp, 2.0_wp, 4.0_wp /)
! Set default controls, and choose threshold rook pivoting
   CALL LUSOL_initialize( data, control, inform )
   control%pivot_control = 2
! Factorize the matrix
   CALL LUSOL_factorize( matrix, data, control, inform )
   IF ( inform%status < 0 ) THEN
     WRITE( 6, '( A, I0 )' )                                                   &
       ' Failure of LUSOL_factorize with inform%status = ',  inform%status
     STOP
   END IF
   WRITE( 6, '( A, I0 )' ) ' estimated rank = ', inform%rank
! Write the rows and columns of the nonsingular pivots
   CALL LUSOL_enquire( data, inform, ROWS, COLS )
   WRITE( 6, "( A, /, ( 10I5 ) )" ) ' pivot rows:', ROWS( : inform%rank )
   WRITE( 6, "( A, /, ( 10I5 ) )" ) ' pivot columns:', COLS( : inform%rank )
! Set a consistent right-hand side, and solve the system
   B = (/ 3.0_wp, 2.0_wp, 5.0_wp, 6.0_wp /)
   CALL LUSOL_solve( B, X, data, control, inform, .FALSE. )
   IF ( inform%status == 0 ) WRITE( 6, '( A, /,( 6ES11.3 ) )' )                &
     ' Solution of the set of equations is', X
! Clean up
   CALL LUSOL_terminate( data, control, inform )
   DEALLOCATE( matrix%val, matrix%row, matrix%col, matrix%type )
   STOP
   END PROGRAM GALAHAD_LUSOL_example
