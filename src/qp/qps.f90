! THIS VERSION: GALAHAD 5.6 - 2026-12-04 AT 07:59 GMT.
   PROGRAM GALAHAD_QP_EXAMPLE
   USE GALAHAD_QP_double         ! double precision version
   IMPLICIT NONE
   INTEGER, PARAMETER :: wp = KIND( 1.0D+0 ) ! set precision
   REAL ( KIND = wp ), PARAMETER :: infinity = 10.0_wp ** 20
   TYPE ( QPT_problem_type ) :: p
   TYPE ( QP_data_type ) :: data
   TYPE ( QP_control_type ) :: control
   TYPE ( QP_inform_type ) :: inform
   INTEGER :: s
   INTEGER, PARAMETER :: n = 3, m = 2, h_ne = 4, a_ne = 4
   INTEGER, ALLOCATABLE, DIMENSION( : ) :: C_stat, B_stat
   CHARACTER ( LEN = 20 ) :: solver = "cqp" // REPEAT( ' ', 17 )
!  CHARACTER ( LEN = 20 ) :: solver = "bpmpd" // REPEAT( ' ', 15 )
!  CHARACTER ( LEN = 20 ) :: solver = "bqpd" // REPEAT( ' ', 16 )
!  CHARACTER ( LEN = 20 ) :: solver = "highs" // REPEAT( ' ', 15 )
!  CHARACTER ( LEN = 20 ) :: solver = "osqp" // REPEAT( ' ', 16 )
!  CHARACTER ( LEN = 20 ) :: solver = "qpalm" // REPEAT( ' ', 15 )
!  CHARACTER ( LEN = 20 ) :: solver = "qpoases" // REPEAT( ' ', 13 )
!  CHARACTER ( LEN = 20 ) :: solver = "e04nqf" // REPEAT( ' ', 14 )
!  CHARACTER ( LEN = 20 ) :: solver = "clarabel" // REPEAT( ' ', 12 )
!  CHARACTER ( LEN = 20 ) :: solver = "scs" // REPEAT( ' ', 17 )
! start problem data
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( B_stat( n ), C_stat( m ) )
   p%new_problem_structure = .TRUE.           ! new structure
   p%n = n ; p%m = m ; p%f = 1.0_wp           ! dimensions & objective constant
   p%G = (/ 0.0_wp, 2.0_wp, 0.0_wp /)         ! objective gradient
   p%C_l = (/ 1.0_wp, 2.0_wp /)               ! constraint lower bound
   p%C_u = (/ 2.0_wp, 2.0_wp /)               ! constraint upper bound
   p%X_l = (/ - 1.0_wp, - infinity, - infinity /) ! variable lower bound
   p%X_u = (/ 1.0_wp, infinity, 2.0_wp /)     ! variable upper bound
   p%X = 0.0_wp ; p%Y = 0.0_wp ; p%Z = 0.0_wp ! start from zero
!  sparse co-ordinate storage format
   CALL SMT_put( p%H%type, 'COORDINATE', s )     ! Specify co-ordinate
   CALL SMT_put( p%A%type, 'COORDINATE', s )     ! storage for H and A
   ALLOCATE( p%H%val( h_ne ), p%H%row( h_ne ), p%H%col( h_ne ) )
   ALLOCATE( p%A%val( a_ne ), p%A%row( a_ne ), p%A%col( a_ne ) )
   ALLOCATE( p%A%ptr( n + 1 ), p%H%ptr( n + 1 ) )
   p%H%val = (/ 1.0_wp, 2.0_wp, 1.0_wp, 3.0_wp /) ! Hessian H
   p%H%row = (/ 1, 2, 3, 3 /)                     ! NB lower triangle
   p%H%col = (/ 1, 2, 2, 3 /) ; p%H%ne = h_ne
   p%H%ptr = (/ 1, 2, 3, 5 /)
   p%A%val = (/ 2.0_wp, 1.0_wp, 1.0_wp, 1.0_wp /) ! Jacobian A
   p%A%row = (/ 1, 1, 2, 2 /)
   p%A%col = (/ 1, 2, 2, 3 /) ; p%A%ne = a_ne
   p%A%ptr = (/ 1, 2, 4, 5 /)
! problem data complete
   CALL QP_initialize( solver, data, control, inform )  ! Initialize controls
   control%infinity = infinity                  ! Set infinity
!  control%scale = 7                            ! Sinkhorn-Knopp scaling
!  control%presolve = .TRUE.                    ! Pre-solve the problem
!  control%CQP_control%print_level = 1
!  control%QPOASES_control%options%printlevel = 2
   CALL QP_solve( p, data, control, inform, C_stat, B_stat ) ! Solve
   IF ( inform%status == 0 ) THEN               !  Successful return
     WRITE( 6, "( ' QP: ', I0, 1X, A, ' iterations  ', /,                      &
    &     ' Optimal objective value =',                                        &
    &       ES12.4, /, ' Optimal solution = ', ( 5ES12.4 ) )" )                &
     inform%iter, TRIM( solver ), inform%obj, p%X
   ELSE                                         !  Error returns
     WRITE( 6, "( ' QP_solve exit status = ', I6 ) " ) inform%status
   END IF
   CALL QP_terminate( data, control, inform )  !  delete internal workspace
   END PROGRAM GALAHAD_QP_EXAMPLE
