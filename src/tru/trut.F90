! THIS VERSION: GALAHAD 5.6 - 2026-12-16 AT 11:29 GMT.
#include "galahad_modules.h"
   PROGRAM GALAHAD_TRU_test_deck
   USE GALAHAD_USERDATA_precision
   USE GALAHAD_TRU_precision
   USE GALAHAD_SYMBOLS
   IMPLICIT NONE

!  a name for the alive file that differs between the tests and the
!  precisions, as tests that run at the same time must not share it

#ifdef REAL_32
   CHARACTER ( LEN = * ), PARAMETER :: alive_file = 'ALIVE_trut_s.d'
#elif defined( REAL_128 )
   CHARACTER ( LEN = * ), PARAMETER :: alive_file = 'ALIVE_trut_q.d'
#else
   CHARACTER ( LEN = * ), PARAMETER :: alive_file = 'ALIVE_trut_d.d'
#endif

   TYPE ( NLPT_problem_type ):: nlp
   TYPE ( TRU_control_type ) :: control
   TYPE ( TRU_inform_type ) :: inform
   TYPE ( TRU_data_type ) :: data
   TYPE ( USERDATA_type ) :: userdata
   EXTERNAL :: FUN, GRAD, HESS, HESSPROD, PREC
   INTEGER ( KIND = ip_ ) :: i, s, scratch_out, failures
   logical :: alive
   REAL ( KIND = rp_ ), PARAMETER :: p = 4.0_rp_
!  every local minimizer of the generic problem has x_1 + x_3 + p =
!  x_2 + x_3 = 0 and cos(x_1) = - 1, and so the same objective value f_min
   REAL ( KIND = rp_ ), PARAMETER :: f_min = - 1.0_rp_
!  TRU stops once ||g|| <= stop_g = MAX( control%stop_g_absolute,
!  control%stop_g_relative * ||g_0|| ). Near a minimizer the error in f is
!  then of order stop_g ** 2 times the inverse curvature, so a modest
!  multiple of stop_g bounds it in every precision
   REAL ( KIND = rp_ ), PARAMETER :: obj_tol_factor = 10.0_rp_
   REAL ( KIND = rp_ ) :: dum
   failures = 0
! start problem data
   nlp%n = 1 ; nlp%H%ne = 1                     ! dimensions
   ALLOCATE( nlp%X( nlp%n ), nlp%G( nlp%n ) )
!  sparse co-ordinate storage format
   CALL SMT_put( nlp%H%type, 'COORDINATE', s )  ! Specify co-ordinate storage
   ALLOCATE( nlp%H%val( nlp%H%ne ), nlp%H%row( nlp%H%ne ), nlp%H%col( nlp%H%ne))
   nlp%H%row = (/ 1 /) ; nlp%H%col = (/ 1 /)
! problem data complete

!  ================
!  error exit tests
!  ================

   WRITE( 6, "( /, ' error exit tests', / )" )

!  tests for s = - 1 ... - 40

   DO s = 1, 24
     SELECT CASE( - s )
     CASE ( GALAHAD_error_allocate,                                            &
            GALAHAD_error_deallocate,                                          &
            GALAHAD_error_bad_bounds,                                          &
            GALAHAD_error_primal_infeasible,                                   &
            GALAHAD_error_dual_infeasible,                                     &
            GALAHAD_error_no_center,                                           &
            GALAHAD_error_analysis,                                            &
            GALAHAD_error_factorization,                                       &
            GALAHAD_error_solve,                                               &
            GALAHAD_error_uls_analysis,                                        &
            GALAHAD_error_uls_factorization,                                   &
            GALAHAD_error_uls_solve,                                           &
            GALAHAD_error_ill_conditioned,                                     &
            GALAHAD_error_tiny_step,                                           &
            GALAHAD_error_inertia,                                             &
            GALAHAD_error_file,                                                &
            GALAHAD_error_io,                                                  &
            GALAHAD_error_upper_entry,                                         &
            GALAHAD_error_sort )
!           GALAHAD_error_max_iterations,                                      &
!           GALAHAD_error_cpu_limit,                                           &
!           GALAHAD_error_preconditioner,                                      &
!           GALAHAD_error_restrictions
!           GALAHAD_error_unbounded ) CYCLE
       CYCLE
     END SELECT
     CALL TRU_initialize( data, control,inform ) ! Initialize control parameters
     control%alive_file = alive_file
     CALL WHICH_sls( control )
     control%out = 0 ; control%error = 0
!     control%print_level = 4
!     control%TRS_control%print_level = 4
!     control%GLTR_control%print_level = 4
     inform%status = 1                            ! set for initial entry
     nlp%n = 1
     nlp%X = 1.0_rp_                               ! start from one
     control%hessian_available = .FALSE.          ! Hessian prods will be used

     IF ( s == - GALAHAD_error_restrictions ) THEN
       nlp%n = 0
     ELSE IF ( s == - GALAHAD_error_unbounded ) THEN
       control%obj_unbounded = - ( 10.0_rp_ ) ** 10
     ELSE IF ( s == - GALAHAD_error_preconditioner ) THEN
       control%norm = - 3               ! User's preconditioner
     ELSE IF ( s == - GALAHAD_error_max_iterations ) THEN
       control%maxit = 0
     ELSE IF ( s == - GALAHAD_error_cpu_limit ) THEN
       control%cpu_time_limit = 0.0_rp_
     END IF
     DO                                           ! Loop to solve problem
!      write(6,*) 'in ', inform%status
       CALL TRU_solve( nlp, control, inform, data, userdata )
!      write(6,*) 'out ', inform%status
       SELECT CASE ( inform%status )              ! reverse communication
       CASE ( 2 )                                 ! Obtain the objective
         nlp%f = - nlp%X( 1 ) ** 2
         data%eval_status = 0                     ! record successful evaluation
         IF ( control%alive_unit > 0 .AND. s == 40 ) THEN
           INQUIRE( FILE = control%alive_file, EXIST = alive )
           IF ( alive .AND. control%alive_unit > 0 ) THEN
             OPEN( control%alive_unit, FILE = control%alive_file,              &
                   FORM = 'FORMATTED', STATUS = 'UNKNOWN' )
             REWIND control%alive_unit
             CLOSE( control%alive_unit, STATUS = 'DELETE' )
           END IF
         END IF
         IF ( s == - GALAHAD_error_cpu_limit ) THEN
           dum = 0.0_rp_
           DO i = 1, 10000000
             dum = dum + 0.0000001_rp_ * i / ( i + 1 )
           END DO
           nlp%f = ( nlp%f + dum ) - dum
         END IF
       CASE ( 3 )                                 ! Obtain the gradient
         nlp%G( 1 ) = - 2.0_rp_ * nlp%X( 1 )
         data%eval_status = 0                     ! record successful evaluation
       CASE ( 5 )                                 ! Obtain Hessian-vector prod
         data%U( 1 ) = data%U( 1 ) - 2.0_rp_ * data%V( 1 )
         data%eval_status = 0                     ! record successful evaluation
       CASE ( 6 )                                 ! Apply the preconditioner
         data%U( 1 ) = - data%V( 1 )
       CASE DEFAULT                               ! Terminal exit from loop
         EXIT
       END SELECT
     END DO
     IF ( inform%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &     F6.1, ' status = ', I6 )" ) i, inform%iter, inform%obj, inform%status
     ELSE
       WRITE( 6, "( I2, ': TRU_solve exit status = ', I6 ) " ) s, inform%status
     END IF
     IF ( inform%status /= - s ) THEN
       WRITE( 6, "( ' FAILED: expected exit status ', I0 )" ) - s
       failures = failures + 1
     END IF

     CALL TRU_terminate( data, control, inform )  ! delete internal workspace
   END DO

   control%subproblem_direct = .TRUE.         ! Use a direct method
   CALL TRU_solve( nlp, control, inform, data, userdata,                       &
                   eval_F = FUN, eval_G = GRAD, eval_H = HESS )

   DEALLOCATE( nlp%X, nlp%G, nlp%H%val, nlp%H%row, nlp%H%col )

!  =========================
!  test of available options
!  =========================

! start problem data
   nlp%n = 3 ; nlp%H%ne = 5                  ! dimensions
   ALLOCATE( nlp%X( nlp%n ), nlp%G( nlp%n ) )
!  sparse co-ordinate storage format
   CALL SMT_put( nlp%H%type, 'COORDINATE', s )  ! Specify co-ordinate storage
   ALLOCATE( nlp%H%val( nlp%H%ne ), nlp%H%row( nlp%H%ne ), nlp%H%col( nlp%H%ne))
   nlp%H%row = (/ 1, 3, 2, 3, 3 /)            ! Hessian H
   nlp%H%col = (/ 1, 1, 2, 2, 3 /)            ! NB lower triangle
! problem data complete
   ALLOCATE( userdata%real( 1 ) )             ! Allocate space to hold parameter
   userdata%real( 1 ) = p                     ! Record parameter, p

   WRITE( 6, "( /, ' test of availible options', / )" )

   DO i = 1, 7
     CALL TRU_initialize( data, control, inform )! Initialize control parameters
     control%alive_file = alive_file
     CALL WHICH_sls( control )
!    control%print_level = 1
     inform%status = 1                            ! set for initial entry
     nlp%X = 1.0_rp_                               ! start from one

     IF ( i == 1 ) THEN
       ALLOCATE( nlp%VNAMES( nlp%n ) )
       nlp%VNAMES( 1 ) = 'X1' ; nlp%VNAMES( 2 ) = 'X2' ; nlp%VNAMES( 3 ) = 'X3'
       OPEN( NEWUNIT = scratch_out, STATUS = 'SCRATCH' )
       control%out = scratch_out ; control%error = scratch_out
       control%print_level = 101
!      control%out = 6 ; control%error = 6 ; control%print_level = 1
       control%print_gap = 2
!      control%print_gap = 1
       control%stop_print = 5
!      control%stop_print = -1
       control%psls_control%out = scratch_out
       control%psls_control%error = scratch_out
       control%psls_control%print_level = 1
!      control%trs_control%out = scratch_out
!      control%trs_control%error = scratch_out
!      control%trs_control%print_level = 1
!      control%gltr_control%print_level = 1
!      control%gltr_control%steihaug_toint  = .FALSE.
!      control%trs_control%out = 6
!      control%trs_control%error = 6
!      control%trs_control%print_level = 1
!      control%trs_control%sls_control%print_level = 3
       control%subproblem_direct = .TRUE.
       CALL TRU_solve( nlp, control, inform, data, userdata,                   &
                       eval_F = FUN, eval_G = GRAD, eval_H = HESS )
       CLOSE( UNIT = scratch_out )
       DEALLOCATE( nlp%VNAMES )
     ELSE IF ( i == 2 ) THEN
       OPEN( NEWUNIT = scratch_out, STATUS = 'SCRATCH' )
       control%norm = 2
       control%out = scratch_out
       control%error = scratch_out
       control%print_level = 101
       control%print_gap = 2
       control%stop_print = 5
       control%psls_control%out = scratch_out
       control%psls_control%error = scratch_out
       control%psls_control%print_level = 1
       control%trs_control%out = scratch_out
       control%trs_control%error = scratch_out
       control%trs_control%print_level = 1
       CALL TRU_solve( nlp, control, inform, data, userdata,                   &
                       eval_F = FUN, eval_G = GRAD, eval_H = HESS )
       CLOSE( UNIT = scratch_out )
     ELSE IF ( i == 3 ) THEN
       control%error = - 1
!      control%print_level = 1
       control%subproblem_direct = .TRUE.
       control%norm = 10
       CALL TRU_solve( nlp, control, inform, data, userdata,                   &
                       eval_F = FUN, eval_G = GRAD, eval_H = HESS )
     ELSE IF ( i == 4 ) THEN
       control%error = - 1
       control%norm = 6
       CALL TRU_solve( nlp, control, inform, data, userdata,                   &
                       eval_F = FUN, eval_G = GRAD, eval_H = HESS )
     ELSE IF ( i == 5 ) THEN
       control%norm = - 2
       CALL TRU_solve( nlp, control, inform, data, userdata,                   &
                       eval_F = FUN, eval_G = GRAD, eval_H = HESS )
     ELSE IF ( i == 6 ) THEN
!control%print_level = 1
!control%gltr_control%print_level = 1
       control%model = 1
       control%maxit = 1000
       CALL TRU_solve( nlp, control, inform, data, userdata,                   &
                       eval_F = FUN, eval_G = GRAD )
     ELSE IF ( i == 7 ) THEN
       control%model = 3
       control%maxit = 1000
       CALL TRU_solve( nlp, control, inform, data, userdata,                   &
                       eval_F = FUN, eval_G = GRAD )
     END IF
     IF ( inform%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &     F6.1, ' status = ', I6 )" ) i, inform%iter, inform%obj, inform%status
     ELSE
       WRITE( 6, "( I2, ': TRU_solve exit status = ', I6 ) " ) i, inform%status
     END IF

!  the diagonalising norm (test 3) needs a linear solver that can alter the
!  diagonal blocks of its factors, which some (e.g. PaStiX, MA86, MA87)
!  cannot; TRU then correctly reports GALAHAD_error_alter_diagonal

     IF ( i == 3 .AND. inform%status == GALAHAD_error_alter_diagonal ) THEN
       WRITE( 6, "( ' test 3 skipped: the linear solver cannot alter',         &
      &  ' the diagonal of its factors' )" )
     ELSE
       CALL CHECK_SOLUTION( i )
     END IF

     CALL TRU_terminate( data, control, inform )  ! delete internal workspace
   END DO
   DEALLOCATE( nlp%X, nlp%G, nlp%H%val, nlp%H%row, nlp%H%col, userdata%real )

!  ============================
!  full test of generic problem
!  ============================

! start problem data
   nlp%n = 3 ; nlp%H%ne = 5                  ! dimensions
   ALLOCATE( nlp%X( nlp%n ), nlp%G( nlp%n ) )
!  sparse co-ordinate storage format
   CALL SMT_put( nlp%H%type, 'COORDINATE', s )  ! Specify co-ordinate storage
   ALLOCATE( nlp%H%val( nlp%H%ne ), nlp%H%row( nlp%H%ne ), nlp%H%col( nlp%H%ne))
   nlp%H%row = (/ 1, 3, 2, 3, 3 /)              ! Hessian H
   nlp%H%col = (/ 1, 1, 2, 2, 3 /)              ! NB lower triangle
! problem data complete
   ALLOCATE( userdata%real( 1 ) )             ! Allocate space to hold parameter
   userdata%real( 1 ) = p                     ! Record parameter, p

   WRITE( 6, "( /, ' full test of generic problems', / )" )

   DO i = 1, 6
     CALL TRU_initialize( data, control, inform )! Initialize control parameters
     control%alive_file = alive_file
     CALL WHICH_sls( control )
!    control%print_level = 1
     inform%status = 1                             ! set for initial entry
     nlp%X = 1.0_rp_                               ! start from one

     IF ( i == 1 ) THEN
       control%subproblem_direct = .TRUE.         ! Use a direct method
       control%error = - 1
       CALL TRU_solve( nlp, control, inform, data, userdata,                   &
                       eval_F = FUN, eval_G = GRAD, eval_H = HESS )
     ELSE IF ( i == 2 ) THEN
       control%hessian_available = .FALSE.       ! Hessian products will be used
       CALL TRU_solve( nlp, control, inform, data, userdata,                   &
                       eval_F = FUN, eval_G = GRAD,  eval_HPROD = HESSPROD )
     ELSE IF ( i == 3 ) THEN
       control%hessian_available = .FALSE.       ! Hessian products will be used
       control%norm = - 3                        ! User's preconditioner
       CALL TRU_solve( nlp, control, inform, data, userdata, eval_F = FUN,     &
              eval_G = GRAD, eval_HPROD = HESSPROD, eval_PREC = PREC )
     ELSE IF ( i == 4 .OR. i == 5 .OR. i == 6 ) THEN
       nlp%H%ne = 5
       IF ( i == 4 ) THEN
         control%subproblem_direct = .TRUE.         ! Use a direct method
         control%error = - 1
       ELSE
         control%hessian_available = .FALSE.        ! Hessian prods will be used
       END IF
       IF ( i == 6 ) control%norm = - 3             ! User's preconditioner
       DO                                           ! Loop to solve problem
         CALL TRU_solve( nlp, control, inform, data, userdata )
         SELECT CASE ( inform%status )              ! reverse communication
         CASE ( 2 )                                 ! Obtain the objective
           nlp%f = ( nlp%X( 1 ) + nlp%X( 3 ) + p ) ** 2 +                      &
                   ( nlp%X( 2 ) + nlp%X( 3 ) ) ** 2 + COS( nlp%X( 1 ) )
           data%eval_status = 0                   ! record successful evaluation
         CASE ( 3 )                               ! Obtain the gradient
           nlp%G( 1 ) = 2.0_rp_ * ( nlp%X( 1 ) + nlp%X( 3 ) + p ) -            &
                        SIN( nlp%X( 1 ) )
           nlp%G( 2 ) = 2.0_rp_ * ( nlp%X( 2 ) + nlp%X( 3 ) )
           nlp%G( 3 ) = 2.0_rp_ * ( nlp%X( 1 ) + nlp%X( 3 ) + p ) +            &
                        2.0_rp_ * ( nlp%X( 2 ) + nlp%X( 3 ) )
           data%eval_status = 0                   ! record successful evaluation
         CASE ( 4 )                               ! Obtain the Hessian
           nlp%H%val( 1 ) = 2.0_rp_ - COS( nlp%X( 1 ) )
           nlp%H%val( 2 ) = 2.0_rp_
           nlp%H%val( 3 ) = 2.0_rp_
           nlp%H%val( 4 ) = 2.0_rp_
           nlp%H%val( 5 ) = 4.0_rp_
           data%eval_status = 0                   ! record successful evaluation
         CASE ( 5 )                               ! Obtain Hessian-vector prod
           data%U( 1 ) = data%U( 1 ) + 2.0_rp_ * ( data%V( 1 ) + data%V( 3 ) ) &
                         - COS( nlp%X( 1 ) ) * data%V( 1 )
           data%U( 2 ) = data%U( 2 ) + 2.0_rp_ * ( data%V( 2 ) + data%V( 3 ) )
           data%U( 3 ) = data%U( 3 ) + 2.0_rp_ * ( data%V( 1 ) + data%V( 2 ) + &
                         2.0_rp_ * data%V( 3 ) )
           data%eval_status = 0                   ! record successful evaluation
         CASE ( 6 )                               ! Apply the preconditioner
           data%U( 1 ) = 0.5_rp_ * data%V( 1 )
           data%U( 2 ) = 0.5_rp_ * data%V( 2 )
           data%U( 3 ) = 0.25_rp_ * data%V( 3 )
           data%eval_status = 0                   ! record successful evaluation
         CASE DEFAULT                             ! Terminal exit from loop
           EXIT
         END SELECT
       END DO
     ELSE
     END IF
     IF ( inform%status == 0 ) THEN
       WRITE( 6, "( I2, ':', I6, ' iterations. Optimal objective value = ',    &
     &     F6.1, ' status = ', I6 )" ) i, inform%iter, inform%obj, inform%status
     ELSE
       WRITE( 6, "( I2, ': TRU_solve exit status = ', I6 ) " ) i, inform%status
     END IF
     CALL CHECK_SOLUTION( i )

     CALL TRU_terminate( data, control, inform )  ! delete internal workspace
   END DO
   DEALLOCATE( nlp%X, nlp%G, nlp%H%row, nlp%H%col, nlp%H%val, nlp%H%type,      &
               userdata%real )
   IF ( failures > 0 ) THEN
     WRITE( 6, "( /, 1X, I0, ' tests FAILED' )" ) failures
     STOP 1
   END IF
   WRITE( 6, "( /, ' tests completed' )" )

   CONTAINS

!  check that solve i converged: the exit status is 0, the first-order
!  optimality condition holds to the accuracy TRU was asked for, and the
!  objective agrees with f_min to within a multiple of that accuracy (this
!  last test is valid only because every local minimizer of the generic
!  problem has the same objective value). data%stop_g is the gradient
!  threshold TRU applied, and must be read before TRU_terminate

     SUBROUTINE CHECK_SOLUTION( i )
     INTEGER ( KIND = ip_ ), INTENT( IN ) :: i
     IF ( inform%status /= 0 ) THEN
       WRITE( 6, "( ' FAILED: test ', I0, ' exit status ', I0,                 &
      &  ', expected 0' )" ) i, inform%status
       failures = failures + 1
     ELSE IF ( inform%norm_g > data%stop_g ) THEN
       WRITE( 6, "( ' FAILED: test ', I0, ' ||g|| = ', ES10.2,                 &
      &  ' exceeds the stopping threshold ', ES10.2 )" )                       &
         i, inform%norm_g, data%stop_g
       failures = failures + 1
     ELSE IF ( ABS( inform%obj - f_min ) > obj_tol_factor * data%stop_g ) THEN
       WRITE( 6, "( ' FAILED: test ', I0, ' objective ', ES12.4,               &
      &  ' differs from ', ES12.4, ' by more than ', ES10.2 )" )               &
         i, inform%obj, f_min, obj_tol_factor * data%stop_g
       failures = failures + 1
     END IF
     END SUBROUTINE CHECK_SOLUTION

     SUBROUTINE WHICH_sls( control )
     TYPE ( TRU_control_type ) :: control
#include "galahad_sls_defaults_ls.h"
     control%TRS_control%symmetric_linear_solver = symmetric_linear_solver
     control%TRS_control%definite_linear_solver = definite_linear_solver
     control%PSLS_control%symmetric_linear_solver = symmetric_linear_solver
     control%PSLS_control%definite_linear_solver = definite_linear_solver
     control%DPS_control%symmetric_linear_solver = symmetric_linear_solver
     END SUBROUTINE WHICH_sls

   END PROGRAM GALAHAD_TRU_test_deck

   SUBROUTINE FUN( status, X, userdata, f )     ! Objective function
   USE GALAHAD_USERDATA_precision
   INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status
   REAL ( KIND = rp_ ), INTENT( OUT ) :: f
   REAL ( KIND = rp_ ), DIMENSION( : ),INTENT( IN ) :: X
   TYPE ( USERDATA_type ), INTENT( INOUT ) :: userdata
   f = ( X( 1 ) + X( 3 ) + userdata%real( 1 ) ) ** 2 +                         &
       ( X( 2 ) + X( 3 ) ) ** 2 + COS( X( 1 ) )
   status = 0
   RETURN
   END SUBROUTINE FUN

   SUBROUTINE GRAD( status, X, userdata, G )    ! gradient of the objective
   USE GALAHAD_USERDATA_precision
   INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status
   REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( IN ) :: X
   REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( OUT ) :: G
   TYPE ( USERDATA_type ), INTENT( INOUT ) :: userdata
   G( 1 ) = 2.0_rp_ * ( X( 1 ) + X( 3 ) + userdata%real( 1 ) ) - SIN( X( 1 ) )
   G( 2 ) = 2.0_rp_ * ( X( 2 ) + X( 3 ) )
   G( 3 ) = 2.0_rp_ * ( X( 1 ) + X( 3 ) + userdata%real( 1 ) ) +               &
            2.0_rp_ * ( X( 2 ) + X( 3 ) )
   status = 0
   RETURN
   END SUBROUTINE GRAD

   SUBROUTINE HESS( status, X, userdata, Hval ) ! Hessian of the objective
   USE GALAHAD_USERDATA_precision
   INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status
   REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( IN ) :: X
   REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( OUT ) :: Hval
   TYPE ( USERDATA_type ), INTENT( INOUT ) :: userdata
   Hval( 1 ) = 2.0_rp_ - COS( X( 1 ) )
   Hval( 2 ) = 2.0_rp_
   Hval( 3 ) = 2.0_rp_
   Hval( 4 ) = 2.0_rp_
   Hval( 5 ) = 4.0_rp_
   status = 0
   RETURN
   END SUBROUTINE HESS

   SUBROUTINE HESSPROD( status, X, userdata, U, V, got_h ) ! Hessian-vector prod
   USE GALAHAD_USERDATA_precision
   INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status
   REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( INOUT ) :: U
   REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( IN ) :: V, X
   TYPE ( USERDATA_type ), INTENT( INOUT ) :: userdata
   LOGICAL, OPTIONAL, INTENT( IN ) :: got_h
   U( 1 ) = U( 1 ) + 2.0_rp_ * ( V( 1 ) + V( 3 ) ) - COS( X( 1 ) ) * V( 1 )
   U( 2 ) = U( 2 ) + 2.0_rp_ * ( V( 2 ) + V( 3 ) )
   U( 3 ) = U( 3 ) + 2.0_rp_ * ( V( 1 ) + V( 2 ) + 2.0_rp_ * V( 3 ) )
   status = 0
   RETURN
   END SUBROUTINE HESSPROD

   SUBROUTINE PREC( status, X, userdata, U, V ) ! apply preconditioner
   USE GALAHAD_USERDATA_precision
   INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status
   REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( OUT ) :: U
   REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( IN ) :: V, X
   TYPE ( USERDATA_type ), INTENT( INOUT ) :: userdata
   U( 1 ) = 0.5_rp_ * V( 1 )
   U( 2 ) = 0.5_rp_ * V( 2 )
   U( 3 ) = 0.25_rp_ * V( 3 )
   status = 0
   RETURN
   END SUBROUTINE PREC
