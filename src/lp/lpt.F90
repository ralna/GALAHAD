! THIS VERSION: GALAHAD 5.6 - 2026-12-21 AT 16:08 GMT.
! SPDX-License-Identifier: BSD-3-Clause

#include "galahad_modules.h"

!  Tests of the generic LP interface. The problem

!    minimize x_1 - x_2 + x_3
!    subject to 1 <= 2 x_1 + x_2 <= 4, x_2 + x_3 >= 2,
!               -1 <= x_1 <= 1, -10 <= x_2 <= 10, -10 <= x_3 <= 2,

!  whose unique solution is x = ( -1, 6, -4 ), with objective value -11, is
!  solved by every available solver, with A given in each storage format.
!  Solvers that are not available, or that need a linear solver that is
!  not available, are skipped

   PROGRAM GALAHAD_LP_TEST
   USE GALAHAD_KINDS_precision
   USE GALAHAD_LP_precision
   USE GALAHAD_QPT_precision, ONLY: QPT_put_A
   USE GALAHAD_SYMBOLS
   IMPLICIT NONE

   INTEGER ( KIND = ip_ ), PARAMETER :: n = 3, m = 2, nf = 6, ns = 13
   REAL ( KIND = rp_ ), PARAMETER :: infty = 10.0_rp_ ** 20
   REAL ( KIND = rp_ ), PARAMETER :: obj_sol = - 11.0_rp_
   REAL ( KIND = rp_ ), PARAMETER, DIMENSION( n ) ::                           &
     X_sol = (/ - 1.0_rp_, 6.0_rp_, - 4.0_rp_ /)

!  the LP structures are large, and are given the SAVE attribute so that
!  they are not placed on the stack, which may be small (e.g. on Windows)

   TYPE ( QPT_problem_type ), SAVE :: p
   TYPE ( LP_data_type ), SAVE :: data
   TYPE ( LP_control_type ), SAVE :: control
   TYPE ( LP_inform_type ), SAVE :: inform
   INTEGER ( KIND = ip_ ) :: is, ia, pass, failures, stat, sub_status
   INTEGER ( KIND = ip_ ), DIMENSION( m ) :: C_stat
   INTEGER ( KIND = ip_ ), DIMENSION( n ) :: X_stat
   REAL ( KIND = rp_ ) :: tol, err
   LOGICAL :: external
   INTEGER ( KIND = ip_ ), DIMENSION( nf ), PARAMETER ::                       &
     fmt_id = (/ 1, 2, 3, 4, 4, 5 /)
   CHARACTER ( LEN = 17 ), DIMENSION( nf ), PARAMETER ::                       &
     types = (/ 'COORDINATE       ', 'SPARSE_BY_ROWS   ',                      &
                'SPARSE_BY_COLUMNS', 'DENSE            ',                      &
                'DENSE_BY_ROWS    ', 'DENSE_BY_COLUMNS ' /)
   CHARACTER ( LEN = 8 ), DIMENSION( ns ), PARAMETER ::                        &
     solvers = (/ 'default ', 'lpa     ', 'lpb     ', 'dlp     ',              &
                  'bpmpd   ', 'bqpd    ', 'highs   ', 'e04nqf  ',              &
                  'clarabel', 'scs     ', 'clp     ', 'soplex  ',              &
                  'piqp    ' /)

   failures = 0

!  ================
!  error exit tests
!  ================

   WRITE( 6, "( /, ' error exit tests', / )" )

!  an unknown solver is rejected by LP_initialize

   CALL LP_initialize( 'simplex', data, control, inform )
   IF ( inform%status == GALAHAD_error_unknown_solver ) THEN
     WRITE( 6, "( ' unknown solver: status ', I0, ' as expected' )" )          &
       inform%status
   ELSE
     WRITE( 6, "( ' unknown solver: status ', I0, ' FAILED' )" ) inform%status
     failures = failures + 1
   END IF
   CALL LP_terminate( data, control, inform )

!  n = 0 violates the restrictions

   CALL SETUP_PROBLEM( 1_ip_ )
   CALL LP_initialize( 'lpb', data, control, inform )
   CALL WHICH_sls( control )
   control%infinity = infty
   p%n = 0
   CALL LP_solve( p, data, control, inform, C_stat, X_stat )
   p%n = n
   IF ( inform%status == GALAHAD_error_restrictions ) THEN
     WRITE( 6, "( ' n = 0: status ', I0, ' as expected' )" ) inform%status
   ELSE
     WRITE( 6, "( ' n = 0: status ', I0, ' FAILED' )" ) inform%status
     failures = failures + 1
   END IF
   CALL LP_terminate( data, control, inform )

!  an infeasible problem (c_l_1 = 100 > 2 x_1 + x_2 for all feasible x) is
!  reported by the GALAHAD solvers through their own error symbols

   DO is = 2, 4
     CALL LP_initialize( TRIM( solvers( is ) ), data, control, inform )
     CALL WHICH_sls( control )
     control%infinity = infty
     p%new_problem_structure = .TRUE.
     p%C_l( 1 ) = 100.0_rp_ ; p%C_u( 1 ) = infty
     p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
     CALL LP_solve( p, data, control, inform, C_stat, X_stat )
     p%C_l( 1 ) = 1.0_rp_ ; p%C_u( 1 ) = 4.0_rp_
     SELECT CASE ( is )
     CASE ( 2 )
       stat = GALAHAD_error_lpa ; sub_status = inform%LPA_inform%status
     CASE ( 3 )
       stat = GALAHAD_error_lpb ; sub_status = inform%LPB_inform%status
     CASE ( 4 )
       stat = GALAHAD_error_dlp ; sub_status = inform%DLP_inform%status
     END SELECT
     IF ( LINEAR_SOLVER_UNAVAILABLE( sub_status ) ) THEN
       WRITE( 6, "( ' infeasible, ', A, ': status ', I0, ' skipped' )" )       &
         TRIM( solvers( is ) ), sub_status
     ELSE IF ( inform%status == stat .AND. sub_status < 0 ) THEN
       WRITE( 6, "( ' infeasible, ', A, ': status ', I0, ' (', I0, ')',        &
      &             ' as expected' )" ) TRIM( solvers( is ) ),                 &
         inform%status, sub_status
     ELSE
       WRITE( 6, "( ' infeasible, ', A, ': status ', I0, ' (', I0, ')',        &
      &             ' FAILED' )" ) TRIM( solvers( is ) ), inform%status,       &
         sub_status
       failures = failures + 1
     END IF
     CALL LP_terminate( data, control, inform )
   END DO

!  ========================================
!  every solver, with every storage format
!  ========================================

!  The Hessian is set to a nonzero diagonal, which LP must ignore, and
!  restore on exit. The problem is solved twice for each format, the second
!  time with the existing structure

   WRITE( 6, "( /, ' solver and storage format tests', / )" )

   DO is = 1, ns
     external = is > 4
     IF ( external ) THEN
       tol = EPSILON( 1.0_rp_ ) ** ( 1.0_rp_ / 6.0_rp_ )
     ELSE
       tol = EPSILON( 1.0_rp_ ) ** 0.25_rp_
     END IF
     DO ia = 1, nf
       CALL LP_initialize( TRIM( solvers( is ) ), data, control, inform )
       CALL WHICH_sls( control )
       control%infinity = infty
       CALL SETUP_PROBLEM( ia )
       DO pass = 1, 2
         p%new_problem_structure = pass == 1
         p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
         CALL LP_solve( p, data, control, inform, C_stat, X_stat )
         sub_status = SUB_SOLVER_STATUS( is )
         IF ( SOLVER_UNAVAILABLE( inform%status ) .OR.                         &
              LINEAR_SOLVER_UNAVAILABLE( sub_status ) ) THEN
           WRITE( 6, "( 1X, A, 1X, A, ': status ', I0, ' skipped' )" )         &
             solvers( is ), types( ia ), inform%status
           EXIT
         END IF
         IF ( inform%status /= GALAHAD_ok ) THEN
           WRITE( 6, "( 1X, A, 1X, A, ' pass ', I0, ': status ', I0,           &
          &             ' FAILED' )" ) solvers( is ), types( ia ), pass,       &
             inform%status
           failures = failures + 1 ; CYCLE
         END IF
         err = MAX( ABS( inform%obj - obj_sol ) / ABS( obj_sol ),              &
                    MAXVAL( ABS( p%X - X_sol ) ) / MAXVAL( ABS( X_sol ) ) )
         IF ( err > tol ) THEN
           WRITE( 6, "( 1X, A, 1X, A, ' pass ', I0, ': error ', ES8.1,         &
          &             ' FAILED' )" ) solvers( is ), types( ia ), pass, err
           failures = failures + 1
         ELSE IF ( .NOT. HESSIAN_RESTORED( ) ) THEN
           WRITE( 6, "( 1X, A, 1X, A, ' pass ', I0, ': Hessian not',           &
          &             ' restored FAILED' )" ) solvers( is ), types( ia ), pass
           failures = failures + 1
         ELSE IF ( pass == 2 ) THEN
           WRITE( 6, "( 1X, A, 1X, A, ': objective ', F6.1, ' correct' )" )    &
             solvers( is ), types( ia ), inform%obj
         END IF
       END DO
       CALL LP_terminate( data, control, inform )
     END DO
   END DO

!  ===================
!  gradient_kind tests
!  ===================

!  with g = 1, the optimal value is 1; with g = 0, any feasible point is
!  optimal. The external solvers need g, and LP provides it temporarily;
!  %G (unallocated here) and %gradient_kind must be restored on exit

   WRITE( 6, "( /, ' gradient_kind tests', / )" )

   CALL SETUP_PROBLEM( 1_ip_ )
   DEALLOCATE( p%G )
   DO is = 1, ns
     DO pass = 0, 1
       CALL LP_initialize( TRIM( solvers( is ) ), data, control, inform )
       CALL WHICH_sls( control )
       control%infinity = infty
       p%new_problem_structure = .TRUE.
       p%gradient_kind = pass
       p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
       CALL LP_solve( p, data, control, inform, C_stat, X_stat )
       sub_status = SUB_SOLVER_STATUS( is )
       IF ( ALLOCATED( p%G ) .OR. p%gradient_kind /= pass ) THEN
         WRITE( 6, "( 1X, A, ' gradient_kind ', I0, ': G not restored',        &
        &             ' FAILED' )" ) solvers( is ), pass
         failures = failures + 1
       ELSE IF ( SOLVER_UNAVAILABLE( inform%status ) .OR.                      &
                 LINEAR_SOLVER_UNAVAILABLE( sub_status ) ) THEN
         WRITE( 6, "( 1X, A, ' gradient_kind ', I0, ': status ', I0,           &
        &             ' skipped' )" ) solvers( is ), pass, inform%status
       ELSE IF ( inform%status /= GALAHAD_ok ) THEN
         WRITE( 6, "( 1X, A, ' gradient_kind ', I0, ': status ', I0,           &
        &             ' FAILED' )" ) solvers( is ), pass, inform%status
         failures = failures + 1
       ELSE IF ( ABS( inform%obj - REAL( pass, KIND = rp_ ) ) >                &
                 EPSILON( 1.0_rp_ ) ** ( 1.0_rp_ / 6.0_rp_ ) ) THEN
         WRITE( 6, "( 1X, A, ' gradient_kind ', I0, ': objective ', ES12.4,    &
        &             ' FAILED' )" ) solvers( is ), pass, inform%obj
         failures = failures + 1
       ELSE
         WRITE( 6, "( 1X, A, ' gradient_kind ', I0, ': objective ', F6.1,      &
        &             ' correct' )" ) solvers( is ), pass, inform%obj
       END IF
       CALL LP_terminate( data, control, inform )
     END DO
   END DO
   ALLOCATE( p%G( n ) )
   p%G = (/ 1.0_rp_, - 1.0_rp_, 1.0_rp_ /) ; p%gradient_kind = 2

!  ==============================
!  presolve and scaling with LPB
!  ==============================

   WRITE( 6, "( /, ' presolve and scaling tests', / )" )

   tol = EPSILON( 1.0_rp_ ) ** 0.25_rp_
   DO stat = - 1, 8
     CALL LP_initialize( 'lpb', data, control, inform )
     CALL WHICH_sls( control )
     control%infinity = infty
     IF ( stat == 8 ) THEN
       control%presolve = .TRUE.
     ELSE
       control%scale = stat
     END IF
     CALL SETUP_PROBLEM( 1_ip_ )
     p%new_problem_structure = .TRUE.
     p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
     CALL LP_solve( p, data, control, inform, C_stat, X_stat )
     IF ( LINEAR_SOLVER_UNAVAILABLE( inform%LPB_inform%status ) ) THEN
       WRITE( 6, "( ' scale ', I0, ' presolve ', L1, ': status ', I0,          &
      &             ' skipped' )" ) control%scale, control%presolve,           &
         inform%status
     ELSE IF ( inform%status /= GALAHAD_ok ) THEN
       WRITE( 6, "( ' scale ', I0, ' presolve ', L1, ': status ', I0,          &
      &             ' FAILED' )" ) control%scale, control%presolve,            &
         inform%status
       failures = failures + 1
     ELSE
       err = MAX( ABS( inform%obj - obj_sol ) / ABS( obj_sol ),                &
                  MAXVAL( ABS( p%X - X_sol ) ) / MAXVAL( ABS( X_sol ) ) )
       IF ( err > tol ) THEN
         WRITE( 6, "( ' scale ', I0, ' presolve ', L1, ': error ', ES8.1,      &
        &             ' FAILED' )" ) control%scale, control%presolve, err
         failures = failures + 1
       ELSE
         WRITE( 6, "( ' scale ', I0, ' presolve ', L1, ': objective ', F6.1,   &
        &             ' correct' )" ) control%scale, control%presolve,         &
           inform%obj
       END IF
     END IF
     CALL LP_terminate( data, control, inform )
   END DO

!  ==================================
!  the value of infinity reaches LPB
!  ==================================

!  with control%infinity = 10^4, the upper bound 10^5 on x_2 is infinite,
!  and minimizing - x_2 subject to x_1 + x_2 >= 0, 0 <= x_1 <= 1 and
!  0 <= x_2 is unbounded; LPB's own value of infinity (10^19 by default)
!  must not be used instead

   WRITE( 6, "( /, ' infinity test', / )" )
   CALL DELETE_PROBLEM( )
   p%n = 2 ; p%m = 1 ; p%f = 0.0_rp_ ; p%gradient_kind = 2
   ALLOCATE( p%G( 2 ), p%X_l( 2 ), p%X_u( 2 ), p%C( 1 ), p%C_l( 1 ),           &
             p%C_u( 1 ), p%X( 2 ), p%Y( 1 ), p%Z( 2 ) )
   p%G = (/ 0.0_rp_, - 1.0_rp_ /)
   p%X_l = 0.0_rp_ ; p%X_u = (/ 1.0_rp_, 100000.0_rp_ /)
   p%C_l = 0.0_rp_ ; p%C_u = infty
   CALL SMT_put( p%A%type, 'COORDINATE', stat ) ; p%A%ne = 2
   ALLOCATE( p%A%row( 2 ), p%A%col( 2 ), p%A%val( 2 ) )
   p%A%row = 1 ; p%A%col = (/ 1, 2 /) ; p%A%val = 1.0_rp_
   p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
   p%new_problem_structure = .TRUE.
   CALL LP_initialize( 'lpb', data, control, inform )
   CALL WHICH_sls( control )
   control%infinity = 10000.0_rp_
   CALL LP_solve( p, data, control, inform, C_stat( : 1 ), X_stat( : 2 ) )
   IF ( LINEAR_SOLVER_UNAVAILABLE( inform%LPB_inform%status ) ) THEN
     WRITE( 6, "( ' infinity: status ', I0, ' skipped' )" ) inform%status
   ELSE IF ( inform%status == GALAHAD_error_lpb .AND.                          &
             inform%LPB_inform%status == GALAHAD_error_unbounded ) THEN
     WRITE( 6, "( ' infinity: status ', I0, ' (', I0, ') as expected' )" )     &
       inform%status, inform%LPB_inform%status
   ELSE
     WRITE( 6, "( ' infinity: status ', I0, ' (', I0, '), x_2 = ', ES12.4,     &
    &             ' FAILED' )" ) inform%status, inform%LPB_inform%status,      &
       p%X( 2 )
     failures = failures + 1
   END IF
   CALL LP_terminate( data, control, inform )

   CALL DELETE_PROBLEM( )
   IF ( failures > 0 ) THEN
     WRITE( 6, "( /, 1X, I0, ' tests FAILED' )" ) failures
     STOP 1
   END IF
   WRITE( 6, "( /, ' tests completed' )" )

   CONTAINS

!-*-*-*-*-*-*-*-*-   S E T U P _ P R O B L E M   S U B R O U T I N E   -*-*-*-*-

     SUBROUTINE SETUP_PROBLEM( ia )

!  set up the test problem with A stored in the format types( ia ), and
!  a nonzero diagonal Hessian (that LP should ignore)

     INTEGER ( KIND = ip_ ), INTENT( IN ) :: ia
     INTEGER ( KIND = ip_ ) :: smt_stat

     CALL DELETE_PROBLEM( )
     p%n = n ; p%m = m ; p%f = 0.0_rp_ ; p%gradient_kind = 2
     ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ), p%C( m ), p%C_l( m ),         &
               p%C_u( m ), p%X( n ), p%Y( m ), p%Z( n ) )
     p%G = (/ 1.0_rp_, - 1.0_rp_, 1.0_rp_ /)
     p%X_l = (/ - 1.0_rp_, - 10.0_rp_, - 10.0_rp_ /)
     p%X_u = (/ 1.0_rp_, 10.0_rp_, 2.0_rp_ /)
     p%C_l = (/ 1.0_rp_, 2.0_rp_ /) ; p%C_u = (/ 4.0_rp_, infty /)

!  A = ( 2 1 0 / 0 1 1 )

     CALL QPT_put_A( p%A%type, TRIM( types( ia ) ), inform = smt_stat )
     SELECT CASE ( fmt_id( ia ) )
     CASE ( 1 )
       ALLOCATE( p%A%row( 4 ), p%A%col( 4 ), p%A%val( 4 ) )
       p%A%ne = 4
       p%A%row = (/ 1, 1, 2, 2 /) ; p%A%col = (/ 1, 2, 2, 3 /)
       p%A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
     CASE ( 2 )
       ALLOCATE( p%A%col( 4 ), p%A%ptr( m + 1 ), p%A%val( 4 ) )
       p%A%col = (/ 1, 2, 2, 3 /) ; p%A%ptr = (/ 1, 3, 5 /)
       p%A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
     CASE ( 3 )
       ALLOCATE( p%A%row( 4 ), p%A%ptr( n + 1 ), p%A%val( 4 ) )
       p%A%row = (/ 1, 1, 2, 2 /) ; p%A%ptr = (/ 1, 2, 4, 5 /)
       p%A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
     CASE ( 4 )
       ALLOCATE( p%A%val( m * n ) )
       p%A%val = (/ 2.0_rp_, 1.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_, 1.0_rp_ /)
     CASE ( 5 )
       ALLOCATE( p%A%val( m * n ) )
       p%A%val = (/ 2.0_rp_, 0.0_rp_, 1.0_rp_, 1.0_rp_, 0.0_rp_, 1.0_rp_ /)
     END SELECT

!  H = diag( 1, 2, 3 ), to be ignored

     CALL SMT_put( p%H%type, 'DIAGONAL', smt_stat )
     ALLOCATE( p%H%val( n ) )
     p%H%ne = n ; p%H%val = (/ 1.0_rp_, 2.0_rp_, 3.0_rp_ /)
     p%Hessian_kind = - 1
     RETURN

!  End of subroutine SETUP_PROBLEM

     END SUBROUTINE SETUP_PROBLEM

!-*-*-*-*-*-*-*-   D E L E T E _ P R O B L E M   S U B R O U T I N E   -*-*-*-*-

     SUBROUTINE DELETE_PROBLEM( )

!  deallocate the components of the test problem

     IF ( ALLOCATED( p%G ) ) DEALLOCATE( p%G )
     IF ( ALLOCATED( p%X_l ) ) DEALLOCATE( p%X_l )
     IF ( ALLOCATED( p%X_u ) ) DEALLOCATE( p%X_u )
     IF ( ALLOCATED( p%C ) ) DEALLOCATE( p%C )
     IF ( ALLOCATED( p%C_l ) ) DEALLOCATE( p%C_l )
     IF ( ALLOCATED( p%C_u ) ) DEALLOCATE( p%C_u )
     IF ( ALLOCATED( p%X ) ) DEALLOCATE( p%X )
     IF ( ALLOCATED( p%Y ) ) DEALLOCATE( p%Y )
     IF ( ALLOCATED( p%Z ) ) DEALLOCATE( p%Z )
     IF ( ALLOCATED( p%X_status ) ) DEALLOCATE( p%X_status )
     IF ( ALLOCATED( p%C_status ) ) DEALLOCATE( p%C_status )
     IF ( ALLOCATED( p%Z_l ) ) DEALLOCATE( p%Z_l )
     IF ( ALLOCATED( p%Z_u ) ) DEALLOCATE( p%Z_u )
     IF ( ALLOCATED( p%Y_l ) ) DEALLOCATE( p%Y_l )
     IF ( ALLOCATED( p%Y_u ) ) DEALLOCATE( p%Y_u )
     IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
     IF ( ALLOCATED( p%A%row ) ) DEALLOCATE( p%A%row )
     IF ( ALLOCATED( p%A%col ) ) DEALLOCATE( p%A%col )
     IF ( ALLOCATED( p%A%ptr ) ) DEALLOCATE( p%A%ptr )
     IF ( ALLOCATED( p%A%val ) ) DEALLOCATE( p%A%val )
     IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
     IF ( ALLOCATED( p%H%val ) ) DEALLOCATE( p%H%val )
     RETURN

!  End of subroutine DELETE_PROBLEM

     END SUBROUTINE DELETE_PROBLEM

!-*-*-*-*-*-*-   H E S S I A N _ R E S T O R E D   F U N C T I O N   -*-*-*-*-

     LOGICAL FUNCTION HESSIAN_RESTORED( )

!  check that the Hessian information is as set by SETUP_PROBLEM

     HESSIAN_RESTORED = SMT_get( p%H%type ) == 'DIAGONAL' .AND.                &
                        p%H%ne == n .AND. p%Hessian_kind == - 1
     IF ( HESSIAN_RESTORED ) HESSIAN_RESTORED =                                &
       ALL( p%H%val == (/ 1.0_rp_, 2.0_rp_, 3.0_rp_ /) )
     RETURN

!  End of function HESSIAN_RESTORED

     END FUNCTION HESSIAN_RESTORED

!-*-*-*-*-*-*-   S U B _ S O L V E R _ S T A T U S   F U N C T I O N   -*-*-*-*-

     INTEGER ( KIND = ip_ ) FUNCTION SUB_SOLVER_STATUS( is )

!  the status returned by the GALAHAD solver solvers( is ), if any

     INTEGER ( KIND = ip_ ), INTENT( IN ) :: is
     SELECT CASE ( is )
     CASE ( 1, 3 )
       SUB_SOLVER_STATUS = inform%LPB_inform%status
     CASE ( 2 )
       SUB_SOLVER_STATUS = inform%LPA_inform%status
     CASE ( 4 )
       SUB_SOLVER_STATUS = inform%DLP_inform%status
     CASE DEFAULT
       SUB_SOLVER_STATUS = GALAHAD_ok
     END SELECT
     RETURN

!  End of function SUB_SOLVER_STATUS

     END FUNCTION SUB_SOLVER_STATUS

!-*-*-*-*-*-*-   S O L V E R _ U N A V A I L A B L E   F U N C T I O N   -*-*-*-

     LOGICAL FUNCTION SOLVER_UNAVAILABLE( status )

!  does the status show that the external solver is not available?

     INTEGER ( KIND = ip_ ), INTENT( IN ) :: status
     SOLVER_UNAVAILABLE = status == GALAHAD_unavailable_solver .OR.            &
                          status == GALAHAD_no_licence
     RETURN

!  End of function SOLVER_UNAVAILABLE

     END FUNCTION SOLVER_UNAVAILABLE

!-*-   L I N E A R _ S O L V E R _ U N A V A I L A B L E   F U N C T I O N   -*-

     LOGICAL FUNCTION LINEAR_SOLVER_UNAVAILABLE( status )

!  does the status show that the linear solver needed is not available?

     INTEGER ( KIND = ip_ ), INTENT( IN ) :: status
     LINEAR_SOLVER_UNAVAILABLE = status == GALAHAD_error_unknown_solver .OR.   &
                                 status == GALAHAD_unavailable_option
     RETURN

!  End of function LINEAR_SOLVER_UNAVAILABLE

     END FUNCTION LINEAR_SOLVER_UNAVAILABLE

!-*-*-*-*-*-*-*-*-*-*-*-   W H I C H _ S L S   S U B R O U T I N E   -*-*-*-*-*-

     SUBROUTINE WHICH_sls( control )

!  use the linear solvers chosen for the tests (by the environment)

     TYPE ( LP_control_type ) :: control
#include "galahad_sls_defaults.h"
     control%LPB_control%FDC_control%use_sls = use_sls
     control%LPB_control%FDC_control%symmetric_linear_solver =                 &
       symmetric_linear_solver
     control%LPB_control%SBLS_control%symmetric_linear_solver =                &
       symmetric_linear_solver
     control%LPB_control%SBLS_control%definite_linear_solver =                 &
       definite_linear_solver
     control%DLP_control%symmetric_linear_solver = symmetric_linear_solver
     control%DLP_control%definite_linear_solver = definite_linear_solver
     control%DLP_control%FDC_control%use_sls = use_sls
     control%DLP_control%FDC_control%symmetric_linear_solver =                 &
       symmetric_linear_solver
     control%DLP_control%SBLS_control%symmetric_linear_solver =                &
       symmetric_linear_solver
     control%DLP_control%SBLS_control%definite_linear_solver =                 &
       definite_linear_solver
     RETURN

!  End of subroutine WHICH_sls

     END SUBROUTINE WHICH_sls

   END PROGRAM GALAHAD_LP_TEST
