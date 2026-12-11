! THIS VERSION: GALAHAD 5.6 - 2026-12-10 AT 22:09 GMT.
#include "galahad_modules.h"
   PROGRAM GALAHAD_BLLS_TEST_PROGRAM
   USE GALAHAD_KINDS_precision
   USE GALAHAD_BLLS_precision
   USE GALAHAD_SYMBOLS
   IMPLICIT NONE
   REAL ( KIND = rp_ ), PARAMETER :: infinity = 10.0_rp_ ** 20
   TYPE ( QPT_problem_type ) :: p
   TYPE ( BLLS_data_type ) :: data
   TYPE ( BLLS_control_type ) :: control
   TYPE ( BLLS_inform_type ) :: inform
   TYPE ( REVERSE_type ) :: reverse
   TYPE ( USERDATA_type ) :: userdata
   INTEGER ( KIND = ip_ ) :: i, j, k, l, nf, sigma, mode, exact_arc_search, s
   INTEGER ( KIND = ip_ ) :: weights, shift, status
   REAL ( KIND = rp_ ) :: val
   INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: Ao_row, Ao_col, Ao_ptr
   INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: Ao_ptr_row, FLAG
   REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: Ao_val, DIAG
   INTEGER ( KIND = ip_ ), PARAMETER :: n = 3, o = 4, ao_ne = 5
! partition userdata%integer so that it holds
!   o n nflag  flag          ao_ptr          ao_row
!  |1|2|  3  |4 to on+3 |on+4 to on+n+4|on+n+5 to on+n+4+a_ne|, with on=max(m,n)
! partition userdata%real so that it holds
!     ao_val
!  |1 to ao_ne|
   INTEGER ( KIND = ip_ ), PARAMETER :: on = MAX( o, n )
   INTEGER ( KIND = ip_ ), PARAMETER :: nflag = 3, st_flag = 3
   INTEGER ( KIND = ip_ ), PARAMETER :: st_ptr = st_flag + on
   INTEGER ( KIND = ip_ ), PARAMETER :: st_row = st_ptr + n + 1, st_val = 0
   INTEGER ( KIND = ip_ ), PARAMETER :: len_integer = st_row + ao_ne + 1
   INTEGER ( KIND = ip_ ), PARAMETER :: len_real = ao_ne
   EXTERNAL :: APROD, ASPROD, AFPROD, PREC
   EXTERNAL :: APROD_broken, ASPROD_broken, AFPROD_broken
! set up problem data
   ALLOCATE( p%X_l( n ), p%X_u( n ), p%X( n ), p%X_status( n ) )
   ALLOCATE( p%B( o ) )
   p%n = n ; p%o = o                              ! dimensions
   p%B = (/ 0.0_rp_, 2.0_rp_, 1.0_rp_, 2.0_rp_ /) ! right-hand side
   p%X_l = (/ - 1.0_rp_, - infinity, 0.0_rp_ /)   ! variable lower bound
   p%X_u = (/ infinity, 1.0_rp_, 2.0_rp_ /)       ! variable upper bound
   p%X = 0.0_rp_ ! start from zero
   ALLOCATE( Ao_val( ao_ne ), Ao_row( ao_ne ) )
   ALLOCATE( Ao_ptr( n + 1 ), Ao_ptr_row( o + 1 ) )
   Ao_val = (/ 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /) ! Ao by cols
   Ao_row = (/ 1, 2, 2, 3, 4 /)                     ! row indices
   Ao_col = (/ 1, 1, 2, 3, 3 /)                     ! column indices
   Ao_ptr = (/ 1, 3, 4, 6 /)                        ! pointers to column starts
   Ao_ptr_row = (/ 1, 2, 4, 5, 6 /)                 ! pointers to row starts

! problem data complete

   ALLOCATE( DIAG( n ) )
   DO j = 1, n
     val = 0.0_rp_
     DO k = Ao_ptr( j ), Ao_ptr( j + 1 ) - 1
       val = val + Ao_val( k ) ** 2
     END DO
     DIAG( j ) = val
   END DO

! generic runs to test each mode

! sigma (0 = no regularization weight, 1 = weight of one)

!  DO sigma = 0, 0
!  DO sigma = 1, 1
   DO sigma = 0, 1 ! no regularization weight, weight of one
    p%regularization_weight = REAL( sigma, KIND = rp_ )

!  weights (1 is W = I, 2 is 2*I)

    DO weights = 1, 2 ! W = I, W = 2*I
     IF ( weights == 2 ) THEN
       ALLOCATE( p%W( o ) )
       p%W = (/ 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /) ! weights
     END IF

! shift (0 = no shift, 1 = shift of one)

!    DO shift = 0, 0
!    DO shift = 1, 1
     DO shift = 0, 1 ! no shift, shift
      IF ( sigma == 0 .AND. shift == 1 ) CYCLE
      IF ( shift == 1 ) THEN
        ALLOCATE( p%X_s( n ) )
        p%X_s = [ 1.0_rp_, 1.0_rp_, 1.0_rp_ ]
!       p%X_s = 0.0_rp_
      END IF

      WRITE( 6, "( /, ' run tests (shift = ', I0, ', weight = ', I0,           &
     & ', reg weight = ', I0, ')', / )" ) shift, weights, sigma

! search used (0 = inexact, 1 = exact)

!     DO exact_arc_search = 0, 0
!     DO exact_arc_search = 1, 1
      DO exact_arc_search = 0, 1 ! inexact, exact

! mode (1 = A explicit, iterative subproblem, 2 = A explicit, direct subproblem,
!       3 = A products via subroutine, 4 = A products via reverse communication,
!       5 = preconditioner via subroutine, 6 = preconditioner via reverse com.)
!      DO mode = 1, 1
!      DO mode = 2, 2
!      DO mode = 3, 4
!      DO mode = 4, 4
!      DO mode = 5, 6
!      DO mode = 1, 2
!      DO mode = 3, 3
       DO mode = 1, 6
        CALL BLLS_initialize( data, control, inform )
        CALL WHICH_sls( control )
        control%infinity = infinity  ! Set infinity
!   control%print_level = 1      ! print one line/iteration
!   control%print_level = 4      ! print loads of details
!   control%maxit = 6
        control%exact_arc_search = exact_arc_search == 1
!       control%exact_arc_search = .FALSE.
        p%X = 0.0_rp_ ! start from zero
        SELECT CASE ( mode ) ! matrix access
        CASE ( 1, 2 ) ! A explicitly available (iterative and direct solves)
          CALL SMT_put( p%Ao%type, 'SPARSE_BY_COLUMNS', s )
          ALLOCATE( p%Ao%val( ao_ne ), p%Ao%row( ao_ne ), p%Ao%ptr( n + 1 ) )
          p%Ao%m = o ; p%Ao%n = n
          p%Ao%val( : ao_ne ) = Ao_val( : ao_ne )
          p%Ao%row( : ao_ne ) = Ao_row( : ao_ne )
          p%Ao%ptr( : n + 1 ) = Ao_ptr( : n + 1 )
          control%direct_subproblem_solve = mode == 2
          inform%status = 1
          CALL BLLS_solve( p, data, control, inform, userdata )
          WRITE( 6, "( ' BLLS_solve argument mode = ', I0,                     &
         &  ', search = ', I0, ', status = ', I3,', objective = ', F6.4 )" )   &
             mode, exact_arc_search, inform%status, inform%obj
          DEALLOCATE( p%Ao%val, p%Ao%row, p%Ao%ptr, p%Ao%type )
        CASE ( 3 ) ! A available by external subroutines
          ALLOCATE( userdata%integer( len_integer ),                           &
                    userdata%real( len_real ) )
          userdata%integer( 1 ) = o   ! load Jacobian data into userdata
          userdata%integer( 2 ) = n
          userdata%integer( st_ptr + 1 : st_ptr + n + 1 ) = Ao_ptr( : n + 1 )
          userdata%integer( st_row + 1 : st_row + ao_ne ) = Ao_row( : ao_ne )
          userdata%real( st_val + 1 : st_val + ao_ne ) = Ao_val( : ao_ne )
          userdata%integer( nflag ) = 0
          userdata%integer( st_flag + 1 : st_flag + on ) = 0
          inform%status = 1
          CALL BLLS_solve( p, data, control, inform, userdata,                 &
                           eval_APROD = APROD, eval_ASPROD = ASPROD,           &
                           eval_AFPROD = AFPROD )
          WRITE( 6, "( ' BLLS_solve argument mode = ', I0,                     &
         &  ', search = ', I0, ', status = ', I3,', objective = ', F6.4 )" )   &
             mode, exact_arc_search, inform%status, inform%obj
          DEALLOCATE( userdata%integer, userdata%real )
        CASE ( 4 ) ! A available by reverse matrix-vector products
          ALLOCATE( FLAG( MAX( o, n ) ) )
          nf = 0 ; FLAG = 0
          inform%status = 1
          DO ! Solve problem - reverse commmunication loop
            CALL BLLS_solve( p, data, control, inform, userdata,               &
                             reverse = reverse )
            SELECT CASE ( inform%status )
            CASE ( : 0 ) !  termination return
              WRITE( 6, "( ' BLLS_solve argument mode = ', I0,', search = ',   &
             &  I0, ', status = ', I3,', objective = ', F6.4 ) " )             &
                 mode, exact_arc_search, inform%status, inform%obj
              EXIT
            CASE ( 2 ) ! compute A * v
              reverse%P( : o ) = 0.0_rp_
              DO j = 1, n
                val = reverse%V( j )
                DO k = Ao_ptr( j ), Ao_ptr( j + 1 ) - 1
                  i = Ao_row( k )
                  reverse%P( i ) = reverse%P( i ) + Ao_val( k ) * val
                END DO
              END DO
            CASE ( 3 ) ! compute A^T * v
              reverse%P( : n ) = 0.0_rp_
              DO j = 1, n
                val = 0.0_rp_
                DO k = Ao_ptr( j ), Ao_ptr( j + 1 ) - 1
                  val = val + Ao_val( k ) * reverse%V( Ao_row( k ) )
                END DO
                reverse%P( j ) = val
              END DO
            CASE ( 4 ) ! compute A * sparse v
              reverse%P( : o ) = 0.0_rp_
              DO l = reverse%lvl, reverse%lvu
                j = reverse%iv( l )
                val = reverse%V( j )
                DO k = Ao_ptr( j ), Ao_ptr( j + 1 ) - 1
                  i = Ao_row( k )
                  reverse%P( i ) = reverse%P( i ) + Ao_val( k ) * val
                END DO
              END DO
            CASE ( 5 ) ! compute sparse( A * sparse v )
              nf = nf + 1
              reverse%lp = 0
              DO l = reverse%lvl, reverse%lvu
                j = reverse%iv( l )
                val = reverse%V( j )
                DO k = Ao_ptr( j ), Ao_ptr( j + 1 ) - 1
                  i = Ao_row( k )
                  IF ( FLAG( i ) < nf ) THEN
                    FLAG( i ) = nf
                    reverse%P( i ) = Ao_val( k ) * val
                    reverse%lp = reverse%lp + 1
                    reverse%IP( reverse%lp ) = i
                  ELSE
                    reverse%P( i ) = reverse%P( i ) + Ao_val( k ) * val
                  END IF
                END DO
              END DO
            CASE ( 6 ) ! compute sparse( A^T * v )
              reverse%P( : n ) = 0.0_rp_
              DO l = reverse%lvl, reverse%lvu
                j = reverse%iv( l )
                val = 0.0_rp_
                DO k = Ao_ptr( j ), Ao_ptr( j + 1 ) - 1
                  val = val + Ao_val( k ) * reverse%V( Ao_row( k ) )
                END DO
                reverse%P( j ) = val
              END DO
            END SELECT
          END DO
          DEALLOCATE( FLAG )
        CASE ( 5 ) ! preconditioner explicitly available
          CALL SMT_put( p%Ao%type, 'SPARSE_BY_COLUMNS', s )
          ALLOCATE( p%Ao%val( ao_ne ), p%Ao%row( ao_ne ), p%Ao%ptr( n + 1 ) )
          p%Ao%m = o ; p%Ao%n = n
          p%Ao%val( : ao_ne ) = Ao_val( : ao_ne )
          p%Ao%row( : ao_ne ) = Ao_row( : ao_ne )
          p%Ao%ptr( : n + 1 ) = Ao_ptr( : n + 1 )
          ALLOCATE( userdata%integer( 1 ), userdata%real( n ) )
          userdata%integer( 1 ) = n  ! load preconditioner data into userdata
          userdata%real(  : n ) = DIAG( : n )
!         control%print_level = 1
          control%preconditioner = 2
          control%direct_subproblem_solve = .FALSE.
          inform%status = 1
          CALL BLLS_solve( p, data, control, inform, userdata,                 &
                           eval_PREC = PREC )
          WRITE( 6, "( ' BLLS_solve argument mode = ', I0,', search = ', I0,   &
         &  ', status = ', I3,', objective = ', F6.4 ) " )                     &
             mode, exact_arc_search, inform%status, inform%obj
          DEALLOCATE( userdata%integer, userdata%real )
        CASE ( 6 ) ! preconditioner available by reverse communication
          ALLOCATE( FLAG( MAX( o, n ) ) )
          nf = 0 ; FLAG = 0
!         control%print_level = 1
          control%preconditioner = 2
          control%direct_subproblem_solve = .FALSE.
          inform%status = 1
          DO ! Solve problem - reverse commmunication loop
            CALL BLLS_solve( p, data, control, inform, userdata,               &
                             reverse = reverse )
            SELECT CASE ( inform%status )
            CASE ( : 0 ) !  termination return
              WRITE( 6, "( ' BLLS_solve argument mode = ', I0,', search = ',   &
             &  I0, ', status = ', I3,', objective = ', F6.4 ) " )             &
                 mode, exact_arc_search, inform%status, inform%obj
              EXIT
            CASE ( 7 ) !
              reverse%P( : n ) = reverse%V( : n ) / DIAG( : n )
            END SELECT
          END DO
          DEALLOCATE( p%Ao%val, p%Ao%row, p%Ao%ptr, p%Ao%type )
          DEALLOCATE( FLAG )
        END SELECT
        CALL BLLS_terminate( data, control, inform, reverse = reverse )
       END DO ! mode
      END DO ! exact_arc_search
!write(6,*) ' x ', p%X( : n )
!write(6,*) ' r ', p%R( : o )
!write(6,*) ' f ', 0.5 * ( DOT_PRODUCT( p%X-p%X_s, p%X - p%X_s) + &
!                          DOT_PRODUCT( p%R, p%R ) )
      IF ( shift == 1 ) DEALLOCATE( p%X_s )
     END DO ! end of shift loop
     IF ( weights == 2 ) DEALLOCATE( p%W )
    END DO ! weights
!cycle
!stop
! generic runs to test each storage mode

      WRITE( 6, "( /, ' storage tests (shift = ', I0, ', reg weights = ', I0,  &
     & ', reg weight = ', I0, ')', / )" ) 0, 0, sigma

!   DO exact_arc_search = 1, 1
    DO exact_arc_search = 0, 1
!     DO mode = 3, 5
!     DO mode = 1, 0
      DO mode = 1, 5
        CALL BLLS_initialize( data, control, inform )
        CALL WHICH_sls( control )
        control%infinity = infinity     ! Set infinity
!       control%print_level = 1         ! print one line/iteration
        control%exact_arc_search = exact_arc_search == 1
!       control%exact_arc_search = .FALSE.
        p%X = 0.0_rp_ ! start from zero
        SELECT CASE ( mode )
        CASE ( 1 ) ! A by columns
          CALL SMT_put( p%Ao%type, 'SPARSE_BY_COLUMNS', s )
          ALLOCATE( p%Ao%val( ao_ne ), p%Ao%row( ao_ne ), p%Ao%ptr( n + 1 ) )
          p%Ao%m = o ; p%Ao%n = n
          p%Ao%val( : ao_ne ) = Ao_val( : ao_ne )
          p%Ao%row( : ao_ne ) = Ao_row( : ao_ne )
          p%Ao%ptr( : n + 1 ) = Ao_ptr( : n + 1 )
        CASE ( 2 ) ! A by rows
          CALL SMT_put( p%Ao%type, 'SPARSE_BY_ROWS', s )
          ALLOCATE( p%Ao%val( ao_ne ), p%Ao%col( ao_ne ), p%Ao%ptr( o + 1 ) )
          p%Ao%m = o ; p%Ao%n = n
          p%Ao%val( : ao_ne ) = Ao_val( : ao_ne )
          p%Ao%col( : ao_ne ) = Ao_col( : ao_ne )
          p%Ao%ptr( : o + 1 ) = Ao_ptr_row( : o + 1 )
        CASE ( 3 ) ! A coordinate
          CALL SMT_put( p%Ao%type, 'COORDINATE', s )
          ALLOCATE( p%Ao%val( ao_ne ), p%Ao%row( ao_ne ), p%Ao%col( ao_ne ) )
          p%Ao%m = o ; p%Ao%n = n ; p%Ao%ne = ao_ne
          p%Ao%val( : ao_ne ) = Ao_val( : ao_ne )
          p%Ao%row( : ao_ne ) = Ao_row( : ao_ne )
          p%Ao%col( : ao_ne ) = Ao_col( : ao_ne )
        CASE ( 4 ) ! A dense by columns
          CALL SMT_put( p%Ao%type, 'DENSE_BY_COLUMNS', s )
          ALLOCATE( p%Ao%val( o * n ) )
          p%Ao%m = o ; p%Ao%n = n
          p%Ao%val( : o * n ) = (/ 1.0_rp_, 1.0_rp_, 0.0_rp_, 0.0_rp_,         &
                                   0.0_rp_, 1.0_rp_, 0.0_rp_, 0.0_rp_,         &
                                   0.0_rp_, 0.0_rp_, 1.0_rp_, 1.0_rp_ /)
        CASE ( 5 ) ! A dense by rows
          CALL SMT_put( p%Ao%type, 'DENSE_BY_ROWS', s )
          ALLOCATE( p%Ao%val( o * n ) )
          p%Ao%m = o ; p%Ao%n = n
          p%Ao%val( : o * n ) = (/ 1.0_rp_, 0.0_rp_, 0.0_rp_,                  &
                                   1.0_rp_, 1.0_rp_, 0.0_rp_,                  &
                                   0.0_rp_, 0.0_rp_, 1.0_rp_,                  &
                                   0.0_rp_, 0.0_rp_, 1.0_rp_ /)
        END SELECT
        inform%status = 1
        CALL BLLS_solve( p, data, control, inform, userdata )
        WRITE( 6, "( ' BLLS_solve argument storage = ', I0, ', search = ',     &
       &  I0, ', status = ', I0, ', objective = ', F6.4 ) " )                  &
          mode, exact_arc_search, inform%status, inform%obj
        SELECT CASE ( mode )
        CASE ( 1 ) ! A by columns
          DEALLOCATE( p%Ao%val, p%Ao%row, p%Ao%ptr, p%Ao%type )
        CASE ( 2 ) ! A by rows
          DEALLOCATE( p%Ao%val, p%Ao%col, p%Ao%ptr, p%Ao%type )
        CASE ( 3 ) ! A coordinate
          DEALLOCATE( p%Ao%val, p%Ao%row, p%Ao%col, p%Ao%type )
        CASE ( 4, 5 ) ! A dense_by_rows or A dense_by_columns
          DEALLOCATE( p%Ao%val, p%Ao%type )
        END SELECT
        CALL BLLS_terminate( data, control, inform )  !  delete workspace
      END DO
    END DO
   END DO ! end of sigma loop
   DEALLOCATE( p%B, p%X, p%X_l, p%X_u, p%Z, p%R, p%G, p%X_status )

!  ================
!  error exit tests
!  ================

   WRITE( 6, "( /, ' error exit tests ', / )" )

   ALLOCATE( p%B( o ), p%X_l( n ), p%X_u( n ), p%X( n ), p%X_status( n ) )
   p%n = n ; p%o = o
   p%B = (/ 0.0_rp_, 2.0_rp_, 1.0_rp_, 2.0_rp_ /)
   p%X_l = (/ - 1.0_rp_, - infinity, 0.0_rp_ /)
   p%X_u = (/ infinity, 1.0_rp_, 2.0_rp_ /)
   CALL SMT_put( p%Ao%type, 'COORDINATE', s )
   ALLOCATE( p%Ao%val( ao_ne ), p%Ao%row( ao_ne ), p%Ao%col( ao_ne ) )
   p%Ao%m = o ; p%Ao%n = n ; ; p%Ao%ne = ao_ne
   p%Ao%val( : ao_ne ) = Ao_val( : ao_ne )
   p%Ao%row( : ao_ne ) = Ao_row( : ao_ne )
   p%Ao%col( : ao_ne ) = Ao_col( : ao_ne )

!  tests for status = - 1 ... - 24

   DO status = 1, 24

     CALL BLLS_initialize( data, control, inform )
     CALL WHICH_sls( control )
     SELECT CASE ( status )
     CASE ( - GALAHAD_error_allocate,                                          &
            - GALAHAD_error_deallocate,                                        &
            - GALAHAD_error_dual_infeasible,                                   &
            - GALAHAD_error_unbounded,                                         &
            - GALAHAD_error_primal_infeasible,                                 &
            - GALAHAD_error_no_center,                                         &
            - GALAHAD_error_analysis,                                          &
            - GALAHAD_error_factorization,                                     &
            - GALAHAD_error_solve,                                             &
            - GALAHAD_error_uls_analysis,                                      &
            - GALAHAD_error_uls_factorization,                                 &
            - GALAHAD_error_uls_solve,                                         &
            - GALAHAD_error_preconditioner,                                    &
            - GALAHAD_error_ill_conditioned,                                   &
            - GALAHAD_error_inertia,                                           &
            - GALAHAD_error_file,                                              &
            - GALAHAD_error_io,                                                &
            - GALAHAD_error_sort,                                              &
            - GALAHAD_error_tiny_step,                                         &
            - GALAHAD_error_upper_entry )
       CYCLE
     CASE ( - GALAHAD_error_restrictions )
       p%n = 0 ; p%o = - 1
     CASE ( - GALAHAD_error_bad_bounds )
       p%X_u( 3 ) = - 2.0_rp_
     CASE ( - GALAHAD_error_max_iterations )
       control%maxit = 0
!      control%print_level = 1
     CASE ( - GALAHAD_error_cpu_limit )
       control%cpu_time_limit = 0.0
!      control%print_level = 1
     END SELECT

     p%X = 0.0_rp_
     inform%status = 1
     CALL BLLS_solve( p, data, control, inform, userdata )
     WRITE( 6, "( ' BLLS_solve exit status = ', I0 ) " ) inform%status

     SELECT CASE ( status )
     CASE ( - GALAHAD_error_restrictions )
       p%n = n ; p%o = o
     CASE ( - GALAHAD_error_bad_bounds )
       p%X_u( 3 ) = 2.0_rp_
     CASE ( - GALAHAD_error_max_iterations )
       control%maxit = 100
!      control%print_level = 1
     CASE ( - GALAHAD_error_cpu_limit )
       control%cpu_time_limit = 100.0
!      control%print_level = 1
     END SELECT
     CALL BLLS_terminate( data, control, inform )  !  delete workspace
   END DO
   DEALLOCATE( p%Ao%val, p%Ao%row, p%Ao%col, p%Ao%type )

   ALLOCATE( userdata%integer( len_integer ), userdata%real( len_real ) )
   userdata%integer( 1 ) = o   ! load Jacobian data into userdata
   userdata%integer( 2 ) = n
   userdata%integer( st_ptr + 1 : st_ptr + n + 1 ) = Ao_ptr( : n + 1 )
   userdata%integer( st_row + 1 : st_row + ao_ne ) = Ao_row( : ao_ne )
   userdata%real( st_val + 1 : st_val + ao_ne ) = Ao_val( : ao_ne )
   userdata%integer( nflag ) = 0
   userdata%integer( st_flag + 1 : st_flag + on ) = 0

   p%X = 0.0_rp_
   inform%status = 1
   CALL BLLS_solve( p, data, control, inform, userdata,                        &
                    eval_APROD = APROD_broken, eval_ASPROD = ASPROD,           &
                    eval_AFPROD = AFPROD )
   WRITE( 6, "( ' BLLS_solve exit status = ', I0 ) " ) inform%status

   p%X = 0.0_rp_
   inform%status = 1
   CALL BLLS_solve( p, data, control, inform, userdata, eval_APROD = APROD,    &
                    eval_ASPROD = ASPROD_broken, eval_AFPROD = AFPROD )
   WRITE( 6, "( ' BLLS_solve exit status = ', I0 ) " ) inform%status

   p%X = 0.0_rp_
   inform%status = 1
   CALL BLLS_solve( p, data, control, inform, userdata, eval_APROD = APROD,    &
                    eval_ASPROD = ASPROD, eval_AFPROD = AFPROD_broken )
   WRITE( 6, "( ' BLLS_solve exit status = ', I0 ) " ) inform%status
   DEALLOCATE( userdata%integer, userdata%real )
   CALL BLLS_terminate( data, control, inform )  !  delete workspace
   DEALLOCATE( p%B, p%X, p%X_l, p%X_u, p%Z, p%R, p%G, p%X_status )
   DEALLOCATE( Ao_val, Ao_row, Ao_col, Ao_ptr, Ao_ptr_row, DIAG )
   WRITE( 6, "( /, ' tests completed' )" )

!  check that the specification file sets cg-absolute-accuracy-required

   BLOCK
     TYPE ( BLLS_data_type ), SAVE :: sdata
     TYPE ( BLLS_control_type ), SAVE :: control
     TYPE ( BLLS_inform_type ), SAVE :: inform
     INTEGER ( KIND = ip_ ) :: spec_unit
     CALL BLLS_initialize( sdata, control, inform )
     OPEN( NEWUNIT = spec_unit, STATUS = 'SCRATCH' )
     WRITE( spec_unit, "( 'BEGIN BLLS SPECIFICATIONS' )" )
     WRITE( spec_unit, "( '  cg-absolute-accuracy-required  0.001' )" )
     WRITE( spec_unit, "( 'END BLLS SPECIFICATIONS' )" )
     REWIND( spec_unit )
     CALL BLLS_read_specfile( control, spec_unit )
     CLOSE( spec_unit )
     IF ( control%stop_cg_absolute /= 0.001_rp_ ) THEN
       WRITE( 6, "( ' BLLS specification file test FAILED' )" )
       STOP 1
     END IF
     CALL BLLS_terminate( sdata, control, inform )
     WRITE( 6, "( ' BLLS specification file test passed' )" )
   END BLOCK

   CONTAINS
     SUBROUTINE WHICH_sls( control )
     TYPE ( BLLS_control_type ) :: control
#include "galahad_sls_defaults_ls.h"
     control%SBLS_control%symmetric_linear_solver = symmetric_linear_solver
     control%SBLS_control%definite_linear_solver = definite_linear_solver
     END SUBROUTINE WHICH_sls

!  end of test program

   END PROGRAM GALAHAD_BLLS_TEST_PROGRAM

!  ----------------------
!  evaluation subroutines
!  ----------------------

   SUBROUTINE APROD( status, userdata, transpose, V, P )
   USE GALAHAD_USERDATA_precision
   INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status
   TYPE ( USERDATA_type ), INTENT( INOUT ) :: userdata
   LOGICAL, INTENT( IN ) :: transpose
   REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( IN ) :: V
   REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( INOUT ) :: P
   INTEGER ( KIND = ip_ ) :: i, j, k
   REAL ( KIND = rp_ ) :: val
!  recover problem data from userdata
   INTEGER ( KIND = ip_ ) :: o, n, nflag, st_flag, st_ptr, st_row, st_val
   o = userdata%integer( 1 )
   n = userdata%integer( 2 )
   nflag = 3
   st_flag = 3
   st_ptr = st_flag + MAX( o, n )
   st_row = st_ptr + n + 1
   st_val = 0
   IF ( transpose ) THEN
     DO j = 1, n
       DO k = userdata%integer( st_ptr + j ),                                  &
              userdata%integer( st_ptr + j + 1 ) - 1
         P( j ) = P( j ) + userdata%real( st_val + k ) *                       &
                     V( userdata%integer( st_row + k ) )
       END DO
     END DO
   ELSE
     DO j = 1, n
       val = V( j )
       DO k = userdata%integer( st_ptr + j ),                                  &
              userdata%integer( st_ptr + j + 1 ) - 1
         i = userdata%integer( st_row + k )
         P( i ) = P( i ) + userdata%real( st_val + k ) * val
       END DO
     END DO
   END IF
   status = 0
   RETURN
   END SUBROUTINE APROD

   SUBROUTINE ASPROD( status, userdata, V, P, iv, lvl, lvu,   &
                      IP, lp )
   USE GALAHAD_USERDATA_precision
   INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status
   TYPE ( USERDATA_type ), INTENT( INOUT ) :: userdata
   REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( IN ) :: V
   REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( OUT ) :: P
   INTEGER ( KIND = ip_ ), OPTIONAL, INTENT( IN ) :: lvl, lvu
   INTEGER ( KIND = ip_ ), OPTIONAL, INTENT( INOUT ) :: lp
   INTEGER ( KIND = ip_ ), DIMENSION( : ), OPTIONAL, INTENT( IN ) :: IV
   INTEGER ( KIND = ip_ ), DIMENSION( : ), OPTIONAL, INTENT( INOUT ) :: IP
   INTEGER ( KIND = ip_ ) :: i, j, k, l
   REAL ( KIND = rp_ ) :: val
!  recover problem data from userdata
   INTEGER ( KIND = ip_ ) :: o, n, nflag, st_flag, st_ptr, st_row, st_val
   IF ( PRESENT( IV ) ) THEN
     IF ( .NOT. ( PRESENT( lvl ) .AND. PRESENT( lvu ) ) ) THEN
         status = - 1 ; RETURN
     END IF
   END IF
   o = userdata%integer( 1 )
   n = userdata%integer( 2 )
   nflag = 3
   st_flag = 3
   st_ptr = st_flag + MAX( o, n )
   st_row = st_ptr + n + 1
   st_val = 0
   IF ( PRESENT( IV ) ) THEN
     IF ( PRESENT( IP ) ) THEN
       IF ( .NOT. PRESENT( lp ) ) THEN
         status = - 1 ; RETURN
       END IF
       userdata%integer( nflag ) = userdata%integer( nflag ) + 1
       lp = 0
       DO l = lvl, lvu
         j = IV( l )
         val = V( j )
         DO k = userdata%integer( st_ptr + j ),                                &
                userdata%integer( st_ptr + j + 1 ) - 1
           i = userdata%integer( st_row + k )
           IF ( userdata%integer( st_flag + i ) <                              &
                userdata%integer( nflag ) ) THEN
             userdata%integer( st_flag + i ) = userdata%integer( nflag )
             P( i ) = userdata%real( st_val + k ) * val
             lp = lp + 1
             IP( lp ) = i
           ELSE
             P( i ) = P( i ) + userdata%real( st_val + k ) * val
           END IF
         END DO
       END DO
     ELSE
       P( : o ) = 0.0_rp_
       DO l = lvl, lvu
         j = IV( l )
         val = V( j )
         DO k = userdata%integer( st_ptr + j ),                                &
                userdata%integer( st_ptr + j + 1 ) - 1
           i = userdata%integer( st_row + k )
           P( i ) = P( i ) + userdata%real( st_val + k ) * val
         END DO
       END DO
     END IF
   ELSE
     IF ( PRESENT( IP ) ) THEN
       IF ( .NOT. PRESENT( lp ) ) THEN
         status = - 1 ; RETURN
       END IF
       userdata%integer( nflag ) = userdata%integer( nflag ) + 1
       lp = 0
       DO j = 1, n
         val = V( j )
         DO k = userdata%integer( st_ptr + j ),                                &
                userdata%integer( st_ptr + j + 1 ) - 1
           i = userdata%integer( st_row + k )
           IF ( userdata%integer( st_flag + i ) <                              &
                userdata%integer( nflag ) ) THEN
             userdata%integer( st_flag + i ) = userdata%integer( nflag )
             P( i ) = userdata%real( st_val + k ) * val
             lp = lp + 1
             IP( lp ) = i
           ELSE
             P( i ) = P( i ) + userdata%real( st_val + k ) * val
           END IF
         END DO
       END DO
     ELSE
       P( : o ) = 0.0_rp_
       DO j = 1, n
         val = V( j )
         DO k = userdata%integer( st_ptr + j ),                                &
                userdata%integer( st_ptr + j + 1 ) - 1
           i = userdata%integer( st_row + k )
           P( i ) = P( i ) + userdata%real( st_val + k ) * val
         END DO
       END DO
     END IF
   END IF
   status = 0
   RETURN
   END SUBROUTINE ASPROD

   SUBROUTINE AFPROD( status, userdata, transpose, V, P, FREE, n_free )
   USE GALAHAD_USERDATA_precision
   INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status
   TYPE ( USERDATA_type ), INTENT( INOUT ) :: userdata
   LOGICAL, INTENT( IN ) :: transpose
   INTEGER ( KIND = ip_ ), INTENT( IN ) :: n_free
   INTEGER ( KIND = ip_ ), INTENT( IN ), DIMENSION( : ) :: FREE
   REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( IN ) :: V
   REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( OUT ) :: P
   INTEGER ( KIND = ip_ ) :: i, j, k, l
   REAL ( KIND = rp_ ) :: val
!  recover problem data from userdata
   INTEGER ( KIND = ip_ ) :: o, n, nflag, st_flag, st_ptr, st_row, st_val
   o = userdata%integer( 1 )
   n = userdata%integer( 2 )
   nflag = 3
   st_flag = 3
   st_ptr = st_flag + MAX( o, n )
   st_row = st_ptr + n + 1
   st_val = 0
   IF ( transpose ) THEN
     DO l = 1, n_free
       j = FREE( l )
       val = 0.0_rp_
       DO k = userdata%integer( st_ptr + j ),                                  &
              userdata%integer( st_ptr + j + 1 ) - 1
         val = val + userdata%real( st_val + k ) *                             &
                 V( userdata%integer( st_row + k ) )
       END DO
       P( j ) = val
     END DO
   ELSE
     P( : o ) = 0.0_rp_
     DO l = 1, n_free
       j = FREE( l )
       val = V( j )
       DO k = userdata%integer( st_ptr + j ),                                  &
              userdata%integer( st_ptr + j + 1 ) - 1
         i = userdata%integer( st_row + k )
         P( i ) = P( i ) + userdata%real( st_val + k ) * val
       END DO
     END DO
   END IF
   status = 0
   RETURN
   END SUBROUTINE AFPROD

   SUBROUTINE APROD_broken( status, userdata, transpose, V, P )
   USE GALAHAD_USERDATA_precision
   INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status
   TYPE ( USERDATA_type ), INTENT( INOUT ) :: userdata
   LOGICAL, INTENT( IN ) :: transpose
   REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( IN ) :: V
   REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( INOUT ) :: P
   status = - 1
   RETURN
   END SUBROUTINE APROD_broken

   SUBROUTINE ASPROD_broken( status, userdata, V, P, IV, lvl, lvu, IP, lp )
   USE GALAHAD_USERDATA_precision
   INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status
   TYPE ( USERDATA_type ), INTENT( INOUT ) :: userdata
   REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( IN ) :: V
   REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( OUT ) :: P
   INTEGER ( KIND = ip_ ), OPTIONAL, INTENT( IN ) :: lvl, lvu
   INTEGER ( KIND = ip_ ), OPTIONAL, INTENT( INOUT ) :: lp
   INTEGER ( KIND = ip_ ), DIMENSION( : ), OPTIONAL, INTENT( IN ) :: IV
   INTEGER ( KIND = ip_ ), DIMENSION( : ), OPTIONAL, INTENT( INOUT ) :: IP
   P( 1 ) = 0.0_rp_
   status = - 1
   RETURN
   END SUBROUTINE ASPROD_broken

   SUBROUTINE AFPROD_broken( status, userdata, transpose, V, P, FREE, n_free )
   USE GALAHAD_USERDATA_precision
   INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status
   TYPE ( USERDATA_type ), INTENT( INOUT ) :: userdata
   LOGICAL, INTENT( IN ) :: transpose
   INTEGER ( KIND = ip_ ), INTENT( IN ) :: n_free
   INTEGER ( KIND = ip_ ), INTENT( IN ), DIMENSION( : ) :: FREE
   REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( IN ) :: V
   REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( OUT ) :: P
   P( 1 ) = 0.0_rp_
   status = - 1
   RETURN
   END SUBROUTINE AFPROD_broken

   SUBROUTINE PREC( status, userdata, V, P )
   USE GALAHAD_USERDATA_precision
   INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status
   TYPE ( USERDATA_type ), INTENT( INOUT ) :: userdata
   REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( IN ) :: V
   REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( INOUT ) :: P
!  recover problem data from userdata
   INTEGER ( KIND = ip_ ) :: n
   n = userdata%integer( 1 )
   P( : n ) = V( : n ) / userdata%real( : n )
   status = 0
   RETURN
   END SUBROUTINE PREC
