! THIS VERSION: GALAHAD 5.6 - 2027-01-01 AT 12:57 GMT.
! SPDX-License-Identifier: BSD-3-Clause

#include "galahad_modules.h"

   PROGRAM GALAHAD_SLBLT_test_program
   USE GALAHAD_KINDS_precision
   USE GALAHAD_SLBLT_precision, ONLY: SLBLT_analyse, SLBLT_analyse_coord,      &
     SLBLT_factor, SLBLT_solve, SLBLT_enquire_posdef, SLBLT_enquire_indef,     &
     SLBLT_alter, SLBLT_free, SLBLT_control_type, SLBLT_inform_type,           &
     SLBLT_akeep_type, SLBLT_fkeep_type, SLBLT_WARNING_IDX_OOR,                &
     SLBLT_initialize, SLBLT_terminate, SLBLT_factorize, SLBLT_enquire,        &
     SLBLT_alter_d, SLBLT_part_solve, SLBLT_data_type,                         &
     SLBLT_WARNING_DUP_IDX, SLBLT_WARNING_DUP_AND_OOR,                         &
     SLBLT_WARNING_FACT_SINGULAR, SLBLT_WARNING_MATCH_ORD_NO_SCALE
   USE GALAHAD_SYMBOLS, ONLY: GALAHAD_ok, GALAHAD_error_call_order,            &
     GALAHAD_error_restrictions, GALAHAD_error_singular,                       &
     GALAHAD_error_inertia, GALAHAD_error_optional,                            &
     GALAHAD_error_permutation, GALAHAD_error_factorization_type,              &
     GALAHAD_error_bad_scaling, GALAHAD_unavailable_option,                    &
     GALAHAD_error_unknown_storage, GALAHAD_error_access_pivots
   USE GALAHAD_SMT_precision, ONLY: SMT_type, SMT_put
   USE GALAHAD_SPACE_precision, ONLY: SPACE_dealloc_smt_type
   USE GALAHAD_TOPOLOGY, ONLY: TOPOLOGY_numa_region
!$ USE omp_lib, ONLY: omp_get_max_threads, omp_set_num_threads
   USE GALAHAD_MS_precision, ONLY: MS_hungarian_scale_sym,                     &
     MS_hungarian_control_type, MS_hungarian_inform_type
   IMPLICIT NONE


!  data for the edge-case tests (see SLBLT_edge_tests below)

   REAL( rp_ ), PARAMETER :: zero = 0.0_rp_, one = 1.0_rp_, half = 0.5_rp_
   REAL( rp_ ), PARAMETER :: eps = EPSILON( one )
   REAL( rp_ ), PARAMETER :: tol = 1000.0_rp_ * eps       ! backward-error tol
   REAL( rp_ ), PARAMETER :: loose = 100.0_rp_ * SQRT( eps )
   INTEGER( ip_ ) :: nfail, npass

   TYPE( SLBLT_inform_type ) :: inform
   TYPE( SLBLT_akeep_type ) :: akeep
   TYPE( SLBLT_fkeep_type ) :: fkeep
   TYPE( SLBLT_control_type ) :: control
   INTEGER ( KIND = ip_ ) :: i, ordering, flag
!  LOGICAL :: mpi_flag
   INTEGER ( KIND = ip_ ), PARAMETER :: n = 5, ne  = 7
   INTEGER ( KIND = ip_ ) :: ORDER( n )
   REAL ( KIND = rp_ ) :: X( n ), X2( n, 2 ), D( 2, n )
   INTEGER ( KIND = ip_ ), DIMENSION( ne ) :: ROW = (/ 1, 2, 3, 5, 3, 4, 5 /)
   INTEGER ( KIND = ip_ ), DIMENSION( n + 1 ) :: PTR = (/ 1, 3, 5, 7, 7, 8 /)
   REAL ( KIND = rp_ ), DIMENSION( ne ) ::                                     &
     VAL = (/ 2.0_rp_, 3.0_rp_, 4.0_rp_, 6.0_rp_, 1.0_rp_, 5.0_rp_, 1.0_rp_ /)
   REAL ( KIND = rp_ ), DIMENSION( n ) ::                                      &
     RHS = (/ 8.0_rp_,  45.0_rp_,  31.0_rp_,  15.0_rp_,  17.0_rp_ /)
   REAL ( KIND = rp_ ), DIMENSION( n ) ::                                      &
     SOL = (/ 1.0_rp_,  2.0_rp_,  3.0_rp_,  4.0_rp_,  5.0_rp_ /)

#ifdef REAL_32
   WRITE( 6, "( '  slblt single precision tests', / )" )
#elif REAL_128
   WRITE( 6, "( '  slblt quadruple precision tests', / )" )
#else
   WRITE( 6, "( '  slblt double precision tests', / )" )
#endif

!  test external ordering strategies

!  DO ordering = 0, 1 ! all orderings
   DO ordering = 1, 1 ! provided ordering
     IF ( ordering == 0 ) THEN
       WRITE( 6, "( '  default ordering' )" )
     ELSE
       WRITE( 6, "( '  provided ordering' )" )
     END IF
     WRITE( 6, "( '  RHS    refine  partial')" )

! analyse the structure

!    WRITE( 6, * ) ' analyse '
!    control%print_level = 100
     IF ( ordering == 1 ) THEN
       DO i = 1, n ; ORDER( i ) = n - i + 1 ; END DO
       control%ordering = 0
       CALL SLBLT_analyse( .FALSE., n, PTR, ROW, akeep, control, inform,       &
                           val = VAL, order = ORDER )
     ELSE
       CALL SLBLT_analyse( .FALSE., n, PTR, ROW, akeep, control, inform,       &
                           val = VAL )
     END IF
     IF ( inform%status < 0 ) THEN
       WRITE( 6, "( '  fail in analyse, status = ', i0 )",                     &
              advance = 'no' ) inform%status
       WRITE( 6, "( '' )" )
       CYCLE
     END IF

! factorize the matrix

!    WRITE(6,*) ' factorize '
     CALL SLBLT_factor( .FALSE., VAL, akeep, fkeep, control, inform,           &
                        ptr = PTR, row = ROW )
     IF ( inform%status < 0 ) THEN
       WRITE( 6, "( '  fail in factorize, status = ', I0 )",                   &
              advance = 'no' ) inform%status
       WRITE( 6, "( '' )" )
       CYCLE
     END IF

! assign the right-hand side, and solve without refinement

!    WRITE(6,*) ' solve 1 RHS'
     X = RHS
     CALL SLBLT_solve( X, akeep, fkeep, control, inform )
!    WRITE(6,"( ' X = ', 5ES10.2 )" ) X( 1 : n )
!    WRITE(6,*) ' status - ', inform%status

     IF ( MAXVAL( ABS( X( 1 : n ) - SOL( 1: n ) ) )                            &
             <= EPSILON( 1.0_rp_ ) ** 0.5 ) THEN
       WRITE( 6, "( '   ok  ' )", advance = 'no' )
     ELSE
!      WRITE(6,*) MAXVAL( ABS( X( 1 : n ) - SOL( 1: n ) ) )
       WRITE( 6, "( '  fail ' )", advance = 'no' )
     END IF

! Solve multiple RHS without refinement

     X2( : , 1 ) = RHS ; X2( : , 2 ) = RHS
     CALL SLBLT_solve( 2_ip_, X2, n, akeep, fkeep, control, inform )

!    WRITE(6,*) ' status - ', inform%status
     IF ( MAXVAL( ABS( X2( 1 : n, 1 ) - SOL( 1 : n ) ) )                       &
             <= EPSILON( 1.0_rp_ ) ** 0.5 .AND.                                &
          MAXVAL( ABS( X2( 1 : n, 2 ) - SOL( 1 : n ) ) )                       &
             <= EPSILON( 1.0_rp_ ) ** 0.5 ) THEN
       WRITE( 6, "( '      ok  ' )", advance = 'no' )
     ELSE
       WRITE( 6, "( '     fail ' )", advance = 'no' )
     END IF

!  obtain solution by part solves

     X = RHS
!    WRITE(6,*) ' L '
     CALL SLBLT_solve( X, akeep, fkeep, control, inform, job = 1_ip_ )
     IF (inform%status /= 0 ) THEN
       WRITE( 6, "( '    fail ' )", advance = 'no' )
       WRITE( 6, "( '' )" )
       CYCLE
     END IF
!    WRITE(6,*) ' D '
     CALL SLBLT_solve( X, akeep, fkeep, control, inform, job = 2_ip_ )
!    WRITE(6,*) ' U '
     CALL SLBLT_solve( X, akeep, fkeep, control, inform, job = 3_ip_ )
!    WRITE(6,*) ' E '
     IF ( MAXVAL( ABS( X( 1 : n ) - SOL( 1: n ) ) )                            &
             <= EPSILON( 1.0_rp_ ) ** 0.333 ) THEN
       WRITE( 6, "( '     ok  ' )", advance = 'no' )
     ELSE
       WRITE( 6, "( '    fail ' )", advance = 'no' )
     END IF

!  enquire about factors and modify diagonals

!    WRITE(6,*) ' enquire '
     CALL SLBLT_enquire_indef( akeep, fkeep, control, inform,                  &
                               piv_order = ORDER, d = D )
!    WRITE(6,*) ' alter d '
     CALL SLBLT_alter( D, akeep, fkeep, control, inform)

!  free data

!    WRITE(6,*) ' terminate '
     CALL SLBLT_free(akeep, fkeep, flag )
     WRITE( 6, "( '' )" )
   END DO
!  CALL MPI_INITIALIZED( mpi_flag, i )
!  IF ( mpi_flag ) CALL MPI_FINALIZE( i )
   WRITE( 6, "( /, '  slblt tests completed' )" )

!  edge-case tests

   CALL SLBLT_edge_tests( )

   STOP

   CONTAINS

!-*-*-*-  S L B L T _ E D G E _ T E S T S   S U B R O U T I N E  -*-*-*-*-

     SUBROUTINE SLBLT_edge_tests( )

!  Edge-case tests for the public SLBLT interface (GALAHAD_SLBLT_precision).
!  Covers:
!    * invalid / extreme input arguments (n < 0, n = 0, n = 1, bad ptr,
!      out-of-range and duplicate entries, bad orders, wrong call sequences,
!      bad job / nrhs / ldx in solve, posdef/indef enquiry mismatches);
!    * extreme matrix values (entries scaled near HUGE**0.25 and TINY**0.25,
!      exactly singular matrices, zero diagonals needing 2x2 pivots);
!    * control parameters at non-default values (ordering, nemin, scaling,
!      pivot_method, failed_pivot_method, u, small, action, block_size,
!      small_subtree_threshold, ignore_numa, multiplier, print_level and units).
!  Each check prints "ok" or "FAIL"; the program stops with exit code 1 if any
!  check fails.

     nfail = 0 ; npass = 0
#ifdef REAL_32
     WRITE( 6, "( '  slblt edge-case tests, single precision', / )" )
#elif REAL_128
     WRITE( 6, "( '  slblt edge-case tests, quadruple precision', / )" )
#else
     WRITE( 6, "( '  slblt edge-case tests, double precision', / )" )
#endif

     WRITE( 6, "( ' -- invalid arguments and call sequence --' )" )
     CALL case_n_negative( )
     CALL case_n_zero( )
     CALL case_bad_ordering_value( )
     CALL case_bad_user_order( )
     CALL case_ordering2_no_val( )
     CALL case_bad_ptr( )
     CALL case_oor_and_dup( )
     CALL case_all_oor( )
     CALL case_call_sequence( )
     CALL case_nocheck_needs_ptr_row( )
     CALL case_solve_args( )
     CALL case_posdef_partial_solves( )
     CALL case_enquire_mismatch( )
     CALL case_no_saved_scaling( )

     WRITE( 6, "( /, ' -- extreme matrices --' )" )
     CALL case_n_one( )
     CALL case_singular( )
     CALL case_empty_column( )
     CALL case_zero_diagonal_2x2( )
     CALL case_extreme_scale( )
     CALL case_not_posdef( )
     CALL case_large_n( )
     CALL case_coord_input( )
     CALL case_ptr32( )

     WRITE( 6, "( /, ' -- non-default control parameters --' )" )
     CALL case_orderings( )
     CALL case_amd_ordering( )
     CALL case_nemin( )
     CALL case_scalings( )
     CALL case_hungarian_singular( )
     CALL case_pivot_methods( )
     CALL case_failed_pivot_method( )
     CALL case_threshold_u( )
     CALL case_tpp_emergency_4x4( )
     CALL case_tpp_cyclic_search( )
     CALL case_panel_width( )
     CALL case_memory_release( )
     CALL case_blas_threads( )
     CALL case_delay_chain( )
     CALL case_small( )
     CALL case_small_nonpositive( )
     CALL case_blocking_and_threads( )
     CALL case_thread_cap( )
     CALL case_printing( )
     CALL case_refactor_reuse( )
  !  subtree splitting, including delayed pivots that cross subtree boundaries
  !  (failures here used to crash SLBLT_free, so they are kept last)
     CALL case_subtree_delay_3x3( )
     CALL case_subtree_partition( )
  !  the high-level interface
     CALL case_high_level( )
     CALL case_enquire_parts( )

     WRITE( 6, "( /, '  ', I0, ' checks passed, ', I0, ' failed' )" )          &
       npass, nfail
     IF ( nfail /= 0 ) THEN
       WRITE( 6, "( '  slblt edge-case tests FAILED' )" )
       STOP 1
     END IF
     WRITE( 6, "( '  slblt edge-case tests completed' )" )

!  End of subroutine SLBLT_edge_tests

     END SUBROUTINE SLBLT_edge_tests


!  =========================================================================
!  helpers
!  =========================================================================

   SUBROUTINE report( cond, label )
   LOGICAL, INTENT( IN ) :: cond
   CHARACTER( * ), INTENT( IN ) :: label
   IF ( cond ) THEN
     WRITE( 6, "( '  ok   : ', A )" ) label
     npass = npass + 1
   ELSE
     WRITE( 6, "( '  FAIL : ', A )" ) label
     nfail = nfail + 1
   END IF
   FLUSH( 6 )
   END SUBROUTINE report

   SUBROUTINE report_flag( got, expected, label )
   INTEGER( ip_ ), INTENT( IN ) :: got, expected
   CHARACTER( * ), INTENT( IN ) :: label
   CHARACTER( LEN = 40 ) :: buf
   IF ( got == expected ) THEN
     CALL report( .TRUE., label )
   ELSE
     WRITE( buf, "( ' (flag ', I0, ', expected ', I0, ')' )" ) got, expected
     CALL report( .FALSE., label // TRIM( buf ) )
   END IF
   END SUBROUTINE report_flag

!  quiet controls: no library printing, so error tests do not clutter output

   SUBROUTINE quiet( control )
   TYPE( SLBLT_control_type ), INTENT( INOUT ) :: control
   control%print_level = - 1
   control%error = - 1
   control%warning = - 1
   control%out = - 1
   END SUBROUTINE quiet

!  y = A x, A symmetric, lower triangle held by columns in (ptr,row,val);
!  entries with out-of-range rows are ignored, duplicates are summed

   SUBROUTINE symv( n, ptr, row, val, x, y )
   INTEGER( ip_ ), INTENT( IN ) :: n
   INTEGER( i8_ ), INTENT( IN ) :: ptr( : )
   INTEGER( ip_ ), INTENT( IN ) :: row( : )
   REAL( rp_ ), INTENT( IN ) :: val( : ), x( : )
   REAL( rp_ ), INTENT( OUT ) :: y( : )
   INTEGER( ip_ ) :: i, j
   INTEGER( i8_ ) :: k
   y( 1 : n ) = zero
   DO j = 1, n
     DO k = ptr( j ), ptr( j + 1 ) - 1
       i = row( k )
       IF ( i < j .OR. i > n ) CYCLE
       y( i ) = y( i ) + val( k ) * x( j )
       IF ( i /= j ) y( j ) = y( j ) + val( k ) * x( i )
     END DO
   END DO
   END SUBROUTINE symv

!  infinity norm of A (symmetric, lower triangle stored)

   REAL( rp_ ) FUNCTION norm_a( n, ptr, row, val )
   INTEGER( ip_ ), INTENT( IN ) :: n
   INTEGER( i8_ ), INTENT( IN ) :: ptr( : )
   INTEGER( ip_ ), INTENT( IN ) :: row( : )
   REAL( rp_ ), INTENT( IN ) :: val( : )
   REAL( rp_ ) :: rs( n )
   INTEGER( ip_ ) :: i, j
   INTEGER( i8_ ) :: k
   rs = zero
   DO j = 1, n
     DO k = ptr( j ), ptr( j + 1 ) - 1
       i = row( k )
       IF ( i < j .OR. i > n ) CYCLE
       rs( i ) = rs( i ) + ABS( val( k ) )
       IF ( i /= j ) rs( j ) = rs( j ) + ABS( val( k ) )
     END DO
   END DO
   norm_a = MAXVAL( rs )
   END FUNCTION norm_a

!  normwise backward error ||b - A x|| / ( ||A|| ||x|| + ||b|| )

   REAL( rp_ ) FUNCTION backward_error( n, ptr, row, val, x, b )
   INTEGER( ip_ ), INTENT( IN ) :: n
   INTEGER( i8_ ), INTENT( IN ) :: ptr( : )
   INTEGER( ip_ ), INTENT( IN ) :: row( : )
   REAL( rp_ ), INTENT( IN ) :: val( : ), x( : ), b( : )
   REAL( rp_ ) :: r( n ), den
   CALL symv( n, ptr, row, val, x, r )
   r = b( 1 : n ) - r
   den = norm_a( n, ptr, row, val ) * MAXVAL( ABS( x( 1 : n ) ) )              &
         + MAXVAL( ABS( b( 1 : n ) ) )
   IF ( den == zero ) THEN
     backward_error = MAXVAL( ABS( r ) )
   ELSE
     backward_error = MAXVAL( ABS( r ) ) / den
   END IF
   END FUNCTION backward_error

!  a reproducible "random" solution vector with entries in [-3.5,3.5]

   SUBROUTINE make_solution( n, x )
   INTEGER( ip_ ), INTENT( IN ) :: n
   REAL( rp_ ), INTENT( OUT ) :: x( : )
   INTEGER( ip_ ) :: i
   DO i = 1, n
     x( i ) = REAL( MOD( 7 * i, 8 ), rp_ ) - 3.5_rp_
   END DO
   END SUBROUTINE make_solution

!  tridiagonal matrix with diagonal d and off-diagonal o (lower, by columns).
!  alternate = .TRUE. makes the diagonal alternate in sign (indefinite)

   SUBROUTINE tridiag( n, d, o, alternate, ptr, row, val )
   INTEGER( ip_ ), INTENT( IN ) :: n
   REAL( rp_ ), INTENT( IN ) :: d, o
   LOGICAL, INTENT( IN ) :: alternate
   INTEGER( i8_ ), ALLOCATABLE, INTENT( OUT ) :: ptr( : )
   INTEGER( ip_ ), ALLOCATABLE, INTENT( OUT ) :: row( : )
   REAL( rp_ ), ALLOCATABLE, INTENT( OUT ) :: val( : )
   INTEGER( ip_ ) :: j
   INTEGER( i8_ ) :: k
   ALLOCATE( ptr( n + 1 ), row( MAX( 2 * n - 1, 1 ) ),                         &
             val( MAX( 2 * n - 1, 1 ) ) )
   k = 1
   DO j = 1, n
     ptr( j ) = k
     row( k ) = j
     val( k ) = d
     IF ( alternate .AND. MOD( j, 2 ) == 0 ) val( k ) = - d
     k = k + 1
     IF ( j < n ) THEN
       row( k ) = j + 1 ; val( k ) = o ; k = k + 1
     END IF
   END DO
   ptr( n + 1 ) = k
   END SUBROUTINE tridiag

!  saddle-point (KKT) matrix [ H  J^T ; J  0 ] with H = tridiag(-1,4,-1)
!  of order m and J (p x m, p < m) with J(i,i) = 1, J(i,i+1) = 1.
!  The (2,2) block has explicit zero diagonal entries, so 2x2 pivots and/or
!  delayed pivots are required

   SUBROUTINE kkt( m, p, ptr, row, val )
   INTEGER( ip_ ), INTENT( IN ) :: m, p
   INTEGER( i8_ ), ALLOCATABLE, INTENT( OUT ) :: ptr( : )
   INTEGER( ip_ ), ALLOCATABLE, INTENT( OUT ) :: row( : )
   REAL( rp_ ), ALLOCATABLE, INTENT( OUT ) :: val( : )
   INTEGER( ip_ ) :: j, n
   INTEGER( i8_ ) :: k
   n = m + p
   ALLOCATE( ptr( n + 1 ), row( 4 * n ), val( 4 * n ) )

!  the arrays are longer than needed, so give the unused tail a value as
!  callers may scale the whole of val

   row = 1 ; val = zero
   k = 1
   DO j = 1, m
     ptr( j ) = k
     row( k ) = j ; val( k ) = 4.0_rp_ ; k = k + 1
     IF ( j < m ) THEN
       row( k ) = j + 1 ; val( k ) = - one ; k = k + 1
     END IF
     IF ( j - 1 >= 1 .AND. j - 1 <= p ) THEN   ! J(j-1,j) = 1
       row( k ) = m + j - 1 ; val( k ) = one ; k = k + 1
     END IF
     IF ( j <= p ) THEN                        ! J(j,j) = 1
       row( k ) = m + j ; val( k ) = one ; k = k + 1
     END IF
   END DO
   DO j = m + 1, n
     ptr( j ) = k
     row( k ) = j ; val( k ) = zero ; k = k + 1
   END DO
   ptr( n + 1 ) = k
   END SUBROUTINE kkt

!  run analyse/factor/solve with given controls and check flags and accuracy.
!  If expected_flag_analyse/factor are given, the corresponding phase is
!  expected to return exactly that flag (and later phases are skipped if it
!  is negative); otherwise any non-negative flag is accepted. The solve is
!  checked for 1 and for 3 right-hand sides (the latter with ldx > n)

   SUBROUTINE full_solve( label, n, ptr, row, val, control, posdef, check,     &
                          order, scale, etol, expected_flag_factor,            &
                          inform_out, finite_only )
   CHARACTER( * ), INTENT( IN ) :: label
   INTEGER( ip_ ), INTENT( IN ) :: n
   INTEGER( i8_ ), INTENT( IN ) :: ptr( : )
   INTEGER( ip_ ), INTENT( IN ) :: row( : )
   REAL( rp_ ), INTENT( IN ) :: val( : )
   TYPE( SLBLT_control_type ), INTENT( IN ) :: control
   LOGICAL, INTENT( IN ) :: posdef, check
   INTEGER( ip_ ), OPTIONAL, INTENT( IN ) :: order( : )
   REAL( rp_ ), OPTIONAL, INTENT( INOUT ) :: scale( : )
   REAL( rp_ ), OPTIONAL, INTENT( IN ) :: etol
   INTEGER( ip_ ), OPTIONAL, INTENT( IN ) :: expected_flag_factor
   TYPE( SLBLT_inform_type ), OPTIONAL, INTENT( OUT ) :: inform_out
   LOGICAL, OPTIONAL, INTENT( IN ) :: finite_only

   TYPE( SLBLT_akeep_type ) :: akeep
   TYPE( SLBLT_fkeep_type ) :: fkeep
   TYPE( SLBLT_inform_type ) :: inform
   INTEGER( ip_ ) :: flag, j, ldx
   INTEGER( ip_ ), ALLOCATABLE :: ord( : )
   REAL( rp_ ), ALLOCATABLE :: xs( : ), b( : ), x( : ), xm( :, : ), bm( :, : )
   REAL( rp_ ) :: be, bem, t
   LOGICAL :: ok
   CHARACTER( LEN = 60 ) :: buf

   t = tol ; IF ( PRESENT( etol ) ) t = etol
   ALLOCATE( xs( n ), b( n ), x( n ) )
   CALL make_solution( n, xs )
   CALL symv( n, ptr, row, val, xs, b )

!  analyse

   IF ( PRESENT( order ) ) THEN
     ALLOCATE( ord( n ) ) ; ord = order( 1 : n )
     CALL SLBLT_analyse( check, n, ptr, row, akeep, control, inform,           &
                         val = val, order = ord )
   ELSE
     CALL SLBLT_analyse( check, n, ptr, row, akeep, control, inform,           &
                         val = val )
   END IF
   IF ( PRESENT( inform_out ) ) inform_out = inform
   IF ( inform%status == GALAHAD_unavailable_option ) THEN
     CALL report( .TRUE., label // ' (METIS unavailable, skipped)' )
     GO TO 900
   END IF
   IF ( inform%status < 0 ) THEN
     WRITE( buf, "( ' (analyse flag ', I0, ')' )" ) inform%status
     CALL report( .FALSE., label // TRIM( buf ) )
     GO TO 900
   END IF

!  factorize

   IF ( PRESENT( scale ) ) THEN
     CALL SLBLT_factor( posdef, val, akeep, fkeep, control, inform,            &
                        scale = scale, ptr = ptr, row = row )
   ELSE
     CALL SLBLT_factor( posdef, val, akeep, fkeep, control, inform,            &
                        ptr = ptr, row = row )
   END IF
   IF ( PRESENT( inform_out ) ) inform_out = inform
   IF ( PRESENT( expected_flag_factor ) ) THEN
     IF ( inform%status /= expected_flag_factor ) THEN
       WRITE( buf, "( ' (factor flag ', I0, ', expected ', I0, ')' )" )        &
         inform%status, expected_flag_factor
       CALL report( .FALSE., label // TRIM( buf ) )
       GO TO 900
     END IF
     IF ( expected_flag_factor < 0 ) THEN
       CALL report( .TRUE., label )
       GO TO 900
     END IF
   ELSE IF ( inform%status < 0 ) THEN
     WRITE( buf, "( ' (factor flag ', I0, ')' )" ) inform%status
     CALL report( .FALSE., label // TRIM( buf ) )
     GO TO 900
   END IF

!  solve, one rhs

   x = b
   CALL SLBLT_solve( x, akeep, fkeep, control, inform )
   IF ( inform%status < 0 ) THEN
     WRITE( buf, "( ' (solve flag ', I0, ')' )" ) inform%status
     CALL report( .FALSE., label // TRIM( buf ) )
     GO TO 900
   END IF
   be = backward_error( n, ptr, row, val, x, b )

!  solve, three rhs (b, 2b, -b) with ldx = n + 2

   ldx = n + 2
   ALLOCATE( xm( ldx, 3 ), bm( ldx, 3 ) )
   bm = zero
   bm( 1 : n, 1 ) = b ; bm( 1 : n, 2 ) = 2.0_rp_ * b ; bm( 1 : n, 3 ) = - b
   xm = bm
   CALL SLBLT_solve( 3_ip_, xm, ldx, akeep, fkeep, control, inform )
   bem = zero
   IF ( inform%status >= 0 ) THEN
     DO j = 1, 3
       bem = MAX( bem, backward_error( n, ptr, row, val, xm( 1 : n, j ),       &
                                       bm( 1 : n, j ) ) )
     END DO
   ELSE
     bem = HUGE( one )
   END IF
   ok = be <= t .AND. bem <= t
   IF ( PRESENT( finite_only ) ) THEN
     IF ( finite_only ) ok = ALL( ABS( x ) <= HUGE( one ) ) .AND.              &
                             ALL( ABS( xm( 1 : n, : ) ) <= HUGE( one ) )
   END IF
   IF ( ok ) THEN
     CALL report( .TRUE., label )
   ELSE
     WRITE( buf, "( ' (backward error ', ES9.2, ', ', ES9.2, ')' )" ) be, bem
     CALL report( .FALSE., label // TRIM( buf ) )
   END IF

900 CONTINUE
   CALL SLBLT_free( akeep, fkeep, flag )
   END SUBROUTINE full_solve

!  =========================================================================
!  invalid arguments and call sequence
!  =========================================================================

   SUBROUTINE case_n_negative( )
   TYPE( SLBLT_akeep_type ) :: akeep
   TYPE( SLBLT_fkeep_type ) :: fkeep
   TYPE( SLBLT_control_type ) :: control
   TYPE( SLBLT_inform_type ) :: inform
   INTEGER( i8_ ) :: ptr( 1 ) = (/ 1 /)
   INTEGER( ip_ ) :: row( 1 ) = (/ 1 /), flag
   REAL( rp_ ) :: val( 1 ) = (/ one /), x( 1 )
   CALL quiet( control )
   CALL SLBLT_analyse( .TRUE., - 1_ip_, ptr, row, akeep, control, inform )
   CALL report_flag( inform%status, GALAHAD_error_restrictions,                &
                     'analyse n = -1' )
   CALL SLBLT_analyse( .FALSE., - HUGE( 1_ip_ ), ptr, row, akeep, control,     &
                       inform )
   CALL report_flag( inform%status, GALAHAD_error_restrictions,                &
                     'analyse n = -HUGE' )
   CALL SLBLT_analyse_coord( - 5_ip_, 1_long_, row, row, akeep, control,       &
                             inform )
   CALL report_flag( inform%status, GALAHAD_error_restrictions,                &
                     'analyse_coord n = -5' )

!  factor and solve must refuse to work after a failed analyse

   CALL SLBLT_factor( .FALSE., val, akeep, fkeep, control, inform )
   CALL report_flag( inform%status, GALAHAD_error_call_order,                  &
                     'factor after failed analyse' )
   x = one
   CALL SLBLT_solve( x, akeep, fkeep, control, inform )
   CALL report( inform%status < 0, 'solve after failed analyse' )
   CALL SLBLT_free( akeep, fkeep, flag )
   END SUBROUTINE case_n_negative

   SUBROUTINE case_n_zero( )
   TYPE( SLBLT_akeep_type ) :: akeep
   TYPE( SLBLT_fkeep_type ) :: fkeep
   TYPE( SLBLT_control_type ) :: control
   TYPE( SLBLT_inform_type ) :: inform
   INTEGER( i8_ ) :: ptr( 1 ) = (/ 1 /)
   INTEGER( ip_ ) :: row( 1 ) = (/ 1 /), flag
   REAL( rp_ ) :: val( 1 ) = (/ one /), x( 1 ), x2( 1, 2 )
   CALL quiet( control )
   CALL SLBLT_analyse( .TRUE., 0_ip_, ptr, row, akeep, control, inform )
   CALL report_flag( inform%status, GALAHAD_ok, 'analyse n = 0 (check)' )
   CALL SLBLT_factor( .FALSE., val, akeep, fkeep, control, inform )
   CALL report_flag( inform%status, GALAHAD_ok, 'factor n = 0 indefinite' )
   CALL report( inform%matrix_rank == 0, 'factor n = 0 gives rank 0' )
   x = 42.0_rp_
   CALL SLBLT_solve( x, akeep, fkeep, control, inform )
   CALL report( inform%status == GALAHAD_ok .AND. x( 1 ) == 42.0_rp_,          &
                'solve n = 0 leaves x untouched' )
   x2 = 7.0_rp_
   CALL SLBLT_solve( 2_ip_, x2, 1_ip_, akeep, fkeep, control, inform )
   CALL report_flag( inform%status, GALAHAD_ok, 'solve n = 0, nrhs = 2' )
   CALL SLBLT_factor( .TRUE., val, akeep, fkeep, control, inform )
   CALL report_flag( inform%status, GALAHAD_ok, 'factor n = 0 posdef' )
   CALL SLBLT_free( akeep, fkeep, flag )
   CALL report_flag( flag, 0_ip_, 'free after n = 0' )

!  coordinate analyse with n = 0 and ne = 0

   CALL SLBLT_analyse_coord( 0_ip_, 0_long_, row, row, akeep, control, inform )
   CALL report_flag( inform%status, GALAHAD_ok, 'analyse_coord n = 0, ne = 0' )
   CALL SLBLT_free( akeep, fkeep, flag )
   END SUBROUTINE case_n_zero

   SUBROUTINE case_bad_ordering_value( )
   TYPE( SLBLT_akeep_type ) :: akeep
   TYPE( SLBLT_fkeep_type ) :: fkeep
   TYPE( SLBLT_control_type ) :: control
   TYPE( SLBLT_inform_type ) :: inform
   INTEGER( i8_ ), ALLOCATABLE :: ptr( : )
   INTEGER( ip_ ), ALLOCATABLE :: row( : )
   REAL( rp_ ), ALLOCATABLE :: val( : )
   INTEGER( ip_ ) :: flag
   CALL tridiag( 5_ip_, 4.0_rp_, one, .FALSE., ptr, row, val )
   CALL quiet( control )
   control%ordering = - 1
   CALL SLBLT_analyse( .TRUE., 5_ip_, ptr, row, akeep, control, inform )
   CALL report_flag( inform%status, GALAHAD_error_permutation, 'ordering = -1' )
   control%ordering = 4
   CALL SLBLT_analyse( .TRUE., 5_ip_, ptr, row, akeep, control, inform )
   CALL report_flag( inform%status, GALAHAD_error_permutation, 'ordering = 4' )
   control%ordering = HUGE( 1_ip_ )
   CALL SLBLT_analyse( .TRUE., 5_ip_, ptr, row, akeep, control, inform )
   CALL report_flag( inform%status, GALAHAD_error_permutation,                 &
                     'ordering = HUGE' )
   CALL SLBLT_free( akeep, fkeep, flag )
   END SUBROUTINE case_bad_ordering_value

   SUBROUTINE case_bad_user_order( )
   TYPE( SLBLT_akeep_type ) :: akeep
   TYPE( SLBLT_fkeep_type ) :: fkeep
   TYPE( SLBLT_control_type ) :: control
   TYPE( SLBLT_inform_type ) :: inform
   INTEGER( i8_ ), ALLOCATABLE :: ptr( : )
   INTEGER( ip_ ), ALLOCATABLE :: row( : )
   REAL( rp_ ), ALLOCATABLE :: val( : )
   INTEGER( ip_ ) :: order( 5 ), short( 3 ), flag
   CALL tridiag( 5_ip_, 4.0_rp_, one, .FALSE., ptr, row, val )
   CALL quiet( control )
   control%ordering = 0
   CALL SLBLT_analyse( .TRUE., 5_ip_, ptr, row, akeep, control, inform )
   CALL report_flag( inform%status, GALAHAD_error_permutation,                 &
                     'ordering = 0, no order' )
   order = (/ 1, 2, 2, 4, 5 /)
   CALL SLBLT_analyse( .TRUE., 5_ip_, ptr, row, akeep, control, inform,        &
                       order = order )
   CALL report_flag( inform%status, GALAHAD_error_permutation,                 &
                     'order with duplicate' )
   order = (/ 1, 2, 3, 4, 6 /)
   CALL SLBLT_analyse( .TRUE., 5_ip_, ptr, row, akeep, control, inform,        &
                       order = order )
   CALL report_flag( inform%status, GALAHAD_error_permutation,                 &
                     'order entry > n' )
   order = (/ 0, 2, 3, 4, 5 /)
   CALL SLBLT_analyse( .TRUE., 5_ip_, ptr, row, akeep, control, inform,        &
                       order = order )
   CALL report_flag( inform%status, GALAHAD_error_permutation,                 &
                     'order entry = 0' )
   short = (/ 1, 2, 3 /)
   CALL SLBLT_analyse( .TRUE., 5_ip_, ptr, row, akeep, control, inform,        &
                       order = short )
   CALL report_flag( inform%status, GALAHAD_error_permutation,                 &
                     'order shorter than n' )

!  negative entries are allowed (their absolute values are used)

   order = (/ - 5, 4, - 3, 2, - 1 /)
   CALL SLBLT_free( akeep, fkeep, flag )
   CALL full_solve( 'order with negative entries accepted', 5_ip_, ptr, row,   &
                    val, control, .FALSE., .TRUE., order = order )
   END SUBROUTINE case_bad_user_order

   SUBROUTINE case_ordering2_no_val( )
   TYPE( SLBLT_akeep_type ) :: akeep
   TYPE( SLBLT_fkeep_type ) :: fkeep
   TYPE( SLBLT_control_type ) :: control
   TYPE( SLBLT_inform_type ) :: inform
   INTEGER( i8_ ), ALLOCATABLE :: ptr( : )
   INTEGER( ip_ ), ALLOCATABLE :: row( : )
   REAL( rp_ ), ALLOCATABLE :: val( : )
   INTEGER( ip_ ) :: flag
   CALL tridiag( 5_ip_, 4.0_rp_, one, .FALSE., ptr, row, val )
   CALL quiet( control )
   control%ordering = 2
   CALL SLBLT_analyse( .TRUE., 5_ip_, ptr, row, akeep, control, inform )
   CALL report_flag( inform%status, GALAHAD_error_optional,                    &
                     'ordering = 2 without val' )
   CALL SLBLT_free( akeep, fkeep, flag )
   END SUBROUTINE case_ordering2_no_val

   SUBROUTINE case_bad_ptr( )
   TYPE( SLBLT_akeep_type ) :: akeep
   TYPE( SLBLT_fkeep_type ) :: fkeep
   TYPE( SLBLT_control_type ) :: control
   TYPE( SLBLT_inform_type ) :: inform
   INTEGER( i8_ ) :: ptr( 4 )
   INTEGER( ip_ ) :: row( 3 ) = (/ 1, 2, 3 /), flag
   CALL quiet( control )
   ptr = (/ 1_i8_, 3_i8_, 2_i8_, 4_i8_ /)      ! decreasing
   CALL SLBLT_analyse( .TRUE., 3_ip_, ptr, row, akeep, control, inform )
   CALL report_flag( inform%status, GALAHAD_error_restrictions,                &
                     'decreasing ptr' )
   ptr = (/ 0_i8_, 1_i8_, 2_i8_, 3_i8_ /)      ! ptr(1) /= 1
   CALL SLBLT_analyse( .TRUE., 3_ip_, ptr, row, akeep, control, inform )
   CALL report_flag( inform%status, GALAHAD_error_restrictions, 'ptr(1) = 0' )
   CALL SLBLT_free( akeep, fkeep, flag )
   END SUBROUTINE case_bad_ptr

   SUBROUTINE case_oor_and_dup( )
   TYPE( SLBLT_akeep_type ) :: akeep
   TYPE( SLBLT_fkeep_type ) :: fkeep
   TYPE( SLBLT_control_type ) :: control
   TYPE( SLBLT_inform_type ) :: inform
   INTEGER( i8_ ) :: ptr( 4 )
   INTEGER( ip_ ) :: row( 7 ), flag
   REAL( rp_ ) :: val( 7 ), x( 3 ), b( 3 ), xs( 3 )
   INTEGER( i8_ ) :: ptrc( 4 )
   INTEGER( ip_ ) :: rowc( 5 )
   REAL( rp_ ) :: valc( 5 )
   CALL quiet( control )

!  A = [4 1 0; 1 4 1; 0 1 4]; clean form for residual checks

   ptrc = (/ 1_i8_, 3_i8_, 5_i8_, 6_i8_ /)
   rowc = (/ 1, 2, 2, 3, 3 /)
   valc = (/ 4.0_rp_, one, 4.0_rp_, one, 4.0_rp_ /)
   xs = (/ one, - 2.0_rp_, 3.0_rp_ /)
   CALL symv( 3_ip_, ptrc, rowc, valc, xs, b )

!  out-of-range rows (0 and 99) are ignored with a warning

   ptr = (/ 1_i8_, 4_i8_, 6_i8_, 8_i8_ /)
   row = (/ 1, 2, 99, 2, 3, 3, 0 /)
   val = (/ 4.0_rp_, one, 1.0E+3_rp_, 4.0_rp_, one, 4.0_rp_, 5.0_rp_ /)
   CALL SLBLT_analyse( .TRUE., 3_ip_, ptr, row, akeep, control, inform )
   CALL report_flag( inform%status, SLBLT_WARNING_IDX_OOR,                     &
                     'out-of-range rows: warning' )
   CALL report( inform%matrix_outrange == 2, 'out-of-range rows counted' )
   CALL SLBLT_factor( .FALSE., val, akeep, fkeep, control, inform )
   x = b
   CALL SLBLT_solve( x, akeep, fkeep, control, inform )
   CALL report( inform%status >= 0 .AND.                                       &
                backward_error( 3_ip_, ptrc, rowc, valc, x, b ) <= tol,        &
                'out-of-range rows: entries ignored in solve' )

!  duplicates (entry (2,1) split into 0.25 + 0.75) are summed with a warning

   ptr = (/ 1_i8_, 4_i8_, 6_i8_, 7_i8_ /)
   row = (/ 1, 2, 2, 2, 3, 3, 0 /)
   val = (/ 4.0_rp_, 0.25_rp_, 0.75_rp_, 4.0_rp_, one, 4.0_rp_, zero /)
   CALL SLBLT_analyse( .TRUE., 3_ip_, ptr, row, akeep, control, inform )
   CALL report_flag( inform%status, SLBLT_WARNING_DUP_IDX,                     &
                     'duplicates: warning' )
   CALL report( inform%matrix_dup == 1, 'duplicates counted' )
   CALL SLBLT_factor( .FALSE., val, akeep, fkeep, control, inform )
   x = b
   CALL SLBLT_solve( x, akeep, fkeep, control, inform )
   CALL report( inform%status >= 0 .AND.                                       &
                backward_error( 3_ip_, ptrc, rowc, valc, x, b ) <= tol,        &
                'duplicates: summed in solve' )

!  both duplicates and out-of-range entries

   ptr = (/ 1_i8_, 4_i8_, 7_i8_, 8_i8_ /)
   row = (/ 1, 2, 2, 2, 3, - 4, 3 /)
   val = (/ 4.0_rp_, 0.5_rp_, 0.5_rp_, 4.0_rp_, one, 9.0_rp_, 4.0_rp_ /)
   CALL SLBLT_analyse( .TRUE., 3_ip_, ptr, row, akeep, control, inform )
   CALL report_flag( inform%status, SLBLT_WARNING_DUP_AND_OOR,                 &
                     'duplicates and out-of-range: warning' )
   CALL SLBLT_factor( .FALSE., val, akeep, fkeep, control, inform )
   x = b
   CALL SLBLT_solve( x, akeep, fkeep, control, inform )
   CALL report( inform%status >= 0 .AND.                                       &
                backward_error( 3_ip_, ptrc, rowc, valc, x, b ) <= tol,        &
                'duplicates and out-of-range: solve' )
   CALL SLBLT_free( akeep, fkeep, flag )
   END SUBROUTINE case_oor_and_dup

   SUBROUTINE case_all_oor( )
   TYPE( SLBLT_akeep_type ) :: akeep
   TYPE( SLBLT_fkeep_type ) :: fkeep
   TYPE( SLBLT_control_type ) :: control
   TYPE( SLBLT_inform_type ) :: inform
   INTEGER( i8_ ) :: ptr( 3 ) = (/ 1_i8_, 2_i8_, 3_i8_ /)
   INTEGER( ip_ ) :: row( 2 ) = (/ 7, - 1 /), flag
   CALL quiet( control )
   CALL SLBLT_analyse( .TRUE., 2_ip_, ptr, row, akeep, control, inform )
   CALL report_flag( inform%status, GALAHAD_error_restrictions,                &
                     'all entries out of range' )
   CALL SLBLT_free( akeep, fkeep, flag )
   END SUBROUTINE case_all_oor

   SUBROUTINE case_call_sequence( )
   TYPE( SLBLT_akeep_type ) :: akeep
   TYPE( SLBLT_fkeep_type ) :: fkeep
   TYPE( SLBLT_control_type ) :: control
   TYPE( SLBLT_inform_type ) :: inform
   INTEGER( i8_ ), ALLOCATABLE :: ptr( : )
   INTEGER( ip_ ), ALLOCATABLE :: row( : )
   REAL( rp_ ), ALLOCATABLE :: val( : )
   REAL( rp_ ) :: x( 5 ), d( 2, 5 )
   INTEGER( ip_ ) :: piv( 5 ), flag
   CALL tridiag( 5_ip_, 4.0_rp_, one, .FALSE., ptr, row, val )
   CALL quiet( control )
   CALL SLBLT_factor( .FALSE., val, akeep, fkeep, control, inform )
   CALL report_flag( inform%status, GALAHAD_error_call_order,                  &
                     'factor before analyse' )
   CALL SLBLT_analyse( .TRUE., 5_ip_, ptr, row, akeep, control, inform )
   x = one
   CALL SLBLT_solve( x, akeep, fkeep, control, inform )
   CALL report_flag( inform%status, GALAHAD_error_call_order,                  &
                     'solve before factor' )
   CALL SLBLT_enquire_indef( akeep, fkeep, control, inform, piv_order = piv,   &
                             d = d )
   CALL report_flag( inform%status, GALAHAD_error_call_order,                  &
                     'enquire_indef before factor' )
   CALL SLBLT_enquire_posdef( akeep, fkeep, control, inform, d( 1, : ) )
   CALL report_flag( inform%status, GALAHAD_error_call_order,                  &
                     'enquire_posdef before factor' )
   d = one
   CALL SLBLT_alter( d, akeep, fkeep, control, inform )
   CALL report_flag( inform%status, GALAHAD_error_call_order,                  &
                     'alter before factor' )

!  free twice must be harmless

   CALL SLBLT_free( akeep, fkeep, flag )
   CALL SLBLT_free( akeep, fkeep, flag )
   CALL report_flag( flag, 0_ip_, 'double free' )
   END SUBROUTINE case_call_sequence

   SUBROUTINE case_nocheck_needs_ptr_row( )
   TYPE( SLBLT_akeep_type ) :: akeep
   TYPE( SLBLT_fkeep_type ) :: fkeep
   TYPE( SLBLT_control_type ) :: control
   TYPE( SLBLT_inform_type ) :: inform
   INTEGER( i8_ ), ALLOCATABLE :: ptr( : )
   INTEGER( ip_ ), ALLOCATABLE :: row( : )
   REAL( rp_ ), ALLOCATABLE :: val( : )
   INTEGER( ip_ ) :: flag
   CALL tridiag( 5_ip_, 4.0_rp_, one, .FALSE., ptr, row, val )
   CALL quiet( control )
   CALL SLBLT_analyse( .FALSE., 5_ip_, ptr, row, akeep, control, inform )
   CALL SLBLT_factor( .FALSE., val, akeep, fkeep, control, inform )
   CALL report_flag( inform%status, GALAHAD_error_optional,                    &
                     'check = .false. and factor without ptr/row' )
   CALL SLBLT_factor( .FALSE., val, akeep, fkeep, control, inform, ptr = ptr )
   CALL report_flag( inform%status, GALAHAD_error_optional,                    &
                     'check = .false. and factor without row' )
   CALL SLBLT_free( akeep, fkeep, flag )
   END SUBROUTINE case_nocheck_needs_ptr_row

   SUBROUTINE case_solve_args( )
   TYPE( SLBLT_akeep_type ) :: akeep
   TYPE( SLBLT_fkeep_type ) :: fkeep
   TYPE( SLBLT_control_type ) :: control
   TYPE( SLBLT_inform_type ) :: inform
   INTEGER( i8_ ), ALLOCATABLE :: ptr( : )
   INTEGER( ip_ ), ALLOCATABLE :: row( : )
   REAL( rp_ ), ALLOCATABLE :: val( : )
   REAL( rp_ ) :: x( 5 ), x4( 4 ), xm( 5, 2 ), b( 5 ), xs( 5 )
   INTEGER( ip_ ) :: flag, job
   CHARACTER( LEN = 40 ) :: lab
   CALL tridiag( 5_ip_, 4.0_rp_, one, .TRUE., ptr, row, val )
   CALL quiet( control )
   CALL SLBLT_analyse( .TRUE., 5_ip_, ptr, row, akeep, control, inform )
   CALL SLBLT_factor( .FALSE., val, akeep, fkeep, control, inform )
   CALL report_flag( inform%status, GALAHAD_ok, 'indefinite tridiag factor' )
   x = one
   CALL SLBLT_solve( x, akeep, fkeep, control, inform, job = 0_ip_ )
   CALL report_flag( inform%status, GALAHAD_error_restrictions,                &
                     'solve job = 0' )
   CALL SLBLT_solve( x, akeep, fkeep, control, inform, job = 5_ip_ )
   CALL report_flag( inform%status, GALAHAD_error_restrictions,                &
                     'solve job = 5' )
   CALL SLBLT_solve( x, akeep, fkeep, control, inform, job = - HUGE( 1_ip_ ) )
   CALL report_flag( inform%status, GALAHAD_error_restrictions,                &
                     'solve job = -HUGE' )
   x4 = one
   CALL SLBLT_solve( x4, akeep, fkeep, control, inform )
   CALL report_flag( inform%status, GALAHAD_error_restrictions,                &
                     'solve with size(x) < n' )
   CALL SLBLT_solve( 0_ip_, xm, 5_ip_, akeep, fkeep, control, inform )
   CALL report_flag( inform%status, GALAHAD_error_restrictions,                &
                     'solve nrhs = 0' )
   CALL SLBLT_solve( - 1_ip_, xm, 5_ip_, akeep, fkeep, control, inform )
   CALL report_flag( inform%status, GALAHAD_error_restrictions,                &
                     'solve nrhs = -1' )
   CALL SLBLT_solve( 1_ip_, xm, 4_ip_, akeep, fkeep, control, inform )
   CALL report_flag( inform%status, GALAHAD_error_restrictions,                &
                     'solve ldx = n - 1' )

!  partial solves: 1 then 2 then 3, and 1 then 4, must equal a full solve

   CALL make_solution( 5_ip_, xs )
   CALL symv( 5_ip_, ptr, row, val, xs, b )
   x = b
   DO job = 1, 3
     CALL SLBLT_solve( x, akeep, fkeep, control, inform, job = job )
   END DO
   CALL report( inform%status == 0 .AND.                                       &
                backward_error( 5_ip_, ptr, row, val, x, b ) <= tol,           &
                'partial solves job = 1, 2, 3' )
   x = b
   CALL SLBLT_solve( x, akeep, fkeep, control, inform, job = 1_ip_ )
   CALL SLBLT_solve( x, akeep, fkeep, control, inform, job = 4_ip_ )
   CALL report( inform%status == 0 .AND.                                       &
                backward_error( 5_ip_, ptr, row, val, x, b ) <= tol,           &
                'partial solves job = 1, 4' )

!  posdef factor: diagonal jobs 2 and 4 are not allowed

   CALL tridiag( 5_ip_, 4.0_rp_, - one, .FALSE., ptr, row, val )
   CALL SLBLT_analyse( .TRUE., 5_ip_, ptr, row, akeep, control, inform )
   CALL SLBLT_factor( .TRUE., val, akeep, fkeep, control, inform )
   DO job = 2, 4, 2
     x = one
     CALL SLBLT_solve( x, akeep, fkeep, control, inform, job = job )
     WRITE( lab, "( 'posdef solve job = ', I0, ' rejected' )" ) job
     CALL report_flag( inform%status, GALAHAD_error_restrictions, TRIM( lab ) )
   END DO
   CALL make_solution( 5_ip_, xs )
   CALL symv( 5_ip_, ptr, row, val, xs, b )
   x = b
   CALL SLBLT_solve( x, akeep, fkeep, control, inform, job = 1_ip_ )
   CALL SLBLT_solve( x, akeep, fkeep, control, inform, job = 3_ip_ )
   CALL report( inform%status == 0 .AND.                                       &
                backward_error( 5_ip_, ptr, row, val, x, b ) <= tol,           &
                'posdef partial solves job = 1, 3' )
   CALL SLBLT_free( akeep, fkeep, flag )
   END SUBROUTINE case_solve_args

!  partial solves with a positive-definite factor A = L L^T: job = 1 must
!  apply L^{-1} on its own, which is checked through the identity
!  || L^{-1} b ||^2 = b^T A^{-1} b (also valid with scaling, since then
!  S A S = L L^T), and job = 1 then job = 3 must solve A x = b. Checked for
!  3 right-hand sides, with and without scaling, and with the tree in one
!  or several subtrees

   SUBROUTINE case_posdef_partial_solves( )
   INTEGER( ip_ ), PARAMETER :: n = 500, nrhs = 3
   INTEGER( ip_ ), PARAMETER :: scalings( 3 ) = (/ 0, 1, 4 /)
   REAL, PARAMETER :: imbalance( 2 ) = (/ 1.2, 1.0 /)
   TYPE( SLBLT_akeep_type ) :: akeep
   TYPE( SLBLT_fkeep_type ) :: fkeep
   TYPE( SLBLT_control_type ) :: control
   TYPE( SLBLT_inform_type ) :: inform
   INTEGER( i8_ ), ALLOCATABLE :: ptr( : )
   INTEGER( ip_ ), ALLOCATABLE :: row( : )
   REAL( rp_ ), ALLOCATABLE :: val( : )
   REAL( rp_ ) :: xs( n ), b( n, nrhs ), x( n, nrhs ), y( n, nrhs )
   REAL( rp_ ) :: yy, bx, be
   INTEGER( ip_ ) :: flag, is, ii, r
   LOGICAL :: ok
   CHARACTER( LEN = 60 ) :: lab
   CALL quiet( control )
   CALL tridiag( n, 4.0_rp_, - one, .FALSE., ptr, row, val )
   CALL make_solution( n, xs )
   DO r = 1, nrhs
     CALL symv( n, ptr, row, val, xs * REAL( r, rp_ ), b( :, r ) )
   END DO
   control%nemin = 128
   DO ii = 1, 2
     control%max_load_inbalance = imbalance( ii )
     DO is = 1, 3
       control%scaling = scalings( is )
       WRITE( lab, "( 'posdef partial solves, scaling = ', I0, ', ', A )" )    &
         scalings( is ), TRIM( MERGE( 'one subtree', 'split tree ', ii == 1 ) )
       CALL SLBLT_analyse( .TRUE., n, ptr, row, akeep, control, inform )
       IF ( ii == 2 .AND. is == 1 )                                            &
         CALL report( inform%nparts > 1, TRIM( lab ) // ': tree is split' )
       CALL SLBLT_factor( .TRUE., val, akeep, fkeep, control, inform )
       ok = inform%status == 0

!  full solve, and job = 1 alone

       x = b
       CALL SLBLT_solve( nrhs, x, n, akeep, fkeep, control, inform )
       ok = ok .AND. inform%status == 0
       y = b
       CALL SLBLT_solve( nrhs, y, n, akeep, fkeep, control, inform,            &
                         job = 1_ip_ )
       ok = ok .AND. inform%status == 0
       DO r = 1, nrhs
         yy = DOT_PRODUCT( y( :, r ), y( :, r ) )
         bx = DOT_PRODUCT( b( :, r ), x( :, r ) )
         ok = ok .AND. ABS( yy - bx ) <= tol * bx
       END DO
       CALL report( ok, TRIM( lab ) // ': job = 1' )

!  job = 3 applied to the result of job = 1

       CALL SLBLT_solve( nrhs, y, n, akeep, fkeep, control, inform,            &
                         job = 3_ip_ )
       ok = inform%status == 0
       DO r = 1, nrhs
         be = backward_error( n, ptr, row, val, y( :, r ), b( :, r ) )
         ok = ok .AND. be <= tol
       END DO
       CALL report( ok, TRIM( lab ) // ': job = 1, 3' )
       CALL SLBLT_free( akeep, fkeep, flag )
     END DO
   END DO
   END SUBROUTINE case_posdef_partial_solves

   SUBROUTINE case_enquire_mismatch( )
   TYPE( SLBLT_akeep_type ) :: akeep
   TYPE( SLBLT_fkeep_type ) :: fkeep
   TYPE( SLBLT_control_type ) :: control
   TYPE( SLBLT_inform_type ) :: inform
   INTEGER( i8_ ), ALLOCATABLE :: ptr( : )
   INTEGER( ip_ ), ALLOCATABLE :: row( : )
   REAL( rp_ ), ALLOCATABLE :: val( : )
   REAL( rp_ ) :: d( 2, 5 ), dp( 5 ), x( 5 ), b( 5 ), xs( 5 )
   INTEGER( ip_ ) :: piv( 5 ), flag
   CALL tridiag( 5_ip_, 4.0_rp_, - one, .FALSE., ptr, row, val )
   CALL quiet( control )

!  posdef factorization: enquire_indef and alter must be rejected

   CALL SLBLT_analyse( .TRUE., 5_ip_, ptr, row, akeep, control, inform )
   CALL SLBLT_factor( .TRUE., val, akeep, fkeep, control, inform )
   CALL SLBLT_enquire_indef( akeep, fkeep, control, inform, piv_order = piv,   &
                             d = d )
   CALL report_flag( inform%status, GALAHAD_error_factorization_type,          &
                     'enquire_indef after posdef factor' )
   d = one
   CALL SLBLT_alter( d, akeep, fkeep, control, inform )
   CALL report_flag( inform%status, GALAHAD_error_factorization_type,          &
                     'alter after posdef factor' )
   CALL SLBLT_enquire_posdef( akeep, fkeep, control, inform, dp )
   CALL report( inform%status == 0 .AND. ALL( dp > zero ),                     &
                'enquire_posdef gives positive diagonal' )

!  indefinite factorization: enquire_posdef must be rejected

   CALL SLBLT_factor( .FALSE., val, akeep, fkeep, control, inform )
   CALL SLBLT_enquire_posdef( akeep, fkeep, control, inform, dp )
   CALL report_flag( inform%status, GALAHAD_error_factorization_type,          &
                     'enquire_posdef after indefinite factor' )

!  enquire then alter with the same D must leave the solution unchanged

   CALL SLBLT_enquire_indef( akeep, fkeep, control, inform, piv_order = piv,   &
                             d = d )
   CALL report( inform%status == 0, 'enquire_indef after indefinite factor' )
   CALL SLBLT_alter( d, akeep, fkeep, control, inform )
   CALL make_solution( 5_ip_, xs )
   CALL symv( 5_ip_, ptr, row, val, xs, b )
   x = b
   CALL SLBLT_solve( x, akeep, fkeep, control, inform )
   CALL report( inform%status == 0 .AND.                                       &
                backward_error( 5_ip_, ptr, row, val, x, b ) <= tol,           &
                'alter with unchanged D keeps solution' )
   CALL SLBLT_free( akeep, fkeep, flag )
   END SUBROUTINE case_enquire_mismatch

   SUBROUTINE case_no_saved_scaling( )
   TYPE( SLBLT_control_type ) :: control
   INTEGER( i8_ ), ALLOCATABLE :: ptr( : )
   INTEGER( ip_ ), ALLOCATABLE :: row( : )
   REAL( rp_ ), ALLOCATABLE :: val( : )
   CALL tridiag( 6_ip_, 4.0_rp_, one, .TRUE., ptr, row, val )
   CALL quiet( control )
   control%scaling = 3                       ! needs ordering = 2
   control%ordering = 1
   CALL full_solve( 'scaling = 3 without matching ordering', 6_ip_, ptr, row,  &
                    val, control, .FALSE., .TRUE.,                             &
                    expected_flag_factor = GALAHAD_error_bad_scaling )

!  ordering = 2 with scaling /= 3 raises a warning but still solves

   control%ordering = 2
   control%scaling = 0
   CALL full_solve( 'ordering = 2 with scaling = 0 (warning 8)', 6_ip_, ptr,   &
                    row, val, control, .FALSE., .TRUE.,                        &
                    expected_flag_factor = SLBLT_WARNING_MATCH_ORD_NO_SCALE )
   END SUBROUTINE case_no_saved_scaling

!  =========================================================================
!  extreme matrices
!  =========================================================================

   SUBROUTINE case_n_one( )
   TYPE( SLBLT_akeep_type ) :: akeep
   TYPE( SLBLT_fkeep_type ) :: fkeep
   TYPE( SLBLT_control_type ) :: control
   TYPE( SLBLT_inform_type ) :: inform
   INTEGER( i8_ ) :: ptr( 2 ) = (/ 1_i8_, 2_i8_ /)
   INTEGER( ip_ ) :: row( 1 ) = (/ 1 /), flag
   REAL( rp_ ) :: val( 1 ), x( 1 ), d( 2, 1 )
   INTEGER( ip_ ) :: ord1( 1 )
   CALL quiet( control )
   control%ordering = 0
   val = - 3.0_rp_
   CALL full_solve( 'n = 1, negative entry, indefinite', 1_ip_, ptr, row,      &
                    val, control, .FALSE., .TRUE., order = (/ 1_ip_ /) )
   val = 2.0_rp_
   CALL full_solve( 'n = 1, positive entry, posdef', 1_ip_, ptr, row,          &
                    val, control, .TRUE., .TRUE., order = (/ 1_ip_ /) )
   val = - 3.0_rp_
   CALL full_solve( 'n = 1, negative entry, posdef rejected', 1_ip_, ptr,      &
                    row, val, control, .TRUE., .TRUE., order = (/ 1_ip_ /),    &
                    expected_flag_factor = GALAHAD_error_inertia )

!  inertia and D for n = 1

   val = - 3.0_rp_
   ord1 = 1
   CALL SLBLT_analyse( .TRUE., 1_ip_, ptr, row, akeep, control, inform,        &
                       order = ord1 )
   CALL SLBLT_factor( .FALSE., val, akeep, fkeep, control, inform )
   CALL report( inform%num_neg == 1 .AND. inform%matrix_rank == 1,             &
                'n = 1 inertia: one negative pivot' )
   CALL SLBLT_enquire_indef( akeep, fkeep, control, inform, d = d )
   CALL report( ABS( d( 1, 1 ) + one / 3.0_rp_ ) <= tol .AND.                  &
                d( 2, 1 ) == zero, 'n = 1 enquire D = 1/a' )
   x = 6.0_rp_
   CALL SLBLT_solve( x, akeep, fkeep, control, inform )
   CALL report( ABS( x( 1 ) + 2.0_rp_ ) <= tol, 'n = 1 solve x = b/a' )
   CALL SLBLT_free( akeep, fkeep, flag )
   END SUBROUTINE case_n_one

   SUBROUTINE case_singular( )
   TYPE( SLBLT_control_type ) :: control
   TYPE( SLBLT_inform_type ) :: inform
   INTEGER( i8_ ), ALLOCATABLE :: ptr( : )
   INTEGER( ip_ ), ALLOCATABLE :: row( : )
   REAL( rp_ ), ALLOCATABLE :: val( : )
   TYPE( SLBLT_akeep_type ) :: akeep
   TYPE( SLBLT_fkeep_type ) :: fkeep
   INTEGER( ip_ ) :: flag
   REAL( rp_ ) :: x( 6 ), b( 6 ), xs( 6 )

!  numerically singular: tridiag(-1,2,-1) with A(1,1) = A(n,n) = 1 is the
!  graph Laplacian of a path, which has the constant null vector

   CALL tridiag( 6_ip_, 2.0_rp_, - one, .FALSE., ptr, row, val )
   val( 1 ) = one ; val( SIZE( val ) ) = one
   CALL quiet( control )
   control%action = .TRUE.
   CALL SLBLT_analyse( .TRUE., 6_ip_, ptr, row, akeep, control, inform )
   CALL SLBLT_factor( .FALSE., val, akeep, fkeep, control, inform )
   CALL report_flag( inform%status, SLBLT_WARNING_FACT_SINGULAR,               &
                     'singular Laplacian, action = .true.' )
   CALL report( inform%matrix_rank == 5, 'singular Laplacian rank = n - 1' )
   CALL make_solution( 6_ip_, xs )
   CALL symv( 6_ip_, ptr, row, val, xs, b )
   x = b
   CALL SLBLT_solve( x, akeep, fkeep, control, inform )
   CALL report( inform%status >= 0 .AND. ALL( ABS( x ) <= HUGE( one ) ) .AND.  &
                backward_error( 6_ip_, ptr, row, val, x, b ) <= tol,           &
                'singular Laplacian, consistent rhs solved' )
   control%action = .FALSE.
   CALL SLBLT_factor( .FALSE., val, akeep, fkeep, control, inform )
   CALL report_flag( inform%status, GALAHAD_error_singular,                    &
                     'singular Laplacian, action = .false.' )
   CALL SLBLT_free( akeep, fkeep, flag )

!  all-zero matrix

   val = zero
   control%action = .TRUE.
   CALL SLBLT_analyse( .TRUE., 6_ip_, ptr, row, akeep, control, inform )
   CALL SLBLT_factor( .FALSE., val, akeep, fkeep, control, inform )
   CALL report( inform%status == SLBLT_WARNING_FACT_SINGULAR .AND.             &
                inform%matrix_rank == 0, 'zero matrix: rank 0 warning' )
   CALL SLBLT_factor( .TRUE., val, akeep, fkeep, control, inform )
   CALL report_flag( inform%status, GALAHAD_error_inertia,                     &
                     'zero matrix: posdef rejected' )
   CALL SLBLT_free( akeep, fkeep, flag )
   END SUBROUTINE case_singular

!  a structurally singular matrix with an empty row and column (no stored
!  entries at all, not even a diagonal). The empty column is a "null root"
!  of the elimination tree; these used never to be numbered, so analyse
!  produced an incomplete pivot order and later read beyond its arrays

   SUBROUTINE case_empty_column( )
   TYPE( SLBLT_control_type ) :: control
   TYPE( SLBLT_inform_type ) :: inform
   TYPE( SLBLT_akeep_type ) :: akeep
   TYPE( SLBLT_fkeep_type ) :: fkeep
   INTEGER( ip_ ), PARAMETER :: ne = 8
   INTEGER( i8_ ) :: ptr( 7 )
   INTEGER( ip_ ) :: row( ne ), flag, ord, i, j
   REAL( rp_ ) :: val( ne ), x( 6 ), b( 6 )
   CHARACTER( LEN = 40 ) :: label

!  tridiagonal blocks on variables 1-3 and 5-6; row and column 4 empty

   ptr = (/ 1_i8_, 3_i8_, 5_i8_, 6_i8_, 6_i8_, 8_i8_, 9_i8_ /)
   row = (/ 1, 2, 2, 3, 3, 5, 6, 6 /)
   val = (/ 4.0_rp_, one, 4.0_rp_, one, 4.0_rp_, 4.0_rp_, one, 4.0_rp_ /)

!  a consistent right-hand side, b = A x with x = (1,2,..,6), so b(4) = 0

   b = zero
   DO j = 1, 6
     DO i = INT( ptr( j ), ip_ ), INT( ptr( j + 1 ), ip_ ) - 1
       b( row( i ) ) = b( row( i ) ) + val( i ) * REAL( j, rp_ )
       IF ( row( i ) /= j ) b( j ) = b( j ) + val( i ) * REAL( row( i ), rp_ )
     END DO
   END DO

!  try each of SLBLT's own orderings

   CALL quiet( control )
   control%action = .TRUE.
   DO ord = 1, 3
     control%ordering = ord
     WRITE( label, "( 'empty column, ordering ', I0 )" ) ord
     CALL SLBLT_analyse( .TRUE., 6_ip_, ptr, row, akeep, control, inform,      &
                         val = val )
     CALL report( inform%status >= 0, TRIM( label ) // ': analyse' )
     CALL SLBLT_factor( .FALSE., val, akeep, fkeep, control, inform )
     CALL report( inform%status == SLBLT_WARNING_FACT_SINGULAR .AND.           &
                  inform%matrix_rank == 5, TRIM( label ) // ': rank n - 1' )
     x = b
     CALL SLBLT_solve( x, akeep, fkeep, control, inform )
     CALL report( inform%status >= 0 .AND. ALL( ABS( x ) <= HUGE( one ) ) .AND.&
                  backward_error( 6_ip_, ptr, row, val, x, b ) <= tol,         &
                  TRIM( label ) // ': consistent rhs solved' )
     CALL SLBLT_free( akeep, fkeep, flag )
   END DO
   END SUBROUTINE case_empty_column

   SUBROUTINE case_zero_diagonal_2x2( )
   TYPE( SLBLT_akeep_type ) :: akeep
   TYPE( SLBLT_fkeep_type ) :: fkeep
   TYPE( SLBLT_control_type ) :: control
   TYPE( SLBLT_inform_type ) :: inform
   INTEGER( i8_ ), ALLOCATABLE :: ptr( : )
   INTEGER( ip_ ), ALLOCATABLE :: row( : )
   REAL( rp_ ), ALLOCATABLE :: val( : )
   INTEGER( ip_ ) :: flag, piv( 2 )
   REAL( rp_ ) :: d( 2, 2 )
   INTEGER( i8_ ) :: p2( 3 ) = (/ 1_i8_, 3_i8_, 4_i8_ /)
   INTEGER( ip_ ) :: r2( 3 ) = (/ 1, 2, 2 /)
   REAL( rp_ ) :: v2( 3 ) = (/ zero, one, zero /)
   CALL quiet( control )

!  [0 1; 1 0] needs a single 2x2 pivot

   control%ordering = 0
   piv = (/ 1_ip_, 2_ip_ /)
   CALL SLBLT_analyse( .TRUE., 2_ip_, p2, r2, akeep, control, inform,          &
                       order = piv )
   CALL SLBLT_factor( .FALSE., v2, akeep, fkeep, control, inform )
   CALL report( inform%status == 0 .AND. inform%num_two == 1 .AND.             &
                inform%num_neg == 1, '[0 1; 1 0]: one 2x2 pivot, inertia' )
   CALL SLBLT_enquire_indef( akeep, fkeep, control, inform, piv_order = piv,   &
                             d = d )
   CALL report( inform%status == 0 .AND. piv( 1 ) < 0 .AND. piv( 2 ) < 0,      &
                '[0 1; 1 0]: piv_order flags a 2x2 block' )
   CALL SLBLT_free( akeep, fkeep, flag )
   CALL full_solve( '[0 1; 1 0] solve', 2_ip_, p2, r2, v2, control,            &
                    .FALSE., .TRUE., order = (/ 1_ip_, 2_ip_ /) )

!  KKT system with 40 zero diagonals

   control%ordering = 1
   CALL kkt( 60_ip_, 40_ip_, ptr, row, val )
   CALL full_solve( 'KKT 100x100 with zero (2,2) block', 100_ip_, ptr, row,    &
                    val, control, .FALSE., .TRUE., inform_out = inform )
   CALL report( inform%num_neg == 40, 'KKT inertia: 40 negative pivots' )
   END SUBROUTINE case_zero_diagonal_2x2

   SUBROUTINE case_enquire_parts( )

!  when the assembly tree is split into several parts, enquire_indef,
!  enquire_posdef and alter must visit every part, number the pivots from 1
!  across the parts and handle D^{-1} in pivot order

   TYPE( SLBLT_akeep_type ) :: akeep
   TYPE( SLBLT_fkeep_type ) :: fkeep
   TYPE( SLBLT_control_type ) :: control
   TYPE( SLBLT_inform_type ) :: inform
   INTEGER( i8_ ), ALLOCATABLE :: ptr( : )
   INTEGER( ip_ ), ALLOCATABLE :: row( : ), piv( : ), piv2( : ), var( : )
   REAL( rp_ ), ALLOCATABLE :: val( : ), d( :, : ), d2( :, : )
   REAL( rp_ ), ALLOCATABLE :: dpd( : ), dpd1( : ), x( : ), x2( : )
   INTEGER( ip_ ) :: flag, i, k, n, nparts, num_neg, neg
   LOGICAL :: ok
   REAL( rp_ ) :: det

!  an indefinite KKT matrix, whose tree is split by max_load_inbalance = 1

   CALL quiet( control )
   CALL kkt( 300_ip_, 200_ip_, ptr, row, val )
   n = 500
   ALLOCATE( piv( n ), piv2( n ), var( n ), d( 2, n ), d2( 2, n ),            &
             dpd( n ), dpd1( n ), x( n ), x2( n ) )
   control%nemin = 128
   control%max_load_inbalance = 1.0
   CALL SLBLT_analyse( .TRUE., n, ptr, row, akeep, control, inform )
   nparts = akeep%nparts
   CALL SLBLT_factor( .FALSE., val, akeep, fkeep, control, inform )
   num_neg = inform%num_neg
   CALL report( inform%status == 0 .AND. nparts > 1,                           &
                'enquire with parts: KKT split into several parts' )
   CALL SLBLT_enquire_indef( akeep, fkeep, control, inform, piv_order = piv,   &
                             d = d )

!  piv_order must be a permutation of 1..n (var(k) is the variable in
!  position k), and 2x2 pivots must occupy consecutive positions

   var = 0 ; ok = inform%status == 0
   DO i = 1, n
     k = ABS( piv( i ) )
     IF ( k < 1 .OR. k > n ) THEN
       ok = .FALSE.
     ELSE IF ( var( k ) /= 0 ) THEN
       ok = .FALSE.
     ELSE
       var( k ) = i
     END IF
   END DO
   CALL report( ok, 'enquire with parts: piv_order is a permutation of 1..n' )

!  the inertia of D^{-1}, read in pivot order, must be that of the factors

   neg = 0 ; k = 1
   IF ( ok ) THEN
     DO WHILE ( k <= n )
       IF ( piv( var( k ) ) > 0 ) THEN
         IF ( d( 1, k ) < zero ) neg = neg + 1
         k = k + 1
       ELSE
         IF ( k == n ) THEN
           ok = .FALSE. ; EXIT
         END IF
         IF ( piv( var( k + 1 ) ) > 0 ) THEN
           ok = .FALSE. ; EXIT
         END IF
         det = d( 1, k ) * d( 1, k + 1 ) - d( 2, k ) ** 2
         IF ( det < zero ) THEN
           neg = neg + 1
         ELSE IF ( d( 1, k ) + d( 1, k + 1 ) < zero ) THEN
           neg = neg + 2
         END IF
         k = k + 2
       END IF
     END DO
   END IF
   CALL report( ok .AND. neg == num_neg,                                      &
                'enquire with parts: inertia of D^{-1} in pivot order' )

!  alter D^{-1} and read it back. A read back alone cannot tell whether
!  every part was altered, so also check that the solution of A x = b
!  is doubled when D^{-1} is

   x = one
   CALL SLBLT_solve( x, akeep, fkeep, control, inform )
   d2 = 2.0_rp_ * d
   CALL SLBLT_alter( d2, akeep, fkeep, control, inform )
   CALL SLBLT_enquire_indef( akeep, fkeep, control, inform, piv_order = piv2,  &
                             d = d )
   CALL report( inform%status == 0 .AND. ALL( piv2 == piv ) .AND.              &
                MAXVAL( ABS( d - d2 ) ) <= 100.0_rp_ * EPSILON( one ) *       &
                  MAX( one, MAXVAL( ABS( d2 ) ) ),                            &
                'enquire with parts: alter changes every part' )
   x2 = one
   CALL SLBLT_solve( x2, akeep, fkeep, control, inform )
   CALL report( inform%status == 0 .AND.                                       &
                MAXVAL( ABS( x2 - 2.0_rp_ * x ) ) <= 100.0_rp_ *              &
                  EPSILON( one ) * MAXVAL( ABS( 2.0_rp_ * x ) ),              &
                'enquire with parts: alter doubles the solution' )
   CALL SLBLT_free( akeep, fkeep, flag )

!  an SPD tridiagonal matrix, split into several parts or kept whole. The
!  Cholesky diagonal does not depend on the split

   CALL tridiag( n, 4.0_rp_, - one, .FALSE., ptr, row, val )
   control%max_load_inbalance = HUGE( 1.0 )
   CALL SLBLT_analyse( .TRUE., n, ptr, row, akeep, control, inform )
   CALL SLBLT_factor( .TRUE., val, akeep, fkeep, control, inform )
   CALL SLBLT_enquire_posdef( akeep, fkeep, control, inform, dpd1 )
   CALL SLBLT_free( akeep, fkeep, flag )
   control%max_load_inbalance = 1.0
   CALL SLBLT_analyse( .TRUE., n, ptr, row, akeep, control, inform )
   nparts = akeep%nparts
   CALL SLBLT_factor( .TRUE., val, akeep, fkeep, control, inform )
   CALL SLBLT_enquire_posdef( akeep, fkeep, control, inform, dpd )
   CALL report( inform%status == 0 .AND. nparts > 1 .AND.                      &
                MAXVAL( ABS( dpd - dpd1 ) ) <= 100.0_rp_ * EPSILON( one ) *   &
                  MAXVAL( ABS( dpd1 ) ),                                      &
                'enquire with parts: enquire_posdef returns every part' )
   CALL SLBLT_free( akeep, fkeep, flag )
   DEALLOCATE( ptr, row, val, piv, piv2, var, d, d2, dpd, dpd1, x, x2 )
   END SUBROUTINE case_enquire_parts

   SUBROUTINE case_extreme_scale( )
   TYPE( SLBLT_control_type ) :: control
   INTEGER( i8_ ), ALLOCATABLE :: ptr( : )
   INTEGER( ip_ ), ALLOCATABLE :: row( : )
   REAL( rp_ ), ALLOCATABLE :: val( : )
   REAL( rp_ ) :: big, tiny_s
   INTEGER( ip_ ) :: n, j
   INTEGER( i8_ ) :: k
   n = 50
   big = HUGE( one ) ** 0.25_rp_
   tiny_s = TINY( one ) ** 0.25_rp_
   CALL quiet( control )

!  uniformly huge entries

   CALL kkt( 30_ip_, 20_ip_, ptr, row, val )
   val = val * big
   CALL full_solve( 'KKT scaled by HUGE**0.25', n, ptr, row, val, control,     &
                    .FALSE., .TRUE. )

!  uniformly tiny entries: smaller than control%absolute_pivot_tolerance,
!  so with the default value every pivot is treated as zero unless scaling
!  is used, or absolute_pivot_tolerance = 0

   CALL kkt( 30_ip_, 20_ip_, ptr, row, val )
   val = val * tiny_s
   IF ( tiny_s < control%absolute_pivot_tolerance ) THEN
     control%action = .FALSE.
     CALL full_solve( 'KKT scaled by TINY**0.25, default small: singular',     &
                      n, ptr, row, val, control, .FALSE., .TRUE.,              &
                      expected_flag_factor = GALAHAD_error_singular )
     control%action = .TRUE.
   END IF
   control%absolute_pivot_tolerance = zero
   CALL full_solve( 'KKT scaled by TINY**0.25, small = 0', n, ptr, row, val,   &
                    control, .FALSE., .TRUE. )
   control%absolute_pivot_tolerance = 1.0E-20_rp_
   control%scaling = 4
   CALL full_solve( 'KKT scaled by TINY**0.25, equilibration scaling', n,      &
                    ptr, row, val, control, .FALSE., .TRUE. )
   control%scaling = 0

!  badly row/column scaled: D A D with D = diag( 10**(+-k) ) spread over
!  roughly sqrt(HUGE) .. 1/sqrt(HUGE); fixed only by scaling

   CALL tridiag( n, 4.0_rp_, one, .TRUE., ptr, row, val )
   DO j = 1, n
     DO k = ptr( j ), ptr( j + 1 ) - 1
       val( k ) = val( k ) * dscale( j, n ) * dscale( row( k ), n )
     END DO
   END DO
   DO j = 1, 4, 3                            ! Hungarian and equilibration
     control%scaling = j
     CALL full_solve( 'badly scaled tridiag, scaling = ' // CHAR( 48 + j ),    &
                      n, ptr, row, val, control, .FALSE., .TRUE. )
   END DO
   control%scaling = 0
   END SUBROUTINE case_extreme_scale

!  row/column scale factor for variable j: geometric spread between
!  HUGE**(1/8) and HUGE**(-1/8)

   REAL( rp_ ) FUNCTION dscale( j, n )
   INTEGER( ip_ ), INTENT( IN ) :: j, n
   REAL( rp_ ) :: e
   e = LOG( HUGE( one ) ) / 8.0_rp_
   dscale = EXP( e * ( 2.0_rp_ * REAL( j - 1, rp_ ) / REAL( n - 1, rp_ )       &
                 - one ) )
   END FUNCTION dscale

   SUBROUTINE case_not_posdef( )
   TYPE( SLBLT_control_type ) :: control
   INTEGER( ip_ ) :: i
   INTEGER( i8_ ), ALLOCATABLE :: ptr( : )
   INTEGER( ip_ ), ALLOCATABLE :: row( : )
   REAL( rp_ ), ALLOCATABLE :: val( : )
   CALL quiet( control )
   CALL tridiag( 20_ip_, 4.0_rp_, one, .TRUE., ptr, row, val )
   CALL full_solve( 'indefinite matrix with posdef = .true. rejected',         &
                    20_ip_, ptr, row, val, control, .TRUE., .TRUE.,            &
                    expected_flag_factor = GALAHAD_error_inertia )

!  positive semi-definite (singular) matrix with posdef = .true.

!  (identity order, so the last pivot is exactly zero; with other orders
!  rounding may legitimately leave a tiny positive pivot)

   CALL tridiag( 20_ip_, 2.0_rp_, - one, .FALSE., ptr, row, val )
   val( 1 ) = one ; val( SIZE( val ) ) = one
   control%ordering = 0
   CALL full_solve( 'semidefinite matrix with posdef = .true. rejected',       &
                    20_ip_, ptr, row, val, control, .TRUE., .TRUE.,            &
                    order = (/ ( i, i = 1, 20 ) /),                            &
                    expected_flag_factor = GALAHAD_error_inertia )
   END SUBROUTINE case_not_posdef

   SUBROUTINE case_large_n( )
   TYPE( SLBLT_control_type ) :: control
   TYPE( SLBLT_inform_type ) :: inform
   INTEGER( i8_ ), ALLOCATABLE :: ptr( : )
   INTEGER( ip_ ), ALLOCATABLE :: row( : )
   REAL( rp_ ), ALLOCATABLE :: val( : )
   INTEGER( ip_ ), PARAMETER :: n = 100000
   CALL quiet( control )
   CALL tridiag( n, 4.0_rp_, - one, .FALSE., ptr, row, val )
   CALL full_solve( 'n = 100000 SPD tridiag, posdef', n, ptr, row, val,        &
                    control, .TRUE., .TRUE., inform_out = inform )
   CALL report( inform%num_neg == 0 .AND. inform%matrix_rank == n,             &
                'n = 100000 SPD: rank n, no negative pivots' )
   CALL tridiag( n, 4.0_rp_, one, .TRUE., ptr, row, val )
   CALL full_solve( 'n = 100000 indefinite tridiag, check = .false.', n,       &
                    ptr, row, val, control, .FALSE., .FALSE.,                  &
                    inform_out = inform )
   CALL report( inform%num_neg == n / 2, 'n = 100000 indefinite inertia' )
   END SUBROUTINE case_large_n

   SUBROUTINE case_coord_input( )
   TYPE( SLBLT_akeep_type ) :: akeep
   TYPE( SLBLT_fkeep_type ) :: fkeep
   TYPE( SLBLT_control_type ) :: control
   TYPE( SLBLT_inform_type ) :: inform
   INTEGER( i8_ ), ALLOCATABLE :: ptr( : )
   INTEGER( ip_ ), ALLOCATABLE :: row( : )
   REAL( rp_ ), ALLOCATABLE :: val( : )
   INTEGER( ip_ ) :: irn( 8 ), jcn( 8 ), flag
   REAL( rp_ ) :: a( 8 ), x( 3 ), b( 3 ), xs( 3 )
   CALL quiet( control )

!  A = [4 1 0; 1 4 1; 0 1 4] given in coordinate form with upper-triangle
!  entries (which are mirrored), an out-of-range entry and a duplicate

   irn = (/ 1, 1, 2, 2, 3, 3, 9, 3 /)
   jcn = (/ 1, 2, 2, 3, 3, 3, 1, 2 /)
   a = (/ 4.0_rp_, one, 4.0_rp_, 0.5_rp_, 3.0_rp_, one, 7.0_rp_, 0.5_rp_ /)
   CALL SLBLT_analyse_coord( 3_ip_, 8_long_, irn, jcn, akeep, control, inform, &
                             val = a )
   CALL report( inform%status == SLBLT_WARNING_DUP_AND_OOR .OR.                &
                inform%status == SLBLT_WARNING_DUP_IDX .OR.                    &
                inform%status == SLBLT_WARNING_IDX_OOR,                        &
                'analyse_coord flags dup/out-of-range' )
   CALL report( inform%matrix_outrange == 1, 'analyse_coord counts 1 oor' )
   CALL SLBLT_factor( .FALSE., a, akeep, fkeep, control, inform )
   CALL tridiag( 3_ip_, 4.0_rp_, one, .FALSE., ptr, row, val )
   xs = (/ one, 2.0_rp_, - one /)
   CALL symv( 3_ip_, ptr, row, val, xs, b )
   x = b
   CALL SLBLT_solve( x, akeep, fkeep, control, inform )
   CALL report( inform%status >= 0 .AND.                                       &
                backward_error( 3_ip_, ptr, row, val, x, b ) <= tol,           &
                'analyse_coord: upper entries mirrored, dups summed' )
   CALL SLBLT_free( akeep, fkeep, flag )
   END SUBROUTINE case_coord_input

!  32-bit ptr interface

   SUBROUTINE case_ptr32( )
   TYPE( SLBLT_akeep_type ) :: akeep
   TYPE( SLBLT_fkeep_type ) :: fkeep
   TYPE( SLBLT_control_type ) :: control
   TYPE( SLBLT_inform_type ) :: inform
   INTEGER( i8_ ), ALLOCATABLE :: ptr( : )
   INTEGER( i4_ ), ALLOCATABLE :: ptr32( : )
   INTEGER( ip_ ), ALLOCATABLE :: row( : )
   REAL( rp_ ), ALLOCATABLE :: val( : ), x( : ), b( : ), xs( : )
   INTEGER( ip_ ) :: flag
   CALL quiet( control )
   CALL kkt( 12_ip_, 6_ip_, ptr, row, val )
   ALLOCATE( ptr32( SIZE( ptr ) ), x( 18 ), b( 18 ), xs( 18 ) )
   ptr32 = INT( ptr, i4_ )
   CALL SLBLT_analyse( .FALSE., 18_ip_, ptr32, row, akeep, control, inform )
   CALL SLBLT_factor( .FALSE., val, akeep, fkeep, control, inform,             &
                      ptr = ptr32, row = row )
   CALL make_solution( 18_ip_, xs )
   CALL symv( 18_ip_, ptr, row, val, xs, b )
   x = b
   CALL SLBLT_solve( x, akeep, fkeep, control, inform )
   CALL report( inform%status >= 0 .AND.                                       &
                backward_error( 18_ip_, ptr, row, val, x, b ) <= tol,          &
                '32-bit ptr analyse/factor, check = .false.' )
   CALL SLBLT_free( akeep, fkeep, flag )
   END SUBROUTINE case_ptr32

!  =========================================================================
!  non-default control parameters
!  =========================================================================

   SUBROUTINE case_orderings( )
   TYPE( SLBLT_control_type ) :: control
   INTEGER( i8_ ), ALLOCATABLE :: ptr( : )
   INTEGER( ip_ ), ALLOCATABLE :: row( : )
   REAL( rp_ ), ALLOCATABLE :: val( : )
   INTEGER( ip_ ) :: order( 80 ), i
   CALL quiet( control )
   CALL kkt( 50_ip_, 30_ip_, ptr, row, val )
   control%ordering = 0
   order = (/ ( i, i = 1, 80 ) /)
   CALL full_solve( 'ordering = 0, identity order', 80_ip_, ptr, row, val,     &
                    control, .FALSE., .TRUE., order = order )
   order = (/ ( 81 - i, i = 1, 80 ) /)
   CALL full_solve( 'ordering = 0, reversed order', 80_ip_, ptr, row, val,     &
                    control, .FALSE., .TRUE., order = order )
   control%ordering = 1
   CALL full_solve( 'ordering = 1 (nested dissection)', 80_ip_, ptr, row,      &
                    val, control, .FALSE., .TRUE. )
   control%ordering = 2
   control%scaling = 3
   CALL full_solve( 'ordering = 2 (matching) + scaling = 3', 80_ip_, ptr,      &
                    row, val, control, .FALSE., .TRUE. )
   CALL full_solve( 'ordering = 2, check = .false.', 80_ip_, ptr, row, val,    &
                    control, .FALSE., .FALSE. )
   control%ordering = 3
   control%scaling = 0
   CALL full_solve( 'ordering = 3 (approximate minimum degree)', 80_ip_, ptr,  &
                    row, val, control, .FALSE., .TRUE. )
   CALL full_solve( 'ordering = 3, check = .false.', 80_ip_, ptr, row, val,    &
                    control, .FALSE., .FALSE. )
   END SUBROUTINE case_orderings

!  approximate minimum degree ordering of an arrowhead matrix, whose dense
!  first row and column must be eliminated last to avoid fill-in

   SUBROUTINE case_amd_ordering( )
   TYPE( SLBLT_akeep_type ) :: akeep
   TYPE( SLBLT_fkeep_type ) :: fkeep
   TYPE( SLBLT_control_type ) :: control
   TYPE( SLBLT_inform_type ) :: inform
   INTEGER( ip_ ), PARAMETER :: n = 10, ne = 2 * n - 1
   INTEGER( i8_ ) :: ptr( n + 1 )
   INTEGER( ip_ ) :: row( ne ), col( ne ), order( n ), flag, i
   REAL( rp_ ) :: val( ne ), x( n ), b( n ), xs( n )
   LOGICAL :: perm

!  column 1 is full, the remaining columns hold only their diagonals

   ptr( 1 ) = 1
   ptr( 2 : n + 1 ) = (/ ( INT( n + i, i8_ ), i = 1, n ) /)
   row( 1 : n ) = (/ ( i, i = 1, n ) /)
   row( n + 1 : ne ) = (/ ( i, i = 2, n ) /)
   col( 1 : n ) = 1
   col( n + 1 : ne ) = row( n + 1 : ne )
   val( 1 ) = REAL( 2 * n, rp_ )
   val( 2 : n ) = one
   val( n + 1 : ne ) = 4.0_rp_
   xs = (/ ( REAL( i, rp_ ), i = 1, n ) /)
   CALL symv( n, ptr, row, val, xs, b )

   CALL quiet( control )
   control%ordering = 3
   control%nemin = 1
   order = 0
   CALL SLBLT_analyse( .TRUE., n, ptr, row, akeep, control, inform,            &
                       order = order )
   CALL report( inform%status == 0, 'AMD arrowhead: analyse' )
   perm = ALL( order >= 1 .AND. order <= n )
   IF ( perm ) THEN
     DO i = 1, n
       perm = perm .AND. COUNT( order == i ) == 1
     END DO
   END IF
   CALL report( perm, 'AMD arrowhead: order is a permutation' )
   CALL report( order( 1 ) == n, 'AMD arrowhead: dense variable last' )
   CALL SLBLT_factor( .TRUE., val, akeep, fkeep, control, inform )
   CALL report( inform%status == 0 .AND. inform%num_factor == ne,              &
                'AMD arrowhead: no fill-in' )
   x = b
   CALL SLBLT_solve( x, akeep, fkeep, control, inform )
   CALL report( inform%status == 0 .AND.                                       &
                backward_error( n, ptr, row, val, x, b ) <= tol,               &
                'AMD arrowhead: solve' )
   CALL SLBLT_free( akeep, fkeep, flag )

!  the same matrix in coordinate form

   CALL SLBLT_analyse_coord( n, INT( ne, long_ ), row, col, akeep, control,    &
                             inform, order = order )
   CALL report( inform%status == 0 .AND. order( 1 ) == n,                      &
                'AMD arrowhead (coordinate): analyse' )
   CALL SLBLT_factor( .TRUE., val, akeep, fkeep, control, inform )
   x = b
   CALL SLBLT_solve( x, akeep, fkeep, control, inform )
   CALL report( inform%status == 0 .AND. inform%num_factor == ne .AND.         &
                backward_error( n, ptr, row, val, x, b ) <= tol,               &
                'AMD arrowhead (coordinate): solve' )
   CALL SLBLT_free( akeep, fkeep, flag )
   END SUBROUTINE case_amd_ordering

   SUBROUTINE case_nemin( )
   TYPE( SLBLT_control_type ) :: control
   INTEGER( i8_ ), ALLOCATABLE :: ptr( : )
   INTEGER( ip_ ), ALLOCATABLE :: row( : )
   REAL( rp_ ), ALLOCATABLE :: val( : )
   INTEGER( ip_ ) :: k
   INTEGER( ip_ ), PARAMETER :: nem( 5 ) =                                     &
     (/ - HUGE( 1_ip_ ), 0_ip_, 1_ip_, 2_ip_, HUGE( 1_ip_ ) /)
   CHARACTER( LEN = 60 ) :: lab
   CALL quiet( control )
   CALL kkt( 200_ip_, 120_ip_, ptr, row, val )
   DO k = 1, SIZE( nem )
     control%nemin = nem( k )
     WRITE( lab, "( 'nemin = ', I0 )" ) nem( k )
     CALL full_solve( TRIM( lab ), 320_ip_, ptr, row, val, control,            &
                      .FALSE., .TRUE. )
   END DO
   END SUBROUTINE case_nemin

   SUBROUTINE case_scalings( )
   TYPE( SLBLT_control_type ) :: control
   INTEGER( i8_ ), ALLOCATABLE :: ptr( : )
   INTEGER( ip_ ), ALLOCATABLE :: row( : )
   REAL( rp_ ), ALLOCATABLE :: val( : )
   REAL( rp_ ) :: scale( 80 )
   INTEGER( ip_ ) :: k
   INTEGER( ip_ ), PARAMETER :: sc( 6 ) = (/ - 7, 1, 2, 4, 5, 1000 /)
   CHARACTER( LEN = 60 ) :: lab
   CALL quiet( control )
   CALL kkt( 50_ip_, 30_ip_, ptr, row, val )
   DO k = 1, SIZE( sc )
     control%scaling = sc( k )
     WRITE( lab, "( 'scaling = ', I0 )" ) sc( k )
     CALL full_solve( TRIM( lab ), 80_ip_, ptr, row, val, control,             &
                      .FALSE., .TRUE. )
   END DO

!  computed scaling returned in scale, then reused as user scaling

   control%scaling = 1
   scale = zero
   CALL full_solve( 'scaling = 1 returns scale', 80_ip_, ptr, row, val,        &
                    control, .FALSE., .TRUE., scale = scale )
   CALL report( ALL( scale > zero ), 'returned Hungarian scaling positive' )
   control%scaling = 0
   CALL full_solve( 'scaling = 0 with user scale', 80_ip_, ptr, row, val,      &
                    control, .FALSE., .TRUE., scale = scale )

!  extreme (but exact power-of-2) user scaling

   scale = 2.0_rp_ ** ( MAXEXPONENT( one ) / 4 )
   CALL full_solve( 'user scale = 2**(maxexponent/4)', 80_ip_, ptr, row,       &
                    val, control, .FALSE., .TRUE., scale = scale )

!  auction parameters at non-default values

   control%scaling = 2
   control%auction%max_iterations = 1
   CALL full_solve( 'auction scaling, max_iterations = 1', 80_ip_, ptr, row,   &
                    val, control, .FALSE., .TRUE. )
   END SUBROUTINE case_scalings

!  Hungarian (matching-based) scaling of structurally singular matrices. The
!  matching must flag unmatched rows (by a negative match); this used to be
!  omitted, so an unmatched row was treated as matched, and an empty
!  column was given an infinite scaling factor

   SUBROUTINE case_hungarian_singular( )
   TYPE( MS_hungarian_control_type ) :: hcontrol
   TYPE( MS_hungarian_inform_type ) :: hinform
   TYPE( SLBLT_control_type ) :: control
   TYPE( SLBLT_inform_type ) :: inform
   TYPE( SLBLT_akeep_type ) :: akeep
   TYPE( SLBLT_fkeep_type ) :: fkeep
   INTEGER( i8_ ) :: ptr3( 4 ), ptr( 6 )
   INTEGER( ip_ ) :: row3( 3 ), row( 5 ), match( 3 ), flag, k, i, j
   REAL( rp_ ) :: val3( 3 ), scaling( 3 ), val( 5 ), x( 5 ), b( 5 )
   INTEGER( ip_ ), PARAMETER :: sc( 2 ) = (/ 1, 3 /)
   CHARACTER( LEN = 50 ) :: label

!  3 x 3 with a21 = 1, a11 = 2, a22 = 3 and an empty last row and column

   hcontrol%scale_if_singular = .TRUE.
   ptr3 = (/ 1_i8_, 3_i8_, 4_i8_, 4_i8_ /)
   row3 = (/ 1, 2, 2 /)
   val3 = (/ 2.0_rp_, one, 3.0_rp_ /)
   CALL MS_hungarian_scale_sym( 3_ip_, ptr3, row3, val3, scaling, hcontrol,    &
                                hinform, match = match )
   CALL report( hinform%matched == 2 .AND. match( 3 ) < 0,                     &
                'Hungarian, empty last column: flagged unmatched' )
   CALL report( ALL( scaling > zero .AND. scaling <= HUGE( one ) ),            &
                'Hungarian, empty last column: scaling finite' )

!  the same, but with the empty row and column in the middle

   ptr3 = (/ 1_i8_, 3_i8_, 3_i8_, 4_i8_ /)
   row3 = (/ 1, 3, 3 /)
   CALL MS_hungarian_scale_sym( 3_ip_, ptr3, row3, val3, scaling, hcontrol,    &
                                hinform, match = match )
   CALL report( hinform%matched == 2 .AND. match( 2 ) < 0,                     &
                'Hungarian, empty middle column: flagged unmatched' )
   CALL report( ALL( scaling > zero .AND. scaling <= HUGE( one ) ),            &
                'Hungarian, empty middle column: scaling finite' )

!  a structurally singular arrow, a11 = a21 = ... = a51 = 1, of structural
!  rank 2 but with no empty column, solved with Hungarian scaling and with
!  matching-based ordering and scaling

   ptr = (/ 1_i8_, 6_i8_, 6_i8_, 6_i8_, 6_i8_, 6_i8_ /)
   row = (/ 1, 2, 3, 4, 5 /)
   val = one

!  a consistent right-hand side, b = A x with x = (1,2,..,5)

   b = zero
   DO j = 1, 5
     DO i = INT( ptr( j ), ip_ ), INT( ptr( j + 1 ), ip_ ) - 1
       b( row( i ) ) = b( row( i ) ) + val( i ) * REAL( j, rp_ )
       IF ( row( i ) /= j ) b( j ) = b( j ) + val( i ) * REAL( row( i ), rp_ )
     END DO
   END DO
   CALL quiet( control )
   control%action = .TRUE.
   DO k = 1, SIZE( sc )
     control%scaling = sc( k )
     control%ordering = MERGE( 2_ip_, 1_ip_, sc( k ) == 3 )
     WRITE( label, "( 'structurally singular arrow, scaling ', I0 )" ) sc( k )
     CALL SLBLT_analyse( .TRUE., 5_ip_, ptr, row, akeep, control, inform,      &
                         val = val )
     CALL SLBLT_factor( .FALSE., val, akeep, fkeep, control, inform )
     CALL report( inform%status == SLBLT_WARNING_FACT_SINGULAR .AND.           &
                  inform%matrix_rank == 2, TRIM( label ) // ': rank 2' )
     x = b
     CALL SLBLT_solve( x, akeep, fkeep, control, inform )
     CALL report( inform%status >= 0 .AND. ALL( ABS( x ) <= HUGE( one ) ) .AND.&
                  backward_error( 5_ip_, ptr, row, val, x, b ) <= tol,         &
                  TRIM( label ) // ': solved' )
     CALL SLBLT_free( akeep, fkeep, flag )
   END DO
   END SUBROUTINE case_hungarian_singular

   SUBROUTINE case_pivot_methods( )
   TYPE( SLBLT_control_type ) :: control
   TYPE( SLBLT_inform_type ) :: inform
   INTEGER( i8_ ), ALLOCATABLE :: ptr( : )
   INTEGER( ip_ ), ALLOCATABLE :: row( : )
   REAL( rp_ ), ALLOCATABLE :: val( : )
   INTEGER( ip_ ) :: pm, fpm, n
   CHARACTER( LEN = 60 ) :: lab
   CALL quiet( control )
   CALL kkt( 300_ip_, 200_ip_, ptr, row, val )
   n = 500
   control%nemin = 64                         ! bigger fronts, more pivoting
   DO pm = 1, 3
     DO fpm = 0, 3
       control%pivot_method = pm
       control%failed_pivot_method = fpm
       WRITE( lab, "( 'pivot_method = ', I0, ', failed_pivot_method = ',       &
      &               I0 )" ) pm, fpm
       CALL full_solve( TRIM( lab ), n, ptr, row, val, control, .FALSE.,       &
                        .TRUE., inform_out = inform )
       IF ( inform%status >= 0 ) THEN
         IF ( inform%num_neg /= 200 ) CALL report( .FALSE.,                    &
           TRIM( lab ) // ' inertia' )
       END IF
     END DO
   END DO
   control%pivot_method = 0                   ! out of range values
   CALL full_solve( 'pivot_method = 0', n, ptr, row, val, control, .FALSE.,    &
                    .TRUE. )
   control%pivot_method = 99
   CALL full_solve( 'pivot_method = 99', n, ptr, row, val, control, .FALSE.,   &
                    .TRUE. )
   END SUBROUTINE case_pivot_methods

!  failed_pivot_method <= 1 retries failed pivots with a TPP pass before
!  delaying them, and >= 2 passes them straight to the parent. On this KKT
!  matrix the TPP pass eliminates some failed pivots (not_second_pass > 0
!  counts those it could not), so it gives fewer delays than passing them on

   SUBROUTINE case_failed_pivot_method( )
   TYPE( SLBLT_akeep_type ) :: akeep
   TYPE( SLBLT_fkeep_type ) :: fkeep
   TYPE( SLBLT_control_type ) :: control
   TYPE( SLBLT_inform_type ) :: inform
   INTEGER( i8_ ), ALLOCATABLE :: ptr( : )
   INTEGER( ip_ ), ALLOCATABLE :: row( : )
   REAL( rp_ ), ALLOCATABLE :: val( : )
   INTEGER( ip_ ), PARAMETER :: n = 500
   INTEGER( ip_ ), PARAMETER :: methods( 5 ) = (/ - 1, 0, 1, 2, 3 /)
   INTEGER( ip_ ) :: delays( 5 ), second( 5 ), k, flag
   LOGICAL :: ok
   CALL quiet( control )
   CALL kkt( 300_ip_, 200_ip_, ptr, row, val )
   control%nemin = 64
   CALL SLBLT_analyse( .TRUE., n, ptr, row, akeep, control, inform )
   ok = inform%status >= 0
   DO k = 1, 5
     control%failed_pivot_method = methods( k )
     CALL SLBLT_factor( .FALSE., val, akeep, fkeep, control, inform )
     ok = ok .AND. inform%status >= 0
     delays( k ) = inform%num_delay
     second( k ) = inform%not_second_pass
   END DO
   CALL SLBLT_free( akeep, fkeep, flag )
   CALL report( ok .AND. ALL( delays( 1 : 3 ) == delays( 3 ) ) .AND.           &
                ALL( second( 1 : 3 ) == second( 3 ) ) .AND. second( 3 ) > 0,   &
                'failed_pivot_method <= 1 (-1, 0, 1) uses the TPP pass' )
   CALL report( ok .AND. ALL( second( 4 : 5 ) == 0 ) .AND.                     &
                ALL( delays( 4 : 5 ) > delays( 3 ) ),                          &
                'failed_pivot_method >= 2 (2, 3) passes failed pivots on' )
   END SUBROUTINE case_failed_pivot_method

   SUBROUTINE case_threshold_u( )
   TYPE( SLBLT_control_type ) :: control
   INTEGER( i8_ ), ALLOCATABLE :: ptr( : ), ptrd( : )
   INTEGER( ip_ ), ALLOCATABLE :: row( : ), rowd( : )
   REAL( rp_ ), ALLOCATABLE :: val( : ), vald( : )
   INTEGER( ip_ ) :: k, pm
   REAL( rp_ ), PARAMETER :: uu( 4 ) =                                         &
     (/ 0.0_rp_, 1.0E-10_rp_, 0.5_rp_, 1.0_rp_ /)
   CHARACTER( LEN = 60 ) :: lab
   CALL quiet( control )
   CALL kkt( 100_ip_, 60_ip_, ptr, row, val )
   CALL tridiag( 160_ip_, 4.0_rp_, one, .TRUE., ptrd, rowd, vald )
   control%nemin = 64
   DO pm = 1, 3, 2
     control%pivot_method = pm
     DO k = 1, SIZE( uu )
       control%relative_pivot_tolerance = uu( k )
       WRITE( lab, "( 'pivot_method = ', I0, ', u = ', ES8.1 )" ) pm, uu( k )
       IF ( uu( k ) < 1.0E-5_rp_ ) THEN

!  (almost) no pivoting (u <= 0 is replaced by EPSILON): accurate on a
!  diagonally dominant indefinite matrix; on the KKT matrix, at least the
!  solution must stay finite

         CALL full_solve( TRIM( lab ) // ', diag dominant', 160_ip_, ptrd,     &
                          rowd, vald, control, .FALSE., .TRUE. )
         CALL full_solve( TRIM( lab ) // ', KKT finite result', 160_ip_, ptr,  &
                          row, val, control, .FALSE., .TRUE.,                  &
                          finite_only = .TRUE. )
       ELSE

!  moderate and large u (u > 0.5 is replaced by 0.5): expect an accurate
!  solution

         CALL full_solve( TRIM( lab ) // ', KKT', 160_ip_, ptr, row, val,      &
                          control, .FALSE., .TRUE. )
       END IF
     END DO
   END DO
   END SUBROUTINE case_threshold_u

!  the "emergency" 1x1 pivot of threshold partial pivoting, used when no
!  pivot passes the threshold test, on the 4x4 KKT matrix
!
!      [  4  -1   0   1 ]
!  A = [ -1   4  -1   1 ]
!      [  0  -1   4   0 ]
!      [  1   1   0   0 ]
!
!  with pivot_method = 3 (TPP), u = 0.5, nemin = 1. Each of the three
!  elimination orders below reaches the emergency pivot; its trailing update
!  was once applied one row too high, giving errors of about 0.4

   SUBROUTINE case_tpp_emergency_4x4( )
   INTEGER( ip_ ), PARAMETER :: n = 4
   INTEGER( i8_ ) :: ptr( n + 1 ) = (/ 1_i8_, 4_i8_, 7_i8_, 8_i8_, 9_i8_ /)
   INTEGER( ip_ ) :: row( 8 ) = (/ 1, 2, 4, 2, 3, 4, 3, 4 /)
   REAL( rp_ ) :: val( 8 ) = (/ 4.0_rp_, - 1.0_rp_, 1.0_rp_, 4.0_rp_,          &
                                - 1.0_rp_, 1.0_rp_, 4.0_rp_, 0.0_rp_ /)
   REAL( rp_ ), PARAMETER :: xs( n ) = (/ 1.0_rp_, 2.0_rp_, 3.0_rp_, 4.0_rp_ /)
   INTEGER( ip_ ), PARAMETER :: orders( n, 3 ) =                               &
     RESHAPE( (/ 1, 3, 4, 2,   1, 4, 2, 3,   2, 4, 1, 3 /), (/ n, 3_ip_ /) )
   TYPE( SLBLT_akeep_type ) :: akeep
   TYPE( SLBLT_fkeep_type ) :: fkeep
   TYPE( SLBLT_control_type ) :: control
   TYPE( SLBLT_inform_type ) :: inform
   INTEGER( ip_ ) :: order( n ), flag, k
   REAL( rp_ ) :: x( n ), b( n )
   CHARACTER( LEN = 60 ) :: lab
   CALL quiet( control )
   control%ordering = 0
   control%nemin = 1
   control%pivot_method = 3
   control%relative_pivot_tolerance = 0.5_rp_
   CALL symv( n, ptr, row, val, xs, b )
   DO k = 1, 3
     WRITE( lab, "( 'TPP emergency pivot 4x4, order ', 4I2 )" ) orders( :, k )
     order = orders( :, k )       ! SLBLT_analyse overwrites order
     CALL SLBLT_analyse( .TRUE., n, ptr, row, akeep, control, inform,          &
                         order = order )
     CALL SLBLT_factor( .FALSE., val, akeep, fkeep, control, inform )
     IF ( inform%status /= GALAHAD_ok ) THEN
       CALL report_flag( inform%status, GALAHAD_ok, TRIM( lab ) )
     ELSE
       x = b
       CALL SLBLT_solve( x, akeep, fkeep, control, inform )
       CALL report( inform%status == 0 .AND. inform%num_neg == 1 .AND.         &
                    MAXVAL( ABS( x - xs ) ) <= tol, TRIM( lab ) )
     END IF
     CALL SLBLT_free( akeep, fkeep, flag )
   END DO
   END SUBROUTINE case_tpp_emergency_4x4

!  threshold partial pivoting on a front in which many candidate pivots fail
!  until others have been eliminated: the KKT matrix
!
!      [ 0   B   ]
!  K = [ B^T delta I ],  B( i, 2i-1 ) = 1, B( i, 2i ) = - 1, B( i, 2i+1 ) = 1/2,
!
!  with m constraints first, 2m variables and delta = 1e-4, ordered as given
!  and factorized as one front (nemin = 3m). The constraint columns have zero
!  diagonals and the variable columns fail the 1x1 test, so pivots are 2x2
!  ones found only after many failures. The candidates are searched
!  cyclically; restarting the search after each pivot made such fronts cost
!  quadratically more in the number of failing columns

   SUBROUTINE case_tpp_cyclic_search( )
   INTEGER( ip_ ), PARAMETER :: m = 100, nv = 2 * m, n = m + nv
   INTEGER( ip_ ), PARAMETER :: pms( 2 ) = (/ 1, 3 /)
   REAL( rp_ ), PARAMETER :: delta = 0.0001_rp_
   TYPE( SLBLT_control_type ) :: control
   TYPE( SLBLT_inform_type ) :: inform
   INTEGER( i8_ ) :: ptr( n + 1 )
   INTEGER( ip_ ) :: row( 4 * m + nv ), order( n ), i, k, ne
   REAL( rp_ ) :: val( 4 * m + nv )
   CHARACTER( LEN = 60 ) :: lab

!  the lower triangle, by columns: constraint i has an explicit zero diagonal
!  and couples variables 2i-1, 2i and 2i+1 (the last only if it exists), then
!  the diagonal of delta I

   ne = 0
   DO i = 1, m
     ptr( i ) = INT( ne + 1, i8_ )
     ne = ne + 1
     row( ne ) = i
     val( ne ) = zero
     DO k = 2 * i - 1, MIN( 2 * i + 1, nv )
       ne = ne + 1
       row( ne ) = m + k
       IF ( k == 2 * i - 1 ) THEN
         val( ne ) = one
       ELSE IF ( k == 2 * i ) THEN
         val( ne ) = - one
       ELSE
         val( ne ) = half
       END IF
     END DO
   END DO
   DO k = 1, nv
     ptr( m + k ) = INT( ne + 1, i8_ )
     ne = ne + 1
     row( ne ) = m + k
     val( ne ) = delta
   END DO
   ptr( n + 1 ) = INT( ne + 1, i8_ )
   order = (/ ( i, i = 1, n ) /)

   CALL quiet( control )
   control%ordering = 0
   control%nemin = n
   control%scaling = 0
   control%relative_pivot_tolerance = 0.01_rp_
   DO k = 1, 2
     control%pivot_method = pms( k )
     WRITE( lab, "( 'TPP cyclic search, pivot_method = ', I0 )" ) pms( k )
     CALL full_solve( TRIM( lab ), n, ptr( : n + 1 ), row( : ne ),             &
                      val( : ne ), control, .FALSE., .TRUE., order = order,    &
                      inform_out = inform )
     CALL report( inform%num_neg == m .AND. inform%matrix_rank == n,           &
                  TRIM( lab ) // ', inertia' )
   END DO
   END SUBROUTINE case_tpp_cyclic_search

!  the panel width of the threshold partial pivoting factorization, used by
!  pivot_method = 3 and, with failed_pivot_method = 1, to finish off the
!  columns that the a posteriori pivoting of pivot_method = 1 fails to
!  eliminate. Each width must give an accurate solution and the right
!  inertia (apart from the effects of rounding, the pivots do not depend on
!  the panel width, but a borderline threshold test may be decided either
!  way). The matrices are a KKT matrix with fronts of up to 64 columns, and
!  the KKT matrix of case_tpp_cyclic_search, factorized as one front in
!  which many candidate pivots fail before others are found

   SUBROUTINE case_panel_width( )
   INTEGER( ip_ ), PARAMETER :: npw = 5, mc = 100, nv = 2 * mc, nc = mc + nv
   INTEGER( ip_ ), PARAMETER :: pws( npw ) = (/ 1, 2, 5, 32, 1000 /)
   INTEGER( ip_ ), PARAMETER :: pms( 2 ) = (/ 1, 3 /)
   TYPE( SLBLT_control_type ) :: control
   TYPE( SLBLT_inform_type ) :: inform
   INTEGER( i8_ ), ALLOCATABLE :: ptr( : )
   INTEGER( ip_ ), ALLOCATABLE :: row( : )
   REAL( rp_ ), ALLOCATABLE :: val( : )
   INTEGER( i8_ ) :: ptrc( nc + 1 )
   INTEGER( ip_ ) :: rowc( 4 * mc + nv ), order( nc ), i, k, ne, ipm, ipw
   REAL( rp_ ) :: valc( 4 * mc + nv )
   CHARACTER( LEN = 60 ) :: lab

!  the KKT matrix of case_tpp_cyclic_search

   ne = 0
   DO i = 1, mc
     ptrc( i ) = INT( ne + 1, i8_ )
     ne = ne + 1
     rowc( ne ) = i
     valc( ne ) = zero
     DO k = 2 * i - 1, MIN( 2 * i + 1, nv )
       ne = ne + 1
       rowc( ne ) = mc + k
       IF ( k == 2 * i - 1 ) THEN
         valc( ne ) = one
       ELSE IF ( k == 2 * i ) THEN
         valc( ne ) = - one
       ELSE
         valc( ne ) = half
       END IF
     END DO
   END DO
   DO k = 1, nv
     ptrc( mc + k ) = INT( ne + 1, i8_ )
     ne = ne + 1
     rowc( ne ) = mc + k
     valc( ne ) = 0.0001_rp_
   END DO
   ptrc( nc + 1 ) = INT( ne + 1, i8_ )
   order = (/ ( i, i = 1, nc ) /)

   CALL quiet( control )
   CALL kkt( 300_ip_, 200_ip_, ptr, row, val )
   control%failed_pivot_method = 1
   DO ipm = 1, 2
     control%pivot_method = pms( ipm )

!  the KKT matrix with fronts of up to 64 columns

     control%ordering = 1
     control%nemin = 64
     control%scaling = 0
     DO ipw = 1, npw
       control%panel_width = pws( ipw )
       WRITE( lab, "( 'panel_width = ', I0, ', pivot_method = ', I0 )" )       &
         pws( ipw ), pms( ipm )
       CALL full_solve( TRIM( lab ), 500_ip_, ptr, row, val, control,          &
                        .FALSE., .TRUE., inform_out = inform )
       CALL report( inform%num_neg == 200, TRIM( lab ) // ', inertia' )
     END DO

!  one front with many failing candidate pivots

     control%ordering = 0
     control%nemin = nc
     control%relative_pivot_tolerance = 0.01_rp_
     DO ipw = 1, npw
       control%panel_width = pws( ipw )
       WRITE( lab, "( 'panel_width = ', I0, ', pivot_method = ', I0,           &
      &               ', one front' )" ) pws( ipw ), pms( ipm )
       CALL full_solve( TRIM( lab ), nc, ptrc, rowc( : ne ), valc( : ne ),     &
                        control, .FALSE., .TRUE., order = order,               &
                        inform_out = inform )
       CALL report( inform%num_neg == mc .AND. inform%matrix_rank == nc,       &
                    TRIM( lab ) // ', inertia' )
     END DO
   END DO
   DEALLOCATE( ptr, row, val )
   END SUBROUTINE case_panel_width

!  memory returned to the operating system after the factorization of a
!  node (a threshold of 1 byte releases it after every node, and 0 never
!  does); the factors must not be affected

   SUBROUTINE case_memory_release( )
   INTEGER( i8_ ), PARAMETER :: mrts( 3 ) = (/ 0_i8_, 1_i8_, 33554432_i8_ /)
   TYPE( SLBLT_control_type ) :: control
   TYPE( SLBLT_inform_type ) :: inform
   INTEGER( i8_ ), ALLOCATABLE :: ptr( : )
   INTEGER( ip_ ), ALLOCATABLE :: row( : )
   REAL( rp_ ), ALLOCATABLE :: val( : )
   INTEGER( ip_ ) :: ipm, it
   CHARACTER( LEN = 60 ) :: lab

   CALL quiet( control )
   CALL kkt( 300_ip_, 200_ip_, ptr, row, val )
   control%ordering = 1
   control%nemin = 8
   DO ipm = 1, 3
     control%pivot_method = ipm
     DO it = 1, 3
       control%memory_release_threshold = mrts( it )
       WRITE( lab, "( 'memory_release_threshold = ', I0,                      &
      &               ', pivot_method = ', I0 )" ) mrts( it ), ipm
       CALL full_solve( TRIM( lab ), 500_ip_, ptr, row, val, control,          &
                        .FALSE., .TRUE., inform_out = inform )
       CALL report( inform%num_neg == 200, TRIM( lab ) // ', inertia' )
     END DO
   END DO
   DEALLOCATE( ptr, row, val )
   END SUBROUTINE case_memory_release

!  the number of threads the BLAS may use while the factorization runs
!  several threads (0 leaves the BLAS unchanged); the factors must not be
!  affected

   SUBROUTINE case_blas_threads( )
   INTEGER( ip_ ), PARAMETER :: bts( 3 ) = (/ 0_ip_, 1_ip_, 2_ip_ /)
   TYPE( SLBLT_control_type ) :: control
   TYPE( SLBLT_inform_type ) :: inform
   INTEGER( i8_ ), ALLOCATABLE :: ptr( : )
   INTEGER( ip_ ), ALLOCATABLE :: row( : )
   REAL( rp_ ), ALLOCATABLE :: val( : )
   INTEGER( ip_ ) :: it
   CHARACTER( LEN = 60 ) :: lab

   CALL quiet( control )
   CALL kkt( 300_ip_, 200_ip_, ptr, row, val )
   control%ordering = 1
   control%nemin = 8
   DO it = 1, 3
     control%blas_threads = bts( it )
     WRITE( lab, "( 'blas_threads = ', I0 )" ) bts( it )
     CALL full_solve( TRIM( lab ), 500_ip_, ptr, row, val, control,            &
                      .FALSE., .TRUE., inform_out = inform )
     CALL report( inform%num_neg == 200, TRIM( lab ) // ', inertia' )
   END DO
   DEALLOCATE( ptr, row, val )
   END SUBROUTINE case_blas_threads

!  delayed pivots passed up a chain of nodes. Variables c_i (zero diagonal),
!  p_i and r_i, i = 1, ..., l, are ordered c_1, p_1, ..., c_l, p_l, r_1, ...,
!  r_l. The p_i form the chain tridiag( -1, 4, -1 ), each c_i is coupled to
!  p_i by 1e-6 and to r_i by 1, and r_i has diagonal 1. No pivot involving
!  c_i passes the threshold test until r_i is reached, so c_1, ..., c_j are
!  all delayed past p_j, and the root eliminates every c_i with r_i. Once a
!  parent has taken over its child's delayed columns, the child keeps only
!  the columns it eliminated; this checks that the solves still find all
!  they need. The inertia is l negative eigenvalues

   SUBROUTINE case_delay_chain( )
   INTEGER( ip_ ), PARAMETER :: l = 40, n = 3 * l
   REAL( rp_ ), PARAMETER :: coupling = 0.000001_rp_, four = 4.0_rp_
   TYPE( SLBLT_control_type ) :: control
   TYPE( SLBLT_inform_type ) :: inform
   INTEGER( i8_ ) :: ptr( n + 1 )
   INTEGER( ip_ ) :: row( 6 * l ), order( n ), i, ne
   REAL( rp_ ) :: val( 6 * l )

!  the lower triangle, by columns, in the order c_1, p_1, ..., r_l (that is,
!  c_i is column 2i-1, p_i is column 2i and r_i is column 2l+i)

   ne = 0
   DO i = 1, l
     ptr( 2 * i - 1 ) = INT( ne + 1, i8_ )
     ne = ne + 1
     row( ne ) = 2 * i - 1
     val( ne ) = zero
     ne = ne + 1
     row( ne ) = 2 * i
     val( ne ) = coupling
     ne = ne + 1
     row( ne ) = 2 * l + i
     val( ne ) = one
     ptr( 2 * i ) = INT( ne + 1, i8_ )
     ne = ne + 1
     row( ne ) = 2 * i
     val( ne ) = four
     IF ( i < l ) THEN
       ne = ne + 1
       row( ne ) = 2 * i + 2
       val( ne ) = - one
     END IF
   END DO
   DO i = 1, l
     ptr( 2 * l + i ) = INT( ne + 1, i8_ )
     ne = ne + 1
     row( ne ) = 2 * l + i
     val( ne ) = one
   END DO
   ptr( n + 1 ) = INT( ne + 1, i8_ )
   order = (/ ( i, i = 1, n ) /)

   CALL quiet( control )
   control%ordering = 0
   control%nemin = 1
   control%scaling = 0
   control%relative_pivot_tolerance = 0.01_rp_
   CALL full_solve( 'delays passed up a chain', n, ptr, row( : ne ),           &
                    val( : ne ), control, .FALSE., .TRUE., order = order,      &
                    inform_out = inform )
   CALL report( inform%num_neg == l .AND. inform%matrix_rank == n .AND.        &
                inform%num_delay >= l * ( l - 1 ) / 2,                         &
                'delays passed up a chain, inertia and delays' )
   END SUBROUTINE case_delay_chain

   SUBROUTINE case_small( )
   TYPE( SLBLT_akeep_type ) :: akeep
   TYPE( SLBLT_fkeep_type ) :: fkeep
   TYPE( SLBLT_control_type ) :: control
   TYPE( SLBLT_inform_type ) :: inform
   INTEGER( i8_ ), ALLOCATABLE :: ptr( : )
   INTEGER( ip_ ), ALLOCATABLE :: row( : )
   REAL( rp_ ), ALLOCATABLE :: val( : )
   INTEGER( ip_ ) :: flag
   CALL quiet( control )

!  diagonal matrix diag( 1, 1e-3, 1, 1e-3, ... ); with small = 1e-2 the tiny
!  pivots are treated as zero, so rank drops to n/2

   CALL tridiag( 10_ip_, one, zero, .FALSE., ptr, row, val )
   val( 3 : SIZE( val ) : 4 ) = 1.0E-3_rp_
   control%absolute_pivot_tolerance = 1.0E-2_rp_
   control%action = .TRUE.
   CALL SLBLT_analyse( .TRUE., 10_ip_, ptr, row, akeep, control, inform )
   CALL SLBLT_factor( .FALSE., val, akeep, fkeep, control, inform )
   CALL report( inform%status == SLBLT_WARNING_FACT_SINGULAR .AND.             &
                inform%matrix_rank == 5, 'small = 1e-2 zeroes 1e-3 pivots' )
   control%absolute_pivot_tolerance = HUGE( one )
   CALL SLBLT_factor( .FALSE., val, akeep, fkeep, control, inform )
   CALL report( inform%status == SLBLT_WARNING_FACT_SINGULAR .AND.             &
                inform%matrix_rank == 0, 'small = HUGE: all pivots zero' )
   control%absolute_pivot_tolerance = - one ! negative: behaves like 0
   CALL SLBLT_factor( .FALSE., val, akeep, fkeep, control, inform )
   CALL report( inform%status == 0 .AND. inform%matrix_rank == 10,             &
                'small < 0: full rank' )
   CALL SLBLT_free( akeep, fkeep, flag )
   END SUBROUTINE case_small

!  small <= 0 is replaced by TINY, so exact zero pivots are still rejected.
!  For a zero matrix factorized as one large front (nemin = 128), the blocked
!  kernels meet an all-zero block: with small <= 0 this used to select a pivot
!  column beyond the block, corrupting the pivot permutation (seen as wrong
!  results or a segmentation fault), or to divide by zero pivots

   SUBROUTINE case_small_nonpositive( )
   INTEGER( ip_ ), PARAMETER :: n = 64
   REAL( rp_ ), PARAMETER :: smalls( 2 ) = (/ 0.0_rp_, - 1.0_rp_ /)
   TYPE( SLBLT_akeep_type ) :: akeep
   TYPE( SLBLT_fkeep_type ) :: fkeep
   TYPE( SLBLT_control_type ) :: control
   TYPE( SLBLT_inform_type ) :: inform
   INTEGER( i8_ ), ALLOCATABLE :: ptr( : )
   INTEGER( ip_ ), ALLOCATABLE :: row( : )
   REAL( rp_ ), ALLOCATABLE :: val( : )
   REAL( rp_ ) :: x( n )
   INTEGER( ip_ ) :: flag, is, pm
   LOGICAL :: ok
   CHARACTER( LEN = 60 ) :: lab
   CALL quiet( control )
   CALL tridiag( n, zero, zero, .FALSE., ptr, row, val )
   control%nemin = 128
   control%action = .TRUE.
   DO is = 1, 2
     DO pm = 1, 3
       control%absolute_pivot_tolerance = smalls( is )
       control%pivot_method = pm
       WRITE( lab, "( 'zero matrix, small = ', F4.1, ', pivot_method = ',      &
      &               I0 )" ) smalls( is ), pm
       CALL SLBLT_analyse( .TRUE., n, ptr, row, akeep, control, inform )
       CALL SLBLT_factor( .FALSE., val, akeep, fkeep, control, inform )
       ok = inform%status == SLBLT_WARNING_FACT_SINGULAR .AND.                 &
            inform%matrix_rank == 0
       x = one
       CALL SLBLT_solve( x, akeep, fkeep, control, inform )
       ok = ok .AND. inform%status >= 0 .AND. ALL( x == zero )
       CALL report( ok, TRIM( lab ) )
       CALL SLBLT_free( akeep, fkeep, flag )
     END DO
   END DO
   END SUBROUTINE case_small_nonpositive

   SUBROUTINE case_blocking_and_threads( )
   TYPE( SLBLT_control_type ) :: control
   INTEGER( i8_ ), ALLOCATABLE :: ptr( : )
   INTEGER( ip_ ), ALLOCATABLE :: row( : )
   REAL( rp_ ), ALLOCATABLE :: val( : )
   INTEGER( ip_ ) :: k, n
   INTEGER( ip_ ), PARAMETER :: bs( 5 ) = (/ - 5, 0, 1, 3, 100000 /)
   CHARACTER( LEN = 60 ) :: lab
   CALL quiet( control )

!  tiny block sizes are very slow, so use a smaller matrix for these

   CALL kkt( 30_ip_, 20_ip_, ptr, row, val )
   n = 50
   control%nemin = 128
   DO k = 1, SIZE( bs )
     control%block_size = bs( k )
     WRITE( lab, "( 'block_size = ', I0 )" ) bs( k )
     CALL full_solve( TRIM( lab ), n, ptr, row, val, control, .FALSE., .TRUE. )
     control%pivot_method = 1
     CALL full_solve( TRIM( lab ) // ', aggressive APP', n, ptr, row, val,     &
                      control, .FALSE., .TRUE. )
     control%pivot_method = 2
   END DO
   control%block_size = 256
   CALL kkt( 300_ip_, 200_ip_, ptr, row, val )
   n = 500
   control%small_subtree_threshold = 0
   CALL full_solve( 'small_subtree_threshold = 0', n, ptr, row, val,           &
                    control, .FALSE., .TRUE. )
   control%small_subtree_threshold = HUGE( 1_long_ )
   CALL full_solve( 'small_subtree_threshold = HUGE', n, ptr, row, val,        &
                    control, .FALSE., .TRUE. )
   control%small_subtree_threshold = 4 * 10 ** 6
   control%multiplier = 1.0_rp_
   CALL full_solve( 'multiplier = 1.0', n, ptr, row, val, control, .FALSE.,    &
                    .TRUE. )
   control%multiplier = 10.0_rp_
   CALL full_solve( 'multiplier = 10.0', n, ptr, row, val, control, .FALSE.,   &
                    .TRUE. )
   END SUBROUTINE case_blocking_and_threads

!  the total number of threads used must not exceed omp_get_max_threads(),
!  which reflects OMP_NUM_THREADS; it used to be set from the number of cores
!  found in the machine topology, so OMP_NUM_THREADS was ignored

   SUBROUTINE case_thread_cap( )
   TYPE( SLBLT_control_type ) :: control
   TYPE( SLBLT_inform_type ) :: inform
   TYPE( SLBLT_akeep_type ) :: akeep
   TYPE( SLBLT_fkeep_type ) :: fkeep
   TYPE( TOPOLOGY_numa_region ) :: topology( 2 )
   INTEGER( i8_ ), ALLOCATABLE :: ptr( : )
   INTEGER( ip_ ), ALLOCATABLE :: row( : )
   REAL( rp_ ), ALLOCATABLE :: val( : )
   INTEGER( ip_ ) :: max_threads, flag
   REAL( rp_ ) :: xs( 50 ), b( 50 ), x( 50 )
   max_threads = 1
!$ max_threads = INT( omp_get_max_threads( ), KIND = ip_ )
   CALL quiet( control )
   CALL kkt( 30_ip_, 20_ip_, ptr, row, val )

!  the guessed topology

   CALL SLBLT_analyse( .TRUE., 50_ip_, ptr, row, akeep, control, inform,       &
                       val = val )
   CALL report( inform%status >= 0 .AND.                                       &
                SUM( akeep%topology( : )%nproc ) <= max_threads .AND.          &
                ALL( akeep%topology( : )%nproc >= 1 ),                         &
                'thread cap: guessed topology within omp_get_max_threads' )
   CALL SLBLT_free( akeep, fkeep, flag )

!  as if OMP_NUM_THREADS = 1

!$ CALL omp_set_num_threads( 1 )
   CALL SLBLT_analyse( .TRUE., 50_ip_, ptr, row, akeep, control, inform,       &
                       val = val )
   CALL report( inform%status >= 0 .AND. SIZE( akeep%topology ) == 1 .AND.     &
                SUM( akeep%topology( : )%nproc ) == 1,                         &
                'thread cap: one thread when only one is allowed' )
   CALL SLBLT_free( akeep, fkeep, flag )
!$ CALL omp_set_num_threads( INT( max_threads ) )

!  a user topology with two very large NUMA regions, kept separate, is cut
!  down to the threads available, with at least one thread per region

   topology( : )%nproc = 100000
   control%ignore_numa = .FALSE.
   CALL SLBLT_analyse( .TRUE., 50_ip_, ptr, row, akeep, control, inform,       &
                       val = val, topology = topology )
   CALL report( inform%status >= 0 .AND.                                       &
                SUM( akeep%topology( : )%nproc ) == max_threads .AND.          &
                ALL( akeep%topology( : )%nproc >= 1 ),                         &
                'thread cap: large user topology cut to the threads available' )

!  and the system is still solved correctly with the capped regions

   CALL make_solution( 50_ip_, xs )
   CALL symv( 50_ip_, ptr, row, val, xs, b )
   CALL SLBLT_factor( .FALSE., val, akeep, fkeep, control, inform )
   x = b
   IF ( inform%status >= 0 )                                                   &
     CALL SLBLT_solve( x, akeep, fkeep, control, inform )
   CALL report( inform%status >= 0 .AND.                                       &
                backward_error( 50_ip_, ptr, row, val, x, b ) <= tol,          &
                'thread cap: solved with the capped NUMA regions' )
   CALL SLBLT_free( akeep, fkeep, flag )
   END SUBROUTINE case_thread_cap

   SUBROUTINE case_printing( )
   TYPE( SLBLT_control_type ) :: control
   TYPE( SLBLT_inform_type ) :: inform
   INTEGER( i8_ ), ALLOCATABLE :: ptr( : )
   INTEGER( ip_ ), ALLOCATABLE :: row( : )
   REAL( rp_ ), ALLOCATABLE :: val( : )
   TYPE( SLBLT_akeep_type ) :: akeep
   TYPE( SLBLT_fkeep_type ) :: fkeep
   INTEGER( ip_ ) :: flag, lines, ios, lv
   INTEGER( ip_ ), PARAMETER :: out = 47
   INTEGER( ip_ ), PARAMETER :: levels( 3 ) = (/ 0_ip_, 1_ip_, 3_ip_ /)
   CHARACTER( LEN = 200 ) :: line
   CHARACTER( LEN = 60 ) :: lab
   CALL tridiag( 30_ip_, 4.0_rp_, one, .TRUE., ptr, row, val )

!  verbose printing to a scratch unit, including on an error path

   DO lv = 1, SIZE( levels )
     OPEN( out, STATUS = 'SCRATCH' )
     control%print_level = levels( lv )
     control%out = out
     control%error = out
     control%warning = out
     WRITE( lab, "( 'print_level = ', I0, ' to scratch unit' )" ) levels( lv )
     CALL full_solve( TRIM( lab ), 30_ip_, ptr, row, val, control, .FALSE.,    &
                      .TRUE. )
     control%ordering = 7                     ! provoke an error message
     CALL SLBLT_analyse( .TRUE., 30_ip_, ptr, row, akeep, control, inform )
     control%ordering = 1
     REWIND( out )
     lines = 0
     DO
       READ( out, "( A )", IOSTAT = ios ) line
       IF ( ios /= 0 ) EXIT
       lines = lines + 1
     END DO
     CLOSE( out )
     CALL report( lines > 0, TRIM( lab ) // ' produced output' )
   END DO

!  print_level = -1: nothing at all may be written, even for errors

   OPEN( out, STATUS = 'SCRATCH' )
   control%print_level = - 1
   control%ordering = 7
   CALL SLBLT_analyse( .TRUE., 30_ip_, ptr, row, akeep, control, inform )
   control%ordering = 1
   CALL SLBLT_factor( .FALSE., val, akeep, fkeep, control, inform )
   REWIND( out )
   READ( out, "( A )", IOSTAT = ios ) line
   CLOSE( out )
   CALL report( ios /= 0, 'print_level = -1 is silent on errors' )

!  negative units with high print level must not write anything / crash

   control%print_level = 3
   control%out = - 1
   control%error = - 1
   control%warning = - 1
   CALL full_solve( 'print_level = 3 with negative units', 30_ip_, ptr, row,   &
                    val, control, .FALSE., .TRUE. )
   CALL SLBLT_free( akeep, fkeep, flag )
   END SUBROUTINE case_printing

!  reuse of akeep/fkeep: analyse once, factor several different value sets;
!  re-analyse into a used akeep

   SUBROUTINE case_refactor_reuse( )
   TYPE( SLBLT_akeep_type ) :: akeep
   TYPE( SLBLT_fkeep_type ) :: fkeep
   TYPE( SLBLT_control_type ) :: control
   TYPE( SLBLT_inform_type ) :: inform
   INTEGER( i8_ ), ALLOCATABLE :: ptr( : )
   INTEGER( ip_ ), ALLOCATABLE :: row( : )
   REAL( rp_ ), ALLOCATABLE :: val( : ), v( : ), x( : ), b( : ), xs( : )
   INTEGER( ip_ ) :: flag, it, n
   LOGICAL :: ok
   CALL quiet( control )
   CALL kkt( 40_ip_, 25_ip_, ptr, row, val )
   n = 65
   ALLOCATE( v( SIZE( val ) ), x( n ), b( n ), xs( n ) )
   CALL make_solution( n, xs )
   CALL SLBLT_analyse( .TRUE., n, ptr, row, akeep, control, inform )
   ok = inform%status >= 0
   DO it = 1, 5
     v = val * REAL( it, rp_ )
     IF ( MOD( it, 2 ) == 0 ) v = - v
     CALL SLBLT_factor( .FALSE., v, akeep, fkeep, control, inform )
     ok = ok .AND. inform%status >= 0
     CALL symv( n, ptr, row, v, xs, b )
     x = b
     CALL SLBLT_solve( x, akeep, fkeep, control, inform )
     ok = ok .AND. inform%status >= 0 .AND.                                    &
          backward_error( n, ptr, row, v, x, b ) <= tol
   END DO
   CALL report( ok, 'refactorize 5 times with one analyse' )

!  re-analyse into the used akeep with a different matrix and size

   CALL tridiag( 17_ip_, 4.0_rp_, one, .TRUE., ptr, row, val )
   DEALLOCATE( x, b, xs ) ; ALLOCATE( x( 17 ), b( 17 ), xs( 17 ) )
   CALL SLBLT_analyse( .TRUE., 17_ip_, ptr, row, akeep, control, inform )
   CALL SLBLT_factor( .FALSE., val, akeep, fkeep, control, inform )
   CALL make_solution( 17_ip_, xs )
   CALL symv( 17_ip_, ptr, row, val, xs, b )
   x = b
   CALL SLBLT_solve( x, akeep, fkeep, control, inform )
   CALL report( inform%status >= 0 .AND.                                       &
                backward_error( 17_ip_, ptr, row, val, x, b ) <= tol,          &
                're-analyse used akeep with new matrix' )

!  switch the same fkeep between posdef and indefinite

   CALL tridiag( 17_ip_, 4.0_rp_, - one, .FALSE., ptr, row, val )
   CALL SLBLT_analyse( .TRUE., 17_ip_, ptr, row, akeep, control, inform )
   CALL SLBLT_factor( .TRUE., val, akeep, fkeep, control, inform )
   CALL SLBLT_factor( .FALSE., val, akeep, fkeep, control, inform )
   CALL symv( 17_ip_, ptr, row, val, xs, b )
   x = b
   CALL SLBLT_solve( x, akeep, fkeep, control, inform, job = 2_ip_ )
   CALL report( inform%status == 0,                                            &
                'posdef then indefinite factor in one fkeep' )
   CALL SLBLT_free( akeep, fkeep, flag )
   CALL report_flag( flag, 0_ip_, 'final free' )
   END SUBROUTINE case_refactor_reuse

!  minimal example of a delayed pivot crossing a subtree boundary:
!
!            x1   z    r
!      x1 [   4   0   -1 ]
!  A = z  [   0   0    1 ]      det( A ) = -4 (nonsingular)
!      r  [  -1   1    4 ]
!
!  z has a zero diagonal and is coupled only to r, so it must be delayed to
!  r's node and eliminated with r as a 2x2 pivot. With the natural order,
!  nemin = 1 and max_load_inbalance = 1.0 the tree is split so that z and r
!  lie in different subtrees, and the delay has to be passed from the child
!  subtree to its parent. This used to fail with GALAHAD_error_singular

   SUBROUTINE case_subtree_delay_3x3( )
   INTEGER( ip_ ), PARAMETER :: n = 3
   INTEGER( i8_ ) :: ptr( n + 1 ) = (/ 1_i8_, 3_i8_, 5_i8_, 6_i8_ /)
   INTEGER( ip_ ) :: row( 5 ) = (/ 1, 3, 2, 3, 3 /)
   REAL( rp_ ) :: val( 5 ) =                                                   &
     (/ 4.0_rp_, - 1.0_rp_, 0.0_rp_, 1.0_rp_, 4.0_rp_ /)
   REAL( rp_ ), PARAMETER :: xs( n ) = (/ 1.0_rp_, 2.0_rp_, 3.0_rp_ /)
   REAL( rp_ ), PARAMETER :: imbalance( 2 ) = (/ 1.0_rp_, 1.2_rp_ /)
   TYPE( SLBLT_akeep_type ) :: akeep
   TYPE( SLBLT_fkeep_type ) :: fkeep
   TYPE( SLBLT_control_type ) :: control
   TYPE( SLBLT_inform_type ) :: inform
   INTEGER( ip_ ) :: order( n ), flag, k, nparts
   REAL( rp_ ) :: x( n ), b( n )
   CHARACTER( LEN = 60 ) :: lab
   CALL quiet( control )
   control%ordering = 0
   control%nemin = 1
   CALL symv( n, ptr, row, val, xs, b )
   DO k = 1, 2
     control%max_load_inbalance = REAL( imbalance( k ) )
     WRITE( lab, "( '3x3 delay example, max_load_inbalance = ', F3.1 )" )      &
       imbalance( k )

!  SLBLT_analyse overwrites order with the pivot order used, so reset it

     order = (/ 1, 2, 3 /)
     CALL SLBLT_analyse( .TRUE., n, ptr, row, akeep, control, inform,          &
                         order = order )
     nparts = inform%nparts

!  the split case only tests the cross-subtree path if a split happens

     IF ( k == 1 ) CALL report( nparts == 2, TRIM( lab ) // ': 2 subtrees' )
     CALL SLBLT_factor( .FALSE., val, akeep, fkeep, control, inform )
     CALL report_flag( inform%status, GALAHAD_ok, TRIM( lab ) // ': factor' )
     CALL report( inform%num_delay == 1 .AND. inform%num_neg == 1 .AND.        &
                  inform%num_two == 1 .AND. inform%matrix_rank == n,           &
                  TRIM( lab ) // ': delays, inertia, rank' )
     x = b
     CALL SLBLT_solve( x, akeep, fkeep, control, inform )
     CALL report( inform%status == 0 .AND. MAXVAL( ABS( x - xs ) ) <= tol,     &
                  TRIM( lab ) // ': solution (1, 2, 3)' )
     CALL SLBLT_free( akeep, fkeep, flag )
   END DO
   END SUBROUTINE case_subtree_delay_3x3

!  subtree partitioning controls (NUMA handling and load imbalance)

   SUBROUTINE case_subtree_partition( )
   TYPE( SLBLT_control_type ) :: control
   INTEGER( i8_ ), ALLOCATABLE :: ptr( : )
   INTEGER( ip_ ), ALLOCATABLE :: row( : )
   REAL( rp_ ), ALLOCATABLE :: val( : )
   INTEGER( ip_ ) :: n
   CALL quiet( control )
   CALL kkt( 300_ip_, 200_ip_, ptr, row, val )
   n = 500
   control%nemin = 128
   control%max_load_inbalance = HUGE( 1.0 )
   CALL full_solve( 'max_load_inbalance = HUGE', n, ptr, row, val, control,    &
                    .FALSE., .TRUE. )
   control%max_load_inbalance = 1.2
   control%ignore_numa = .FALSE.
   CALL full_solve( 'ignore_numa = .false.', n, ptr, row, val, control,        &
                    .FALSE., .TRUE. )
   control%ignore_numa = .TRUE.

!  SPD matrix split into several subtrees (no delayed pivots)

   CALL tridiag( n, 4.0_rp_, - one, .FALSE., ptr, row, val )
   control%max_load_inbalance = 1.0
   CALL full_solve( 'max_load_inbalance = 1.0, SPD', n, ptr, row, val,         &
                    control, .TRUE., .TRUE. )

!  KKT matrix split into several subtrees (delays cross subtree boundaries)

   CALL kkt( 300_ip_, 200_ip_, ptr, row, val )
   CALL full_solve( 'max_load_inbalance = 1.0, KKT', n, ptr, row, val,         &
                    control, .FALSE., .TRUE. )
   END SUBROUTINE case_subtree_partition



!  the high-level interface (SMT_type input in each storage format, and the
!  enquire, alter_d and part_solve procedures)

   SUBROUTINE case_high_level( )
   INTEGER( ip_ ), PARAMETER :: nh = 5
   TYPE( SMT_type ) :: matrix
   TYPE( SLBLT_data_type ) :: data
   TYPE( SLBLT_control_type ) :: control
   TYPE( SLBLT_inform_type ) :: inform
   REAL( rp_ ) :: a( nh, nh ), xs( nh ), b( nh ), x( nh ), x2( nh, 2 )
   REAL( rp_ ) :: dd( 2, nh )
   INTEGER( ip_ ) :: perm( nh ), perm_out( nh ), pivots( nh ), i, j, f
   CHARACTER( LEN = 17 ), DIMENSION( 4 ) :: fmt = (/ 'COORDINATE       ',      &
     'SPARSE_BY_ROWS   ', 'SPARSE_BY_COLUMNS', 'DENSE            ' /)

!  the indefinite matrix used by the main test (lower triangle), with
!  solution xs. As a( 4, 4 ) is missing from the sparse formats, a
!  warning ( status > 0 ) is expected

   a = zero
   a( 1, 1 ) = 2.0_rp_ ; a( 2, 1 ) = 3.0_rp_ ; a( 3, 2 ) = 4.0_rp_
   a( 5, 2 ) = 6.0_rp_ ; a( 3, 3 ) = 1.0_rp_ ; a( 4, 3 ) = 5.0_rp_
   a( 5, 5 ) = 1.0_rp_
   DO i = 1, nh
     xs( i ) = REAL( i, rp_ )
   END DO
   b = dense_symv( a, xs )

!  each storage format, with one and two right-hand sides

   DO f = 1, 4
     CALL SLBLT_initialize( data, control, inform )
     CALL quiet( control )
     CALL fill_smt( fmt( f ), a, matrix )
     CALL SLBLT_analyse( matrix, data, control, inform )
     CALL SLBLT_factorize( matrix, data, control, inform )
     x = b
     CALL SLBLT_solve( matrix, x, data, control, inform )
     CALL report( inform%status >= GALAHAD_ok .AND.                            &
                  MAXVAL( ABS( x - xs ) ) <= loose,                            &
                  'high-level ' // TRIM( fmt( f ) ) // ', one rhs' )
     x2( :, 1 ) = b ; x2( :, 2 ) = 2.0_rp_ * b
     CALL SLBLT_solve( matrix, x2, data, control, inform )
     CALL report( inform%status >= GALAHAD_ok .AND.                            &
                  MAXVAL( ABS( x2( :, 1 ) - xs ) ) <= loose .AND.              &
                  MAXVAL( ABS( x2( :, 2 ) - 2.0_rp_ * xs ) ) <= loose,         &
                  'high-level ' // TRIM( fmt( f ) ) // ', two rhs' )
     CALL SLBLT_terminate( data, control, inform )
     CALL SPACE_dealloc_smt_type( matrix, i, j )
   END DO

!  entries given in the upper triangle are treated as lower-triangular ones

   CALL SLBLT_initialize( data, control, inform )
   CALL quiet( control )
   CALL fill_smt( 'COORDINATE', TRANSPOSE( a ), matrix, upper = .TRUE. )
   CALL SLBLT_analyse( matrix, data, control, inform )
   CALL SLBLT_factorize( matrix, data, control, inform )
   x = b
   CALL SLBLT_solve( matrix, x, data, control, inform )
   CALL report( inform%status >= GALAHAD_ok .AND.                              &
                MAXVAL( ABS( x - xs ) ) <= loose,                              &
                'high-level COORDINATE, upper triangle' )

!  a user-supplied pivot order is returned by enquire

   DO i = 1, nh
     perm( i ) = nh + 1 - i
   END DO
   CALL SLBLT_analyse( matrix, data, control, inform, PERM = perm )
   CALL SLBLT_factorize( matrix, data, control, inform )
   CALL SLBLT_enquire( data, inform, PERM = perm_out )
   CALL report( inform%status >= GALAHAD_ok .AND.                              &
                ALL( perm_out == perm ), 'high-level PERM returned' )

!  partial solves L, D and U reproduce a full solve

   x = b
   CALL SLBLT_part_solve( 'L', x, data, control, inform )
   CALL SLBLT_part_solve( 'D', x, data, control, inform )
   CALL SLBLT_part_solve( 'U', x, data, control, inform )
   CALL report( inform%status >= GALAHAD_ok .AND.                              &
                MAXVAL( ABS( x - xs ) ) <= loose, 'high-level part_solve' )
   x2( :, 1 ) = b ; x2( :, 2 ) = b
   CALL SLBLT_part_solve( 'L', x2, data, control, inform )
   CALL SLBLT_part_solve( 'B', x2, data, control, inform )
   CALL SLBLT_part_solve( 'U', x2, data, control, inform )
   CALL report( inform%status >= GALAHAD_ok .AND.                              &
                MAXVAL( ABS( x2( :, 2 ) - xs ) ) <= loose,                     &
                'high-level part_solve, two rhs' )
   CALL SLBLT_part_solve( 'S', x, data, control, inform )
   CALL report_flag( inform%status, GALAHAD_error_factorization_type,          &
                     'high-level part_solve S when indefinite' )
   CALL SLBLT_part_solve( 'Q', x, data, control, inform )
   CALL report_flag( inform%status, GALAHAD_error_restrictions,                &
                     'high-level part_solve with unknown part' )

!  re-installing the computed D leaves the solution unchanged, while the
!  pivots form a signed permutation

   CALL SLBLT_enquire( data, inform, PIVOTS = pivots, D = dd )
   CALL report( inform%status >= GALAHAD_ok .AND.                              &
                SUM( ABS( pivots ) ) == nh * ( nh + 1 ) / 2,                   &
                'high-level enquire PIVOTS and D' )
   CALL SLBLT_alter_d( data, dd, inform )
   x = b
   CALL SLBLT_solve( matrix, x, data, control, inform )
   CALL report( inform%status >= GALAHAD_ok .AND.                              &
                MAXVAL( ABS( x - xs ) ) <= loose, 'high-level alter_d' )
   CALL SLBLT_terminate( data, control, inform )
   CALL SPACE_dealloc_smt_type( matrix, i, j )

!  a positive-definite diagonal matrix

   CALL SLBLT_initialize( data, control, inform )
   CALL quiet( control )
   a = zero
   DO i = 1, nh
     a( i, i ) = REAL( i + 1, rp_ )
   END DO
   CALL fill_smt( 'DIAGONAL', a, matrix )
   control%posdef = .TRUE.
   CALL SLBLT_analyse( matrix, data, control, inform )
   CALL SLBLT_factorize( matrix, data, control, inform )
   b = dense_symv( a, xs )
   x = b
   CALL SLBLT_solve( matrix, x, data, control, inform )
   CALL report( inform%status >= GALAHAD_ok .AND.                              &
                MAXVAL( ABS( x - xs ) ) <= loose, 'high-level DIAGONAL' )
   CALL SLBLT_terminate( data, control, inform )
   CALL SPACE_dealloc_smt_type( matrix, i, j )

!  a positive-definite tridiagonal matrix: solves with P L sqrt(B)

   CALL SLBLT_initialize( data, control, inform )
   CALL quiet( control )
   a = zero
   DO i = 1, nh
     a( i, i ) = 4.0_rp_
     IF ( i < nh ) a( i + 1, i ) = - one
   END DO
   CALL fill_smt( 'SPARSE_BY_ROWS', a, matrix )
   control%posdef = .TRUE.
   CALL SLBLT_analyse( matrix, data, control, inform )
   CALL SLBLT_factorize( matrix, data, control, inform )
   b = dense_symv( a, xs )
   x = b
   CALL SLBLT_part_solve( 'S', x, data, control, inform )
   CALL SLBLT_part_solve( 'D', x, data, control, inform )
   CALL SLBLT_part_solve( 'U', x, data, control, inform )
   CALL report( inform%status >= GALAHAD_ok .AND.                              &
                MAXVAL( ABS( x - xs ) ) <= loose,                              &
                'high-level posdef part_solve S, D, U' )
   CALL SLBLT_enquire( data, inform, PIVOTS = pivots )
   CALL report_flag( inform%status, GALAHAD_error_access_pivots,               &
                     'high-level posdef enquire PIVOTS' )
   CALL SLBLT_enquire( data, inform, D = dd )
   CALL report( inform%status >= GALAHAD_ok .AND. ALL( dd( 2, : ) == zero ),   &
                'high-level posdef enquire D' )
   CALL SLBLT_terminate( data, control, inform )

!  wrong call sequences and storage schemes

   CALL SLBLT_initialize( data, control, inform )
   CALL quiet( control )
   CALL SLBLT_factorize( matrix, data, control, inform )
   CALL report_flag( inform%status, GALAHAD_error_call_order,                  &
                     'high-level factorize before analyse' )
   CALL SLBLT_solve( matrix, x, data, control, inform )
   CALL report_flag( inform%status, GALAHAD_error_call_order,                  &
                     'high-level solve before factorize' )
   CALL SLBLT_analyse( matrix, data, control, inform )
   CALL SLBLT_solve( matrix, x, data, control, inform )
   CALL report_flag( inform%status, GALAHAD_error_call_order,                  &
                     'high-level solve after analyse only' )
   CALL SPACE_dealloc_smt_type( matrix, i, j )
   CALL SMT_put( matrix%type, 'UNKNOWN', i )
   matrix%n = nh
   CALL SLBLT_analyse( matrix, data, control, inform )
   CALL report_flag( inform%status, GALAHAD_error_unknown_storage,             &
                     'high-level unknown storage scheme' )
   matrix%n = - 1
   CALL SMT_put( matrix%type, 'DIAGONAL', i )
   CALL SLBLT_analyse( matrix, data, control, inform )
   CALL report_flag( inform%status, GALAHAD_error_restrictions,                &
                     'high-level n < 0' )
   CALL SLBLT_terminate( data, control, inform )
   CALL SPACE_dealloc_smt_type( matrix, i, j )
   END SUBROUTINE case_high_level

!  store the lower triangle of the dense symmetric matrix a in matrix,
!  using the storage scheme fmt (with upper, the upper triangle of a
!  in coordinate form)

   SUBROUTINE fill_smt( fmt, a, matrix, upper )
   CHARACTER( * ), INTENT( IN ) :: fmt
   REAL( rp_ ), INTENT( IN ) :: a( :, : )
   TYPE( SMT_type ), INTENT( INOUT ) :: matrix
   LOGICAL, OPTIONAL, INTENT( IN ) :: upper
   INTEGER( ip_ ) :: n, i, j, k, ne, st
   LOGICAL :: up
   up = .FALSE.
   IF ( PRESENT( upper ) ) up = upper
   n = INT( SIZE( a, 1 ), ip_ )
   matrix%n = n
   CALL SMT_put( matrix%type, fmt, st )
   ne = 0
   DO j = 1, n
     DO i = 1, n
       IF ( ( up .AND. i <= j ) .OR. ( .NOT. up .AND. i >= j ) ) THEN
         IF ( a( i, j ) /= zero ) ne = ne + 1
       END IF
     END DO
   END DO
   SELECT CASE ( fmt )
   CASE ( 'COORDINATE' )
     matrix%ne = ne
     ALLOCATE( matrix%row( ne ), matrix%col( ne ), matrix%val( ne ) )
     k = 0
     DO j = 1, n
       DO i = 1, n
         IF ( ( up .AND. i <= j ) .OR. ( .NOT. up .AND. i >= j ) ) THEN
           IF ( a( i, j ) /= zero ) THEN
             k = k + 1
             matrix%row( k ) = i ; matrix%col( k ) = j
             matrix%val( k ) = a( i, j )
           END IF
         END IF
       END DO
     END DO
   CASE ( 'SPARSE_BY_ROWS' )
     ALLOCATE( matrix%ptr( n + 1 ), matrix%col( ne ), matrix%val( ne ) )
     k = 0
     DO i = 1, n
       matrix%ptr( i ) = k + 1
       DO j = 1, i
         IF ( a( i, j ) /= zero ) THEN
           k = k + 1
           matrix%col( k ) = j ; matrix%val( k ) = a( i, j )
         END IF
       END DO
     END DO
     matrix%ptr( n + 1 ) = k + 1
   CASE ( 'SPARSE_BY_COLUMNS' )
     ALLOCATE( matrix%ptr( n + 1 ), matrix%row( ne ), matrix%val( ne ) )
     k = 0
     DO j = 1, n
       matrix%ptr( j ) = k + 1
       DO i = j, n
         IF ( a( i, j ) /= zero ) THEN
           k = k + 1
           matrix%row( k ) = i ; matrix%val( k ) = a( i, j )
         END IF
       END DO
     END DO
     matrix%ptr( n + 1 ) = k + 1
   CASE ( 'DENSE' )
     ALLOCATE( matrix%val( n * ( n + 1 ) / 2 ) )
     k = 0
     DO i = 1, n
       DO j = 1, i
         k = k + 1
         matrix%val( k ) = a( i, j )
       END DO
     END DO
   CASE ( 'DIAGONAL' )
     ALLOCATE( matrix%val( n ) )
     DO i = 1, n
       matrix%val( i ) = a( i, i )
     END DO
   END SELECT
   END SUBROUTINE fill_smt

!  y = A x for the symmetric matrix A whose lower triangle is in a

   FUNCTION dense_symv( a, x ) RESULT( y )
   REAL( rp_ ), INTENT( IN ) :: a( :, : ), x( : )
   REAL( rp_ ) :: y( SIZE( x ) )
   INTEGER( ip_ ) :: i, j
   y = zero
   DO j = 1, SIZE( x )
     DO i = 1, SIZE( x )
       IF ( i >= j ) THEN
         y( i ) = y( i ) + a( i, j ) * x( j )
         IF ( i > j ) y( j ) = y( j ) + a( i, j ) * x( i )
       END IF
     END DO
   END DO
   END FUNCTION dense_symv

   END PROGRAM GALAHAD_SLBLT_test_program
