! THIS VERSION: GALAHAD 5.6 - 2027-01-02 AT 09:42 GMT.
! SPDX-License-Identifier: BSD-3-Clause

#include "galahad_modules.h"

   PROGRAM GALAHAD_SLS_test_program
   USE GALAHAD_KINDS_precision
   USE GALAHAD_SYMBOLS
   USE GALAHAD_SLS_precision
   IMPLICIT NONE
   TYPE ( SMT_type ) :: matrix
   TYPE ( SLS_data_type ) :: data
   TYPE ( SLS_control_type ) control
   TYPE ( SLS_inform_type ) :: inform
   INTEGER ( KIND = ip_ ) :: i, ordering, scaling, solver, type, s
   INTEGER ( KIND = ip_ ) :: iord, n_pord, pord_list( 2 )
   CHARACTER ( LEN = 32 ) :: pastix_ord_env
   LOGICAL :: mpi_flag
   INTEGER ( KIND = ip_ ), PARAMETER :: n = 5, ne  = 7
   INTEGER ( KIND = ip_ ), PARAMETER :: sils = 1
   INTEGER ( KIND = ip_ ), PARAMETER :: ma57 = 2
   INTEGER ( KIND = ip_ ), PARAMETER :: ma77 = 3
   INTEGER ( KIND = ip_ ), PARAMETER :: ma86 = 4
   INTEGER ( KIND = ip_ ), PARAMETER :: ma87 = 5
   INTEGER ( KIND = ip_ ), PARAMETER :: ma97 = 6
   INTEGER ( KIND = ip_ ), PARAMETER :: pardiso = 7
   INTEGER ( KIND = ip_ ), PARAMETER :: mkl_pardiso = 8
   INTEGER ( KIND = ip_ ), PARAMETER :: wsmp = 9
   INTEGER ( KIND = ip_ ), PARAMETER :: pastix = 10
   INTEGER ( KIND = ip_ ), PARAMETER :: mumps = 11
   INTEGER ( KIND = ip_ ), PARAMETER :: potr = 12
   INTEGER ( KIND = ip_ ), PARAMETER :: sytr = 13
   INTEGER ( KIND = ip_ ), PARAMETER :: pbtr = 14
   INTEGER ( KIND = ip_ ), PARAMETER :: slblt = 15
   INTEGER ( KIND = ip_ ), PARAMETER :: smf = 16
   INTEGER ( KIND = ip_ ), PARAMETER :: all = smf
   INTEGER ( KIND = ip_ ) :: ORDER( n )
   REAL ( KIND = rp_ ) :: B( n ), X( n ), B2( n, 2 ), X2( n, 2 ), D( 2, n )
   REAL ( KIND = rp_ ) :: B_diag( n )
   INTEGER ( KIND = ip_ ) :: k, nnz_b, nnz_x, errors, ref_status
   TYPE ( SLS_data_type ) :: fdata
   TYPE ( SLS_control_type ) :: fcontrol, default_control
   TYPE ( SLS_inform_type ) :: finform
   INTEGER ( KIND = ip_ ) :: INDEX_b( n ), INDEX_x( n )
   REAL ( KIND = rp_ ) :: XS( n ), Y( n ), err, tol
   CHARACTER ( LEN = 5 ), DIMENSION( 4 ) :: fwd_solver =                      &
     (/ 'potr ', 'sytr ', 'slblt', 'smf  ' /)
   INTEGER ( KIND = ip_ ) :: PIV4( 4 )
   INTEGER ( KIND = ip_ ), DIMENSION( 4 ), PARAMETER :: PERM4 = (/ 2, 4, 1, 3 /)
   REAL ( KIND = rp_ ), DIMENSION( 4 ), PARAMETER ::                          &
     B4 = (/ 1.0_rp_, 2.0_rp_, 4.0_rp_, 3.0_rp_ /)
   REAL ( KIND = rp_ ) :: X4( 4 ), W4( 4 ), Y4( 4 ), Z4( 4 ), D4( 2, 4 ), temp
   INTEGER ( KIND = ip_ ) :: PIV5( n ), PIV5_ref( n )
   CHARACTER ( LEN = 5 ), DIMENSION( 3 ) :: amd_solver =                      &
     (/ 'sytr ', 'slblt', 'ma57 ' /)
   CHARACTER ( LEN = 5 ), DIMENSION( 2 ) :: initial_solver =                  &
     (/ 'pbtr ', 'slblt' /)
   CHARACTER ( LEN = 4 ), DIMENSION( 2 ) :: scale_first =                     &
     (/ 'sytr', 'ma57' /)
   CHARACTER ( LEN = 4 ), DIMENSION( 2 ) :: scale_then =                      &
     (/ 'ma57', 'sils' /)
   REAL ( KIND = rp_ ) :: smin_ref, smax_ref
   INTEGER ( KIND = ip_ ), DIMENSION( ne ) :: row = (/ 1, 2, 2, 3, 3, 4, 5 /)
   INTEGER ( KIND = ip_ ), DIMENSION( ne ) :: col = (/ 1, 1, 5, 2, 3, 3, 5 /)
   INTEGER ( KIND = ip_ ), DIMENSION( n + 1 ) :: ptr = (/ 1, 2, 4, 6, 7, 8 /)
   REAL ( KIND = rp_ ), DIMENSION( ne ) ::                                     &
     val = (/ 2.0_rp_, 3.0_rp_, 6.0_rp_, 4.0_rp_, 1.0_rp_, 5.0_rp_, 1.0_rp_ /)
   REAL ( KIND = rp_ ), DIMENSION( n * ( n + 1 ) / 2 ) ::                      &
     dense = (/ 2.0_rp_, 3.0_rp_, 0.0_rp_, 0.0_rp_, 4.0_rp_, 1.0_rp_, 0.0_rp_, &
                0.0_rp_, 5.0_rp_, 0.0_rp_, 0.0_rp_, 6.0_rp_, 0.0_rp_, 0.0_rp_, &
                1.0_rp_ /)
   REAL ( KIND = rp_ ), DIMENSION( n ) ::                                      &
     rhs = (/ 8.0_rp_,  45.0_rp_,  31.0_rp_,  15.0_rp_,  17.0_rp_ /)
   REAL ( KIND = rp_ ), DIMENSION( n ) ::                                      &
     SOL = (/ 1.0_rp_,  2.0_rp_,  3.0_rp_,  4.0_rp_,  5.0_rp_ /)
   INTEGER ( KIND = ip_ ), DIMENSION( ne ) :: drow = (/ 1, 2, 3, 3, 4, 5, 5 /)
   INTEGER ( KIND = ip_ ), DIMENSION( ne ) :: dcol = (/ 1, 2, 2, 3, 4, 1, 5 /)
   INTEGER ( KIND = ip_ ), DIMENSION( n + 1 ) :: dptr = (/ 1, 2, 3, 5, 6, 8 /)
   REAL ( KIND = rp_ ), DIMENSION( ne ) ::                                     &
     dval = (/ 6.0_rp_, 7.0_rp_, 2.0_rp_, 3.0_rp_, 4.0_rp_, 1.0_rp_, 5.0_rp_ /)
   REAL ( KIND = rp_ ), DIMENSION( n * ( n + 1 ) / 2 ) ::                      &
     ddense = (/ 6.0_rp_, 0.0_rp_, 7.0_rp_, 0.0_rp_, 2.0_rp_, 3.0_rp_, 0.0_rp_,&
                 0.0_rp_, 0.0_rp_, 4.0_rp_, 1.0_rp_, 0.0_rp_, 0.0_rp_, 0.0_rp_,&
                 5.0_rp_ /)
   REAL ( KIND = rp_ ), DIMENSION( n ) ::                                      &
     drhs = (/ 11.0_rp_,  20.0_rp_,  13.0_rp_,  16.0_rp_,  26.0_rp_ /)

! Remove any stale HSL out-of-core scratch files (fixed names, used by MA77)
! left by an earlier run so that successive precisions do not clash on their
! direct-access record length
   OPEN( 77, FILE = 'factor_integer_ooc', STATUS = 'OLD', IOSTAT = s )
   IF ( s == 0 ) CLOSE( 77, STATUS = 'DELETE' )
   OPEN( 77, FILE = 'factor_real_ooc', STATUS = 'OLD', IOSTAT = s )
   IF ( s == 0 ) CLOSE( 77, STATUS = 'DELETE' )
   OPEN( 77, FILE = 'work_real_ooc', STATUS = 'OLD', IOSTAT = s )
   IF ( s == 0 ) CLOSE( 77, STATUS = 'DELETE' )
   OPEN( 77, FILE = 'work_indefinite_ooc', STATUS = 'OLD', IOSTAT = s )
   IF ( s == 0 ) CLOSE( 77, STATUS = 'DELETE' )

! Choose optional ordering
   DO i = 1, n
     ORDER( i ) = n - i + 1
   END DO
! Read matrix order and number of entries
!  DO type = 1, 3   ! all
   DO type = 1, 1   ! coordinate
!  DO type = 2, 2   ! row-wise
!  DO type = 3, 3   ! dense
! Allocate arrays of appropriate sizes
     SELECT CASE( type )
     CASE ( 1 )
       write(6,"( ' coordinate storage ' )" )
       CALL SMT_put( matrix%type, 'COORDINATE', s )
       ALLOCATE( matrix%val( ne ), matrix%row( ne ), matrix%col( ne ) )
     CASE ( 2 )
       write(6,"( ' sparse by rows storage ' )" )
       ALLOCATE( matrix%val( ne ), matrix%ptr( n + 1 ), matrix%col( ne ) )
       CALL SMT_put( matrix%type, 'SPARSE_BY_ROWS', s )
     CASE ( 3 )
       write(6,"( ' dense storage ' )" )
       ALLOCATE( matrix%val( n * ( n + 1 ) / 2 ) )
       CALL SMT_put( matrix%type, 'DENSE', s )
     END SELECT
     matrix%n = n
!  GO TO 1

!  test external ordering strategies

!    DO ordering = 1, 0 ! none
     DO ordering = 1, 3 ! all orderings
!    DO ordering = 1, 1 ! default ordering
!    DO ordering = 2, 2 ! computed ordering
!    DO ordering = 3, 3 ! provided ordering
       IF ( ordering == 1 ) THEN
         write(6,"( '  default ordering' )" )
       ELSE IF ( ordering == 2 ) THEN
         write(6,"( '  computed ordering' )" )
       ELSE
         write(6,"( '  provided ordering' )" )
       END IF
       WRITE( 6,                                                               &
          "( '       solver  1 RHS  1 refine  >1 RHS    >1 refine  partial')" )
!      DO solver = 1, 0    ! none
       DO solver = 1, all  ! all
!      DO solver = 2, 6    ! all hsl
!      DO solver = 11, 13  ! all lapack
!      DO solver = 1, 1    ! sils
!      DO solver = 2, 2    ! ma57
!      DO solver = 3, 3    ! ma77
!      DO solver = 4, 4    ! ma86
!      DO solver = 5, 5    ! ma87
!      DO solver = 6, 6    ! ma97
!      DO solver = 7, 7    ! pardiso
!      DO solver = 8, 8    ! mkl_pardiso
!      DO solver = 9, 9    ! wsmp
!      DO solver = 10, 10  ! pastix
!      DO solver = 11, 11  ! mumps
!      DO solver = 12, 12  ! potr
!      DO solver = 13, 13  ! sytr
!      DO solver = 14, 14  ! pbtr
!      DO solver = 15, 15  ! slblt
!      DO solver = 16, 16  ! smf

!        IF ( solver == ma57 .OR. solver == ma86 .OR. solver == ma87 ) CYCLE
         SELECT CASE( solver )
         CASE ( sils, ma57, ma77, ma86, ma97, pardiso, mkl_pardiso,            &
                wsmp, pastix, mumps, sytr, slblt, smf ) ! indefinite
! assign the matrix and right-hand side
           SELECT CASE( type )
           CASE ( 1 )
             matrix%ne = ne
             matrix%row = row
             matrix%col = col
             matrix%val = val
           CASE ( 2 )
             matrix%col = col
             matrix%val = val
             matrix%ptr = ptr
           CASE ( 3 )
             matrix%val = dense
           CASE ( 4 )
             matrix%val = rhs
           END SELECT
           B = rhs
         CASE ( ma87, potr, pbtr ) ! positive-definite matrix
           SELECT CASE( type )
           CASE ( 1 )
             matrix%ne = ne
             matrix%row = drow
             matrix%col = dcol
             matrix%val = dval
           CASE ( 2 )
             matrix%col = dcol
             matrix%val = dval
             matrix%ptr = dptr
           CASE ( 3 )
             matrix%val = ddense
           CASE ( 4 )
             matrix%val = drhs
           END SELECT
           B = drhs
         END SELECT
         CALL SLS_terminate( data, control, inform )
! Initialize the structures
         IF ( solver == sils ) THEN
           WRITE( 6, "( '         sils ' )", advance = 'no' )
           CALL SLS_initialize( 'sils', data, control, inform )
         ELSE IF ( solver == ma57 ) THEN
           WRITE( 6, "( '         ma57 ' )", advance = 'no' )
           CALL SLS_initialize( 'ma57', data, control, inform )
        ELSE IF ( solver == ma77 ) THEN
           WRITE( 6, "( '         ma77 ' )", advance = 'no' )
           CALL SLS_initialize( 'ma77', data, control, inform )
         ELSE IF ( solver == ma86 ) THEN
           WRITE( 6, "( '         ma86 ' )", advance = 'no' )
           CALL SLS_initialize( 'ma86', data, control, inform )
         ELSE IF ( solver == ma87 ) THEN
           WRITE( 6, "( '         ma87 ' )", advance = 'no' )
           CALL SLS_initialize( 'ma87', data, control, inform )
         ELSE IF ( solver == ma97 ) THEN
           WRITE( 6, "( '         ma97 ' )", advance = 'no' )
           CALL SLS_initialize( 'ma97', data, control, inform )
         ELSE IF ( solver == pardiso ) THEN
           WRITE( 6, "( '      pardiso ' )", advance = 'no' )
           CALL SLS_initialize( 'pardiso', data, control, inform )
         ELSE IF ( solver == mkl_pardiso ) THEN
           WRITE( 6, "( '  mkl_pardiso ' )", advance = 'no' )
           CALL SLS_initialize( 'mkl_pardiso', data, control, inform )
         ELSE IF ( solver == wsmp ) THEN
           WRITE( 6, "( '         wsmp ' )", advance = 'no' )
           CALL SLS_initialize( 'wsmp', data, control, inform )
         ELSE IF ( solver == pastix ) THEN
           WRITE( 6, "( '       pastix ' )", advance = 'no' )
           CALL SLS_initialize( 'pastix', data, control, inform )
         ELSE IF ( solver == mumps ) THEN
           WRITE( 6, "( '        mumps ' )", advance = 'no' )
           CALL SLS_initialize( 'mumps', data, control, inform )
         ELSE IF ( solver == potr ) THEN
           WRITE( 6, "( '         potr ' )", advance = 'no' )
           CALL SLS_initialize( 'potr', data, control, inform )
         ELSE IF ( solver == sytr ) THEN
           WRITE( 6, "( '         sytr ' )", advance = 'no' )
           CALL SLS_initialize( 'sytr', data, control, inform )
         ELSE IF ( solver == pbtr ) THEN
           WRITE( 6, "( '         pbtr ' )", advance = 'no' )
           CALL SLS_initialize( 'pbtr', data, control, inform )
         ELSE IF ( solver == slblt ) THEN
           WRITE( 6, "( '        slblt ' )", advance = 'no' )
           CALL SLS_initialize( 'slblt', data, control, inform )
         ELSE IF ( solver == smf ) THEN
           WRITE( 6, "( '          smf ' )", advance = 'no' )
           CALL SLS_initialize( 'smf', data, control, inform )
         END IF
         control%scaling = 0
! Analyse
!write(6,*) ' analyse '
!control%print_level = 11
         IF ( ordering == 3 ) THEN
           CALL SLS_analyse( matrix, data, control, inform, PERM = ORDER )
         ELSE
           IF ( ordering == 2 ) THEN
             IF ( solver == pbtr ) THEN
               control%ordering = 6
             ELSE
               control%ordering = 3
!              control%ordering = 7
             END IF
           ELSE
             control%ordering = 0
           END IF
           CALL SLS_analyse( matrix, data, control, inform )
         END IF
!stop
         IF ( inform%status == GALAHAD_unavailable_option .OR.                 &
              inform%status == GALAHAD_error_unknown_solver ) THEN
           WRITE( 6, "( '  none ' )", advance = 'no' )
           WRITE( 6, "( '' )" )
           CYCLE
         ELSE IF ( inform%status == GALAHAD_error_mc64 .OR.                    &
                   inform%status == GALAHAD_error_mc77 ) THEN
           WRITE( 6, "( '  ordering unavailable ' )", advance = 'no' )
           WRITE( 6, "( '' )" )
           CYCLE
         ELSE IF ( inform%status < 0 ) THEN
           WRITE( 6, "( '  fail in analyse, status = ', i0 )",                 &
                  advance = 'no' ) inform%status
           WRITE( 6, "( '' )" )
!stop ! *********
           CYCLE
         END IF
! Factorize
!write(6,*) ' factorize '
         CALL SLS_factorize( matrix, data, control, inform )
!write(6,*) ' status - ', inform%status
         IF ( inform%status == GALAHAD_error_unknown_solver ) THEN
           WRITE( 6, "( '  none ' )", advance = 'no' )
           WRITE( 6, "( '' )" )
           CYCLE
         ELSE IF ( inform%status == GALAHAD_error_mc64 .OR.                    &
                   inform%status == GALAHAD_error_mc77 ) THEN
           WRITE( 6, "( '  ordering unavailable ' )", advance = 'no' )
           WRITE( 6, "( '' )" )
           CYCLE
         ELSE IF ( inform%status < 0 ) THEN
           WRITE( 6, "( '  fail in factorize, status = ', I0 )",               &
                  advance = 'no' ) inform%status
           WRITE( 6, "( '' )" )
           CYCLE
         END IF
! Solve without refinement
         control%max_iterative_refinements = 0
         X = B
!write(6,*) ' solve 1 RHS'
         CALL SLS_solve( matrix, X, data, control, inform )
!write(6,"( ' X = ', 5ES10.2 )" ) X( 1 : n )
!write(6,*) ' status - ', inform%status
         IF ( MAXVAL( ABS( X( 1 : n ) - SOL( 1: n ) ) )                        &
                 <= EPSILON( 1.0_rp_ ) ** 0.5 ) THEN
           WRITE( 6, "( '   ok  ' )", advance = 'no' )
         ELSE
!write(6,*) MAXVAL( ABS( X( 1 : n ) - SOL( 1: n ) ) )
           WRITE( 6, "( '  fail ' )", advance = 'no' )
         END IF
! Perform one refinement
         control%max_iterative_refinements = 1
         X = B
         CALL SLS_solve( matrix, X, data, control, inform )
         IF ( MAXVAL( ABS( X( 1 : n ) - SOL( 1: n ) ) )                        &
                 <= EPSILON( 1.0_rp_ ) ** 0.5 ) THEN
           WRITE( 6, "( '    ok  ' )", advance = 'no' )
         ELSE
           WRITE( 6, "( '  fail  ' )", advance = 'no' )
         END IF
! Solve multiple RHS without refinement
         B2( : , 1 ) = B ; B2( : , 2 ) = B
         X2 = B2
!write(6,*) ' solve multiple RHS'
         control%max_iterative_refinements = 0
         CALL SLS_solve( matrix, X2, data, control, inform )
!write(6,*) ' status - ', inform%status
         IF ( MAXVAL( ABS( X2( 1 : n, 1 ) - SOL( 1 : n ) ) )                   &
                 <= EPSILON( 1.0_rp_ ) ** 0.5 .AND.                            &
              MAXVAL( ABS( X2( 1 : n, 2 ) - SOL( 1 : n ) ) )                   &
                 <= EPSILON( 1.0_rp_ ) ** 0.5 ) THEN
           WRITE( 6, "( '      ok  ' )", advance = 'no' )
         ELSE
           WRITE( 6, "( '     fail ' )", advance = 'no' )
         END IF
! Perform one refinement
         control%max_iterative_refinements = 1
         X2 = B2
         CALL SLS_solve( matrix, X2, data, control, inform )
         IF ( MAXVAL( ABS( X2( 1 : n, 1 ) - SOL( 1 : n ) ) )                   &
                 <= EPSILON( 1.0_rp_ ) ** 0.5 .AND.                            &
              MAXVAL( ABS( X2( 1 : n, 2 ) - SOL( 1 : n ) ) )                   &
                 <= EPSILON( 1.0_rp_ ) ** 0.5 ) THEN
           WRITE( 6, "( '       ok  ' )", advance = 'no' )
         ELSE
           WRITE( 6, "( '      fail ' )", advance = 'no' )
         END IF
! Obtain solution by part solves
         X = B
!write(6,*) ' L '
         CALL SLS_part_solve( 'L', X, data, control, inform )
         IF ( inform%status == GALAHAD_unavailable_option ) THEN
           WRITE( 6, "( '    none ' )", advance = 'no' )
           WRITE( 6, "( '' )" )
           CYCLE
         ELSE IF (inform%status /= GALAHAD_ok ) THEN
           WRITE( 6, "( '    fail ' )", advance = 'no' )
           WRITE( 6, "( '' )" )
           CYCLE
         END IF
!write(6,*) ' D '
         CALL SLS_part_solve( 'D', X, data, control, inform )
!write(6,*) ' U '
         CALL SLS_part_solve( 'U', X, data, control, inform )
!write(6,*) ' E '
         IF ( MAXVAL( ABS( X( 1 : n ) - SOL( 1: n ) ) )                        &
                 <= EPSILON( 1.0_rp_ ) ** 0.333 ) THEN
           WRITE( 6, "( '     ok  ' )", advance = 'no' )
         ELSE
           WRITE( 6, "( '    fail ' )", advance = 'no' )
         END IF
!write(6,*) ' enquire '
         CALL SLS_enquire( data, inform, D = D, PERM = ORDER )
!write(6,*) ' alter d '
         CALL SLS_alter_d( data, D, inform )
!write(6,*) ' terminate '
         CALL SLS_terminate( data, control, inform )
!write(6,*) ' end terminate '
         WRITE( 6, "( '' )" )
       END DO
     END DO

!  test external scaling strategies

!1 CONTINUE
!    DO scaling = 1, 0  ! none
     DO scaling = 1, 3  ! all
!    DO scaling = 1, 1  ! mc64
!    DO scaling = 2, 2  ! mc77 1-norm
!    DO scaling = 3, 3  ! mc77 inf-norm
       control%scaling = scaling
       IF ( scaling == 1 ) THEN
         write(6,"( '  MC64 scaling' )" )
       ELSE IF ( scaling == 2 ) THEN
         write(6,"( '  MC77 1-norm scaling' )" )
       ELSE
         write(6,"( '  MC77 infinity-norm scaling' )" )
       END IF
       WRITE( 6,                                                               &
          "( '       solver  1 RHS  1 refine  >1 RHS    >1 refine  partial')" )
!      DO solver = 1, 0    ! none
       DO solver = 1, all  ! all
!      DO solver = 2, 6    ! all hsl
!      DO solver = 11, 13  ! all lapack
!      DO solver = 1, 1    ! sils
!      DO solver = 2, 2    ! ma57
!      DO solver = 3, 3    ! ma77
!      DO solver = 4, 4    ! ma86
!      DO solver = 5, 5    ! ma87
!      DO solver = 6, 6    ! ma97
!      DO solver = 7, 7    ! pardiso
!      DO solver = 8, 8    ! mkl_pardiso
!      DO solver = 9, 9    ! wsmp
!      DO solver = 10, 10  ! pastix
!      DO solver = 11, 11  ! potr
!      DO solver = 11, 11  ! mumps
!      DO solver = 12, 12  ! potr
!      DO solver = 13, 13  ! sytr
!      DO solver = 14, 14  ! pbtr
!      DO solver = 15, 15  ! slblt
!      DO solver = 16, 16  ! smf
!        IF ( solver == ma57 .OR. solver == ma86 .OR. solver == ma87 ) CYCLE
         SELECT CASE( solver )
         CASE ( sils, ma57, ma77, ma86, ma97, pardiso, mkl_pardiso,            &
                wsmp, pastix, mumps, sytr, slblt, smf ) ! indefinite
! assign the matrix and right-hand side
           SELECT CASE( type )
           CASE ( 1 )
             matrix%ne = ne
             matrix%row = row
             matrix%col = col
             matrix%val = val
           CASE ( 2 )
             matrix%col = col
             matrix%val = val
             matrix%ptr = ptr
           CASE ( 3 )
             matrix%val = dense
           CASE ( 4 )
             matrix%val = rhs
           END SELECT
           B = rhs
         CASE ( ma87, potr, pbtr ) ! positive-definite matrix
           SELECT CASE( type )
           CASE ( 1 )
             matrix%ne = ne
             matrix%row = drow
             matrix%col = dcol
             matrix%val = dval
           CASE ( 2 )
             matrix%col = dcol
             matrix%val = dval
             matrix%ptr = dptr
           CASE ( 3 )
             matrix%val = ddense
           CASE ( 4 )
             matrix%val = drhs
           END SELECT
           B = drhs
         END SELECT
         CALL SLS_terminate( data, control, inform )
! Initialize the structures
         IF ( solver == sils ) THEN
           WRITE( 6, "( '         sils ' )", advance = 'no' )
           CALL SLS_initialize( 'sils', data, control, inform )
         ELSE IF ( solver == ma57 ) THEN
           WRITE( 6, "( '         ma57 ' )", advance = 'no' )
           CALL SLS_initialize( 'ma57', data, control, inform )
        ELSE IF ( solver == ma77 ) THEN
           WRITE( 6, "( '         ma77 ' )", advance = 'no' )
           CALL SLS_initialize( 'ma77', data, control, inform )
         ELSE IF ( solver == ma86 ) THEN
           WRITE( 6, "( '         ma86 ' )", advance = 'no' )
           CALL SLS_initialize( 'ma86', data, control, inform )
         ELSE IF ( solver == ma87 ) THEN
           WRITE( 6, "( '         ma87 ' )", advance = 'no' )
           CALL SLS_initialize( 'ma87', data, control, inform )
         ELSE IF ( solver == ma97 ) THEN
           WRITE( 6, "( '         ma97 ' )", advance = 'no' )
           CALL SLS_initialize( 'ma97', data, control, inform )
         ELSE IF ( solver == pardiso ) THEN
           WRITE( 6, "( '      pardiso ' )", advance = 'no' )
           CALL SLS_initialize( 'pardiso', data, control, inform )
         ELSE IF ( solver == mkl_pardiso ) THEN
           WRITE( 6, "( '  mkl_pardiso ' )", advance = 'no' )
           CALL SLS_initialize( 'mkl_pardiso', data, control, inform )
         ELSE IF ( solver == wsmp ) THEN
           WRITE( 6, "( '         wsmp ' )", advance = 'no' )
           CALL SLS_initialize( 'wsmp', data, control, inform )
         ELSE IF ( solver == pastix ) THEN
           WRITE( 6, "( '       pastix ' )", advance = 'no' )
           CALL SLS_initialize( 'pastix', data, control, inform )
         ELSE IF ( solver == mumps ) THEN
           WRITE( 6, "( '        mumps ' )", advance = 'no' )
           CALL SLS_initialize( 'mumps', data, control, inform )
         ELSE IF ( solver == potr ) THEN
           WRITE( 6, "( '         potr ' )", advance = 'no' )
           CALL SLS_initialize( 'potr', data, control, inform )
         ELSE IF ( solver == sytr ) THEN
           WRITE( 6, "( '         sytr ' )", advance = 'no' )
           CALL SLS_initialize( 'sytr', data, control, inform )
         ELSE IF ( solver == pbtr ) THEN
           WRITE( 6, "( '         pbtr ' )", advance = 'no' )
           CALL SLS_initialize( 'pbtr', data, control, inform )
         ELSE IF ( solver == slblt ) THEN
           WRITE( 6, "( '        slblt ' )", advance = 'no' )
           CALL SLS_initialize( 'slblt', data, control, inform )
         ELSE IF ( solver == smf ) THEN
           WRITE( 6, "( '          smf ' )", advance = 'no' )
           CALL SLS_initialize( 'smf', data, control, inform )
         END IF
         control%ordering = 0
! Analyse
         CALL SLS_analyse( matrix, data, control, inform )
         IF ( inform%status == GALAHAD_unavailable_option .OR.                 &
              inform%status == GALAHAD_error_unknown_solver ) THEN
           WRITE( 6, "( '  none ' )", advance = 'no' )
           WRITE( 6, "( '' )" )
           CYCLE
         ELSE IF ( inform%status == GALAHAD_error_mc64 .OR.                    &
                   inform%status == GALAHAD_error_mc77 ) THEN
           WRITE( 6, "( '  ordering unavailable ' )", advance = 'no' )
           WRITE( 6, "( '' )" )
           CYCLE
         ELSE IF ( inform%status < 0 ) THEN
           WRITE( 6, "( '  fail in analyse, status = ', I0 )",                 &
                  advance = 'no' ) inform%status
           WRITE( 6, "( '' )" )
           CYCLE
         END IF
! Factorize
!control%out = 6
!control%print_level = 3
         CALL SLS_factorize( matrix, data, control, inform )
         IF ( inform%status == GALAHAD_error_unknown_solver ) THEN
           WRITE( 6, "( '  none ' )", advance = 'no' )
           WRITE( 6, "( '' )" )
           CYCLE
         ELSE IF ( inform%status == GALAHAD_error_mc64 .OR.                    &
                   inform%status == GALAHAD_error_mc77 ) THEN
           WRITE( 6, "( '  ordering unavailable ' )", advance = 'no' )
           WRITE( 6, "( '' )" )
           CYCLE
         ELSE IF ( inform%status < 0 ) THEN
           WRITE( 6, "( '  fail in factorize, status = ', I0 )",               &
                  advance = 'no' ) inform%status
           WRITE( 6, "( '' )" )
           CYCLE
         END IF
! Solve without refinement
         control%max_iterative_refinements = 0
         X = B
         CALL SLS_solve( matrix, X, data, control, inform )
         IF ( MAXVAL( ABS( X( 1 : n ) - SOL( 1: n ) ) )                        &
                 <= EPSILON( 1.0_rp_ ) ** 0.5 ) THEN
           WRITE( 6, "( '   ok  ' )", advance = 'no' )
         ELSE
           WRITE( 6, "( '  fail ' )", advance = 'no' )
         END IF
! Perform one refinement
         control%max_iterative_refinements = 1
         X = B
         CALL SLS_solve( matrix, X, data, control, inform )
         IF ( MAXVAL( ABS( X( 1 : n ) - SOL( 1: n ) ) )                        &
                 <= EPSILON( 1.0_rp_ ) ** 0.5 ) THEN
           WRITE( 6, "( '    ok  ' )", advance = 'no' )
         ELSE
           WRITE( 6, "( '  fail  ' )", advance = 'no' )
         END IF
! Solve multiple RHS without refinement
         B2( : , 1 ) = B ; B2( : , 2 ) = B
         X2 = B2
         control%max_iterative_refinements = 0
         CALL SLS_solve( matrix, X2, data, control, inform )
         IF ( MAXVAL( ABS( X2( 1 : n, 1 ) - SOL( 1 : n ) ) )                   &
                 <= EPSILON( 1.0_rp_ ) ** 0.5 .AND.                            &
              MAXVAL( ABS( X2( 1 : n, 2 ) - SOL( 1 : n ) ) )                   &
                 <= EPSILON( 1.0_rp_ ) ** 0.5 ) THEN
           WRITE( 6, "( '      ok  ' )", advance = 'no' )
         ELSE
           WRITE( 6, "( '     fail ' )", advance = 'no' )
         END IF
! Perform one refinement
         control%max_iterative_refinements = 1
         X2 = B2
         CALL SLS_solve( matrix, X2, data, control, inform )
         IF ( MAXVAL( ABS( X2( 1 : n, 1 ) - SOL( 1 : n ) ) )                   &
                 <= EPSILON( 1.0_rp_ ) ** 0.5 .AND.                            &
              MAXVAL( ABS( X2( 1 : n, 2 ) - SOL( 1 : n ) ) )                   &
                 <= EPSILON( 1.0_rp_ ) ** 0.5 ) THEN
           WRITE( 6, "( '       ok  ' )", advance = 'no' )
         ELSE
           WRITE( 6, "( '      fail ' )", advance = 'no' )
         END IF
! Obtain solution by part solves
         X = B
         CALL SLS_part_solve( 'L', X, data, control, inform )
         IF ( inform%status == GALAHAD_unavailable_option ) THEN
           WRITE( 6, "( '    none ' )", advance = 'no' )
           WRITE( 6, "( '' )" )
           CYCLE
         ELSE IF (inform%status /= GALAHAD_ok ) THEN
           WRITE( 6, "( '    fail ' )", advance = 'no' )
           WRITE( 6, "( '' )" )
           CYCLE
         END IF
         CALL SLS_part_solve( 'D', X, data, control, inform )
         CALL SLS_part_solve( 'U', X, data, control, inform )
         IF ( MAXVAL( ABS( X( 1 : n ) - SOL( 1: n ) ) )                        &
                 <= EPSILON( 1.0_rp_ ) ** 0.333 ) THEN
           WRITE( 6, "( '     ok  ' )", advance = 'no' )
         ELSE
           WRITE( 6, "( '    fail ' )", advance = 'no' )
         END IF
         CALL SLS_enquire( data, inform, D = D, PERM = ORDER )
         CALL SLS_alter_d( data, D, inform )
         CALL SLS_terminate( data, control, inform )
         WRITE( 6, "( '' )" )
       END DO
     END DO

!  exercise the PaStiX solver with each ordering listed in the environment
!  variable GALAHAD_PASTIX_ORDERINGS (0 = Scotch, 1 = Metis) so that both
!  orderings are covered in a single run; PaStiX aborts if an uncompiled
!  ordering is requested, so only the compiled ones must be listed

     IF ( type == 1 ) THEN
       CALL GET_ENVIRONMENT_VARIABLE( 'GALAHAD_PASTIX_ORDERINGS',               &
                                      pastix_ord_env )
       n_pord = 0
       IF ( INDEX( pastix_ord_env, '0' ) > 0 ) THEN
         n_pord = n_pord + 1 ; pord_list( n_pord ) = 0
       END IF
       IF ( INDEX( pastix_ord_env, '1' ) > 0 ) THEN
         n_pord = n_pord + 1 ; pord_list( n_pord ) = 1
       END IF
       IF ( n_pord > 0 ) THEN
         WRITE( 6, "( ' PaStiX ordering tests' )" )
         WRITE( 6, "( ' ordering    1 RHS' )" )
       END IF
       DO iord = 1, n_pord
         matrix%ne = ne
         matrix%row = row ; matrix%col = col ; matrix%val = val
         B = rhs
         CALL SLS_terminate( data, control, inform )
         CALL SLS_initialize( 'pastix', data, control, inform )
         control%pastix_ordering = pord_list( iord )
         control%ordering = 0
         control%scaling = 0
         IF ( pord_list( iord ) == 0 ) THEN
           WRITE( 6, "( '   scotch ' )", advance = 'no' )
         ELSE
           WRITE( 6, "( '    metis ' )", advance = 'no' )
         END IF
         CALL SLS_analyse( matrix, data, control, inform )
         IF ( inform%status < 0 ) THEN
           WRITE( 6, "( '  fail in analyse, status = ', I0 )" ) inform%status
           CYCLE
         END IF
         CALL SLS_factorize( matrix, data, control, inform )
         IF ( inform%status < 0 ) THEN
           WRITE( 6, "( '  fail in factorize, status = ', I0 )" ) inform%status
           CYCLE
         END IF
         control%max_iterative_refinements = 0
         X = B
         CALL SLS_solve( matrix, X, data, control, inform )
         IF ( MAXVAL( ABS( X( 1 : n ) - SOL( 1 : n ) ) )                        &
                <= EPSILON( 1.0_rp_ ) ** 0.5 ) THEN
           WRITE( 6, "( '   ok  ' )" )
         ELSE
           WRITE( 6, "( '  fail ' )" )
         END IF
         CALL SLS_terminate( data, control, inform )
       END DO
     END IF

     SELECT CASE( type )
     CASE ( 1 )
       DEALLOCATE( matrix%val, matrix%row, matrix%col )
     CASE ( 2 )
       DEALLOCATE( matrix%val, matrix%ptr, matrix%col )
     CASE ( 3 )
       DEALLOCATE( matrix%val )
     CASE ( 4 )
       DEALLOCATE( matrix%val )
     END SELECT
   END DO

   WRITE( 6, "( ' diagonal matrix tests' )" )
   WRITE( 6, "( ' type         1 RHS  >1 RHS    partial' )" )
   DO type = 4, 8   ! all
!  DO type = 4, 4   ! diagonal
!  DO type = 5, 5   ! scaled identity
!  DO type = 6, 6   ! identity
!  DO type = 7, 7   ! zero
!  DO type = 8, 8   ! none
! Allocate arrays of appropriate sizes
     SELECT CASE( type )
     CASE ( 4 )
       write(6,"( ' diagonal ' )", advance = 'no' )
       ALLOCATE( matrix%val( n ) )
       matrix%val( : n ) = rhs( : n ) / sol( : n )
       B_diag = rhs
       CALL SMT_put( matrix%type, 'DIAGONAL', s )
     CASE ( 5 )
       write(6,"( ' scaled I ' )", advance = 'no' )
       ALLOCATE( matrix%val( 1 ) )
       matrix%val( 1 ) = 2.0_rp_
       B_diag = sol * matrix%val( 1 )
       CALL SMT_put( matrix%type, 'SCALED_IDENTITY', s )
     CASE ( 6 )
       write(6,"( ' identity ' )", advance = 'no' )
       B_diag = sol
       CALL SMT_put( matrix%type, 'IDENTITY', s )
     CASE ( 7 )
       write(6,"( ' zero     ' )", advance = 'no' )
       CALL SMT_put( matrix%type, 'ZERO', s )
     CASE ( 8 )
       write(6,"( ' none     ' )", advance = 'no' )
       CALL SMT_put( matrix%type, 'NONE', s )
     END SELECT
     matrix%n = n
     CALL SLS_initialize( 'none', data, control, inform )
     CALL SLS_analyse( matrix, data, control, inform )
     CALL SLS_factorize( matrix, data, control, inform )
     X = B_diag
     CALL SLS_solve( matrix, X, data, control, inform )
     IF ( MAXVAL( ABS( X( 1 : n ) - SOL( 1 : n ) ) )                           &
             <= EPSILON( 1.0_rp_ ) ** 0.5 ) THEN
       WRITE( 6, "( '     ok  ' )", advance = 'no' )
     ELSE
       WRITE( 6, "( '    fail ' )", advance = 'no' )
     END IF
     X2( : n, 1 ) = B_diag ; X2( : n, 2 ) = B_diag ;
     CALL SLS_solve( matrix, X2, data, control, inform )
     IF ( MAXVAL( ABS( X2( 1 : n, 1 ) - SOL( 1 : n ) ) )                       &
             <= EPSILON( 1.0_rp_ ) ** 0.5 .AND.                                &
          MAXVAL( ABS( X2( 1 : n, 2 ) - SOL( 1 : n ) ) )                       &
             <= EPSILON( 1.0_rp_ ) ** 0.5 ) THEN
       WRITE( 6, "( '     ok  ' )", advance = 'no' )
     ELSE
       WRITE( 6, "( '    fail ' )", advance = 'no' )
     END IF
     X = B_diag
     CALL SLS_part_solve( 'L', X, data, control, inform )
     CALL SLS_part_solve( 'D', X, data, control, inform )
     CALL SLS_part_solve( 'U', X, data, control, inform )
     IF ( MAXVAL( ABS( X( 1 : n ) - SOL( 1 : n ) ) )                           &
             <= EPSILON( 1.0_rp_ ) ** 0.5 ) THEN
       WRITE( 6, "( '     ok  ' )" )
     ELSE
       WRITE( 6, "( '    fail ' )" )
     END IF
     CALL SLS_terminate( data, control, inform )
     IF ( type <= 5 ) DEALLOCATE( matrix%val )
   END DO
! stop

! Test error returns
   WRITE( 6, "( ' error tests' )" )
   WRITE( 6, "( '       solver     -3   -20   -31   -26')" )
       DO solver = 1, all  ! all
!      DO solver = 1, 0    ! none
!      DO solver = 2, 6    ! all hsl
!      DO solver = 11, 13  ! all lapack
!      DO solver = 1, 1    ! sils
!      DO solver = 2, 2    ! ma57
!      DO solver = 3, 3    ! ma77
!      DO solver = 4, 4    ! ma86
!      DO solver = 5, 5    ! ma87
!      DO solver = 6, 6    ! ma97
!      DO solver = 7, 7    ! pardiso
!      DO solver = 8, 8    ! mkl_pardiso
!      DO solver = 9, 9    ! wsmp
!      DO solver = 10, 10  ! pastix
!      DO solver = 11, 11  ! mumps
!      DO solver = 12, 12  ! potr
!      DO solver = 13, 13  ! sytr
!      DO solver = 14, 14  ! pbtr
!      DO solver = 15, 15  ! slblt
!      DO solver = 16, 16  ! smf

! Initialize the structures

!go to 1111
! test for error = GALAHAD_error_restrictions

     IF ( solver == sils ) THEN
       WRITE( 6, "( '         sils ' )", advance = 'no' )
       CALL SLS_initialize( 'sils', data, control, inform )
     ELSE IF ( solver == ma57 ) THEN
       WRITE( 6, "( '         ma57 ' )", advance = 'no')
       CALL SLS_initialize( 'ma57', data, control, inform )
     ELSE IF ( solver == ma77 ) THEN
       WRITE( 6, "( '         ma77 ' )", advance = 'no')
       CALL SLS_initialize( 'ma77', data, control, inform )
     ELSE IF ( solver == ma86 ) THEN
       WRITE( 6, "( '         ma86 ' )", advance = 'no' )
       CALL SLS_initialize( 'ma86', data, control, inform )
     ELSE IF ( solver == ma87 ) THEN
       WRITE( 6, "( '         ma87 ' )", advance = 'no' )
     ELSE IF ( solver == ma97 ) THEN
       WRITE( 6, "( '         ma97 ' )", advance = 'no' )
       CALL SLS_initialize( 'ma87', data, control, inform )
     ELSE IF ( solver == pardiso ) THEN
       WRITE( 6, "( '      pardiso ' )", advance = 'no' )
       CALL SLS_initialize( 'pardiso', data, control, inform )
     ELSE IF ( solver == mkl_pardiso ) THEN
       WRITE( 6, "( '  mkl_pardiso ' )", advance = 'no' )
       CALL SLS_initialize( 'mkl_pardiso', data, control, inform )
     ELSE IF ( solver == wsmp ) THEN
       WRITE( 6, "( '         wsmp ' )", advance = 'no' )
       CALL SLS_initialize( 'wsmp', data, control, inform )
     ELSE IF ( solver == pastix ) THEN
       WRITE( 6, "( '       pastix ' )", advance = 'no' )
       CALL SLS_initialize( 'pastix', data, control, inform )
     ELSE IF ( solver == mumps ) THEN
       WRITE( 6, "( '        mumps ' )", advance = 'no' )
       CALL SLS_initialize( 'mumps', data, control, inform )
     ELSE IF ( solver == potr ) THEN
       WRITE( 6, "( '         potr ' )", advance = 'no' )
       CALL SLS_initialize( 'potr', data, control, inform )
     ELSE IF ( solver == sytr ) THEN
       WRITE( 6, "( '         sytr ' )", advance = 'no' )
       CALL SLS_initialize( 'sytr', data, control, inform )
     ELSE IF ( solver == pbtr ) THEN
       WRITE( 6, "( '         pbtr ' )", advance = 'no' )
       CALL SLS_initialize( 'pbtr', data, control, inform )
     ELSE IF ( solver == slblt ) THEN
       WRITE( 6, "( '        slblt ' )", advance = 'no' )
       CALL SLS_initialize( 'slblt', data, control, inform )
     ELSE IF ( solver == smf ) THEN
       WRITE( 6, "( '          smf ' )", advance = 'no' )
       CALL SLS_initialize( 'smf', data, control, inform )
     END IF
     control%error = - 1 ; control%warning = - 1
     control%out = - 1 ; control%statistics = - 1 ; control%print_level = - 1
     matrix%n = 0 ;  matrix%ne = 0
     CALL SMT_put( matrix%type, 'COORDINATE', s )
     ALLOCATE( matrix%val( 0 ), matrix%row( 0 ), matrix%col( 0 ) )
! Analyse
     CALL SLS_analyse( matrix, data, control, inform )
     WRITE( 6, "( I6 )", advance = 'no' ) inform%status
     DEALLOCATE( matrix%val, matrix%row, matrix%col, matrix%type )
     CALL SLS_terminate( data, control, inform )
     write(6,"('')", advance = 'no')

!1111 continue
! test for error = GALAHAD_error_inertia

     IF ( solver == sils ) THEN
       CALL SLS_initialize( 'sils', data, control, inform )
     ELSE IF ( solver == ma57 ) THEN
       CALL SLS_initialize( 'ma57', data, control, inform )
     ELSE IF ( solver == ma77 ) THEN
       CALL SLS_initialize( 'ma77', data, control, inform )
     ELSE IF ( solver == ma86 ) THEN
       CALL SLS_initialize( 'ma86', data, control, inform )
     ELSE IF ( solver == ma87 ) THEN
       CALL SLS_initialize( 'ma87', data, control, inform )
     ELSE IF ( solver == ma97 ) THEN
       CALL SLS_initialize( 'ma97', data, control, inform )
     ELSE IF ( solver == pardiso ) THEN
       CALL SLS_initialize( 'pardiso', data, control, inform )
     ELSE IF ( solver == mkl_pardiso ) THEN
       CALL SLS_initialize( 'mkl_pardiso', data, control, inform )
     ELSE IF ( solver == wsmp ) THEN
       CALL SLS_initialize( 'wsmp', data, control, inform )
     ELSE IF ( solver == pastix ) THEN
       CALL SLS_initialize( 'pastix', data, control, inform )
     ELSE IF ( solver == mumps ) THEN
       CALL SLS_initialize( 'mumps', data, control, inform )
     ELSE IF ( solver == potr ) THEN
       CALL SLS_initialize( 'potr', data, control, inform )
     ELSE IF ( solver == sytr ) THEN
       CALL SLS_initialize( 'sytr', data, control, inform )
     ELSE IF ( solver == pbtr ) THEN
       CALL SLS_initialize( 'pbtr', data, control, inform )
     ELSE IF ( solver == slblt ) THEN
       CALL SLS_initialize( 'slblt', data, control, inform )
     ELSE IF ( solver == smf ) THEN
       CALL SLS_initialize( 'smf', data, control, inform )
     END IF
     control%error = - 1 ; control%warning = - 1
     control%out = - 1 ; control%statistics = - 1 ; control%print_level = - 1
! Analyse
     CALL SMT_put( matrix%type, 'COORDINATE', s )
     matrix%n = 2 ;  matrix%ne = 3
     ALLOCATE( matrix%val( 3 ), matrix%row( 3 ), matrix%col( 3 ) )
     matrix%val( 1 ) = 1.0_rp_ ; matrix%row( 1 ) = 1 ; matrix%col( 1 ) = 1
     matrix%val( 2 ) = - 1.0_rp_ ; matrix%row( 2 ) = 2 ; matrix%col( 2 ) = 2
     matrix%val( 3 ) = 0.0_rp_ ; matrix%row( 3 ) = 2 ; matrix%col( 3 ) = 1
     IF ( solver == ma87 .OR. solver == potr .OR. solver == pbtr ) THEN
       matrix%val( 1 ) = 0.0_rp_
       matrix%val( 2 ) = 1.0_rp_
       control%pivot_control = 3
     ELSE
       control%pivot_control = 2
     END IF
     control%ordering = 0
     CALL SLS_analyse( matrix, data, control, inform )
     IF ( inform%status < 0 ) THEN
       WRITE( 6, "( I6 )", advance = 'no' ) inform%status
     ELSE
! Factorize
       CALL SLS_factorize( matrix, data, control, inform )
       WRITE( 6, "( I6 )", advance = 'no' ) inform%status
     END IF
     CALL SLS_terminate( data, control, inform )
     DEALLOCATE( matrix%val, matrix%row, matrix%col )
! test for error = GALAHAD_error_permutation
     ALLOCATE( matrix%val( 2 ), matrix%row( 2 ), matrix%col( 2 ) )
! Analyse
     matrix%n = 2 ;  matrix%ne = 2
     matrix%val( 1 ) = 1.0_rp_ ; matrix%row( 1 ) = 1 ; matrix%col( 1 ) = 1
     matrix%val( 2 ) = - 1.0_rp_ ; matrix%row( 2 ) = 2 ; matrix%col( 2 ) = 2
     ORDER( 1 : 2 ) = (/ 1, 1 /)
     CALL SLS_analyse( matrix, data, control, inform, PERM = ORDER( 1 : 2 ) )
     WRITE( 6, "( I6 )" ) inform%status
     CALL SLS_terminate( data, control, inform )
     DEALLOCATE( matrix%val, matrix%row, matrix%col )
   END DO
   WRITE( 6, "( '      unknown ' )", advance = 'no' )
   CALL SLS_initialize( 'unknown_solver', data, control, inform )
   WRITE( 6, "( 18X, I6 )" ) inform%status
   CALL SLS_terminate( data, control, inform )
   DEALLOCATE( matrix%type )
!  test the sparse forward solve S x = b, where A = S S^T is positive
!  definite: compare x with the dense solution from SLS_part_solve, and check
!  that x^T x = b^T A^{-1} b

   WRITE( 6, "( /, ' sparse forward solve tests ', / )" )
   tol = EPSILON( 1.0_rp_ ) ** 0.75
   errors = 0
   DO k = 1, 4
     IF ( fwd_solver( k ) == 'smf' .AND. .NOT. SLS_smf_available( ) ) CYCLE
     matrix%n = n ; matrix%ne = 2 * n - 1
     CALL SMT_put( matrix%type, 'COORDINATE', s )
     ALLOCATE( matrix%val( matrix%ne ), matrix%row( matrix%ne ),              &
               matrix%col( matrix%ne ) )
     DO i = 1, n
       matrix%row( i ) = i ; matrix%col( i ) = i ; matrix%val( i ) = 4.0_rp_
     END DO
     DO i = 1, n - 1
       matrix%row( n + i ) = i + 1 ; matrix%col( n + i ) = i
       matrix%val( n + i ) = 1.0_rp_
     END DO
     fcontrol = default_control
     CALL SLS_initialize( fwd_solver( k ), fdata, fcontrol, finform )
     fcontrol%pivot_control = 2
     CALL SLS_analyse( matrix, fdata, fcontrol, finform )
     IF ( finform%status == GALAHAD_ok )                                       &
       CALL SLS_factorize( matrix, fdata, fcontrol, finform )
     IF ( finform%status == GALAHAD_ok ) THEN

!  b = e_2 + e_4 is sparse

       B = 0.0_rp_ ; B( 2 ) = 1.0_rp_ ; B( 4 ) = 1.0_rp_
       nnz_b = 2 ; INDEX_b( 1 : 2 ) = (/ 2, 4 /)
       X = 0.0_rp_
       CALL SLS_sparse_forward_solve( nnz_b, INDEX_b, B, nnz_x, INDEX_x, X,   &
                                      fdata, fcontrol, finform )
     END IF
     IF ( finform%status == GALAHAD_ok ) THEN
       XS = B
       CALL SLS_part_solve( 'S', XS, fdata, fcontrol, finform )
     END IF
     IF ( finform%status == GALAHAD_ok ) THEN
       Y = B
       CALL SLS_solve( matrix, Y, fdata, fcontrol, finform )
     END IF
     IF ( finform%status == GALAHAD_ok ) THEN

!  the sparse solution is held in X( INDEX_x( : nnz_x ) )

       B_diag = 0.0_rp_
       B_diag( INDEX_x( : nnz_x ) ) = X( INDEX_x( : nnz_x ) )
       err = MAX( MAXVAL( ABS( B_diag - XS ) ),                               &
                  ABS( DOT_PRODUCT( B_diag, B_diag ) - DOT_PRODUCT( B, Y ) ) )
       IF ( err <= tol ) THEN
         WRITE( 6, "( 1X, A5, ': correct' )" ) fwd_solver( k )
       ELSE
         errors = errors + 1
         WRITE( 6, "( 1X, A5, ': error = ', ES8.1, ' FAILED' )" )             &
           fwd_solver( k ), err
       END IF
     ELSE
       errors = errors + 1
       WRITE( 6, "( 1X, A5, ': status = ', I0, ' FAILED' )" )                 &
         fwd_solver( k ), finform%status
     END IF
     CALL SLS_terminate( fdata, fcontrol, finform )
     DEALLOCATE( matrix%val, matrix%row, matrix%col, matrix%type )
   END DO
   IF ( errors > 0 ) THEN
     WRITE( 6, "( /, 1X, I0, ' sparse forward solve tests failed' )" ) errors
     STOP 1
   END IF

!  test the partial solves together with the pivot order and D^-1 provided
!  by SLS_enquire. For A = P L D L^T P^T, solve P L P^T w = b, apply D^-1
!  to the components of w in pivot order, and solve P L^T P^T x = w; x should
!  then solve A x = b, as should the result of the L, D and U partial solves
!  in turn. The matrix needs both an interchange and a 2 x 2 pivot, and the
!  tests are run without and with a given ordering

   WRITE( 6, "( /, ' partial solve tests ', / )" )
   errors = 0
   DO k = 2, 3
     DO iord = 1, 2
       matrix%n = 4 ; matrix%ne = 4
       CALL SMT_put( matrix%type, 'COORDINATE', s )
       ALLOCATE( matrix%val( matrix%ne ), matrix%row( matrix%ne ),            &
                 matrix%col( matrix%ne ) )
       matrix%row = (/ 1, 3, 3, 4 /) ; matrix%col = (/ 1, 1, 3, 2 /)
       matrix%val = (/ 1.0_rp_, 4.0_rp_, 3.0_rp_, 1.0_rp_ /)
       fcontrol = default_control
       CALL SLS_initialize( fwd_solver( k ), fdata, fcontrol, finform )
       IF ( finform%status == GALAHAD_ok ) THEN
         IF ( iord == 1 ) THEN
           CALL SLS_analyse( matrix, fdata, fcontrol, finform )
         ELSE
           CALL SLS_analyse( matrix, fdata, fcontrol, finform, PERM = PERM4 )
         END IF
       END IF

!  skip a solver that is not available

       IF ( finform%status == GALAHAD_error_unknown_solver .OR.               &
            finform%status == GALAHAD_unavailable_option .OR.                 &
            finform%status == GALAHAD_error_omp_env ) THEN
         WRITE( 6, "( 1X, A5, ': unavailable, skipped' )" ) fwd_solver( k )
         CALL SLS_terminate( fdata, fcontrol, finform )
         DEALLOCATE( matrix%val, matrix%row, matrix%col, matrix%type )
         EXIT
       END IF
       IF ( finform%status == GALAHAD_ok )                                     &
         CALL SLS_factorize( matrix, fdata, fcontrol, finform )
       IF ( finform%status == GALAHAD_ok )                                     &
         CALL SLS_enquire( fdata, finform, PIVOTS = PIV4, D = D4 )
       IF ( finform%status == GALAHAD_ok ) THEN
         W4 = B4
         CALL SLS_part_solve( 'L', W4, fdata, fcontrol, finform )
       END IF
       IF ( finform%status == GALAHAD_ok ) THEN
         X4 = W4( ABS( PIV4 ) )
         i = 1
         DO
           IF ( i > 4 ) EXIT
           IF ( PIV4( i ) > 0 .OR. i == 4 ) THEN
             X4( i ) = D4( 1, i ) * X4( i )
             i = i + 1
           ELSE
             temp = D4( 1, i ) * X4( i ) + D4( 2, i ) * X4( i + 1 )
             X4( i + 1 ) = D4( 2, i ) * X4( i ) + D4( 1, i + 1 ) * X4( i + 1 )
             X4( i ) = temp
             i = i + 2
           END IF
         END DO
         W4( ABS( PIV4 ) ) = X4
         CALL SLS_part_solve( 'U', W4, fdata, fcontrol, finform )
       END IF
       IF ( finform%status == GALAHAD_ok ) THEN
         Z4 = B4
         CALL SLS_part_solve( 'L', Z4, fdata, fcontrol, finform )
       END IF
       IF ( finform%status == GALAHAD_ok )                                     &
         CALL SLS_part_solve( 'D', Z4, fdata, fcontrol, finform )
       IF ( finform%status == GALAHAD_ok )                                     &
         CALL SLS_part_solve( 'U', Z4, fdata, fcontrol, finform )
       IF ( finform%status == GALAHAD_ok ) THEN
         Y4 = B4
         CALL SLS_solve( matrix, Y4, fdata, fcontrol, finform )
       END IF
       IF ( finform%status == GALAHAD_ok ) THEN
         err = MAX( MAXVAL( ABS( W4 - Y4 ) ), MAXVAL( ABS( Z4 - Y4 ) ) )      &
                 / MAX( 1.0_rp_, MAXVAL( ABS( Y4 ) ) )
         IF ( err <= tol ) THEN
           WRITE( 6, "( 1X, A5, ' ordering ', I0, ': correct' )" )            &
             fwd_solver( k ), iord
         ELSE
           errors = errors + 1
           WRITE( 6, "( 1X, A5, ' ordering ', I0, ': error = ', ES8.1,        &
          &  ' FAILED' )" ) fwd_solver( k ), iord, err
         END IF
       ELSE
         errors = errors + 1
         WRITE( 6, "( 1X, A5, ' ordering ', I0, ': status = ', I0,            &
        &  ' FAILED' )" ) fwd_solver( k ), iord, finform%status
       END IF
       CALL SLS_terminate( fdata, fcontrol, finform )
       DEALLOCATE( matrix%val, matrix%row, matrix%col, matrix%type )
     END DO
   END DO
   IF ( errors > 0 ) THEN
     WRITE( 6, "( /, 1X, I0, ' partial solve tests failed' )" ) errors
     STOP 1
   END IF

!  test that the AMD ordering (ordering = 7) is passed to the solvers as
!  intended. For an arrow matrix whose dense row and column is the second,
!  any fill-reducing ordering eliminates the second variable last (the
!  pivot sequence computed by AMD is not its own inverse for this matrix)

   WRITE( 6, "( /, ' AMD ordering tests ', / )" )
   errors = 0
   matrix%n = n ; matrix%ne = 2 * n - 1
   CALL SMT_put( matrix%type, 'COORDINATE', s )
   ALLOCATE( matrix%val( matrix%ne ), matrix%row( matrix%ne ),                &
             matrix%col( matrix%ne ) )
   DO i = 1, n
     matrix%row( i ) = i ; matrix%col( i ) = i ; matrix%val( i ) = 4.0_rp_
   END DO
   matrix%row( n + 1 ) = 2 ; matrix%col( n + 1 ) = 1
   DO i = 3, n
     matrix%row( n + i - 1 ) = i ; matrix%col( n + i - 1 ) = 2
   END DO
   matrix%val( n + 1 : matrix%ne ) = 1.0_rp_
   DO k = 1, 3
     fcontrol = default_control
     CALL SLS_initialize( amd_solver( k ), fdata, fcontrol, finform )
     IF ( finform%status == GALAHAD_ok ) THEN
       fcontrol%ordering = 7
       CALL SLS_analyse( matrix, fdata, fcontrol, finform )
     END IF
     IF ( finform%status == GALAHAD_error_unknown_solver .OR.                 &
          finform%status == GALAHAD_unavailable_option .OR.                   &
          finform%status == GALAHAD_error_omp_env ) THEN
       WRITE( 6, "( 1X, A5, ': unavailable, skipped' )" ) amd_solver( k )
       CALL SLS_terminate( fdata, fcontrol, finform )
       CYCLE
     END IF
     IF ( finform%status == GALAHAD_ok )                                       &
       CALL SLS_factorize( matrix, fdata, fcontrol, finform )
     IF ( finform%status == GALAHAD_ok )                                       &
       CALL SLS_enquire( fdata, finform, PIVOTS = PIV5 )
     IF ( finform%status /= GALAHAD_ok ) THEN
       errors = errors + 1
       WRITE( 6, "( 1X, A5, ': status = ', I0, ' FAILED' )" )                 &
         amd_solver( k ), finform%status
     ELSE IF ( ABS( PIV5( n ) ) /= 2 ) THEN
       errors = errors + 1
       WRITE( 6, "( 1X, A5, ': pivot order ', 5I3, ' FAILED' )" )             &
         amd_solver( k ), PIV5
     ELSE
       WRITE( 6, "( 1X, A5, ': correct' )" ) amd_solver( k )
     END IF
     CALL SLS_terminate( fdata, fcontrol, finform )
   END DO
   DEALLOCATE( matrix%val, matrix%row, matrix%col, matrix%type )
   IF ( errors > 0 ) THEN
     WRITE( 6, "( /, 1X, I0, ' AMD ordering tests failed' )" ) errors
     STOP 1
   END IF

!  test that changing the solver after SLS_initialize does not retain the
!  ordering chosen by default for the solver that was initialized. Packages
!  call SLS_initialize for their default solver when they are initialized,
!  and SLS_initialize_solver for the solver that is actually required when
!  they factorize; the pivot order used by sytr should then be the same as
!  if sytr had been initialized from the outset

   WRITE( 6, "( /, ' solver change tests ', / )" )
   errors = 0

!  an arrow matrix, for which the default orderings of pbtr and slblt are
!  not the natural order

   matrix%n = n ; matrix%ne = 2 * n - 1
   CALL SMT_put( matrix%type, 'COORDINATE', s )
   ALLOCATE( matrix%val( matrix%ne ), matrix%row( matrix%ne ),                &
             matrix%col( matrix%ne ) )
   DO i = 1, n
     matrix%row( i ) = i ; matrix%col( i ) = i ; matrix%val( i ) = 4.0_rp_
   END DO
   DO i = 2, n
     matrix%row( n + i - 1 ) = i ; matrix%col( n + i - 1 ) = 1
     matrix%val( n + i - 1 ) = 1.0_rp_
   END DO

!  the pivot order when sytr is initialized from the outset

   fcontrol = default_control
   CALL SLS_initialize( 'sytr ', fdata, fcontrol, finform )
   IF ( finform%status == GALAHAD_ok )                                         &
     CALL SLS_analyse( matrix, fdata, fcontrol, finform )
   IF ( finform%status == GALAHAD_ok )                                         &
     CALL SLS_factorize( matrix, fdata, fcontrol, finform )
   IF ( finform%status == GALAHAD_ok )                                         &
     CALL SLS_enquire( fdata, finform, PIVOTS = PIV5_ref )
   CALL SLS_terminate( fdata, fcontrol, finform )

!  the pivot order when another solver is initialized first

   DO k = 1, 2
     fcontrol = default_control
     CALL SLS_initialize( initial_solver( k ), fdata, fcontrol, finform )
     IF ( finform%status == GALAHAD_error_unknown_solver .OR.                 &
          finform%status == GALAHAD_unavailable_option .OR.                   &
          finform%status == GALAHAD_error_omp_env ) THEN
       WRITE( 6, "( 1X, A5, ' then sytr: unavailable, skipped' )" )          &
         initial_solver( k )
       CALL SLS_terminate( fdata, fcontrol, finform )
       CYCLE
     END IF
     CALL SLS_initialize_solver( 'sytr ', fdata, fcontrol%error, finform )
     IF ( finform%status == GALAHAD_ok )                                       &
       CALL SLS_analyse( matrix, fdata, fcontrol, finform )
     IF ( finform%status == GALAHAD_ok )                                       &
       CALL SLS_factorize( matrix, fdata, fcontrol, finform )
     IF ( finform%status == GALAHAD_ok )                                       &
       CALL SLS_enquire( fdata, finform, PIVOTS = PIV5 )
     IF ( finform%status /= GALAHAD_ok ) THEN
       errors = errors + 1
       WRITE( 6, "( 1X, A5, ' then sytr: status = ', I0, ' FAILED' )" )      &
         initial_solver( k ), finform%status
     ELSE IF ( ANY( PIV5 /= PIV5_ref ) ) THEN
       errors = errors + 1
       WRITE( 6, "( 1X, A5, ' then sytr: pivot order ', 5I3, /, 18X,         &
      &  ' differs from ', 5I3, ' FAILED' )" ) initial_solver( k ), PIV5,     &
         PIV5_ref
     ELSE
       WRITE( 6, "( 1X, A5, ' then sytr: correct' )" ) initial_solver( k )
     END IF
     CALL SLS_terminate( fdata, fcontrol, finform )
   END DO

!  similarly, the scaling used after a change of solver should be the default
!  for the new solver, as reflected by the scaling factors it reports. Give
!  the arrow matrix badly-scaled diagonal entries so that MC64 scaling is
!  not trivial

   DO i = 1, n
     matrix%val( i ) = 10.0_rp_ ** ( i - 1 )
   END DO
   DO k = 1, 2
     fcontrol = default_control
     CALL SLS_initialize( scale_then( k ), fdata, fcontrol, finform )
     IF ( finform%status == GALAHAD_ok )                                       &
       CALL SLS_analyse( matrix, fdata, fcontrol, finform )
     IF ( finform%status == GALAHAD_ok )                                       &
       CALL SLS_factorize( matrix, fdata, fcontrol, finform )
     smin_ref = finform%minimum_scaling_factor
     smax_ref = finform%maximum_scaling_factor
     ref_status = finform%status
     CALL SLS_terminate( fdata, fcontrol, finform )
     IF ( ref_status /= GALAHAD_ok ) THEN
       WRITE( 6, "( 1X, A4, ' then ', A4, ': unavailable, skipped' )" )      &
         scale_first( k ), scale_then( k )
       CYCLE
     END IF
     fcontrol = default_control
     CALL SLS_initialize( scale_first( k ), fdata, fcontrol, finform )
     IF ( finform%status == GALAHAD_ok )                                       &
       CALL SLS_initialize_solver( scale_then( k ), fdata, fcontrol%error,    &
                                   finform )
     IF ( finform%status == GALAHAD_ok )                                       &
       CALL SLS_analyse( matrix, fdata, fcontrol, finform )
     IF ( finform%status == GALAHAD_ok )                                       &
       CALL SLS_factorize( matrix, fdata, fcontrol, finform )
     IF ( finform%status /= GALAHAD_ok ) THEN
       errors = errors + 1
       WRITE( 6, "( 1X, A4, ' then ', A4, ': status = ', I0, ' FAILED' )" )  &
         scale_first( k ), scale_then( k ), finform%status
     ELSE IF ( finform%minimum_scaling_factor /= smin_ref .OR.                &
               finform%maximum_scaling_factor /= smax_ref ) THEN
       errors = errors + 1
       WRITE( 6, "( 1X, A4, ' then ', A4, ': scaling factors in ',           &
      &  2ES10.2, /, 16X, ' differ from ', 2ES10.2, ' FAILED' )" )             &
         scale_first( k ), scale_then( k ),                                    &
         finform%minimum_scaling_factor, finform%maximum_scaling_factor,       &
         smin_ref, smax_ref
     ELSE
       WRITE( 6, "( 1X, A4, ' then ', A4, ': correct' )" )                   &
         scale_first( k ), scale_then( k )
     END IF
     CALL SLS_terminate( fdata, fcontrol, finform )
   END DO

!  SLS_factorize must report an error, rather than fail, if SLS_analyse
!  was unsuccessful (here because the matrix dimension is invalid)

   fcontrol = default_control
   CALL SLS_initialize( 'sytr ', fdata, fcontrol, finform )
   matrix%n = 0
   CALL SLS_analyse( matrix, fdata, fcontrol, finform )
   matrix%n = n
   CALL SLS_factorize( matrix, fdata, fcontrol, finform )
   IF ( finform%status == GALAHAD_error_call_order ) THEN
     WRITE( 6, "( ' factorize after failed analyse: correct' )" )
   ELSE
     errors = errors + 1
     WRITE( 6, "( ' factorize after failed analyse: status = ', I0,          &
    &  ' FAILED' )" ) finform%status
   END IF
   CALL SLS_terminate( fdata, fcontrol, finform )
   DEALLOCATE( matrix%val, matrix%row, matrix%col, matrix%type )
   IF ( errors > 0 ) THEN
     WRITE( 6, "( /, 1X, I0, ' solver change tests failed' )" ) errors
     STOP 1
   END IF

   CALL MPI_INITIALIZED( mpi_flag, i )
   IF ( mpi_flag ) CALL MPI_FINALIZE( i )
   WRITE( 6, "( /, ' sls tests completed' )" )

!  check that the specification file sets scale-maxit

   BLOCK
     TYPE ( SLS_data_type ), SAVE :: sdata
     TYPE ( SLS_control_type ), SAVE :: control
     TYPE ( SLS_inform_type ), SAVE :: inform
     INTEGER ( KIND = ip_ ) :: spec_unit
     CALL SLS_initialize( 'sytr', sdata, control, inform )
     OPEN( NEWUNIT = spec_unit, STATUS = 'SCRATCH' )
     WRITE( spec_unit, "( 'BEGIN SLS SPECIFICATIONS' )" )
     WRITE( spec_unit, "( '  scale-maxit  3' )" )
     WRITE( spec_unit, "( 'END SLS SPECIFICATIONS' )" )
     REWIND( spec_unit )
     CALL SLS_read_specfile( control, spec_unit )
     CLOSE( spec_unit )
     IF ( control%scale_maxit /= 3 ) THEN
       WRITE( 6, "( ' SLS specification file test FAILED' )" )
       STOP 1
     END IF
     CALL SLS_terminate( sdata, control, inform )
     WRITE( 6, "( ' SLS specification file test passed' )" )
   END BLOCK

!  check that SLS_enquire may be called without D after a definite slblt
!  factorization (pivot_control = 2)

   BLOCK
     TYPE ( SMT_type ) :: dmatrix
     TYPE ( SLS_data_type ), SAVE :: ddata
     TYPE ( SLS_control_type ), SAVE :: control
     TYPE ( SLS_inform_type ), SAVE :: inform
     INTEGER ( KIND = ip_ ) :: dperm( 3 ), dstat
     dmatrix%n = 3 ; dmatrix%ne = 3
     CALL SMT_put( dmatrix%type, 'COORDINATE', dstat )
     ALLOCATE( dmatrix%row( 3 ), dmatrix%col( 3 ), dmatrix%val( 3 ) )
     dmatrix%row = (/ 1_ip_, 2_ip_, 3_ip_ /)
     dmatrix%col = (/ 1_ip_, 2_ip_, 3_ip_ /)
     dmatrix%val = (/ 2.0_rp_, 3.0_rp_, 4.0_rp_ /)
     CALL SLS_initialize( 'slblt', ddata, control, inform )
     control%pivot_control = 2
     CALL SLS_analyse( dmatrix, ddata, control, inform )
     IF ( inform%status == GALAHAD_ok )                                        &
       CALL SLS_factorize( dmatrix, ddata, control, inform )
     IF ( inform%status == GALAHAD_ok )                                        &
       CALL SLS_enquire( ddata, inform, PERM = dperm )
     IF ( inform%status /= GALAHAD_ok ) THEN
       WRITE( 6, "( ' SLS definite enquire test FAILED, status ', I0 )" )      &
         inform%status
       STOP 1
     END IF
     CALL SLS_terminate( ddata, control, inform )
     DEALLOCATE( dmatrix%row, dmatrix%col, dmatrix%val, dmatrix%type )
     WRITE( 6, "( ' SLS definite enquire test passed' )" )
   END BLOCK

!  check the smf-specific features: smf uses its own ordering, so a given
!  PERM is ignored, a request for the solver to scale (scaling < 0) is met
!  by smf's automatic scaling, the inertia and rank are reported, partial
!  solves are available, but solves with L * SQRT(D), SLS_enquire,
!  SLS_alter_d and SLS_fredholm_alternative are not

   BLOCK
     TYPE ( SMT_type ) :: smatrix
     TYPE ( SLS_data_type ), SAVE :: sdata
     TYPE ( SLS_control_type ), SAVE :: control
     TYPE ( SLS_inform_type ), SAVE :: inform
     INTEGER ( KIND = ip_ ) :: sperm( 3 ), sstat, serrors
     REAL ( KIND = rp_ ) :: sx( 3 ), sx2( 3, 2 ), sd( 2, 3 ), stol
     REAL ( KIND = rp_ ), DIMENSION( 3 ), PARAMETER ::                         &
       ssol = (/ 1.0_rp_, 2.0_rp_, 3.0_rp_ /),                                 &
       sb = (/ 4.0_rp_, - 2.0_rp_, 14.0_rp_ /)
     serrors = 0
     stol = EPSILON( 1.0_rp_ ) ** 0.5
     CALL SLS_initialize( 'smf', sdata, control, inform )
     IF ( .NOT. SLS_smf_available( ) ) THEN
       IF ( inform%status /= GALAHAD_unavailable_option ) THEN
         WRITE( 6, "( ' SLS smf unavailable test FAILED, status ', I0 )" )     &
           inform%status
         STOP 1
       END IF
       CALL SLS_terminate( sdata, control, inform )
       WRITE( 6, "( ' SLS smf tests skipped, smf is not available' )" )
     ELSE

!  the indefinite matrix ( 2 1 0 / 1 -3 1 / 0 1 4 ), with one negative
!  eigenvalue, and A ssol = sb

       smatrix%n = 3 ; smatrix%ne = 5
       CALL SMT_put( smatrix%type, 'COORDINATE', sstat )
       ALLOCATE( smatrix%row( 5 ), smatrix%col( 5 ), smatrix%val( 5 ) )
       smatrix%row = (/ 1_ip_, 2_ip_, 2_ip_, 3_ip_, 3_ip_ /)
       smatrix%col = (/ 1_ip_, 1_ip_, 2_ip_, 2_ip_, 3_ip_ /)
       smatrix%val = (/ 2.0_rp_, 1.0_rp_, - 3.0_rp_, 1.0_rp_, 4.0_rp_ /)
       control%scaling = - 1
       sperm = (/ 3_ip_, 1_ip_, 2_ip_ /)
       CALL SLS_analyse( smatrix, sdata, control, inform, PERM = sperm )
       IF ( inform%status == GALAHAD_ok )                                      &
         CALL SLS_factorize( smatrix, sdata, control, inform )
       IF ( inform%status /= GALAHAD_ok .OR. inform%rank /= 3 .OR.             &
            inform%negative_eigenvalues /= 1 ) THEN
         serrors = serrors + 1
         WRITE( 6, "( ' smf factorization: status ', I0, ', rank ', I0,       &
        &  ', negative eigenvalues ', I0, ' FAILED' )" ) inform%status,        &
           inform%rank, inform%negative_eigenvalues
       ELSE

!  solve with one and two right-hand sides

         sx = sb
         CALL SLS_solve( smatrix, sx, sdata, control, inform )
         IF ( inform%status /= GALAHAD_ok .OR.                                 &
              MAXVAL( ABS( sx - ssol ) ) > stol ) THEN
           serrors = serrors + 1
           WRITE( 6, "( ' smf solve FAILED, status ', I0 )" ) inform%status
         END IF
         sx2( : , 1 ) = sb ; sx2( : , 2 ) = 2.0_rp_ * sb
         CALL SLS_solve( smatrix, sx2, sdata, control, inform )
         IF ( inform%status /= GALAHAD_ok .OR.                                 &
              MAXVAL( ABS( sx2( : , 1 ) - ssol ) ) > stol .OR.                 &
              MAXVAL( ABS( sx2( : , 2 ) - 2.0_rp_ * ssol ) ) > stol ) THEN
           serrors = serrors + 1
           WRITE( 6, "( ' smf multiple solve FAILED, status ', I0 )" )         &
             inform%status
         END IF

!  partial solves with L, D and U in turn give the solution

         sx = sb
         CALL SLS_part_solve( 'L', sx, sdata, control, inform )
         IF ( inform%status == GALAHAD_ok )                                    &
           CALL SLS_part_solve( 'D', sx, sdata, control, inform )
         IF ( inform%status == GALAHAD_ok )                                    &
           CALL SLS_part_solve( 'U', sx, sdata, control, inform )
         IF ( inform%status /= GALAHAD_ok .OR.                                 &
              MAXVAL( ABS( sx - ssol ) ) > stol ) THEN
           serrors = serrors + 1
           WRITE( 6, "( ' smf partial solves FAILED, status ', I0 )" )         &
             inform%status
         END IF

!  A is indefinite, so L * SQRT(D) does not exist

         sx = sb
         CALL SLS_part_solve( 'S', sx, sdata, control, inform )
         IF ( inform%status /= GALAHAD_error_inertia ) THEN
           serrors = serrors + 1
           WRITE( 6, "( ' smf S solve FAILED, status ', I0 )" ) inform%status
         END IF

!  unavailable features

         CALL SLS_enquire( sdata, inform, PERM = sperm )
         IF ( inform%status /= GALAHAD_unavailable_option ) THEN
           serrors = serrors + 1
           WRITE( 6, "( ' smf enquire FAILED, status ', I0 )" ) inform%status
         END IF
         sd = 1.0_rp_
         CALL SLS_alter_d( sdata, sd, inform )
         IF ( inform%status /= GALAHAD_error_alter_diagonal ) THEN
           serrors = serrors + 1
           WRITE( 6, "( ' smf alter_d FAILED, status ', I0 )" ) inform%status
         END IF
         sx = sb
         CALL SLS_fredholm_alternative( smatrix, sx, sdata, control, inform )
         IF ( inform%status /= GALAHAD_unavailable_option ) THEN
           serrors = serrors + 1
           WRITE( 6, "( ' smf fredholm FAILED, status ', I0 )" ) inform%status
         END IF
       END IF

!  without pivoting (pivot_control = 2), A is not definite

       control%pivot_control = 2
       CALL SLS_analyse( smatrix, sdata, control, inform )
       IF ( inform%status == GALAHAD_ok )                                      &
         CALL SLS_factorize( smatrix, sdata, control, inform )
       IF ( inform%status /= GALAHAD_error_inertia ) THEN
         serrors = serrors + 1
         WRITE( 6, "( ' smf definite test FAILED, status ', I0 )" )            &
           inform%status
       END IF

!  the singular matrix ( 1 1 0 / 1 1 0 / 0 0 -2 ) has rank 2 and one
!  negative eigenvalue (restart, as SLS_analyse records that A must be
!  definite once pivot_control = 2 has been used)

       CALL SLS_terminate( sdata, control, inform )
       CALL SLS_initialize( 'smf', sdata, control, inform )
       control%pivot_control = 1

       smatrix%val = (/ 1.0_rp_, 1.0_rp_, 1.0_rp_, 0.0_rp_, - 2.0_rp_ /)
       CALL SLS_analyse( smatrix, sdata, control, inform )
       IF ( inform%status == GALAHAD_ok )                                      &
         CALL SLS_factorize( smatrix, sdata, control, inform )
       IF ( inform%status /= GALAHAD_ok .OR. inform%rank /= 2 .OR.             &
            inform%negative_eigenvalues /= 1 ) THEN
         serrors = serrors + 1
         WRITE( 6, "( ' smf singular: status ', I0, ' (', I0, '), rank ', I0, &
        &  ', negative eigenvalues ', I0, ' FAILED' )" ) inform%status,        &
           inform%more_info, inform%rank, inform%negative_eigenvalues
       END IF
       CALL SLS_terminate( sdata, control, inform )
       DEALLOCATE( smatrix%row, smatrix%col, smatrix%val, smatrix%type )
       IF ( serrors > 0 ) THEN
         WRITE( 6, "( 1X, I0, ' SLS smf tests FAILED' )" ) serrors
         STOP 1
       END IF
       WRITE( 6, "( ' SLS smf tests passed' )" )
     END IF
   END BLOCK

   STOP
   END PROGRAM GALAHAD_SLS_test_program
