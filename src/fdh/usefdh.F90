! THIS VERSION: GALAHAD 5.6 - 2026-12-15 AT 13:10 GMT.

#include "galahad_modules.h"
#include "cutest_routines.h"

!-*-*-*-*-*-*-*-*-*-  G A L A H A D   U S E _ F D H  -*-*-*-*-*-*-*-*-*-*-

!  Nick Gould, for GALAHAD productions
!  Copyright reserved
!  October 11th 2013

   MODULE GALAHAD_USEFDH_precision

!  This is the driver program for running FDH for a variety of computing
!  systems. It opens and closes all the files, allocate arrays, reads and
!  checks data, and calls the appropriate minimizers

     USE GALAHAD_KINDS_precision
     USE GALAHAD_FDH_precision
     USE GALAHAD_SPECFILE_precision
     USE GALAHAD_COPYRIGHT
     USE GALAHAD_SPACE_precision
     USE GALAHAD_RAND_precision
     USE GALAHAD_CLOCK
     USE GALAHAD_CUTEST_precision
     USE GALAHAD_USERDATA_precision
     USE CUTEST_INTERFACE_precision
     USE GALAHAD_SYMBOLS
     USE GALAHAD_NORMS_precision, ONLY : TWO_NORM
     IMPLICIT NONE

     PRIVATE
     PUBLIC :: USE_FDH

   CONTAINS

!-*-*-*-*-*-*-*-*-*-  U S E _ F D H   S U B R O U T I N E  -*-*-*-*-*-*-*-

     SUBROUTINE USE_FDH( input )

!  Dummy argument

     INTEGER ( KIND = ip_ ), INTENT( IN ) :: input

!  Save the local variables, so that the large derived types are not
!  put on the stack

     SAVE

!-------------------------------
!   D e r i v e d   T y p e s
!-------------------------------

     TYPE ( FDH_control_type ) :: control
     TYPE ( FDH_inform_type ) :: inform
     TYPE ( FDH_data_type ) :: data

!-----------------------------------------------
!   L o c a l   P a r a m e t e r s
!-----------------------------------------------

!  problem input characteristics

     INTEGER ( KIND = ip_ ) :: iores, i, j, k, l, lh, m, n, nnzh, nz
!    INTEGER ( KIND = ip_ ) :: difs, difs_max
     INTEGER ( KIND = ip_ ) :: alloc_stat, status
     REAL ( KIND = rp_ ) :: pert, clocka, clocke, clocks, f
     REAL ( KIND = rp_ ) :: clock( 2 ), error( 2 )
     LOGICAL :: filexx, is_specfile
     CHARACTER ( LEN =  1 ) :: ptype
     CHARACTER ( LEN =  10 ) :: pname
     TYPE ( RAND_seed ) :: seed
     TYPE ( USERDATA_type ) :: userdata

     INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: ROW, COL
     INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: ROW_lower
     INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: DIAG_lower, PTR
     REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: VAL, H_lower, H_est, G
     REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: X, X_l, X_u, STEPSIZE
     REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: LAMBDA, C_l, C_u
     LOGICAL, ALLOCATABLE, DIMENSION( : ) :: EQUATN, LINEAR

!  input/output file characteristics

     INTEGER ( KIND = ip_ ) :: out  = 6
     INTEGER ( KIND = ip_ ) :: errout = 6
     INTEGER ( KIND = ip_ ), PARAMETER :: io_buffer = 11

!  specfile characteristics

     INTEGER ( KIND = ip_ ), PARAMETER :: input_specfile = 34
     INTEGER ( KIND = ip_ ), PARAMETER :: lspec = 8
     CHARACTER ( LEN = 16 ) :: specname = 'RUNFDH'
     TYPE ( SPECFILE_item_type ), DIMENSION( lspec ) :: spec
     CHARACTER ( LEN = 16 ) :: runspec = 'RUNFDH.SPC'

!  default values for specfile-defined parameters

     INTEGER ( KIND = ip_ ) :: print_level = 1
     INTEGER ( KIND = ip_ ) :: max_sy = 100
     INTEGER ( KIND = ip_ ) :: rfiledevice = 47
     INTEGER ( KIND = ip_ ) :: sfiledevice = 62
     LOGICAL :: write_solution       = .FALSE.
     LOGICAL :: write_result_summary = .FALSE.
     CHARACTER ( LEN = 30 ) :: rfilename = 'FDHRES.d'
     CHARACTER ( LEN = 30 ) :: sfilename = 'FDHSOL.d'

!  ------------------ Open the specfile for FDH ----------------

     INQUIRE( FILE = runspec, EXIST = is_specfile )
     IF ( is_specfile ) THEN
       OPEN( input_specfile, FILE = runspec, FORM = 'FORMATTED', STATUS = 'OLD')

!   Define the keywords

       spec( 1 )%keyword = 'write-solution'
       spec( 2 )%keyword = 'solution-file-name'
       spec( 3 )%keyword = 'solution-file-device'
       spec( 4 )%keyword = 'write-result-summary'
       spec( 5 )%keyword = 'result-summary-file-name'
       spec( 6 )%keyword = 'result-summary-file-device'
       spec( 7 )%keyword = 'maximum-differences-allowed'
       spec( 8 )%keyword = 'print-level'

!   Read the specfile

       CALL SPECFILE_read( input_specfile, specname, spec, lspec, errout )

!   Interpret the result

       CALL SPECFILE_assign_logical( spec( 1 ), write_solution, errout )
       CALL SPECFILE_assign_string ( spec( 2 ), sfilename, errout )
       CALL SPECFILE_assign_integer( spec( 3 ), sfiledevice, errout )
       CALL SPECFILE_assign_logical( spec( 4 ), write_result_summary, errout )
       CALL SPECFILE_assign_string ( spec( 5 ), rfilename, errout )
       CALL SPECFILE_assign_integer( spec( 6 ), rfiledevice, errout )
       CALL SPECFILE_assign_integer( spec( 7 ), max_sy, errout )
       CALL SPECFILE_assign_integer( spec( 8 ), print_level, errout )
     END IF

!  If required, open a file for the results

     IF ( write_result_summary ) THEN
       INQUIRE( FILE = rfilename, EXIST = filexx )
       IF ( filexx ) THEN
          OPEN( rfiledevice, FILE = rfilename, FORM = 'FORMATTED',             &
                STATUS = 'OLD', POSITION = 'APPEND', IOSTAT = iores )
       ELSE
          OPEN( rfiledevice, FILE = rfilename, FORM = 'FORMATTED',             &
                STATUS = 'NEW', IOSTAT = iores )
       END IF
       IF ( iores /= 0 ) THEN
         WRITE( errout,                                                        &
        &  "( ' IOSTAT = ', I0, ' when opening file ', A, '. Stopping ' )" )   &
           iores, rfilename
         STOP
       END IF
       READ( INPUT, "( /, I2, A8  )" ) iores, pname
       REWIND( input )
       WRITE( rfiledevice, "( A10 )" ) pname
     END IF

!  If required, open a file for the solution

     IF ( write_solution ) THEN
       INQUIRE( FILE = sfilename, EXIST = filexx )
       IF ( filexx ) THEN
          OPEN( sfiledevice, FILE = sfilename, FORM = 'FORMATTED',             &
                STATUS = 'OLD', IOSTAT = iores )
       ELSE
          OPEN( sfiledevice, FILE = sfilename, FORM = 'FORMATTED',             &
                STATUS = 'NEW', IOSTAT = iores )
       END IF
       IF ( iores /= 0 ) THEN
         WRITE( errout,                                                        &
        &  "( ' IOSTAT = ', I0, ' when opening file ', A, '. Stopping ' )" )   &
           iores, sfilename
         STOP
       END IF
     END IF

!  set copyright

     IF ( out > 0 ) CALL COPYRIGHT( out, '2013' )

!  set up control parameters prior to the next solution

     CALL FDH_initialize( data, control, inform )
     IF ( is_specfile ) CALL FDH_read_specfile( control, input_specfile )

!  determine the number of variables

     CALL CUTEST_cdimen_r( status, input, n, m )
     IF ( status /= 0 ) GO TO 910

!  allocate suitable arrays

     ALLOCATE( X( n ), X_l( n ), X_u( n ), G( n ), STAT = alloc_stat )
     IF ( alloc_stat /= 0 ) THEN
       WRITE( out, 2000 ) 'X', alloc_stat ; STOP
     END IF

     IF ( m > 0 ) THEN
       ALLOCATE( LAMBDA( m ), C_l( m ), C_u( m ), EQUATN( m ), LINEAR( m ),    &
                 STAT = alloc_stat )
       IF ( alloc_stat /= 0 ) THEN
         WRITE( out, 2000 ) 'X', alloc_stat ; STOP
       END IF
     END IF

!  set up the data structures necessary to hold the group partially
!  separable objective function

     IF ( m > 0 ) THEN
       CALL CUTEST_csetup_r( status, input, out, io_buffer, n, m, X, X_l,      &
                             X_u, LAMBDA, C_l, C_u, EQUATN, LINEAR,            &
                             0_ip_, 0_ip_, 0_ip_ )
       ptype = 'C'
     ELSE
       CALL CUTEST_usetup_r( status, input, out, io_buffer, n, X, X_l, X_u )
       ptype = 'U'
     END IF
     IF ( status /= 0 ) GO TO 910

!  perturb X

     DO i = 1, n
       CALL RAND_random_real( seed, .TRUE., pert )
       IF ( X_l( i ) == X_u( i ) ) THEN
         X( i ) = X_l( i )
       ELSE IF ( X( i ) <= X_l( i ) ) THEN
         X( i ) = X_l( i ) + pert * MIN( 1.0_rp_, X_u( i ) - X_l( i ) )
       ELSE IF ( X( i ) >= X_u( i ) ) THEN
         X( i ) = X_u( i ) - pert * MIN( 1.0_rp_, X_u( i ) - X_l( i ) )
       ELSE
         X( i ) = X( i ) + pert * MIN( 1.0_rp_, X_u( i ) - X( i ) )
       END IF
     END DO

     IF ( m > 0 ) THEN
       DO i = 1, m
         CALL RAND_random_real( seed, .FALSE., LAMBDA( i ) )
       END DO
     END IF

!  discover the problem name

     CALL CUTEST_probname_r( status, pname )
     IF ( status /= 0 ) GO TO 910

!  compute the number of nonzeros in the Hessian

     IF ( m > 0 ) THEN
       CALL CUTEST_cdimsh_r( status, nnzh )
     ELSE
       CALL CUTEST_udimsh_r( status, nnzh )
     END IF
     IF ( status /= 0 ) GO TO 910

     WRITE( 6, "( ' Problem ', A, ': n = ', I0, ', nnzh = ', I0 )" )           &
       TRIM( pname ), n, nnzh

!  allocate space to hold the Hessian

     lh = nnzh
     ALLOCATE( ROW( lh ), COL( lh ), VAL( lh ), STAT = alloc_stat )
     IF ( alloc_stat /= 0 ) THEN
       WRITE( out, 2000 ) 'VAL', alloc_stat ; STOP
     END IF

!  compute the Hessian sparsity pattern

     IF ( m > 0 ) THEN
!      CALL CUTEST_cshp_r( status, n, nnzh, lh, ROW, COL )
     ELSE
!      CALL CUTEST_ushp_r( status, n, nnzh, lh, ROW, COL )
     END IF
     IF ( status /= 0 ) GO TO 910

!  compute the gradient, as well as the exact Hessian for comparison purposes

     IF ( m > 0 ) THEN
       CALL CUTEST_clfg_r( status, n, m, X, LAMBDA, f, G, .TRUE. )
       IF ( status /= 0 ) GO TO 910
       CALL CUTEST_csh_r( status, n, m, X, LAMBDA, nnzh, lh, VAL, ROW, COL )
     ELSE
       CALL CUTEST_ugr_r( status, n, X, G )
       IF ( status /= 0 ) GO TO 910
       CALL CUTEST_ush_r( status, n, X, nnzh, lh, VAL, ROW, COL )
     END IF
     IF ( status /= 0 ) GO TO 910

     ALLOCATE( DIAG_lower( n + 1 ), PTR( n ), STEPSIZE( n ), STAT = alloc_stat )
     IF ( alloc_stat /= 0 ) THEN
       WRITE( out, 2000 ) 'PTR', alloc_stat ; STOP
     END IF

!  store the lower triangle of the Hessian by columns, with each
!  diagonal occuring as the first entry in its colum

     PTR( : n ) = 1
     DO l = 1, nnzh
       i = ROW( l ) ; j = COL( l )
       IF ( i /= j ) THEN
         k = MIN( i, j )
         PTR( k ) = PTR( k ) + 1
       END IF
     END DO

     i = COUNT( PTR( : n ) == 0 )
     IF ( i > 0 ) WRITE(6,*) ' null rows = ', i

     DIAG_lower( 1 ) = 1
     DO i = 1, n - 1
       DIAG_lower( i + 1 ) = DIAG_lower( i ) + PTR( i )
     END DO
     nz = DIAG_lower( n ) + PTR( n ) - 1
     DIAG_lower( n + 1 ) = nz + 1

     ALLOCATE( ROW_lower( nz ), H_lower( nz ), H_est( nz ), STAT = alloc_stat )
     IF ( alloc_stat /= 0 ) THEN
       WRITE( out, 2000 ) 'H_lower', alloc_stat ; STOP
     END IF

     PTR( : n ) = DIAG_lower( : n ) + 1
     H_lower( DIAG_lower( : n ) ) = 0.0_rp_
     DO i = 1, n
       ROW_lower( DIAG_lower( i ) ) = i
     END DO

     DO l = 1, nnzh
       i = ROW( l ) ; j = COL( l )
       IF ( i /= j ) THEN
         k = MIN( i, j )
         ROW_lower( PTR( k ) ) = MAX( i, j )
         H_lower( PTR( k ) ) = VAL( l )
         PTR( k ) = PTR( k ) + 1
       ELSE
         ROW_lower( DIAG_lower( i ) ) = i
         H_lower( DIAG_lower( i ) ) = VAL( l )
       END IF
     END DO

! analyse the sparsity

     CALL CLOCK_time( clocks )
!    CALL FDH_analyse( n, nnzh, ROW, COL, data, control, inform )
     CALL FDH_analyse( n, nz, ROW_lower, DIAG_lower, data, control, inform )
     CALL CLOCK_time( clocke )
     clocka = clocke - clocks
     IF ( inform%status /= 0 ) THEN
       WRITE( 6, "( ' return with error status ', I0, ' from FDH_analyse' )" ) &
         inform%status ; STOP
     END IF

     WRITE( 6, "( 1X, I0, ' differences required, partial clock time = ',      &
    &             F0.3 )" ) inform%products, clocka

!  approximate the Hessian

!    IF ( inform%differences_needed <= max_sy ) THEN
!      control%approximation_algorithm = 0
!      difs = inform%differences_needed
!      difs = difs_max

       STEPSIZE = 0.000001_rp_
       CALL CLOCK_time( clocks )
!      CALL FDH_estimate( n, nnzh, ROW, COL, difs_max, difs, RD, n, difs, S,   &
!                         n, difs, Y, VAL_est, data, control, inform )

10     CONTINUE
       CALL FDH_estimate( n, nz, ROW_lower, DIAG_lower, X, G, STEPSIZE, H_est, &
                          data, control, inform, userdata )
       IF ( inform%status == 0 ) THEN              ! Success
!        WRITE( 6, "( /, ' At 2nd point, nonzeros in Hessian matrix are ', /,  &
!       &             ( 5ES12.4 ) )" ) ( H_est( i ), i = 1, nz )
       ELSE IF ( inform%status > 0 ) THEN  ! Reverse communication required
         IF ( m > 0 ) THEN
           CALL CUTEST_clfg_r( status, n, m, data%X( : n ), LAMBDA, f,         &
                               data%G( : n ), .TRUE. )
         ELSE
           CALL CUTEST_ugr_r( status, n, data%X( : n ), data%G( : n ) )
         END IF
         GO TO 10
       ELSE  ! Failure
         WRITE( 6, "( ' return with nonzero status ', I0,                      &
        &   ' from FDH_estimate' )" ) inform%status ; STOP
       END IF

       CALL CLOCK_time( clocke )
       IF ( inform%status /= 0 ) THEN
         WRITE( 6, "( ' return with error status ', I0, ' from FDH_estimate')")&
           inform%status
         IF ( inform%status == GALAHAD_error_upper_entry ) THEN
           WRITE( 6, "( ' entry in the upper triangle in row ', I0 )" )        &
             inform%bad_row
         END IF
         STOP
       END IF

!  compute the error

       IF ( nnzh > 0 ) THEN
         error( 1 ) = MAXVAL( ABS( H_lower( : nz ) - H_est( : nz ) ) /         &
                              MAX( 1.0_rp_, ABS( H_lower( : nz ) ) ) )
       ELSE
         error( 1 ) = 0.0_rp_
       END IF
       clock( 1 ) = clocke - clocks + clocka
       WRITE( 6, "( ' maximum relative error = ', ES10.4,                      &
     &  ', clock time = ', F0.3 )" ) error( 1 ), clock( 1 )

!    WRITE( 6, "( ' maximum values (true, estimate) = ', 2ES11.4 )" )          &
!      MAXVAL( ABS( VAL( : nnzh ) ) ), MAXVAL( ABS( VAL_est( : nnzh ) ) )
     IF ( print_level > 1 ) THEN
       WRITE( 6, "( '    row    col     true         est       error' )" )
       DO i = 1, n
        DO l = DIAG_lower( i ), DIAG_lower( i + 1 ) - 1
          j = ROW_lower( l )
          WRITE( 6, "( 2I7, 3ES12.4 )" ) i, j, ABS( H_lower( l ) ),            &
            ABS( H_est( l ) ), ABS( H_lower( l ) - H_est( l ) )
         END DO
       END DO
     END IF

     IF ( write_result_summary ) THEN
       BACKSPACE( rfiledevice )
       WRITE( rfiledevice, "( A10, 1X, A1, I7, 2( ES12.4, F12.3 ) )" )         &
         pname, ptype, n, error( 1 ), clock( 1 )
       CLOSE( rfiledevice )
     END IF

!  if required, write the estimated and true Hessian entries to the file
!  opened above

     IF ( write_solution ) THEN
       WRITE( sfiledevice, "( /, ' Problem:    ', A10, /, ' Solver :   ',      &
      &  'FDH', /, ' n = ', I0, ', lower-triangular nonzeros = ', I0,          &
      &  ', maximum relative error = ', ES11.4, //,                            &
      &  '    row    col       estimate             true       rel error' )" ) &
         pname, n, nz, error( 1 )
       DO i = 1, n
         DO l = DIAG_lower( i ), DIAG_lower( i + 1 ) - 1
           WRITE( sfiledevice, "( 2I7, 2ES24.16, ES11.4 )" ) i,                &
             ROW_lower( l ), H_est( l ), H_lower( l ),                         &
             ABS( H_lower( l ) - H_est( l ) ) /                                &
               MAX( 1.0_rp_, ABS( H_lower( l ) ) )
         END DO
       END DO
       CLOSE( sfiledevice )
     END IF

     DEALLOCATE( ROW_lower, DIAG_lower, PTR, ROW, COL, VAL, H_lower, H_est )

!  close any opened files and deallocate arrays

     IF ( is_specfile ) CLOSE( input_specfile )
     IF ( m > 0 ) THEN
       CALL CUTEST_cterminate_r( status )
     ELSE
       CALL CUTEST_uterminate_r( status )
     END IF
     RETURN

 910 CONTINUE
     WRITE( out, "( ' CUTEst error, status = ', I0, ', stopping' )" ) status
     RETURN

!  Non-executable statements

 2000 FORMAT( ' Allocation error, variable ', A, ' status = ', I0 )

!  End of subroutine USE_FDH

     END SUBROUTINE USE_FDH

!  End of module USEFDH

   END MODULE GALAHAD_USEFDH_precision
