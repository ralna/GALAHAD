#include <fintrf.h>

!  THIS VERSION: GALAHAD 5.6 - 2026-12-12 AT 16:25 GMT.

! *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-
!
!                 MEX INTERFACE TO GALAHAD_SLBLT
!
! *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-
!
!  Given a symmetric n by n matrix A and an n-vector b or an n by r
!  matrix B, solve the system A x = b or the system AX=B using the
!  multifrontal package SLBLT. The matrix A need not be definite, but
!  if it is known to be positive definite, control.posdef may be set
!  true, and a Cholesky factorization will be used. Advantage is taken
!  of sparse A. Options are provided to factorize a matrix A without
!  solving the system, and to solve systems using previously-determined
!  factors.
!
!  Simple usage -
!
!  to solve a system Ax=b or AX=B
!   [ x, inform ] = galahad_slblt( A, b, control )
!
!  Sophisticated usage -
!
!  to initialize data and control structures prior to factorization
!   [ control ] = galahad_slblt( 'initial' )
!
!  to factorize A
!   [ inform ] = galahad_slblt( 'factor', A, control )
!
!  to solve Ax=b or AX=B using existing factors
!   [ x, inform ] = galahad_slblt( 'solve', b )
!
!  to remove data structures after solution
!   [ inform ] = galahad_slblt( 'final' )
!
!  Usual Input -
!    A: the symmetric matrix A
!    b: a column vector b or matrix of right-hand sides B
!
!  Optional Input -
!    control, a structure containing control parameters.
!      The components are of the form control.value, where
!      value is the name of the corresponding component of
!      the derived type SLBLT_control_type as described in the
!      manual for the fortran 90 package GALAHAD_SLBLT.
!      In particular, control.posdef should be set true if A is
!      known to be positive definite.
!      See: http://galahad.rl.ac.uk/galahad-www/doc/slblt.pdf
!
!  Usual Output -
!   x: the vector of solutions to Ax=b or matrix of solutions to AX=B
!
!  Optional Output -
!    control: see above. Returned values are the defaults
!    inform: a structure containing information parameters
!      The components are of the form inform.value, where
!      value is the name of the corresponding component of
!      the derived type SLBLT_inform_type as described
!      in the manual for the fortran 90 package GALAHAD_SLBLT.
!      See: http://galahad.rl.ac.uk/galahad-www/doc/slblt.pdf
!
! *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-

!  Copyright reserved, Gould/Orban/Toint, for GALAHAD productions
!  Principal author: Nick Gould

!  History -
!   originally released with GALAHAD Version 5.6 December 12th 2026

!  For full documentation, see
!   http://galahad.rl.ac.uk/galahad-www/specs.html

      SUBROUTINE mexFunction( nlhs, plhs, nrhs, prhs )
      USE GALAHAD_MATLAB
      USE GALAHAD_TRANSFER_MATLAB
      USE GALAHAD_SLBLT_MATLAB_TYPES
      USE GALAHAD_SPACE_double, ONLY: SPACE_resize_array, SPACE_dealloc_array
      USE GALAHAD_SLBLT_double, ONLY: SLBLT_data_type, SLBLT_control_type,     &
                                      SLBLT_inform_type, SLBLT_initialize,     &
                                      SLBLT_analyse, SLBLT_factorize,          &
                                      SLBLT_solve, SLBLT_terminate
      USE GALAHAD_SMT_double, ONLY: SMT_type
      IMPLICIT NONE
      INTEGER, PARAMETER :: wp = KIND( 1.0D+0 )

! ------------------------- Do not change -------------------------------

!  keep the above subroutine, argument, and function declarations for use
!  in all your fortran mex files.
!
      INTEGER * 4 :: nlhs, nrhs
      mwPointer :: plhs( * ), prhs( * )

      INTEGER, PARAMETER :: slen = 30
      LOGICAL :: mxIsChar, mxIsStruct
      mwSize :: mxGetString, mxIsNumeric
      mwSize :: mxGetM, mxGetN
      mwPointer :: mxGetPr

      INTEGER ::  mexPrintf
      CHARACTER ( LEN = 200 ) :: str

! -----------------------------------------------------------------------

!  local variables

      INTEGER :: i, info
      INTEGER * 4 :: n, nb, status, alloc_status
      mwSize :: s_len
      mwSize :: a_arg, b_arg, c_arg, x_arg, i_arg

      mwPointer :: a_in, b_in, c_in, rhs_in, x_pr

      CHARACTER ( len = 80 ) :: char_output_unit, filename
      LOGICAL :: opened
      LOGICAL, SAVE :: initial_set = .FALSE., factorized = .FALSE.
      INTEGER :: iores
      CHARACTER ( len = 7 ) :: mode
      TYPE ( SLBLT_pointer_type ) :: SLBLT_pointer
      mwPointer, ALLOCATABLE :: col_ptr( : )

!  arguments for SLBLT

      REAL ( KIND = wp ), ALLOCATABLE, DIMENSION( : ) :: X
      REAL ( KIND = wp ), ALLOCATABLE, DIMENSION( : , : ) :: X2
      TYPE ( SMT_type ), SAVE :: A
      TYPE ( SLBLT_data_type ), SAVE :: data
      TYPE ( SLBLT_control_type ), SAVE :: control
      TYPE ( SLBLT_inform_type ), SAVE :: inform

!  test input/output arguments

      IF ( nrhs < 1 )                                                          &
        CALL mexErrMsgTxt( ' galahad_slblt requires at least 1 input argument' )

!  sophisticated entries

      IF ( mxIsChar( prhs( 1 ) ) ) THEN
        info = mxGetString( prhs( 1 ), mode, 7 )

!  initial entry

        IF ( TRIM( mode ) == 'initial' ) THEN
          IF ( nrhs > 1 )                                                      &
            CALL mexErrMsgTxt( ' Too many input arguments to slblt' )

!  final entry

        ELSE IF ( TRIM( mode ) == 'final' ) THEN
          i_arg = 1
        ELSE
          IF ( nrhs < 2 )                                                      &
            CALL mexErrMsgTxt( ' Too few input arguments to slblt' )

!  factor entry

          IF ( TRIM( mode ) == 'factor' ) THEN
            a_arg = 2
            c_arg = 3
            i_arg = 1

!  solve entry

          ELSE IF ( TRIM( mode ) == 'solve' ) THEN
            b_arg = 2
            c_arg = 2
            x_arg = 1
            i_arg = 2

!  other entry

          ELSE
            CALL mexErrMsgTxt( ' Unrecognised first argument to slblt' )
          END IF
          IF ( nrhs > c_arg )                                                  &
            CALL mexErrMsgTxt( ' Too many input arguments to slblt' )
        END IF

! simple entry

      ELSE
        mode = 'all'
        IF ( nrhs < 2 )                                                        &
          CALL mexErrMsgTxt( ' Too few input arguments to slblt' )
        a_arg = 1
        b_arg = 2
        c_arg = 3
        x_arg = 1
        i_arg = 2
        IF ( nrhs > c_arg )                                                    &
          CALL mexErrMsgTxt( ' Too many input arguments to slblt' )
      END IF

!  initialize the internal structures for slblt

      IF ( TRIM( mode ) == 'initial' .OR. TRIM( mode ) == 'all' ) THEN
        IF ( initial_set ) CALL SLBLT_terminate( data, control, inform )
        CALL SLBLT_initialize( data, control, inform )
        initial_set = .TRUE.
        factorized = .FALSE.

        IF ( TRIM( mode ) == 'initial' ) THEN
          c_arg = 1
          IF ( nlhs > c_arg )                                                  &
            CALL mexErrMsgTxt( ' too many output arguments required' )

!  if required, return the default control parameters

          IF ( nlhs > 0 )                                                      &
            CALL SLBLT_matlab_control_get( plhs( c_arg ), control )
          RETURN
        END IF
      END IF

!  factorize entry

      IF ( TRIM( mode ) == 'factor' .OR. TRIM( mode ) == 'all' ) THEN

!  check that initialize has been called

        IF ( .NOT. initial_set )                                               &
          CALL mexErrMsgTxt( ' "initial" must be called first' )

!  if the control argument is present, extract the input control data

        s_len = slen
        IF ( nrhs >= c_arg ) THEN
          c_in = prhs( c_arg )
          IF ( .NOT. mxIsStruct( c_in ) )                                      &
            CALL mexErrMsgTxt( ' last input argument must be a structure' )
          CALL SLBLT_matlab_control_set( c_in, control, s_len )
        END IF

!  open i/o units

        IF ( control%error > 0 ) THEN
          WRITE( char_output_unit, "( I0 )" ) control%error
          filename = "output_slblt." // TRIM( char_output_unit )
          OPEN( control%error, FILE = filename, FORM = 'FORMATTED',            &
                STATUS = 'REPLACE', IOSTAT = iores )
        END IF

        IF ( control%out > 0 ) THEN
          INQUIRE( control%out, OPENED = opened )
          IF ( .NOT. opened ) THEN
            WRITE( char_output_unit, "( I0 )" ) control%out
            filename = "output_slblt." // TRIM( char_output_unit )
            OPEN( control%out, FILE = filename, FORM = 'FORMATTED',            &
                  STATUS = 'REPLACE', IOSTAT = iores )
          END IF
        END IF

!  input A

        a_in = prhs( a_arg )
        IF ( mxIsNumeric( a_in ) == 0 )                                        &
          CALL mexErrMsgTxt( ' There must be a matrix A ' )
        CALL MATLAB_transfer_matrix( a_in, A, col_ptr, .TRUE. )
        IF ( ALLOCATED( col_ptr ) ) DEALLOCATE( col_ptr, STAT = info )

!  analyse and factorize

        factorized = .FALSE.
        CALL SLBLT_analyse( A, data, control, inform )
        IF ( inform%status < 0 ) THEN
          CALL mexWarnMsgTxt( ' Call to SLBLT_analyse failed ' )
          GO TO 400
        END IF

        CALL SLBLT_factorize( A, data, control, inform )
        IF ( inform%status < 0 ) THEN
          CALL mexWarnMsgTxt( ' Call to SLBLT_factorize failed ' )
          GO TO 400
        END IF
        factorized = .TRUE.
      END IF

!  solve entry

      IF ( TRIM( mode ) == 'solve' .OR. TRIM( mode ) == 'all' ) THEN

!  check that factorize has been called

        IF ( .NOT. factorized )                                                &
          CALL mexErrMsgTxt( ' "factor" must be called successfully first' )

!  check to ensure the input is a number

        b_in = prhs( b_arg )
        IF ( mxIsNumeric( b_in ) == 0 )                                        &
          CALL mexErrMsgTxt( ' There must be a right-hand-side b ' )

!  allocate space for the right-hand side and solution

        n = INT( mxGetM( b_in ), KIND = KIND( n ) )
        IF ( A%n /= n )                                                        &
          CALL mexErrMsgTxt( ' A and b/B must have compatible dimensions ' )

        nb = INT( mxGetN( b_in ), KIND = KIND( n ) )
        rhs_in = mxGetPr( b_in )

!  one right-hand side

        IF ( nb == 1 ) THEN
          CALL SPACE_resize_array( n, X, status, alloc_status )
          IF ( status /= 0 ) CALL mexErrMsgTxt( ' allocate error X' )
          CALL MATLAB_copy_from_ptr( rhs_in, X, n )
          CALL SLBLT_solve( A, X, data, control, inform )

!  multiple right-hand sides

        ELSE
          CALL SPACE_resize_array( n, nb, X2, status, alloc_status )
          IF ( status /= 0 ) CALL mexErrMsgTxt( ' allocate error X2' )
          CALL MATLAB_copy_from_ptr( rhs_in, X2, n, nb )
          CALL SLBLT_solve( A, X2, data, control, inform )
        END IF
        IF ( inform%status < 0 )                                               &
          CALL mexWarnMsgTxt( ' Call to SLBLT_solve failed ' )

!  output solution

        plhs( x_arg ) = MATLAB_create_real( n, nb )
        x_pr = mxGetPr( plhs( x_arg ) )
        IF ( nb == 1 ) THEN
          CALL MATLAB_copy_to_ptr( X, x_pr, n )
        ELSE
          CALL MATLAB_copy_to_ptr( X2, x_pr, n, nb )
        END IF
      END IF

!  final entry

      IF ( TRIM( mode ) == 'final' .OR. TRIM( mode ) == 'all' ) THEN

!  deallocate workspace

        CALL SPACE_dealloc_array( A%row, status, alloc_status )
        CALL SPACE_dealloc_array( A%col, status, alloc_status )
        CALL SPACE_dealloc_array( A%ptr, status, alloc_status )
        CALL SPACE_dealloc_array( A%val, status, alloc_status )
        CALL SPACE_dealloc_array( A%type, status, alloc_status )
        CALL SPACE_dealloc_array( X, status, alloc_status )
        CALL SPACE_dealloc_array( X2, status, alloc_status )
        IF ( initial_set ) CALL SLBLT_terminate( data, control, inform )
        initial_set = .FALSE.
        factorized = .FALSE.
      END IF

!  print details to Matlab window

  400 CONTINUE
      IF ( control%out > 0 ) THEN
        REWIND( control%out, err = 500 )
        DO
          READ( control%out, "( A )", end = 500 ) str
          i = mexPrintf( TRIM( str ) // ACHAR( 10 ) )
        END DO
      END IF
  500 CONTINUE

!  empty the file, which the echo has left after its end-of-file record, so
!  that a later call can write to it and echoes only its own output

      IF ( control%out > 0 ) THEN
        REWIND( control%out, ERR = 501 )
        ENDFILE( control%out, ERR = 501 )
        REWIND( control%out, ERR = 501 )
      END IF
  501 CONTINUE

!  create inform output structure

      CALL SLBLT_matlab_inform_create( plhs( i_arg ), SLBLT_pointer )

!  record output information

      CALL SLBLT_matlab_inform_get( inform, SLBLT_pointer )

!  close any opened io units

      IF ( TRIM( mode ) == 'final' .OR. TRIM( mode ) == 'all' ) THEN
        IF ( control%error > 0 ) THEN
          INQUIRE( control%error, OPENED = opened )
          IF ( opened ) CLOSE( control%error )
        END IF

        IF ( control%out > 0 ) THEN
          INQUIRE( control%out, OPENED = opened )
          IF ( opened ) CLOSE( control%out )
        END IF
      END IF

      RETURN

!  End of subroutine mexFunction

      END SUBROUTINE mexFunction
