! THIS VERSION: GALAHAD 5.6 - 2026-12-10 AT 12:59 GMT.

#include "galahad_modules.h"

!-*-*-*-*-*-*-*-*-*- G A L A H A D _ B S C   M O D U L E -*-*-*-*-*-*-*-*-

!  Copyright reserved, Gould/Orban/Toint, for GALAHAD productions
!  Principal author: Nick Gould

!  History -
!   development started July 27th 2008 as an extract from SBLS
!   originally released GALAHAD Version 2.3. August 1st 2008

!  For full documentation, see
!   http://galahad.rl.ac.uk/galahad-www/specs.html

   MODULE GALAHAD_BSC_precision

!      ------------------------------------
!     |                                    |
!     | Given matrices A and (diagonal) D, |
!     | build the "Schur complement"       |
!     |                                    |
!     |         S  =  A D A^T              |
!     |                                    |
!      ------------------------------------

      USE GALAHAD_KINDS_precision
      USE GALAHAD_STRING, ONLY: STRING_upper_case
      USE GALAHAD_CLOCK
      USE GALAHAD_SYMBOLS
      USE GALAHAD_SPACE_precision
      USE GALAHAD_SMT_precision
      USE GALAHAD_QPT_precision, ONLY: QPT_keyword_A
      USE GALAHAD_SPECFILE_precision

      IMPLICIT NONE

      PRIVATE
      PUBLIC :: BSC_initialize, BSC_read_specfile, BSC_form,                   &
                BSC_terminate, BSC_full_initialize, BSC_full_terminate,        &
                BSC_information, BSC_import, BSC_reset_control, BSC_form_s,    &
                SMT_type, SMT_put, SMT_get

!----------------------
!   I n t e r f a c e s
!----------------------

     INTERFACE BSC_initialize
       MODULE PROCEDURE BSC_initialize, BSC_full_initialize
     END INTERFACE BSC_initialize

     INTERFACE BSC_terminate
       MODULE PROCEDURE BSC_terminate, BSC_full_terminate
     END INTERFACE BSC_terminate

!-------------------------------------------------
!  D e r i v e d   t y p e   d e f i n i t i o n s
!-------------------------------------------------

!  - - - - - - - - - - - - - - - - - - - - - - -
!   control derived type with component defaults
!  - - - - - - - - - - - - - - - - - - - - - - -

      TYPE, PUBLIC :: BSC_control_type

!   error and warning diagnostics occur on stream error

        INTEGER ( KIND = ip_ ) :: error = 6

!   general output occurs on stream out

        INTEGER ( KIND = ip_ ) :: out = 6

!   the level of output required is specified by print_level

        INTEGER ( KIND = ip_ ) :: print_level = 0

!  maximum permitted number of nonzeros in a column of A; -ve means unlimited

        INTEGER ( KIND = ip_ ) :: max_col = - 1

!  how much has A changed since last factorization:
!   0 = not changed, 1 = values changed, 2 = structure changed
!   3 = structure changed but values not required

        INTEGER ( KIND = ip_ ) :: new_a = 2

!  how much extra space is to be allocated in S above that needed to
!   hold the Schur complement

        INTEGER ( KIND = ip_ ) :: extra_space_s = 0

!  should s%ptr also be set to indicate the first entry in each column of S?

        LOGICAL :: s_also_by_column = .FALSE.

!   if %space_critical true, every effort will be made to use as little
!     space as possible. This may result in longer computation time

        LOGICAL :: space_critical = .FALSE.

!   if %deallocate_error_fatal is true, any array/pointer deallocation error
!     will terminate execution. Otherwise, computation will continue

        LOGICAL :: deallocate_error_fatal = .FALSE.

!  all output lines will be prefixed by %prefix(2:LEN(TRIM(%prefix))-1)
!   where %prefix contains the required string enclosed in
!   quotes, e.g. "string" or 'string'

        CHARACTER ( LEN = 30 ) :: prefix = '""                            '
      END TYPE BSC_control_type

!  - - - - - - - - - - - - - - - - - - - - - - -
!   inform derived type with component defaults
!  - - - - - - - - - - - - - - - - - - - - - - -

      TYPE, PUBLIC :: BSC_inform_type

!  return status. See SBLS_form for details

        INTEGER ( KIND = ip_ ) :: status = 0

!  the status of the last attempted allocation/deallocation

        INTEGER ( KIND = ip_ ) :: alloc_status = 0

!  the name of the array for which an allocation/deallocation error ocurred

        CHARACTER ( LEN = 80 ) :: bad_alloc = REPEAT( ' ', 80 )

!  the maximum number of entries in a column of A

        INTEGER ( KIND = ip_ ) :: max_col_a = - 1

!  the number of columns of A that have more than control%max_col entries

        INTEGER ( KIND = ip_ ) :: exceeds_max_col = 0

!  the total CPU time spent in the package

       REAL ( KIND = rp_ ) :: time = 0.0

!  the total clock time spent in the package

        REAL ( KIND = rp_ ) :: clock_time = 0.0

      END TYPE BSC_inform_type

!  - - - - - - - - - - - - - - - - - - - - - - -
!   data derived type with component defaults
!  - - - - - - - - - - - - - - - - - - - - - - -

      TYPE, PUBLIC :: BSC_data_type
        PRIVATE
        TYPE ( SMT_type ) :: S
        INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: A_col_ptr
        INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: A_by_rows
        INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: A_row
        INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: A_row_ptr
        INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: A_by_cols
        INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: IW
        INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: IW2
        REAL ( KIND = rp_ ), ALLOCATABLE, DIMENSION( : ) :: W
      END TYPE BSC_data_type

!  - - - - - - - - - - - -
!   full_data derived type
!  - - - - - - - - - - - -

      TYPE, PUBLIC :: BSC_full_data_type
        LOGICAL :: f_indexing = .TRUE.
        INTEGER ( KIND = ip_ ) :: m, n, s_ne
        TYPE ( BSC_data_type ) :: BSC_data
        TYPE ( BSC_control_type ) :: BSC_control
        TYPE ( BSC_inform_type ) :: BSC_inform
        TYPE ( SMT_type ) :: A, S
      END TYPE BSC_full_data_type

   CONTAINS

!-*-*-*-*-*-   B S C  _ I N I T I A L I Z E   S U B R O U T I N E   -*-*-*-*-*

      SUBROUTINE BSC_initialize( data, control, inform )

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-
!
!  Default control data for BSC. This routine should be called before BSC_form
!
!  -----------------------------------------------------------------------------
!
!  Arguments:
!
!  data     private internal data
!  control  a structure containing control information. See preamble
!  inform   a structure containing output information. See preamble
!
! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

      TYPE ( BSC_control_type ), INTENT( OUT ) :: control
      TYPE ( BSC_data_type ), INTENT( INOUT ) :: data
      TYPE ( BSC_inform_type ), INTENT( OUT ) :: inform

      inform%status = GALAHAD_ok

      RETURN

!  End of BSC_initialize

      END SUBROUTINE BSC_initialize

!- G A L A H A D -  B S C _ F U L L _ I N I T I A L I Z E  S U B R O U T I N E -

     SUBROUTINE BSC_full_initialize( data, control, inform )

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!   Provide default values for BSC controls

!   Arguments:

!   data     private internal data
!   control  a structure containing control information. See preamble
!   inform   a structure containing output information. See preamble

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( BSC_full_data_type ), INTENT( INOUT ) :: data
     TYPE ( BSC_control_type ), INTENT( OUT ) :: control
     TYPE ( BSC_inform_type ), INTENT( OUT ) :: inform

     CALL BSC_initialize( data%bsc_data, control, inform )

     RETURN

!  End of subroutine BSC_full_initialize

     END SUBROUTINE BSC_full_initialize

!-*-*-*-   B S C _ R E A D _ S P E C F I L E  S U B R O U T I N E   -*-*-*-

      SUBROUTINE BSC_read_specfile( control, device, alt_specname )

!  Reads the content of a specification file, and performs the assignment of
!  values associated with given keywords to the corresponding control parameters

!  The defauly values as given by BSC_initialize could (roughly)
!  have been set as:

!  BEGIN BSC SPECIFICATIONS (DEFAULT)
!   error-printout-device                           6
!   printout-device                                 6
!   print-level                                     0
!   has-a-changed                                   2
!   maximum-column-nonzeros-in-schur-complement     -1
!   extra-space-in-s                                0
!   also-store-s-by-column                          no
!   space-critical                                  no
!   deallocate-error-fatal                          no
!   output-line-prefix                              ""
!  END BSC SPECIFICATIONS

!  Dummy arguments

      TYPE ( BSC_control_type ), INTENT( INOUT ) :: control
      INTEGER ( KIND = ip_ ), INTENT( IN ) :: device
      CHARACTER( LEN = 16 ), OPTIONAL :: alt_specname

!  Programming: Nick Gould and Ph. Toint, January 2002.

!  Local variables

      INTEGER ( KIND = ip_ ), PARAMETER :: error = 1
      INTEGER ( KIND = ip_ ), PARAMETER :: out = error + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: print_level = out + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: new_a = print_level + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: max_col = new_a + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: space_critical = max_col + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: extra_space_s = space_critical + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: s_also_by_column = extra_space_s + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: deallocate_error_fatal              &
                                             = s_also_by_column + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: prefix = deallocate_error_fatal + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: lspec = prefix
      CHARACTER( LEN = 3 ), PARAMETER :: specname = 'BSC'
      TYPE ( SPECFILE_item_type ), DIMENSION( lspec ) :: spec

!  Define the keywords

     spec%keyword = ''

!  Integer key-words

      spec( error )%keyword = 'error-printout-device'
      spec( out )%keyword = 'printout-device'
      spec( print_level )%keyword = 'print-level'
      spec( new_a )%keyword = 'has-a-changed'
      spec( max_col )%keyword = 'maximum-column-nonzeros-in-schur-complement'
      spec( extra_space_s )%keyword = 'extra-space-in-s'

!  Logical key-words


      spec( s_also_by_column )%keyword = 'also-store-s-by-column'
      spec( space_critical )%keyword = 'space-critical'
      spec( deallocate_error_fatal )%keyword = 'deallocate-error-fatal'

!  Character key-words

     spec( prefix )%keyword = 'output-line-prefix'

!  Read the specfile

     IF ( PRESENT( alt_specname ) ) THEN
       CALL SPECFILE_read( device, alt_specname, spec, lspec, control%error )
     ELSE
       CALL SPECFILE_read( device, specname, spec, lspec, control%error )
     END IF

!  Interpret the result

!  Set integer values

     CALL SPECFILE_assign_value( spec( error ),                               &
                                  control%error,                               &
                                  control%error )
      CALL SPECFILE_assign_value( spec( out ),                                 &
                                  control%out,                                 &
                                  control%error )
      CALL SPECFILE_assign_value( spec( print_level ),                         &
                                  control%print_level,                         &
                                  control%error )
      CALL SPECFILE_assign_value( spec( new_a ),                               &
                                  control%new_a,                               &
                                  control%error )
      CALL SPECFILE_assign_value( spec( max_col ),                             &
                                  control%max_col,                             &
                                  control%error )
      CALL SPECFILE_assign_value( spec( extra_space_s ),                       &
                                  control%extra_space_s,                       &
                                  control%error )

!  Set logical values


      CALL SPECFILE_assign_value( spec( s_also_by_column ),                    &
                                  control%s_also_by_column,                    &
                                  control%error )
      CALL SPECFILE_assign_value( spec( space_critical ),                      &
                                  control%space_critical,                      &
                                  control%error )
      CALL SPECFILE_assign_value( spec( deallocate_error_fatal ),              &
                                  control%deallocate_error_fatal,              &
                                  control%error )

!  Set charcter values

      CALL SPECFILE_assign_value( spec( prefix ),                              &
                                  control%prefix,                              &
                                  control%error )

      RETURN

      END SUBROUTINE BSC_read_specfile

!-*-*-*-*-*-*-*-*-*-   B S C _ F O R M   S U B R O U T I N E   -*-*-*-*-*-*-*-*-

      SUBROUTINE BSC_form( m, n, A, S, data, control, inform, D )

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*
!
!  Form the "Schur-complement" matrix S = A D A^T
!
!  *-*-*-*-*-*-*-*-*-*-*-*-  A R G U M E N T S  -*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*
!
!  For full details see the specification sheet for GALAHAD_BSC.
!
!   ** NB. default real/complex means double precision real/complex in
!   ** GALAHAD_BSC_precision
!
!  m is a scalar integer variable that must hold the number of rows of A.
!
!  n is a scalar integer variable that must hold the number of columns of A.
!
!  A is scalar variable of type SMT_TYPE that must hold the matrix A. A may be
!   input in dense, sparse co-ordinate or sparse row-wise form. The following
!   components are used here:
!
!   A%type is an allocatable array of rank one and type default character, that
!    is used to indicate the storage scheme used. If the dense storage scheme
!    is used, the first five components of A%type must contain the string DENSE.
!    For the sparse co-ordinate scheme, the first ten components of A%type must
!    contain the string COORDINATE, for the sparse row-wise storage scheme,
!    and the first fourteen components of A%type must contain the string
!    SPARSE_BY_ROWS.
!
!    For convenience, the procedure SMT_put may be used to allocate sufficient
!    space and insert the required keyword into A%type. For example, if nlp is
!    of derived type packagename_problem_type and involves a Hessian we wish to
!    store using the co-ordinate scheme, we may simply
!
!         CALL SMT_put( nlp%A%type, 'COORDINATE' )
!
!    See the documentation for the galahad package SMT for further details on
!    the use of SMT_put.

!   A%ne is a scalar variable of type default integer, that holds the number of
!    entries in the matrix A in the sparse co-ordinate storage scheme. It need
!    not be set for any of the other schemes.
!
!   A%val is a rank-one allocatable array of type default real, that holds
!    the values of the entries of the matrix A in any of the available storage
!    schemes.
!
!   A%row is a rank-one allocatable array of type default integer, that holds
!    the row indices of the matrix A in the sparse co-ordinate storage scheme.
!    It need not be allocated for any of the other two schemes.
!
!   A%col is a rank-one allocatable array variable of type default integer,
!    that holds the column indices of the matrix A in either the sparse
!    co-ordinate, or the sparse row-wise storage scheme. It need not
!    be allocated when the dense scheme is used.
!
!   A%ptr is a rank-one allocatable array of dimension n+1 and type default
!    integer, that holds the starting position of each row of the matrix A,
!    as well as the total number of entries plus one, in the sparse row-wise
!    storage scheme. It need not be allocated when the other schemes are used.
!
!  S is scalar variable of type SMT_TYPE that will hold the matrix S in
!   sparse co-ordinate form. Since S is symmetric ONLY THE ENTRIES IN THE LOWER
!   TRIANGULAR PART OF S WILL BE STORED. The entries will occur in column
!   order. The following components will be set.

!   S%ne is a scalar variable of type default integer, that holds the number of
!    entries in the LOWER TRIANGULAR PART of the matrix.
!
!   S%val is a rank-one allocatable array of type default real, that holds
!    the values of the entries in the LOWER TRIANGULAR PART of the matrix S.
!
!   S%row is a rank-one allocatable array of type default integer, that holds
!    the row indices of the entries in the LOWER TRIANGULAR PART of the matrix
!    S in the same order as in S%val.
!
!   S%col is a rank-one allocatable array of type default integer, that holds
!    the column indices of the entries in the LOWER TRIANGULAR PART of the
!    matrix S in the same order as in S%val.
!
!   S%ptr is a rank-one allocatable array of type default integer, whose ith
!    component gives the positions in S%row (etc) of the first entry of column
!    i of S, and S%ptr(n + 1) = S%ne+1, when control%s_also_by_column has been
!    set .TRUE. It will not have been set if control%s_also_by_column = .FALSE.
!
!  control is a scalar variable of type BSC_control_type. See BSC_initialize
!   for details
!
!  inform is a scalar variable of type BSC_inform_type. On initial entry,
!   inform%status should be set to 1. On exit, the following components will
!   have been set:
!
!   status is a scalar variable of type default integer, that gives
!    the exit status from the package. Possible values are:
!
!      0. The run was succesful
!
!     -1. An allocation error occurred. A message indicating the offending
!         array is written on unit control%error, and the returned allocation
!         status and a string containing the name of the offending array
!         are held in inform%alloc_status and inform%bad_alloc respectively.
!     -2. A deallocation error occurred.  A message indicating the offending
!         array is written on unit control%error and the returned allocation
!         status and a string containing the name of the offending array
!         are held in inform%alloc_status and inform%bad_alloc respectively.
!     -3. The restriction nlp%n > 0 or requirement that prob%A_type contains
!         its relevant string 'DENSE', 'COORDINATE' or 'SPARSE_BY_ROWS'
!         has been violated.
!
!   alloc_status is a scalar variable of type default integer, that gives
!    the status of the last attempted array allocation or deallocation.
!    This will be 0 if status = 0.
!
!   bad_alloc is a scalar variable of type default character
!    and length 80, that  gives the name of the last internal array
!    for which there were allocation or deallocation errors.
!    This will be the null string if status = 0.
!
!   time is a scalar variable of type real, that gives the total time taken
!
!   clock_time is a scalar variable of type real, that gives the total
!    clock time taken

!  data is a scalar variable of type BSC_data_type used for internal data.
!
!  D is an optional rank-one array of type default real and length n, that if
!   present must hold the diagonal entries of the matrix D. If D is absent,
!   the matrix D will be assumed to be the identity matrix.
!
!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( IN ) :: m, n
      TYPE ( SMT_type ), INTENT( IN ) :: A
      TYPE ( SMT_type ), INTENT( INOUT ) :: S
      TYPE ( BSC_data_type ), INTENT( INOUT ) :: data
      TYPE ( BSC_control_type ), INTENT( IN ) :: control
      TYPE ( BSC_inform_type ), INTENT( INOUT ) :: inform
      REAL ( KIND = rp_ ), OPTIONAL, INTENT( IN ), DIMENSION( n ) :: D

!  Local variables

      INTEGER ( KIND = ip_ ) :: i, ii, j, k, kk, l, out, new_a, max_col
      INTEGER ( KIND = ip_ ) :: nnz_col_j, nnz_adat_old, nnz_adat, new_pos, a_ne
      REAL :: time_start, time_end
      REAL ( KIND = rp_ ) :: clock_start, clock_end
      REAL ( KIND = rp_ ) :: al
      LOGICAL :: printi, got_d
      CHARACTER ( LEN = 80 ) :: array_name

!  prefix for all output

      CHARACTER ( LEN = LEN( TRIM( control%prefix ) ) - 2 ) :: prefix
      prefix = control%prefix( 2 : LEN( TRIM( control%prefix ) ) - 1 )

      CALL CPU_TIME( time_start ) ; CALL CLOCK_time( clock_start )

!  Set default information values

      inform%status = GALAHAD_ok
      inform%alloc_status = 0 ; inform%bad_alloc = ''

      out = control%out
      printi = control%print_level >= 1 .AND. out >= 0

      new_a = control%new_a

!  Check for faulty dimensions

      IF ( m <= 0 .OR. .NOT. QPT_keyword_A( A%type ) ) THEN
        inform%status = GALAHAD_error_restrictions
        GO TO 990
      END IF

      IF ( control%out >= 0 .AND. control%print_level >= 1 ) THEN
        WRITE( control%out,                                                    &
          "( /, A, ' n = ', I0, ', m = ', I0 )" ) prefix, n, m
      END IF

!  exit with space set if m = 0

      IF ( n == 0 ) THEN
        IF ( new_a >= 2 ) THEN
          S%m = m ; S%n = m ; S%ne = 0
          CALL SMT_put( S%type, 'COORDINATE', inform%alloc_status )
          IF ( inform%alloc_status /= 0 ) THEN
            inform%status = GALAHAD_error_allocate ; GO TO 980
          END IF

          array_name = 'bsc: S%row'
          CALL SPACE_resize_array( S%ne + control%extra_space_s, S%row,        &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
          IF ( inform%status /= GALAHAD_ok ) GO TO 980

          array_name = 'bsc: S%col'
          CALL SPACE_resize_array( S%ne + control%extra_space_s, S%col,        &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
          IF ( inform%status /= GALAHAD_ok ) GO TO 980

          array_name = 'bsc: S%val'
          CALL SPACE_resize_array( S%ne + control%extra_space_s, S%val,        &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
          IF ( inform%status /= GALAHAD_ok ) GO TO 980

          IF ( control%s_also_by_column ) THEN
            array_name = 'bsc: S%ptr'
            CALL SPACE_resize_array( S%n + 1, S%ptr,                           &
               inform%status, inform%alloc_status, array_name = array_name,    &
               deallocate_error_fatal = control%deallocate_error_fatal,        &
               exact_size = control%space_critical,                            &
               bad_alloc = inform%bad_alloc, out = control%error )
            IF ( inform%status /= GALAHAD_ok ) GO TO 980
            S%ptr( : S%n + 1 ) = 1
          END IF
        END IF

        inform%status = GALAHAD_ok
        GO TO 990
      END IF

      IF ( SMT_get( A%type ) == 'DENSE' ) THEN
        a_ne = m * n
      ELSE IF ( SMT_get( A%type ) == 'SPARSE_BY_ROWS' ) THEN
        a_ne = A%ptr( m + 1 ) - 1
      ELSE
        a_ne = A%ne
      END IF

      max_col = control%max_col
      IF ( max_col < 0 ) max_col = m
      got_d = PRESENT( d )

!   ======================
!    FORM SCHUR COMPLEMENT
!   ======================

      array_name = 'bsc: data%IW'
      CALL SPACE_resize_array( n, data%IW,                                    &
         inform%status, inform%alloc_status, array_name = array_name,         &
         deallocate_error_fatal = control%deallocate_error_fatal,             &
         exact_size = control%space_critical,                                 &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 980

!  Check to see if there are not too many entries in any column of A. Find the
!  number of entries in each column - only do this for sparse_by_row and
!  coordinate storage)

      IF ( SMT_get( A%type ) /= ' DENSE' ) THEN
        array_name = 'bsc: data%A_col_ptr'
        CALL SPACE_resize_array( n + 1, data%A_col_ptr,                      &
          inform%status, inform%alloc_status, array_name = array_name,       &
          deallocate_error_fatal = control%deallocate_error_fatal,           &
          exact_size = control%space_critical,                               &
          bad_alloc = inform%bad_alloc, out = control%error )
        IF ( inform%status /= GALAHAD_ok ) GO TO 980
      END IF

!  -------------------
!  New structure for S
!  -------------------

      IF ( new_a >= 2 ) THEN
        SELECT CASE ( SMT_get( A%type ) )
        CASE ( 'DENSE' )
          inform%max_col_a = m
          IF ( m > max_col ) THEN
            inform%exceeds_max_col = n
          ELSE
            inform%exceeds_max_col = 0
          END IF
        CASE ( 'SPARSE_BY_ROWS' )
          data%A_col_ptr( 2 : ) = 0
          DO i = 1, m
            DO l = A%ptr( i ), A%ptr( i + 1 ) - 1
              j = A%col( l ) + 1
              data%A_col_ptr( j ) = data%A_col_ptr( j ) + 1
            END DO
          END DO
          inform%max_col_a = MAXVAL( data%A_col_ptr( 2 : ) )
          inform%exceeds_max_col = COUNT( data%A_col_ptr( 2 : ) > max_col )
        CASE ( 'COORDINATE' )
          data%A_col_ptr( 2 : ) = 0
          DO l = 1, A%ne
            j = A%col( l ) + 1
            data%A_col_ptr( j ) = data%A_col_ptr( j ) + 1
          END DO
          inform%max_col_a = MAXVAL( data%A_col_ptr( 2 : ) )
          inform%exceeds_max_col = COUNT( data%A_col_ptr( 2 : ) > max_col )
        END SELECT

        IF ( printi ) WRITE( out, "( A,                                        &
       &  ' maximum, average column lengths of A = ', I0, ', ', F0.1, /,       &
       &  A, ' number of columns of A longer than maxcol = ', I0,              &
       &     ' is ',  I0 )" ) prefix, inform%max_col_a,                        &
          REAL( SUM( data%A_col_ptr( 2 : ) ) ) / REAL( n ), prefix,            &
          max_col, inform%exceeds_max_col

!  Exit if the column with the largest number of entries exceeds max_col

        IF ( inform%max_col_a > max_col ) THEN
          IF ( printi ) WRITE( out, "(                                         &
         &  A, ' - abandon the Schur-complement' )" ) prefix
          inform%status = GALAHAD_error_schur_complement
          GO TO 990
        END IF

!  Now store A by rows. First find the number of entries in each row
!  (Only do this for coordinate storage, as it is already available
!  for storage by rows!)

        IF ( SMT_get( A%type ) == 'COORDINATE' ) THEN
          array_name = 'bsc: data%A_row_ptr'
          CALL SPACE_resize_array( m + 1, data%A_row_ptr,                      &
              inform%status, inform%alloc_status, array_name = array_name,     &
              deallocate_error_fatal = control%deallocate_error_fatal,         &
              exact_size = control%space_critical,                             &
              bad_alloc = inform%bad_alloc, out = control%error )
          IF ( inform%status /= GALAHAD_ok ) GO TO 980

          array_name = 'bsc: data%A_by_rows'
          CALL SPACE_resize_array( a_ne, data%A_by_rows,                       &
              inform%status, inform%alloc_status, array_name = array_name,     &
              deallocate_error_fatal = control%deallocate_error_fatal,         &
              exact_size = control%space_critical,                             &
              bad_alloc = inform%bad_alloc, out = control%error )
          IF ( inform%status /= GALAHAD_ok ) GO TO 980

          data%A_row_ptr( 2 : ) = 0
          DO l = 1, A%ne
            i = A%row( l ) + 1
            data%A_row_ptr( i ) = data%A_row_ptr( i ) + 1
          END DO

!  Next assign row pointers

          data%A_row_ptr( 1 ) = 1
          DO i = 2, m + 1
            data%A_row_ptr( i ) = data%A_row_ptr( i ) + data%A_row_ptr( i - 1 )
          END DO

!  Now record where the entries in each row occur in the original matrix

          DO l = 1, A%ne
            i = A%row( l )
            new_pos = data%A_row_ptr( i )
            data%A_by_rows( new_pos ) = l
            data%A_row_ptr( i ) = new_pos + 1
          END DO

!  Finally readjust the row pointers

          DO i = m + 1, 2, - 1
            data%A_row_ptr( i ) = data%A_row_ptr( i - 1 )
          END DO
          data%A_row_ptr( 1 ) = 1
        END IF

!  Also store A by columns, but with the entries sorted in increasing
!  row order within each column. First assign column pointers

        IF ( SMT_get( A%type ) /= 'DENSE' ) THEN
          data%A_col_ptr( 1 ) = 1
          DO j = 2, n + 1
            data%A_col_ptr( j ) = data%A_col_ptr( j ) + data%A_col_ptr( j - 1 )
          END DO

!  Now record where the entries in each colum occur in the original matrix

          array_name = 'bsc: data%A_by_cols'
          CALL SPACE_resize_array( a_ne, data%A_by_cols,                       &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
          IF ( inform%status /= GALAHAD_ok ) GO TO 980

          SELECT CASE ( SMT_get( A%type ) )
          CASE ( 'SPARSE_BY_ROWS' )

            array_name = 'bsc: data%A_row'
            CALL SPACE_resize_array( a_ne, data%A_row,                         &
               inform%status, inform%alloc_status, array_name = array_name,    &
               deallocate_error_fatal = control%deallocate_error_fatal,        &
               exact_size = control%space_critical,                            &
               bad_alloc = inform%bad_alloc, out = control%error )
            IF ( inform%status /= GALAHAD_ok ) GO TO 980

            DO i = 1, m
              DO l = A%ptr( i ), A%ptr( i + 1 ) - 1
                j = A%col( l )
                new_pos = data%A_col_ptr( j )
                data%A_row( new_pos ) = i
                data%A_by_cols( new_pos ) = l
                data%A_col_ptr( j ) = new_pos + 1
              END DO
            END DO
          CASE ( 'COORDINATE' )
            DO i = 1, m
              DO k = data%A_row_ptr( i ), data%A_row_ptr( i + 1 ) - 1
                l = data%A_by_rows( k )
                j = A%col( l )
                new_pos = data%A_col_ptr( j )
                data%A_by_cols( new_pos ) = l
                data%A_col_ptr( j ) = new_pos + 1
              END DO
            END DO
          END SELECT

!  Finally readjust the column pointers

          DO j = n + 1, 2, - 1
            data%A_col_ptr( j ) = data%A_col_ptr( j - 1 )
          END DO
          data%A_col_ptr( 1 ) = 1
        END IF

!  Now build the sparsity structure of S = A D A^T

        IF ( SMT_get( A%type ) == 'DENSE' ) THEN
          array_name = 'bsc: data%W'
          CALL SPACE_resize_array( n, data%W,                                  &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = .FALSE.,                                             &
             bad_alloc = inform%bad_alloc, out = control%error )
          IF ( inform%status /= GALAHAD_ok ) GO TO 980
        ELSE
          array_name = 'bsc: data%IW'
          CALL SPACE_resize_array( m, data%IW,                                 &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = .FALSE.,                                             &
             bad_alloc = inform%bad_alloc, out = control%error )
          IF ( inform%status /= GALAHAD_ok ) GO TO 980

          array_name = 'bsc: data%IW2'
          CALL SPACE_resize_array( m, data%IW2,                                &
             inform%status, inform%alloc_status,  array_name = array_name,     &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
          IF ( inform%status /= GALAHAD_ok ) GO TO 980
        END IF

!  Compute the total storage for the (lower triangle) of S = A D A^T

        SELECT CASE ( SMT_get( A%type ) )
        CASE ( 'DENSE' )
          nnz_adat = m * ( m + 1 ) / 2
        CASE ( 'SPARSE_BY_ROWS' )
          nnz_adat = 0
          data%IW2 = 0

!  For the j-th column of A D A^T ...

          DO j = 1, m
            nnz_col_j = 0
            DO k = A%ptr( j ), A%ptr( j + 1 ) - 1

!  ... include the contributions from column l of A

              l = A%col( k )
              DO kk = data%A_col_ptr( l ), data%A_col_ptr( l + 1 ) - 1

!  ... which have nonzeros in rows i

                i = data%A_row( kk )
                IF ( data%IW2( i ) < j .AND. i >= j ) THEN
                  nnz_col_j = nnz_col_j + 1
                  data%IW2( i ) = j
                END IF
              END DO
            END DO
            nnz_adat = nnz_adat + nnz_col_j
          END DO
        CASE ( 'COORDINATE' )
          nnz_adat = 0
          data%IW2 = 0

!  For the j-th column of A D A^T ...

          DO j = 1, m
            nnz_col_j = 0
            DO k = data%A_row_ptr( j ), data%A_row_ptr( j + 1 ) - 1

!  ... include the contributions from column l of A

              l = A%col( data%A_by_rows( k ) )
              DO kk = data%A_col_ptr( l ), data%A_col_ptr( l + 1 ) - 1

!  ... which have nonzeros in rows i

                i = A%row( data%A_by_cols( kk ) )
                IF ( data%IW2( i ) < j .AND. i >= j ) THEN
                  nnz_col_j = nnz_col_j + 1
                  data%IW2( i ) = j
                END IF
              END DO
            END DO
            nnz_adat = nnz_adat + nnz_col_j
          END DO
        END SELECT

!  Allocate space to hold A D A^T in S

        S%m = m ; S%n = m ; S%ne = nnz_adat
        CALL SMT_put( S%type, 'COORDINATE', inform%alloc_status )
        IF ( inform%alloc_status /= 0 ) THEN
          inform%status = GALAHAD_error_allocate ; GO TO 980
        END IF

        array_name = 'bsc: S%row'
        CALL SPACE_resize_array( S%ne + control%extra_space_s, S%row,          &
           inform%status, inform%alloc_status, array_name = array_name,        &
           deallocate_error_fatal = control%deallocate_error_fatal,            &
           exact_size = control%space_critical,                                &
           bad_alloc = inform%bad_alloc, out = control%error )
        IF ( inform%status /= GALAHAD_ok ) GO TO 980

        array_name = 'bsc: S%col'
        CALL SPACE_resize_array( S%ne + control%extra_space_s, S%col,          &
           inform%status, inform%alloc_status, array_name = array_name,        &
           deallocate_error_fatal = control%deallocate_error_fatal,            &
           exact_size = control%space_critical,                                &
           bad_alloc = inform%bad_alloc, out = control%error )
        IF ( inform%status /= GALAHAD_ok ) GO TO 980

        array_name = 'bsc: S%val'
        CALL SPACE_resize_array( S%ne + control%extra_space_s, S%val,          &
           inform%status, inform%alloc_status, array_name = array_name,        &
           deallocate_error_fatal = control%deallocate_error_fatal,            &
           exact_size = control%space_critical,                                &
           bad_alloc = inform%bad_alloc, out = control%error )
        IF ( inform%status /= GALAHAD_ok ) GO TO 980

        IF ( control%s_also_by_column ) THEN
          array_name = 'bsc: S%ptr'
          CALL SPACE_resize_array( S%n + 1, S%ptr,                             &
             inform%status, inform%alloc_status, array_name = array_name,      &
             deallocate_error_fatal = control%deallocate_error_fatal,          &
             exact_size = control%space_critical,                              &
             bad_alloc = inform%bad_alloc, out = control%error )
          IF ( inform%status /= GALAHAD_ok ) GO TO 980
        END IF
!     END IF

!     IF ( new_a >= 2 ) THEN

!  Now insert the (row/col/val) entries of A D A^T into S

        SELECT CASE ( SMT_get( A%type ) )
        CASE ( 'DENSE' )

!  store the lower triangle by columns, as for the other storage schemes.
!  For the j-th column, W holds the j-th row of A (times D), and the entries
!  in rows i = j, ..., m are its products with the i-th rows of A

          nnz_adat = 0
          l = 0
          DO j = 1, m
            IF ( control%s_also_by_column ) S%ptr( j ) = nnz_adat + 1
            IF ( got_d ) THEN
              data%W = A%val( l + 1 : l + n ) * D
            ELSE
              data%W = A%val( l + 1 : l + n )
            END IF
            k = l
            DO i = j, m
              nnz_adat = nnz_adat + 1
              S%row( nnz_adat ) = i
              S%col( nnz_adat ) = j
              IF ( new_a == 2 ) S%val( nnz_adat ) =                            &
                                  DOT_PRODUCT( data%W, A%val( k + 1 : k + n ) )
              k = k + n
            END DO
            l = l + n
          END DO
        CASE ( 'SPARSE_BY_ROWS' )
          nnz_adat_old = 0
          nnz_adat = 0
          data%IW( : n ) = data%A_col_ptr( : n )
          data%IW2 = 0

!  For the j-th column of A D A^T ...

          DO j = 1, m
            IF ( control%s_also_by_column ) S%ptr( j ) = nnz_adat + 1
            DO k = A%ptr( j ), A%ptr( j + 1 ) - 1

!  ... include the contributions from column l of A

              l = A%col( k )
              IF ( got_d ) THEN
                al = A%val( k ) * D( l )
              ELSE
                al = A%val( k )
              END IF
              DO kk = data%IW( l ), data%A_col_ptr( l + 1 ) - 1

!  ... which have nonzeros in rows i

                i = data%A_row( kk )

!  ... and which are in lower-triangular part

                IF ( i >= j ) THEN

!  The first entry in this position ...

                  IF ( data%IW2( i ) < j .AND. i >= j ) THEN
                    nnz_adat = nnz_adat + 1
                    data%IW2( i ) = j + nnz_adat
                    S%row( nnz_adat ) = i
                    S%col( nnz_adat ) = j
                    IF ( new_a == 2 ) S%val( nnz_adat ) =                      &
                                        al * A%val( data%A_by_cols( kk ) )

!  ... or a subsequent one

                  ELSE
                    ii = data%IW2( i ) - j
                    IF ( new_a == 2 ) S%val( ii ) = S%val( ii ) +              &
                                        al * A%val( data%A_by_cols( kk ) )
                  END IF

!  IW is incremented since all entries above lie in the upper triangle

                ELSE
                  data%IW( l ) = data%IW( l ) + 1
                END IF
              END DO
            END DO
            DO l = nnz_adat_old + 1, nnz_adat
              data%IW2( S%row( l ) ) = j
            END DO
            nnz_adat_old  = nnz_adat
          END DO
        CASE ( 'COORDINATE' )
          nnz_adat_old = 0
          nnz_adat = 0
          data%IW( : n ) = data%A_col_ptr( : n )
          data%IW2 = 0

!  For the j-th column of A D A^T ...

          DO j = 1, m
            IF ( control%s_also_by_column ) S%ptr( j ) = nnz_adat + 1
            DO k = data%A_row_ptr( j ), data%A_row_ptr( j + 1 ) - 1

!  ... include the contributions from column l of A

              l = A%col( data%A_by_rows( k ) )
              IF ( got_d ) THEN
                al = A%val( data%A_by_rows( k ) ) * D( l )
              ELSE
                al = A%val( data%A_by_rows( k ) )
              END IF
              DO kk = data%IW( l ), data%A_col_ptr( l + 1 ) - 1

!  ... which have nonzeros in rows i

                i = A%row( data%A_by_cols( kk ) )

!  ... and which are in lower-triangular part

                IF ( i >= j ) THEN

!  The first entry in this position ...

                  IF ( data%IW2( i ) < j .AND. i >= j ) THEN
                    nnz_adat = nnz_adat + 1
                    data%IW2( i ) = j + nnz_adat
                    S%row( nnz_adat ) = i
                    S%col( nnz_adat ) = j
                    IF ( new_a == 2 ) S%val( nnz_adat ) =                      &
                                        al * A%val( data%A_by_cols( kk ) )

!  ... or a subsequent one

                  ELSE
                    ii = data%IW2( i ) - j
                    IF ( new_a == 2 ) S%val( ii ) = S%val( ii ) +              &
                      al * A%val( data%A_by_cols( kk ) )
                  END IF

!  IW is incremented since all entries above lie in the upper triangle

                ELSE
                  data%IW( l ) = data%IW( l ) + 1
                END IF
              END DO
            END DO
            DO l = nnz_adat_old + 1, nnz_adat
              data%IW2( S%row( l ) ) = j
            END DO
            nnz_adat_old  = nnz_adat
          END DO
        END SELECT
        IF ( control%s_also_by_column ) S%ptr( m + 1 ) = nnz_adat + 1

!  ------------------------
!  Existing structure for S
!  ------------------------

      ELSE

!  Now insert the (val) entries of A D A^T into S

        SELECT CASE ( SMT_get( A%type ) )
        CASE ( 'DENSE' )

!  the lower triangle is stored by columns (see above)

          nnz_adat = 0
          l = 0
          DO j = 1, m
            IF ( got_d ) THEN
              data%W = A%val( l + 1 : l + n ) * D
            ELSE
              data%W = A%val( l + 1 : l + n )
            END IF
            k = l
            DO i = j, m
              nnz_adat = nnz_adat + 1
              S%val( nnz_adat ) = DOT_PRODUCT( data%W, A%val( k + 1 : k + n ) )
              k = k + n
            END DO
            l = l + n
          END DO
        CASE ( 'SPARSE_BY_ROWS' )
          nnz_adat_old = 0
          nnz_adat = 0
          data%IW( : n ) = data%A_col_ptr( : n )
          data%IW2 = 0

!  For the j-th column of A D A^T ...

          DO j = 1, m
            DO k = A%ptr( j ), A%ptr( j + 1 ) - 1

!  ... include the contributions from column l of A

              l = A%col( k )
              IF ( got_d ) THEN
                al = A%val( k ) * D( l )
              ELSE
                al = A%val( k )
              END IF
              DO kk = data%IW( l ), data%A_col_ptr( l + 1 ) - 1

!  ... which have nonzeros in rows i

                i = data%A_row( kk )

!  ... and which are in lower-triangular part

                IF ( i >= j ) THEN

!  The first entry in this position ...

                  IF ( data%IW2( i ) < j .AND. i >= j ) THEN
                    nnz_adat = nnz_adat + 1
                    data%IW2( i ) = j + nnz_adat
                    S%val( nnz_adat ) = al * A%val( data%A_by_cols( kk ) )

!  ... or a subsequent one

                  ELSE
                    ii = data%IW2( i ) - j
                    S%val( ii ) = S%val( ii ) +                                &
                      al * A%val( data%A_by_cols( kk ) )
                  END IF

!  IW is incremented since all entries above lie in the upper triangle

                ELSE
                  data%IW( l ) = data%IW( l ) + 1
                END IF
              END DO
            END DO
            DO l = nnz_adat_old + 1, nnz_adat
              data%IW2( S%row( l ) ) = j
            END DO
            nnz_adat_old  = nnz_adat
          END DO
        CASE ( 'COORDINATE' )
          nnz_adat_old = 0
          nnz_adat = 0
          data%IW( : n ) = data%A_col_ptr( : n )
          data%IW2 = 0

!  For the j-th column of A D A^T ...

          DO j = 1, m
            DO k = data%A_row_ptr( j ), data%A_row_ptr( j + 1 ) - 1

!  ... include the contributions from column l of A

              l = A%col( data%A_by_rows( k ) )
              IF ( got_d ) THEN
                al = A%val( data%A_by_rows( k ) ) * D( l )
              ELSE
                al = A%val( data%A_by_rows( k ) )
              END IF
              DO kk = data%IW( l ), data%A_col_ptr( l + 1 ) - 1

!  ... which have nonzeros in rows i

                i = A%row( data%A_by_cols( kk ) )

!  ... and which are in lower-triangular part

                IF ( i >= j ) THEN

!  The first entry in this position ...

                  IF ( data%IW2( i ) < j .AND. i >= j ) THEN
                    nnz_adat = nnz_adat + 1
                    data%IW2( i ) = j + nnz_adat
                    S%val( nnz_adat ) = al * A%val( data%A_by_cols( kk ) )

!  ... or a subsequent one

                  ELSE
                    ii = data%IW2( i ) - j
                    S%val( ii ) = S%val( ii ) +                                &
                      al * A%val( data%A_by_cols( kk ) )
                  END IF

!  IW is incremented since all entries above lie in the upper triangle

                ELSE
                  data%IW( l ) = data%IW( l ) + 1
                END IF
              END DO
            END DO
            DO l = nnz_adat_old + 1, nnz_adat
              data%IW2( S%row( l ) ) = j
            END DO
            nnz_adat_old  = nnz_adat
          END DO
        END SELECT
      END IF

!     WRITE( out, "( ' S: m, nnz ', 2I4 )" ) S%n, S%ne
!     WRITE( out, "( A, /, ( 10I7) )" ) ' rows =', ( S%row )
!     WRITE( out, "( A, /, ( 10I7) )" ) ' cols =', ( S%col )
!     WRITE( out, "( A, /, ( F7.2) )" ) ' vals =', ( S%val )

     CALL CPU_TIME( time_end ); inform%time = REAL( time_end - time_start, rp_ )
     CALL CLOCK_time( clock_end ) ; inform%clock_time = clock_end - clock_start

     IF ( printi ) WRITE( out,                                                &
         "( A, ' time to form matrix ', F6.2 )") prefix, time_end - time_start

      inform%status = GALAHAD_ok
      RETURN

!  -------------
!  Error returns
!  -------------

 980 CONTINUE
     CALL CPU_TIME( time_end ); inform%time = REAL( time_end - time_start, rp_ )
     CALL CPU_TIME( time_end ) ; inform%time = time_end - time_start
     CALL CLOCK_time( clock_end ) ; inform%clock_time = clock_end - clock_start
     RETURN

 990 CONTINUE
     CALL CPU_TIME( time_end ); inform%time = REAL( time_end - time_start, rp_ )
     CALL CLOCK_time( clock_end ) ; inform%clock_time = clock_end - clock_start
     IF ( printi ) WRITE( out, "( A, ' Inform = ', I0, ' Stopping ' )" )       &
       prefix, inform%status
     RETURN

!  End of subroutine BSC_form

      END SUBROUTINE BSC_form

!-*-*-*-*-*-   B S C _ T E R M I N A T E   S U B R O U T I N E   -*-*-*-*-*

      SUBROUTINE BSC_terminate( data, control, inform )

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!      ..............................................
!      .                                            .
!      .  Deallocate internal arrays at the end     .
!      .  of the computation                        .
!      .                                            .
!      ..............................................

!  Arguments:
!  =========
!
!   data    see Subroutine BSC_initialize
!   control see Subroutine BSC_initialize
!   inform  see Subroutine BSC_solve

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Dummy arguments

      TYPE ( BSC_control_type ), INTENT( IN ) :: control
      TYPE ( BSC_inform_type ), INTENT( INOUT ) :: inform
      TYPE ( BSC_data_type ), INTENT( INOUT ) :: data

!  Local variables

      CHARACTER ( LEN = 80 ) :: array_name

!  Deallocate all remaining allocated arrays

      array_name = 'bsc: data%A_col_ptr'
      CALL SPACE_dealloc_array( data%A_col_ptr,                                &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'bsc: data%A_by_rows'
      CALL SPACE_dealloc_array( data%A_by_rows,                                &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'bsc: data%A_row'
      CALL SPACE_dealloc_array( data%A_row,                                    &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'bsc: data%A_row_ptr'
      CALL SPACE_dealloc_array( data%A_row_ptr,                                &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'bsc: data%A_by_cols'
      CALL SPACE_dealloc_array( data%A_by_cols,                                &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'bsc: data%IW'
      CALL SPACE_dealloc_array( data%IW,                                       &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'bsc: data%IW2'
      CALL SPACE_dealloc_array( data%IW2,                                      &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

      array_name = 'bsc: data%W'
      CALL SPACE_dealloc_array( data%W,                                        &
         inform%status, inform%alloc_status, array_name = array_name,          &
         bad_alloc = inform%bad_alloc, out = control%error )
      IF ( control%deallocate_error_fatal .AND.                                &
           inform%status /= GALAHAD_ok ) RETURN

     array_name = 'bsc: data%S%ptr'
     CALL SPACE_dealloc_array( data%S%ptr,                                     &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'bsc: data%S%row'
     CALL SPACE_dealloc_array( data%S%row,                                     &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'bsc: data%S%col'
     CALL SPACE_dealloc_array( data%S%col,                                     &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'bsc: data%S%val'
     CALL SPACE_dealloc_array( data%S%val,                                     &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'bsc: data%S%type'
     CALL SPACE_dealloc_array( data%S%type,                                    &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

      RETURN

!  End of subroutine BSC_terminate

      END SUBROUTINE BSC_terminate

! -  G A L A H A D -  B S C _ f u l l _ t e r m i n a t e  S U B R O U T I N E -

     SUBROUTINE BSC_full_terminate( data, control, inform )

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!   Deallocate all private storage

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( BSC_full_data_type ), INTENT( INOUT ) :: data
     TYPE ( BSC_control_type ), INTENT( IN ) :: control
     TYPE ( BSC_inform_type ), INTENT( INOUT ) :: inform

!-----------------------------------------------
!   L o c a l   V a r i a b l e s
!-----------------------------------------------

     CHARACTER ( LEN = 80 ) :: array_name

!  deallocate workspace

     CALL BSC_terminate( data%bsc_data, control, inform )

!  deallocate any internal problem arrays

     array_name = 'bsc: data%A%ptr'
     CALL SPACE_dealloc_array( data%A%ptr,                                     &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'bsc: data%A%row'
     CALL SPACE_dealloc_array( data%A%row,                                     &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'bsc: data%A%col'
     CALL SPACE_dealloc_array( data%A%col,                                     &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'bsc: data%A%val'
     CALL SPACE_dealloc_array( data%A%val,                                     &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'bsc: data%A%type'
     CALL SPACE_dealloc_array( data%A%type,                                    &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'bsc: data%S%ptr'
     CALL SPACE_dealloc_array( data%S%ptr,                                     &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'bsc: data%S%row'
     CALL SPACE_dealloc_array( data%S%row,                                     &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'bsc: data%S%col'
     CALL SPACE_dealloc_array( data%S%col,                                     &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'bsc: data%S%val'
     CALL SPACE_dealloc_array( data%S%val,                                     &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'bsc: data%S%type'
     CALL SPACE_dealloc_array( data%S%type,                                    &
        inform%status, inform%alloc_status, array_name = array_name,           &
        bad_alloc = inform%bad_alloc, out = control%error )
     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     RETURN

!  End of subroutine BSC_full_terminate

     END SUBROUTINE BSC_full_terminate

! -----------------------------------------------------------------------------
! =============================================================================
! -----------------------------------------------------------------------------
!              specific interfaces to make calls from C easier
! -----------------------------------------------------------------------------
! =============================================================================
! -----------------------------------------------------------------------------

!-*-*-*-*-  G A L A H A D -  B S C _ i m p o r t _ S U B R O U T I N E -*-*-*-*-

     SUBROUTINE BSC_import( control, data, status, m, n,                       &
                            A_type, A_ne, A_row, A_col, A_ptr, S_ne )

!  import fixed problem data into internal storage prior to forming S,
!  and return the number of nonzeros in S. Arguments are as follows:

!  control is a derived type whose components are described in the leading
!   comments to BSC_solve
!
!  data is a scalar variable of type BSC_full_data_type used for internal data
!
!  status is a scalar variable of type default intege that indicates the
!   success or otherwise of the import. Possible values are:
!
!    0. The import was succesful, and the package is ready for the solve phase
!
!   -1. An allocation error occurred. A message indicating the offending
!       array is written on unit control.error, and the returned allocation
!       status and a string containing the name of the offending array
!       are held in inform.alloc_status and inform.bad_alloc respectively.
!   -2. A deallocation error occurred.  A message indicating the offending
!       array is written on unit control.error and the returned allocation
!       status and a string containing the name of the offending array
!       are held in inform.alloc_status and inform.bad_alloc respectively.
!   -3. The restriction m > 0 has been violated.
!  -46. A column of A has more than control%max_col entries, so the Schur
!       complement has been abandoned.
!  -79. An optional array required by the chosen storage scheme (for example
!       A_ptr for 'SPARSE_BY_ROWS') has not been provided.
!  -90. A storage type does not contain one of the relevant strings 'DENSE',
!       'COORDINATE' or 'SPARSE_BY_ROWS'.
!
!  m is a scalar variable of type default integer, that holds the number of
!   rows of A
!
!  n is a scalar variable of type default integer, that holds the number of
!   columns of A
!
!  A_type is a character string that specifies the Jacobian storage scheme
!   used. It should be one of 'coordinate', 'sparse_by_rows', 'dense'
!   or 'absent', the latter if m = 0; lower or upper case variants are allowed
!
!  A_ne is a scalar variable of type default integer, that holds the number of
!   entries in J in the sparse co-ordinate storage scheme. It need not be set
!  for any of the other schemes.
!
!  A_row is a rank-one array of type default integer, that holds the row
!   indices A in the sparse co-ordinate storage scheme. It need not be set
!   for any of the other schemes, and in this case can be of length 0
!
!  A_col is a rank-one array of type default integer, that holds the column
!   indices of A in either the sparse co-ordinate, or the sparse row-wise
!   storage scheme. It need not be set when the dense scheme is used, and
!   in this case can be of length 0
!
!  A_ptr is a rank-one array of dimension n+1 and type default integer,
!   that holds the starting position of each row of A, as well as the total
!   number of entries plus one, in the sparse row-wise storage scheme.
!   It need not be set when the other schemes are used, and in this case
!   can be of length 0
!
!  S_ne is a scalar variable of type default integer, that on output holds 
!   the number of entries in the lower triangle of S, stored in coordinate
!   format

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( BSC_control_type ), INTENT( INOUT ) :: control
     TYPE ( BSC_full_data_type ), INTENT( INOUT ) :: data
     INTEGER ( KIND = ip_ ), INTENT( IN ) :: m, n, A_ne
     INTEGER ( KIND = ip_ ), INTENT( OUT ) :: S_ne
     INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status
     CHARACTER ( LEN = * ), INTENT( IN ) :: A_type
     INTEGER ( KIND = ip_ ), DIMENSION( : ), OPTIONAL, INTENT( IN ) :: A_row
     INTEGER ( KIND = ip_ ), DIMENSION( : ), OPTIONAL, INTENT( IN ) :: A_col
     INTEGER ( KIND = ip_ ), DIMENSION( : ), OPTIONAL, INTENT( IN ) :: A_ptr

!  local variables

     INTEGER ( KIND = ip_ ) :: error
     LOGICAL :: deallocate_error_fatal, space_critical
     CHARACTER ( LEN = 80 ) :: array_name
     TYPE ( BSC_control_type ) :: bsc_control

!  copy control to data

     WRITE( control%out, "( '' )", ADVANCE = 'no') ! prevents ifort bug
     data%bsc_control = control

     error = data%bsc_control%error
     space_critical = data%bsc_control%space_critical
     deallocate_error_fatal = data%bsc_control%deallocate_error_fatal

     data%n = n ; data%m = m

!  set A appropriately in the smt storage type

     SELECT CASE ( STRING_upper_case( A_type ) )
     CASE ( 'coordinate', 'COORDINATE' )
       IF ( .NOT. ( PRESENT( A_row ) .AND. PRESENT( A_col ) ) ) THEN
         data%bsc_inform%status = GALAHAD_error_optional
         GO TO 900
       END IF
       CALL SMT_put( data%A%type, 'COORDINATE',                           &
                     data%bsc_inform%alloc_status )
       data%A%n = n ; data%A%m = m
       data%A%ne = A_ne

       array_name = 'bsc: data%A%row'
       CALL SPACE_resize_array( data%A%ne, data%A%row,               &
              data%bsc_inform%status, data%bsc_inform%alloc_status,            &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%bsc_inform%bad_alloc, out = error )
       IF ( data%bsc_inform%status /= 0 ) GO TO 900

       array_name = 'bsc: data%A%col'
       CALL SPACE_resize_array( data%A%ne, data%A%col,               &
              data%bsc_inform%status, data%bsc_inform%alloc_status,            &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%bsc_inform%bad_alloc, out = error )
       IF ( data%bsc_inform%status /= 0 ) GO TO 900

       array_name = 'bsc: data%A%val'
       CALL SPACE_resize_array( data%A%ne, data%A%val,               &
              data%bsc_inform%status, data%bsc_inform%alloc_status,            &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%bsc_inform%bad_alloc, out = error )
       IF ( data%bsc_inform%status /= 0 ) GO TO 900

       IF ( data%f_indexing ) THEN
         data%A%row( : data%A%ne ) = A_row( : data%A%ne )
         data%A%col( : data%A%ne ) = A_col( : data%A%ne )
       ELSE
         data%A%row( : data%A%ne ) = A_row( : data%A%ne ) + 1
         data%A%col( : data%A%ne ) = A_col( : data%A%ne ) + 1
       END IF

     CASE ( 'sparse_by_rows', 'SPARSE_BY_ROWS' )
       IF ( .NOT. ( PRESENT( A_ptr ) .AND. PRESENT( A_col ) ) ) THEN
         data%bsc_inform%status = GALAHAD_error_optional
         GO TO 900
       END IF
       CALL SMT_put( data%A%type, 'SPARSE_BY_ROWS',                            &
                     data%bsc_inform%alloc_status )
       data%A%n = n ; data%A%m = m
       IF ( data%f_indexing ) THEN
         data%A%ne = A_ptr( m + 1 ) - 1
       ELSE
         data%A%ne = A_ptr( m + 1 )
       END IF
       array_name = 'bsc: data%A%ptr'
       CALL SPACE_resize_array( m + 1, data%A%ptr,                             &
              data%bsc_inform%status, data%bsc_inform%alloc_status,            &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%bsc_inform%bad_alloc, out = error )
       IF ( data%bsc_inform%status /= 0 ) GO TO 900

       array_name = 'bsc: data%A%col'
       CALL SPACE_resize_array( data%A%ne, data%A%col,                         &
              data%bsc_inform%status, data%bsc_inform%alloc_status,            &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%bsc_inform%bad_alloc, out = error )
       IF ( data%bsc_inform%status /= 0 ) GO TO 900

       array_name = 'bsc: data%A%val'
       CALL SPACE_resize_array( data%A%ne, data%A%val,                         &
              data%bsc_inform%status, data%bsc_inform%alloc_status,            &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%bsc_inform%bad_alloc, out = error )
       IF ( data%bsc_inform%status /= 0 ) GO TO 900

       IF ( data%f_indexing ) THEN
         data%A%ptr( : m + 1 ) = A_ptr( : m + 1 )
         data%A%col( : data%A%ne ) = A_col( : data%A%ne )
       ELSE
         data%A%ptr( : m + 1 ) = A_ptr( : m + 1 ) + 1
         data%A%col( : data%A%ne ) = A_col( : data%A%ne ) + 1
       END IF

     CASE ( 'dense', 'DENSE' )
       CALL SMT_put( data%A%type, 'DENSE',                                     &
                     data%bsc_inform%alloc_status )
       data%A%n = n ; data%A%m = m
       data%A%ne = m * n

       array_name = 'bsc: data%A%val'
       CALL SPACE_resize_array( data%A%ne, data%A%val,                         &
              data%bsc_inform%status, data%bsc_inform%alloc_status,            &
              array_name = array_name,                                         &
              deallocate_error_fatal = deallocate_error_fatal,                 &
              exact_size = space_critical,                                     &
              bad_alloc = data%bsc_inform%bad_alloc, out = error )
       IF ( data%bsc_inform%status /= 0 ) GO TO 900

     CASE DEFAULT
       data%bsc_inform%status = GALAHAD_error_unknown_storage
       GO TO 900
     END SELECT

!  find the structure of the Schur complement

     bsc_control = data%bsc_control
     bsc_control%new_a = 3
     bsc_control%s_also_by_column = .TRUE.
     CALL BSC_form( m, n, data%A, data%S, data%bsc_data, bsc_control,          &
                    data%bsc_inform )

!  record the number of nonzeros in S

     S_ne = data%S%ne

     status = GALAHAD_ok
     RETURN

!  error returns

 900 CONTINUE
     status = data%bsc_inform%status
     RETURN

!  End of subroutine BSC_import

     END SUBROUTINE BSC_import

!-  G A L A H A D -  B S C _ r e s e t _ c o n t r o l   S U B R O U T I N E  -

     SUBROUTINE BSC_reset_control( control, data, status )

!  reset control parameters after import if required.
!  See BSC_solve for a description of the required arguments

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( BSC_control_type ), INTENT( IN ) :: control
     TYPE ( BSC_full_data_type ), INTENT( INOUT ) :: data
     INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status

!  set control in internal data

     data%bsc_control = control

!  flag a successful call

     status = GALAHAD_ok
     RETURN

!  end of subroutine BSC_reset_control

     END SUBROUTINE BSC_reset_control

!-*-*-*-*-  G A L A H A D -  B S C _ f o r m _ s  S U B R O U T I N E  -*-*-*-*-

     SUBROUTINE BSC_form_s( data, status, A_val, S_row, S_col, S_val, D, S_ptr )

!  find the Schur complement matrix S = A D A^T from the matrix A, and optional 
!  diagonal D, whose structure was previously imported. See BSC_form for a 
!  description of the required arguments.

!--------------------------------
!   D u m m y   A r g u m e n t s
!--------------------------------

!  data is a scalar variable of type BSC_full_data_type used for internal data
!
!  status is a scalar variable of type default intege that indicates the
!   success or otherwise of the import. If status = 0, the solve was succesful.
!   For other values see, bsc_solve above.
!
!  S_row is a rank-one array of type default integer, that will be set to hold
!   the row indices of the lower triangle of S in the sparse co-ordinate 
!   storage scheme. S_row must be of length at least S_ne (see BSC_import)
!
!  S_col is a rank-one array of type default integer, that will be set to hold
!   the column indices of the lower triangle of S in the sparse co-ordinate 
!   storage scheme. S_col must be of length at least S_ne (see BSC_import)
!
!  S_val is a rank-one array of type default real, that will be set to hold
!   the values of the lower triangle of S in the sparse co-ordinate 
!   storage scheme. S_col must be of length at least S_ne (see BSC_import)
!
!  D is an optional rank-one array of type default real, that holds the 
!   values of the diagonals of the matrix D. It need not be set when D is 
!   the identity matrix, and in this case can be of length 0
!   
!  S_ptr is a rank-one array of dimension m+1 and type default integer,
!   that, if present, holds the starting position of each column of the
!   lower triangle of S, as well as the total number of entries plus one,
!   as the entries of S are stored by columns (that is, S_row, S_col and
!   S_val hold the entries of the lower triangle column by column).

     INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status
     TYPE ( BSC_full_data_type ), INTENT( INOUT ) :: data
     REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( IN ) :: A_val
     INTEGER ( KIND = ip_ ), DIMENSION( : ), INTENT( OUT ) :: S_row
     INTEGER ( KIND = ip_ ), DIMENSION( : ), INTENT( OUT ) :: S_col
     REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( OUT ) :: S_val
     REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( IN ), OPTIONAL :: D
     INTEGER ( KIND = ip_ ), DIMENSION( : ), OPTIONAL, INTENT( OUT ) :: S_ptr

!  local variables

     INTEGER ( KIND = ip_ ) :: m, n, s_ne
     TYPE ( BSC_control_type ) :: bsc_control

!  recover the dimensions

     m = data%m ; n = data%n ; s_ne = data%S%ne

!  save the constraint Jacobian entries

     IF ( data%A%ne > 0 ) data%A%val( : data%A%ne ) = A_val( : data%A%ne )

!  form the Schur complement, S

     bsc_control = data%bsc_control
     bsc_control%new_a = 1
     bsc_control%s_also_by_column = .TRUE.
     CALL BSC_form( m, n, data%A, data%S, data%bsc_data, bsc_control,          &
                    data%bsc_inform, D )

!  recover the pattern and values of S

     IF ( data%f_indexing ) THEN
       S_row( : s_ne ) = data%S%row( : s_ne )
       S_col( : s_ne ) = data%S%col( : s_ne )
       IF ( PRESENT( S_ptr ) ) S_ptr( : m + 1 ) = data%S%ptr( : m + 1 )
     ELSE
       S_row( : s_ne ) = data%S%row( : s_ne ) - 1
       S_col( : s_ne ) = data%S%col( : s_ne ) - 1
       IF ( PRESENT( S_ptr ) ) S_ptr( : m + 1 ) = data%S%ptr( : m + 1 ) - 1
     END IF
     S_val( : s_ne ) = data%S%val( : s_ne )

     status = data%bsc_inform%status
     RETURN

!  End of subroutine BSC_form_s

     END SUBROUTINE BSC_form_s

!-*-  G A L A H A D - B S C _ i n f o r m a t i o n  S U B R O U T I N E -*-

     SUBROUTINE BSC_information( data, inform, status )

!  return conversion information during or after application of BSC
!  See BSC_solve for a description of the required arguments
!
!  Arguments:
!
!  data     private internal data
!  inform   a structure containing output information. See preamble
!  status   return status

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( BSC_full_data_type ), INTENT( INOUT ) :: data
     TYPE ( BSC_inform_type ), INTENT( OUT ) :: inform
     INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status

!  recover inform from internal data

     inform = data%bsc_inform

!  flag a successful call

     status = GALAHAD_ok
     RETURN

!  end of subroutine BSC_information

     END SUBROUTINE BSC_information

!  End of module BSC

   END MODULE GALAHAD_BSC_precision
