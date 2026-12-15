! THIS VERSION: GALAHAD 5.6 - 2026-12-15 AT 13:10 GMT.

#include "galahad_modules.h"
#include "cutest_routines.h"

!-*-*-*-*-*-*-*-*-*-  G A L A H A D   U S E _ D E M O  -*-*-*-*-*-*-*-*-*-*-

!  Nick Gould, for GALAHAD productions
!  Copyright reserved
!  April 15th 2009

   MODULE GALAHAD_USEDEMO_precision

!  This is the driver program for running DEMO for a variety of computing
!  systems. It opens and closes all the files, allocate arrays, reads and
!  checks data, and calls the appropriate minimizers

     USE GALAHAD_KINDS_precision
     USE CUTEST_INTERFACE_precision
     USE GALAHAD_SYMBOLS
     USE GALAHAD_DEMO_precision
     USE GALAHAD_SPECFILE_precision
     USE GALAHAD_COPYRIGHT
     USE GALAHAD_SPACE_precision
     IMPLICIT NONE

     PRIVATE
     PUBLIC :: USE_DEMO

   CONTAINS

!-*-*-*-*-*-*-*-*-*-  U S E _ D E M O   S U B R O U T I N E  -*-*-*-*-*-*-*-

     SUBROUTINE USE_DEMO( input )

!  Dummy argument - input is the file unit for data output by SifDec

     INTEGER ( KIND = ip_ ), INTENT( IN ) :: input

!  Save the local variables, so that the large derived types are not
!  put on the stack

     SAVE

!----------------------------------
!   L o c a l   V a r i a b l e s
!----------------------------------

!  Problem characteristics

     INTEGER ( KIND = ip_ ) :: n, m, cutest_status

!  Specfile characteristics

     LOGICAL :: is_specfile
     INTEGER ( KIND = ip_ ), PARAMETER :: input_specfile = 34
     CHARACTER ( LEN = 16 ) :: runspec = 'RUNDEMO.SPC'

!  demo derived types

     TYPE ( DEMO_control_type ) :: control
     TYPE ( DEMO_inform_type ) :: inform
     TYPE ( DEMO_data_type ) :: data

!  Set up data for problem

     CALL CUTEST_cdimen_r( cutest_status, input, n, m )
     IF ( cutest_status /= 0 ) THEN
       WRITE( 6, "( ' CUTEst error, status = ', I0, ', stopping' )" )         &
         cutest_status
       RETURN
     END IF
     CALL DEMO_initialize( data, control )

!  Read specfile data

     INQUIRE( FILE = runspec, EXIST = is_specfile )
     IF ( is_specfile ) CALL DEMO_read_specfile( control, input_specfile )
     IF ( is_specfile ) CLOSE( input_specfile )

!  Solve the problem

     CALL DEMO_main( n, control, inform, data )

!  Remove temporary storage

     CALL DEMO_terminate( data, control, inform )

!  End of subroutine USE_DEMO

     END SUBROUTINE USE_DEMO

!  End of module USEDEMO

   END MODULE GALAHAD_USEDEMO_precision
