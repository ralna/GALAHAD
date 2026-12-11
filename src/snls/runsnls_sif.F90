! THIS VERSION: GALAHAD 5.5 - 2026-01-14 AT 13:30 GMT.

#include "galahad_modules.h"

!-*-*-*-*-*-*-*-*-  G A L A H A D   R U N S N L S _ S I F  *-*-*-*-*-*-*-*-*-*-

!  Nick Gould, Dominique Orban and Philippe Toint, for GALAHAD productions
!  Copyright reserved
!  October 27th 2015

   PROGRAM RUNSNLS_SIF_precision
   USE GALAHAD_KINDS_precision
   USE GALAHAD_USESNLS_precision

!  Main program for the SIF interface to SNLS, a regularization algorithm for
!  nonlinear least-squares optimization

!  Problem insif characteristics

   INTEGER ( KIND = ip_ ), PARAMETER :: errout = 6
   INTEGER ( KIND = ip_ ), PARAMETER :: insif = 55
   CHARACTER ( LEN = 16 ) :: prbdat = 'OUTSDIF.d'
   INTEGER ( KIND = ip_ ) :: iostat

!  Open the data input file

   OPEN( insif, FILE = prbdat, FORM = 'FORMATTED', STATUS = 'OLD',             &
         IOSTAT = iostat )
   IF ( iostat > 0 ) THEN
     WRITE( errout,                                                            &
       "( ' ERROR: could not open file OUTSDIF.d on unit ', I2 )" ) insif
     STOP
   END IF
   REWIND insif

!  Call the SIF interface

   CALL USE_SNLS( insif )

!  Close the data input file

   CLOSE( insif )

   STOP

!  End of RUNSNLS_SIF_precision

   END PROGRAM RUNSNLS_SIF_precision
