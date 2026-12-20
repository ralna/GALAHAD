! THIS VERSION: GALAHAD 5.6 - 2026-12-20 AT 10:05 GMT.
! SPDX-License-Identifier: BSD-3-Clause

#include "galahad_modules.h"

!-*-*-*-*-*-*-*-*-  G A L A H A D   R U N L P _ S I F  *-*-*-*-*-*-*-*-*-*-

!  Copyright reserved, Gould/Orban/Toint, for GALAHAD productions
!  Principal author: Nick Gould

!  History -
!   originally released with GALAHAD Version 5.6. December 20th 2026

!  For full documentation, see
!   http://galahad.rl.ac.uk/galahad-www/specs.html

   PROGRAM RUNLP_SIF_precision

!    --------------------------------------------------------
!    | Main program for the SIF/CUTEr interface to LP,      |
!    | a generic LP method that allows uniform access       |
!    | to other GALAHAD and external LP solvers             |
!    --------------------------------------------------------

   USE GALAHAD_KINDS_precision
   USE GALAHAD_USELP_precision

!  Problem input characteristics

   INTEGER ( KIND = ip_ ), PARAMETER :: input = 55
   CHARACTER ( LEN = 16 ) :: prbdat = 'OUTSDIF.d'

!  Open the data input file

   OPEN( input, FILE = prbdat, FORM = 'FORMATTED', STATUS = 'OLD'  )
   REWIND input

!  Call the CUTEr interface

   CALL USE_LP( input )

!  Close the data input file

   CLOSE( input  )
   STOP

!  End of RUNLP_SIF_precision

   END PROGRAM RUNLP_SIF_precision
