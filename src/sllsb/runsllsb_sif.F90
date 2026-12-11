! THIS VERSION: GALAHAD 5.5 - 2026-01-19 AT 10:30 GMT.

#include "galahad_modules.h"

!-*-*-*-*-*-*-*-*-  G A L A H A D   R U N S L L S B _ S I F  *-*-*-*-*-*-*-*-*-

!  Copyright reserved, Gould/Orban/Toint, for GALAHAD productions
!  Principal authors: Nick Gould and Dominique Orban

!  History -
!   originally released with GALAHAD Version 4.1, July 20th 2022

!  For full documentation, see
!   http://galahad.rl.ac.uk/galahad-www/specs.html

   PROGRAM RUNSLLSB_SIF_precision

!    ---------------------------------------------------
!    | Main program for the SIF/CUTEst interface to    |
!    | SLLSB, an interior-point crossover algorithm for |
!    | constrained linear least-squares optimization   |
!    ---------------------------------------------------

   USE GALAHAD_KINDS_precision
   USE GALAHAD_USESLLSB_precision

!  Problem input characteristics

   INTEGER ( KIND = ip_ ), PARAMETER :: input = 55
   CHARACTER ( LEN = 16 ) :: prbdat = 'OUTSDIF.d'

!  Open the data input file

   OPEN( input, FILE = prbdat, FORM = 'FORMATTED', STATUS = 'OLD'  )
   REWIND input

!  Call the CUTEst interface

   CALL USE_SLLSB( input, close_input = .TRUE. )

   STOP

!  End of RUNSLLSB_SIF_precision

   END PROGRAM RUNSLLSB_SIF_precision
