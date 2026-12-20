! THIS VERSION: GALAHAD 5.6 - 2026-12-20 AT 10:16 GMT.
! SPDX-License-Identifier: BSD-3-Clause

#include "galahad_modules.h"

!-*-*-*-*-*-*-*-*-  G A L A H A D   R U N _ Q P L I B  -*-*-*-*-*-*-*-*-*-

!  Copyright reserved, Gould/Orban/Toint, for GALAHAD productions

!  Generic driver for the QPLIB interfaces to the GALAHAD packages.
!  It replaces the individual run<package>_qplib executables built by meson,
!  and is run as
!
!    run_qplib_<precision> package [problem.qplib]
!
!  where package is the (lower case) name of a GALAHAD package. The QPLIB
!  data are read from problem.qplib if it is given, and from the standard
!  input otherwise.
!
!  When compiled by meson (-DGALAHAD_MESON), the drivers
!  src/<package>/run<package>_qplib.F90 are subroutines called below.
!  Otherwise they remain main programs, as used by the legacy make build
!  (bin/qgal).
!
!  When a new package with a QPLIB interface is added to GALAHAD, register it
!  in its meson.build (galahad_qplib_packages), add its name to the array
!  packages and add a CASE below. The workflow .github/workflows/consistency.yml
!  checks that all three are in step.

   PROGRAM RUN_QPLIB_precision
   IMPLICIT NONE
   EXTERNAL :: RUNBQP_QPLIB_precision
   EXTERNAL :: RUNBQPB_QPLIB_precision
   EXTERNAL :: RUNCDQP_QPLIB_precision
   EXTERNAL :: RUNCQP_QPLIB_precision
   EXTERNAL :: RUNDLP_QPLIB_precision
   EXTERNAL :: RUNDQP_QPLIB_precision
   EXTERNAL :: RUNL1QP_QPLIB_precision
   EXTERNAL :: RUNLP_QPLIB_precision
   EXTERNAL :: RUNLPA_QPLIB_precision
   EXTERNAL :: RUNLPB_QPLIB_precision
   EXTERNAL :: RUNQP_QPLIB_precision
   EXTERNAL :: RUNQPA_QPLIB_precision
   EXTERNAL :: RUNQPB_QPLIB_precision
   EXTERNAL :: RUNQPC_QPLIB_precision

   INTEGER, PARAMETER :: errout = 6, input = 5
   INTEGER :: length, status, iostat
   CHARACTER ( LEN = 32 ) :: package
   CHARACTER ( LEN = 4096 ) :: qplib

!  the packages that the driver knows, which must match the CASEs below

   CHARACTER ( LEN = 4 ), PARAMETER, DIMENSION( 14 ) :: packages = [           &
     CHARACTER ( LEN = 4 ) :: 'bqp', 'bqpb', 'cdqp', 'cqp', 'dlp', 'dqp',      &
     'l1qp', 'lp', 'lpa', 'lpb', 'qp', 'qpa', 'qpb', 'qpc' ]

!  read the command-line arguments

   IF ( COMMAND_ARGUMENT_COUNT( ) < 1 ) THEN
     WRITE( errout, "( ' usage: run_qplib_<precision> package',                &
    &                  ' [problem.qplib]' )" )
     CALL WRITE_PACKAGES( )
     STOP 1
   END IF
   CALL GET_COMMAND_ARGUMENT( 1, package, LENGTH = length, STATUS = status )
   IF ( status /= 0 ) THEN
     WRITE( errout, "( ' ERROR: invalid package name' )" )
     STOP 1
   END IF

!  check the package name before anything else is done

   IF ( .NOT. ANY( packages == package ) ) THEN
     WRITE( errout, "( ' ERROR: unknown GALAHAD package ', A )" )              &
       TRIM( package )
     CALL WRITE_PACKAGES( )
     STOP 1
   END IF

!  read the problem from a file rather than from the standard input

   IF ( COMMAND_ARGUMENT_COUNT( ) >= 2 ) THEN
     CALL GET_COMMAND_ARGUMENT( 2, qplib, LENGTH = length, STATUS = status )
     IF ( status /= 0 .OR. length <= 0 ) THEN
       WRITE( errout, "( ' ERROR: invalid path to the QPLIB file' )" )
       STOP 1
     END IF
     OPEN( input, FILE = qplib, FORM = 'FORMATTED', STATUS = 'OLD',            &
           IOSTAT = iostat )
     IF ( iostat /= 0 ) THEN
       WRITE( errout, "( ' ERROR: could not open file ', A )" ) TRIM( qplib )
       STOP 1
     END IF
   END IF

!  call the QPLIB interface of the requested package

   SELECT CASE ( TRIM( package ) )
   CASE ( 'bqp' )
     CALL RUNBQP_QPLIB_precision( )
   CASE ( 'bqpb' )
     CALL RUNBQPB_QPLIB_precision( )
   CASE ( 'cdqp' )
     CALL RUNCDQP_QPLIB_precision( )
   CASE ( 'cqp' )
     CALL RUNCQP_QPLIB_precision( )
   CASE ( 'dlp' )
     CALL RUNDLP_QPLIB_precision( )
   CASE ( 'dqp' )
     CALL RUNDQP_QPLIB_precision( )
   CASE ( 'l1qp' )
     CALL RUNL1QP_QPLIB_precision( )
   CASE ( 'lp' )
     CALL RUNLP_QPLIB_precision( )
   CASE ( 'lpa' )
     CALL RUNLPA_QPLIB_precision( )
   CASE ( 'lpb' )
     CALL RUNLPB_QPLIB_precision( )
   CASE ( 'qp' )
     CALL RUNQP_QPLIB_precision( )
   CASE ( 'qpa' )
     CALL RUNQPA_QPLIB_precision( )
   CASE ( 'qpb' )
     CALL RUNQPB_QPLIB_precision( )
   CASE ( 'qpc' )
     CALL RUNQPC_QPLIB_precision( )
   CASE DEFAULT
     WRITE( errout, "( ' ERROR: unknown GALAHAD package ', A )" )              &
       TRIM( package )
     STOP 1
   END SELECT
   STOP

   CONTAINS

!  write the names of the packages that the driver knows

     SUBROUTINE WRITE_PACKAGES( )
     INTEGER :: i, column
     CHARACTER ( LEN = 72 ) :: line
     WRITE( errout, "( ' known packages are' )" )
     line = ''
     column = 0
     DO i = 1, SIZE( packages )
       IF ( column + LEN_TRIM( packages( i ) ) > LEN( line ) ) THEN
         WRITE( errout, "( 3X, A )" ) TRIM( line )
         line = ''
         column = 0
       END IF
       line( column + 1 : ) = packages( i )
       column = column + LEN_TRIM( packages( i ) ) + 1
     END DO
     IF ( column > 0 ) WRITE( errout, "( 3X, A )" ) TRIM( line )
     END SUBROUTINE WRITE_PACKAGES

!  End of RUN_QPLIB_precision

   END PROGRAM RUN_QPLIB_precision
