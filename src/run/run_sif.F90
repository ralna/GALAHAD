! THIS VERSION: GALAHAD 5.5 - 2026-12-10 AT 12:00 GMT.

#include "galahad_modules.h"

!-*-*-*-*-*-*-*-*-*-  G A L A H A D   R U N _ S I F  -*-*-*-*-*-*-*-*-*-*-

!  Copyright reserved, Gould/Orban/Toint, for GALAHAD productions

!  Generic driver for the SIF/CUTEst interfaces to the GALAHAD packages.
!  It replaces the individual run<package>_sif executables built by meson,
!  and is run as
!
!    run_sif_<precision> package libsif [OUTSDIF.d]
!
!  where package is the (lower case) name of a GALAHAD package, libsif is
!  the shared library of the decoded SIF problem produced by sifdecoder, and
!  OUTSDIF.d is the problem data file (OUTSDIF.d in the current directory
!  if omitted). The CUTEst routines are loaded at runtime from libsif.
!
!  The packages run by the legacy make build (bin/sdgal) are unaffected,
!  as they still link the individual src/<package>/run<package>_sif.F90 drivers.
!
!  When a new package with a SIF interface is added to GALAHAD, register it
!  in its meson.build (galahad_sif_packages), add its name to the array
!  packages and add a CASE below. The workflow .github/workflows/demuxers.yml
!  checks that all three are in step.

   PROGRAM RUN_SIF_precision
   USE GALAHAD_KINDS_precision
   USE GALAHAD_CUTEST_precision, ONLY : GALAHAD_load_routines,                &
                                        GALAHAD_unload_routines
   USE GALAHAD_USEARC_precision, ONLY : USE_ARC
   USE GALAHAD_USEBGO_precision, ONLY : USE_BGO
   USE GALAHAD_USEBLLS_precision, ONLY : USE_BLLS
   USE GALAHAD_USEBLLSB_precision, ONLY : USE_BLLSB
   USE GALAHAD_USEBNLS_precision, ONLY : USE_BNLS
   USE GALAHAD_USEBQP_precision, ONLY : USE_BQP
   USE GALAHAD_USEBQPB_precision, ONLY : USE_BQPB
   USE GALAHAD_USECDQP_precision, ONLY : USE_CDQP
   USE GALAHAD_USECLLS_precision, ONLY : USE_CLLS
   USE GALAHAD_USECQP_precision, ONLY : USE_CQP
   USE GALAHAD_USEDEMO_precision, ONLY : USE_DEMO
   USE GALAHAD_USEDGO_precision, ONLY : USE_DGO
   USE GALAHAD_USEDLP_precision, ONLY : USE_DLP
   USE GALAHAD_USEDPS_precision, ONLY : USE_DPS
   USE GALAHAD_USEDQP_precision, ONLY : USE_DQP
   USE GALAHAD_USEEQP_precision, ONLY : USE_EQP
   USE GALAHAD_USEEXPO_precision, ONLY : USE_EXPO
   USE GALAHAD_USEFDH_precision, ONLY : USE_FDH
   USE GALAHAD_USEFILTRANE_precision, ONLY : USE_FILTRANE
   USE GALAHAD_USEGLRT_precision, ONLY : USE_GLRT
   USE GALAHAD_USEGLTR_precision, ONLY : USE_GLTR
   USE GALAHAD_USEL1QP_precision, ONLY : USE_L1QP
   USE GALAHAD_USEL2RT_precision, ONLY : USE_L2RT
   USE GALAHAD_USELANCELOT_precision, ONLY : USE_LANCELOT
   USE GALAHAD_USELANCELOTST_precision, ONLY : USE_LANCELOTST
   USE GALAHAD_USELLS_precision, ONLY : USE_LLS
   USE GALAHAD_USELPA_precision, ONLY : USE_LPA
   USE GALAHAD_USELPB_precision, ONLY : USE_LPB
   USE GALAHAD_USELPQP_precision, ONLY : USE_LPQP
   USE GALAHAD_USELQR_precision, ONLY : USE_LQR
   USE GALAHAD_USELQT_precision, ONLY : USE_LQT
   USE GALAHAD_USELSRT_precision, ONLY : USE_LSRT
   USE GALAHAD_USELSTR_precision, ONLY : USE_LSTR
   USE GALAHAD_USEMIQR_precision, ONLY : USE_MIQR
   USE GALAHAD_USENLS_precision, ONLY : USE_NLS
   USE GALAHAD_USENODEND_precision, ONLY : USE_NODEND
   USE GALAHAD_USENREK_precision, ONLY : USE_NREK
   USE GALAHAD_USEPRESOLVE_precision, ONLY : USE_PRESOLVE
   USE GALAHAD_USEQP_precision, ONLY : USE_QP
   USE GALAHAD_USEQPA_precision, ONLY : USE_QPA
   USE GALAHAD_USEQPB_precision, ONLY : USE_QPB
   USE GALAHAD_USEQPC_precision, ONLY : USE_QPC
   USE GALAHAD_USERQS_precision, ONLY : USE_RQS
   USE GALAHAD_USESBLS_precision, ONLY : USE_SBLS
   USE GALAHAD_USESHA_precision, ONLY : USE_SHA
   USE GALAHAD_USESILS_precision, ONLY : USE_SILS
   USE GALAHAD_USESLLS_precision, ONLY : USE_SLLS
   USE GALAHAD_USESLLSB_precision, ONLY : USE_SLLSB
   USE GALAHAD_USESLS_precision, ONLY : USE_SLS
   USE GALAHAD_USESNLS_precision, ONLY : USE_SNLS
   USE GALAHAD_USESSLS_precision, ONLY : USE_SSLS
   USE GALAHAD_USETRB_precision, ONLY : USE_TRB
   USE GALAHAD_USETREK_precision, ONLY : USE_TREK
   USE GALAHAD_USETRS_precision, ONLY : USE_TRS
   USE GALAHAD_USETRU_precision, ONLY : USE_TRU
   USE GALAHAD_USEUGO_precision, ONLY : USE_UGO
   USE GALAHAD_USEWARM_precision, ONLY : USE_warm
   USE GALAHAD_USEWCP_precision, ONLY : USE_WCP
   USE ISO_C_BINDING, ONLY : C_NULL_CHAR
   IMPLICIT NONE

   INTEGER ( KIND = ip_ ), PARAMETER :: errout = 6
   INTEGER ( KIND = ip_ ), PARAMETER :: input = 55
   INTEGER ( KIND = ip_ ) :: iostat
   INTEGER :: length, status
   LOGICAL :: opened
   CHARACTER ( LEN = 32 ) :: package
   CHARACTER ( LEN = 4096 ) :: libsif, prbdat

!  the packages that the driver knows, which must match the CASEs below

   CHARACTER ( LEN = 17 ), PARAMETER, DIMENSION( 58 ) :: packages = [         &
     CHARACTER ( LEN = 17 ) :: 'arc', 'bgo', 'blls', 'bllsb', 'bnls', 'bqp',  &
     'bqpb', 'cdqp', 'clls', 'cqp', 'demo', 'dgo', 'dlp', 'dps', 'dqp',       &
     'eqp', 'expo', 'fdh', 'filtrane', 'glrt', 'gltr', 'l1qp', 'l2rt',        &
     'lancelot', 'lancelot_steering', 'lls', 'lpa', 'lpb', 'lpqp', 'lqr',     &
     'lqt', 'lsrt', 'lstr', 'miqr', 'nls', 'nodend', 'nrek', 'presolve',      &
     'qp', 'qpa', 'qpb', 'qpc', 'rqs', 'sbls', 'sha', 'sils', 'slls',         &
     'sllsb', 'sls', 'snls', 'ssls', 'trb', 'trek', 'trs', 'tru', 'ugo',      &
     'warm', 'wcp' ]

!  read the command-line arguments

   IF ( COMMAND_ARGUMENT_COUNT( ) < 2 ) THEN
     WRITE( errout, "( ' usage: run_sif_<precision> package libsif',          &
    &                  ' [OUTSDIF.d]' )" )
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
     WRITE( errout, "( ' ERROR: unknown GALAHAD package ', A )" )             &
       TRIM( package )
     CALL WRITE_PACKAGES( )
     STOP 1
   END IF
   CALL GET_COMMAND_ARGUMENT( 2, libsif, LENGTH = length, STATUS = status )
   IF ( status /= 0 .OR. length <= 0 ) THEN
     WRITE( errout, "( ' ERROR: invalid path to the SIF shared library' )" )
     STOP 1
   END IF
   prbdat = 'OUTSDIF.d'
   IF ( COMMAND_ARGUMENT_COUNT( ) >= 3 ) THEN
     CALL GET_COMMAND_ARGUMENT( 3, prbdat, LENGTH = length, STATUS = status )
     IF ( status /= 0 .OR. length <= 0 ) THEN
       WRITE( errout, "( ' ERROR: invalid path to the OUTSDIF.d file' )" )
       STOP 1
     END IF
   END IF

!  load the CUTEst routines of the decoded problem and open its data file

   CALL GALAHAD_load_routines( TRIM( libsif ) // C_NULL_CHAR )
   OPEN( input, FILE = prbdat, FORM = 'FORMATTED', STATUS = 'OLD',            &
         IOSTAT = iostat )
   IF ( iostat /= 0 ) THEN
     WRITE( errout, "( ' ERROR: could not open file ', A, ' on unit ', I0 )" )&
       TRIM( prbdat ), input
     CALL GALAHAD_unload_routines( )
     STOP 1
   END IF
   REWIND( input )

!  call the SIF interface of the requested package

   SELECT CASE ( TRIM( package ) )
   CASE ( 'arc' )
     CALL USE_ARC( input )
   CASE ( 'bgo' )
     CALL USE_BGO( input )
   CASE ( 'blls' )
     CALL USE_BLLS( input )
   CASE ( 'bllsb' )
     CALL USE_BLLSB( input, close_input = .TRUE. )
   CASE ( 'bnls' )
     CALL USE_BNLS( input )
   CASE ( 'bqp' )
     CALL USE_BQP( input )
   CASE ( 'bqpb' )
     CALL USE_BQPB( input )
   CASE ( 'cdqp' )
     CALL USE_CDQP( input )
   CASE ( 'clls' )
     CALL USE_CLLS( input, close_input = .TRUE. )
   CASE ( 'cqp' )
     CALL USE_CQP( input, close_input = .TRUE. )
   CASE ( 'demo' )
     CALL USE_DEMO( input )
   CASE ( 'dgo' )
     CALL USE_DGO( input )
   CASE ( 'dlp' )
     CALL USE_DLP( input )
   CASE ( 'dps' )
     CALL USE_DPS( input )
   CASE ( 'dqp' )
     CALL USE_DQP( input )
   CASE ( 'eqp' )
     CALL USE_EQP( input )
   CASE ( 'expo' )
     CALL USE_EXPO( input )
   CASE ( 'fdh' )
     CALL USE_FDH( input )
   CASE ( 'filtrane' )
     CALL USE_FILTRANE( input )
   CASE ( 'glrt' )
     CALL USE_GLRT( input )
   CASE ( 'gltr' )
     CALL USE_GLTR( input )
   CASE ( 'l1qp' )
     CALL USE_L1QP( input )
   CASE ( 'l2rt' )
     CALL USE_L2RT( input )
   CASE ( 'lancelot' )
     CALL USE_LANCELOT( input )
   CASE ( 'lancelot_steering' )
     CALL USE_LANCELOTST( input )
   CASE ( 'lls' )
     CALL USE_LLS( input )
   CASE ( 'lpa' )
     CALL USE_LPA( input, close_input = .TRUE. )
   CASE ( 'lpb' )
     CALL USE_LPB( input, close_input = .TRUE. )
   CASE ( 'lpqp' )
     CALL USE_LPQP( input, close_input = .TRUE. )
   CASE ( 'lqr' )
     CALL USE_LQR( input )
   CASE ( 'lqt' )
     CALL USE_LQT( input )
   CASE ( 'lsrt' )
     CALL USE_LSRT( input )
   CASE ( 'lstr' )
     CALL USE_LSTR( input )
   CASE ( 'miqr' )
     CALL USE_MIQR( input )
   CASE ( 'nls' )
     CALL USE_NLS( input )
   CASE ( 'nodend' )
     CALL USE_NODEND( input )
   CASE ( 'nrek' )
     CALL USE_NREK( input )
   CASE ( 'presolve' )
     CALL USE_PRESOLVE( input )
   CASE ( 'qp' )
     CALL USE_QP( input )
   CASE ( 'qpa' )
     CALL USE_QPA( input )
   CASE ( 'qpb' )
     CALL USE_QPB( input )
   CASE ( 'qpc' )
     CALL USE_QPC( input )
   CASE ( 'rqs' )
     CALL USE_RQS( input )
   CASE ( 'sbls' )
     CALL USE_SBLS( input, close_input = .TRUE. )
   CASE ( 'sha' )
     CALL USE_SHA( input )
   CASE ( 'sils' )
     CALL USE_SILS( input )
   CASE ( 'slls' )
     CALL USE_SLLS( input )
   CASE ( 'sllsb' )
     CALL USE_SLLSB( input, close_input = .TRUE. )
   CASE ( 'sls' )
     CALL USE_SLS( input )
   CASE ( 'snls' )
     CALL USE_SNLS( input )
   CASE ( 'ssls' )
     CALL USE_SSLS( input, close_input = .TRUE. )
   CASE ( 'trb' )
     CALL USE_TRB( input )
   CASE ( 'trek' )
     CALL USE_TREK( input )
   CASE ( 'trs' )
     CALL USE_TRS( input )
   CASE ( 'tru' )
     CALL USE_TRU( input )
   CASE ( 'ugo' )
     CALL USE_UGO( input )
   CASE ( 'warm' )
     CALL USE_warm( input )
   CASE ( 'wcp' )
     CALL USE_WCP( input )
   CASE DEFAULT
     WRITE( errout, "( ' ERROR: unknown GALAHAD package ', A )" )             &
       TRIM( package )
     CLOSE( input )
     CALL GALAHAD_unload_routines( )
     STOP 1
   END SELECT

!  close the data file, unless the package has already done so, and unload
!  the CUTEst routines

   INQUIRE( UNIT = input, OPENED = opened )
   IF ( opened ) CLOSE( input )
   CALL GALAHAD_unload_routines( )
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

!  End of RUN_SIF_precision

   END PROGRAM RUN_SIF_precision
