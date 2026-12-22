! THIS VERSION: GALAHAD 5.6 - 2026-12-21 AT 16:08 GMT.
! SPDX-License-Identifier: BSD-3-Clause
#include "galahad_modules.h"
   PROGRAM GALAHAD_QP_TESTS
   USE GALAHAD_KINDS_precision
   USE GALAHAD_QP_precision
   USE GALAHAD_SYMBOLS
   IMPLICIT NONE
   REAL ( KIND = rp_ ), PARAMETER :: infty = 10.0_rp_ ** 20
   INTEGER ( KIND = ip_ ), PARAMETER :: cco_storage = 1 ! coordinate
   INTEGER ( KIND = ip_ ), PARAMETER :: csr_storage = 2 ! sparse row
   INTEGER ( KIND = ip_ ), PARAMETER :: csc_storage = 3 ! sparse column
   INTEGER ( KIND = ip_ ), PARAMETER :: dr_storage = 4 ! dense row
   INTEGER ( KIND = ip_ ), PARAMETER :: dc_storage = 5 ! dense column
   INTEGER ( KIND = ip_ ), PARAMETER :: di_storage = 6 ! diagonal
   INTEGER ( KIND = ip_ ), PARAMETER :: qpa_solver = 1
   INTEGER ( KIND = ip_ ), PARAMETER :: qpb_solver = 2
   INTEGER ( KIND = ip_ ), PARAMETER :: qpc_solver = 3
   INTEGER ( KIND = ip_ ), PARAMETER :: cqp_solver = 4
   INTEGER ( KIND = ip_ ), PARAMETER :: dqp_solver = 5
   INTEGER ( KIND = ip_ ), PARAMETER :: cdqp_solver = 6
   INTEGER ( KIND = ip_ ), PARAMETER :: bpmpd_solver = 7
   INTEGER ( KIND = ip_ ), PARAMETER :: bqpd_solver = 8
   INTEGER ( KIND = ip_ ), PARAMETER :: highs_solver = 9
   INTEGER ( KIND = ip_ ), PARAMETER :: naglib_solver = 10
   INTEGER ( KIND = ip_ ), PARAMETER :: osqp_solver = 11
   INTEGER ( KIND = ip_ ), PARAMETER :: qpalm_solver = 12
   INTEGER ( KIND = ip_ ), PARAMETER :: qpoases_solver = 13
   INTEGER ( KIND = ip_ ), PARAMETER :: clarabel_solver = 14
   INTEGER ( KIND = ip_ ), PARAMETER :: scs_solver = 15
   INTEGER ( KIND = ip_ ), PARAMETER :: clp_solver = 16
   INTEGER ( KIND = ip_ ), PARAMETER :: piqp_solver = 17
   INTEGER ( KIND = ip_ ), PARAMETER :: all_solvers = piqp_solver
   TYPE ( QPT_problem_type ) :: p

!  the QP structures are large, and are given the SAVE attribute so that
!  they are not placed on the stack, which may be small (e.g. on Windows)

   TYPE ( QP_data_type ), SAVE :: data
   TYPE ( QP_control_type ), SAVE :: control
   TYPE ( QP_inform_type ), SAVE :: info
   INTEGER ( KIND = ip_ ) :: n, m, h_ne, a_ne, smt_stat, solver_number
   INTEGER ( KIND = ip_ ) :: test, tests
   INTEGER ( KIND = ip_ ) :: data_storage_type, i, sts, status, scratch_out = 56
   CHARACTER ( LEN = 3 ) :: st
   INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: C_stat, B_stat
   CHARACTER ( LEN = 20 ) :: solver_default = "cqp" // REPEAT( ' ', 17 )
!  CHARACTER ( LEN = 20 ) :: solver_default = "e04nqf" // REPEAT( ' ', 14 )
   CHARACTER ( LEN = 20 ) :: solver
   CHARACTER ( LEN = 20 ), DIMENSION( all_solvers ) :: solver_list = [         &
                             "qpa" // REPEAT( ' ', 17 ),                       &
                             "qpb" // REPEAT( ' ', 17 ),                       &
                             "qpc" // REPEAT( ' ', 17 ),                       &
                             "cqp" // REPEAT( ' ', 17 ),                       &
                             "dqp" // REPEAT( ' ', 17 ),                       &
                             "cdqp" // REPEAT( ' ', 16 ),                      &
                             "bpmpd" // REPEAT( ' ', 15 ),                     &
                             "bqpd" // REPEAT( ' ', 16 ),                      &
                             "highs" // REPEAT( ' ', 15 ),                     &
                             "e04nqf" // REPEAT( ' ', 14 ),                    &
                             "osqp" // REPEAT( ' ', 16 ),                      &
                             "qpalm" // REPEAT( ' ', 15 ),                     &
                             "qpoases" // REPEAT( ' ', 13 ),                   &
                             "clarabel" // REPEAT( ' ', 12 ),                  &
                             "scs" // REPEAT( ' ', 17 ),                       &
                             "clp" // REPEAT( ' ', 17 ),                       &
                             "piqp" // REPEAT( ' ', 16 ) ]
   n = 3 ; m = 2 ; h_ne = 4 ; a_ne = 4
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( p%H%ptr( n + 1 ), p%A%ptr( m + 1 ) )
   ALLOCATE( B_stat( n ), C_stat( m ) )

!  ================
!  error exit tests
!  ================

   WRITE( 6, "( /, ' error exit tests ', / )" )

   DO test = 1, 4
     p%new_problem_structure = .TRUE.
     p%n = n ; p%m = m ; p%f = 1.0_rp_
     p%G = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_ /)
     p%C_l = (/ 1.0_rp_, 2.0_rp_ /)
     p%C_u = (/ 4.0_rp_, infty /)
     p%X_l = (/ - 1.0_rp_, - infty, - infty /)
     p%X_u = (/ 1.0_rp_, infty, 2.0_rp_ /)

     ALLOCATE( p%H%val( h_ne ), p%H%row( 0 ), p%H%col( h_ne ) )
     ALLOCATE( p%A%val( a_ne ), p%A%row( 0 ), p%A%col( a_ne ) )
     IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
     CALL SMT_put( p%H%type, 'SPARSE_BY_ROWS', smt_stat )
     p%H%val = (/ 1.0_rp_, 2.0_rp_, 3.0_rp_, 4.0_rp_ /)
     p%H%col = (/ 1, 2, 3, 1 /)
     p%H%ptr = (/ 1, 2, 3, 5 /)
     IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
     CALL SMT_put( p%A%type, 'SPARSE_BY_ROWS', smt_stat )
     p%A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
     p%A%col = (/ 1, 2, 2, 3 /)
     p%A%ptr = (/ 1, 3, 5 /)
     p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_

     solver = solver_default
     SELECT CASE( test )
     CASE ( 1 )
       p%n = 0
     CASE ( 2 )
       p%m = - 1
     CASE ( 3 )
       CALL SMT_put( p%A%type, 'WRONG', smt_stat )
     CASE ( 4 )
       CALL SMT_put( p%H%type, 'WRONG', smt_stat )
     END SELECT

     CALL QP_initialize( solver, data, control, info )
     CALL WHICH_sls( control )
     control%infinity = infty

!    control%out = 6 ; control%print_level = 1
     CALL QP_solve( p, data, control, info, C_stat, B_stat )

     IF ( info%status == GALAHAD_error_scale ) THEN
       sts = info%SCALE_inform%status
     ELSE IF ( info%status ==  GALAHAD_error_presolve ) THEN
       sts = info%PRESOLVE_inform%status
     ELSE IF ( info%status ==  GALAHAD_error_qpa ) THEN
       sts = info%QPA_inform%status
     ELSE IF ( info%status == GALAHAD_error_qpb ) THEN
       sts = info%QPB_inform%status
     ELSE IF ( info%status == GALAHAD_error_qpc ) THEN
       sts = info%QPC_inform%status
     ELSE IF ( info%status == GALAHAD_error_cqp ) THEN
       sts = info%CQP_inform%status
     ELSE
       sts = 0
     END IF

     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ': optimal objective value = ',                        &
     &      F6.1, ' status = ', I0, ' solver is ', A  )" )                     &
        status, info%obj, info%status, TRIM( solver )
     ELSE IF ( sts == 0 ) THEN
       WRITE( 6, "(I2, ': QP_solve exit status = ', I0, ' solver is ', A  )")  &
         status, info%status, TRIM( solver )
     ELSE
       WRITE( 6, "(I2, ': QP_solve+solver exit status = ', I0, 1X, I0,         &
      & ' solver is ', A )" ) status, info%status, sts, TRIM( solver )
     END IF
     DEALLOCATE( p%H%val, p%H%row, p%H%col, p%H%type )
     DEALLOCATE( p%A%val, p%A%row, p%A%col, p%A%type )
     CALL QP_terminate( data, control, info )
   END DO
   CALL QP_terminate( data, control, info )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C, B_stat, C_stat )
   DEALLOCATE( p%H%ptr, p%A%ptr )
! stop

!  ================================================
!  basic test of various solver and storage formats
!  ================================================

   WRITE( 6, "( /, ' basic tests of storage formats ', / )" )

   n = 3 ; m = 2 ; h_ne = 4 ; a_ne = 4
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( B_stat( n ), C_stat( m ) )

   p%n = n ; p%m = m ; p%f = 0.96_rp_
   p%G = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_ /)
   p%C_l = (/ 1.0_rp_, 2.0_rp_ /)
   p%C_u = (/ 4.0_rp_, infty /)
   p%X_l = (/ - 1.0_rp_, - infty, - infty /)
   p%X_u = (/ 1.0_rp_, infty, 2.0_rp_ /)

   DO solver_number = 1, all_solvers
!  DO solver_number = highs_solver, highs_solver
!  DO solver_number = naglib_solver, naglib_solver
!  DO solver_number = osqp_solver, osqp_solver
!  DO solver_number = qpalm_solver, qpalm_solver
!  DO solver_number = qpoases_solver, qpoases_solver
!  DO solver_number = clarabel_solver, clarabel_solver
!  DO solver_number = scs_solver, scs_solver
     solver = solver_list( solver_number )
     DO data_storage_type = 1, 6
       CALL QP_initialize( solver, data, control, info )
       CALL WHICH_sls( control )
       control%infinity = infty
!      control%out = 6 ; control%print_level = 11
!      control%out = 6 ; control%print_level = 1
!      control%QPA_control%print_level = 1
!      control%QPC_control%print_level = 1
!      control%QPC_control%QPB_control%print_level = 1
!      control%QPC_control%QPB_control%SBLS_control%print_level = 1
!      control%BPMPD_control%print_level = 1
       p%new_problem_structure = .TRUE.
       IF ( data_storage_type == cco_storage ) THEN ! sparse co-ordinate storage
         st = 'CCO'
         ALLOCATE( p%H%ptr( n + 1 ), p%A%ptr( m + 1 ) )
         ALLOCATE( p%H%val( h_ne ), p%H%row( h_ne ), p%H%col( h_ne ) )
         ALLOCATE( p%A%val( a_ne ), p%A%row( a_ne ), p%A%col( a_ne ) )
         IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
         CALL SMT_put( p%H%type, 'COORDINATE', smt_stat )
         p%H%row = (/ 1, 2, 3, 3 /)
         p%H%col = (/ 1, 2, 3, 1 /) ; p%H%ne = h_ne
         IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
         CALL SMT_put( p%A%type, 'COORDINATE', smt_stat )
         p%A%row = (/ 1, 1, 2, 2 /)
         p%A%col = (/ 1, 2, 2, 3 /) ; p%A%ne = a_ne
       ELSE IF ( data_storage_type == csr_storage ) THEN ! sparse row storage
         st = 'CSR'
         ALLOCATE( p%H%ptr( n + 1 ), p%A%ptr( m + 1 ) )
         ALLOCATE( p%H%val( h_ne ), p%H%row( 0 ), p%H%col( h_ne ) )
         ALLOCATE( p%A%val( a_ne ), p%A%row( 0 ), p%A%col( a_ne ) )
         IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
         CALL SMT_put( p%H%type, 'SPARSE_BY_ROWS', smt_stat )
         p%H%col = (/ 1, 2, 3, 1 /)
         p%H%ptr = (/ 1, 2, 3, 5 /)
         IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
         CALL SMT_put( p%A%type, 'SPARSE_BY_ROWS', smt_stat )
         p%A%col = (/ 1, 2, 2, 3 /)
         p%A%ptr = (/ 1, 3, 5 /) 
       ELSE IF ( data_storage_type == csc_storage ) THEN ! sparse column storage
         st = 'CSC'
         IF ( solver_number < bpmpd_solver ) CYCLE
         ALLOCATE( p%H%ptr( n + 1 ), p%A%ptr( n + 1 ) )
         ALLOCATE( p%H%val( h_ne ), p%H%col( 0 ), p%H%row( h_ne ) )
         ALLOCATE( p%A%val( a_ne ), p%A%col( 0 ), p%A%row( a_ne ) )
         IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
         CALL SMT_put( p%H%type, 'SPARSE_BY_COLUMNS', smt_stat )
         p%H%row = (/ 1, 3, 2, 3 /)
         p%H%ptr = (/ 1, 3, 4, 5 /)
         IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
         CALL SMT_put( p%A%type, 'SPARSE_BY_COLUMNS', smt_stat )
         p%A%row = (/ 1, 1, 2, 2 /)
         p%A%ptr = (/ 1, 2, 4, 5 /) 
       ELSE IF ( data_storage_type == dr_storage ) THEN ! dense (row) storage
         st = 'DRO'
         ALLOCATE( p%H%ptr( 0 ), p%A%ptr( 0 ) )
         ALLOCATE( p%H%val( n * ( n + 1 ) / 2 ) )
         ALLOCATE( p%H%row( 0 ) , p%H%col( n * ( n + 1 ) / 2 ) )
         ALLOCATE( p%A%val( n * m ), p%A%row( 0 ), p%A%col( 0 ) )
         IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
         CALL SMT_put( p%H%type, 'DENSE', smt_stat )
         IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
         CALL SMT_put( p%A%type, 'DENSE', smt_stat )
       ELSE IF ( data_storage_type == dc_storage ) THEN ! dense (column) storage
         st = 'DCO'
         IF ( solver_number < bpmpd_solver ) CYCLE
         ALLOCATE( p%H%ptr( 0 ), p%A%ptr( 0 ) )
         ALLOCATE( p%H%val( n * ( n + 1 ) / 2 ) )
         ALLOCATE( p%H%row( 0 ) , p%H%col( n * ( n + 1 ) / 2 ) )
         ALLOCATE( p%A%val( n * m ), p%A%row( 0 ), p%A%col( 0 ) )
         IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
         CALL SMT_put( p%H%type, 'DENSE_BY_COLUMNS', smt_stat )
         IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
         CALL SMT_put( p%A%type, 'DENSE_BY_COLUMNS', smt_stat )
       ELSE IF ( data_storage_type == di_storage ) THEN ! diagonal H, dense A
         st = 'DIA'
         ALLOCATE( p%H%ptr( 0 ), p%A%ptr( 0 ) )
         ALLOCATE( p%H%val( n ), p%H%row( 0 ), p%H%col( 0 ) )
         ALLOCATE( p%A%val( n * m ), p%A%row( 0 ), p%A%col( n * m ) )
         IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
         CALL SMT_put( p%H%type, 'DIAGONAL', smt_stat )
         IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
         CALL SMT_put( p%A%type, 'DENSE', smt_stat )
       END IF

!    test with new and existing data

       DO i = 1, 2
         IF ( data_storage_type == cco_storage ) THEN
!          p%H%val = (/ 1.0_rp_, 2.0_rp_, 3.0_rp_, 4.0_rp_ /)
           p%H%val = (/ 1.0_rp_, 2.0_rp_, 3.0_rp_, 1.0_rp_ /)
           p%A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
         ELSE IF ( data_storage_type == csr_storage ) THEN
!          p%H%val = (/ 1.0_rp_, 2.0_rp_, 3.0_rp_, 4.0_rp_ /)
           p%H%val = (/ 1.0_rp_, 2.0_rp_, 3.0_rp_, 1.0_rp_ /)
           p%A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
         ELSE IF ( data_storage_type == csc_storage ) THEN
           ! to do
!          p%H%val = (/ 1.0_rp_, 4.0_rp_, 2.0_rp_, 3.0_rp_ /)
           p%H%val = (/ 1.0_rp_, 1.0_rp_, 2.0_rp_, 3.0_rp_ /)
           p%A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
         ELSE IF ( data_storage_type == dr_storage ) THEN
!          p%H%val = (/ 1.0_rp_, 0.0_rp_, 2.0_rp_, 4.0_rp_, 0.0_rp_, 3.0_rp_ /)
           p%H%val = (/ 1.0_rp_, 0.0_rp_, 2.0_rp_, 1.0_rp_, 0.0_rp_, 3.0_rp_ /)
           p%A%val = (/ 2.0_rp_, 1.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_, 1.0_rp_ /)
         ELSE IF ( data_storage_type == dc_storage ) THEN
           ! to do
!          p%H%val = (/ 1.0_rp_, 0.0_rp_, 4.0_rp_, 2.0_rp_, 0.0_rp_, 3.0_rp_ /)
           p%H%val = (/ 1.0_rp_, 0.0_rp_, 1.0_rp_, 2.0_rp_, 0.0_rp_, 3.0_rp_ /)
           p%A%val = (/ 2.0_rp_, 0.0_rp_, 1.0_rp_, 1.0_rp_, 0.0_rp_, 1.0_rp_ /)
         ELSE IF ( data_storage_type == di_storage ) THEN
!          p%H%val = (/ 1.0_rp_, 0.0_rp_, 2.0_rp_ /)
           p%H%val = (/ 1.0_rp_, 1.0_rp_, 2.0_rp_ /)
           p%A%val = (/ 2.0_rp_, 1.0_rp_, 0.0_rp_, 0.0_rp_, 1.0_rp_, 1.0_rp_ /)
         END IF
         p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
!write(6,*) ' type = ', st
         CALL QP_solve( p, data, control, info, C_stat, B_stat )

        IF ( info%status == 0 ) THEN
           WRITE( 6, "( A3, I1,': optimal objective value = ',                 &
       &            F6.1, ' status = ', I0, ' solver is ', A  )" )             &
             st, i, info%obj, info%status, TRIM( solver )
         ELSE
           WRITE( 6, "( A3, I1,': QP_solve exit status = ', I0,                &
          &  ' solver is ', A  ) " ) st, i, info%status, TRIM( solver )
         END IF
       END DO
       CALL QP_terminate( data, control, info )
       DEALLOCATE( p%H%val, p%H%row, p%H%col, p%H%ptr, p%H%type )
       DEALLOCATE( p%A%val, p%A%row, p%A%col, p%A%ptr, p%A%type )
!      STOP
     END DO
!    IF ( solver_number == 2 ) STOP
   END DO
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C, B_stat, C_stat )
   DEALLOCATE( p%X_status, p%C_status, STAT = status )
!stop

!  =============================
!  basic test of various options
!  =============================

   WRITE( 6, "( /, ' basic tests of options ', / )" )

   n = 2 ; m = 1 ; h_ne = 2 ; a_ne = 2
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( p%H%ptr( n + 1 ), p%A%ptr( m + 1 ) )
   ALLOCATE( B_stat( n ), C_stat( m ) )

   p%n = n ; p%m = m ; p%f = 0.05_rp_
   p%G = (/ 0.0_rp_, 0.0_rp_ /)
   p%C_l = (/ 1.0_rp_ /)
   p%C_u = (/ 1.0_rp_ /)
   p%X_l = (/ 0.0_rp_, 0.0_rp_ /)
   p%X_u = (/ 2.0_rp_, 3.0_rp_ /)

   p%new_problem_structure = .TRUE.
   ALLOCATE( p%H%val( h_ne ), p%H%row( 0 ), p%H%col( h_ne ) )
   ALLOCATE( p%A%val( a_ne ), p%A%row( 0 ), p%A%col( a_ne ) )
   IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
   CALL SMT_put( p%H%type, 'SPARSE_BY_ROWS', smt_stat )
   p%H%col = (/ 1, 2 /)
   p%H%ptr = (/ 1, 2, 3 /)
   IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
   CALL SMT_put( p%A%type, 'SPARSE_BY_ROWS', smt_stat )
   p%A%col = (/ 1, 2 /)
   p%A%ptr = (/ 1, 3 /)

!  test with new and existing data

   tests = 18
   DO i = 0, tests

     p%n = n ; p%m = m ; p%f = 0.05_rp_
     p%G = (/ 0.0_rp_, 0.0_rp_ /)
     p%C_l = (/ 1.0_rp_ /)
     p%C_u = (/ 1.0_rp_ /)
     p%X_l = (/ 0.0_rp_, 0.0_rp_ /)
     p%X_u = (/ 2.0_rp_, 3.0_rp_ /)
     p%H%col = (/ 1, 2 /)
     p%H%ptr = (/ 1, 2, 3 /)
     p%A%col = (/ 1, 2 /)
     p%A%ptr = (/ 1, 3 /)

     IF ( i == 0 ) THEN
       solver = "qpa" // REPEAT( ' ', 17 )
     ELSE IF ( i == 1 ) THEN
       solver = "qpb" // REPEAT( ' ', 17 )
     ELSE IF ( i == 2 ) THEN
       solver = "qpc" // REPEAT( ' ', 17 )
     ELSE IF ( i == 3 ) THEN
       solver = "cqp" // REPEAT( ' ', 17 )
     ELSE IF ( i == 4 ) THEN
       solver = solver_default
       control%presolve = .TRUE.
       control%scale = 1
     ELSE IF ( i == 5 ) THEN
 !  control%print_level = 101
 !  control%QPC_control%print_level = 1
 !  control%QPC_control%QPB_control%print_level = 1
 !  control%SCALE_control%print_level = 2
       control%scale = 2
     ELSE IF ( i == 6 ) THEN
       control%scale = 3
     ELSE IF ( i == 7 ) THEN
       control%scale = 4
     ELSE IF ( i == 8 ) THEN
       control%scale = 5
     ELSE IF ( i == 9 ) THEN
       control%scale = 6
     ELSE IF ( i == 10 ) THEN
       control%scale = 7
     ELSE IF ( i == 11 ) THEN
       control%scale = - 1
     ELSE IF ( i == 12 ) THEN
       control%scale = - 2
     ELSE IF ( i == 13 ) THEN
       control%scale = - 3
     ELSE IF ( i == 14 ) THEN
       control%scale = - 4
     ELSE IF ( i == 15 ) THEN
       control%scale = - 5
     ELSE IF ( i == 16 ) THEN
       control%scale = - 6
     ELSE IF ( i == 17 ) THEN
       control%scale = - 7
     ELSE IF ( i == 18 ) THEN
       control%scale = 0
     END IF

     CALL QP_initialize( solver, data, control, info )
     CALL WHICH_sls( control )
     control%infinity = infty
!  control%out = 6 ; control%print_level = 1

     p%H%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%A%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
!    control%print_level = 4
     CALL QP_solve( p, data, control, info, C_stat, B_stat )
!    write(6,"('x=', 2ES12.4)") p%X

     IF ( info%status == GALAHAD_error_scale ) THEN
       sts = info%SCALE_inform%status
     ELSE IF ( info%status ==  GALAHAD_error_presolve ) THEN
       sts = info%PRESOLVE_inform%status
     ELSE IF ( info%status ==  GALAHAD_error_qpa ) THEN
       sts = info%QPA_inform%status
     ELSE IF ( info%status == GALAHAD_error_qpb ) THEN
       sts = info%QPB_inform%status
     ELSE IF ( info%status == GALAHAD_error_qpc ) THEN
       sts = info%QPC_inform%status
     ELSE IF ( info%status == GALAHAD_error_cqp ) THEN
       sts = info%CQP_inform%status
     ELSE
       sts = 0
     END IF

     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ': optimal objective value = ',                        &
     &      F6.1, ' status = ', I0, ' solver is ', A  )" )                     &
        i, info%obj, info%status, TRIM( solver )
     ELSE IF ( sts == 0 ) THEN
       WRITE( 6, "(I2, ': QP_solve exit status = ', I0, ' solver is ', A  )")  &
         i, info%status, TRIM( solver )
     ELSE
       WRITE( 6, "(I2, ': QP_solve+solver exit status = ', I0, 1X, I0,         &
      &  ' solver is ', A )" ) i, info%status, sts, TRIM( solver )
     END IF
   END DO
   CALL QP_terminate( data, control, info )

!  case when there are no bounded variables

   p%X_l = (/ - infty, - infty /)
   p%X_u = (/ infty, infty /)
   p%new_problem_structure = .TRUE.
   IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
   CALL SMT_put( p%H%type, 'SPARSE_BY_ROWS', smt_stat )
   p%H%col = (/ 1, 2 /)
   p%H%ptr = (/ 1, 2, 3 /)
   IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
   CALL SMT_put( p%A%type, 'SPARSE_BY_ROWS', smt_stat )
   p%A%col = (/ 1, 2 /)
   p%A%ptr = (/ 1, 3 /)
   CALL QP_initialize( solver, data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
!  control%out = 6 ; control%print_level = 11
!  control%EQP_control%print_level = 21
!  control%print_level = 4
   DO i = tests + 1, tests + 1
     p%H%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%A%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
     CALL QP_solve( p, data, control, info, C_stat, B_stat )
!    write(6,"('x=', 2ES12.4)") p%X
     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ': optimal objective value = ',                        &
     &                F6.1, ' status = ', I0, ' solver is ', A  )" )           &
         i, info%obj, info%status, TRIM( solver )
     ELSE
       WRITE( 6, "( I2, ': QP_solve exit status = ', I0, ' solver is ', A )" ) &
         i, info%status, TRIM( solver )
     END IF
   END DO
   CALL QP_terminate( data, control, info )

!  case when there are no free variables

   p%X_l = (/ 0.5_rp_, 0.5_rp_ /)
   p%X_u = (/ 0.5_rp_, 0.5_rp_ /)
   p%new_problem_structure = .TRUE.
   IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
   CALL SMT_put( p%H%type, 'SPARSE_BY_ROWS', smt_stat )
   p%H%col = (/ 1, 2 /)
   p%H%ptr = (/ 1, 2, 3 /)
   IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
   CALL SMT_put( p%A%type, 'SPARSE_BY_ROWS', smt_stat )
   p%A%col = (/ 1, 2 /)
   p%A%ptr = (/ 1, 3 /)
   CALL QP_initialize( solver, data, control, info )
   CALL WHICH_sls( control )
!   control%print_level = 101
!   control%QPC_control%print_level = 1
!   control%QPC_control%QPB_control%print_level = 1
   control%infinity = infty
   DO i = tests + 2, tests + 2
     p%H%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%A%val = (/ 1.0_rp_, 1.0_rp_ /)
     p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
!    control%print_level = 1
     control%CDQP_control%print_level = 1
     CALL QP_solve( p, data, control, info, C_stat, B_stat )
!    write(6,"('x=', 2ES12.4)") p%X
     IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ': optimal objective value = ',                        &
     &                F6.1, ' status = ', I0, ' solver is ', A  )" )           &
         i, info%obj, info%status, TRIM( solver )
!      write(6,*) info%obj

     ELSE
       WRITE( 6, "( I2, ': QP_solve exit status = ', I0, ' solver is ', A ) ") &
         i, info%status, TRIM( solver )
       write(6,*) ' qpc_status ', info%QPC_inform%status
     END IF
   END DO
   CALL QP_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col, p%H%ptr, p%H%type )
   DEALLOCATE( p%A%val, p%A%row, p%A%col, p%A%ptr, p%A%type )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C, B_stat, C_stat )

!  ============================
!  full test of generic problem
!  ============================

   WRITE( 6, "( /, ' full test of generic problems ', / )" )

   n = 14 ; m = 17 ; h_ne = 21 ; a_ne = 46
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( p%H%ptr( n + 1 ), p%A%ptr( m + 1 ) )
   ALLOCATE( p%H%val( h_ne ), p%H%row( h_ne ), p%H%col( h_ne ) )
   ALLOCATE( p%A%val( a_ne ), p%A%row( a_ne ), p%A%col( a_ne ) )
   ALLOCATE( B_stat( n ), C_stat( m ) )
   p%new_problem_structure = .TRUE.
   IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
   CALL SMT_put( p%H%type, 'COORDINATE', smt_stat )
   IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
   CALL SMT_put( p%A%type, 'COORDINATE', smt_stat )
   p%n = n ; p%m = m ; p%H%ne = h_ne ; p%A%ne = a_ne
   p%f = 1.0_rp_
   p%G = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_, 0.0_rp_, 2.0_rp_, 0.0_rp_, 2.0_rp_,     &
            0.0_rp_, 2.0_rp_, 0.0_rp_, 0.0_rp_, 2.0_rp_, 0.0_rp_, 2.0_rp_ /)
   p%C_l = (/ 4.0_rp_, 2.0_rp_, 6.0_rp_, - infty, - infty,                     &
              4.0_rp_, 2.0_rp_, 6.0_rp_, - infty, - infty,                     &
              - 10.0_rp_, - 10.0_rp_, - 10.0_rp_, - 10.0_rp_,                  &
              - 10.0_rp_, - 10.0_rp_, - 10.0_rp_ /)
   p%C_u = (/ 4.0_rp_, infty, 10.0_rp_, 2.0_rp_, infty,                        &
              4.0_rp_, infty, 10.0_rp_, 2.0_rp_, infty,                        &
              10.0_rp_, 10.0_rp_, 10.0_rp_, 10.0_rp_,                          &
              10.0_rp_, 10.0_rp_, 10.0_rp_ /)
   p%X_l = (/ 1.0_rp_, 0.0_rp_, 1.0_rp_, 2.0_rp_, - infty, - infty, - infty,   &
              1.0_rp_, 0.0_rp_, 1.0_rp_, 2.0_rp_, - infty, - infty, - infty /)
   p%X_u = (/ 1.0_rp_, infty, infty, 3.0_rp_, 4.0_rp_, 0.0_rp_, infty,         &
              1.0_rp_, infty, infty, 3.0_rp_, 4.0_rp_, 0.0_rp_, infty /)
   p%H%val = (/ 1.0_rp_, 1.0_rp_, 2.0_rp_, 2.0_rp_, 3.0_rp_, 3.0_rp_,          &
                4.0_rp_, 4.0_rp_, 5.0_rp_, 5.0_rp_, 6.0_rp_, 6.0_rp_,          &
                7.0_rp_, 7.0_rp_, 1.0_rp_, 2.0_rp_, 3.0_rp_, 4.0_rp_,          &
                5.0_rp_, 6.0_rp_, 7.0_rp_ /)
   p%H%row = (/ 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14,                 &
                8, 9, 10, 11, 12, 13, 14  /)
   p%H%col = (/ 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7,                      &
                8, 9, 10, 11, 12, 13, 14  /)
   p%A%val = (/ 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                   &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,          &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                   &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                   &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,          &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                   &
                1.0_rp_, - 1.0_rp_, 1.0_rp_, - 1.0_rp_, 1.0_rp_, - 1.0_rp_,    &
                1.0_rp_, - 1.0_rp_, 1.0_rp_, - 1.0_rp_, 1.0_rp_, - 1.0_rp_,    &
                1.0_rp_, - 1.0_rp_ /)
   p%A%row = (/ 1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 5, 5, 5,                &
                6, 6, 6, 7, 7, 8, 8, 8, 8, 8, 8, 9, 9, 10, 10, 10,             &
                11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16, 17, 17 /)
   p%A%col = (/ 1, 3, 5, 1, 2, 1, 2, 3, 4, 5, 6, 5, 6, 2, 4, 6,                &
                8, 10, 12, 8, 9, 8, 9, 10, 11, 12, 13, 12, 13, 9, 11, 13,      &
                1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14 /)

   CALL QP_initialize( solver, data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
   control%print_level = 101
   control%out = scratch_out
   control%error = scratch_out
!  control%out = 6
!  control%error = 6
!  control%print_level = 1
!  control%qpc_control%print_level = 1
!  control%qpc_control%qpb_control%print_level = 1
!  control%qpc_control%qpb_control%lsqp_control%print_level = 1
   p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
   OPEN( UNIT = scratch_out, STATUS = 'SCRATCH' )
   CALL QP_solve( p, data, control, info, C_stat, B_stat )
   CLOSE( UNIT = scratch_out )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ': optimal objective value = ',                        &
     &                F6.1, ' status = ', I0, ' solver is ', A  )" )           &
        1, info%obj, info%status, TRIM( solver )
   ELSE
     WRITE( 6, "( I2, ': QP_solve exit status = ', I0, ' solver is ', A  ) " ) &
        1, info%status, TRIM( solver )
   END IF
   CALL QP_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%A%val, p%A%row, p%A%col )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C, B_stat, C_stat )
   DEALLOCATE( p%H%ptr, p%A%ptr )

!  Second problem

   n = 14 ; m = 17 ; h_ne = 14 ; a_ne = 46
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( p%H%ptr( n + 1 ), p%A%ptr( m + 1 ) )
   ALLOCATE( p%H%val( h_ne ), p%H%row( h_ne ), p%H%col( h_ne ) )
   ALLOCATE( p%A%val( a_ne ), p%A%row( a_ne ), p%A%col( a_ne ) )
   ALLOCATE( B_stat( n ), C_stat( m ) )
   p%new_problem_structure = .TRUE.
   IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
   CALL SMT_put( p%H%type, 'COORDINATE', smt_stat )
   IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
   CALL SMT_put( p%A%type, 'COORDINATE', smt_stat )
   p%n = n ; p%m = m ; p%H%ne = h_ne ; p%A%ne = a_ne
   p%f = 1.0_rp_
   p%G = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_, 0.0_rp_, 2.0_rp_, 0.0_rp_, 2.0_rp_,     &
            0.0_rp_, 2.0_rp_, 0.0_rp_, 0.0_rp_, 2.0_rp_, 0.0_rp_, 2.0_rp_ /)
   p%C_l = (/ 4.0_rp_, 2.0_rp_, 6.0_rp_, - infty, - infty,                     &
              4.0_rp_, 2.0_rp_, 6.0_rp_, - infty, - infty,                     &
              - 10.0_rp_, - 10.0_rp_, - 10.0_rp_, - 10.0_rp_,                  &
              - 10.0_rp_, - 10.0_rp_, - 10.0_rp_ /)
   p%C_u = (/ 4.0_rp_, infty, 10.0_rp_, 2.0_rp_, infty,                        &
              4.0_rp_, infty, 10.0_rp_, 2.0_rp_, infty,                        &
              10.0_rp_, 10.0_rp_, 10.0_rp_, 10.0_rp_,                          &
              10.0_rp_, 10.0_rp_, 10.0_rp_ /)
   p%X_l = (/ 1.0_rp_, 0.0_rp_, 1.0_rp_, 2.0_rp_, - infty, - infty, - infty,   &
              1.0_rp_, 0.0_rp_, 1.0_rp_, 2.0_rp_, - infty, - infty, - infty /)
   p%X_u = (/ 1.0_rp_, infty, infty, 3.0_rp_, 4.0_rp_, 0.0_rp_, infty,         &
              1.0_rp_, infty, infty, 3.0_rp_, 4.0_rp_, 0.0_rp_, infty /)
   p%H%val = (/ 1.0_rp_, 1.0_rp_, 2.0_rp_, 2.0_rp_, 3.0_rp_, 3.0_rp_,          &
                4.0_rp_, 4.0_rp_, 5.0_rp_, 5.0_rp_, 6.0_rp_, 6.0_rp_,          &
                7.0_rp_, 7.0_rp_ /)
   p%H%row = (/ 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14 /)
   p%H%col = (/ 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14 /)
   p%A%val = (/ 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                   &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,          &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                   &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                   &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,          &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                   &
                1.0_rp_, - 1.0_rp_, 1.0_rp_, - 1.0_rp_, 1.0_rp_, - 1.0_rp_,    &
                1.0_rp_, - 1.0_rp_, 1.0_rp_, - 1.0_rp_, 1.0_rp_, - 1.0_rp_,    &
                1.0_rp_, - 1.0_rp_ /)
   p%A%row = (/ 1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 5, 5, 5,                &
                6, 6, 6, 7, 7, 8, 8, 8, 8, 8, 8, 9, 9, 10, 10, 10,             &
                11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16, 17, 17 /)
   p%A%col = (/ 1, 3, 5, 1, 2, 1, 2, 3, 4, 5, 6, 5, 6, 2, 4, 6,                &
                8, 10, 12, 8, 9, 8, 9, 10, 11, 12, 13, 12, 13, 9, 11, 13,      &
                1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14 /)

   CALL QP_initialize( solver, data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
   p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
   CALL QP_solve( p, data, control, info, C_stat, B_stat )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ': optimal objective value = ',                        &
     &                F6.1, ' status = ', I0, ' solver is ', A  )" )           &
         2, info%obj, info%status, TRIM( solver )
   ELSE
     WRITE( 6, "( I2, ': QP_solve exit status = ', I0, ' solver is ', A )" )   &
         2, info%status, TRIM( solver )
   END IF
   CALL QP_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%A%val, p%A%row, p%A%col )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C, B_stat, C_stat )
   DEALLOCATE( p%H%ptr, p%A%ptr )

!  Third problem

   n = 14 ; m = 17 ; h_ne = 14 ; a_ne = 46
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( p%H%ptr( n + 1 ), p%A%ptr( m + 1 ) )
   ALLOCATE( p%H%val( h_ne ), p%H%row( h_ne ), p%H%col( h_ne ) )
   ALLOCATE( p%A%val( a_ne ), p%A%row( a_ne ), p%A%col( a_ne ) )
   ALLOCATE( B_stat( n ), C_stat( m ) )
   p%new_problem_structure = .TRUE.
   IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
   CALL SMT_put( p%H%type, 'COORDINATE', smt_stat )
   IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
   CALL SMT_put( p%A%type, 'COORDINATE', smt_stat )
   p%n = n ; p%m = m ; p%H%ne = h_ne ; p%A%ne = a_ne
   p%f = 1.0_rp_
   p%G = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_, 0.0_rp_, 2.0_rp_, 0.0_rp_, 2.0_rp_,     &
            0.0_rp_, 2.0_rp_, 0.0_rp_, 0.0_rp_, 2.0_rp_, 0.0_rp_, 2.0_rp_ /)
   p%C_l = (/ 4.0_rp_, 2.0_rp_, 6.0_rp_, - infty, - infty,                     &
              4.0_rp_, 2.0_rp_, 6.0_rp_, - infty, - infty,                     &
              - 10.0_rp_, - 10.0_rp_, - 10.0_rp_, - 10.0_rp_,                  &
              - 10.0_rp_, - 10.0_rp_, - 10.0_rp_ /)
   p%C_u = (/ 4.0_rp_, infty, 10.0_rp_, 2.0_rp_, infty,                        &
              4.0_rp_, infty, 10.0_rp_, 2.0_rp_, infty,                        &
              10.0_rp_, 10.0_rp_, 10.0_rp_, 10.0_rp_,                          &
              10.0_rp_, 10.0_rp_, 10.0_rp_ /)
   p%X_l = (/ 1.0_rp_, 0.0_rp_, 1.0_rp_, 2.0_rp_, - infty, - infty, - infty,   &
              1.0_rp_, 0.0_rp_, 1.0_rp_, 2.0_rp_, - infty, - infty, - infty /)
   p%X_u = (/ 1.0_rp_, infty, infty, 3.0_rp_, 4.0_rp_, 0.0_rp_, infty,         &
              1.0_rp_, infty, infty, 3.0_rp_, 4.0_rp_, 0.0_rp_, infty /)
   p%H%val = (/ 1.0_rp_, 1.0_rp_, 2.0_rp_, 2.0_rp_, 3.0_rp_, 3.0_rp_,          &
                4.0_rp_, 4.0_rp_, 5.0_rp_, 5.0_rp_, 6.0_rp_, 6.0_rp_,          &
                7.0_rp_, 7.0_rp_ /)
   p%H%row = (/ 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14 /)
   p%H%col = (/ 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14 /)
   p%A%val = (/ 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                   &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,          &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                   &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                   &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,          &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                   &
                1.0_rp_, - 1.0_rp_, 1.0_rp_, - 1.0_rp_, 1.0_rp_, - 1.0_rp_,    &
                1.0_rp_, - 1.0_rp_, 1.0_rp_, - 1.0_rp_, 1.0_rp_, - 1.0_rp_,    &
                1.0_rp_, - 1.0_rp_ /)
   p%A%row = (/ 1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 5, 5, 5,                &
                6, 6, 6, 7, 7, 8, 8, 8, 8, 8, 8, 9, 9, 10, 10, 10,             &
                11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16, 17, 17 /)
   p%A%col = (/ 1, 3, 5, 1, 2, 1, 2, 3, 4, 5, 6, 5, 6, 2, 4, 6,                &
                8, 10, 12, 8, 9, 8, 9, 10, 11, 12, 13, 12, 13, 9, 11, 13,      &
                1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14 /)

   CALL QP_initialize( solver, data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
   p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
   B_stat = 0 ; C_stat = 0
   B_stat( 2 ) = - 1 ; B_stat( 9 ) = - 1
   C_stat( 8 ) = - 1 ; C_stat( 9 ) = - 1
!  C_stat( 10 ) = 1 ; C_stat( 11 ) = 1
!  C_stat( 12 ) = 1 ; C_stat( 13 ) = 1
!  C_stat( 14 ) = 1 ; C_stat( 15 ) = 1
!  C_stat( 16 ) = 1 ; C_stat( 17 ) = 1
   CALL QP_solve( p, data, control, info, C_stat, B_stat )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ': optimal objective value = ',                        &
     &                F6.1, ' status = ', I0, ' solver is ', A  )" )           &
         3, info%obj, info%status, TRIM( solver )
   ELSE
     WRITE( 6, "( I2, ': QP_solve exit status = ', I0, ' solver is ', A )" )   &
         3, info%status, TRIM( solver )
   END IF
   CALL QP_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col )
   DEALLOCATE( p%A%val, p%A%row, p%A%col )
   DEALLOCATE( p%A%type, p%H%type )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C, B_stat, C_stat )
   DEALLOCATE( p%H%ptr, p%A%ptr )

!  Fourth and Fifth problems

   n = 14 ; m = 10 ; h_ne = 14 ; a_ne = 32
   ALLOCATE( p%G( n ), p%X_l( n ), p%X_u( n ) )
   ALLOCATE( p%C( m ), p%C_l( m ), p%C_u( m ) )
   ALLOCATE( p%X( n ), p%Y( m ), p%Z( n ) )
   ALLOCATE( p%H%ptr( n + 1 ), p%A%ptr( m + 1 ) )
   ALLOCATE( p%H%val( h_ne ), p%H%row( h_ne ), p%H%col( h_ne ) )
   ALLOCATE( p%A%val( a_ne ), p%A%row( a_ne ), p%A%col( a_ne ) )
   ALLOCATE( B_stat( n ), C_stat( m ) )
   p%new_problem_structure = .TRUE.
   IF ( ALLOCATED( p%H%type ) ) DEALLOCATE( p%H%type )
   CALL SMT_put( p%H%type, 'COORDINATE', smt_stat )
   IF ( ALLOCATED( p%A%type ) ) DEALLOCATE( p%A%type )
   CALL SMT_put( p%A%type, 'COORDINATE', smt_stat )
   p%n = n ; p%m = m ; p%H%ne = h_ne ; p%A%ne = a_ne
   p%f = 1.0_rp_
   p%G = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_, 0.0_rp_, 2.0_rp_, 0.0_rp_, 2.0_rp_,     &
            0.0_rp_, 2.0_rp_, 0.0_rp_, 0.0_rp_, 2.0_rp_, 0.0_rp_, 2.0_rp_ /)
   p%X_l = (/ - infty, - infty, - infty, - infty, - infty, - infty, - infty,   &
              - infty, - infty, - infty, - infty, - infty, - infty, - infty  /)
   p%X_u = - p%X_l
   p%H%val = (/ 1.0_rp_, 1.0_rp_, 2.0_rp_, 2.0_rp_, 3.0_rp_, 3.0_rp_,          &
                4.0_rp_, 4.0_rp_, 5.0_rp_, 5.0_rp_, 6.0_rp_, 6.0_rp_,          &
                7.0_rp_, 7.0_rp_ /)
   p%H%row = (/ 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14 /)
   p%H%col = (/ 1, 8, 2, 9, 3, 10, 4, 11, 5, 12, 6, 13, 7, 14 /)
   p%A%val = (/ 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                   &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,          &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                   &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,                   &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_,          &
                1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
   p%A%row = (/ 1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 5, 5, 5,                &
                6, 6, 6, 7, 7, 8, 8, 8, 8, 8, 8, 9, 9, 10, 10, 10  /)
   p%A%col = (/ 1, 3, 5, 1, 2, 1, 2, 3, 4, 5, 6, 5, 6, 2, 4, 6,                &
                8, 10, 12, 8, 9, 8, 9, 10, 11, 12, 13, 12, 13, 9, 11, 13 /)
   p%C_l = 0.0_rp_
   DO i = 1, p%A%ne
     p%C_l( p%A%row( i ) ) = p%C_l( p%A%row( i ) ) + p%A%val( i )
   END DO
   p%C_u = p%C_l

   CALL QP_initialize( solver, data, control, info )
   CALL WHICH_sls( control )
   control%infinity = infty
   p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
   B_stat = 0 ; C_stat = 0
   B_stat( 2 ) = - 1 ; B_stat( 9 ) = - 1
   C_stat( 8 ) = - 1 ; C_stat( 9 ) = - 1
   CALL QP_solve( p, data, control, info, C_stat, B_stat )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ': optimal objective value = ',                        &
     &              F6.1, ' status = ', I0, ' solver is ', A )" )              &
         4, info%obj, info%status, TRIM( solver )
   ELSE
     WRITE( 6, "( I2, ': QP_solve exit status = ', I0, ' solver is ', A )" )   &
       4, info%status, TRIM( solver )
   END IF

!  control%out = 6 ; control%print_level = 1
!  control%EQP_control%print_level = 2

   p%X_l( 1 ) = 1.0_rp_ ; p%X_u( 1 ) =  p%X_l( 1 )
   p%X = 0.0_rp_ ; p%Y = 0.0_rp_ ; p%Z = 0.0_rp_
   B_stat = 0 ; C_stat = 0
   B_stat( 2 ) = - 1 ; B_stat( 9 ) = - 1
   C_stat( 8 ) = - 1 ; C_stat( 9 ) = - 1
   CALL QP_solve( p, data, control, info, C_stat, B_stat )
   IF ( info%status == 0 ) THEN
       WRITE( 6, "( I2, ': optimal objective value = ',                        &
     &              F6.1, ' status = ', I0, ' solver is ', A )" )              &
         5, info%obj, info%status, TRIM( solver )
   ELSE
     WRITE( 6, "( I2, ': QP_solve exit status = ', I0, ' solver is ', A  ) " ) &
         5, info%status, TRIM( solver )
   END IF

   CALL QP_terminate( data, control, info )
   DEALLOCATE( p%H%val, p%H%row, p%H%col, p%H%ptr, p%H%type )
   DEALLOCATE( p%A%val, p%A%row, p%A%col, p%A%ptr, p%A%type )
   DEALLOCATE( p%G, p%X_l, p%X_u, p%C_l, p%C_u )
   DEALLOCATE( p%X, p%Y, p%Z, p%C, B_stat, C_stat )
!  DEALLOCATE( p%Y_l, p%Y_u, p%Z_l, p%Z_u, p%X_status, p%C_status )

!  check that the solver may be named in any case, and with a string longer
!  than 20 characters, and that the iteration count is reported

   CALL NAME_TESTS( )

!  check the choice made by the default solver

   CALL DEFAULT_TESTS( )

!  check the treatment of the gradient, and that the problem is returned
!  unchanged when an external solver fails after scaling

   CALL GRADIENT_TESTS( )

!  check that an unknown solver is rejected when QP is initialized

   CALL QP_initialize( 'unknown', data, control, info )
   IF ( info%status /= GALAHAD_error_unknown_solver ) THEN
     WRITE( 6, "( ' FAILED: QP_initialize with an unknown solver gives',       &
    &  ' status ', I0 )" ) info%status
     STOP 1
   END IF
   CALL QP_terminate( data, control, info )
   WRITE( 6, "( /, ' tests completed' )" )

   CONTAINS

!-*-*-*-*-*-*-*-   N A M E _ T E S T S   S U B R O U T I N E   -*-*-*-*-*-*-*-

     SUBROUTINE NAME_TESTS( )

!  Solve a small QP with each of the GALAHAD solvers, named in mixed case and
!  passed as a string of length 30. Each solve must succeed, report a
!  positive iteration count, and give the same objective value. A solver is
!  skipped if it reports that the requested linear solver, or an option it
!  needs, is unavailable (as happens for some linear solvers, e.g. PaStiX)

!  Local variables

     INTEGER ( KIND = ip_ ), PARAMETER :: n = 3, m = 2
     INTEGER ( KIND = ip_ ) :: k, s, failures, sub_status
     LOGICAL :: have_ref
     INTEGER ( KIND = ip_ ), DIMENSION( m ) :: C_stat_n
     INTEGER ( KIND = ip_ ), DIMENSION( n ) :: B_stat_n
     REAL ( KIND = rp_ ) :: obj_ref
     CHARACTER ( LEN = 30 ) :: name
     CHARACTER ( LEN = 4 ), DIMENSION( 6 ), PARAMETER ::                       &
       names = (/ 'QPA ', 'Qpb ', 'qpc ', 'CQP ', 'Dqp ', 'cdQP' /)
     TYPE ( QPT_problem_type ) :: pn
     TYPE ( QP_data_type ), SAVE :: data_n
     TYPE ( QP_control_type ), SAVE :: control_n
     TYPE ( QP_inform_type ), SAVE :: inform_n

     WRITE( 6, "( /, ' solver name tests', / )" )
     failures = 0 ; obj_ref = 0.0_rp_ ; have_ref = .FALSE.
     pn%n = n ; pn%m = m ; pn%f = 1.0_rp_
     ALLOCATE( pn%G( n ), pn%X_l( n ), pn%X_u( n ), pn%C( m ), pn%C_l( m ),    &
               pn%C_u( m ), pn%X( n ), pn%Y( m ), pn%Z( n ) )
     pn%G = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_ /)
     pn%C_l = (/ 1.0_rp_, 2.0_rp_ /) ; pn%C_u = (/ 2.0_rp_, 2.0_rp_ /)
     pn%X_l = (/ - 1.0_rp_, - infty, - infty /)
     pn%X_u = (/ 1.0_rp_, infty, 2.0_rp_ /)
     CALL SMT_put( pn%H%type, 'COORDINATE', s )
     ALLOCATE( pn%H%val( 4 ), pn%H%row( 4 ), pn%H%col( 4 ) )
     pn%H%ne = 4 ; pn%H%row = (/ 1, 2, 3, 3 /) ; pn%H%col = (/ 1, 2, 2, 3 /)
     pn%H%val = (/ 1.0_rp_, 2.0_rp_, 1.0_rp_, 3.0_rp_ /)
     CALL SMT_put( pn%A%type, 'COORDINATE', s )
     ALLOCATE( pn%A%val( 4 ), pn%A%row( 4 ), pn%A%col( 4 ) )
     pn%A%ne = 4 ; pn%A%row = (/ 1, 1, 2, 2 /) ; pn%A%col = (/ 1, 2, 2, 3 /)
     pn%A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)
     DO k = 1, 6
       name = names( k )
       pn%new_problem_structure = .TRUE.
       pn%X = 0.0_rp_ ; pn%Y = 0.0_rp_ ; pn%Z = 0.0_rp_
       CALL QP_initialize( name, data_n, control_n, inform_n )
       CALL WHICH_sls( control_n )
       control_n%infinity = infty
       CALL QP_solve( pn, data_n, control_n, inform_n, C_stat_n, B_stat_n )

!  the status returned by the solver itself

       SELECT CASE ( k )
       CASE ( 1 )
         sub_status = inform_n%QPA_inform%status
       CASE ( 2 )
         sub_status = inform_n%QPB_inform%status
       CASE ( 3 )
         sub_status = inform_n%QPC_inform%status
       CASE ( 4 )
         sub_status = inform_n%CQP_inform%status
       CASE ( 5 )
         sub_status = inform_n%DQP_inform%status
       CASE DEFAULT
         sub_status = inform_n%CDQP_inform%status
       END SELECT
       IF ( inform_n%status /= 0 .AND.                                         &
            ( sub_status == GALAHAD_error_unknown_solver .OR.                  &
              sub_status == GALAHAD_unavailable_option ) ) THEN
         WRITE( 6, "( ' solver ', A, ': status = ', I0, ' skipped' )" )        &
           TRIM( name ), sub_status
         CALL QP_terminate( data_n, control_n, inform_n )
         CYCLE
       END IF
       IF ( .NOT. have_ref .AND. inform_n%status == 0 ) THEN
         obj_ref = inform_n%obj ; have_ref = .TRUE.
       END IF
       IF ( inform_n%status /= 0 .OR. inform_n%iter <= 0 .OR.                  &
            ABS( inform_n%obj - obj_ref ) >                                    &
              EPSILON( 1.0_rp_ ) ** 0.25 * MAX( 1.0_rp_, ABS( obj_ref ) ) ) THEN
         WRITE( 6, "( ' solver ', A, ': status = ', I0, ' (', I0, '),',        &
        &             ' iter = ', I0, ', obj = ', ES12.4, ' FAILED' )" )       &
           TRIM( name ), inform_n%status, sub_status, inform_n%iter,           &
           inform_n%obj
         failures = failures + 1
       ELSE
         WRITE( 6, "( ' solver ', A, ': ', I0, ' iterations' )" )              &
           TRIM( name ), inform_n%iter
       END IF
       CALL QP_terminate( data_n, control_n, inform_n )
     END DO
     DEALLOCATE( pn%G, pn%X_l, pn%X_u, pn%C, pn%C_l, pn%C_u, pn%X, pn%Y,       &
                 pn%Z )
     DEALLOCATE( pn%H%val, pn%H%row, pn%H%col, pn%H%type )
     DEALLOCATE( pn%A%val, pn%A%row, pn%A%col, pn%A%type )
     IF ( failures > 0 ) STOP 1

!  End of subroutine NAME_TESTS

     END SUBROUTINE NAME_TESTS

!-*-*-*-*-*-*-   G R A D I E N T _ T E S T S   S U B R O U T I N E   -*-*-*-*-*-

     SUBROUTINE GRADIENT_TESTS( )

!  Solve a small QP with CQP, with the linear term g given explicitly
!  (%gradient_kind = 2), as zero (0) or as ones (1), with and without
!  scaling. When %gradient_kind is 0 or 1, %G is not allocated, and must
!  remain so, with %gradient_kind unchanged, on exit. Each solve must give
!  the objective value and a dual infeasibility, ||H x + g - A^T y - z||,
!  consistent with the solution of the same problem with %G given
!  explicitly. Finally, solve the problem with the external solver OSQP
!  after scaling. Whether or not OSQP is available, the problem data must
!  be returned unscaled

!  Local variables

     INTEGER ( KIND = ip_ ), PARAMETER :: n = 3, m = 2
     INTEGER ( KIND = ip_ ) :: gk, sc, s, failures
     REAL ( KIND = rp_ ) :: tol
     REAL ( KIND = rp_ ), DIMENSION( 0 : 2 ) :: obj_ref
     REAL ( KIND = rp_ ), DIMENSION( n ) :: X_l_ref, X_u_ref
     REAL ( KIND = rp_ ), DIMENSION( m ) :: C_l_ref, C_u_ref
     TYPE ( QPT_problem_type ) :: pg
     TYPE ( QP_data_type ), SAVE :: data_g
     TYPE ( QP_control_type ), SAVE :: control_g
     TYPE ( QP_inform_type ), SAVE :: inform_g

     WRITE( 6, "( /, ' gradient tests', / )" )
     failures = 0 ; tol = EPSILON( 1.0_rp_ ) ** 0.25
     pg%n = n ; pg%m = m ; pg%f = 1.0_rp_
     ALLOCATE( pg%X_l( n ), pg%X_u( n ), pg%C( m ), pg%C_l( m ), pg%C_u( m ),  &
               pg%X( n ), pg%Y( m ), pg%Z( n ) )
     pg%C_l = (/ 1.0_rp_, 2.0_rp_ /) ; pg%C_u = (/ 2.0_rp_, 2.0_rp_ /)
     pg%X_l = (/ - 1.0_rp_, - infty, - infty /)
     pg%X_u = (/ 1.0_rp_, infty, 2.0_rp_ /)
     X_l_ref = pg%X_l ; X_u_ref = pg%X_u ; C_l_ref = pg%C_l ; C_u_ref = pg%C_u
     CALL SMT_put( pg%H%type, 'COORDINATE', s )
     ALLOCATE( pg%H%val( 4 ), pg%H%row( 4 ), pg%H%col( 4 ) )
     pg%H%ne = 4 ; pg%H%row = (/ 1, 2, 3, 3 /) ; pg%H%col = (/ 1, 2, 2, 3 /)
     pg%H%val = (/ 1.0_rp_, 2.0_rp_, 1.0_rp_, 3.0_rp_ /)
     CALL SMT_put( pg%A%type, 'COORDINATE', s )
     ALLOCATE( pg%A%val( 4 ), pg%A%row( 4 ), pg%A%col( 4 ) )
     pg%A%ne = 4 ; pg%A%row = (/ 1, 1, 2, 2 /) ; pg%A%col = (/ 1, 2, 2, 3 /)
     pg%A%val = (/ 2.0_rp_, 1.0_rp_, 1.0_rp_, 1.0_rp_ /)

!  reference objective values with g = 0, g = e and g = (0,2,0), given
!  explicitly and without scaling, followed by the same problems with
!  g = 0 and e given implicitly, with and without scaling

     DO sc = 0, 7, 7
       DO gk = 0, 2
         IF ( sc == 7 .AND. gk == 2 ) CYCLE
         IF ( sc == 0 .OR. gk == 2 ) THEN
           pg%gradient_kind = 2 ; ALLOCATE( pg%G( n ) )
           SELECT CASE ( gk )
           CASE ( 0 )
             pg%G = 0.0_rp_
           CASE ( 1 )
             pg%G = 1.0_rp_
           CASE DEFAULT
             pg%G = (/ 0.0_rp_, 2.0_rp_, 0.0_rp_ /)
           END SELECT
         ELSE
           pg%gradient_kind = gk
         END IF
         pg%new_problem_structure = .TRUE.
         pg%X = 0.0_rp_ ; pg%Y = 0.0_rp_ ; pg%Z = 0.0_rp_
         CALL QP_initialize( 'cqp', data_g, control_g, inform_g )
         CALL WHICH_sls( control_g )
         control_g%infinity = infty ; control_g%scale = sc
         CALL QP_solve( pg, data_g, control_g, inform_g )
         IF ( inform_g%status /= 0 .AND.                                       &
              ( inform_g%CQP_inform%status == GALAHAD_error_unknown_solver     &
                .OR. inform_g%CQP_inform%status ==                             &
                  GALAHAD_unavailable_option ) ) THEN
           WRITE( 6, "( ' gradient tests skipped, status = ', I0 )" )          &
             inform_g%CQP_inform%status
           CALL QP_terminate( data_g, control_g, inform_g )
           IF ( ALLOCATED( pg%G ) ) DEALLOCATE( pg%G )
           GO TO 10
         END IF
         IF ( pg%gradient_kind == 2 ) THEN
           DEALLOCATE( pg%G )
           IF ( sc == 0 ) obj_ref( gk ) = inform_g%obj
         ELSE IF ( pg%gradient_kind /= gk .OR. ALLOCATED( pg%G ) ) THEN
           WRITE( 6, "( ' gradient_kind ', I0, ' scale ', I0, ': on exit',     &
          &  ' gradient_kind = ', I0, ', G allocated = ', L1, ' FAILED' )" )   &
             gk, sc, pg%gradient_kind, ALLOCATED( pg%G )
           failures = failures + 1
         END IF
         IF ( inform_g%status /= 0 .OR. inform_g%dual_infeasibility > tol .OR. &
              ABS( inform_g%obj - obj_ref( gk ) ) >                            &
                tol * MAX( 1.0_rp_, ABS( obj_ref( gk ) ) ) ) THEN
           WRITE( 6, "( ' gradient_kind ', I0, ' scale ', I0, ': status = ',   &
          &  I0, ', obj = ', ES12.4, ', dual infeasibility = ', ES12.4,        &
          &  ' FAILED' )" ) gk, sc, inform_g%status, inform_g%obj,             &
             inform_g%dual_infeasibility
           failures = failures + 1
         ELSE
           WRITE( 6, "( ' gradient_kind ', I0, ' scale ', I0, ': OK' )" ) gk, sc
         END IF
         CALL QP_terminate( data_g, control_g, inform_g )
       END DO
     END DO

!  a failure of (or the absence of) an external solver after scaling must
!  leave the problem data unscaled

  10 CONTINUE
     pg%gradient_kind = 0
     pg%new_problem_structure = .TRUE.
     pg%X = 0.0_rp_ ; pg%Y = 0.0_rp_ ; pg%Z = 0.0_rp_
     CALL QP_initialize( 'osqp', data_g, control_g, inform_g )
     control_g%infinity = infty ; control_g%scale = 7
     CALL QP_solve( pg, data_g, control_g, inform_g )
!  (the finite bounds are all of order one, and are restored to within
!  rounding)

     IF ( ABS( pg%X_l( 1 ) - X_l_ref( 1 ) ) > tol .OR.                         &
          ABS( pg%X_u( 3 ) - X_u_ref( 3 ) ) > tol .OR.                         &
          MAXVAL( ABS( pg%C_l - C_l_ref ) ) > tol .OR.                         &
          MAXVAL( ABS( pg%C_u - C_u_ref ) ) > tol .OR.                         &
          pg%gradient_kind /= 0 .OR. ALLOCATED( pg%G ) ) THEN
       WRITE( 6, "( ' OSQP after scaling: status = ', I0, ', problem data',    &
      &  ' altered FAILED' )" ) inform_g%status
       failures = failures + 1
     ELSE
       WRITE( 6, "( ' OSQP after scaling: status = ', I0, ', problem data',    &
      &  ' unaltered' )" ) inform_g%status
     END IF
     CALL QP_terminate( data_g, control_g, inform_g )
     DEALLOCATE( pg%X_l, pg%X_u, pg%C, pg%C_l, pg%C_u, pg%X, pg%Y, pg%Z )
     DEALLOCATE( pg%H%val, pg%H%row, pg%H%col, pg%H%type )
     DEALLOCATE( pg%A%val, pg%A%row, pg%A%col, pg%A%type )
     IF ( failures > 0 ) STOP 1

!  End of subroutine GRADIENT_TESTS

     END SUBROUTINE GRADIENT_TESTS

!-*-*-*-*-*-*-   D E F A U L T _ T E S T S   S U B R O U T I N E   -*-*-*-*-*-

     SUBROUTINE DEFAULT_TESTS( )

!  Check that the solver 'default' (or an empty name) uses CQP when the
!  problem is known to be convex, either because control%convex is true or
!  because of the structure of its Hessian, and QPB otherwise. The solver
!  used is identified by its iteration count; that of the other remains at
!  its initial value of -1

!  Local variables

     INTEGER ( KIND = ip_ ), PARAMETER :: n = 2, m = 1, ntests = 7
     INTEGER ( KIND = ip_ ) :: k, s, failures, sub_status
     LOGICAL :: cqp_expected, cqp_used
     INTEGER ( KIND = ip_ ), DIMENSION( m ) :: C_stat_n
     INTEGER ( KIND = ip_ ), DIMENSION( n ) :: B_stat_n
     CHARACTER ( LEN = 10 ) :: name
     TYPE ( QPT_problem_type ) :: pn
     TYPE ( QP_data_type ), SAVE :: data_n
     TYPE ( QP_control_type ), SAVE :: control_n
     TYPE ( QP_inform_type ), SAVE :: inform_n

     WRITE( 6, "( /, ' default solver tests', / )" )
     failures = 0
     pn%n = n ; pn%m = m ; pn%f = 0.0_rp_
     ALLOCATE( pn%G( n ), pn%X_l( n ), pn%X_u( n ), pn%C( m ), pn%C_l( m ),    &
               pn%C_u( m ), pn%X( n ), pn%Y( m ), pn%Z( n ) )
     pn%G = (/ 0.1_rp_, 0.0_rp_ /)
     pn%C_l = (/ - infty /) ; pn%C_u = (/ 1.5_rp_ /)
     pn%X_l = (/ - 1.0_rp_, - 1.0_rp_ /) ; pn%X_u = (/ 1.0_rp_, 1.0_rp_ /)
     CALL SMT_put( pn%A%type, 'COORDINATE', s )
     ALLOCATE( pn%A%val( 2 ), pn%A%row( 2 ), pn%A%col( 2 ) )
     pn%A%ne = 2 ; pn%A%row = (/ 1, 1 /) ; pn%A%col = (/ 1, 2 /)
     pn%A%val = (/ 1.0_rp_, 1.0_rp_ /)
     DO k = 1, ntests
       pn%new_problem_structure = .TRUE.
       pn%X = 0.0_rp_ ; pn%Y = 0.0_rp_ ; pn%Z = 0.0_rp_
       name = 'default'
       IF ( k == 3 ) name = ''
       IF ( k == 4 ) name = 'DeFault'
       CALL QP_initialize( name, data_n, control_n, inform_n )
       CALL WHICH_sls( control_n )
       control_n%infinity = infty

!  the Hessian is general and indefinite, and convex is false (QPB), or a
!  convex general Hessian with convex true (CQP) or false (QPB), or a zero
!  (CQP), nonnegative diagonal (CQP), indefinite diagonal (QPB) or
!  scaled-identity (CQP) Hessian

       SELECT CASE ( k )
       CASE ( 1, 2, 7 )
         CALL SMT_put( pn%H%type, 'COORDINATE', s )
         ALLOCATE( pn%H%val( 3 ), pn%H%row( 3 ), pn%H%col( 3 ) )
         pn%H%ne = 3 ; pn%H%row = (/ 1, 2, 2 /) ; pn%H%col = (/ 1, 1, 2 /)
         IF ( k == 1 ) THEN
           pn%H%val = (/ - 1.0_rp_, 0.5_rp_, 1.0_rp_ /)
           cqp_expected = .FALSE.
         ELSE
           pn%H%val = (/ 1.0_rp_, 0.5_rp_, 1.0_rp_ /)
           control_n%convex = k == 2
           cqp_expected = k == 2
         END IF
       CASE ( 3 )
         CALL SMT_put( pn%H%type, 'ZERO', s )
         ALLOCATE( pn%H%val( 0 ), pn%H%row( 0 ), pn%H%col( 0 ) )
         cqp_expected = .TRUE.
       CASE ( 4, 5 )
         CALL SMT_put( pn%H%type, 'DIAGONAL', s )
         ALLOCATE( pn%H%val( n ), pn%H%row( 0 ), pn%H%col( 0 ) )
         IF ( k == 4 ) THEN
           pn%H%val = (/ 1.0_rp_, 2.0_rp_ /)
         ELSE
           pn%H%val = (/ - 1.0_rp_, 2.0_rp_ /)
         END IF
         cqp_expected = k == 4
       CASE ( 6 )
         CALL SMT_put( pn%H%type, 'SCALED_IDENTITY', s )
         ALLOCATE( pn%H%val( 1 ), pn%H%row( 0 ), pn%H%col( 0 ) )
         pn%H%val = (/ 2.0_rp_ /)
         cqp_expected = .TRUE.
       END SELECT

       CALL QP_solve( pn, data_n, control_n, inform_n, C_stat_n, B_stat_n )
       cqp_used = inform_n%CQP_inform%iter >= 0

!  a solver that stops because the linear solver is unavailable does so
!  before its first iteration, so check the status of both

       IF ( SKIP_status( inform_n%CQP_inform%status ) ) THEN
         sub_status = inform_n%CQP_inform%status
       ELSE
         sub_status = inform_n%QPB_inform%status
       END IF
       IF ( inform_n%status /= 0 .AND. SKIP_status( sub_status ) ) THEN
         WRITE( 6, "( ' test ', I0, ': status = ', I0, ' skipped' )" )         &
           k, sub_status
       ELSE IF ( inform_n%status /= 0 .OR.                                     &
                 ( cqp_used .EQV. inform_n%QPB_inform%iter >= 0 ) .OR.         &
                 ( cqp_used .NEQV. cqp_expected ) ) THEN
         WRITE( 6, "( ' test ', I0, ': status = ', I0, ', CQP iter = ', I0,    &
        &  ', QPB iter = ', I0, ' FAILED' )" ) k, inform_n%status,             &
           inform_n%CQP_inform%iter, inform_n%QPB_inform%iter
         failures = failures + 1
       ELSE IF ( cqp_used ) THEN
         WRITE( 6, "( ' test ', I0, ': CQP used, obj = ', F0.4 )" )            &
           k, inform_n%obj
       ELSE
         WRITE( 6, "( ' test ', I0, ': QPB used, obj = ', F0.4 )" )            &
           k, inform_n%obj
       END IF
       CALL QP_terminate( data_n, control_n, inform_n )
       DEALLOCATE( pn%H%val, pn%H%row, pn%H%col, pn%H%type )
     END DO
     DEALLOCATE( pn%G, pn%X_l, pn%X_u, pn%C, pn%C_l, pn%C_u, pn%X, pn%Y,       &
                 pn%Z )
     DEALLOCATE( pn%A%val, pn%A%row, pn%A%col, pn%A%type )
     IF ( failures > 0 ) STOP 1

!  End of subroutine DEFAULT_TESTS

     END SUBROUTINE DEFAULT_TESTS

!-*-*-*-*-*-*-*-*-   S K I P _ s t a t u s   F U N C T I O N   -*-*-*-*-*-*-*-*-

     LOGICAL FUNCTION SKIP_status( status )

!  is status one that means the requested linear solver, or an option it
!  needs, is unavailable?

!  Dummy arguments

     INTEGER ( KIND = ip_ ), INTENT( IN ) :: status

     SKIP_status = status == GALAHAD_error_unknown_solver .OR.                 &
                   status == GALAHAD_unavailable_option

!  End of function SKIP_status

     END FUNCTION SKIP_status

     SUBROUTINE WHICH_sls( control )
     TYPE ( QP_control_type ) :: control
#include "galahad_sls_defaults.h"
!symmetric_linear_solver = 'ma86 '
!definite_linear_solver = 'ma86 '
     control%QPA_control%symmetric_linear_solver = symmetric_linear_solver
     control%QPB_control%FDC_control%use_sls = use_sls
     control%QPB_control%FDC_control%symmetric_linear_solver                   &
       = symmetric_linear_solver
     control%QPB_control%SBLS_control%symmetric_linear_solver                  &
       = symmetric_linear_solver
     control%QPB_control%SBLS_control%definite_linear_solver                   &
       = definite_linear_solver
     control%QPB_control%LSQP_control%FDC_control%use_sls = use_sls
     control%QPB_control%LSQP_control%FDC_control%symmetric_linear_solver      &
       = symmetric_linear_solver
     control%QPB_control%LSQP_control%SBLS_control%symmetric_linear_solver     &
       = symmetric_linear_solver
     control%QPB_control%LSQP_control%SBLS_control%definite_linear_solver      &
       = definite_linear_solver
     control%QPC_control%FDC_control%use_sls = use_sls
     control%QPC_control%FDC_control%symmetric_linear_solver                   &
       = symmetric_linear_solver
     control%QPC_control%QPA_control%symmetric_linear_solver                   &
       = symmetric_linear_solver
     control%QPC_control%QPB_control%FDC_control%use_sls = use_sls
     control%QPC_control%QPB_control%FDC_control%symmetric_linear_solver       &
       = symmetric_linear_solver
     control%QPC_control%QPB_control%SBLS_control%symmetric_linear_solver      &
       = symmetric_linear_solver
     control%QPC_control%QPB_control%SBLS_control%definite_linear_solver       &
       = definite_linear_solver
     control%QPC_control%QPB_control%LSQP_control%FDC_control%use_sls = use_sls
     control%QPC_control%QPB_control%LSQP_control                              &
       &%FDC_control%symmetric_linear_solver = symmetric_linear_solver
     control%QPC_control%QPB_control%LSQP_control                              &
       &%SBLS_control%symmetric_linear_solver = symmetric_linear_solver
     control%QPC_control%QPB_control%LSQP_control                              &
       &%SBLS_control%definite_linear_solver = definite_linear_solver
     control%QPC_control%CQP_control%FDC_control%use_sls = use_sls
     control%QPC_control%CQP_control%FDC_control%symmetric_linear_solver       &
       = symmetric_linear_solver
     control%QPC_control%CQP_control%SBLS_control%symmetric_linear_solver      &
       = symmetric_linear_solver
     control%QPC_control%CQP_control%SBLS_control%definite_linear_solver       &
       = definite_linear_solver
     control%QPC_control%EQP_control%FDC_control%use_sls = use_sls
     control%QPC_control%EQP_control%FDC_control%symmetric_linear_solver       &
       = symmetric_linear_solver
     control%QPC_control%EQP_control%SBLS_control%symmetric_linear_solver      &
       = symmetric_linear_solver
     control%QPC_control%EQP_control%SBLS_control%definite_linear_solver       &
       = definite_linear_solver
     control%QPC_control%CRO_control%SBLS_control%symmetric_linear_solver      &
       = symmetric_linear_solver
     control%QPC_control%CRO_control%SBLS_control%definite_linear_solver       &
        = definite_linear_solver
     control%CQP_control%FDC_control%use_sls = use_sls
     control%CQP_control%FDC_control%symmetric_linear_solver                   &
       = symmetric_linear_solver
     control%CQP_control%SBLS_control%symmetric_linear_solver                  &
       = symmetric_linear_solver
     control%CQP_control%SBLS_control%definite_linear_solver                   &
       = definite_linear_solver
     control%DQP_control%FDC_control%symmetric_linear_solver                   &
       = symmetric_linear_solver
     control%DQP_control%symmetric_linear_solver = symmetric_linear_solver
     control%DQP_control%definite_linear_solver = definite_linear_solver
     control%CDQP_control%FDC_control%use_sls = use_sls
     control%CDQP_control%FDC_control%symmetric_linear_solver                  &
       = symmetric_linear_solver
     control%CDQP_control%CQP_control%FDC_control%use_sls = use_sls
     control%CDQP_control%CQP_control%FDC_control%symmetric_linear_solver      &
       = symmetric_linear_solver
     control%CDQP_control%CQP_control%SBLS_control%symmetric_linear_solver     &
       = symmetric_linear_solver
     control%CDQP_control%CQP_control%SBLS_control%definite_linear_solver      &
        = definite_linear_solver
     control%CDQP_control%DQP_control%FDC_control%use_sls = use_sls
     control%CDQP_control%DQP_control%FDC_control%symmetric_linear_solver      &
       = symmetric_linear_solver
     control%CDQP_control%DQP_control%symmetric_linear_solver                  &
       = symmetric_linear_solver
     control%CDQP_control%DQP_control%definite_linear_solver                   &
       = definite_linear_solver
     control%CDQP_control%CRO_control%SBLS_control%symmetric_linear_solver     &
       = symmetric_linear_solver
     control%CDQP_control%CRO_control%SBLS_control%definite_linear_solver      &
        = definite_linear_solver
     END SUBROUTINE WHICH_sls
   END PROGRAM GALAHAD_QP_TESTS
