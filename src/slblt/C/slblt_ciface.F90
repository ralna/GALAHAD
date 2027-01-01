! THIS VERSION: GALAHAD 5.6 - 2027-01-01 AT 12:57 GMT.
! SPDX-License-Identifier: BSD-3-Clause

#include "galahad_modules.h"
#include "galahad_cfunctions.h"

!-*-*-*-*-*-*-*-  G A L A H A D _ S L B L T   C   I N T E R F A C E  -*-*-*-*-*-

!  Copyright reserved, Gould/Orban/Toint, for GALAHAD productions
!  Principal authors: Jaroslav Fowkes & Nick Gould

!  History -
!    originally released GALAHAD Version 3.4. January 3rd 2022

!  For full documentation, see
!   http://galahad.rl.ac.uk/galahad-www/specs.html

!  C interface module to GALAHAD_SLBLT types and interfaces

  MODULE GALAHAD_SLBLT_precision_ciface
    USE GALAHAD_KINDS_precision
    USE GALAHAD_SLBLT_precision, ONLY : f_slblt_analyse => SLBLT_analyse,      &
                                        f_slblt_analyse_coord                  &
                                          => SLBLT_analyse_coord,              &
                                        f_slblt_factor => SLBLT_factor,        &
                                        f_slblt_solve => SLBLT_solve,          &
                                        f_slblt_free => SLBLT_free,            &
                                        f_slblt_enquire_posdef                 &
                                          => SLBLT_enquire_posdef,             &
                                        f_slblt_enquire_indef                  &
                                          => SLBLT_enquire_indef,              &
                                        f_slblt_alter => SLBLT_alter,          &
                                        f_slblt_control_type                   &
                                          => SLBLT_control_type,               &
                                        f_slblt_inform_type                    &
                                          => SLBLT_inform_type,                &
                                        f_slblt_akeep_type                     &
                                          => SLBLT_akeep_type,                 &
                                        f_slblt_fkeep_type                     &
                                          => SLBLT_fkeep_type,                 &
                                        f_slblt_full_data_type                 &
                                          => SLBLT_full_data_type,             &
                                        f_slblt_initialize                     &
                                          => SLBLT_initialize,                 &
                                        f_slblt_read_specfile                  &
                                          => SLBLT_read_specfile,              &
                                        f_slblt_analyse_matrix                 &
                                          => SLBLT_analyse_matrix,             &
                                        f_slblt_reset_control                  &
                                          => SLBLT_reset_control,              &
                                        f_slblt_factorize_matrix               &
                                          => SLBLT_factorize_matrix,           &
                                        f_slblt_solve_system                   &
                                          => SLBLT_solve_system,               &
                                        f_slblt_partial_solve                  &
                                          => SLBLT_partial_solve,              &
                                        f_slblt_information                    &
                                          => SLBLT_information,                &
                                        f_slblt_terminate => SLBLT_terminate
    USE GALAHAD_common_ciface
    USE GALAHAD_NODEND_precision_ciface, ONLY:                                 &
        nodend_inform_type, nodend_control_type,                               &
        copy_nodend_control_in => copy_control_in,                             &
        copy_nodend_control_out => copy_control_out,                           &
        copy_nodend_inform_in => copy_inform_in,                               &
        copy_nodend_inform_out => copy_inform_out

    IMPLICIT NONE

!-------------------------------------------------
!  D e r i v e d   t y p e   d e f i n i t i o n s
!-------------------------------------------------

    TYPE, BIND( C ) :: slblt_control_type
       INTEGER ( KIND = ipc_ ) :: array_base
       INTEGER ( KIND = ipc_ ) :: print_level
       INTEGER ( KIND = ipc_ ) :: out
       INTEGER ( KIND = ipc_ ) :: error
       INTEGER ( KIND = ipc_ ) :: warning
       INTEGER ( KIND = ipc_ ) :: ordering
       INTEGER ( KIND = ipc_ ) :: nemin
       LOGICAL ( KIND = C_BOOL ) :: ignore_numa
       REAL ( KIND = spc_ ) :: max_load_inbalance
       INTEGER ( KIND = ipc_ ) :: scaling
       INTEGER ( KIND = longc_ ) :: small_subtree_threshold
       INTEGER ( KIND = ipc_ ) :: block_size
       LOGICAL ( KIND = C_BOOL ) :: action
       LOGICAL ( KIND = C_BOOL ) :: posdef
       INTEGER ( KIND = ipc_ ) :: pivot_method
       INTEGER ( KIND = ipc_ ) :: panel_width
       INTEGER ( KIND = longc_ ) :: memory_release_threshold
       INTEGER ( KIND = ipc_ ) :: blas_threads
       REAL ( KIND = rpc_ ) :: absolute_pivot_tolerance
       REAL ( KIND = rpc_ ) :: relative_pivot_tolerance
       TYPE ( nodend_control_type ) :: nodend_control
       REAL ( KIND = rpc_ ) :: multiplier
!     type(auction_control) :: auction
       REAL ( KIND = spc_ ) :: min_loadbalance
!    character(len=:), allocatable :: rb_dump
       INTEGER ( KIND = ipc_ ) :: failed_pivot_method
    END TYPE slblt_control_type

    TYPE, BIND( C ) :: slblt_inform_type
       INTEGER ( KIND = ipc_ ) :: status
       INTEGER ( KIND = ipc_ ) :: matrix_dup
       INTEGER ( KIND = ipc_ ) :: matrix_missing_diag
       INTEGER ( KIND = ipc_ ) :: matrix_outrange
       INTEGER ( KIND = ipc_ ) :: matrix_rank
       INTEGER ( KIND = ipc_ ) :: maxdepth
       INTEGER ( KIND = ipc_ ) :: maxfront
       INTEGER ( KIND = ipc_ ) :: maxsupernode
       INTEGER ( KIND = ipc_ ) :: num_delay
       INTEGER ( KIND = longc_ ) :: num_factor
       INTEGER ( KIND = longc_ ) :: num_flops
       INTEGER ( KIND = ipc_ ) :: num_neg
       INTEGER ( KIND = ipc_ ) :: num_sup
       INTEGER ( KIND = ipc_ ) :: num_two
       INTEGER ( KIND = ipc_ ) :: alloc_status
       CHARACTER ( KIND = C_CHAR ), DIMENSION( 81 ) :: bad_alloc
!    type(auction_inform) :: auction
       TYPE ( nodend_inform_type ) :: nodend_inform
       INTEGER ( KIND = ipc_ ) :: not_first_pass
       INTEGER ( KIND = ipc_ ) :: not_second_pass
       INTEGER ( KIND = ipc_ ) :: nparts
       INTEGER ( KIND = longc_ ) :: flops
!      CHARACTER(C_CHAR) :: unused(76)
    END TYPE slblt_inform_type

!----------------------
!   P r o c e d u r e s
!----------------------

  CONTAINS

!  copy C options parameters to fortran

    SUBROUTINE copy_control_in( ccontrol, fcontrol, cindexed )
    TYPE ( slblt_control_type ), INTENT( IN ) :: ccontrol
    TYPE ( f_slblt_control_type ), INTENT( OUT ) :: fcontrol
    LOGICAL, INTENT( OUT ) :: cindexed

    cindexed = ccontrol%array_base == 0
    fcontrol%print_level = ccontrol%print_level
    fcontrol%out = ccontrol%out
    fcontrol%error = ccontrol%error
    fcontrol%warning = ccontrol%warning
    fcontrol%ordering = ccontrol%ordering
    fcontrol%nemin = ccontrol%nemin
    fcontrol%ignore_numa = ccontrol%ignore_numa
    fcontrol%max_load_inbalance = ccontrol%max_load_inbalance
    fcontrol%scaling = ccontrol%scaling
    fcontrol%small_subtree_threshold = ccontrol%small_subtree_threshold
    fcontrol%block_size = ccontrol%block_size
    fcontrol%action = ccontrol%action
    fcontrol%posdef = ccontrol%posdef
    fcontrol%pivot_method = ccontrol%pivot_method
    fcontrol%panel_width = ccontrol%panel_width
    fcontrol%memory_release_threshold = ccontrol%memory_release_threshold
    fcontrol%blas_threads = ccontrol%blas_threads
    fcontrol%absolute_pivot_tolerance = ccontrol%absolute_pivot_tolerance
    fcontrol%relative_pivot_tolerance = ccontrol%relative_pivot_tolerance
    CALL copy_nodend_control_in( ccontrol%nodend_control,                      &
                                 fcontrol%nodend_control )
    fcontrol%multiplier = ccontrol%multiplier
    fcontrol%min_loadbalance = REAL( ccontrol%min_loadbalance )
    fcontrol%failed_pivot_method = ccontrol%failed_pivot_method
    RETURN

    END SUBROUTINE copy_control_in

!  copy fortran control parameters to C

    SUBROUTINE copy_control_out( fcontrol, ccontrol, cindexed )
    TYPE ( f_slblt_control_type ), INTENT( IN ) :: fcontrol
    TYPE ( slblt_control_type ), INTENT( OUT ) :: ccontrol
    LOGICAL, INTENT( IN ) :: cindexed

    IF ( cindexed ) THEN
      ccontrol%array_base = 0
    ELSE
      ccontrol%array_base = 1
    END IF
    ccontrol%print_level = fcontrol%print_level
    ccontrol%out = fcontrol%out
    ccontrol%error = fcontrol%error
    ccontrol%warning = fcontrol%warning
    ccontrol%ordering = fcontrol%ordering
    ccontrol%nemin = fcontrol%nemin
    ccontrol%ignore_numa = fcontrol%ignore_numa
    ccontrol%max_load_inbalance = fcontrol%max_load_inbalance
    ccontrol%scaling = fcontrol%scaling
    ccontrol%small_subtree_threshold = fcontrol%small_subtree_threshold
    ccontrol%block_size = fcontrol%block_size
    ccontrol%action = fcontrol%action
    ccontrol%posdef = fcontrol%posdef
    ccontrol%pivot_method = fcontrol%pivot_method
    ccontrol%panel_width = fcontrol%panel_width
    ccontrol%memory_release_threshold = fcontrol%memory_release_threshold
    ccontrol%blas_threads = fcontrol%blas_threads
    ccontrol%absolute_pivot_tolerance = fcontrol%absolute_pivot_tolerance
    ccontrol%relative_pivot_tolerance = fcontrol%relative_pivot_tolerance
    CALL copy_nodend_control_out( fcontrol%nodend_control,                     &
                                  ccontrol%nodend_control )
    ccontrol%multiplier = fcontrol%multiplier
    ccontrol%min_loadbalance = fcontrol%min_loadbalance
    ccontrol%failed_pivot_method = fcontrol%failed_pivot_method
    RETURN

    END SUBROUTINE copy_control_out

!  copy C information parameters to fortran

    SUBROUTINE copy_inform_in( cinform, finform )
    TYPE ( slblt_inform_type ), INTENT( IN ) :: cinform
    TYPE ( f_slblt_inform_type ), INTENT( OUT ) :: finform
    INTEGER ( KIND = ip_ ) :: i

    finform%status = cinform%status
    finform%matrix_dup = cinform%matrix_dup
    finform%matrix_missing_diag = cinform%matrix_missing_diag
    finform%matrix_outrange = cinform%matrix_outrange
    finform%matrix_rank = cinform%matrix_rank
    finform%maxdepth = cinform%maxdepth
    finform%maxfront = cinform%maxfront
    finform%maxsupernode = cinform%maxsupernode
    finform%num_delay = cinform%num_delay
    finform%num_factor = cinform%num_factor
    finform%num_flops = cinform%num_flops
    finform%num_neg = cinform%num_neg
    finform%num_sup = cinform%num_sup
    finform%num_two = cinform%num_two
    finform%alloc_status = cinform%alloc_status
    finform%bad_alloc = ' '
    DO i = 1, LEN( finform%bad_alloc )
      IF ( cinform%bad_alloc( i ) == C_NULL_CHAR ) EXIT
      finform%bad_alloc( i : i ) = cinform%bad_alloc( i )
    END DO
    CALL copy_nodend_inform_in( cinform%nodend_inform, finform%nodend_inform )
    finform%not_first_pass = cinform%not_first_pass
    finform%not_second_pass = cinform%not_second_pass
    finform%nparts = cinform%nparts
    finform%flops = cinform%flops
    RETURN

    END SUBROUTINE copy_inform_in

!  copy fortran information parameters to C

    SUBROUTINE copy_inform_out( finform, cinform )
    TYPE ( f_slblt_inform_type ), INTENT( IN ) :: finform
    TYPE ( slblt_inform_type ), INTENT( OUT ) :: cinform
    INTEGER ( KIND = ip_ ) :: i, l

    cinform%status = finform%status
    cinform%matrix_dup = finform%matrix_dup
    cinform%matrix_missing_diag = finform%matrix_missing_diag
    cinform%matrix_outrange = finform%matrix_outrange
    cinform%matrix_rank = finform%matrix_rank
    cinform%maxdepth = finform%maxdepth
    cinform%maxfront = finform%maxfront
    cinform%maxsupernode = finform%maxsupernode
    cinform%num_delay = finform%num_delay
    cinform%num_factor = finform%num_factor
    cinform%num_flops = finform%num_flops
    cinform%num_neg = finform%num_neg
    cinform%num_sup = finform%num_sup
    cinform%num_two = finform%num_two
    cinform%alloc_status = finform%alloc_status
    l = LEN( finform%bad_alloc )
    DO i = 1, l
      cinform%bad_alloc( i ) = finform%bad_alloc( i : i )
    END DO
    cinform%bad_alloc( l + 1 ) = C_NULL_CHAR
    CALL copy_nodend_inform_out( finform%nodend_inform, cinform%nodend_inform )
    cinform%not_first_pass = finform%not_first_pass
    cinform%not_second_pass = finform%not_second_pass
    cinform%nparts = finform%nparts
    cinform%flops = finform%flops
    RETURN

    END SUBROUTINE copy_inform_out

  END MODULE GALAHAD_SLBLT_precision_ciface

!  ------------------
!  Revitalize options
!  ------------------

  SUBROUTINE slblt_default_control( ccontrol ) BIND( C )
  USE GALAHAD_SLBLT_precision_ciface
  IMPLICIT NONE

!  dummy arguments

  TYPE ( slblt_control_type ), INTENT( OUT ) :: ccontrol

!  local variables

  TYPE ( f_slblt_control_type ) :: default_control

!  copy the default values out, with C (0-based) indexing

  CALL copy_control_out( default_control, ccontrol, .TRUE. )
  RETURN

  END SUBROUTINE slblt_default_control

!  ------------------------------------
!  C interface to fortran slblt_analyse
!  ------------------------------------

  SUBROUTINE slblt_analyse( ccheck, n, corder, cptr, crow, cval,               &
                            cakeep, ccontrol, cinform ) BIND( C )
  USE GALAHAD_SLBLT_precision_ciface
  IMPLICIT NONE

!  dummy arguments

  LOGICAL ( KIND = C_BOOL ), VALUE :: ccheck
  INTEGER ( KIND = ipc_ ), VALUE :: n
  TYPE ( C_PTR ), value :: corder
  INTEGER ( KIND = longc_ ), TARGET, DIMENSION( n + 1 ) :: cptr
  TYPE ( C_PTR ), value :: cval
  TYPE ( C_PTR ), INTENT( INOUT ) :: cakeep
  TYPE ( slblt_control_type ), INTENT( IN ) :: ccontrol
  TYPE ( slblt_inform_type ), INTENT( OUT ) :: cinform
  INTEGER ( KIND = ipc_ ), TARGET,                                             &
    DIMENSION( cptr( n + 1 ) - ccontrol%array_base ) :: crow

!  local variables

  INTEGER ( KIND = longc_ ), DIMENSION( : ), POINTER :: fptr
  INTEGER ( KIND = longc_ ), DIMENSION( : ), ALLOCATABLE, TARGET :: fptr_alloc
  INTEGER ( KIND = ipc_ ), DIMENSION( : ), POINTER :: frow
  INTEGER ( KIND = ipc_ ), DIMENSION( : ), ALLOCATABLE, TARGET :: frow_alloc
  LOGICAL :: fcheck
  INTEGER ( KIND = ipc_ ), DIMENSION( : ), POINTER :: forder
  INTEGER ( KIND = ipc_ ), DIMENSION( : ), ALLOCATABLE, TARGET :: forder_alloc
  REAL ( KIND = rpc_ ), DIMENSION( : ), POINTER :: fval
  TYPE ( f_slblt_akeep_type ), POINTER :: fakeep
  TYPE ( f_slblt_control_type ) :: fcontrol
  TYPE ( f_slblt_inform_type ) :: finform
  LOGICAL :: cindexed

!  copy control in first to find out whether we use fortran or C indexing

  CALL copy_control_in( ccontrol, fcontrol, cindexed )

!  translate arguments

  fcheck = ccheck
  IF ( C_ASSOCIATED( corder ) ) THEN
    CALL C_F_POINTER( corder, forder, shape = (/ n /) )
  ELSE
    NULLIFY( forder )
  END IF
  IF ( ASSOCIATED( forder ) .AND. cindexed ) THEN
    ALLOCATE( forder_alloc( n ) )
    forder_alloc( : ) = forder( : ) + 1
    forder => forder_alloc
  END IF
  fptr => cptr
  IF ( cindexed ) THEN
    ALLOCATE( fptr_alloc( n + 1 ) )
    fptr_alloc( : ) = fptr( : ) + 1
    fptr => fptr_alloc
  END IF
  frow => crow
  IF ( cindexed ) THEN
    ALLOCATE( frow_alloc( fptr( n + 1 ) - 1 ) )
    frow_alloc( : ) = frow( : ) + 1
    frow => frow_alloc
  END IF
  IF ( C_ASSOCIATED( cval ) ) THEN
    CALL C_F_POINTER( cval, fval, shape = (/ fptr( n + 1 ) - 1 /) )
  ELSE
    NULLIFY( fval )
  END IF

!  reuse old pointer

  IF ( C_ASSOCIATED( cakeep ) ) THEN
    CALL C_F_POINTER( cakeep, fakeep )

!  create new pointer
   
  ELSE
    ALLOCATE( fakeep )
    cakeep = C_LOC( fakeep )
  END IF

!  call fortran routine

  IF ( ASSOCIATED( forder ) ) THEN
    IF ( ASSOCIATED( fval ) ) THEN
      CALL f_slblt_analyse( fcheck, n, fptr, frow, fakeep, fcontrol, finform,  &
                            order = forder, val = fval )
    ELSE
      CALL f_slblt_analyse( fcheck, n, fptr, frow, fakeep, fcontrol, finform,  &
                            order = forder )
    END IF
  ELSE
    IF (ASSOCIATED(fval)) THEN
      CALL f_slblt_analyse( fcheck, n, fptr, frow, fakeep, fcontrol, finform,  &
                            val = fval )
    ELSE
      CALL f_slblt_analyse( fcheck, n, fptr, frow, fakeep, fcontrol, finform )
    END IF
  END IF

!  copy arguments out

  IF ( ASSOCIATED( forder ) .AND. cindexed ) THEN
    CALL C_F_POINTER( corder, forder, shape = (/ n /) )
    forder( : ) = forder_alloc( : ) - 1
  END IF
  CALL copy_inform_out( finform, cinform )

  END SUBROUTINE slblt_analyse

!  ---------------------------------------------------------
!  C interface to fortrans sids_analyse with 32-bit pointers
!  ---------------------------------------------------------

  SUBROUTINE slblt_analyse_ptr32( ccheck, n, corder, cptr, crow, cval,         &
                                        cakeep, ccontrol, cinform ) BIND( C )
  USE GALAHAD_SLBLT_precision_ciface
  IMPLICIT NONE

!  dummy arguments

  LOGICAL ( KIND = C_BOOL ), VALUE :: ccheck
  INTEGER ( KIND = ipc_ ), VALUE :: n
  TYPE ( C_PTR ), VALUE :: corder
  INTEGER ( KIND = ipc_ ), TARGET, DIMENSION( n + 1 ) :: cptr
  TYPE ( C_PTR ), VALUE :: cval
  TYPE ( C_PTR ), INTENT( INOUT ) :: cakeep
  TYPE ( slblt_control_type ), INTENT( IN ) :: ccontrol
  TYPE ( slblt_inform_type ), INTENT( OUT ) :: cinform
  INTEGER ( KIND = ipc_ ), TARGET,                                             &
    DIMENSION( cptr( n + 1 ) - ccontrol%array_base ) :: crow

!  local variables

  INTEGER ( KIND = ipc_ ), DIMENSION( : ), POINTER :: fptr
  INTEGER ( KIND = ipc_ ), DIMENSION( : ), ALLOCATABLE, TARGET :: fptr_alloc
  INTEGER ( KIND = ipc_ ), DIMENSION( : ), POINTER :: frow
  INTEGER ( KIND = ipc_ ), DIMENSION( : ), ALLOCATABLE, TARGET :: frow_alloc
  LOGICAL :: fcheck
  INTEGER ( KIND = ipc_ ), DIMENSION( : ), POINTER :: forder
  INTEGER ( KIND = ipc_ ), DIMENSION( : ), ALLOCATABLE, TARGET :: forder_alloc
  REAL ( KIND = rpc_ ), DIMENSION( : ), POINTER :: fval
  TYPE ( f_slblt_akeep_type ), POINTER :: fakeep
  TYPE ( f_slblt_control_type ) :: fcontrol
  TYPE ( f_slblt_inform_type ) :: finform

  LOGICAL :: cindexed

!  copy control in first to find out whether we use fortran or C indexing

  CALL copy_control_in(ccontrol, fcontrol, cindexed)

!  translate arguments

  fcheck = ccheck
  IF ( C_ASSOCIATED( corder ) ) THEN
    CALL C_F_POINTER( corder, forder, shape = (/ n /) )
  ELSE
    NULLIFY( forder )
  END IF
  IF ( ASSOCIATED( forder ) .AND. cindexed ) THEN
    ALLOCATE( forder_alloc( n ) )
    forder_alloc( : ) = forder( : ) + 1
    forder => forder_alloc
  END IF
  fptr => cptr
  IF ( cindexed ) THEN
    ALLOCATE( fptr_alloc( n + 1 ) )
    fptr_alloc( : ) = fptr( : ) + 1
    fptr => fptr_alloc
  END IF
  frow => crow
  IF ( cindexed ) THEN
    ALLOCATE( frow_alloc( fptr( n + 1 ) - 1 ) )
    frow_alloc( : ) = frow( : ) + 1
    frow => frow_alloc
  END IF
  IF ( C_ASSOCIATED( cval ) ) THEN
    CALL C_F_POINTER( cval, fval, shape = (/ fptr( n + 1 ) - 1 /) )
  ELSE
    NULLIFY( fval )
  END IF

!  reuse old pointer

  IF ( C_ASSOCIATED( cakeep ) ) THEN
    CALL C_F_POINTER(cakeep, fakeep)

!  create new pointer

  ELSE
    ALLOCATE( fakeep)
    cakeep = C_LOC( fakeep)
  END IF

!  call fortran routine

  IF ( ASSOCIATED( forder ) ) THEN
    IF ( ASSOCIATED( fval ) ) THEN
      CALL f_slblt_analyse( fcheck, n, fptr, frow, fakeep, fcontrol, finform,  &
                            order = forder, val = fval )
    ELSE
      CALL f_slblt_analyse( fcheck, n, fptr, frow, fakeep, fcontrol, finform,  &
                            order = forder )
    END IF
  ELSE
    IF ( ASSOCIATED( fval ) ) THEN
      CALL f_slblt_analyse( fcheck, n, fptr, frow, fakeep, fcontrol, finform,  &
                            val = fval )
    ELSE
      CALL f_slblt_analyse( fcheck, n, fptr, frow, fakeep, fcontrol, finform )
    END IF
  END IF

!  copy arguments out

  IF ( ASSOCIATED( forder ) .AND. cindexed ) THEN
    CALL C_F_POINTER(corder, forder, shape = (/ n /) )
    forder( : ) = forder_alloc( : ) - 1
  END IF
  CALL copy_inform_out( finform, cinform )

  END SUBROUTINE slblt_analyse_ptr32

!  ------------------------------------------
!  C interface to fortrans sids_analyse_coord
!  ------------------------------------------

  SUBROUTINE slblt_analyse_coord( n, corder, ne, crow, ccol, cval,             &
                                          cakeep, ccontrol, cinform ) BIND( C )
  USE GALAHAD_SLBLT_precision_ciface
  IMPLICIT NONE

!  dummy arguments

  INTEGER ( KIND = ipc_ ), VALUE :: n
  TYPE ( C_PTR ), VALUE :: corder
  INTEGER ( KIND = longc_ ), VALUE :: ne
  INTEGER ( KIND = ipc_ ), TARGET, DIMENSION( ne ) :: crow
  INTEGER ( KIND = ipc_ ), TARGET, DIMENSION( ne ) :: ccol
  TYPE ( C_PTR ), VALUE :: cval
  TYPE ( C_PTR ), INTENT( INOUT ) :: cakeep
  TYPE ( slblt_control_type ), INTENT( IN ) :: ccontrol
  TYPE ( slblt_inform_type ), INTENT( OUT ) :: cinform

!  local variables

  INTEGER ( KIND = ipc_ ), DIMENSION( : ), POINTER :: frow
  INTEGER ( KIND = ipc_ ), DIMENSION( : ), ALLOCATABLE, TARGET :: frow_alloc
  INTEGER ( KIND = ipc_ ), DIMENSION( : ), POINTER :: fcol
  INTEGER ( KIND = ipc_ ), DIMENSION( : ), ALLOCATABLE, TARGET :: fcol_alloc
  INTEGER ( KIND = ipc_ ), DIMENSION( : ), POINTER :: forder
  INTEGER ( KIND = ipc_ ), DIMENSION( : ), ALLOCATABLE, TARGET :: forder_alloc
  REAL ( KIND = rpc_ ), DIMENSION( : ), POINTER :: fval
  TYPE ( f_slblt_akeep_type ), POINTER :: fakeep
  TYPE ( f_slblt_control_type ) :: fcontrol
  TYPE ( f_slblt_inform_type ) :: finform

  LOGICAL :: cindexed

!  copy control in first to find out whether we use fortran or C indexing

  CALL copy_control_in(ccontrol, fcontrol, cindexed)

!  translate arguments

  IF ( C_ASSOCIATED( corder ) ) THEN
    CALL C_F_POINTER( corder, forder, shape=(/ n /) )
  ELSE
     NULLIFY( forder )
  END IF
  IF ( ASSOCIATED( forder ) .AND. cindexed ) THEN
    ALLOCATE( forder_alloc( n ) )
    forder_alloc( : ) = forder( : ) + 1
    forder => forder_alloc
  END IF
  frow => crow
  if ( cindexed ) then
    ALLOCATE( frow_alloc( ne ) )
    frow_alloc( : ) = frow( : ) + 1
    frow => frow_alloc
  END IF
  fcol => ccol
  IF (cindexed) THEN
    ALLOCATE( fcol_alloc( ne ) )
    fcol_alloc( : ) = fcol( : ) + 1
    fcol => fcol_alloc
  END IF
  IF ( C_ASSOCIATED( cval ) ) THEN
    CALL C_F_POINTER( cval, fval, shape=(/ ne /) )
  ELSE
    NULLIFY( fval )
  END IF
 
!  reuse old pointer

  IF ( C_ASSOCIATED( cakeep ) ) THEN
    CALL C_F_POINTER( cakeep, fakeep )

!  create new pointer

  ELSE
    ALLOCATE( fakeep )
    cakeep = C_LOC( fakeep )
  END IF

!  call fortran routine

  IF ( ASSOCIATED( forder ) ) THEN
    IF ( ASSOCIATED( fval ) ) THEN
      CALL f_slblt_analyse_coord( n, ne, frow, fcol, fakeep, fcontrol,         &
                                  finform,  order = forder, val = fval )
    ELSE
      CALL f_slblt_analyse_coord( n, ne, frow, fcol, fakeep, fcontrol,         &
                                  finform, order = forder )
    END IF
  ELSE
    IF ( ASSOCIATED( fval ) ) THEN
      CALL f_slblt_analyse_coord( n, ne, frow, fcol, fakeep, fcontrol,         &
                                  finform, val = fval )
    ELSE
      CALL f_slblt_analyse_coord( n, ne, frow, fcol, fakeep, fcontrol, finform )
    END IF
  END IF

!  copy arguments out

  IF ( ASSOCIATED( forder ) .AND. cindexed ) THEN
    CALL C_F_POINTER(corder, forder, shape = (/ n /) )
    forder( : ) = forder_alloc( : ) - 1
  END IF
  CALL copy_inform_out( finform, cinform )

  END SUBROUTINE slblt_analyse_coord

!  -----------------------------------
!  C interface to fortran slblt_factor
!  -----------------------------------

  SUBROUTINE slblt_factor( cposdef, cptr, crow, val, cscale, cakeep,           &
                           cfkeep, ccontrol, cinform ) BIND( C )
  USE GALAHAD_SLBLT_precision_ciface
  IMPLICIT NONE

!  dummy arguments

  LOGICAL ( KIND = C_BOOL ), VALUE :: cposdef
  TYPE ( C_PTR ), VALUE :: cptr
  TYPE ( C_PTR ), VALUE :: crow
  REAL ( KIND = rpc_ ), DIMENSION( * ), INTENT( IN ) :: val
  TYPE ( C_PTR ), VALUE :: cscale
  TYPE ( C_PTR ), VALUE :: cakeep
  TYPE ( C_PTR ), INTENT( INOUT ) :: cfkeep
  TYPE ( slblt_control_type ), INTENT( IN ) :: ccontrol
  TYPE ( slblt_inform_type ), INTENT( OUT ) :: cinform

!  local variables

  LOGICAL :: fposdef
  INTEGER ( KIND = longc_ ), DIMENSION( : ), POINTER :: fptr
  INTEGER ( KIND = longc_ ), DIMENSION( : ), ALLOCATABLE, TARGET :: fptr_alloc
  INTEGER ( KIND = ipc_ ), DIMENSION( : ), POINTER :: frow
  INTEGER ( KIND = ipc_ ), DIMENSION( : ), ALLOCATABLE, TARGET :: frow_alloc
  REAL ( KIND = rpc_ ), DIMENSION( : ), POINTER :: fscale
  TYPE ( f_slblt_akeep_type ), POINTER :: fakeep
  TYPE ( f_slblt_fkeep_type ), POINTER :: ffkeep
  TYPE ( f_slblt_control_type ) :: fcontrol
  TYPE ( f_slblt_inform_type ) :: finform

  LOGICAL :: cindexed

!  copy control in first to find out whether we use fortran or C indexing

  CALL copy_control_in( ccontrol, fcontrol, cindexed )

!  translate arguments

  fposdef = cposdef
  CALL C_F_POINTER( cakeep, fakeep ) ! Pulled forward so we can use it
  IF ( C_ASSOCIATED( cptr )  .AND.  C_ASSOCIATED( crow ) ) THEN
    CALL C_F_POINTER( cptr, fptr, shape = (/ fakeep%n + 1 /) )
    IF ( cindexed ) THEN
       ALLOCATE( fptr_alloc( fakeep%n + 1 ) )
       fptr_alloc( : ) = fptr( : ) + 1
       fptr => fptr_alloc
    END IF
    CALL C_F_POINTER( crow, frow, shape = (/ fptr( fakeep%n + 1 ) - 1 /) )
    IF ( cindexed ) THEN
       ALLOCATE( frow_alloc( fptr(fakeep%n + 1 ) - 1 ) )
       frow_alloc( : ) = frow( : ) + 1
       frow => frow_alloc
    END IF
  ELSE
    NULLIFY( fptr, frow )
  end if
  IF ( C_ASSOCIATED( cscale ) ) THEN
    CALL C_F_POINTER( cscale, fscale, shape = (/ fakeep%n /) )
  ELSE
    NULLIFY( fscale )
  END IF

!  reuse old pointer

  IF ( C_ASSOCIATED( cfkeep ) ) THEN
    CALL C_F_POINTER( cfkeep, ffkeep )

!  create new pointer

  ELSE
    ALLOCATE( ffkeep)
    cfkeep = C_LOC( ffkeep )
  END IF

!  call fortran routine


  IF ( ASSOCIATED( fptr ) .AND. ASSOCIATED( frow ) ) THEN
    IF ( ASSOCIATED( fscale ) ) THEN
      CALL f_slblt_factor( fposdef, val, fakeep, ffkeep, fcontrol, finform,    &
                           ptr = fptr, row = frow, scale = fscale )
    ELSE
      CALL f_slblt_factor( fposdef, val, fakeep, ffkeep, fcontrol, finform,    &
                           ptr = fptr, row = frow )
    END IF
  ELSE
    IF ( ASSOCIATED( fscale ) ) THEN
      CALL f_slblt_factor( fposdef, val, fakeep, ffkeep, fcontrol, finform,    &
                           scale = fscale )
    ELSE
      CALL f_slblt_factor( fposdef, val, fakeep, ffkeep, fcontrol, finform )
    END IF
  END IF

!  copy arguments out

  CALL copy_inform_out(finform, cinform)

  END SUBROUTINE slblt_factor

!  --------------------------------------------------------
!  C interface to fortran slblt_factor with 32-bit pointers
!  --------------------------------------------------------

  SUBROUTINE slblt_factor_ptr32( cposdef, cptr, crow, val, cscale, cakeep,     &
                                 cfkeep, ccontrol, cinform ) BIND( C )
  USE GALAHAD_SLBLT_precision_ciface
  IMPLICIT NONE

!  dummy arguments

  LOGICAL ( KIND = C_BOOL ), VALUE :: cposdef
  TYPE ( C_PTR ), VALUE :: cptr
  TYPE ( C_PTR ), VALUE :: crow
  REAL ( KIND = rpc_ ), DIMENSION( * ), INTENT( IN ) :: val
  TYPE ( C_PTR ), VALUE :: cscale
  TYPE ( C_PTR ), VALUE :: cakeep
  TYPE ( C_PTR ), INTENT( INOUT ) :: cfkeep
  TYPE ( slblt_control_type ), INTENT( IN ) :: ccontrol
  TYPE ( slblt_inform_type ), INTENT( OUT ) :: cinform

!  local variables

  LOGICAL :: fposdef
  INTEGER ( KIND = ipc_ ), DIMENSION( : ), POINTER :: fptr
  INTEGER ( KIND = ipc_ ), DIMENSION( : ), ALLOCATABLE, TARGET :: fptr_alloc
  INTEGER ( KIND = ipc_ ), DIMENSION( : ), POINTER :: frow
  INTEGER ( KIND = ipc_ ), DIMENSION( : ), ALLOCATABLE, TARGET :: frow_alloc
  REAL ( KIND = rpc_ ), DIMENSION( : ), POINTER :: fscale
  TYPE ( f_slblt_akeep_type ), POINTER :: fakeep
  TYPE ( f_slblt_fkeep_type ), POINTER :: ffkeep
  TYPE ( f_slblt_control_type ) :: fcontrol
  TYPE ( f_slblt_inform_type ) :: finform

  LOGICAL :: cindexed

!  copy control in first to find out whether we use fortran or C indexing

  CALL copy_control_in( ccontrol, fcontrol, cindexed )

!  translate arguments

  fposdef = cposdef
  CALL C_F_POINTER( cakeep, fakeep ) ! Pulled forward so we can use it
  IF ( C_ASSOCIATED( cptr )  .and.  C_ASSOCIATED( crow ) ) THEN
    CALL C_F_POINTER( cptr, fptr, shape = (/ fakeep%n + 1 /) )
    IF ( cindexed ) THEN
      ALLOCATE( fptr_alloc( fakeep%n+1 ) )
      fptr_alloc( : ) = fptr( : ) + 1
      fptr => fptr_alloc
    END IF
    CALL C_F_POINTER( crow, frow, shape = (/ fptr(fakeep%n + 1 ) - 1 /) )
    IF ( cindexed ) THEN
      ALLOCATE( frow_alloc( fptr(fakeep%n+1)-1 ) )
      frow_alloc( : ) = frow( : ) + 1
      frow => frow_alloc
    END IF
  ELSE
     NULLIFY( fptr, frow )
  end if
  IF ( C_ASSOCIATED( cscale ) ) THEN
    CALL C_F_POINTER( cscale, fscale, shape = (/ fakeep%n /) )
  ELSE
    NULLIFY( fscale )
  END IF

!  reuse old pointer

  IF ( C_ASSOCIATED( cfkeep ) ) THEN
    CALL C_F_POINTER( cfkeep, ffkeep )

!  create new pointer

  ELSE
    ALLOCATE( ffkeep )
    cfkeep = C_LOC( ffkeep )
  END IF

!  call fortran routine

  IF ( ASSOCIATED( fptr ) .AND. ASSOCIATED( frow ) ) THEN
    IF ( ASSOCIATED( fscale ) ) THEN
      CALL f_slblt_factor( fposdef, val, fakeep, ffkeep, fcontrol, finform,    &
                           ptr = fptr, row = frow, scale = fscale )
    ELSE
      CALL f_slblt_factor( fposdef, val, fakeep, ffkeep, fcontrol, finform,    &
                           ptr = fptr, row = frow )
    END IF
  ELSE
    IF ( ASSOCIATED( fscale ) ) THEN
      CALL f_slblt_factor( fposdef, val, fakeep, ffkeep, fcontrol, finform,    &
                           scale = fscale )
    ELSE
      CALL f_slblt_factor( fposdef, val, fakeep, ffkeep, fcontrol, finform )
    END IF
  END IF

!  copy arguments out

  CALL copy_inform_out( finform, cinform )

  END SUBROUTINE slblt_factor_ptr32

!  ---------------------------------------------------------------
!  C interface to fortran galahad_slblt_solve with 1 right-hand side
!  ---------------------------------------------------------------

  SUBROUTINE slblt_solve1( job, cx1, cakeep, cfkeep, ccontrol,                 &
                           cinform ) BIND( C )
  USE GALAHAD_SLBLT_precision_ciface
  IMPLICIT NONE

!  dummy arguments

  INTEGER ( KIND = ipc_ ), VALUE :: job
  REAL ( KIND = rpc_ ), TARGET, DIMENSION( * ) :: cx1
  TYPE ( C_PTR ), VALUE :: cakeep
  TYPE ( C_PTR ), VALUE :: cfkeep
  TYPE ( slblt_control_type ), INTENT( IN ) :: ccontrol
  TYPE ( slblt_inform_type ), INTENT( OUT ) :: cinform

!  local variables

  REAL ( KIND = rpc_ ), DIMENSION( : ), POINTER :: fx1
  TYPE ( f_slblt_akeep_type ), POINTER :: fakeep
  TYPE ( f_slblt_fkeep_type ), POINTER :: ffkeep
  TYPE ( f_slblt_control_type ) :: fcontrol
  TYPE ( f_slblt_inform_type ) :: finform

  LOGICAL :: cindexed

!  copy control in first to find out whether we use fortran or C indexing

  CALL copy_control_in( ccontrol, fcontrol, cindexed )

!  translate arguments

  IF ( C_ASSOCIATED( cakeep ) ) THEN
    CALL C_F_POINTER( cakeep, fakeep )
  ELSE
    NULLIFY( fakeep )
  END IF
  IF ( C_ASSOCIATED( cfkeep ) ) THEN
    CALL C_F_POINTER( cfkeep, ffkeep )
  ELSE
    NULLIFY( ffkeep )
  END IF
  fx1 => cx1( 1 : fakeep%n )

!  call fortran routine

  IF ( job == 0 ) THEN

!  note: job=0 is an out of range value (but is valid internally!)

     CALL f_slblt_solve( fx1, fakeep, ffkeep, fcontrol, finform )
  ELSE
     CALL f_slblt_solve( fx1, fakeep, ffkeep, fcontrol, finform, job = job )
  END IF

!  copy arguments out

  CALL copy_inform_out(finform, cinform)

  END SUBROUTINE slblt_solve1

!  -----------------------------------------------------------------------
!  C interface to fortran galahad_slblt_solve with multiple right-hand sides
!  -----------------------------------------------------------------------

  SUBROUTINE slblt_solve( job, nrhs, x, ldx, cakeep, cfkeep, ccontrol,         &
                          cinform ) BIND( C )
  USE GALAHAD_SLBLT_precision_ciface
  IMPLICIT NONE

!  dummy arguments

  INTEGER ( KIND = ipc_ ), VALUE :: job
  INTEGER ( KIND = ipc_ ), VALUE :: nrhs
  REAL ( KIND = rpc_ ), DIMENSION( ldx, nrhs ) :: x
  INTEGER ( KIND = ipc_ ), VALUE :: ldx
  TYPE ( C_PTR ), VALUE :: cakeep
  TYPE ( C_PTR ), VALUE :: cfkeep
  TYPE ( slblt_control_type ), INTENT( IN ) :: ccontrol
  TYPE ( slblt_inform_type ), INTENT( OUT ) :: cinform

!  local variables

  TYPE ( f_slblt_akeep_type ), POINTER :: fakeep
  TYPE ( f_slblt_fkeep_type ), POINTER :: ffkeep
  TYPE ( f_slblt_control_type ) :: fcontrol
  TYPE ( f_slblt_inform_type ) :: finform

  LOGICAL :: cindexed

!  copy control in first to find out whether we use fortran or C indexing

  CALL copy_control_in( ccontrol, fcontrol, cindexed )

!  translate arguments

  IF ( C_ASSOCIATED( cakeep ) ) THEN
    CALL C_F_POINTER( cakeep, fakeep )
  ELSE
    NULLIFY( fakeep )
  END IF
  IF ( C_ASSOCIATED( cfkeep ) ) THEN
    CALL C_F_POINTER( cfkeep, ffkeep )
  ELSE
    NULLIFY( ffkeep )
  END IF

!  call fortran routine

  IF ( job == 0 ) THEN
    CALL f_slblt_solve( nrhs, x, ldx, fakeep, ffkeep, fcontrol, finform )
  ELSE
    CALL f_slblt_solve( nrhs, x, ldx, fakeep, ffkeep, fcontrol, finform,       &
                      job = job )
  END IF

!  copy arguments out

  CALL copy_inform_out( finform, cinform )

  END SUBROUTINE slblt_solve

!  ------------------------------------------------
!  C interface to fortran slblt_free to free cakeep
!  ------------------------------------------------

  INTEGER ( KIND = ipc_ ) function slblt_free_akeep( cakeep ) BIND( C )
  USE GALAHAD_SLBLT_precision_ciface
  IMPLICIT NONE

!  dummy arguments

  TYPE ( C_PTR ), INTENT( INOUT ) :: cakeep

!  local variables

  TYPE ( f_slblt_akeep_type ), POINTER :: fakeep

!  nothing to free

  IF ( .NOT. C_ASSOCIATED( cakeep ) ) THEN
    slblt_free_akeep = 0
    RETURN
  END IF

  CALL C_F_POINTER( cakeep, fakeep )
  CALL f_slblt_free( fakeep, slblt_free_akeep )
  DEALLOCATE( fakeep )
  cakeep = C_NULL_PTR

  END FUNCTION slblt_free_akeep

!  ------------------------------------------------
!  C interface to fortran slblt_free to free cfkeep
!  ------------------------------------------------

  INTEGER ( KIND = ipc_ ) function slblt_free_fkeep( cfkeep ) BIND( C )
  USE GALAHAD_SLBLT_precision_ciface
  IMPLICIT NONE

!  dummy arguments

  TYPE ( C_PTR ), INTENT( INOUT ) :: cfkeep

!  local variables

  TYPE ( f_slblt_fkeep_type ), POINTER :: ffkeep

!  nothing to free

  IF ( .NOT. C_ASSOCIATED( cfkeep ) ) THEN
    slblt_free_fkeep = 0
    RETURN
  END IF

  CALL C_F_POINTER( cfkeep, ffkeep )
  CALL f_slblt_free( ffkeep, slblt_free_fkeep )
  DEALLOCATE( ffkeep )
  cfkeep = C_NULL_PTR

  END FUNCTION slblt_free_fkeep

!  ---------------------------------
!  C interface to fortran slblt_free
!  ---------------------------------

  INTEGER ( KIND = ipc_ ) FUNCTION slblt_free( cakeep, cfkeep ) BIND( C )
  USE GALAHAD_SLBLT_precision_ciface
  IMPLICIT NONE

!  dummy arguments

  TYPE ( C_PTR ), INTENT( INOUT ) :: cakeep
  TYPE ( C_PTR ), INTENT( INOUT ) :: cfkeep

  INTERFACE
    INTEGER ( KIND = ipc_ )                                                    &
        FUNCTION slblt_free_akeep( cakeep ) BIND( C )
      USE iso_c_binding
      USE GALAHAD_KINDS_precision
      IMPLICIT NONE
      TYPE ( C_PTR ), INTENT( INOUT ) :: cakeep
    END FUNCTION slblt_free_akeep
    INTEGER ( KIND = ipc_ )                                                    &
        FUNCTION slblt_free_fkeep( cfkeep ) BIND( C )
      USE iso_c_binding
      USE GALAHAD_KINDS_precision
      IMPLICIT NONE
      TYPE ( C_PTR ), INTENT( INOUT ) :: cfkeep
    END FUNCTION slblt_free_fkeep
  END INTERFACE

  slblt_free = slblt_free_akeep( cakeep )
  IF ( slblt_free /= 0_ipc_ ) RETURN
  slblt_free = slblt_free_fkeep( cfkeep )

  END FUNCTION slblt_free

!  -------------------------------------------
!  C interface to fortran slblt_enquire_posdef
!  -------------------------------------------

  SUBROUTINE slblt_enquire_posdef( cakeep, cfkeep, ccontrol,                   &
                                   cinform, d ) BIND( C )
  USE GALAHAD_SLBLT_precision_ciface
  IMPLICIT NONE

!  dummy arguments

  TYPE ( C_PTR ), VALUE :: cakeep
  TYPE ( C_PTR ), VALUE :: cfkeep
  TYPE ( slblt_control_type ), INTENT( IN ) :: ccontrol
  TYPE ( slblt_inform_type ), INTENT( OUT ) :: cinform
  REAL ( KIND = rpc_ ), DIMENSION( * ), INTENT( OUT ) :: d

!  local variables

  TYPE ( f_slblt_akeep_type ), POINTER :: fakeep
  TYPE ( f_slblt_fkeep_type ), POINTER :: ffkeep
  TYPE ( f_slblt_control_type ) :: fcontrol
  TYPE ( f_slblt_inform_type ) :: finform

  LOGICAL :: cindexed

!  copy control in first to find out whether we use fortran or C indexing

  CALL copy_control_in(ccontrol, fcontrol, cindexed)

!  translate arguments

  IF ( C_ASSOCIATED( cakeep ) ) THEN
    CALL C_F_POINTER( cakeep, fakeep )
  ELSE
    NULLIFY( fakeep )
  END IF
  IF ( C_ASSOCIATED( cfkeep ) ) THEN
    CALL C_F_POINTER( cfkeep, ffkeep )
  ELSE
    NULLIFY( ffkeep )
  END IF

!  call fortran routine

  CALL f_slblt_enquire_posdef( fakeep, ffkeep, fcontrol, finform, d )

!  copy arguments out

  CALL copy_inform_out( finform, cinform )

  END SUBROUTINE slblt_enquire_posdef

!  ------------------------------------------
!  C interface to fortran slblt_enquire_indef
!  ------------------------------------------

  SUBROUTINE slblt_enquire_indef( cakeep, cfkeep, ccontrol, cinform,           &
                                  cpiv_order, cd ) BIND( C )
  USE GALAHAD_SLBLT_precision_ciface
  IMPLICIT NONE

!  dummy arguments

  TYPE ( C_PTR ), VALUE :: cakeep
  TYPE ( C_PTR ), VALUE :: cfkeep
  TYPE ( slblt_control_type ), INTENT( IN ) :: ccontrol
  TYPE ( slblt_inform_type ), INTENT( OUT ) :: cinform
  TYPE ( C_PTR ), VALUE :: cpiv_order
  TYPE ( C_PTR ), VALUE :: cd

!  local variables

  TYPE ( f_slblt_akeep_type ), POINTER :: fakeep
  TYPE ( f_slblt_fkeep_type ), POINTER :: ffkeep
  TYPE ( f_slblt_control_type ) :: fcontrol
  TYPE ( f_slblt_inform_type ) :: finform
  INTEGER ( KIND = ipc_ ), DIMENSION( : ), POINTER :: fpiv_order
  REAL ( KIND = rpc_ ), DIMENSION( :,: ), POINTER :: fd

  LOGICAL :: cindexed

!  copy control in first to find out whether we use fortran or C indexing

  CALL copy_control_in( ccontrol, fcontrol, cindexed )

!  translate arguments

  IF ( C_ASSOCIATED( cakeep ) ) THEN
    CALL C_F_POINTER( cakeep, fakeep )
  ELSE
    NULLIFY( fakeep )
  END IF
  IF ( C_ASSOCIATED( cfkeep ) ) THEN
    CALL C_F_POINTER( cfkeep, ffkeep )
  ELSE
    NULLIFY( ffkeep )
  END IF
  IF ( C_ASSOCIATED( cpiv_order ) ) THEN
    CALL C_F_POINTER( cpiv_order, fpiv_order, shape = (/ fakeep%n /) )
  ELSE
    NULLIFY( fpiv_order )
  END IF
  IF ( C_ASSOCIATED( cd ) ) THEN
    CALL C_F_POINTER( cd, fd, shape = (/ 2_ipc_, fakeep%n /) )
  ELSE
    NULLIFY( fd )
  END IF

!  call fortran routine

  IF ( ASSOCIATED( fpiv_order ) ) THEN
    IF ( ASSOCIATED( fd ) ) THEN
      CALL f_slblt_enquire_indef( fakeep, ffkeep, fcontrol, finform,           &
                                piv_order = fpiv_order, d = fd )
    ELSE
      CALL f_slblt_enquire_indef( fakeep, ffkeep, fcontrol, finform,           &
                                piv_order=fpiv_order )
    END IF
  ELSE
    IF ( ASSOCIATED( fd ) ) THEN
      CALL f_slblt_enquire_indef( fakeep, ffkeep, fcontrol, finform, d = fd )
    ELSE
      CALL f_slblt_enquire_indef( fakeep, ffkeep, fcontrol, finform )
    END IF
  END IF

!  copy arguments out

!  note: we use abs value of piv_order in C indexing, as 0 and -0 are the same

  IF ( ASSOCIATED( fpiv_order ) .AND. cindexed )                               &
    fpiv_order( : ) = ABS( fpiv_order( : ) ) - 1
  CALL copy_inform_out( finform, cinform )

  END SUBROUTINE slblt_enquire_indef

!  ----------------------------------
!  C interface to fortran slblt_alter
!  ----------------------------------

  SUBROUTINE slblt_alter( d, cakeep, cfkeep, ccontrol, cinform ) BIND( C )
  USE GALAHAD_SLBLT_precision_ciface
  IMPLICIT NONE

!  dummy arguments

  REAL ( KIND = rpc_ ), DIMENSION( 2, * ), INTENT( IN ) :: d
  TYPE ( C_PTR ), VALUE :: cakeep
  TYPE ( C_PTR ), VALUE :: cfkeep
  TYPE ( slblt_control_type ), INTENT( IN ) :: ccontrol
  TYPE ( slblt_inform_type ), INTENT( OUT ) :: cinform

!  local variables

  TYPE ( f_slblt_akeep_type ), POINTER :: fakeep
  TYPE ( f_slblt_fkeep_type ), POINTER :: ffkeep
  TYPE ( f_slblt_control_type ) :: fcontrol
  TYPE ( f_slblt_inform_type ) :: finform

  LOGICAL :: cindexed

!  copy control in first to find out whether we use fortran or C indexing

  CALL copy_control_in( ccontrol, fcontrol, cindexed )

!  translate arguments

  IF ( C_ASSOCIATED( cakeep ) ) THEN
    CALL C_F_POINTER( cakeep, fakeep )
  ELSE
    NULLIFY( fakeep )
  END IF
  IF ( C_ASSOCIATED( cfkeep ) ) THEN
    CALL C_F_POINTER( cfkeep, ffkeep )
  ELSE
    NULLIFY( ffkeep )
  END IF

!  call fortran routine

  CALL f_slblt_alter( d, fakeep, ffkeep, fcontrol, finform )

!  copy arguments out

  CALL copy_inform_out( finform, cinform )

  END SUBROUTINE slblt_alter

!  ---------------------------------------
!  C interface to fortran slblt_initialize
!  ---------------------------------------

  SUBROUTINE slblt_initialize( cdata, ccontrol, status ) BIND( C )
  USE GALAHAD_SLBLT_precision_ciface
  IMPLICIT NONE

!  dummy arguments

  INTEGER ( KIND = ipc_ ), INTENT( OUT ) :: status
  TYPE ( C_PTR ), INTENT( OUT ) :: cdata ! data is a black-box
  TYPE ( slblt_control_type ), INTENT( OUT ) :: ccontrol

!  local variables

  TYPE ( f_slblt_full_data_type ), POINTER :: fdata
  TYPE ( f_slblt_control_type ) :: fcontrol
  TYPE ( f_slblt_inform_type ) :: finform

!  allocate fdata

  ALLOCATE( fdata ); cdata = C_LOC( fdata )

!  initialize required fortran types

  CALL f_slblt_initialize( fdata, fcontrol, finform )
  status = finform%status

!  C sparse matrix indexing by default

  fdata%f_indexing = .FALSE.

!  copy control out

  CALL copy_control_out( fcontrol, ccontrol, .TRUE. )
  RETURN

  END SUBROUTINE slblt_initialize

!  ------------------------------------------
!  C interface to fortran slblt_read_specfile
!  ------------------------------------------

  SUBROUTINE slblt_read_specfile( ccontrol, cspecfile ) BIND( C )
  USE GALAHAD_SLBLT_precision_ciface
  IMPLICIT NONE

!  dummy arguments

  TYPE ( slblt_control_type ), INTENT( INOUT ) :: ccontrol
  TYPE ( C_PTR ), INTENT( IN ), VALUE :: cspecfile

!  local variables

  TYPE ( f_slblt_control_type ) :: fcontrol
  CHARACTER ( KIND = C_CHAR, LEN = strlen( cspecfile ) ) :: fspecfile
  LOGICAL :: cindexed

!  device unit number for specfile

  INTEGER ( KIND = ipc_ ), PARAMETER :: device = 10

!  convert C string to Fortran string

  fspecfile = cstr_to_fchar( cspecfile )

!  copy control in

  CALL copy_control_in( ccontrol, fcontrol, cindexed )

!  open specfile for reading

  OPEN( UNIT = device, FILE = fspecfile )

!  read control parameters from the specfile

  CALL f_slblt_read_specfile( fcontrol, device )

!  close specfile

  CLOSE( device )

!  copy control out

  CALL copy_control_out( fcontrol, ccontrol, cindexed )
  RETURN

  END SUBROUTINE slblt_read_specfile

!  -------------------------------------------
!  C interface to fortran slblt_analyse_matrix
!  -------------------------------------------

  SUBROUTINE slblt_analyse_matrix( ccontrol, cdata, status, n, ctype, ne,      &
                                   row, col, ptr ) BIND( C )
  USE GALAHAD_SLBLT_precision_ciface
  IMPLICIT NONE

!  dummy arguments

  INTEGER ( KIND = ipc_ ), INTENT( OUT ) :: status
  TYPE ( slblt_control_type ), INTENT( INOUT ) :: ccontrol
  TYPE ( C_PTR ), INTENT( INOUT ) :: cdata
  INTEGER ( KIND = ipc_ ), INTENT( IN ), VALUE :: n, ne
  INTEGER ( KIND = ipc_ ), INTENT( IN ), DIMENSION( ne ), OPTIONAL :: row
  INTEGER ( KIND = ipc_ ), INTENT( IN ), DIMENSION( ne ), OPTIONAL :: col
  INTEGER ( KIND = ipc_ ), INTENT( IN ), DIMENSION( n + 1 ), OPTIONAL :: ptr
  TYPE ( C_PTR ), INTENT( IN ), VALUE :: ctype

!  local variables

  CHARACTER ( KIND = C_CHAR, LEN = opt_strlen( ctype ) ) :: ftype
  TYPE ( f_slblt_control_type ) :: fcontrol
  TYPE ( f_slblt_full_data_type ), POINTER :: fdata
  LOGICAL :: cindexed

!  copy control in

  CALL copy_control_in( ccontrol, fcontrol, cindexed )

!  associate data pointer

  CALL C_F_POINTER( cdata, fdata )

!  convert C string to Fortran string

  ftype = cstr_to_fchar( ctype )

!  is fortran-style 1-based indexing used?

  fdata%f_indexing = .NOT. cindexed

!  import the matrix and analyse its structure

  CALL f_slblt_analyse_matrix( fcontrol, fdata, status, n, ftype, ne,          &
                               row, col, ptr )

!  copy control out

  CALL copy_control_out( fcontrol, ccontrol, cindexed )
  RETURN

  END SUBROUTINE slblt_analyse_matrix

!  ------------------------------------------
!  C interface to fortran slblt_reset_control
!  ------------------------------------------

  SUBROUTINE slblt_reset_control( ccontrol, cdata, status ) BIND( C )
  USE GALAHAD_SLBLT_precision_ciface
  IMPLICIT NONE

!  dummy arguments

  INTEGER ( KIND = ipc_ ), INTENT( OUT ) :: status
  TYPE ( slblt_control_type ), INTENT( INOUT ) :: ccontrol
  TYPE ( C_PTR ), INTENT( INOUT ) :: cdata

!  local variables

  TYPE ( f_slblt_control_type ) :: fcontrol
  TYPE ( f_slblt_full_data_type ), POINTER :: fdata
  LOGICAL :: cindexed

!  copy control in

  CALL copy_control_in( ccontrol, fcontrol, cindexed )

!  associate data pointer

  CALL C_F_POINTER( cdata, fdata )

!  is fortran-style 1-based indexing used?

  fdata%f_indexing = .NOT. cindexed

!  import the control parameters into the required structure

  CALL f_slblt_reset_control( fcontrol, fdata, status )
  RETURN

  END SUBROUTINE slblt_reset_control

!  ---------------------------------------------
!  C interface to fortran slblt_factorize_matrix
!  ---------------------------------------------

  SUBROUTINE slblt_factorize_matrix( cdata, status, ne, val ) BIND( C )
  USE GALAHAD_SLBLT_precision_ciface
  IMPLICIT NONE

!  dummy arguments

  INTEGER ( KIND = ipc_ ), INTENT( IN ), VALUE :: ne
  INTEGER ( KIND = ipc_ ), INTENT( OUT ) :: status
  REAL ( KIND = rpc_ ), INTENT( IN ), DIMENSION( ne ) :: val
  TYPE ( C_PTR ), INTENT( INOUT ) :: cdata

!  local variables

  TYPE ( f_slblt_full_data_type ), POINTER :: fdata

!  associate data pointer

  CALL C_F_POINTER( cdata, fdata )

!  factorize the matrix

  CALL f_slblt_factorize_matrix( fdata, status, val )
  RETURN

  END SUBROUTINE slblt_factorize_matrix

!  -----------------------------------------
!  C interface to fortran slblt_solve_system
!  -----------------------------------------

  SUBROUTINE slblt_solve_system( cdata, status, n, sol ) BIND( C )
  USE GALAHAD_SLBLT_precision_ciface
  IMPLICIT NONE

!  dummy arguments

  INTEGER ( KIND = ipc_ ), INTENT( IN ), VALUE :: n
  INTEGER ( KIND = ipc_ ), INTENT( OUT ) :: status
  REAL ( KIND = rpc_ ), INTENT( INOUT ), DIMENSION( n ) :: sol
  TYPE ( C_PTR ), INTENT( INOUT ) :: cdata

!  local variables

  TYPE ( f_slblt_full_data_type ), POINTER :: fdata

!  associate data pointer

  CALL C_F_POINTER( cdata, fdata )

!  solve the system

  CALL f_slblt_solve_system( fdata, status, sol )
  RETURN

  END SUBROUTINE slblt_solve_system

!  -------------------------------------------------
!  C interface to fortran slblt_partial_solve_system
!  -------------------------------------------------

  SUBROUTINE slblt_partial_solve_system( cpart, cdata, status, n, sol )        &
               BIND( C )
  USE GALAHAD_SLBLT_precision_ciface
  IMPLICIT NONE

!  dummy arguments

  INTEGER ( KIND = ipc_ ), INTENT( IN ), VALUE :: n
  INTEGER ( KIND = ipc_ ), INTENT( OUT ) :: status
  REAL ( KIND = rpc_ ), INTENT( INOUT ), DIMENSION( n ) :: sol
  TYPE ( C_PTR ), INTENT( IN ), VALUE :: cpart
  TYPE ( C_PTR ), INTENT( INOUT ) :: cdata

!  local variables

  TYPE ( f_slblt_full_data_type ), POINTER :: fdata
  CHARACTER ( KIND = C_CHAR, LEN = opt_strlen( cpart ) ) :: fpart

!  associate data pointer

  CALL C_F_POINTER( cdata, fdata )

!  convert C string to Fortran string

  fpart = cstr_to_fchar( cpart )

!  solve the required system

  CALL f_slblt_partial_solve( fpart, fdata, status, sol )
  RETURN

  END SUBROUTINE slblt_partial_solve_system

!  ----------------------------------------
!  C interface to fortran slblt_information
!  ----------------------------------------

  SUBROUTINE slblt_information( cdata, cinform, status ) BIND( C )
  USE GALAHAD_SLBLT_precision_ciface
  IMPLICIT NONE

!  dummy arguments

  TYPE ( C_PTR ), INTENT( INOUT ) :: cdata
  TYPE ( slblt_inform_type ), INTENT( INOUT ) :: cinform
  INTEGER ( KIND = ipc_ ), INTENT( OUT ) :: status

!  local variables

  TYPE ( f_slblt_full_data_type ), POINTER :: fdata
  TYPE ( f_slblt_inform_type ) :: finform

!  associate data pointer

  CALL C_F_POINTER( cdata, fdata )

!  obtain SLBLT solution information

  CALL f_slblt_information( fdata, finform, status )

!  copy inform out

  CALL copy_inform_out( finform, cinform )
  RETURN

  END SUBROUTINE slblt_information

!  --------------------------------------
!  C interface to fortran slblt_terminate
!  --------------------------------------

  SUBROUTINE slblt_terminate( cdata, ccontrol, cinform ) BIND( C )
  USE GALAHAD_SLBLT_precision_ciface
  IMPLICIT NONE

!  dummy arguments

  TYPE ( C_PTR ), INTENT( INOUT ) :: cdata
  TYPE ( slblt_control_type ), INTENT( IN ) :: ccontrol
  TYPE ( slblt_inform_type ), INTENT( INOUT ) :: cinform

!  local variables

  TYPE ( f_slblt_full_data_type ), POINTER :: fdata
  TYPE ( f_slblt_control_type ) :: fcontrol
  TYPE ( f_slblt_inform_type ) :: finform
  LOGICAL :: cindexed

!  copy control in

  CALL copy_control_in( ccontrol, fcontrol, cindexed )

!  copy inform in

  CALL copy_inform_in( cinform, finform )

!  associate data pointer

  CALL C_F_POINTER( cdata, fdata )

!  deallocate workspace

  CALL f_slblt_terminate( fdata, fcontrol, finform )

!  copy inform out

  CALL copy_inform_out( finform, cinform )

!  deallocate data

  DEALLOCATE( fdata ); cdata = C_NULL_PTR
  RETURN

  END SUBROUTINE slblt_terminate
