! THIS VERSION: GALAHAD 5.6 - 2027-01-01 AT 12:57 GMT.
! SPDX-License-Identifier: BSD-3-Clause
! (consistent with SPRAL up to issue #250)

#include "galahad_modules.h"
#include "galahad_blas.h"
#include "galahad_lapack.h"

!-*-*-*-*-*-*-*-*-  G A L A H A D _ S L B L T   M O D U L E  *-*-*-*-*-*-*-*-*-

!  COPYRIGHT (c) 2011 The Science and Technology Facilities Council (STFC)
!  additions Copyright reserved, Gould/Orban/Toint, for GALAHAD productions
!  licence: BSD licence, see LICENCE file for details
!  authors: Jonathan Hogg and Jennifer Scott
!  Forked from SPRAL and extended for GALAHAD, Nick Gould, version 3.1, 2016
!  Absorbed SSIDS_analyse, SSSIDS_fkeep, SPRAL_CORE_ANALYSE
!   & SPRAL_pgm modules, version 5.3, 2025
!  Replaced C++ components with Fortran, Alexis Montoison, version 5.6, 2026
!  Absorbed all sub-modules and renamed SLBLT, 2026

  MODULE GALAHAD_SLBLT_precision

!     ------------------------------------------------------------
!    |                                                            |
!    | SLBLT, a sparse, symmetric, idefinite direct linear solver |
!    |                                                            |
!     ------------------------------------------------------------

    USE, INTRINSIC :: ISO_C_BINDING
    USE, INTRINSIC :: IEEE_ARITHMETIC, ONLY: IEEE_VALUE, IEEE_POSITIVE_INF,    &
                                            IEEE_IS_FINITE
!$  USE omp_lib
    USE GALAHAD_KINDS_precision, ONLY : ip_, i4_, i8_, rp_, sp_, long_, ipc_,  &
                                        C_IP_, C_RP_
    USE GALAHAD_TOPOLOGY, ONLY: TOPOLOGY_guess_topology, TOPOLOGY_numa_region
    USE GALAHAD_SYMBOLS, ONLY: GALAHAD_ok, GALAHAD_error_allocate,             &
                               GALAHAD_error_bad_scaling,                      &
                               GALAHAD_error_call_order,                       &
                               GALAHAD_error_deallocate,                       &
                               GALAHAD_error_unknown_storage,                  &
                               GALAHAD_error_access_pivots,                    &
                               GALAHAD_error_factorization_type,               &
                               GALAHAD_error_inertia, GALAHAD_error_omp_env,   &
                               GALAHAD_error_optional,                         &
                               GALAHAD_error_permutation,                      &
                               GALAHAD_error_restrictions,                     &
                               GALAHAD_error_singular,                         &
                               GALAHAD_error_technical,                        &
                               GALAHAD_not_yet_implemented,                    &
                               GALAHAD_unavailable_option
    USE GALAHAD_MU_precision, ONLY: MU_MATRIX_REAL_SYM_INDEF,                  &
                                    MU_MATRIX_REAL_SYM_PSDEF,                  &
                                    MU_convert_coord_to_cscl,                  &
                                    MU_clean_cscl_oop,                         &
                                    MU_apply_conversion_map
    USE GALAHAD_MS_precision, ONLY: MS_auction_control_type,                   &
                                    MS_auction_inform_type,                    &
                                    MS_auction_scale_sym,                      &
                                    MS_equilib_scale_sym,                      &
                                    MS_hungarian_scale_sym,                    &
                                    MS_equilib_control_type,                   &
                                    MS_equilib_inform_type,                    &
                                    MS_hungarian_control_type,                 &
                                    MS_hungarian_inform_type
    USE GALAHAD_MO_precision, ONLY: MO_match_order_metis
    USE GALAHAD_AMD_precision, ONLY: AMD_order, AMD_data_type,                 &
                                     AMD_control_type, AMD_inform_type,        &
                                     AMD_terminate
    USE GALAHAD_RB_precision, ONLY: RB_write_options, RB_write
    USE GALAHAD_NODEND_precision, ONLY: NODEND_half_order,                     &
                                        NODEND_control_type,                   &
                                        NODEND_inform_type,                    &
                                        NODEND_read_specfile
    USE GALAHAD_SPACE_precision, ONLY: SPACE_resize_array,                     &
                                       SPACE_dealloc_array,                    &
                                       SPACE_dealloc_smt_type
    USE GALAHAD_SMT_precision, ONLY: SMT_TYPE, SMT_GET, SMT_PUT
    USE GALAHAD_STRING, ONLY: STRING_upper_word
    USE GALAHAD_SPECFILE_precision, ONLY: SPECFILE_item_type, SPECFILE_read,   &
                                          SPECFILE_assign_value,               &
                                          SPECFILE_assign_single,              &
                                          SPECFILE_assign_long

    IMPLICIT NONE ( TYPE, EXTERNAL )

    PRIVATE
    PUBLIC :: SLBLT_initialize, SLBLT_read_specfile, SLBLT_terminate,          &
              SLBLT_analyse, SLBLT_analyse_coord, SLBLT_factor, SLBLT_solve,   &
              SLBLT_factorize, SLBLT_enquire, SLBLT_alter_d, SLBLT_part_solve, &
              SLBLT_free, SLBLT_enquire_posdef, SLBLT_enquire_indef,           &
              SLBLT_alter, SLBLT_analyse_matrix,                               &
              SLBLT_reset_control, SLBLT_factorize_matrix, SLBLT_solve_system, &
              SLBLT_partial_solve, SLBLT_information

!  low-level kernels and types exposed for per-routine unit testing 
!  (by slblt_factort)

    PUBLIC :: SLBLT_dense_multifrontal_node, SLBLT_subtree_contrib_type,       &
              SLBLT_factor_subtree_delay, SLBLT_extract_contrib,               &
              SLBLT_subtree_solve_fwd_delay, SLBLT_subtree_solve_diag_delay,   &
              SLBLT_subtree_solve_bwd_delay, SLBLT_calc_ld,                    &
              SLBLT_ldlt_tpp_factor, SLBLT_ldlt_blocked_factor,                &
              SLBLT_factor_node_indef, SLBLT_block_ldlt,                       &
              SLBLT_ldlt_app_factor, SLBLT_assemble_expected,                  &
              SLBLT_assemble_expected_contrib, SLBLT_ldlt_app_solve_fwd,       &
              SLBLT_ldlt_app_solve_diag, SLBLT_ldlt_app_solve_bwd

!----------------------
!   P a r a m e t e r s
!----------------------

    INTEGER( ip_ ), PARAMETER, PUBLIC :: DEBUG_PRINT_LEVEL = 9999

!  extracted from SLBLT_TYPES module

    INTEGER( ip_ ), PARAMETER, PUBLIC :: nemin_default = 32 ! node amalgamation
    INTEGER( ip_ ), PARAMETER :: block_size_default = 256 ! APP block size
    INTEGER( ip_ ), PARAMETER :: panel_width_default = 32 ! TPP panel width

!  by default, free memory is returned to the operating system whenever
!  a node has released at least 32 megabytes (see control%
!  memory_release_threshold)

    INTEGER( long_ ), PARAMETER :: memory_release_threshold_default            &
                                     = 32_long_ * 2_long_ ** 20

!  on Linux, arrays of at least hugepage_bytes bytes (the usual size of a
!  transparent huge page) are marked for backing by huge pages (see
!  SLBLT_request_hugepages)

    INTEGER( long_ ), PARAMETER :: hugepage_bytes = 2_long_ ** 21
    REAL( rp_ ), PARAMETER, PUBLIC :: one = 1.0_rp_
    REAL( rp_ ), PARAMETER, PUBLIC :: zero = 0.0_rp_

!  warning flags (errors are reported using the GALAHAD_error_* values
!  from GALAHAD_SYMBOLS)

    INTEGER( ip_ ), PARAMETER, PUBLIC :: SLBLT_WARNING_IDX_OOR            = 1
    INTEGER( ip_ ), PARAMETER, PUBLIC :: SLBLT_WARNING_DUP_IDX            = 2
    INTEGER( ip_ ), PARAMETER, PUBLIC :: SLBLT_WARNING_DUP_AND_OOR        = 3
    INTEGER( ip_ ), PARAMETER, PUBLIC :: SLBLT_WARNING_MISSING_DIAGONAL   = 4
    INTEGER( ip_ ), PARAMETER, PUBLIC :: SLBLT_WARNING_MISS_DIAG_OORDUP   = 5
    INTEGER( ip_ ), PARAMETER, PUBLIC :: SLBLT_WARNING_ANALYSIS_SINGULAR  = 6
    INTEGER( ip_ ), PARAMETER, PUBLIC :: SLBLT_WARNING_FACT_SINGULAR      = 7
    INTEGER( ip_ ), PARAMETER, PUBLIC :: SLBLT_WARNING_MATCH_ORD_NO_SCALE = 8
!$  INTEGER( ip_ ), PARAMETER, PUBLIC :: SLBLT_WARNING_OMP_PROC_BIND      = 50

   ! solve job values

    INTEGER( ip_ ), PARAMETER, PUBLIC :: SLBLT_SOLVE_JOB_ALL   = 0 !PLD(PL)^TX=B
    INTEGER( ip_ ), PARAMETER, PUBLIC :: SLBLT_SOLVE_JOB_FWD   = 1 !PLX=B
    INTEGER( ip_ ), PARAMETER, PUBLIC :: SLBLT_SOLVE_JOB_DIAG  = 2 !DX=B (indef)
    INTEGER( ip_ ), PARAMETER, PUBLIC :: SLBLT_SOLVE_JOB_BWD   = 3 !(PL)^TX=B
    INTEGER( ip_ ), PARAMETER, PUBLIC :: SLBLT_SOLVE_JOB_DIAG_BWD= 4 !D(PL)^TX=B
                                                                   ! (indef)
! pivot-method codes selected by control%pivot_method

    INTEGER( ip_ ), PARAMETER, PUBLIC :: PIVOT_METHOD_APP_AGGRESIVE = 1
    INTEGER( ip_ ), PARAMETER, PUBLIC :: PIVOT_METHOD_APP_BLOCK     = 2
    INTEGER( ip_ ), PARAMETER, PUBLIC :: PIVOT_METHOD_TPP           = 3

! failed-pivot-method codes selected by control%failed_pivot_method

    INTEGER( ip_ ), PARAMETER, PUBLIC :: FAILED_PIVOT_METHOD_TPP    = 1
    INTEGER( ip_ ), PARAMETER, PUBLIC :: FAILED_PIVOT_METHOD_PASS   = 2

!  ----------------------------------
!  extracted from SLBLT_factor module
!  ----------------------------------

!  factor-routine return codes (the `flag` argument); 0 = success

    INTEGER( ip_ ), PARAMETER :: FLAG_SINGULAR = -1 ! singular pivot/indefinite
    INTEGER( ip_ ), PARAMETER :: FLAG_OOM      = -2 ! allocation failure

!  per-thread scratch reused across node tasks (avoids per-node allocation)

   INTEGER( ip_ ), ALLOCATABLE :: tls_pmap( : )
!$omp threadprivate( tls_pmap )

!  extracted from SPRAL_CORE_ANALYSE

    INTEGER( ip_ ), PARAMETER :: minsz_ms = 16 ! minimum size to use merge sort

!-------------------------------------------------
!  D e r i v e d   t y p e   d e f i n i t i o n s
!-------------------------------------------------

!  . . . . . . . . . . . . . . . . . . . . . . .
!   control derived type with component defaults
!  . . . . . . . . . . . . . . . . . . . . . . .

    TYPE, PUBLIC :: SLBLT_control_type

!  printing options

!  Controls diagnostic printing. Possible values are:
!   < 0: no printing.
!   0: error and warning messages only.
!   1: as 0 plus basic diagnostic printing.
!   > 1: as 1 plus some more detailed diagnostic messages.
!   > 9999: debug (absolutely everything - really don't use this)

      INTEGER( ip_ ) :: print_level = 0

!  unit number for diagnostic printing. No printing if out < 0

      INTEGER( ip_ ) :: out = 6

!  unit number for error messages. No printing if error < 0

      INTEGER( ip_ ) :: error = 6

!  unit number for warning messages. No printing if warning < 0

      INTEGER( ip_ ) :: warning = 6

!  options used slblt_analyse() and slblt_analyse_coord()

!  controls choice of ordering
!   0 Order must be supplied by user
!   1 METIS ordering with default settings is used.
!   2 Matching with METIS on compressed matrix.
!   3 Approximate minimum degree (AMD) ordering is used.
!  AMD is usually much cheaper to compute than METIS, and often the faster
!  choice when a single factorization of a positive-definite or mildly
!  indefinite matrix follows; METIS usually gives sparser factors, and is
!  preferable when the analysis is reused for several factorizations.
!  AMD can be very slow for singular saddle-point systems (e.g. from
!  discretized optimal control), whose elimination tree may be a long chain
!  of small nodes up which unpivotable columns are passed; use METIS there

      INTEGER( ip_ ) :: ordering = 1

!  minimum number of eliminations at a tree node for amalgamation not
!  to be considered

      INTEGER( ip_ ) :: nemin = nemin_default

!  high level subtree splitting parameters

!  If true, treat entire machine as single NUMA region for purposes of
!  subtree allocation.

      LOGICAL :: ignore_numa = .TRUE.

!  Maximum permissible load inbalance when dividing tree into subtrees

      REAL( sp_ ) :: max_load_inbalance = 1.2

!  options used by slblt_factor() [both indef+posdef]

!  controls use of scaling.
!   <=0: user supplied ( or no ) scaling
!     1: Matching-based scaling by Hungarian Algorithm (MC64-like)
!     2: Matching-based scaling by Auction Algorithm
!     3: Scaling generated during analyse phase for matching-based order
!   >=4: Norm equilibriation algorithm (MC77-like)

      INTEGER( ip_ ) :: scaling = 0

!  CPU-specific

!  flops below which we treat a subtree as small and use the single core kernel

      INTEGER( long_ ) :: small_subtree_threshold = 4*10**6

!  block size to use for task generation on larger nodes, with pivot methods
!  1 and 2 (it is not used by method 3). Values smaller than 1 are replaced
!  by 1. Warning: very small block sizes, such as 1, create a great many
!  small tasks and can make the factorization very much slower; the default
!  is a good choice, and values much below it are not recommended

      INTEGER( ip_ ) :: block_size = block_size_default

!  options used by slblt_factor() with posdef=.false.

!  used in indefinite case only. If true and the matrix is found to be
!  singular, computation continues with a warning. Otherwise, terminates
!  with error GALAHAD_error_singular

      LOGICAL :: action = .TRUE.

!  is the matrix believed to be positive definite? If so, the high-level
!  SLBLT_factorize seeks a Cholesky (LL^T) factorization, and otherwise an
!  LDL^T one. The low-level SLBLT_factor uses its posdef argument instead

      LOGICAL :: posdef = .FALSE.

!  further options used by slblt_factor() with posdef=.false.

!  type of pivoting to use on CPU side:
!   1 - A posteori pivoting, roll back entire front on pivot failure
!   2 - A posteori pivoting, roll back on block column level for failure
!       (the default)
!   3 - Traditional threshold partial pivoting (serial, inefficient!)
!  any other value is treated as 2

      INTEGER( ip_ ) :: pivot_method = PIVOT_METHOD_APP_BLOCK

!  the number of pivots in each panel of the threshold partial pivoting
!  factorization, used by pivot method 3 and, when failed_pivot_method = 1,
!  to eliminate the columns that the a posteriori pivoting of methods 1 and 2
!  fails to eliminate. The updates from the pivots of a panel are applied
!  together, at matrix-matrix (BLAS-3) speed; apart from the effects of
!  rounding, the pivots chosen do not depend on the panel width. Values
!  smaller than 2 give the unblocked factorization.

      INTEGER( ip_ ) :: panel_width = panel_width_default

!  when the factorization of a node releases at least memory_release_threshold
!  bytes (the contribution blocks of its children and its own temporary
!  storage), free memory is returned to the operating system. Otherwise,
!  memory freed in the middle of the heap remains part of the process, and
!  its resident size may then be much larger than the memory actually in use.
!  This costs a little time, and only has an effect with the GNU C library.
!  Values smaller than 1 mean that memory is never returned in this way

      INTEGER( long_ ) :: memory_release_threshold                             &
                            = memory_release_threshold_default

!  the number of threads that the BLAS may use while the factorization runs
!  more than one OpenMP thread. Each thread then calls the BLAS for its own
!  part of the factorization, and a BLAS that starts further threads of its
!  own would oversubscribe the processors. The BLAS setting is restored on
!  return. This only has an effect with OpenBLAS, whose pthreads build
!  otherwise ignores the OpenMP threads (other BLAS libraries either do this
!  themselves or are left unchanged); as the OpenBLAS setting applies to the
!  whole program, other BLAS calls made at the same time are also affected.
!  Values smaller than 1 leave the BLAS unchanged

      INTEGER( ip_ ) :: blas_threads = 1

!  minimum pivot size (absolute value of a pivot must be of size at least
!  absolute_pivot_tolerance to be accepted). Values smaller than
!  TINY( 1.0_rp_ ), including zero
!  and negative values, are replaced by TINY( 1.0_rp_ ), so that a zero
!  pivot is never accepted

      REAL( rp_ ) :: absolute_pivot_tolerance = 1e-20_rp_

!  relative pivot threshold used for stability. Any value in the range
!  [EPSILON( 1.0_rp_ ), 0.5] may be used, with the understanding that very
!  small values can cause large growth in the factors. Values smaller than
!  EPSILON( 1.0_rp_ ), including zero and negative values, are replaced by
!  EPSILON( 1.0_rp_ ), and values larger than 0.5 are replaced by 0.5

      REAL( rp_ ) :: relative_pivot_tolerance = 0.01

!  options to control node nested dissection ordering

      TYPE ( NODEND_control_type ) :: nodend_control

!  size to multiply expected memory size by when doing initial memory
!  allocation to allow for delays

      REAL( rp_ ) :: multiplier = 1.1

!  auction algorithm parameters

      TYPE( MS_auction_control_type ) :: auction

!  minimum load balance required when finding level set use for multiple streams

      REAL( sp_ ) :: min_loadbalance = 0.8

!  filename to dump matrix in prior to factorization. No dump takes place
!  if not allocated (the default)

      CHARACTER( LEN = : ), ALLOCATABLE :: rb_dump

!  what to do with failed pivots:
!     <= 1  Attempt to eliminate with TPP pass
!     >= 2  Pass straight to parent

      INTEGER( ip_ ) :: failed_pivot_method = FAILED_PIVOT_METHOD_TPP

    CONTAINS

      PROCEDURE :: print_summary_analyse
      PROCEDURE :: print_summary_factor

    END TYPE SLBLT_control_type

!  . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
!   inform derived type with component defaults (extracted from SSIDS_inform)
!  . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .

!  data type for information returned by code,

    TYPE, PUBLIC :: SLBLT_inform_type

!  return status. See SLBLT_solve for details

      INTEGER( ip_ ) :: status = GALAHAD_ok

!  the number of duplicated entries

      INTEGER( ip_ ) :: matrix_dup = 0

!  the number of missing diagonal entries

      INTEGER( ip_ ) :: matrix_missing_diag = 0

!  the number of out-of-range entries

      INTEGER( ip_ ) :: matrix_outrange = 0

!  the rank of A (analyse=structral, factorize=actual)

      INTEGER( ip_ ) :: matrix_rank = 0

!  the maximum depth of tree

      INTEGER( ip_ ) :: maxdepth = 0

!  the maximum front size

      INTEGER( ip_ ) :: maxfront = 0

!  the maximum supernode size

      INTEGER( ip_ ) :: maxsupernode = 0

!  the number of delayed variables

      INTEGER( ip_ ) :: num_delay = 0

!  the number of entries in factors

      INTEGER( long_ ) :: num_factor = 0_long_

!  the number of floating point operations

      INTEGER( long_ ) :: num_flops = 0_long_

!  the number of negative pivots

      INTEGER( ip_ ) :: num_neg = 0

!  the number of supernodes

      INTEGER( ip_ ) :: num_sup = 0

!  the number of 2x2 pivots used by factorization

      INTEGER( ip_ ) :: num_two = 0

!  the status of the last attempted allocation/deallocation

      INTEGER( ip_ ) :: alloc_status = 0

!  the name of the array for which an allocation/deallocation error occurred

      CHARACTER ( LEN = 80 ) :: bad_alloc = REPEAT( ' ', 80 )

!  information from the auction

      TYPE( MS_auction_inform_type ) :: auction

!  information from the nested dissection

      TYPE( NODEND_inform_type ) :: nodend_inform

!  ** undocumented **

      INTEGER( ip_ ) :: not_first_pass = 0
      INTEGER( ip_ ) :: not_second_pass = 0
      INTEGER( ip_ ) :: nparts = 0
      INTEGER( long_ ) :: flops = 0
!     CHARACTER( C_CHAR ) :: unused( 76 )

    CONTAINS

      PROCEDURE :: flag_to_character
      PROCEDURE :: print_flag
      PROCEDURE :: reduce

    END TYPE SLBLT_inform_type

!  caches user OpenMP ICV values for later restoration

    TYPE :: omp_settings
      LOGICAL :: dynamic
      INTEGER( KIND = ip_ ) :: max_active_levels
    END TYPE omp_settings

!  ------------------------------------------------------------
!  extracted from SLBLT_types and SLBLT_numeric_subtree modules
!  ------------------------------------------------------------

!  . . . . . . . . . . . . . . . . . . . . . . . . . . . .
!  per-node symbolic template (built once at analyse time)
!  . . . . . . . . . . . . . . . . . . . . . . . . . . . .

!  . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
!  the index lists of all the nodes of a subtree, held contiguously; each
!  node records its offsets into them (see node_symb_type), so that the
!  storage needed per node is small, which matters when there are very
!  many small nodes
!  . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .

    TYPE, PUBLIC :: SLBLT_subtree_lists_type
      INTEGER( ip_ ), ALLOCATABLE :: rlist( : ) ! global rows
      INTEGER( long_ ), ALLOCATABLE :: a_src( : ) ! src index into aval
      INTEGER( ip_ ), ALLOCATABLE :: a_ai( : ), a_aj( : ) ! front (r,c)
      INTEGER( ip_ ), ALLOCATABLE :: contribs( : ) ! local foreign contrib ids
    END TYPE SLBLT_subtree_lists_type

!  the lists of a node are held in those of its subtree (see
!  SLBLT_subtree_lists_type and symbolic_subtree)

    TYPE :: node_symb_type
      INTEGER( ip_ ) :: symb_ncol = 0, symb_nrow = 0, parent = 0

!  its global rows are rlist( r0 + 1 : r0 + symb_nrow )

      INTEGER( long_ ) :: r0 = 0

!  the source in aval and the row and column in the front of its na entries
!  of A are a_src, a_ai and a_aj( a0 + 1 : a0 + na )

      INTEGER( long_ ) :: a0 = 0, na = 0

!  the local ids of the nc foreign contributions it receives are
!  contribs( c0 + 1 : c0 + nc )

      INTEGER( ip_ ) :: c0 = 0, nc = 0
    END TYPE node_symb_type

!  . . . . . . . . . . . . . . . . . . . . . . . .
!  abstract base class type for symbolic subtrees
!  . . . . . . . . . . . . . . . . . . . . . . . .
!
!  the symbolic subtrees encode the information from the analyse phase
!  necessary to generate a numeric factorization in the subsequent
!  factorization phases, which call the factor() entry
!
!  a subtree may have child subtrees that hang off it. At factorization
!  time, multifrontal contribution blocks from all children will be supplied.
!  Each subtree must in turn generate a contribution block if it is not a
!  root subtree

    TYPE, PUBLIC, ABSTRACT :: symbolic_subtree_base
    CONTAINS

!  perform numeric factorization, returning a subclass of numeric_subtree_base
!  representing this.

      PROCEDURE( factor_iface ), DEFERRED :: factor

!  free associated memory/resources

      PROCEDURE( symbolic_cleanup_iface ), DEFERRED :: cleanup
    END TYPE symbolic_subtree_base

    TYPE, EXTENDS( symbolic_subtree_base ) :: symbolic_subtree
      INTEGER( ip_ ) :: n = 0, nnodes = 0
      TYPE( node_symb_type ), ALLOCATABLE :: nodes( : )
      TYPE( SLBLT_subtree_lists_type ) :: lists
    CONTAINS
      PROCEDURE :: factor
      PROCEDURE :: cleanup => symbolic_cleanup
    END TYPE symbolic_subtree

!  . . . . . . . . . . . . . . . . . . . . . . .
!  abstract base class type for numeric subtrees
!  . . . . . . . . . . . . . . . . . . . . . . .

!  the numeric subtree represents the numeric factorization of a subtree and
!  is returned from the corresponding factor() call of a Symbolic subtree

    TYPE, PUBLIC, ABSTRACT :: numeric_subtree_base
    CONTAINS

!  return contribution block from this subtree to parent. Behaviour is
!  undefined if called on a root subtree. Routine will spinlock with
!  taskyield if factorization is still ongoing.

      PROCEDURE( get_contrib_iface ), DEFERRED :: get_contrib

!  perform forward solve.

      PROCEDURE( solve_proc_iface ), DEFERRED :: solve_fwd

!  perform diagonal solve.

      PROCEDURE( solve_proc_iface ), DEFERRED :: solve_diag

!  perform combined diagonal and backward solve.

      PROCEDURE( solve_proc_iface ), DEFERRED :: solve_diag_bwd

!  perform backward solve.

      PROCEDURE( solve_proc_iface ), DEFERRED :: solve_bwd

!  multiply by D^{-1/2} for a positive-definite factor stored as L D L^T with
!  unit L, so that partial solves use the Cholesky factor L D^{1/2}

      PROCEDURE( solve_proc_iface ), DEFERRED :: solve_sqrt_diag

!  free associated memory/resources

      PROCEDURE( numeric_cleanup_iface ), DEFERRED :: cleanup
    END TYPE numeric_subtree_base

    TYPE, EXTENDS( numeric_subtree_base ) :: numeric_subtree
      LOGICAL :: posdef = .FALSE.
      INTEGER ( ip_ ) :: n = 0, nnodes = 0
      TYPE ( symbolic_subtree ), POINTER :: symbolic => NULL()
      TYPE ( SLBLT_dense_multifrontal_node ), ALLOCATABLE :: fnode( : )
    CONTAINS
      PROCEDURE :: get_contrib
      PROCEDURE :: solve_fwd
      PROCEDURE :: solve_diag
      PROCEDURE :: solve_diag_bwd
      PROCEDURE :: solve_bwd
      PROCEDURE :: solve_sqrt_diag
      PROCEDURE :: enquire_posdef => numeric_enquire_posdef
      PROCEDURE :: enquire_indef => numeric_enquire_indef
      PROCEDURE :: alter => numeric_alter
      PROCEDURE :: cleanup => numeric_cleanup
    END TYPE numeric_subtree

!  note: below smalloc etc. types can't be in galahad_slblt_alloc module as
!  they are used as components of later datatypes

!  . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
!  type for custom allocator. Used to aggregate many small allocations by
!  doing a single big allocation and chopping it up.
!  Note: Only supports freeall operation, not individual frees
!  . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .

    TYPE, PUBLIC :: smalloc_type
      REAL( rp_ ), dimension( : ), allocatable :: rmem ! real memory
      INTEGER( long_ ) :: rmem_size ! needed as size(rmem,kind=long) is f2003
      INTEGER( long_ ) :: rhead = 0 ! last location containing useful info

!  in rmem

      INTEGER( ip_ ), dimension( : ), allocatable :: imem ! integer memory
      INTEGER( long_ ) :: imem_size ! needed as size(imem,kind=long) is f2003
      INTEGER( long_ ) :: ihead = 0 ! last location containing useful info

!  in imem

      TYPE( smalloc_type ), pointer :: next_alloc => null()
      TYPE( smalloc_type ), pointer :: top_real => null() ! Last page where
        ! real allocation was successful
      TYPE( smalloc_type ), pointer :: top_int => null() ! Last page where
        ! integer allocation was successful
!$    INTEGER( omp_lock_kind ) :: lock
    END TYPE smalloc_type

!  . . . . . . . . . . . . . . .
!  stack memory allocation type
!  . . . . . . . . . . . . . . .

    TYPE, PUBLIC :: stack_mem_type
      REAL( rp_ ), DIMENSION( : ), allocatable :: mem ! real memory
      INTEGER( long_ ) :: mem_size ! needed as size( mem,kind=long ) is f2003
      INTEGER( long_ ) :: head = 0 ! last location containing useful info
      TYPE( stack_mem_type ), POINTER :: below => NULL() ! next stack frame down
    END TYPE stack_mem_type

!  . . . . . . . . . . . . . . . . . . . . . . . .
!  data type for storing each node of the factors
!  . . . . . . . . . . . . . . . . . . . . . . . .

    TYPE, PUBLIC :: node_type
      INTEGER( ip_ ) :: nelim
      INTEGER( ip_ ) :: ndelay
      INTEGER( long_ ) :: rdptr ! entry into ( rebuilt ) rlist_direct
      INTEGER( ip_ ) :: ncpdb ! #contrib. to parent's diag. block

!  values in factors will also include unneeded data for any columns delayed
!  from this node

      REAL( rp_ ), DIMENSION( : ), POINTER :: lcol

!  permutation of columns at this node: perm(i) is column index in expected
!  global elimination order that is actually eliminated at local elimination
!  index i. Assuming no delays or permutation this will be
!  sptr(node):sptr(node+1)-1. Following components are used to index directly
!  into contiguous arrays lcol and perm without taking performance hit
!  for passing pointers

      INTEGER( ip_ ), DIMENSION( : ), pointer :: perm
      TYPE( smalloc_type ), POINTER :: rsmptr, ismptr
      INTEGER( long_ ) :: rsmsa, ismsa
    END TYPE node_type

!  . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
!  data type for temporary stack data that is only needed transiently during
!  the factorise phase. Each instance represents a "page" of memory
!  . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .

    TYPE, PUBLIC :: stack_type
      REAL( rp_ ), DIMENSION( : ), POINTER :: val => NULL( ) ! generated element
      ! Following components allow us to pass contiguous array val without
      ! taking performance hit for passing pointers
      TYPE( stack_mem_type ), POINTER :: stptr => NULL( )
      INTEGER( long_ ) :: stsa
    END TYPE stack_type

!  . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
!  data type for per-thread stats. This is amalgamated after end of parallel
!  section to get info parameters of same name
!  . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .

    TYPE, PUBLIC :: thread_stats
      INTEGER( ip_ ) :: flag = GALAHAD_ok
      INTEGER( ip_ ) :: st = 0
      INTEGER( ip_ ) :: maxfront = 0 ! Maximum front size
      INTEGER( ip_ ) :: maxsupernode = 0 ! Maximum supernode size
      INTEGER( long_ ) :: num_factor = 0_long_ ! # entries in factors
      INTEGER( long_ ) :: num_flops = 0_long_ ! # floating point operations
      INTEGER( ip_ ) :: num_delay = 0 ! # delayed variables
      INTEGER( ip_ ) :: num_neg = 0 ! # negative pivots
      INTEGER( ip_ ) :: num_two = 0 ! # 2x2 pivots
      INTEGER( ip_ ) :: num_zero = 0 ! # zero pivots
    END TYPE thread_stats

!  . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
!  this type is used to pass buf around for each thread such that it can
!  be reallocated independantly
!  . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .

    TYPE, PUBLIC :: real_ptr_type
      REAL( rp_ ), POINTER :: chkptr => NULL( )
      REAL( rp_ ), DIMENSION( : ), ALLOCATABLE :: val
    END TYPE real_ptr_type

!  . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
!  one block of the backup kept by the a-posteriori pivoted (APP)
!  factorization; it is allocated when the block is backed up and freed
!  once the backup is no longer needed, so that only the block row and
!  column being eliminated are held, rather than a copy of the whole front
!  . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .

    TYPE :: app_backup_block
      REAL( rp_ ), DIMENSION( :, : ), ALLOCATABLE :: v
    END TYPE app_backup_block

!  ----------------------------------
!  extracted from SLBLT_factor module
!  ----------------------------------

    TYPE SLBLT_subtree_contrib_type
      INTEGER( ip_ ) :: cn = 0
      INTEGER( ip_ ) :: ndelay = 0
      INTEGER( ip_ ), ALLOCATABLE :: rlist( : )
      INTEGER( ip_ ), ALLOCATABLE :: delay_perm( : )
      REAL( rp_ ), ALLOCATABLE :: val( : , : )
      REAL( rp_ ), ALLOCATABLE :: delay_val( : , : )
    END TYPE SLBLT_subtree_contrib_type

    TYPE SLBLT_dense_multifrontal_node
      INTEGER( ip_ ) :: symb_ncol = 0, symb_nrow = 0, parent = 0
      INTEGER( ip_ ) :: ndelay_in = 0, ncol = 0, nrow = 0, ldl = 0
      INTEGER( ip_ ) :: nelim = 0, ndelay_out = 0
      INTEGER( ip_ ) :: nfirst = 0, nsecond = 0 ! cols not elim by 1st/2nd pass
      INTEGER( ip_ ), ALLOCATABLE :: perm( : )
      REAL( rp_ ), ALLOCATABLE :: lcol( : , : ), d( : )

!  the index lists of the node are held in those of its subtree, lists:
!  its global rows are lists%rlist( r0 + 1 : r0 + symb_nrow ), the source
!  in aval and the row and column in the front of its na entries of A are
!  lists%a_src, a_ai and a_aj( a0 + 1 : a0 + na ), and the ids of the nc
!  foreign contributions it receives are lists%contribs( c0 + 1 : c0 + nc )

      TYPE( SLBLT_subtree_lists_type ), POINTER :: lists => NULL( )
      INTEGER( long_ ) :: r0 = 0, a0 = 0, na = 0
      INTEGER( ip_ ) :: c0 = 0, nc = 0

!  the lower triangle of the contribution block, stored by block columns of
!  width contrib_nb (see cb_offset and cb_colbase)

      REAL( rp_ ), ALLOCATABLE :: contrib( : )
      INTEGER( ip_ ) :: contrib_nb = 1
    END TYPE SLBLT_dense_multifrontal_node

!  -----------------------------------
!  extracted from SSIDS_contrib module
!  -----------------------------------

!  . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
!  this type represents a contribution block being passed between two
!  subtrees. It exists in CPU memory and provides a cleanup routine
!  (the CPU path, as only CPU subtrees exist).
!  . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .

    TYPE, PUBLIC :: contrib_type
      LOGICAL :: ready = .FALSE.
      INTEGER( ip_ ) :: n ! size of block
      REAL( C_RP_ ), DIMENSION( : ), POINTER :: val => NULL( ) ! nxn lwr tri.
      INTEGER( C_IP_ ) :: ldval
      INTEGER( C_IP_ ), DIMENSION( : ), POINTER :: rlist => NULL( ) ! row list
      INTEGER( ip_ ) :: ndelay
      INTEGER( C_IP_ ), DIMENSION( : ), POINTER :: delay_perm => NULL( )
      REAL( C_RP_ ), DIMENSION( : ), POINTER :: delay_val => NULL( )
      INTEGER( ip_ ) :: lddelay

!  the following is used by the CPU cleanup routine

      LOGICAL( C_BOOL ) :: posdef
    END TYPE contrib_type

!  --------------------------
!  extracted from SSIDS_akeep
!  --------------------------

!  . . . . . . . . . . . . . . . . . . . . . . .
!  type for the pointer to the symbolic subtree
!  . . . . . . . . . . . . . . . . . . . . . . .

    TYPE symbolic_subtree_ptr
      INTEGER( ip_ ) :: exec_loc
      CLASS( symbolic_subtree_base ), POINTER :: ptr => null( )
    END TYPE symbolic_subtree_ptr

!  . . . . . . . . . . . . . . . . . . . . . . . .
!  type for information generated in analyse phase
!  . . . . . . . . . . . . . . . . . . . . . . . .

    TYPE, PUBLIC :: SLBLT_akeep_type

!  copy of check as input to analyse phase

      LOGICAL :: check

!  dimension of matrix

      INTEGER( ip_ ) :: n

!  number of nodes in assembly tree

      INTEGER( ip_ ) :: nnodes = - 1

!  subtree partition

      INTEGER( ip_ ) :: nparts
      INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE :: part
      TYPE( symbolic_subtree_ptr ), DIMENSION( : ), ALLOCATABLE :: subtree
      INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE :: contrib_ptr
      INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE :: contrib_idx

!  inverse of pivot order that is passed to factorize phase

      INTEGER( ipc_ ), DIMENSION( : ), ALLOCATABLE :: invp

!  map from A to factors. For nodes i, the entries
!  nlist(1:2,nptr(i):nptr(i+1)-1) define a relationship:
!  nodes( node )%lcol(nlist( 2,j )) = val(nlist(1,j))

      INTEGER( long_ ), DIMENSION( :,: ), ALLOCATABLE :: nlist

!  entries into nlist for nodes of the assembly tree. Has length nnodes+1

      INTEGER( long_ ), DIMENSION( : ), ALLOCATABLE :: nptr

!  rlist(rptr(i):rptr(i+1)-1) contains the row indices for node i of the
!  assembly tree. At each node, the list is in elimination order.
!  Allocated within basic_analyse in slblt

      INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE :: rlist

!  pointers into rlist for nodes of assembly tree. Has length nnodes+1.
!  Allocated within basic_analyse in slblt

      INTEGER( long_ ), DIMENSION( : ), ALLOCATABLE :: rptr

!  sparent(i) is the parent of node i in assembly tree. sparent(i)=nnodes+1 if
!  i is a  root. The parent is always numbered higher than each of its children.
!  Allocated within basic_analyse in slblt

      INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE :: sparent

!  (super)node pointers. Supernode i consists of sptr(i) through sptr(i+1)-1.
!  Allocated within basic_analyse in slblt

      INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE :: sptr

!  the following components are for cleaned up matrix data. LOWER triangle
!  only. We have to retain these for factorize phase as used if the user wants
!  to do scaling. These components are NOT used if check is set to .false.
!  on call to slblt_analyse

      INTEGER( long_ ), ALLOCATABLE :: ptr( : ) ! column pointers
      INTEGER( ip_ ), ALLOCATABLE :: row( : ) ! row indices
      INTEGER( long_ ) :: lmap ! length of map
      INTEGER( long_ ), ALLOCATABLE :: map( : ) ! map from old A to cleaned A

!  map_identity is .TRUE. if the map is the identity (the input matrix
!  needed no cleaning), in which case map is not stored

      LOGICAL :: map_identity = .FALSE.

!  scaling from matching-based ordering

      REAL( rp_ ), DIMENSION( : ), ALLOCATABLE :: scaling

!  machine topology

     TYPE( TOPOLOGY_numa_region ), DIMENSION( : ), ALLOCATABLE :: topology

!  inform at end of analyse phase

      TYPE( slblt_inform_type ) :: inform

    CONTAINS

      PROCEDURE, PASS( akeep ) :: free => free_akeep

!  finalizer: release symbolic subtrees on deallocation/reset/scope-exit

      FINAL :: final_akeep

    END TYPE SLBLT_akeep_type

!  --------------------------
!  extracted from SSIDS_fkeep
!  --------------------------

    TYPE numeric_subtree_ptr
      CLASS( numeric_subtree_base ), POINTER :: ptr => NULL( )
    END TYPE numeric_subtree_ptr

!  . . . . . . . . . . . . . . . . . . . . . .
!  type for data generated in factorise phase
!  . . . . . . . . . . . . . . . . . . . . . .

    TYPE, PUBLIC :: SLBLT_fkeep_type

!  stores scaling for each entry ( in original matrix order )

      REAL( KIND = rp_ ), DIMENSION( : ), ALLOCATABLE :: scaling
      LOGICAL :: pos_def ! set to true if user indicates matrix pos. definite

!  factored subtrees

      TYPE( numeric_subtree_ptr ), DIMENSION( : ), ALLOCATABLE :: subtree

!  copy of inform on exit from factorize

      TYPE( slblt_inform_type ) :: inform

    CONTAINS

!  do actual factorization

      PROCEDURE, PASS( fkeep ) :: inner_factor => inner_factor

!  do actual solve

      PROCEDURE, PASS( fkeep ) :: inner_solve => inner_solve
      PROCEDURE, PASS( fkeep ) :: enquire_posdef => enquire_posdef
      PROCEDURE, PASS( fkeep ) :: enquire_indef => enquire_indef
      PROCEDURE, PASS( fkeep ) :: alter => alter ! Alter D values
      PROCEDURE, PASS( fkeep ) :: free => free_fkeep ! Frees memory

!  finalizer: release numeric subtrees on deallocation/reset/scope-exit

      FINAL :: final_fkeep
    END TYPE SLBLT_fkeep_type

!  . . . . . . . . . .
!   data derived types
!  . . . . . . . . . .

    TYPE, PUBLIC :: SLBLT_data_type
       PRIVATE
       TYPE( SLBLT_akeep_type ) :: akeep
       TYPE( SLBLT_fkeep_type ) :: fkeep

!  data for the high-level interface: the order and number of entries of A,
!  the lower-triangular row and column indices of its entries, and whether
!  A has been analysed and factorized

       INTEGER( ip_ ) :: n = - 1
       INTEGER( long_ ) :: ne = - 1
       LOGICAL :: analysed = .FALSE.
       LOGICAL :: factorized = .FALSE.
       INTEGER( ip_ ), ALLOCATABLE, DIMENSION( : ) :: row, col
    END TYPE SLBLT_data_type

    TYPE, PUBLIC :: SLBLT_full_data_type
       LOGICAL :: f_indexing = .TRUE.
       TYPE ( SLBLT_data_type ) :: SLBLT_data
       TYPE ( SLBLT_control_type ) :: SLBLT_control
       TYPE ( SLBLT_inform_type ) :: SLBLT_inform
       TYPE ( SMT_type ) :: matrix
    END TYPE SLBLT_full_data_type

!----------------------
!   I n t e r f a c e s
!----------------------

    INTERFACE SLBLT_initialize
      MODULE PROCEDURE SLBLT_initialize, SLBLT_full_initialize
    END INTERFACE SLBLT_initialize

    INTERFACE SLBLT_terminate
      MODULE PROCEDURE SLBLT_terminate, SLBLT_full_terminate
    END INTERFACE SLBLT_terminate

!  analyse phase, CSC-lower input

    INTERFACE SLBLT_analyse
      MODULE PROCEDURE analyse_precision, analyse_precision_ptr32,             &
                       slblt_analyse_smt
    END INTERFACE SLBLT_analyse

!  analyse phase, coordinate input

    INTERFACE SLBLT_analyse_coord
      MODULE PROCEDURE slblt_analyse_coord_precision
    END INTERFACE SLBLT_analyse_coord

!  factorize phase

    INTERFACE SLBLT_factor
      MODULE PROCEDURE slblt_factor_ptr32_precision
      MODULE PROCEDURE slblt_factor_ptr64_precision
    END INTERFACE SLBLT_factor

!  solve phase

    INTERFACE SLBLT_solve
      MODULE PROCEDURE slblt_solve_one_precision
      MODULE PROCEDURE slblt_solve_mult_precision
      MODULE PROCEDURE slblt_solve_matrix_one
      MODULE PROCEDURE slblt_solve_matrix_mult
    END INTERFACE SLBLT_solve

!  high-level partial solves

    INTERFACE SLBLT_part_solve
      MODULE PROCEDURE slblt_part_solve_one
      MODULE PROCEDURE slblt_part_solve_mult
    END INTERFACE SLBLT_part_solve

!   free akeep and/or fkeep

    INTERFACE SLBLT_free
      MODULE PROCEDURE free_akeep_precision
      MODULE PROCEDURE free_fkeep_precision
      MODULE PROCEDURE free_both_precision
    END INTERFACE SLBLT_free

!  pivot information in positive definite case

    INTERFACE SLBLT_enquire_posdef
      MODULE PROCEDURE slblt_enquire_posdef_precision
    END INTERFACE SLBLT_enquire_posdef

!  pivot information in indefinite case

    INTERFACE SLBLT_enquire_indef
      MODULE PROCEDURE slblt_enquire_indef_precision
    END INTERFACE SLBLT_enquire_indef

!  alter diagonal

    INTERFACE SLBLT_alter
      MODULE PROCEDURE slblt_alter_precision
    END INTERFACE SLBLT_alter

!  extracted from SSIDS_analyse

    INTERFACE print_atree
      MODULE PROCEDURE print_atree, print_atree_part
    END INTERFACE print_atree

!  ------------------------------------------------------------------
!  extracted from SLBLT_subtree and SLBLT_numeric_subtree and modules
!  ------------------------------------------------------------------

    ABSTRACT INTERFACE
      FUNCTION factor_iface( this, posdef, aval, child_contrib, control,       &
                             inform, scaling )

!  perform numeric factorization, returning a subclass of numeric_subtree_base
!  representing this. Arguments:
!    this    Instance pointer.
!    posdef  Perform Cholesky-like unpivoted factorization if true.
!    aval    Value component of CSC datatype for original matrix A.
!    child_contrib Array of contribution blocks from children.
!    control User-supplied options.
!    inform  Information/statistics to be returned to user.
!    scaling  Scaling to be applied (if present).

      IMPORT symbolic_subtree_base, numeric_subtree_base, rp_
      IMPORT SLBLT_inform_type, SLBLT_control_type
      IMPORT contrib_type
      IMPLICIT NONE
      CLASS( numeric_subtree_base ), POINTER :: factor_iface
      CLASS( symbolic_subtree_base ), TARGET, INTENT( INOUT ) :: this
      LOGICAL, INTENT( IN ) :: posdef
      REAL( rp_ ), dimension(*), target, intent(in) :: aval
      TYPE( contrib_type ), DIMENSION( : ), TARGET,                            &
         INTENT( INOUT ) :: child_contrib
      TYPE( SLBLT_control_type ), INTENT( IN ) :: control
      TYPE( SLBLT_inform_type) , INTENT( INOUT ) :: inform
      REAL( rp_), DIMENSION( * ), TARGET, OPTIONAL, INTENT( IN ) :: scaling
      END FUNCTION factor_iface

      SUBROUTINE symbolic_cleanup_iface( this )

!  free associated memory/resources
!   this Instance pointer

      IMPORT symbolic_subtree_base
      IMPLICIT NONE
      CLASS( symbolic_subtree_base ), INTENT( INOUT ) :: this
      END SUBROUTINE symbolic_cleanup_iface

      FUNCTION get_contrib_iface( this )

!  return contribution block from this subtree to parent.
!  Behaviour is undefined if called on a root subtree.
!  Routine will spinlock with taskyield if factorization is still ongoing.
!  Arguments:
!   this Instance pointer

      IMPORT contrib_type, numeric_subtree_base
      IMPLICIT NONE
      TYPE( contrib_type ) :: get_contrib_iface
      CLASS( numeric_subtree_base ), INTENT( IN ) :: this
      END FUNCTION get_contrib_iface

      SUBROUTINE solve_proc_iface( this, nrhs, x, ldx, inform )

!  performs an in-place solve with x. Arguments:
!   this Instance pointer.
!   nrhs Number of right-hand sides.
!   x Right-hand side on entry, solution on return.
!   ldx Leading dimension of x.
!   inform Information/statistics to be returned to user.

      IMPORT numeric_subtree_base, slblt_inform_type, ip_, rp_
      IMPLICIT NONE
      CLASS( numeric_subtree_base ), INTENT( INOUT ) :: this
      INTEGER( ip_ ), INTENT( IN ) :: nrhs
      REAL( rp_ ), DIMENSION( * ), INTENT( INOUT ) :: x
      INTEGER( ip_), intent(in) :: ldx
      TYPE( SLBLT_inform_type ), INTENT( INOUT ) :: inform
      END SUBROUTINE solve_proc_iface

      SUBROUTINE numeric_cleanup_iface( this )

!  free associated memory/resources. Arguments:
!   this Instance pointer.

      IMPORT numeric_subtree_base
      IMPLICIT none
      CLASS( numeric_subtree_base ), INTENT( INOUT ) :: this
      END SUBROUTINE numeric_cleanup_iface
    END INTERFACE

!  the C procedure (slblt_hugepage.c) used to request transparent huge pages

    INTERFACE
#ifdef INTEGER_64
#ifdef REAL_32
      SUBROUTINE SLBLT_hugepage( addr, nbytes )                                &
                   BIND( C, NAME = 'galahad_slblt_hugepage_s_64' )
#elif REAL_128
      SUBROUTINE SLBLT_hugepage( addr, nbytes )                                &
                   BIND( C, NAME = 'galahad_slblt_hugepage_q_64' )
#else
      SUBROUTINE SLBLT_hugepage( addr, nbytes )                                &
                   BIND( C, NAME = 'galahad_slblt_hugepage_64' )
#endif
#else
#ifdef REAL_32
      SUBROUTINE SLBLT_hugepage( addr, nbytes )                                &
                   BIND( C, NAME = 'galahad_slblt_hugepage_s' )
#elif REAL_128
      SUBROUTINE SLBLT_hugepage( addr, nbytes )                                &
                   BIND( C, NAME = 'galahad_slblt_hugepage_q' )
#else
      SUBROUTINE SLBLT_hugepage( addr, nbytes )                                &
                   BIND( C, NAME = 'galahad_slblt_hugepage' )
#endif
#endif
      IMPORT :: C_PTR, C_INT64_T
      TYPE( C_PTR ), VALUE :: addr
      INTEGER( C_INT64_T ), VALUE :: nbytes
      END SUBROUTINE SLBLT_hugepage
    END INTERFACE

!  the C procedure (slblt_hugepage.c) used to return free memory to the
!  operating system

    INTERFACE
#ifdef INTEGER_64
#ifdef REAL_32
      SUBROUTINE SLBLT_release_memory( )                                       &
                   BIND( C, NAME = 'galahad_slblt_release_memory_s_64' )
#elif REAL_128
      SUBROUTINE SLBLT_release_memory( )                                       &
                   BIND( C, NAME = 'galahad_slblt_release_memory_q_64' )
#else
      SUBROUTINE SLBLT_release_memory( )                                       &
                   BIND( C, NAME = 'galahad_slblt_release_memory_64' )
#endif
#else
#ifdef REAL_32
      SUBROUTINE SLBLT_release_memory( )                                       &
                   BIND( C, NAME = 'galahad_slblt_release_memory_s' )
#elif REAL_128
      SUBROUTINE SLBLT_release_memory( )                                       &
                   BIND( C, NAME = 'galahad_slblt_release_memory_q' )
#else
      SUBROUTINE SLBLT_release_memory( )                                       &
                   BIND( C, NAME = 'galahad_slblt_release_memory' )
#endif
#endif
      END SUBROUTINE SLBLT_release_memory
    END INTERFACE

!  the C procedure (slblt_hugepage.c) used to set the number of threads used
!  by the BLAS; it returns the previous number, or -1 if this is not possible

    INTERFACE
#ifdef INTEGER_64
#ifdef REAL_32
      FUNCTION SLBLT_blas_threads( nthreads )                                  &
                 BIND( C, NAME = 'galahad_slblt_blas_threads_s_64' )
#elif REAL_128
      FUNCTION SLBLT_blas_threads( nthreads )                                  &
                 BIND( C, NAME = 'galahad_slblt_blas_threads_q_64' )
#else
      FUNCTION SLBLT_blas_threads( nthreads )                                  &
                 BIND( C, NAME = 'galahad_slblt_blas_threads_64' )
#endif
#else
#ifdef REAL_32
      FUNCTION SLBLT_blas_threads( nthreads )                                  &
                 BIND( C, NAME = 'galahad_slblt_blas_threads_s' )
#elif REAL_128
      FUNCTION SLBLT_blas_threads( nthreads )                                  &
                 BIND( C, NAME = 'galahad_slblt_blas_threads_q' )
#else
      FUNCTION SLBLT_blas_threads( nthreads )                                  &
                 BIND( C, NAME = 'galahad_slblt_blas_threads' )
#endif
#endif
      IMPORT :: C_INT
      INTEGER( C_INT ), VALUE :: nthreads
      INTEGER( C_INT ) :: SLBLT_blas_threads
      END FUNCTION SLBLT_blas_threads
    END INTERFACE

  CONTAINS

!-*-*-*-*-*-   S B L S  _ I N I T I A L I Z E   S U B R O U T I N E   -*-*-*-*-*

      SUBROUTINE SLBLT_initialize( data, control, inform )

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-
!
!  Default control data for SLBLT. This routine should be called before
!  SLBLT_solve
!
!  --------------------------------------------------------------------
!
!  Arguments:
!
!  data     private internal data
!  control  a structure containing control information. See preamble
!  inform   a structure containing output information. See preamble
!
! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

      TYPE ( SLBLT_data_type ), INTENT( INOUT ) :: data
      TYPE ( SLBLT_control_type ), INTENT( OUT ) :: control
      TYPE ( SLBLT_inform_type ), INTENT( OUT ) :: inform

      inform%status = 0
!     inform%status = GALAHAD_ok
      RETURN

!  End of SLBLT_initialize

      END SUBROUTINE SLBLT_initialize

!- G A L A H A D -  S B L S _ F U L L _ I N I T I A L I Z E  S U B R O U T I N E

     SUBROUTINE SLBLT_full_initialize( data, control, inform )

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!   Provide default values for SLBLT controls

!   Arguments:

!   data     private internal data
!   control  a structure containing control information. See preamble
!   inform   a structure containing output information. See preamble

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( SLBLT_full_data_type ), INTENT( INOUT ) :: data
     TYPE ( SLBLT_control_type ), INTENT( OUT ) :: control
     TYPE ( SLBLT_inform_type ), INTENT( OUT ) :: inform

     CALL SLBLT_initialize( data%slblt_data, control, inform )

     RETURN

!  End of subroutine SLBLT_full_initialize

     END SUBROUTINE SLBLT_full_initialize

!-*-*-*-   S B L S _ R E A D _ S P E C F I L E  S U B R O U T I N E   -*-*-*-

      SUBROUTINE SLBLT_read_specfile( control, device, alt_specname )

!  Reads the content of a specification file, and performs the assignment of
!  values associated with given keywords to the corresponding control parameters

!  The defauly values as given by SLBLT_initialize could (roughly)
!  have been set as:

! BEGIN SLBLT SPECIFICATIONS (DEFAULT)
!  print-level                                       0
!  printout-device                                   6
!  error-printout-device                             6
!  warning-printout-device                           6
!  ordering                                          1
!  nemin                                             32
!  scaling                                           0
!  small-subtree-threshold                           4000000
!  block-size                                        256
!  pivot-method                                      2
!  panel-width                                       32
!  memory-release-threshold                          33554432
!  blas-threads                                      1
!  failed-pivot-method                               1
!  max-load-inbalance                                1.2
!  absolute-pivot-tolerance                          1.0D-20
!  relative-pivot-tolerance                          0.01
!  multiplier                                        1.1
!  min-loadbalance                                   0.8
!  ignore-numa                                       YES
!  action                                            YES
!  positive-definite                                 NO
! END SLBLT SPECIFICATIONS

!  Dummy arguments

      TYPE ( SLBLT_control_type ), INTENT( INOUT ) :: control
      INTEGER ( KIND = ip_ ), INTENT( IN ) :: device
      CHARACTER( LEN = * ), OPTIONAL :: alt_specname

!  Programming: Nick Gould and Ph. Toint, January 2002.

!  Local variables

      INTEGER ( KIND = ip_ ), PARAMETER :: print_level = 1
      INTEGER ( KIND = ip_ ), PARAMETER :: out = print_level + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: error = out + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: warning = error + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: ordering = warning + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: nemin = ordering + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: scaling = nemin + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: small_subtree_threshold = scaling + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: block_size                          &
                                             = small_subtree_threshold + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: pivot_method = block_size + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: panel_width = pivot_method + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: memory_release_threshold            &
                                             = panel_width + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: blas_threads                        &
                                             = memory_release_threshold + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: failed_pivot_method                 &
                                             = blas_threads + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: max_load_inbalance                  &
                                             = failed_pivot_method + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: absolute_pivot_tolerance            &
                                             = max_load_inbalance + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: relative_pivot_tolerance            &
                                             = absolute_pivot_tolerance + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: multiplier                          &
                                             = relative_pivot_tolerance + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: min_loadbalance = multiplier + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: ignore_numa = min_loadbalance + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: action = ignore_numa + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: posdef = action + 1
      INTEGER ( KIND = ip_ ), PARAMETER :: lspec = posdef + 1
      CHARACTER( LEN = 5 ), PARAMETER :: specname = 'SLBLT'
      TYPE ( SPECFILE_item_type ), DIMENSION( lspec ) :: spec

!  Define the keywords

      spec%keyword = ''

!  Integer key-words

      spec( print_level )%keyword = 'print-level'            
      spec( out )%keyword = 'printout-device'       
      spec( error )%keyword = 'error-printout-device'             
      spec( warning )%keyword = 'warning-printout-device'           
      spec( ordering )%keyword = 'ordering'               
      spec( nemin )%keyword = 'nemin'                  
      spec( scaling )%keyword = 'scaling'                
      spec( small_subtree_threshold )%keyword = 'small-subtree-threshold'
      spec( block_size )%keyword = 'block-size'             
      spec( pivot_method )%keyword = 'pivot-method'           
      spec( panel_width )%keyword = 'panel-width'
      spec( memory_release_threshold )%keyword = 'memory-release-threshold'
      spec( blas_threads )%keyword = 'blas-threads'
      spec( failed_pivot_method )%keyword = 'failed-pivot-method'    

!  Real key-words

      spec( max_load_inbalance )%keyword = 'max-load-inbalance'     
      spec( absolute_pivot_tolerance )%keyword = 'absolute-pivot-tolerance'
      spec( relative_pivot_tolerance )%keyword = 'relative-pivot-tolerance'
      spec( multiplier )%keyword = 'multiplier'             
      spec( min_loadbalance )%keyword = 'min-loadbalance'        

!  Logical key-words

      spec( ignore_numa )%keyword = 'ignore-numa'            
      spec( action )%keyword = 'action'                 
      spec( posdef )%keyword = 'positive-definite'

!  Character key-words

!  Read the specfile

      IF ( PRESENT( alt_specname ) ) THEN
        CALL SPECFILE_read( device, alt_specname, spec, lspec, control%error )
      ELSE
        CALL SPECFILE_read( device, specname, spec, lspec, control%error )
      END IF

!  Interpret the result

!  Set integer values

      CALL SPECFILE_assign_value( spec( print_level ),                         &
                                  control%print_level,                         &
                                  control%error )
      CALL SPECFILE_assign_value( spec( out ),                                 &
                                  control%out,                                 &
                                  control%error )
      CALL SPECFILE_assign_value( spec( error ),                               &
                                  control%error,                               &
                                  control%error )
      CALL SPECFILE_assign_value( spec( warning ),                             &
                                  control%warning,                             &
                                  control%error )
      CALL SPECFILE_assign_value( spec( ordering ),                            &
                                  control%ordering,                            &
                                  control%error )
      CALL SPECFILE_assign_value( spec( nemin ),                               &
                                  control%nemin,                               &
                                  control%error )
      CALL SPECFILE_assign_value( spec( scaling ),                             &
                                  control%scaling,                             &
                                  control%error )
      CALL SPECFILE_assign_long ( spec( small_subtree_threshold ),             &
                                  control%small_subtree_threshold,             &
                                  control%error )
      CALL SPECFILE_assign_value( spec( block_size ),                          &
                                  control%block_size,                          &
                                  control%error )
      CALL SPECFILE_assign_value( spec( pivot_method ),                        &
                                  control%pivot_method,                        &
                                  control%error )
      CALL SPECFILE_assign_value( spec( panel_width ),                         &
                                  control%panel_width,                         &
                                  control%error )
      CALL SPECFILE_assign_long ( spec( memory_release_threshold ),            &
                                  control%memory_release_threshold,            &
                                  control%error )
      CALL SPECFILE_assign_value( spec( blas_threads ),                        &
                                  control%blas_threads,                        &
                                  control%error )
      CALL SPECFILE_assign_value( spec( failed_pivot_method ),                 &
                                  control%failed_pivot_method,                 &
                                  control%error )

!  Set real values

      CALL SPECFILE_assign_single( spec( max_load_inbalance ),                 &
                                   control%max_load_inbalance,                 &
                                   control%error )
      CALL SPECFILE_assign_value( spec( absolute_pivot_tolerance ),            &
                                  control%absolute_pivot_tolerance,            &
                                  control%error )
      CALL SPECFILE_assign_value( spec( relative_pivot_tolerance ),            &
                                  control%relative_pivot_tolerance,            &
                                  control%error )
      CALL SPECFILE_assign_value( spec( multiplier ),                          &
                                  control%multiplier,                          &
                                  control%error )
      CALL SPECFILE_assign_single( spec( min_loadbalance ),                    &
                                   control%min_loadbalance,                    &
                                   control%error )

!  Set logical values

      CALL SPECFILE_assign_value( spec( ignore_numa ),                         &
                                  control%ignore_numa,                         &
                                  control%error )
      CALL SPECFILE_assign_value( spec( action ),                              &
                                  control%action,                              &
                                  control%error )
      CALL SPECFILE_assign_value( spec( posdef ),                              &
                                  control%posdef,                              &
                                  control%error )

!  Set charcter values

!  Read the specfile for NODEND

      IF ( PRESENT( alt_specname ) ) THEN
        CALL NODEND_read_specfile( control%nodend_control, device,             &
                              alt_specname = TRIM( alt_specname ) // '-NODEND' )
      ELSE
        CALL NODEND_read_specfile( control%nodend_control, device )
      END IF

      RETURN

      END SUBROUTINE SLBLT_read_specfile

!-*-*-*-*-*-   S B L S _ T E R M I N A T E   S U B R O U T I N E   -*-*-*-*-*

      SUBROUTINE SLBLT_terminate( data, control, inform )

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
!   data    see Subroutine SLBLT_initialize
!   control see Subroutine SLBLT_initialize
!   inform  see Subroutine SLBLT_solve

! =-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-

!  Dummy arguments

      TYPE ( SLBLT_control_type ), INTENT( IN ) :: control
      TYPE ( SLBLT_inform_type ), INTENT( INOUT ) :: inform
      TYPE ( SLBLT_data_type ), INTENT( INOUT ) :: data

!  Local variables

      INTEGER ( KIND = ip_ ) :: flag
      CHARACTER ( LEN = 80 ) :: array_name

      inform%status = GALAHAD_ok

!  deallocate the symbolic and numeric factorization data

      CALL free_both_precision( data%akeep, data%fkeep, flag )
      IF ( flag /= 0 ) THEN
        inform%status = GALAHAD_error_deallocate
        inform%alloc_status = flag
        inform%bad_alloc = 'slblt: data%akeep/fkeep'
      END IF

!  deallocate the arrays used by the high-level interface

      array_name = 'slblt: data%row'
      CALL SPACE_dealloc_array( data%row, flag, inform%alloc_status,           &
             array_name = array_name, bad_alloc = inform%bad_alloc,            &
             out = control%error )
      IF ( flag /= GALAHAD_ok ) inform%status = flag
      array_name = 'slblt: data%col'
      CALL SPACE_dealloc_array( data%col, flag, inform%alloc_status,           &
             array_name = array_name, bad_alloc = inform%bad_alloc,            &
             out = control%error )
      IF ( flag /= GALAHAD_ok ) inform%status = flag
      data%n = - 1 ; data%ne = - 1
      data%analysed = .FALSE. ; data%factorized = .FALSE.
      RETURN

!  End of subroutine SLBLT_terminate

      END SUBROUTINE SLBLT_terminate

! -  G A L A H A D -  S B L S _ f u l l _ t e r m i n a t e  S U B R O U T I N E

     SUBROUTINE SLBLT_full_terminate( data, control, inform )

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!   Deallocate all private storage

!  *-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*-*

!-----------------------------------------------
!   D u m m y   A r g u m e n t s
!-----------------------------------------------

     TYPE ( SLBLT_full_data_type ), INTENT( INOUT ) :: data
     TYPE ( SLBLT_control_type ), INTENT( IN ) :: control
     TYPE ( SLBLT_inform_type ), INTENT( INOUT ) :: inform

!-----------------------------------------------
!   L o c a l   V a r i a b l e s
!-----------------------------------------------

     CHARACTER ( LEN = 80 ) :: array_name

!  deallocate workspace

     CALL SLBLT_terminate( data%slblt_data, control, inform )

!  deallocate any internal problem arrays

     array_name = 'slblt: data%matrix%ptr'
     CALL SPACE_dealloc_array( data%matrix%ptr,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        out = control%error )
!       bad_alloc = inform%bad_alloc, out = control%error )
!     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'slblt: data%matrix%row'
     CALL SPACE_dealloc_array( data%matrix%row,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        out = control%error )
!       bad_alloc = inform%bad_alloc, out = control%error )
!     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'slblt: data%matrix%col'
     CALL SPACE_dealloc_array( data%matrix%col,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        out = control%error )
!       bad_alloc = inform%bad_alloc, out = control%error )
!     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'slblt: data%matrix%val'
     CALL SPACE_dealloc_array( data%matrix%val,                                &
        inform%status, inform%alloc_status, array_name = array_name,           &
        out = control%error )
!       bad_alloc = inform%bad_alloc, out = control%error )
!     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     array_name = 'slblt: data%matrix%type'
     CALL SPACE_dealloc_array( data%matrix%type,                               &
        inform%status, inform%alloc_status, array_name = array_name,           &
        out = control%error )
!       bad_alloc = inform%bad_alloc, out = control%error )
!     IF ( control%deallocate_error_fatal .AND. inform%status /= 0 ) RETURN

     RETURN

!  End of subroutine SLBLT_full_terminate

     END SUBROUTINE SLBLT_full_terminate

!-*-*-  s l b l t _ a n a l y s e _ m a t r i x   S U B R O U T I N E  -*-*-*-

    SUBROUTINE slblt_analyse_smt( matrix, data, control, inform, PERM )

!  high-level analyse phase: analyse the sparsity pattern of the symmetric
!  matrix A, stored in any of the GALAHAD formats in matrix (see SMT),
!  and prepare for its factorization by SLBLT_factorize

!  Arguments:

!   matrix  holds A. Only the lower triangle need be provided; entries
!           in the upper triangle are treated as their lower-triangular
!           counterparts. The components n, type and, as appropriate for
!           the storage scheme, ne, row, col and ptr must be set. The
!           value component val is not needed
!   data    private internal data
!   control a structure containing control information. See preamble
!   inform  a structure containing output information. See preamble
!   PERM    if present, PERM(i), i = 1, ..., n, gives the position of
!           variable i in the required pivot order. Otherwise the order
!           is chosen as specified by control%ordering

!  Dummy arguments

      TYPE ( SMT_type ), INTENT( IN ) :: matrix
      TYPE ( SLBLT_data_type ), INTENT( INOUT ) :: data
      TYPE ( SLBLT_control_type ), INTENT( IN ) :: control
      TYPE ( SLBLT_inform_type ), INTENT( INOUT ) :: inform
      INTEGER ( KIND = ip_ ), INTENT( IN ), OPTIONAL,                         &
                                            DIMENSION( matrix%n ) :: PERM

!  Local variables

      INTEGER ( KIND = ip_ ) :: i, j, n, rowi, coli
      INTEGER ( KIND = long_ ) :: k, ne
      CHARACTER ( LEN = 80 ) :: array_name
      TYPE ( SLBLT_control_type ) :: control_perm
      INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: order

!  discard any previous analysis and factorization

      data%analysed = .FALSE. ; data%factorized = .FALSE.
      n = matrix%n
      inform%status = GALAHAD_ok
      inform%alloc_status = 0 ; inform%bad_alloc = REPEAT( ' ', 80 )
      IF ( n < 0 ) THEN
        inform%status = GALAHAD_error_restrictions ; GO TO 900
      END IF

!  find the number of entries for the given storage scheme

      SELECT CASE ( SMT_get( matrix%type ) )
      CASE ( 'COORDINATE' )
        ne = INT( matrix%ne, KIND = long_ )
      CASE ( 'SPARSE_BY_ROWS', 'SPARSE_BY_COLUMNS' )
        ne = INT( matrix%ptr( n + 1 ) - 1, KIND = long_ )
      CASE ( 'DENSE' )
        ne = INT( n, KIND = long_ ) * INT( n + 1, KIND = long_ ) / 2_long_
      CASE ( 'DIAGONAL' )
        ne = INT( n, KIND = long_ )
      CASE DEFAULT
        inform%status = GALAHAD_error_unknown_storage ; GO TO 900
      END SELECT
      IF ( ne < 0 .OR. ne > INT( HUGE( 1_ip_ ), KIND = long_ ) ) THEN
        inform%status = GALAHAD_error_restrictions ; GO TO 900
      END IF

!  record the lower-triangular coordinates of the entries, in the order that
!  they appear in matrix%val (so that matrix%val may later be passed
!  unaltered to the factorization)

      array_name = 'slblt: data%row'
      CALL SPACE_resize_array( INT( MAX( ne, 1_long_ ), KIND = ip_ ),          &
             data%row, inform%status,                                          &
             inform%alloc_status, array_name = array_name,                     &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900
      array_name = 'slblt: data%col'
      CALL SPACE_resize_array( INT( MAX( ne, 1_long_ ), KIND = ip_ ),          &
             data%col, inform%status,                                          &
             inform%alloc_status, array_name = array_name,                     &
             bad_alloc = inform%bad_alloc, out = control%error )
      IF ( inform%status /= GALAHAD_ok ) GO TO 900

      SELECT CASE ( SMT_get( matrix%type ) )
      CASE ( 'COORDINATE' )
        data%row( : ne ) = matrix%row( : ne )
        data%col( : ne ) = matrix%col( : ne )
      CASE ( 'SPARSE_BY_ROWS' )
        DO i = 1, n
          DO k = matrix%ptr( i ), matrix%ptr( i + 1 ) - 1
            data%row( k ) = i
            data%col( k ) = matrix%col( k )
          END DO
        END DO
      CASE ( 'SPARSE_BY_COLUMNS' )
        DO j = 1, n
          DO k = matrix%ptr( j ), matrix%ptr( j + 1 ) - 1
            data%row( k ) = matrix%row( k )
            data%col( k ) = j
          END DO
        END DO
      CASE ( 'DENSE' )
        k = 0
        DO i = 1, n
          DO j = 1, i
            k = k + 1
            data%row( k ) = i
            data%col( k ) = j
          END DO
        END DO
      CASE ( 'DIAGONAL' )
        DO i = 1, n
          data%row( i ) = i
          data%col( i ) = i
        END DO
      END SELECT

!  move any upper-triangular entries to the lower triangle

      DO k = 1, ne
        rowi = data%row( k ) ; coli = data%col( k )
        IF ( rowi < coli ) THEN
          data%row( k ) = coli ; data%col( k ) = rowi
        END IF
      END DO

!  analyse the matrix, using the pivot order PERM if it is provided

      IF ( PRESENT( PERM ) ) THEN
        array_name = 'slblt: order'
        CALL SPACE_resize_array( MAX( n, 1 ), order, inform%status,            &
               inform%alloc_status, array_name = array_name,                   &
               bad_alloc = inform%bad_alloc, out = control%error )
        IF ( inform%status /= GALAHAD_ok ) GO TO 900
        order( : n ) = PERM( : n )
        control_perm = control
        control_perm%ordering = 0
        CALL slblt_analyse_coord_precision( n, ne, data%row, data%col,         &
                                            data%akeep, control_perm, inform,  &
                                            order = order )
        array_name = 'slblt: order'
        CALL SPACE_dealloc_array( order, i, inform%alloc_status,               &
               array_name = array_name, out = control%error )
      ELSE
        CALL slblt_analyse_coord_precision( n, ne, data%row, data%col,         &
                                            data%akeep, control, inform )
      END IF
      IF ( inform%status < 0 ) RETURN
      data%n = n ; data%ne = ne
      data%analysed = .TRUE.
      RETURN

!  error returns

  900 CONTINUE
      IF ( control%error > 0 .AND. control%print_level >= 0 )                  &
        WRITE( control%error, "( ' Error return from SLBLT_analyse, status = ',&
       &  I0 )" ) inform%status
      RETURN

!  End of subroutine slblt_analyse_smt

    END SUBROUTINE slblt_analyse_smt

!-*-*-*-*-*-  S L B L T _ f a c t o r i z e   S U B R O U T I N E  -*-*-*-*-*-*-

    SUBROUTINE SLBLT_factorize( matrix, data, control, inform )

!  high-level factorize phase: factorize the matrix A whose pattern was
!  analysed by a previous call to SLBLT_analyse

!  Arguments:

!   matrix  holds A. The components set for SLBLT_analyse must not have
!           been altered in the interim, and the values of the entries
!           must be in matrix%val
!   data    private internal data
!   control a structure containing control information. See preamble
!   inform  a structure containing output information. See preamble.
!           A Cholesky (LL^T) factorization is sought if control%posdef
!           is .TRUE., and an LDL^T factorization otherwise

!  Dummy arguments

      TYPE ( SMT_type ), INTENT( IN ) :: matrix
      TYPE ( SLBLT_data_type ), INTENT( INOUT ) :: data
      TYPE ( SLBLT_control_type ), INTENT( IN ) :: control
      TYPE ( SLBLT_inform_type ), INTENT( INOUT ) :: inform

!  Local variables

      REAL ( KIND = rp_ ), DIMENSION( 1 ) :: no_val

      data%factorized = .FALSE.
      IF ( .NOT. data%analysed ) THEN
        inform%status = GALAHAD_error_call_order ; GO TO 900
      END IF
      IF ( matrix%n /= data%n ) THEN
        inform%status = GALAHAD_error_restrictions ; GO TO 900
      END IF
      IF ( data%ne > 0 ) THEN
        IF ( SIZE( matrix%val, KIND = long_ ) < data%ne ) THEN
          inform%status = GALAHAD_error_restrictions ; GO TO 900
        END IF
      END IF
!  factorize the matrix; the values are stored in the order recorded by
!  SLBLT_analyse, i.e., as they appear in matrix%val

      IF ( data%ne > 0 ) THEN
        CALL slblt_factor_ptr64_precision( control%posdef,                     &
                                           matrix%val( : data%ne ),            &
                                           data%akeep, data%fkeep, control,    &
                                           inform )
      ELSE
        no_val = zero
        CALL slblt_factor_ptr64_precision( control%posdef, no_val,             &
                                           data%akeep, data%fkeep, control,    &
                                           inform )
      END IF
      IF ( inform%status < 0 ) RETURN
      data%factorized = .TRUE.
      RETURN

!  error returns

  900 CONTINUE
      IF ( control%error > 0 .AND. control%print_level >= 0 )                  &
        WRITE( control%error, "( ' Error return from SLBLT_factorize, ',       &
       &  'status = ', I0 )" ) inform%status
      RETURN

!  End of subroutine SLBLT_factorize

    END SUBROUTINE SLBLT_factorize

!-*-*-*-*-*-*-*-  slblt_solve_matrix_one   S U B R O U T I N E  -*-*-*-*-*-*-*-

    SUBROUTINE slblt_solve_matrix_one( matrix, X, data, control, inform )

!  high-level solve phase: solve A x = b using the factors from
!  SLBLT_factorize

!  Arguments:

!   matrix  holds A. It is not used at present, but is retained for
!           compatibility with SLS (and for possible future refinement)
!   X       on entry, the right-hand side b; on exit, the solution x
!   data    private internal data
!   control a structure containing control information. See preamble
!   inform  a structure containing output information. See preamble

!  Dummy arguments

      TYPE ( SMT_type ), INTENT( IN ) :: matrix
      REAL ( KIND = rp_ ), INTENT( INOUT ), DIMENSION( : ) :: X
      TYPE ( SLBLT_data_type ), INTENT( INOUT ) :: data
      TYPE ( SLBLT_control_type ), INTENT( IN ) :: control
      TYPE ( SLBLT_inform_type ), INTENT( INOUT ) :: inform

      IF ( .NOT. data%factorized ) THEN
        inform%status = GALAHAD_error_call_order ; GO TO 900
      END IF
      IF ( matrix%n /= data%n .OR. SIZE( X ) < data%n ) THEN
        inform%status = GALAHAD_error_restrictions ; GO TO 900
      END IF
      IF ( data%n == 0 ) THEN
        inform%status = GALAHAD_ok ; RETURN
      END IF
      CALL slblt_solve_one_precision( X, data%akeep, data%fkeep, control,      &
                                      inform )
      RETURN

!  error returns

  900 CONTINUE
      IF ( control%error > 0 .AND. control%print_level >= 0 )                  &
        WRITE( control%error, "( ' Error return from SLBLT_solve, status = ',  &
       &  I0 )" ) inform%status
      RETURN

!  End of subroutine slblt_solve_matrix_one

    END SUBROUTINE slblt_solve_matrix_one

!-*-*-*-*-*-*-  slblt_solve_matrix_mult   S U B R O U T I N E  -*-*-*-*-*-*-*-

    SUBROUTINE slblt_solve_matrix_mult( matrix, X, data, control, inform )

!  high-level solve phase: solve A X = B using the factors from
!  SLBLT_factorize

!  Arguments:

!   matrix  holds A. It is not used at present, but is retained for
!           compatibility with SLS (and for possible future refinement)
!   X       on entry, the right-hand sides B; on exit, the solutions X
!   data    private internal data
!   control a structure containing control information. See preamble
!   inform  a structure containing output information. See preamble

!  Dummy arguments

      TYPE ( SMT_type ), INTENT( IN ) :: matrix
      REAL ( KIND = rp_ ), INTENT( INOUT ), DIMENSION( : , : ) :: X
      TYPE ( SLBLT_data_type ), INTENT( INOUT ) :: data
      TYPE ( SLBLT_control_type ), INTENT( IN ) :: control
      TYPE ( SLBLT_inform_type ), INTENT( INOUT ) :: inform

!  Local variables

      INTEGER ( KIND = ip_ ) :: nrhs, ldx

      IF ( .NOT. data%factorized ) THEN
        inform%status = GALAHAD_error_call_order ; GO TO 900
      END IF
      ldx = INT( SIZE( X, 1 ), KIND = ip_ )
      nrhs = INT( SIZE( X, 2 ), KIND = ip_ )
      IF ( matrix%n /= data%n .OR. ldx < data%n ) THEN
        inform%status = GALAHAD_error_restrictions ; GO TO 900
      END IF
      IF ( data%n == 0 .OR. nrhs == 0 ) THEN
        inform%status = GALAHAD_ok ; RETURN
      END IF
      CALL slblt_solve_mult_precision( nrhs, X, ldx, data%akeep, data%fkeep,   &
                                       control, inform )
      RETURN

!  error returns

  900 CONTINUE
      IF ( control%error > 0 .AND. control%print_level >= 0 )                  &
        WRITE( control%error, "( ' Error return from SLBLT_solve, status = ',  &
       &  I0 )" ) inform%status
      RETURN

!  End of subroutine slblt_solve_matrix_mult

    END SUBROUTINE slblt_solve_matrix_mult

!-*-*-*-*-*-*-  S L B L T _ e n q u i r e   S U B R O U T I N E  -*-*-*-*-*-*-*-

    SUBROUTINE SLBLT_enquire( data, inform, PERM, PIVOTS, D, PERTURBATION )

!  return details of the factorization P L B L^T P^T of A, where
!  P is a permutation, L unit lower triangular and B block diagonal

!  Arguments:

!   data    private internal data
!   inform  a structure containing output information. See preamble
!   PERM    if present, PERM(i) gives the position of variable i in the
!           pivot order selected by SLBLT_analyse
!   PIVOTS  if present, PIVOTS(i) gives the index of the i-th pivot, with
!           its sign negative if it is part of a 2x2 block (indefinite
!           factorizations only)
!   D       if present, the diagonal entries of B^{-1} are returned in
!           D(1,i), i = 1, ..., n and the off-diagonal entries of B^{-1}
!           in D(2,i), i = 1, ..., n-1. For a positive-definite
!           factorization, D(1,:) contains the diagonal entries returned
!           by SLBLT_enquire_posdef and D(2,:) = 0
!   PERTURBATION  if present, the diagonal perturbations made during the
!           factorization; these are always zero for SLBLT

!  Dummy arguments

      TYPE ( SLBLT_data_type ), INTENT( INOUT ) :: data
      TYPE ( SLBLT_inform_type ), INTENT( INOUT ) :: inform
      INTEGER ( KIND = ip_ ), INTENT( OUT ), OPTIONAL,                         &
                                             DIMENSION( data%n ) :: PERM
      INTEGER ( KIND = ip_ ), INTENT( OUT ), OPTIONAL,                         &
                                             DIMENSION( data%n ) :: PIVOTS
      REAL ( KIND = rp_ ), INTENT( OUT ), OPTIONAL,                            &
                                          DIMENSION( 2, data%n ) :: D
      REAL ( KIND = rp_ ), INTENT( OUT ), OPTIONAL,                            &
                                          DIMENSION( data%n ) :: PERTURBATION

!  Local variables

      INTEGER ( KIND = ip_ ) :: i, ip
      TYPE ( SLBLT_control_type ) :: control
      INTEGER ( KIND = ip_ ), ALLOCATABLE, DIMENSION( : ) :: piv_order

      IF ( .NOT. data%factorized ) THEN
        inform%status = GALAHAD_error_call_order ; RETURN
      END IF
      inform%status = GALAHAD_ok
      IF ( PRESENT( PERM ) ) THEN
        DO i = 1, data%n
          PERM( data%akeep%invp( i ) ) = i
        END DO
      END IF
      IF ( PRESENT( PERTURBATION ) ) PERTURBATION( : data%n ) = zero
      IF ( data%n == 0 ) RETURN

!  positive-definite case

      IF ( data%fkeep%pos_def ) THEN
        IF ( PRESENT( PIVOTS ) ) THEN
          inform%status = GALAHAD_error_access_pivots ; RETURN
        END IF
        IF ( PRESENT( D ) ) THEN
          CALL slblt_enquire_posdef_precision( data%akeep, data%fkeep,         &
                                               control, inform, D( 1, : ) )
          D( 2, : ) = zero
        END IF

!  indefinite case

      ELSE
        IF ( PRESENT( PIVOTS ) ) THEN
          ALLOCATE( piv_order( data%n ), STAT = inform%alloc_status )
          IF ( inform%alloc_status /= 0 ) THEN
            inform%status = GALAHAD_error_allocate
            inform%bad_alloc = 'slblt: piv_order' ; RETURN
          END IF
          IF ( PRESENT( D ) ) THEN
            CALL slblt_enquire_indef_precision( data%akeep, data%fkeep,        &
                                                control, inform,               &
                                                piv_order = piv_order, d = D )
          ELSE
            CALL slblt_enquire_indef_precision( data%akeep, data%fkeep,        &
                                                control, inform,               &
                                                piv_order = piv_order )
          END IF
          IF ( inform%status == GALAHAD_ok ) THEN
            DO i = 1, data%n
              ip = piv_order( i )
              IF ( ip > 0 ) THEN
                PIVOTS( ip ) = i
              ELSE
                PIVOTS( - ip ) = - i
              END IF
            END DO
          END IF
          DEALLOCATE( piv_order, STAT = inform%alloc_status )
        ELSE IF ( PRESENT( D ) ) THEN
          CALL slblt_enquire_indef_precision( data%akeep, data%fkeep,          &
                                              control, inform, d = D )
        END IF
      END IF
      RETURN

!  End of subroutine SLBLT_enquire

    END SUBROUTINE SLBLT_enquire

!-*-*-*-*-*-*-  S L B L T _ a l t e r _ d   S U B R O U T I N E  -*-*-*-*-*-*-*-

    SUBROUTINE SLBLT_alter_d( data, D, inform )

!  alter the block-diagonal matrix B in the factorization P L B L^T P^T
!  of A (indefinite factorizations only)

!  Arguments:

!   data    private internal data
!   D       the diagonal entries of the new B^{-1} must be in D(1,i),
!           i = 1, ..., n and the off-diagonal entries in D(2,i),
!           i = 1, ..., n-1
!   inform  a structure containing output information. See preamble

!  Dummy arguments

      TYPE ( SLBLT_data_type ), INTENT( INOUT ) :: data
      REAL ( KIND = rp_ ), INTENT( IN ), DIMENSION( 2, data%n ) :: D
      TYPE ( SLBLT_inform_type ), INTENT( INOUT ) :: inform

!  Local variables

      TYPE ( SLBLT_control_type ) :: control

      IF ( .NOT. data%factorized ) THEN
        inform%status = GALAHAD_error_call_order ; RETURN
      END IF
      IF ( data%n == 0 ) THEN
        inform%status = GALAHAD_ok ; RETURN
      END IF
      CALL slblt_alter_precision( D, data%akeep, data%fkeep, control, inform )
      RETURN

!  End of subroutine SLBLT_alter_d

    END SUBROUTINE SLBLT_alter_d

!-*-*-  s l b l t _ p a r t _ s o l v e _ o n e   S U B R O U T I N E  -*-*-*-

    SUBROUTINE slblt_part_solve_one( part, X, data, control, inform )

!  solve one of P L x = b ('L'), B x = b ('D' or 'B'), L^T P^T x = b ('U')
!  or, for positive-definite A, P L sqrt(B) x = b ('S')

!  Arguments:

!   part    one of 'L', 'D' (or 'B'), 'U' or 'S', as above
!   X       on entry, the right-hand side b; on exit, the solution x
!   data    private internal data
!   control a structure containing control information. See preamble
!   inform  a structure containing output information. See preamble

!  Dummy arguments

      CHARACTER ( LEN = 1 ), INTENT( IN ) :: part
      REAL ( KIND = rp_ ), INTENT( INOUT ), DIMENSION( : ) :: X
      TYPE ( SLBLT_data_type ), INTENT( INOUT ) :: data
      TYPE ( SLBLT_control_type ), INTENT( IN ) :: control
      TYPE ( SLBLT_inform_type ), INTENT( INOUT ) :: inform

!  Local variables

      INTEGER ( KIND = ip_ ) :: job

      CALL slblt_part_job( part, data, job, inform )
      IF ( inform%status /= GALAHAD_ok .OR. job < 0 ) RETURN
      IF ( SIZE( X ) < data%n ) THEN
        inform%status = GALAHAD_error_restrictions ; RETURN
      END IF
      CALL slblt_solve_one_precision( X, data%akeep, data%fkeep, control,      &
                                      inform, job = job )
      RETURN

!  End of subroutine slblt_part_solve_one

    END SUBROUTINE slblt_part_solve_one

!-*-*-  s l b l t _ p a r t _ s o l v e _ m u l t   S U B R O U T I N E  -*-*-*-

    SUBROUTINE slblt_part_solve_mult( part, X, data, control, inform )

!  as slblt_part_solve_one, but for the multiple right-hand sides in the
!  columns of X

!  Dummy arguments

      CHARACTER ( LEN = 1 ), INTENT( IN ) :: part
      REAL ( KIND = rp_ ), INTENT( INOUT ), DIMENSION( : , : ) :: X
      TYPE ( SLBLT_data_type ), INTENT( INOUT ) :: data
      TYPE ( SLBLT_control_type ), INTENT( IN ) :: control
      TYPE ( SLBLT_inform_type ), INTENT( INOUT ) :: inform

!  Local variables

      INTEGER ( KIND = ip_ ) :: job, nrhs, ldx

      CALL slblt_part_job( part, data, job, inform )
      IF ( inform%status /= GALAHAD_ok .OR. job < 0 ) RETURN
      ldx = INT( SIZE( X, 1 ), KIND = ip_ )
      nrhs = INT( SIZE( X, 2 ), KIND = ip_ )
      IF ( ldx < data%n ) THEN
        inform%status = GALAHAD_error_restrictions ; RETURN
      END IF
      IF ( nrhs == 0 ) RETURN
      CALL slblt_solve_mult_precision( nrhs, X, ldx, data%akeep, data%fkeep,   &
                                       control, inform, job = job )
      RETURN

!  End of subroutine slblt_part_solve_mult

    END SUBROUTINE slblt_part_solve_mult

!-*-*-*-*-*-  s l b l t _ p a r t _ j o b   S U B R O U T I N E  -*-*-*-*-*-*-

    SUBROUTINE slblt_part_job( part, data, job, inform )

!  map the part of a partial solve to the corresponding SLBLT solve job.
!  job < 0 indicates that there is nothing to do (an identity solve)

!  Dummy arguments

      CHARACTER ( LEN = 1 ), INTENT( IN ) :: part
      TYPE ( SLBLT_data_type ), INTENT( IN ) :: data
      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: job
      TYPE ( SLBLT_inform_type ), INTENT( INOUT ) :: inform

      job = - 1
      IF ( .NOT. data%factorized ) THEN
        inform%status = GALAHAD_error_call_order ; RETURN
      END IF
      inform%status = GALAHAD_ok
      IF ( data%n == 0 ) RETURN
      SELECT CASE ( part )
      CASE ( 'L', 'l' )
        job = SLBLT_SOLVE_JOB_FWD
      CASE ( 'U', 'u' )
        job = SLBLT_SOLVE_JOB_BWD
      CASE ( 'D', 'd', 'B', 'b' )

!  for a positive-definite factorization, B = I

        IF ( .NOT. data%fkeep%pos_def ) job = SLBLT_SOLVE_JOB_DIAG
      CASE ( 'S', 's' )
        IF ( data%fkeep%pos_def ) THEN
          job = SLBLT_SOLVE_JOB_FWD
        ELSE
          inform%status = GALAHAD_error_factorization_type
        END IF
      CASE DEFAULT
        inform%status = GALAHAD_error_restrictions
      END SELECT
      RETURN

!  End of subroutine slblt_part_job

    END SUBROUTINE slblt_part_job

! -----------------------------------------------------------------------------
! =============================================================================
! -----------------------------------------------------------------------------
!              specific interfaces to make calls from C easier
! -----------------------------------------------------------------------------
! =============================================================================
! -----------------------------------------------------------------------------

!-  G A L A H A D - S L B L T _ a n a l y s e _ m a t r i x  S U B R O U T I N E

    SUBROUTINE SLBLT_analyse_matrix( control, data, status, n, matrix_type,    &
                                     matrix_ne, matrix_row, matrix_col,        &
                                     matrix_ptr )

!  import structural matrix data into internal storage, and analyse the
!  structure prior to factorization

!  Arguments:

!   control a structure containing control information. See preamble
!   data    a scalar variable of type SLBLT_full_data_type used for internal
!           data
!   status  a scalar variable of type default integer that indicates the
!           success or otherwise of the import and analysis. Possible values
!           are those of inform%status from SLBLT_analyse, together with
!           GALAHAD_error_optional if an array required for the given storage
!           scheme is absent
!   n       the number of rows (and columns) of the matrix A
!   matrix_type a character string that specifies the storage scheme used
!           for A. It should be one of 'coordinate', 'sparse_by_rows',
!           'sparse_by_columns', 'dense' or 'diagonal'; lower or upper case
!           variants are allowed
!   matrix_ne the number of entries in the lower triangular part of A in the
!           sparse co-ordinate storage scheme. It need not be set for any of
!           the other schemes
!   matrix_row the row indices of the lower triangular part of A in the
!           sparse co-ordinate storage scheme, or the row indices of each
!           column in the sparse column-wise scheme. It need not be set for
!           the other schemes, and may then be of length 0
!   matrix_col the column indices of the lower triangular part of A in the
!           sparse co-ordinate storage scheme, or of each row in the sparse
!           row-wise scheme. It need not be set for the other schemes, and
!           may then be of length 0
!   matrix_ptr an array of dimension n+1 that holds the starting position of
!           each row (sparse row-wise scheme) or column (sparse column-wise
!           scheme) of the lower triangular part of A, as well as the total
!           number of entries plus one. It need not be set for the other
!           schemes, and may then be of length 0

!  Dummy arguments

      TYPE ( SLBLT_control_type ), INTENT( INOUT ) :: control
      TYPE ( SLBLT_full_data_type ), INTENT( INOUT ) :: data
      INTEGER ( KIND = ip_ ), INTENT( IN ) :: n, matrix_ne
      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status
      CHARACTER ( LEN = * ), INTENT( IN ) :: matrix_type
      INTEGER ( KIND = ip_ ), DIMENSION( : ), OPTIONAL,                        &
                                              INTENT( IN ) :: matrix_row
      INTEGER ( KIND = ip_ ), DIMENSION( : ), OPTIONAL,                        &
                                              INTENT( IN ) :: matrix_col
      INTEGER ( KIND = ip_ ), DIMENSION( : ), OPTIONAL,                        &
                                              INTENT( IN ) :: matrix_ptr

!  Local variables

      INTEGER ( KIND = ip_ ) :: ne
      CHARACTER ( LEN = LEN( matrix_type ) ) :: upper_type
      CHARACTER ( LEN = 80 ) :: array_name

!  copy control to data

      data%slblt_control = control
      data%slblt_inform%status = GALAHAD_ok
      data%slblt_inform%alloc_status = 0
      data%slblt_inform%bad_alloc = REPEAT( ' ', 80 )
      IF ( n < 0 ) THEN
        data%slblt_inform%status = GALAHAD_error_restrictions ; GO TO 900
      END IF

!  set A appropriately in the smt storage type

      data%matrix%n = n ; data%matrix%m = n
      upper_type = matrix_type
      CALL STRING_upper_word( upper_type )
      SELECT CASE ( TRIM( upper_type ) )
      CASE ( 'COORDINATE' )
        IF ( .NOT. ( PRESENT( matrix_row ) .AND. PRESENT( matrix_col ) ) ) THEN
          data%slblt_inform%status = GALAHAD_error_optional ; GO TO 900
        END IF
        IF ( matrix_ne < 0 ) THEN
          data%slblt_inform%status = GALAHAD_error_restrictions ; GO TO 900
        END IF
        CALL SMT_put( data%matrix%type, 'COORDINATE',                          &
                      data%slblt_inform%alloc_status )
        IF ( data%slblt_inform%alloc_status /= 0 ) GO TO 910
        ne = matrix_ne ; data%matrix%ne = ne

        array_name = 'slblt: data%matrix%row'
        CALL SPACE_resize_array( ne, data%matrix%row,                          &
               data%slblt_inform%status, data%slblt_inform%alloc_status,       &
               array_name = array_name,                                        &
               bad_alloc = data%slblt_inform%bad_alloc, out = control%error )
        IF ( data%slblt_inform%status /= GALAHAD_ok ) GO TO 900

        array_name = 'slblt: data%matrix%col'
        CALL SPACE_resize_array( ne, data%matrix%col,                          &
               data%slblt_inform%status, data%slblt_inform%alloc_status,       &
               array_name = array_name,                                        &
               bad_alloc = data%slblt_inform%bad_alloc, out = control%error )
        IF ( data%slblt_inform%status /= GALAHAD_ok ) GO TO 900

        IF ( data%f_indexing ) THEN
          data%matrix%row( : ne ) = matrix_row( : ne )
          data%matrix%col( : ne ) = matrix_col( : ne )
        ELSE
          data%matrix%row( : ne ) = matrix_row( : ne ) + 1
          data%matrix%col( : ne ) = matrix_col( : ne ) + 1
        END IF

      CASE ( 'SPARSE_BY_ROWS', 'SPARSE_BY_COLUMNS' )
        IF ( TRIM( upper_type ) == 'SPARSE_BY_ROWS' ) THEN
          IF ( .NOT. ( PRESENT( matrix_ptr ) .AND. PRESENT( matrix_col ) ) )   &
              THEN
            data%slblt_inform%status = GALAHAD_error_optional ; GO TO 900
          END IF
        ELSE
          IF ( .NOT. ( PRESENT( matrix_ptr ) .AND. PRESENT( matrix_row ) ) )   &
              THEN
            data%slblt_inform%status = GALAHAD_error_optional ; GO TO 900
          END IF
        END IF
        CALL SMT_put( data%matrix%type, TRIM( upper_type ),                    &
                      data%slblt_inform%alloc_status )
        IF ( data%slblt_inform%alloc_status /= 0 ) GO TO 910
        IF ( data%f_indexing ) THEN
          ne = matrix_ptr( n + 1 ) - 1
        ELSE
          ne = matrix_ptr( n + 1 )
        END IF
        IF ( ne < 0 ) THEN
          data%slblt_inform%status = GALAHAD_error_restrictions ; GO TO 900
        END IF
        data%matrix%ne = ne

        array_name = 'slblt: data%matrix%ptr'
        CALL SPACE_resize_array( n + 1_ip_, data%matrix%ptr,                   &
               data%slblt_inform%status, data%slblt_inform%alloc_status,       &
               array_name = array_name,                                        &
               bad_alloc = data%slblt_inform%bad_alloc, out = control%error )
        IF ( data%slblt_inform%status /= GALAHAD_ok ) GO TO 900
        IF ( data%f_indexing ) THEN
          data%matrix%ptr( : n + 1 ) = matrix_ptr( : n + 1 )
        ELSE
          data%matrix%ptr( : n + 1 ) = matrix_ptr( : n + 1 ) + 1
        END IF

        IF ( TRIM( upper_type ) == 'SPARSE_BY_ROWS' ) THEN
          array_name = 'slblt: data%matrix%col'
          CALL SPACE_resize_array( ne, data%matrix%col,                        &
                 data%slblt_inform%status, data%slblt_inform%alloc_status,     &
                 array_name = array_name,                                      &
                 bad_alloc = data%slblt_inform%bad_alloc, out = control%error )
          IF ( data%slblt_inform%status /= GALAHAD_ok ) GO TO 900
          IF ( data%f_indexing ) THEN
            data%matrix%col( : ne ) = matrix_col( : ne )
          ELSE
            data%matrix%col( : ne ) = matrix_col( : ne ) + 1
          END IF
        ELSE
          array_name = 'slblt: data%matrix%row'
          CALL SPACE_resize_array( ne, data%matrix%row,                        &
                 data%slblt_inform%status, data%slblt_inform%alloc_status,     &
                 array_name = array_name,                                      &
                 bad_alloc = data%slblt_inform%bad_alloc, out = control%error )
          IF ( data%slblt_inform%status /= GALAHAD_ok ) GO TO 900
          IF ( data%f_indexing ) THEN
            data%matrix%row( : ne ) = matrix_row( : ne )
          ELSE
            data%matrix%row( : ne ) = matrix_row( : ne ) + 1
          END IF
        END IF

      CASE ( 'DENSE' )
        CALL SMT_put( data%matrix%type, 'DENSE',                               &
                      data%slblt_inform%alloc_status )
        IF ( data%slblt_inform%alloc_status /= 0 ) GO TO 910
        data%matrix%ne = ( n * ( n + 1 ) ) / 2

      CASE ( 'DIAGONAL' )
        CALL SMT_put( data%matrix%type, 'DIAGONAL',                            &
                      data%slblt_inform%alloc_status )
        IF ( data%slblt_inform%alloc_status /= 0 ) GO TO 910
        data%matrix%ne = n

      CASE DEFAULT
        data%slblt_inform%status = GALAHAD_error_unknown_storage
        GO TO 900
      END SELECT

!  provide space for the values of A

      array_name = 'slblt: data%matrix%val'
      CALL SPACE_resize_array( data%matrix%ne, data%matrix%val,                &
             data%slblt_inform%status, data%slblt_inform%alloc_status,         &
             array_name = array_name, bad_alloc = data%slblt_inform%bad_alloc, &
             out = control%error )
      IF ( data%slblt_inform%status /= GALAHAD_ok ) GO TO 900

!  analyse the sparsity structure of the matrix prior to factorization

      CALL SLBLT_analyse( data%matrix, data%slblt_data, data%slblt_control,    &
                          data%slblt_inform )
      status = data%slblt_inform%status
      RETURN

!  error returns

  910 CONTINUE
      data%slblt_inform%status = GALAHAD_error_allocate
      data%slblt_inform%bad_alloc = 'slblt: data%matrix%type'
  900 CONTINUE
      status = data%slblt_inform%status
      RETURN

!  End of subroutine SLBLT_analyse_matrix

    END SUBROUTINE SLBLT_analyse_matrix

!-*- G A L A H A D - S L B L T _ r e s e t _ c o n t r o l  S U B R O U T I N E

    SUBROUTINE SLBLT_reset_control( control, data, status )

!  reset control parameters after import if required.

!  Arguments:

!   control a structure containing control information. See preamble
!   data    a scalar variable of type SLBLT_full_data_type used for internal
!           data
!   status  a scalar variable of type default integer that is set to
!           GALAHAD_ok

!  Dummy arguments

      TYPE ( SLBLT_control_type ), INTENT( IN ) :: control
      TYPE ( SLBLT_full_data_type ), INTENT( INOUT ) :: data
      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status

!  set control in internal data

      data%slblt_control = control

!  flag a successful call

      status = GALAHAD_ok
      RETURN

!  End of subroutine SLBLT_reset_control

    END SUBROUTINE SLBLT_reset_control

!-*-*-  S L B L T _ f a c t o r i z e _ m a t r i x   S U B R O U T I N E  -*-*-

    SUBROUTINE SLBLT_factorize_matrix( data, status, matrix_val )

!  factorize the matrix A

!  Arguments:

!   data    a scalar variable of type SLBLT_full_data_type used for internal
!           data
!   status  a scalar variable of type default integer that indicates the
!           success or otherwise of the factorization. Possible values are
!           those of inform%status from SLBLT_factorize
!   matrix_val a rank-one array that holds the values of the lower
!           triangular part of A input in precisely the same order as those
!           for the row and column indices in SLBLT_analyse_matrix

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status
      TYPE ( SLBLT_full_data_type ), INTENT( INOUT ) :: data
      REAL ( KIND = rp_ ), DIMENSION( : ), INTENT( IN ) :: matrix_val

!  save the values of matrix

      IF ( data%matrix%ne > 0 ) THEN
        IF ( SIZE( matrix_val ) < data%matrix%ne ) THEN
          data%slblt_inform%status = GALAHAD_error_restrictions
          status = data%slblt_inform%status
          RETURN
        END IF
        data%matrix%val( : data%matrix%ne ) = matrix_val( : data%matrix%ne )
      END IF

!  factorize the matrix

      CALL SLBLT_factorize( data%matrix, data%slblt_data, data%slblt_control,  &
                            data%slblt_inform )
      status = data%slblt_inform%status
      RETURN

!  End of subroutine SLBLT_factorize_matrix

    END SUBROUTINE SLBLT_factorize_matrix

!-*-  G A L A H A D -  S L B L T _ s o l v e _ s y s t e m   S U B R O U T I N E

    SUBROUTINE SLBLT_solve_system( data, status, SOL )

!  solve the linear system A x = b

!  Arguments:

!   data    a scalar variable of type SLBLT_full_data_type used for internal
!           data
!   status  a scalar variable of type default integer that indicates the
!           success or otherwise of the solve. Possible values are those of
!           inform%status from SLBLT_solve
!   SOL     a rank-one array that holds the right-hand side b on entry, and
!           the solution x on a successful exit

!  Dummy arguments

      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status
      TYPE ( SLBLT_full_data_type ), INTENT( INOUT ) :: data
      REAL ( KIND = rp_ ), INTENT( INOUT ), DIMENSION( : ) :: SOL

!  solve the linear system

      CALL SLBLT_solve( data%matrix, SOL, data%slblt_data, data%slblt_control, &
                        data%slblt_inform )
      status = data%slblt_inform%status
      RETURN

!  End of subroutine SLBLT_solve_system

    END SUBROUTINE SLBLT_solve_system

!-*- G A L A H A D - S L B L T _ p a r t i a l _ s o l v e  S U B R O U T I N E

    SUBROUTINE SLBLT_partial_solve( part, data, status, SOL )

!  given the factorization A = P L B L^T P^T, solve one of the linear systems
!  M x = b, where M is P L ('L'), B ('D' or 'B'), L^T P^T ('U') or, for
!  positive-definite A, P L sqrt(B) ('S')

!  Arguments:

!   part    one of 'L', 'D', 'B', 'U' or 'S', as above, in lower or upper case
!   data    a scalar variable of type SLBLT_full_data_type used for internal
!           data
!   status  a scalar variable of type default integer that indicates the
!           success or otherwise of the solve. Possible values are those of
!           inform%status from SLBLT_part_solve
!   SOL     a rank-one array that holds the right-hand side b on entry, and
!           the solution x on a successful exit

!  Dummy arguments

      CHARACTER ( LEN = 1 ), INTENT( IN ) :: part
      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status
      TYPE ( SLBLT_full_data_type ), INTENT( INOUT ) :: data
      REAL ( KIND = rp_ ), INTENT( INOUT ), DIMENSION( : ) :: SOL

!  Local variables

      CHARACTER ( LEN = 1 ) :: upper_part

!  solve the required system

      upper_part = part
      CALL STRING_upper_word( upper_part )
      CALL SLBLT_part_solve( upper_part, SOL, data%slblt_data,                 &
                             data%slblt_control, data%slblt_inform )
      status = data%slblt_inform%status
      RETURN

!  End of subroutine SLBLT_partial_solve

    END SUBROUTINE SLBLT_partial_solve

!-*-*-  G A L A H A D -  S L B L T _ i n f o r m a t i o n   S U B R O U T I N E

    SUBROUTINE SLBLT_information( data, inform, status )

!  return solver information during or after solution by SLBLT

!  Arguments:

!   data    a scalar variable of type SLBLT_full_data_type used for internal
!           data
!   inform  a structure containing output information. See preamble
!   status  a scalar variable of type default integer that is set to
!           GALAHAD_ok

!  Dummy arguments

      TYPE ( SLBLT_full_data_type ), INTENT( INOUT ) :: data
      TYPE ( SLBLT_inform_type ), INTENT( OUT ) :: inform
      INTEGER ( KIND = ip_ ), INTENT( OUT ) :: status

!  recover inform from internal data

      inform = data%slblt_inform

!  flag a successful call

      status = GALAHAD_ok
      RETURN

!  End of subroutine SLBLT_information

    END SUBROUTINE SLBLT_information


!-*-*-*-*-*-*-*-  c o m p a c t _ m a p   S U B R O U T I N E  -*-*-*-*-*-*-*-

    SUBROUTINE compact_map( n, akeep )

!  the map from the input matrix to its cleaned version has been allocated
!  for the worst case. If it is the identity (the input needed no
!  cleaning), discard it, as the input values may then be used directly;
!  otherwise, if possible, trim it to its actual length

!  Dummy arguments

!   n      (in) the order of the matrix
!   akeep  (inout) the analysis data, holding the cleaned matrix and map

      INTEGER( ip_ ), INTENT( IN ) :: n
      TYPE( SLBLT_akeep_type ), INTENT( INOUT ) :: akeep

!  Local variables

      INTEGER( ip_ ) :: st
      INTEGER( long_ ) :: k, nz
      INTEGER( long_ ), ALLOCATABLE :: map_new( : )

      akeep%map_identity = .FALSE.
      IF ( .NOT. ALLOCATED( akeep%map ) ) RETURN
      nz = akeep%ptr( n + 1 ) - 1
      IF ( akeep%lmap == nz ) THEN
        akeep%map_identity = .TRUE.
        DO k = 1, nz
          IF ( akeep%map( k ) /= k ) THEN
            akeep%map_identity = .FALSE.
            EXIT
          END IF
        END DO
      END IF
      IF ( akeep%map_identity ) THEN
        DEALLOCATE( akeep%map, STAT = st )
        akeep%lmap = 0
      ELSE IF ( SIZE( akeep%map, KIND = long_ ) > akeep%lmap ) THEN
        ALLOCATE( map_new( akeep%lmap ), STAT = st )
        IF ( st == 0 ) THEN
          map_new( 1 : akeep%lmap ) = akeep%map( 1 : akeep%lmap )
          CALL MOVE_ALLOC( map_new, akeep%map )
        END IF
      END IF

!  End of subroutine compact_map

    END SUBROUTINE compact_map

!-*-*-  G A L A H A D - S L B L T _ analyse_ptr32  S U B R O U T I N E  -*-*-

    SUBROUTINE analyse_precision_ptr32( check, n, ptr, row, akeep, control,    &
                                        inform, order, val, topology )

!  provides a wrapper around analyse_precision( ) that copies the
!  32-bit ptr to a 64-bit array before calling the 64-bit version

    IMPLICIT NONE
    LOGICAL, INTENT( IN ) :: check
    INTEGER( KIND = ip_ ), INTENT( IN ) :: n
    INTEGER( KIND = i4_ ), INTENT( IN ) :: ptr( : )
    INTEGER( KIND = ip_ ), INTENT( IN ) :: row( : )
    TYPE( SLBLT_akeep_type ), INTENT( INOUT ) :: akeep
    TYPE( SLBLT_control_type ), INTENT( IN ) :: control
    TYPE( SLBLT_inform_type ), INTENT( OUT ) :: inform
    INTEGER( KIND = ip_ ), OPTIONAL, INTENT( INOUT ) :: order( : )
    REAL( KIND = rp_ ), OPTIONAL, INTENT( IN ) :: val( : )
    TYPE( TOPOLOGY_numa_region ), DIMENSION( : ), OPTIONAL,                    &
                                                  INTENT( IN ) :: topology

!  local variables

    INTEGER( KIND = i8_ ), DIMENSION( : ), ALLOCATABLE :: ptr64

!  copy 32-bit ptr to 64-bit version

    ALLOCATE( ptr64( n + 1 ), stat=inform%alloc_status )
    IF ( inform%alloc_status /= 0 ) THEN
      inform%status = GALAHAD_error_allocate
      akeep%inform = inform
      CALL inform%print_flag( control, 'slblt_analyse' )
      RETURN
    END IF
    ptr64( 1 : n + 1 ) = ptr( 1 : n + 1 )

!  call 64-bit version of routine

    CALL analyse_precision( check, n, ptr64, row, akeep, control, inform,      &
                            order = order, val = val, topology = topology )
    RETURN

    END SUBROUTINE analyse_precision_ptr32

!-*-*-  G A L A H A D - S L B L T _ a n a l y s e   S U B R O U T I N E  -*-*-

    SUBROUTINE analyse_precision( check, n, ptr, row, akeep, control, inform,  &
                                  order, val, topology )

!  analyse phase: matrix entered in CSC format (lower triangle).
!  The user optionally inputs the pivot order. If not, metis called.
!  Structure is then expanded, supervariables are computed and then
!  the assembly tree is constructed and the data structures required
!  by the factorization are set up.

!  There is no checking of the user's data if check = .false.
!  Otherwise, matrix_util routines are used to clean data.

!  see user documentation for full detail on parameters.

    IMPLICIT NONE

!  clean matrix data if check=true (cleaned version stored in akeep)

    LOGICAL, INTENT( IN ) :: check

!  order of A

    INTEGER( KIND = ip_ ), INTENT( IN ) :: n

!  column pointers of A

    INTEGER( KIND = i8_ ), INTENT( IN ) :: ptr( : )

!  row indices of A

    INTEGER( KIND = ip_ ), INTENT( IN ) :: row( : )

!  symbolic factorization output

    TYPE( SLBLT_akeep_type ), INTENT( INOUT ) :: akeep

!  user-supplied options

    TYPE( SLBLT_control_type ), INTENT( IN ) :: control

!  stats/information returned to the user

    TYPE( SLBLT_inform_type ), INTENT( OUT ) :: inform

!  return ordering to user/allow user to supply order

    INTEGER( KIND = ip_ ), OPTIONAL, INTENT( INOUT ) :: order( : )

!  values of A - only required if matching-based ordering requested

    REAL( KIND = rp_ ), OPTIONAL, INTENT( IN ) :: val( : )

!  optionally Specify machine topology to work with

    TYPE( TOPOLOGY_numa_region ), DIMENSION( : ), OPTIONAL,                    &
                                  INTENT( IN ) :: topology

!  local variables

    CHARACTER( LEN = 50 ) :: context !  Procedure name ( used when printing )
    INTEGER( KIND = ip_ ) :: mu_flag !  error flag for matrix_util routines
    INTEGER( KIND = long_ ) :: nz    !  entries in expanded matrix
    INTEGER( KIND = ip_ ) :: st      !  stat parameter
    INTEGER( KIND = ip_ ) :: flag    !  error flag for metis

    INTEGER( KIND = ip_ ), DIMENSION( : ), ALLOCATABLE :: order2

!  col ptrs and row indices for the expanded matrix

    INTEGER( KIND = long_ ), DIMENSION( : ), ALLOCATABLE :: ptr2
    INTEGER( KIND = ip_ ), DIMENSION( : ), ALLOCATABLE :: row2

!  The following are only used for matching-based orderings
!  cleaned values if val is present and checking is required

    REAL( KIND = rp_ ), DIMENSION( : ), ALLOCATABLE :: val_clean

!  expanded matrix if val is present

    REAL( KIND = rp_ ), DIMENSION( : ), ALLOCATABLE :: val2

    INTEGER( KIND = ip_ ) :: mo_flag
    INTEGER( KIND = ip_ ) :: free_flag
    TYPE( slblt_inform_type ) :: inform_default

!  initialise

    context = 'slblt_analyse'
    inform = inform_default
    CALL slblt_free( akeep, free_flag )

!  print status on entry

    CALL control%print_summary_analyse( context )
    IF ( control%print_level >= 1 .AND.                                        &
         control%out >= 0 ) THEN
      WRITE( control%out, '( A, I15 )' )                                       &
            ' n                         =  ', n
    END IF

    akeep%check = check
    akeep%n = n

!  checking of matrix data

    IF ( n < 0 ) THEN
      inform%status = GALAHAD_error_restrictions
      akeep%inform = inform
      CALL inform%print_flag( control, context )
      RETURN
    END IF

!  check if analyse has been run

    IF ( n == 0 ) THEN
      akeep%nnodes = 0
      ALLOCATE( akeep%sptr( 0 ), STAT = st )
      IF ( st /= 0 ) GO TO 490
      akeep%inform = inform
      RETURN
    END IF

!  check control%ordering has a valid value

    IF ( control%ordering < 0 .OR. control%ordering > 3 ) THEN
      inform%status = GALAHAD_error_permutation
      akeep%inform = inform
      CALL inform%print_flag( control, context )
      RETURN
    END IF

!  check val present when expected

    IF ( control%ordering == 2 ) THEN
      IF ( .NOT. PRESENT( val ) ) THEN
        inform%status = GALAHAD_error_optional
        akeep%inform = inform
        CALL inform%print_flag( control, context )
        RETURN
      END IF
    END IF

    st = 0
    IF ( check ) THEN
      ALLOCATE ( akeep%ptr( n + 1 ),STAT = st )
      IF ( st /= 0 ) GO TO 490

      IF ( PRESENT( val ) ) THEN
        CALL MU_clean_cscl_oop( MU_MATRIX_REAL_SYM_INDEF, n, n, ptr, row,      &
                             akeep%ptr, akeep%row, mu_flag, val_in = val,      &
                             val_out = val_clean, lmap = akeep%lmap,           &
                             map = akeep%map, noor = inform%matrix_outrange,   &
                             ndup = inform%matrix_dup )
      ELSE
        CALL MU_clean_cscl_oop( MU_MATRIX_REAL_SYM_INDEF, n, n, ptr, row,      &
                             akeep%ptr, akeep%row, mu_flag, lmap = akeep%lmap, &
                             map = akeep%map, noor = inform%matrix_outrange,   &
                             ndup = inform%matrix_dup )
      END IF
      IF ( mu_flag >= 0 ) CALL compact_map( n, akeep )

!  check for errors

      IF ( mu_flag < 0 ) THEN
        IF ( mu_flag == - 1 ) inform%status = GALAHAD_error_allocate
        IF ( mu_flag == - 5 ) inform%status = GALAHAD_error_restrictions
        IF ( mu_flag == - 6 ) inform%status = GALAHAD_error_restrictions
        IF ( mu_flag == - 10 ) inform%status = GALAHAD_error_restrictions
        akeep%inform = inform
        CALL inform%print_flag( control, context )
        RETURN
      END IF

!  check whether warning needs to be raised. Note: same numbering of
!  positive flags as in matrix_util

      IF ( mu_flag > 0 ) THEN
        inform%status = mu_flag
        CALL inform%print_flag( control, context )
      END IF
      nz = akeep%ptr( n + 1 ) - 1
    ELSE
      nz = ptr( n + 1 ) - 1
    END IF

!  if the pivot order is not supplied, we need to compute an order.
!  Otherwise, we check the supplied order

    ALLOCATE( akeep%invp( n ), order2( n ), ptr2( n + 1 ), row2( 2 * nz ),     &
              STAT = st )
    IF ( st /= 0 ) GO TO 490
    IF ( control%ordering == 2 ) THEN
      ALLOCATE( akeep%scaling( n ), val2( 2 * nz ), STAT = st )
      IF ( st /= 0 ) GO TO 490
    END IF

    SELECT CASE( control%ordering )

!  user-provided ordering

    CASE( 0 )

!  raise an error if the user claims but fails to supply the order

      IF ( .NOT. PRESENT( order ) ) THEN
        inform%status = GALAHAD_error_permutation
        akeep%inform = inform
        CALL inform%print_flag( control, context )
        RETURN
      END IF
      CALL check_order( n,order,akeep%invp,control,inform )
      IF ( inform%status < 0 ) GO TO 490
      order2( 1 : n ) = order( 1 : n )
      IF ( check ) THEN
        CALL expand_pattern( n, nz, akeep%ptr, akeep%row, ptr2, row2 )
      ELSE
        CALL expand_pattern( n, nz, ptr, row, ptr2, row2 )
      END IF
    CASE( 1 )

!  METIS ordering

      IF ( check ) THEN
        CALL NODEND_half_order( n, akeep%ptr, akeep%row, order2,               &
                                control%nodend_control, inform%nodend_inform )
        st = inform%nodend_inform%alloc_status

!  only an error from the ordering replaces the current flag, so that any
!  warning raised while cleaning the matrix is preserved

        IF ( inform%nodend_inform%status < 0 ) THEN
          inform%status = inform%nodend_inform%status
          GO TO 490
        END IF
        CALL expand_pattern( n, nz, akeep%ptr, akeep%row, ptr2, row2 )
      ELSE
        CALL NODEND_half_order( n, ptr, row, order2,                           &
                                control%nodend_control, inform%nodend_inform )
        st = inform%nodend_inform%alloc_status

!  only an error from the ordering replaces the current flag, so that any
!  warning raised while cleaning the matrix is preserved

        IF ( inform%nodend_inform%status < 0 ) THEN
          inform%status = inform%nodend_inform%status
          GO TO 490
        END IF
        CALL expand_pattern( n, nz, ptr, row, ptr2, row2 )
      END IF
      flag = inform%status

!  approximate minimum degree ordering

    CASE( 3 )
      IF ( check ) THEN
        CALL amd_order_lower( n, akeep%ptr, akeep%row, order2, flag, st )
        IF ( flag /= GALAHAD_ok ) THEN
          inform%status = flag ; GO TO 490
        END IF
        CALL expand_pattern( n, nz, akeep%ptr, akeep%row, ptr2, row2 )
      ELSE
        CALL amd_order_lower( n, ptr, row, order2, flag, st )
        IF ( flag /= GALAHAD_ok ) THEN
          inform%status = flag ; GO TO 490
        END IF
        CALL expand_pattern( n, nz, ptr, row, ptr2, row2 )
      END IF

!  matching-based ordering required; expand the matrix as more efficient to do
!  it and then call MO_match_order_metis( ) with full matrix supplied

    CASE( 2 )
      IF ( check ) THEN
        CALL expand_matrix( n, nz, akeep%ptr, akeep%row, val_clean, ptr2,      &
                            row2, val2 )
        DEALLOCATE ( val_clean, STAT = st )
      ELSE
        CALL expand_matrix( n, nz, ptr, row, val, ptr2, row2, val2 )
      END IF
      CALL MO_match_order_metis( n, ptr2, row2, val2, order2, akeep%scaling,   &
                                 control%nodend_control, inform%nodend_inform, &
                                 mo_flag, inform%alloc_status )
      SELECT CASE( mo_flag )

!  success: do nothing

      CASE( 0 )

!  singularity warning required

      CASE( 1 )
        inform%status = SLBLT_WARNING_ANALYSIS_SINGULAR
      CASE( - 1 )
        inform%status = GALAHAD_error_allocate
        akeep%inform = inform
        CALL inform%print_flag( control, context )
         RETURN
      CASE default
        inform%status = GALAHAD_error_technical
        akeep%inform = inform
        CALL inform%print_flag( control, context )
        RETURN
      END SELECT
      DEALLOCATE( val2, STAT = st )
    END SELECT

!  discover the topology

!  user supplied

    IF ( PRESENT( topology ) ) THEN
      ALLOCATE( akeep%topology( SIZE( topology ) ), STAT = st )
      IF ( st /= 0 ) GO TO 490
      akeep%topology( : ) = topology( : )

!  guess it

    ELSE
      CALL TOPOLOGY_guess_topology( akeep%topology, st )
      IF ( st /= 0 ) GO TO 490
    END IF
    CALL squash_topology( akeep%topology, control, st )
    IF ( st /= 0 ) GO TO 490

!  perform the rest of analyse

    IF ( check ) THEN
      CALL analyse_phase( n, akeep%ptr, akeep%row, ptr2, row2, order2,         &
                          akeep%invp, akeep, control, inform )
    ELSE
      CALL analyse_phase( n, ptr, row, ptr2, row2, order2, akeep%invp,         &
                          akeep, control, inform )
    END IF

    IF ( PRESENT( order ) ) order( 1 : n ) = ABS( order2( 1 : n ) )
    IF ( control%print_level > DEBUG_PRINT_LEVEL )                             &
         PRINT *, "order = ", order2( 1 : n )

490 CONTINUE
    inform%alloc_status = st
    IF ( inform%alloc_status /= 0 ) inform%status = GALAHAD_error_allocate
    akeep%inform = inform
    CALL inform%print_flag( control, context )
    RETURN

    END SUBROUTINE analyse_precision

!-*-*-  G A L A H A D - S L B L T _  squash_topology  S U B R O U T I N E  -*-*-

    SUBROUTINE squash_topology( topology, control, st )

!  given an initial topology, modify it to squash any resources control
!  parameters tell us to ignore, and so that the total number of threads
!  does not exceed the number that OpenMP makes available
!  (omp_get_max_threads, which reflects OMP_NUM_THREADS and the CPU
!  affinity of the process)

    IMPLICIT NONE
    TYPE( TOPOLOGY_numa_region ), DIMENSION( : ), ALLOCATABLE,                 &
                                                  INTENT( INOUT ) :: topology
    TYPE( slblt_control_type ), INTENT( IN ) :: control
    INTEGER( KIND = ip_ ), INTENT( OUT ) :: st

!  local variables

    LOGICAL :: no_omp
    INTEGER( KIND = ip_ ) :: i, j, max_threads, nregion, total, excess
    INTEGER( KIND = ip_ ), DIMENSION( : ), ALLOCATABLE :: cores
    TYPE( TOPOLOGY_numa_region ), DIMENSION( : ), ALLOCATABLE :: new_topology

    st = 0

    no_omp = .TRUE.
!$  no_omp = .FALSE.

    IF ( no_omp ) THEN

!  no OpenMP: collapse to a single region with one processor

      ALLOCATE( new_topology( 1 ), STAT = st )
      IF ( st /= 0 ) RETURN
      new_topology( 1 )%nproc = 1
      DEALLOCATE( topology )
      CALL move_alloc( new_topology, topology )

!  squash everything to a single NUMA region if we're ignoring numa

    ELSE IF ( SIZE( topology ) > 1 .AND. control%ignore_numa ) THEN
      ALLOCATE( new_topology( 1 ), STAT = st )
      IF ( st /= 0 ) RETURN
      new_topology( 1 )%nproc = 0
      DO i = 1, SIZE( topology )
        new_topology( 1 )%nproc = new_topology( 1 )%nproc + topology( i )%nproc
      END DO
      DEALLOCATE( topology )
      CALL move_alloc( new_topology, topology )
    END IF

!  cap the total number of threads at the number OpenMP makes available

    IF ( no_omp ) RETURN
    max_threads = HUGE( max_threads )
!$  max_threads = MAX( INT( omp_get_max_threads( ), KIND = ip_ ), 1_ip_ )
    nregion = SIZE( topology )
    total = 0
    DO i = 1, nregion
      topology( i )%nproc = MAX( topology( i )%nproc, 1_ip_ )
      total = total + topology( i )%nproc
    END DO
    IF ( total <= max_threads ) RETURN

!  too few threads for one per region: use a single region

    IF ( max_threads < nregion ) THEN
      ALLOCATE( new_topology( 1 ), STAT = st )
      IF ( st /= 0 ) RETURN
      new_topology( 1 )%nproc = max_threads
      DEALLOCATE( topology )
      CALL move_alloc( new_topology, topology )

!  otherwise share the threads between the regions in proportion to their
!  numbers of cores, with at least one thread per region. Rounding may
!  leave a few threads over or under the allowance; these are then added
!  to, or removed from, the regions with the most cores per thread, or the
!  most threads, respectively

    ELSE
      ALLOCATE( cores( nregion ), STAT = st )
      IF ( st /= 0 ) RETURN
      excess = - max_threads
      DO i = 1, nregion
        cores( i ) = topology( i )%nproc
        topology( i )%nproc = MAX( 1_ip_, INT( ( INT( cores( i ),              &
          KIND = long_ ) * INT( max_threads, KIND = long_ ) )                  &
            / INT( total, KIND = long_ ), KIND = ip_ ) )
        excess = excess + topology( i )%nproc
      END DO
      DO WHILE ( excess > 0 )
        j = MAXLOC( topology( : )%nproc, DIM = 1 )
        topology( j )%nproc = topology( j )%nproc - 1
        excess = excess - 1
      END DO
      DO WHILE ( excess < 0 )
        j = MAXLOC( REAL( cores( : ), KIND = rp_ )                             &
                    / REAL( topology( : )%nproc, KIND = rp_ ), DIM = 1 )
        topology( j )%nproc = topology( j )%nproc + 1
        excess = excess + 1
      END DO
      DEALLOCATE( cores, STAT = st )
      st = 0
    END IF
    RETURN

    END SUBROUTINE squash_topology

!-*-*-  G A L A H A D - S L B L T _  analyse_coord  S U B R O U T I N E  -*-*-

    SUBROUTINE slblt_analyse_coord_precision( n, ne, row, col, akeep, control, &
                                              inform, order, val, topology )

!  analyse phase: matrix entered in coordinate format.
!  matrix_util routine is used to convert the data to CSC format.
!  The user OPTIONALly inputs the pivot order. If not, metis called.
!  Structure is then expanded, supervariables are computed and then
!  the assembly tree is constructed and the data structures required
!  by the factorization are set up.

    IMPLICIT NONE
    INTEGER( KIND = ip_ ), INTENT( IN ) :: n !  order of A
    INTEGER( KIND = long_ ), INTENT( IN ) :: ne !  entries to be input by user
    INTEGER( KIND = ip_ ), INTENT( IN ) :: row( : ) !  row indices
    INTEGER( KIND = ip_ ), INTENT( IN ) :: col( : ) !  col indices

!  see derived-type declaration

    TYPE( SLBLT_akeep_type ), INTENT( INOUT ) :: akeep

!  see derived-type declaration

    TYPE( SLBLT_control_type ), INTENT( IN ) :: control

!  see derived-type declaration

    TYPE( SLBLT_inform_type ), INTENT( OUT ) :: inform

!  Must be present and set on entry if control%ordering = 0. If  i is used to
!  index a variable, order(i) must hold its position in the pivot sequence.
!  If i is not used to index a variable, order(i) must be set to zero.
!  On exit, holds the pivot order to be used by factorization

    INTEGER( KIND = ip_ ), INTENT( INOUT ), OPTIONAL  :: order( : )

!  must be present if a matching-based elimination ordering is required
!  (control%ordering = 2). If present, val(k) must hold value of entry in
!  row(k) and col(k)

    REAL( KIND = rp_ ), OPTIONAL, INTENT( IN ) :: val( : )

!  user specified topology

    TYPE( TOPOLOGY_numa_region ), DIMENSION( : ), OPTIONAL,                    &
                                                  INTENT( IN ) :: topology

!  local variables

!  col ptrs and row indices for the expanded matrix

    INTEGER( KIND = long_ ), DIMENSION( : ), ALLOCATABLE :: ptr2
    INTEGER( KIND = ip_ ), DIMENSION( : ), ALLOCATABLE :: row2

!  pivot order

    INTEGER( KIND = ip_ ), DIMENSION( : ), ALLOCATABLE :: order2

    INTEGER( KIND = ip_ ) :: mo_flag

!  cleaned values if  val is present

    REAL( KIND = rp_ ), DIMENSION( : ), ALLOCATABLE :: val_clean

!  expanded matrix (if val is present)

    REAL( KIND = rp_ ), DIMENSION( : ), ALLOCATABLE :: val2
    CHARACTER( LEN = 50 )  :: context!  procedure name ( used when printing ).
    INTEGER( KIND = ip_ ) :: mu_flag  !  error flag for matrix_util routines
    INTEGER( KIND = long_ ) :: nz  !  entries in expanded matrix
    INTEGER( KIND = ip_ ) :: flag  !  error flag for orderings
    INTEGER( KIND = ip_ ) :: st    !  stat parameter
    INTEGER( KIND = ip_ ) :: free_flag
    TYPE( slblt_inform_type ) :: inform_default

!  initialise

    context = 'slblt_analyse_coord'
    inform = inform_default
    CALL slblt_free( akeep, free_flag )

!  output status on entry

    CALL control%print_summary_analyse( context )
    IF ( control%print_level >= 1 .AND. control%out >= 0 ) THEN
      WRITE ( control%out,'( A, I15 )' )                                       &
            ' n                         =  ', n
       WRITE ( control%out,'( A, I15 )' )                                      &
            ' ne                        =  ', ne
    END IF

    akeep%check = .true.
    akeep%n = n

!  checking of matrix data

    IF ( n < 0 .OR. ne < 0 ) THEN
      inform%status = GALAHAD_error_restrictions
      akeep%inform = inform
      CALL inform%print_flag( control, context )
      RETURN
    END IF

    IF ( n == 0 ) THEN
      akeep%nnodes = 0

!  used to check if analyse has been run

      ALLOCATE( akeep%sptr( 0 ), STAT = st )
      IF ( st /= 0 ) GO TO 490
      akeep%inform = inform
      RETURN
    END IF

!  check control%ordering has a valid value

    IF ( control%ordering < 0 .OR. control%ordering > 3 ) THEN
      inform%status = GALAHAD_error_permutation
      akeep%inform = inform
      CALL inform%print_flag( control, context )
      RETURN
    END IF

!  check val present when expected

    IF ( control%ordering == 2 ) THEN
      IF ( .NOT. PRESENT( val ) ) THEN
        inform%status = GALAHAD_error_optional
        akeep%inform = inform
        CALL inform%print_flag( control, context )
        RETURN
      END IF
    END IF

    st = 0
    ALLOCATE( akeep%ptr( n + 1 ),STAT = st )
    IF ( st /= 0 ) GO TO 490

    IF ( PRESENT( val ) ) THEN
      CALL MU_convert_coord_to_cscl( MU_MATRIX_REAL_SYM_INDEF, n, n, ne,       &
                                     row, col, akeep%ptr, akeep%row, mu_flag,  &
                                     val_in = val, val_out = val_clean,        &
                                     lmap = akeep%lmap, map = akeep%map,       &
                                     noor = inform%matrix_outrange,            &
                                     ndup = inform%matrix_dup )
    ELSE
      CALL MU_convert_coord_to_cscl( MU_MATRIX_REAL_SYM_INDEF, n, n, ne,       &
                                     row, col, akeep%ptr, akeep%row, mu_flag,  &
                                     lmap = akeep%lmap, map = akeep%map,       &
                                     noor = inform%matrix_outrange,            &
                                     ndup = inform%matrix_dup )
    END IF
    IF ( mu_flag >= 0 ) CALL compact_map( n, akeep )

!  check for errors

    IF ( mu_flag < 0 ) THEN
      IF ( mu_flag == - 1 )  inform%status = GALAHAD_error_allocate
      IF ( mu_flag == - 10 ) inform%status = GALAHAD_error_restrictions
      akeep%inform = inform
      CALL inform%print_flag( control, context )
      RETURN
    END IF

!  check whether warning needs to be raised

    IF ( mu_flag > 0 ) inform%status = mu_flag
    nz = akeep%ptr( n + 1 ) - 1

!  if the pivot order is not supplied, we need to compute an order here, before
!   we expand the matrix structure. Otherwise, we must check the supplied order

    ALLOCATE( akeep%invp( n ), order2( n ), ptr2( n + 1 ), row2( 2 * nz ),     &
              STAT = st )
    IF ( st /= 0 ) GO TO 490
    IF ( control%ordering == 2 ) THEN
      ALLOCATE( val2( 2 * nz ), akeep%scaling( n ),STAT = st )
      IF ( st /= 0 ) GO TO 490
    END IF

    SELECT CASE( control%ordering )

!  user-supplied ordering

    CASE( 0 )

!  raise an error if the user claims but fails to supply the order

      IF ( .NOT. PRESENT( order ) ) THEN
        inform%status = GALAHAD_error_permutation
        akeep%inform = inform
        CALL inform%print_flag( control, context )
        RETURN
      END IF
      CALL check_order( n, order, akeep%invp, control, inform )
      IF ( inform%status < 0 ) GO TO 490
      order2( 1 : n ) = order( 1 : n )
      CALL expand_pattern( n, nz, akeep%ptr, akeep%row, ptr2, row2 )

!  METIS ordering

    CASE( 1 )
      CALL NODEND_half_order( n, akeep%ptr, akeep%row, order2,                 &
                              control%nodend_control, inform%nodend_inform )
      st = inform%nodend_inform%alloc_status

      !  only an error from the ordering replaces the current flag, so that any
      !  warning raised while cleaning the matrix is preserved

      IF ( inform%nodend_inform%status < 0 ) THEN
        inform%status = inform%nodend_inform%status
        GO TO 490
      END IF
      CALL expand_pattern( n, nz, akeep%ptr, akeep%row, ptr2, row2 )

!  approximate minimum degree ordering

    CASE( 3 )
      CALL amd_order_lower( n, akeep%ptr, akeep%row, order2, flag, st )
      IF ( flag /= GALAHAD_ok ) THEN
        inform%status = flag ; GO TO 490
      END IF
      CALL expand_pattern( n, nz, akeep%ptr, akeep%row, ptr2, row2 )

!  matching-based ordering required

    CASE( 2 )
      CALL expand_matrix( n, nz, akeep%ptr, akeep%row, val_clean, ptr2, row2,  &
                          val2 )
      DEALLOCATE( val_clean,STAT = st )

      CALL MO_match_order_metis( n, ptr2, row2, val2, order2, akeep%scaling,   &
                                 control%nodend_control, inform%nodend_inform, &
                                 mo_flag, inform%alloc_status )

      SELECT CASE( mo_flag )
      CASE( 0 ) ! success; do nothing
      CASE( 1 ) ! singularity warning required
        inform%status = SLBLT_WARNING_ANALYSIS_SINGULAR
      CASE( - 1 )
        inform%status = GALAHAD_error_allocate
        akeep%inform = inform
        CALL inform%print_flag( control, context )
        RETURN
      CASE DEFAULT
        inform%status = GALAHAD_error_technical
        akeep%inform = inform
        CALL inform%print_flag( control, context )
        RETURN
      END SELECT

      DEALLOCATE( val2, STAT = st )
    END SELECT

!  assess topology: user supplied

    IF ( PRESENT( topology ) ) THEN
      ALLOCATE( akeep%topology( SIZE( topology ) ), STAT = st )
      IF ( st /= 0 ) GO TO 490
      akeep%topology( : ) = topology( : )

!  guess it

    ELSE
      CALL TOPOLOGY_guess_topology( akeep%topology, st )
      IF ( st /= 0 ) GO TO 490
    END IF

!  we now have the expanded structure held using ptr2, row2, proceed to the
!  analyse phase

    CALL analyse_phase( n, akeep%ptr, akeep%row, ptr2, row2, order2,           &
                        akeep%invp, akeep, control, inform )
    IF ( inform%status < 0 ) GO TO 490

    IF ( PRESENT( order ) ) order( 1 : n ) = ABS( order2( 1 : n ) )
    IF ( control%print_level > DEBUG_PRINT_LEVEL )                             &
         PRINT *, "order = ", order2( 1 : n )

490 CONTINUE
    inform%alloc_status = st
    IF ( inform%alloc_status /= 0 ) inform%status = GALAHAD_error_allocate
    akeep%inform = inform
    CALL inform%print_flag( control, context )
    RETURN

    END SUBROUTINE slblt_analyse_coord_precision

!-*-*-  G A L A H A D - S L B L T _ factor_ptr32   S U B R O U T I N E  -*-*-

    SUBROUTINE slblt_factor_ptr32_precision( posdef, val, akeep, fkeep,        &
                                             control, inform, scale, ptr, row )

!  factorize phase: 32-bit wrapper around 64-bit version, NB ptr is non-OPTIONAL

    IMPLICIT NONE
    LOGICAL, INTENT( IN ) :: posdef
    REAL( KIND = rp_ ), DIMENSION( * ), target, INTENT( IN ) :: val
    TYPE( SLBLT_akeep_type ), INTENT( IN ) :: akeep
    TYPE( SLBLT_fkeep_type ), INTENT( INOUT ) :: fkeep
    TYPE( SLBLT_control_type ), INTENT( IN ) :: control
    TYPE( SLBLT_inform_type ), INTENT( OUT ) :: inform
    REAL( KIND = rp_ ), DIMENSION( : ), OPTIONAL, INTENT( INOUT ) :: scale
    INTEGER( KIND = i4_ ), DIMENSION( akeep%n + 1 ), INTENT( IN ) :: ptr
    INTEGER( KIND = ip_ ), DIMENSION( * ), OPTIONAL, INTENT( IN ) :: row

!  local variables

    INTEGER( KIND = i8_ ), DIMENSION( : ), ALLOCATABLE :: ptr64

!  copy from 32-bit to 64-bit ptr

    ALLOCATE( ptr64( akeep%n + 1 ), stat=inform%alloc_status )
    IF ( inform%alloc_status /= 0 ) THEN
      inform%status = GALAHAD_error_allocate
      CALL inform%print_flag( control, 'slblt_factor' )
      fkeep%inform = inform
      RETURN
    END IF
    ptr64( 1 : akeep%n + 1 ) = ptr( 1 : akeep%n + 1 )

!  call 64-bit routine

    CALL slblt_factor_ptr64_precision( posdef, val, akeep, fkeep, control,     &
                                       inform, scale = scale, ptr = ptr64,     &
                                       row = row )
    RETURN

    END SUBROUTINE slblt_factor_ptr32_precision

!-*-*-  G A L A H A D - S L B L T _ factor_ptr64  S U B R O U T I N E  -*-*-

    SUBROUTINE slblt_factor_ptr64_precision( posdef, val, akeep, fkeep,        &
                                             control, inform, scale, ptr, row )

!  factorize phase (64-bit pointers)

    IMPLICIT NONE
    LOGICAL, INTENT( IN ) :: posdef

 !  A values (lower triangle)

    REAL( KIND = rp_ ), DIMENSION( * ), target, INTENT( IN ) :: val
    TYPE( SLBLT_akeep_type ), INTENT( IN ) :: akeep
    TYPE( SLBLT_fkeep_type ), INTENT( INOUT ) :: fkeep
    TYPE( SLBLT_control_type ), INTENT( IN ) :: control
    TYPE( SLBLT_inform_type ), INTENT( OUT ) :: inform

!  used to hold row and column scaling factors. Must be set on entry if
!  control%scaling <= 0.  Note: has to be assumed shape, not assumed size
!  or fixed size to work around funny compiler bug

    REAL( KIND = rp_ ), DIMENSION( : ), OPTIONAL, INTENT( INOUT ) :: scale

!  must be  present if, on call to analyse phase, check = .false., and must be
!  unchanged since that call

    INTEGER( KIND = i8_ ), DIMENSION( akeep%n + 1 ), OPTIONAL,                 &
                                                     INTENT( IN ) :: ptr

!  must be present if, on call to analyse phase, check = .false., and must be
!  unchanged  since that call

    INTEGER( KIND = ip_ ), DIMENSION( * ), OPTIONAL, INTENT( IN ) :: row

!  local variables

    REAL( KIND = rp_ ), DIMENSION( : ), ALLOCATABLE, TARGET :: val2
    REAL( KIND = rp_ ), DIMENSION( : ), POINTER, CONTIGUOUS :: vclean
    CHARACTER( LEN = 50 ) :: context
    INTEGER( KIND = ip_ ) :: i, n, st
    INTEGER( KIND = i8_ ) :: nz

!  solve parameters. Tree is broken up into multiple chunks. Parent-child
!  relations between chunks are stored in fwd_ptr and fwd (see solve routine
!  comments)

    INTEGER( KIND = ip_ ) :: matrix_type
    REAL( KIND = rp_ ), DIMENSION( : ), ALLOCATABLE :: scaling

!  types related to scaling routines

    TYPE( MS_hungarian_control_type ) :: hscontrol
    TYPE( MS_hungarian_inform_type ) :: hsinform
    TYPE( MS_equilib_control_type ) :: escontrol
    TYPE( MS_equilib_inform_type ) :: esinform

    TYPE( omp_settings ) :: user_omp_settings
    TYPE( RB_write_options ) :: rb_control
    INTEGER( KIND = ip_ ) :: flag

!  setup for any printing we may require

    context = 'slblt_factor'

!  print summary of input control (depending on print level etc)

    CALL control%print_summary_factor( posdef, context )

!  check for error in call sequence, specfically if analyse cannot has been run

    IF ( .NOT. ALLOCATED( akeep%sptr ) .OR. akeep%inform%status < 0 ) THEN
      inform%status = GALAHAD_error_call_order
      CALL inform%print_flag( control, context )
      fkeep%inform = inform
      RETURN
    END IF

!  initialize

    inform = akeep%inform
    inform%num_factor = 0
    inform%num_flops = 0
    st = 0
    n = akeep%n

!  ensure OpenMP setup is as required

    CALL push_omp_settings( user_omp_settings, inform%status )
    IF ( inform%status < 0 ) THEN
       fkeep%inform = inform
       CALL inform%print_flag( control, context )
       RETURN
    END IF

!  immediate return if analyse detected singularity and control%action=false

    IF ( .NOT. control%action .AND. akeep%n /= akeep%inform%matrix_rank ) THEN
      inform%status = GALAHAD_error_singular
      GO TO 100
    END IF

!  immediate return for trivial matrix

    IF ( akeep%nnodes == 0 ) THEN
      inform%status = GALAHAD_ok
      inform%matrix_rank = 0
      GO TO 100
    END IF

    fkeep%pos_def = posdef
    IF ( posdef ) THEN
      matrix_type = MU_MATRIX_REAL_SYM_PSDEF
    ELSE
      matrix_type = MU_MATRIX_REAL_SYM_INDEF
    END IF

!  if matrix has been checked, vclean points to a clean version of val; this
!  is val itself if it needed no cleaning, and otherwise a copy in val2

    NULLIFY( vclean )
    IF ( akeep%check ) THEN
      nz = akeep%ptr( n + 1 ) - 1
      IF ( akeep%map_identity ) THEN
        vclean => val( 1 : nz )
      ELSE
        ALLOCATE( val2( nz ),STAT = st )
        IF ( st /= 0 ) GO TO 10
        CALL MU_apply_conversion_map( matrix_type, akeep%lmap, akeep%map,      &
                                      val, nz, val2 )
        vclean => val2
      END IF
    ELSE

!  analyse run with no checking so must have ptr and row present

      IF ( .NOT. PRESENT( ptr ) ) inform%status = GALAHAD_error_optional
      IF ( .NOT. PRESENT( row ) ) inform%status = GALAHAD_error_optional
      IF ( inform%status < 0 ) THEN
        fkeep%inform = inform
        GO TO 100
      END IF
    END IF

!  at this point, either (ptr, row, val) or ( akeep%ptr, akeep%row, vclean )
!  hold the lower triangular part of A. Dump the matrix if required

    IF ( ALLOCATED( control%rb_dump ) ) THEN
      WRITE( control%warning, * )                                              &
        "Dumping matrix to '", control%rb_dump, "'"
      IF ( akeep%check ) THEN
        CALL RB_write( control%rb_dump, MU_MATRIX_REAL_SYM_INDEF, n, n,        &
                       akeep%ptr, akeep%row, rb_control, flag, val = vclean )
      ELSE
        CALL RB_write( control%rb_dump, MU_MATRIX_REAL_SYM_INDEF, n, n,        &
                       ptr, row, rb_control, flag, val = val )
      END IF
      IF ( flag /= 0 ) THEN
        inform%status = GALAHAD_error_technical
        GO TO 100
      END IF
    END IF

!  perform scaling if required

    IF ( control%scaling > 0 .OR. PRESENT( scale ) ) THEN
      IF ( ALLOCATED( fkeep%scaling ) ) THEN
        IF ( SIZE( fkeep%scaling ) < n ) THEN
          DEALLOCATE( fkeep%scaling, STAT = st )
          ALLOCATE( fkeep%scaling( n ), STAT = st )
        END IF
      ELSE
        ALLOCATE( fkeep%scaling( n ), STAT = st )
      END IF
      IF ( st /= 0 ) GO TO 10
    ELSE
      DEALLOCATE( fkeep%scaling, STAT = st )
    END IF

    IF ( ALLOCATED( akeep%scaling ) .AND. control%scaling /= 3 ) THEN
      inform%status = SLBLT_WARNING_MATCH_ORD_NO_SCALE
      CALL inform%print_flag( control, context )
    END IF

!  find the scaling

    SELECT CASE ( control%scaling )
    CASE( : 0 ) ! user supplied or NONE
      IF ( PRESENT( scale ) ) THEN
        DO i = 1, n
          fkeep%scaling( i ) = scale( akeep%invp( i ) )
        END DO
      END IF

    CASE( 1 ) ! matching-based scaling using the Hungarian algorithm

!  allocate space for scaling

      ALLOCATE( scaling( n ), STAT = st )
      IF ( st /= 0 ) GO TO 10

!  run the Hungarian algorithm

      hscontrol%scale_if_singular = control%action
      IF ( akeep%check ) THEN
        CALL MS_hungarian_scale_sym( n, akeep%ptr, akeep%row, vclean,          &
                                     scaling, hscontrol, hsinform )
      ELSE
        CALL MS_hungarian_scale_sym( n, ptr, row, val, scaling,                &
                                     hscontrol, hsinform )
      END IF
      SELECT CASE( hsinform%flag )
      CASE( - 1 ) !  Allocation error
        st = hsinform%stat
        GO TO 10
      CASE( - 2 ) !  Structually singular matrix and control%action=.false.
        inform%status = GALAHAD_error_singular
        GO TO 100
      END SELECT

!  permute scaling to correct order

      DO i = 1, n
        fkeep%scaling( i ) = scaling( akeep%invp( i ) )
      END DO

!  copy scaling(:) to user array scale(:) if present

      IF ( PRESENT( scale ) ) THEN
        scale( 1 : n ) = scaling( 1 : n )
      END IF

!  cleanup memory

      DEALLOCATE( scaling, STAT = st )

    CASE( 2 ) !  matching-based scaling by Auction Algorithm

!  allocate space for scaling

      ALLOCATE( scaling( n ), STAT = st )
      IF ( st /= 0 ) GO TO 10

!  run the auction algorithm

      IF ( akeep%check ) THEN
        CALL MS_auction_scale_sym( n, akeep%ptr, akeep%row, vclean,            &
                                   scaling, control%auction, inform%auction )
      ELSE
        CALL MS_auction_scale_sym( n, ptr, row, val, scaling,                  &
                                   control%auction, inform%auction )
      END IF
      IF ( inform%auction%flag /= 0 ) THEN ! the allocation failed
        st = inform%auction%stat
        GO TO 10
      END IF

!  permute scaling to correct order

      DO i = 1, n
        fkeep%scaling( i ) = scaling( akeep%invp( i ) )
      END DO

!  copy scaling( : ) to user array scale( : ) if present

       IF ( PRESENT( scale ) ) THEN
         scale( 1 : n ) = scaling( 1 : n )
       END IF

!  cleanup memory

      DEALLOCATE( scaling, STAT = st )

    CASE( 3 ) ! scaling generated during analyse phase for matching-based order

!  no scaling saved from analyse phase

      IF ( .NOT. ALLOCATED( akeep%scaling ) ) THEN
        inform%status = GALAHAD_error_bad_scaling
        GO TO 100
      END IF
      DO i = 1, n
        fkeep%scaling( i ) = akeep%scaling( akeep%invp( i ) )
      END DO

    CASE( 4 : ) ! norm equilibriation algorithm

!  allocate space for scaling

      ALLOCATE( scaling( n ), STAT = st )
      IF ( st /= 0 ) GO TO 10

!  run equilibriation algorithm

      IF ( akeep%check ) THEN
        CALL MS_equilib_scale_sym( n, akeep%ptr, akeep%row, vclean,            &
                                   scaling, escontrol, esinform )
      ELSE
        CALL MS_equilib_scale_sym( n, ptr, row, val, scaling,                  &
                                   escontrol, esinform )
      END IF
      IF ( esinform%flag /= 0 ) THEN

!  only possible error is memory allocation failure

        st = esinform%stat
        GO TO 10
      END IF

!  permute scaling to correct order

      DO i = 1, n
        fkeep%scaling( i ) = scaling( akeep%invp( i ) )
      END DO

!  copy scaling(:) to user array scale(:) if present

      IF ( PRESENT( scale ) ) THEN
        DO i = 1, n
          scale( akeep%invp( i ) ) = fkeep%scaling( i )
        END DO
      END IF

!  cleanup memory

      DEALLOCATE( scaling, STAT = st )
    END SELECT

!   IF ( ALLOCATED( fkeep%scaling ) )                                          &
!     PRINT *, "minscale, maxscale = ", minval( fkeep%scaling ),               &
!        MAXVAL( fkeep%scaling )

!  setup data storage

    IF ( ALLOCATED( fkeep%subtree ) ) THEN
      DO i = 1, SIZE( fkeep%subtree )
        IF ( ASSOCIATED( fkeep%subtree( i )%ptr ) ) THEN
          CALL fkeep%subtree( i )%ptr%cleanup( )
          DEALLOCATE( fkeep%subtree( i )%ptr )
        END IF
      END DO
      DEALLOCATE( fkeep%subtree )
    END IF

!  Call the main factorization routine

    IF ( akeep%check ) THEN
      CALL fkeep%inner_factor( akeep, vclean, control, inform )
    ELSE
!     WRITE( 6,* ) 'val = ', val( :ptr( n + 1 )-1 )
      CALL fkeep%inner_factor( akeep, val, control, inform )
    END IF
    IF ( inform%status < 0 ) THEN
      fkeep%inform = inform
      GO TO 100
    END IF

    IF ( akeep%n /= inform%matrix_rank ) THEN

!  rank deficient, if we reach this point then must be control%action=.true.

      IF ( control%action ) THEN
        inform%status = SLBLT_WARNING_FACT_SINGULAR
      ELSE
        inform%status = GALAHAD_error_singular
      END IF
      CALL inform%print_flag( control, context )
    END IF

!  if required, print diagnostics

    IF ( control%print_level >= 1 .AND. control%out >= 0 ) THEN
      WRITE( control%out,'( / A )' )                                           &
           ' Completed factorisation with:'
      WRITE( control%out,                                                      &
        '( A, 3( / A, I12 ), 2( / A, ES12.4 ), 5( / A, I12 ) )' )              &
        ' information parameters ( inform% ) :',                               &
        ' status                 Error status                             = ', &
        inform%status,                                                         &
        ' maxfront               Maximum frontsize                        = ', &
        inform%maxfront,                                                       &
        ' maxsupernode           Maximum supernode size                   = ', &
        inform%maxsupernode,                                                   &
        ' num_factor             Number of entries in L                   = ', &
        REAL( inform%num_factor ),                                             &
        ' num_flops              Number of flops performed                = ', &
        REAL( inform%num_flops ),                                              &
        ' num_two                Number of 2x2 pivots used                = ', &
        inform%num_two,                                                        &
        ' num_delay              Number of delayed eliminations           = ', &
        inform%num_delay,                                                      &
        ' rank                   Computed rank                            = ', &
        inform%matrix_rank,                                                    &
        ' num_neg                Computed number of negative eigenvalues  = ', &
        inform%num_neg
    END IF

!  normal return just drops through

100 CONTINUE

!  clean up and return

    fkeep%inform = inform
    CALL inform%print_flag( control, context )
    CALL pop_omp_settings( user_omp_settings )
    RETURN

!  error handling

 10 CONTINUE
    inform%status = GALAHAD_error_allocate
    inform%alloc_status = st
    GO TO 100

    END SUBROUTINE slblt_factor_ptr64_precision

!-*-*-  G A L A H A D - S L B L T _ s o l v e _ o n e   S U B R O U T I N E  -*-

    SUBROUTINE slblt_solve_one_precision( x1, akeep, fkeep, control, inform,   &
                                          job )

!  solve phase single x

    IMPLICIT NONE

!  On entry, x must be set so that if i has been used to index a variable,
!  x(i) is the corresponding component of the right-hand side.On exit, if i
!  has been used to index a variable, x(i) holds solution for variable i

    REAL( KIND = rp_ ), DIMENSION( : ), INTENT( INOUT ) :: x1
    TYPE( SLBLT_akeep_type ), INTENT( IN ) :: akeep
    TYPE( SLBLT_fkeep_type ), INTENT( INOUT ) :: fkeep
    TYPE( SLBLT_control_type ), INTENT( IN ) :: control
    TYPE( SLBLT_inform_type ), INTENT( OUT ) :: inform
    INTEGER( KIND = ip_ ), OPTIONAL, INTENT( IN ) :: job

!  local variables

    INTEGER( KIND = ip_ ) :: ldx

    ldx = SIZE( x1 )
    IF ( PRESENT( job ) ) THEN
      CALL slblt_solve_mult_precision( 1_ip_, x1, ldx, akeep, fkeep, control,  &
                                       inform, job )
    ELSE
      CALL slblt_solve_mult_precision( 1_ip_, x1, ldx, akeep, fkeep, control,  &
                                       inform )
    END IF
    RETURN

    END SUBROUTINE slblt_solve_one_precision

!-*-  G A L A H A D - S L B L T _ s o l v e _ m u l t  S U B R O U T I N E  -*-

    SUBROUTINE slblt_solve_mult_precision( nrhs, x, ldx, akeep, fkeep,         &
                                           control, inform, job )

!  solve phase multiple x

    IMPLICIT NONE
    INTEGER( KIND = ip_ ), INTENT( IN ) :: nrhs
    INTEGER( KIND = ip_ ), INTENT( IN ) :: ldx

!  on entry, x must be set so that if i has been used to index a variable,
!  x(i,j) is the corresponding component of the right-hand side for the jth
!  system (j = 1,2,..., nrhs). On exit, if i has been used to index a variable,
!  x( i,j ) holds solution for variable i to system j

    REAL( KIND = rp_ ), DIMENSION( ldx,nrhs ), INTENT( INOUT ), target :: x
    TYPE( SLBLT_akeep_type ), INTENT( IN ) :: akeep

!  for details of keep, control, inform : see derived type description

    TYPE( SLBLT_fkeep_type ), INTENT( INOUT ) :: fkeep !inout for moving data
    TYPE( SLBLT_control_type ), INTENT( IN ) :: control
    TYPE( SLBLT_inform_type ), INTENT( OUT ) :: inform

!  job is used to indicate whether a  partial solution required
!  job = 1 : forward eliminations only (PLX = B)
!  job = 2 : diagonal solve (DX = B) (indefinite case only)
!  job = 3 : backsubs only ((PL)^TX = B)
!  job = 4 : diag and backsubs (D(PL)^TX = B) (indefinite case only)
!  job absent: complete solve performed

    INTEGER( KIND = ip_ ), OPTIONAL, INTENT( IN ) :: job

!  local variables

    CHARACTER( LEN = 50 )  :: context  !  Procedure name ( used when printing ).
    INTEGER( KIND = ip_ ) :: local_job !  local job parameter
    INTEGER( KIND = ip_ ) :: n

    context = 'slblt_solve'
    inform%status = GALAHAD_ok

!  perform appropriate printing

    IF ( control%print_level >= 1 .AND. control%out >= 0 ) THEN
      WRITE( control%out,'( //a )' )                                           &
           ' Entering slblt_solve with:'
      WRITE( control%out, '( A, 4( / A, I12 ),( / A, I12 ) )' )                &
           ' control parameters ( control% ) :',                               &
           ' print_level         Level of diagnostic printing        = ',      &
           control%print_level,                                                &
           ' out                 Unit for diagnostics                = ',      &
           control%out,                                                        &
           ' error               Unit for errors                     = ',      &
           control%error,                                                      &
           ' warning             Unit for warnings                   = ',      &
           control%warning,                                                    &
           ' nrhs                                                    = ', nrhs
      IF ( nrhs > 1 ) WRITE( control%out, '( / A, I12 )' )                     &
           ' ldx                                                     = ', ldx
    END IF

    IF ( akeep%nnodes == 0 ) RETURN

!  factorize phase has not been performed

    IF ( .NOT. ALLOCATED( fkeep%subtree ) ) THEN
      inform%status = GALAHAD_error_call_order
      CALL inform%print_flag( control, context )
      RETURN
    END IF

!  preserve warnings

    inform%status = MAX( GALAHAD_ok, fkeep%inform%status )

!  immediate return if already had an error

    IF ( akeep%inform%status < 0 .OR. fkeep%inform%status < 0 ) THEN
       inform%status = GALAHAD_error_call_order
       CALL inform%print_flag( control, context )
       RETURN
    END IF

    n = akeep%n
    IF ( ldx < n ) THEN
      inform%status = GALAHAD_error_restrictions
      CALL inform%print_flag( control, context )
      IF ( control%print_level >= 0 .AND. control%error > 0 )                  &
        WRITE( control%error,'( A, I8, A, I8 )' )                              &
           ' Increase ldx from ', ldx, ' to at least ', n
      RETURN
    END IF

    IF ( nrhs < 1 ) THEN
      inform%status = GALAHAD_error_restrictions
      CALL inform%print_flag( control, context )
      IF ( control%print_level >= 0 .AND. control%error > 0 )                  &
        WRITE ( control%error, '( A, I8, A, I8 )' )                            &
                ' nrhs must be at least 1. nrhs = ', nrhs
       RETURN
    END IF

!  copy previous phases' inform data from akeep and fkeep

    inform = fkeep%inform

!  set local_job

    local_job = 0
    IF ( PRESENT( job ) ) THEN
      IF ( job < SLBLT_SOLVE_JOB_FWD .OR. job > SLBLT_SOLVE_JOB_DIAG_BWD )     &
           inform%status = GALAHAD_error_restrictions
      IF ( fkeep%pos_def .AND. job == SLBLT_SOLVE_JOB_DIAG )                   &
           inform%status = GALAHAD_error_restrictions
      IF ( fkeep%pos_def .AND. job == SLBLT_SOLVE_JOB_DIAG_BWD )               &
           inform%status = GALAHAD_error_restrictions
      IF ( inform%status == GALAHAD_error_restrictions ) THEN
        CALL inform%print_flag( control, context )
        RETURN
      END IF
      local_job = job
    END IF

    CALL fkeep%inner_solve( local_job, nrhs, x, ldx, akeep, inform )
    CALL inform%print_flag( control, context )
    RETURN

    END SUBROUTINE slblt_solve_mult_precision

!-*-*-  G A L A H A D - S L B L T _  enquire_posdef  S U B R O U T I N E  -*-*-

    SUBROUTINE slblt_enquire_posdef_precision( akeep, fkeep, control,          &
                                               inform, d )

!  return diagonal entries to user

    IMPLICIT NONE
    TYPE( SLBLT_akeep_type ), INTENT( IN ) :: akeep
    TYPE( SLBLT_fkeep_type ), target, INTENT( IN ) :: fkeep
    TYPE( SLBLT_control_type ), INTENT( IN ) :: control
    TYPE( SLBLT_inform_type ), INTENT( OUT ) :: inform
    REAL( KIND = rp_ ), DIMENSION( * ), INTENT( OUT ) :: d

!  local variables

    CHARACTER( LEN = 50 ) :: context  ! procedure name ( used when printing )

    context = 'slblt_enquire_posdef'
    inform%status = GALAHAD_ok

!  factorize phase has not been performed

    IF ( .NOT. ALLOCATED( fkeep%subtree ) ) THEN
      inform%status = GALAHAD_error_call_order
      CALL inform%print_flag( control, context )
      RETURN
    END IF

!  immediate return if there had already been an error

    IF ( akeep%inform%status < 0 .OR. fkeep%inform%status < 0 ) THEN
      inform%status = GALAHAD_error_call_order
      CALL inform%print_flag( control, context )
      RETURN
    END IF

    IF ( .NOT. fkeep%pos_def ) THEN
      inform%status = GALAHAD_error_factorization_type
      CALL inform%print_flag( control, context )
      RETURN
    END IF

    CALL fkeep%enquire_posdef( akeep, d )
    CALL inform%print_flag( control, context )
    RETURN

    END SUBROUTINE slblt_enquire_posdef_precision

!-*-*-  G A L A H A D - S L B L T _ enquire_indef S U B R O U T I N E  -*-*-

    SUBROUTINE slblt_enquire_indef_precision( akeep, fkeep, control, inform,   &
                                              piv_order, d )

!  In the indefinite case, the pivot sequence used will not necessarily be
!  the same as that passed to slblt_factor ( because of delayed pivots ).
!  This SUBROUTINE allows the user to obtain the pivot sequence that was
!  actually used. also the entries of D^{-1} are RETURNed using array d.

    IMPLICIT NONE
    TYPE( SLBLT_akeep_type ), INTENT( IN ) :: akeep
    TYPE( SLBLT_fkeep_type ), target, INTENT( IN ) :: fkeep
    TYPE( SLBLT_control_type ), INTENT( IN ) :: control
    TYPE( SLBLT_inform_type ), INTENT( OUT ) :: inform

!  if i is used to index a variable, its position in the pivot sequence
!  will be placed in piv_order(i), with its sign negative if it is
!  part of a 2 x 2 pivot. Variables that have not been eliminated (if the
!  matrix is singular) are given the positions after all the pivots.

    INTEGER( KIND = ip_ ), DIMENSION( * ), OPTIONAL, INTENT( OUT ) :: piv_order

!  the diagonal entries of D^{-1} will be placed in d(1,:i) and the off-diagonal
!  entries will be placed in d( 2,: ). The entries are held in pivot order.

    REAL( KIND = rp_ ), DIMENSION( 2,* ), OPTIONAL, INTENT( OUT ) :: d

!  local variables

    CHARACTER( LEN = 50 )  :: context  !  Procedure name ( used when printing ).

    context = 'slblt_enquire_indef'
    inform%status = GALAHAD_ok

!  check if factorize phase has been performed

    IF ( .NOT. ALLOCATED( fkeep%subtree ) ) THEN
      inform%status = GALAHAD_error_call_order
      CALL inform%print_flag( control, context )
      RETURN
    END IF

!  immediate return if there has been an error

    IF ( akeep%inform%status < 0 .OR. fkeep%inform%status < 0 ) THEN
      inform%status = GALAHAD_error_call_order
      CALL inform%print_flag( control, context )
      RETURN
    END IF

    IF ( fkeep%pos_def ) THEN
      inform%status = GALAHAD_error_factorization_type
      CALL inform%print_flag( control, context )
      RETURN
    END IF

!  the positions in the pivot sequence are numbered from 1

    CALL fkeep%enquire_indef( akeep, inform, piv_order, d )
    CALL inform%print_flag( control, context )
    RETURN

    END SUBROUTINE slblt_enquire_indef_precision

!-*-*-*-  G A L A H A D - S L B L T _  a l t e r  S U B R O U T I N E  -*-*-*-

    SUBROUTINE slblt_alter_precision( d, akeep, fkeep, control, inform )

!  in the indefinite case, change the entries of D^{-1}

    IMPLICIT NONE

!  the required diagonal entries of D^{-1} must be placed in d(1,i) (i = 1,...n)
!  and the off-diagonal entries must be placed in d(2,i) (i = 1,...n-1)

    REAL( KIND = rp_ ), DIMENSION( 2, * ), INTENT( IN ) :: d
    TYPE( SLBLT_akeep_type ), INTENT( IN ) :: akeep
    TYPE( SLBLT_fkeep_type ), target, INTENT( INOUT ) :: fkeep
    TYPE( SLBLT_control_type ), INTENT( IN ) :: control
    TYPE( SLBLT_inform_type ), INTENT( OUT ) :: inform

!  local variables

    CHARACTER( LEN = 50 )  :: context  ! procedure name (used when printing)

    context = 'slblt_alter'
    inform%status = GALAHAD_ok

!  factorize phase has not been performed

    IF ( .NOT. ALLOCATED( fkeep%subtree ) ) THEN
      inform%status = GALAHAD_error_call_order
      CALL inform%print_flag( control, context )
      RETURN
    END IF

!  immediate return if there had been already an error

    IF ( akeep%inform%status < 0 .OR. fkeep%inform%status < 0 ) THEN
       inform%status = GALAHAD_error_call_order
       CALL inform%print_flag( control, context )
       RETURN
    END IF

    IF ( fkeep%pos_def ) THEN
      inform%status = GALAHAD_error_factorization_type
      CALL inform%print_flag( control, context )
      RETURN
    END IF

    CALL fkeep%alter( d, akeep )
    CALL inform%print_flag( control, context )
    RETURN

    END SUBROUTINE slblt_alter_precision

!-*-*-  G A L A H A D - S L B L T _ f r e e _a k e e p  S U B R O U T I N E  -*-

    SUBROUTINE free_akeep_precision( akeep, flag )
    IMPLICIT NONE
    TYPE( SLBLT_akeep_type ), INTENT( INOUT ) :: akeep
    INTEGER( KIND = ip_ ), INTENT( OUT ) :: flag

    CALL akeep%free( flag )
    RETURN

    END SUBROUTINE free_akeep_precision

!-*-*-  G A L A H A D - S L B L T _ f r e e _f k e e p  S U B R O U T I N E  -*-

    SUBROUTINE free_fkeep_precision( fkeep, flag )
    IMPLICIT NONE
    TYPE( SLBLT_fkeep_type ), INTENT( INOUT ) :: fkeep
    INTEGER( KIND = ip_ ), INTENT( OUT ) :: flag

    CALL fkeep%free( flag )
    RETURN

    END SUBROUTINE free_fkeep_precision

!-*-*-  G A L A H A D - S L B L T _ f r e e _ b o t h  S U B R O U T I N E  -*-

    SUBROUTINE free_both_precision( akeep, fkeep, flag )
    IMPLICIT NONE
    TYPE( SLBLT_akeep_type ), INTENT( INOUT ) :: akeep
    TYPE( SLBLT_fkeep_type ), INTENT( INOUT ) :: fkeep
    INTEGER( KIND = ip_ ), INTENT( OUT ) :: flag

!  must free fkeep first as it may reference akeep

    CALL free_fkeep_precision( fkeep, flag )
    IF ( flag /= 0 ) RETURN
    CALL free_akeep_precision( akeep, flag )
    RETURN

    END SUBROUTINE free_both_precision

!-*-*-  G A L A H A D - S L B L T _ push_omp_settings S U B R O U T I N E  -*-*-

    SUBROUTINE push_omp_settings( user_settings, flag )

!  ensure OpenMP ICVs are as required, and store user versions for

    IMPLICIT NONE
    TYPE( omp_settings ), INTENT( OUT ) :: user_settings
    INTEGER( KIND = ip_ ), INTENT( INOUT ) :: flag
!   CHARACTER( LEN = 255 ) :: OMP_CANCELLATION_VAR
!   LOGICAL :: ompgc
!   CALL get_environment_variable( "OMP_CANCELLATION", OMP_CANCELLATION_VAR )
!   WRITE ( *,* ) 'OMP_CANCELLATION = ', TRIM( OMP_CANCELLATION_VAR )
!!$  ompgc = omp_get_cancellation( )
!!$  WRITE( 6,* ) ' ompgc ', ompgc
!  dummy, for now.
!   user_settings%nested = .TRUE.
    user_settings%max_active_levels = HUGE( user_settings%max_active_levels )

!$  !  issue an error if we don't have cancellation ( could lead to segfaults )
!$  IF ( .NOT. omp_get_cancellation( ) ) THEN
!$     flag = GALAHAD_error_omp_env
!$     RETURN
!$  END IF

!$  !  issue a warning if proc_bind is not enabled
!$  IF ( omp_get_proc_bind( ) == OMP_PROC_BIND_FALSE ) &
!$       flag = SLBLT_WARNING_OMP_PROC_BIND

!!$  !  must have nested enabled
!!$  user_settings%nested = omp_get_nested( )
!!$  IF ( .NOT. user_settings%nested ) CALL omp_set_nested( .true. )

!$  !  we need OMP_DYNAMIC to be unset, to guarantee the number of threads
!$  user_settings%dynamic = omp_get_dynamic( )
!$  IF ( user_settings%dynamic ) CALL omp_set_dynamic( .false. )

!$  !  we will need at least 2 active levels
!$  user_settings%max_active_levels = omp_get_max_active_levels( )
!$  IF ( user_settings%max_active_levels < 2 ) CALL omp_set_max_active_levels(2)
    RETURN

    END SUBROUTINE push_omp_settings

!-*-*-  G A L A H A D - S L B L T _  pop_omp_settings S U B R O U T I N E  -*-*-

    SUBROUTINE pop_omp_settings( user_settings )

!  restore user OpenMP ICV values.

    IMPLICIT NONE
    TYPE( omp_settings ), INTENT( IN ) :: user_settings

!!$  IF ( .NOT. user_settings%nested ) CALL omp_set_nested(user_settings%nested)
!$  IF ( user_settings%dynamic ) CALL omp_set_dynamic( user_settings%dynamic )
!$  IF ( user_settings%max_active_levels < 2 ) &
!$       CALL omp_set_max_active_levels( int( user_settings%max_active_levels ))
    RETURN

    END SUBROUTINE pop_omp_settings

!   ============================================================================
!   =================== extracted from SSIDS_ANALYSE module ====================
!   ============================================================================

!- G A L A H A D -  S L B L T _ a n a l y s e _ p h a s e  S U B R O U T I N E -

    SUBROUTINE analyse_phase( n, ptr, row, ptr2, row2, order, invp,            &
                              akeep, control, inform  )

!  calls core analyse & builds data strucutres

!  this routine requires the LOWER and UPPER triangular parts of A to be held
!  in CSC format using ptr2 and row2  and lower triangular part held using ptr
!  and row
!
!  on exit from this routine, order is set to order input to factorization

    IMPLICIT none
    INTEGER( ip_ ), INTENT( IN ) :: n !  order of system

!  col pointers (lower triangle)

    INTEGER( long_ ), INTENT( IN ) :: ptr( n + 1 )

!  row indices (lower triangle)

    INTEGER( ip_ ), INTENT( IN ) :: row( ptr( n + 1 ) - 1 )

!  col pointers (whole matrix)

    INTEGER( long_ ), INTENT( IN ) :: ptr2( n + 1 )

!  row indices (whole matrix)

    INTEGER( ip_ ), INTENT( IN ) :: row2( ptr2( n + 1 ) - 1 )

!   On exit, holds the pivot order to be used by factorization.

    INTEGER( ip_ ), DIMENSION( n ), INTENT( INOUT ) :: order

!  Work array. Used to hold inverse of order but
!  is NOT set to inverse for the final order that is returned.

    INTEGER( ip_ ), DIMENSION( n ), INTENT( OUT ) :: invp
    TYPE( SLBLT_akeep_type ), INTENT( INOUT ) :: akeep
    TYPE( SLBLT_control_type ), INTENT( IN ) :: control
    TYPE( SLBLT_inform_type ), INTENT( INOUT ) :: inform

    CHARACTER( 50 )  :: context !  Procedure name ( used when printing ).
    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE :: contrib_dest, exec_loc, level

    INTEGER( ip_ ) :: to_launch
    INTEGER( ip_ ) :: numa_region, thread_num
    INTEGER( ip_ ) :: nemin, flag
    INTEGER( ip_ ) :: blkm, blkn
    INTEGER( ip_ ) :: i, j
    INTEGER( ip_ ) :: nout, nout1 !  streams for errors and warnings
    INTEGER( long_ ) :: nz !  ptr( n + 1 ) - 1
    INTEGER( ip_ ) :: st

    context = 'slblt_analyse'
    nout = control%error
    IF ( control%print_level < 0 ) nout = - 1
    nout1 = control%warning
    IF ( control%print_level < 0 ) nout1 = - 1
    st = 0

!  check nemin and set to default if out of range

    nemin = control%nemin
    IF ( nemin < 1 ) nemin = nemin_default
    nemin = MIN( nemin, n + 1 )

!  perform basic analysis so we can decide upon subtrees we want to construct

    CALL basic_analyse( n, ptr2, row2, order, akeep%nnodes, akeep%sptr,        &
                        akeep%sparent, akeep%rptr,akeep%rlist, nemin, flag,    &
                        inform%alloc_status, inform%num_factor,                &
                        inform%num_flops )
    SELECT CASE( flag )
    CASE( 0 ) !  do nothing
    CASE( GALAHAD_error_allocate ) !  allocation error
      inform%status = GALAHAD_error_allocate
      RETURN
    CASE( SLBLT_WARNING_ANALYSIS_SINGULAR ) !  zero row/column
      inform%status = SLBLT_WARNING_ANALYSIS_SINGULAR
    CASE default !  should never reach here
      inform%status = GALAHAD_error_technical
    END SELECT

!  set invp to hold inverse of order

    DO i = 1, n
      invp( order( i ) ) = i
    END DO

!  any unused variables are at the end and so can set order for them

    DO j = akeep%sptr( akeep%nnodes + 1 ), n
      i = invp( j )
      order( i ) = 0
    END DO

!  build map from A to L in nptr, nlist

    nz = ptr( n + 1 ) - 1
    ALLOCATE( akeep%nptr( n + 1 ), akeep%nlist( 2, nz ), STAT = st )
    IF ( st /= 0 ) GO TO 100
    CALL build_map( n, ptr, row, order, invp, akeep%nnodes, akeep%sptr,        &
                    akeep%rptr, akeep%rlist, akeep%nptr, akeep%nlist, st )
    IF ( st /= 0 ) GO TO 100

!  sort out subtrees

    IF ( control%print_level >= 1 .AND. control%out >= 0 ) THEN
      WRITE ( control%out, *  ) "Input topology"
      DO i = 1, SIZE( akeep%topology )
        WRITE ( control%out, *  )                                              &
             "Region ", i, " with ", akeep%topology( i )%nproc, " cores"
      END DO
    END IF
    CALL find_subtree_partition( akeep%nnodes, akeep%sptr, akeep%sparent,      &
                                 akeep%rptr, control, akeep%topology,          &
                                 akeep%nparts, akeep%part,                     &
                                 exec_loc, akeep%contrib_ptr,                  &
                                 akeep%contrib_idx, contrib_dest, inform, st )
    IF ( st /= 0 ) GO TO 100

!print * , "invp = ", akeep%invp
!print * , "sptr = ", akeep%sptr( 1 : akeep%nnodes + 1 )
!print * , "sparent = ", akeep%sparent
!print * , "Partition suggests ", akeep%nparts, " parts"
!print * , "akeep%part = ", akeep%part( 1 : akeep%nparts + 1 )
!print * , "exec_loc   = ", exec_loc( 1 : akeep%nparts )
!print * , "parents = ", akeep%sparent( akeep%part( 2 : akeep%nparts + 1 ) - 1 )
!print * , "contrib_ptr = ", akeep%contrib_ptr( 1:akeep%nparts + 1 )
!print * , "contrib_idx = ", akeep%contrib_idx( 1:akeep%nparts )
!print * , "contrib_dest = ", &
!    contrib_dest( 1 : akeep%contrib_ptr( akeep%nparts + 1 ) - 1 )

!  generate dot file for assembly tree

!   call print_atree( akeep%nnodes, akeep%sptr, akeep%sparent, akeep%rptr )
    IF ( .FALSE. ) & !  change .TRUE. to debug
      CALL print_atree( akeep%nnodes, akeep%sptr, akeep%sparent, akeep%rptr,   &
                        akeep%topology, akeep%nparts, akeep%part, exec_loc )

!  construct symbolic subtrees

    ALLOCATE( akeep%subtree( akeep%nparts ) )

!  split into NUMA regions for setup ( assume mem is first touch )

    to_launch = SIZE( akeep%topology )

!$omp parallel proc_bind( spread ) num_threads( to_launch ) default( shared )  &
!$omp    private( i, numa_region, thread_num )
    thread_num = 0
!$  thread_num = omp_get_thread_num( )
    numa_region = thread_num + 1
    DO i = 1, akeep%nparts

!  only initialize subtree if this is the correct region: note that
!  an "all region" subtree with location -1 is initialised by region 1

      IF ( exec_loc( i ) == - 1 ) THEN
        IF ( numa_region /= 1 ) CYCLE
      ELSE IF ( exec_loc( i ) /= numa_region ) THEN
        CYCLE
      END IF
      akeep%subtree( i )%exec_loc = exec_loc( i )

!  all subtrees run on CPU NUMA regions

      akeep%subtree( i )%ptr => construct_symbolic_subtree(                    &
        akeep%n, akeep%part( i ), akeep%part( i + 1 ), akeep%sptr,             &
        akeep%sparent, akeep%rptr, akeep%rlist, akeep%nptr, akeep%nlist,       &
        contrib_dest( akeep%contrib_ptr( i ) :                                 &
                      akeep%contrib_ptr( i + 1 ) - 1 ), control )
    END DO
!$omp end parallel

!  the map from A to L has been copied into the subtrees, so release it

    DEALLOCATE( akeep%nlist, akeep%nptr, STAT = st )

!  info

    ALLOCATE( level( akeep%nnodes + 1 ), STAT = st )
    IF ( st /= 0 ) GO TO 100
    level( akeep%nnodes + 1 ) = 0
    inform%maxfront = 0
    inform%maxdepth = 0
    DO i = akeep%nnodes, 1, - 1
      blkn = akeep%sptr( i + 1 ) - akeep%sptr( i )
      blkm = int( akeep%rptr( i + 1 ) - akeep%rptr( i ) )
      level( i ) = level( akeep%sparent( i ) ) + 1
      inform%maxfront = max( inform%maxfront, blkm )
      inform%maxsupernode = max( inform%maxsupernode, blkn )
      inform%maxdepth = max( inform%maxdepth, level( i ) )
    END DO
    DEALLOCATE( level, STAT = st )
    inform%matrix_rank = akeep%sptr( akeep%nnodes + 1 ) - 1
    inform%num_sup = akeep%nnodes

!  store copy of inform data in akeep

    akeep%inform = inform
    RETURN

100 CONTINUE
    inform%alloc_status = st
    IF ( inform%alloc_status /= 0 ) THEN
      inform%status = GALAHAD_error_allocate
    END IF
    RETURN

    END SUBROUTINE analyse_phase

!-*-  G A L A H A D -  S L B L T _ c h e c k _ o r d e r  S U B R O U T I N E -*

    SUBROUTINE check_order( n, order, invp, control, inform )

!  check order is a valid permutation

!  this routine requires the LOWER triangular part of A to be held in CSC
!  format. The user has supplied a pivot order and this routine checks it
!  is OK and returns an error if not. Also sets perm, invp.

    IMPLICIT none
    INTEGER( ip_ ), INTENT( IN ) :: n !  order of system
    INTEGER( ip_ ), INTENT( INOUT ) :: order( : )

!  if i is used to index a variable, |order( i )| must
!  hold its position in the pivot sequence. If 1x1 pivot i required,
!  the user must set order( i )>0. If a 2x2 pivot involving variables
!  i and j is required, the user must set
!  order( i )<0, order( j )<0 and |order( j )| = |order( i )| + 1.
!  If i is not used to index a variable, order( i ) must be set to zero.
!  !!!!  In this version, signs are reset to positive value

    INTEGER( ip_ ), INTENT( OUT ) :: invp( n )

!  Used to check order and then holds inverse of perm.

    TYPE( slblt_control_type ), INTENT( IN ) :: control
    TYPE( slblt_inform_type ), INTENT( INOUT ) :: inform

    character( 50 )  :: context !  Procedure name ( used when printing ).

    INTEGER( ip_ ) :: i, j
    INTEGER( ip_ ) :: nout  !  stream for error messages

    context = 'slblt_analyse'
    nout = control%error
    IF ( control%print_level < 0 ) nout = - 1

!  order is too short

    IF ( SIZE( order ) < n ) THEN
      inform%status = GALAHAD_error_permutation
      RETURN
    END IF

!  initialise

    invp( : ) = 0
    DO i = 1, n
      order( i ) = ABS( order( i ) )
    END DO

!  check user-supplied order and copy the absolute values to invp.
!  Also add up number of variables that are not used ( null rows )

    DO i = 1, n
      j = order( i )
      IF ( j <= 0 .OR. j > n ) EXIT !  Out of range entry
      IF ( invp( j ) /= 0 ) EXIT !  Duplicate found
      invp( j ) = i
    END DO
    IF ( i - 1 /= n ) THEN
      inform%status = GALAHAD_error_permutation
      RETURN
    END IF
    RETURN

    END SUBROUTINE check_order

!-*-*-*-*-  G A L A H A D -  amd_order_lower  S U B R O U T I N E  -*-*-*-*-

    SUBROUTINE amd_order_lower( n, ptr, row, order, status, st )

!  compute an approximate minimum degree ordering of a symmetric matrix
!  whose lower triangle is stored by columns, using GALAHAD's AMD package

!  Dummy arguments

!  n is the order of the matrix
!  ptr and row hold the lower triangle of the matrix by columns; any
!   diagonal entries are ignored
!  order( i ) gives the position of variable i in the pivot sequence on exit
!  status is GALAHAD_ok on success, and otherwise gives the error
!  st is the status of the last allocate or deallocate

    INTEGER( KIND = ip_ ), INTENT( IN ) :: n
    INTEGER( KIND = long_ ), DIMENSION( n + 1 ), INTENT( IN ) :: ptr
    INTEGER( KIND = ip_ ), DIMENSION( ptr( n + 1 ) - 1 ), INTENT( IN ) :: row
    INTEGER( KIND = ip_ ), DIMENSION( n ), INTENT( OUT ) :: order
    INTEGER( KIND = ip_ ), INTENT( OUT ) :: status, st

!  Local variables

    INTEGER( KIND = ip_ ) :: i
    INTEGER( KIND = ip_ ), DIMENSION( : ), ALLOCATABLE :: ptr_amd, pivots
    TYPE( AMD_data_type ) :: amd_data
    TYPE( AMD_control_type ) :: amd_control
    TYPE( AMD_inform_type ) :: amd_inform

!  AMD requires default-integer column pointers, so the number of entries
!  must be representable

    st = 0
    IF ( ptr( n + 1 ) - 1 > INT( HUGE( 1_ip_ ), KIND = long_ ) ) THEN
      status = GALAHAD_error_restrictions
      RETURN
    END IF

    ALLOCATE( ptr_amd( n + 1 ), pivots( n ), STAT = st )
    IF ( st /= 0 ) THEN
      status = GALAHAD_error_allocate
      RETURN
    END IF
    ptr_amd( 1 : n + 1 ) = INT( ptr( 1 : n + 1 ), KIND = ip_ )

!  AMD_order returns the pivot sequence, i.e., pivots( j ) is the j-th
!  variable to be eliminated

    amd_control%out = - 1
    CALL AMD_order( n, ptr_amd, row, pivots, amd_data, amd_control,            &
                    amd_inform )
    status = amd_inform%status
    IF ( status /= GALAHAD_ok ) THEN
      IF ( status == GALAHAD_error_allocate ) st = amd_inform%alloc_status
    ELSE

!  SLBLT requires order( i ) to be the position of variable i in the pivot
!  sequence, so invert the AMD permutation

      DO i = 1, n
        order( pivots( i ) ) = i
      END DO
    END IF
    CALL AMD_terminate( amd_data, amd_control, amd_inform )
    DEALLOCATE( ptr_amd, pivots, STAT = i )
    RETURN

!  End of subroutine amd_order_lower

    END SUBROUTINE amd_order_lower

!  G A L A H A D -  S L B L T _ e x p a n d _ p a t t e r n  S U B R O U T I N E

    SUBROUTINE expand_pattern( n, nz, ptr, row, aptr, arow )

!  specialised half->full matrix conversion

!  given lower triangular part of A held in row and ptr, expand to
!  upper and lower triangular parts (pattern only). No checks
!
!  note: we do not use half_to_full here to expand A since, if we did, we would
!  need an extra copy of the lower triangle into the full structure before
!  calling half_to_full
!
    IMPLICIT none
    INTEGER( ip_ ), INTENT( IN ) :: n !  order of system
    INTEGER( long_ ), INTENT( IN ) :: nz
    INTEGER( long_ ), INTENT( IN ) :: ptr( n + 1 )
    INTEGER( ip_ ), INTENT( IN ) :: row( nz )
    INTEGER( long_ ), INTENT( OUT ) :: aptr( n + 1 )
    INTEGER( ip_ ), INTENT( OUT ) :: arow( 2 * nz )

    INTEGER( ip_ ) :: i,j
    INTEGER( long_ ) :: kk

!  set aptr( j ) to hold no. nonzeros in column j

    aptr( : ) = 0
    DO j = 1, n
      DO kk = ptr( j ), ptr( j + 1 ) - 1
        i = row( kk )
        aptr( i ) = aptr( i ) + 1
        IF ( j == i ) CYCLE
        aptr( j ) = aptr( j ) + 1
      END DO
    END DO

!  set aptr( j ) to point to where row indices will end in arow

    DO j = 2, n
      aptr( j ) = aptr( j - 1 ) + aptr( j )
    END DO
    aptr( n + 1 ) = aptr( n ) + 1

!  fill arow and aptr

    DO j = 1, n
      DO kk = ptr( j ), ptr( j + 1 ) - 1
        i = row( kk )
        arow( aptr( i ) ) = j
        aptr( i ) = aptr( i ) - 1
        IF ( j == i ) CYCLE
        arow( aptr( j ) ) = i
        aptr( j ) = aptr( j ) - 1
      END DO
    END DO
    DO j = 1,n
      aptr( j ) = aptr( j ) + 1
    END DO
    RETURN

    END SUBROUTINE expand_pattern

!-  G A L A H A D -  S L B L T _ e x p a n d _ m a t r i x  S U B R O U T I N E

    SUBROUTINE expand_matrix( n, nz, ptr, row, val, aptr, arow, aval )

!  specialised half->full matrix conversion

!  given lower triangular part of A held in row, val and ptr, expand to
!  upper and lower triangular parts

    IMPLICIT none
    INTEGER( ip_ ), INTENT( IN )   :: n !  order of system
    INTEGER( long_ ), INTENT( IN )   :: nz
    INTEGER( long_ ), INTENT( IN )   :: ptr( n + 1 )
    INTEGER( ip_ ), INTENT( IN )   :: row( nz )
    REAL( rp_ ), INTENT( IN )  :: val( nz )
    INTEGER( long_ ), INTENT( OUT )  :: aptr( n + 1 )
    INTEGER( ip_ ), INTENT( OUT )  :: arow( 2 * nz )
    REAL( rp_ ), INTENT( OUT ) :: aval( 2 * nz )

    INTEGER( ip_ ) :: i, j
    INTEGER( long_ ) :: kk, ipos, jpos
    REAL( rp_ ) :: atemp

!  set aptr( j ) to hold no. nonzeros in column j

    aptr( : ) = 0
    DO j = 1, n
      DO kk = ptr( j ), ptr( j + 1 ) - 1
        i = row( kk )
        aptr( i ) = aptr( i ) + 1
        IF ( j == i ) CYCLE
        aptr( j ) = aptr( j ) + 1
      END DO
    END DO

!  set aptr( j ) to point to where row indices will end in arow

    DO j = 2, n
      aptr( j ) = aptr( j - 1 ) + aptr( j )
    END DO
    aptr( n + 1 ) = aptr( n ) + 1

!  fill arow, aval and aptr

    DO j = 1, n
      DO kk = ptr( j ), ptr( j + 1 ) - 1
        i = row( kk )
        atemp = val( kk )
        ipos = aptr( i )
        arow( ipos ) = j
        aval( ipos ) = atemp
        aptr( i ) = ipos - 1
        IF ( j == i ) CYCLE
        jpos = aptr( j )
        arow( jpos ) = i
        aval( jpos ) = atemp
        aptr( j ) = jpos - 1
      END DO
    END DO
    DO j = 1,n
      aptr( j ) = aptr( j ) + 1
    END DO
    RETURN

    END SUBROUTINE expand_matrix

!-*-  G A L A H A D -  S L B L T _ c o m p u t e _ f l o p s  F U N C T I O N -*

    FUNCTION compute_flops( nnodes, sptr, rptr, node )

!   compute flops for processing a node
!    akeep Information generated in analysis phase by SLBLT
!    node Node

    IMPLICIT none

    INTEGER( long_ ) :: compute_flops !  return value
    INTEGER( ip_ ), INTENT( IN ) :: nnodes
    INTEGER( ip_ ), DIMENSION( nnodes + 1 ), INTENT( IN ) :: sptr
    INTEGER( long_ ), DIMENSION( nnodes + 1 ), INTENT( IN ) :: rptr
    INTEGER( ip_ ), INTENT( IN ) :: node !  node index

    INTEGER( ip_ ) :: n, m !  node sizes
    INTEGER( long_ ) :: jj

    compute_flops = 0

    m = INT( rptr( node + 1 ) - rptr( node ) )
    n = sptr( node + 1 ) - sptr( node )
    DO jj = m - n + 1, m
      compute_flops = compute_flops + jj ** 2
    END DO

    END FUNCTION compute_flops

!-  G A L A H A D -  S L B L T _ find_subtree_partition  F U N C T I O N -

    SUBROUTINE find_subtree_partition( nnodes, sptr, sparent, rptr, control,   &
                                       topology, nparts, part, exec_loc,       &
                                       contrib_ptr, contrib_idx,               &
                                       contrib_dest, inform, st  )

!   partition an elimination tree for execution on different NUMA regions.
!
!   Start with a single tree, and proceed top DOwn splitting the largest subtree
!   (in terms of total flops) until we have a sufficient number of independent
!   subtrees. A sufficient number is such that subtrees can be assigned to NUMA
!   regions with a load balance no worse than max_load_inbalance.
!   Load balance is calculated as the maximum value over all regions of:
!   \f[ \frac{ n x_i } { \sum_j x_j } \f]
!   Where \f$ x_i \f$ is the number of flops assigned to region i and \f$ n \f$
!   is the total number of regions.
!
!   If the balance criterion cannot be satisfied after we have split into
!   2 * ( total regions ), we just use the best obtained value.
!
!   Parts are returned as contigous ranges of nodes. Part i consists of nodes
!   part( i ):part( i + 1 )-1
!
!    nnodes Total number of nodes
!    sptr Supernode pointers. Supernode i consists of nodes
!    sptr( i ):sptr( i + 1 )-1.
!    sparent Supernode parent array. Supernode i has parent sparent( i ).
!    rptr Row pointers. Supernode i has rows rlist( rptr( i ):rptr( i + 1 )-1 ).
!    topology Machine topology to partition for.
!    max_load_inbalance Number greater than 1.0 representing maximum
!    permissible load inbalance.
!    nparts Number of parts found.
!    parts List of part ranges. Part i consists of supernodes
!    part( i ):part( i + 1 )-1.
!    exec_loc Execution location. Part i should be run on NUMA region
!    exec_loc( i ) ( in 1:size( topology ) ), or on all regions if
!    exec_loc( i ) is -1.
!    contrib_ptr Contribution pointer. Part i has contribution from
!    subtrees contrib_idx( contrib_ptr( i ):contrib_ptr( i + 1 )-1 ).
!    contrib_idx List of contributing subtrees, see contrib_ptr.
!    contrib_dest Node to which each subtree listed in contrib_idx( : )
!    contributes.
!    st Allocation status parameter. If non-zero an allocation error
!          occurred.

    IMPLICIT none
    INTEGER( ip_ ), INTENT( IN ) :: nnodes
    INTEGER( ip_ ), DIMENSION( nnodes + 1 ), INTENT( IN ) :: sptr
    INTEGER( ip_ ), DIMENSION( nnodes ), INTENT( IN ) :: sparent
    INTEGER( long_ ), DIMENSION( nnodes + 1 ), INTENT( IN ) :: rptr
    TYPE( slblt_control_type ), INTENT( IN ) :: control
    TYPE( TOPOLOGY_numa_region ), DIMENSION( : ), INTENT( IN ) :: topology
    INTEGER( ip_ ), INTENT( OUT ) :: nparts
    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE, INTENT( INOUT ) :: part
    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE, INTENT( OUT ) :: exec_loc
    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE, INTENT( INOUT ) :: contrib_ptr
    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE, INTENT( INOUT ) :: contrib_idx
    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE, INTENT( OUT ) :: contrib_dest
    TYPE( slblt_inform_type ), INTENT( INOUT ) :: inform
    INTEGER( ip_ ), INTENT( OUT ) :: st

    INTEGER( ip_ ) :: i, j, k
    INTEGER( ip_ ) :: node
    INTEGER( long_ ), DIMENSION( : ), ALLOCATABLE :: flops
    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE :: size_order
    LOGICAL, DIMENSION( : ), ALLOCATABLE :: is_child
    REAL :: load_balance, best_load_balance
    INTEGER( ip_ ) :: nregion
    LOGICAL :: has_parent

!  count flops below each node

    ALLOCATE( flops( nnodes + 1 ), STAT = st )
    IF ( st /= 0 ) RETURN
    flops( : ) = 0
    DO node = 1, nnodes
      flops( node ) = flops( node ) + compute_flops( nnodes, sptr, rptr, node )
      j = sparent( node )
      flops( j ) = flops( j ) + flops( node )
    END DO

!  initialize partition to be all children of virtual root

    ALLOCATE( part( nnodes + 1 ), size_order( nnodes ), exec_loc( nnodes ),    &
              is_child( nnodes ), STAT = st )
    IF ( st /= 0 ) RETURN
    nparts = 0
    part( 1 ) = 1
    DO i = 1, nnodes
      IF ( sparent( i ) > nnodes ) THEN
        nparts = nparts + 1
        part( nparts + 1 ) = i + 1
        is_child( nparts ) = .TRUE. !  all subtrees are intially child subtrees
      END IF
    END DO
    CALL create_size_order( nparts, part, flops, size_order )

!  calculate number of regions

    nregion = SIZE( topology )

!  keep splitting until we meet balance criterion

    best_load_balance = HUGE( best_load_balance )

!  check load balance criterion

    DO i = 1, 2 * nregion
      load_balance = calc_exec_alloc( nparts, part, size_order, is_child,      &
                                      flops, topology, exec_loc, st )
      IF ( st /= 0 ) RETURN
      best_load_balance = min( load_balance, best_load_balance )
      IF ( load_balance < control%max_load_inbalance ) EXIT !  allocation is ok

!  split tree further

      CALL split_tree( nparts, part, size_order, is_child, sparent, flops, st )
      IF ( st /= 0 ) RETURN
    END DO

    IF ( control%print_level >= 1 .AND. control%out >= 0 )                     &
      WRITE ( control%out, *  )                                                &
        "[find_subtree_partition] load_balance = ", best_load_balance

!  consolidate adjacent non-children nodes into same part and regn exec_alloc
!print  *
!print  * , "pre merge", part( 1 : nparts + 1 )
!print  * , "exec_loc ", exec_loc( 1 : nparts )

    j = 1
    DO i = 2, nparts
      part( j + 1 ) = part( i )

!  we cannot merge j and i

      IF ( is_child( i ) .OR. is_child( j ) ) THEN
        j = j + 1
        is_child( j ) = is_child( i )
      END IF
    END DO
    part( j + 1 ) = part( nparts + 1 )
    nparts = j

!print  * , "post merge", part( 1 : nparts + 1 )

    CALL create_size_order( nparts, part, flops, size_order )
    load_balance = calc_exec_alloc( nparts, part, size_order, is_child,        &
                                    flops, topology, exec_loc, st )
    IF ( st /= 0 ) RETURN
!print  * , "exec_loc ", exec_loc( 1 : nparts )

!  merge adjacent subtrees that are executing on the same node so long as
!  there is no more than one contribution to a parent subtree

    j = 1
    k = sparent( part( j + 1 ) - 1 )
    has_parent = ( k <= nnodes )
    DO i = 2, nparts
      part( j + 1 ) = part( i )
      exec_loc( j + 1 ) = exec_loc( i )
      k = sparent( part( i + 1 ) - 1 )

!  we cannot merge j and i

      IF ( exec_loc( i ) /= exec_loc( j ) .OR.                                 &
          ( has_parent .AND. k <= nnodes ) ) THEN
        j = j + 1
        has_parent = .FALSE.
      END IF
      has_parent = has_parent.OR.( k<=nnodes )
    END DO
    part( j + 1 ) = part( nparts + 1 )
    nparts = j

!  discover contribution blocks that are input to each part

    ALLOCATE( contrib_ptr( nparts + 3 ), contrib_idx( nparts ),                &
              contrib_dest( nparts ), STAT = st )
    IF ( st /= 0 ) RETURN

!  count contributions at offset + 2

    contrib_ptr( 3 : nparts + 3 ) = 0
    DO i = 1, nparts - 1 !  by definition, last part has no parent
      j = sparent( part( i + 1 ) - 1 ) !  node index of parent
      IF ( j > nnodes ) CYCLE !  part is a root
      k = i + 1 !  part index of j
      DO WHILE( j >= part( k + 1 ) )
        k = k + 1
      END DO
      contrib_ptr( k + 2 ) = contrib_ptr( k + 2 ) + 1
    END DO

!  discover if contrib_ptr starts at offset  + 1

    contrib_ptr( 1 : 2 ) = 1
    DO i = 1, nparts
       contrib_ptr( i + 2 ) = contrib_ptr( i + 1 ) + contrib_ptr( i + 2 )
    END DO

!  drop sources into list

    DO i = 1, nparts - 1 !  by defn, last part has no parent
      j = sparent( part( i + 1 ) - 1 ) !  node index of parent

!  part is a root

      IF ( j > nnodes ) THEN
        contrib_idx( i ) = nparts + 1
        CYCLE
      END IF
      k = i + 1 !  part index of j
      DO while ( j >= part( k + 1 ) )
        k = k + 1
      END DO
      contrib_idx( i ) = contrib_ptr( k + 1 )
      contrib_dest( contrib_idx( i ) ) = j
      contrib_ptr( k + 1 ) = contrib_ptr( k + 1 ) + 1
    END DO
    contrib_idx( nparts ) = nparts + 1 !  last part must be a root

!  fill out inform

    inform%nparts = nparts
    inform%flops = flops( nnodes + 1 )
    RETURN

    END SUBROUTINE find_subtree_partition

!-  G A L A H A D -  S L B L T _ calc_exec_alloc  F U N C T I O N -

    REAL FUNCTION calc_exec_alloc( nparts, part, size_order, is_child, flops,  &
                                   topology, exec_loc, st )

!   allocate execution of subtrees to resources and calculate load balance
!
!   Given the partition supplied, uses a greedy algorithm to assign subtrees to
!   the NUMA regions specified by topology and then returns the resulting load
!   balance as
!   \f[ \frac{\max_i(  n x_i  )} { \sum_j x_j } \f]
!   Where \f$ x_i \f$ is the number of flops assigned to region i and \f$ n \f$
!   is the total number of regions.
!
!   None-child subtrees are ignored ( they will be executed using all available
!   resources ). They are recorded with exec_loc -1.
!
!    nparts Number of parts.
!    parts List of part ranges. Part i consists of supernodes
!    part( i ):part( i + 1 )-1.
!    size_order Lists parts in decreasing order of flops.
!    i.e. size_order( 1 ) is the largest part.
!    is_child True if subtree is a child subtree ( has no contributions
!    from other subtrees ).
!    flops Number of floating points in subtree rooted at each node.
!    topology Machine topology to allocate execution for.
!    exec_loc Execution location. Part i should be run on NUMA region
!    exec_loc( i ) ( in 1:size( topology ) ).
!    st Allocation status parameter. If non-zero an allocation error
!          occurred.
!    Load balance value as detailed in subroutine description.
!    see also find_subtree_partition( )

    IMPLICIT none
    INTEGER( ip_ ), INTENT( IN ) :: nparts
    INTEGER( ip_ ), DIMENSION( nparts + 1 ), INTENT( IN ) :: part
    INTEGER( ip_ ), DIMENSION( nparts ), INTENT( IN ) :: size_order
    LOGICAL, DIMENSION( nparts ), INTENT( IN ) :: is_child
    INTEGER( long_ ), DIMENSION( * ), INTENT( IN ) :: flops
    TYPE( TOPOLOGY_numa_region ), DIMENSION( : ), INTENT( IN ) :: topology
    INTEGER( ip_ ), DIMENSION( nparts ), INTENT( OUT ) :: exec_loc
    INTEGER( ip_ ), INTENT( OUT ) :: st

    INTEGER( ip_ ) :: i, p, nregion, next
    INTEGER( long_ ) :: pflops
    REAL, DIMENSION( : ), ALLOCATABLE :: load_balance
    REAL :: total_balance

!  initialise in case of an error return

    calc_exec_alloc = huge( calc_exec_alloc )
    st = 0

    nregion = SIZE( topology )

!  simple round robin allocation over NUMA regions in decreasing size order.

    next = 1
    DO i = 1, nparts
      p = SIZE_order( i )

!  not a child subtree

      IF ( .NOT. is_child( p ) ) THEN
        exec_loc( p ) = - 1
        CYCLE
      END IF

      exec_loc( p ) = next
      next = next + 1
      IF ( next > nregion ) next = 1
    END DO

!  calculate load inbalance

    ALLOCATE( load_balance( nregion ), STAT = st )
    IF ( st /= 0 ) RETURN
    load_balance( : ) = 0.0
    total_balance = 0.0

!  sum total

    DO p = 1, nparts
      IF ( exec_loc( p ) ==  - 1 ) CYCLE !  not a child subtree
      pflops = flops( part( p + 1 ) - 1 )
      load_balance( exec_loc( p ) )                                            &
         = load_balance( exec_loc( p ) ) + REAL( pflops )
      total_balance = total_balance + REAL( pflops )
    END DO

!  calculate n * max( x_i ) / sum( x_j )

    calc_exec_alloc                                                            &
      = REAL( nregion ) * maxval( load_balance( : ) ) / total_balance
    RETURN

    END FUNCTION calc_exec_alloc

!-*-  G A L A H A D -  S L B L T _ s p l i t _ t r e e  S U B R O U T I N E -*-

    SUBROUTINE split_tree( nparts, part, size_order, is_child, sparent, flops, &
                           st )

!   split tree into an additional part as required by find_subtree_partition( ).
!
!   split largest partition into two parts.
!
!   Note: We require all input parts to have a single root.
!
!    nparts Number of parts: normally increased by one on return.
!    part Part i consists of nodes part( i ):part( i + 1 ).
!    size_order Lists parts in decreasing order of flops.
!    i.e. size_order( 1 ) is the largest part.
!    is_child True if subtree is a child subtree ( has no contributions
!    from other subtrees ).
!    sparent Supernode parent array. Supernode i has parent sparent( i ).
!    flops Number of floating points in subtree rooted at each node.
!    st Allocation status parameter. If non-zero an allocation error
!          occurred.
!    see also find_subtree_partition( )

    IMPLICIT none
    INTEGER( ip_ ), INTENT( INOUT ) :: nparts
    INTEGER( ip_ ), DIMENSION( * ), INTENT( INOUT ) :: part
    INTEGER( ip_ ), DIMENSION( * ), INTENT( INOUT ) :: size_order
    LOGICAL, DIMENSION( * ), INTENT( INOUT ) :: is_child
    INTEGER( ip_ ), DIMENSION( * ), INTENT( IN ) :: sparent
    INTEGER( long_ ), DIMENSION( * ), INTENT( IN ) :: flops
    INTEGER( ip_ ), INTENT( OUT ) :: st

    INTEGER( ip_ ) :: i, nchild, root, to_split, old_nparts
    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE :: children, temp

!  look for all children of root in biggest child part

    nchild = 0
    ALLOCATE( children( 10 ), STAT = st ) !  we will resize if necessary
    IF ( st /= 0 ) RETURN

!  find biggest child subtree

    to_split = 1
    DO WHILE( .NOT. is_child( size_order( to_split ) ) )
      to_split = to_split + 1
    END DO
    to_split = size_order( to_split )

!  find all children of root

    root = part( to_split + 1 ) - 1
    DO i = part( to_split ), root - 1
      IF ( sparent( i ) == root ) THEN
        nchild = nchild + 1

!  increase size of children(:)

        IF ( nchild > SIZE( children ) ) THEN
          ALLOCATE( temp( 2 * SIZE( children ) ), STAT = st )
          IF ( st /= 0 ) RETURN
          temp( 1 : SIZE( children ) ) = children( : )
          DEALLOCATE( children )
          CALL move_alloc( temp, children )
        END IF
        children( nchild ) = i
      END IF
    END DO

!  check we can split safely

    IF ( nchild == 0 ) RETURN !  singleton node, can't split

!  Can safely split, so DO so. As part to_split was contigous, when
!  split the new parts fall into the same region. Thus, we first push any
!  later regions back to make room, then add the new parts.

    part( to_split + nchild + 1 : nparts + nchild + 1 )                        &
      = part( to_split + 1 : nparts + 1 )
    is_child( to_split + nchild + 1 : nparts + nchild )                        &
      = is_child( to_split + 1 : nparts )

!  new part corresponding to child i * ends * at part( to_split + i ) - 1

    DO i = 1, nchild
      part( to_split + i ) = children( i ) + 1
    END DO
    is_child( to_split:to_split + nchild - 1 ) = .TRUE.
    is_child( to_split + nchild ) = .FALSE. !  Newly created non-parent subtree
    old_nparts = nparts
    nparts = old_nparts + nchild

!  finally, recreate size_order array

    CALL create_size_order( nparts, part, flops, size_order )
    RETURN

    END SUBROUTINE split_tree

!-  G A L A H A D -  S L B L T _ create_size_order  S U B R O U T I N E -

    SUBROUTINE create_size_order( nparts, part, flops, size_order )

!  determine order of subtrees based on size
!
!  note sorting algorithm could be improved if this becomes a bottleneck
!
!   nparts - number of parts: normally increased by one on return
!   part - part i consists of nodes part( i ):part( i + 1 )
!   flops - number of floating points in subtree rooted at each node
!   size_order - lists parts in decreasing order of flops, i.e.
!                size_order( 1 ) is the largest part

    IMPLICIT none
    INTEGER( ip_ ), INTENT( IN ) :: nparts
    INTEGER( ip_ ), DIMENSION( nparts + 1 ), INTENT( IN ) :: part
    INTEGER( long_ ), DIMENSION( * ), INTENT( IN ) :: flops
    INTEGER( ip_ ), DIMENSION( nparts ), INTENT( OUT ) :: size_order

    INTEGER( ip_ ) :: i, j
    INTEGER( long_ ) :: iflops

    DO i = 1, nparts

!  we assume parts 1:i-1 are in order and aim to insert part i

      iflops = flops( part( i + 1 ) - 1 )
      DO j = 1, i - 1

! exit if node i belongs in position j

        IF ( iflops > flops( part( j + 1 ) - 1 ) ) EXIT
      END DO
      size_order( j + 1 : i ) = size_order( j : i - 1 )
      size_order( j ) = i
    END DO
    RETURN

    END SUBROUTINE create_size_order

!-  G A L A H A D -  S L B L T _ p r i n t _ a t r e e  S U B R O U T I N E -

    SUBROUTINE print_atree( nnodes, sptr, sparent, rptr )

!   prints assembly tree

    IMPLICIT none
    INTEGER( ip_ ), INTENT( IN ) :: nnodes
    INTEGER( ip_ ), DIMENSION( nnodes + 1 ), INTENT( IN ) :: sptr
    INTEGER( ip_ ), DIMENSION( nnodes ), INTENT( IN ) :: sparent
    INTEGER( long_ ), DIMENSION( nnodes + 1 ), INTENT( IN ) :: rptr

    INTEGER( ip_ ) :: node
    INTEGER( ip_ ) :: n, m !  node sizes
    INTEGER( long_ ), DIMENSION( : ), ALLOCATABLE :: flops
    INTEGER( ip_ ) :: j
    REAL :: tot_weight, weight

!  count flops below each node

    ALLOCATE( flops( nnodes + 1 ) )
    flops( : ) = 0
    DO node = 1, nnodes
      flops( node ) = flops( node ) + compute_flops( nnodes, sptr, rptr, node )
      j = sparent( node )
      IF( j > 0 ) flops( j ) = flops( j ) + flops( node )
!   print  * , "Node ", node, "parent", j, " flops ", flops( node )
    END DO
    tot_weight = REAL( flops( nnodes ) )

    OPEN( 2, file = "atree.dot" )
    WRITE( 2, '( "graph atree {" )' )
    WRITE( 2, '( "node [" )' )
    WRITE( 2, '( "style=filled" )' )
    WRITE( 2, '( "]" )' )

    DO node = 1, nnodes

      weight = REAL( flops( node ) ) / tot_weight

      IF ( weight < 0.01 ) CYCLE !  Prune smallest nodes

      n = sptr( node + 1 ) - sptr( node )
      m = int( rptr( node + 1 ) - rptr( node ) )

!  node idx

      WRITE( 2, '( i10 )', ADVANCE = 'no' ) node
      WRITE( 2, '( " " )', ADVANCE = 'no' )
      WRITE( 2, '( "[" )', ADVANCE = 'no' )

!  node label

      WRITE( 2, '( "label=""" )', ADVANCE = 'no' )
      WRITE( 2, '( "node:", i5,"\n" )', ADVANCE = 'no' ) node
      WRITE( 2, '( "m:", i5,"\n" )', ADVANCE = 'no' ) m
      WRITE( 2, '( "n:", i5,"\n" )', ADVANCE = 'no' ) n
      WRITE( 2, '( "w:", f6.2,"\n" )', ADVANCE = 'no' ) 100 * weight
      WRITE( 2, '( """" )', ADVANCE = 'no' )

!  node color

      WRITE( 2, '( " fillcolor=white" )', ADVANCE = 'no' )

      WRITE( 2, '( "]" )', ADVANCE = 'no' )
      WRITE( 2, '( " " )' )

!  parent node

      IF ( sparent( node ) /= - 1 )                                            &
        WRITE( 2, '( i10, "--", i10 )' )sparent( node ), node
    END DO

    WRITE( 2, '( "}" )' )
    CLOSE( 2 )
    RETURN

    END SUBROUTINE print_atree

!-  G A L A H A D -  S L B L T _ print_atree_part  S U B R O U T I N E -

    SUBROUTINE print_atree_part( nnodes, sptr, sparent, rptr, topology,        &
                                 nparts, part, exec_loc )

!   prints assembly tree with partitions

    IMPLICIT none
    INTEGER( ip_ ), INTENT( IN ) :: nnodes
    INTEGER( ip_ ), DIMENSION( nnodes + 1 ), INTENT( IN ) :: sptr
    INTEGER( ip_ ), DIMENSION( nnodes ), INTENT( IN ) :: sparent
    INTEGER( long_ ), DIMENSION( nnodes + 1 ), INTENT( IN ) :: rptr
    TYPE( TOPOLOGY_numa_region ), DIMENSION( : ), INTENT( IN ) :: topology
    INTEGER( ip_ ), INTENT( IN ) :: nparts
    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE, INTENT( IN ) :: part
    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE, INTENT( IN ) :: exec_loc

    INTEGER( ip_ ) :: node
    INTEGER( ip_ ) :: n, m !  Node DIMENSIONs
    INTEGER( ip_ ) :: region !  Where to execute node
    INTEGER( long_ ), DIMENSION( : ), ALLOCATABLE :: flops
    REAL :: tot_weight, weight
    INTEGER( ip_ ) :: i, j
    CHARACTER(  LEN = 5 ) :: part_str
    REAL :: small

    small = 0.001

!  count flops below each node

    ALLOCATE( flops( nnodes + 1 ) )
    flops( : ) = 0
    DO node = 1, nnodes
      flops( node ) = flops( node ) + compute_flops( nnodes, sptr, rptr, node )
      j = sparent( node )
      IF( j > 0 ) flops( j ) = flops( j ) + flops( node )
!     print  * , "Node ", node, "parent", j, " flops ", flops( node )
    END DO
    tot_weight = REAL( flops( nnodes ) )

    OPEN( 2, file="atree_part.dot" )
    WRITE( 2, '( "graph atree {" )' )
    WRITE( 2, '( "node [" )' )
    WRITE( 2, '( "style=filled" )' )
    WRITE( 2, '( "]" )' )

    DO i = 1, nparts
      region = exec_loc( i )
!     print  * , "part = ", i, ", exec_loc = ", exec_loc( i ),                 &
!                ", region = ", region

      WRITE( part_str, '( i5 )' )part( i )
      WRITE( 2, * )"subgraph cluster"// adjustl( trim( part_str ) ) // " {"
      WRITE( 2, * )"color=black"
      WRITE( 2, '( "label=""" )', ADVANCE = 'no' )
      WRITE( 2, '( "part:", i5,"\n" )', ADVANCE = 'no' ) i
      WRITE( 2, '( "region:", i5,"\n" )', ADVANCE = 'no' ) region
      WRITE( 2, '( "exec_loc:", i5,"\n" )', ADVANCE = 'no' ) exec_loc( i )
      WRITE( 2, '( """" )', ADVANCE = 'no' )

      DO node = part( i ), part( i + 1 ) - 1

        weight = REAL( flops( node ) ) / tot_weight
        IF ( weight < small ) CYCLE !  Prune smallest nodes

        n = sptr( node + 1 ) - sptr( node )
        m = int( rptr( node + 1 ) - rptr( node ) )

!  node idx

        WRITE( 2, '( i10 )', ADVANCE = 'no' ) node
        WRITE( 2, '( " " )', ADVANCE = 'no' )
        WRITE( 2, '( "[" )', ADVANCE = 'no' )

!  node label

        WRITE( 2, '( "label=""" )', ADVANCE = 'no' )
        WRITE( 2, '( "node:", i5,"\n" )', ADVANCE = 'no' ) node
        WRITE( 2, '( "m:", i5,"\n" )', ADVANCE = 'no' ) m
        WRITE( 2, '( "n:", i5,"\n" )', ADVANCE = 'no' ) n
        WRITE( 2, '( "w:", f6.2,"\n" )', ADVANCE = 'no' ) 100 * weight
        WRITE( 2, '( """" )', ADVANCE = 'no' )

!  node color

        WRITE( 2, '( " fillcolor=white" )', ADVANCE = 'no' )

        WRITE( 2, '( "]" )', ADVANCE = 'no' )
        WRITE( 2, '( " " )' )
      END DO

      WRITE( 2, '( "}" )' ) !  Subgraph

      DO node = part( i ), part( i + 1 ) - 1
        weight = REAL( flops( node ) ) / tot_weight
        IF ( weight < small ) CYCLE !  Prune smallest nodes
        IF ( sparent( node ) /=  - 1 )                                         &
          WRITE( 2, '( i10, "--", i10 )' ) sparent( node ), node
      END DO
    END DO

    WRITE( 2, '( "}" )' ) !  Graph
    CLOSE( 2 )
    RETURN

    END SUBROUTINE print_atree_part

!-  G A L A H A D -  S L B L T _ b u i l d _ m a p   S U B R O U T I N E -

    SUBROUTINE build_map( n, ptr, row, perm, invp, nnodes, sptr, rptr, rlist,  &
                          nptr, nlist, st )

!   build a map from A to nodes
!    lcol(nlist( 2,i )) = val(nlist( 1,i ))
!    nptr defines start of each node in nlist

    IMPLICIT none

!  original matrix A

    INTEGER( ip_ ), INTENT( IN ) :: n
    INTEGER( long_ ), DIMENSION( n + 1 ), INTENT( IN ) :: ptr
    INTEGER( ip_ ), DIMENSION( ptr( n + 1 ) - 1 ), INTENT( IN ) :: row

!  permutation and its inverse ( some entries of perm may be negative to
!  act as flags for 2x2 pivots, so need to use abs( perm ) )

    INTEGER( ip_ ), DIMENSION( n ), INTENT( IN ) :: perm
    INTEGER( ip_ ), DIMENSION( n ), INTENT( IN ) :: invp

!  supernode partition of L

    INTEGER( ip_ ), INTENT( IN ) :: nnodes
    INTEGER( ip_ ), DIMENSION( nnodes + 1 ), INTENT( IN ) :: sptr

!  row indices of L

    INTEGER( long_ ), DIMENSION( nnodes + 1 ), INTENT( IN ) :: rptr
    INTEGER( ip_ ), DIMENSION( rptr( nnodes + 1 ) - 1 ), INTENT( IN ) :: rlist

!  output mapping

    INTEGER( long_ ), DIMENSION( nnodes + 1 ), INTENT( OUT ) :: nptr
    INTEGER( long_ ), DIMENSION( 2, ptr( n + 1 ) - 1 ), INTENT( OUT ) :: nlist

!  error check paramter

    INTEGER( ip_ ), INTENT( OUT ) :: st
    INTEGER( ip_ ) :: i, j, k, blkm, col, node
    INTEGER( long_ ) :: ii, jj, pp
    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE :: ptr2, row2
    INTEGER( long_ ), DIMENSION( : ), ALLOCATABLE :: origin
    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE :: map

    ALLOCATE( map( n ), ptr2( n + 3 ), row2( ptr( n + 1 ) - 1 ),               &
              origin( ptr( n + 1 ) - 1 ), STAT = st )
    IF ( st /= 0 ) RETURN

!  build transpose of A in ptr2, row2. Store original posn of entries in
!  origin array.

!  Count number of entries in row i in ptr2( i + 2 ). Don't include diagonals.

    ptr2( : ) = 0
    DO i = 1, n
      DO jj = ptr( i ), ptr( i + 1 ) - 1
        k = row( jj )
        IF ( k == i ) CYCLE
        ptr2( k + 2 ) = ptr2( k + 2 ) + 1
      END DO
    END DO

!  compute row starts such that row i starts in posn ptr2( i + 1 )

    ptr2( 1 : 2 ) = 1
    DO i = 1, n
      ptr2( i + 2 ) = ptr2( i + 2 ) + ptr2( i + 1 )
    END DO

!  drop entries into place

    DO i = 1, n
      DO jj = ptr( i ), ptr( i + 1 ) - 1
        k = row( jj )
        IF ( k == i ) CYCLE
        row2( ptr2( k + 1 ) ) = i
        origin( ptr2( k + 1 ) ) = jj
        ptr2( k + 1 ) = ptr2( k + 1 ) + 1
      END DO
    END DO

!  build nptr, nlist map

    pp = 1
    DO node = 1, nnodes
      blkm = int( rptr( node + 1 ) - rptr( node ) )
      nptr( node ) = pp

!  build map for node indices

      DO jj = rptr( node ), rptr( node + 1 ) - 1
        map( rlist( jj ) ) = int( jj-rptr( node ) + 1 )
      END DO

!  build nlist from A-lower transposed

      DO j = sptr( node ), sptr( node + 1 ) - 1
        col = invp( j )
        DO i = ptr2( col ), ptr2( col + 1 ) - 1
          k = ABS( perm( row2( i ) ) ) !  row of L
          IF ( k < j ) CYCLE
          nlist( 2,pp ) = ( j-sptr( node ) ) * blkm + map( k )
          nlist( 1,pp ) = origin( i )
          pp = pp + 1
        END DO
      END DO

 !  build nlist from A-lower

      DO j = sptr( node ), sptr( node + 1 ) - 1
        col = invp( j )
        DO ii = ptr( col ), ptr( col + 1 ) - 1
          k = ABS( perm( row( ii ) ) ) !  row of L
          IF ( k < j ) CYCLE
          nlist( 2,pp ) = ( j-sptr( node ) ) * blkm + map( k )
          nlist( 1,pp ) = ii
          pp = pp + 1
        END DO
      END DO
    END DO
    nptr( nnodes + 1 ) = pp
    RETURN

    END SUBROUTINE build_map

!   ============================================================================
!   ================ extracted from SPRAL_CORE_ANALYSE module ==================
!   ============================================================================

!-  G A L A H A D -  S L B L T _ b a s i c _ a n a l y s e  S U B R O U T I N E

    SUBROUTINE basic_analyse( n, ptr, row, perm, nnodes, sptr, sparent, rptr,  &
                              rlist, nemin, info, stat, nfact, nflops )

!  Outline analysis routine
!
!  for assembled matrix input, this subroutine performs a full analysis.
!  This is essentially a wrapper around the rest of the package.
!
!  Performance might be improved by:
!  * Improving the sort algorithm used in find_row_idx
!
    IMPLICIT none

 !  dimension of system

    INTEGER( ip_ ), INTENT( IN ) :: n

!  column pointers

    INTEGER( long_ ), DIMENSION( n + 1 ), INTENT( IN ) :: ptr

!  row indices

    INTEGER( ip_ ), DIMENSION( ptr( n + 1 ) - 1 ), INTENT( IN ) :: row

!  perm( i ) must hold position of i in the pivot sequence.
!  On exit, holds the pivot order to be used by factorization.

    INTEGER( ip_ ), DIMENSION( n ), INTENT( INOUT ) :: perm

!  number of supernodes found

    INTEGER( ip_ ), INTENT( OUT ) :: nnodes

!  supernode pointers

    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE, INTENT( OUT ) :: sptr

!  assembly tree

    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE, INTENT( OUT ) :: sparent

!  pointers to rlist

    INTEGER( long_ ), DIMENSION( : ), ALLOCATABLE, INTENT( OUT ) :: rptr

!  row lists

    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE, INTENT( OUT ) :: rlist

!  node amalgamation parameter

    INTEGER( ip_ ), INTENT( IN ) :: nemin
    INTEGER( ip_ ), INTENT( OUT ) :: info
    INTEGER( ip_ ), INTENT( OUT ) :: stat
    INTEGER( long_ ), INTENT( OUT ) :: nfact
    INTEGER( long_ ), INTENT( OUT ) :: nflops

    INTEGER( ip_ ) :: i

!  inverse permutation of perm

    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE :: invp
    INTEGER( ip_ ) :: j
    INTEGER( ip_ ) :: realn !  number of variables with an actual entry present
    INTEGER( ip_ ) :: st !  stat argument in allocate calls

    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE :: scc

!  number of entries in each column

    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE :: cc

!  parent of each node in etree

    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE :: parent

!  temporary permutation  vector

    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE :: tperm

!  quick exit for n < 0.
!  ERROR_ALLOCATION will be signalled, but since allocation status cannot be
!  negative, in this way info about the invalid argument ( n < 0 ) is conveyed

    IF ( n < 0 ) THEN
      st = n
    ELSE
      st = 0
    END IF
    IF ( st /= 0 ) GO TO 490

!  initialize return code to success

    info = 0

!  ensure ALLOCATABLE output arguments are deallocated

    DEALLOCATE( sptr, STAT = st )
    DEALLOCATE( sparent, STAT = st )
    DEALLOCATE( rptr, STAT = st )
    DEALLOCATE( rlist, STAT = st )

!  initialise inverse permutation and check for duplicates

    ALLOCATE( invp( n ), STAT = st )
    IF ( st /= 0 ) GO TO 490
    DO i = 1, n
      j = perm( i )
      invp( j ) = i
    END DO

    realn = n !  Assume full rank

!  build elimination tree

    ALLOCATE( parent( n ), STAT = st )
    IF ( st /= 0 ) GO TO 490
    CALL find_etree( n, ptr, row, perm, invp, parent, st )
    IF ( st /= 0 ) GO TO 490

!  postorder tree (modifies perm!)

    CALL find_postorder( n, realn, ptr, perm, invp, parent, st )
    IF ( st /= 0 ) GO TO 490

    IF ( n /= realn ) info = SLBLT_WARNING_ANALYSIS_SINGULAR

!  determine column counts

    ALLOCATE( cc( n + 1 ), STAT = st )
    IF ( st /= 0 ) GO TO 490
    CALL find_col_counts( n, ptr, row, perm, invp, parent, cc, st )
    IF ( st /= 0 ) GO TO 490

!  identify supernodes

    ALLOCATE( tperm( n ), sptr( n + 1 ), sparent( n ), scc( n ), STAT = st )
    IF ( st /= 0 ) GO TO 490
    CALL find_supernodes( n, realn, parent, cc, tperm, nnodes, sptr, sparent,  &
                          scc, nemin, info, st )
    IF ( info < 0 ) RETURN

!  apply permutation to obtain final elimination order

    CALL apply_perm( n, tperm, perm, invp, cc )

!  determine column patterns - keep%nodes( : )%index

    ALLOCATE( rptr( nnodes + 1 ), rlist( sum( scc( 1 : nnodes ) ) ), STAT = st )
    IF ( st /= 0 ) GO TO 490
    CALL find_row_lists( n, ptr, row, perm, invp, nnodes, sptr,                &
                         sparent, scc, rptr, rlist, info, st )
    IF ( st /= 0 ) GO TO 490

!  calculate info%num_factor and info%num_flops

    CALL calc_stats( nnodes, sptr, scc, nfact=nfact, nflops=nflops )

!  sort entries of row lists

    CALL dbl_tr_sort( n, nnodes, rptr, rlist, st )
    IF ( st /= 0 ) GO TO 490
    RETURN

!  error handlers

490 CONTINUE
    info = GALAHAD_error_allocate
    stat = st
    RETURN

    END SUBROUTINE basic_analyse

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
!  Elimination tree routines
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

!-*-  G A L A H A D -  S L B L T _ f i n d _ e t r e e  S U B R O U T I N E -*-

    SUBROUTINE find_etree( n, ptr, row, perm, invp, parent, st )

!  this subroutine determines the elimination tree of a PAP^T where A is a
!  sparse symmetric matrix stored in compressed sparse column form with
!  entries both above and below the diagonal present in the argument matrix.
!  P is a permutation stored in order such that order(i) gives the pivot
!  position of column i. i.e. order(3) = 5 means that the fifth pivot is A_33
!
!  The elimination tree is returned in the array parent. parent( i ) gives the
!  parent in the elimination tree of pivot i
!
!  The algorithm used is that of Liu [1]
!
!  [1] Liu, J. W. 1986. A compact row storage scheme for Cholesky factors using
!      elimination trees. ACM TOMS 12, 2, 127--148

    IMPLICIT none
    INTEGER( ip_ ), INTENT( IN ) :: n !  DIMENSION of system

!  column pointers of A

    INTEGER( long_ ), DIMENSION( n + 1 ), INTENT( IN ) :: ptr

!  row indices of A

    INTEGER( ip_ ), DIMENSION( ptr( n + 1 ) - 1 ), INTENT( IN ) :: row

!  perm(i) is the pivot position of column i

    INTEGER( ip_ ), DIMENSION( n ), INTENT( IN ) :: perm
    INTEGER( ip_ ), DIMENSION( n ), INTENT( IN ) :: invp !  inverse of perm

!  parent(i) is the parent of pivot i in the elimination tree

    INTEGER( ip_ ), DIMENSION( n ), INTENT( OUT ) :: parent
    INTEGER( ip_ ), INTENT( OUT ) :: st !  stat parmeter for allocate calls

    INTEGER( long_ ) :: i !  next index into row
    INTEGER( ip_ ) :: j !  current entry in row
    INTEGER( ip_ ) :: k !  current ancestor
    INTEGER( ip_ ) :: l !  next ancestor
    INTEGER( ip_ ) :: piv !  current pivot
    INTEGER( ip_ ) :: rowidx !  current column of A = invp( piv )

!  virtual forest, used for path compression ( shortcuts to top of each tree )

    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE :: vforest

!  allocate virtual forest and initialise it

    ALLOCATE( vforest( n ), STAT = st )
    IF ( st /= 0 ) RETURN
    vforest( : ) = n + 1

!  loop over rows of A in pivot order

    piv = 1
    DO WHILE ( piv <= n )
!     print  * , "row ", piv
      rowidx = invp( piv )

!  loop over entries in row in lower triangle of PAP^T

      DO i = ptr( rowidx ), ptr( rowidx + 1 ) - 1
        j = perm( row( i ) )
        IF ( j >= piv ) CYCLE !  not in lower triangle
!       print  * , "  entry ", j
        k = j
        DO WHILE ( vforest( k ) < piv )
          l = vforest( k )
          vforest( k ) = piv
          k = l
        END DO

!  check if we have already done this pivot

        IF ( vforest( k ) == piv ) CYCLE
        parent( k ) = piv
        vforest( k ) = piv
      END DO
      parent( piv ) = n + 1 !  set to be a root if not overwritten
      piv = piv + 1 !  move on to next pivot
    END DO
    RETURN

    END SUBROUTINE find_etree

!-  G A L A H A D -  S L B L T _ find_postorder  S U B R O U T I N E -

    SUBROUTINE find_postorder( n, realn, ptr, perm, invp, parent, st )

!  this subroutine will postorder the elimination tree. That is to say it will
!  reorder the nodes of the tree such that they are in depth-first search order
!
!  this is done by performing a depth-first search to identify mapping from the
!  original pivot order to the new one. This map is then applied to order, invp
!  and parent to enact the relabelling.

    IMPLICIT none
    INTEGER( ip_ ), INTENT( IN ) :: n
    INTEGER( ip_ ), INTENT( OUT ) :: realn
    INTEGER( long_ ), DIMENSION( n + 1 ), INTENT( IN ) :: ptr

!  perm(i) is the pivot  position of column i

    INTEGER( ip_ ), DIMENSION( n ), INTENT( INOUT ) :: perm
    INTEGER( ip_ ), DIMENSION( n ), INTENT( INOUT ) :: invp !  inverse of perm

!  parent(i) is the parent of pivot i in the elimination tree

    INTEGER( ip_ ), DIMENSION( n ), INTENT( INOUT ) :: parent
    INTEGER( ip_ ), INTENT( OUT ) :: st !  stat parmeter for allocate calls

!  chead(i) is first child of i

    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE :: chead

!  cnext(i) is next child of i

    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE :: cnext
    INTEGER( ip_ ) :: i
    INTEGER( ip_ ) :: id
    INTEGER( ip_ ) :: j

!  mapping from original pivot order to new one

    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE :: map
    INTEGER( ip_ ) :: node
    INTEGER( ip_ ) :: shead !  pointer to top of stack

!  stack for depth first search

    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE :: stack

    realn = n

!  build linked lists of children for each node

    ALLOCATE( chead( n + 1 ), cnext( n + 1 ), STAT = st )
    IF ( st /= 0 ) RETURN
    chead( : ) =  - 1 !  no parent if necessary
    DO i = n, 1,  - 1 !  do in reverse order so they come off in original order
      j = parent( i )
      cnext( i ) = chead( j )
      chead( j ) = i
    END DO

!  perform depth first search to build map

    ALLOCATE( map( n + 1 ), stack( n ), STAT = st )
    IF ( st /= 0 ) RETURN

!  place virtual root on top of stack

    shead = 1
    stack( shead ) = n + 1
    id = n + 1 !  next node id

    DO WHILE ( shead /= 0 )

!  get node from top of stack

      node = stack( shead )
      shead = shead - 1

!  number it

      map( node ) = id
      id = id - 1

!  place all its children on the stack such that the last child is
!  at the top of the stack and first child closest to the bottom

      IF ( node == n + 1 ) THEN

!  virtual root node, detect children with no entries at same time
!  placing those that are empty at the top of the stack
!  first do those which are proper roots

        i = chead( node )
        DO WHILE ( i /= - 1 )
          IF ( ptr( invp( i ) + 1 ) == ptr( invp( i ) ) ) THEN
            i = cnext( i )
            CYCLE
          END IF
          shead = shead + 1
          stack( shead ) = i
          i = cnext( i )
        END DO

!  second do those which are null roots

        i = chead( node )
        DO while ( i /=  - 1 )
          IF ( ptr( invp( i ) + 1 ) /= ptr( invp( i ) ) ) THEN
            i = cnext( i )
            CYCLE
          END IF
          realn = realn - 1
          shead = shead + 1
          stack( shead ) = i
          i = cnext( i )
         END DO
       ELSE !  A normal node
         i = chead( node )
         DO while ( i /=  - 1 )
           shead = shead + 1
           stack( shead ) = i
           i = cnext( i )
         END DO
       END IF
    END DO

!  Apply map to perm, invp and parent

!  invp is straight forward, use stack as a temporary

    stack( 1 : n ) = invp( 1 : n )
    DO i = 1, n
      j = map( i )
      invp( j ) = stack( i )
    END DO

!  perm can be easily done as the inverse of invp

    DO i = 1, n
      perm( invp( i ) ) = i
    END DO

!  parent is done in two stages. The first copies it to stack and permutes
!  parent( i ), but not the locations. i.e. if 1 is a parent of 3, and
!  map( 1 )=2 and map( 3 )=4, then the first stage sets stack( 1 ) = 4.
!  The second stage then permutes the entries of map back into parent

    DO i = 1, n
      stack( i ) = map( parent( i ) )
    END DO
    DO i = 1, n
      parent( map( i ) ) = stack( i )
    END DO
    RETURN

    END SUBROUTINE find_postorder

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
!  Column count routines
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

!-  G A L A H A D -  S L B L T _  find_col_counts  S U B R O U T I N E -

    SUBROUTINE find_col_counts( n, ptr, row, perm, invp, parent, cc, st )

!  this subroutine determines column counts given the elimination tree and
!  pattern of the matrix PAP^T
!
!  the algorithm is a specialisation of that given by Gilbert, Ng and Peyton
!  [1] to only determine column counts. It is also described in Section 4.4
!  "Row counts" of [2]
!
!  The essential technique is to determine the net number of entries introduced
!  at a node ( the "weight" in [1] ). This is composed over the following terms:
!   wt[i] = [ - #children of node i
!             - #common indices between children
!             + #additional "new" row indices from column of A ]
!
!  The clever part of this algorithm is how to determine the number of common
!  indices between the children. This is accomplished by storing the last column
!  at which an index was encountered, and a partial elimination tree. This
!  partial elimination tree consists of all nodes processed so far, plus their
!  parents. As we have a postorder on the tree, the current top of the tree
!  containing node i is the least common ancestor of node i and the current node
!  We then observe that the first time an index will be double counted is at the
!  least common ancestor of the current node and the last node where it was
!  encountered.
!
!  [1] Gilbert, Ng, Peyton, "An efficient algorithm to compute row and column
!      counts for sparse Cholesky factorization", SIMAX 15( 4 ) 1994
!
!  [2] Tim Davis's book "Direct Methods for Sparse Linear Systems", SIAM 2006

    IMPLICIT none
    INTEGER( ip_ ), INTENT( IN ) :: n !  dimension of system

!  column pointers of A

    INTEGER( long_ ), DIMENSION( n + 1 ), INTENT( IN ) :: ptr

!  row indices of A

    INTEGER( ip_ ), DIMENSION( ptr( n + 1 ) - 1 ), INTENT( IN ) :: row

!  perm(i) is the pivot position of column i

    INTEGER( ip_ ), DIMENSION( n ), INTENT( IN ) :: perm
    INTEGER( ip_ ), DIMENSION( n ), INTENT( IN ) :: invp !  inverse of perm

!  parent(i ) is the parent of pivot i in the elimination tree

    INTEGER( ip_ ), DIMENSION( n ), INTENT( IN ) :: parent

!  on exit, cc(i) is the number of entries in the lower triangular part of
!  L (includes diagonal) for the column containing pivot i. For most of the
!  routine however, it is used as a work space to track the net number of
!  entries appearing for the first time at node i of the elimination tree
!  (this may be negative)

    INTEGER( ip_ ), DIMENSION( n + 1 ), INTENT( OUT ) :: cc

    INTEGER( ip_ ), INTENT( OUT ) :: st !  stat parmeter for allocate calls

    INTEGER( ip_ ) :: col !  column of matrix associated with piv
    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE :: first !  first descendants
    INTEGER( ip_ ) :: i
    INTEGER( long_ ) :: ii

!  previous neighbour

    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE :: last_nbr
    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE :: last_p !  previous p?
    INTEGER( ip_ ) :: par !  parent node of piv
    INTEGER( ip_ ) :: piv !  current pivot
    INTEGER( ip_ ) :: pp !  last pivot where u was encountered
    INTEGER( ip_ ) :: lca !  least common ancestor of piv and pp
    INTEGER( ip_ ) :: u !  current entry in column col
    INTEGER( ip_ ) :: uwt !  weight of u
    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE :: vforest !  virtual forest

!  determine first descendants, and set cc = 1 for leaves and cc = 0 for
!  non-leaves

    ALLOCATE( first( n + 1 ), STAT = st )
    IF ( st /= 0 ) RETURN
    DO i = 1, n + 1
      first( i ) = i
    END DO
    DO i = 1, n
      par = parent( i )
      first( par ) = min( first( i ), first( par ) ) !  first descendant
      IF ( first( i ) == i ) THEN !  is it a leaf or not?
        cc( i ) = 1
      ELSE
         cc( i ) = 0
      END IF
    END DO
    cc( n + 1 ) = n + 1 !  Set to non-physical value

!  we store the partial elimination trees in a virtual forest. It is
!  initialised such that each node is in its own tree to begin with

    ALLOCATE( vforest( n + 1 ), STAT = st )
    IF ( st /= 0 ) RETURN
    vforest( : ) = 0

!  initialise previous pivot and neightbour arrays to indicate no previous
!  pivot or neightbour

    ALLOCATE( last_p( n + 1 ), last_nbr( n + 1 ), STAT = st )
    IF ( st /= 0 ) RETURN
    last_p( : ) = 0
    last_nbr( : ) = 0

!  determine cc( i ), the number of net new entries to pass up tree from
!  node i. Loop over entries in column below the diagonal

    DO piv = 1, n
      col = invp( piv )
      DO ii = ptr( col ), ptr( col + 1 ) - 1
        u = perm( row( ii ) )
        IF ( u <= piv ) CYCLE !  not in lower triangular part

!  check if entry has been seen by a descendant of this pivot, if
!  so we skip the tests that would first add one to the current
!  pivot's weight before then subtracting it again.

        IF ( first( piv ) > last_nbr( u ) ) THEN

 !  count new entry in current column

          uwt = 1
          cc( piv ) = cc( piv ) + uwt

 !  Determine least common ancestor of piv and the node at which
 !  u was last encountred

          pp = last_p( u )
          IF ( pp /= 0 ) THEN

!  u has been seen before, find top of partial elimination
!  tree for node pp

            lca = FIND( vforest, pp )

!  prevent double counting of u at node lca

            cc( lca ) = cc( lca ) - uwt
          END IF

!  update last as u has now been seen at piv.

          last_p( u ) = piv
        END IF

!  record last neighbour of u so we can determine if it has been
!  seen in this subtree before

        last_nbr( u ) = piv
      END DO

!  pass uneliminated variables up to parent

      par = parent( piv )
      cc( par ) = cc( par ) + cc( piv ) - 1

!  place the parent of piv into the same partial elimination tree as piv

      vforest( piv ) = par !  operation "UNION" from [1]
    END DO
    END SUBROUTINE find_col_counts

    INTEGER( ip_ ) function FIND( vforest, u )

!  return top most element of tree containing u.
!  Implements path compression to speed up subsequent searches.

    IMPLICIT none
    INTEGER( ip_ ), DIMENSION( : ), INTENT( INOUT ) :: vforest
    INTEGER( ip_ ), INTENT( IN ) :: u

    INTEGER( ip_ ) :: current, prev

    prev =  - 1
    current = u
    DO WHILE ( vforest( current ) /= 0 )
       prev = current
       current = vforest( current )
       IF ( vforest( current ) /= 0 ) vforest( prev ) = vforest( current )
    END DO

    FIND = current
    RETURN

    END FUNCTION FIND

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
!  Supernode amalgamation routines
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

!-  G A L A H A D -  S L B L T _ find_supernodes  S U B R O U T I N E -

    SUBROUTINE find_supernodes( n, realn, parent, cc, sperm, nnodes, sptr,     &
                                sparent, scc, nemin, info, st )

!  this subroutine identifies ( relaxed ) supernodes from the elimination tree
!  and column counts

!  A node, u, and its parent, v, are merged if:
!  ( a ) No new fill-in is introduced i.e. cc( v ) = cc( u )-1
!  ( b ) The number of columns in both u and v is less than nemin

!  Note: assembly tree must be POSTORDERED on output

    INTEGER( ip_ ), INTENT( IN ) :: n
    INTEGER( ip_ ), INTENT( IN ) :: realn

!  parent( i ) is the parent of supernode i in the elimination/assembly tree

    INTEGER( ip_ ), DIMENSION( n ), INTENT( IN ) :: parent

!  cc(i) is the column count of supernode i, including elements eliminated
!  at supernode i

    INTEGER( ip_ ), DIMENSION( n ), INTENT( IN ) :: cc

!  on exit contains a  permutation from pivot order to a new pivot order
!  with contigous  supernodes

    INTEGER( ip_ ), DIMENSION( n ), INTENT( OUT ) :: sperm
    INTEGER( ip_ ), INTENT( OUT ) :: nnodes !  number of supernodes
    INTEGER( ip_ ), DIMENSION( n + 1 ), INTENT( OUT ) :: sptr
    INTEGER( ip_ ), DIMENSION( n ), INTENT( OUT ) :: sparent
    INTEGER( ip_ ), DIMENSION( n ), INTENT( OUT ) :: scc
    INTEGER( ip_ ), INTENT( IN ) :: nemin
    INTEGER( ip_ ), INTENT( INOUT ) :: info
    INTEGER( ip_ ), INTENT( OUT ) :: st !  stat paremter from allocate calls

    INTEGER( ip_ ) :: i, j, k

!  used to track height  of tree

    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE :: height

!  flag array for nodes to  finalise

    LOGICAL, DIMENSION( : ), ALLOCATABLE :: mark

!  map vertex idx -> supernode idx

    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE :: map

!  number of eliminated  variables

    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE :: nelim

!  number of eliminated supervariables

    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE :: nvert
    INTEGER( ip_ ) :: node

!  temporary array of snode pars

    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE :: npar

!  parent of current node

    INTEGER( ip_ ) :: par

!  current head of stack

    INTEGER( ip_ ) :: shead

!  used to navigate tree

    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE :: stack
    INTEGER( ip_ ) :: v

!  heads of vertex linked  lists

    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE :: vhead

!  next element in linked  lists

    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE :: vnext

!  number of explicit  zeros

    INTEGER( long_ ), DIMENSION( : ), ALLOCATABLE :: ezero

!  chead( i ) is first child  of i

    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE :: chead

!  cnext( i ) is next child  of i

    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE :: cnext
    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE :: child
    INTEGER( ip_ ) :: nchild
    INTEGER( ip_ ) :: start !  First pivot in block pivot
    INTEGER( ip_ ) :: totalwt !  sum of weights

!  initialise supernode representation

    ALLOCATE( nelim( n + 1 ), nvert( n + 1 ), vhead( n + 1 ),                  &
              vnext( n + 1 ), stack( n ), height( n + 1 ), mark( n ), STAT = st)
    IF ( st /= 0 ) GO TO 490
    vnext( : ) =  - 1
    vhead( : ) =  - 1
    height( : ) = 1

!  initialise number of variables in each node

    nelim( 1 : n + 1 ) = 1
    totalwt = n
    nvert( 1 : n + 1 ) = 1 !  Note: Explicit bounds used to silence warning

    ALLOCATE( map( n + 1 ), npar( n + 1 ), ezero( n + 1 ), STAT = st )
    IF ( st /= 0 ) GO TO 490

    ezero( : ) = 0 !  Initially no explicit zeros
    ezero( n + 1 ) = huge( ezero ) !  ensure root is not merged

!  ensure virtual root never gets amlgamated

    nelim( n + 1 ) = totalwt + 1 + nemin

!  build child linked lists for nodes; merge block pivots if needed

    ALLOCATE( chead( n + 1 ), cnext( n + 1 ), child( n ), STAT = st )
    IF ( st /= 0 ) GO TO 490
    chead( : ) =  - 1 !  no parent if necessary
    DO i = realn, 1,  - 1 !  do in reverse order so come off in original order
      j = parent( i )
      cnext( i ) = chead( j )
      chead( j ) = i
    END DO

!  merge supernodes

    v = 1
    nnodes = 0
    start=n + 2
    DO par = 1, n + 1
      nchild = 0
      node = chead( par )
      DO while ( node /=  - 1 )
        nchild = nchild + 1
        child( nchild ) = node
        node = cnext( node )
      END DO
      CALL sort_by_val( nchild, child, cc, st )
      IF ( st /= 0 ) GO TO 490

      DO j = 1, nchild
        node = child( j )
        IF ( do_merge( node, par, nelim, cc, ezero, nemin ) ) THEN

!  merge contents of node into par. Delete node

          CALL merge_nodes( node, par, nelim, nvert, vhead, vnext, height,     &
                            ezero, cc )
          mark( node ) = .FALSE.
        ELSE
          mark( node ) = .TRUE.
        END IF
      END DO
    END DO

    DO node = 1, realn

!  node not merged, now a complete supernode

      IF ( .NOT. mark( node ) ) CYCLE

!  record start of supernode

      nnodes = nnodes + 1
      sptr( nnodes ) = v
      npar( nnodes ) = parent( node )
      scc( nnodes ) = cc( node ) + nelim( node ) - 1

!  record height in tree of parent vertices

      height( parent( node ) )                                                 &
        = MAX( height( parent( node ) ), height( node ) + 1 )

!  determine last vertex of node so we can number backwards

      v = v + nvert( node )
      k = v

!  loop over member vertices of node and number them

      shead = 1
      stack( shead ) = node
      DO while ( shead > 0 )
        i = stack( shead )
        shead = shead - 1

!  order current vertex

        k = k - 1
        sperm( i ) = k
        map( i ) = nnodes

!  stack successor, if any

        IF ( vnext( i ) /=  - 1 ) THEN
          shead = shead + 1
          stack( shead ) = vnext( i )
        END IF

!  descend into tree rooted at i

        IF ( vhead( i ) /=  - 1 ) THEN
          shead = shead + 1
          stack( shead ) = vhead( i )
        END IF
      END DO
    END DO
    sptr( nnodes + 1 ) = v !  Record end of final supernode
    map( n + 1 ) = nnodes + 1 !  virtual root vertex maps to virtual root sn
    npar( nnodes + 1 ) = n + 1

!  handle permutation of empty columns

    DO i = realn + 1, n
      sperm( i ) = i
    END DO

!  allocate arrays for return and copy data into them correctly

    DO node = 1, nnodes
      par = npar( node ) !  parent /vertex/ of supernode
      par = map( par )   !  parent /node/   of supernode
      sparent( node ) = par !  store parent
    END DO
    RETURN

490 CONTINUE
    info = GALAHAD_error_allocate
    RETURN

    END SUBROUTINE find_supernodes

!-  G A L A H A D -  S L B L T _ sort_by_val S U B R O U T I N E -

    RECURSIVE SUBROUTINE sort_by_val( n, idx, val, st )

!  sort n items labelled by idx into decreasing order of val( idx( i ) )

    IMPLICIT none
    INTEGER( ip_ ), INTENT( IN ) :: n
    INTEGER( ip_ ), DIMENSION( n ), INTENT( INOUT ) :: idx
    INTEGER( ip_ ), DIMENSION( : ), INTENT( IN ) :: val
    INTEGER( ip_ ), INTENT( OUT ) :: st

    INTEGER( ip_ ) :: ice_idx, ice_val, ik_idx, ik_val
    INTEGER( ip_ ) :: klo,kor,k,kdummy

    st = 0

    IF ( n >= minsz_ms ) THEN
      CALL sort_by_val_ms( n, idx, val, st )
    ELSE
      klo = 2
      kor = n

!  items kor, kor + 1, .... ,nchild are in order

     DO kdummy = klo, n
        ice_idx = idx( kor - 1 )
        ice_val = val( ice_idx )
        DO k = kor, n
          ik_idx = idx( k )
          ik_val = val( ik_idx )
          IF ( ice_val >= ik_val ) EXIT
          idx( k - 1 ) = ik_idx
        END DO
        idx( k - 1 ) = ice_idx
        kor = kor - 1
      END DO
    END IF
    RETURN

    END SUBROUTINE sort_by_val

!-  G A L A H A D -  S L B L T _ sort_by_val_ms  S U B R O U T I N E -

    RECURSIVE SUBROUTINE sort_by_val_ms( n, idx, val, st )

!  sort n items labelled by idx into decreasing order of val(idx(i))

!  merge sort version, dramatically improves performance for nodes with large
!  numbers of children (passes to simple sort for small numbers of entries)

    IMPLICIT none
    INTEGER( ip_ ), INTENT( IN ) :: n
    INTEGER( ip_ ), DIMENSION( n ), INTENT( INOUT ) :: idx
    INTEGER( ip_ ), DIMENSION( : ), INTENT( IN ) :: val
    INTEGER( ip_ ), INTENT( OUT ) :: st

    INTEGER( ip_ ) :: i, j, jj, jj2, k, kk, kk2
    INTEGER( ip_ ) :: mid
    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE :: work

    IF ( n <= 1 ) RETURN
    IF ( n < minsz_ms ) THEN
      CALL sort_by_val( n, idx, val, st )
      RETURN
    END IF
    mid = ( n - 1 ) / 2 + 1

!  Recurse to order half lists

    CALL sort_by_val_ms( mid, idx( 1 : mid ), val, st )
    IF ( st /= 0 ) RETURN
    CALL sort_by_val_ms( n - mid, idx( mid + 1 : n ), val, st )
    IF ( st /= 0 ) RETURN

!  merge two half lists, taking a copy of the first half list so we don't
!  overwrite it

    ALLOCATE( work( mid ), STAT = st )
    IF ( st /= 0 ) RETURN
    work( : ) = idx( 1 : mid )
    j = 1
    k = mid + 1
    jj = work( j )
    jj2 = val( jj )
    kk = idx( k )
    kk2 = val( kk )
    DO i = 1, n
      IF ( jj2 >= kk2 ) THEN
        idx( i ) = jj
        j = j + 1
        IF( j > mid ) EXIT
        jj = work( j )
        jj2 = val( jj )
      ELSE
        idx( i ) = kk
        k = k + 1
        IF ( k > n ) EXIT
        kk = idx( k )
        kk2 = val( kk )
      END IF
    END DO
    IF ( j <= mid ) idx( i + 1 : n ) = work( j : mid )
    RETURN

    END SUBROUTINE sort_by_val_ms

!-*-  G A L A H A D -  S L B L T _ d o _ m e r g e  F U C T T I O N -*-

    LOGICAL FUNCTION do_merge( node, par, nelim, cc, ezero, nemin )

!  return .TRUE. if we should merge node and par, .FALSE. if we should not

    IMPLICIT none
    INTEGER( ip_ ), INTENT( IN ) :: node !  node to merge and delete
    INTEGER( ip_ ), INTENT( IN ) :: par !  parent to merge into
    INTEGER( ip_ ), DIMENSION( : ), INTENT( IN ) :: nelim
    INTEGER( ip_ ), DIMENSION( : ), INTENT( IN ) :: cc
    INTEGER( long_ ), DIMENSION( : ), INTENT( IN ) :: ezero
    INTEGER( ip_ ), INTENT( IN ) :: nemin

    IF ( ezero( par ) == HUGE( ezero ) ) THEN
      do_merge = .FALSE.
      RETURN
    END IF

    do_merge = ( cc( par ) == cc( node ) - 1 .AND. nelim( par ) == 1 ) .OR.    &
               ( nelim( par ) < nemin .AND. nelim( node ) < nemin )
    RETURN

    END FUNCTION do_merge

!-  G A L A H A D -  S L B L T _ merge_nodes  S U B R O U T I N E -

    SUBROUTINE merge_nodes( node, par, nelim, nvert, vhead, vnext, height,     &
                            ezero, cc )

!  this subroutine merges node with its parent, deleting node in the process.

    IMPLICIT none
    INTEGER( ip_ ), INTENT( IN ) :: node !  node to merge and delete
    INTEGER( ip_ ), INTENT( IN ) :: par !  parent to merge into
    INTEGER( ip_ ), DIMENSION( : ), INTENT( INOUT ) :: nelim
    INTEGER( ip_ ), DIMENSION( : ), INTENT( INOUT ) :: nvert
    INTEGER( ip_ ), DIMENSION( : ), INTENT( INOUT ) :: vhead
    INTEGER( ip_ ), DIMENSION( : ), INTENT( INOUT ) :: vnext
    INTEGER( ip_ ), DIMENSION( : ), INTENT( INOUT ) :: height
    INTEGER( long_ ), DIMENSION( : ), INTENT( INOUT ) :: ezero
    INTEGER( ip_ ), DIMENSION( : ), INTENT( IN ) :: cc

!  add node to list of children merged into par

    vnext( node ) = vhead( par )
    vhead( par ) = node

!  compute number of explicit zeros in new node

    ezero( par ) = ezero( par ) + ezero( node ) +                              &
      ( cc( par ) - 1 + nelim( par ) - cc( node ) + 1_long_ ) * nelim( par )

!  add together eliminated variables

    nelim( par ) = nelim( par ) + nelim( node )
    nvert( par ) = nvert( par ) + nvert( node )

!  nodes have same height

    height( par ) = max( height( par ), height( node ) )
    RETURN

    END SUBROUTINE merge_nodes

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
!  Statistics routines
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

!-  G A L A H A D -  S L B L T _  S U B R O U T I N E -

    SUBROUTINE calc_stats( nnodes, sptr, scc, nfact, nflops )

!  This subroutine merely calculates interesting statistics

    IMPLICIT none
    INTEGER( ip_ ), INTENT( IN ) :: nnodes
    INTEGER( ip_ ), DIMENSION( nnodes + 1 ), INTENT( IN ) :: sptr
    INTEGER( ip_ ), DIMENSION( nnodes ), INTENT( IN ) :: scc
    INTEGER( long_ ), OPTIONAL, INTENT( OUT ) :: nfact
    INTEGER( long_ ), OPTIONAL, INTENT( OUT ) :: nflops

    INTEGER( ip_ ) :: j
    INTEGER( ip_ ) :: m !  number of entries in retangular part of ndoe
    INTEGER( ip_ ) :: nelim !  width of node
    INTEGER( ip_ ) :: node !  current node of assembly tree
    INTEGER( long_ ) :: r_nfact, r_nflops

    IF ( .NOT. PRESENT( nfact ) .AND.                                          &
         .NOT. PRESENT( nflops ) ) RETURN !  nothing to do

    r_nfact = 0
    r_nflops = 0
    DO node = 1, nnodes
      nelim = sptr( node + 1 ) - sptr( node )
      m = scc( node ) - nelim

!  number of entries

      r_nfact = r_nfact + ( nelim * ( nelim + 1 ) ) / 2 !  triangular block
      r_nfact = r_nfact + nelim * m !  below triangular block

!  flops

      DO j = 1, nelim
        r_nflops = r_nflops + ( m + j ) ** 2
      END DO
    END DO

    IF ( PRESENT( nfact ) ) nfact = r_nfact
    IF ( PRESENT( nflops ) ) nflops = r_nflops

!print  * , "n = ", n
!print  * , "nnodes = ", nnodes
!print  * , "nfact = ", nfact
!print  * , "sum cc=", sum( cc( 1 : n ) )
!print  * , "nflops = ", nflops
    RETURN

    END SUBROUTINE calc_stats

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
!  Row list routines
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

!-  G A L A H A D -  S L B L T _ find_row_lists  S U B R O U T I N E -

    SUBROUTINE find_row_lists( n, ptr, row, perm, invp, nnodes,                &
                               sptr, sparent, scc, rptr, rlist, info, st )

!  this subroutine determines the row indices for each supernode

    IMPLICIT none
    INTEGER( ip_ ), INTENT( IN ) :: n
    INTEGER( long_ ), DIMENSION( n + 1 ), INTENT( IN ) :: ptr
    INTEGER( ip_ ), DIMENSION( ptr( n + 1 ) - 1 ), INTENT( IN ) :: row
    INTEGER( ip_ ), DIMENSION( n ), INTENT( IN ) :: perm
    INTEGER( ip_ ), DIMENSION( n ), INTENT( IN ) :: invp
    INTEGER( ip_ ), INTENT( IN ) :: nnodes
    INTEGER( ip_ ), DIMENSION( nnodes + 1 ), INTENT( IN ) :: sptr
    INTEGER( ip_ ), DIMENSION( nnodes ), INTENT( IN ) :: sparent
    INTEGER( ip_ ), DIMENSION( nnodes ), INTENT( IN ) :: scc
    INTEGER( long_ ), DIMENSION( nnodes + 1 ), INTENT( OUT ) :: rptr
    INTEGER( ip_ ), DIMENSION( SUM( scc( 1 : nnodes ) ) ),                     &
                    INTENT( OUT ) :: rlist
    INTEGER( ip_ ), INTENT( INOUT ) :: info
    INTEGER( ip_ ), INTENT( OUT ) :: st

    INTEGER( ip_ ) :: child !  current child of node
    INTEGER( ip_ ) :: col !  current column of matrix corresponding to piv
    INTEGER( long_ ) :: i
    INTEGER( long_ ) :: idx !  current insert position into nodes( node )%index
    INTEGER( ip_ ) :: j
    INTEGER( ip_ ) :: node !  current node of assembly tree
    INTEGER( ip_ ) :: piv !  current pivot position
    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE :: seen  ! tag last time index
                                                         ! was seen
    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE :: chead ! head of child linked
                                                         ! lists
    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE :: cnext ! pointer to next child

!  allocate and initialise memory

    ALLOCATE( seen( n ), chead( nnodes + 1 ), cnext( nnodes + 1 ), STAT = st )
    IF ( st /= 0 ) THEN
      info = GALAHAD_error_allocate
      RETURN
    END IF
    seen( : ) = 0
    chead( : ) = - 1

!  build child linked lists (backwards so pop off in good order)

    DO node = nnodes, 1,  - 1
      i = sparent( node )
      cnext( node ) = chead( i )
      chead( i ) = node
    END DO

!  loop over nodes from bottom up building row lists

    rptr( 1 ) = 1
    DO node = 1, nnodes

!  allocate space for row indices

      rptr( node + 1 ) = rptr( node ) + scc( node )
      idx = rptr( node ) !  insert position

!  add entries eliminated at this node

      DO piv = sptr( node ), sptr( node + 1 ) - 1
        seen( piv ) = node
        rlist( idx ) = piv
        idx = idx + 1
      END DO

!  find indices inherited from children

      child = chead( node )
      DO while ( child /= - 1 )
        DO i = rptr( child ), rptr( child + 1 ) - 1
          j = rlist( i )
          IF ( j < sptr( node ) ) CYCLE !  eliminated
          IF ( seen( j ) == node ) CYCLE !  already seen
          seen( j ) = node
          rlist( idx ) = j
          idx = idx + 1
        END DO
        child = cnext( child )
      END DO

!  find new indices from A

      DO piv = sptr( node ), sptr( node + 1 ) - 1
        col = invp( piv )
        DO i = ptr( col ), ptr( col + 1 ) - 1
          j = perm( row( i ) )
          IF ( j < piv ) CYCLE !  in upper triangle
          IF ( seen( j ) == node ) CYCLE !  already seen in this snode

!  otherwise, this is a new entry

          seen( j ) = node
          rlist( idx ) = j
          idx = idx + 1
        END DO
      END DO
    END DO
    RETURN

    END SUBROUTINE find_row_lists

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
!  Assorted auxilary routines
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

!-  G A L A H A D -  S L B L T _  dbl_tr_sort  S U B R O U T I N E -

    SUBROUTINE dbl_tr_sort( n, nnodes, rptr, rlist, st )

!  This subroutine performs a double transpose sort on the row indices of sn

    IMPLICIT none
    INTEGER( ip_ ), INTENT( IN ) :: n
    INTEGER( ip_ ), INTENT( IN ) :: nnodes
    INTEGER( long_ ), DIMENSION( nnodes + 1 ), INTENT( IN ) :: rptr
    INTEGER( ip_ ), DIMENSION( rptr( nnodes + 1 ) - 1 ),                       &
                    INTENT( INOUT ) :: rlist
    INTEGER( ip_ ), INTENT( OUT ) :: st

    INTEGER( ip_ ) :: node
    INTEGER( ip_ ) :: i, j
    INTEGER( long_ ) :: ii, jj
    INTEGER( long_ ), DIMENSION( : ), ALLOCATABLE :: ptr
    INTEGER( long_ ), DIMENSION( : ), ALLOCATABLE :: nptr
    INTEGER( ip_ ), DIMENSION( : ), ALLOCATABLE :: col

    ALLOCATE( ptr( n + 2 ), STAT = st )
    IF ( st /= 0 ) RETURN
    ptr( : ) = 0

!  Count number of entries in each row. ptr( i + 2 ) = #entries in row i

    DO node = 1, nnodes
      DO ii = rptr( node ), rptr( node + 1 ) - 1
        j = rlist( ii ) !  row entry
        ptr( j + 2 ) = ptr( j + 2 ) + 1
      END DO
    END DO

!  determine row starts. ptr( i + 1 ) = start of row i

    ptr( 1 : 2 ) = 1
    DO i = 1, n
      ptr( i + 2 ) = ptr( i + 1 ) + ptr( i + 2 )
    END DO

    jj = ptr( n + 2 ) - 1 !  total number of entries
    ALLOCATE( col( jj ), STAT = st )
    IF ( st /= 0 ) RETURN

!  now fill in col array

    DO node = 1, nnodes
      DO ii = rptr( node ), rptr( node + 1 ) - 1
        j = rlist( ii ) !  row entry
        col(  ptr( j + 1 )  ) = node
        ptr( j + 1 ) = ptr( j + 1 ) + 1
      END DO
    END DO

!  finally transpose back into nodes

    ALLOCATE( nptr( nnodes ), STAT = st )
    IF ( st /= 0 ) RETURN
    nptr( : ) = rptr( 1 : nnodes )
    DO i = 1, n
      DO jj = ptr( i ), ptr( i + 1 ) - 1
        node = col( jj )
        rlist( nptr( node ) ) = i
        nptr( node ) = nptr( node ) + 1
      END DO
    END DO
    RETURN

    END SUBROUTINE dbl_tr_sort

!-  G A L A H A D -  S L B L T _  apply_perm  S U B R O U T I N E -

    SUBROUTINE apply_perm( n, perm, order, invp, cc )

!  This subroutine applies the permutation perm to order, invp and cc

    IMPLICIT none
    INTEGER( ip_ ), INTENT( IN ) :: n
    INTEGER( ip_ ), DIMENSION( n ), INTENT( IN ) :: perm
    INTEGER( ip_ ), DIMENSION( n ), INTENT( INOUT ) :: order
    INTEGER( ip_ ), DIMENSION( n ), INTENT( INOUT ) :: invp
    INTEGER( ip_ ), DIMENSION( n ), INTENT( INOUT ) :: cc

    INTEGER( ip_ ) :: i, j

!  use order as a temporary variable to permute cc. Don't care about cc(n+1)

    order( 1 : n ) = cc( 1 : n )
    DO i = 1, n
      j = perm( i )
      cc( j ) = order( i )
    END DO

!  use order as a temporary variable to permute invp.

    order( 1 : n ) = invp( 1 : n )
    DO i = 1, n
      j = perm( i )
      invp( j ) = order( i )
    END DO

!  recover order as inverse of invp

    DO i = 1, n
      order( invp( i ) ) = i
    END DO
    RETURN

    END SUBROUTINE apply_perm

!   ============================================================================
!   ================== extracted from SLBLT_factor module ======================
!   ============================================================================

!  pure-Fortran SLBLT factor/solve kernels + a serial multifrontal driver,
!
!  contents:
!  * SLBLT_calc_ld, SLBLT_ldlt_tpp_factor (+ helpers) - dense block LDL^T (TPP)
!  * SLBLT_block_ldlt (+ helpers)                     - Bunch-Kaufman full block
!  * SLBLT_ldlt_app_factor (+ helpers)                - a-posteriori pivoted
!                                                       (APP) blocked LDL^T
!  * SLBLT_factor_node_indef                          - node factor + contrib
!                                                       (APP if nb<n, else TPP)
!  * SLBLT_assemble_expected/assemble_expected_contrib - child ->
!                                                          parent assembly
!  * SLBLT_ldlt_app_solve_fwd/diag/bwd                - per-node solves
!  * SLBLT_dense_multifrontal_node, SLBLT_subtree_contrib_typetype
!                                                     - multifrontal state
!  * SLBLT_factor_subtree_delay                       - factor including
!                                                        delayed pivots +
!                                                       foreign child_contrib
!  * SLBLT_subtree_solve_fwd/diag/bwd_delay           - tree solves (multi-RHS)
!  * SLBLT_extract_contrib                            - produce a child_contrib
!

!-*-*-*-*-*-*-  S L B L T _ c a l c _ l d   S U B R O U T I N E  -*-*-*-*-*-*-*-

    SUBROUTINE SLBLT_calc_ld( op_t, m, n, l, ldl, d, ld, ldld )

!  Dummy arguments

      LOGICAL, INTENT( IN ) :: op_t
      INTEGER( ip_ ), INTENT( IN ) :: m, n, ldl, ldld
      REAL( rp_ ), INTENT( IN ), DIMENSION( ldl, * ) :: l
      REAL( rp_ ), INTENT( IN ), DIMENSION( * ) :: d
      REAL( rp_ ), INTENT( OUT ), DIMENSION( ldld, * ) :: ld

!  Local variables

      INTEGER( ip_ ) :: col, row
      LOGICAL :: is_1x1
      REAL( rp_ ) :: d11, d21, d22, det, a1, a2

      col = 0
      DO WHILE ( col < n )
        is_1x1 = col + 1 == n
        IF ( .NOT. is_1x1 ) is_1x1 = IEEE_IS_FINITE( d( 2 * col + 3 ) )
        IF ( is_1x1 ) THEN
          d11 = d( 2 * col + 1 )
          IF ( d11 /= zero ) d11 = one / d11
          IF ( .NOT. op_t ) THEN
            !$omp simd
            DO row = 0, m - 1
              ld( row + 1, col + 1 ) = d11 * l( row + 1, col + 1 )
            END DO
          ELSE
            DO row = 0, m - 1
              ld( row + 1, col + 1 ) = d11 * l( col + 1, row + 1 )
            END DO
          END IF
          col = col + 1
        ELSE
          d11 = d( 2 * col + 1 )
          d21 = d( 2 * col + 2 )
          d22 = d( 2 * col + 4 )
          det = d11 * d22 - d21 * d21
          d11 = d11 / det
          d21 = d21 / det
          d22 = d22 / det
          DO row = 0, m - 1
            IF ( .NOT. op_t ) THEN
              a1 = l( row + 1, col + 1 )
              a2 = l( row + 1, col + 2 )
            ELSE
              a1 = l( col + 1, row + 1 )
              a2 = l( col + 2, row + 1 )
            END IF
            ld( row + 1, col + 1 ) = d22 * a1 - d21 * a2
            ld( row + 1, col + 2 ) = -d21 * a1 + d11 * a2
          END DO
          col = col + 2
        END IF
      END DO

!  End of subroutine SLBLT_calc_ld

    END SUBROUTINE SLBLT_calc_ld

! ============================ ldlt_tpp ================================

!-*-*-*-*-*-*-  c h e c k _ c o l _ s m a l l   F U N C T I O N  -*-*-*-*-*-*-*-

    LOGICAL FUNCTION check_col_small( idx, from, to, a, lda, small )

!  -- returns true if all entries in a column are less than small in abs value

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: idx, from, to, lda
      REAL( rp_ ), INTENT( IN ), DIMENSION( lda, * ) :: a
      REAL( rp_ ), INTENT( IN ) :: small

!  Local variables

      INTEGER( ip_ ) :: c, r

      check_col_small = .TRUE.
      DO c = from, idx - 1
        check_col_small = check_col_small                                      &
                          .AND. ( ABS( a( idx + 1, c + 1 ) ) < small )
      END DO
      DO r = idx, to - 1
        check_col_small = check_col_small                                      &
                          .AND. ( ABS( a( r + 1, idx + 1 ) ) < small )
      END DO

!  End of function check_col_small

    END FUNCTION check_col_small

!-*-*-*-*-*-  f i n d _ r o w _ a b s _ m a x   F U N C T I O N  -*-*-*-*-*-*-

    INTEGER( ip_ ) FUNCTION find_row_abs_max( from, to, prow, a,               &
                                              lda ) RESULT( best_idx )

!  -- returns the column index of largest entry in row starting at a

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: from, to, prow, lda
      REAL( rp_ ), INTENT( IN ), DIMENSION( lda, * ) :: a

!  Local variables

      INTEGER( ip_ ) :: idx
      REAL( rp_ ) :: best_val

      IF ( from >= to ) THEN
        best_idx = -1
        RETURN
      END IF
      best_idx = from
      best_val = ABS( a( prow + 1, from + 1 ) )
      DO idx = from + 1, to - 1
        IF ( ABS( a( prow + 1, idx + 1 ) ) > best_val ) THEN
          best_idx = idx
          best_val = ABS( a( prow + 1, idx + 1 ) )
        END IF
      END DO

!  End of function find_row_abs_max

    END FUNCTION find_row_abs_max

!-*-*-*-*-*-*-*-*-  s w a p _ c o l s   S U B R O U T I N E  -*-*-*-*-*-*-*-*-*-

    SUBROUTINE swap_cols( col1i, col2i, m, perm, a, lda, nleft, aleft, ldleft )

!  -- perform a symmetric swap of col1 and col2 in the lower triangle

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: col1i, col2i, m, lda, nleft, ldleft
      INTEGER( ip_ ), INTENT( INOUT ), DIMENSION( * ) :: perm
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( lda, * ) :: a
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( ldleft, * ) :: aleft

!  Local variables

      INTEGER( ip_ ) :: col1, col2, c, i, r, itmp
      REAL( rp_ ) :: rtmp

!  return if no swap is needed

      IF ( col1i == col2i ) RETURN
      col1 = MIN( col1i, col2i )
      col2 = MAX( col1i, col2i )

!  swap permutation entries

      itmp = perm( col1 + 1 )
      perm( col1 + 1 ) = perm( col2 + 1 )
      perm( col2 + 1 ) = itmp

!  swap aleft(col1, :) and aleft(col2, :)

      DO c = 0, nleft - 1
        rtmp = aleft( col1 + 1, c + 1 )
        aleft( col1 + 1, c + 1 ) = aleft( col2 + 1, c + 1 )
        aleft( col2 + 1, c + 1 ) = rtmp
      END DO

!  swap a(col1, 0:col1-1) and a(col2, 0:col1-1)

      DO c = 0, col1 - 1
        rtmp = a( col1 + 1, c + 1 )
        a( col1 + 1, c + 1 ) = a( col2 + 1, c + 1 )
        a( col2 + 1, c + 1 ) = rtmp
      END DO

!  swap a(col1+1:col2-1, col1) and a(col2, col1+1:col2-1)

      DO i = col1 + 1, col2 - 1
        rtmp = a( i + 1, col1 + 1 )
        a( i + 1, col1 + 1 ) = a( col2 + 1, i + 1 )
        a( col2 + 1, i + 1 ) = rtmp
      END DO

!  swap a(col2+1:m, col1) and a(col2+1:m, col2)

      DO r = col2 + 1, m - 1
        rtmp = a( r + 1, col1 + 1 )
        a( r + 1, col1 + 1 ) = a( r + 1, col2 + 1 )
        a( r + 1, col2 + 1 ) = rtmp
      END DO

!  swap a(col1, col1) and a(col2, col2)

      rtmp = a( col1 + 1, col1 + 1 )
      a( col1 + 1, col1 + 1 ) = a( col2 + 1, col2 + 1 )
      a( col2 + 1, col2 + 1 ) = rtmp

!  End of subroutine swap_cols

    END SUBROUTINE swap_cols

!-*-*-  f i n d _ r c _ a b s _ m a x _ e x c l u d e   F U N C T I O N  -*-*-*-

    REAL( rp_ ) FUNCTION find_rc_abs_max_exclude( col, nelim, m, a, lda,       &
                                                  exclude ) RESULT( best )

!  -- returns the absolute value of the largest unelimited entry in
!  row/column not in position exclude or on the diagonal

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: col, nelim, m, lda, exclude
      REAL( rp_ ), INTENT( IN ), DIMENSION( lda, * ) :: a

!  Local variables

      INTEGER( ip_ ) :: c, r

      best = zero
      DO c = nelim, col - 1
        IF ( c == exclude ) CYCLE
        best = MAX( best, ABS( a( col + 1, c + 1 ) ) )
      END DO
      DO r = col + 1, m - 1
        IF ( r == exclude ) CYCLE
        best = MAX( best, ABS( a( r + 1, col + 1 ) ) )
      END DO

!  End of function find_rc_abs_max_exclude

    END FUNCTION find_rc_abs_max_exclude

!-*-*-*-*-*-*-*-*-*-  t e s t _ 2 x 2   F U N C T I O N  -*-*-*-*-*-*-*-*-*-*-

    LOGICAL FUNCTION test_2x2( t, p, maxt, maxp, a, lda, u, small, d,          &
                               nelim ) RESULT( ok )

!  return true if (t,p) is a good 2x2 pivot, false otherwise

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: t, p, lda, nelim
      REAL( rp_ ), INTENT( IN ) :: maxt, maxp, u, small
      REAL( rp_ ), INTENT( IN ), DIMENSION( lda, * ) :: a
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( * ) :: d

!  Local variables

      REAL( rp_ ) :: a11, a21, a22, detpiv, detpiv0, detpiv1, detscale
      REAL( rp_ ) :: maxpiv, x1, x2

!  check there is a non-zero in the pivot block (NB: We know t < p)

      a11 = a( t + 1, t + 1 )
      a21 = a( p + 1, t + 1 )
      a22 = a( p + 1, p + 1 )
      maxpiv = MAX( ABS( a11 ), ABS( a21 ), ABS( a22 ) )
      ok = .FALSE.
      IF ( maxpiv < small ) RETURN

!  ensure non-singular and not afflicted by cancellation

      detscale = one / maxpiv
      detpiv0 = ( a11 * detscale ) * a22
      detpiv1 = ( a21 * detscale ) * a21
      detpiv = detpiv0 - detpiv1
      IF ( ABS( detpiv ) < MAX( small,                                         &
           MAX( ABS( detpiv0 / 2 ), ABS( detpiv1 / 2 ) ) ) )                   &
        RETURN

!  finally apply the threshold pivot check

      d( 2 * nelim + 1 ) = ( a22 * detscale ) / detpiv
      d( 2 * nelim + 2 ) = ( -a21 * detscale ) / detpiv
      d( 2 * nelim + 3 ) = IEEE_VALUE( one, IEEE_POSITIVE_INF )
      d( 2 * nelim + 4 ) = ( a11 * detscale ) / detpiv
      IF ( MAX( maxt, maxp ) < small ) THEN
        ok = .TRUE.
        RETURN
      END IF
      x1 = ABS( d( 2 * nelim + 1 ) ) * maxt + ABS( d( 2 * nelim + 2 ) ) * maxp
      x2 = ABS( d( 2 * nelim + 2 ) ) * maxt + ABS( d( 2 * nelim + 4 ) ) * maxp
      IF ( u * MAX( x1, x2 ) < one ) ok = .TRUE.

!  End of function test_2x2

    END FUNCTION test_2x2

!-*-*-*-*-*-*-*-*-  a p p l y _ 2 x 2   S U B R O U T I N E  -*-*-*-*-*-*-*-*-*-

    SUBROUTINE apply_2x2( nelim, m, a, lda, ld, ldld, d )

!  -- apply the 2x2 pivot to rest of block colum

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: nelim, m, lda, ldld
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( lda, * ) :: a
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( ldld, * ) :: ld
      REAL( rp_ ), INTENT( IN ), DIMENSION( * ) :: d

!  Local variables

      INTEGER( ip_ ) :: r
      REAL( rp_ ) :: d11, d21, d22

!  set the diagonal block to the identity

      a( nelim + 1, nelim + 1 ) = one
      a( nelim + 2, nelim + 1 ) = zero
      a( nelim + 2, nelim + 2 ) = one

!  extract the values of D^-1

      d11 = d( 2 * nelim + 1 )
      d21 = d( 2 * nelim + 2 )
      d22 = d( 2 * nelim + 4 )

!  divide through, preserving a copy in ld

      !$omp simd
      DO r = nelim + 2, m - 1
        ld( r + 1, 1 ) = a( r + 1, nelim + 1 )
        ld( r + 1, 2 ) = a( r + 1, nelim + 2 )
        a( r + 1, nelim + 1 ) = d11 * ld( r + 1, 1 ) + d21 * ld( r + 1, 2 )
        a( r + 1, nelim + 2 ) = d21 * ld( r + 1, 1 ) + d22 * ld( r + 1, 2 )
      END DO

!  End of subroutine apply_2x2

    END SUBROUTINE apply_2x2

!-*-*-*-*-*-*-*-*-  a p p l y _ 1 x 1   S U B R O U T I N E  -*-*-*-*-*-*-*-*-*-

    SUBROUTINE apply_1x1( nelim, m, a, lda, ld, ldld, d )

!  -- apply the 1x1 pivot to the rest of the block column

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: nelim, m, lda, ldld
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( lda, * ) :: a
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( ldld, * ) :: ld
      REAL( rp_ ), INTENT( IN ), DIMENSION( * ) :: d

!  Local variables

      INTEGER( ip_ ) :: r
      REAL( rp_ ) :: d11

!  set the diagonal block to the identity

      a( nelim + 1, nelim + 1 ) = one

!  extract the values of D^-1

      d11 = d( 2 * nelim + 1 )

!  divide through, preserving a copy in ld

      !$omp simd
      DO r = nelim + 1, m - 1
        ld( r + 1, 1 ) = a( r + 1, nelim + 1 )
        a( r + 1, nelim + 1 ) = d11 * a( r + 1, nelim + 1 )
      END DO

!  End of subroutine apply_1x1

    END SUBROUTINE apply_1x1

!-*-*-*-*-*-*-*-*-  z e r o _ c o l   S U B R O U T I N E  -*-*-*-*-*-*-*-*-*-

    SUBROUTINE zero_col( col, m, a, lda )

!  -- sets a column to zero

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: col, m, lda
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( lda, * ) :: a

!  Local variables

      INTEGER( ip_ ) :: r

      DO r = col, m - 1
        a( r + 1, col + 1 ) = zero
      END DO

!  End of subroutine zero_col

    END SUBROUTINE zero_col

!-*-*-*-  S L B L T _ l d l t _ t p p _ f a c t o r   F U N C T I O N  -*-*-*-*-

    FUNCTION SLBLT_ldlt_tpp_factor( m, n, perm, a, lda, d, ld, ldld, action,   &
                                    u, small, nleft, aleft, ldleft,            &
                                    flag, panel_width ) RESULT( nelim )

!  -- an LDL^T factorization with threshold partial pivoting of the m by n
!  block column a. If panel_width > 1, the updates are blocked: the pivots
!  are taken in panels of up to panel_width columns, and the trailing block
!  is updated once per panel (see tpp_factor_panel). The pivots chosen are
!  the same as those of the unblocked factorization (tpp_factor_unblocked),
!  which is used if panel_width is absent or at most 1, or if the
!  workspace cannot be allocated

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: m, n, lda, ldld, nleft, ldleft
      INTEGER( ip_ ), INTENT( INOUT ), DIMENSION( * ) :: perm
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( lda, * ) :: a
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( * ) :: d
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( ldld, * ) :: ld
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( ldleft, * ) :: aleft
      LOGICAL, INTENT( IN ) :: action
      REAL( rp_ ), INTENT( IN ) :: u, small
      INTEGER( ip_ ), INTENT( OUT ) :: flag
      INTEGER( ip_ ), INTENT( IN ), OPTIONAL :: panel_width
      INTEGER( ip_ ) :: nelim

!  Local variables

      INTEGER( ip_ ) :: nb, st
      REAL( rp_ ), ALLOCATABLE :: work( : , : )

!  the panel width cannot usefully exceed the number of columns

      nb = 1
      IF ( PRESENT( panel_width ) ) nb = MIN( panel_width, n )

!  the workspace holds the panel's columns of L D (one extra column, as a
!  2x2 pivot may complete a panel), and two candidate columns

      st = 1
      IF ( nb > 1 ) ALLOCATE( work( m, nb + 3 ), STAT = st )
      IF ( st == 0 ) THEN
        nelim = tpp_factor_panel( m, n, perm, a, lda, d, work, m, nb,          &
                                  work( 1, nb + 2 ), work( 1, nb + 3 ),        &
                                  action, u, small, nleft, aleft, ldleft,      &
                                  flag )
        DEALLOCATE( work )
      ELSE
        nelim = tpp_factor_unblocked( m, n, perm, a, lda, d, ld, ldld,         &
                                      action, u, small, nleft, aleft, ldleft,  &
                                      flag )
      END IF

!  End of function SLBLT_ldlt_tpp_factor

    END FUNCTION SLBLT_ldlt_tpp_factor

!-*-*-*-*-*-  t p p _ f a c t o r _ p a n e l   F U N C T I O N  -*-*-*-*-*-*-

    FUNCTION tpp_factor_panel( m, n, perm, a, lda, d, w, ldw, nb, vp, vt,      &
                               action, u, small, nleft, aleft, ldleft,         &
                               flag ) RESULT( nelim )

!  -- an LDL^T factorization with threshold partial pivoting whose updates
!  are blocked. The pivots are those of tpp_factor_unblocked: the
!  candidates are searched cyclically, and each candidate column (and its
!  2x2 partner) is tested with up-to-date values. But the trailing block is
!  not updated after each pivot. Instead, the columns of L D for the
!  pivots of the current panel (columns k0:nelim-1) are kept in w, and the
!  candidate columns are brought up to date in vp and vt before they are
!  tested; an accepted pivot column is brought up to date in place. The
!  trailing block is updated by a single DGEMM when the panel holds nb
!  pivots, when a candidate fails the tests (so that the many tests of a
!  long fruitless search are made on up-to-date values at no extra cost),
!  and on exit

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: m, n, lda, ldw, nb, nleft, ldleft
      INTEGER( ip_ ), INTENT( INOUT ), DIMENSION( * ) :: perm
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( lda, * ) :: a
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( * ) :: d
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( ldw, * ) :: w
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( * ) :: vp, vt
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( ldleft, * ) :: aleft
      LOGICAL, INTENT( IN ) :: action
      REAL( rp_ ), INTENT( IN ) :: u, small
      INTEGER( ip_ ), INTENT( OUT ) :: flag
      INTEGER( ip_ ) :: nelim

!  Local variables

      INTEGER( ip_ ) :: k, p, t, k0, pnext, ntested
      LOGICAL :: found
      REAL( rp_ ) :: maxt, maxp, a11, a21, a22

!  the number of columns updated by each DGEMM when a panel is applied

      INTEGER( ip_ ), PARAMETER :: update_block = 128

!  external procedures

      EXTERNAL :: DGEMM, DGEMV

!  nelim is the number of eliminated variables, and the pivots of the
!  current panel are in columns k0:nelim-1

      nelim = 0
      flag = 0
      pnext = 1
      k0 = 0
      DO WHILE ( nelim < n )

!  need to check if col nelim is zero now or it gets missed

        CALL get_column( nelim )
        IF ( column_small( vp ) ) THEN

!  record a zero pivot

          IF ( .NOT. action ) THEN
            CALL update_trailing( )
            flag = flag_singular
            RETURN ! singular, action=.FALSE., abort
          END IF
          CALL zero_pivot( )
          IF ( nelim - k0 >= nb ) CALL update_trailing( )
          CYCLE
        END IF

!  p is the index of current candidate pivot. The candidates nelim+1:n-1 are
!  searched cyclically, starting from the column at which the last pivot was
!  found, until a pivot is found or every candidate has failed once

        found = .FALSE.
        ntested = 0
        p = MAX( pnext, nelim + 1 )
        IF ( p > n - 1 ) p = nelim + 1
        DO WHILE ( ntested < n - nelim - 1 )

!  check if column p is effectively zero

          CALL get_column( p )
          IF ( column_small( vp ) ) THEN

!  record a zero pivot

            IF ( .NOT. action ) THEN
              CALL update_trailing( )
              flag = flag_singular
              RETURN ! singular, action=.FALSE., abort
            END IF
            CALL swap_pivot( p, nelim )
            CALL zero_pivot( )
            found = .TRUE.
            pnext = p
            EXIT
          END IF

!  find a column index t of largest entry in |a(p, nelim+1:p-1)|, and bring
!  column t up to date in vt

          t = nelim
          maxt = ABS( vp( nelim + 1 ) )
          DO k = nelim + 1, p - 1
            IF ( ABS( vp( k + 1 ) ) > maxt ) THEN
              t = k
              maxt = ABS( vp( k + 1 ) )
            END IF
          END DO
          CALL get_column_t( t )

!  try (t,p) as a 2x2 pivot

          maxt = column_max_exclude( vt, t, p )
          maxp = column_max_exclude( vp, p, t )
          a11 = vt( t + 1 )
          a21 = vp( t + 1 )
          a22 = vp( p + 1 )
          IF ( test_2x2_values( a11, a21, a22, maxt, maxp, u, small, d,        &
                                nelim ) ) THEN
            CALL swap_pivot( t, nelim )
            CALL swap_pivot( p, nelim + 1 )
            CALL update_column( nelim )
            CALL update_column( nelim + 1 )
            CALL apply_2x2( nelim, m, a, lda, w( 1, nelim - k0 + 1 ), ldw, d )
            nelim = nelim + 2
            found = .TRUE.
            pnext = p
            EXIT
          END IF

!  try p as a 1x1 pivot

          maxp = MAX( maxp, ABS( a21 ) )
          IF ( ABS( a22 ) >= u * maxp ) THEN
            CALL swap_pivot( p, nelim )
            CALL update_column( nelim )
            d( 2 * nelim + 1 ) = one / a( nelim + 1, nelim + 1 )
            d( 2 * nelim + 2 ) = zero
            CALL apply_1x1( nelim, m, a, lda, w( 1, nelim - k0 + 1 ), ldw, d )
            nelim = nelim + 1
            found = .TRUE.
            pnext = p
            EXIT
          END IF

!  the candidate failed. Bring the trailing block up to date, so that later
!  candidates are tested without the extra cost of the pending updates,
!  and move on to the next candidate, wrapping round to the first

          CALL update_trailing( )
          ntested = ntested + 1
          p = p + 1
          IF ( p > n - 1 ) p = nelim + 1
        END DO

        IF ( found ) THEN
          IF ( nelim - k0 >= nb ) CALL update_trailing( )
          CYCLE
        END IF

!  the pivot search failed. Try a 1x1 pivot on p=nelim as the last resort
!  (recall, the candidates were nelim+1:n-1)

        CALL update_trailing( )
        p = nelim
        maxp = find_rc_abs_max_exclude( p, nelim, m, a, lda, -1_ip_ )
        IF ( ABS( a( p + 1, p + 1 ) ) >= u * maxp ) THEN
          d( 2 * nelim + 1 ) = one / a( nelim + 1, nelim + 1 )
          d( 2 * nelim + 2 ) = zero
          CALL apply_1x1( nelim, m, a, lda, w( 1, 1 ), ldw, d )
          nelim = nelim + 1
          IF ( nelim - k0 >= nb ) CALL update_trailing( )
        ELSE

!  that didn't work either. No more pivots to be found

          EXIT
        END IF
      END DO

!  apply any outstanding updates

      CALL update_trailing( )
      RETURN

!  internal procedures

      CONTAINS

!  bring column col (row col over columns nelim:col-1, then column col over
!  rows col:m-1) up to date in vp( nelim+1:m )

        SUBROUTINE get_column( col )
        INTEGER( ip_ ), INTENT( IN ) :: col
        CALL gather_column( col, vp )
        END SUBROUTINE get_column

!  the same for column col in vt

        SUBROUTINE get_column_t( col )
        INTEGER( ip_ ), INTENT( IN ) :: col
        CALL gather_column( col, vt )
        END SUBROUTINE get_column_t

        SUBROUTINE gather_column( col, v )
        INTEGER( ip_ ), INTENT( IN ) :: col
        REAL( rp_ ), INTENT( OUT ), DIMENSION( * ) :: v
        INTEGER( ip_ ) :: r
        DO r = nelim, col - 1
          v( r + 1 ) = a( col + 1, r + 1 )
        END DO
        DO r = col, m - 1
          v( r + 1 ) = a( r + 1, col + 1 )
        END DO
        IF ( nelim > k0 )                                                      &
          CALL DGEMV( 'N', m - nelim, nelim - k0, - one,                       &
                      a( nelim + 1, k0 + 1 ), lda, w( col + 1, 1 ), ldw, one,  &
                      v( nelim + 1 ), 1_ip_ )
        END SUBROUTINE gather_column

!  true if every entry of the column in v( nelim+1:m ) is smaller than small

        LOGICAL FUNCTION column_small( v )
        REAL( rp_ ), INTENT( IN ), DIMENSION( * ) :: v
        INTEGER( ip_ ) :: r
        column_small = .TRUE.
        DO r = nelim, m - 1
          column_small = column_small .AND. ( ABS( v( r + 1 ) ) < small )
        END DO
        END FUNCTION column_small

!  the largest off-diagonal entry of column col in v( nelim+1:m ), other
!  than that in row exclude

        REAL( rp_ ) FUNCTION column_max_exclude( v, col, exclude )
        REAL( rp_ ), INTENT( IN ), DIMENSION( * ) :: v
        INTEGER( ip_ ), INTENT( IN ) :: col, exclude
        INTEGER( ip_ ) :: r
        column_max_exclude = zero
        DO r = nelim, m - 1
          IF ( r == col .OR. r == exclude ) CYCLE
          column_max_exclude = MAX( column_max_exclude, ABS( v( r + 1 ) ) )
        END DO
        END FUNCTION column_max_exclude

!  move column col to position pos, swapping the rows of the panel's L D too

        SUBROUTINE swap_pivot( col, pos )
        INTEGER( ip_ ), INTENT( IN ) :: col, pos
        INTEGER( ip_ ) :: c
        REAL( rp_ ) :: rtmp
        IF ( col == pos ) RETURN
        CALL swap_cols( col, pos, m, perm, a, lda, nleft, aleft, ldleft )
        DO c = 1, nelim - k0
          rtmp = w( col + 1, c )
          w( col + 1, c ) = w( pos + 1, c )
          w( pos + 1, c ) = rtmp
        END DO
        END SUBROUTINE swap_pivot

!  bring the pivot column col (rows col:m-1) up to date in place

        SUBROUTINE update_column( col )
        INTEGER( ip_ ), INTENT( IN ) :: col
        IF ( nelim > k0 )                                                      &
          CALL DGEMV( 'N', m - col, nelim - k0, - one, a( col + 1, k0 + 1 ),   &
                      lda, w( col + 1, 1 ), ldw, one, a( col + 1, col + 1 ),   &
                      1_ip_ )
        END SUBROUTINE update_column

!  record a zero pivot in column nelim. Its columns of L and L D are zero,
!  so it is kept out of the panels: the pending updates are applied first,
!  and the next panel starts after it (a zero column in a panel would cost
!  as much in the update as any other)

        SUBROUTINE zero_pivot( )
        CALL update_trailing( )
        CALL zero_col( nelim, m, a, lda )
        d( 2 * nelim + 1 ) = zero
        d( 2 * nelim + 2 ) = zero
        nelim = nelim + 1
        k0 = nelim
        END SUBROUTINE zero_pivot

!  apply the updates from the pivots of the current panel to the lower
!  triangle of the trailing block a( nelim+1:m, nelim+1:n ), and start a new
!  panel. The update is made by blocks of update_block columns, each from
!  its diagonal downwards, as the strict upper triangle is not used

        SUBROUTINE update_trailing( )
        INTEGER( ip_ ) :: j, jw
        IF ( nelim > k0 .AND. m > nelim .AND. n > nelim ) THEN
          DO j = nelim, n - 1, update_block
            jw = MIN( update_block, n - j )
            CALL DGEMM( 'N', 'T', m - j, jw, nelim - k0, - one,                &
                        a( j + 1, k0 + 1 ), lda, w( j + 1, 1 ), ldw, one,      &
                        a( j + 1, j + 1 ), lda )
          END DO
        END IF
        k0 = nelim
        END SUBROUTINE update_trailing

!  End of function tpp_factor_panel

    END FUNCTION tpp_factor_panel

!-*-*-*-*-*-*-  t e s t _ 2 x 2 _ v a l u e s   F U N C T I O N  -*-*-*-*-*-*-

    LOGICAL FUNCTION test_2x2_values( a11, a21, a22, maxt, maxp, u, small, d,  &
                                      nelim ) RESULT( ok )

!  return true if the 2x2 block ( a11 a21 ; a21 a22 ) is a good pivot, false
!  otherwise (as test_2x2, but given the values of the block)

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: nelim
      REAL( rp_ ), INTENT( IN ) :: a11, a21, a22, maxt, maxp, u, small
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( * ) :: d

!  Local variables

      REAL( rp_ ) :: detpiv, detpiv0, detpiv1, detscale, maxpiv, x1, x2

!  check there is a non-zero in the pivot block

      maxpiv = MAX( ABS( a11 ), ABS( a21 ), ABS( a22 ) )
      ok = .FALSE.
      IF ( maxpiv < small ) RETURN

!  ensure non-singular and not afflicted by cancellation

      detscale = one / maxpiv
      detpiv0 = ( a11 * detscale ) * a22
      detpiv1 = ( a21 * detscale ) * a21
      detpiv = detpiv0 - detpiv1
      IF ( ABS( detpiv ) < MAX( small,                                         &
           MAX( ABS( detpiv0 / 2 ), ABS( detpiv1 / 2 ) ) ) )                   &
        RETURN

!  finally apply the threshold pivot check

      d( 2 * nelim + 1 ) = ( a22 * detscale ) / detpiv
      d( 2 * nelim + 2 ) = ( -a21 * detscale ) / detpiv
      d( 2 * nelim + 3 ) = IEEE_VALUE( one, IEEE_POSITIVE_INF )
      d( 2 * nelim + 4 ) = ( a11 * detscale ) / detpiv
      IF ( MAX( maxt, maxp ) < small ) THEN
        ok = .TRUE.
        RETURN
      END IF
      x1 = ABS( d( 2 * nelim + 1 ) ) * maxt + ABS( d( 2 * nelim + 2 ) ) * maxp
      x2 = ABS( d( 2 * nelim + 2 ) ) * maxt + ABS( d( 2 * nelim + 4 ) ) * maxp
      IF ( u * MAX( x1, x2 ) < one ) ok = .TRUE.

!  End of function test_2x2_values

    END FUNCTION test_2x2_values

!-*-*-*-  t p p _ f a c t o r _ u n b l o c k e d   F U N C T I O N  -*-*-*-*-

    FUNCTION tpp_factor_unblocked( m, n, perm, a, lda, d, ld, ldld, action,    &
                                   u, small, nleft, aleft, ldleft,             &
                                   flag ) RESULT( nelim )

!  -- a simple LDL^T factorization with threshold partial pivoting.
!  This is intended for finishing off small matrices, not for performance

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: m, n, lda, ldld, nleft, ldleft
      INTEGER( ip_ ), INTENT( INOUT ), DIMENSION( * ) :: perm
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( lda, * ) :: a
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( * ) :: d
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( ldld, * ) :: ld
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( ldleft, * ) :: aleft
      LOGICAL, INTENT( IN ) :: action
      REAL( rp_ ), INTENT( IN ) :: u, small
      INTEGER( ip_ ), INTENT( OUT ) :: flag
      INTEGER( ip_ ) :: nelim

!  Local variables

      INTEGER( ip_ ) :: p, t, pnext, ntested
      LOGICAL :: found
      REAL( rp_ ) :: maxt, maxp

!  external procedures

      EXTERNAL :: DGEMM

!  nelim is the number of eliminated variables

      nelim = 0
      flag = 0
      pnext = 1
      DO WHILE ( nelim < n )

!  need to check if col nelim is zero now or it gets missed

        IF ( check_col_small( nelim, nelim, m, a, lda, small ) ) THEN

!  record a zero pivot

          IF ( .NOT. action ) THEN
            flag = flag_singular
            RETURN ! singular, action=.FALSE., abort
          END IF
          CALL swap_cols( nelim, nelim, m, perm, a, lda, nleft, aleft, ldleft )
          CALL zero_col( nelim, m, a, lda )
          d( 2 * nelim + 1 ) = zero
          d( 2 * nelim + 2 ) = zero
          nelim = nelim + 1
          CYCLE
        END IF

!  p is the index of current candidate pivot. The candidates nelim+1:n-1 are
!  searched cyclically, starting from the column at which the last pivot was
!  found, until a pivot is found or every candidate has failed once. Starting
!  again from nelim+1 after each pivot would test the same failing columns
!  over and over, at a cost quadratic in their number

        found = .FALSE.
        ntested = 0
        p = MAX( pnext, nelim + 1 )
        IF ( p > n - 1 ) p = nelim + 1
        DO WHILE ( ntested < n - nelim - 1 )

!  check if column p is effectively zero

          IF ( check_col_small( p, nelim, m, a, lda, small ) ) THEN

!  record a zero pivot

            IF ( .NOT. action ) THEN
              flag = flag_singular
              RETURN ! singular, action=.FALSE., abort
            END IF
            CALL swap_cols( p, nelim, m, perm, a, lda, nleft, aleft, ldleft )
            CALL zero_col( nelim, m, a, lda )
            d( 2 * nelim + 1 ) = zero
            d( 2 * nelim + 2 ) = zero
            nelim = nelim + 1
            found = .TRUE.
            pnext = p
            EXIT
          END IF

!  find a column index t of largest entry in |a(p, nelim+1:p-1)|

          t = find_row_abs_max( nelim, p, p, a, lda )

!  try (t,p) as a 2x2 pivot

          maxt = find_rc_abs_max_exclude( t, nelim, m, a, lda, p )
          maxp = find_rc_abs_max_exclude( p, nelim, m, a, lda, t )
          IF ( test_2x2( t, p, maxt, maxp, a, lda, u, small, d, nelim ) ) THEN
!write(6,*) "2x2 pivot"
            CALL swap_cols( t, nelim, m, perm, a, lda, nleft, aleft, ldleft )
            CALL swap_cols( p, nelim + 1, m, perm, a, lda, nleft, aleft,       &
                            ldleft )
            CALL apply_2x2( nelim, m, a, lda, ld, ldld, d )

!  update the trailing block, if any; when it is empty, a(nelim+3,.) may lie
!  beyond the array, so DGEMM is skipped

            IF ( m - nelim - 2 > 0 .AND. n - nelim - 2 > 0 )                   &
              CALL DGEMM( 'N', 'T', m - nelim - 2, n - nelim - 2, 2_ip_, -one, &
                          a( nelim + 3, nelim + 1 ), lda, ld( nelim + 3, 1 ),  &
                          ldld, one, a( nelim + 3, nelim + 3 ), lda )
            nelim = nelim + 2
            found = .TRUE.
            pnext = p
            EXIT
          END IF

!  try p as a 1x1 pivot

          maxp = MAX( maxp, ABS( a( p + 1, t + 1 ) ) )
          IF ( ABS( a( p + 1, p + 1 ) ) >= u * maxp ) THEN
!write(6,*) "1x1 pivot"
            CALL swap_cols( p, nelim, m, perm, a, lda, nleft, aleft, ldleft )
            d( 2 * nelim + 1 ) = one / a( nelim + 1, nelim + 1 )
            d( 2 * nelim + 2 ) = zero
            CALL apply_1x1( nelim, m, a, lda, ld, ldld, d )

!  update the trailing block, if any (see the 2x2 case above)

            IF ( m - nelim - 1 > 0 .AND. n - nelim - 1 > 0 )                   &
              CALL DGEMM( 'N', 'T', m - nelim - 1, n - nelim - 1, 1_ip_, -one, &
                          a( nelim + 2, nelim + 1 ), lda, ld( nelim + 2, 1 ),  &
                          ldld, one, a( nelim + 2, nelim + 2 ), lda )
            nelim = nelim + 1
            found = .TRUE.
            pnext = p
            EXIT
          END IF

!  move on to the next candidate, wrapping round to the first

          ntested = ntested + 1
          p = p + 1
          IF ( p > n - 1 ) p = nelim + 1
        END DO

!  the pivot search failed. Try a 1x1 pivot on p=nelim as the last resort
!  (recall, the candidates were nelim+1:n-1)

        IF ( .NOT. found ) THEN
          p = nelim
          maxp = find_rc_abs_max_exclude( p, nelim, m, a, lda, -1_ip_ )
          IF ( ABS( a( p + 1, p + 1 ) ) >= u * maxp ) THEN
!write(6,*) "1x1 emergency pivot"
            CALL swap_cols( p, nelim, m, perm, a, lda, nleft, aleft, ldleft )
            d( 2 * nelim + 1 ) = one / a( nelim + 1, nelim + 1 )
            d( 2 * nelim + 2 ) = zero
            CALL apply_1x1( nelim, m, a, lda, ld, ldld, d )

!  update the trailing block exactly as for the 1x1 pivot above. The guard
!  skips the (empty) update for the last column, where a(nelim+2,.) would lie
!  beyond the array if m = lda

            IF ( nelim < n - 1 )                                               &
              CALL DGEMM( 'N', 'T', m - nelim - 1, n - nelim - 1, 1_ip_, -one, &
                          a( nelim + 2, nelim + 1 ), lda, ld( nelim + 2, 1 ),  &
                          ldld, one, a( nelim + 2, nelim + 2 ), lda )
            nelim = nelim + 1
          ELSE

!  that didn't work either. No more pivots to be found

            EXIT
          END IF
        END IF
      END DO

!  End of function tpp_factor_unblocked

    END FUNCTION tpp_factor_unblocked

! ========================= ldlt_blocked ==============================

!-*-*-*-*-*-*-*-  SLBLT_ldlt_blocked_factor   F U N C T I O N  -*-*-*-*-*-*-*-*-

    FUNCTION SLBLT_ldlt_blocked_factor( m, n, perm, a, lda, d, u, small,       &
                                        action, nb, flag, panel_width )        &
                                        RESULT( nelim )

!  Blocked RIGHT-looking LDL^T-TPP with intra-front OpenMP parallelism --
!  the practical core of the block LDL^T. Each block column (width nb) is
!  factored by ldlt_tpp (identical threshold pivoting), then the INDEPENDENT
!  trailing block-column updates are run as !$omp tasks, so a single large
!  front is factored in parallel. The tasks bind to the enclosing team
!  (the tree DAG in SLBLT_factor_subtree_delay) so they compose without
!  oversubscription; with no enclosing parallel region they run serially.
!  A delayed pivot finishes the tail with a full ldlt_tpp (delays match the
!  unblocked kernel). nb >= n reduces to a single call of ldlt_tpp, whose
!  updates are themselves blocked if panel_width > 1.

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: m, n, lda, nb
      INTEGER( ip_ ), INTENT( INOUT ), DIMENSION( * ) :: perm
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( lda, * ) :: a
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( * ) :: d
      REAL( rp_ ), INTENT( IN ) :: u, small
      LOGICAL, INTENT( IN ) :: action
      INTEGER( ip_ ), INTENT( OUT ) :: flag
      INTEGER( ip_ ), INTENT( IN ), OPTIONAL :: panel_width
      INTEGER( ip_ ) :: nelim

!  Local variables

      INTEGER( ip_ ) :: ps, pe, kf, nrem, js, je, pw
      REAL( rp_ ), ALLOCATABLE :: ldw( :, : )

      pw = 1
      IF ( PRESENT( panel_width ) ) pw = panel_width
      nelim = 0
      flag = 0
      ps = 0
      DO WHILE ( ps < n )
        pe = MIN( ps + nb, n )

!  factor the tall panel [ps:m, ps:pe] (up to date -- right-looking)

        ALLOCATE( ldw( m - ps, 2 ) )
        kf = SLBLT_ldlt_tpp_factor( m - ps, pe - ps, perm( ps + 1 ),           &
                                    a( ps + 1, ps + 1 ), lda, d( 2 * ps + 1 ), &
                                    ldw, m - ps, action, u, small, ps,         &
                                    a( ps + 1, 1 ), lda, flag,                 &
                                    panel_width = pw )
        DEALLOCATE( ldw )
        nelim = nelim + kf
        IF ( flag /= 0 ) RETURN
        IF ( kf < pe - ps ) THEN

!  delayed pivot: bring the untouched trailing up to date, finish tail

          IF ( pe < n ) THEN
            nrem = n - pe
            CALL update_trailing_block( m, ps, pe, n, a, lda, d, nelim )
            ALLOCATE( ldw( m - nelim, 2 ) )
            kf = SLBLT_ldlt_tpp_factor( m - nelim, n - nelim,                  &
                                        perm( nelim + 1 ),                     &
                                        a( nelim + 1, nelim + 1 ), lda,        &
                                        d( 2 * nelim + 1 ), ldw, m - nelim,    &
                                        action, u, small, nelim,               &
                                        a( nelim + 1, 1 ), lda, flag,          &
                                        panel_width = pw )
            DEALLOCATE( ldw )
            nelim = nelim + kf
          END IF
          RETURN
        END IF

!  right-looking: update each trailing block column [pe,n) independently

        DO js = pe, n - 1, nb
          je = MIN( js + nb, n )
          !$omp task default( shared ) firstprivate( js, je ) if ( n - pe > nb )
          CALL update_trailing_block( m, ps, js, je, a, lda, d, nelim )
          !$omp end task
        END DO
        !$omp taskwait
        ps = pe
      END DO

!  End of function SLBLT_ldlt_blocked_factor

    END FUNCTION SLBLT_ldlt_blocked_factor

!-*-*-  u p d a t e _ t r a i l i n g _ b l o c k   S U B R O U T I N E  -*-*-*-

    SUBROUTINE update_trailing_block( m, ps0, cs, ce, a, lda, d, nelim )

!  Trailing update of block column [cs,ce) by the pivots [ps0,nelim):
!  a[cs:m, cs:ce] -= L[cs:m, ps0:nelim] * D * L[cs:ce, ps0:nelim]^T.

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: m, ps0, cs, ce, lda, nelim
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( lda, * ) :: a
      REAL( rp_ ), INTENT( IN ), DIMENSION( * ) :: d

!  Local variables

      INTEGER( ip_ ) :: k, cw
      REAL( rp_ ), ALLOCATABLE :: ld2( :, : )

!  external procedures

      EXTERNAL :: DGEMM

      k = nelim - ps0
      IF ( k <= 0 ) RETURN
      cw = ce - cs
      ALLOCATE( ld2( cw, k ) )
      CALL SLBLT_calc_ld( .FALSE., cw, k, a( cs + 1, ps0 + 1 ), lda,           &
                          d( 2 * ps0 + 1 ), ld2, cw )
      CALL DGEMM( 'N', 'T', m - cs, cw, k, -one, a( cs + 1, ps0 + 1 ), lda,    &
                  ld2, cw, one, a( cs + 1, cs + 1 ), lda )
      DEALLOCATE( ld2 )

!  End of subroutine update_trailing_block

    END SUBROUTINE update_trailing_block

! ===================== SLBLT_block_ldlt + a-posteriori pivoted (APP) =========
!====================== SLBLT_block_ldlt (validated) ==========================

!-*-*-*-*-*-  b k _ f i n d _ m a x l o c   S U B R O U T I N E  -*-*-*-*-*-*-

    SUBROUTINE bk_find_maxloc( from, a, lda, bs, bestv, rloc, cloc )

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: from, lda, bs
      REAL( rp_ ), INTENT( IN ), DIMENSION( lda, * ) :: a
      REAL( rp_ ), INTENT( OUT ) :: bestv
      INTEGER( ip_ ), INTENT( OUT ) :: rloc, cloc

!  Local variables

      INTEGER( ip_ ) :: c, r
      REAL( rp_ ) :: bv, cmax

!  per-column max reduction (vectorisable) + scalar locate of the first row
!  achieving it; identical (c,r) tie-break to the scalar double loop.

      bv = -one
      rloc = bs
      cloc = bs
      DO c = from, bs - 1
        cmax = -one
        !$omp simd reduction( max : cmax )
        DO r = c, bs - 1
          cmax = MAX( cmax, ABS( a( r + 1, c + 1 ) ) )
        END DO
        IF ( cmax > bv ) THEN
          DO r = c, bs - 1
            IF ( ABS( a( r + 1, c + 1 ) ) == cmax ) THEN
              bv = cmax
              rloc = r
              cloc = c
              EXIT
            END IF
          END DO
        END IF
      END DO
      IF ( cloc < bs .AND. rloc < bs ) THEN
        bestv = a( rloc + 1, cloc + 1 )
      ELSE
        bestv = zero
      END IF

!  End of subroutine bk_find_maxloc

    END SUBROUTINE bk_find_maxloc

!-*-*-*-*-*-*-*-*-  b k _ t e s t _ 2 x 2   F U N C T I O N  -*-*-*-*-*-*-*-*-*-

    LOGICAL FUNCTION bk_test_2x2( a11, a21, a22, detpiv, detscale ) RESULT( ok )

!  Dummy arguments

      REAL( rp_ ), INTENT( IN ) :: a11, a21, a22
      REAL( rp_ ), INTENT( OUT ) :: detpiv, detscale

      detscale = one / ABS( a21 )
      detpiv = ( a11 * detscale ) * a22 - ABS( a21 )
      ok = ( ABS( detpiv ) >= ABS( a21 ) / 2.0_rp_ )

!  End of function bk_test_2x2

    END FUNCTION bk_test_2x2

!-*-*-*-*-*-*-  b k _ s w a p _ c o l s   S U B R O U T I N E  -*-*-*-*-*-*-*-

    SUBROUTINE bk_swap_cols( idx1i, idx2i, n, a, lda, ldwork, bs, perm )

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: idx1i, idx2i, n, lda, bs
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( lda, * ) :: a
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( bs, * ) :: ldwork
      INTEGER( ip_ ), INTENT( INOUT ), DIMENSION( * ) :: perm

!  Local variables

      INTEGER( ip_ ) :: idx1, idx2, c, i, r, it
      REAL( rp_ ) :: t

      IF ( idx1i == idx2i ) RETURN
      idx1 = MIN( idx1i, idx2i )
      idx2 = MAX( idx1i, idx2i )
      it = perm( idx1 + 1 )
      perm( idx1 + 1 ) = perm( idx2 + 1 )
      perm( idx2 + 1 ) = it
      DO c = 0, idx1 - 1
        t = ldwork( idx1 + 1, c + 1 )
        ldwork( idx1 + 1, c + 1 ) = ldwork( idx2 + 1, c + 1 )
        ldwork( idx2 + 1, c + 1 ) = t
      END DO
      DO c = 0, idx1 - 1
        t = a( idx1 + 1, c + 1 )
        a( idx1 + 1, c + 1 ) = a( idx2 + 1, c + 1 )
        a( idx2 + 1, c + 1 ) = t
      END DO
      DO i = idx1 + 1, idx2 - 1
        t = a( i + 1, idx1 + 1 )
        a( i + 1, idx1 + 1 ) = a( idx2 + 1, i + 1 )
        a( idx2 + 1, i + 1 ) = t
      END DO
      t = a( idx1 + 1, idx1 + 1 )
      a( idx1 + 1, idx1 + 1 ) = a( idx2 + 1, idx2 + 1 )
      a( idx2 + 1, idx2 + 1 ) = t
      DO r = idx2 + 1, n - 1
        t = a( r + 1, idx1 + 1 )
        a( r + 1, idx1 + 1 ) = a( r + 1, idx2 + 1 )
        a( r + 1, idx2 + 1 ) = t
      END DO

!  End of subroutine bk_swap_cols

    END SUBROUTINE bk_swap_cols

!-*-*-*-*-*-*-  b k _ u p d a t e _ 1 x 1   S U B R O U T I N E  -*-*-*-*-*-*-*-

    SUBROUTINE bk_update_1x1( p, a, lda, ldw, bs )

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: p, lda, bs
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( lda, * ) :: a
      REAL( rp_ ), INTENT( IN ), DIMENSION( bs, * ) :: ldw

!  Local variables

      INTEGER( ip_ ) :: c, r

      DO c = p + 1, bs - 1
        !$omp simd
        DO r = c, bs - 1
          a( r + 1, c + 1 ) = a( r + 1, c + 1 ) - ldw( c + 1, p + 1 )          &
                                 * a( r + 1, p + 1 )
        END DO
      END DO

!  End of subroutine bk_update_1x1

    END SUBROUTINE bk_update_1x1

!-*-*-*-*-*-*-  b k _ u p d a t e _ 2 x 2   S U B R O U T I N E  -*-*-*-*-*-*-*-

    SUBROUTINE bk_update_2x2( p, a, lda, ldw, bs )

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: p, lda, bs
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( lda, * ) :: a
      REAL( rp_ ), INTENT( IN ), DIMENSION( bs, * ) :: ldw

!  Local variables

      INTEGER( ip_ ) :: c, r

      DO c = p + 2, bs - 1
        !$omp simd
        DO r = c, bs - 1
          a( r + 1, c + 1 ) = a( r + 1, c + 1 ) - ldw( c + 1, p + 1 )          &
                                 * a( r + 1, p + 1 ) - ldw( c + 1, p + 2 )     &
                                 * a( r + 1, p + 2 )
        END DO
      END DO

!  End of subroutine bk_update_2x2

    END SUBROUTINE bk_update_2x2

!-*-*-*-*-  S L B L T _ b l o c k _ l d l t   S U B R O U T I N E  -*-*-*-*-*-

    SUBROUTINE SLBLT_block_ldlt( from, perm, a, lda, d, ldwork, action, u,     &
                                 small, lperm, bs, flag )

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: from, lda, bs
      INTEGER( ip_ ), INTENT( INOUT ), DIMENSION( * ) :: perm, lperm
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( lda, * ) :: a
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( * ) :: d
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( bs, * ) :: ldwork
      LOGICAL, INTENT( IN ) :: action
      REAL( rp_ ), INTENT( IN ) :: u, small
      INTEGER( ip_ ), INTENT( OUT ) :: flag

!  Local variables

      INTEGER( ip_ ) :: p, t, m, r, it, pivsiz
      REAL( rp_ ) :: bestv, a11, a21, a22, detscale, detpiv, d11, d21, d22

      flag = 0
      p = from
      DO WHILE ( p < bs )
        CALL bk_find_maxloc( p, a, lda, bs, bestv, t, m )

!  the remaining block is (effectively) zero. bestv == 0 must be caught
!  even when small <= 0: it includes the case where bk_find_maxloc finds
!  no candidate and returns t = m = bs, an index beyond the block whose
!  use would corrupt perm, lperm and the next block's data

        IF ( ABS( bestv ) < small .OR. bestv == zero ) THEN
          IF ( .NOT. action ) THEN
            flag = flag_singular
            RETURN ! singular pivot, action=.FALSE., abort
          END IF
          DO WHILE ( p < bs )
            d( 2 * p + 1 ) = zero
            d( 2 * p + 2 ) = zero
            DO r = p, bs - 1
              a( r + 1, p + 1 ) = zero
            END DO
            DO r = p, bs - 1
              ldwork( r + 1, p + 1 ) = zero
            END DO
            p = p + 1
          END DO
          EXIT
        END IF
        pivsiz = 0
        IF ( t == m ) THEN
          a11 = a( t + 1, t + 1 )
          pivsiz = 1
        ELSE
          a11 = a( m + 1, m + 1 )
          a22 = a( t + 1, t + 1 )
          a21 = a( t + 1, m + 1 )
          IF ( bk_test_2x2( a11, a21, a22, detpiv, detscale ) ) THEN
            pivsiz = 2
          ELSE
            IF ( ABS( a11 ) > ABS( a22 ) ) THEN
              pivsiz = 1
              t = m
              IF ( ABS( a11 / a21 ) < u ) pivsiz = 0
            ELSE
              pivsiz = 1
              a11 = a22
              m = t
              IF ( ABS( a22 / a21 ) < u ) pivsiz = 0
            END IF
          END IF
        END IF
        IF ( pivsiz == 0 ) THEN
          flag = flag_singular
          RETURN
        ELSE IF ( pivsiz == 1 ) THEN
          d11 = one / a11
          CALL bk_swap_cols( p, t, bs, a, lda, ldwork, bs, perm )
          it = lperm( p + 1 )
          lperm( p + 1 ) = lperm( t + 1 )
          lperm( t + 1 ) = it
          DO r = p + 1, bs - 1
            ldwork( r + 1, p + 1 ) = a( r + 1, p + 1 )
            a( r + 1, p + 1 ) = a( r + 1, p + 1 ) * d11
          END DO
          CALL bk_update_1x1( p, a, lda, ldwork, bs )
          d( 2 * p + 1 ) = d11
          d( 2 * p + 2 ) = zero
          a( p + 1, p + 1 ) = one
        ELSE
          CALL bk_swap_cols( p, m, bs, a, lda, ldwork, bs, perm )
          it = lperm( p + 1 )
          lperm( p + 1 ) = lperm( m + 1 )
          lperm( m + 1 ) = it
          CALL bk_swap_cols( p + 1, t, bs, a, lda, ldwork, bs, perm )
          it = lperm( p + 2 )
          lperm( p + 2 ) = lperm( t + 1 )
          lperm( t + 1 ) = it
          d11 = ( a22 * detscale ) / detpiv
          d22 = ( a11 * detscale ) / detpiv
          d21 = ( -a21 * detscale ) / detpiv
          DO r = p + 2, bs - 1
            ldwork( r + 1, p + 1 ) = a( r + 1, p + 1 )
            ldwork( r + 1, p + 2 ) = a( r + 1, p + 2 )
            a( r + 1, p + 1 ) = d11 * ldwork( r + 1, p + 1 ) + d21             &
                                * ldwork( r + 1, p + 2 )
            a( r + 1, p + 2 ) = d21 * ldwork( r + 1, p + 1 ) + d22             &
                                * ldwork( r + 1, p + 2 )
          END DO
          CALL bk_update_2x2( p, a, lda, ldwork, bs )
          d( 2 * p + 1 ) = d11
          d( 2 * p + 2 ) = d21
          d( 2 * p + 3 ) = IEEE_VALUE( one, IEEE_POSITIVE_INF )
          d( 2 * p + 4 ) = d22
          a( p + 1, p + 1 ) = one
          a( p + 2, p + 1 ) = zero
          a( p + 2, p + 2 ) = one
        END IF
        p = p + pivsiz
      END DO

!  End of subroutine SLBLT_block_ldlt

    END SUBROUTINE SLBLT_block_ldlt

!====================== apply_pivot / check_threshold ===================

!-*-*-*-*-*-  a p p _ a p p l y _ p i v o t   S U B R O U T I N E  -*-*-*-*-*-*-

    SUBROUTINE app_apply_pivot( op_t, m, n, ifrom, diag, ldd, d, small, a, lda )

!  Faithful port of apply_pivot<OP_N/OP_T> (ldlt_app.cxx). diag is the
!  (permuted, factored) diagonal block base; d its packed inverse pivots.
!  Performs solve with diagonal block L_{21} = A_{21} L_{11}^{-T} D_1^{-1}.
!  Designed for below diagonal. NB: d stores (inverted) pivots as follows:
!  2x2 ( a b ) stored as d = [ a b Inf c ]
!  ( b c )
!  1x1  ( a ) stored as d = [ a 0.0 ]
!  1x1  ( 0 ) stored as d = [ 0.0 0.0 ]

!  Dummy arguments

      LOGICAL, INTENT( IN ) :: op_t ! (apply the transpose)
      INTEGER( ip_ ), INTENT( IN ) :: m, n, ifrom, ldd, lda
      REAL( rp_ ), INTENT( IN ), DIMENSION( ldd, * ) :: diag
      REAL( rp_ ), INTENT( IN ), DIMENSION( * ) :: d
      REAL( rp_ ), INTENT( IN ) :: small
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( lda, * ) :: a

!  Local variables

      INTEGER( ip_ ) :: i, j
      REAL( rp_ ) :: d11, d21, d22, a1, a2, v
      LOGICAL :: is_1x1

!  external procedures

      EXTERNAL :: DTRSM

!  perform solve L_11^-T

      IF ( .NOT. op_t ) THEN
        IF ( ifrom > m .OR. m <= 0 .OR. n <= 0 ) RETURN
        CALL DTRSM( 'R', 'L', 'T', 'U', m, n, one, diag, ldd, a, lda )

!  perform solve L_21 D^-1

        i = 0
        DO WHILE ( i < n )
          is_1x1 = i + 1 == n
          IF ( .NOT. is_1x1 ) is_1x1 = IEEE_IS_FINITE( d( 2 * i + 3 ) )
          IF ( is_1x1 ) THEN
            d11 = d( 2 * i + 1 )

!  1x1 pivot

            IF ( d11 == zero ) THEN ! handle zero pivots carefully
              DO j = 1, m
                v = a( j, i + 1 )
                IF ( ABS( v ) < small ) THEN
                  a( j, i + 1 ) = zero
                ELSE
                  a( j, i + 1 ) = IEEE_VALUE( one, IEEE_POSITIVE_INF ) * v
                END IF
              END DO
            ELSE ! non-zero pivot, apply in normal fashion
              DO j = 1, m
                a( j, i + 1 ) = a( j, i + 1 ) * d11
              END DO
            END IF
            i = i + 1

!  2x2 pivot

          ELSE
            d11 = d( 2 * i + 1 )
            d21 = d( 2 * i + 2 )
            d22 = d( 2 * i + 4 )
            DO j = 1, m
              a1 = a( j, i + 1 )
              a2 = a( j, i + 2 )
              a( j, i + 1 ) = d11 * a1 + d21 * a2
              a( j, i + 2 ) = d21 * a1 + d22 * a2
            END DO
            i = i + 2
          END IF
        END DO

!  Perform solve L_11^-1

      ELSE
        IF ( ifrom > n .OR. m <= 0 .OR. n - ifrom <= 0 ) RETURN
        CALL DTRSM( 'L', 'L', 'N', 'U', m, n - ifrom, one, diag, ldd,          &
                    a( 1, ifrom + 1 ), lda )

!  perform solve D^-T L_21^T

        i = 0
        DO WHILE ( i < m )
          is_1x1 = i + 1 == m
          IF ( .NOT. is_1x1 ) is_1x1 = IEEE_IS_FINITE( d( 2 * i + 3 ) )
          IF ( is_1x1 ) THEN
            d11 = d( 2 * i + 1 )

!  1x1 pivot

            IF ( d11 == zero ) THEN ! handle zero pivots carefully
              DO j = ifrom, n - 1
                v = a( i + 1, j + 1 )
                IF ( ABS( v ) < small ) THEN
                  a( i + 1, j + 1 ) = zero
                ELSE
                  a( i + 1, j + 1 ) = IEEE_VALUE( one, IEEE_POSITIVE_INF ) * v
                END IF
              END DO
            ELSE ! non-zero pivot, apply in normal fashion
              DO j = ifrom, n - 1
                a( i + 1, j + 1 ) = a( i + 1, j + 1 ) * d11
              END DO
            END IF
            i = i + 1

!  2x2 pivot

          ELSE
            d11 = d( 2 * i + 1 )
            d21 = d( 2 * i + 2 )
            d22 = d( 2 * i + 4 )
            DO j = ifrom, n - 1
              a1 = a( i + 1, j + 1 )
              a2 = a( i + 2, j + 1 )
              a( i + 1, j + 1 ) = d11 * a1 + d21 * a2
              a( i + 2, j + 1 ) = d21 * a1 + d22 * a2
            END DO
            i = i + 2
          END IF
        END DO
      END IF

!  End of subroutine app_apply_pivot

    END SUBROUTINE app_apply_pivot

!-*-*-*-*-  a p p _ c h e c k _ t h r e s h o l d   F U N C T I O N  -*-*-*-*-*-

    INTEGER( ip_ ) FUNCTION app_check_threshold( op_t, rfrom, rto, cfrom, cto, &
                                                 u, a,                         &
                                                 lda ) RESULT( least_fail )

!  Dummy arguments

      LOGICAL, INTENT( IN ) :: op_t
      INTEGER( ip_ ), INTENT( IN ) :: rfrom, rto, cfrom, cto, lda
      REAL( rp_ ), INTENT( IN ) :: u
      REAL( rp_ ), INTENT( IN ), DIMENSION( lda, * ) :: a

!  Local variables

      INTEGER( ip_ ) :: i, j
      LOGICAL :: brk

      IF ( .NOT. op_t ) THEN
        least_fail = cto
      ELSE
        least_fail = rto
      END IF
      DO j = cfrom, cto - 1
        brk = .FALSE.
        DO i = rfrom, rto - 1
          IF ( ABS( a( i + 1, j + 1 ) ) > one / u ) THEN
            IF ( .NOT. op_t ) THEN
              least_fail = j
              RETURN
            ELSE
              least_fail = MIN( least_fail, i )
              brk = .TRUE.
              EXIT
            END IF
          END IF
        END DO
        IF ( brk ) CYCLE
      END DO

!  End of function app_check_threshold

    END FUNCTION app_check_threshold

!====================== the serial APP driver ===========================

!-*-*-*-  S L B L T _ l d l t _ a p p _ f a c t o r   F U N C T I O N  -*-*-*-*-

    RECURSIVE FUNCTION SLBLT_ldlt_app_factor( m, n, perm, a, lda, d, u, small, &
                                              action, bs, flag, use_tasks,     &
                                              aggressive ) RESULT( num_elim )

!  Drop-in replacement for SLBLT_ldlt_blocked_factor: factor the m x n panel
!  a(lda,*)
!  (n fully-summed cols, rows n+1..m are contribution rows) with a-posteriori
!  pivoting at block size bs (= INNER_BLOCK_SIZE). On exit a holds the packed
!  factorization: eliminated cols [1,nelim] contiguous with unit-L; failed
!  (delayed) cols [nelim+1,n] hold the Schur complement; d packed inverse
!  pivots; perm the (block) permutation.

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: m, n, lda, bs
      INTEGER( ip_ ), INTENT( INOUT ), DIMENSION( * ) :: perm
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( lda, * ) :: a
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( * ) :: d
      REAL( rp_ ), INTENT( IN ) :: u, small
      LOGICAL, INTENT( IN ) :: action
      INTEGER( ip_ ), INTENT( OUT ) :: flag
      LOGICAL, INTENT( IN ), OPTIONAL :: use_tasks, aggressive
      INTEGER( ip_ ) :: num_elim

!  Local variables

      INTEGER( ip_ ), PARAMETER :: inner = 32 ! inner block size

!  (block_ldlt granularity)

      LOGICAL :: lut, aggr
      INTEGER( ip_ ) :: nblk, mblk, iblk, jblk, next_elim, i, j, nc
      INTEGER( ip_ ) :: nfail, ldc, from_blk, nu, uflag, ast
      INTEGER( ip_ ), ALLOCATABLE :: cnelim( : ), cdoff( : ), cnpass( : ),     &
                                     lperm( :, : )
      INTEGER( ip_ ), ALLOCATABLE :: fperm( : ), perm_copy( : ), up2d( :, : )
      LOGICAL, ALLOCATABLE :: cfirst( : )
      REAL( rp_ ), ALLOCATABLE :: fdiag( :, : ), frect( :, : )
      TYPE( app_backup_block ), ALLOCATABLE :: bk( :, : )
      INTEGER( ip_ ) :: insert, finsert, jf, jins, iins, ifl
      LOGICAL :: aborted

      flag = 0
      lut = .TRUE.
      IF ( PRESENT( use_tasks ) ) lut = use_tasks
      aggr = .FALSE.
      IF ( PRESENT( aggressive ) ) aggr = aggressive
      nblk = ( n - 1 ) / bs + 1
      mblk = ( m - 1 ) / bs + 1
      ALLOCATE( cnelim( 0 : nblk - 1 ), cdoff( 0 : nblk - 1 ),                 &
                cnpass( 0 : nblk - 1 ) )
      ALLOCATE( cfirst( 0 : nblk - 1 ) )
      ALLOCATE( lperm( bs, 0 : nblk - 1 ) )
      ALLOCATE( bk( 0 : mblk - 1, 0 : nblk - 1 ), STAT = ast )
      IF ( ast /= 0 ) THEN
        flag = flag_oom
        num_elim = -1
        DEALLOCATE( cnelim, cdoff, cnpass, cfirst, lperm )
        RETURN
      END IF
      cnelim = 0
      cdoff = 0
      cnpass = 0
      cfirst = .FALSE.
      next_elim = 0
      from_blk = 0
      aborted = .FALSE.

!  ---- aggressive (APP_AGGRESSIVE): optimistic unpivoted attempt first ----
!  The app_aggressive branch: try an unpivoted pass; on
!  success we are done; on a pivoting failure, roll back and resume the
!  careful pivoted pass from the first not-fully-accepted block column.

      IF ( aggr ) THEN

!  full backup of the (lower triangle of the) front, for the roll back

        DO jblk = 0, nblk - 1
          DO iblk = jblk, mblk - 1
            CALL bkp_alloc( bk( iblk, jblk ), blk_nrow( iblk, m, bs ),         &
                            blk_ncol( jblk, n, bs ), ast )
            IF ( ast /= 0 ) THEN
              flag = flag_oom
              num_elim = -1
              CALL bkp_free_all( bk )
              DEALLOCATE( cnelim, cdoff, cnpass, cfirst, lperm, bk )
              RETURN
            END IF
            CALL bkp_create( iblk, jblk, a, lda, bk( iblk, jblk )%v, bs, m, n )
          END DO
        END DO
        ALLOCATE( perm_copy( n ) )
        perm_copy( 1 : n ) = perm( 1 : n )
        ALLOCATE( up2d( 0 : mblk - 1, 0 : nblk - 1 ) )
        up2d = -1

!  run the optimistic elimination

        CALL run_unpivoted( m, n, perm, a, lda, d, u, small, action, bs,       &
                            inner, aggr, mblk, nblk, cnelim, cnpass, cfirst,   &
                            cdoff, lperm, up2d, lut, nu, uflag )
        IF ( uflag /= 0 .OR. nu < 0 ) THEN
          flag = MERGE( flag_oom, flag_singular, uflag == flag_oom )
          num_elim = -1
          CALL bkp_free_all( bk )
          DEALLOCATE( cnelim, cdoff, cnpass, cfirst, lperm, bk, perm_copy,     &
                      up2d )
          RETURN
        END IF
        IF ( nu >= n ) THEN

!  optimistic pass fully succeeded -- no failed columns, no compaction

          num_elim = nu
          CALL bkp_free_all( bk )
          DEALLOCATE( cnelim, cdoff, cnpass, cfirst, lperm, bk, perm_copy,     &
                      up2d )
          RETURN
        END IF

!  partial failure: roll back and resume pivoted from block nelim_blk

        from_blk = nu / bs
        CALL restore_unpiv( from_blk, m, n, perm, a, lda, d, bs, mblk, nblk,   &
                            cnelim, cdoff, lperm, bk, up2d, perm_copy )
        next_elim = from_blk * bs
        CALL bkp_free_all( bk )
        DEALLOCATE( perm_copy, up2d )
      END IF

!  Parallel a-posteriori pivoted elimination (port of run_elim_pivoted); the
!  OpenMP task DAG lives in run_pivoted. Aggressive resumes at from_blk.

      CALL run_pivoted( m, n, perm, a, lda, d, u, small, action, bs, inner,    &
                        from_blk, mblk, nblk, cnelim, cnpass, cfirst, cdoff,   &
                        lperm, bk, next_elim, lut, flag )
      CALL bkp_free_all( bk )
      DEALLOCATE( bk )
      IF ( flag /= 0 ) THEN
        num_elim = -1
        DEALLOCATE( cnelim, cdoff, cnpass, cfirst, lperm )
        RETURN
      END IF
      num_elim = next_elim

!  ================= post-elimination compaction ==================

      IF ( num_elim < n ) THEN
        nfail = n - num_elim

!  ---- move_back: build failed perm, compact eliminated perm ----

        ALLOCATE( fperm( nfail + 1 ) )
        fperm = 0 ! +1: safe base addr for empty tail
        insert = 0
        finsert = 0
        DO jblk = 0, nblk - 1
          nc = MIN( bs, n - jblk * bs )
          CALL move_back( nc, cnelim( jblk ), perm( jblk * bs + 1 ),           &
                          perm( insert + 1 ), fperm( finsert + 1 ) )
          insert = insert + cnelim( jblk )
          finsert = finsert + ( nc - cnelim( jblk ) )
        END DO
        DO i = 1, nfail
          perm( num_elim + i ) = fperm( i )
        END DO

!  ---- copy_failed: extract failed diag+rect into temp buffers ----

        ldc = nfail
        ALLOCATE( fdiag( nfail, n ),                                           &
                  frect( MAX( m - n, 1 ), MAX( nfail, 1 ) ), STAT = ast )
        IF ( ast /= 0 ) THEN ! OOM in the compaction buffers
          flag = flag_oom
          num_elim = -1
          DEALLOCATE( cnelim, cdoff, cnpass, cfirst, lperm )
          IF ( ALLOCATED( fperm ) ) DEALLOCATE( fperm )
          RETURN
        END IF

!  extract failed entriues of a

        fdiag = zero
        frect = zero
        jf = 0
        jins = 0
        DO jblk = 0, nblk - 1
          ifl = jf
          iins = jins

!  diagonal part

          DO iblk = jblk, nblk - 1
            CALL copy_failed_diag( iblk, jblk, blk_ncol( iblk, n, bs ),        &
                                   blk_ncol( jblk, n, bs ), cnelim( iblk ),    &
                                   cnelim( jblk ), a, lda, fdiag, ldc,         &
                                   num_elim, nfail, jins, ifl, iins, jf, bs )
            iins = iins + cnelim( iblk )
            ifl = ifl + ( blk_ncol( iblk, n, bs ) - cnelim( iblk ) )
          END DO

!  rectangular part (rows >= n)

          IF ( m > n ) THEN
            CALL copy_failed_rect( jblk, cnelim( jblk ),                       &
                                   blk_ncol( jblk, n, bs ), a, lda, frect,     &
                                   m - n, jf, n, m, bs )
          END IF
          jf = jf + ( blk_ncol( jblk, n, bs ) - cnelim( jblk ) )
          jins = jins + cnelim( jblk )
        END DO

!  ---- move_up: compact eliminated columns' data ----

        jins = 0
        DO jblk = 0, nblk - 1
          iins = jins
          DO iblk = jblk, nblk - 1
            CALL move_up_diag( iblk, jblk, cnelim( iblk ), cnelim( jblk ), a,  &
                               lda, iins, jins, bs )
            iins = iins + cnelim( iblk )
          END DO

!  rect rows [n,m)

          CALL move_up_rect_all( jblk, cnelim( jblk ), a, lda, jins, n, m, bs )
          jins = jins + cnelim( jblk )
        END DO

!  ---- store failed entries back ----

        DO j = 0, n - 1
          DO i = MAX( j, num_elim ), n - 1
            a( i + 1, j + 1 ) = fdiag( i - num_elim + 1, j + 1 )
          END DO
        END DO
        DO j = 0, nfail - 1
          DO i = 0, m - n - 1
            a( n + i + 1, num_elim + j + 1 ) = frect( i + 1, j + 1 )
          END DO
        END DO
        DEALLOCATE( fperm, fdiag, frect )
      END IF
      DEALLOCATE( cnelim, cdoff, cnpass, cfirst, lperm )

!  End of function SLBLT_ldlt_app_factor

    END FUNCTION SLBLT_ldlt_app_factor

!-*-*-*-*-*-*-*-  r u n _ p i v o t e d   S U B R O U T I N E  -*-*-*-*-*-*-*-*-

    RECURSIVE SUBROUTINE run_pivoted( m, n, perm, a, lda, d, u, small, action, &
                                      bs, inner, from_blk, mblk, nblk, cnelim, &
                                      cnpass, cfirst, cdoff, lperm, bk,        &
                                      next_elim, lut, flag )

!  Parallel a-posteriori pivoted elimination (port of run_elim_pivoted): each
!  step is an OpenMP task; block-element depend() clauses form the DAG, so the
!  result is BIT-IDENTICAL to serial (with no OpenMP the directives collapse
!  to serial). APP_AGGRESSIVE resumes at from_blk after a rolled-back
!  optimistic unpivoted pass; otherwise from_blk = 0. flag returns 0 /
!  FLAG_SINGULAR / FLAG_OOM; next_elim accumulates the eliminated-pivot count

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: m, n, lda, bs, inner, from_blk, mblk, nblk
      INTEGER( ip_ ), INTENT( INOUT ), DIMENSION( * ) :: perm
      INTEGER( ip_ ), INTENT( INOUT ) :: next_elim
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( lda, * ) :: a
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( * ) :: d
      TYPE( app_backup_block ), INTENT( INOUT ),                               &
          DIMENSION( 0 : mblk - 1, 0 : nblk - 1 ) :: bk
      REAL( rp_ ), INTENT( IN ) :: u, small
      LOGICAL, INTENT( IN ) :: action, lut
      INTEGER( ip_ ), INTENT( INOUT ), DIMENSION( 0 : * ) :: cnelim, cnpass,   &
          cdoff
      INTEGER( ip_ ), INTENT( INOUT ), DIMENSION( bs, 0 : * ) :: lperm
      LOGICAL, INTENT( INOUT ), DIMENSION( 0 : * ) :: cfirst
      INTEGER( ip_ ), INTENT( OUT ) :: flag

!  Local variables

      INTEGER( ip_ ) :: blk, iblk, jblk, adr, adc
      INTEGER( ip_ ) :: tnc, tnr, tdoff, tnelim, tlflag, tk, tbp, tnp, tst
      REAL( rp_ ) :: td11, td21, adum( 1, 1 )
      LOGICAL :: tfin, aborted
      REAL( rp_ ), ALLOCATABLE :: tldw( :, : )

      flag = 0
      aborted = .FALSE.
      !$omp taskgroup
      DO blk = from_blk, nblk - 1

!  ---- factor diagonal ----

        !$omp task if ( lut ) default( shared ) firstprivate( blk )            &
        !$omp   private( tnc, tnr, tdoff, tnelim, tldw, tlflag, tk, tst )      &
        !$omp   depend( inout : a( blk * bs + 1, blk * bs + 1 ) )              &
        !$omp   depend( inout : perm( blk * bs + 1 ) )
        IF ( .NOT. aborted ) THEN
          tnc = MIN( bs, n - blk * bs )
          tnr = MIN( bs, m - blk * bs )
          CALL bkp_alloc( bk( blk, blk ), tnr, tnc, tst )
          IF ( tst /= 0 ) THEN
            !$omp atomic write
            aborted = .TRUE.
            flag = flag_oom
          END IF
        END IF
        IF ( .NOT. aborted ) THEN
          tnc = MIN( bs, n - blk * bs )
          tnr = MIN( bs, m - blk * bs )
          tdoff = 2 * next_elim
          cdoff( blk ) = tdoff
          CALL bkp_create( blk, blk, a, lda, bk( blk, blk )%v, bs, m, n )
          DO tk = 1, tnc
            lperm( tk, blk ) = tk - 1
          END DO
          IF ( bs > inner ) THEN

!  recurse: factor the diagonal block with the inner APP (block_ldlt on
!  INNER-blocks + BLAS-3), inner runs serially. Outer keeps wide blocks
!  so the apply/update GEMMs are bs-wide.

            tnelim = SLBLT_ldlt_app_factor( tnr, tnc, lperm( 1, blk ),         &
                                            a( blk * bs + 1, blk * bs + 1 ),   &
                                            lda, d( tdoff + 1 ), u, small,     &
                                            action, inner, tlflag, .FALSE. )
            IF ( tlflag /= 0 ) THEN
              !$omp atomic write
              aborted = .TRUE.

!  keep OOM(2) vs abort(1)

              flag = MERGE( flag_oom, flag_singular, tlflag == flag_oom )
            ELSE
              CALL permute_blkperm( perm, blk, bs, tnc, lperm( 1, blk ) )
            END IF
          ELSE IF ( tnc < bs ) THEN
!  +2 rows: benign tail-DGEMM base addr
            ALLOCATE( tldw( tnr + 2, 2 ) )
            tnelim = SLBLT_ldlt_tpp_factor( tnr, tnc, lperm( 1, blk ),         &
                                            a( blk * bs + 1, blk * bs + 1 ),   &
                                            lda, d( tdoff + 1 ), tldw,         &
                                            tnr + 2, action, u, small, 0_ip_,  &
                                            adum, 1_ip_, tlflag )
            DEALLOCATE( tldw )
            IF ( tlflag /= 0 ) THEN ! singular (flag<0) with action=.FALSE.
              !$omp atomic write
              aborted = .TRUE.
              flag = flag_singular
            ELSE
              CALL permute_blkperm( perm, blk, bs, tnc, lperm( 1, blk ) )
            END IF
          ELSE
            ALLOCATE( tldw( bs, bs ) )
            CALL SLBLT_block_ldlt( 0_ip_, perm( blk * bs + 1 ),                &
                                   a( blk * bs + 1, blk * bs + 1 ), lda,       &
                                   d( tdoff + 1 ), tldw, action, u, small,     &
                                   lperm( 1, blk ), bs, tlflag )
            DEALLOCATE( tldw )
            tnelim = bs
            IF ( tlflag /= 0 ) THEN ! singular (flag<0) with action=.FALSE.
              !$omp atomic write
              aborted = .TRUE.
              flag = flag_singular
            END IF
          END IF
          cnelim( blk ) = tnelim ! raw block nelim (apply phase)
          cnpass( blk ) = tnelim ! init_passed(nelim)
        END IF
        !$omp end task

!  ---- apply pivot to eliminated ROW (left blocks jblk<blk) ----

        DO jblk = 0, blk - 1
          !$omp task if ( lut ) default( shared ) firstprivate( blk, jblk )    &
          !$omp   private( tbp, tnc, tst )                                     &
          !$omp   depend( in : a( blk * bs + 1, blk * bs + 1 ) )               &
          !$omp   depend( inout : a( blk * bs + 1, jblk * bs + 1 ) )           &
          !$omp   depend( in : perm( blk * bs + 1 ) )
          IF ( .NOT. aborted ) THEN
            CALL bkp_alloc( bk( blk, jblk ), blk_nrow( blk, m, bs ),           &
                            blk_ncol( jblk, n, bs ), tst )
            IF ( tst /= 0 ) THEN
              !$omp atomic write
              aborted = .TRUE.
              flag = flag_oom
            END IF
          END IF
          IF ( .NOT. aborted ) THEN
            tnc = MIN( bs, n - blk * bs )
            CALL bkp_rperm( blk, jblk, a, lda, bk( blk, jblk )%v, bs, m, n,    &
                            lperm( 1, blk ), tnc )
            tbp = apply_T( blk, jblk, a, lda, d, cdoff, cnelim, m, n, bs,      &
                           small, u )
            !$omp atomic update
            cnpass( blk ) = MIN( cnpass( blk ), tbp )
          END IF
          !$omp end task
        END DO

!  ---- apply pivot to eliminated COL (below blocks iblk>blk) ----

        DO iblk = blk + 1, mblk - 1
          !$omp task if ( lut ) default( shared ) firstprivate( blk, iblk )    &
          !$omp   private( tbp, tst ) depend( in : a( blk * bs + 1,            &
          !$omp   blk * bs + 1 ) ) depend( inout : a( iblk * bs + 1,           &
          !$omp   blk * bs + 1 ) ) depend( in : perm( blk * bs + 1 ) )
          IF ( .NOT. aborted ) THEN
            CALL bkp_alloc( bk( iblk, blk ), blk_nrow( iblk, m, bs ),          &
                            blk_ncol( blk, n, bs ), tst )
            IF ( tst /= 0 ) THEN
              !$omp atomic write
              aborted = .TRUE.
              flag = flag_oom
            END IF
          END IF
          IF ( .NOT. aborted ) THEN
            CALL bkp_cperm( iblk, blk, a, lda, bk( iblk, blk )%v, bs, m, n,    &
                            lperm( 1, blk ) )
            tbp = apply_N( iblk, blk, a, lda, d, cdoff, cnelim, m, n, bs,      &
                           small, u )
            !$omp atomic update
            cnpass( blk ) = MIN( cnpass( blk ), tbp )
          END IF
          !$omp end task
        END DO

!  ---- adjust: avoid split 2x2, finalise nelim/next_elim ----

        !$omp task if ( lut ) default( shared ) firstprivate( blk )            &
        !$omp   private( tnp, td11, td21, tfin )                               &
        !$omp   depend( inout : perm( blk * bs + 1 ) )
        IF ( .NOT. aborted ) THEN
          tnp = cnpass( blk )
          IF ( tnp > 0 ) THEN
            td11 = d( cdoff( blk ) + 2 * ( tnp - 1 ) + 1 )
            td21 = d( cdoff( blk ) + 2 * ( tnp - 1 ) + 2 )
            tfin = IEEE_IS_FINITE( td11 )
            IF ( tfin .AND. td21 /= zero ) tnp = tnp - 1
          END IF
          cfirst( blk ) = ( next_elim == 0 .AND. tnp > 0 )
          next_elim = next_elim + tnp
          cnelim( blk ) = tnp
        END IF
        !$omp end task

!  ---- update trailing (left of elim col) ----

        DO jblk = 0, blk - 1
          DO iblk = jblk, mblk - 1
            IF ( blk < iblk ) THEN ! isrc dependency element (lower half)
              adr = iblk * bs + 1
              adc = blk * bs + 1
            ELSE
              adr = blk * bs + 1
              adc = iblk * bs + 1
            END IF
            !$omp task if ( lut ) default( shared )                            &
            !$omp   firstprivate( blk, jblk, iblk )                            &
            !$omp   depend( inout : a( iblk * bs + 1, jblk * bs + 1 ) )        &
            !$omp   depend( in : perm( blk * bs + 1 ) )                        &
            !$omp   depend( in : a( blk * bs + 1, jblk * bs + 1 ) )            &
            !$omp   depend( in : a( adr, adc ) )
            IF ( .NOT. aborted ) THEN
              CALL restore_if_req( iblk, jblk, blk, a, lda, bk( iblk, jblk ),  &
                                   bs, m, n, cnelim, lperm )
              CALL update_left( iblk, jblk, blk, a, lda, d, cdoff, cnelim, m,  &
                                n, bs )
            END IF
            !$omp end task
          END DO
        END DO

!  ---- update trailing (right of / at elim col) ----

        DO jblk = blk, nblk - 1
          DO iblk = jblk, mblk - 1
            !$omp task if ( lut ) default( shared )                            &
            !$omp   firstprivate( blk, jblk, iblk )                            &
            !$omp   depend( inout : a( iblk * bs + 1, jblk * bs + 1 ) )        &
            !$omp   depend( in : perm( blk * bs + 1 ) )                        &
            !$omp   depend( in : a( iblk * bs + 1, blk * bs + 1 ) )            &
            !$omp   depend( in : a( jblk * bs + 1, blk * bs + 1 ) )
            IF ( .NOT. aborted ) THEN
              CALL restore_if_req( iblk, jblk, blk, a, lda, bk( iblk, jblk ),  &
                                   bs, m, n, cnelim, lperm )
              CALL update_right( iblk, jblk, blk, a, lda, d, cdoff, cnelim, m, &
                                 n, bs )
            END IF
            !$omp end task
          END DO
        END DO
      END DO
      !$omp end taskgroup

!  End of subroutine run_pivoted

    END SUBROUTINE run_pivoted

!-*-*-*-*-*-*-*-*-*-  b l k _ n c o l   F U N C T I O N  -*-*-*-*-*-*-*-*-*-*-

    INTEGER( ip_ ) FUNCTION blk_ncol( blk, n, bs ) RESULT( r )

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: blk, n, bs

      r = MIN( bs, n - blk * bs )

!  End of function blk_ncol

    END FUNCTION blk_ncol

!-*-*-*-*-*-*-*-*-*-  b l k _ n r o w   F U N C T I O N  -*-*-*-*-*-*-*-*-*-*-

    INTEGER( ip_ ) FUNCTION blk_nrow( blk, m, bs ) RESULT( r )

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: blk, m, bs

      r = MIN( bs, m - blk * bs )

!  End of function blk_nrow

    END FUNCTION blk_nrow

!-*-*-*-*-*-  p e r m u t e _ b l k p e r m   S U B R O U T I N E  -*-*-*-*-*-*-

    SUBROUTINE permute_blkperm( perm, blk, bs, nc, lperm )

!  Dummy arguments

      INTEGER( ip_ ), INTENT( INOUT ), DIMENSION( * ) :: perm
      INTEGER( ip_ ), INTENT( IN ) :: blk, bs, nc
      INTEGER( ip_ ), INTENT( IN ), DIMENSION( * ) :: lperm

!  Local variables

      INTEGER( ip_ ) :: i, tmp( bs )

      DO i = 1, nc
        tmp( i ) = perm( blk * bs + lperm( i ) + 1 )
      END DO
      DO i = 1, nc
        perm( blk * bs + i ) = tmp( i )
      END DO

!  End of subroutine permute_blkperm

    END SUBROUTINE permute_blkperm

!-*-*-*-*-*-*-*-*-  b k p _ a l l o c   S U B R O U T I N E  -*-*-*-*-*-*-*-*-

    SUBROUTINE bkp_alloc( blk, nr, nc, st )

!------------------ backup / restore ------------------

!  provide storage for an nr by nc block of the backup

!  Dummy arguments

!   blk  (inout) the backup block
!   nr   (in) the number of rows of the block
!   nc   (in) the number of columns of the block
!   st   (out) the allocation status (0 = success)

      TYPE( app_backup_block ), INTENT( INOUT ) :: blk
      INTEGER( ip_ ), INTENT( IN ) :: nr, nc
      INTEGER( ip_ ), INTENT( OUT ) :: st

      st = 0
      IF ( ALLOCATED( blk%v ) ) THEN
        IF ( SIZE( blk%v, 1 ) == nr .AND. SIZE( blk%v, 2 ) == nc ) RETURN
        DEALLOCATE( blk%v )
      END IF
      ALLOCATE( blk%v( nr, nc ), STAT = st )

!  End of subroutine bkp_alloc

    END SUBROUTINE bkp_alloc

!-*-*-*-*-*-*-*-  b k p _ f r e e _ a l l   S U B R O U T I N E  -*-*-*-*-*-*-*-

    SUBROUTINE bkp_free_all( bk )

!  release the storage of every block of the backup

!  Dummy arguments

!   bk  (inout) the blocks of the backup

      TYPE( app_backup_block ), INTENT( INOUT ), DIMENSION( 0 :, 0 : ) :: bk

!  Local variables

      INTEGER( ip_ ) :: iblk, jblk

      DO jblk = 0, UBOUND( bk, 2 )
        DO iblk = 0, UBOUND( bk, 1 )
          IF ( ALLOCATED( bk( iblk, jblk )%v ) )                               &
            DEALLOCATE( bk( iblk, jblk )%v )
        END DO
      END DO

!  End of subroutine bkp_free_all

    END SUBROUTINE bkp_free_all

!-*-*-*-*-*-*-*-  b k p _ c r e a t e   S U B R O U T I N E  -*-*-*-*-*-*-*-*-

    SUBROUTINE bkp_create( iblk, jblk, a, lda, b, bs, m, n )

!  back up block ( iblk, jblk ) of a in b

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: iblk, jblk, lda, bs, m, n
      REAL( rp_ ), INTENT( IN ), DIMENSION( lda, * ) :: a
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( :, : ) :: b

!  Local variables

      INTEGER( ip_ ) :: i, j, nr, nco

      nr = blk_nrow( iblk, m, bs )
      nco = blk_ncol( jblk, n, bs )
      DO j = 1, nco
        DO i = 1, nr
          b( i, j ) = a( iblk * bs + i, jblk * bs + j )
        END DO
      END DO

!  End of subroutine bkp_create

    END SUBROUTINE bkp_create

!-*-*-*-*-*-*-*-*-  b k p _ r p e r m   S U B R O U T I N E  -*-*-*-*-*-*-*-*-*-

    SUBROUTINE bkp_rperm( iblk, jblk, a, lda, b, bs, m, n, lperm, nperm )

!  back up block ( iblk, jblk ) of a in b, applying the row permutation
!  lperm to its first nperm rows, and permute those rows of a likewise

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: iblk, jblk, lda, bs, m, n, nperm
      INTEGER( ip_ ), INTENT( IN ), DIMENSION( * ) :: lperm
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( lda, * ) :: a
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( :, : ) :: b

!  Local variables

      INTEGER( ip_ ) :: i, j, r, nr, nco

      nr = blk_nrow( iblk, m, bs )
      nco = blk_ncol( jblk, n, bs )
      DO j = 1, nco
        DO i = 1, nperm
          r = lperm( i ) + 1
          b( i, j ) = a( iblk * bs + r, jblk * bs + j )
        END DO
        DO i = nperm + 1, nr
          b( i, j ) = a( iblk * bs + i, jblk * bs + j )
        END DO
      END DO
      DO j = 1, nco
        DO i = 1, nperm
          a( iblk * bs + i, jblk * bs + j ) = b( i, j )
        END DO
      END DO

!  End of subroutine bkp_rperm

    END SUBROUTINE bkp_rperm

!-*-*-*-*-*-*-*-*-  b k p _ c p e r m   S U B R O U T I N E  -*-*-*-*-*-*-*-*-*-

    SUBROUTINE bkp_cperm( iblk, jblk, a, lda, b, bs, m, n, lperm )

!  back up block ( iblk, jblk ) of a in b, applying the column permutation
!  lperm, and permute the columns of a likewise

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: iblk, jblk, lda, bs, m, n
      INTEGER( ip_ ), INTENT( IN ), DIMENSION( * ) :: lperm
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( lda, * ) :: a
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( :, : ) :: b

!  Local variables

      INTEGER( ip_ ) :: i, j, c, nr, nco

      nr = blk_nrow( iblk, m, bs )
      nco = blk_ncol( jblk, n, bs )
      DO j = 1, nco
        c = lperm( j ) + 1
        DO i = 1, nr
          b( i, j ) = a( iblk * bs + i, jblk * bs + c )
        END DO
      END DO
      DO j = 1, nco
        DO i = 1, nr
          a( iblk * bs + i, jblk * bs + j ) = b( i, j )
        END DO
      END DO

!  End of subroutine bkp_cperm

    END SUBROUTINE bkp_cperm

!-*-*-*-*-  b k p _ r e s t o r e _ p a r t   S U B R O U T I N E  -*-*-*-*-*-

    SUBROUTINE bkp_restore_part( iblk, jblk, rfrom, cfrom, a, lda, b, bs, m,   &
                                 n )

!  restore rows rfrom: and columns cfrom: (counted from 0) of block
!  ( iblk, jblk ) of a from its backup b

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: iblk, jblk, rfrom, cfrom, lda, bs, m, n
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( lda, * ) :: a
      REAL( rp_ ), INTENT( IN ), DIMENSION( :, : ) :: b

!  Local variables

      INTEGER( ip_ ) :: i, j, nr, nco

      nr = blk_nrow( iblk, m, bs )
      nco = blk_ncol( jblk, n, bs )
      DO j = cfrom, nco - 1
        DO i = rfrom, nr - 1
          a( iblk * bs + i + 1, jblk * bs + j + 1 ) = b( i + 1, j + 1 )
        END DO
      END DO

!  End of subroutine bkp_restore_part

    END SUBROUTINE bkp_restore_part

!-*-*-*-*-*-  b k p _ r e s t o r e _ s y m   S U B R O U T I N E  -*-*-*-*-*-*-

    SUBROUTINE bkp_restore_sym( iblk, jblk, from, a, lda, b, bs, m, n, lperm )

!  restore the failed part of diagonal block ( iblk, jblk ) of a from its
!  backup b, applying the symmetric permutation lperm

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: iblk, jblk, from, lda, bs, m, n
      INTEGER( ip_ ), INTENT( IN ), DIMENSION( * ) :: lperm
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( lda, * ) :: a
      REAL( rp_ ), INTENT( IN ), DIMENSION( :, : ) :: b

!  Local variables

      INTEGER( ip_ ) :: i, j, c, r, nr, nco

      nr = blk_nrow( iblk, m, bs )
      nco = blk_ncol( jblk, n, bs )
      DO j = from, nco - 1
        c = lperm( j + 1 )
        DO i = from, nco - 1
          r = lperm( i + 1 )
          IF ( r > c ) THEN
            a( iblk * bs + i + 1, jblk * bs + j + 1 ) = b( r + 1, c + 1 )
          ELSE
            a( iblk * bs + i + 1, jblk * bs + j + 1 ) = b( c + 1, r + 1 )
          END IF
        END DO
        DO i = nco, nr - 1
          a( iblk * bs + i + 1, jblk * bs + j + 1 ) = b( i + 1, c + 1 )
        END DO
      END DO

!  End of subroutine bkp_restore_sym

    END SUBROUTINE bkp_restore_sym

!-*-*-*-*-*-  r e s t o r e _ i f _ r e q   S U B R O U T I N E  -*-*-*-*-*-*-

    SUBROUTINE restore_if_req( iblk, jblk, elim, a, lda, blk, bs, m, n,        &
                               cnelim, lperm )

!  restore block ( iblk, jblk ) of a from its backup blk if the elimination
!  of block column elim left failed pivots there. The backup of a block in
!  block row or column elim was taken for this elimination step and is not
!  needed afterwards, so it is then released

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: iblk, jblk, elim, lda, bs, m, n
      INTEGER( ip_ ), INTENT( IN ), DIMENSION( 0 : * ) :: cnelim
      INTEGER( ip_ ), INTENT( IN ), DIMENSION( bs, 0 : * ) :: lperm
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( lda, * ) :: a
      TYPE( app_backup_block ), INTENT( INOUT ) :: blk

!  Local variables

      INTEGER( ip_ ) :: rfrom

      IF ( iblk == elim .AND. jblk == elim ) THEN
        IF ( cnelim( iblk ) < blk_ncol( iblk, n, bs ) )                        &
          CALL bkp_restore_sym( iblk, jblk, cnelim( iblk ), a, lda, blk%v,     &
                                bs, m, n, lperm( 1, iblk ) )
      ELSE IF ( iblk == elim ) THEN
        IF ( cnelim( iblk ) < blk_nrow( iblk, m, bs ) )                        &
          CALL bkp_restore_part( iblk, jblk, cnelim( iblk ), cnelim( jblk ),   &
                                 a, lda, blk%v, bs, m, n )
      ELSE IF ( jblk == elim ) THEN
        IF ( cnelim( jblk ) < blk_ncol( jblk, n, bs ) ) THEN
          rfrom = 0
          IF ( iblk <= elim ) rfrom = cnelim( iblk )
          CALL bkp_restore_part( iblk, jblk, rfrom, cnelim( jblk ), a, lda,    &
                                 blk%v, bs, m, n )
        END IF
      END IF
      IF ( iblk == elim .OR. jblk == elim ) THEN
        IF ( ALLOCATED( blk%v ) ) DEALLOCATE( blk%v )
      END IF

!  End of subroutine restore_if_req

    END SUBROUTINE restore_if_req

!-*-*-*-*-*-*-*-*-*-*-  a p p l y _ T   F U N C T I O N  -*-*-*-*-*-*-*-*-*-*-*-

    INTEGER( ip_ ) FUNCTION apply_T( blk, jblk, a, lda, d, cdoff, cnelim, m,   &
                                     n, bs, small, u ) RESULT( res )

!------------------ apply_pivot_app (T / N) ------------------

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: blk, jblk, lda, m, n, bs
      INTEGER( ip_ ), INTENT( IN ), DIMENSION( 0 : * ) :: cdoff, cnelim
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( lda, * ) :: a
      REAL( rp_ ), INTENT( IN ), DIMENSION( * ) :: d
      REAL( rp_ ), INTENT( IN ) :: small, u

!  Local variables

      INTEGER( ip_ ) :: nc

      nc = blk_ncol( jblk, n, bs )

!  ApplyT: diag = block(blk,blk), aval = block(blk,jblk)

      CALL app_apply_pivot( .TRUE., cnelim( blk ), nc, cnelim( jblk ),         &
                            a( blk * bs + 1, blk * bs + 1 ), lda,              &
                            d( cdoff( blk ) + 1 ), small,                      &
                            a( blk * bs + 1, jblk * bs + 1 ), lda )
      res = app_check_threshold( .TRUE., 0_ip_, cnelim( blk ), cnelim( jblk ), &
                                 nc, u, a( blk * bs + 1, jblk * bs + 1 ), lda )

!  End of function apply_T

    END FUNCTION apply_T

!-*-*-*-*-*-*-*-*-*-*-  a p p l y _ N   F U N C T I O N  -*-*-*-*-*-*-*-*-*-*-*-

    INTEGER( ip_ ) FUNCTION apply_N( iblk, blk, a, lda, d, cdoff, cnelim, m,   &
                                     n, bs, small, u ) RESULT( res )

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: iblk, blk, lda, m, n, bs
      INTEGER( ip_ ), INTENT( IN ), DIMENSION( 0 : * ) :: cdoff, cnelim
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( lda, * ) :: a
      REAL( rp_ ), INTENT( IN ), DIMENSION( * ) :: d
      REAL( rp_ ), INTENT( IN ) :: small, u

!  Local variables

      INTEGER( ip_ ) :: nr

      nr = blk_nrow( iblk, m, bs )

!  ApplyN: diag = block(blk,blk), aval = block(iblk,blk)

      CALL app_apply_pivot( .FALSE., nr, cnelim( blk ), 0_ip_,                 &
                            a( blk * bs + 1, blk * bs + 1 ), lda,              &
                            d( cdoff( blk ) + 1 ), small,                      &
                            a( iblk * bs + 1, blk * bs + 1 ), lda )
      res = app_check_threshold( .FALSE., 0_ip_, nr, 0_ip_, cnelim( blk ), u,  &
                                 a( iblk * bs + 1, blk * bs + 1 ), lda )

!  End of function apply_N

    END FUNCTION apply_N

!-*-*-*-*-*-*-  u p d a t e _ r i g h t   S U B R O U T I N E  -*-*-*-*-*-*-*-

    SUBROUTINE update_right( iblk, jblk, blk, a, lda, d, cdoff, cnelim, m, n,  &
                             bs )

!------------------ update (right / left) ------------------

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: iblk, jblk, blk, lda, m, n, bs
      INTEGER( ip_ ), INTENT( IN ), DIMENSION( 0 : * ) :: cdoff, cnelim
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( lda, * ) :: a
      REAL( rp_ ), INTENT( IN ), DIMENSION( * ) :: d

!  Local variables

      INTEGER( ip_ ) :: rfrom, cfrom, nr, nco, ke, ldld
      REAL( rp_ ), ALLOCATABLE :: ld( :, : )

!  external procedures

      EXTERNAL :: DGEMM

      ke = cnelim( blk )
      IF ( ke == 0 ) RETURN
      nr = blk_nrow( iblk, m, bs )
      nco = blk_ncol( jblk, n, bs )
      rfrom = 0
      IF ( iblk <= blk ) rfrom = cnelim( iblk )
      cfrom = 0
      IF ( jblk <= blk ) cfrom = cnelim( jblk )
      IF ( nr - rfrom <= 0 .OR. nco - cfrom <= 0 ) RETURN
      ldld = nr
      ALLOCATE( ld( MAX( nr, 1 ), MAX( ke, 1 ) ) )

!  isrc = (iblk,blk) rows [rfrom,nr); calcLD OP_N

      CALL SLBLT_calc_ld( .FALSE., nr - rfrom, ke,                             &
                          a( iblk * bs + rfrom + 1, blk * bs + 1 ), lda,       &
                          d( cdoff( blk ) + 1 ), ld( rfrom + 1, 1 ), ldld )

!  jsrc = (jblk,blk) rows [cfrom,nco)

      CALL DGEMM( 'N', 'T', nr - rfrom, nco - cfrom, ke, -one,                 &
                  ld( rfrom + 1, 1 ), ldld,                                    &
                  a( jblk * bs + cfrom + 1, blk * bs + 1 ), lda, one,          &
                  a( iblk * bs + rfrom + 1, jblk * bs + cfrom + 1 ), lda )
      DEALLOCATE( ld )

!  End of subroutine update_right

    END SUBROUTINE update_right

!-*-*-*-*-*-*-*-  u p d a t e _ l e f t   S U B R O U T I N E  -*-*-*-*-*-*-*-*-

    SUBROUTINE update_left( iblk, jblk, blk, a, lda, d, cdoff, cnelim, m, n,   &
                            bs )

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: iblk, jblk, blk, lda, m, n, bs
      INTEGER( ip_ ), INTENT( IN ), DIMENSION( 0 : * ) :: cdoff, cnelim
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( lda, * ) :: a
      REAL( rp_ ), INTENT( IN ), DIMENSION( * ) :: d

!  Local variables

      INTEGER( ip_ ) :: rfrom, cfrom, nr, nco, ke, ldld, isrc_r, isrc_c
      REAL( rp_ ), ALLOCATABLE :: ld( :, : )

!  external procedures

      EXTERNAL :: DGEMM

      ke = cnelim( blk )
      IF ( ke == 0 ) RETURN
      nr = blk_nrow( iblk, m, bs )
      nco = blk_ncol( jblk, n, bs )
      rfrom = 0
      IF ( iblk <= blk ) rfrom = cnelim( iblk )
      cfrom = 0
      IF ( jblk <= blk ) cfrom = cnelim( jblk )
      IF ( nr - rfrom <= 0 .OR. nco - cfrom <= 0 ) RETURN
      ldld = nr
      ALLOCATE( ld( MAX( nr, 1 ), MAX( ke, 1 ) ) )
      IF ( blk <= iblk ) THEN
        isrc_r = iblk
        isrc_c = blk

!  isrc.j_ == elim_col -> calcLD OP_N, isrc.aval_[rfrom] (row offset)

        CALL SLBLT_calc_ld( .FALSE., nr - rfrom, ke,                           &
                            a( isrc_r * bs + rfrom + 1, isrc_c * bs + 1 ),     &
                            lda, d( cdoff( blk ) + 1 ), ld( rfrom + 1, 1 ),    &
                            ldld )
      ELSE
        isrc_r = blk
        isrc_c = iblk

!  isrc.j_ != elim_col -> calcLD OP_T, isrc.aval_[rfrom*lda] (col offset)

        CALL SLBLT_calc_ld( .TRUE., nr - rfrom, ke,                            &
                            a( isrc_r * bs + 1, isrc_c * bs + rfrom + 1 ),     &
                            lda, d( cdoff( blk ) + 1 ), ld( rfrom + 1, 1 ),    &
                            ldld )
      END IF

!  jsrc = (blk,jblk), col offset cfrom

      CALL DGEMM( 'N', 'N', nr - rfrom, nco - cfrom, ke, -one,                 &
                  ld( rfrom + 1, 1 ), ldld,                                    &
                  a( blk * bs + 1, jblk * bs + cfrom + 1 ), lda, one,          &
                  a( iblk * bs + rfrom + 1, jblk * bs + cfrom + 1 ), lda )
      DEALLOCATE( ld )

!  End of subroutine update_left

    END SUBROUTINE update_left

!-*-*-*-*-*-*-*-*-  m o v e _ b a c k   S U B R O U T I N E  -*-*-*-*-*-*-*-*-*-

    SUBROUTINE move_back( nc, nelim, perm, elim_perm, failed_perm )

!------------------ compaction: move_back / copy_failed / move_up ------

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: nc, nelim
      INTEGER( ip_ ), INTENT( IN ), DIMENSION( * ) :: perm
      INTEGER( ip_ ), INTENT( INOUT ), DIMENSION( * ) :: elim_perm, failed_perm

!  Local variables

      INTEGER( ip_ ) :: i

!  perm and elim_perm may overlap (elim_perm points earlier into same array)

      DO i = 1, nelim
        elim_perm( i ) = perm( i )
      END DO
      DO i = nelim + 1, nc
        failed_perm( i - nelim ) = perm( i )
      END DO

!  End of subroutine move_back

    END SUBROUTINE move_back

!-*-*-*-*-  c o p y _ f a i l e d _ d i a g   S U B R O U T I N E  -*-*-*-*-*-

    SUBROUTINE copy_failed_diag( iblk, jblk, mib, njb, inelim, jnelim, a, lda, &
                                 fdiag, ldc, num_elim, nfail, jins, ifl, iins, &
                                 jf, bs )

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: iblk, jblk, mib, njb, inelim, jnelim, lda
      INTEGER( ip_ ), INTENT( IN ) :: ldc, num_elim, nfail, jins, ifl, iins,   &
                                      jf, bs
      REAL( rp_ ), INTENT( IN ), DIMENSION( lda, * ) :: a
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( ldc, * ) :: fdiag

!  Local variables

      INTEGER( ip_ ) :: i, j, iout, jout, r0, c0

      r0 = iblk * bs
      c0 = jblk * bs

!  rows: failed rows (i>=inelim), elim cols (j<jnelim) ->
!  rout @ (jins col, ifl row)

      DO j = 0, jnelim - 1
        iout = 0
        DO i = inelim, mib - 1
          fdiag( ifl + iout + 1, jins + j + 1 ) = a( r0 + i + 1, c0 + j + 1 )
          iout = iout + 1
        END DO
      END DO

!  cols^T (only if off-diagonal block): elim rows (i<inelim),
!  failed cols (j>=jnelim)

      IF ( iblk /= jblk ) THEN
        jout = 0
        DO j = jnelim, njb - 1
          DO i = 0, inelim - 1
            fdiag( jf + jout + 1, iins + i + 1 ) = a( r0 + i + 1, c0 + j + 1 )
          END DO
          jout = jout + 1
        END DO
      END IF

!  failed x failed intersection -> dout @ (num_elim+jf col, ifl row)

      jout = 0
      DO j = jnelim, njb - 1
        iout = 0
        DO i = inelim, mib - 1
          fdiag( ifl + iout + 1, num_elim + jf + jout + 1 ) = a( r0 + i + 1,   &
              c0 + j + 1 )
          iout = iout + 1
        END DO
        jout = jout + 1
      END DO

!  End of subroutine copy_failed_diag

    END SUBROUTINE copy_failed_diag

!-*-*-*-*-  c o p y _ f a i l e d _ r e c t   S U B R O U T I N E  -*-*-*-*-*-

    SUBROUTINE copy_failed_rect( jblk, jnelim, njb, a, lda, frect, ldr, jf, n, &
                                 m, bs )

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: jblk, jnelim, njb, lda, ldr, jf, n, m, bs
      REAL( rp_ ), INTENT( IN ), DIMENSION( lda, * ) :: a
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( ldr, * ) :: frect

!  Local variables

      INTEGER( ip_ ) :: j, i, jout, c0

      c0 = jblk * bs
      jout = 0
      DO j = jnelim, njb - 1
        DO i = 0, m - n - 1
          frect( i + 1, jf + jout + 1 ) = a( n + i + 1, c0 + j + 1 )
        END DO
        jout = jout + 1
      END DO

!  End of subroutine copy_failed_rect

    END SUBROUTINE copy_failed_rect

!-*-*-*-*-*-*-  m o v e _ u p _ d i a g   S U B R O U T I N E  -*-*-*-*-*-*-*-

    SUBROUTINE move_up_diag( iblk, jblk, inelim, jnelim, a, lda, iins, jins,   &
                             bs )

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: iblk, jblk, inelim, jnelim, lda, iins,   &
                                      jins, bs
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( lda, * ) :: a

!  Local variables

      INTEGER( ip_ ) :: i, j, r0, c0

      r0 = iblk * bs
      c0 = jblk * bs
      IF ( iins == r0 .AND. jins == c0 ) RETURN
      DO j = 0, jnelim - 1
        DO i = 0, inelim - 1
          a( iins + i + 1, jins + j + 1 ) = a( r0 + i + 1, c0 + j + 1 )
        END DO
      END DO

!  End of subroutine move_up_diag

    END SUBROUTINE move_up_diag

!-*-*-*-*-  m o v e _ u p _ r e c t _ a l l   S U B R O U T I N E  -*-*-*-*-*-

    SUBROUTINE move_up_rect_all( jblk, jnelim, a, lda, jins, n, m, bs )

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: jblk, jnelim, lda, jins, n, m, bs
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( lda, * ) :: a

!  Local variables

      INTEGER( ip_ ) :: i, j, c0

      c0 = jblk * bs
      IF ( jins == c0 ) RETURN
      DO j = 0, jnelim - 1
        DO i = n, m - 1
          a( i + 1, jins + j + 1 ) = a( i + 1, c0 + j + 1 )
        END DO
      END DO

!  End of subroutine move_up_rect_all

    END SUBROUTINE move_up_rect_all

!====================== unpivoted (aggressive) path ====================

!-*-*-*-*-*-*-*-  a p p l y _ r p e r m   S U B R O U T I N E  -*-*-*-*-*-*-*-*-

    SUBROUTINE apply_rperm( iblk, jblk, a, lda, bs, m, n, lperm )

!  Apply the diagonal block's row permutation lperm to the first ncol(iblk)
!  rows of block (iblk,jblk), no backup (used in the optimistic unpivoted pass)

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: iblk, jblk, lda, bs, m, n
      INTEGER( ip_ ), INTENT( IN ), DIMENSION( * ) :: lperm
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( lda, * ) :: a

!  Local variables

      INTEGER( ip_ ) :: j, i, r, nco, np
      REAL( rp_ ), ALLOCATABLE :: lw( :, : )

      nco = blk_ncol( jblk, n, bs )
      np = blk_ncol( iblk, n, bs )
      ALLOCATE( lw( MAX( np, 1 ), MAX( nco, 1 ) ) )
      DO j = 1, nco
        DO i = 1, np
          r = lperm( i ) + 1
          lw( i, j ) = a( iblk * bs + r, jblk * bs + j )
        END DO
      END DO
      DO j = 1, nco
        DO i = 1, np
          a( iblk * bs + i, jblk * bs + j ) = lw( i, j )
        END DO
      END DO
      DEALLOCATE( lw )

!  End of subroutine apply_rperm

    END SUBROUTINE apply_rperm

!-*-*-*-*-*-*-*-  a p p l y _ c p e r m   S U B R O U T I N E  -*-*-*-*-*-*-*-*-

    SUBROUTINE apply_cperm( iblk, jblk, a, lda, bs, m, n, lperm )

!  Apply the diagonal block's column permutation lperm to block (iblk,jblk).

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: iblk, jblk, lda, bs, m, n
      INTEGER( ip_ ), INTENT( IN ), DIMENSION( * ) :: lperm
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( lda, * ) :: a

!  Local variables

      INTEGER( ip_ ) :: j, i, c, nco, nr
      REAL( rp_ ), ALLOCATABLE :: lw( :, : )

      nco = blk_ncol( jblk, n, bs )
      nr = blk_nrow( iblk, m, bs )
      ALLOCATE( lw( MAX( nr, 1 ), MAX( nco, 1 ) ) )
      DO j = 1, nco
        c = lperm( j ) + 1
        DO i = 1, nr
          lw( i, j ) = a( iblk * bs + i, jblk * bs + c )
        END DO
      END DO
      DO j = 1, nco
        DO i = 1, nr
          a( iblk * bs + i, jblk * bs + j ) = lw( i, j )
        END DO
      END DO
      DEALLOCATE( lw )

!  End of subroutine apply_cperm

    END SUBROUTINE apply_cperm

!-*-*-*-*-*-  a p p l y _ i n v _ r p e r m   S U B R O U T I N E  -*-*-*-*-*-*-

    SUBROUTINE apply_inv_rperm( iblk, jblk, a, lda, bs, m, n, lperm )

!  Inverse of apply_rperm (undo a failed row permutation on recovery).

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: iblk, jblk, lda, bs, m, n
      INTEGER( ip_ ), INTENT( IN ), DIMENSION( * ) :: lperm
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( lda, * ) :: a

!  Local variables

      INTEGER( ip_ ) :: j, i, r, nco, np
      REAL( rp_ ), ALLOCATABLE :: lw( :, : )

      nco = blk_ncol( jblk, n, bs )
      np = blk_ncol( iblk, n, bs )
      ALLOCATE( lw( MAX( np, 1 ), MAX( nco, 1 ) ) )
      DO j = 1, nco
        DO i = 1, np
          r = lperm( i ) + 1
          lw( r, j ) = a( iblk * bs + i, jblk * bs + j )
        END DO
      END DO
      DO j = 1, nco
        DO i = 1, np
          a( iblk * bs + i, jblk * bs + j ) = lw( i, j )
        END DO
      END DO
      DEALLOCATE( lw )

!  End of subroutine apply_inv_rperm

    END SUBROUTINE apply_inv_rperm

!-*-*-*-*-*-*-*-  c a l c _ n e l i m _ u p   F U N C T I O N  -*-*-*-*-*-*-*-*-

    INTEGER( ip_ ) FUNCTION calc_nelim_up( m, bs, mblk, nblk, cnpass,          &
                                           cnelim ) RESULT( res )

!  Number of columns in the accepted leading prefix of fully-passed block cols.

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: m, bs, mblk, nblk
      INTEGER( ip_ ), INTENT( IN ), DIMENSION( 0 : * ) :: cnpass, cnelim

!  Local variables

      INTEGER( ip_ ) :: j

      res = 0
      DO j = 0, nblk - 1
        IF ( cnpass( j ) == mblk - j ) THEN
          res = res + cnelim( j )
        ELSE
          EXIT
        END IF
      END DO

!  End of function calc_nelim_up

    END FUNCTION calc_nelim_up

!-*-*-*-*-*-*-  r u n _ u n p i v o t e d   S U B R O U T I N E  -*-*-*-*-*-*-*-

    RECURSIVE SUBROUTINE run_unpivoted( m, n, perm, a, lda, d, u, small,       &
                                        action, bs, inner, aggr, mblk, nblk,   &
                                        cnelim, cnpass, cfirst, cdoff, lperm,  &
                                        up2d, lut, num_elim, flag )

!  Optimistic unpivoted factorization (port of run_elim_unpivoted_notasks):
!  assume every pivot passes; abort at the first block column that does not
!  fully eliminate or whose below-block fails the a-posteriori test. Records
!  per-block progress in up2d for restore(). Serial. A full backup of a into
!  the backup bk must be taken by the caller beforehand.

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: m, n, lda, bs, inner, mblk, nblk
      INTEGER( ip_ ), INTENT( INOUT ), DIMENSION( * ) :: perm
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( lda, * ) :: a
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( * ) :: d
      REAL( rp_ ), INTENT( IN ) :: u, small
      LOGICAL, INTENT( IN ) :: action, aggr, lut
      INTEGER( ip_ ), INTENT( INOUT ), DIMENSION( 0 : * ) :: cnelim, cnpass,   &
          cdoff
      LOGICAL, INTENT( INOUT ), DIMENSION( 0 : * ) :: cfirst
      INTEGER( ip_ ), INTENT( INOUT ), DIMENSION( bs, 0 : * ) :: lperm
      INTEGER( ip_ ), INTENT( INOUT ),                                         &
          DIMENSION( 0 : mblk - 1, 0 : nblk - 1 ) :: up2d
      INTEGER( ip_ ), INTENT( OUT ) :: num_elim, flag

!  Local variables

      INTEGER( ip_ ) :: blk, jblk, iblk, next_elim, i
      INTEGER( ip_ ) :: tnc, tnr, tdoff, tnelim, tbp, tlflag
      LOGICAL :: aborted, la
      REAL( rp_ ) :: adum( 1, 1 )
      REAL( rp_ ), ALLOCATABLE :: tldw( :, : )

!  Task-parallel optimistic unpivoted pass (port of run_elim_unpivoted). The
!  full backup lives in bk (taken by the caller), so tasks never back up.
!  Dependencies are purely on the a-blocks (no adjust / no perm token); each
!  task records its progress in up2d and bails out if another task has
!  already signalled abort. With lut=.false. (or no OpenMP) every task is
!  undeferred and this runs in the exact serial order of
!  run_elim_unpivoted_notasks.

      flag = 0
      next_elim = 0
      aborted = .FALSE.
      !$omp taskgroup
      DO blk = 0, nblk - 1

!  --- factor diagonal block ---

        !$omp task if ( lut ) default( shared ) firstprivate( blk )            &
        !$omp   private( tnc, tnr, tdoff, tnelim, tldw, tlflag, i, la )        &
        !$omp   depend( inout : a( blk * bs + 1, blk * bs + 1 ) )
        !$omp atomic read
        la = aborted
        IF ( .NOT. la ) THEN
          tnc = blk_ncol( blk, n, bs )
          tnr = blk_nrow( blk, m, bs )
          tdoff = 2 * next_elim
          cdoff( blk ) = tdoff
          DO i = 1, tnc
            lperm( i, blk ) = i - 1
          END DO
          up2d( blk, blk ) = blk
          tlflag = 0
          IF ( bs > inner ) THEN
            tnelim = SLBLT_ldlt_app_factor( tnr, tnc, lperm( 1, blk ),         &
                                            a( blk * bs + 1, blk * bs + 1 ),   &
                                            lda, d( tdoff + 1 ), u, small,     &
                                            action, inner, tlflag, .FALSE.,    &
                                            aggr )
            IF ( tlflag == 0 )                                                 &
              CALL permute_blkperm( perm, blk, bs, tnc, lperm( 1, blk ) )
          ELSE IF ( tnc < bs ) THEN
            ALLOCATE( tldw( tnr + 2, 2 ) )
            tnelim = SLBLT_ldlt_tpp_factor( tnr, tnc, lperm( 1, blk ),         &
                                            a( blk * bs + 1, blk * bs + 1 ),   &
                                            lda, d( tdoff + 1 ), tldw,         &
                                            tnr + 2, action, u, small, 0_ip_,  &
                                            adum, 1_ip_, tlflag )
            DEALLOCATE( tldw )
            IF ( tlflag == 0 )                                                 &
              CALL permute_blkperm( perm, blk, bs, tnc, lperm( 1, blk ) )
          ELSE
            ALLOCATE( tldw( bs, bs ) )
            CALL SLBLT_block_ldlt( 0_ip_, perm( blk * bs + 1 ),                &
                                   a( blk * bs + 1, blk * bs + 1 ), lda,       &
                                   d( tdoff + 1 ), tldw, action, u, small,     &
                                   lperm( 1, blk ), bs, tlflag )
            DEALLOCATE( tldw )
            tnelim = bs
          END IF
          IF ( tlflag /= 0 ) THEN

!  keep OOM(2) vs abort(1)

            flag = MERGE( flag_oom, flag_singular, tlflag == flag_oom )
            !$omp atomic write
            aborted = .TRUE.
          ELSE
            cnelim( blk ) = tnelim
            IF ( tnelim < tnc ) THEN
              cnpass( blk ) = 0 ! diagonal not fully eliminated
              !$omp atomic write
              aborted = .TRUE.
            ELSE
              cfirst( blk ) = ( blk == 0 )
              cnpass( blk ) = 1 ! init_passed(1): diagonal passed
              next_elim = next_elim + tnelim
            END IF
          END IF
        END IF
        !$omp end task

!  --- apply row perm to eliminated ROW blocks (jblk<blk) ---

        DO jblk = 0, blk - 1
          !$omp task if ( lut ) default( shared ) firstprivate( blk, jblk )    &
          !$omp   private( la ) depend( in : a( blk * bs + 1, blk * bs + 1 ) ) &
          !$omp   depend( inout : a( blk * bs + 1, jblk * bs + 1 ) )
          !$omp atomic read
          la = aborted
          IF ( .NOT. la ) THEN
            up2d( blk, jblk ) = blk
            CALL apply_rperm( blk, jblk, a, lda, bs, m, n, lperm( 1, blk ) )
          END IF
          !$omp end task
        END DO

!  --- apply col perm + pivot to below blocks (iblk>blk), test threshold --

        DO iblk = blk + 1, mblk - 1
          !$omp task if ( lut ) default( shared ) firstprivate( blk, iblk )    &
          !$omp   private( tbp, la ) depend( in : a( blk * bs + 1,             &
          !$omp   blk * bs + 1 ) ) depend( inout : a( iblk * bs + 1,           &
          !$omp   blk * bs + 1 ) )
          !$omp atomic read
          la = aborted
          IF ( .NOT. la ) THEN
            up2d( iblk, blk ) = blk
            CALL apply_cperm( iblk, blk, a, lda, bs, m, n, lperm( 1, blk ) )
            tbp = apply_N( iblk, blk, a, lda, d, cdoff, cnelim, m, n, bs,      &
                           small, u )
!  test_fail -> column not fully passed
            IF ( tbp < cnelim( blk ) ) THEN
              !$omp atomic write
              aborted = .TRUE.
            ELSE
              !$omp atomic update
              cnpass( blk ) = cnpass( blk ) + 1
            END IF
          END IF
          !$omp end task
        END DO

!  --- update trailing columns [blk+1, nblk) (optimistic, no restore) ---

        DO jblk = blk + 1, nblk - 1
          DO iblk = jblk, mblk - 1
            !$omp task if ( lut ) default( shared )                            &
            !$omp   firstprivate( blk, jblk, iblk ) private( la )              &
            !$omp   depend( inout : a( iblk * bs + 1, jblk * bs + 1 ) )        &
            !$omp   depend( in : a( iblk * bs + 1, blk * bs + 1 ) )            &
            !$omp   depend( in : a( jblk * bs + 1, blk * bs + 1 ) )
            !$omp atomic read
            la = aborted
            IF ( .NOT. la ) THEN
              up2d( iblk, jblk ) = blk
              CALL update_right( iblk, jblk, blk, a, lda, d, cdoff, cnelim, m, &
                                 n, bs )
            END IF
            !$omp end task
          END DO
        END DO
      END DO
      !$omp end taskgroup
      IF ( flag /= 0 ) THEN
        num_elim = -1
      ELSE
        num_elim = calc_nelim_up( m, bs, mblk, nblk, cnpass, cnelim )
      END IF

!  End of subroutine run_unpivoted

    END SUBROUTINE run_unpivoted

!-*-*-*-*-*-*-  r e s t o r e _ u n p i v   S U B R O U T I N E  -*-*-*-*-*-*-*-

    SUBROUTINE restore_unpiv( nelim_blk, m, n, perm, a, lda, d, bs, mblk,      &
                              nblk, cnelim, cdoff, lperm, bk, up2d,            &
                              old_perm )

!  Roll back the matrix after a failed optimistic pass to a state consistent
!  with nelim_blk accepted block columns, ready for the careful pivoted pass to
!  resume from block nelim_blk (port of restore(), serial).

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: nelim_blk, m, n, lda, bs, mblk, nblk
      INTEGER( ip_ ), INTENT( INOUT ), DIMENSION( * ) :: perm
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( lda, * ) :: a
      REAL( rp_ ), INTENT( IN ), DIMENSION( * ) :: d
      TYPE( app_backup_block ), INTENT( IN ),                                  &
          DIMENSION( 0 : mblk - 1, 0 : nblk - 1 ) :: bk
      INTEGER( ip_ ), INTENT( IN ), DIMENSION( 0 : * ) :: cnelim, cdoff
      INTEGER( ip_ ), INTENT( IN ), DIMENSION( bs, 0 : * ) :: lperm
      INTEGER( ip_ ), INTENT( IN ),                                            &
          DIMENSION( 0 : mblk - 1, 0 : nblk - 1 ) :: up2d
      INTEGER( ip_ ), INTENT( IN ), DIMENSION( * ) :: old_perm

!  Local variables

      INTEGER( ip_ ) :: i, jblk, iblk, kblk, progress

!  1. restore permutation of the failed part

      DO i = nelim_blk * bs, n - 1
        perm( i + 1 ) = old_perm( i + 1 )
      END DO

!  2. undo failed row perms in accepted columns

      DO jblk = 0, nelim_blk - 1
        DO iblk = nelim_blk, nblk - 1
          IF ( up2d( iblk, jblk ) >= nelim_blk )                               &
            CALL apply_inv_rperm( iblk, jblk, a, lda, bs, m, n,                &
                                  lperm( 1, iblk ) )
        END DO
      END DO

!  3. failed columns: full reset of over-updated blocks + apply missing
!  updates

      DO jblk = nelim_blk, nblk - 1
        DO iblk = jblk, mblk - 1
          progress = up2d( iblk, jblk )
          IF ( progress >= nelim_blk ) THEN
            CALL bkp_restore_part( iblk, jblk, 0_ip_, 0_ip_, a, lda,           &
                                   bk( iblk, jblk )%v, bs, m, n )
            progress = -1
          END IF
          DO kblk = progress + 1, nelim_blk - 1
            CALL update_right( iblk, jblk, kblk, a, lda, d, cdoff, cnelim, m,  &
                               n, bs )
          END DO
        END DO
      END DO

!  End of subroutine restore_unpiv

    END SUBROUTINE restore_unpiv

!-*-*-*-*-*-*-  SLBLT_factor_node_indef   S U B R O U T I N E  -*-*-*-*-*-*-*-

    SUBROUTINE SLBLT_factor_node_indef( nrow, ncol, ndelay_in, a, lda, d,      &
                                        perm, contrib, ldcontrib, action, u,   &
                                        small, nb, posdef, nelim, ndelay_out,  &
                                        failed_tpp, nfirst, nsecond, alloc_err,&
                                        panel_width )

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: nrow, ncol, ndelay_in, lda, ldcontrib, nb
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( lda, * ) :: a
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( * ) :: d
      INTEGER( ip_ ), INTENT( INOUT ), DIMENSION( * ) :: perm
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( * ) :: contrib
      LOGICAL, INTENT( IN ) :: action, posdef
      REAL( rp_ ), INTENT( IN ) :: u, small
      INTEGER( ip_ ), INTENT( OUT ) :: nelim, ndelay_out
      LOGICAL, INTENT( IN ), OPTIONAL :: failed_tpp

!  columns not eliminated by the 1st (APP)/2nd (TPP finish) pass, for stats

      INTEGER( ip_ ), INTENT( OUT ), OPTIONAL :: nfirst, nsecond
      LOGICAL, INTENT( OUT ), OPTIONAL :: alloc_err ! .true. on OOM

!  the panel width of the threshold partial pivoting (see control%panel_width)

      INTEGER( ip_ ), INTENT( IN ), OPTIONAL :: panel_width

!  Local variables

      INTEGER( ip_ ) :: m, n, flag, nbe, nelim2, ldld, nelim_app, st, pw
      LOGICAL :: ftpp, lfin
      REAL( rp_ ), ALLOCATABLE :: ldblk( :, : ), ldw( :, : )

!  external procedures

      EXTERNAL :: DGEMM

      m = nrow + ndelay_in
      n = ncol + ndelay_in
      IF ( PRESENT( nfirst ) ) nfirst = 0
      IF ( PRESENT( nsecond ) ) nsecond = 0
      IF ( PRESENT( alloc_err ) ) alloc_err = .FALSE.
      IF ( posdef ) THEN

!  Cholesky path (no pivoting, no delays); ndelay_in is always 0 here

        CALL chol_factor_node( m, n, a, lda, d, contrib, ldcontrib, nb, flag )
        IF ( flag == -2 ) THEN ! out of memory in the Cholesky contrib
          IF ( PRESENT( alloc_err ) ) alloc_err = .TRUE.
          nelim = -1
        ELSE IF ( flag < 0 ) THEN
          nelim = -1 ! not positive definite (DPOTRF failed)
        ELSE
          nelim = n
        END IF
        ndelay_out = 0
        RETURN
      END IF

!  failed_pivot_method: TPP (default) retries failed columns with ldlt_tpp

      ftpp = .TRUE.
      IF ( PRESENT( failed_tpp ) ) ftpp = failed_tpp
      pw = 1
      IF ( PRESENT( panel_width ) ) pw = panel_width
      nbe = nb
      IF ( nbe == 0 ) THEN

!  TPP method (sentinel nb=0): single unblocked ldlt_tpp panel

        nelim = SLBLT_ldlt_blocked_factor( m, n, perm, a, lda, d, u, small,    &
                                           action, n, flag, panel_width = pw )
      ELSE IF ( nbe > 0 ) THEN

!  APP_BLOCK: a-posteriori pivoted, outer block nbe (= block_size),
!  inner block 32 via recursion, wide BLAS-3 updates.

        nelim = SLBLT_ldlt_app_factor( m, n, perm, a, lda, d, u, small,        &
                                       action, nbe, flag )
      ELSE

!  APP_AGGRESSIVE (nb<0): optimistic unpivoted-first at |nb|, falling
!  back to the pivoted pass on any a-posteriori failure.

        nelim = SLBLT_ldlt_app_factor( m, n, perm, a, lda, d, u, small,        &
                                       action, -nbe, flag, aggressive = .TRUE. )
      END IF
      IF ( flag == flag_oom ) THEN ! out of memory inside SLBLT_ldlt_app_factor
        IF ( PRESENT( alloc_err ) ) alloc_err = .TRUE.
        nelim = -1
        ndelay_out = 0
        RETURN
      END IF
!  singular pivot, action=.FALSE., abort
      IF ( nelim < 0 .OR. flag < 0 ) THEN

!  caller maps nelim<0 to ERROR_SINGULAR

        nelim = -1
        ndelay_out = 0
        RETURN
      END IF

!  Finish off any APP-failed columns with TPP (port of the
!  failed_pivot_method branch in cpu/factor.hxx): always at a root
!  (m==n, no parent to delay to), and at every node when
!  failed_pivot_method = TPP (the default). This reduces the number
!  of delayed pivots and avoids spurious singularity.

      nelim_app = nelim ! nelim after the first (APP) pass
      lfin = .FALSE.
      IF ( nbe /= 0 .AND. nelim < n .AND. ( m == n .OR. ftpp ) ) THEN
        ldld = m - nelim + 2
        ALLOCATE( ldw( ldld, 2 ), STAT = st )
        IF ( st /= 0 ) THEN
          IF ( PRESENT( alloc_err ) ) alloc_err = .TRUE.
          nelim = -1
          ndelay_out = 0
          RETURN
        END IF
        nelim2 = SLBLT_ldlt_tpp_factor( m - nelim, n - nelim,                  &
                                        perm( nelim + 1 ),                     &
                                        a( nelim + 1, nelim + 1 ), lda,        &
                                        d( 2 * nelim + 1 ), ldw, ldld, action, &
                                        u, small, nelim, a( nelim + 1, 1 ),    &
                                        lda, flag, panel_width = pw )
        DEALLOCATE( ldw )
        IF ( flag < 0 ) THEN ! singular during TPP finish, action=.FALSE.
          nelim = -1
          ndelay_out = 0
          RETURN
        END IF
        nelim = nelim + nelim2
        lfin = .TRUE.
      END IF

!  not_first_pass / not_second_pass (as in cpu/factor.hxx): for TPP the tpp
!  IS the first pass; for APP the first pass is the a-posteriori one and
!  the (optional) TPP finish is the second.

      IF ( PRESENT( nfirst ) ) THEN
        IF ( nbe == 0 ) THEN
          nfirst = n - nelim
        ELSE
          nfirst = n - nelim_app
        END IF
      END IF
      IF ( PRESENT( nsecond ) ) THEN
        IF ( nbe /= 0 .AND. lfin ) nsecond = n - nelim
      END IF
      IF ( m - n > 0 .AND. nelim > 0 ) THEN
        ALLOCATE( ldblk( m - n, nelim ), STAT = st )
        IF ( st /= 0 ) THEN
          IF ( PRESENT( alloc_err ) ) alloc_err = .TRUE.
          nelim = -1
          ndelay_out = 0
          RETURN
        END IF
        CALL SLBLT_calc_ld( .FALSE., m - n, nelim, a( n + 1, 1 ), lda, d,      &
                            ldblk, m - n )
        CALL SLBLT_form_contrib( m - n, nelim, a( n + 1, 1 ), lda, ldblk,      &
                                 m - n, contrib, nb )
        DEALLOCATE( ldblk )
      END IF
      ndelay_out = n - nelim

!  End of subroutine SLBLT_factor_node_indef

    END SUBROUTINE SLBLT_factor_node_indef

!-*-*-*-*-  c h o l _ f a c t o r _ n o d e   S U B R O U T I N E  -*-*-*-*-*-

    SUBROUTINE chol_factor_node( m, n, a, lda, d, contrib, ldcontrib, nb,    &
                                 flag )

!  Cholesky (LL^T) node factor for positive-definite fronts, stored in the
!  same unit-L + D^-1 layout as the indef path (L_chol column j divided by
!  its diagonal, D_j = diag_j^2) so the assembly, solves and enquire are
!  reused unchanged. No pivoting / no delays. flag<0 if the block is not SPD

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: m, n, lda, ldcontrib, nb
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( lda, * ) :: a
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( * ) :: d
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( * ) :: contrib
      INTEGER( ip_ ), INTENT( OUT ) :: flag

!  Local variables

      INTEGER( ip_ ) :: j, i, info, m2
      REAL( rp_ ) :: dj
      REAL( rp_ ), ALLOCATABLE :: ldblk( :, : )

!  external procedures

      EXTERNAL :: DTRSM, DPOTRF

      flag = 0
      CALL DPOTRF( 'L', n, a, lda, info )
      IF ( info /= 0 ) THEN
        flag = flag_singular
        RETURN
      END IF
      m2 = m - n
      IF ( m2 > 0 )                                                            &
        CALL DTRSM( 'R', 'L', 'T', 'N', m2, n, one, a, lda, a( n + 1, 1 ), lda )
      DO j = 1, n
        dj = a( j, j )
        d( 2 * j - 1 ) = one / ( dj * dj )
        d( 2 * j ) = zero
        DO i = j, m
          a( i, j ) = a( i, j ) / dj
        END DO
      END DO
      IF ( m2 > 0 ) THEN
        ALLOCATE( ldblk( m2, n ), STAT = info )
        IF ( info /= 0 ) THEN
          flag = flag_oom
          RETURN
        END IF ! out of memory
        CALL SLBLT_calc_ld( .FALSE., m2, n, a( n + 1, 1 ), lda, d, ldblk, m2 )
        CALL SLBLT_form_contrib( m2, n, a( n + 1, 1 ), lda, ldblk, m2,         &
                                 contrib, nb )
        DEALLOCATE( ldblk )
      END IF

!  End of subroutine chol_factor_node

    END SUBROUTINE chol_factor_node

!-*-*-*-*-  S L B L T _ f o r m _ c o n t r i b   S U B R O U T I N E  -*-*-*-

    SUBROUTINE SLBLT_form_contrib( mc, k, l, ldl, ld, ldld, contrib, nb )

!  Form the contribution block contrib = - L ( L D )^T of a front, where L
!  is mc x k and LD = L D is held in ld. Only the lower triangle of contrib
!  is used by the assembly, so only the block columns on and below the
!  diagonal are computed and stored, each block column of width the block
!  size contrib_block( nb ) as an OpenMP task (these bind to the enclosing
!  team, and run serially if there is none). Block column jb is held as an
!  ( mc - jb + 1 ) by ( block size ) matrix starting at position
!  cb_offset( jb, mc, block size ) + 1 of contrib

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: mc, k, ldl, ldld, nb
      REAL( rp_ ), INTENT( IN ), DIMENSION( ldl, * ) :: l
      REAL( rp_ ), INTENT( IN ), DIMENSION( ldld, * ) :: ld
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( * ) :: contrib

!  Local variables

      INTEGER( ip_ ) :: mb, jb, je
      INTEGER( long_ ) :: pos

!  external procedures

      EXTERNAL :: DGEMM

      mb = contrib_block( nb )
      DO jb = 1, mc, mb
        je = MIN( jb + mb - 1, mc )
        !$omp task default( shared ) firstprivate( jb, je ) private( pos )     &
        !$omp   if ( mc > mb )
        pos = cb_offset( ( jb - 1 ) / mb, mc, mb ) + 1
        CALL DGEMM( 'N', 'T', mc - jb + 1, je - jb + 1, k, - one, l( jb, 1 ),  &
                    ldl, ld( jb, 1 ), ldld, zero, contrib( pos ), mc - jb + 1 )
        !$omp end task
      END DO
      !$omp taskwait

!  End of subroutine SLBLT_form_contrib

    END SUBROUTINE SLBLT_form_contrib

! ================= blocked lower-triangular contribution ==================

!  The lower triangle of an m by m contribution block is stored by block
!  columns of width nb: block column J (counted from 0), comprising columns
!  J * nb + 1 to MIN( ( J + 1 ) * nb, m ), is held column by column as a
!  matrix with m - J * nb rows (those from the diagonal of the block
!  downwards), and the block columns follow each other. This needs
!  about half the storage of the full block, while keeping each block
!  column suitable for level-3 BLAS

!-*-*-*-*-*-*-*-  c o n t r i b _ b l o c k   F U N C T I O N  -*-*-*-*-*-*-*-

    PURE INTEGER( ip_ ) FUNCTION contrib_block( nb )

!  the width of the block columns in which a contribution block is stored,
!  |nb| if nb is nonzero (nb = 0 selects TPP, for which the default block
!  size is used)

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: nb

      IF ( nb == 0 ) THEN
        contrib_block = block_size_default
      ELSE
        contrib_block = ABS( nb )
      END IF

!  End of function contrib_block

    END FUNCTION contrib_block

!-*-*-*-*-*-*-*-*-*-  c b _ o f f s e t   F U N C T I O N  -*-*-*-*-*-*-*-*-*-

    PURE INTEGER( long_ ) FUNCTION cb_offset( jblk, m, nb )

!  the number of entries stored before block column jblk (counted from 0)
!  of an m by m contribution block held by block columns of width nb

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: jblk, m, nb

!  Local variables

      INTEGER( long_ ) :: j

      j = INT( jblk, long_ )
      cb_offset = INT( nb, long_ ) * ( j * INT( m, long_ )                     &
                    - INT( nb, long_ ) * ( ( j * ( j - 1_long_ ) ) / 2_long_ ) )

!  End of function cb_offset

    END FUNCTION cb_offset

!-*-*-*-*-*-*-*-*-*-*-  c b _ s i z e   F U N C T I O N  -*-*-*-*-*-*-*-*-*-*-

    PURE INTEGER( long_ ) FUNCTION cb_size( m, nb )

!  the number of entries needed to store an m by m contribution block by
!  block columns of width nb

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: m, nb

!  Local variables

      INTEGER( ip_ ) :: last
      INTEGER( long_ ) :: w

      IF ( m <= 0 ) THEN
        cb_size = 0
      ELSE
        last = ( m - 1 ) / nb
        w = INT( m - last * nb, long_ )
        cb_size = cb_offset( last, m, nb ) + w * w
      END IF

!  End of function cb_size

    END FUNCTION cb_size

!-*-*-*-*-*-*-*-*-*-  c b _ c o l b a s e   F U N C T I O N  -*-*-*-*-*-*-*-*-

    PURE INTEGER( long_ ) FUNCTION cb_colbase( i, m, nb )

!  entry ( j, i ), j >= i, of an m by m contribution block held by block
!  columns of width nb is stored in position cb_colbase( i, m, nb ) + j

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: i, m, nb

!  Local variables

      INTEGER( ip_ ) :: jblk, c0

      jblk = ( i - 1 ) / nb
      c0 = jblk * nb
      cb_colbase = cb_offset( jblk, m, nb )                                    &
                     + INT( i - c0 - 1, long_ ) * INT( m - c0, long_ )         &
                     - INT( c0, long_ )

!  End of function cb_colbase

    END FUNCTION cb_colbase

!-*-*-*-*-*-*-  a s s e m b l e _ b l o c k e d   S U B R O U T I N E  -*-*-*-*-

    SUBROUTINE assemble_blocked( cm, cnb, cache, contrib, lcol, ldl,           &
                                 parent_ncol )

!  add the columns of a child's contribution block that map to the fully-
!  summed columns of its parent into the parent's front lcol

!  Dummy arguments

!   cm           (in) the order of the contribution block
!   cnb          (in) the width of its block columns
!   cache        (in) cache( i ) is the row of lcol for row i of contrib
!   contrib      (in) the contribution block, stored by block columns
!   lcol, ldl    (inout) the parent's front and its leading dimension
!   parent_ncol  (in) the number of fully-summed columns of the parent

      INTEGER( ip_ ), INTENT( IN ) :: cm, cnb, ldl, parent_ncol
      INTEGER( ip_ ), INTENT( IN ), DIMENSION( * ) :: cache
      REAL( rp_ ), INTENT( IN ), DIMENSION( * ) :: contrib
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( ldl, * ) :: lcol

!  Local variables

      INTEGER( ip_ ) :: i, j, c
      INTEGER( long_ ) :: base

      DO i = 1, cm
        c = cache( i )
        IF ( c <= parent_ncol ) THEN
          base = cb_colbase( i, cm, cnb )
          DO j = i, cm
            lcol( cache( j ), c ) = lcol( cache( j ), c ) + contrib( base + j )
          END DO
        END IF
      END DO

!  End of subroutine assemble_blocked

    END SUBROUTINE assemble_blocked

!-*-  a s s e m b l e _ b l o c k e d _ c o n t r i b   S U B R O U T I N E  -*-

    SUBROUTINE assemble_blocked_contrib( cm, cnb, cache, contrib, pcm, pnb,    &
                                         pcontrib )

!  add the remaining columns of a child's contribution block into the
!  contribution block of its parent

!  Dummy arguments

!   cm        (in) the order of the child's contribution block
!   cnb       (in) the width of its block columns
!   cache     (in) cache( i ) is the row of pcontrib for row i of contrib,
!             or less than 1 if it is not a row of pcontrib
!   contrib   (in) the child's contribution block, stored by block columns
!   pcm       (in) the order of the parent's contribution block
!   pnb       (in) the width of its block columns
!   pcontrib  (inout) the parent's contribution block, stored likewise

      INTEGER( ip_ ), INTENT( IN ) :: cm, cnb, pcm, pnb
      INTEGER( ip_ ), INTENT( IN ), DIMENSION( * ) :: cache
      REAL( rp_ ), INTENT( IN ), DIMENSION( * ) :: contrib
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( * ) :: pcontrib

!  Local variables

      INTEGER( ip_ ) :: i, j, c, r
      INTEGER( long_ ) :: base, pbase

      DO i = 1, cm
        c = cache( i )
        IF ( c >= 1 ) THEN
          base = cb_colbase( i, cm, cnb )
          pbase = cb_colbase( c, pcm, pnb )
          DO j = i, cm
            r = cache( j )
            IF ( r >= 1 ) pcontrib( pbase + r ) = pcontrib( pbase + r )        &
                                                  + contrib( base + j )
          END DO
        END IF
      END DO

!  End of subroutine assemble_blocked_contrib

    END SUBROUTINE assemble_blocked_contrib

!-*-*-*-  a s s e m b l e _ f u l l _ c o n t r i b   S U B R O U T I N E  -*-*-

    SUBROUTINE assemble_full_contrib( cn, cache, val, ldv, pcm, pnb,           &
                                      pcontrib )

!  add the remaining columns of the lower triangle of a contribution block
!  from another subtree, held as a full matrix, into the contribution block
!  of its parent

!  Dummy arguments

!   cn        (in) the order of the contribution block val
!   cache     (in) cache( i ) is the row of pcontrib for row i of val,
!             or less than 1 if it is not a row of pcontrib
!   val, ldv  (in) the contribution block and its leading dimension
!   pcm       (in) the order of the parent's contribution block
!   pnb       (in) the width of its block columns
!   pcontrib  (inout) the parent's contribution block, stored by block
!             columns

      INTEGER( ip_ ), INTENT( IN ) :: cn, ldv, pcm, pnb
      INTEGER( ip_ ), INTENT( IN ), DIMENSION( * ) :: cache
      REAL( rp_ ), INTENT( IN ), DIMENSION( ldv, * ) :: val
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( * ) :: pcontrib

!  Local variables

      INTEGER( ip_ ) :: i, j, c, r
      INTEGER( long_ ) :: pbase

      DO i = 1, cn
        c = cache( i )
        IF ( c >= 1 ) THEN
          pbase = cb_colbase( c, pcm, pnb )
          DO j = i, cn
            r = cache( j )
            IF ( r >= 1 ) pcontrib( pbase + r ) = pcontrib( pbase + r )        &
                                                  + val( j, i )
          END DO
        END IF
      END DO

!  End of subroutine assemble_full_contrib

    END SUBROUTINE assemble_full_contrib

! ============================ assemble ================================

!-*-*-*-*-*-*-  SLBLT_assemble_expected   S U B R O U T I N E  -*-*-*-*-*-*-*-

    SUBROUTINE SLBLT_assemble_expected( from, to, cm, cache, contrib, ldc,     &
                                        lcol, ldl, parent_ncol )

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: from, to, cm, ldc, ldl, parent_ncol
      INTEGER( ip_ ), INTENT( IN ), DIMENSION( * ) :: cache
      REAL( rp_ ), INTENT( IN ), DIMENSION( ldc, * ) :: contrib
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( ldl, * ) :: lcol

!  Local variables

      INTEGER( ip_ ) :: i, j, c

      DO i = from, to
        c = cache( i )
        IF ( c <= parent_ncol ) THEN
          DO j = i, cm
            lcol( cache( j ), c ) = lcol( cache( j ), c ) + contrib( j, i )
          END DO
        END IF
      END DO

!  End of subroutine SLBLT_assemble_expected

    END SUBROUTINE SLBLT_assemble_expected

!-*-*-*-*-  SLBLT_assemble_expected_contrib   S U B R O U T I N E  -*-*-*-*-*-

    SUBROUTINE SLBLT_assemble_expected_contrib( from, to, cm, cache, contrib,  &
                                                ldc, pcontrib, ldp )

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: from, to, cm, ldc, ldp
      INTEGER( ip_ ), INTENT( IN ), DIMENSION( * ) :: cache
      REAL( rp_ ), INTENT( IN ), DIMENSION( ldc, * ) :: contrib
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( ldp, * ) :: pcontrib

!  Local variables

      INTEGER( ip_ ) :: i, j, c

      DO i = from, to
        c = cache( i )
        IF ( c >= 1 ) THEN
          DO j = i, cm
            IF ( cache( j ) >= 1 )                                             &
              pcontrib( cache( j ), c ) = pcontrib( cache( j ), c )            &
                                          + contrib( j, i )
          END DO
        END IF
      END DO

!  End of subroutine SLBLT_assemble_expected_contrib

    END SUBROUTINE SLBLT_assemble_expected_contrib

! ========================= ldlt_app solves ============================

!-*-*-*-*-*-*-  SLBLT_ldlt_app_solve_fwd   S U B R O U T I N E  -*-*-*-*-*-*-*-

    SUBROUTINE SLBLT_ldlt_app_solve_fwd( m, n, l, ldl, nrhs, x, ldx )

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: m, n, ldl, nrhs, ldx
      REAL( rp_ ), INTENT( IN ), DIMENSION( ldl, * ) :: l
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( ldx, * ) :: x

!  external procedures

      EXTERNAL :: DGEMM, DGEMV, DTRSM, DTRSV

      IF ( n <= 0 ) RETURN
      IF ( nrhs == 1 ) THEN
        CALL DTRSV( 'L', 'N', 'U', n, l( 1, 1 ), ldl, x( 1, 1 ), 1_ip_ )
        IF ( m > n )                                                           &
          CALL DGEMV( 'N', m - n, n, -one, l( n + 1, 1 ), ldl, x( 1, 1 ),      &
                      1_ip_, one, x( n + 1, 1 ), 1_ip_ )
      ELSE
        CALL DTRSM( 'L', 'L', 'N', 'U', n, nrhs, one, l( 1, 1 ), ldl,          &
                    x( 1, 1 ), ldx )
        IF ( m > n )                                                           &
          CALL DGEMM( 'N', 'N', m - n, nrhs, n, -one, l( n + 1, 1 ), ldl,      &
                      x( 1, 1 ), ldx, one, x( n + 1, 1 ), ldx )
      END IF

!  End of subroutine SLBLT_ldlt_app_solve_fwd

    END SUBROUTINE SLBLT_ldlt_app_solve_fwd

!-*-*-*-*-*-*-  SLBLT_ldlt_app_solve_diag   S U B R O U T I N E  -*-*-*-*-*-*-*-

    SUBROUTINE SLBLT_ldlt_app_solve_diag( n, d, nrhs, x, ldx )

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: n, nrhs, ldx
      REAL( rp_ ), INTENT( IN ), DIMENSION( * ) :: d
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( ldx, * ) :: x

!  Local variables

      INTEGER( ip_ ) :: i, r
      REAL( rp_ ) :: d11, d21, d22, x1, x2
      LOGICAL :: is_1x1

      i = 0
      DO WHILE ( i < n )

!  IF (i+1 == n .OR. IEEE_IS_FINITE(d(2*i+3))) THEN ! replace this by ...

        is_1x1 = i + 1 == n
        IF ( .NOT. is_1x1 ) is_1x1 = IEEE_IS_FINITE( d( 2 * i + 3 ) )
        IF ( is_1x1 ) THEN
          d11 = d( 2 * i + 1 )
          DO r = 1, nrhs
            x( i + 1, r ) = x( i + 1, r ) * d11
          END DO
          i = i + 1
        ELSE
          d11 = d( 2 * i + 1 )
          d21 = d( 2 * i + 2 )
          d22 = d( 2 * i + 4 )
          DO r = 1, nrhs
            x1 = x( i + 1, r )
            x2 = x( i + 2, r )
            x( i + 1, r ) = d11 * x1 + d21 * x2
            x( i + 2, r ) = d21 * x1 + d22 * x2
          END DO
          i = i + 2
        END IF
      END DO

!  End of subroutine SLBLT_ldlt_app_solve_diag

    END SUBROUTINE SLBLT_ldlt_app_solve_diag

!-*-*-*-*-*-*-  SLBLT_ldlt_app_solve_bwd   S U B R O U T I N E  -*-*-*-*-*-*-*-

    SUBROUTINE SLBLT_ldlt_app_solve_bwd( m, n, l, ldl, nrhs, x, ldx )

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: m, n, ldl, nrhs, ldx
      REAL( rp_ ), INTENT( IN ), DIMENSION( ldl, * ) :: l
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( ldx, * ) :: x

!  external procedures

      EXTERNAL :: DGEMM, DGEMV, DTRSM, DTRSV

      IF ( n <= 0 ) RETURN
      IF ( nrhs == 1 ) THEN
        IF ( m > n )                                                           &
          CALL DGEMV( 'T', m - n, n, -one, l( n + 1, 1 ), ldl, x( n + 1, 1 ),  &
                      1_ip_, one, x( 1, 1 ), 1_ip_ )
        CALL DTRSV( 'L', 'T', 'U', n, l( 1, 1 ), ldl, x( 1, 1 ), 1_ip_ )
      ELSE
        IF ( m > n )                                                           &
          CALL DGEMM( 'T', 'N', n, nrhs, m - n, -one, l( n + 1, 1 ), ldl,      &
                      x( n + 1, 1 ), ldx, one, x( 1, 1 ), ldx )
        CALL DTRSM( 'L', 'L', 'T', 'U', n, nrhs, one, l( 1, 1 ), ldl,          &
                    x( 1, 1 ), ldx )
      END IF

!  End of subroutine SLBLT_ldlt_app_solve_bwd

    END SUBROUTINE SLBLT_ldlt_app_solve_bwd

! ===================== multifrontal driver (delays) ===================

!-*-  S L B L T _ r e q u e s t _ h u g e p a g e s   S U B R O U T I N E  -*-

    SUBROUTINE SLBLT_request_hugepages( addr, nbytes )

!  On Linux, advise the kernel that the memory occupied by an array of
!  nbytes bytes starting at addr should be backed by transparent huge pages
!  (where these are enabled in "madvise" mode, the kernel otherwise uses
!  ordinary pages, and the many page faults incurred when threads allocate
!  large fronts concurrently can dominate the factorization). Nothing is
!  done for arrays of fewer than hugepage_bytes bytes, or on other
!  operating systems (see slblt_hugepage.c)

!  Dummy arguments

!   addr: the address of the first byte of the array
!   nbytes: the size of the array in bytes

      TYPE( C_PTR ), INTENT( IN ) :: addr
      INTEGER( long_ ), INTENT( IN ) :: nbytes

      IF ( nbytes >= hugepage_bytes )                                          &
        CALL SLBLT_hugepage( addr, INT( nbytes, C_INT64_T ) )
      RETURN

!  End of subroutine SLBLT_request_hugepages

    END SUBROUTINE SLBLT_request_hugepages

!-*-*-*-*-*-  f a c t o r _ o n e _ n o d e   S U B R O U T I N E  -*-*-*-*-*-*-

    SUBROUTINE factor_one_node( node, p, nnodes, n, action, u, small, nb,      &
                                posdef, node_ok, fchild, nsib, contribs,       &
                                aval, scaling, failed_tpp, node_aok,           &
                                panel_width, release_threshold )

!  Factor one node: assemble children (+ foreign contribs), factor, form the
!  Schur contribution. Uses a per-thread scratch pmap so it is
!  safe to call concurrently on independent nodes. node_ok is .false. only if
!  a root fails to eliminate all its columns.

!  Dummy arguments

      TYPE( SLBLT_dense_multifrontal_node ), INTENT( INOUT ), TARGET,          &
          DIMENSION( : ) :: node
      INTEGER( ip_ ), INTENT( IN ) :: p, nnodes, n, nb
      LOGICAL, INTENT( IN ) :: action, posdef
      REAL( rp_ ), INTENT( IN ) :: u, small
      LOGICAL, INTENT( OUT ) :: node_ok
      INTEGER( ip_ ), INTENT( IN ), DIMENSION( : ) :: fchild, nsib
      TYPE( SLBLT_subtree_contrib_type ), INTENT( IN ), OPTIONAL,              &
          DIMENSION( : ) :: contribs
      REAL( rp_ ), INTENT( IN ), OPTIONAL, DIMENSION( * ) :: aval, scaling
      LOGICAL, INTENT( IN ), OPTIONAL :: failed_tpp
      LOGICAL, INTENT( OUT ), OPTIONAL :: node_aok ! .false. on OOM
      INTEGER( ip_ ), INTENT( IN ), OPTIONAL :: panel_width

!  free memory is returned to the operating system if the node releases at
!  least release_threshold bytes (see control%memory_release_threshold)

      INTEGER( long_ ), INTENT( IN ), OPTIONAL :: release_threshold

!  Local variables

      LOGICAL :: ftpp, aerr
      INTEGER( ip_ ) :: c, i, j, s, k, cm, ncc, pcol, ccol, crow, pr, g
      INTEGER( ip_ ) :: dcol, ndout, ci, st
      INTEGER( long_ ) :: ka, nfreed
      INTEGER( ip_ ), ALLOCATABLE :: cache( : )
      REAL( rp_ ) :: contrib_dummy( 1 ), val
      REAL( rp_ ), ALLOCATABLE :: lsave( : , : )

      node_ok = .TRUE.
      IF ( PRESENT( node_aok ) ) node_aok = .TRUE.
      ftpp = .TRUE.
      IF ( PRESENT( failed_tpp ) ) ftpp = failed_tpp
      IF ( .NOT. ALLOCATED( tls_pmap ) ) THEN
        ALLOCATE( tls_pmap( n ) )
      ELSE IF ( SIZE( tls_pmap ) < n ) THEN
        DEALLOCATE( tls_pmap )
        ALLOCATE( tls_pmap( n ) )
      END IF
      ASSOCIATE ( nd => node( p ) )
        nd%ndelay_in = 0
        c = fchild( p )
        DO WHILE ( c > 0 )
          nd%ndelay_in = nd%ndelay_in + node( c )%ndelay_out
          c = nsib( c )
        END DO
        IF ( PRESENT( contribs ) .AND. nd%nc > 0 ) THEN
          DO k = 1, nd%nc
            nd%ndelay_in = nd%ndelay_in                                        &
              + contribs( nd%lists%contribs( nd%c0 + k ) )%ndelay
          END DO
        END IF
        nd%ncol = nd%symb_ncol + nd%ndelay_in
        nd%nrow = nd%symb_nrow + nd%ndelay_in
        nd%ldl = nd%nrow
        cm = nd%symb_nrow - nd%symb_ncol

!  guard the size-proportional (per-front) allocations against OOM

        IF ( ALLOCATED( nd%lcol ) ) DEALLOCATE( nd%lcol )
        ALLOCATE( nd%lcol( nd%ldl, nd%ncol ), STAT = st )
        IF ( st == 0 ) THEN
          IF ( ALLOCATED( nd%perm ) ) DEALLOCATE( nd%perm )
          ALLOCATE( nd%perm( nd%ncol ), STAT = st )
        END IF
        IF ( st == 0 ) THEN
          IF ( ALLOCATED( nd%d ) ) DEALLOCATE( nd%d )
          ALLOCATE( nd%d( 2 * nd%ncol + 2 ), STAT = st )
        END IF
        IF ( st == 0 .AND. cm > 0 ) THEN
          IF ( ALLOCATED( nd%contrib ) ) DEALLOCATE( nd%contrib )
          nd%contrib_nb = contrib_block( nb )
          ALLOCATE( nd%contrib( cb_size( cm, nd%contrib_nb ) ), STAT = st )
        END IF
        IF ( st /= 0 ) THEN ! out of memory forming this front
          node_ok = .FALSE.
          IF ( PRESENT( node_aok ) ) node_aok = .FALSE.
          RETURN
        END IF

!  ask for the (large) frontal and contribution arrays to be backed by huge
!  pages before they are first touched; this greatly reduces the cost of
!  page faults when several threads allocate fronts at once

        CALL SLBLT_request_hugepages( C_LOC( nd%lcol ),                        &
                 INT( STORAGE_SIZE( nd%lcol ) / 8, long_ ) *                   &
                 SIZE( nd%lcol, KIND = long_ ) )
        IF ( cm > 0 )                                                          &
          CALL SLBLT_request_hugepages( C_LOC( nd%contrib ),                   &
                   INT( STORAGE_SIZE( nd%contrib ) / 8, long_ ) *              &
                   SIZE( nd%contrib, KIND = long_ ) )
        nd%lcol = zero

!  D is zeroed too: if the factorization of this node fails, the
!  entries for its uneliminated columns are not computed, but the
!  statistics gathered afterwards (accumulate_stats) read them

        nd%d = zero
        IF ( cm > 0 ) nd%contrib = zero
        DO i = 1, nd%symb_ncol
          nd%perm( i ) = nd%lists%rlist( nd%r0 + i )
          tls_pmap( nd%lists%rlist( nd%r0 + i ) ) = i
        END DO
        DO i = nd%symb_ncol + 1, nd%symb_nrow
          tls_pmap( nd%lists%rlist( nd%r0 + i ) ) = i + nd%ndelay_in
        END DO

!  assemble the entries of A, scaled if required

        IF ( PRESENT( aval ) ) THEN
          DO ka = nd%a0 + 1, nd%a0 + nd%na
            i = nd%lists%a_ai( ka )
            j = nd%lists%a_aj( ka )
            val = aval( nd%lists%a_src( ka ) )
            IF ( PRESENT( scaling ) )                                          &
              val = val * scaling( nd%lists%rlist( nd%r0 + i ) )               &
                        * scaling( nd%lists%rlist( nd%r0 + j ) )
            IF ( i > nd%symb_ncol ) i = i + nd%ndelay_in
            nd%lcol( i, j ) = nd%lcol( i, j ) + val
          END DO
        END IF
        dcol = nd%symb_ncol
        c = fchild( p )
        DO WHILE ( c > 0 )
          ASSOCIATE ( ch => node( c ) )
            DO i = 0, ch%ndelay_out - 1
              pcol = dcol + 1
              ccol = ch%nelim + i + 1
              nd%perm( pcol ) = ch%perm( ccol )
              DO j = 0, ch%ndelay_out - 1 - i
                nd%lcol( pcol + j, pcol ) = ch%lcol( ccol + j, ccol )
              END DO
              DO s = ch%symb_ncol + 1, ch%symb_nrow
                g = ch%lists%rlist( ch%r0 + s )
                crow = s + ch%ndelay_in
                val = ch%lcol( crow, ccol )
                pr = tls_pmap( g )
                IF ( pr <= nd%ncol ) THEN
                  nd%lcol( pcol, pr ) = nd%lcol( pcol, pr ) + val
                ELSE
                  nd%lcol( pr, pcol ) = nd%lcol( pr, pcol ) + val
                END IF
              END DO
              dcol = dcol + 1
            END DO
            IF ( ch%symb_nrow - ch%symb_ncol > 0 ) THEN
              CALL build_cache( ch, tls_pmap, cache )
              CALL assemble_blocked( ch%symb_nrow - ch%symb_ncol,              &
                                     ch%contrib_nb, cache, ch%contrib,         &
                                     nd%lcol, nd%ldl, nd%ncol )
            END IF
          END ASSOCIATE
          c = nsib( c )
        END DO
        IF ( PRESENT( contribs ) .AND. nd%nc > 0 ) THEN
          DO ci = 1, nd%nc
            ASSOCIATE ( ct => contribs( nd%lists%contribs( nd%c0 + ci ) ) )
              DO i = 1, ct%ndelay
                pcol = dcol + 1
                nd%perm( pcol ) = ct%delay_perm( i )
                DO j = i, ct%ndelay
                  nd%lcol( pcol + ( j - i ), pcol ) = ct%delay_val( j, i )
                END DO
                DO k = 1, ct%cn
                  pr = tls_pmap( ct%rlist( k ) )
                  val = ct%delay_val( ct%ndelay + k, i )
                  IF ( pr <= nd%ncol ) THEN
                    nd%lcol( pcol, pr ) = nd%lcol( pcol, pr ) + val
                  ELSE
                    nd%lcol( pr, pcol ) = nd%lcol( pr, pcol ) + val
                  END IF
                END DO
                dcol = dcol + 1
              END DO
              IF ( ct%cn > 0 ) THEN
                IF ( ALLOCATED( cache ) ) DEALLOCATE( cache )
                ALLOCATE( cache( ct%cn ) )
                DO k = 1, ct%cn
                  cache( k ) = tls_pmap( ct%rlist( k ) )
                END DO
                CALL SLBLT_assemble_expected( 1_ip_, ct%cn, ct%cn, cache,      &
                                              ct%val, ct%cn, nd%lcol, nd%ldl,  &
                                              nd%ncol )
              END IF
            END ASSOCIATE
          END DO
        END IF
        ncc = cm
        aerr = .FALSE.
        IF ( ncc > 0 ) THEN
          CALL SLBLT_factor_node_indef( nd%symb_nrow, nd%symb_ncol,            &
                                        nd%ndelay_in, nd%lcol, nd%ldl, nd%d,   &
                                        nd%perm, nd%contrib, ncc, action, u,   &
                                        small, nb, posdef, nd%nelim, ndout,    &
                                        failed_tpp = ftpp, nfirst = nd%nfirst, &
                                        nsecond = nd%nsecond, alloc_err = aerr,&
                                        panel_width = panel_width )
        ELSE
          CALL SLBLT_factor_node_indef( nd%symb_nrow, nd%symb_ncol,            &
                                        nd%ndelay_in, nd%lcol, nd%ldl, nd%d,   &
                                        nd%perm, contrib_dummy, 1_ip_, action, &
                                        u, small, nb, posdef, nd%nelim, ndout, &
                                        failed_tpp = ftpp, nfirst = nd%nfirst, &
                                        nsecond = nd%nsecond, alloc_err = aerr,&
                                        panel_width = panel_width )
        END IF
        IF ( aerr ) THEN ! out of memory during this node's factor
          node_ok = .FALSE.
          IF ( PRESENT( node_aok ) ) node_aok = .FALSE.
          RETURN
        END IF
!  non-SPD (posdef) or singular (indef, action=F)
        IF ( nd%nelim < 0 ) THEN
          node_ok = .FALSE. ! -> ERROR_NOT_POS_DEF (posdef) / ERROR_SINGULAR
          nd%nelim = nd%ncol ! keep downstream indexing sane
        END IF
        nd%ndelay_out = nd%ncol - nd%nelim

!  delayed pivots can only be passed up if the node has an ancestor. A
!  node with no parent in this subtree (parent == 0) may still be the
!  root of a child subtree whose contribution, including any delays,
!  goes to a parent subtree; it has rows beyond its own columns. Only
!  a true root of the whole tree (no such rows) must not delay

        IF ( nd%parent == 0 .AND. nd%symb_nrow == nd%symb_ncol                 &
             .AND. nd%ndelay_out /= 0 )                                        &
          node_ok = .FALSE.
        IF ( ncc > 0 ) THEN
          c = fchild( p )
          DO WHILE ( c > 0 )
            ASSOCIATE ( ch => node( c ) )
              IF ( ch%symb_nrow - ch%symb_ncol > 0 ) THEN
                CALL build_cache( ch, tls_pmap, cache )
                DO k = 1, ch%symb_nrow - ch%symb_ncol
                  cache( k ) = cache( k ) - nd%ncol
                END DO
                CALL assemble_blocked_contrib( ch%symb_nrow - ch%symb_ncol,    &
                                               ch%contrib_nb, cache,           &
                                               ch%contrib, ncc,                &
                                               nd%contrib_nb, nd%contrib )
              END IF
            END ASSOCIATE
            c = nsib( c )
          END DO
          IF ( PRESENT( contribs ) .AND. nd%nc > 0 ) THEN
            DO ci = 1, nd%nc
              ASSOCIATE ( ct => contribs( nd%lists%contribs( nd%c0 + ci ) ) )
                IF ( ct%cn > 0 ) THEN
                  IF ( ALLOCATED( cache ) ) DEALLOCATE( cache )
                  ALLOCATE( cache( ct%cn ) )
                  DO k = 1, ct%cn
                    cache( k ) = tls_pmap( ct%rlist( k ) ) - nd%ncol
                  END DO
                  CALL assemble_full_contrib( ct%cn, cache, ct%val, ct%cn,     &
                                              ncc, nd%contrib_nb, nd%contrib )
                END IF
              END ASSOCIATE
            END DO
          END IF
        END IF

!  the children's contributions have now been assembled, so free them.
!  Their delayed columns have been copied into this node too, so only the
!  columns that a child eliminated are still needed (by the solves); shrink
!  its factor to these, as delayed columns passed up a long chain of nodes
!  would otherwise be stored again at each of them. If the smaller array
!  cannot be allocated, the larger one is simply kept


!  nfreed counts the entries released by the node: its temporary L D block,
!  and its children's contribution blocks and unused columns

        nfreed = INT( nd%nrow - nd%ncol, long_ )                               &
                   * INT( MAX( nd%nelim, 0 ), long_ )
        c = fchild( p )
        DO WHILE ( c > 0 )
          ASSOCIATE ( ch => node( c ) )
            IF ( ALLOCATED( ch%contrib ) ) THEN
              nfreed = nfreed + SIZE( ch%contrib, KIND = long_ )
              DEALLOCATE( ch%contrib )
            END IF
            IF ( ch%ndelay_out > 0 .AND. ALLOCATED( ch%lcol ) ) THEN
              ALLOCATE( lsave( ch%ldl, ch%nelim ), STAT = st )
              IF ( st == 0 ) THEN
                lsave = ch%lcol( : , 1 : ch%nelim )
                nfreed = nfreed + SIZE( ch%lcol, KIND = long_ )                &
                           - SIZE( lsave, KIND = long_ )
                CALL MOVE_ALLOC( lsave, ch%lcol )
              END IF
            END IF
          END ASSOCIATE
          c = nsib( c )
        END DO

!  if enough has been released, return free memory to the operating system

        IF ( PRESENT( release_threshold ) ) THEN
          IF ( release_threshold > 0 ) THEN
            IF ( nfreed * INT( STORAGE_SIZE( zero ) / 8, long_ )               &
                   >= release_threshold ) CALL SLBLT_release_memory( )
          END IF
        END IF
      END ASSOCIATE

!  End of subroutine factor_one_node

    END SUBROUTINE factor_one_node

!-*-*-*-*-*-*-  SLBLT_factor_subtree_delay   S U B R O U T I N E  -*-*-*-*-*-*-

    SUBROUTINE SLBLT_factor_subtree_delay( node, nnodes, n, action, u, small,  &
                                           nb, posdef, ok, contribs, aval,     &
                                           scaling, small_subtree_threshold,   &
                                           failed_tpp, alloc_ok, panel_width,  &
                                           release_threshold )

!  Factor the whole subtree with an OpenMP task DAG: one task per node, with
!  dependencies encoding the elimination tree. A node's task writes its own
!  sync slot and reads its parent's; since children are created before the
!  parent (postorder) and read the parent's slot, the parent's write waits
!  for all children (WAR) -- so a node runs as soon as its children are
!  done, with no level barriers. Falls back to serial without OpenMP.

!  Dummy arguments

      TYPE( SLBLT_dense_multifrontal_node ), INTENT( INOUT ),                  &
          DIMENSION( : ) :: node
      INTEGER( ip_ ), INTENT( IN ) :: nnodes, n, nb
      LOGICAL, INTENT( IN ) :: action, posdef
      REAL( rp_ ), INTENT( IN ) :: u, small
      LOGICAL, INTENT( OUT ) :: ok
      TYPE( SLBLT_subtree_contrib_type ), INTENT( IN ), OPTIONAL,              &
          DIMENSION( : ) :: contribs

!  the values of A, the entries of the nodes being lists%a_src of these,
!  and, optionally, the scale factors to be applied

      REAL( rp_ ), INTENT( IN ), OPTIONAL, DIMENSION( * ) :: aval, scaling
      INTEGER( long_ ), INTENT( IN ), OPTIONAL :: small_subtree_threshold
      LOGICAL, INTENT( IN ), OPTIONAL :: failed_tpp
      LOGICAL, INTENT( OUT ), OPTIONAL :: alloc_ok ! .false. on OOM
      INTEGER( ip_ ), INTENT( IN ), OPTIONAL :: panel_width ! TPP panel width

!  see control%memory_release_threshold

      INTEGER( long_ ), INTENT( IN ), OPTIONAL :: release_threshold

!  Local variables

      LOGICAL :: ftpp, aok
      INTEGER( ip_ ) :: pw
      INTEGER( ip_ ) :: p, pp, q, lop
      INTEGER( ip_ ), ALLOCATABLE :: sync( : ), lo( : ), fchild( : ), nsib( : )
      INTEGER( long_ ), ALLOCATABLE :: flops( : )
      LOGICAL, ALLOCATABLE :: is_root( : ), skip_node( : )
      INTEGER( long_ ) :: thresh, own
      INTEGER( ip_ ) :: kk
      LOGICAL :: nok, naok

      ok = .TRUE.
      aok = .TRUE.
      ftpp = .TRUE.
      IF ( PRESENT( failed_tpp ) ) ftpp = failed_tpp
      pw = 1
      IF ( PRESENT( panel_width ) ) pw = panel_width
      IF ( nnodes <= 0 ) RETURN
      ALLOCATE( sync( 0 : nnodes ) )
      sync = 0 ! slot 0 = sentinel for roots

!  ---- small leaf subtrees: group a complete leaf subtree whose flop count
!  is below small_subtree_threshold and factor it in a single (serial) task
!  for cache locality (port of SmallLeaf{Symbolic,Numeric}Subtree). The
!  group task keeps the exact dependencies of its root node, and its
!  members form a complete subtree, so children are always factored
!  before parents.

      ALLOCATE( is_root( nnodes ), skip_node( nnodes ) )

!  children lists (in increasing order) for each node

      ALLOCATE( fchild( nnodes ), nsib( nnodes ) )
      fchild = 0 ; nsib = 0
      DO q = nnodes, 1, - 1
        pp = node( q )%parent
        IF ( pp >= 1 ) THEN
          nsib( q ) = fchild( pp ) ; fchild( pp ) = q
        END IF
      END DO
      is_root = .FALSE.
      skip_node = .FALSE.
      thresh = 0_long_
      IF ( PRESENT( small_subtree_threshold ) ) thresh = small_subtree_threshold
      IF ( thresh > 0_long_ ) THEN
        ALLOCATE( lo( nnodes ), flops( 0 : nnodes ) )
        flops = 0_long_
        DO p = 1, nnodes
          lo( p ) = p
        END DO
        DO p = 1, nnodes
          own = 0_long_
          DO kk = 0, node( p )%symb_ncol - 1
            own = own + INT( node( p )%symb_nrow - kk, long_ ) ** 2
          END DO
          flops( p ) = flops( p ) + own

!  penalise nodes that receive a foreign subtree contribution (a
!  parttree boundary),
!  so a small-leaf group never crosses such a boundary

          IF ( node( p )%nc > 0 ) flops( p ) = flops( p ) + thresh
          pp = node( p )%parent
          IF ( pp >= 1 ) THEN
            flops( pp ) = flops( pp ) + flops( p )
            lo( pp ) = MIN( lo( pp ), lo( p ) )
          END IF
        END DO
        DO p = 1, nnodes
          pp = node( p )%parent
          IF ( p > lo( p ) .AND. flops( p ) < thresh ) THEN
            IF ( pp == 0 ) THEN
              is_root( p ) = .TRUE.
            ELSE IF ( flops( pp ) >= thresh ) THEN
              is_root( p ) = .TRUE.
            END IF
            IF ( is_root( p ) ) THEN
              DO q = lo( p ), p - 1
                skip_node( q ) = .TRUE.
              END DO
            END IF
          END IF
        END DO
      END IF
      !$omp parallel default( shared ) private( p, pp, q, lop, nok, naok )
      !$omp single
      DO p = 1, nnodes
        IF ( skip_node( p ) ) CYCLE ! folded into its group's root task
        pp = node( p )%parent
        IF ( is_root( p ) ) THEN
          lop = lo( p )
          !$omp task firstprivate( p, pp, lop ) private( q, nok, naok )        &
          !$omp   default( shared ) depend( inout : sync( p ) )                &
          !$omp   depend( in : sync( pp ) )
          DO q = lop, p ! factor the whole leaf subtree
            CALL factor_one_node( node, q, nnodes, n, action, u, small, nb,    &
                                  posdef, nok, fchild, nsib, contribs,         &
                                  aval, scaling, failed_tpp = ftpp,            &
                                  node_aok = naok, panel_width = pw,           &
                                  release_threshold = release_threshold )
            IF ( .NOT. nok ) THEN
              !$omp atomic write
              ok = .FALSE.
            END IF
            IF ( .NOT. naok ) THEN
              !$omp atomic write
              aok = .FALSE.
            END IF
          END DO
          !$omp end task
        ELSE
          !$omp task firstprivate( p, pp ) private( nok, naok )                &
          !$omp   default( shared ) depend( inout : sync( p ) )                &
          !$omp   depend( in : sync( pp ) )
          CALL factor_one_node( node, p, nnodes, n, action, u, small, nb,      &
                                posdef, nok, fchild, nsib, contribs,           &
                                aval, scaling, failed_tpp = ftpp,              &
                                node_aok = naok, panel_width = pw,             &
                                release_threshold = release_threshold )
          IF ( .NOT. nok ) THEN
            !$omp atomic write
            ok = .FALSE.
          END IF
          IF ( .NOT. naok ) THEN
            !$omp atomic write
            aok = .FALSE.
          END IF
          !$omp end task
        END IF
      END DO
      !$omp end single

!  the implicit barrier at end single guarantees every task has completed,
!  so each team thread can now free its own threadprivate scratch (tls_pmap
!  persists past the region otherwise and leaks one copy per worker thread)

      IF ( ALLOCATED( tls_pmap ) ) DEALLOCATE( tls_pmap )
      !$omp end parallel
      IF ( PRESENT( alloc_ok ) ) alloc_ok = aok
      DEALLOCATE( sync, is_root, skip_node, fchild, nsib )
      IF ( ALLOCATED( lo ) ) DEALLOCATE( lo, flops )

!  End of subroutine SLBLT_factor_subtree_delay

    END SUBROUTINE SLBLT_factor_subtree_delay

!-*-*-  S L B L T _ e x t r a c t _ c o n t r i b   S U B R O U T I N E  -*-*-*-

    SUBROUTINE SLBLT_extract_contrib( nd, ct )

!  Dummy arguments

      TYPE( SLBLT_dense_multifrontal_node ), INTENT( IN ) :: nd
      TYPE( SLBLT_subtree_contrib_type ), INTENT( OUT ) :: ct

!  Local variables

      INTEGER( ip_ ) :: cm, i, j, k, lddelay, dc
      INTEGER( long_ ) :: pos

      cm = nd%symb_nrow - nd%symb_ncol
      ct%cn = cm
      ct%ndelay = nd%ndelay_out
      IF ( cm > 0 ) THEN
        ALLOCATE( ct%rlist( cm ) )
        ct%rlist = nd%lists%rlist( nd%r0 + nd%symb_ncol + 1 :                  &
                                   nd%r0 + nd%symb_nrow )
        ALLOCATE( ct%val( cm, cm ) )
        ct%val = zero
        DO i = 1, cm
          pos = cb_colbase( i, cm, nd%contrib_nb )
          DO j = i, cm
            ct%val( j, i ) = nd%contrib( pos + j )
          END DO
        END DO
      END IF
      IF ( ct%ndelay > 0 ) THEN
        ALLOCATE( ct%delay_perm( ct%ndelay ) )
        ct%delay_perm = nd%perm( nd%nelim + 1 : nd%ncol )
        lddelay = ct%ndelay + cm
        ALLOCATE( ct%delay_val( lddelay, ct%ndelay ) )
        ct%delay_val = zero
        DO i = 1, ct%ndelay
          dc = nd%nelim + i
          DO j = i, ct%ndelay
            ct%delay_val( j, i ) = nd%lcol( nd%nelim + j, dc )
          END DO
          DO k = 1, cm
            ct%delay_val( ct%ndelay + k, i ) = nd%lcol( nd%ncol + k, dc )
          END DO
        END DO
      END IF

!  End of subroutine SLBLT_extract_contrib

    END SUBROUTINE SLBLT_extract_contrib

!-*-*-*-*-*-*-*-  b u i l d _ c a c h e   S U B R O U T I N E  -*-*-*-*-*-*-*-*-

    SUBROUTINE build_cache( ch, pmap, cache )

!  Dummy arguments

      TYPE( SLBLT_dense_multifrontal_node ), INTENT( IN ) :: ch
      INTEGER( ip_ ), INTENT( IN ), DIMENSION( : ) :: pmap
      INTEGER( ip_ ), ALLOCATABLE, INTENT( INOUT ), DIMENSION( : ) :: cache

!  Local variables

      INTEGER( ip_ ) :: kk, ncc

      ncc = ch%symb_nrow - ch%symb_ncol
      IF ( ALLOCATED( cache ) ) DEALLOCATE( cache )
      ALLOCATE( cache( MAX( ncc, 1_ip_ ) ) )
      DO kk = 1, ncc
        cache( kk ) = pmap( ch%lists%rlist( ch%r0 + ch%symb_ncol + kk ) )
      END DO

!  End of subroutine build_cache

    END SUBROUTINE build_cache

! ===================== tree solves (per phase, multi-RHS) =============

!-*-*-*-*-*-  SLBLT_subtree_solve_fwd_delay   S U B R O U T I N E  -*-*-*-*-*-*-

    SUBROUTINE SLBLT_subtree_solve_fwd_delay( node, nnodes, nrhs, x, ldx )

!  Dummy arguments

      TYPE( SLBLT_dense_multifrontal_node ), INTENT( IN ),                     &
          DIMENSION( : ) :: node
      INTEGER( ip_ ), INTENT( IN ) :: nnodes, nrhs, ldx
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( ldx, * ) :: x

!  Local variables

      INTEGER( ip_ ) :: p
      INTEGER( ip_ ), ALLOCATABLE :: gl( : )
      REAL( rp_ ), ALLOCATABLE :: xf( :, : )

      DO p = 1, nnodes
        CALL gl_of( node( p ), gl )
        ALLOCATE( xf( node( p )%nrow, nrhs ) )
        CALL gather( x, ldx, gl, node( p )%nrow, nrhs, xf )
        CALL SLBLT_ldlt_app_solve_fwd( node( p )%nrow, node( p )%nelim,        &
                                       node( p )%lcol, node( p )%ldl, nrhs,    &
                                       xf, node( p )%nrow )
        CALL scatter( x, ldx, gl, node( p )%nrow, nrhs, xf )
        DEALLOCATE( xf, gl )
      END DO

!  End of subroutine SLBLT_subtree_solve_fwd_delay

    END SUBROUTINE SLBLT_subtree_solve_fwd_delay

!-*-*-*-*-*-  SLBLT_subtree_solve_diag_delay   S U B R O U T I N E  -*-*-*-*-*-

    SUBROUTINE SLBLT_subtree_solve_diag_delay( node, nnodes, nrhs, x, ldx )

!  Dummy arguments

      TYPE( SLBLT_dense_multifrontal_node ), INTENT( IN ),                     &
          DIMENSION( : ) :: node
      INTEGER( ip_ ), INTENT( IN ) :: nnodes, nrhs, ldx
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( ldx, * ) :: x

!  Local variables

      INTEGER( ip_ ) :: p
      INTEGER( ip_ ), ALLOCATABLE :: gl( : )
      REAL( rp_ ), ALLOCATABLE :: xe( :, : )

      DO p = 1, nnodes
        IF ( node( p )%nelim <= 0 ) CYCLE
        ALLOCATE( gl( node( p )%nelim ) )
        gl = node( p )%perm( 1 : node( p )%nelim )
        ALLOCATE( xe( node( p )%nelim, nrhs ) )
        CALL gather( x, ldx, gl, node( p )%nelim, nrhs, xe )
        CALL SLBLT_ldlt_app_solve_diag( node( p )%nelim, node( p )%d, nrhs,    &
                                        xe, node( p )%nelim )
        CALL scatter( x, ldx, gl, node( p )%nelim, nrhs, xe )
        DEALLOCATE( xe, gl )
      END DO

!  End of subroutine SLBLT_subtree_solve_diag_delay

    END SUBROUTINE SLBLT_subtree_solve_diag_delay

!-*-*-*-*-*-  SLBLT_subtree_solve_bwd_delay   S U B R O U T I N E  -*-*-*-*-*-*-

    SUBROUTINE SLBLT_subtree_solve_bwd_delay( node, nnodes, nrhs, x, ldx )

!  Dummy arguments

      TYPE( SLBLT_dense_multifrontal_node ), INTENT( IN ),                     &
          DIMENSION( : ) :: node
      INTEGER( ip_ ), INTENT( IN ) :: nnodes, nrhs, ldx
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( ldx, * ) :: x

!  Local variables

      INTEGER( ip_ ) :: p
      INTEGER( ip_ ), ALLOCATABLE :: gl( : )
      REAL( rp_ ), ALLOCATABLE :: xf( :, : )

      DO p = nnodes, 1, -1
        CALL gl_of( node( p ), gl )
        ALLOCATE( xf( node( p )%nrow, nrhs ) )
        CALL gather( x, ldx, gl, node( p )%nrow, nrhs, xf )
        CALL SLBLT_ldlt_app_solve_bwd( node( p )%nrow, node( p )%nelim,        &
                                       node( p )%lcol, node( p )%ldl, nrhs,    &
                                       xf, node( p )%nrow )
        CALL scatter( x, ldx, gl, node( p )%nrow, nrhs, xf )
        DEALLOCATE( xf, gl )
      END DO

!  End of subroutine SLBLT_subtree_solve_bwd_delay

    END SUBROUTINE SLBLT_subtree_solve_bwd_delay

!-*-*-*-*-*-*-*-*-*-*-  g l _ o f   S U B R O U T I N E  -*-*-*-*-*-*-*-*-*-*-*-

    SUBROUTINE gl_of( nd, gl )

!  Dummy arguments

      TYPE( SLBLT_dense_multifrontal_node ), INTENT( IN ) :: nd
      INTEGER( ip_ ), ALLOCATABLE, INTENT( INOUT ), DIMENSION( : ) :: gl

!  Local variables

      INTEGER( ip_ ) :: i

      IF ( ALLOCATED( gl ) ) DEALLOCATE( gl )
      ALLOCATE( gl( nd%nrow ) )
      DO i = 1, nd%ncol
        gl( i ) = nd%perm( i )
      END DO
      DO i = nd%ncol + 1, nd%nrow
        gl( i ) = nd%lists%rlist( nd%r0 + i - nd%ndelay_in )
      END DO

!  End of subroutine gl_of

    END SUBROUTINE gl_of

!-*-*-*-*-*-*-*-*-*-  g a t h e r   S U B R O U T I N E  -*-*-*-*-*-*-*-*-*-*-

    SUBROUTINE gather( x, ldx, gl, m, nrhs, xf )

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: ldx, m, nrhs
      INTEGER( ip_ ), INTENT( IN ), DIMENSION( : ) :: gl
      REAL( rp_ ), INTENT( IN ), DIMENSION( ldx, * ) :: x
      REAL( rp_ ), INTENT( OUT ), DIMENSION( m, nrhs ) :: xf

!  Local variables

      INTEGER( ip_ ) :: i, r

      DO r = 1, nrhs
        DO i = 1, m
          xf( i, r ) = x( gl( i ), r )
        END DO
      END DO

!  End of subroutine gather

    END SUBROUTINE gather

!-*-*-*-*-*-*-*-*-*-  s c a t t e r   S U B R O U T I N E  -*-*-*-*-*-*-*-*-*-*-

    SUBROUTINE scatter( x, ldx, gl, m, nrhs, xf )

!  Dummy arguments

      INTEGER( ip_ ), INTENT( IN ) :: ldx, m, nrhs
      INTEGER( ip_ ), INTENT( IN ), DIMENSION( : ) :: gl
      REAL( rp_ ), INTENT( INOUT ), DIMENSION( ldx, * ) :: x
      REAL( rp_ ), INTENT( IN ), DIMENSION( m, nrhs ) :: xf

!  Local variables

      INTEGER( ip_ ) :: i, r

      DO r = 1, nrhs
        DO i = 1, m
          x( gl( i ), r ) = xf( i, r )
        END DO
      END DO

!  End of subroutine scatter

    END SUBROUTINE scatter


!   ============================================================================
!   ============= extracted from SLBLT_NUMERIC_SUBTREE module ==================
!   ============================================================================

!  pure-Fortran CPU subtree for SLBLT: an implementation of the abstract
!  symbolic_subtree_base / numeric_subtree_base (see subtree.F90) that factors
!  and solves entirely in Fortran, using the verified multifrontal driver in
!  GALAHAD_SSIDS_factor_precision
!
!  it is a drop-in alternative to GALAHAD_SSIDS_numeric_subtree_precision.
!  slblt.F90 selects it at analyse time when the environment variable
!  GALAHAD_SLBLT_FORTRAN is set to 1.
!
!  Scope: serial LDL^T with threshold partial pivoting, delayed pivots and
!  foreign child_contrib (all unit-tested standalone). No OpenMP tasking and no
!  small-leaf-subtree specialisation (a performance optimisation, not needed for
!  correctness).

    FUNCTION construct_symbolic_subtree( n, sa, en, sptr, sparent, rptr,       &
                                         rlist, nptr, nlist, contrib_idx,      &
                                         control ) RESULT( this )
    CLASS( symbolic_subtree ), POINTER :: this
    INTEGER( ip_ ), INTENT( IN ) :: n, sa, en
    INTEGER( ip_ ), DIMENSION( * ), INTENT( IN ) :: sptr, sparent, rlist
    INTEGER( long_ ), DIMENSION( * ), INTENT( IN ) :: rptr, nptr
    INTEGER( long_ ), DIMENSION( 2, * ), INTENT( IN ) :: nlist
    INTEGER( ip_ ), DIMENSION( : ), INTENT( IN ) :: contrib_idx
    CLASS( SLBLT_control_type ), INTENT( IN ) :: control
    INTEGER( ip_ ) :: li, gi, ps, k, nrow, ci, tgt, nct
    INTEGER( long_ ) :: p0, r0, a0, na, dest0
    NULLIFY( this )
    ALLOCATE( this )
    this%n = n
    this%nnodes = en - sa

!  the lists of all the nodes of the subtree are held contiguously, so
!  find their total lengths, and the number of foreign contributions
!  received by the subtree

    nct = 0
    DO ci = 1, SIZE( contrib_idx )
      tgt = contrib_idx( ci ) - sa + 1
      IF ( tgt >= 1 .AND. tgt <= this%nnodes ) nct = nct + 1
    END DO
    ALLOCATE( this%nodes( this%nnodes ),                                       &
              this%lists%rlist( rptr( en ) - rptr( sa ) ),                     &
              this%lists%a_src( nptr( en ) - nptr( sa ) ),                     &
              this%lists%a_ai( nptr( en ) - nptr( sa ) ),                      &
              this%lists%a_aj( nptr( en ) - nptr( sa ) ),                      &
              this%lists%contribs( nct ) )
    r0 = 0
    a0 = 0
    DO li = 1, this%nnodes
      gi = sa + li - 1
      ASSOCIATE( nd => this%nodes( li ) )
      nd%symb_ncol = INT( sptr( gi + 1 ) - sptr( gi ), ip_ )
      nrow = INT( rptr( gi + 1 ) - rptr( gi ), ip_ )
      nd%symb_nrow = nrow
      nd%r0 = r0
      DO k = 1, nrow
        this%lists%rlist( r0 + k ) = rlist( rptr( gi ) + k - 1 )
      END DO
      r0 = r0 + nrow
      ps = sparent( gi )
      IF ( ps >= sa .AND. ps <= en - 1 ) THEN
        nd%parent = ps - sa + 1
      ELSE
        nd%parent = 0
      END IF
      na = nptr( gi + 1 ) - nptr( gi )
      nd%a0 = a0
      nd%na = na
      p0 = nptr( gi ) ! 1-based start into nlist columns
      DO k = 1, INT( na, ip_ )
        this%lists%a_src( a0 + k ) = nlist( 1, p0 + k - 1 )
        dest0 = nlist( 2, p0 + k - 1 ) - 1 ! 0-based front linear index
        this%lists%a_aj( a0 + k ) = INT( dest0 / nrow, ip_ ) + 1
        this%lists%a_ai( a0 + k )                                              &
          = INT( MOD( dest0, INT( nrow, long_ ) ), ip_ ) + 1
      END DO
      a0 = a0 + na
      END ASSOCIATE
    END DO

!  record the foreign contribution targets, those of each node in
!  increasing order of their ids: count them, find where each node's
!  list starts, and fill the lists in

    DO ci = 1, SIZE( contrib_idx )
      tgt = contrib_idx( ci ) - sa + 1
      IF ( tgt >= 1 .AND. tgt <= this%nnodes )                                 &
        this%nodes( tgt )%nc = this%nodes( tgt )%nc + 1
    END DO
    k = 0
    DO li = 1, this%nnodes
      this%nodes( li )%c0 = k
      k = k + this%nodes( li )%nc
      this%nodes( li )%nc = 0
    END DO
    DO ci = 1, SIZE( contrib_idx )
      tgt = contrib_idx( ci ) - sa + 1
      IF ( tgt >= 1 .AND. tgt <= this%nnodes ) THEN
        this%nodes( tgt )%nc = this%nodes( tgt )%nc + 1
        this%lists%contribs( this%nodes( tgt )%c0 + this%nodes( tgt )%nc ) = ci
      END IF
    END DO
    END FUNCTION construct_symbolic_subtree

    SUBROUTINE symbolic_cleanup( this )
    CLASS( symbolic_subtree ), INTENT( INOUT ) :: this
    IF ( ALLOCATED( this%nodes ) ) DEALLOCATE( this%nodes )
    IF ( ALLOCATED( this%lists%rlist ) ) DEALLOCATE( this%lists%rlist )
    IF ( ALLOCATED( this%lists%a_src ) ) DEALLOCATE( this%lists%a_src )
    IF ( ALLOCATED( this%lists%a_ai ) ) DEALLOCATE( this%lists%a_ai )
    IF ( ALLOCATED( this%lists%a_aj ) ) DEALLOCATE( this%lists%a_aj )
    IF ( ALLOCATED( this%lists%contribs ) )                                    &
      DEALLOCATE( this%lists%contribs )
    END SUBROUTINE symbolic_cleanup

!  free a contribution block produced by get_contrib (Fortran allocations).
!  Frees the contribution block; called from contrib_iface

    SUBROUTINE free_contrib( fcontrib )
    TYPE( contrib_type ), INTENT( INOUT ) :: fcontrib
    IF ( ASSOCIATED( fcontrib%val ) ) DEALLOCATE( fcontrib%val )
    IF ( ASSOCIATED( fcontrib%rlist ) ) DEALLOCATE( fcontrib%rlist )
    IF ( ASSOCIATED( fcontrib%delay_perm ) ) DEALLOCATE( fcontrib%delay_perm )
    IF ( ASSOCIATED( fcontrib%delay_val ) ) DEALLOCATE( fcontrib%delay_val )
    fcontrib%n = 0
    END SUBROUTINE free_contrib

    FUNCTION factor( this, posdef, aval, child_contrib, control, inform,       &
                     scaling )

!  factorize the matrix

    CLASS( numeric_subtree_base ), POINTER :: factor
    CLASS( symbolic_subtree ), TARGET, INTENT( INOUT ) :: this
    LOGICAL, INTENT( IN ) :: posdef
    REAL( rp_ ), DIMENSION( * ), TARGET, INTENT( IN ) :: aval
    TYPE( contrib_type ), DIMENSION( : ), TARGET,                              &
                          INTENT( INOUT ) :: child_contrib
    TYPE( SLBLT_control_type ), INTENT( IN ) :: control
    TYPE( SLBLT_inform_type ), INTENT( INOUT ) :: inform
    REAL( rp_ ), DIMENSION( * ), TARGET, OPTIONAL, INTENT( IN ) :: scaling
    TYPE( numeric_subtree ), POINTER :: fac
    TYPE( SLBLT_subtree_contrib_type ), ALLOCATABLE :: contribs(:)
    INTEGER( ip_ ) :: li, k, st, nb
    LOGICAL :: ok, aok
    NULLIFY( factor )
    ALLOCATE( fac, STAT = st ); IF ( st /= 0 ) GO TO 10
    fac%symbolic => this
    fac%n = this%n
    fac%nnodes = this%nnodes
    fac%posdef = posdef
    ALLOCATE( fac%fnode( this%nnodes ), STAT = st ); IF ( st /= 0 ) GO TO 10

!  build numeric nodes from the symbolic template; the values of A are
!  assembled from aval during the factorization

    DO li = 1, this%nnodes
      ASSOCIATE( t => this%nodes( li ), fn => fac%fnode( li ) )
      fn%symb_ncol = t%symb_ncol
      fn%symb_nrow = t%symb_nrow
      fn%parent = t%parent
      fn%lists => this%lists
      fn%r0 = t%r0
      fn%a0 = t%a0
      fn%na = t%na
      fn%c0 = t%c0
      fn%nc = t%nc
      END ASSOCIATE
    END DO

!  convert incoming child contributions

      ALLOCATE( contribs( SIZE( child_contrib ) ), STAT = st )
      IF ( st /= 0 ) GO TO 10
      DO k = 1, SIZE( child_contrib )
        CALL import_contrib( child_contrib( k ), contribs( k ) )
      END DO

!  pivot_method encoded in nb for factor_node_indef: nb=0 -> unblocked TPP;
!  nb>0 -> APP_BLOCK at |nb| = block_size (default 256, inner 32 via
!  recursion); nb<0 -> APP_AGGRESSIVE (optimistic unpivoted-first) at |nb|

      IF ( control%pivot_method == PIVOT_METHOD_TPP ) THEN
         nb = 0_ip_
      ELSE IF ( control%pivot_method == PIVOT_METHOD_APP_AGGRESIVE ) THEN
         nb = - MAX( 1_ip_, control%block_size )
      ELSE
         nb = MAX( 1_ip_, control%block_size )
      END IF

!  the pivot threshold u is restricted to [EPSILON, 0.5]; values outside
!  this range are replaced by the nearer end point. The minimum pivot
!  size small is at least TINY, so that exact zero pivots are always
!  recognised (the kernels test ABS( pivot ) < small)

      CALL SLBLT_factor_subtree_delay( fac%fnode, this%nnodes, this%n,         &
        control%action,                                                        &
        MIN( 0.5_rp_, MAX( control%relative_pivot_tolerance,                   &
                           EPSILON( 1.0_rp_ ) ) ),                             &
        MAX( control%absolute_pivot_tolerance, TINY( 1.0_rp_ ) ), nb, posdef,  &
        ok, contribs, aval = aval, scaling = scaling,                          &
        small_subtree_threshold = control%small_subtree_threshold,             &
        failed_tpp = control%failed_pivot_method <= FAILED_PIVOT_METHOD_TPP,   &
        alloc_ok = aok, panel_width = control%panel_width,                     &
        release_threshold = control%memory_release_threshold )
      IF ( .NOT. aok ) THEN
        inform%status = GALAHAD_error_allocate ! out of memory during factor
      ELSE IF ( .NOT. ok ) THEN
        IF ( posdef ) THEN
          inform%status = GALAHAD_error_inertia
        ELSE
          inform%status = GALAHAD_error_singular
        END IF
      END IF
      CALL accumulate_stats( fac, inform )
      factor => fac
      RETURN
 10   CONTINUE
      inform%status = GALAHAD_error_allocate
      inform%alloc_status = st
      IF ( ASSOCIATED( fac ) ) DEALLOCATE( fac )
    END FUNCTION factor

    SUBROUTINE accumulate_stats( fac, inform )

!  populate inform statistics (pivot counts, rank, factor size) from the
!  factored nodes

    TYPE( numeric_subtree ), INTENT( IN ) :: fac
    TYPE( SLBLT_inform_type ), INTENT( INOUT ) :: inform
    INTEGER( ip_ ) :: li, i, k, nneg, ntwo, ndel, nzero, nfst, nsnd
    REAL( rp_ ) :: d11, d21, d22, det
    LOGICAL :: is1x1
    nneg = 0; ntwo = 0; ndel = 0; nzero = 0; nfst = 0; nsnd = 0
    DO li = 1, fac%nnodes
      ASSOCIATE( fn => fac%fnode( li ) )
      ndel = ndel + fn%ndelay_out
      nfst = nfst + fn%nfirst
      nsnd = nsnd + fn%nsecond

!  L factor entries and flops: column j (0-based) of the nelim eliminated
!  columns has nrow-j sub/diagonal entries -> triangular count

      inform%num_factor = inform%num_factor                                    &
        + INT( fn%nelim, long_ ) * INT( fn%nrow, long_ )                       &
        - ( INT( fn%nelim, long_ ) * INT( fn%nelim - 1, long_ ) ) / 2_long_
      DO k = 0, fn%nelim - 1
         inform%num_flops = inform%num_flops + INT( fn%nrow - k, long_ ) ** 2
      END DO
      i = 0
      DO WHILE ( i < fn%nelim )
        is1x1 = ( i + 1 == fn%nelim )
        IF ( .NOT. is1x1 ) is1x1 = ieee_is_finite_local( fn%d( 2 * i  +3 ) )
        IF ( is1x1 ) THEN
          d11 = fn%d( 2 * i + 1 )
          IF ( d11 == 0.0_rp_ ) THEN
            nzero = nzero + 1
          ELSE IF ( d11 < 0.0_rp_ ) THEN
            nneg = nneg + 1
          END IF
          i = i + 1
        ELSE
          ntwo = ntwo + 1
          d11 = fn%d( 2 * i + 1 ); d21 = fn%d( 2 * i + 2 )
          d22 = fn%d( 2 * i + 4 )
          det = d11 * d22 - d21 * d21 ! det of D^{-1} (same sign as det D)
          IF ( det < 0.0_rp_ ) THEN
             nneg = nneg + 1 ! indefinite 2x2: one negative
          ELSE IF ( d11 + d22 < 0.0_rp_ ) THEN
             nneg = nneg + 2 ! both negative (trace<0)
          END IF
          i = i + 2
        END IF
      END DO
      END ASSOCIATE
    END DO

!  thread_inform is fresh (0); reduce() sums these into the global inform,
!  whose matrix_rank starts at n (set by analyse) -- so subtract num_zero

    inform%matrix_rank = inform%matrix_rank - nzero
    inform%num_neg     = inform%num_neg   + nneg
    inform%num_two     = inform%num_two   + ntwo
    inform%num_delay   = inform%num_delay + ndel
    inform%not_first_pass  = inform%not_first_pass  + nfst
    inform%not_second_pass = inform%not_second_pass + nsnd
    END SUBROUTINE accumulate_stats

    SUBROUTINE import_contrib( c, ct )

!  contrib_type (GALAHAD interchange) -> SLBLT_subtree_contrib_type
!  (driver form)

    TYPE( contrib_type ), INTENT( IN )  :: c
    TYPE( SLBLT_subtree_contrib_type ), INTENT( OUT ) :: ct
    INTEGER( ip_ ) :: i, j
    ct%cn = c%n
    ct%ndelay = c%ndelay
    IF ( c%n > 0 ) THEN
      ALLOCATE( ct%rlist( c%n ) ); ct%rlist = c%rlist( 1:c%n )
      ALLOCATE( ct%val( c%n, c%n ) )
      DO i = 1, c%n
        DO j = 1, c%n
          ct%val( j, i ) = c%val( ( i - 1 )*c%ldval + j )
        END DO
      END DO
    END IF
    IF ( c%ndelay > 0 ) THEN
      ALLOCATE( ct%delay_perm( c%ndelay ) )
      ct%delay_perm = c%delay_perm( 1:c%ndelay )
      ALLOCATE( ct%delay_val( c%lddelay, c%ndelay ) )
      DO i = 1, c%ndelay
        DO j = 1, c%lddelay
          ct%delay_val( j, i ) = c%delay_val( ( i - 1 ) * c%lddelay + j )
        END DO
      END DO
    END IF
    END SUBROUTINE import_contrib

    SUBROUTINE numeric_cleanup( this )
    CLASS( numeric_subtree ), INTENT( INOUT ) :: this
    IF ( ALLOCATED( this%fnode ) ) DEALLOCATE( this%fnode )
    NULLIFY( this%symbolic )
    END SUBROUTINE numeric_cleanup

    FUNCTION get_contrib( this )
    TYPE( contrib_type ) :: get_contrib
    CLASS( numeric_subtree ), INTENT( IN ) :: this
    TYPE( SLBLT_subtree_contrib_type ) :: ct
    INTEGER( ip_ ) :: root, li, i, j, cm
    root = 0
    DO li = 1, this%nnodes
       IF ( this%fnode( li )%parent == 0 ) root = li
    END DO
    CALL SLBLT_extract_contrib( this%fnode( root ), ct )
    cm = ct%cn
    get_contrib%n = cm
    get_contrib%ndelay = ct%ndelay
    get_contrib%posdef = this%posdef
    IF ( cm > 0 ) THEN
      get_contrib%ldval = cm
      ALLOCATE( get_contrib%val( cm*cm ) )
      DO i = 1, cm
        DO j = 1, cm
          get_contrib%val( ( i - 1 ) * cm + j ) = ct%val( j, i )
        END DO
      END DO
      ALLOCATE( get_contrib%rlist( cm ) ); get_contrib%rlist = ct%rlist
    END IF
    IF ( ct%ndelay > 0 ) THEN
      get_contrib%lddelay = ct%ndelay + cm
      ALLOCATE( get_contrib%delay_perm( ct%ndelay ) )
      get_contrib%delay_perm = ct%delay_perm
      ALLOCATE( get_contrib%delay_val( ( ct%ndelay + cm )*ct%ndelay ) )
      DO i = 1, ct%ndelay
        DO j = 1, ct%ndelay + cm
          get_contrib%delay_val( ( i - 1 )*( ct%ndelay + cm ) + j )            &
             = ct%delay_val( j, i )
        END DO
      END DO
    ELSE
      NULLIFY( get_contrib%delay_perm )
      NULLIFY( get_contrib%delay_val )
    END IF
    END FUNCTION get_contrib

    SUBROUTINE solve_fwd( this, nrhs, x, ldx, inform )
    CLASS( numeric_subtree ), INTENT( INOUT ) :: this
    INTEGER( ip_ ), INTENT( IN ) :: nrhs
    REAL( rp_ ), DIMENSION( * ), INTENT( INOUT ) :: x
    INTEGER( ip_ ), INTENT( IN ) :: ldx
    TYPE( SLBLT_inform_type ), INTENT( INOUT ) :: inform
    CALL SLBLT_subtree_solve_fwd_delay( this%fnode, this%nnodes, nrhs, x, ldx )
    END SUBROUTINE solve_fwd

    SUBROUTINE solve_diag( this, nrhs, x, ldx, inform )
    CLASS( numeric_subtree ), INTENT( INOUT ) :: this
    INTEGER( ip_ ), INTENT( IN ) :: nrhs
    REAL( rp_ ), DIMENSION( * ), INTENT( INOUT ) :: x
    INTEGER( ip_ ), INTENT( IN ) :: ldx
    TYPE( SLBLT_inform_type ), INTENT( INOUT ) :: inform
    CALL SLBLT_subtree_solve_diag_delay( this%fnode, this%nnodes, nrhs, x, ldx )
    END SUBROUTINE solve_diag

    SUBROUTINE solve_diag_bwd( this, nrhs, x, ldx, inform )
    CLASS( numeric_subtree ), INTENT( INOUT ) :: this
    INTEGER( ip_ ), INTENT( IN ) :: nrhs
    REAL( rp_ ), DIMENSION( * ), INTENT( INOUT ) :: x
    INTEGER( ip_ ), INTENT( IN ) :: ldx
    TYPE( SLBLT_inform_type ), INTENT( INOUT ) :: inform
    CALL SLBLT_subtree_solve_diag_delay( this%fnode, this%nnodes, nrhs, x, ldx )
    CALL SLBLT_subtree_solve_bwd_delay( this%fnode, this%nnodes, nrhs, x, ldx )
    END SUBROUTINE solve_diag_bwd

    SUBROUTINE solve_bwd( this, nrhs, x, ldx, inform )
    CLASS( numeric_subtree ), INTENT( INOUT ) :: this
    INTEGER( ip_ ), INTENT( IN ) :: nrhs
    REAL( rp_ ), DIMENSION( * ), INTENT( INOUT ) :: x
    INTEGER( ip_ ), INTENT( IN ) :: ldx
    TYPE( SLBLT_inform_type ), INTENT( INOUT ) :: inform
    CALL SLBLT_subtree_solve_bwd_delay( this%fnode, this%nnodes, nrhs, x, ldx )
    END SUBROUTINE solve_bwd

    SUBROUTINE solve_sqrt_diag( this, nrhs, x, ldx, inform )

!  positive-definite factors are stored as L D L^T with unit L, where
!  d(2i-1) = 1 / L_ii^2 holds D^{-1} (see chol_factor_node). The Cholesky
!  factor is L D^{1/2}, so a forward or backward partial solve with it
!  needs an extra multiplication by D^{-1/2} = sqrt( d(2i-1) ), applied
!  here to each eliminated variable (indexed through perm, as in the
!  diagonal solve)

    CLASS( numeric_subtree ), INTENT( INOUT ) :: this
    INTEGER( ip_ ), INTENT( IN ) :: nrhs
    REAL( rp_ ), DIMENSION( * ), INTENT( INOUT ) :: x
    INTEGER( ip_ ), INTENT( IN ) :: ldx
    TYPE( SLBLT_inform_type ), INTENT( INOUT ) :: inform
    INTEGER( ip_ ) :: li, i, r, k
    REAL( rp_ ) :: s
    DO li = 1, this%nnodes
      ASSOCIATE( fn => this%fnode( li ) )
      DO i = 1, fn%nelim
        s = SQRT( fn%d( 2 * i - 1 ) )
        k = fn%perm( i )
        DO r = 0, nrhs - 1
          x( r * ldx + k ) = s * x( r * ldx + k )
        END DO
      END DO
      END ASSOCIATE
    END DO
    END SUBROUTINE solve_sqrt_diag

!  d(1:npiv) receives the Cholesky diagonal of the npiv pivots of the
!  subtree, in pivot order

    SUBROUTINE numeric_enquire_posdef( this, d, npiv )
    CLASS( numeric_subtree ), INTENT( IN ) :: this
    REAL( rp_ ), DIMENSION( * ), INTENT( OUT ) :: d
    INTEGER( ip_ ), INTENT( OUT ) :: npiv
    INTEGER( ip_ ) :: li, i, kk

!  return the Cholesky diagonal L_ii, not the pivot L_ii^2.
!  chol_factor_node stores d(2i-1) = 1/L_ii^2, so L_ii = sqrt( 1/d(2i-1) ).

    kk = 0
    DO li = 1, this%nnodes
      ASSOCIATE( fn => this%fnode( li ) )
      DO i = 1, fn%nelim
        kk = kk + 1
        IF ( fn%d( 2 * i - 1 ) /= 0.0_rp_ ) THEN
          d( kk ) = SQRT( 1.0_rp_ / fn%d( 2 * i - 1 ) )
        ELSE
          d( kk ) = 0.0_rp_
        END IF
      END DO
      END ASSOCIATE
    END DO
    npiv = kk
    END SUBROUTINE numeric_enquire_posdef

!  the pivots of the subtree follow the piv pivots of the previous subtrees.
!  piv_order( i ) receives the position, from piv + 1, of the variable i
!  (indexed globally) in the pivot sequence, negative for a 2x2 pivot, and
!  d( 2*k-1 : 2*k ) the entries of D^{-1} of its k-th pivot. On exit, piv
!  is increased by the number of pivots of the subtree

    SUBROUTINE numeric_enquire_indef( this, piv, piv_order, d )
    CLASS( numeric_subtree ), INTENT( IN ) :: this
    INTEGER( ip_ ), INTENT( INOUT ) :: piv
    INTEGER( ip_ ), DIMENSION( * ), INTENT( INOUT ), OPTIONAL :: piv_order
    REAL( rp_ ), DIMENSION( * ), INTENT( OUT ), OPTIONAL :: d
    INTEGER( ip_ ) :: li, i, dk
    LOGICAL :: is1x1
    dk = 0
    DO li = 1, this%nnodes
      ASSOCIATE( fn => this%fnode( li ) )
      i = 0
      DO WHILE ( i < fn%nelim )
        is1x1 = ( i + 1 == fn%nelim )
        IF ( .NOT. is1x1 ) is1x1 = ieee_is_finite_local( fn%d( 2 * i + 3 ) )
        IF ( is1x1 ) THEN
          piv = piv + 1
          IF ( PRESENT( piv_order ) ) piv_order( fn%perm( i + 1 ) ) = piv
          IF ( PRESENT( d ) ) THEN
            d( dk+1 ) = fn%d( 2 * i + 1 ); d( dk+2 ) = 0.0_rp_; dk = dk + 2
          END IF
          i = i + 1
        ELSE
          IF ( PRESENT( piv_order ) ) THEN
            piv_order( fn%perm( i + 1 ) ) = - ( piv + 1 )
            piv_order( fn%perm( i + 2 ) ) = - ( piv + 2 )
          END IF
          piv = piv + 2
          IF ( PRESENT( d ) ) THEN
            d( dk + 1 ) = fn%d( 2 * i + 1 ); d( dk + 2 ) = fn%d( 2 * i + 2 )
            d( dk + 3 ) = fn%d( 2 * i + 4 ); d( dk + 4 ) = 0.0_rp_; dk = dk + 4
          END IF
          i = i + 2
        END IF
      END DO
      END ASSOCIATE
    END DO
    END SUBROUTINE numeric_enquire_indef

!  d( 2*k-1 : 2*k ) holds the entries of D^{-1} of the k-th pivot of the
!  subtree, and npiv receives the number of pivots of the subtree

    SUBROUTINE numeric_alter( this, d, npiv )
    CLASS( numeric_subtree ), INTENT( INOUT ) :: this
    REAL( rp_ ), DIMENSION( * ), INTENT( IN ) :: d
    INTEGER( ip_ ), INTENT( OUT ) :: npiv
    INTEGER( ip_ ) :: li, i, dk
    LOGICAL :: is1x1
    dk = 0
    DO li = 1, this%nnodes
      ASSOCIATE( fn => this%fnode( li ) )
      i = 0
      DO WHILE ( i < fn%nelim )
        is1x1 = ( i + 1 == fn%nelim )
        IF ( .NOT. is1x1 ) is1x1 = ieee_is_finite_local( fn%d( 2 * i + 3 ) )
        IF ( is1x1 ) THEN
          fn%d( 2 * i + 1 ) = d( dk + 1 ); dk = dk + 2
          i = i + 1
        ELSE
          fn%d( 2 * i + 1 ) = d( dk + 1 ); fn%d( 2 * i + 2 ) = d( dk + 2 )
          fn%d( 2 * i + 4 ) = d( dk + 3 ); dk = dk + 4
          i = i + 2
        END IF
      END DO
      END ASSOCIATE
    END DO
    npiv = dk / 2
    END SUBROUTINE numeric_alter

    LOGICAL FUNCTION ieee_is_finite_local( v ) RESULT( f )
    USE, INTRINSIC :: ieee_arithmetic, ONLY : ieee_is_finite
    REAL( rp_ ), INTENT( IN ) :: v
    f = ieee_is_finite( v )
    END FUNCTION ieee_is_finite_local

!   ============================================================================
!   =================== extracted from SSIDS_AKEEP module ======================
!   ============================================================================
!   ============= define slblt_akeep type and associated procedures ============
!   ============================================================================

!-*-  G A L A H A D -  S L B L T _ F R E E _ A K E E P  S U B R O U T I N E  -*-

    SUBROUTINE free_akeep( akeep, flag )

!  free all allocated components of the type akeep

    CLASS( slblt_akeep_type ), INTENT( INOUT ) :: akeep
    INTEGER( ip_ ), INTENT( OUT ) :: flag

!  local variables

    INTEGER( ip_ ) :: i, st

    flag = 0

    DEALLOCATE( akeep%part, STAT = st )
    IF ( ALLOCATED( akeep%subtree ) ) THEN
      DO i = 1, SIZE( akeep%subtree )
        IF ( ASSOCIATED( akeep%subtree( i )%ptr ) ) THEN
          CALL akeep%subtree( i )%ptr%cleanup(  )
          DEALLOCATE( akeep%subtree( i )%ptr )
          NULLIFY( akeep%subtree( i )%ptr )
        END IF
      END DO
      DEALLOCATE( akeep%subtree, STAT = st )
    END IF
!  deallocate each component separately: in a single multi-object DEALLOCATE,
!  an unallocated component raises an error that may leave the remaining
!  components allocated (as gfortran does), so a later analyse would fail

    DEALLOCATE( akeep%contrib_ptr, STAT = st )
    DEALLOCATE( akeep%contrib_idx, STAT = st )
    DEALLOCATE( akeep%invp, STAT = st )
    DEALLOCATE( akeep%nlist, STAT = st )
    DEALLOCATE( akeep%nptr, STAT = st )
    DEALLOCATE( akeep%rlist, STAT = st )
    DEALLOCATE( akeep%rptr, STAT = st )
    DEALLOCATE( akeep%sparent, STAT = st )
    DEALLOCATE( akeep%sptr, STAT = st )
    DEALLOCATE( akeep%ptr, STAT = st )
    DEALLOCATE( akeep%row, STAT = st )
    DEALLOCATE( akeep%map, STAT = st )
    DEALLOCATE( akeep%scaling, STAT = st )
    DEALLOCATE( akeep%topology, STAT = st )
    RETURN

    END SUBROUTINE free_akeep

!-*-*-  G A L A H A D - S L B L T _ final _ akeep  S U B R O U T I N E  -*-*-

    SUBROUTINE final_akeep( akeep )

!  finalizer for SLBLT_akeep_type. Ensures the symbolic subtrees (reached
!  only through the akeep%subtree pointer array) are destroyed whenever an akeep
!  is deallocated, reset by an INTENT( OUT ) argument, or goes out of scope.
!  Without this, Fortran deallocates the pointer array but not its targets,
!  leaking the objects. free_akeep is guarded by ASSOCIATED/ALLOCATED, so
!  running it again after an explicit SLBLT_free is a safe no-op.

    TYPE( slblt_akeep_type ), INTENT( INOUT ) :: akeep

!  local variables

    INTEGER( ip_ ) :: flag

    CALL free_akeep( akeep, flag )
    RETURN

    END SUBROUTINE final_akeep

!   ============================================================================
!   =================== extracted from SSIDS_FKEEP module ======================
!   ============================================================================
!   ====== define slblt_fkeep type and associated procedures (CPU version) =====
!   ============================================================================

!-*-*-  G A L A H A D -  S L B L T _ inner _ factor  S U B R O U T I N E  -*-*-

     SUBROUTINE inner_factor( fkeep, akeep, val, control, inform )
     IMPLICIT none
     TYPE( SLBLT_akeep_type ), INTENT( IN ) :: akeep
     CLASS( SLBLT_fkeep_type ), TARGET, INTENT( INOUT ) :: fkeep
     REAL( KIND = rp_ ), DIMENSION( * ), TARGET, INTENT( IN ) :: val
     TYPE( SLBLT_control_type ), INTENT( IN ) :: control
     TYPE( SLBLT_inform_type ), INTENT( INOUT ) :: inform

!  local variables

     INTEGER( KIND = ip_ ) :: i, numa_region, exec_loc, my_loc
     INTEGER( KIND = ip_ ) :: total_threads, to_launch, thread_num
     INTEGER( KIND = i4_ ) :: nth ! Number of threads within a region
     INTEGER( KIND = C_INT ) :: blas_threads_old
     LOGICAL :: abort, all_region
     TYPE( contrib_type ), DIMENSION( : ), ALLOCATABLE :: child_contrib
!  one inform per subtree: subtrees in the same NUMA region are factorized
!  as concurrent tasks, so a shared per-region inform would be updated by
!  several tasks at once and lose counts (e.g. num_neg). Each subtree task
!  writes only its own entry, and all entries are reduced afterwards

     TYPE( slblt_inform_type ), DIMENSION( : ), ALLOCATABLE :: subtree_inform

!  begin profile trace (noop if not enabled)

     blas_threads_old = - 1

!  allocate space for subtrees

     ALLOCATE( fkeep%subtree( akeep%nparts ), STAT = inform%alloc_status )
     IF ( inform%alloc_status /= 0 ) GO TO 200

!  determine resources

     total_threads = 0
     DO i = 1, SIZE( akeep%topology )
       total_threads = total_threads + akeep%topology( i )%nproc
     END DO

!  when more than one thread is used, restrict the number of threads that
!  the BLAS may use (see control%blas_threads), and record the previous
!  number, to be restored on exit

     IF ( total_threads > 1 .AND. control%blas_threads > 0 )                   &
       blas_threads_old                                                        &
         = SLBLT_blas_threads( INT( control%blas_threads, KIND = C_INT ) )

     ! CALL subtree factor routines
     allocate( child_contrib( akeep%nparts ), STAT = inform%alloc_status )
     IF ( inform%alloc_status /= 0 ) GO TO 200

!  split into numa regions; parallelism within a region is responsibility
!  of subtrees

     to_launch = SIZE( akeep%topology )
     ALLOCATE( subtree_inform( akeep%nparts ), STAT = inform%alloc_status )
     IF ( inform%alloc_status /= 0 ) GO TO 200
     all_region = .FALSE.

!$omp parallel proc_bind( spread ) num_threads( to_launch )                    &
!$omp    default( none )                                                       &
!$omp    private( abort, i, exec_loc, numa_region, my_loc, thread_num )        &
!$omp    private( nth )                                                        &
!$omp    shared( akeep, fkeep, val, control, subtree_inform, child_contrib,    &
!$omp           all_region )                                                   &
!$omp    if ( to_launch.gt.1 )

     thread_num = 0
!$  thread_num = omp_get_thread_num( )
     numa_region = MOD( thread_num, SIZE( akeep%topology ) ) + 1
     my_loc = thread_num + 1

!  control number of inner threads for this NUMA region

     nth = INT( akeep%topology( numa_region )%nproc, i4_ )

!$   CALL omp_set_num_threads( int( nth ) )

!  split into threads for this NUMA region

     exec_loc = - 1 ! avoid compiler warning re uninitialized
     abort = .FALSE.

!$omp parallel proc_bind( close ) default( shared ) &
!$omp    num_threads( nth ) &
!$omp    if ( my_loc.le.size( akeep%topology ) )

!$omp single
!$omp taskgroup

     DO i = 1, akeep%nparts
       exec_loc = akeep%subtree( i )%exec_loc
       IF ( numa_region == 1 .AND. exec_loc == -1 ) all_region = .TRUE.
       IF ( exec_loc /= my_loc ) CYCLE

!$omp task untied default( shared ) firstprivate( i, exec_loc ) &
!$omp    if ( my_loc.le.size( akeep%topology ) )
       IF ( abort ) GO TO 10
       IF ( ALLOCATED( fkeep%scaling ) ) THEN
         fkeep%subtree( i )%ptr                                                &
           => akeep%subtree( i )%ptr%factor( fkeep%pos_def, val,               &
                child_contrib( akeep%contrib_ptr( i ) :                        &
                               akeep%contrib_ptr( i + 1 ) - 1 ),               &
                control, subtree_inform( i ), scaling = fkeep%scaling )
       ELSE
         fkeep%subtree( i )%ptr                                                &
           => akeep%subtree( i )%ptr%factor( fkeep%pos_def, val,               &
                child_contrib( akeep%contrib_ptr( i ) :                        &
                               akeep%contrib_ptr( i + 1 ) - 1 ),               &
                control, subtree_inform( i ) )
       END IF
       IF ( subtree_inform( i )%status < 0 ) THEN
         abort = .TRUE.
         GO TO 10
! !$omp    cancel taskgroup
       END IF

 ! there is a parent subtree to contribute to

       IF ( akeep%contrib_idx( i ) <= akeep%nparts ) THEN
         child_contrib( akeep%contrib_idx( i ) )                               &
            = fkeep%subtree( i )%ptr%get_contrib(  )
!$omp    flush
         child_contrib( akeep%contrib_idx( i ) )%ready = .TRUE.
       END IF
 10    CONTINUE ! jump target for abort
!$omp end task
     END DO

!$omp end taskgroup
!$omp end single
!$omp end parallel
!$omp end parallel

     DO i = 1, SIZE( subtree_inform )
       CALL inform%reduce( subtree_inform( i ) )
     END DO
     IF ( inform%status < 0 ) GO TO 100 ! cleanup and exit

!  at least some all region subtrees exist

     IF ( all_region ) THEN

!$omp parallel num_threads( total_threads ) default( shared )
!$omp single
       DO i = 1, akeep%nparts
         exec_loc = akeep%subtree( i )%exec_loc
         IF ( exec_loc /= - 1 ) CYCLE
         IF ( ALLOCATED( fkeep%scaling ) ) THEN
           fkeep%subtree( i )%ptr                                              &
             => akeep%subtree( i )%ptr%factor( fkeep%pos_def, val,             &
                  child_contrib( akeep%contrib_ptr( i ) :                      &
                                 akeep%contrib_ptr( i + 1 ) - 1 ),             &
                  control, inform, scaling=fkeep%scaling )
         ELSE
           fkeep%subtree( i )%ptr                                              &
             => akeep%subtree( i )%ptr%factor( fkeep%pos_def, val,             &
                  child_contrib( akeep%contrib_ptr( i ) :                      &
                                 akeep%contrib_ptr( i + 1 ) - 1 ),             &
                  control, inform )
         END IF
         IF ( akeep%contrib_idx( i ) > akeep%nparts ) CYCLE ! part is a root
         child_contrib( akeep%contrib_idx( i ) )                               &
           = fkeep%subtree( i )%ptr%get_contrib( )
!$omp    flush
         child_contrib( akeep%contrib_idx( i ) )%ready = .TRUE.
       END DO
!$omp end single
!$omp end parallel
     END IF

!  cleanup and exit. Each child contribution block (made by get_contrib) has
!  been copied by its parent subtree, so all of them can now be released;
!  entries never set have null pointers and are skipped by free_contrib

 100 CONTINUE
     IF ( ALLOCATED( child_contrib ) ) THEN
       DO i = 1, SIZE( child_contrib )
         CALL free_contrib( child_contrib( i ) )
       END DO
     END IF

!  restore the number of threads used by the BLAS

     IF ( blas_threads_old > 0 )                                               &
       blas_threads_old = SLBLT_blas_threads( blas_threads_old )

     RETURN

 200 CONTINUE
     inform%status = GALAHAD_error_allocate
     GO TO 100 ! cleanup and exit
     RETURN

     END SUBROUTINE inner_factor

!-*-*-  G A L A H A D -  S L B L T _ inner _ solve  S U B R O U T I N E  -*-*-

     SUBROUTINE inner_solve( local_job, nrhs, x, ldx, akeep, fkeep, inform )
     TYPE( slblt_akeep_type ), INTENT( IN ) :: akeep
     CLASS( slblt_fkeep_type ), INTENT( INOUT ) :: fkeep
     INTEGER( KIND = ip_ ), INTENT( INOUT ) :: local_job
     INTEGER( KIND = ip_ ), INTENT( IN ) :: nrhs
     INTEGER( KIND = ip_ ), INTENT( IN ) :: ldx
     REAL( KIND = rp_ ), DIMENSION( ldx, nrhs ), TARGET, INTENT( INOUT ) :: x
     TYPE( slblt_inform_type ), INTENT( INOUT ) :: inform

!  local variables

     INTEGER( KIND = ip_ ) :: i, r, part
     INTEGER( KIND = ip_ ) :: n
     REAL( KIND = rp_ ), DIMENSION( : , : ), ALLOCATABLE :: x2

     n = akeep%n

     ALLOCATE( x2( n, nrhs ), STAT = inform%alloc_status )
     IF ( inform%alloc_status /= 0 ) GO TO 100

!  permute/scale

     IF ( ALLOCATED( fkeep%scaling ) .AND.                                     &
           ( local_job == SLBLT_SOLVE_JOB_ALL .OR.                             &
             local_job == SLBLT_SOLVE_JOB_FWD ) ) THEN

!  copy and scale

       DO r = 1, nrhs
         DO i = 1, n
           x2( i, r ) = x( akeep%invp( i ), r ) * fkeep%scaling( i )
         END DO
       END DO

!  just copy

     ELSE
       DO r = 1, nrhs
         x2( 1 : n, r ) = x( akeep%invp( 1 : n ), r )
       END DO
     END if

!  perform relevant solves

     IF ( local_job == SLBLT_SOLVE_JOB_FWD .OR.                                &
          local_job == SLBLT_SOLVE_JOB_ALL ) THEN
       DO part = 1, akeep%nparts
         CALL fkeep%subtree( part )%ptr%solve_fwd( nrhs, x2, n, inform )
         IF ( inform%alloc_status /= 0 ) GO TO 100
       END DO

!  a positive-definite factor is stored as L D L^T with unit L; the forward
!  partial solve is with the Cholesky factor L D^{1/2}, so also apply D^{-1/2}

       IF ( fkeep%pos_def .AND. local_job == SLBLT_SOLVE_JOB_FWD ) THEN
         DO part = 1, akeep%nparts
           CALL fkeep%subtree( part )%ptr%solve_sqrt_diag( nrhs, x2, n, inform )
         END DO
       END IF
     END IF

     IF ( local_job == SLBLT_SOLVE_JOB_DIAG ) THEN
       DO part = 1, akeep%nparts
         CALL fkeep%subtree( part )%ptr%solve_diag( nrhs, x2, n, inform )
         IF ( inform%alloc_status /= 0 ) GO TO 100
       END DO
     END IF

     IF ( local_job == SLBLT_SOLVE_JOB_BWD ) THEN

!  similarly, the backward partial solve with ( L D^{1/2} )^T first applies
!  D^{-1/2} in the positive-definite case

       IF ( fkeep%pos_def ) THEN
         DO part = 1, akeep%nparts
           CALL fkeep%subtree( part )%ptr%solve_sqrt_diag( nrhs, x2, n, inform )
         END DO
       END IF
       DO part = akeep%nparts, 1, -1
         CALL fkeep%subtree( part )%ptr%solve_bwd( nrhs, x2, n, inform )
         IF ( inform%alloc_status /= 0 ) GO TO 100
       END DO
     END IF

     IF ( local_job == SLBLT_SOLVE_JOB_DIAG_BWD .OR.                           &
          local_job == SLBLT_SOLVE_JOB_ALL ) THEN
       DO part = akeep%nparts, 1, - 1
         CALL fkeep%subtree( part )%ptr%solve_diag_bwd( nrhs, x2, n, inform )
         IF ( inform%alloc_status /= 0 ) GO TO 100
       END DO
     END IF

!  unscale/unpermute

     IF ( ALLOCATED( fkeep%scaling ) .AND.                                     &
           ( local_job == SLBLT_SOLVE_JOB_ALL .OR.                             &
             local_job == SLBLT_SOLVE_JOB_BWD .OR.                             &
             local_job == SLBLT_SOLVE_JOB_DIAG_BWD ) ) THEN

!  copy and scale

        DO r = 1, nrhs
          DO i = 1, n
            x( akeep%invp( i ),r ) = x2( i,r ) * fkeep%scaling( i )
          END DO
        END DO

!  just copy

     ELSE
       DO r = 1, nrhs
        x( akeep%invp( 1 : n ), r ) = x2( 1 : n, r )
       END DO
     END IF

     RETURN

 100 CONTINUE
     inform%status = GALAHAD_error_allocate
     RETURN

     END SUBROUTINE inner_solve

!-*-*-  G A L A H A D -  S L B L T _ enquire_posdef  S U B R O U T I N E  -*-*-

     SUBROUTINE enquire_posdef( akeep, fkeep, d )
     TYPE( slblt_akeep_type ), INTENT( IN ) :: akeep
     CLASS( slblt_fkeep_type ), TARGET, INTENT( IN ) :: fkeep
     REAL( KIND = rp_ ), DIMENSION( * ), INTENT( OUT ) :: d

!  local variables

     INTEGER( KIND = ip_ ) :: n, part, piv, npiv

     n = akeep%n

!  ensure d is not returned undefined

     d( 1 : n ) = 0.0

!  the pivots of each part follow those of the previous parts (akeep%part
!  holds node, not pivot, indices)

     piv = 0
     DO part = 1, akeep%nparts
       ASSOCIATE( subtree => fkeep%subtree( part )%ptr )
         SELECT TYPE( subtree )
         TYPE IS ( numeric_subtree )
           CALL subtree%enquire_posdef( d( piv + 1 : n ), npiv )
           piv = piv + npiv
         END SELECT
       END ASSOCIATE
     END DO

     END SUBROUTINE enquire_posdef

!-*-*-  G A L A H A D -  S L B L T _  enquire_indef  S U B R O U T I N E  -*-*-

     SUBROUTINE enquire_indef( akeep, fkeep, inform, piv_order, d )
     TYPE( slblt_akeep_type ), INTENT( IN ) :: akeep
     CLASS( slblt_fkeep_type ), TARGET, INTENT( IN ) :: fkeep
     TYPE( slblt_inform_type ), INTENT( INOUT ) :: inform

!  if i is used to index a variable, its position in the pivot sequence
!  will be placed in piv_order(i), with its sign negative if it is
!  part of a 2 x 2 pivot. Variables that have not been eliminated (if the
!  matrix is singular) are given the positions after all the pivots.

     INTEGER( KIND = ip_ ), DIMENSION( akeep%n ), OPTIONAL,                    &
                                                  INTENT( OUT ) :: piv_order

!  the diagonal entries of D^{-1} will be placed in d(1,:i) and the off-diagonal
!  entries will be placed in d(2,:). The entries are held in pivot order

     REAL( KIND = rp_ ), DIMENSION( 2,akeep%n ), OPTIONAL, INTENT( OUT ) :: d

!  local variables

     INTEGER( KIND = ip_ ) :: i, n, part, piv
     INTEGER( KIND = ip_ ), DIMENSION( : ), ALLOCATABLE :: po
     INTEGER( KIND = ip_ ), PARAMETER :: unset = - HUGE( 1_ip_ )

     n = akeep%n

!  ensure d is not returned undefined

     IF ( PRESENT( d ) ) THEN
       d( 1 : 2, 1 : n ) = 0.0_rp_
     END if

!  we need to apply the invp externally to piv_order

     IF ( PRESENT( piv_order ) ) THEN
       ALLOCATE( po( akeep%n ), STAT = inform%alloc_status )
       IF ( inform%alloc_status /= 0 ) THEN
         inform%status = GALAHAD_error_allocate
         RETURN
       END IF

!  mark every entry, as only the variables that have been eliminated will be
!  given a position below

       po = unset
     END IF

!  each part numbers its pivots after those of the previous parts, the
!  variables (eliminated by any part, as delayed pivots may move between
!  parts) being indexed globally. D^{-1} is held in pivot order

     piv = 0
     DO part = 1, akeep%nparts
       ASSOCIATE( subtree => fkeep%subtree( part )%ptr )
         SELECT TYPE( subtree )
         TYPE IS ( numeric_subtree )
           IF ( PRESENT( d ) ) THEN
             IF ( PRESENT( piv_order ) ) THEN
               CALL subtree%enquire_indef( piv, piv_order = po,                &
                                           d = d( 1 : 2, piv + 1 : n ) )
             ELSE
               CALL subtree%enquire_indef( piv, d = d( 1 : 2, piv + 1 : n ) )
             END IF
           ELSE
             CALL subtree%enquire_indef( piv, piv_order = po )
           END IF
         END SELECT
       END ASSOCIATE
     END DO

!  variables that have not been eliminated (if the matrix is singular) are
!  placed, as 1x1 pivots, after those that have been

     IF ( PRESENT( piv_order ) ) THEN
       DO i = 1, akeep%n
         IF ( po( i ) == unset ) THEN
           piv = piv + 1 ; po( i ) = piv
         END IF
       END DO
     END IF

!  apply invp to piv_order

     IF ( PRESENT( piv_order ) ) THEN
       DO i = 1, akeep%n
         piv_order( akeep%invp( i ) ) = po( i )
!        piv_order(  i  ) = po( i )
       END DO
     END IF
     RETURN

     END SUBROUTINE enquire_indef

!-*-  G A L A H A D -  S L B L T _ a l t e r _ c p u  S U B R O U T I N E  -*-

     SUBROUTINE alter( d, akeep, fkeep )

!  alter D values

!  the required diagonal entries of D^{-1} must be placed in d(1,i) (i = 1,...n)
!  and the off-diagonal entries must be placed in d(2,i) (i = 1,...n-1)

     REAL( KIND = rp_ ), DIMENSION( 2, * ), INTENT( IN ) :: d
     TYPE( slblt_akeep_type ), INTENT( IN ) :: akeep
     CLASS( slblt_fkeep_type ), TARGET, INTENT( INOUT ) :: fkeep

     INTEGER( KIND = ip_ ) :: part, piv, npiv

!  the pivots of each part follow those of the previous parts

     piv = 0
     DO part = 1, akeep%nparts
       ASSOCIATE( subtree => fkeep%subtree( part )%ptr )
         SELECT TYPE( subtree )
         TYPE IS ( numeric_subtree )
           CALL subtree%alter( d( 1, piv + 1 ), npiv )
           piv = piv + npiv
         END SELECT
       END ASSOCIATE
     END DO
     RETURN

     END SUBROUTINE alter

!-*-  G A L A H A D -  S L B L T _ f r e e _ f k e e p  S U B R O U T I N E  -*-

     SUBROUTINE free_fkeep( fkeep, flag )

!  free all allocated components of the type fkeep

     CLASS( slblt_fkeep_type ), INTENT( INOUT ) :: fkeep

!  not used for cpu version, set to 0

     INTEGER( KIND = ip_ ), INTENT( OUT ) :: flag

!  local variables

     INTEGER( KIND = ip_ ) :: i, st

!  not used for basic SLBLT, just set to zero

     flag = 0

     DEALLOCATE( fkeep%scaling, STAT = st )
     IF ( ALLOCATED( fkeep%subtree ) ) THEN
       DO i = 1, size( fkeep%subtree )
         IF ( ASSOCIATED( fkeep%subtree( i )%ptr ) ) THEN
           CALL fkeep%subtree( i )%ptr%cleanup(  )
           DEALLOCATE( fkeep%subtree( i )%ptr )
           NULLIFY( fkeep%subtree( i )%ptr )
         END IF
       END DO
       DEALLOCATE( fkeep%subtree )
     END IF
     END SUBROUTINE free_fkeep

!-*-*-  G A L A H A D - S L B L T _ final _ fkeep  S U B R O U T I N E  -*-*-

     SUBROUTINE final_fkeep( fkeep )

!  finalizer for SLBLT_fkeep_type. Ensures the numeric subtrees (reached
!  only through the fkeep%subtree pointer array) are destroyed whenever an fkeep
!  is deallocated, reset by an INTENT( OUT ) argument, or goes out of scope.
!  See final_akeep for rationale; free_fkeep is a safe no-op if already freed.

     TYPE( slblt_fkeep_type ), INTENT( INOUT ) :: fkeep

!  local variables

     INTEGER( KIND = ip_ ) :: flag

     CALL free_fkeep( fkeep, flag )
     RETURN

     END SUBROUTINE final_fkeep

!   ============================================================================
!   =================== extracted from SLBLT_TYPES module ======================
!   ============================================================================

!-  G A L A H A D -  S L B L T _ print _ summary _ analyse  S U B R O U T I N E

    SUBROUTINE print_summary_analyse( this, context )

!  Print summary of options used in analysis
!   this Instance to summarise
!   context Name of subroutine to use in printing

    IMPLICIT none
    CLASS( SLBLT_control_type ), INTENT( IN ) :: this
    CHARACTER( len=* ), INTENT( IN ) :: context

    INTEGER( ip_ ) :: mp

    IF ( this%print_level < 1 .OR. this%out < 0 ) RETURN
    mp = this%out
    WRITE( mp,'( / 3A )' ) ' On entry to ', context, ':'
    WRITE( mp, 200 ) ' control%print_level       =  ', this%print_level
    WRITE( mp, 200 ) ' control%out  =  ', this%out
    WRITE( mp, 200 ) ' control%error        =  ', this%error
    WRITE( mp, 200 ) ' control%warning      =  ', this%warning
    WRITE( mp, 200 ) ' control%nemin             =  ', this%nemin
    WRITE( mp, 200 ) ' control%ordering          =  ', this%ordering
    RETURN

!  non-executable statement

200 FORMAT( A, I0 )

    END SUBROUTINE print_summary_analyse

!-  G A L A H A D -  S L B L T _ print _ summary _ factor  S U B R O U T I N E -

    SUBROUTINE print_summary_factor( this, posdef, context )

!  Print summary of options used in factorization
!   this Instance to summarise
!   posdef True if positive-definite factorization to be performed,
!   false for indefinite.
!   context Name of subroutine to use in printing

    IMPLICIT NONE
    CLASS( SLBLT_control_type ), INTENT( IN ) :: this
    LOGICAL, INTENT( IN ) :: posdef
    CHARACTER( LEN = * ), INTENT( IN ) :: context

    IF ( this%print_level < 1 .OR. this%out < 0 ) RETURN
    IF ( posdef  ) THEN
       WRITE ( this%out, 200 )                                                 &
            ' Entering ', TRIM( context ), ' with posdef = .true. and :'
       WRITE ( this%out, 210 )                                                 &
            ' options parameters (control%) :',                                &
            ' print_level         Level of diagnostic printing           = ',  &
            this%print_level,                                                  &
            ' out                 Unit for diagnostics                   = ',  &
            this%out,                                                          &
            ' error               Unit for errors                        = ',  &
            this%error,                                                        &
            ' warning             Unit for warnings                      = ',  &
            this%warning,                                                      &
            ' scaling             Scaling control                        = ',  &
            this%scaling
    ELSE ! indefinite
       WRITE ( this%out, 200 )                                                 &
            ' Entering ', TRIM( context ), ' with posdef = .false. and :'
       WRITE ( this%out, 210 )                                                 &
            ' control parameters (control%) :',                                &
            ' print_level         Level of diagnostic printing           = ',  &
            this%print_level,                                                  &
            ' out                 Unit for diagnostics                   = ',  &
            this%out,                                                          &
            ' error               Unit for errors                        = ',  &
            this%error,                                                        &
            ' warning             Unit for warnings                      = ',  &
            this%warning,                                                      &
            ' scaling             Scaling control                        = ',  &
            this%scaling,                                                      &
            ' absolute_pivot_tol  Small pivot size                       = ',  &
            this%absolute_pivot_tolerance,                                     &
            ' relative_pivot_tol  Initial relative pivot tolerance       = ',  &
            this%relative_pivot_tolerance,                                     &
            ' multiplier          Multiplier for increasing array sizes  = ',  &
            this%multiplier
    END IF
    RETURN

!  non-executable statements

200 FORMAT( //, 3A, I0, A )
210 FORMAT( // A, 5( / A, I0  ), 5( / A, ES12.4 ) )
    END SUBROUTINE print_summary_factor

!-*-  G A L A H A D -  S L B L T _ flag _ to _ character  F U N C T I O N  -*-

    FUNCTION flag_to_character(this) result( msg )

!  returns a string representation
!  member function inform%flag_to_character

    IMPLICIT NONE
    CLASS( SLBLT_inform_type ), INTENT( IN ) :: this
    CHARACTER( LEN = 200 ) :: msg ! return value

    SELECT CASE( this%status )

!  success

    CASE( GALAHAD_ok )
       msg = 'Success'

!  errors

    CASE( GALAHAD_error_call_order )
       msg = 'Error in sequence of calls.'
    CASE( GALAHAD_error_restrictions )
       msg = 'One or more restrictions violated: n or ne out of range (or has  &
            &changed), error in ptr, all entries out-of-range, error in size   &
            &of x or nrhs, or job out of range'
    CASE( GALAHAD_error_singular )
       msg = 'Matrix found to be singular'
    CASE( GALAHAD_error_inertia )
       msg = 'Matrix is not positive-definite'
    CASE( GALAHAD_error_optional )
       msg = 'Optional argument (ptr and row, or val) not present when         &
            &expected'
    CASE( GALAHAD_error_permutation )
       msg = 'Either control%ordering out of range or error in user-supplied   &
            &elimination order'
    CASE( GALAHAD_error_factorization_type )
       msg = 'Enquiry does not match the factorization (LL^T of a positive-    &
            &definite matrix, or LDL^T of an indefinite one)'
    CASE( GALAHAD_error_allocate )
       write ( msg,'( A,I6 )' ) 'Allocation error. stat parameter = ',         &
         this%alloc_status
    CASE( GALAHAD_error_bad_scaling )
       msg = 'Requested use of scaling from matching-based                     &
            &ordering but matching-based ordering not used'
    CASE( GALAHAD_not_yet_implemented )
       msg = 'Functionality not yet implemented'
!$  CASE( GALAHAD_error_omp_env )
!$     msg = 'SLBLT CPU code requires OMP cancellation to be enabled'
    CASE( GALAHAD_unavailable_option )
       msg = 'MeTiS is not available'

!  warnings

    CASE( SLBLT_WARNING_IDX_OOR )
       msg = 'out-of-range indices detected'
    CASE( SLBLT_WARNING_DUP_IDX )
       msg = 'duplicate entries detected'
    CASE( SLBLT_WARNING_DUP_AND_OOR )
       msg = 'out-of-range indices detected and duplicate entries detected'
    CASE( SLBLT_WARNING_MISSING_DIAGONAL )
       msg = 'one or more diagonal entries is missing'
    CASE( SLBLT_WARNING_MISS_DIAG_OORDUP )
       msg = 'one or more diagonal entries is missing and out-of-range and/or  &
            &duplicate entries detected'
    CASE( SLBLT_WARNING_ANALYSIS_SINGULAR )
       msg = 'Matrix found to be structually singular'
    CASE( SLBLT_WARNING_FACT_SINGULAR )
       msg = 'Matrix found to be singular'
    CASE( SLBLT_WARNING_MATCH_ORD_NO_SCALE )
       msg = 'Matching-based ordering used but associated scaling ignored'
!$  CASE( SLBLT_WARNING_OMP_PROC_BIND )
!$     msg = 'OMP_PROC_BIND=false, this may reduce performance'
    CASE DEFAULT
       msg = 'SLBLT Internal Error'
    END SELECT
    RETURN

    END FUNCTION flag_to_character

!-*-  G A L A H A D -  S L B L T _ p r i n t _ f l a g  S U B R O U T I N E  -*-

    SUBROUTINE print_flag( this, control, context )

!  print out warning or error if flag is non-zero
!   this     instance variable
!   control  options to be used for printing
!   context  name of routine to report error from

    IMPLICIT none
    CLASS(  SLBLT_inform_type ), INTENT( IN ) :: this
    TYPE(  SLBLT_control_type ), INTENT( IN ) :: control
    CHARACTER( LEN = * ), INTENT( IN ) :: context

!  local variables

    CHARACTER( LEN = 200 ) :: msg

    IF ( this%status == GALAHAD_ok ) RETURN ! Nothing to print
    IF ( control%print_level < 0 ) RETURN ! No printing

!  warning

    IF ( this%status > GALAHAD_ok ) THEN
      IF ( control%warning < 0 ) RETURN ! printing supressed
      WRITE( control%warning,'( / 3A, I0 )' ) ' Warning from ',                &
           TRIM( context ), '. Warning flag = ', this%status
      msg = this%flag_to_character( )
      WRITE ( control%warning, '( a )' ) msg
    ELSE
      IF ( control%error < 0 ) RETURN ! printing supressed
      WRITE( control%error,'( / 3A, I0 )' ) ' Error return from ',             &
           TRIM( context ), '. Error flag = ', this%status
      msg = this%flag_to_character( )
      WRITE( control%error, '( A )' ) msg
    END IF
    RETURN

    END SUBROUTINE print_flag

!-*-*-*-  G A L A H A D -  S L B L T _ r e d u c e  S U B R O U T I N E  -*-*-*-

    SUBROUTINE reduce( this, other )

!  combine other's values into this object.
!
!  primarily intended for reducing inform objects after parallel execution.
!   this  instance object
!   other object to reduce values from

    IMPLICIT NONE
    CLASS( SLBLT_inform_type ), INTENT( INOUT ) :: this
    CLASS( SLBLT_inform_type ), INTENT( IN ) :: other

    IF ( this%status < 0 .OR. other%status < 0 ) THEN

!  an error is present

      this%status = MIN( this%status, other%status )
    ELSE

!  otherwise only success if both are zero

      this%status = MAX( this%status, other%status )
    END IF
    this%matrix_dup = this%matrix_dup + other%matrix_dup
    this%matrix_missing_diag = this%matrix_missing_diag +                      &
         other%matrix_missing_diag
    this%matrix_outrange = this%matrix_outrange + other%matrix_outrange
    this%matrix_rank = this%matrix_rank + other%matrix_rank
    this%maxdepth = max(this%maxdepth, other%maxdepth)
    this%maxfront = max(this%maxfront, other%maxfront)
    this%maxsupernode = max(this%maxsupernode, other%maxsupernode)
    this%num_delay = this%num_delay + other%num_delay
    this%num_factor = this%num_factor + other%num_factor
    this%num_flops = this%num_flops + other%num_flops
    this%num_neg = this%num_neg + other%num_neg
    this%num_sup = this%num_sup + other%num_sup
    this%num_two = this%num_two + other%num_two
    IF ( other%alloc_status /= 0 ) this%alloc_status = other%alloc_status
! FIXME: %auction ???
    this%not_first_pass = this%not_first_pass + other%not_first_pass
    this%not_second_pass = this%not_second_pass + other%not_second_pass
    this%nparts = this%nparts + other%nparts
    this%flops = this%flops + other%flops
    RETURN

    END SUBROUTINE reduce

!!$!   =========================================================================
!!$!   ==================== extracted from SPRAL_PGM module ====================
!!$!   =========================================================================
!!$
!!$    SUBROUTINE writePPM( funit, bitmap, color, scale )
!!$
!!$!   write out a Portable Pixel Map (.ppm) file
!!$!   values of the array bitmap(:,:) specify an index of the array color(:,:)
!!$!   color(:,:n) should have size colours(3,ncolor) where ncolor is the
!!$!   maximum number of colors. For a given color i:
!!$!   color( 1,i ) gives the red   component with value between 0 and 255
!!$!   color( 2,i ) gives the green component with value between 0 and 255
!!$!   color( 3,i ) gives the blue  component with value between 0 and 255
!!$
!!$    INTEGER( ip_ ), INTENT( IN ) :: funit
!!$    INTEGER( ip_ ), DIMENSION( : , : ), INTENT( IN ) :: bitmap
!!$    INTEGER( ip_ ), DIMENSION( : , : ), INTENT( IN ) :: color
!!$
!!$!  how many pixels  point occupies
!!$
!!$    INTEGER( ip_ ), OPTIONAL, INTENT( IN ) :: scale
!!$    INTEGER( ip_ ) :: m, n, nlvl, i, j, c, s1, s2, scale2
!!$
!!$    scale2 = 1
!!$    IF ( PRESENT( scale ) ) scale2 = scale
!!$
!!$    m = SIZE( bitmap, 1 )
!!$    n = SIZE( bitmap, 2 )
!!$    nlvl = MAXVAL( bitmap( : , : ) )
!!$
!!$    WRITE( funit, "( A )" ) "P3"
!!$    WRITE( funit, "( 3I5 )" ) n * scale, m * scale, 255
!!$    DO i = 1, m !  loop over rows
!!$      DO s1 = 1, scale2
!!$        DO j = 1, n
!!$          c = bitmap( i, j )
!!$          DO s2 = 1, scale2
!!$            WRITE( funit, "( 3I5 )" ) color( : , c )
!!$          END DO
!!$        END DO
!!$      END DO
!!$    END DO
!!$    RETURN
!!$
!!$    END SUBROUTINE writePPM

  END MODULE GALAHAD_SLBLT_precision
