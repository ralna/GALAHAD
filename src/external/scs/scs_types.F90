! THIS VERSION: GALAHAD 5.6 - 2026-12-02 AT 08:25 GMT.

#include "galahad_modules.h"

!-*-*-*-*-*-*-  G A L A H A D _ S C S _ T Y P E S    M O D U L E  -*-*-*-*-*-

!  module to provide Fortran types that interoperate with the C structures
!  of SCS (version 3.2.x, https://github.com/cvxgrp/scs). The layouts must
!  match include/scs.h and include/aa_stats.h of the SCS version linked, and
!  scs_int and scs_float must match ipc_ and rpc_ (i.e., SCS must be built
!  with DLONG for 64-bit integers, and with SFLOAT for single precision)

!  Copyright reserved, GALAHAD productions
!  Principal authors: Alexis Montoison, Nick Gould and their pet AIs

!  History -
!   originally released in GALAHAD Version 5.6. August 10th 2026

  MODULE SCS_TYPES_precision
    USE GALAHAD_KINDS_precision, ONLY: ipc_, rpc_
    USE, INTRINSIC :: ISO_C_BINDING, ONLY: C_PTR, C_CHAR
    IMPLICIT NONE ( TYPE, EXTERNAL )

    PRIVATE

!----------------------
!   P a r a m e t e r s
!----------------------

    INTEGER ( KIND = ipc_ ), PUBLIC, PARAMETER :: SCS_NULL = 0
    INTEGER ( KIND = ipc_ ), PUBLIC, PARAMETER :: SCS_INFEASIBLE_INACCURATE = -7
    INTEGER ( KIND = ipc_ ), PUBLIC, PARAMETER :: SCS_UNBOUNDED_INACCURATE = -6
    INTEGER ( KIND = ipc_ ), PUBLIC, PARAMETER :: SCS_SIGINT = -5
    INTEGER ( KIND = ipc_ ), PUBLIC, PARAMETER :: SCS_FAILED = -4
    INTEGER ( KIND = ipc_ ), PUBLIC, PARAMETER :: SCS_INDETERMINATE = -3
    INTEGER ( KIND = ipc_ ), PUBLIC, PARAMETER :: SCS_INFEASIBLE = -2
    INTEGER ( KIND = ipc_ ), PUBLIC, PARAMETER :: SCS_UNBOUNDED = -1
    INTEGER ( KIND = ipc_ ), PUBLIC, PARAMETER :: SCS_UNFINISHED = 0
    INTEGER ( KIND = ipc_ ), PUBLIC, PARAMETER :: SCS_SOLVED = 1
    INTEGER ( KIND = ipc_ ), PUBLIC, PARAMETER :: SCS_SOLVED_INACCURATE = 2


!-------------------------------------------------
!  D e r i v e d   t y p e   d e f i n i t i o n s
!-------------------------------------------------

!  derived type to hold Anderson Acceleration (AA) stats

    TYPE, PUBLIC, BIND( C ) :: AaStats

!  Internal AA iteration counter.

      INTEGER ( KIND = ipc_ ) :: iter

!  Number of AA updates accepted by aa_apply before safeguarding.

      INTEGER ( KIND = ipc_ ) :: n_accept

!  Number of AA rejections due to LAPACK errors.

      INTEGER ( KIND = ipc_ ) :: n_reject_lapack

!  Number of AA rejections due to rank-zero reduced systems.

      INTEGER ( KIND = ipc_ ) :: n_reject_rank0

!  Number of AA rejections due to non-finite weights.

      INTEGER ( KIND = ipc_ ) :: n_reject_nonfinite

!  Number of AA rejections due to the weight-norm cap.

      INTEGER ( KIND = ipc_ ) :: n_reject_weight_cap

!  Number of AA steps rejected by safeguarding.

      INTEGER ( KIND = ipc_ ) :: n_safeguard_reject

!  Rank of the most recent AA solve.

      INTEGER ( KIND = ipc_ ) :: last_rank

!  Weight norm from the most recent AA solve. NaN if no solve was attempted.

      REAL ( KIND = rpc_ ) :: last_aa_norm

!  Regularization used in the most recent AA solve.

      REAL ( KIND = rpc_ ) :: last_regularization

    END TYPE AaStats

!  derived type to hold matrix structure

    TYPE, PUBLIC, BIND( C ) :: ScsMatrix

!  Matrix values, size: number of non-zeros.

      TYPE ( C_PTR ) :: x

!  Matrix row indices, size: number of non-zeros.

      TYPE ( C_PTR ) :: i

!  Matrix column pointers, size: n+1.

      TYPE ( C_PTR ) :: p

!  Number of rows.

      INTEGER ( KIND = ipc_ ) :: m

!  Number of columns.

      INTEGER ( KIND = ipc_ ) :: n

    END TYPE ScsMatrix

!  derived type to hold SCS solver settings

    TYPE, PUBLIC, BIND( C ) :: ScsSettings

!  Whether to heuristically rescale the data before solve.

      INTEGER ( KIND = ipc_ ) :: normalize

!  Initial dual scaling factor (may be updated if adaptive_scale is on).

      REAL ( KIND = rpc_ ) :: scale

!  Whether to adaptively update scale.

      INTEGER ( KIND = ipc_ ) :: adaptive_scale

!  Dynamic diagonal rescaling from residual profiles: 0 = off, 1 = per-row
!  (the default). Requires adaptive_scale. NB. this component is present in
!  the current SCS master, but not in earlier 3.2 releases; remove it if
!  linking with one of these

      INTEGER ( KIND = ipc_ ) :: adaptive_diag_scale

!  Primal constraint scaling factor.

      REAL ( KIND = rpc_ ) :: rho_x

!  Maximum iterations to take.

      INTEGER ( KIND = ipc_ ) :: max_iters

!  Absolute convergence tolerance.

      REAL ( KIND = rpc_ ) :: eps_abs

!  Relative convergence tolerance.

      REAL ( KIND = rpc_ ) :: eps_rel

!  Infeasible convergence tolerance.

      REAL ( KIND = rpc_ ) :: eps_infeas

!  Douglas-Rachford relaxation parameter.

      REAL ( KIND = rpc_ ) :: alpha

!  Time limit in secs (can be fractional).

      REAL ( KIND = rpc_ ) :: time_limit_secs

!  Whether to log progress to stdout.

      INTEGER ( KIND = ipc_ ) :: verbose

!  Whether to use warm start (put initial guess in ScsSolution struct).

      INTEGER ( KIND = ipc_ ) :: warm_start

!  Memory for acceleration. Set to 0 to disable AA. Must be nonnegative.

      INTEGER ( KIND = ipc_ ) :: acceleration_lookback

!  Interval to apply acceleration.

      INTEGER ( KIND = ipc_ ) :: acceleration_interval

!  Whether AA uses type-I (1) or type-II (0).

      INTEGER ( KIND = ipc_ ) :: acceleration_type_1

!  Tikhonov regularization for the AA least-squares solve (see aa_init in
!  include/aa.h for the sign-encoded modes).

      REAL ( KIND = rpc_ ) :: acceleration_regularization

!  AA relaxation factor in [0, 2]. 1.0 recovers vanilla AA.

      REAL ( KIND = rpc_ ) :: acceleration_relaxation

!  String, if set will dump raw prob data to this file.

      TYPE ( C_PTR ) :: write_data_filename

!  String, if set will log data to this csv file (makes SCS very slow).

      TYPE ( C_PTR ) :: log_csv_filename

    END TYPE ScsSettings

!  derived type to hold SCS solver data

!  the problem is to minimize 1/2 x' P x + c' x
!  subject to A x + s = b, where s lies in an appropriate cone

    TYPE, PUBLIC, BIND( C ) :: ScsData

!  A has m rows.

      INTEGER ( KIND = ipc_ ) :: m

!  A has n cols, P has n cols and n rows.

      INTEGER ( KIND = ipc_ ) :: n

!  A is supplied in CSC format (size m x n).

      TYPE ( C_PTR ) :: A

!  P is supplied in CSC format (size n x n), must be symmetric positive
!  semidefinite. Only pass in the upper triangular part (including the
!  diagonal). If P = 0, P should be C_NULL_PTR

      TYPE ( C_PTR ) :: P

!  Dense array for b (size m).

      TYPE ( C_PTR ) :: b

!  Dense array for c (size n).

      TYPE ( C_PTR ) :: c

    END TYPE ScsData

!  derived type to hold SCS solver cone data. The rows of A must be ordered
!  as the cones below, i.e., zero, positive orthant, box, ...

    TYPE, PUBLIC, BIND( C ) :: ScsCone

!  Number of linear equality constraints (primal zero, dual free).

      INTEGER ( KIND = ipc_ ) :: z

!  Number of positive orthant cones.

      INTEGER ( KIND = ipc_ ) :: l

!  Upper box values, len(bu) = len(bl) = max(bsize-1, 0).

      TYPE ( C_PTR ) :: bu

!  Lower box values, len(bu) = len(bl) = max(bsize-1, 0).

      TYPE ( C_PTR ) :: bl

!  Total length of box cone (includes scale t).

      INTEGER ( KIND = ipc_ ) :: bsize

!  Array of second-order cone constraints, len(q) = qsize.

      TYPE ( C_PTR ) :: q

!  Length of second-order cone array q.

      INTEGER ( KIND = ipc_ ) :: qsize

!  Array of semidefinite cone constraints, len(s) = ssize.

      TYPE ( C_PTR ) :: s

!  Length of semidefinite constraints array s.

      INTEGER ( KIND = ipc_ ) :: ssize

!  Array of complex semidefinite cone constraints, len(cs) = cssize.

      TYPE ( C_PTR ) :: cs

!  Length of complex semidefinite constraints array cs.

      INTEGER ( KIND = ipc_ ) :: cssize

!  Number of primal exponential cone triples.

      INTEGER ( KIND = ipc_ ) :: ep

!  Number of dual exponential cone triples.

      INTEGER ( KIND = ipc_ ) :: ed

!  Array of power cone params, must be in [-1, 1], negative values are
!  interpreted as specifying the dual power cone

      TYPE ( C_PTR ) :: p

!  Number of (primal and dual) power cone triples.

      INTEGER ( KIND = ipc_ ) :: psize

    END TYPE ScsCone

!  derived type to hold SCS solution

    TYPE, PUBLIC, BIND( C ) :: ScsSolution

!  Primal variable.

      TYPE ( C_PTR ) :: x

!  Dual variable.

      TYPE ( C_PTR ) :: y

!  Slack variable.

      TYPE ( C_PTR ) :: s

    END TYPE ScsSolution

!  derived type to hold SCS solver stats

    TYPE, PUBLIC, BIND( C ) :: ScsInfo

!  Number of iterations taken.

      INTEGER ( KIND = ipc_ ) :: iter

!  Status string, e.g. 'solved'.

      CHARACTER ( KIND = C_CHAR ) :: status( 128 )

!  Linear system solver used.

      CHARACTER ( KIND = C_CHAR ) :: lin_sys_solver( 128 )

!  Status as scs_int, one of the exit flags SCS_... above.

      INTEGER ( KIND = ipc_ ) :: status_val

!  Number of updates to scale.

      INTEGER ( KIND = ipc_ ) :: scale_updates

!  Primal objective.

      REAL ( KIND = rpc_ ) :: pobj

!  Dual objective.

      REAL ( KIND = rpc_ ) :: dobj

!  Primal equality residual.

      REAL ( KIND = rpc_ ) :: res_pri

!  Dual equality residual.

      REAL ( KIND = rpc_ ) :: res_dual

!  Duality gap.

      REAL ( KIND = rpc_ ) :: gap

!  Infeasibility cert residual.

      REAL ( KIND = rpc_ ) :: res_infeas

!  Unbounded cert residual.

      REAL ( KIND = rpc_ ) :: res_unbdd_a

!  Unbounded cert residual.

      REAL ( KIND = rpc_ ) :: res_unbdd_p

!  Time taken for setup phase (milliseconds).

      REAL ( KIND = rpc_ ) :: setup_time

!  Time taken for solve phase (milliseconds).

      REAL ( KIND = rpc_ ) :: solve_time

!  Final scale parameter.

      REAL ( KIND = rpc_ ) :: scale

!  Complementary slackness.

      REAL ( KIND = rpc_ ) :: comp_slack

!  Number of rejected AA steps.

      INTEGER ( KIND = ipc_ ) :: rejected_accel_steps

!  Number of accepted AA steps.

      INTEGER ( KIND = ipc_ ) :: accepted_accel_steps

!  Detailed Anderson acceleration diagnostics.

      TYPE ( AaStats ) :: aa_stats

!  Total time (milliseconds) spent in the linear system solver.

      REAL ( KIND = rpc_ ) :: lin_sys_time

!  Total time (milliseconds) spent in the cone projection.

      REAL ( KIND = rpc_ ) :: cone_time

!  Total time (milliseconds) spent in the acceleration routine.

      REAL ( KIND = rpc_ ) :: accel_time

    END TYPE ScsInfo

  END MODULE SCS_TYPES_precision
