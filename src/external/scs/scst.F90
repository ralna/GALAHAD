! TO DO: translate to fortran

!!$#include "rw.h"
!!$#include "cones.h"
!!$#include "scs.h"
!!$#include "util.h"
!!$
!!$#include <stdlib.h>
!!$#include <string.h>
!!$
!!$scs_int override_setting(ScsSettings *s, char *param, char *val) {
!!$  scs_printf("Attempting to override %s with value %s.\n", param, val);
!!$  if (strcmp(param, "normalize") == 0) {
!!$    s->normalize = atoi(val);
!!$  } else if (strcmp(param, "scale") == 0) {
!!$    s->scale = atof(val);
!!$  } else if (strcmp(param, "rho_x") == 0) {
!!$    s->rho_x = atof(val);
!!$  } else if (strcmp(param, "max_iters") == 0) {
!!$    s->max_iters = atoi(val);
!!$  } else if (strcmp(param, "eps_abs") == 0) {
!!$    s->eps_abs = atof(val);
!!$  } else if (strcmp(param, "eps_rel") == 0) {
!!$    s->eps_rel = atof(val);
!!$  } else if (strcmp(param, "eps_infeas") == 0) {
!!$    s->eps_infeas = atof(val);
!!$  } else if (strcmp(param, "alpha") == 0) {
!!$    s->alpha = atof(val);
!!$  } else if (strcmp(param, "verbose") == 0) {
!!$    s->verbose = atoi(val);
!!$  } else if (strcmp(param, "acceleration_lookback") == 0) {
!!$    s->acceleration_lookback = atoi(val);
!!$  } else if (strcmp(param, "acceleration_interval") == 0) {
!!$    s->acceleration_interval = atoi(val);
!!$  } else if (strcmp(param, "adaptive_scale") == 0) {
!!$    s->adaptive_scale = atoi(val);
!!$  } else if (strcmp(param, "log_csv_filename") == 0) {
!!$    s->log_csv_filename = val;
!!$  } else {
!!$    return -1;
!!$  }
!!$  scs_printf("Success.\n");
!!$  return 0;
!!$}
!!$
!!$/* Simple helper function to run problems from data files */
!!$/* Mostly useful for debugging */
!!$int main(int argc, char **argv) {
!!$  char *filename;
!!$  scs_int read_status;
!!$  ScsData *d;
!!$  ScsCone *k;
!!$  ScsSettings *stgs;
!!$  ScsSolution *sol;
!!$  ScsInfo info = {0};
!!$  scs_int i;
!!$  if (argc < 2) {
!!$    scs_printf("Need to specify a filename, exit.\n");
!!$    return -1;
!!$  }
!!$  filename = argv[1];
!!$  read_status = SCS(read_data)(filename, &d, &k, &stgs);
!!$  if (read_status < 0) {
!!$    scs_printf("Data read failure, exit.\n");
!!$    return -1;
!!$  }
!!$  for (i = 2; i < argc; i += 2) {
!!$    if (argc < i + 2) {
!!$      scs_printf("Incorrect number of arguments supplied.\n");
!!$
!!$      SCS(free_data)(d);
!!$      SCS(free_cone)(k);
!!$      scs_free(stgs);
!!$
!!$      return -1;
!!$    }
!!$    if (override_setting(stgs, argv[i], argv[i + 1]) < 0) {
!!$      scs_printf("Unrecognized setting %s\n", argv[i]);
!!$
!!$      SCS(free_data)(d);
!!$      SCS(free_cone)(k);
!!$      scs_free(stgs);
!!$
!!$      return -1;
!!$    }
!!$  }
!!$  if (!stgs->verbose) {
!!$    scs_printf(
!!$        "File data set `verbose` to 0, SCS will not output information. Add "
!!$        "`verbose 1` to call to override.\n");
!!$  }
!!$  scs_printf("Solving problem.\n");
!!$  sol = (ScsSolution *)scs_calloc(1, sizeof(ScsSolution));
!!$  scs(d, k, stgs, sol, &info);
!!$
!!$  SCS(free_data)(d);
!!$  SCS(free_cone)(k);
!!$  SCS(free_sol)(sol);
!!$  scs_free(stgs);
!!$
!!$  return 0;
!!$}

! THIS VERSION: GALAHAD 5.6 - 2026-12-01
#include "galahad_modules.h"

PROGRAM demo_persistent_scs
  USE GALAHAD_KINDS_precision, ONLY: ipc_, rpc_
  USE GALAHAD_QPT_precision, ONLY: QPT_problem_type
  USE GALAHAD_SMT_precision, ONLY: SMT_put
  USE GALAHAD_QPT_SCS_precision
  IMPLICIT NONE

  TYPE(QPT_problem_type) :: prob
  TYPE(SCS_data_type)    :: data
  TYPE(SCS_control_type) :: control
  TYPE(SCS_inform_type)  :: inform
  INTEGER(ipc_)          :: smt_stat

  ! 1. Initialize SCS control parameters and persistent workspace
  CALL SCS_initialize(data, control, inform)
  control%print_level = 1_ipc_
  control%eps_abs     = 1.0e-7_rpc_
  control%eps_rel     = 1.0e-7_rpc_

  ! 2. Define the QP problem:
  !    minimize   0.5 * (2*x1^2 + 2*x1*x2 + 2*x2^2) + x1 + 2*x2 + 1.0
  !    subject to 1.0 <= x1 + x2 <= 1.0
  !               0.0 <= x1 <= 0.5
  !               0.0 <= x2 <  infinity
  prob%n = 2_ipc_
  prob%m = 1_ipc_
  prob%f = 1.0_rpc_

  ALLOCATE(prob%G(prob%n), prob%X_l(prob%n), prob%X_u(prob%n))
  ALLOCATE(prob%X(prob%n), prob%Z(prob%n))
  ALLOCATE(prob%C_l(prob%m), prob%C_u(prob%m))
  ALLOCATE(prob%C(prob%m), prob%Y(prob%m))

  prob%G   = [ 1.0_rpc_, 2.0_rpc_ ]
  prob%X_l = [ 0.0_rpc_, 0.0_rpc_ ]
  prob%X_u = [ 0.5_rpc_, 1.0e+20_rpc_ ]
  prob%C_l = [ 1.0_rpc_ ]
  prob%C_u = [ 1.0_rpc_ ]
  prob%X   = 0.0_rpc_

  ! Store symmetric Hessian H (lower triangle) in GALAHAD COORDINATE format

  prob%H%m  = 2_ipc_
  prob%H%n  = 2_ipc_
  prob%H%ne = 3_ipc_
  CALL SMT_put(prob%H%type, 'COORDINATE', smt_stat)
  ALLOCATE(prob%H%row(3), prob%H%col(3), prob%H%val(3))
  prob%H%row = [ 1_ipc_, 2_ipc_, 2_ipc_ ]
  prob%H%col = [ 1_ipc_, 1_ipc_, 2_ipc_ ]
  prob%H%val = [ 2.0_rpc_, 1.0_rpc_, 2.0_rpc_ ]

  ! Store constraint matrix A in GALAHAD COORDINATE format
  prob%A%m  = 1_ipc_
  prob%A%n  = 2_ipc_
  prob%A%ne = 2_ipc_
  CALL SMT_put(prob%A%type, 'COORDINATE', smt_stat)
  ALLOCATE(prob%A%row(2), prob%A%col(2), prob%A%val(2))
  prob%A%row = [ 1_ipc_, 1_ipc_ ]
  prob%A%col = [ 1_ipc_, 2_ipc_ ]
  prob%A%val = [ 1.0_rpc_, 1.0_rpc_ ]

  ! 3. Solve the QP via SCS
  CALL SCS_solve(prob, data, control, inform)

  ! 4. Print solution summary
  PRINT '(A, I0, A, A, A)', "GALAHAD Status : ", inform%status, &
                            " (", TRIM(inform%status_msg), ")"
  PRINT '(A, I0)',          "Iterations     : ", inform%iter
  PRINT '(A, ES15.7)',      "Objective      : ", inform%obj
  PRINT '(A, 2ES15.7)',     "Primal X       : ", prob%X
  PRINT '(A, 1ES15.7)',     "Dual Y (eq/ineq): ", prob%Y
  PRINT '(A, 2ES15.7)',     "Dual Z (bounds) : ", prob%Z

  ! 5. Clean up C workspace, Fortran arrays, and GALAHAD problem storage
  CALL SCS_terminate(data, control, inform)
  DEALLOCATE(prob%G, prob%X_l, prob%X_u, prob%X, prob%Z)
  DEALLOCATE(prob%C_l, prob%C_u, prob%C, prob%Y)
  DEALLOCATE(prob%H%row, prob%H%col, prob%H%val, prob%H%type)
  DEALLOCATE(prob%A%row, prob%A%col, prob%A%val, prob%A%type)

END PROGRAM demo_persistent_scs


!Expected Output
!For this problem (f = 1.0 added to the QP objective 2.25):
!Objective (inform%obj): 3.2500000E+00
!Primal X: 0.5000000E+00, 0.5000000E+00
!Dual Y: 3.5000000E+00￼
!Dual Z: -1.0000000E+00, 0.0000000E+00
