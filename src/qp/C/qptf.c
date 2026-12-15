/* THIS VERSION: GALAHAD 5.6 - 2026-12-14 AT 12:06 GMT. */
/* qptf.c */
/* Full test for the QP C interface using Fortran sparse matrix indexing */

#include <stdio.h>
#include <stdbool.h>
#include <float.h>
#include <math.h>
#include "galahad_precision.h"
#include "galahad_cfunctions.h"
#include "galahad_qp.h"

// Solve the problem
//
//   minimize 1/2 x^T H x + g^T x + f
//
// subject to c_l <= A x <= c_u and x_l <= x <= x_u, where
//
//       ( 1 0 0 )             ( 2 1 0 )
//   H = ( 0 2 1 )   and   A = ( 0 a 1 ),
//       ( 0 1 h )
//
// with each of the solvers that the C interface supports. Each problem is
// imported once and solved twice, the first time with a = 1 and h = 3 and
// the second with a = 3 and h = 4, so that values given in the wrong order
// would show. The objective values for every solver and every sparse and
// dense storage scheme must agree with those found by the first solver
// with co-ordinate storage; the diagonal, scaled-identity, identity and
// zero Hessian schemes define different problems, and must simply succeed.
// A status of -26 (unknown solver) or -29 (unavailable option), from QP or
// the solver it calls, means that a required linear solver is missing, and
// the solve is skipped. DQP needs a strictly convex Hessian, and so is not
// used with the zero Hessian

static bool skip_status(ipc_ status){
    return status == -26 || status == -29;
}

int main(void) {

    // Derived types
    void *data;
    struct qp_control_type control;
    struct qp_inform_type inform;

    // Set problem data
    ipc_ n = 3; // dimension
    ipc_ m = 2; // number of general constraints
    ipc_ H_ne = 4; // Hesssian elements, NB lower triangle
    ipc_ H_row[] = {1, 2, 3, 3}; // row indices
    ipc_ H_col[] = {1, 2, 2, 3}; // column indices
    ipc_ H_ptr[] = {1, 2, 3, 5}; // row pointers
    ipc_ H_row_c[] = {1, 3, 2, 3}; // row indices, by columns
    ipc_ H_ptr_c[] = {1, 2, 4, 5}; // column pointers
    ipc_ H_perm[] = {0, 2, 1, 3}; // co-ordinate entry for each by columns
    rpc_ H_coord[2][4] = {{1.0, 2.0, 1.0, 3.0},  // values for each solve
                          {1.0, 2.0, 1.0, 4.0}};
    rpc_ H_diag[2][3] = {{1.0, 2.0, 3.0}, {1.0, 2.0, 4.0}};
    rpc_ H_v[6];
    rpc_ g[] = {0.0, 2.0, 0.0};   // linear term in the objective
    rpc_ f = 1.0;  // constant term in the objective
    ipc_ A_ne = 4; // Jacobian elements
    ipc_ A_row[] = {1, 1, 2, 2}; // row indices
    ipc_ A_col[] = {1, 2, 2, 3}; // column indices
    ipc_ A_ptr[] = {1, 3, 5}; // row pointers
    ipc_ A_row_c[] = {1, 2, 1, 2}; // row indices, by columns
    ipc_ A_ptr_c[] = {1, 2, 4, 5}; // column pointers
    ipc_ A_perm[] = {0, 2, 1, 3}; // co-ordinate entry for each by columns
    rpc_ A_coord[2][4] = {{2.0, 1.0, 1.0, 1.0},  // values for each solve
                          {2.0, 1.0, 3.0, 1.0}};
    rpc_ A_v[6];
    rpc_ c_l[] = {1.0, 2.0};   // constraint lower bound
    rpc_ c_u[] = {2.0, 2.0};   // constraint upper bound
    rpc_ x_l[] = {-1.0, - INFINITY, - INFINITY}; // variable lower bound
    rpc_ x_u[] = {1.0, INFINITY, 2.0}; // variable upper bound
    const char *solvers[] = {"default", "qpa", "qpb", "cqp", "dqp"};

    // Set output storage
    rpc_ x[3], y[2], z[3]; // primal and dual variables
    rpc_ c[2]; // constraint values
    ipc_ x_stat[3]; // variable status
    ipc_ c_stat[2]; // constraint status
    ipc_ status;
    double ref[2] = {0.0, 0.0}; // co-ordinate objectives
    bool have_ref[2] = {false, false};
    const char *types[] = {"coordinate", "sparse_by_rows",
                           "Sparse_By_Columns", "dense", "DENSE_BY_COLUMNS",
                           "diagonal", "scaled_identity", "identity", "zero"};
#ifdef REAL_32
    double tol = sqrt(sqrt(FLT_EPSILON));
#else
    double tol = sqrt(sqrt(DBL_EPSILON));
#endif
    int failures = 0;

    printf(" Fortran sparse matrix indexing\n\n");

    printf(" basic tests of qp storage formats\n\n");

    for(ipc_ r = 0; r < 5; r++){
        for(ipc_ k = 0; k < 9; k++){

            // DQP requires a strictly convex Hessian, so cannot solve the
            // problem with the zero Hessian (a linear program)
            if(r == 4 && k == 8){
                printf(" %s %s: not applicable, skipped\n", types[k],
                       solvers[r]);
                continue;
            }

            // Initialize QP with the chosen solver
            qp_initialize( solvers[r], &data, &control, &status );
            if(status != 0){
                printf(" %s: qp_initialize exit status = %" d_ipc_
                       " FAILED\n", solvers[r], status);
                failures++;
                qp_terminate( &data, &control, &inform );
                continue;
            }

            // Set user-defined control options
            control.f_indexing = true; // Fortran sparse matrix indexing

            // import the problem structure
            switch(k){
                case 0: // sparse co-ordinate storage
                    qp_import( &control, &data, &status, n, m,
                                 types[k], H_ne, H_row, H_col, NULL,
                                 types[k], A_ne, A_row, A_col, NULL );
                    break;
                case 1: // sparse by rows
                    qp_import( &control, &data, &status, n, m,
                                 types[k], H_ne, NULL, H_col, H_ptr,
                                 types[k], A_ne, NULL, A_col, A_ptr );
                    break;
                case 2: // sparse by columns
                    qp_import( &control, &data, &status, n, m,
                                 types[k], H_ne, H_row_c, NULL, H_ptr_c,
                                 types[k], A_ne, A_row_c, NULL, A_ptr_c );
                    break;
                case 3: // dense by rows
                case 4: // dense by columns
                    qp_import( &control, &data, &status, n, m,
                                 types[k], H_ne, NULL, NULL, NULL,
                                 types[k], A_ne, NULL, NULL, NULL );
                    break;
                default: // diagonal, scaled identity, identity or zero
                    qp_import( &control, &data, &status, n, m,
                                 types[k], H_ne, NULL, NULL, NULL,
                                 "sparse_by_rows", A_ne, NULL, A_col, A_ptr );
                    break;
            }
            if(status != 0){
                printf(" %s %s: qp_import exit status = %"
                       d_ipc_ " FAILED\n", types[k], solvers[r],
                       status);
                failures++;
                qp_terminate( &data, &control, &inform );
                continue;
            }

            // solve the problem twice, with different values, reusing
            // the imported structure

            for(ipc_ pass = 0; pass < 2; pass++){

                // set the values in the storage format

                for(ipc_ l = 0; l < 6; l++){
                    A_v[l] = 0.0;
                    H_v[l] = 0.0;
                }
                for(ipc_ l = 0; l < 4; l++){
                    ipc_ ia = A_row[l] - 1, ja = A_col[l] - 1;
                    if(k == 0 || k == 1 || k > 4){
                        A_v[l] = A_coord[pass][l];
                    }else if(k == 2){
                        A_v[l] = A_coord[pass][A_perm[l]];
                    }else if(k == 3){
                        A_v[n * ia + ja] = A_coord[pass][l];
                    }else{
                        A_v[m * ja + ia] = A_coord[pass][l];
                    }
                    ipc_ ih = H_row[l] - 1, jh = H_col[l] - 1;
                    if(k == 0 || k == 1){
                        H_v[l] = H_coord[pass][l];
                    }else if(k == 2){
                        H_v[l] = H_coord[pass][H_perm[l]];
                    }else if(k == 3){
                        H_v[ih * (ih + 1) / 2 + jh] = H_coord[pass][l];
                    }else if(k == 4){
                        H_v[n * jh - jh * (jh - 1) / 2 + ih - jh]
                          = H_coord[pass][l];
                    }
                }
                ipc_ hv_ne = 0;
                if(k < 3){
                    hv_ne = H_ne;
                }else if(k < 5){
                    hv_ne = n * (n + 1) / 2;
                }else if(k == 5){
                    for(ipc_ i = 0; i < n; i++) H_v[i] = H_diag[pass][i];
                    hv_ne = n;
                }else if(k == 6){
                    H_v[0] = 2.0;
                    hv_ne = 1;
                }
                ipc_ av_ne = (k == 3 || k == 4) ? m * n : A_ne;

                // possibly reset the control parameters before the re-solve

                if(pass == 1){
                    qp_reset_control( &control, &data, &status );
                    if(status != 0){
                        printf(" %s %s: qp_reset_control exit"
                               " status = %" d_ipc_ " FAILED\n",
                               types[k], solvers[r], status);
                        failures++;
                    }
                }

                // solve the problem

                for(ipc_ i = 0; i < n; i++) x[i] = 0.0;
                for(ipc_ i = 0; i < m; i++) y[i] = 0.0;
                for(ipc_ i = 0; i < n; i++) z[i] = 0.0;
                qp_solve_qp( &data, &status, n, m, hv_ne, H_v, g, f,
                               av_ne, A_v, c_l, c_u, x_l, x_u, x, c, y, z,
                               x_stat, c_stat );
                qp_information( &data, &inform, &status );

                if(inform.status != 0 &&
                   (skip_status(inform.status) ||
                    skip_status(inform.qpa_inform.status) ||
                    skip_status(inform.qpb_inform.status) ||
                    skip_status(inform.cqp_inform.status) ||
                    skip_status(inform.dqp_inform.status))){
                    printf(" %s %s solve %" d_ipc_ ": status %"
                           d_ipc_ " skipped\n", types[k], solvers[r],
                           pass + 1, inform.status);
                }else if(inform.status != 0){
                    printf(" %s %s solve %" d_ipc_ ": QP_solve"
                           " exit status = %" d_ipc_ " FAILED\n",
                           types[k], solvers[r], pass + 1,
                           inform.status);
                    failures++;
                }else{
                    printf(" %s %s solve %" d_ipc_ ": optimal"
                           " objective value = %.2f\n", types[k],
                           solvers[r], pass + 1, (double) inform.obj);
                    if(k == 0 && !have_ref[pass]){
                        ref[pass] = (double) inform.obj;
                        have_ref[pass] = true;
                    }else if(k < 5){
                        double d = (double) inform.obj - ref[pass];
                        double s = fabs(ref[pass]) > 1.0 ?
                                   fabs(ref[pass]) : 1.0;
                        if(fabs(d) > tol * s){
                            printf(" %s %s solve %" d_ipc_
                                   ": objective differs from reference"
                                   " value FAILED\n", types[k],
                                   solvers[r], pass + 1);
                            failures++;
                        }
                    }
                }
            }

            // Delete internal workspace
            qp_terminate( &data, &control, &inform );
        }
    }
    if(failures > 0){
        printf("\n %d tests FAILED\n", failures);
        return 1;
    }
    printf("\n tests complete\n");
    return 0;
}
