/* THIS VERSION: GALAHAD 5.6 - 2026-12-21 AT 07:42 GMT. */
/* lptf.c */
/* Full test for the LP C interface using Fortran sparse matrix indexing */

#include <stdio.h>
#include <stdbool.h>
#include <float.h>
#include <math.h>
#include "galahad_precision.h"
#include "galahad_cfunctions.h"
#include "galahad_lp.h"

// Solve the problem
//
//   minimize g^T x + f
//
// subject to c_l <= A x <= c_u and x_l <= x <= x_u, where
//
//       ( b 1 0 )
//   A = ( 0 a 1 ),  g = ( 1, 2, 0 ), f = 1,  c_l = ( 1, 2 ), c_u = ( 2, 2 ),
//
// x_l = ( -1, -infinity, -infinity ) and x_u = ( 1, infinity, 2 ), with
// each of the solvers that the C interface supports. Each problem is
// imported once and solved twice, the first time with a = 1 and b = 2 and
// the second with a = 3 and b = 4, so that values given in the wrong order
// would show. The solutions are x = ( 1/2, 0, 2 ) with objective value 3/2,
// and x = ( 1/4, 0, 2 ) with value 5/4, for every solver and every sparse
// and dense storage scheme. A status of -26 (unknown solver) or -29
// (unavailable option), from LP or the solver it calls, means that a
// required linear solver is missing, and the solve is skipped

static bool skip_status(ipc_ status){
    return status == -26 || status == -29;
}

int main(void) {

    // Derived types
    void *data;
    struct lp_control_type control;
    struct lp_inform_type inform;

    // Set problem data
    ipc_ n = 3; // dimension
    ipc_ m = 2; // number of general constraints
    rpc_ g[] = {1.0, 2.0, 0.0};   // linear term in the objective
    rpc_ f = 1.0;  // constant term in the objective
    ipc_ A_ne = 4; // Jacobian elements
    ipc_ A_row[] = {1, 1, 2, 2}; // row indices
    ipc_ A_col[] = {1, 2, 2, 3}; // column indices
    ipc_ A_ptr[] = {1, 3, 5}; // row pointers
    ipc_ A_row_c[] = {1, 2, 1, 2}; // row indices, by columns
    ipc_ A_ptr_c[] = {1, 2, 4, 5}; // column pointers
    ipc_ A_perm[] = {0, 2, 1, 3}; // co-ordinate entry for each by columns
    rpc_ A_coord[2][4] = {{2.0, 1.0, 1.0, 1.0},  // values for each solve
                          {4.0, 1.0, 3.0, 1.0}};
    rpc_ A_v[6];
    rpc_ c_l[] = {1.0, 2.0};   // constraint lower bound
    rpc_ c_u[] = {2.0, 2.0};   // constraint upper bound
    rpc_ x_l[] = {-1.0, - INFINITY, - INFINITY}; // variable lower bound
    rpc_ x_u[] = {1.0, INFINITY, 2.0}; // variable upper bound
    const char *solvers[] = {"default", "lpa", "lpb", "dlp"};

    // Set output storage
    rpc_ x[3], y[2], z[3]; // primal and dual variables
    rpc_ c[2]; // constraint values
    ipc_ x_stat[3]; // variable status
    ipc_ c_stat[2]; // constraint status
    ipc_ status;
    double obj[2] = {1.5, 1.25}; // optimal objective values
    const char *types[] = {"coordinate", "sparse_by_rows",
                           "Sparse_By_Columns", "dense", "DENSE_BY_COLUMNS"};
#ifdef REAL_32
    double tol = sqrt(sqrt(FLT_EPSILON));
#else
    double tol = sqrt(sqrt(DBL_EPSILON));
#endif
    int failures = 0;

    printf(" Fortran sparse matrix indexing\n\n");

    printf(" basic tests of lp storage formats\n\n");

    for(ipc_ r = 0; r < 4; r++){
        for(ipc_ k = 0; k < 5; k++){

            // Initialize LP with the chosen solver
            lp_initialize( solvers[r], &data, &control, &status );
            if(status != 0){
                printf(" %s: lp_initialize exit status = %" d_ipc_
                       " FAILED\n", solvers[r], status);
                failures++;
                lp_terminate( &data, &control, &inform );
                continue;
            }

            // Set user-defined control options
            control.f_indexing = true; // Fortran sparse matrix indexing

            // import the problem structure
            switch(k){
                case 0: // sparse co-ordinate storage
                    lp_import( &control, &data, &status, n, m,
                               types[k], A_ne, A_row, A_col, NULL );
                    break;
                case 1: // sparse by rows
                    lp_import( &control, &data, &status, n, m,
                               types[k], A_ne, NULL, A_col, A_ptr );
                    break;
                case 2: // sparse by columns
                    lp_import( &control, &data, &status, n, m,
                               types[k], A_ne, A_row_c, NULL, A_ptr_c );
                    break;
                default: // dense by rows or by columns
                    lp_import( &control, &data, &status, n, m,
                               types[k], A_ne, NULL, NULL, NULL );
                    break;
            }
            if(status != 0){
                printf(" %s %s: lp_import exit status = %"
                       d_ipc_ " FAILED\n", types[k], solvers[r],
                       status);
                failures++;
                lp_terminate( &data, &control, &inform );
                continue;
            }

            // solve the problem twice, with different values, reusing
            // the imported structure

            for(ipc_ pass = 0; pass < 2; pass++){

                // set the values in the storage format

                for(ipc_ l = 0; l < 6; l++) A_v[l] = 0.0;
                for(ipc_ l = 0; l < 4; l++){
                    ipc_ ia = A_row[l] - 1, ja = A_col[l] - 1;
                    if(k == 0 || k == 1){
                        A_v[l] = A_coord[pass][l];
                    }else if(k == 2){
                        A_v[l] = A_coord[pass][A_perm[l]];
                    }else if(k == 3){
                        A_v[n * ia + ja] = A_coord[pass][l];
                    }else{
                        A_v[m * ja + ia] = A_coord[pass][l];
                    }
                }
                ipc_ av_ne = (k == 3 || k == 4) ? m * n : A_ne;

                // possibly reset the control parameters before the re-solve

                if(pass == 1){
                    lp_reset_control( &control, &data, &status );
                    if(status != 0){
                        printf(" %s %s: lp_reset_control exit"
                               " status = %" d_ipc_ " FAILED\n",
                               types[k], solvers[r], status);
                        failures++;
                    }
                }

                // solve the problem

                for(ipc_ i = 0; i < n; i++) x[i] = 0.0;
                for(ipc_ i = 0; i < m; i++) y[i] = 0.0;
                for(ipc_ i = 0; i < n; i++) z[i] = 0.0;
                lp_solve_lp( &data, &status, n, m, g, f, av_ne, A_v,
                             c_l, c_u, x_l, x_u, x, c, y, z,
                             x_stat, c_stat );
                lp_information( &data, &inform, &status );

                if(inform.status != 0 &&
                   (skip_status(inform.status) ||
                    skip_status(inform.lpa_inform.status) ||
                    skip_status(inform.lpb_inform.status) ||
                    skip_status(inform.dlp_inform.status))){
                    printf(" %s %s solve %" d_ipc_ ": status %"
                           d_ipc_ " skipped\n", types[k], solvers[r],
                           pass + 1, inform.status);
                }else if(inform.status != 0){
                    printf(" %s %s solve %" d_ipc_ ": LP_solve"
                           " exit status = %" d_ipc_ " FAILED\n",
                           types[k], solvers[r], pass + 1,
                           inform.status);
                    failures++;
                }else if(fabs((double) inform.obj - obj[pass])
                           > tol * obj[pass]){
                    printf(" %s %s solve %" d_ipc_ ": objective value"
                           " = %.6f, not %.6f FAILED\n", types[k],
                           solvers[r], pass + 1, (double) inform.obj,
                           obj[pass]);
                    failures++;
                }else{
                    printf(" %s %s solve %" d_ipc_ ": optimal"
                           " objective value = %.2f\n", types[k],
                           solvers[r], pass + 1, (double) inform.obj);
                }
            }

            // Delete internal workspace
            lp_terminate( &data, &control, &inform );
        }
    }
    if(failures > 0){
        printf("\n %d tests FAILED\n", failures);
        return 1;
    }
    printf("\n tests complete\n");
    return 0;
}
