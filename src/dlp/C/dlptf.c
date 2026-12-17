/* dlptf.c */
/* Full test for the DLP C interface using Fortran sparse matrix indexing */

/* Solve the linear program

     minimize g^T x + f subject to c_l <= A x <= c_u and x_l <= x <= x_u,

   with n = 3, m = 2, g = (0,2,0), f = 1, A = (2 1 0), c_l = (1,2),
                                             (0 1 1)
   c_u = (2,2), x_l = (-1,-inf,-inf) and x_u = (1,inf,2), whose optimal
   value is 1. The problem is imported once for each storage scheme, and
   solved twice, the second time with g = (1,2,0), for which the optimal
   value is 3/2 */

#include <stdio.h>
#include <float.h>
#include <math.h>
#include "galahad_precision.h"
#include "galahad_cfunctions.h"
#include "galahad_dlp.h"

int main(void) {

    // Derived types
    void *data;
    struct dqp_control_type control;
    struct dqp_inform_type inform;

    // Set problem data
    ipc_ n = 3; // dimension
    ipc_ m = 2; // number of general constraints
    rpc_ f = 1.0;  // constant term in the objective
    rpc_ g[3]; // linear term in the objective
    rpc_ g_solve[2][3] = {{0.0, 2.0, 0.0}, {1.0, 2.0, 0.0}};
    double f_opt[2] = {1.0, 1.5}; // optimal objective values
    ipc_ A_ne = 4; // number of entries in A
    ipc_ A_row[] = {1, 1, 2, 2}; // row indices
    ipc_ A_col[] = {1, 2, 2, 3}; // column indices
    ipc_ A_ptr[] = {1, 3, 5}; // row pointers
    rpc_ A_val[] = {2.0, 1.0, 1.0, 1.0}; // values by rows
    ipc_ A_row_c[] = {1, 1, 2, 2}; // row indices by columns
    ipc_ A_ptr_c[] = {1, 2, 4, 5}; // column pointers
    rpc_ A_val_c[] = {2.0, 1.0, 1.0, 1.0}; // values by columns
    ipc_ A_dense_ne = 6; // number of entries of A when dense
    rpc_ A_dense[] = {2.0, 1.0, 0.0, 0.0, 1.0, 1.0}; // dense by rows
    rpc_ A_dense_c[] = {2.0, 0.0, 1.0, 1.0, 0.0, 1.0}; // dense by columns
    rpc_ c_l[] = {1.0, 2.0};   // constraint lower bound
    rpc_ c_u[] = {2.0, 2.0};   // constraint upper bound
    rpc_ x_l[] = {-1.0, - INFINITY, - INFINITY}; // variable lower bound
    rpc_ x_u[] = {1.0, INFINITY, 2.0}; // variable upper bound

    // Set output storage
    rpc_ x[3], c[2], y[2], z[3];
    ipc_ x_stat[3]; // variable status
    ipc_ c_stat[2]; // constraint status
    const char *types[] = {"coordinate", "sparse_by_rows",
                           "sparse_by_columns", "dense",
                           "dense_by_columns"};
    const char *st[] = {"C", "R", "SC", "D", "DC"};
    ipc_ status;
#ifdef REAL_32
    double tol = sqrt(sqrt(FLT_EPSILON));
#else
    double tol = sqrt(sqrt(DBL_EPSILON));
#endif
    int failures = 0;

    printf(" Fortran sparse matrix indexing\n\n");

    printf(" basic tests of lp storage formats\n\n");

    for( ipc_ d=0; d < 5; d++){

        // Initialize DLP
        dlp_initialize( &data, &control, &status );

        // Set user-defined control options
        control.f_indexing = true; // Fortran sparse matrix indexing

        // import the problem structure
        switch(d){
            case 0: // sparse co-ordinate storage
                dlp_import( &control, &data, &status, n, m,
                            types[d], A_ne, A_row, A_col, NULL );
                break;
            case 1: // sparse by rows
                dlp_import( &control, &data, &status, n, m,
                            types[d], A_ne, NULL, A_col, A_ptr );
                break;
            case 2: // sparse by columns
                dlp_import( &control, &data, &status, n, m,
                            types[d], A_ne, A_row_c, NULL, A_ptr_c );
                break;
            default: // dense by rows or columns
                dlp_import( &control, &data, &status, n, m,
                            types[d], A_dense_ne, NULL, NULL, NULL );
                break;
        }
        if(status != 0){
            printf("%2s: DLP_import exit status = %" d_ipc_ " FAILED\n",
                   st[d], status);
            failures++;
            dlp_terminate( &data, &control, &inform );
            continue;
        }

        // solve the problem twice, the second time with a different g
        for( ipc_ solve=0; solve < 2; solve++){
            for( ipc_ i = 0; i < n; i++) g[i] = g_solve[solve][i];
            // Start from 0
            for( ipc_ i = 0; i < n; i++) x[i] = 0.0;
            for( ipc_ i = 0; i < m; i++) y[i] = 0.0;
            for( ipc_ i = 0; i < n; i++) z[i] = 0.0;
            switch(d){
                case 0: case 1:
                    dlp_solve_lp( &data, &status, n, m, g, f,
                                  A_ne, A_val, c_l, c_u, x_l, x_u,
                                  x, c, y, z, x_stat, c_stat );
                    break;
                case 2:
                    dlp_solve_lp( &data, &status, n, m, g, f,
                                  A_ne, A_val_c, c_l, c_u, x_l, x_u,
                                  x, c, y, z, x_stat, c_stat );
                    break;
                case 3:
                    dlp_solve_lp( &data, &status, n, m, g, f,
                                  A_dense_ne, A_dense, c_l, c_u, x_l, x_u,
                                  x, c, y, z, x_stat, c_stat );
                    break;
                case 4:
                    dlp_solve_lp( &data, &status, n, m, g, f,
                                  A_dense_ne, A_dense_c, c_l, c_u, x_l, x_u,
                                  x, c, y, z, x_stat, c_stat );
                    break;
            }
            dlp_information( &data, &inform, &status );

            if(inform.status == 0 &&
               fabs((double)inform.obj - f_opt[solve]) <= tol){
                printf("%2s solve %" d_ipc_ ":%6" d_ipc_ " iterations. "
                       "Optimal objective value = %.2f status = %1"
                       d_ipc_ "\n", st[d], solve + 1, inform.iter,
                       (double)inform.obj, inform.status);
            }else{
                printf("%2s solve %" d_ipc_ ": DLP_solve exit status = %1"
                       d_ipc_ ", objective value = %.4e FAILED\n",
                       st[d], solve + 1, inform.status,
                       (double)inform.obj);
                failures++;
            }
        }

        // Delete internal workspace
        dlp_terminate( &data, &control, &inform );
    }

    if(failures != 0){
        printf("\n %d tests FAILED\n", failures);
        return 1;
    }
    printf("\n tests completed\n");
    return 0;
}
