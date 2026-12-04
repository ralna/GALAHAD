/* lsqpt.c */
/* Full test for the LSQP C interface using C sparse matrix indexing */

#include <stdio.h>
#include <stdbool.h>
#include <float.h>
#include <math.h>
#include "galahad_precision.h"
#include "galahad_cfunctions.h"
#include "galahad_lsqp.h"
#ifdef REAL_128
#include <quadmath.h>
#endif

// Check that A may be given stored by columns, or dense by rows, with
// the types in any case: the problem is solved, and then solved again with
// different values, so that values given in the wrong order would show;
// the objective values must agree with those for co-ordinate storage

static int test_column_formats(void){
    void *data;
    struct lsqp_control_type control;
    struct lsqp_inform_type inform;
    ipc_ n = 3, m = 2, status;
    ipc_ x_stat[3];
    ipc_ c_stat[2];
    ipc_ A_ne = 4;
    ipc_ A_row[] = {0, 0, 1, 1}, A_col[] = {0, 1, 1, 2};
    ipc_ A_row_c[] = {0, 1, 0, 1}, A_ptr_c[] = {0, 1, 3, 4};
    ipc_ A_perm[] = {0, 2, 1, 3};
    rpc_ A_coord[2][4] = {{2.0, 1.0, 1.0, 1.0}, {2.0, 1.0, 3.0, 1.0}};
    rpc_ A_v[6];
    rpc_ c_l[] = {1.0, 1.0}, c_u[] = {3.0, 3.0};
    rpc_ c[2], y[2];
    rpc_ g[] = {1.0, 2.0, -1.0};
    rpc_ x_l[] = {-1.0, -1.0, -1.0}, x_u[] = {1.0, 2.0, 2.0};
    rpc_ w[] = {1.0, 2.0, 1.0}, x0[] = {0.0, 0.0, 0.0};
    rpc_ x[3], z[3];
    double ref[2] = {0.0, 0.0};
    const char *types[] = {"coordinate", "Sparse_By_Columns",
                           "dense_by_rows", "DENSE_BY_COLUMNS"};
#ifdef REAL_32
    double tol = sqrt(sqrt(FLT_EPSILON));
#else
    double tol = sqrt(sqrt(DBL_EPSILON));
#endif
    int failures = 0;

    printf("\n column storage format tests\n\n");
    for(ipc_ k = 0; k < 4; k++){
        bool ok;
        lsqp_initialize( &data, &control, &status );
        control.f_indexing = false; // C sparse matrix indexing
        lsqp_import( &control, &data, &status, n, m, types[k],
                    A_ne, k == 1 ? A_row_c : A_row, A_col,
                    k == 1 ? A_ptr_c : NULL );
        ok = status == 0;
        for(ipc_ pass = 0; pass < 2 && ok; pass++){

            // set the values in the storage format

            for(ipc_ l = 0; l < 6; l++){
                A_v[l] = 0.0;
            }
            for(ipc_ l = 0; l < 4; l++){
                ipc_ ia = A_row[l], ja = A_col[l];
                if(k == 0){
                    A_v[l] = A_coord[pass][l];
                }else if(k == 1){
                    A_v[l] = A_coord[pass][A_perm[l]];
                }else if(k == 2){
                    A_v[n * ia + ja] = A_coord[pass][l];
                }else{
                    A_v[m * ja + ia] = A_coord[pass][l];
                }
            }
            ipc_ av_ne = k < 2 ? 4 : 6;

            // solve the problem

            for(ipc_ i = 0; i < n; i++) x[i] = 0.0;
            for(ipc_ i = 0; i < m; i++) y[i] = 0.0;
            for(ipc_ i = 0; i < n; i++) z[i] = 0.0;
            lsqp_solve_qp( &data, &status, n, m, w, x0, g, 1.0,
                           av_ne, A_v, c_l, c_u, x_l, x_u, x, c, y, z,
                           x_stat, c_stat );
            lsqp_information( &data, &inform, &status );
            if(inform.status != 0){
                ok = false;
            }else if(k == 0){
                ref[pass] = (double) inform.obj;
            }else{
                double d = (double) inform.obj - ref[pass];
                double s = ref[pass] > 1.0 ? ref[pass] :
                           (-ref[pass] > 1.0 ? -ref[pass] : 1.0);
                if(d > tol * s || -d > tol * s) ok = false;
            }
        }
        if(ok){
            printf(" type %s: ok\n", types[k]);
        }else{
            printf(" type %s: status = %" d_ipc_ " FAILED\n",
                   types[k], inform.status);
            failures++;
        }
        lsqp_terminate( &data, &control, &inform );
    }
    return failures;
}

int main(void) {

    // Derived types
    void *data;
    struct lsqp_control_type control;
    struct lsqp_inform_type inform;

    // Set problem data
    ipc_ n = 3; // dimension
    ipc_ m = 2; // number of general constraints
    rpc_ g[] = {0.0, 2.0, 0.0};   // linear term in the objective
    rpc_ f = 1.0;  // constant term in the objective
    ipc_ A_ne = 4; // Jacobian elements
    ipc_ A_row[] = {0, 0, 1, 1}; // row indices
    ipc_ A_col[] = {0, 1, 1, 2}; // column indices
    ipc_ A_ptr[] = {0, 2, 4}; // row pointers
    rpc_ A_val[] = {2.0, 1.0, 1.0, 1.0}; // values
    rpc_ c_l[] = {1.0, 2.0};   // constraint lower bound
    rpc_ c_u[] = {2.0, 2.0};   // constraint upper bound
    rpc_ x_l[] = {-1.0, - INFINITY, - INFINITY}; // variable lower bound
    rpc_ x_u[] = {1.0, INFINITY, 2.0}; // variable upper bound
    rpc_ w[] = {1.0,1.0,1.0};
    rpc_ x_0[] = {0.0,0.0,0.0};

    // Set output storage
    rpc_ c[m]; // constraint values
    ipc_ x_stat[n]; // variable status
    ipc_ c_stat[m]; // constraint status
    char st = ' ';
    ipc_ status;

    printf(" C sparse matrix indexing\n\n");

    printf(" basic tests of qp storage formats\n\n");

    for( ipc_ d=1; d <= 3; d++){

        // Initialize LSQP
        lsqp_initialize( &data, &control, &status );

        // Set user-defined control options
        control.f_indexing = false; // C sparse matrix indexing

        // Start from 0
        rpc_ x[] = {0.0,0.0,0.0};
        rpc_ y[] = {0.0,0.0};
        rpc_ z[] = {0.0,0.0,0.0};

        switch(d){
            case 1: // sparse co-ordinate storage
                st = 'C';
                lsqp_import( &control, &data, &status, n, m,
                            "coordinate", A_ne, A_row, A_col, NULL );
                lsqp_solve_qp( &data, &status, n, m, w, x_0, g, f,
                               A_ne, A_val, c_l, c_u, x_l, x_u, x, c, y, z,
                               x_stat, c_stat );
                break;
            printf(" case %1" d_ipc_ " break\n",d);
            case 2: // sparse by rows
                st = 'R';
                lsqp_import( &control, &data, &status, n, m,
                             "sparse_by_rows", A_ne, NULL, A_col, A_ptr );
                lsqp_solve_qp( &data, &status, n, m, w, x_0, g, f,
                               A_ne, A_val, c_l, c_u, x_l, x_u, x, c, y, z,
                               x_stat, c_stat );
                break;
            case 3: // dense
                st = 'D';
                ipc_ A_dense_ne = 6; // number of elements of A
                rpc_ A_dense[] = {2.0, 1.0, 0.0, 0.0, 1.0, 1.0};
                lsqp_import( &control, &data, &status, n, m,
                             "dense", A_dense_ne, NULL, NULL, NULL );
                lsqp_solve_qp( &data, &status, n, m, w, x_0, g, f,
                               A_dense_ne, A_dense, c_l, c_u, x_l, x_u,
                               x, c, y, z, x_stat, c_stat );
                break;
            }
        lsqp_information( &data, &inform, &status );

        if(inform.status == 0){
#ifdef REAL_128
// interim replacement for quad output: $GALAHAD/include/galahad_pquad_f.h
#include "galahad_pquad_f.h"
#else
            printf("%c:%6" d_ipc_ " iterations. Optimal objective " 
                   "value = %.2f status = %1" d_ipc_ "\n",
                   st, inform.iter, inform.obj, inform.status);
#endif
        }else{
            printf("%c: LSQP_solve exit status = %1" d_ipc_ "\n", 
                   st, inform.status);
        }
        //printf("x: ");
        //for( ipc_ i = 0; i < n; i++) printf("%f ", x[i]);
        //printf("\n");
        //printf("gradient: ");
        //for( ipc_ i = 0; i < n; i++) printf("%f ", g[i]);
        //printf("\n");

        // Delete internal workspace
        lsqp_terminate( &data, &control, &inform );
    }

    // column storage formats
    if(test_column_formats() != 0) return 1;
}

