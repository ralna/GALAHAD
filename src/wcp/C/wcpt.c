/* wcpf.c */
/* Full test for the WCP C interface using C sparse matrix indexing */

#include <stdio.h>
#include <stdbool.h>
#include <float.h>
#include <math.h>
#include "galahad_precision.h"
#include "galahad_cfunctions.h"
#include "galahad_wcp.h"
#ifdef REAL_128
#include <quadmath.h>
#endif

// Check that A may be given stored by columns, or dense by rows, with
// the types in any case: the problem is solved, and then solved again with
// different values, so that values given in the wrong order would show;
// the objective values must agree with those for co-ordinate storage

static int test_column_formats(void){
    void *data;
    struct wcp_control_type control;
    struct wcp_inform_type inform;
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
    rpc_ x[3], y_l[2], y_u[2], z_l[3], z_u[3];
    double ref[2][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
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
        wcp_initialize( &data, &control, &status );
        control.f_indexing = false; // C sparse matrix indexing
        wcp_import( &control, &data, &status, n, m, types[k],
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
            for(ipc_ i = 0; i < m; i++){ y_l[i] = 0.0; y_u[i] = 0.0; }
            for(ipc_ i = 0; i < n; i++){ z_l[i] = 0.0; z_u[i] = 0.0; }
            wcp_find_wcp( &data, &status, n, m, g, av_ne, A_v,
                          c_l, c_u, x_l, x_u, x, c, y_l, y_u, z_l, z_u,
                          x_stat, c_stat );
            wcp_information( &data, &inform, &status );
            if(inform.status != 0){
                ok = false;
            }else if(k == 0){
                for(ipc_ i = 0; i < n; i++) ref[pass][i] = (double) x[i];
            }else{
                for(ipc_ i = 0; i < n; i++){
                    double d = (double) x[i] - ref[pass][i];
                    if(d > tol || -d > tol) ok = false;
                }
            }
        }
        if(ok){
            printf(" type %s: ok\n", types[k]);
        }else{
            printf(" type %s: status = %" d_ipc_ " FAILED\n",
                   types[k], inform.status);
            failures++;
        }
        wcp_terminate( &data, &control, &inform );
    }
    return failures;
}

int main(void) {

    // Derived types
    void *data;
    struct wcp_control_type control;
    struct wcp_inform_type inform;

    // Set problem data
    ipc_ n = 3; // dimension
    ipc_ m = 2; // number of general constraints
    rpc_ g[] = {0.0, 2.0, 0.0};   // linear term in the objective
    ipc_ A_ne = 4; // Jacobian elements
    ipc_ A_row[] = {0, 0, 1, 1}; // row indices
    ipc_ A_col[] = {0, 1, 1, 2}; // column indices
    ipc_ A_ptr[] = {0, 2, 4}; // row pointers
    rpc_ A_val[] = {2.0, 1.0, 1.0, 1.0 }; // values
    rpc_ c_l[] = {1.0, 2.0};   // constraint lower bound
    rpc_ c_u[] = {2.0, 2.0};   // constraint upper bound
    rpc_ x_l[] = {-1.0, - INFINITY, - INFINITY}; // variable lower bound
    rpc_ x_u[] = {1.0, INFINITY, 2.0}; // variable upper bound

    // Set output storage
    rpc_ c[m]; // constraint values
    ipc_ x_stat[n]; // variable status
    ipc_ c_stat[m]; // constraint status
    char st = ' ';
    ipc_ status;

    printf(" C sparse matrix indexing\n\n");

    printf(" basic tests of wcp storage formats\n\n");

    for( ipc_ d=1; d <= 3; d++){

        // Initialize WCP
        wcp_initialize( &data, &control, &status );

        // Set user-defined control options
        control.f_indexing = false; // C sparse matrix indexing

        // Start from 0
        rpc_ x[] = {0.0,0.0,0.0};
        rpc_ y_l[] = {0.0,0.0};
        rpc_ y_u[] = {0.0,0.0};
        rpc_ z_l[] = {0.0,0.0,0.0};
        rpc_ z_u[] = {0.0,0.0,0.0};

        switch(d){
            case 1: // sparse co-ordinate storage
                st = 'C';
                wcp_import( &control, &data, &status, n, m,
                            "coordinate", A_ne, A_row, A_col, NULL );
                wcp_find_wcp( &data, &status, n, m, g, A_ne, A_val,
                              c_l, c_u, x_l, x_u, x, c, y_l, y_u, z_l, z_u,
                              x_stat, c_stat );
                break;
            printf(" case %1" d_ipc_ " break\n",d);
            case 2: // sparse by rows
                st = 'R';
                wcp_import( &control, &data, &status, n, m,
                             "sparse_by_rows", A_ne, NULL, A_col, A_ptr );
                wcp_find_wcp( &data, &status, n, m, g, A_ne, A_val,
                              c_l, c_u, x_l, x_u, x, c, y_l, y_u, z_l, z_u,
                              x_stat, c_stat );
                break;
            case 3: // dense
                st = 'D';
                ipc_ A_dense_ne = 6; // number of elements of A
                rpc_ A_dense[] = {2.0, 1.0, 0.0, 0.0, 1.0, 1.0};
                wcp_import( &control, &data, &status, n, m,
                             "dense", A_dense_ne, NULL, NULL, NULL );
                wcp_find_wcp( &data, &status, n, m, g, A_dense_ne, A_dense,
                              c_l, c_u, x_l, x_u, x, c, y_l, y_u, z_l, z_u,
                              x_stat, c_stat );
                break;
            }
        wcp_information( &data, &inform, &status );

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
            printf("%c: WCP_solve exit status = %1" d_ipc_ "\n", 
                   st, inform.status);
        }
        //printf("x: ");
        //for( ipc_ i = 0; i < n; i++) printf("%f ", x[i]);
        //printf("\n");
        //printf("gradient: ");
        //for( ipc_ i = 0; i < n; i++) printf("%f ", g[i]);
        //printf("\n");

        // Delete internal workspace
        wcp_terminate( &data, &control, &inform );
    }
    printf("Tests complete\n");

    // column storage formats
    if(test_column_formats() != 0) return 1;
}

