/* slblttf.c - Example code for GALAHAD_SLBLT package, GALified by */
/* Jari Fowkes, Nick Gould, STFC-Rutherford Appleton Laboratory, */
/* and Alexis Montoison, Argone National Laboratory, 2025-08-19 */
#include <stdlib.h>
/*#include <stdint.h>*/
#include <stdio.h>
#include <math.h>
#include <float.h>
#include "galahad_precision.h"
#include "galahad_cfunctions.h"
#include "galahad_slblt.h"
#ifdef REAL_128
#include <quadmath.h>
#endif

/* tests of the GALAHAD-style high-level interface */

static ipc_ high_level_tests(void) {
    void *data;
    struct slblt_control_type control;
    struct slblt_inform_type inform;
    ipc_ n = 5; // dimension of A
    ipc_ ne = 7; // number of entries of A
    ipc_ dense_ne = 15; // number of elements of A as a dense matrix
    ipc_ row[] = {1, 2, 2, 3, 3, 4, 5}; // row indices
    ipc_ col[] = {1, 1, 5, 2, 3, 3, 5}; // column indices
    ipc_ ptr[] = {1, 2, 4, 6, 7, 8}; // row pointers
    ipc_ rowc[] = {1, 2, 3, 5, 3, 4, 5}; // row indices by columns
    ipc_ ptrc[] = {1, 3, 5, 7, 7, 8}; // column pointers
    rpc_ val[] = {2.0, 3.0, 6.0, 4.0, 1.0, 5.0, 1.0};
    rpc_ valc[] = {2.0, 3.0, 4.0, 6.0, 1.0, 5.0, 1.0};
    rpc_ dense[] = {2.0, 3.0, 0.0, 0.0, 4.0, 1.0, 0.0,
                    0.0, 5.0, 0.0, 0.0, 6.0, 0.0, 0.0, 1.0};
    rpc_ diag[] = {1.0, 2.0, 3.0, 4.0, 5.0};
    rpc_ rhs[] = {8.0, 45.0, 31.0, 15.0, 17.0};
    rpc_ sol[] = {1.0, 2.0, 3.0, 4.0, 5.0};
    rpc_ x[5];
    ipc_ i, d, status, failures = 0;
#ifdef REAL_32
    rpc_ good_x = pow(FLT_EPSILON, 0.3333);
#else
    rpc_ good_x = pow(DBL_EPSILON, 0.3333);
#endif

    printf("\n high-level interface tests\n\n");
    printf(" storage            solve  partial\n");
    for(d=1; d <= 5; d++){
        slblt_initialize(&data, &control, &status);
        control.array_base = 1; // Fortran sparse matrix indexing
        control.print_level = -1;
        switch(d){
            case 1:
                printf(" coordinate       ");
                slblt_analyse_matrix(&control, &data, &status, n,
                                     "coordinate", ne, row, col, NULL);
                if(status >= 0)
                  slblt_factorize_matrix(&data, &status, ne, val);
                break;
            case 2:
                printf(" sparse by rows   ");
                slblt_analyse_matrix(&control, &data, &status, n,
                                     "sparse_by_rows", ne, NULL, col, ptr);
                if(status >= 0)
                  slblt_factorize_matrix(&data, &status, ne, val);
                break;
            case 3:
                printf(" sparse by cols   ");
                slblt_analyse_matrix(&control, &data, &status, n,
                                     "sparse_by_columns", ne, rowc, NULL,
                                     ptrc);
                if(status >= 0)
                  slblt_factorize_matrix(&data, &status, ne, valc);
                break;
            case 4:
                printf(" dense            ");
                slblt_analyse_matrix(&control, &data, &status, n,
                                     "dense", ne, NULL, NULL, NULL);
                if(status >= 0)
                  slblt_factorize_matrix(&data, &status, dense_ne, dense);
                break;
            case 5:
                printf(" diagonal, posdef ");
                control.posdef = true;
                slblt_analyse_matrix(&control, &data, &status, n,
                                     "diagonal", ne, NULL, NULL, NULL);
                if(status >= 0)
                  slblt_factorize_matrix(&data, &status, n, diag);
                break;
        }
        if(status < 0){
            printf(" analyse/factorize status = %" d_ipc_ "\n", status);
            failures++;
            slblt_terminate(&data, &control, &inform);
            continue;
        }

        // solve the system
        for(i=0; i<n; i++) x[i] = (d == 5) ? diag[i] * sol[i] : rhs[i];
        slblt_solve_system(&data, &status, n, x);
        if(status >= 0 && fabs((double) (x[0]-sol[0])) +
           fabs((double) (x[1]-sol[1])) + fabs((double) (x[2]-sol[2])) +
           fabs((double) (x[3]-sol[3])) + fabs((double) (x[4]-sol[4]))
           < good_x){
            printf("     ok ");
        }else{
            printf("   fail ");
            failures++;
        }

        // obtain the solution by partial solves
        if(d == 5){
          for(i=0; i<n; i++) x[i] = diag[i] * sol[i];
          slblt_partial_solve_system("S", &data, &status, n, x);
          if(status >= 0) slblt_partial_solve_system("u", &data, &status,
                                                     n, x);
        }else{
          for(i=0; i<n; i++) x[i] = rhs[i];
          slblt_partial_solve_system("L", &data, &status, n, x);
          if(status >= 0) slblt_partial_solve_system("d", &data, &status,
                                                     n, x);
          if(status >= 0) slblt_partial_solve_system("U", &data, &status,
                                                     n, x);
        }
        if(status >= 0 && fabs((double) (x[0]-sol[0])) +
           fabs((double) (x[1]-sol[1])) + fabs((double) (x[2]-sol[2])) +
           fabs((double) (x[3]-sol[3])) + fabs((double) (x[4]-sol[4]))
           < good_x){
            printf("      ok\n");
        }else{
            printf("    fail\n");
            failures++;
        }
        slblt_information(&data, &inform, &status);
        slblt_terminate(&data, &control, &inform);
    }

    // an unknown storage scheme, and a solve before factorization
    slblt_initialize(&data, &control, &status);
    control.array_base = 1;
    control.print_level = -1;
    slblt_analyse_matrix(&control, &data, &status, n,
                         "unknown", ne, NULL, NULL, NULL);
    if(status != -90){
        printf(" unknown storage: status = %" d_ipc_ "\n", status);
        failures++;
    }
    for(i=0; i<n; i++) x[i] = rhs[i];
    slblt_solve_system(&data, &status, n, x);
    if(status != -31){
        printf(" solve before factorize: status = %" d_ipc_ "\n", status);
        failures++;
    }
    slblt_terminate(&data, &control, &inform);
    if(failures == 0) printf(" all high-level checks ok\n");
    return failures;
}

int main(void) {
   /* Derived types */
   void *akeep, *fkeep;
   struct slblt_control_type control;
   struct slblt_inform_type inform;

   // Initialize derived types
   akeep = NULL; fkeep = NULL; // Important that these are NULL to start with
   slblt_default_control(&control);
   control.array_base = 1; // Fortran sparse matrix indexing
   control.nodend_control.print_level = 0;

    printf(" Fortran sparse matrix indexing\n\n");

   /* Data for matrix:
    * ( 2  1         )
    * ( 1  4  1    1 )
    * (    1  3  2   )
    * (       2 -1   )
    * (    1       2 ) */
   bool posdef = false;
   ipc_ n = 5;
   longc_ ptr[] = {1, 3, 6, 8, 9, 10};
   ipc_ row[] = {1, 2, 2, 3, 5, 3, 4, 4, 5};
   rpc_ val[] = {2.0, 1.0, 4.0, 1.0, 1.0, 3.0, 2.0, -1.0, 2.0};

   // The right-hand side with solution (1.0, 2.0, 3.0, 4.0, 5.0)
   rpc_ x[] = {4.0, 17.0, 19.0, 2.0, 12.0};

   // perform analysis and factorization with data checking
   bool check = true;
   slblt_analyse(check, n, NULL, ptr, row, NULL, &akeep, &control, &inform);
   if(inform.status<0) {
      slblt_free(&akeep, &fkeep);
      exit(1);
   }
   slblt_factor(posdef, NULL, NULL, val, NULL, akeep, &fkeep, &control,
                &inform);
   if(inform.status<0) {
      slblt_free( &akeep, &fkeep );
      exit(1);
   }

   // solve
   slblt_solve1(0, x, akeep, fkeep, &control, &inform);
   if(inform.status<0) {
      slblt_free(&akeep, &fkeep);
      exit(1);
   }
   printf("The computed solution is:");
   for(int i=0; i<n; i++) printf(" %9.2e", (double) x[i]);
   printf("\n");

   /* Determine and print the pivot order */
   ipc_ piv_order[5];
   slblt_enquire_indef(akeep, fkeep, &control, &inform, piv_order, NULL);
   printf("Pivot order:");
   for(int i=0; i<n; i++) printf(" %3d", (int) piv_order[i]);
   printf("\n");

   ipc_ flag = slblt_free(&akeep, &fkeep);
   if(flag!=0) exit(1);

   if(high_level_tests() > 0) exit(1);

   return 0;
}
