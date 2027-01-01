//* \file galahad_slblt.h */
/**
 * \version   GALAHAD 5.6 - 2027-01-01 AT 12:57 GMT
 */

#ifdef __cplusplus
extern "C" {
#else
#include <stdbool.h>
#include <stdint.h>
#endif

// include guard
#ifndef GALAHAD_SLBLT_H
#define GALAHAD_SLBLT_H

// precision
#include "galahad_precision.h"
#include "galahad_cfunctions.h"

// required packages
#include "galahad_nodend.h"

/************************************
 * Derived types
 ************************************/

struct slblt_control_type {
   ipc_ array_base; // Not in Fortran type
   ipc_ print_level;
   ipc_ out;
   ipc_ error;
   ipc_ warning;
   ipc_ ordering;
   ipc_ nemin;
   bool ignore_numa;
   real_sp_ max_load_inbalance;
   ipc_ scaling;
   int64_t small_subtree_threshold;
   ipc_ block_size;
   bool action;
   bool posdef; // A positive definite? (used by slblt_factorize_matrix)
   ipc_ pivot_method;
   ipc_ panel_width;
   int64_t memory_release_threshold;
   ipc_ blas_threads;
   rpc_ absolute_pivot_tolerance;
   rpc_ relative_pivot_tolerance;
   struct nodend_control_type nodend_control;
   rpc_ multiplier;
   real_sp_ min_loadbalance;
   ipc_ failed_pivot_method;
   // char unused[80]; // Allow for future expansion
};

struct slblt_inform_type {
   ipc_ status;
   ipc_ matrix_dup;
   ipc_ matrix_missing_diag;
   ipc_ matrix_outrange;
   ipc_ matrix_rank;
   ipc_ maxdepth;
   ipc_ maxfront;
   ipc_ maxsupernode;
   ipc_ num_delay;
   int64_t num_factor;
   int64_t num_flops;
   ipc_ num_neg;
   ipc_ num_sup;
   ipc_ num_two;
   ipc_ alloc_status;
   char bad_alloc[81];
   struct nodend_inform_type nodend_inform;
   ipc_ not_first_pass;
   ipc_ not_second_pass;
   ipc_ nparts;
   int64_t flops;
   // char unused[76]; // Allow for future expansion
};

/************************************
 * Basic subroutines
 ************************************/

/* Initialize control to defaults */
void slblt_default_control(struct slblt_control_type *control);
/* Perform analysis phase for CSC data */
void slblt_analyse(bool check, ipc_ n, ipc_ *order, const int64_t *ptr,
      const ipc_ *row, const rpc_ *val, void **akeep,
      const struct slblt_control_type *control,
      struct slblt_inform_type *inform);
void slblt_analyse_ptr32(bool check, ipc_ n, ipc_ *order, const ipc_ *ptr,
      const ipc_ *row, const rpc_ *val, void **akeep,
      const struct slblt_control_type *control,
      struct slblt_inform_type *inform);
/* Perform analysis phase for coordinate data */
void slblt_analyse_coord(ipc_ n, ipc_ *order, int64_t ne, const ipc_ *row,
      const ipc_ *col, const rpc_ *val, void **akeep,
      const struct slblt_control_type *control,
      struct slblt_inform_type *inform);
/* Perform numerical factorization */
void slblt_factor(bool posdef, const int64_t *ptr, const ipc_ *row,
      const rpc_ *val, rpc_ *scale, void *akeep, void **fkeep,
      const struct slblt_control_type *control,
      struct slblt_inform_type *inform);
void slblt_factor_ptr32(bool posdef, const ipc_ *ptr, const ipc_ *row,
      const rpc_ *val, rpc_ *scale, void *akeep, void **fkeep,
      const struct slblt_control_type *control,
      struct slblt_inform_type *inform);
/* Perform triangular solve(s) for single rhs */
void slblt_solve1(ipc_ job, rpc_ *x1, void *akeep, void *fkeep,
      const struct slblt_control_type *control,
      struct slblt_inform_type *inform);
/* Perform triangular solve(s) for one or more rhs */
void slblt_solve(ipc_ job, ipc_ nrhs, rpc_ *x, ipc_ ldx, void *akeep,
      void *fkeep, const struct slblt_control_type *control,
      struct slblt_inform_type *inform);
/* Free memory */
ipc_ slblt_free_akeep(void **akeep);
ipc_ slblt_free_fkeep(void **fkeep);
ipc_ slblt_free(void **akeep, void **fkeep);

/************************************
 * Advanced subroutines
 ************************************/

/* Retrieve information on pivots (positive-definite case) */
void slblt_enquire_posdef(const void *akeep, const void *fkeep,
      const struct slblt_control_type *control,
      struct slblt_inform_type *inform, rpc_ *d);
/* Retrieve information on pivots (indefinite case) */
void slblt_enquire_indef(const void *akeep, const void *fkeep,
      const struct slblt_control_type *control,
      struct slblt_inform_type *inform, ipc_ *piv_order, rpc_ *d);
/* Alter pivots (indefinite case only) */
void slblt_alter(const rpc_ *d, const void *akeep, void *fkeep,
      const struct slblt_control_type *control,
      struct slblt_inform_type *inform);

/************************************
 * GALAHAD-style high-level interface
 ************************************/

// *-*-*-*-*-*-*-*-*-    S L B L T _ I N I T I A L I Z E    -*-*-*-*-*-*-*-*-*

void slblt_initialize( void **data,
                       struct slblt_control_type *control,
                       ipc_ *status );

/*!<
 Set default control values and initialize private data

 @param[in,out] data  holds private internal data

 @param[out] control is a struct containing control information
              (see slblt_control_type)

 @param[out] status is a scalar variable of type ipc_, that gives
    the exit status from the package. Possible values are:
  \li  0. The initialization was succesful.
*/

// *-*-*-*-*-*-*-*-    S L B L T _ R E A D _ S P E C F I L E   -*-*-*-*-*-*-*

void slblt_read_specfile( struct slblt_control_type *control,
                          const char specfile[] );

/*!<
  Read the content of a specification file, and assign values associated
  with given keywords to the corresponding control parameters.
  An in-depth discussion of specification files is
  \link galahad_spec_file available here \endlink, and a full list of
  keywords that may be set is given in the specfile section of the
  Fortran documentation provided in $GALAHAD/doc/slblt.pdf.

  @param[in,out] control is a struct containing control information
              (see slblt_control_type)
  @param[in]  specfile  is a character string containing the name of
              the specification file
*/

// *-*-*-*-*-*-*-*-    S L B L T _ A N A L Y S E _ M A T R I X   -*-*-*-*-*-*-

void slblt_analyse_matrix( struct slblt_control_type *control,
                           void **data,
                           ipc_ *status,
                           ipc_ n,
                           const char type[],
                           ipc_ ne,
                           const ipc_ row[],
                           const ipc_ col[],
                           const ipc_ ptr[] );

/*!<
 Import structural matrix data into internal storage, and analyse
 the sparsity pattern prior to factorization

 @param[in] control is a struct whose members provide control
  paramters for the remaining prcedures (see slblt_control_type)

 @param[in,out] data holds private internal data

 @param[out] status is a scalar variable of type ipc_, that gives
    the exit status from the package. \n
    Possible values are:
  \li  0. The import and analysis were conducted succesfully.
  \li  1 to 8. The analysis was conducted succesfully, but with a warning;
       see inform.status in slblt_inform_type for details.
  \li -1. An allocation error occurred. A message indicating the offending
       array is written on unit control.error, and the returned allocation
       status and a string containing the name of the offending array
       are held in inform.alloc_status and inform.bad_alloc respectively.
  \li -3. One of the restrictions n \f$\geq\f$ 0 and ne \f$\geq\f$ 0 has
       been violated, or there are no valid entries.
  \li -29. METIS is not available.
  \li -39. control.ordering = 0, but a user-supplied pivot order is not
       available with this interface.
  \li -79. An array required for the requested storage scheme is NULL.
  \li -90. The requested storage scheme is not one of those supported.

 @param[in] n is a scalar variable of type ipc_, that holds the number of
    rows in the symmetric matrix \f$A\f$.

 @param[in] type is a one-dimensional array of type char that specifies the
   \link main_symmetric_matrices symmetric storage scheme \endlink
   used for the matrix \f$A\f$. It should be one of 'coordinate',
   'sparse_by_rows', 'sparse_by_columns', 'dense' or 'diagonal';
   lower or upper case variants are allowed.

 @param[in] ne is a scalar variable of type ipc_, that holds the number of
   entries in the lower triangular part of \f$A\f$ in the sparse co-ordinate
   storage scheme. It need not be set for any of the other schemes.

 @param[in] row is a one-dimensional array of size ne and type ipc_, that
   holds the row indices of the lower triangular part of \f$A\f$ in the
   sparse co-ordinate or sparse column-wise storage schemes. It need not
   be set for any of the other schemes, and in this case can be NULL.

 @param[in] col is a one-dimensional array of size ne and type ipc_,
   that holds the column indices of the lower triangular part of \f$A\f$ in
   either the sparse co-ordinate, or the sparse row-wise storage scheme. It
   need not be set for any of the other schemes, and in this case can be NULL.

 @param[in]  ptr is a one-dimensional array of size n+1 and type ipc_,
   that holds the starting position of each row (sparse row-wise scheme)
   or column (sparse column-wise scheme) of the lower triangular part of
   \f$A\f$, as well as the total number of entries. It need not be set
   when the other schemes are used, and in this case can be NULL.
*/

// *-*-*-*-*-*-*-*-    S L B L T _ R E S E T _ C O N T R O L   -*-*-*-*-*-*-*-

void slblt_reset_control( struct slblt_control_type *control,
                          void **data,
                          ipc_ *status );

/*!<
 Reset control parameters after import if required.

 @param[in] control is a struct whose members provide control
  paramters for the remaining prcedures (see slblt_control_type)

 @param[in,out] data holds private internal data

 @param[out] status is a scalar variable of type ipc_, that gives
    the exit status from the package. Possible values are:
  \li  0. The reset was succesful.
*/

//  *-*-*-*-*-*-*-   S L B L T _ f a c t o r i z e _ m a t r i x   -*-*-*-*-*-*-

void slblt_factorize_matrix( void **data,
                             ipc_ *status,
                             ipc_ ne,
                             const rpc_ val[] );

/*!<
 Factorize the symmetric matrix \f$A\f$. If control.posdef is true,
 a Cholesky factorization \f$A = P L L^T P^T\f$ is sought, and otherwise
 an indefinite factorization \f$A = P L B L^T P^T\f$, where \f$B\f$ is
 block diagonal with 1x1 and 2x2 blocks.

 @param[in,out] data holds private internal data

 @param[out] status is a scalar variable of type ipc_, that gives
    the exit status from the package. \n
    Possible values are:
  \li  0. The factors were generated succesfully.
  \li  7. The matrix is singular, but the factorization was completed
       as control.action is true.
  \li -1. An allocation error occurred. A message indicating the offending
       array is written on unit control.error, and the returned allocation
       status and a string containing the name of the offending array
       are held in inform.alloc_status and inform.bad_alloc respectively.
  \li -3. ne is smaller than the number of entries recorded by
       slblt_analyse_matrix.
  \li -20. control.posdef is true, but the matrix is not positive definite.
  \li -31. slblt_analyse_matrix has not been called.
  \li -49. control.scaling = 3, but the analysis did not use a
       matching-based ordering.
  \li -51. OpenMP cancellation is disabled (set OMP_CANCELLATION=true).
  \li -58. The matrix is singular and control.action is false.

 @param[in] ne is a scalar variable of type ipc_, that holds the number of
    entries in the lower triangular part of the symmetric matrix \f$A\f$.

 @param[in] val is a one-dimensional array of size ne and type rpc_,
    that holds the values of the entries of the lower triangular part of the
    symmetric matrix \f$A\f$ in the same order as that of the indices
    given to slblt_analyse_matrix.
*/

//  *-*-*-*-*-*-*-*-*-   S L B L T _ s o l v e _ s y s t e m   -*-*-*-*-*-*-*-*-

void slblt_solve_system( void **data,
                         ipc_ *status,
                         ipc_ n,
                         rpc_ sol[] );

/*!<
 Solve the linear system \f$Ax=b\f$.

 @param[in,out] data holds private internal data

 @param[out] status is a scalar variable of type ipc_, that gives
    the exit status from the package. \n
    Possible values are:
  \li  0. The required solution was obtained.
  \li -1. An allocation error occurred.
  \li -3. n is not the order of \f$A\f$.
  \li -31. slblt_factorize_matrix has not been called succesfully.

 @param[in] n is a scalar variable of type ipc_, that holds the number of
    entries in the vectors \f$b\f$ and \f$x\f$.

 @param[in,out] sol is a one-dimensional array of size n and type rpc_.
    On entry, it must hold the vector \f$b\f$. On a successful exit,
    its contains the solution \f$x\f$.
*/

//  *-*-*-*-*-   S L B L T _ p a r t i a l _ s o l v e _ s y s t e m   -*-*-*-*-

void slblt_partial_solve_system( const char part[],
                                 void **data,
                                 ipc_ *status,
                                 ipc_ n,
                                 rpc_ sol[] );

/*!<
 Given the factorization \f$A = P L B L^T P^T\f$,
 solve the linear system \f$Mx=b\f$, where \f$M\f$ is one of
 \f$P L\f$, \f$B\f$, \f$L^T P^T\f$ or, if \f$A\f$ was factorized
 as positive definite (and thus \f$B = I\f$), \f$P L\f$.

 @param[in] part is a one-dimensional array of type char that specifies the
   component \f$M\f$ of the factorization that is to be used.
   It should be one of "L", "D" (or "B"), "U" or "S", and these correspond
   to the parts \f$P L\f$, \f$B\f$, \f$L^T P^T\f$ and \f$P L\f$
   (positive-definite case only); lower or upper case variants are allowed.

 @param[in,out] data holds private internal data

 @param[out] status is a scalar variable of type ipc_, that gives
    the exit status from the package. \n
    Possible values are:
  \li  0. The required solution was obtained.
  \li -1. An allocation error occurred.
  \li -3. part is not one of "L", "D", "B", "U" or "S" (in either case),
       or n is not the order of \f$A\f$.
  \li -31. slblt_factorize_matrix has not been called succesfully.
  \li -59. part = "S" has been requested after an indefinite factorization.

 @param[in] n is a scalar variable of type ipc_, that holds the number of
    entries in the vectors \f$b\f$ and \f$x\f$.

 @param[in,out] sol is a one-dimensional array of size n and type rpc_.
    On entry, it must hold the vector \f$b\f$. On a successful exit,
    its contains the solution \f$x\f$.
*/

// *-*-*-*-*-*-*-*-*-*-    S L B L T  _ I N F O R M A T I O N   -*-*-*-*-*-*-*-*

void slblt_information( void **data,
                        struct slblt_inform_type *inform,
                        ipc_ *status );

/*!<
  Provides output information

  @param[in,out] data  holds private internal data

  @param[out] inform   is a struct containing output information
              (see slblt_inform_type)

  @param[out] status   is a scalar variable of type ipc_, that gives
              the exit status from the package.
              Possible values are (currently):
  \li  0. The values were recorded succesfully
*/

// *-*-*-*-*-*-*-*-*-*-    S L B L T  _ T E R M I N A T E   -*-*-*-*-*-*-*-*-*-

void slblt_terminate( void **data,
                      struct slblt_control_type *control,
                      struct slblt_inform_type *inform );

/*!<
  Deallocate all internal private storage

  @param[in,out] data  holds private internal data

  @param[out] control  is a struct containing control information
              (see slblt_control_type)

  @param[out] inform   is a struct containing output information
              (see slblt_inform_type)
*/

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif // GALAHAD_SLBLT_H
