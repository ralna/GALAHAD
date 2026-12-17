//* \file galahad_dlp.h */

/*
 * THIS VERSION: GALAHAD 5.6 - 2026-12-17 AT 12:10 GMT.
 *
 *-*-*-*-*-*-*-*-*-  GALAHAD_DLP C INTERFACE  *-*-*-*-*-*-*-*-*-*-
 *
 *  Copyright reserved, Gould/Orban/Toint, for GALAHAD productions
 *  Principal author: Nick Gould
 *
 *  History -
 *   originally released GALAHAD Version 5.6. December 17th 2026
 *
 *  For full documentation, see
 *   http://galahad.rl.ac.uk/galahad-www/specs.html
 */

/*! \mainpage GALAHAD C package dlp

  \section dlp_intro Introduction

  \subsection dlp_purpose Purpose

  This package uses a dual gradient-projection method
  to solve the <b>linear programming problem</b>
  \f[\mbox{minimize}\;\; q(x) = g^T x + f \f]
\manonly
  \n
  minimize q(x) := g^T x + f
  \n
\endmanonly
  subject to the general linear constraints
  \f[c_i^l  \leq  a_i^Tx  \leq c_i^u, \;\;\; i = 1, \ldots , m,\f]
\manonly
  \n
   c_i^l \[<=] a_i^Tx \[<=] c_i^u, i = 1, ... , m,
  \n
\endmanonly
  and the simple bound constraints
  \f[x_j^l  \leq  x_j \leq x_j^u, \;\;\; j = 1, \ldots , n,\f]
\manonly
  \n
   x_j^l \[<=] x_j \[<=] x_j^u, j = 1, ... , n,
  \n
\endmanonly
  where the vectors \f$g\f$, \f$a_i\f$, \f$c^l\f$, \f$c^u\f$, \f$x^l\f$,
  \f$x^u\f$ and the scalar \f$f\f$ are given.
  Any of the constraint bounds \f$c_i^l\f$, \f$c_i^u\f$,
  \f$x_j^l\f$ and \f$x_j^u\f$ may be infinite.
  Full advantage is taken of any zero coefficients in the matrix
  \f$A\f$ whose rows are the transposes of the vectors \f$a_i\f$.

  The control, inform and time structures for the package are those
  for the package DQP, namely \link dqp_control_type \endlink,
  \link dqp_inform_type \endlink and \link dqp_time_type \endlink;
  the default values of the control parameters set by
  \link dlp_initialize \endlink differ from those for DQP only in that the
  required primal accuracies control.stop_abs_p and control.stop_rel_p
  are \f$\epsilon^{1/2}\f$, where \f$\epsilon\f$ is the machine precision,
  and that the names of the SIF and QPLIB files that may be generated
  are DLPPROB.SIF and DLPPROB.qplib.

  \subsection dlp_authors Authors

  N. I. M. Gould, STFC-Rutherford Appleton Laboratory,
  England.

  C interface, additionally J. Fowkes, STFC-Rutherford Appleton Laboratory.

  Julia interface, additionally A. Montoison and D. Orban, Polytechnique Montréal.

  \subsection dlp_date Originally released

  January 2015, C interface December 2026.

  \subsection dlp_terminology Terminology

  The required solution \f$x\f$ necessarily satisfies
  the primal optimality conditions
  \f[\mbox{(1a) $\hspace{66mm} A x = c\hspace{66mm}$}\f]
\manonly
  \n
  (1a) A x = c
  \n
\endmanonly
  and
  \f[\mbox{(1b) $\hspace{52mm} c^l \leq c \leq c^u, \;\; x^l \leq x \leq x^u,\hspace{52mm}$} \f]
\manonly
  \n
  (1b) c^l \[<=] c \[<=] c^u, x^l \[<=] x \[<=] x^u,
  \n
\endmanonly
  the dual optimality conditions
  \f[\mbox{(2a) $\hspace{3mm} g = A^T y + z$}\f]
\manonly
  \n
  (2a) g = A^T y + z
  \n
\endmanonly
  where
  \f[\mbox{(2b) $\hspace{24mm} y = y^l + y^u, \;\; z = z^l + z^u, \,\,
   y^l \geq 0 , \;\;  y^u \leq 0 , \;\;
   z^l \geq 0 \;\; \mbox{and} \;\; z^u \leq 0,\hspace{24mm}$} \f]
\manonly
  \n
   (2b) y = y^l + y^u, z = z^l + z^u, y^l \[>=] 0, y^u \[<=] 0,
        z^l \[>=] 0 and z^u \[<=] 0,
  \n
\endmanonly
  and the complementary slackness conditions
  \f[\mbox{(3) $\hspace{12mm}
  ( A x - c^l )^T y^l = 0  ,\;\;  ( A x - c^u )^T y^u = 0  ,\;\;
  (x -x^l )^T z^l = 0 \;\;  \mbox{and} \;\; (x -x^u )^T z^u = 0,\hspace{12mm} $}\f]
\manonly
  \n
  (3) (A x - c^l)^T y^l = 0, (A x - c^u)^T y^u = 0,
      (x -x^l)^T z^l = 0 and (x -x^u)^T z^u = 0,
  \n
\endmanonly
  where the vectors \f$y\f$ and \f$z\f$ are
  known as the Lagrange multipliers for
  the general linear constraints, and the dual variables for the bounds,
  respectively, and where the vector inequalities hold component-wise.

  \subsection dlp_method Method

  The dual gradient-projection method used by the package DQP requires
  that the objective function be strictly convex. The linear program is
  therefore solved as a sequence of perturbed problems
  \f[\mbox{minimize}\;\; g^T x + f + \frac{\delta}{2} x^T x \f]
\manonly
  \n
  minimize g^T x + f + delta/2 x^T x
  \n
\endmanonly
  subject to the same constraints, each by DQP, with decreasing values of
  the perturbation \f$\delta > 0\f$; the initial perturbation and the
  factor by which it is reduced are given by control.initial_perturbation
  and control.perturbation_reduction. After each perturbed problem has
  been solved, an attempt is made to find the solution of the linear
  program directly, by solving the linear equations defined by the
  constraints and bounds that are active at the solution of the perturbed
  problem (a "pounce"). If this fails, the solution of the perturbed problem
  is extrapolated towards a zero perturbation for as long as its active set
  remains unchanged; if the extrapolated point is optimal for the linear
  program, it is accepted, and otherwise the perturbation is reduced and the
  next perturbed problem is solved, warm started from the solution of the
  last. The process fails if the perturbation falls below
  control.final_perturbation before the solution of the linear program has
  been found.

  \subsection dlp_references Reference

  The basic algorithm for each perturbed problem is described in

  N. I. M. Gould and D. P. Robinson,
  ``A dual gradient-projection method
  for large-scale strictly-convex quadratic problems'',
  Computational Optimization and Applications
  <b>67(1)</b> (2017) 1-38.

  \subsection dlp_call_order Call order

  To solve a given problem, functions from the dlp package must be called
  in the following order:

  - \link dlp_initialize \endlink - provide default control parameters and
      set up initial data structures
  - \link dlp_read_specfile \endlink (optional) - override control values
      by reading replacement values from a file
  - \link dlp_import \endlink - set up problem data structures and fixed
      values
  - \link dlp_reset_control \endlink (optional) - possibly change control
      parameters if a sequence of problems are being solved
  - \link dlp_solve_lp \endlink - solve the linear program
  - \link dlp_information \endlink (optional) - recover information about
    the solution and solution process
  - \link dlp_terminate \endlink - deallocate data structures

  \latexonly
  See Section~\ref{examples} for examples of use.
  \endlatexonly
  \htmlonly
  See the <a href="examples.html">examples tab</a> for illustrations of use.
  \endhtmlonly
  \manonly
  See the examples section for illustrations of use.
  \endmanonly

  \subsection main_unsymmetric_matrices Unsymmetric matrix storage formats

  The unsymmetric \f$m\f$ by \f$n\f$ constraint matrix \f$A\f$ may be presented
  and stored in a variety of convenient input formats.

  Both C-style (0 based)  and fortran-style (1-based) indexing is allowed.
  Choose \c control.f_indexing as \c false for C style and \c true for
  fortran style; the discussion below presumes C style, but add 1 to
  indices for the corresponding fortran version.

  Wrappers will automatically convert between 0-based (C) and 1-based
  (fortran) array indexing, so may be used transparently from C. This
  conversion involves both time and memory overheads that may be avoided
  by supplying data that is already stored using 1-based indexing.

  \subsubsection unsymmetric_matrix_dense Dense row-wise storage format

  The matrix \f$A\f$ is stored as a compact  dense matrix by rows, that is,
  the values of the entries of each row in turn are
  stored in order within an appropriate real one-dimensional array.
  In this case, component \f$n \ast i + j\f$  of the storage array A_val
  will hold the value \f$A_{ij}\f$ for \f$0 \leq i \leq m-1\f$,
  \f$0 \leq j \leq n-1\f$.
  The type string 'dense_by_rows' is a synonym for 'dense'.

  \subsubsection unsymmetric_matrix_dense_by_columns Dense column-wise storage format

  The matrix \f$A\f$ is stored as a compact dense matrix by columns, that is,
  the values of the entries of each column in turn are
  stored in order within an appropriate real one-dimensional array.
  In this case, component \f$m \ast j + i\f$ of the storage array A_val
  will hold the value \f$A_{ij}\f$ for \f$0 \leq i \leq m-1\f$,
  \f$0 \leq j \leq n-1\f$.

  \subsubsection unsymmetric_matrix_coordinate Sparse co-ordinate storage format

  Only the nonzero entries of the matrices are stored.
  For the \f$l\f$-th entry, \f$0 \leq l \leq ne-1\f$, of \f$A\f$,
  its row index i, column index j
  and value \f$A_{ij}\f$,
  \f$0 \leq i \leq m-1\f$,  \f$0 \leq j \leq n-1\f$,  are stored as
  the \f$l\f$-th components of the integer arrays A_row and
  A_col and real array A_val, respectively, while the number of nonzeros
  is recorded as A_ne = \f$ne\f$.

  \subsubsection unsymmetric_matrix_row_wise Sparse row-wise storage format

  Again only the nonzero entries are stored, but this time
  they are ordered so that those in row i appear directly before those
  in row i+1. For the i-th row of \f$A\f$ the i-th component of the
  integer array A_ptr holds the position of the first entry in this row,
  while A_ptr(m) holds the total number of entries.
  The column indices j, \f$0 \leq j \leq n-1\f$, and values
  \f$A_{ij}\f$ of the  nonzero entries in the i-th row are stored in components
  l = A_ptr(i), \f$\ldots\f$, A_ptr(i+1)-1,  \f$0 \leq i \leq m-1\f$,
  of the integer array A_col, and real array A_val, respectively.

  \subsubsection unsymmetric_matrix_column_wise Sparse column-wise storage format

  Once again only the nonzero entries are stored, but this time
  they are ordered so that those in column j appear directly before those
  in column j+1. For the j-th column of \f$A\f$ the j-th component of the
  integer array A_ptr holds the position of the first entry in this column,
  while A_ptr(n) holds the total number of entries.
  The row indices i, \f$0 \leq i \leq m-1\f$, and values
  \f$A_{ij}\f$ of the nonzero entries in the j-th column are stored in
  components l = A_ptr(j), \f$\ldots\f$, A_ptr(j+1)-1, \f$0 \leq j \leq n-1\f$,
  of the integer array A_row, and real array A_val, respectively.
  For sparse matrices, the row- and column-wise schemes almost always
  require less storage than the co-ordinate scheme.
 */

#ifdef __cplusplus
extern "C" {
#else
#include <stdbool.h>
#include <stdint.h>
#endif

// include guard
#ifndef GALAHAD_DLP_H
#define GALAHAD_DLP_H

// precision
#include "galahad_precision.h"
#include "galahad_cfunctions.h"

// required packages: DLP uses the control, inform and time structures of DQP
#include "galahad_dqp.h"

// *-*-*-*-*-*-*-*-*-*-    D L P  _ I N I T I A L I Z E    -*-*-*-*-*-*-*-*-*

void dlp_initialize( void **data,
                     struct dqp_control_type *control,
                     ipc_ *status );

/*!<
 Set default control values and initialize private data

  @param[in,out] data holds private internal data

  @param[out] control is a struct containing control information
              (see dqp_control_type)

  @param[out] status is a scalar variable of type ipc_, that gives
    the exit status from the package. Possible values are (currently):
    \li  0. The initialization was successful.
*/

// *-*-*-*-*-*-*-*-*-    D L P  _ R E A D _ S P E C F I L E   -*-*-*-*-*-*-*

void dlp_read_specfile( struct dqp_control_type *control,
                        const char specfile[] );

/*!<
  Read the content of a specification file, and assign values associated
  with given keywords to the corresponding control parameters.
  By default, the specification file will be named RUNDLP.SPC and
  lie in the current directory.
  Refer to $GALAHAD/src/dlp/DLP.template for a list of keywords that may
  be set.

  @param[in,out]  control is a struct containing control information
              (see dqp_control_type)
  @param[in]  specfile is a character string containing the name of
              the specification file
*/

// *-*-*-*-*-*-*-*-*-*-*-*-    D L P  _ I M P O R T   -*-*-*-*-*-*-*-*-*-*

void dlp_import( struct dqp_control_type *control,
                 void **data,
                 ipc_ *status,
                 ipc_ n,
                 ipc_ m,
                 const char A_type[],
                 ipc_ A_ne,
                 const ipc_ A_row[],
                 const ipc_ A_col[],
                 const ipc_ A_ptr[] );

/*!<
 Import problem data into internal storage prior to solution.

 @param[in] control is a struct whose members provide control
  parameters for the remaining procedures (see dqp_control_type)

 @param[in,out] data holds private internal data

 @param[in,out] status is a scalar variable of type ipc_, that gives
    the exit status from the package. Possible values are:
  \li  0. The import was successful
  \li -1. An allocation error occurred. A message indicating the
       offending array is written on unit control.error, and the
       returned allocation status and a string containing the name
       of the offending array are held in inform.alloc_status and
       inform.bad_alloc respectively.
  \li -2. A deallocation error occurred.  A message indicating the
       offending array is written on unit control.error and the
       returned allocation status and a string containing the
       name of the offending array are held in
       inform.alloc_status and inform.bad_alloc respectively.
  \li -79. An optional array required by the chosen storage scheme (for
       example A_ptr for 'sparse_by_rows') has not been provided.
  \li -90. A storage type does not contain one of the relevant strings
       'dense', 'dense_by_rows', 'dense_by_columns', 'coordinate',
       'sparse_by_rows' or 'sparse_by_columns'.

 @param[in] n is a scalar variable of type ipc_, that holds the number of
    variables.

 @param[in] m is a scalar variable of type ipc_, that holds the number of
    general linear constraints.

 @param[in]  A_type is a one-dimensional array of type char that specifies the
   \link main_unsymmetric_matrices unsymmetric storage scheme \endlink
   used for the constraint matrix, \f$A\f$. It should be one of 'coordinate',
   'sparse_by_rows', 'sparse_by_columns', 'dense', 'dense_by_rows' or
   'dense_by_columns'; lower or upper case variants are allowed.

 @param[in]  A_ne is a scalar variable of type ipc_, that holds the number of
   entries in \f$A\f$ in the sparse co-ordinate storage scheme.
   It need not be set for any of the other schemes.

 @param[in]  A_row is a one-dimensional array of size A_ne and type ipc_, that
   holds the row indices of \f$A\f$ in the sparse co-ordinate or sparse
   column-wise storage schemes. It need not be set for any of the other
   schemes, and in this case can be NULL.

 @param[in]  A_col is a one-dimensional array of size A_ne and type ipc_,
   that holds the column indices of \f$A\f$ in either the sparse co-ordinate,
   or the sparse row-wise storage scheme. It need not be set when the other
   storage schemes are used, and in this case can be NULL.

 @param[in]  A_ptr is a one-dimensional array of size m+1 (sparse row-wise
   scheme) or n+1 (sparse column-wise scheme) and type ipc_, that holds the
   starting position of each row of \f$A\f$ in the sparse row-wise storage
   scheme, or of each column in the sparse column-wise scheme, as well as the
   total number of entries. It need not be set when the other schemes are used,
   and in this case can be NULL.
*/


//  *-*-*-*-*-*-*-*-*-   D L P _ R E S E T _ C O N T R O L   -*-*-*-*-*-*-*-*

void dlp_reset_control( struct dqp_control_type *control,
                        void **data,
                        ipc_ *status );

/*!<
 Reset control parameters after import if required.

 @param[in] control is a struct whose members provide control
  parameters for the remaining procedures (see dqp_control_type)

 @param[in,out] data holds private internal data

 @param[in,out] status is a scalar variable of type ipc_, that gives
    the exit status from the package. Possible values are:
  \li  0. The import was successful.
 */

//  -*-*-*-*-*-*-*-*-*-*-*-   D L P _ S O L V E _ L P  -*-*-*-*-*-*-*-*-*-*-*-*-

void dlp_solve_lp( void **data,
                   ipc_ *status,
                   ipc_ n,
                   ipc_ m,
                   const rpc_ g[],
                   const rpc_ f,
                   ipc_ a_ne,
                   const rpc_ A_val[],
                   const rpc_ c_l[],
                   const rpc_ c_u[],
                   const rpc_ x_l[],
                   const rpc_ x_u[],
                   rpc_ x[],
                   rpc_ c[],
                   rpc_ y[],
                   rpc_ z[],
                   ipc_ x_stat[],
                   ipc_ c_stat[] );

/*!<
 Solve the linear program.

 @param[in,out] data holds private internal data

 @param[in,out] status is a scalar variable of type ipc_, that gives
    the entry and exit status from the package. \n
    Possible exit values are:
  \li  0. The run was successful.

  \li -1. An allocation error occurred. A message indicating the offending
       array is written on unit control.error, and the returned allocation
       status and a string containing the name of the offending array
       are held in inform.alloc_status and inform.bad_alloc respectively.
  \li -2. A deallocation error occurred.  A message indicating the offending
       array is written on unit control.error and the returned allocation
       status and a string containing the name of the offending array
       are held in inform.alloc_status and inform.bad_alloc respectively.
  \li -3. The restrictions n > 0 and m >= 0 or requirement that A_type
       contains its relevant string 'dense', 'dense_by_rows',
       'dense_by_columns', 'coordinate', 'sparse_by_rows' or
       'sparse_by_columns' has been violated.
  \li -4. The constraint bounds are inconsistent.
  \li -5. The constraints appear to have no feasible point.
  \li -7. The objective function appears to be unbounded from below on the
       feasible set.
  \li -9. The analysis phase of the factorization failed; the return status
         from the factorization package is given in the component
         inform.factor_status
  \li -10. The factorization failed; the return status from the factorization
         package is given in the component inform.factor_status.
  \li -11. The solution of a set of linear equations using factors from the
         factorization package failed; the return status from the factorization
         package is given in the component inform.factor_status.
  \li -16. The problem is so ill-conditioned that further progress is
           impossible.
  \li -17. The step is too small to make further impact, or the perturbation
           has reached control.final_perturbation before the solution of the
           linear program was found.
  \li -18. Too many iterations have been performed. This may happen if
         control.maxit is too small, but may also be symptomatic of
         a badly scaled problem.
  \li -19. The CPU or system clock time limit has been reached. This may
         happen if control.cpu_time_limit or control.clock_time_limit is too
         small, but may also be symptomatic of a badly scaled problem.

 @param[in] n is a scalar variable of type ipc_, that holds the number of
    variables

 @param[in] m is a scalar variable of type ipc_, that holds the number of
    general linear constraints.

 @param[in] g is a one-dimensional array of size n and type rpc_, that
    holds the linear term \f$g\f$ of the objective function.
    The j-th component of g, j = 0, ... ,  n-1, contains  \f$g_j \f$.

 @param[in] f is a scalar of type rpc_, that
    holds the constant term \f$f\f$ of the objective function.

 @param[in] a_ne is a scalar variable of type ipc_, that holds the number of
    entries in the constraint matrix \f$A\f$.

 @param[in] A_val is a one-dimensional array of size a_ne and type rpc_,
    that holds the values of the entries of the constraint matrix
    \f$A\f$ in any of the available storage schemes.

 @param[in] c_l is a one-dimensional array of size m and type rpc_, that
    holds the lower bounds \f$c^l\f$ on the constraints \f$A x\f$.
    The i-th component of c_l, i = 0, ... ,  m-1, contains  \f$c^l_i\f$.

 @param[in] c_u is a one-dimensional array of size m and type rpc_, that
    holds the upper bounds \f$c^u\f$ on the constraints \f$A x\f$.
    The i-th component of c_u, i = 0, ... ,  m-1, contains  \f$c^u_i\f$.

 @param[in] x_l is a one-dimensional array of size n and type rpc_, that
    holds the lower bounds \f$x^l\f$ on the variables \f$x\f$.
    The j-th component of x_l, j = 0, ... ,  n-1, contains  \f$x^l_j\f$.

 @param[in] x_u is a one-dimensional array of size n and type rpc_, that
    holds the upper bounds \f$x^u\f$ on the variables \f$x\f$.
    The j-th component of x_u, j = 0, ... ,  n-1, contains  \f$x^u_j\f$.

 @param[in,out] x is a one-dimensional array of size n and type rpc_, that
    holds the values \f$x\f$ of the optimization variables. The j-th component
    of x, j = 0, ... , n-1, contains \f$x_j\f$.

 @param[out] c is a one-dimensional array of size m and type rpc_, that
    holds the residual \f$c(x)\f$.
    The i-th component of c, i = 0, ... ,  m-1, contains  \f$c_i(x) \f$.

 @param[in,out] y is a one-dimensional array of size m and type rpc_, that
    holds the values \f$y\f$ of the Lagrange multipliers for the general
    linear constraints. The i-th component
    of y, i = 0, ... , m-1, contains \f$y_i\f$.

 @param[in,out] z is a one-dimensional array of size n and type rpc_, that
    holds the values \f$z\f$ of the dual variables.
    The j-th component of z, j = 0, ... , n-1, contains \f$z_j\f$.

 @param[out] x_stat is a one-dimensional array of size n and type ipc_, that
    gives the optimal status of the problem variables. If x_stat(j) is negative,
    the variable \f$x_j\f$ most likely lies on its lower bound, if it is
    positive, it lies on its upper bound, and if it is zero, it lies
    between its bounds.

 @param[out] c_stat is a one-dimensional array of size m and type ipc_, that
    gives the optimal status of the general linear constraints. If c_stat(i) is
    negative, the constraint value \f$a_i^T x\f$ most likely lies on its
    lower bound, if it is positive, it lies on its upper bound, and if it
    is zero, it lies  between its bounds.
*/

// *-*-*-*-*-*-*-*-*-*-    D L P  _ I N F O R M A T I O N   -*-*-*-*-*-*-*-*

void dlp_information( void **data,
                      struct dqp_inform_type *inform,
                      ipc_ *status );

/*!<
  Provides output information

  @param[in,out] data holds private internal data

  @param[out] inform is a struct containing output information
              (see dqp_inform_type)

  @param[out] status is a scalar variable of type ipc_, that gives
              the exit status from the package.
              Possible values are (currently):
  \li  0. The values were recorded successfully
*/

// *-*-*-*-*-*-*-*-*-*-    D L P  _ T E R M I N A T E   -*-*-*-*-*-*-*-*-*-*

void dlp_terminate( void **data,
                    struct dqp_control_type *control,
                    struct dqp_inform_type *inform );

/*!<
  Deallocate all internal private storage

  @param[in,out] data  holds private internal data

  @param[in] control  is a struct containing control information
              (see dqp_control_type)

  @param[out] inform   is a struct containing output information
              (see dqp_inform_type)
 */

/** \anchor examples
   \f$\label{examples}\f$
   \example dlpt.c
   This is an example of how to use the package to solve a linear program.
   A variety of supported constraint matrix storage formats are
   shown.

   Notice that C-style indexing is used, and that this is flagged by
   setting \c control.f_indexing to \c false.

    \example dlptf.c
   This is the same example, but now fortran-style indexing is used.\n

 */

// end include guard
#endif

#ifdef __cplusplus
} /* extern "C" */
#endif
