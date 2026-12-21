//* \file galahad_qp.h */

/*
 * THIS VERSION: GALAHAD 5.6 - 2026-12-21 AT 16:08 GMT.
 *
 *-*-*-*-*-*-*-*-*-  GALAHAD_QP C INTERFACE  *-*-*-*-*-*-*-*-*-*-
 *
 *  Copyright reserved, Gould/Orban/Toint, for GALAHAD productions
 *  Principal author: Jaroslav Fowkes & Nick Gould
 *
 *  History -
 *   originally released GALAHAD Version 5.6. December 14th 2026
 *
 *  For full documentation, see
 *   http://galahad.rl.ac.uk/galahad-www/specs.html
 */

/*! \mainpage GALAHAD C package qp

  \section qp_intro Introduction

  \subsection qp_purpose Purpose

  This package provides a generic interface to the GALAHAD packages
  QPA, QPB, QPC, CQP, DQP and CDQP, and to those external solvers that
  are available, for the <b>quadratic programming problem</b>
  \f[\mbox{minimize}\;\; q(x) = \frac{1}{2} x^T H x + g^T x + f\f]
  subject to the general linear constraints
  \f[c_i^l  \leq  a_i^Tx  \leq c_i^u, \;\;\; i = 1, \ldots , m,\f]
  and the simple bound constraints
  \f[x_j^l  \leq  x_j \leq x_j^u, \;\;\; j = 1, \ldots , n,\f]
  where the \f$n\f$ by \f$n\f$ symmetric matrix \f$H\f$, the vectors
  \f$g\f$, \f$a_i\f$, \f$c^l\f$, \f$c^u\f$, \f$x^l\f$, \f$x^u\f$ and
  the scalar \f$f\f$ are given. The solver is chosen by name when the
  package is initialized. The default, "default", uses CQP if the
  problem is known to be convex, and QPB otherwise.

  See Section 4 of $GALAHAD/doc/qp.pdf for full details.
*/

#ifdef __cplusplus
extern "C" {
#else
#include <stdbool.h>
#include <stdint.h>
#endif

// include guard
#ifndef GALAHAD_QP_H
#define GALAHAD_QP_H

// precision
#include "galahad_precision.h"
#include "galahad_cfunctions.h"

// required packages
#include "galahad_presolve.h"
#include "galahad_qpa.h"
#include "galahad_qpb.h"
#include "galahad_cqp.h"
#include "galahad_dqp.h"

/**
 * control derived type as a C struct. The controls of SCALE, QPC, CDQP
 * and the external solvers are not available, and take their default
 * values
 */
struct qp_control_type {

    /// \brief
    /// use C or Fortran sparse matrix indexing
    bool f_indexing;

    /// \brief
    /// error and warning diagnostics occur on stream error
    ipc_ error;

    /// \brief
    /// general output occurs on stream out
    ipc_ out;

    /// \brief
    /// the level of output required is specified by print_level
    ipc_ print_level;

    /// \brief
    /// scaling is controlled by scale. Possible values are:
    /// \li 0 no scaling
    /// \li 1 scale to try to map all variables and constraints to [0,1]
    /// \li 2 normalize rows of K = ( H A^T ; A 0 ) using Curtis and Reid's
    ///      symmetric method
    /// \li 3 normalize rows and columns of A using Curtis and Reid's
    ///      unsymmetric method
    /// \li 4 normalize rows of A so that each has one-norm close to 1
    /// \li 5 normalize rows of K (cf 2) then normalize rows of A (cf 4)
    /// \li 6 normalize rows and columns of A (cf 3) then normalize rows of
    ///      A (cf 4)
    /// \li 7 normalize rows and columns using Sinkhorn-Knopp equilibration
    /// \li <0 apply -(scale = 1-7) above but before trying presolve
    ipc_ scale;

    /// \brief
    /// specifies the unit number to write generated SIF file describing the
    /// current problem
    ipc_ sif_file_device;

    /// \brief
    /// any bound larger than infinity in modulus will be regarded as infinite
    rpc_ infinity;

    /// \brief
    /// if presolve is true, the problem will be simplified by calling
    /// GALAHAD's presolve package
    bool presolve;

    /// \brief
    /// if convex is true, the problem is known to be convex, and the solver
    /// "default" will use CQP rather than QPB. The problem is convex if
    /// the Hessian is positive semi-definite. N.B. if convex is true for a
    /// nonconvex problem, CQP may return a point that is not a local
    /// minimizer without warning
    bool convex;

    /// \brief
    /// if space_critical is true, every effort will be made to use as little
    /// space as possible. This may result in longer computation time
    bool space_critical;

    /// \brief
    /// if deallocate_error_fatal is true, any array/pointer deallocation error
    /// will terminate execution. Otherwise, computation will continue
    bool deallocate_error_fatal;

    /// \brief
    /// if generate_sif_file is true, a SIF file describing the current
    /// problem is to be generated
    bool generate_sif_file;

    /// \brief
    /// name of generated SIF file containing input problem
    char sif_file_name[31];

    /// \brief
    /// all output lines will be prefixed by prefix(2:LEN(TRIM(.prefix))-1)
    /// where prefix contains the required string enclosed in
    /// quotes, e.g. "string" or 'string'
    char prefix[31];

    /// \brief
    /// control parameters for PRESOLVE
    struct presolve_control_type presolve_control;

    /// \brief
    /// control parameters for QPA
    struct qpa_control_type qpa_control;

    /// \brief
    /// control parameters for QPB
    struct qpb_control_type qpb_control;

    /// \brief
    /// control parameters for CQP
    struct cqp_control_type cqp_control;

    /// \brief
    /// control parameters for DQP
    struct dqp_control_type dqp_control;
};

/**
 * time derived type as a C struct
 */
struct qp_time_type {

    /// \brief
    /// the total CPU time spent in the package
    rpc_ total;

    /// \brief
    /// the CPU time spent presolving the problem
    rpc_ presolve;

    /// \brief
    /// the CPU time spent scaling the problem
    rpc_ scale;

    /// \brief
    /// the CPU time spent in the optimization
    rpc_ solve;

    /// \brief
    /// the total clock time spent in the package
    rpc_ clock_total;

    /// \brief
    /// the clock time spent presolving the problem
    rpc_ clock_presolve;

    /// \brief
    /// the clock time spent scaling the problem
    rpc_ clock_scale;

    /// \brief
    /// the clock time spent in the optimization
    rpc_ clock_solve;
};

/**
 * inform derived type as a C struct
 */
struct qp_inform_type {

    /// \brief
    /// return status. See qp_solve_qp for details
    ipc_ status;

    /// \brief
    /// the status of the last attempted allocation/deallocation
    ipc_ alloc_status;

    /// \brief
    /// the name of the array for which an allocation/deallocation error
    /// occurred
    char bad_alloc[81];

    /// \brief
    /// the value of the objective function at the best estimate of the
    /// solution determined by qp_solve_qp
    rpc_ obj;

    /// \brief
    /// the value of the primal infeasibility
    rpc_ primal_infeasibility;

    /// \brief
    /// the value of the dual infeasibility
    rpc_ dual_infeasibility;

    /// \brief
    /// the value of the complementary slackness
    rpc_ complementary_slackness;

    /// \brief
    /// the number of iterations required by the selected solver. For QPC and
    /// CDQP, this is the sum of the iterations performed by their component
    /// solvers
    ipc_ iter;

    /// \brief
    /// timings (see above)
    struct qp_time_type time;

    /// \brief
    /// inform parameters for PRESOLVE
    struct presolve_inform_type presolve_inform;

    /// \brief
    /// inform parameters for QPA
    struct qpa_inform_type qpa_inform;

    /// \brief
    /// inform parameters for QPB
    struct qpb_inform_type qpb_inform;

    /// \brief
    /// inform parameters for CQP
    struct cqp_inform_type cqp_inform;

    /// \brief
    /// inform parameters for DQP
    struct dqp_inform_type dqp_inform;
};

// *-*-*-*-*-*-*-*-*-*-*-*-    Q P  _ I N I T I A L I Z E    -*-*-*-*-*-*-*-*-*-*-

void qp_initialize( const char solver[],
                    void **data,
                    struct qp_control_type *control,
                    ipc_ *status );

/*!<
 Select the solver, set default control values and initialize private data

  @param[in] solver is a one-dimensional array of type char that specifies
    the name of the solver to be used. Possible values are "default"
    (or an empty string), which uses CQP if control.convex is true, or the
    Hessian is known to be positive semi-definite from the way that it is
    stored, and QPB otherwise; the GALAHAD packages "qpa", "qpb", "qpc",
    "cqp", "dqp" and "cdqp"; and the external packages "bpmpd", "bqpd",
    "clarabel", "clp", "e04nqf", "highs", "osqp", "piqp", "qpalm", "qpoases"
    and "scs", if they are available. Lower or upper case variants are allowed.

  @param[in,out] data holds private internal data

  @param[out] control is a struct containing control information
              (see qp_control_type)

  @param[out] status is a scalar variable of type ipc_, that gives
    the exit status from the package. Possible values are (currently):
  \li  0. The initialization was succesful.
  \li -26. The requested solver is unknown.
*/

// *-*-*-*-*-*-*-*-*-*-    Q P  _ R E A D _ S P E C F I L E   -*-*-*-*-*-*-*-*-*-

void qp_read_specfile( struct qp_control_type *control,
                       const char specfile[] );

/*!<
  Read the content of a specification file, and assign values associated
  with given keywords to the corresponding control parameters.
  By default, the spcification file will be named RUNQP.SPC and
  lie in the current directory.
  Refer to Table 2.1 in the fortran documentation provided in
  $GALAHAD/doc/qp.pdf for a list of keywords that may be set.

  @param[in,out]  control is a struct containing control information
              (see qp_control_type)

  @param[in]  specfile is a character string containing the name of
              the specification file
*/

// *-*-*-*-*-*-*-*-*-*-*-*-    Q P  _ I M P O R T   -*-*-*-*-*-*-*-*-*-*

void qp_import( struct qp_control_type *control,
                  void **data,
                  ipc_ *status,
                  ipc_ n,
                  ipc_ m,
                  const char H_type[],
                  ipc_ H_ne,
                  const ipc_ H_row[],
                  const ipc_ H_col[],
                  const ipc_ H_ptr[],
                  const char A_type[],
                  ipc_ A_ne,
                  const ipc_ A_row[],
                  const ipc_ A_col[],
                  const ipc_ A_ptr[] );

/*!<
 Import problem data into internal storage prior to solution.

 @param[in] control is a struct whose members provide control
  paramters for the remaining prcedures (see qp_control_type)

 @param[in,out] data holds private internal data

 @param[in,out] status is a scalar variable of type ipc_, that gives
    the exit status from the package. Possible values are:
  \li  0. The import was succesful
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
       example H_ptr for 'sparse_by_rows') has not been provided.
  \li -90. A storage type does not contain one of the relevant strings
       'dense', 'dense_by_rows', 'dense_by_columns', 'coordinate',
       'sparse_by_rows', 'sparse_by_columns', 'diagonal', 'scaled_identity',
       'identity', 'zero' or 'none'.

 @param[in] n is a scalar variable of type ipc_, that holds the number of
    variables.

 @param[in] m is a scalar variable of type ipc_, that holds the number of
    general linear constraints.

 @param[in]  H_type is a one-dimensional array of type char that specifies the
   \link main_symmetric_matrices symmetric storage scheme \endlink
   used for the Hessian, \f$H\f$. It should be one of 'coordinate',
   'sparse_by_rows', 'sparse_by_columns', 'dense', 'dense_by_rows',
   'dense_by_columns', 'diagonal', 'scaled_identity', 'identity', 'zero' or
   'none', the latter pair if \f$H=0\f$; lower or upper case variants are
   allowed.

 @param[in]  H_ne is a scalar variable of type ipc_, that holds the number of
   entries in the lower triangular part of \f$H\f$ in the sparse co-ordinate
   storage scheme. It need not be set for any of the other schemes.

 @param[in]  H_row is a one-dimensional array of size H_ne and type ipc_, that
   holds the row indices of the lower triangular part of \f$H\f$ in the sparse
   co-ordinate or sparse column-wise storage schemes. It need not be set for
   any of the other schemes, and in this case can be NULL.

 @param[in]  H_col is a one-dimensional array of size H_ne and type ipc_,
   that holds the column indices of the lower triangular part of \f$H\f$ in
   either the sparse co-ordinate, or the sparse row-wise storage scheme. It
   need not be set when the other storage schemes are used,  and in this case
   can be NULL.

 @param[in]  H_ptr is a one-dimensional array of size n+1 and type ipc_,
   that holds the starting position of  each row of the lower
   triangular part of \f$H\f$ in the sparse row-wise storage scheme, or of each
   column in the sparse column-wise scheme, as well as the total number of
   entries. It need not be set when the other schemes are used, and in this
   case can be NULL.

 @param[in]  A_type is a one-dimensional array of type char that specifies the
   \link main_unsymmetric_matrices unsymmetric storage scheme \endlink
   used for the constraint Jacobian, \f$A\f$. It should be one of 'coordinate',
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

//  *-*-*-*-*-*-*-*-*-   Q P _ R E S E T _ C O N T R O L   -*-*-*-*-*-*-*-*

void qp_reset_control( struct qp_control_type *control,
                         void **data,
                         ipc_ *status );

/*!<
 Reset control parameters after import if required.

 @param[in] control is a struct whose members provide control
  paramters for the remaining prcedures (see qp_control_type)

 @param[in,out] data holds private internal data

 @param[in,out] status is a scalar variable of type ipc_, that gives
    the exit status from the package. Possible values are:
  \li  0. The import was succesful.
 */

//  *-*-*-*-*-*-*-*-*-*-*-*-*-   Q P _ S O L V E _ Q P   -*-*-*-*-*-*-*-*-*-*-*-*-*-

void qp_solve_qp( void **data,
                  ipc_ *status,
                  ipc_ n,
                  ipc_ m,
                  ipc_ h_ne,
                  const rpc_ H_val[],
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
 Solve the quadratic program using the solver chosen by qp_initialize.

 @param[in,out] data holds private internal data

 @param[in,out] status is a scalar variable of type ipc_, that gives
    the entry and exit status from the package. \n
    Possible exit values are:
  \li  0. The run was succesful.
  \li  2. A solution has been found, but only to reduced accuracy (only
       for the external solvers Clarabel and SCS).
  \li -1. An allocation error occurred. A message indicating the offending
       array is written on unit control.error, and the returned allocation
       status and a string containing the name of the offending array
       are held in inform.alloc_status and inform.bad_alloc respectively.
  \li -2. A deallocation error occurred.  A message indicating the offending
       array is written on unit control.error and the returned allocation
       status and a string containing the name of the offending array
       are held in inform.alloc_status and inform.bad_alloc respectively.
  \li -3. The restriction n > 0 or m >= 0 has been violated.
  \li -26. The requested solver is unknown, or is not available.
  \li -61. Scaling the problem with SCALE failed.
  \li -62. Presolving the problem with PRESOLVE failed; its return status
       is given in inform.presolve_inform.status.
  \li -63, -64, -65, -66, -67 or -83. The solver QPA, QPB, QPC, CQP, DQP or
       CDQP failed; its return status is given in the corresponding
       component of inform, for example inform.cqp_inform.status for CQP.
  \li Other values. An external solver failed, and its return status is
       returned.

 @param[in] n is a scalar variable of type ipc_, that holds the number of
    variables

 @param[in] m is a scalar variable of type ipc_, that holds the number of
    general linear constraints.

  @param[in] h_ne is a scalar variable of type ipc_, that holds the number of
    entries in the lower triangular part of the Hessian matrix \f$H\f$.

  @param[in] H_val is a one-dimensional array of size h_ne and type rpc_,
    that holds the values of the entries of the lower triangular part of the
    Hessian matrix \f$H\f$ in any of the available storage schemes.

 @param[in] g is a one-dimensional array of size n and type rpc_, that
    holds the linear term \f$g\f$ of the objective function.
    The j-th component of g, j = 0, ... ,  n-1, contains  \f$g_j \f$.

 @param[in] f is a scalar of type rpc_, that
    holds the constant term \f$f\f$ of the objective function.

 @param[in] a_ne is a scalar variable of type ipc_, that holds the number of
    entries in the constraint Jacobian matrix \f$A\f$.

 @param[in] A_val is a one-dimensional array of size a_ne and type rpc_,
    that holds the values of the entries of the constraint Jacobian matrix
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
    holds the residual \f$c(x) = A x\f$.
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
    negative, the constraint value \f$a_i^Tx\f$ most likely lies on its
    lower bound, if it is positive, it lies on its upper bound, and if it
    is zero, it lies  between its bounds.
*/

// *-*-*-*-*-*-*-*-*-*-    Q P  _ I N F O R M A T I O N   -*-*-*-*-*-*-*-*

void qp_information( void **data,
                       struct qp_inform_type *inform,
                       ipc_ *status );

/*!<
  Provides output information

  @param[in,out] data  holds private internal data

  @param[out] inform   is a struct containing output information
              (see qp_inform_type)

  @param[out] status is a scalar variable of type ipc_, that gives
              the exit status from the package.
              Possible values are (currently):
  \li  0. The values were recorded succesfully
*/

// *-*-*-*-*-*-*-*-*-*-    Q P  _ T E R M I N A T E   -*-*-*-*-*-*-*-*-*-*

void qp_terminate( void **data,
                     struct qp_control_type *control,
                     struct qp_inform_type *inform );

/*!<
  Deallocate all internal private storage

  @param[in,out] data  holds private internal data

  @param[out] control  is a struct containing control information
              (see qp_control_type)

  @param[out] inform   is a struct containing output information
              (see qp_inform_type)
 */


/** \anchor examples
   \f$\label{examples}\f$
   \example qpt.c
   This is an example of how to use the package to solve a quadratic
   program. A variety of supported Hessian and constraint matrix storage
   formats are shown, and each problem is solved by each of the GALAHAD
   solvers that the C interface supports.

   Notice that C-style indexing is used, and that this is flagged by
   setting \c control.f_indexing to \c false.

    \example qptf.c
   This is the same example, but now fortran-style indexing is used.\n

 */

// end include guard
#endif

#ifdef __cplusplus
} /* extern "C" */
#endif
