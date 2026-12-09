//* \file galahad_l1qp.h */

/*
 * THIS VERSION: GALAHAD 5.6 - 2026-12-08 AT 14:26 GMT.
 *
 *-*-*-*-*-*-*-*-*-  GALAHAD_L1QP C INTERFACE  *-*-*-*-*-*-*-*-*-*-
 *
 *  Copyright reserved, Gould/Orban/Toint, for GALAHAD productions
 *  Principal author: Jaroslav Fowkes & Nick Gould
 *
 *  History -
 *   originally released GALAHAD Version 5.6. December 7th 2026
 *
 *  For full documentation, see
 *   http://galahad.rl.ac.uk/galahad-www/specs.html
 */

/*! \mainpage GALAHAD C package l1qp

  \section l1qp_intro Introduction

  \subsection l1qp_purpose Purpose

  This package uses a primal-dual interior-point method, optionally
  followed by a dual gradient-projection refinement, to minimize the
  <b>\f$\ell_1\f$ penalty function</b>
  \f[\mbox{minimize}\;\; q(x) + \rho \sum_{i=1}^m \max \left(
  c_i^l - a_i^T x, a_i^T x - c_i^u, 0 \right) \f]
\manonly
  \n
  minimize q(x) + rho sum_{i=1}^m max( c_i^l - a_i^T x, a_i^T x - c_i^u, 0 )
  \n
\endmanonly
  subject to the simple bound constraints
  \f[x_j^l  \leq  x_j \leq x_j^u, \;\;\; j = 1, \ldots , n,\f]
\manonly
  \n
   x_j^l \[<=] x_j \[<=] x_j^u, j = 1, ... , n,
  \n
\endmanonly
  where \f$q(x)\f$ is the <b>convex quadratic function</b>
  \f[q(x) = \frac{1}{2} x^T H x + g^T x + f,\f]
\manonly
  \n
  q(x) := 1/2 x^T H x + g^T x + f,
  \n
\endmanonly
  the \f$n\f$ by \f$n\f$ symmetric, positive-semi-definite matrix
  \f$H\f$, the vectors \f$g\f$,
  \f$a_i\f$, \f$c^l\f$, \f$c^u\f$, \f$x^l\f$,
  \f$x^u\f$ and the scalars \f$f\f$ and \f$\rho > 0\f$ are given.
  If instead \f$\rho = 0\f$, the package solves the
  <b>convex quadratic programming problem</b> of minimizing \f$q(x)\f$
  subject to the general linear constraints
  \f[c_i^l  \leq  a_i^Tx  \leq c_i^u, \;\;\; i = 1, \ldots , m,\f]
\manonly
  \n
   c_i^l \[<=] a_i^Tx \[<=] c_i^u, i = 1, ... , m,
  \n
\endmanonly
  and the simple bound constraints.
  Any of the constraint bounds \f$c_i^l\f$, \f$c_i^u\f$,
  \f$x_j^l\f$ and \f$x_j^u\f$ may be infinite.
  Full advantage is taken of any zero coefficients in the matrix \f$H\f$
  or the matrix \f$A\f$ of vectors \f$a_i\f$.

  \subsection l1qp_authors Authors

  N. I. M. Gould, STFC-Rutherford Appleton Laboratory, England.

  C interface, additionally J. Fowkes, STFC-Rutherford Appleton Laboratory.

  \subsection l1qp_date Originally released

  June 2017, C interface December 2026.

  \subsection l1qp_method Method

  If \f$\rho > 0\f$, the \f$\ell_1\f$ penalty problem is first rewritten
  as an equivalent quadratic program by the GALAHAD package LPQP.
  To do so, additional non-negative "elastic" variables are introduced
  for each general constraint, the constraints are relaxed by these
  variables, and the sum of the elastic variables, weighted by \f$\rho\f$,
  is added to the objective. For example, a constraint
  \f$c_i^l \leq a_i^T x\f$ is replaced by \f$a_i^T x + s_i \geq c_i^l\f$
  and \f$s_i \geq 0\f$, and the term \f$\rho s_i\f$ is added to the
  objective; equality and two-sided constraints are treated similarly,
  using one or two elastic variables. If instead \f$\rho = 0\f$, the
  problem is used as given. If the problem has no general constraints and
  its Hessian is diagonal, it is solved explicitly.

  The (possibly reformulated) problem is then preprocessed by the GALAHAD
  package QPP to reorder the variables and constraints, and solved by the
  primal-dual interior-point method from the GALAHAD package CQP; see the
  documentation for CQP for full details of this method.
  The stopping tolerances stop_abs_p, stop_rel_p, stop_abs_d, stop_rel_d,
  stop_abs_c and stop_rel_c from control are passed to CQP unless the
  corresponding components of control.cqp_control have been set to
  non-negative values.

  If control.crossover is true and the interior-point solve has been
  successful, the solution is then crossed over by the GALAHAD package
  CRO to one defined by a set of linearly-independent active constraints
  whenever this is possible. The original problem and its solution are
  then recovered from the preprocessed and (if \f$\rho > 0\f$)
  reformulated versions.

  Finally, if control.refine is true and the interior-point solve has
  been successful, the solution is refined by the dual gradient-projection
  method from the GALAHAD package DQP, applied to the original problem
  with the penalty weight \f$\rho\f$. The dual gradient-projection method
  requires that the objective be strictly convex. Thus, if the problem is
  a linear program (that is, \f$H = 0\f$), the interior-point method is
  instead applied to a perturbed problem in which a positive multiple of
  the identity, given by control.dlp_control.initial_perturbation, is
  added to \f$H\f$, and the refinement then solves a sequence of such
  problems with decreasing perturbations, using the facilities provided
  by the GALAHAD package DLP, until either the solution of the linear
  program is obtained from that of a perturbed problem (directly, when
  \f$\rho = 0\f$, or by extrapolation) or the perturbation reaches its
  lower limit; in the latter case, the refinement is regarded as having
  failed. If the refinement fails for any reason, the solution found
  before the refinement (which, for a linear program, is that of the
  initial perturbed problem) is retained.

  \subsection l1qp_references References

  The interior-point method is described by

  N. I. M. Gould, D. Orban and D. P. Robinson (2013).
  Trajectory-following methods for large-scale  degenerate convex quadratic
  programming,
  Mathematical Programming Computation 5(2) 113-142,

  and the dual gradient-projection method by

  N. I. M. Gould and D. P. Robinson (2017).
  A dual gradient-projection method for large-scale strictly-convex
  quadratic problems,
  Computational Optimization and Applications 67(1) 1-38.

  \subsection l1qp_call_order Call order

  To solve a given problem, functions from the l1qp package must be called
  in the following order:

  - \link l1qp_initialize \endlink - provide default control parameters and
      set up initial data structures
  - \link l1qp_read_specfile \endlink (optional) - override control values
      by reading replacement values from a file
  - \link l1qp_import \endlink - set up problem data structures and fixed
      values
  - \link l1qp_reset_control \endlink (optional) - possibly change control
      parameters if a sequence of problems are being solved
  - \link l1qp_solve_qp \endlink - solve the problem
  - \link l1qp_information \endlink (optional) - recover information about
    the solution and solution process
  - \link l1qp_terminate \endlink - deallocate data structures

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

  \subsection main_symmetric_matrices Symmetric matrix storage formats

  Likewise, the symmetric \f$n\f$ by \f$n\f$ objective Hessian matrix
  \f$H\f$ may be presented
  and stored in a variety of formats. But crucially symmetry is exploited
  by only storing values from the lower triangular part
  (i.e, those entries that lie on or below the leading diagonal).

  \subsubsection symmetric_matrix_dense Dense row-wise storage format

  The matrix \f$H\f$ is stored as a compact  dense matrix by rows, that is,
  the values of the entries of each row in turn are
  stored in order within an appropriate real one-dimensional array.
  Since \f$H\f$ is symmetric, only the lower triangular part (that is the part
  \f$h_{ij}\f$ for \f$0 \leq j \leq i \leq n-1\f$) need be held.
  In this case the lower triangle should be stored by rows, that is
  component \f$i \ast (i + 1) / 2 + j\f$  of the storage array H_val
  will hold the value \f$h_{ij}\f$ (and, by symmetry, \f$h_{ji}\f$)
  for \f$0 \leq j \leq i \leq n-1\f$.
  The type string 'dense_by_rows' is a synonym for 'dense'.

  \subsubsection symmetric_matrix_dense_by_columns Dense column-wise storage format

  The matrix \f$H\f$ is stored as a compact dense matrix by columns, that is,
  the values of the entries of each column in turn are
  stored in order within an appropriate real one-dimensional array.
  Since \f$H\f$ is symmetric, only the lower triangular part (that is the part
  \f$h_{ij}\f$ for \f$0 \leq j \leq i \leq n-1\f$) need be held.
  In this case the lower triangle should be stored by columns, that is
  component \f$n \ast j - j \ast (j-1)/2 + i - j\f$ of the storage array H_val
  will hold the value \f$h_{ij}\f$ (and, by symmetry, \f$h_{ji}\f$)
  for \f$0 \leq j \leq i \leq n-1\f$.

  \subsubsection symmetric_matrix_coordinate Sparse co-ordinate storage format

  Only the nonzero entries of the matrices are stored.
  For the \f$l\f$-th entry, \f$0 \leq l \leq ne-1\f$, of \f$H\f$,
  its row index i, column index j
  and value \f$h_{ij}\f$, \f$0 \leq j \leq i \leq n-1\f$,  are stored as
  the \f$l\f$-th components of the integer arrays H_row and
  H_col and real array H_val, respectively, while the number of nonzeros
  is recorded as H_ne = \f$ne\f$.
  Note that only the entries in the lower triangle should be stored.

  \subsubsection symmetric_matrix_row_wise Sparse row-wise storage format

  Again only the nonzero entries are stored, but this time
  they are ordered so that those in row i appear directly before those
  in row i+1. For the i-th row of \f$H\f$ the i-th component of the
  integer array H_ptr holds the position of the first entry in this row,
  while H_ptr(n) holds the total number of entries.
  The column indices j, \f$0 \leq j \leq i\f$, and values
  \f$h_{ij}\f$ of the  entries in the i-th row are stored in components
  l = H_ptr(i), \f$\ldots\f$, H_ptr(i+1)-1 of the
  integer array H_col, and real array H_val, respectively.
  Note that as before only the entries in the lower triangle should be stored.

  \subsubsection symmetric_matrix_column_wise Sparse column-wise storage format

  Once again only the nonzero entries are stored, but this time
  they are ordered so that those in column j appear directly before those
  in column j+1. For the j-th column of \f$H\f$ the j-th component of the
  integer array H_ptr holds the position of the first entry in this column,
  while H_ptr(n) holds the total number of entries.
  The row indices i, \f$j \leq i \leq n-1\f$, and values
  \f$h_{ij}\f$ of the entries in the j-th column are stored in components
  l = H_ptr(j), \f$\ldots\f$, H_ptr(j+1)-1 of the
  integer array H_row, and real array H_val, respectively.
  Note that as before only the entries in the lower triangle should be stored.
  For sparse matrices, the row- and column-wise schemes almost always
  require less storage than the co-ordinate scheme.

  \subsubsection symmetric_matrix_diagonal Diagonal storage format

  If \f$H\f$ is diagonal (i.e., \f$H_{ij} = 0\f$ for all
  \f$0 \leq i \neq j \leq n-1\f$) only the diagonals entries
  \f$H_{ii}\f$, \f$0 \leq i \leq n-1\f$ need
  be stored, and the first n components of the array H_val may be
  used for the purpose.

  \subsubsection symmetric_matrix_scaled_identity Multiples of the identity storage format

  If \f$H\f$ is a multiple of the identity matrix, (i.e., \f$H = \alpha I\f$
  where \f$I\f$ is the n by n identity matrix and \f$\alpha\f$ is a scalar),
  it suffices to store \f$\alpha\f$ as the first component of H_val.

  \subsubsection symmetric_matrix_identity The identity matrix format

  If \f$H\f$ is the identity matrix, no values need be stored.

  \subsubsection symmetric_matrix_zero The zero matrix format

  The same is true if \f$H\f$ is the zero matrix.

 */

#ifdef __cplusplus
extern "C" {
#else
#include <stdbool.h>
#include <stdint.h>
#endif

// include guard
#ifndef GALAHAD_L1QP_H
#define GALAHAD_L1QP_H

// precision
#include "galahad_precision.h"
#include "galahad_cfunctions.h"

// required packages
#include "galahad_lpqp.h"
#include "galahad_cqp.h"
#include "galahad_cro.h"
#include "galahad_dqp.h"
#include "galahad_rpd.h"

/**
 * control derived type as a C struct
 */
struct l1qp_control_type {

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
    /// \li \f$\leq\f$ 0 gives no output,
    /// \li \f$\geq\f$ 1 gives a summary of the progress of the solution
    ///     process, and larger values give increasing detail
    ipc_ print_level;

    /// \brief
    /// indicate whether and how much of the input problem
    /// should be restored on output. Possible values are
    /// \li 0 nothing restored
    /// \li 1 scalar and vector parameters
    /// \li 2 all parameters
    ipc_ restore_problem;

    /// \brief
    /// specifies the unit number to write generated SIF file describing the
    /// current problem
    ipc_ sif_file_device;

    /// \brief
    /// specifies the unit number to write generated QPLIB file describing the
    /// current problem
    ipc_ qplib_file_device;

    /// \brief
    /// specifies the unit number to write generated SIF file describing the
    /// converted (\f$\ell_1\f$ penalty) problem
    ipc_ converted_sif_file_device;

    /// \brief
    /// specifies the unit number to write generated QPLIB file describing the
    /// converted (\f$\ell_1\f$ penalty) problem
    ipc_ converted_qplib_file_device;

    /// \brief
    /// any bound larger than infinity in modulus will be regarded as infinite
    rpc_ infinity;

    /// \brief
    /// the required absolute and relative accuracies for the primal
    /// infeasibility. These are passed to CQP unless the corresponding
    /// components of cqp_control are non-negative
    rpc_ stop_abs_p;
    /// see stop_abs_p
    rpc_ stop_rel_p;

    /// \brief
    /// the required absolute and relative accuracies for the dual
    /// infeasibility, passed to CQP in the same way as stop_abs_p and
    /// stop_rel_p
    rpc_ stop_abs_d;
    /// see stop_abs_d
    rpc_ stop_rel_d;

    /// \brief
    /// the required absolute and relative accuracies for the complementarity,
    /// passed to CQP in the same way as stop_abs_p and stop_rel_p
    rpc_ stop_abs_c;
    /// see stop_abs_c
    rpc_ stop_rel_c;

    /// \brief
    /// any pair of constraint bounds \f$(c_l,c_u)\f$ or \f$(x_l,x_u)\f$ that
    /// are closer than identical_bounds_tol will be reset to the average
    /// of their values
    rpc_ identical_bounds_tol;

    /// \brief
    /// the penalty weight, \f$\rho\f$. The general constraints are not
    /// enforced explicitly, but instead included in the objective as a
    /// penalty term weighted by \f$\rho\f$ when \f$\rho > 0\f$. If
    /// \f$\rho \leq 0\f$, the general constraints are explicit (that is,
    /// there is no penalty term in the objective function)
    rpc_ rho;

    /// \brief
    /// the maximum CPU time allowed (-ve means infinite)
    rpc_ cpu_time_limit;

    /// \brief
    /// the maximum elapsed clock time allowed (-ve means infinite)
    rpc_ clock_time_limit;

    /// \brief
    /// any problem bound with the value zero will be treated as if it were a
    /// general value if true
    bool treat_zero_bounds_as_general;

    /// \brief
    /// if .crossover is true, cross over the solution to one defined by
    /// linearly-independent constraints if possible
    bool crossover;

    /// \brief
    /// if .refine is true, apply the dual projected-gradient method to refine
    /// the solution
    bool refine;

    /// \brief
    /// if .space_critical true, every effort will be made to use as little
    /// space as possible. This may result in longer computation time
    bool space_critical;

    /// \brief
    /// if .deallocate_error_fatal is true, any array/pointer deallocation error
    /// will terminate execution. Otherwise, computation will continue
    bool deallocate_error_fatal;

    /// \brief
    /// if .generate_sif_file is .true. if a SIF file describing the current
    /// problem is to be generated
    bool generate_sif_file;

    /// \brief
    /// if .generate_qplib_file is .true. if a QPLIB file describing the current
    /// problem is to be generated
    bool generate_qplib_file;

    /// \brief
    /// if .generate_converted_sif_file is .true. if a SIF file describing the
    /// converted (\f$\ell_1\f$ penalty) problem is to be generated
    bool generate_converted_sif_file;

    /// \brief
    /// if .generate_converted_qplib_file is .true. if a QPLIB file describing
    /// the converted (\f$\ell_1\f$ penalty) problem is to be generated
    bool generate_converted_qplib_file;

    /// \brief
    /// name of generated SIF file containing input problem
    char sif_file_name[31];

    /// \brief
    /// name of generated QPLIB file containing input problem
    char qplib_file_name[31];

    /// \brief
    /// name of generated SIF file containing converted problem
    char converted_sif_file_name[31];

    /// \brief
    /// name of generated QPLIB file containing converted problem
    char converted_qplib_file_name[31];

    /// \brief
    /// all output lines will be prefixed by .prefix(2:LEN(TRIM(.prefix))-1)
    /// where .prefix contains the required string enclosed in
    /// quotes, e.g. "string" or 'string'
    char prefix[31];

    /// \brief
    /// control parameters for LPQP
    struct lpqp_control_type lpqp_control;

    /// \brief
    /// control parameters for CQP
    struct cqp_control_type cqp_control;

    /// \brief
    /// control parameters for CRO
    struct cro_control_type cro_control;

    /// \brief
    /// control parameters for DLP (this has the same components as those
    /// for DQP)
    struct dqp_control_type dlp_control;

    /// \brief
    /// control parameters for DQP
    struct dqp_control_type dqp_control;
};

/**
 * time derived type as a C struct
 */
struct l1qp_time_type {

    /// \brief
    /// the total CPU time spent in the package
    rpc_ total;

    /// \brief
    /// the CPU time spent preprocessing the problem
    rpc_ preprocess;

    /// \brief
    /// the CPU time spent detecting linear dependencies
    rpc_ find_dependent;

    /// \brief
    /// the CPU time spent analysing the required matrices prior to
    /// factorization
    rpc_ analyse;

    /// \brief
    /// the CPU time spent factorizing the required matrices
    rpc_ factorize;

    /// \brief
    /// the CPU time spent computing the search direction
    rpc_ solve;

    /// \brief
    /// the total clock time spent in the package
    rpc_ clock_total;

    /// \brief
    /// the clock time spent preprocessing the problem
    rpc_ clock_preprocess;

    /// \brief
    /// the clock time spent detecting linear dependencies
    rpc_ clock_find_dependent;

    /// \brief
    /// the clock time spent analysing the required matrices prior to
    /// factorization
    rpc_ clock_analyse;

    /// \brief
    /// the clock time spent factorizing the required matrices
    rpc_ clock_factorize;

    /// \brief
    /// the clock time spent computing the search direction
    rpc_ clock_solve;
};

/**
 * inform derived type as a C struct
 */
struct l1qp_inform_type {

    /// \brief
    /// return status. See L1QP_solve for details.
    ipc_ status;

    /// \brief
    /// the status of the last attempted allocation/deallocation.
    ipc_ alloc_status;

    /// \brief
    /// the name of the array for which an allocation/deallocation error
    /// occurred.
    char bad_alloc[81];

    /// \brief
    /// the return status from the factorization
    ipc_ factorization_status;

    /// \brief
    /// the total integer workspace required for the factorization
    int64_t factorization_integer;

    /// \brief
    /// the total real workspace required for the factorization
    int64_t factorization_real;

    /// \brief
    /// the number of threads used
    ipc_ threads;

    /// \brief
    /// the value of the objective function (including the penalty term when
    /// control.rho > 0) at the best estimate of the solution determined by
    /// L1QP_solve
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
    /// is the returned "solution" feasible?
    bool feasible;

    /// \brief
    /// timings (see above)
    struct l1qp_time_type time;

    /// \brief
    /// inform parameters for LPQP
    struct lpqp_inform_type lpqp_inform;

    /// \brief
    /// inform parameters for CQP
    struct cqp_inform_type cqp_inform;

    /// \brief
    /// inform parameters for DLP/DQP
    struct dqp_inform_type dqp_inform;

    /// \brief
    /// inform parameters for CRO
    struct cro_inform_type cro_inform;

    /// \brief
    /// inform parameters for RPD
    struct rpd_inform_type rpd_inform;
};

// *-*-*-*-*-*-*-*-*-*-    L 1 Q P  _ I N I T I A L I Z E    -*-*-*-*-*-*-*-*-*

void l1qp_initialize( void **data,
                      struct l1qp_control_type *control,
                      ipc_ *status );

/*!<
 Set default control values and initialize private data

  @param[in,out] data holds private internal data

  @param[out] control is a struct containing control information
              (see l1qp_control_type)

  @param[out] status is a scalar variable of type ipc_, that gives
    the exit status from the package. Possible values are (currently):
  \li  0. The initialization was succesful.
*/

// *-*-*-*-*-*-*-*-*-    L 1 Q P  _ R E A D _ S P E C F I L E   -*-*-*-*-*-*-*

void l1qp_read_specfile( struct l1qp_control_type *control,
                         const char specfile[] );

/*!<
  Read the content of a specification file, and assign values associated
  with given keywords to the corresponding control parameters.
  By default, the spcification file will be named RUNL1QP.SPC and
  lie in the current directory.
  Refer to Table 2.1 in the fortran documentation provided in
  $GALAHAD/doc/l1qp.pdf for a list of keywords that may be set.

  @param[in,out]  control is a struct containing control information
              (see l1qp_control_type)

  @param[in]  specfile is a character string containing the name of
              the specification file
*/

// *-*-*-*-*-*-*-*-*-*-*-*-    L 1 Q P  _ I M P O R T   -*-*-*-*-*-*-*-*-*-*

void l1qp_import( struct l1qp_control_type *control,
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
  paramters for the remaining prcedures (see l1qp_control_type)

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

//  *-*-*-*-*-*-*-*-*-   L 1 Q P _ R E S E T _ C O N T R O L   -*-*-*-*-*-*-*-*

void l1qp_reset_control( struct l1qp_control_type *control,
                         void **data,
                         ipc_ *status );

/*!<
 Reset control parameters after import if required.

 @param[in] control is a struct whose members provide control
  paramters for the remaining prcedures (see l1qp_control_type)

 @param[in,out] data holds private internal data

 @param[in,out] status is a scalar variable of type ipc_, that gives
    the exit status from the package. Possible values are:
  \li  0. The import was succesful.
 */

//  *-*-*-*-*-*-*-*-*-*-*-   L 1 Q P _ S O L V E _ Q P   -*-*-*-*-*-*-*-*-*-*-*-

void l1qp_solve_qp( void **data,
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
 Solve the \f$\ell_1\f$ penalty problem (if control.rho > 0) or the
 quadratic program (if control.rho \f$\leq\f$ 0).

 @param[in,out] data holds private internal data

 @param[in,out] status is a scalar variable of type ipc_, that gives
    the entry and exit status from the package. \n
    Possible exit are:
  \li  0. The run was succesful.

  \li  2. The refinement of the solution of a linear program requested
       by control.refine failed, and so the less accurate solution of
       the perturbed problem found before it has been returned.

  \li -1. An allocation error occurred. A message indicating the offending
       array is written on unit control.error, and the returned allocation
       status and a string containing the name of the offending array
       are held in inform.alloc_status and inform.bad_alloc respectively.
  \li -2. A deallocation error occurred.  A message indicating the offending
       array is written on unit control.error and the returned allocation
       status and a string containing the name of the offending array
       are held in inform.alloc_status and inform.bad_alloc respectively.
  \li -3. The restrictions n > 0 and m >= 0 or requirement that a type
       contains its relevant string 'dense', 'dense_by_rows',
       'dense_by_columns', 'coordinate', 'sparse_by_rows',
       'sparse_by_columns', 'diagonal', 'scaled_identity', 'identity',
       'zero' or 'none' has been violated.
  \li -4. The constraint bounds are inconsistent.
  \li -5. The constraints appear to have no feasible point.
  \li -7. The objective function appears to be unbounded from below on the
         feasible set.
  \li -8. The analytic center appears to be unbounded.
  \li -9. The analysis phase of the factorization failed; the return status
         from the factorization package is given in the component
         inform.factorization_status
  \li -10. The factorization failed; the return status from the factorization
         package is given in the component inform.factorization_status.
  \li -11. The solution of a set of linear equations using factors from the
         factorization package failed; the return status from the
         factorization package is given in the component
         inform.factorization_status.
  \li -16. The problem is so ill-conditioned that further progress is
           impossible.
  \li -17. The step is too small to make further impact.
  \li -18. Too many iterations have been performed. This may happen if
         the maxit component of control.cqp_control, control.dqp_control
         or control.dlp_control is too small, but may also be symptomatic
         of a badly scaled problem.
  \li -19. The elapsed CPU or system clock time limit has been reached.
         This may happen if either control.cpu_time_limit or
         control.clock_time_limit is too small, but may also be symptomatic
         of a badly scaled problem.
  \li -23. An entry from the strict upper triangle of \f$H\f$ has been
           specified.
  \li -28. The \f$\ell_1\f$ penalty reformulation of the problem by the
           package LPQP failed; its return status is given in the
           component inform.lpqp_inform.status.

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

// *-*-*-*-*-*-*-*-*-*-    L 1 Q P  _ I N F O R M A T I O N   -*-*-*-*-*-*-*-*

void l1qp_information( void **data,
                       struct l1qp_inform_type *inform,
                       ipc_ *status );

/*!<
  Provides output information

  @param[in,out] data  holds private internal data

  @param[out] inform   is a struct containing output information
              (see l1qp_inform_type)

  @param[out] status is a scalar variable of type ipc_, that gives
              the exit status from the package.
              Possible values are (currently):
  \li  0. The values were recorded succesfully
*/

// *-*-*-*-*-*-*-*-*-*-    L 1 Q P  _ T E R M I N A T E   -*-*-*-*-*-*-*-*-*-*

void l1qp_terminate( void **data,
                     struct l1qp_control_type *control,
                     struct l1qp_inform_type *inform );

/*!<
  Deallocate all internal private storage

  @param[in,out] data  holds private internal data

  @param[out] control  is a struct containing control information
              (see l1qp_control_type)

  @param[out] inform   is a struct containing output information
              (see l1qp_inform_type)
 */


/** \anchor examples
   \f$\label{examples}\f$
   \example l1qpt.c
   This is an example of how to use the package to solve a quadratic program,
   both directly (control.rho = 0) and as an \f$\ell_1\f$ penalty problem
   (control.rho = 10). A variety of supported Hessian and constraint matrix
   storage formats are shown, and each problem is solved a second time
   using the same imported structure.

   Notice that C-style indexing is used, and that this is flagged by
   setting \c control.f_indexing to \c false.

    \example l1qptf.c
   This is the same example, but now fortran-style indexing is used.\n

 */

// end include guard
#endif

#ifdef __cplusplus
} /* extern "C" */
#endif
