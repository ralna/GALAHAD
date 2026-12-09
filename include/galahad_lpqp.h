//* \file galahad_lpqp.h */

/*
 * THIS VERSION: GALAHAD 5.6 - 2026-12-07 AT 10:22 GMT.
 *
 *-*-*-*-*-*-*-*-*-  GALAHAD_LPQP C INTERFACE  *-*-*-*-*-*-*-*-*-*-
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

/*! \mainpage GALAHAD C package lpqp

  \section lpqp_intro Introduction

  \subsection lpqp_purpose Purpose

  Convert the <b>quadratic programming problem</b>
  \f[\mbox{minimize}\;\; \frac{1}{2} x^T H x + g^T x + f
  \;\mbox{subject to}\; c_l \leq A x \leq c_u
  \;\mbox{and}\; x_l \leq  x  \leq x_u
  \f]
\manonly
  \n
  minimize 1/2 x^T H x + g^T x + f
  subject to c_l \[<=] A x \[<=] c_u and x_l \[<=] x \[<=] x_u
  \n
\endmanonly
  into the equivalent <b>\f$\ell_1\f$ penalty quadratic program</b>
  \f[\mbox{minimize}\;\; \frac{1}{2} x^T H x + g^T x + f
  + \rho \| \max( 0, c_l - A x, A x - c_u ) \|_1
  \;\mbox{subject to}\; x_l \leq  x  \leq x_u,
  \f]
\manonly
  \n
  minimize 1/2 x^T H x + g^T x + f + rho || max( 0, c_l - A x, A x - c_u ) ||_1
  subject to x_l \[<=] x \[<=] x_u,
  \n
\endmanonly
  for a given penalty parameter \f$\rho > 0\f$, by introducing
  additional non-negative "elastic" variables.

  Currently, only the control and inform parameters are exposed;
  these are provided and used by other GALAHAD packages with C interfaces.

  \subsection lpqp_authors Authors

  N. I. M. Gould, STFC-Rutherford Appleton Laboratory, England.

  C interface, additionally J. Fowkes, STFC-Rutherford Appleton Laboratory.

  \subsection lpqp_date Originally released

  February 2005, C interface December 2026.
 */

#ifdef __cplusplus
extern "C" {
#else
#include <stdbool.h>
#include <stdint.h>
#endif

// include guard
#ifndef GALAHAD_LPQP_H
#define GALAHAD_LPQP_H

// precision
#include "galahad_precision.h"
#include "galahad_cfunctions.h"

/**
 * control derived type as a C struct
 */
struct lpqp_control_type {

    /// \brief
    /// error and warning diagnostics occur on stream error
    ipc_ error;

    /// \brief
    /// general output occurs on stream out
    ipc_ out;

    /// \brief
    /// the level of output required is specified by print_level
    /// \li \f$\leq\f$ 0 gives no output,
    /// \li  = 1 gives a one-line summary for every iteration,
    /// \li  = 2 gives a summary of the inner iteration for each iteration,
    /// \li \f$\geq\f$ 3 gives increasingly verbose (debugging) output
    ipc_ print_level;

    /// \brief
    /// any bound larger than infinity in modulus will be regarded as infinite
    rpc_ infinity;

    /// \brief
    /// if .space_critical true, every effort will be made to use as little
    /// space as possible. This may result in longer computation time
    bool space_critical;

    /// \brief
    /// if .deallocate_error_fatal is true, any array/pointer deallocation error
    /// will terminate execution. Otherwise, computation will continue
    bool deallocate_error_fatal;

    /// \brief
    /// output format for the problem Hessian, \f$H\f$; possible values are
    /// \li 'COORDINATE'
    /// \li 'SPARSE_BY_ROWS'
    /// \li 'DIAGONAL'
    /// \li 'NONE'
    ///
    /// any other value defaults to 'SPARSE_BY_ROWS'. 'DIAGONAL' will result
    /// in an error if the matrix is not diagonal, while 'NONE' will do the
    /// same if the matrix has any nonzeros
    char h_output_format[31];

    /// \brief
    /// output format for the problem constraint Jacobian, \f$A\f$; possible
    /// values are
    /// \li 'COORDINATE'
    /// \li 'SPARSE_BY_ROWS'
    ///
    /// any other value defaults to 'SPARSE_BY_ROWS'
    char a_output_format[31];

    /// \brief
    /// all output lines will be prefixed by .prefix(2:LEN(TRIM(.prefix))-1)
    /// where .prefix contains the required string enclosed in
    /// quotes, e.g. "string" or 'string'
    char prefix[31];
};

/**
 * inform derived type as a C struct
 */
struct lpqp_inform_type {

    /// \brief
    /// return status. Possible values are:
    /// \li  0 The call was successful.
    /// \li -1. An allocation error occurred. A message indicating the
    /// offending array is written on unit control.error, and the
    /// returned allocation status and a string containing the name
    /// of the offending array are held in inform.alloc_status and
    /// inform.bad_alloc respectively.
    /// \li -2. A deallocation error occurred.  A message indicating the
    /// offending array is written on unit control.error and the
    /// returned allocation status and a string containing the
    /// name of the offending array are held in
    /// inform.alloc_status and inform.bad_alloc respectively.
    /// \li -3. The restriction n > 0 or m >= 0 or a requirement that a
    /// matrix type contains a relevant string has been violated.
    /// \li -5. The constraints appear to have no feasible point.
    /// \li -23. An entry from the strict upper triangle of \f$H\f$ has
    /// been specified.
    /// \li -24. An error was reported by the sorting routines.
    /// \li -27. The requested facility has not yet been implemented.
    /// \li -86. The Hessian is not diagonal, as required by
    /// h_output_format = 'DIAGONAL'.
    /// \li -87. The Hessian is nonzero, but h_output_format = 'NONE'.
    ipc_ status;

    /// \brief
    /// the status of the last attempted allocation/deallocation
    ipc_ alloc_status;

    /// \brief
    /// the name of the array for which an allocation/deallocation error
    /// occurred
    char bad_alloc[81];

    /// \brief
    /// the total CPU time spent in the package
    rpc_ time;

    /// \brief
    /// the total clock time spent in the package
    rpc_ clock_time;
};

// end include guard
#endif

#ifdef __cplusplus
} /* extern "C" */
#endif
