/* THIS VERSION: GALAHAD 5.6 - 2026-12-03 AT 13:52 GMT */

/*
 *  G A L A H A D  -  C   I N T E R F A C E   T O   C L A R A B E L
 *
 *  A thin C layer between GALAHAD_QPT_CLARABEL (clarabel.F90) and the
 *  C interface of the Clarabel interior-point conic solver
 *  (https://github.com/oxfordcontrol/Clarabel.cpp). Clarabel solves
 *
 *     minimize 1/2 x^T P x + q^T x  subject to  A x + s = b,  s in K,
 *
 *  where P is given by its upper triangle, and here K is the product of
 *  a zero cone (whose m_zero rows come first) and a nonnegative cone
 *  (the remaining m - m_zero rows).
 *
 *  Clarabel's C structures (its cones, a tagged union, and its settings,
 *  whose components depend on the features with which Clarabel was built)
 *  are built here, using Clarabel's own header, so that they need not be
 *  replicated in Fortran. GALAHAD passes plain arrays, and the two small
 *  structures galahad_clarabel_control and galahad_clarabel_inform below,
 *  whose layouts are mirrored by BIND(C) types in clarabel.F90.
 *
 *  The real precision follows GALAHAD's: float (Clarabel's _f32 functions)
 *  if REAL_32 is defined, and double (_f64) otherwise. Clarabel has no
 *  quadruple-precision version, so if REAL_128 is defined, or if
 *  DUMMY_CLARABEL is defined (Clarabel is not available), dummy versions
 *  are compiled that report that Clarabel is unavailable. GALAHAD passes
 *  its matrix indices as ipc_ integers (int64_t if INTEGER_64 is defined,
 *  and int32_t otherwise), and these are copied here into the uintptr_t
 *  arrays that Clarabel expects. The names of the functions here depend on
 *  the precision and integer size, so that each of GALAHAD's libraries
 *  has its own.
 *
 *  If Clarabel was built with optional features, this file must be compiled
 *  with the corresponding macros (FEATURE_SDP, etc), see README.clarabel.
 *
 *  Copyright reserved, GALAHAD productions
 *  Principal authors: Nick Gould, Alexis Montoison and their pet AIs
 *
 *  History -
 *   originally released in GALAHAD Version 5.6. December 3rd 2026
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/*  names of the functions for each precision and integer size */

#ifdef INTEGER_64
#ifdef REAL_32
#define GALAHAD_CLARABEL_SOLVE galahad_clarabel_solve_single_64
#define GALAHAD_CLARABEL_AVAILABLE galahad_clarabel_available_single_64
#define GALAHAD_CLARABEL_DEFAULTS galahad_clarabel_defaults_single_64
#elif REAL_128
#define GALAHAD_CLARABEL_SOLVE galahad_clarabel_solve_quadruple_64
#define GALAHAD_CLARABEL_AVAILABLE galahad_clarabel_available_quadruple_64
#define GALAHAD_CLARABEL_DEFAULTS galahad_clarabel_defaults_quadruple_64
#else
#define GALAHAD_CLARABEL_SOLVE galahad_clarabel_solve_double_64
#define GALAHAD_CLARABEL_AVAILABLE galahad_clarabel_available_double_64
#define GALAHAD_CLARABEL_DEFAULTS galahad_clarabel_defaults_double_64
#endif
#else
#ifdef REAL_32
#define GALAHAD_CLARABEL_SOLVE galahad_clarabel_solve_single
#define GALAHAD_CLARABEL_AVAILABLE galahad_clarabel_available_single
#define GALAHAD_CLARABEL_DEFAULTS galahad_clarabel_defaults_single
#elif REAL_128
#define GALAHAD_CLARABEL_SOLVE galahad_clarabel_solve_quadruple
#define GALAHAD_CLARABEL_AVAILABLE galahad_clarabel_available_quadruple
#define GALAHAD_CLARABEL_DEFAULTS galahad_clarabel_defaults_quadruple
#else
#define GALAHAD_CLARABEL_SOLVE galahad_clarabel_solve_double
#define GALAHAD_CLARABEL_AVAILABLE galahad_clarabel_available_double
#define GALAHAD_CLARABEL_DEFAULTS galahad_clarabel_defaults_double
#endif
#endif

/*  the integer type of GALAHAD's matrix indices */

#ifdef INTEGER_64
typedef int64_t ipc_;
#else
typedef int32_t ipc_;
#endif

/*  the real type */

#ifdef REAL_32
typedef float rpc_;
#elif REAL_128
typedef __float128 rpc_;
#else
typedef double rpc_;
#endif

/*  return values of GALAHAD_CLARABEL_SOLVE (the GALAHAD status symbols of
    the same values are used in clarabel.F90) */

#define GALAHAD_CLARABEL_OK 0
#define GALAHAD_CLARABEL_ERROR_ALLOCATE -1
#define GALAHAD_CLARABEL_ERROR_RESTRICTIONS -3
#define GALAHAD_CLARABEL_ERROR_SETUP -113
#define GALAHAD_CLARABEL_UNAVAILABLE -199

/*  controls passed from GALAHAD. A non-positive max_iter, time_limit or
    tolerance, or a negative logical (0 = false, 1 = true), means that
    Clarabel's default is to be used. The layout is mirrored by the BIND(C)
    type CLARABEL_c_control_type in clarabel.F90 */

typedef struct galahad_clarabel_control {
    double time_limit;
    double tol_gap_abs;
    double tol_gap_rel;
    double tol_feas;
    double tol_infeas_abs;
    double tol_infeas_rel;
    double tol_ktratio;
    double reduced_tol_gap_abs;
    double reduced_tol_gap_rel;
    double reduced_tol_feas;
    double reduced_tol_infeas_abs;
    double reduced_tol_infeas_rel;
    double reduced_tol_ktratio;
    double static_regularization_constant;
    int32_t max_iter;
    int32_t verbose;
    int32_t equilibrate_enable;
    int32_t equilibrate_max_iter;
    int32_t presolve_enable;
    int32_t static_regularization_enable;
    int32_t dynamic_regularization_enable;
    int32_t iterative_refinement_enable;
    int32_t max_threads;
    int32_t padding;
} galahad_clarabel_control;

/*  information returned to GALAHAD. The layout is mirrored by the BIND(C)
    type CLARABEL_c_inform_type in clarabel.F90 */

typedef struct galahad_clarabel_inform {
    double obj_val;
    double obj_val_dual;
    double r_prim;
    double r_dual;
    double res_primal_inf;
    double res_dual_inf;
    double gap_abs;
    double gap_rel;
    double solve_time;
    int32_t status;
    int32_t iterations;
} galahad_clarabel_inform;

#if defined(REAL_128) || defined(DUMMY_CLARABEL)

/*  dummy versions, used if Clarabel is unavailable or in quadruple
    precision */

int32_t GALAHAD_CLARABEL_AVAILABLE( void ) { return 0; }

void GALAHAD_CLARABEL_DEFAULTS( galahad_clarabel_control *control ) {
    (void) control;
}

int32_t GALAHAD_CLARABEL_SOLVE( int64_t n, int64_t m, int64_t m_zero,
                                const ipc_ *P_colptr,
                                const ipc_ *P_rowval,
                                const rpc_ *P_nzval, const rpc_ *q,
                                const ipc_ *A_colptr,
                                const ipc_ *A_rowval,
                                const rpc_ *A_nzval, const rpc_ *b,
                                const galahad_clarabel_control *control,
                                rpc_ *x, rpc_ *z, rpc_ *s,
                                galahad_clarabel_inform *inform ) {
    (void) n; (void) m; (void) m_zero; (void) P_colptr; (void) P_rowval;
    (void) P_nzval; (void) q; (void) A_colptr; (void) A_rowval;
    (void) A_nzval; (void) b; (void) control; (void) x; (void) z; (void) s;
    if ( inform != NULL ) memset( inform, 0, sizeof( *inform ) );
    return GALAHAD_CLARABEL_UNAVAILABLE;
}

#else

/*  the real versions */

/*  Clarabel's header declares both its _f32 and _f64 functions and types,
    and only the explicitly suffixed ones are used here. CLARABEL_USE_FLOAT
    is not defined, as it switches on unsuffixed convenience wrappers that
    do not compile in C in Clarabel.cpp 0.11.1 */

#include "clarabel.h"

#ifdef REAL_32
typedef ClarabelCscMatrix_f32 csc_t;
typedef ClarabelSupportedConeT_f32 cone_t;
typedef ClarabelDefaultSettings_f32 settings_t;
typedef ClarabelDefaultSolver_f32 solver_t;
typedef ClarabelDefaultSolution_f32 solution_t;
typedef ClarabelDefaultInfo_f32 info_t;
#define CSC_INIT clarabel_CscMatrix_f32_init
#define SETTINGS_DEFAULT clarabel_DefaultSettings_f32_default
#define SOLVER_NEW clarabel_DefaultSolver_f32_new
#define SOLVER_SOLVE clarabel_DefaultSolver_f32_solve
#define SOLVER_SOLUTION clarabel_DefaultSolver_f32_solution
#define SOLVER_INFO clarabel_DefaultSolver_f32_info
#define SOLVER_FREE clarabel_DefaultSolver_f32_free
#define ZERO_CONE ClarabelZeroConeT_f32
#define NONNEGATIVE_CONE ClarabelNonnegativeConeT_f32
#else
typedef ClarabelCscMatrix_f64 csc_t;
typedef ClarabelSupportedConeT_f64 cone_t;
typedef ClarabelDefaultSettings_f64 settings_t;
typedef ClarabelDefaultSolver_f64 solver_t;
typedef ClarabelDefaultSolution_f64 solution_t;
typedef ClarabelDefaultInfo_f64 info_t;
#define CSC_INIT clarabel_CscMatrix_f64_init
#define SETTINGS_DEFAULT clarabel_DefaultSettings_f64_default
#define SOLVER_NEW clarabel_DefaultSolver_f64_new
#define SOLVER_SOLVE clarabel_DefaultSolver_f64_solve
#define SOLVER_SOLUTION clarabel_DefaultSolver_f64_solution
#define SOLVER_INFO clarabel_DefaultSolver_f64_info
#define SOLVER_FREE clarabel_DefaultSolver_f64_free
#define ZERO_CONE ClarabelZeroConeT_f64
#define NONNEGATIVE_CONE ClarabelNonnegativeConeT_f64
#endif

int32_t GALAHAD_CLARABEL_AVAILABLE( void ) { return 1; }

/*  copy the ne ipc_ integers in from into a newly allocated uintptr_t
    array (of length at least 1); NULL is returned if allocation fails */

static uintptr_t *galahad_clarabel_copy_indices( int64_t ne,
                                                 const ipc_ *from ) {
    int64_t i;
    uintptr_t *to = malloc( (size_t) ( ne > 0 ? ne : 1 ) * sizeof( *to ) );
    if ( to == NULL ) return NULL;
    for ( i = 0; i < ne; i++ ) to[ i ] = (uintptr_t) from[ i ];
    return to;
}

/*  Clarabel's default settings, as GALAHAD's controls */

void GALAHAD_CLARABEL_DEFAULTS( galahad_clarabel_control *control ) {
    settings_t settings = SETTINGS_DEFAULT( );
    control->time_limit = settings.time_limit;
    control->tol_gap_abs = (double) settings.tol_gap_abs;
    control->tol_gap_rel = (double) settings.tol_gap_rel;
    control->tol_feas = (double) settings.tol_feas;
    control->tol_infeas_abs = (double) settings.tol_infeas_abs;
    control->tol_infeas_rel = (double) settings.tol_infeas_rel;
    control->tol_ktratio = (double) settings.tol_ktratio;
    control->reduced_tol_gap_abs = (double) settings.reduced_tol_gap_abs;
    control->reduced_tol_gap_rel = (double) settings.reduced_tol_gap_rel;
    control->reduced_tol_feas = (double) settings.reduced_tol_feas;
    control->reduced_tol_infeas_abs = (double) settings.reduced_tol_infeas_abs;
    control->reduced_tol_infeas_rel = (double) settings.reduced_tol_infeas_rel;
    control->reduced_tol_ktratio = (double) settings.reduced_tol_ktratio;
    control->static_regularization_constant
      = (double) settings.static_regularization_constant;
    control->max_iter = (int32_t) settings.max_iter;
    control->verbose = settings.verbose ? 1 : 0;
    control->equilibrate_enable = settings.equilibrate_enable ? 1 : 0;
    control->equilibrate_max_iter = (int32_t) settings.equilibrate_max_iter;
    control->presolve_enable = settings.presolve_enable ? 1 : 0;
    control->static_regularization_enable
      = settings.static_regularization_enable ? 1 : 0;
    control->dynamic_regularization_enable
      = settings.dynamic_regularization_enable ? 1 : 0;
    control->iterative_refinement_enable
      = settings.iterative_refinement_enable ? 1 : 0;
    control->max_threads = (int32_t) settings.max_threads;
    control->padding = 0;
}

int32_t GALAHAD_CLARABEL_SOLVE( int64_t n, int64_t m, int64_t m_zero,
                                const ipc_ *P_colptr,
                                const ipc_ *P_rowval,
                                const rpc_ *P_nzval, const rpc_ *q,
                                const ipc_ *A_colptr,
                                const ipc_ *A_rowval,
                                const rpc_ *A_nzval, const rpc_ *b,
                                const galahad_clarabel_control *control,
                                rpc_ *x, rpc_ *z, rpc_ *s,
                                galahad_clarabel_inform *inform ) {
    csc_t P, A;
    cone_t cones[ 2 ];
    uintptr_t n_cones = 0;
    settings_t settings;
    solver_t *solver;
    solution_t solution;
    info_t info;
    int64_t i, p_ne, a_ne;
    int32_t status = GALAHAD_CLARABEL_OK;
    uintptr_t *p_colptr = NULL, *p_rowval = NULL;
    uintptr_t *a_colptr = NULL, *a_rowval = NULL;

    memset( inform, 0, sizeof( *inform ) );
    if ( n <= 0 || m < 0 || m_zero < 0 || m_zero > m )
      return GALAHAD_CLARABEL_ERROR_RESTRICTIONS;

/*  copy the indices of the Hessian (upper triangle) and constraint
    matrices into Clarabel's integer type */

    p_ne = (int64_t) P_colptr[ n ];
    a_ne = (int64_t) A_colptr[ n ];
    p_colptr = galahad_clarabel_copy_indices( n + 1, P_colptr );
    p_rowval = galahad_clarabel_copy_indices( p_ne, P_rowval );
    a_colptr = galahad_clarabel_copy_indices( n + 1, A_colptr );
    a_rowval = galahad_clarabel_copy_indices( a_ne, A_rowval );
    if ( p_colptr == NULL || p_rowval == NULL ||
         a_colptr == NULL || a_rowval == NULL ) {
      status = GALAHAD_CLARABEL_ERROR_ALLOCATE;
      goto cleanup;
    }

/*  Clarabel expects NULL row indices and values for a matrix without
    entries */

    CSC_INIT( &P, (uintptr_t) n, (uintptr_t) n, p_colptr,
              p_ne > 0 ? p_rowval : NULL, p_ne > 0 ? P_nzval : NULL );
    CSC_INIT( &A, (uintptr_t) m, (uintptr_t) n, a_colptr,
              a_ne > 0 ? a_rowval : NULL, a_ne > 0 ? A_nzval : NULL );

/*  the cones: the zero cone for the first m_zero rows, and the nonnegative
    cone for the rest */

    if ( m_zero > 0 ) cones[ n_cones++ ] = ZERO_CONE( (uintptr_t) m_zero );
    if ( m > m_zero )
      cones[ n_cones++ ] = NONNEGATIVE_CONE( (uintptr_t) ( m - m_zero ) );

/*  the settings: Clarabel's defaults, overridden by those controls that
    GALAHAD has set */

    settings = SETTINGS_DEFAULT( );
    if ( control->max_iter > 0 )
      settings.max_iter = (uint32_t) control->max_iter;
    if ( control->time_limit > 0.0 )
      settings.time_limit = control->time_limit;
    if ( control->verbose >= 0 ) settings.verbose = control->verbose != 0;
#define SET_POSITIVE( name ) \
    if ( control->name > 0.0 ) settings.name = control->name;
    SET_POSITIVE( tol_gap_abs )
    SET_POSITIVE( tol_gap_rel )
    SET_POSITIVE( tol_feas )
    SET_POSITIVE( tol_infeas_abs )
    SET_POSITIVE( tol_infeas_rel )
    SET_POSITIVE( tol_ktratio )
    SET_POSITIVE( reduced_tol_gap_abs )
    SET_POSITIVE( reduced_tol_gap_rel )
    SET_POSITIVE( reduced_tol_feas )
    SET_POSITIVE( reduced_tol_infeas_abs )
    SET_POSITIVE( reduced_tol_infeas_rel )
    SET_POSITIVE( reduced_tol_ktratio )
    SET_POSITIVE( static_regularization_constant )
#undef SET_POSITIVE
#define SET_LOGICAL( name ) \
    if ( control->name >= 0 ) settings.name = control->name != 0;
    SET_LOGICAL( equilibrate_enable )
    SET_LOGICAL( presolve_enable )
    SET_LOGICAL( static_regularization_enable )
    SET_LOGICAL( dynamic_regularization_enable )
    SET_LOGICAL( iterative_refinement_enable )
#undef SET_LOGICAL
    if ( control->equilibrate_max_iter > 0 )
      settings.equilibrate_max_iter = (uint32_t) control->equilibrate_max_iter;
    if ( control->max_threads > 0 )
      settings.max_threads = (uint32_t) control->max_threads;

/*  set up and solve the problem */

    solver = SOLVER_NEW( &P, q, &A, b, n_cones, cones, &settings );
    if ( solver == NULL ) {
      status = GALAHAD_CLARABEL_ERROR_SETUP;
      goto cleanup;
    }
    SOLVER_SOLVE( solver );

/*  record the solution and information; solution.x, .z and .s point into
    the solver's memory, so are copied before the solver is freed */

    solution = SOLVER_SOLUTION( solver );
    info = SOLVER_INFO( solver );
    for ( i = 0; i < n; i++ ) x[ i ] = (rpc_) solution.x[ i ];
    for ( i = 0; i < m; i++ ) {
      z[ i ] = (rpc_) solution.z[ i ];
      s[ i ] = (rpc_) solution.s[ i ];
    }
    inform->status = (int32_t) solution.status;
    inform->iterations = (int32_t) solution.iterations;
    inform->obj_val = (double) solution.obj_val;
    inform->obj_val_dual = (double) solution.obj_val_dual;
    inform->r_prim = (double) solution.r_prim;
    inform->r_dual = (double) solution.r_dual;
    inform->res_primal_inf = (double) info.res_primal_inf;
    inform->res_dual_inf = (double) info.res_dual_inf;
    inform->gap_abs = (double) info.gap_abs;
    inform->gap_rel = (double) info.gap_rel;
    inform->solve_time = solution.solve_time;

    SOLVER_FREE( solver );

cleanup:
    free( p_colptr ); free( p_rowval ); free( a_colptr ); free( a_rowval );
    return status;
}

#endif
