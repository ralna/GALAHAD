/* THIS VERSION: GALAHAD 5.6 - 2026-12-21 AT 11:37 GMT. */
/* SPDX-License-Identifier: BSD-3-Clause */

/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */
/*                                                                       */
/*    Dummy C API for the COIN-OR linear programming solver CLP, used    */
/*    when CLP is not available. Clp_newModel returns NULL, which        */
/*    GALAHAD_CLP reports as an unavailable solver; the other functions  */
/*    are never called with a valid model                                */
/*                                                                       */
/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */

#include <stddef.h>

void *Clp_newModel(void) { return NULL; }

void Clp_deleteModel(void *model) { }

void Clp_loadProblem(void *model, const int numcols, const int numrows,
                     const int *start, const int *index,
                     const double *value, const double *collb,
                     const double *colub, const double *obj,
                     const double *rowlb, const double *rowub) { }

void Clp_loadQuadraticObjective(void *model, const int numberColumns,
                                const int *start, const int *column,
                                const double *element) { }

void Clp_setLogLevel(void *model, int value) { }

void Clp_scaling(void *model, int mode) { }

void Clp_setMaximumIterations(void *model, int value) { }

void Clp_setMaximumSeconds(void *model, double value) { }

void Clp_setPrimalTolerance(void *model, double value) { }

void Clp_setDualTolerance(void *model, double value) { }

int Clp_initialSolve(void *model) { return -1; }

int Clp_initialBarrierSolve(void *model) { return -1; }

int Clp_initialBarrierNoCrossSolve(void *model) { return -1; }

int Clp_dual(void *model, int ifValuesPass) { return -1; }

int Clp_primal(void *model, int ifValuesPass) { return -1; }

int Clp_status(void *model) { return -1; }

int Clp_secondaryStatus(void *model) { return 0; }

int Clp_numberIterations(void *model) { return 0; }

double Clp_objectiveValue(void *model) { return 0.0; }

double Clp_sumPrimalInfeasibilities(void *model) { return 0.0; }

double Clp_sumDualInfeasibilities(void *model) { return 0.0; }

const double *Clp_getColSolution(void *model) { return NULL; }

const double *Clp_getRowActivity(void *model) { return NULL; }

const double *Clp_getRowPrice(void *model) { return NULL; }

const double *Clp_getReducedCost(void *model) { return NULL; }
