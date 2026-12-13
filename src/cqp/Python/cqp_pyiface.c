//* \file cqp_pyiface.c */

/*
 * THIS VERSION: GALAHAD 5.6 - 2026-11-18 AT 10:54 GMT.
 *
 *-*-*-*-*-*-*-*-*-  GALAHAD_CQP PYTHON INTERFACE  *-*-*-*-*-*-*-*-*-*-
 *
 *  Copyright reserved, Gould/Orban/Toint, for GALAHAD productions
 *  Principal author: Jaroslav Fowkes & Nick Gould
 *
 *  History -
 *   originally released GALAHAD Version 4.1. March 20th 2023
 *
 *  For full documentation, see
 *   http://galahad.rl.ac.uk/galahad-www/specs.html
 */

#include "galahad_python.h"
#include "galahad_cqp.h"

/* Nested FDC, SBLS, FIT, ROOTS and CRO control and inform prototypes */
bool fdc_update_control(struct fdc_control_type *control,
                        PyObject *py_options);
PyObject* fdc_make_options_dict(const struct fdc_control_type *control);
PyObject* fdc_make_inform_dict(const struct fdc_inform_type *inform);
bool sbls_update_control(struct sbls_control_type *control,
                         PyObject *py_options);
PyObject* sbls_make_options_dict(const struct sbls_control_type *control);
PyObject* sbls_make_inform_dict(const struct sbls_inform_type *inform);
bool roots_update_control(struct roots_control_type *control,
                         PyObject *py_options);
PyObject* roots_make_options_dict(const struct roots_control_type *control);
PyObject* roots_make_inform_dict(const struct roots_inform_type *inform);
bool fit_update_control(struct fit_control_type *control,
                        PyObject *py_options);
PyObject* fit_make_options_dict(const struct fit_control_type *control);
PyObject* fit_make_inform_dict(const struct fit_inform_type *inform);
bool cro_update_control(struct cro_control_type *control,
                        PyObject *py_options);
PyObject* cro_make_options_dict(const struct cro_control_type *control);
PyObject* cro_make_inform_dict(const struct cro_inform_type *inform);
PyObject* rpd_make_inform_dict(const struct rpd_inform_type *inform);

/* Module global variables */
static void *data;                       // private internal data
static struct cqp_control_type control;  // control struct
static struct cqp_inform_type inform;    // inform struct
static bool init_called = false;         // record if initialise was called
static int status = 0;                   // exit status

//  *-*-*-*-*-*-*-*-*-*-   UPDATE CONTROL    -*-*-*-*-*-*-*-*-*-*

/* Update the control options: use C defaults but update any passed via Python*/
bool cqp_update_control(struct cqp_control_type *control,
                        PyObject *py_options){

    // Use C defaults if Python options not passed
    if(!py_options) return true;

    PyObject *key, *value;
    Py_ssize_t pos = 0;
    const char* key_name;

    // Iterate over Python options dictionary
    while(PyDict_Next(py_options, &pos, &key, &value)) {

        // Parse options key
        if(!parse_options_key(key, &key_name))
            return false;

        // Parse each option
        if(strcmp(key_name, "error") == 0){
            if(!parse_int_option(value, "error",
                                  &control->error))
                return false;
            continue;
        }
        if(strcmp(key_name, "out") == 0){
            if(!parse_int_option(value, "out",
                                  &control->out))
                return false;
            continue;
        }
        if(strcmp(key_name, "print_level") == 0){
            if(!parse_int_option(value, "print_level",
                                  &control->print_level))
                return false;
            continue;
        }
        if(strcmp(key_name, "start_print") == 0){
            if(!parse_int_option(value, "start_print",
                                  &control->start_print))
                return false;
            continue;
        }
        if(strcmp(key_name, "stop_print") == 0){
            if(!parse_int_option(value, "stop_print",
                                  &control->stop_print))
                return false;
            continue;
        }
        if(strcmp(key_name, "maxit") == 0){
            if(!parse_int_option(value, "maxit",
                                  &control->maxit))
                return false;
            continue;
        }
        if(strcmp(key_name, "infeas_max") == 0){
            if(!parse_int_option(value, "infeas_max",
                                  &control->infeas_max))
                return false;
            continue;
        }
        if(strcmp(key_name, "muzero_fixed") == 0){
            if(!parse_int_option(value, "muzero_fixed",
                                  &control->muzero_fixed))
                return false;
            continue;
        }
        if(strcmp(key_name, "restore_problem") == 0){
            if(!parse_int_option(value, "restore_problem",
                                  &control->restore_problem))
                return false;
            continue;
        }
        if(strcmp(key_name, "indicator_type") == 0){
            if(!parse_int_option(value, "indicator_type",
                                  &control->indicator_type))
                return false;
            continue;
        }
        if(strcmp(key_name, "arc") == 0){
            if(!parse_int_option(value, "arc",
                                  &control->arc))
                return false;
            continue;
        }
        if(strcmp(key_name, "series_order") == 0){
            if(!parse_int_option(value, "series_order",
                                  &control->series_order))
                return false;
            continue;
        }
        if(strcmp(key_name, "sif_file_device") == 0){
            if(!parse_int_option(value, "sif_file_device",
                                  &control->sif_file_device))
                return false;
            continue;
        }
        if(strcmp(key_name, "qplib_file_device") == 0){
            if(!parse_int_option(value, "qplib_file_device",
                                  &control->qplib_file_device))
                return false;
            continue;
        }
        if(strcmp(key_name, "infinity") == 0){
            if(!parse_double_option(value, "infinity",
                                  &control->infinity))
                return false;
            continue;
        }
        if(strcmp(key_name, "stop_abs_p") == 0){
            if(!parse_double_option(value, "stop_abs_p",
                                  &control->stop_abs_p))
                return false;
            continue;
        }
        if(strcmp(key_name, "stop_rel_p") == 0){
            if(!parse_double_option(value, "stop_rel_p",
                                  &control->stop_rel_p))
                return false;
            continue;
        }
        if(strcmp(key_name, "stop_abs_d") == 0){
            if(!parse_double_option(value, "stop_abs_d",
                                  &control->stop_abs_d))
                return false;
            continue;
        }
        if(strcmp(key_name, "stop_rel_d") == 0){
            if(!parse_double_option(value, "stop_rel_d",
                                  &control->stop_rel_d))
                return false;
            continue;
        }
        if(strcmp(key_name, "stop_abs_c") == 0){
            if(!parse_double_option(value, "stop_abs_c",
                                  &control->stop_abs_c))
                return false;
            continue;
        }
        if(strcmp(key_name, "stop_rel_c") == 0){
            if(!parse_double_option(value, "stop_rel_c",
                                  &control->stop_rel_c))
                return false;
            continue;
        }
        if(strcmp(key_name, "perturb_h") == 0){
            if(!parse_double_option(value, "perturb_h",
                                  &control->perturb_h))
                return false;
            continue;
        }
        if(strcmp(key_name, "prfeas") == 0){
            if(!parse_double_option(value, "prfeas",
                                  &control->prfeas))
                return false;
            continue;
        }
        if(strcmp(key_name, "dufeas") == 0){
            if(!parse_double_option(value, "dufeas",
                                  &control->dufeas))
                return false;
            continue;
        }
        if(strcmp(key_name, "muzero") == 0){
            if(!parse_double_option(value, "muzero",
                                  &control->muzero))
                return false;
            continue;
        }
        if(strcmp(key_name, "tau") == 0){
            if(!parse_double_option(value, "tau",
                                  &control->tau))
                return false;
            continue;
        }
        if(strcmp(key_name, "gamma_c") == 0){
            if(!parse_double_option(value, "gamma_c",
                                  &control->gamma_c))
                return false;
            continue;
        }
        if(strcmp(key_name, "gamma_f") == 0){
            if(!parse_double_option(value, "gamma_f",
                                  &control->gamma_f))
                return false;
            continue;
        }
        if(strcmp(key_name, "reduce_infeas") == 0){
            if(!parse_double_option(value, "reduce_infeas",
                                  &control->reduce_infeas))
                return false;
            continue;
        }
        if(strcmp(key_name, "obj_unbounded") == 0){
            if(!parse_double_option(value, "obj_unbounded",
                                  &control->obj_unbounded))
                return false;
            continue;
        }
        if(strcmp(key_name, "potential_unbounded") == 0){
            if(!parse_double_option(value, "potential_unbounded",
                                  &control->potential_unbounded))
                return false;
            continue;
        }
        if(strcmp(key_name, "identical_bounds_tol") == 0){
            if(!parse_double_option(value, "identical_bounds_tol",
                                  &control->identical_bounds_tol))
                return false;
            continue;
        }
        if(strcmp(key_name, "mu_pounce") == 0){
            if(!parse_double_option(value, "mu_pounce",
                                  &control->mu_pounce))
                return false;
            continue;
        }
        if(strcmp(key_name, "indicator_tol_p") == 0){
            if(!parse_double_option(value, "indicator_tol_p",
                                  &control->indicator_tol_p))
                return false;
            continue;
        }
        if(strcmp(key_name, "indicator_tol_pd") == 0){
            if(!parse_double_option(value, "indicator_tol_pd",
                                  &control->indicator_tol_pd))
                return false;
            continue;
        }
        if(strcmp(key_name, "indicator_tol_tapia") == 0){
            if(!parse_double_option(value, "indicator_tol_tapia",
                                  &control->indicator_tol_tapia))
                return false;
            continue;
        }
        if(strcmp(key_name, "cpu_time_limit") == 0){
            if(!parse_double_option(value, "cpu_time_limit",
                                  &control->cpu_time_limit))
                return false;
            continue;
        }
        if(strcmp(key_name, "clock_time_limit") == 0){
            if(!parse_double_option(value, "clock_time_limit",
                                  &control->clock_time_limit))
                return false;
            continue;
        }
        if(strcmp(key_name, "remove_dependencies") == 0){
            if(!parse_bool_option(value, "remove_dependencies",
                                  &control->remove_dependencies))
                return false;
            continue;
        }
        if(strcmp(key_name, "treat_zero_bounds_as_general") == 0){
            if(!parse_bool_option(value, "treat_zero_bounds_as_general",
                                  &control->treat_zero_bounds_as_general))
                return false;
            continue;
        }
        if(strcmp(key_name, "treat_separable_as_general") == 0){
            if(!parse_bool_option(value, "treat_separable_as_general",
                                  &control->treat_separable_as_general))
                return false;
            continue;
        }
        if(strcmp(key_name, "just_feasible") == 0){
            if(!parse_bool_option(value, "just_feasible",
                                  &control->just_feasible))
                return false;
            continue;
        }
        if(strcmp(key_name, "getdua") == 0){
            if(!parse_bool_option(value, "getdua",
                                  &control->getdua))
                return false;
            continue;
        }
        if(strcmp(key_name, "puiseux") == 0){
            if(!parse_bool_option(value, "puiseux",
                                  &control->puiseux))
                return false;
            continue;
        }
        if(strcmp(key_name, "every_order") == 0){
            if(!parse_bool_option(value, "every_order",
                                  &control->every_order))
                return false;
            continue;
        }
        if(strcmp(key_name, "feasol") == 0){
            if(!parse_bool_option(value, "feasol",
                                  &control->feasol))
                return false;
            continue;
        }
        if(strcmp(key_name, "balance_initial_complentarity") == 0){
            if(!parse_bool_option(value, "balance_initial_complentarity",
                                  &control->balance_initial_complentarity))
                return false;
            continue;
        }
        if(strcmp(key_name, "crossover") == 0){
            if(!parse_bool_option(value, "crossover",
                                  &control->crossover))
                return false;
            continue;
        }
        if(strcmp(key_name, "pounce") == 0){
            if(!parse_bool_option(value, "pounce",
                                  &control->pounce))
                return false;
            continue;
        }
        if(strcmp(key_name, "reduced_pounce_system") == 0){
            if(!parse_bool_option(value, "reduced_pounce_system",
                                  &control->reduced_pounce_system))
                return false;
            continue;
        }
        if(strcmp(key_name, "space_critical") == 0){
            if(!parse_bool_option(value, "space_critical",
                                  &control->space_critical))
                return false;
            continue;
        }
        if(strcmp(key_name, "deallocate_error_fatal") == 0){
            if(!parse_bool_option(value, "deallocate_error_fatal",
                                  &control->deallocate_error_fatal))
                return false;
            continue;
        }
        if(strcmp(key_name, "generate_sif_file") == 0){
            if(!parse_bool_option(value, "generate_sif_file",
                                  &control->generate_sif_file))
                return false;
            continue;
        }
        if(strcmp(key_name, "generate_qplib_file") == 0){
            if(!parse_bool_option(value, "generate_qplib_file",
                                  &control->generate_qplib_file))
                return false;
            continue;
        }
        if(strcmp(key_name, "sif_file_name") == 0){
            if(!parse_char_option(value, "sif_file_name",
                                  control->sif_file_name,
                                  sizeof(control->sif_file_name)))
                return false;
            continue;
        }
        if(strcmp(key_name, "qplib_file_name") == 0){
            if(!parse_char_option(value, "qplib_file_name",
                                  control->qplib_file_name,
                                  sizeof(control->qplib_file_name)))
                return false;
            continue;
        }
        if(strcmp(key_name, "prefix") == 0){
            if(!parse_char_option(value, "prefix",
                                  control->prefix,
                                  sizeof(control->prefix)))
                return false;
            continue;
        }
        if(strcmp(key_name, "fdc_options") == 0){
            if(!fdc_update_control(&control->fdc_control, value))
                return false;
            continue;
        }
        if(strcmp(key_name, "sbls_options") == 0){
            if(!sbls_update_control(&control->sbls_control, value))
                return false;
            continue;
        }
        if(strcmp(key_name, "sbls_pounce_options") == 0){
            if(!sbls_update_control(&control->sbls_pounce_control, value))
                return false;
            continue;
        }
        if(strcmp(key_name, "fit_options") == 0){
            if(!fit_update_control(&control->fit_control, value))
                return false;
            continue;
        }
        if(strcmp(key_name, "roots_options") == 0){
            if(!roots_update_control(&control->roots_control, value))
                return false;
            continue;
        }
        if(strcmp(key_name, "cro_options") == 0){
            if(!cro_update_control(&control->cro_control, value))
                return false;
            continue;
        }

        // Otherwise unrecognised option
        PyErr_Format(PyExc_ValueError,
          "unrecognised option options['%s']\n", key_name);
        return false;
    }

    return true; // success
}

//  *-*-*-*-*-*-*-*-*-*-   MAKE OPTIONS    -*-*-*-*-*-*-*-*-*-*

/* Take the control struct from C and turn it into a python options dict */
// NB not static as it is used for nested inform within QP Python interface
PyObject* cqp_make_options_dict(const struct cqp_control_type *control){
    PyObject *py_options = PyDict_New();

    GALAHAD_DICT_SET_NEW(py_options, "error",
                         PyLong_FromLong(control->error));
    GALAHAD_DICT_SET_NEW(py_options, "out",
                         PyLong_FromLong(control->out));
    GALAHAD_DICT_SET_NEW(py_options, "print_level",
                         PyLong_FromLong(control->print_level));
    GALAHAD_DICT_SET_NEW(py_options, "start_print",
                         PyLong_FromLong(control->start_print));
    GALAHAD_DICT_SET_NEW(py_options, "stop_print",
                         PyLong_FromLong(control->stop_print));
    GALAHAD_DICT_SET_NEW(py_options, "maxit",
                         PyLong_FromLong(control->maxit));
    GALAHAD_DICT_SET_NEW(py_options, "infeas_max",
                         PyLong_FromLong(control->infeas_max));
    GALAHAD_DICT_SET_NEW(py_options, "muzero_fixed",
                         PyLong_FromLong(control->muzero_fixed));
    GALAHAD_DICT_SET_NEW(py_options, "restore_problem",
                         PyLong_FromLong(control->restore_problem));
    GALAHAD_DICT_SET_NEW(py_options, "indicator_type",
                         PyLong_FromLong(control->indicator_type));
    GALAHAD_DICT_SET_NEW(py_options, "arc",
                         PyLong_FromLong(control->arc));
    GALAHAD_DICT_SET_NEW(py_options, "series_order",
                         PyLong_FromLong(control->series_order));
    GALAHAD_DICT_SET_NEW(py_options, "sif_file_device",
                         PyLong_FromLong(control->sif_file_device));
    GALAHAD_DICT_SET_NEW(py_options, "qplib_file_device",
                         PyLong_FromLong(control->qplib_file_device));
    GALAHAD_DICT_SET_NEW(py_options, "infinity",
                         PyFloat_FromDouble(control->infinity));
    GALAHAD_DICT_SET_NEW(py_options, "stop_abs_p",
                         PyFloat_FromDouble(control->stop_abs_p));
    GALAHAD_DICT_SET_NEW(py_options, "stop_rel_p",
                         PyFloat_FromDouble(control->stop_rel_p));
    GALAHAD_DICT_SET_NEW(py_options, "stop_abs_d",
                         PyFloat_FromDouble(control->stop_abs_d));
    GALAHAD_DICT_SET_NEW(py_options, "stop_rel_d",
                         PyFloat_FromDouble(control->stop_rel_d));
    GALAHAD_DICT_SET_NEW(py_options, "stop_abs_c",
                         PyFloat_FromDouble(control->stop_abs_c));
    GALAHAD_DICT_SET_NEW(py_options, "stop_rel_c",
                         PyFloat_FromDouble(control->stop_rel_c));
    GALAHAD_DICT_SET_NEW(py_options, "perturb_h",
                         PyFloat_FromDouble(control->perturb_h));
    GALAHAD_DICT_SET_NEW(py_options, "prfeas",
                         PyFloat_FromDouble(control->prfeas));
    GALAHAD_DICT_SET_NEW(py_options, "dufeas",
                         PyFloat_FromDouble(control->dufeas));
    GALAHAD_DICT_SET_NEW(py_options, "muzero",
                         PyFloat_FromDouble(control->muzero));
    GALAHAD_DICT_SET_NEW(py_options, "tau",
                         PyFloat_FromDouble(control->tau));
    GALAHAD_DICT_SET_NEW(py_options, "gamma_c",
                         PyFloat_FromDouble(control->gamma_c));
    GALAHAD_DICT_SET_NEW(py_options, "gamma_f",
                         PyFloat_FromDouble(control->gamma_f));
    GALAHAD_DICT_SET_NEW(py_options, "reduce_infeas",
                         PyFloat_FromDouble(control->reduce_infeas));
    GALAHAD_DICT_SET_NEW(py_options, "obj_unbounded",
                         PyFloat_FromDouble(control->obj_unbounded));
    GALAHAD_DICT_SET_NEW(py_options, "potential_unbounded",
                         PyFloat_FromDouble(control->potential_unbounded));
    GALAHAD_DICT_SET_NEW(py_options, "identical_bounds_tol",
                         PyFloat_FromDouble(control->identical_bounds_tol));
    GALAHAD_DICT_SET_NEW(py_options, "mu_pounce",
                         PyFloat_FromDouble(control->mu_pounce));
    GALAHAD_DICT_SET_NEW(py_options, "indicator_tol_p",
                         PyFloat_FromDouble(control->indicator_tol_p));
    GALAHAD_DICT_SET_NEW(py_options, "indicator_tol_pd",
                         PyFloat_FromDouble(control->indicator_tol_pd));
    GALAHAD_DICT_SET_NEW(py_options, "indicator_tol_tapia",
                         PyFloat_FromDouble(control->indicator_tol_tapia));
    GALAHAD_DICT_SET_NEW(py_options, "cpu_time_limit",
                         PyFloat_FromDouble(control->cpu_time_limit));
    GALAHAD_DICT_SET_NEW(py_options, "clock_time_limit",
                         PyFloat_FromDouble(control->clock_time_limit));
    GALAHAD_DICT_SET_NEW(py_options, "remove_dependencies",
                         PyBool_FromLong(control->remove_dependencies));
    GALAHAD_DICT_SET_NEW(py_options, "treat_zero_bounds_as_general",
                         PyBool_FromLong(control->treat_zero_bounds_as_general));
    GALAHAD_DICT_SET_NEW(py_options, "treat_separable_as_general",
                         PyBool_FromLong(control->treat_separable_as_general));
    GALAHAD_DICT_SET_NEW(py_options, "just_feasible",
                         PyBool_FromLong(control->just_feasible));
    GALAHAD_DICT_SET_NEW(py_options, "getdua",
                         PyBool_FromLong(control->getdua));
    GALAHAD_DICT_SET_NEW(py_options, "puiseux",
                         PyBool_FromLong(control->puiseux));
    GALAHAD_DICT_SET_NEW(py_options, "every_order",
                         PyBool_FromLong(control->every_order));
    GALAHAD_DICT_SET_NEW(py_options, "feasol",
                         PyBool_FromLong(control->feasol));
    GALAHAD_DICT_SET_NEW(py_options, "balance_initial_complentarity",
                         PyBool_FromLong(control->balance_initial_complentarity));
    GALAHAD_DICT_SET_NEW(py_options, "crossover",
                         PyBool_FromLong(control->crossover));
    GALAHAD_DICT_SET_NEW(py_options, "pounce",
                         PyBool_FromLong(control->pounce));
    GALAHAD_DICT_SET_NEW(py_options, "reduced_pounce_system",
                         PyBool_FromLong(control->reduced_pounce_system));
    GALAHAD_DICT_SET_NEW(py_options, "space_critical",
                         PyBool_FromLong(control->space_critical));
    GALAHAD_DICT_SET_NEW(py_options, "deallocate_error_fatal",
                         PyBool_FromLong(control->deallocate_error_fatal));
    GALAHAD_DICT_SET_NEW(py_options, "generate_sif_file",
                         PyBool_FromLong(control->generate_sif_file));
    GALAHAD_DICT_SET_NEW(py_options, "generate_qplib_file",
                         PyBool_FromLong(control->generate_qplib_file));
    GALAHAD_DICT_SET_NEW(py_options, "sif_file_name",
                         PyUnicode_FromString(control->sif_file_name));
    GALAHAD_DICT_SET_NEW(py_options, "qplib_file_name",
                         PyUnicode_FromString(control->qplib_file_name));
    GALAHAD_DICT_SET_NEW(py_options, "prefix",
                         PyUnicode_FromString(control->prefix));
    GALAHAD_DICT_SET_NEW(py_options, "fdc_options",
                         fdc_make_options_dict(&control->fdc_control));
    GALAHAD_DICT_SET_NEW(py_options, "sbls_options",
                         sbls_make_options_dict(&control->sbls_control));
    GALAHAD_DICT_SET_NEW(py_options, "sbls_pounce_options",
                         sbls_make_options_dict(&control->sbls_pounce_control));
    GALAHAD_DICT_SET_NEW(py_options, "fit_options",
                         fit_make_options_dict(&control->fit_control));
    GALAHAD_DICT_SET_NEW(py_options, "roots_options",
                         roots_make_options_dict(&control->roots_control));
    GALAHAD_DICT_SET_NEW(py_options, "cro_options",
                         cro_make_options_dict(&control->cro_control));

    return py_options;
}


//  *-*-*-*-*-*-*-*-*-*-   MAKE TIME    -*-*-*-*-*-*-*-*-*-*

/* Take the time struct from C and turn it into a python dictionary */
static PyObject* cqp_make_time_dict(const struct cqp_time_type *time){
    PyObject *py_time = PyDict_New();

    // Set float/double time entries

    GALAHAD_DICT_SET_NEW(py_time, "total",
                         PyFloat_FromDouble(time->total));
    GALAHAD_DICT_SET_NEW(py_time, "preprocess",
                         PyFloat_FromDouble(time->preprocess));
    GALAHAD_DICT_SET_NEW(py_time, "find_dependent",
                         PyFloat_FromDouble(time->find_dependent));
    GALAHAD_DICT_SET_NEW(py_time, "analyse",
                         PyFloat_FromDouble(time->analyse));
    GALAHAD_DICT_SET_NEW(py_time, "factorize",
                         PyFloat_FromDouble(time->factorize));
    GALAHAD_DICT_SET_NEW(py_time, "solve",
                         PyFloat_FromDouble(time->solve));
    GALAHAD_DICT_SET_NEW(py_time, "clock_total",
                         PyFloat_FromDouble(time->clock_total));
    GALAHAD_DICT_SET_NEW(py_time, "clock_preprocess",
                         PyFloat_FromDouble(time->clock_preprocess));
    GALAHAD_DICT_SET_NEW(py_time, "clock_find_dependent",
                         PyFloat_FromDouble(time->clock_find_dependent));
    GALAHAD_DICT_SET_NEW(py_time, "clock_analyse",
                         PyFloat_FromDouble(time->clock_analyse));
    GALAHAD_DICT_SET_NEW(py_time, "clock_factorize",
                         PyFloat_FromDouble(time->clock_factorize));
    GALAHAD_DICT_SET_NEW(py_time, "clock_solve",
                         PyFloat_FromDouble(time->clock_solve));

    return py_time;
}

//  *-*-*-*-*-*-*-*-*-*-   MAKE INFORM    -*-*-*-*-*-*-*-*-*-*

/* Take the inform struct from C and turn it into a python dictionary */
// NB not static as it is used for nested informs within other Python interfaces
PyObject* cqp_make_inform_dict(const struct cqp_inform_type *inform){
    // for NumPy arrays
    import_array();

    PyObject *py_inform = PyDict_New();

    GALAHAD_DICT_SET_NEW(py_inform, "status",
                         PyLong_FromLong(inform->status));
    GALAHAD_DICT_SET_NEW(py_inform, "alloc_status",
                         PyLong_FromLong(inform->alloc_status));
    GALAHAD_DICT_SET_NEW(py_inform, "bad_alloc",
                         PyUnicode_FromString(inform->bad_alloc));
    GALAHAD_DICT_SET_NEW(py_inform, "iter",
                         PyLong_FromLong(inform->iter));
    GALAHAD_DICT_SET_NEW(py_inform, "factorization_status",
                         PyLong_FromLong(inform->factorization_status));
    GALAHAD_DICT_SET_NEW(py_inform, "factorization_integer",
                         PyLong_FromLong(inform->factorization_integer));
    GALAHAD_DICT_SET_NEW(py_inform, "factorization_real",
                         PyLong_FromLong(inform->factorization_real));
    GALAHAD_DICT_SET_NEW(py_inform, "nfacts",
                         PyLong_FromLong(inform->nfacts));
    GALAHAD_DICT_SET_NEW(py_inform, "nbacts",
                         PyLong_FromLong(inform->nbacts));
    GALAHAD_DICT_SET_NEW(py_inform, "threads",
                         PyLong_FromLong(inform->threads));
    GALAHAD_DICT_SET_NEW(py_inform, "obj",
                         PyFloat_FromDouble(inform->obj));
    GALAHAD_DICT_SET_NEW(py_inform, "primal_infeasibility",
                         PyFloat_FromDouble(inform->primal_infeasibility));
    GALAHAD_DICT_SET_NEW(py_inform, "dual_infeasibility",
                         PyFloat_FromDouble(inform->dual_infeasibility));
    GALAHAD_DICT_SET_NEW(py_inform, "complementary_slackness",
                         PyFloat_FromDouble(inform->complementary_slackness));
    GALAHAD_DICT_SET_NEW(py_inform, "init_primal_infeasibility",
                         PyFloat_FromDouble(inform->init_primal_infeasibility));
    GALAHAD_DICT_SET_NEW(py_inform, "init_dual_infeasibility",
                         PyFloat_FromDouble(inform->init_dual_infeasibility));
    GALAHAD_DICT_SET_NEW(py_inform, "init_complementary_slackness",
                         PyFloat_FromDouble(inform->init_complementary_slackness));
    GALAHAD_DICT_SET_NEW(py_inform, "potential",
                         PyFloat_FromDouble(inform->potential));
    GALAHAD_DICT_SET_NEW(py_inform, "non_negligible_pivot",
                         PyFloat_FromDouble(inform->non_negligible_pivot));
    GALAHAD_DICT_SET_NEW(py_inform, "feasible",
                         PyBool_FromLong(inform->feasible));

    // include checkpoint arrays
    npy_intp cdim[] = {16};
    PyArrayObject *py_iter =
      (PyArrayObject*) PyArray_ZEROS(1, cdim, NPY_INT, 0);
    if (py_iter == NULL) {
        Py_DECREF(py_inform);
        return NULL;
    }
    int *iter = (int *) PyArray_DATA(py_iter);
    for(int i=0; i<16; i++) iter[i] = inform->checkpointsIter[i];
    GALAHAD_DICT_SET_NEW(py_inform, "checkpointsIter", (PyObject *) py_iter);
    PyArrayObject *py_time =
      (PyArrayObject*) PyArray_SimpleNew(1, cdim, NPY_DOUBLE);
    if (py_time == NULL) {
        Py_DECREF(py_inform);
        return NULL;
    }
    double *time = (double *) PyArray_DATA(py_time);
    for(int i=0; i<16; i++) time[i] = inform->checkpointsTime[i];
    GALAHAD_DICT_SET_NEW(py_inform, "checkpointsTime", (PyObject *) py_time);

    // Set time nested dictionary
    GALAHAD_DICT_SET_NEW(py_inform, "time",
                         cqp_make_time_dict(&inform->time));

    // Set dictionaries from subservient packages
    GALAHAD_DICT_SET_NEW(py_inform, "fdc_inform",
                         fdc_make_inform_dict(&inform->fdc_inform));
    GALAHAD_DICT_SET_NEW(py_inform, "sbls_inform",
                        sbls_make_inform_dict(&inform->sbls_inform));
    GALAHAD_DICT_SET_NEW(py_inform, "sbls_pounce_inform",
                        sbls_make_inform_dict(&inform->sbls_pounce_inform));
    GALAHAD_DICT_SET_NEW(py_inform, "fit_inform",
                         fit_make_inform_dict(&inform->fit_inform));
    GALAHAD_DICT_SET_NEW(py_inform, "roots_inform",
                         roots_make_inform_dict(&inform->roots_inform));
    GALAHAD_DICT_SET_NEW(py_inform, "cro_inform",
                         cro_make_inform_dict(&inform->cro_inform));
    GALAHAD_DICT_SET_NEW(py_inform, "rpd_inform",
                         rpd_make_inform_dict(&inform->rpd_inform));

    return py_inform;
}

//  *-*-*-*-*-*-*-*-*-*-   CQP_INITIALIZE    -*-*-*-*-*-*-*-*-*-*

static PyObject* py_cqp_initialize(PyObject *self){

    // Call cqp_initialize
    cqp_initialize(&data, &control, &status);

    // Record that CQP has been initialised
    init_called = true;

    // Return options Python dictionary
    PyObject *py_options = cqp_make_options_dict(&control);
    return Py_BuildValue("N", py_options);
}

//  *-*-*-*-*-*-*-*-*-*-*-*-   CQP_LOAD    -*-*-*-*-*-*-*-*-*-*-*-*

static PyObject* py_cqp_load(PyObject *self, PyObject *args, PyObject *keywds){
    PyArrayObject *py_H_row, *py_H_col, *py_H_ptr;
    PyArrayObject *tmp_H_row = NULL, *tmp_H_col = NULL, *tmp_H_ptr = NULL;
    PyArrayObject *py_A_row, *py_A_col, *py_A_ptr;
    PyArrayObject *tmp_A_row = NULL, *tmp_A_col = NULL, *tmp_A_ptr = NULL;
    PyObject *py_options = NULL;
    const ipc_ *H_row = NULL, *H_col = NULL, *H_ptr = NULL;
    const ipc_ *A_row = NULL, *A_col = NULL, *A_ptr = NULL;
    const char *A_type, *H_type;
    int n, m, A_ne, H_ne;

    // Check that package has been initialised
    if(!check_init(init_called))
        return NULL;

    // Parse positional and keyword arguments
    static char *kwlist[] = {"n","m",
                             "H_type","H_ne","H_row","H_col","H_ptr",
                             "A_type","A_ne","A_row","A_col","A_ptr",
                             "options",NULL};

    if(!PyArg_ParseTupleAndKeywords(args, keywds, "iisiOOOsiOOO|O",
                                    kwlist, &n, &m,
                                    &H_type, &H_ne, &py_H_row,
                                    &py_H_col, &py_H_ptr,
                                    &A_type, &A_ne, &py_A_row,
                                    &py_A_col, &py_A_ptr,
                                    &py_options))
        return NULL;

    // Check that array inputs are of correct type, size, and shape

    if(!(
        check_array_int("H_row", py_H_row, H_ne) &&
        check_array_int("H_col", py_H_col, H_ne) &&
        check_array_int("H_ptr", py_H_ptr, n+1)
        ))
        return NULL;
    if(!(
        check_array_int("A_row", py_A_row, A_ne) &&
        check_array_int("A_col", py_A_col, A_ne) &&
        check_array_int("A_ptr", py_A_ptr,
                        (is_sparse_by_columns(A_type) ? n : m)+1)
        ))
        return NULL;

    // Convert NumPy integer H_row array to ipc_
    if((PyObject *) py_H_row != Py_None){
       tmp_H_row = (PyArrayObject *) PyArray_FROM_OTF((PyObject *) py_H_row, NPY_IPC, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST);
       if(tmp_H_row == NULL) goto conversion_error;
       H_row = (const ipc_ *) PyArray_DATA(tmp_H_row);
    }

    // Convert NumPy integer H_col array to ipc_
    if((PyObject *) py_H_col != Py_None){
       tmp_H_col = (PyArrayObject *) PyArray_FROM_OTF((PyObject *) py_H_col, NPY_IPC, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST);
       if(tmp_H_col == NULL) goto conversion_error;
       H_col = (const ipc_ *) PyArray_DATA(tmp_H_col);
    }

    // Convert NumPy integer H_ptr array to ipc_
    if((PyObject *) py_H_ptr != Py_None){
       tmp_H_ptr = (PyArrayObject *) PyArray_FROM_OTF((PyObject *) py_H_ptr, NPY_IPC, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST);
       if(tmp_H_ptr == NULL) goto conversion_error;
       H_ptr = (const ipc_ *) PyArray_DATA(tmp_H_ptr);
    }

    // Convert NumPy integer A_row array to ipc_
    if((PyObject *) py_A_row != Py_None){
       tmp_A_row = (PyArrayObject *) PyArray_FROM_OTF((PyObject *) py_A_row, NPY_IPC, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST);
       if(tmp_A_row == NULL) goto conversion_error;
       A_row = (const ipc_ *) PyArray_DATA(tmp_A_row);
    }

    // Convert NumPy integer A_col array to ipc_
    if((PyObject *) py_A_col != Py_None){
       tmp_A_col = (PyArrayObject *) PyArray_FROM_OTF((PyObject *) py_A_col, NPY_IPC, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST);
       if(tmp_A_col == NULL) goto conversion_error;
       A_col = (const ipc_ *) PyArray_DATA(tmp_A_col);
    }

    // Convert NumPy integer A_ptr array to ipc_
    if((PyObject *) py_A_ptr != Py_None){
       tmp_A_ptr = (PyArrayObject *) PyArray_FROM_OTF((PyObject *) py_A_ptr, NPY_IPC, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST);
       if(tmp_A_ptr == NULL) goto conversion_error;
       A_ptr = (const ipc_ *) PyArray_DATA(tmp_A_ptr);
    }

    // Reset control options
    cqp_reset_control(&control, &data, &status);

    // Update CQP control options
    if(!cqp_update_control(&control, py_options))
        return NULL;

    // Call cqp_import
    cqp_import(&control, &data, &status, n, m,
               H_type, H_ne, H_row, H_col, H_ptr,
               A_type, A_ne, A_row, A_col, A_ptr);

    // Cleanup refcounts
    Py_XDECREF(tmp_H_row);
    Py_XDECREF(tmp_H_col);
    Py_XDECREF(tmp_H_ptr);
    Py_XDECREF(tmp_A_row);
    Py_XDECREF(tmp_A_col);
    Py_XDECREF(tmp_A_ptr);

    // Raise any status errors
    if(!check_error_codes(status))
        return NULL;

    // Return None boilerplate
    Py_INCREF(Py_None);
    return Py_None;

    // Handle errors on array conversion
    conversion_error:
        Py_XDECREF(tmp_H_row);
        Py_XDECREF(tmp_H_col);
        Py_XDECREF(tmp_H_ptr);
        Py_XDECREF(tmp_A_row);
        Py_XDECREF(tmp_A_col);
        Py_XDECREF(tmp_A_ptr);
        return NULL;
}

//  *-*-*-*-*-*-*-*-*-*-   CQP_SOLVE_QP   -*-*-*-*-*-*-*-*

static PyObject* py_cqp_solve_qp(PyObject *self, PyObject *args, PyObject *keywds){
    PyArrayObject *py_g, *py_H_val, *py_A_val;
    PyArrayObject *py_c_l, *py_c_u, *py_x_l, *py_x_u;
    PyArrayObject *py_x, *py_y, *py_z;
    double *g, *H_val = NULL, *A_val, *c_l, *c_u, *x_l, *x_u, *x, *y, *z;
    int n, m, H_ne, A_ne;
    double f;

    // Check that package has been initialised
    if(!check_init(init_called))
        return NULL;

    // Parse positional arguments
    static char *kwlist[] = {"n", "m", "f", "g", "H_ne", "H_val", "A_ne", "A_val",
                             "c_l", "c_u", "x_l", "x_u", "x", "y", "z", NULL};

    if(!PyArg_ParseTupleAndKeywords(args, keywds, "iidOiOiOOOOOOOO", kwlist,
                                    &n, &m, &f, &py_g,
                                    &H_ne, &py_H_val, &A_ne, &py_A_val,
                                    &py_c_l, &py_c_u, &py_x_l, &py_x_u,
                                    &py_x, &py_y, &py_z))
        return NULL;

    // Check that array inputs are of correct type, size, and shape
    if(!check_array_double("g", py_g, n))
        return NULL;
    // H_val may be None if there are no Hessian values to give (H_ne = 0),
    // as for the 'identity', 'zero' and 'none' storage schemes
    if(H_ne > 0 || (PyObject *) py_H_val != Py_None){
        if(!check_array_double("H_val", py_H_val, H_ne))
            return NULL;
        H_val = (double *) PyArray_DATA(py_H_val);
    }
    if(!check_array_double("A_val", py_A_val, A_ne))
        return NULL;
    if(!check_array_double("c_l", py_c_l, m))
        return NULL;
    if(!check_array_double("c_u", py_c_u, m))
        return NULL;
    if(!check_array_double("x_l", py_x_l, n))
        return NULL;
    if(!check_array_double("x_u", py_x_u, n))
        return NULL;
    if(!check_array_double("x", py_x, n))
        return NULL;
    if(!check_array_double("y", py_y, m))
        return NULL;
    if(!check_array_double("z", py_z, n))
        return NULL;

    // Get array data pointer
    g = (double *) PyArray_DATA(py_g);
    A_val = (double *) PyArray_DATA(py_A_val);
    c_l = (double *) PyArray_DATA(py_c_l);
    c_u = (double *) PyArray_DATA(py_c_u);
    x_l = (double *) PyArray_DATA(py_x_l);
    x_u = (double *) PyArray_DATA(py_x_u);
    x = (double *) PyArray_DATA(py_x);
    y = (double *) PyArray_DATA(py_y);
    z = (double *) PyArray_DATA(py_z);

    // Create NumPy output arrays
    npy_intp ndim[] = {n}; // size of x_stat
    npy_intp mdim[] = {m}; // size of c and c_ztar
    PyArrayObject *py_c =
      (PyArrayObject *) PyArray_SimpleNew(1, mdim, NPY_DOUBLE);
    double *c = (double *) PyArray_DATA(py_c);
    PyArrayObject *py_x_stat =
      (PyArrayObject *) PyArray_ZEROS(1, ndim, NPY_INT, 0);
    int *x_stat = (int *) PyArray_DATA(py_x_stat);
    PyArrayObject *py_c_stat =
      (PyArrayObject *) PyArray_ZEROS(1, mdim, NPY_INT, 0);
    int *c_stat = (int *) PyArray_DATA(py_c_stat);

    // Call cqp_solve_direct
    status = 1; // set status to 1 on entry
    cqp_solve_qp(&data, &status, n, m, H_ne, H_val, g, f, A_ne, A_val,
                 c_l, c_u, x_l, x_u, x, c, y, z, x_stat, c_stat);
    // for( int i = 0; i < n; i++) printf("x %f\n", x[i]);
    // for( int i = 0; i < m; i++) printf("c %f\n", c[i]);
    // for( int i = 0; i < n; i++) printf("x_stat %i\n", x_stat[i]);
    // for( int i = 0; i < m; i++) printf("c_stat %i\n", c_stat[i]);

    // Propagate any errors with the callback function
    if(PyErr_Occurred())
        return NULL;

    // Raise any status errors
    if(!check_error_codes(status))
        return NULL;

    // Return x, c, y, z, x_stat and c_stat
    return Py_BuildValue("ONOONN", py_x, py_c, py_y, py_z, py_x_stat, py_c_stat);
}
//  *-*-*-*-*-*-*-*-*-*-   CQP_SOLVE_SLDQP   -*-*-*-*-*-*-*-*

static PyObject* py_cqp_solve_sldqp(PyObject *self, PyObject *args, PyObject *keywds){
    PyArrayObject *py_g, *py_w, *py_x0, *py_A_val;
    PyArrayObject *py_c_l, *py_c_u, *py_x_l, *py_x_u;
    PyArrayObject *py_x, *py_y, *py_z;
    double *g, *w, *x0, *A_val, *c_l, *c_u, *x_l, *x_u, *x, *y, *z;
    int n, m, A_ne;
    double f;

    // Check that package has been initialised
    if(!check_init(init_called))
        return NULL;

    // Parse positional arguments
    static char *kwlist[] = {"n", "m", "f", "g", "w", "x0", "A_ne", "A_val",
                             "c_l", "c_u", "x_l", "x_u", "x", "y", "z", NULL};
    if(!PyArg_ParseTupleAndKeywords(args, keywds, "iidOOOiOOOOOOOO", kwlist,
                                    &n, &m, &f, &py_g,
                                    &py_w, &py_x0, &A_ne, &py_A_val,
                                    &py_c_l, &py_c_u, &py_x_l, &py_x_u,
                                    &py_x, &py_y, &py_z))
        return NULL;

    // Check that array inputs are of correct type, size, and shape
    if(!check_array_double("g", py_g, n))
        return NULL;
    if(!check_array_double("w", py_w, n))
        return NULL;
    if(!check_array_double("x0", py_x0, n))
        return NULL;
    if(!check_array_double("A_val", py_A_val, A_ne))
        return NULL;
    if(!check_array_double("c_l", py_c_l, m))
        return NULL;
    if(!check_array_double("c_u", py_c_u, m))
        return NULL;
    if(!check_array_double("x_l", py_x_l, n))
        return NULL;
    if(!check_array_double("x_u", py_x_u, n))
        return NULL;
    if(!check_array_double("x", py_x, n))
        return NULL;
    if(!check_array_double("y", py_y, m))
        return NULL;
    if(!check_array_double("z", py_z, n))
        return NULL;

    // Get array data pointer
    g = (double *) PyArray_DATA(py_g);
    w = (double *) PyArray_DATA(py_w);
    x0 = (double *) PyArray_DATA(py_x0);
    A_val = (double *) PyArray_DATA(py_A_val);
    c_l = (double *) PyArray_DATA(py_c_l);
    c_u = (double *) PyArray_DATA(py_c_u);
    x_l = (double *) PyArray_DATA(py_x_l);
    x_u = (double *) PyArray_DATA(py_x_u);
    x = (double *) PyArray_DATA(py_x);
    y = (double *) PyArray_DATA(py_y);
    z = (double *) PyArray_DATA(py_z);

    // Create NumPy output arrays
    npy_intp ndim[] = {n}; // size of x_stat
    npy_intp mdim[] = {m}; // size of c and c_ztar
    PyArrayObject *py_c =
      (PyArrayObject *) PyArray_SimpleNew(1, mdim, NPY_DOUBLE);
    double *c = (double *) PyArray_DATA(py_c);
    PyArrayObject *py_x_stat =
      (PyArrayObject *) PyArray_ZEROS(1, ndim, NPY_INT, 0);
    int *x_stat = (int *) PyArray_DATA(py_x_stat);
    PyArrayObject *py_c_stat =
      (PyArrayObject *) PyArray_ZEROS(1, mdim, NPY_INT, 0);
    int *c_stat = (int *) PyArray_DATA(py_c_stat);

    // Call cqp_solve_direct
    status = 1; // set status to 1 on entry
    cqp_solve_sldqp(&data, &status, n, m, w, x0, g, f, A_ne, A_val,
                    c_l, c_u, x_l, x_u, x, c, y, z, x_stat, c_stat);

    // for( int i = 0; i < n; i++) printf("x %f\n", x[i]);
    // for( int i = 0; i < m; i++) printf("c %f\n", c[i]);
    // for( int i = 0; i < n; i++) printf("x_stat %i\n", x_stat[i]);
    // for( int i = 0; i < m; i++) printf("c_stat %i\n", c_stat[i]);

    // Propagate any errors with the callback function
    if(PyErr_Occurred())
        return NULL;

    // Raise any status errors
    if(!check_error_codes(status))
        return NULL;

    // Return x, c, y, z, x_stat and c_stat
    return Py_BuildValue("ONOONN", py_x, py_c, py_y, py_z, py_x_stat, py_c_stat);
}

//  *-*-*-*-*-*-*-*-*-*-   CQP_INFORMATION   -*-*-*-*-*-*-*-*

static PyObject* py_cqp_information(PyObject *self){

    // Check that package has been initialised
    if(!check_init(init_called))
        return NULL;

    // Call cqp_information
    cqp_information(&data, &inform, &status);

    // Return status and inform Python dictionary
    PyObject *py_inform = cqp_make_inform_dict(&inform);
    return Py_BuildValue("N", py_inform);
}

//  *-*-*-*-*-*-*-*-*-*-   CQP_TERMINATE   -*-*-*-*-*-*-*-*-*-*

static PyObject* py_cqp_terminate(PyObject *self){

    // Check that package has been initialised
    if(!check_init(init_called))
        return NULL;

    // Call cqp_terminate
    cqp_terminate(&data, &control, &inform);

    // require future calls start with cqp_initialize
    init_called = false;

    // Return None boilerplate
    Py_INCREF(Py_None);
    return Py_None;
}

//  *-*-*-*-*-*-*-*-*-*-   INITIALIZE CQP PYTHON MODULE    -*-*-*-*-*-*-*-*-*-*

/* cqp python module method table */
static PyMethodDef cqp_module_methods[] = {
    {"initialize", (PyCFunction) py_cqp_initialize, METH_NOARGS, NULL},
    {"load", (PyCFunction) py_cqp_load, METH_VARARGS | METH_KEYWORDS, NULL},
    {"solve_qp", (PyCFunction) py_cqp_solve_qp, METH_VARARGS | METH_KEYWORDS, NULL},
    {"solve_sldqp", (PyCFunction) py_cqp_solve_sldqp, METH_VARARGS | METH_KEYWORDS, NULL},
    {"information", (PyCFunction) py_cqp_information, METH_NOARGS, NULL},
    {"terminate", (PyCFunction) py_cqp_terminate, METH_NOARGS, NULL},
    {NULL, NULL, 0, NULL}  /* Sentinel */
};

/* cqp python module documentation */

PyDoc_STRVAR(cqp_module_doc,

"The cqp package uses a primal-dual interior-point method to solve the \n"
"convex quadratic programming problem to minimize the quadratic objective\n"
"q(x) = 1/2 x^T H x + g^T x + f,\n"
"or the shifted least-distance objective\n"
"1/2 sum_{j=1}^n w_j^2 ( x_j - x_j^0 )^2,\n"
"subject to the general linear constraints\n"
"c_i^l  <=  a_i^Tx  <= c_i^u, i = 1, ... , m\n"
"and the simple bound constraints\n"
"x_j^l  <=  x_j  <= x_j^u, j = 1, ... , n,\n"
"where the n by n symmetric, positive-semi-definite matrix\n"
"H, the vectors g, w, x^0,   a_i, c^l, c^u, x^l,\n"
"x^u and the scalar f are given.\n"
"Any of the constraint bounds c_i^l, c_i^u,\n"
"x_j^l and x_j^u may be infinite.\n"
"Full advantage is taken of any zero coefficients in the matrix H\n"
"or the matrix A of vectors a_i.\n"
"\n"
"See $GALAHAD/html/Python/cqp.html for argument lists, call order\n"
"and other details.\n"
"\n"
);

/* cqp python module definition */
static struct PyModuleDef module = {
   PyModuleDef_HEAD_INIT,
   "cqp",               /* name of module */
   cqp_module_doc,      /* module documentation, may be NULL */
   -1,                  /* size of per-interpreter state of the module,or -1
                           if the module keeps state in global variables */
   cqp_module_methods   /* module methods */
};

/* Python module initialization */
PyMODINIT_FUNC PyInit_cqp(void) { // must be same as module name above
    import_array();  // for NumPy arrays
    return PyModule_Create(&module);
}
