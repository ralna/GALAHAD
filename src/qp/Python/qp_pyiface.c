//* \file qp_pyiface.c */

/*
 * THIS VERSION: GALAHAD 5.6 - 2026-12-21 AT 16:08 GMT.
 *
 *-*-*-*-*-*-*-*-*-*-  GALAHAD_QP PYTHON INTERFACE  *-*-*-*-*-*-*-*-*-*-*-
 *
 *  Copyright reserved, Gould/Orban/Toint, for GALAHAD productions
 *  Principal author: Jaroslav Fowkes & Nick Gould
 *
 *  History -
 *   originally released GALAHAD Version 5.6. December 17th 2026
 *
 *  For full documentation, see
 *   http://galahad.rl.ac.uk/galahad-www/specs.html
 */

#include "galahad_python.h"
#include "galahad_qp.h"

/* Nested PRESOLVE, QPA, QPB, CQP and DQP control and inform prototypes */
bool presolve_update_control(struct presolve_control_type *control,
                            PyObject *py_options);
PyObject* presolve_make_options_dict(const struct presolve_control_type *control);
PyObject* presolve_make_inform_dict(const struct presolve_inform_type *inform);
bool qpa_update_control(struct qpa_control_type *control,
                       PyObject *py_options);
PyObject* qpa_make_options_dict(const struct qpa_control_type *control);
PyObject* qpa_make_inform_dict(const struct qpa_inform_type *inform);
bool qpb_update_control(struct qpb_control_type *control,
                       PyObject *py_options);
PyObject* qpb_make_options_dict(const struct qpb_control_type *control);
PyObject* qpb_make_inform_dict(const struct qpb_inform_type *inform);
bool cqp_update_control(struct cqp_control_type *control,
                       PyObject *py_options);
PyObject* cqp_make_options_dict(const struct cqp_control_type *control);
PyObject* cqp_make_inform_dict(const struct cqp_inform_type *inform);
bool dqp_update_control(struct dqp_control_type *control,
                       PyObject *py_options);
PyObject* dqp_make_options_dict(const struct dqp_control_type *control);
PyObject* dqp_make_inform_dict(const struct dqp_inform_type *inform);

/* Module global variables */
static void *data;                       // private internal data
static struct qp_control_type control;   // control struct
static struct qp_inform_type inform;     // inform struct
static bool init_called = false;         // record if initialise was called
static int status = 0;                   // exit status

//  *-*-*-*-*-*-*-*-*-*-   UPDATE CONTROL    -*-*-*-*-*-*-*-*-*-*

/* Update the control options: use C defaults but update any passed via Python*/
// NB not static as it may be used for nested control within other Python
// interfaces
bool qp_update_control(struct qp_control_type *control,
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
        if(strcmp(key_name, "scale") == 0){
            if(!parse_int_option(value, "scale",
                                  &control->scale))
                return false;
            continue;
        }
        if(strcmp(key_name, "sif_file_device") == 0){
            if(!parse_int_option(value, "sif_file_device",
                                  &control->sif_file_device))
                return false;
            continue;
        }
        if(strcmp(key_name, "infinity") == 0){
            if(!parse_double_option(value, "infinity",
                                  &control->infinity))
                return false;
            continue;
        }
        if(strcmp(key_name, "presolve") == 0){
            if(!parse_bool_option(value, "presolve",
                                  &control->presolve))
                return false;
            continue;
        }
        if(strcmp(key_name, "convex") == 0){
            if(!parse_bool_option(value, "convex",
                                  &control->convex))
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
        if(strcmp(key_name, "sif_file_name") == 0){
            if(!parse_char_option(value, "sif_file_name",
                                  control->sif_file_name,
                                  sizeof(control->sif_file_name)))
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
        if(strcmp(key_name, "presolve_options") == 0){
            if(!presolve_update_control(&control->presolve_control, value))
                return false;
            continue;
        }
        if(strcmp(key_name, "qpa_options") == 0){
            if(!qpa_update_control(&control->qpa_control, value))
                return false;
            continue;
        }
        if(strcmp(key_name, "qpb_options") == 0){
            if(!qpb_update_control(&control->qpb_control, value))
                return false;
            continue;
        }
        if(strcmp(key_name, "cqp_options") == 0){
            if(!cqp_update_control(&control->cqp_control, value))
                return false;
            continue;
        }
        if(strcmp(key_name, "dqp_options") == 0){
            if(!dqp_update_control(&control->dqp_control, value))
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
// NB not static as it may be used for nested control within other Python
// interfaces
PyObject* qp_make_options_dict(const struct qp_control_type *control){
    PyObject *py_options = PyDict_New();

    PyDict_SetItemString(py_options, "error",
                         PyLong_FromLong(control->error));
    PyDict_SetItemString(py_options, "out",
                         PyLong_FromLong(control->out));
    PyDict_SetItemString(py_options, "print_level",
                         PyLong_FromLong(control->print_level));
    PyDict_SetItemString(py_options, "scale",
                         PyLong_FromLong(control->scale));
    PyDict_SetItemString(py_options, "sif_file_device",
                         PyLong_FromLong(control->sif_file_device));
    PyDict_SetItemString(py_options, "infinity",
                         PyFloat_FromDouble(control->infinity));
    PyDict_SetItemString(py_options, "presolve",
                         PyBool_FromLong(control->presolve));
    PyDict_SetItemString(py_options, "convex",
                         PyBool_FromLong(control->convex));
    PyDict_SetItemString(py_options, "space_critical",
                         PyBool_FromLong(control->space_critical));
    PyDict_SetItemString(py_options, "deallocate_error_fatal",
                         PyBool_FromLong(control->deallocate_error_fatal));
    PyDict_SetItemString(py_options, "generate_sif_file",
                         PyBool_FromLong(control->generate_sif_file));
    PyDict_SetItemString(py_options, "sif_file_name",
                         PyUnicode_FromString(control->sif_file_name));
    PyDict_SetItemString(py_options, "prefix",
                         PyUnicode_FromString(control->prefix));
    PyDict_SetItemString(py_options, "presolve_options",
                         presolve_make_options_dict(&control->presolve_control));
    PyDict_SetItemString(py_options, "qpa_options",
                         qpa_make_options_dict(&control->qpa_control));
    PyDict_SetItemString(py_options, "qpb_options",
                         qpb_make_options_dict(&control->qpb_control));
    PyDict_SetItemString(py_options, "cqp_options",
                         cqp_make_options_dict(&control->cqp_control));
    PyDict_SetItemString(py_options, "dqp_options",
                         dqp_make_options_dict(&control->dqp_control));

    return py_options;
}

//  *-*-*-*-*-*-*-*-*-*-   MAKE TIME    -*-*-*-*-*-*-*-*-*-*

/* Take the time struct from C and turn it into a python dictionary */
static PyObject* qp_make_time_dict(const struct qp_time_type *time){
    PyObject *py_time = PyDict_New();

    // Set float/double time entries

    PyDict_SetItemString(py_time, "total",
                         PyFloat_FromDouble(time->total));
    PyDict_SetItemString(py_time, "presolve",
                         PyFloat_FromDouble(time->presolve));
    PyDict_SetItemString(py_time, "scale",
                         PyFloat_FromDouble(time->scale));
    PyDict_SetItemString(py_time, "solve",
                         PyFloat_FromDouble(time->solve));
    PyDict_SetItemString(py_time, "clock_total",
                         PyFloat_FromDouble(time->clock_total));
    PyDict_SetItemString(py_time, "clock_presolve",
                         PyFloat_FromDouble(time->clock_presolve));
    PyDict_SetItemString(py_time, "clock_scale",
                         PyFloat_FromDouble(time->clock_scale));
    PyDict_SetItemString(py_time, "clock_solve",
                         PyFloat_FromDouble(time->clock_solve));

    return py_time;
}

//  *-*-*-*-*-*-*-*-*-*-   MAKE INFORM    -*-*-*-*-*-*-*-*-*-*

/* Take the inform struct from C and turn it into a python dictionary */
// NB not static as it may be used for nested informs within other Python
// interfaces
PyObject* qp_make_inform_dict(const struct qp_inform_type *inform){
    PyObject *py_inform = PyDict_New();

    PyDict_SetItemString(py_inform, "status",
                         PyLong_FromLong(inform->status));
    PyDict_SetItemString(py_inform, "alloc_status",
                         PyLong_FromLong(inform->alloc_status));
    PyDict_SetItemString(py_inform, "bad_alloc",
                         PyUnicode_FromString(inform->bad_alloc));
    PyDict_SetItemString(py_inform, "obj",
                         PyFloat_FromDouble(inform->obj));
    PyDict_SetItemString(py_inform, "primal_infeasibility",
                         PyFloat_FromDouble(inform->primal_infeasibility));
    PyDict_SetItemString(py_inform, "dual_infeasibility",
                         PyFloat_FromDouble(inform->dual_infeasibility));
    PyDict_SetItemString(py_inform, "complementary_slackness",
                         PyFloat_FromDouble(inform->complementary_slackness));
    PyDict_SetItemString(py_inform, "iter",
                         PyLong_FromLong(inform->iter));

    // Set time nested dictionary
    PyDict_SetItemString(py_inform, "time",
                         qp_make_time_dict(&inform->time));

    // Set dictionaries from subservient packages
    PyDict_SetItemString(py_inform, "presolve_inform",
                         presolve_make_inform_dict(&inform->presolve_inform));
    PyDict_SetItemString(py_inform, "qpa_inform",
                         qpa_make_inform_dict(&inform->qpa_inform));
    PyDict_SetItemString(py_inform, "qpb_inform",
                         qpb_make_inform_dict(&inform->qpb_inform));
    PyDict_SetItemString(py_inform, "cqp_inform",
                         cqp_make_inform_dict(&inform->cqp_inform));
    PyDict_SetItemString(py_inform, "dqp_inform",
                         dqp_make_inform_dict(&inform->dqp_inform));

    return py_inform;
}

//  *-*-*-*-*-*-*-*-*-*-   QP_INITIALIZE    -*-*-*-*-*-*-*-*-*-*

static PyObject* py_qp_initialize(PyObject *self, PyObject *args,
                                  PyObject *keywds){
    const char *solver = "default";

    // Parse the optional solver name
    static char *kwlist[] = {"solver", NULL};
    if(!PyArg_ParseTupleAndKeywords(args, keywds, "|s", kwlist, &solver))
        return NULL;

    // Call qp_initialize
    qp_initialize(solver, &data, &control, &status);

    // The only possible error is that the solver is unknown
    if(status != 0){
        qp_terminate(&data, &control, &inform);
        PyErr_Format(PyExc_ValueError,
          "unknown solver '%s'\n", solver);
        return NULL;
    }

    // Record that QP has been initialised
    init_called = true;

    // Return options Python dictionary
    PyObject *py_options = qp_make_options_dict(&control);
    return Py_BuildValue("N", py_options);
}

//  *-*-*-*-*-*-*-*-*-*-*-*-   QP_LOAD    -*-*-*-*-*-*-*-*-*-*-*-*

static PyObject* py_qp_load(PyObject *self, PyObject *args, PyObject *keywds){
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
    qp_reset_control(&control, &data, &status);

    // Update QP control options
    if(!qp_update_control(&control, py_options))
        return NULL;

    // Call qp_import
    qp_import(&control, &data, &status, n, m,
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


//  *-*-*-*-*-*-*-*-*-*-   QP_SOLVE_QP   -*-*-*-*-*-*-*-*

static PyObject* py_qp_solve_qp(PyObject *self, PyObject *args, PyObject *keywds){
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

    // Call qp_solve_qp
    status = 1; // set status to 1 on entry
    qp_solve_qp(&data, &status, n, m, H_ne, H_val, g, f, A_ne, A_val,
                 c_l, c_u, x_l, x_u, x, c, y, z, x_stat, c_stat);

    // Propagate any errors with the callback function
    if(PyErr_Occurred())
        return NULL;

    // Raise any status errors
    if(!check_error_codes(status))
        return NULL;

    // Return x, c, y, z, x_stat and c_stat
    return Py_BuildValue("ONOONN", py_x, py_c, py_y, py_z, py_x_stat, py_c_stat);
}

//  *-*-*-*-*-*-*-*-*-*-   QP_INFORMATION   -*-*-*-*-*-*-*-*

static PyObject* py_qp_information(PyObject *self){

    // Check that package has been initialised
    if(!check_init(init_called))
        return NULL;

    // Call qp_information
    qp_information(&data, &inform, &status);

    // Return status and inform Python dictionary
    PyObject *py_inform = qp_make_inform_dict(&inform);
    return Py_BuildValue("N", py_inform);
}

//  *-*-*-*-*-*-*-*-*-*-   QP_TERMINATE   -*-*-*-*-*-*-*-*-*-*

static PyObject* py_qp_terminate(PyObject *self){

    // Check that package has been initialised
    if(!check_init(init_called))
        return NULL;

    // Call qp_terminate
    qp_terminate(&data, &control, &inform);

    // require future calls start with qp_initialize
    init_called = false;

    // Return None boilerplate
    Py_INCREF(Py_None);
    return Py_None;
}

//  *-*-*-*-*-*-*-*-*-*-   INITIALIZE QP PYTHON MODULE    -*-*-*-*-*-*-*-*-*-*

/* qp python module method table */
static PyMethodDef qp_module_methods[] = {
    {"initialize", (PyCFunction) py_qp_initialize, METH_VARARGS | METH_KEYWORDS, NULL},
    {"load", (PyCFunction) py_qp_load, METH_VARARGS | METH_KEYWORDS, NULL},
    {"solve_qp", (PyCFunction) py_qp_solve_qp, METH_VARARGS | METH_KEYWORDS, NULL},
    {"information", (PyCFunction) py_qp_information, METH_NOARGS, NULL},
    {"terminate", (PyCFunction) py_qp_terminate, METH_NOARGS, NULL},
    {NULL, NULL, 0, NULL}  /* Sentinel */
};

/* qp python module documentation */

PyDoc_STRVAR(qp_module_doc,

"The qp package provides a common interface to a variety of solvers for\n"
"the quadratic programming problem of minimizing the quadratic objective\n"
"function\n"
"q(x) = 1/2 x^T H x + g^T x + f,\n"
"subject to the general linear constraints\n"
"c_i^l  <=  a_i^Tx  <= c_i^u, i = 1, ... , m\n"
"and the simple bound constraints\n"
"x_j^l  <=  x_j  <= x_j^u, j = 1, ... , n,\n"
"where the n by n symmetric matrix H, the vectors g, a_i, c^l, c^u, x^l,\n"
"x^u and the scalar f are given. Any of the constraint bounds c_i^l,\n"
"c_i^u, x_j^l and x_j^u may be infinite. H need not be positive\n"
"semi-definite, in which case a local minimizer is sought. The solver is\n"
"chosen when qp.initialize is called: \"default\" uses CQP if the problem\n"
"is known to be convex, and QPB otherwise; the GALAHAD packages \"qpa\",\n"
"\"qpb\", \"qpc\", \"cqp\", \"dqp\" and \"cdqp\", and external packages such\n"
"as \"highs\", \"clp\", \"piqp\" or \"clarabel\" if they are available, may\n"
"also be chosen.\n"
"\n"
"See $GALAHAD/html/Python/qp.html for argument lists, call order\n"
"and other details.\n"
"\n"
);

/* qp python module definition */
static struct PyModuleDef module = {
   PyModuleDef_HEAD_INIT,
   "qp",                /* name of module */
   qp_module_doc,       /* module documentation, may be NULL */
   -1,                  /* size of per-interpreter state of the module,or -1
                           if the module keeps state in global variables */
   qp_module_methods    /* module methods */
};

/* Python module initialization */
PyMODINIT_FUNC PyInit_qp(void) { // must be same as module name above
    import_array();  // for NumPy arrays
    return PyModule_Create(&module);
}
