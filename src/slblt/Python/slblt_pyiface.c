//* \file slblt_pyiface.c */

/*
 * THIS VERSION: GALAHAD 5.6 - 2027-01-01 AT 12:57 GMT.
 *
 *-*-*-*-*-*-*-*-*-  GALAHAD_SLBLT PYTHON INTERFACE  *-*-*-*-*-*-*-*-*-*-
 *
 *  Copyright reserved, Gould/Orban/Toint, for GALAHAD productions
 *  Principal author: Jaroslav Fowkes & Nick Gould
 *
 *  History -
 *   originally released GALAHAD Version 5.6. December 12th 2026
 *
 *  For full documentation, see
 *   http://galahad.rl.ac.uk/galahad-www/specs.html
 */

#include "galahad_python.h"
#include "galahad_slblt.h"

/* Nested NODEND control and inform prototypes */
bool nodend_update_control(struct nodend_control_type *control,
                           PyObject *py_options);
PyObject* nodend_make_options_dict(const struct nodend_control_type *control);
PyObject* nodend_make_inform_dict(const struct nodend_inform_type *inform);

/* Module global variables */
static void *data;                         // private internal data
static struct slblt_control_type control;  // control struct
static struct slblt_inform_type inform;    // inform struct
static bool init_called = false;           // record if initialise was called
static int status = 0;                     // exit status

//  *-*-*-*-*-*-*-*-*-*-   UPDATE CONTROL    -*-*-*-*-*-*-*-*-*-*

/* Update the control options: use C defaults but update any passed via Python*/
// NB not static as it may be used for nested control by other packages
bool slblt_update_control(struct slblt_control_type *control,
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
        if(strcmp(key_name, "print_level") == 0){
            if(!parse_int_option(value, "print_level",
                                  &control->print_level))
                return false;
            continue;
        }
        if(strcmp(key_name, "out") == 0){
            if(!parse_int_option(value, "out",
                                  &control->out))
                return false;
            continue;
        }
        if(strcmp(key_name, "error") == 0){
            if(!parse_int_option(value, "error",
                                  &control->error))
                return false;
            continue;
        }
        if(strcmp(key_name, "warning") == 0){
            if(!parse_int_option(value, "warning",
                                  &control->warning))
                return false;
            continue;
        }
        if(strcmp(key_name, "ordering") == 0){
            if(!parse_int_option(value, "ordering",
                                  &control->ordering))
                return false;
            continue;
        }
        if(strcmp(key_name, "nemin") == 0){
            if(!parse_int_option(value, "nemin",
                                  &control->nemin))
                return false;
            continue;
        }
        if(strcmp(key_name, "ignore_numa") == 0){
            if(!parse_bool_option(value, "ignore_numa",
                                  &control->ignore_numa))
                return false;
            continue;
        }
        if(strcmp(key_name, "max_load_inbalance") == 0){
            double max_load_inbalance;
            if(!parse_double_option(value, "max_load_inbalance",
                                  &max_load_inbalance))
                return false;
            control->max_load_inbalance = (float) max_load_inbalance;
            continue;
        }
        if(strcmp(key_name, "scaling") == 0){
            if(!parse_int_option(value, "scaling",
                                  &control->scaling))
                return false;
            continue;
        }
        if(strcmp(key_name, "small_subtree_threshold") == 0){
            if(!parse_int64_t_option(value, "small_subtree_threshold",
                                  &control->small_subtree_threshold))
                return false;
            continue;
        }
        if(strcmp(key_name, "block_size") == 0){
            if(!parse_int_option(value, "block_size",
                                  &control->block_size))
                return false;
            continue;
        }
        if(strcmp(key_name, "action") == 0){
            if(!parse_bool_option(value, "action",
                                  &control->action))
                return false;
            continue;
        }
        if(strcmp(key_name, "posdef") == 0){
            if(!parse_bool_option(value, "posdef",
                                  &control->posdef))
                return false;
            continue;
        }
        if(strcmp(key_name, "pivot_method") == 0){
            if(!parse_int_option(value, "pivot_method",
                                  &control->pivot_method))
                return false;
            continue;
        }
        if(strcmp(key_name, "panel_width") == 0){
            if(!parse_int_option(value, "panel_width",
                                  &control->panel_width))
                return false;
            continue;
        }
        if(strcmp(key_name, "memory_release_threshold") == 0){
            if(!parse_int64_t_option(value, "memory_release_threshold",
                                  &control->memory_release_threshold))
                return false;
            continue;
        }
        if(strcmp(key_name, "blas_threads") == 0){
            if(!parse_int_option(value, "blas_threads",
                                  &control->blas_threads))
                return false;
            continue;
        }
        if(strcmp(key_name, "absolute_pivot_tolerance") == 0){
            if(!parse_double_option(value, "absolute_pivot_tolerance",
                                  &control->absolute_pivot_tolerance))
                return false;
            continue;
        }
        if(strcmp(key_name, "relative_pivot_tolerance") == 0){
            if(!parse_double_option(value, "relative_pivot_tolerance",
                                  &control->relative_pivot_tolerance))
                return false;
            continue;
        }
        if(strcmp(key_name, "multiplier") == 0){
            if(!parse_double_option(value, "multiplier",
                                  &control->multiplier))
                return false;
            continue;
        }
        if(strcmp(key_name, "min_loadbalance") == 0){
            double min_loadbalance;
            if(!parse_double_option(value, "min_loadbalance",
                                  &min_loadbalance))
                return false;
            control->min_loadbalance = (float) min_loadbalance;
            continue;
        }
        if(strcmp(key_name, "failed_pivot_method") == 0){
            if(!parse_int_option(value, "failed_pivot_method",
                                  &control->failed_pivot_method))
                return false;
            continue;
        }
        if(strcmp(key_name, "nodend_options") == 0){
            if(!nodend_update_control(&control->nodend_control, value))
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
// NB not static as it may be used for nested options by other packages
PyObject* slblt_make_options_dict(const struct slblt_control_type *control){
    PyObject *py_options = PyDict_New();

    GALAHAD_DICT_SET_NEW(py_options, "print_level",
                         PyLong_FromLong(control->print_level));
    GALAHAD_DICT_SET_NEW(py_options, "out",
                         PyLong_FromLong(control->out));
    GALAHAD_DICT_SET_NEW(py_options, "error",
                         PyLong_FromLong(control->error));
    GALAHAD_DICT_SET_NEW(py_options, "warning",
                         PyLong_FromLong(control->warning));
    GALAHAD_DICT_SET_NEW(py_options, "ordering",
                         PyLong_FromLong(control->ordering));
    GALAHAD_DICT_SET_NEW(py_options, "nemin",
                         PyLong_FromLong(control->nemin));
    GALAHAD_DICT_SET_NEW(py_options, "ignore_numa",
                         PyBool_FromLong(control->ignore_numa));
    GALAHAD_DICT_SET_NEW(py_options, "max_load_inbalance",
                         PyFloat_FromDouble(control->max_load_inbalance));
    GALAHAD_DICT_SET_NEW(py_options, "scaling",
                         PyLong_FromLong(control->scaling));
    GALAHAD_DICT_SET_NEW(py_options, "small_subtree_threshold",
                         PyLong_FromLongLong(control->small_subtree_threshold));
    GALAHAD_DICT_SET_NEW(py_options, "block_size",
                         PyLong_FromLong(control->block_size));
    GALAHAD_DICT_SET_NEW(py_options, "action",
                         PyBool_FromLong(control->action));
    GALAHAD_DICT_SET_NEW(py_options, "posdef",
                         PyBool_FromLong(control->posdef));
    GALAHAD_DICT_SET_NEW(py_options, "pivot_method",
                         PyLong_FromLong(control->pivot_method));
    GALAHAD_DICT_SET_NEW(py_options, "panel_width",
                         PyLong_FromLong(control->panel_width));
    GALAHAD_DICT_SET_NEW(py_options, "memory_release_threshold",
                         PyLong_FromLongLong(control->memory_release_threshold));
    GALAHAD_DICT_SET_NEW(py_options, "blas_threads",
                         PyLong_FromLong(control->blas_threads));
    GALAHAD_DICT_SET_NEW(py_options, "absolute_pivot_tolerance",
                         PyFloat_FromDouble(control->absolute_pivot_tolerance));
    GALAHAD_DICT_SET_NEW(py_options, "relative_pivot_tolerance",
                         PyFloat_FromDouble(control->relative_pivot_tolerance));
    GALAHAD_DICT_SET_NEW(py_options, "multiplier",
                         PyFloat_FromDouble(control->multiplier));
    GALAHAD_DICT_SET_NEW(py_options, "min_loadbalance",
                         PyFloat_FromDouble(control->min_loadbalance));
    GALAHAD_DICT_SET_NEW(py_options, "failed_pivot_method",
                         PyLong_FromLong(control->failed_pivot_method));
    GALAHAD_DICT_SET_NEW(py_options, "nodend_options",
                         nodend_make_options_dict(&control->nodend_control));
    return py_options;
}

//  *-*-*-*-*-*-*-*-*-*-   MAKE INFORM    -*-*-*-*-*-*-*-*-*-*

/* Take the inform struct from C and turn it into a python dictionary */
// NB not static as it may be used for nested inform by other packages
PyObject* slblt_make_inform_dict(const struct slblt_inform_type *inform){
    PyObject *py_inform = PyDict_New();

    GALAHAD_DICT_SET_NEW(py_inform, "status",
                         PyLong_FromLong(inform->status));
    GALAHAD_DICT_SET_NEW(py_inform, "matrix_dup",
                         PyLong_FromLong(inform->matrix_dup));
    GALAHAD_DICT_SET_NEW(py_inform, "matrix_missing_diag",
                         PyLong_FromLong(inform->matrix_missing_diag));
    GALAHAD_DICT_SET_NEW(py_inform, "matrix_outrange",
                         PyLong_FromLong(inform->matrix_outrange));
    GALAHAD_DICT_SET_NEW(py_inform, "matrix_rank",
                         PyLong_FromLong(inform->matrix_rank));
    GALAHAD_DICT_SET_NEW(py_inform, "maxdepth",
                         PyLong_FromLong(inform->maxdepth));
    GALAHAD_DICT_SET_NEW(py_inform, "maxfront",
                         PyLong_FromLong(inform->maxfront));
    GALAHAD_DICT_SET_NEW(py_inform, "maxsupernode",
                         PyLong_FromLong(inform->maxsupernode));
    GALAHAD_DICT_SET_NEW(py_inform, "num_delay",
                         PyLong_FromLong(inform->num_delay));
    GALAHAD_DICT_SET_NEW(py_inform, "num_factor",
                         PyLong_FromLongLong(inform->num_factor));
    GALAHAD_DICT_SET_NEW(py_inform, "num_flops",
                         PyLong_FromLongLong(inform->num_flops));
    GALAHAD_DICT_SET_NEW(py_inform, "num_neg",
                         PyLong_FromLong(inform->num_neg));
    GALAHAD_DICT_SET_NEW(py_inform, "num_sup",
                         PyLong_FromLong(inform->num_sup));
    GALAHAD_DICT_SET_NEW(py_inform, "num_two",
                         PyLong_FromLong(inform->num_two));
    GALAHAD_DICT_SET_NEW(py_inform, "alloc_status",
                         PyLong_FromLong(inform->alloc_status));
    GALAHAD_DICT_SET_NEW(py_inform, "bad_alloc",
                         PyUnicode_FromString(inform->bad_alloc));
    GALAHAD_DICT_SET_NEW(py_inform, "nodend_inform",
                         nodend_make_inform_dict(&inform->nodend_inform));
    GALAHAD_DICT_SET_NEW(py_inform, "not_first_pass",
                         PyLong_FromLong(inform->not_first_pass));
    GALAHAD_DICT_SET_NEW(py_inform, "not_second_pass",
                         PyLong_FromLong(inform->not_second_pass));
    GALAHAD_DICT_SET_NEW(py_inform, "nparts",
                         PyLong_FromLong(inform->nparts));
    GALAHAD_DICT_SET_NEW(py_inform, "flops",
                         PyLong_FromLongLong(inform->flops));
    return py_inform;
}

//  *-*-*-*-*-*-*-*-*-*-   SLBLT_INITIALIZE    -*-*-*-*-*-*-*-*-*-*

static PyObject* py_slblt_initialize(PyObject *self){

    // Call slblt_initialize
    slblt_initialize(&data, &control, &status);

    // Record that SLBLT has been initialised
    init_called = true;

    // Return options Python dictionary
    PyObject *py_options = slblt_make_options_dict(&control);
    return Py_BuildValue("N", py_options);
}

//  *-*-*-*-*-*-*-*-*-*-*-*-   SLBLT_ANALYSE_MATRIX    -*-*-*-*-*-*-*-*-*-*-*-*

static PyObject* py_slblt_analyse_matrix(PyObject *self, PyObject *args, PyObject *keywds){
    PyArrayObject *py_A_row, *py_A_col, *py_A_ptr;
    PyArrayObject *tmp_A_row = NULL, *tmp_A_col = NULL, *tmp_A_ptr = NULL;
    PyObject *py_options = NULL;
    const ipc_ *A_row = NULL, *A_col = NULL, *A_ptr = NULL;
    const char *A_type;
    int n, A_ne;

    // Check that package has been initialised
    if(!check_init(init_called))
        return NULL;

    // Parse positional and keyword arguments
    static char *kwlist[] = {"n","A_type","A_ne","A_row","A_col","A_ptr",
                             "options",NULL};

    if(!PyArg_ParseTupleAndKeywords(args, keywds, "isiOOO|O", kwlist,
                                    &n, &A_type, &A_ne, &py_A_row,
                                    &py_A_col, &py_A_ptr, &py_options))
        return NULL;

    // Check that array inputs are of correct type, size, and shape
    if(!(
        check_array_int("A_row", py_A_row, A_ne) &&
        check_array_int("A_col", py_A_col, A_ne) &&
        check_array_int("A_ptr", py_A_ptr, n+1)
        ))
        return NULL;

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
    slblt_reset_control(&control, &data, &status);

    // Update SLBLT control options
    if(!slblt_update_control(&control, py_options))
        return NULL;

    // Call slblt_analyse_matrix
    slblt_analyse_matrix(&control, &data, &status, n,
                       A_type, A_ne, A_row, A_col, A_ptr);

    // Cleanup refcounts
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
        Py_XDECREF(tmp_A_row);
        Py_XDECREF(tmp_A_col);
        Py_XDECREF(tmp_A_ptr);
        return NULL;
}

//  *-*-*-*-*-*-*-*-*-*-*-*-   SLBLT_FACTORIZE_MATRIX    -*-*-*-*-*-*-*-*-*-*-*-*

static PyObject* py_slblt_factorize_matrix(PyObject *self, PyObject *args, PyObject *keywds){
    PyArrayObject *py_A_val;
    double *A_val = NULL;
    int A_ne;

    // Check that package has been initialised
    if(!check_init(init_called))
        return NULL;

    // Parse positional and keyword arguments
    static char *kwlist[] = {"A_ne","A_val",NULL};

    if(!PyArg_ParseTupleAndKeywords(args, keywds, "iO",
                                    kwlist, &A_ne, &py_A_val))
        return NULL;

    // Check that array inputs are of correct type, size, and shape
    // (A_val may be None when A_ne = 0)
    if(A_ne > 0 || (PyObject *) py_A_val != Py_None){
        if(!check_array_double("A_val", py_A_val, A_ne))
            return NULL;
        A_val = (double *) PyArray_DATA(py_A_val);
    }

    // Call slblt_factorize_matrix
    slblt_factorize_matrix(&data, &status, A_ne, A_val);

    // Raise any status errors
    if(!check_error_codes(status))
        return NULL;

    // Return None boilerplate
    Py_INCREF(Py_None);
    return Py_None;
}

//  *-*-*-*-*-*-*-*-*-*-   SLBLT_SOLVE_SYSTEM  -*-*-*-*-*-*-*-*

static PyObject* py_slblt_solve_system(PyObject *self, PyObject *args, PyObject *keywds){
    PyArrayObject *py_sol;
    double *sol;
    int n;

    // Check that package has been initialised
    if(!check_init(init_called))
        return NULL;

    // Parse positional arguments
    static char *kwlist[] = {"n", "b", NULL};
    if(!PyArg_ParseTupleAndKeywords(args, keywds, "iO", kwlist, &n, &py_sol))
        return NULL;

    // Check that array inputs are of correct type, size, and shape
    if(!check_array_double("b", py_sol, n))
        return NULL;

    // Get array data pointers
    sol = (double *) PyArray_DATA(py_sol);

    // Call slblt_solve_direct
    slblt_solve_system(&data, &status, n, sol);
    // for( int i = 0; i < n; i++) printf("x %f\n", sol[i]);

    // Propagate any errors with the callback function
    if(PyErr_Occurred())
        return NULL;

    // Raise any status errors
    if(!check_error_codes(status))
        return NULL;

    // Return x (b overwritten)
    return Py_BuildValue("O", py_sol);
}

//  *-*-*-*-*-*-*-*-*-*-   SLBLT_PARTIAL_SOLVE_SYSTEM  -*-*-*-*-*-*-*-*

static PyObject* py_slblt_partial_solve_system(PyObject *self, PyObject *args, PyObject *keywds){
    PyArrayObject *py_b;
    const char *part;
    double *sol;
    int n;

    // Check that package has been initialised
    if(!check_init(init_called))
        return NULL;

    // Parse positional arguments
    static char *kwlist[] = {"part", "n", "b", NULL};
    if(!PyArg_ParseTupleAndKeywords(args, keywds, "siO", kwlist, &part, &n, &py_b))
        return NULL;

    // Check that array inputs are of correct type, size, and shape
    if(!check_array_double("b", py_b, n))
        return NULL;

    // Get array data pointer
    sol = (double *) PyArray_DATA(py_b);

    // Call slblt_solve_direct
    slblt_partial_solve_system(part, &data, &status, n, sol);
    // for( int i = 0; i < n; i++) printf("x %f\n", x[i]);

    // Propagate any errors with the callback function
    if(PyErr_Occurred())
        return NULL;

    // Raise any status errors
    if(!check_error_codes(status))
        return NULL;

    // Return x (b overwritten)
    return Py_BuildValue("O", py_b);
}

//  *-*-*-*-*-*-*-*-*-*-   SLBLT_INFORMATION   -*-*-*-*-*-*-*-*

static PyObject* py_slblt_information(PyObject *self){

    // Check that package has been initialised
    if(!check_init(init_called))
        return NULL;

    // Call slblt_information
    slblt_information(&data, &inform, &status);

    // Return status and inform Python dictionary
    PyObject *py_inform = slblt_make_inform_dict(&inform);
    return Py_BuildValue("N", py_inform);
}

//  *-*-*-*-*-*-*-*-*-*-   SLBLT_TERMINATE   -*-*-*-*-*-*-*-*-*-*

static PyObject* py_slblt_terminate(PyObject *self){

    // Check that package has been initialised
    if(!check_init(init_called))
        return NULL;

    // Call slblt_terminate
    slblt_terminate(&data, &control, &inform);

    // Record that SLBLT must be reinitialised if called again
    init_called = false;

    // Return None boilerplate
    Py_INCREF(Py_None);
    return Py_None;
}

//  *-*-*-*-*-*-*-*-*-*-   INITIALIZE SLBLT PYTHON MODULE    -*-*-*-*-*-*-*-*-*-*

/* slblt python module method table */
static PyMethodDef slblt_module_methods[] = {
    {"initialize", (PyCFunction) py_slblt_initialize, METH_NOARGS, NULL},
    {"analyse_matrix", (PyCFunction) py_slblt_analyse_matrix,
      METH_VARARGS | METH_KEYWORDS, NULL},
    {"factorize_matrix", (PyCFunction) py_slblt_factorize_matrix,
      METH_VARARGS | METH_KEYWORDS, NULL},
    {"solve_system", (PyCFunction) py_slblt_solve_system,
      METH_VARARGS | METH_KEYWORDS, NULL},
    {"partial_solve_system", (PyCFunction) py_slblt_partial_solve_system,
      METH_VARARGS | METH_KEYWORDS, NULL},
    {"information", (PyCFunction) py_slblt_information, METH_NOARGS, NULL},
    {"terminate", (PyCFunction) py_slblt_terminate, METH_NOARGS, NULL},
    {NULL, NULL, 0, NULL}  /* Sentinel */
};

/* slblt python module documentation */

PyDoc_STRVAR(slblt_module_doc,

"The slblt package solves dense or sparse symmetric systems of linear \n"
"equations using a multifrontal variant of Gaussian elimination. \n"
"Given a sparse symmetric matrix A = {a_ij}_nxn, and an n-vector b, \n"
"this function solves the system Ax=b. The matrix A need not be definite.\n"
"A Cholesky factorization A = P L L^T P^T is computed if A is known to be\n"
"positive definite (options['posdef'] = True), and an indefinite\n"
"factorization A = P L B L^T P^T, with B block diagonal with 1x1 and 2x2\n"
"blocks, otherwise. OpenMP is used to exploit parallelism.\n"
"\n"
"See $GALAHAD/html/Python/slblt.html for argument lists, call order\n"
"and other details.\n"
"\n"
);

/* slblt python module definition */
static struct PyModuleDef module = {
   PyModuleDef_HEAD_INIT,
   "slblt",               /* name of module */
   slblt_module_doc,      /* module documentation, may be NULL */
   -1,                    /* size of per-interpreter state of the module,or -1
                             if the module keeps state in global variables */
   slblt_module_methods   /* module methods */
};

/* Python module initialization */
PyMODINIT_FUNC PyInit_slblt(void) { // must be same as module name above
    import_array();  // for NumPy arrays
    return PyModule_Create(&module);
}
