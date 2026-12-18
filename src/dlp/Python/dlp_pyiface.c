//* \file dlp_pyiface.c */

/*
 * THIS VERSION: GALAHAD 5.6 - 2026-12-18 AT 14:43 GMT.
 *
 *-*-*-*-*-*-*-*-*-  GALAHAD_DLP PYTHON INTERFACE  *-*-*-*-*-*-*-*-*-*-
 *
 *  Copyright reserved, Gould/Orban/Toint, for GALAHAD productions
 *  Principal author: Jaroslav Fowkes & Nick Gould
 *
 *  History -
 *   originally released GALAHAD Version 5.6. December 18th 2026
 *
 *  For full documentation, see
 *   http://galahad.rl.ac.uk/galahad-www/specs.html
 */

#include "galahad_python.h"
#include "galahad_dlp.h"

/* DLP uses the DQP control and inform types, so reuse the DQP functions */
bool dqp_update_control(struct dqp_control_type *control,
                        PyObject *py_options);
PyObject* dqp_make_options_dict(const struct dqp_control_type *control);
PyObject* dqp_make_inform_dict(const struct dqp_inform_type *inform);

/* Module global variables */
static void *data;                       // private internal data
static struct dqp_control_type control;  // control struct
static struct dqp_inform_type inform;    // inform struct
static bool init_called = false;         // record if initialise was called
static int status = 0;                   // exit status


//  *-*-*-*-*-*-*-*-*-*-   DLP_INITIALIZE    -*-*-*-*-*-*-*-*-*-*

static PyObject* py_dlp_initialize(PyObject *self){

    // Call dlp_initialize
    dlp_initialize(&data, &control, &status);

    // Record that DLP has been initialised
    init_called = true;

    // Return options Python dictionary
    PyObject *py_options = dqp_make_options_dict(&control);
    return Py_BuildValue("N", py_options);
}

//  *-*-*-*-*-*-*-*-*-*-*-*-   DLP_LOAD    -*-*-*-*-*-*-*-*-*-*-*-*

static PyObject* py_dlp_load(PyObject *self, PyObject *args, PyObject *keywds){
    PyArrayObject *py_A_row, *py_A_col, *py_A_ptr;
    PyArrayObject *tmp_A_row = NULL, *tmp_A_col = NULL, *tmp_A_ptr = NULL;
    PyObject *py_options = NULL;
    const ipc_ *A_row = NULL, *A_col = NULL, *A_ptr = NULL;
    const char *A_type;
    int n, m, A_ne;

    // Check that package has been initialised
    if(!check_init(init_called))
        return NULL;

    // Parse positional and keyword arguments
    static char *kwlist[] = {"n","m","A_type","A_ne","A_row","A_col","A_ptr",
                             "options",NULL};

    if(!PyArg_ParseTupleAndKeywords(args, keywds, "iisiOOO|O",
                                    kwlist, &n, &m,
                                    &A_type, &A_ne, &py_A_row,
                                    &py_A_col, &py_A_ptr,
                                    &py_options))
        return NULL;

    // Check that array inputs are of correct type, size, and shape
    if(!(
        check_array_int("A_row", py_A_row, A_ne) &&
        check_array_int("A_col", py_A_col, A_ne) &&
        check_array_int("A_ptr", py_A_ptr,
                        (is_sparse_by_columns(A_type) ? n : m)+1)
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
    dlp_reset_control(&control, &data, &status);

    // Update DLP control options
    if(!dqp_update_control(&control, py_options))
        return NULL;

    // Call dlp_import
    dlp_import(&control, &data, &status, n, m,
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

//  *-*-*-*-*-*-*-*-*-*-   DLP_SOLVE_LP   -*-*-*-*-*-*-*-*

static PyObject* py_dlp_solve_lp(PyObject *self, PyObject *args, PyObject *keywds){
    PyArrayObject *py_g, *py_A_val;
    PyArrayObject *py_c_l, *py_c_u, *py_x_l, *py_x_u;
    PyArrayObject *py_x, *py_y, *py_z;
    double *g, *A_val, *c_l, *c_u, *x_l, *x_u, *x, *y, *z;
    int n, m, A_ne;
    double f;

    // Check that package has been initialised
    if(!check_init(init_called))
        return NULL;

    // Parse positional arguments
    static char *kwlist[] = {"n", "m", "f", "g", "A_ne", "A_val",
                             "c_l", "c_u", "x_l", "x_u", "x", "y", "z", NULL};
    if(!PyArg_ParseTupleAndKeywords(args, keywds, "iidOiOOOOOOOO", kwlist, &n, &m, &f, &py_g,
                                    &A_ne, &py_A_val, &py_c_l, &py_c_u, &py_x_l, &py_x_u,
                                    &py_x, &py_y, &py_z))
        return NULL;

    // Check that array inputs are of correct type, size, and shape
    if(!check_array_double("g", py_g, n))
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

    // Call dlp_solve_direct
    status = 1; // set status to 1 on entry
    dlp_solve_lp(&data, &status, n, m, g, f, A_ne, A_val,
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

//  *-*-*-*-*-*-*-*-*-*-   DLP_INFORMATION   -*-*-*-*-*-*-*-*

static PyObject* py_dlp_information(PyObject *self){

    // Check that package has been initialised
    if(!check_init(init_called))
        return NULL;

    // Call dlp_information
    dlp_information(&data, &inform, &status);

    // Return status and inform Python dictionary
    PyObject *py_inform = dqp_make_inform_dict(&inform);
    return Py_BuildValue("N", py_inform);
}

//  *-*-*-*-*-*-*-*-*-*-   DLP_TERMINATE   -*-*-*-*-*-*-*-*-*-*

static PyObject* py_dlp_terminate(PyObject *self){

    // Check that package has been initialised
    if(!check_init(init_called))
        return NULL;

    // Call dlp_terminate
    dlp_terminate(&data, &control, &inform);

    // require future calls start with dlp_initialize
    init_called = false;

    // Return None boilerplate
    Py_INCREF(Py_None);
    return Py_None;
}

//  *-*-*-*-*-*-*-*-*-*-   INITIALIZE DLP PYTHON MODULE    -*-*-*-*-*-*-*-*-*-*

/* dlp python module method table */
static PyMethodDef dlp_module_methods[] = {
    {"initialize", (PyCFunction) py_dlp_initialize, METH_NOARGS, NULL},
    {"load", (PyCFunction) py_dlp_load, METH_VARARGS | METH_KEYWORDS, NULL},
    {"solve_lp", (PyCFunction) py_dlp_solve_lp, METH_VARARGS | METH_KEYWORDS, NULL},
    {"information", (PyCFunction) py_dlp_information, METH_NOARGS, NULL},
    {"terminate", (PyCFunction) py_dlp_terminate, METH_NOARGS, NULL},
    {NULL, NULL, 0, NULL}  /* Sentinel */
};

/* dlp python module documentation */

PyDoc_STRVAR(dlp_module_doc,

"The dlp package uses a dual gradient-projection method to solve the \n"
"linear programming problem to minimize the linear objective\n"
"l(x) =  g^T x + f\n"
"subject to the general linear constraints\n"
"c_i^l  <=  a_i^Tx  <= c_i^u, i = 1, ... , m\n"
"and the simple bound constraints\n"
"x_j^l  <=  x_j  <= x_j^u, j = 1, ... , n,\n"
"where the vectors g, a_i, c^l, c^u, x^l, x^u and the scalar f are given.\n"
"Any of the constraint bounds c_i^l, c_i^u,\n"
"x_j^l and x_j^u may be infinite.\n"
"Full advantage is taken of any zero coefficients in the \n"
"matrix A of vectors a_i.\n"
"\n"
"The options and inform dictionaries are those for the package dqp.\n"
"\n"
"See $GALAHAD/html/Python/dlp.html for argument lists, call order\n"
"and other details.\n"
"\n"
);

/* dlp python module definition */
static struct PyModuleDef module = {
   PyModuleDef_HEAD_INIT,
   "dlp",               /* name of module */
   dlp_module_doc,      /* module documentation, may be NULL */
   -1,                  /* size of per-interpreter state of the module,or -1
                           if the module keeps state in global variables */
   dlp_module_methods   /* module methods */
};

/* Python module initialization */
PyMODINIT_FUNC PyInit_dlp(void) { // must be same as module name above
    import_array();  // for NumPy arrays
    return PyModule_Create(&module);
}
