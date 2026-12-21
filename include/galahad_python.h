// This version 2026-12-21 at 09:43 GMT

#define NPY_NO_DEPRECATED_API NPY_1_20_API_VERSION

// include guard
#ifndef GALAHAD_PYTHON_H
#define GALAHAD_PYTHON_H

// Fix POSIX macro collision
#ifdef _POSIX_C_SOURCE
#undef _POSIX_C_SOURCE
#endif
#ifdef _XOPEN_SOURCE
#undef _XOPEN_SOURCE
#endif

// Python and NumPy C APIs
#include <Python.h>
#include <numpy/arrayobject.h>

// GALAHAD C types
#include "galahad_precision.h"

#include <stdbool.h>
#include <ctype.h>


/*
 * Set integer type for conversion from NumPy
 */
static const int NPY_IPC = (sizeof(ipc_) == 8) ? NPY_INT64 : NPY_INT32;


/*
 * The dictionary builders own the new reference returned by each expression.
 * PyDict_SetItemString keeps its own reference. Release ours even if insertion
 * fails, and return NULL with the original exception on any failure.
 *
 * Use only in builders that return the dictionary and own no other resources.
 * Pass a new reference as expr. The arguments are evaluated at most once.
 */
#define GALAHAD_DICT_SET_NEW(dict, key, expr) do {                         \
    PyObject *const galahad_dict_ = (dict);                                \
    if (galahad_dict_ == NULL) return NULL;                                \
    PyObject *const galahad_value_ = (expr);                               \
    if (galahad_value_ == NULL ||                                          \
        PyDict_SetItemString(galahad_dict_, (key), galahad_value_) < 0) {  \
        Py_XDECREF(galahad_value_);                                        \
        Py_DECREF(galahad_dict_);                                          \
        return NULL;                                                       \
    }                                                                      \
    Py_DECREF(galahad_value_);                                             \
} while (0)


/*
 * Check and handle general status error codes
 *
 * Warnings return true so the caller returns its results. If Python treats
 * warnings as errors (e.g. python -W error), PyErr_WarnEx raises instead,
 * so return false and let the caller return NULL.
 */
static inline bool check_error_codes(int status){
    switch(status){
        case -1: // NB this is a RutimeError as opposed to a warning
            PyErr_SetString(PyExc_RuntimeError,
            "an allocation error occurred. A message indicating the offending"
            " array is written on unit options['error'], and the returned allocation"
            " status and a string containing the name of the offending array"
            " are held in inform['alloc_status'] and inform['bad_alloc'] respectively."
            );
            return false; // errors return false
        case -2: // NB this is a RutimeError as opposed to a warning
            PyErr_SetString(PyExc_RuntimeError,
            "a deallocation error occurred. A message indicating the offending"
            " array is written on unit options['error'] and the returned allocation"
            " status and a string containing the name of the offending array"
            " are held in inform['alloc_status'] and inform['bad_alloc'] respectively."
            );
            return false; // errors return false
        case -3: // NB this is a ValueError as n or H_type have the wrong values
            PyErr_SetString(PyExc_ValueError,
            "the restriction n > 0 or requirement that H_type contains"
            " its relevant string 'dense', 'coordinate', 'sparse_by_rows',"
            " 'diagonal', 'scaled_identity', 'identity', 'zero' or 'absent'"
            " has been violated."
            );
            return false; // errors return false
        case -4:
            if(PyErr_WarnEx(PyExc_RuntimeWarning,
            "the problem bounds are infeasible, that is, one or more lower"
            " bounds exceed the corresponding upper bounds."
            ,2) < 0) // raise in module
                return false; // warnings are errors (e.g. python -W error)
            return true; // warnings return true
        case -5:
            if(PyErr_WarnEx(PyExc_RuntimeWarning,
            "the problem appears to be (locally) infeasible."
            ,2) < 0) // raise in module
                return false; // warnings are errors (e.g. python -W error)
            return true; // warnings return true
        case -6:
            if(PyErr_WarnEx(PyExc_RuntimeWarning,
            "the problem appears to be (locally) dual infeasible."
            ,2) < 0) // raise in module
                return false; // warnings are errors (e.g. python -W error)
            return true; // warnings return true
        case -7:
            if(PyErr_WarnEx(PyExc_RuntimeWarning,
            "the objective function appears to be unbounded from below."
            ,2) < 0) // raise in module
                return false; // warnings are errors (e.g. python -W error)
            return true; // warnings return true
        case -8:
            if(PyErr_WarnEx(PyExc_RuntimeWarning,
            "the feasible region has no analytic center."
            ,2) < 0) // raise in module
                return false; // warnings are errors (e.g. python -W error)
            return true; // warnings return true
        case -9:
            if(PyErr_WarnEx(PyExc_RuntimeWarning,
            "the analysis phase of the factorization failed; the return status"
            " from the factorization package is given in inform['factor_status']."
            ,2) < 0) // raise in module
                return false; // warnings are errors (e.g. python -W error)
            return true; // warnings return true
        case -10:
            if(PyErr_WarnEx(PyExc_RuntimeWarning,
            "the factorization failed; the return status from the factorization"
            " package is given in inform['factor_status']."
            ,2) < 0) // raise in module
                return false; // warnings are errors (e.g. python -W error)
            return true; // warnings return true
        case -11:
            if(PyErr_WarnEx(PyExc_RuntimeWarning,
            "the solution of a set of linear equations using factors from the "
            "factorization package failed; the return status from the "
            "factorization package is given in inform['factor_status']."
            ,2) < 0) // raise in module
                return false; // warnings are errors (e.g. python -W error)
            return true; // warnings return true

        case -12:
            if(PyErr_WarnEx(PyExc_RuntimeWarning,
            "the analysis phase of the unsymmetric factorization failed;"
            " the return status from the factorization package is given"
            " in inform['factor_status']."
            ,2) < 0) // raise in module
                return false; // warnings are errors (e.g. python -W error)
            return true; // warnings return true
        case -13:
            if(PyErr_WarnEx(PyExc_RuntimeWarning,
            "the unsymmetric factorization failed; the return status from the "
            "factorization package is given in inform['factor_status']."
            ,2) < 0) // raise in module
                return false; // warnings are errors (e.g. python -W error)
            return true; // warnings return true
        case -14:
            if(PyErr_WarnEx(PyExc_RuntimeWarning,
            "the solution of a set of linear equations using factors from the "
            "unsymmetric factorization package failed; the return status from "
            "the factorization package is given in inform['factor_status']."
            ,2) < 0) // raise in module
                return false; // warnings are errors (e.g. python -W error)
            return true; // warnings return true
        case -15:
            if(PyErr_WarnEx(PyExc_RuntimeWarning,
            "the provided preconditioner is flawed"
            ,2) < 0) // raise in module
                return false; // warnings are errors (e.g. python -W error)
            return true; // warnings return true
        case -16:
            if(PyErr_WarnEx(PyExc_RuntimeWarning,
            "The problem is so ill-conditioned that further progress is impossible."
            ,2) < 0) // raise in module
                return false; // warnings are errors (e.g. python -W error)
            return true; // warnings return true
        case -17:
            if(PyErr_WarnEx(PyExc_RuntimeWarning,
            "the computed step is too small to make further progress"
            ,2) < 0) // raise in module
                return false; // warnings are errors (e.g. python -W error)
            return true; // warnings return true
        case -18:
            if(PyErr_WarnEx(PyExc_RuntimeWarning,
            "too many iterations have been performed. This may happen if"
            " options['maxit'] is too small, but may also be symptomatic of"
            " a badly scaled problem."
            ,2) < 0) // raise in module
                return false; // warnings are errors (e.g. python -W error)
            return true; // warnings return true
        case -19:
            if(PyErr_WarnEx(PyExc_RuntimeWarning,
            "the CPU time limit has been reached. This may happen if"
            " options['cpu_time_limit'] is too small, but may also be symptomatic of"
            " a badly scaled problem."
            ,2) < 0) // raise in module
                return false; // warnings are errors (e.g. python -W error)
            return true; // warnings return true
        case -20:
            if(PyErr_WarnEx(PyExc_RuntimeWarning,
            "the matrix or preconditioner has the wrong inertia."
            ,2) < 0) // raise in module
                return false; // warnings are errors (e.g. python -W error)
            return true; // warnings return true
        case -21:
            if(PyErr_WarnEx(PyExc_RuntimeWarning,
            "a file-handling error occurred"
            ,2) < 0) // raise in module
                return false; // warnings are errors (e.g. python -W error)
            return true; // warnings return true
        case -22:
            if(PyErr_WarnEx(PyExc_RuntimeWarning,
            "an input/output error occurred"
            ,2) < 0) // raise in module
                return false; // warnings are errors (e.g. python -W error)
            return true; // warnings return true
        case -23:
            if(PyErr_WarnEx(PyExc_RuntimeWarning,
            "there is a matrix entry in the upper triangle"
            ,2) < 0) // raise in module
                return false; // warnings are errors (e.g. python -W error)
            return true; // warnings return true
        case -24:
            if(PyErr_WarnEx(PyExc_RuntimeWarning,
            "an error occurred when sorting"
            ,2) < 0) // raise in module
                return false; // warnings are errors (e.g. python -W error)
            return true; // warnings return true
        case -25:
            if(PyErr_WarnEx(PyExc_RuntimeWarning,
            "error with input status"
            ,2) < 0) // raise in module
                return false; // warnings are errors (e.g. python -W error)
            return true; // warnings return true
        case -26:
            if(PyErr_WarnEx(PyExc_RuntimeWarning,
            "The requested solver is unavailable"
            ,2) < 0) // raise in module
                return false; // warnings are errors (e.g. python -W error)
            return true; // warnings return true
        case -27:
            if(PyErr_WarnEx(PyExc_RuntimeWarning,
            "the requested option has not yet been implemented"
            ,2) < 0) // raise in module
                return false; // warnings are errors (e.g. python -W error)
            return true; // warnings return true
        case -28:
            if(PyErr_WarnEx(PyExc_RuntimeWarning,
            "the QP solver failed: check the QP solver status"
            ,2) < 0) // raise in module
                return false; // warnings are errors (e.g. python -W error)
            return true; // warnings return true
        case -29:
            if(PyErr_WarnEx(PyExc_RuntimeWarning,
            "the requested option is unavailable"
            ,2) < 0) // raise in module
                return false; // warnings are errors (e.g. python -W error)
            return true; // warnings return true
        case -40:
            if(PyErr_WarnEx(PyExc_RuntimeWarning,
            "it is not possible to alter the diagonals"
            ,2) < 0) // raise in module
                return false; // warnings are errors (e.g. python -W error)
            return true; // warnings return true
        case -45:
            if(PyErr_WarnEx(PyExc_RuntimeWarning,
            "the requested preconditioner is not known"
            ,2) < 0) // raise in module
                return false; // warnings are errors (e.g. python -W error)
            return true; // warnings return true
        case -80:
            if(PyErr_WarnEx(PyExc_RuntimeWarning,
            "the HSL package MI28 returned an error (it may be unavailable)"
            ,2) < 0) // raise in module
                return false; // warnings are errors (e.g. python -W error)
            return true; // warnings return true
        case -58:
            if(PyErr_WarnEx(PyExc_RuntimeWarning,
            "the matrix is singular."
            ,2) < 0) // raise in module
                return false; // warnings are errors (e.g. python -W error)
            return true; // warnings return true
        case -59:
            PyErr_SetString(PyExc_ValueError,
            "the request does not match the type of factorization."
            );
            return false; // errors return false
        case -82:
            if(PyErr_WarnEx(PyExc_RuntimeWarning,
            "the user has forced termination of solver by removing the file"
            " named options['alive_file'] from unit options['alive_unit']."
            ,2) < 0) // raise in module
                return false; // warnings are errors (e.g. python -W error)
            return true; // warnings return true
        case -90: // NB this is a ValueError as a matrix type is not recognised
            PyErr_SetString(PyExc_ValueError,
            "an unknown matrix storage scheme has been specified."
            );
            return false; // errors return false
        default:
            return true; // no error
    }
}


/*
 * General helper functions
 */

/* Check that package has been initialised */
static inline bool check_init(bool init_called){
    if(!init_called){
        PyErr_SetString(PyExc_Exception, "package has not been initialised");
        return false;
    }
    return true;
}

/* Check that structure has been initialised */
static inline bool check_load(bool load_called){
    if(!load_called){
        PyErr_SetString(PyExc_Exception,
                        "matrix structure has not been initialised");
        return false;
    }
    return true;
}

/* Check that argument is callable */
static inline bool check_callable(PyObject *arg){
    if(!PyCallable_Check(arg)){
        PyErr_SetString(PyExc_TypeError, "parameter must be callable");
        return false;
    }
    return true;
}

/*
 * Check that NumPy ndarrays have the correct type, size, and shape
 */

/* Check that ndarray is 1D, double and of correct length */
static inline bool check_array_double(char *name, PyArrayObject *arr, int n){
    if(!(PyArray_Check(arr) && PyArray_ISFLOAT(arr) &&
         PyArray_TYPE(arr)==NPY_DOUBLE &&
         PyArray_NDIM(arr)==1 && PyArray_DIM(arr,0)==n)){
        PyErr_Format(PyExc_TypeError,
                     "%s must be a 1D float64 array of length %i", name, n);
        return false;
    }
    return true;
}

/* Check that ndarray is 2D, double and of correct length */
static inline bool check_2darray_double(char *name, PyArrayObject *arr,
                                        int m, int n){
    if(!(PyArray_Check(arr) && PyArray_ISFLOAT(arr) &&
         PyArray_TYPE(arr)==NPY_DOUBLE && PyArray_NDIM(arr)==2 &&
         PyArray_DIM(arr,0)==m && PyArray_DIM(arr,1)==n)){
        PyErr_Format(PyExc_TypeError,
                     "%s must be a 2D float64 array of size (%i,%i)",
                     name, m, n);
        return false;
    }
    return true;
}

/* Check that ndarray is 1D, int and of correct length */
static inline bool check_array_int(char *name, PyArrayObject *arr, int n){
    if((PyObject *) arr == Py_None) // allowed to be None
        return true;
    if(!(PyArray_Check(arr) && PyArray_ISINTEGER(arr) &&
         (PyArray_TYPE(arr)==NPY_LONG || PyArray_TYPE(arr)==NPY_INTP) &&
         PyArray_NDIM(arr)==1 && PyArray_DIM(arr,0)==n)){
        PyErr_Format(PyExc_TypeError,
                     "%s must be a 1D int64 array of length %i", name, n);
        return false;
    }
    return true;
}

/* Check whether a matrix storage type is sparse by columns, in any case */
static inline bool is_sparse_by_columns(const char *type){
    const char *target = "sparse_by_columns";
    if(type == NULL)
        return false;
    for(; *target != '\0'; type++, target++){
        if(tolower((unsigned char) *type) != *target)
            return false;
    }
    return *type == '\0';
}

/*
 * General parsing helper functions
 */

/* Parse double from Python value to C out */
static inline bool parse_double(char *name, PyObject *value, double *out){
    *out = PyFloat_AsDouble(value);
    if(*out == -1.0 && PyErr_Occurred()){
        PyErr_Format(PyExc_TypeError, "%s must be a float", name);
        return false;
    }
    return true;
}

/*
 * Python options dictionary to C control struct parsing helper functions
 */

/* Parse options dictionary key from Python key to C key_name */
static inline bool parse_options_key(PyObject *key, const char **key_name){
    *key_name = PyUnicode_AsUTF8AndSize(key, NULL);
    if(!*key_name){
        PyErr_SetString(PyExc_TypeError,
                        "the keys in the options dictionary must be strings");
        return false;
    }
    return true;
}

/* Parse int option from Python value to C out */
static inline bool parse_int_option(PyObject *value, char *option_name,
                                    int *out){
    *out = PyLong_AsLong(value);
    if(*out == -1 && PyErr_Occurred()){
        PyErr_Format(PyExc_TypeError,
                     "options['%s'] must be an integer", option_name);
        return false;
    }
    return true;
}

/* Parse int64_t option from Python value to C out */
static inline bool parse_int64_t_option(PyObject *value, char *option_name,
                                        int64_t *out){
    *out = PyLong_AsLong(value);
    if(*out == -1 && PyErr_Occurred()){
        PyErr_Format(PyExc_TypeError,
                     "options['%s'] must be an 64 bit integer", option_name);
        return false;
    }
    return true;
}

/* Parse double option from Python value to C out */
static inline bool parse_double_option(PyObject *value, char *option_name,
                                       double *out){
    *out = PyFloat_AsDouble(value);
    if(*out == -1.0 && PyErr_Occurred()){
        PyErr_Format(PyExc_TypeError,
                     "options['%s'] must be a float", option_name);
        return false;
    }
    return true;
}

/* Parse bool option from Python value to C out */
static inline bool parse_bool_option(PyObject *value, char *option_name,
                                     bool *out){
    if(!PyBool_Check(value)){
        PyErr_Format(PyExc_TypeError,
                     "options['%s'] must be a bool", option_name);
        return false;
    }
    int vint = PyObject_IsTrue(value);
    if(vint == 1){
	    *out = true;
	}else if(vint == 0){
	    *out = false;
	}else{ // returns -1 on error, should never reach this
        PyErr_Format(PyExc_TypeError,
                     "error parsing bool options['%s']", option_name);
        return false;
    }
    return true;
}

/* Parse char option from Python value to C out */
static inline bool parse_char_option(PyObject *value, char *option_name,
                                     char *out, size_t outsize){
    Py_ssize_t pylen; // excludes terminating null char
    const char* pystring = PyUnicode_AsUTF8AndSize(value, &pylen);
    if(!pystring){
        PyErr_Format(PyExc_TypeError,
                     "options['%s'] must be a string", option_name);
        return false;
    }else if(pylen+1 > outsize){ // outsize includes terminating null char
        PyErr_Format(PyExc_TypeError,
                     "options['%s'] too long, max size is %d characters",
                     option_name, outsize-1);
        return false;
    }
    strcpy(out, pystring);
    return true;
}

/* Parse int array from Python value to C out. The NumPy array, whose
   integers are usually 64-bit, is converted to an array of ipc_, which
   also allows for arrays that are not contiguous */
static inline bool parse_int_array_option(PyArrayObject *value,
                                          char *option_name, ipc_ *out,
                                          int outsize){
    if(!(PyArray_Check(value) && PyArray_ISINTEGER(value) &&
         PyArray_NDIM(value)==1 && PyArray_DIM(value,0)==outsize)){
           PyErr_Format(PyExc_TypeError,
              "%s must be a 1D int array of length %i", option_name, outsize);
        return false;
    }
    PyArrayObject *tmp = (PyArrayObject *) PyArray_FROM_OTF(
      (PyObject *) value, NPY_IPC, NPY_ARRAY_IN_ARRAY | NPY_ARRAY_FORCECAST);
    if(tmp == NULL) return false;
    const ipc_ *data = (const ipc_ *) PyArray_DATA(tmp);
    for(int i=0; i<outsize; i++) out[i] = data[i];
    Py_DECREF(tmp);
    return true;
}

/* Parse double array from Python value to C out (allowing for arrays that
   are not contiguous) */
static inline bool parse_double_array_option(PyArrayObject *value,
                                             char *option_name, double *out,
                                             int outsize){
    if(!(PyArray_Check(value) && PyArray_ISFLOAT(value) &&
         PyArray_TYPE(value)==NPY_DOUBLE &&
         PyArray_NDIM(value)==1 && PyArray_DIM(value,0)==outsize)){
           PyErr_Format(PyExc_TypeError,
             "%s must be a 1D double array of length %i", option_name, outsize);
        return false;
    }
    PyArrayObject *tmp = (PyArrayObject *) PyArray_FROM_OTF(
      (PyObject *) value, NPY_DOUBLE, NPY_ARRAY_IN_ARRAY);
    if(tmp == NULL) return false;
    const double *data = (const double *) PyArray_DATA(tmp);
    for(int i=0; i<outsize; i++) out[i] = data[i];
    Py_DECREF(tmp);
    return true;
}

// end include guard
#endif
