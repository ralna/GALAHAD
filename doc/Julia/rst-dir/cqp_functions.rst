callable functions
------------------

.. index:: pair: function; cqp_initialize
.. _doxid-galahad__cqp_8h_1a782387ad9cccc5f2e2da9df9016fb923:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

        function cqp_initialize(T, INT, data, control, status)

Set default control values and initialize private data

.. rubric:: Parameters:

.. list-table::
	:widths: 20 80

	*
		- data

		- holds private internal data

	*
		- control

		- is a structure containing control information (see :ref:`cqp_control_type <doxid-structcqp__control__type>`)

	*
		- status

		- is a scalar variable of type INT that gives the exit
		  status from the package. Possible values are
		  (currently):

		  * **0**
                    The import was successful.

.. index:: pair: function; cqp_read_specfile
.. _doxid-galahad__cqp_8h_1ade439e5e06c2852fcb089bb39a667a74:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

        function cqp_read_specfile(T, INT, control, specfile)

Read the content of a specification file, and assign values associated
with given keywords to the corresponding control parameters.
An in-depth discussion of specification files is 
:ref:`available<details-spec_file>`, and a detailed list of keywords 
with associated default values is provided in \$GALAHAD/src/cqp/CQP.template. 
See also Table 2.1 in the Fortran documentation provided in 
\$GALAHAD/doc/cqp.pdf for a list of how these keywords relate to the 
components of the control structure.

.. rubric:: Parameters:

.. list-table::
        :widths: 20 80

        *
                - control

                - is a structure containing control information (see :ref:`cqp_control_type <doxid-structcqp__control__type>`)

        *
                - specfile

                - is a one-dimensional array of type Vararg{Cchar} that must give the name of the specification file

.. index:: pair: function; cqp_import
.. _doxid-galahad__cqp_8h_1a6a2be17b6f871df80bbac93940b83af3:

.. ref-code-block:: julia
        :class: doxyrest-title-code-block

        function cqp_import(T, INT, control, data, status, n, m, H_type, H_ne, H_row, 
                            H_col, H_ptr, A_type, A_ne, A_row, A_col, A_ptr)

Import problem data into internal storage prior to solution.


.. rubric:: Parameters:

.. list-table::
        :widths: 20 80

        *
                - control

                - is a structure whose members provide control parameters for the remaining procedures (see :ref:`cqp_control_type <doxid-structcqp__control__type>`)

        *
                - data

                - holds private internal data

        *
                - status

                - is a scalar variable of type INT that gives the exit
                  status from the package. Possible values are:

                  * **0**
                    The import was successful

                  * **-1**
                    An allocation error occurred. A message indicating
                    the offending array is written on unit
                    control.error, and the returned allocation status
                    and a string containing the name of the offending
                    array are held in inform.alloc_status and
                    inform.bad_alloc respectively.

                  * **-2**
                    A deallocation error occurred. A message indicating
                    the offending array is written on unit control.error
                    and the returned allocation status and a string
                    containing the name of the offending array are held
                    in inform.alloc_status and inform.bad_alloc
                    respectively.

                  * **-79**
                    An optional array required by the chosen storage
                    scheme (for example H_ptr for 'sparse_by_rows') has
                    not been provided.

                  * **-90**
                    A storage type does not contain one of the relevant
                    strings 'dense', 'dense_by_rows',
                    'dense_by_columns', 'coordinate', 'sparse_by_rows',
                    'sparse_by_columns', 'diagonal', 'scaled_identity',
                    'identity', 'zero', 'none' or
                    'shifted_least_distance'.

        *
                - n

                - is a scalar variable of type INT that holds the number of variables.

        *
                - m

                - is a scalar variable of type INT that holds the number of general linear constraints.

        *
                - H_type

                - is a one-dimensional array of type Vararg{Cchar} that specifies the :ref:`symmetric storage scheme<details-ahc_storage__sym>` used for the Hessian, $H$. It should be one of 'coordinate', 'sparse_by_rows', 'sparse_by_columns', 'dense', 'dense_by_rows', 'dense_by_columns', 'diagonal', 'scaled_identity', 'identity', 'zero' or 'none', the latter pair if $H=0$; lower or upper case variants are allowed.

        *
                - H_ne

                - is a scalar variable of type INT that holds the number of entries in the lower triangular part of $H$ in the sparse co-ordinate storage scheme. It need not be set for any of the other schemes.

        *
                - H_row

                - is a one-dimensional array of size H_ne and type INT that holds the row indices of the lower triangular part of $H$ in the sparse co-ordinate or sparse column-wise storage schemes. It need not be set for any of the other schemes, and in this case can be C_NULL.

        *
                - H_col

                - is a one-dimensional array of size H_ne and type INT that holds the column indices of the lower triangular part of $H$ in either the sparse co-ordinate, or the sparse row-wise storage scheme. It need not be set when the other storage schemes are used, and in this case can be C_NULL.

        *
                - H_ptr

                - is a one-dimensional array of size n+1 and type INT that holds the starting position of each row of the lower triangular part of $H$ in the sparse row-wise storage scheme, or of each column in the sparse column-wise scheme, as well as the total number of entries. It need not be set when the other schemes are used, and in this case can be C_NULL.

        *
                - A_type

                - is a one-dimensional array of type Vararg{Cchar} that specifies the :ref:`unsymmetric storage scheme<details-ahc_storage__unsym>` used for the constraint Jacobian, $A$. It should be one of 'coordinate', 'sparse_by_rows', 'sparse_by_columns', 'dense', 'dense_by_rows' or 'dense_by_columns'; lower or upper case variants are allowed.

        *
                - A_ne

                - is a scalar variable of type INT that holds the number of entries in $A$ in the sparse co-ordinate storage scheme. It need not be set for any of the other schemes.

        *
                - A_row

                - is a one-dimensional array of size A_ne and type INT that holds the row indices of $A$ in the sparse co-ordinate or sparse column-wise storage schemes. It need not be set for any of the other schemes, and in this case can be C_NULL.

        *
                - A_col

                - is a one-dimensional array of size A_ne and type INT that holds the column indices of $A$ in either the sparse co-ordinate, or the sparse row-wise storage scheme. It need not be set when the other storage schemes are used, and in this case can be C_NULL.

        *
                - A_ptr

                - is a one-dimensional array of size m+1 (sparse row-wise scheme) or n+1 (sparse column-wise scheme) and type INT that holds the starting position of each row of $A$ in the sparse row-wise storage scheme, or of each column in the sparse column-wise scheme, as well as the total number of entries. It need not be set when the other schemes are used, and in this case can be C_NULL.

.. index:: pair: function; cqp_reset_control
.. _doxid-galahad__cqp_8h_1a9f7ccb0cffa909a2be7556edda430190:

.. ref-code-block:: julia
        :class: doxyrest-title-code-block

        function cqp_reset_control(T, INT, control, data, status)

Reset control parameters after import if required.

.. rubric:: Parameters:

.. list-table::
        :widths: 20 80

        *
                - control

                - is a structure whose members provide control parameters for the remaining procedures (see :ref:`cqp_control_type <doxid-structcqp__control__type>`)

        *
                - data

                - holds private internal data

        *
                - status

                - is a scalar variable of type INT that gives the exit
                  status from the package. Possible values are:

                  * **0**
                    The import was successful.

.. index:: pair: function; cqp_solve_qp
.. _doxid-galahad__cqp_8h_1ac2d720ee7b719bf63c3fa208d37f1bc1:

.. ref-code-block:: julia
        :class: doxyrest-title-code-block

        function cqp_solve_qp(T, INT, data, status, n, m, h_ne, H_val, g, f, a_ne, A_val, 
                              c_l, c_u, x_l, x_u, x, c, y, z, x_stat, c_stat)

Solve the quadratic program when the Hessian $H$ is available.

.. rubric:: Parameters:

.. list-table::
        :widths: 20 80

        *
                - data

                - holds private internal data

        *
                - status

                - is a scalar variable of type INT that gives the
                  entry and exit status from the package.

                  Possible exit values are:

                  * **0**
                    The run was successful.

                  * **-1**
                    An allocation error occurred. A message indicating
                    the offending array is written on unit
                    control.error, and the returned allocation status
                    and a string containing the name of the offending
                    array are held in inform.alloc_status and
                    inform.bad_alloc respectively.

                  * **-2**
                    A deallocation error occurred. A message indicating
                    the offending array is written on unit control.error
                    and the returned allocation status and a string
                    containing the name of the offending array are held
                    in inform.alloc_status and inform.bad_alloc
                    respectively.

                  * **-3**
                    The restrictions n > 0 and m > 0 or requirement that
                    a type contains its relevant string 'dense',
                    'coordinate', 'sparse_by_rows', 'diagonal',
                    'scaled_identity', 'identity', 'zero' or 'none' has
                    been violated.

                  * **-5**
                    The simple-bound constraints are inconsistent.

                  * **-7**
                    The constraints appear to have no feasible point.

                  * **-9**
                    The analysis phase of the factorization failed; the
                    return status from the factorization package is
                    given in the component inform.factor_status

                  * **-10**
                    The factorization failed; the return status from the
                    factorization package is given in the component
                    inform.factor_status.

                  * **-11**
                    The solution of a set of linear equations using
                    factors from the factorization package failed; the
                    return status from the factorization package is
                    given in the component inform.factor_status.

                  * **-16**
                    The problem is so ill-conditioned that further
                    progress is impossible.

                  * **-17**
                    The step is too small to make further impact.

                  * **-18**
                    Too many iterations have been performed. This may
                    happen if control.maxit is too small, but may also
                    be symptomatic of a badly scaled problem.

                  * **-19**
                    The CPU time limit has been reached. This may happen
                    if control.cpu_time_limit is too small, but may also
                    be symptomatic of a badly scaled problem.

                  * **-23**
                    An entry from the strict upper triangle of $H$ has
                    been specified.

        *
                - n

                - is a scalar variable of type INT that holds the number of variables

        *
                - m

                - is a scalar variable of type INT that holds the number of general linear constraints.

        *
                - h_ne

                - is a scalar variable of type INT that holds the number of entries in the lower triangular part of the Hessian matrix $H$.

        *
                - H_val

                - is a one-dimensional array of size h_ne and type T that holds the values of the entries of the lower triangular part of the Hessian matrix $H$ in any of the available storage schemes.

        *
                - g

                - is a one-dimensional array of size n and type T that holds the linear term $g$ of the objective function. The j-th component of ``g``, j = 1, ... , n, contains $g_j$.

        *
                - f

                - is a scalar of type T that holds the constant term $f$ of the objective function.

        *
                - a_ne

                - is a scalar variable of type INT that holds the number of entries in the constraint Jacobian matrix $A$.

        *
                - A_val

                - is a one-dimensional array of size a_ne and type T that holds the values of the entries of the constraint Jacobian matrix $A$ in any of the available storage schemes.

        *
                - c_l

                - is a one-dimensional array of size m and type T that holds the lower bounds $c^l$ on the constraints $A x$. The i-th component of ``c_l``, i = 1, ... , m, contains $c^l_i$.

        *
                - c_u

                - is a one-dimensional array of size m and type T that holds the upper bounds $c^l$ on the constraints $A x$. The i-th component of ``c_u``, i = 1, ... , m, contains $c^u_i$.

        *
                - x_l

                - is a one-dimensional array of size n and type T that holds the lower bounds $x^l$ on the variables $x$. The j-th component of ``x_l``, j = 1, ... , n, contains $x^l_j$.

        *
                - x_u

                - is a one-dimensional array of size n and type T that holds the upper bounds $x^l$ on the variables $x$. The j-th component of ``x_u``, j = 1, ... , n, contains $x^l_j$.

        *
                - x

                - is a one-dimensional array of size n and type T that holds the values $x$ of the optimization variables. The j-th component of ``x``, j = 1, ... , n, contains $x_j$.

        *
                - c

                - is a one-dimensional array of size m and type T that holds the residual $c(x)$. The i-th component of ``c``, i = 1, ... , m, contains $c_i(x)$.

        *
                - y

                - is a one-dimensional array of size n and type T that holds the values $y$ of the Lagrange multipliers for the general linear constraints. The i-th component of ``y``, i = 1, ... , m, contains $y_i$.

        *
                - z

                - is a one-dimensional array of size n and type T that holds the values $z$ of the dual variables. The j-th component of ``z``, j = 1, ... , n, contains $z_j$.

        *
                - x_stat

                - is a one-dimensional array of size n and type INT that gives the optimal status of the problem variables. If x_stat(j) is negative, the variable $x_j$ most likely lies on its lower bound, if it is positive, it lies on its upper bound, and if it is zero, it lies between its bounds.

        *
                - c_stat

                - is a one-dimensional array of size m and type INT that gives the optimal status of the general linear constraints. If c_stat(i) is negative, the constraint value $a_i^Tx$ most likely lies on its lower bound, if it is positive, it lies on its upper bound, and if it is zero, it lies between its bounds.

.. index:: pair: function; cqp_solve_sldqp
.. _doxid-galahad__cqp_8h_1a311864de053b1cbbf78b1cbab052e56e:

.. ref-code-block:: julia
        :class: doxyrest-title-code-block

        function cqp_solve_sldqp(T, INT, data, status, n, m, w, x0, g, f, a_ne, A_val, 
                                 c_l, c_u, x_l, x_u, x, c, y, z, x_stat, c_stat)

Solve the shifted least-distance quadratic program

.. rubric:: Parameters:

.. list-table::
        :widths: 20 80

        *
                - data

                - holds private internal data

        *
                - status

                - is a scalar variable of type INT that gives the
                  entry and exit status from the package.

                  Possible exit values are:

                  * **0**
                    The run was successful

                  * **-1**
                    An allocation error occurred. A message indicating
                    the offending array is written on unit
                    control.error, and the returned allocation status
                    and a string containing the name of the offending
                    array are held in inform.alloc_status and
                    inform.bad_alloc respectively.

                  * **-2**
                    A deallocation error occurred. A message indicating
                    the offending array is written on unit control.error
                    and the returned allocation status and a string
                    containing the name of the offending array are held
                    in inform.alloc_status and inform.bad_alloc
                    respectively.

                  * **-3**
                    The restrictions n > 0 and m > 0 or requirement that
                    a type contains its relevant string 'dense',
                    'coordinate', 'sparse_by_rows', 'diagonal',
                    'scaled_identity', 'identity', 'zero' or 'none' has
                    been violated.

                  * **-5**
                    The simple-bound constraints are inconsistent.

                  * **-7**
                    The constraints appear to have no feasible point.

                  * **-9**
                    The analysis phase of the factorization failed; the
                    return status from the factorization package is
                    given in the component inform.factor_status

                  * **-10**
                    The factorization failed; the return status from the
                    factorization package is given in the component
                    inform.factor_status.

                  * **-11**
                    The solution of a set of linear equations using
                    factors from the factorization package failed; the
                    return status from the factorization package is
                    given in the component inform.factor_status.

                  * **-16**
                    The problem is so ill-conditioned that further
                    progress is impossible.

                  * **-17**
                    The step is too small to make further impact.

                  * **-18**
                    Too many iterations have been performed. This may
                    happen if control.maxit is too small, but may also
                    be symptomatic of a badly scaled problem.

                  * **-19**
                    The CPU time limit has been reached. This may happen
                    if control.cpu_time_limit is too small, but may also
                    be symptomatic of a badly scaled problem.

        *
                - n

                - is a scalar variable of type INT that holds the number of variables

        *
                - m

                - is a scalar variable of type INT that holds the number of general linear constraints.

        *
                - w

                - is a one-dimensional array of size n and type T that holds the values of the weights $w$.

        *
                - x0

                - is a one-dimensional array of size n and type T that holds the values of the shifts $x^0$.

        *
                - g

                - is a one-dimensional array of size n and type T that holds the linear term $g$ of the objective function. The j-th component of ``g``, j = 1, ... , n, contains $g_j$.

        *
                - f

                - is a scalar of type T that holds the constant term $f$ of the objective function.

        *
                - a_ne

                - is a scalar variable of type INT that holds the number of entries in the constraint Jacobian matrix $A$.

        *
                - A_val

                - is a one-dimensional array of size a_ne and type T that holds the values of the entries of the constraint Jacobian matrix $A$ in any of the available storage schemes.

        *
                - c_l

                - is a one-dimensional array of size m and type T that holds the lower bounds $c^l$ on the constraints $A x$. The i-th component of ``c_l``, i = 1, ... , m, contains $c^l_i$.

        *
                - c_u

                - is a one-dimensional array of size m and type T that holds the upper bounds $c^l$ on the constraints $A x$. The i-th component of ``c_u``, i = 1, ... , m, contains $c^u_i$.

        *
                - x_l

                - is a one-dimensional array of size n and type T that holds the lower bounds $x^l$ on the variables $x$. The j-th component of ``x_l``, j = 1, ... , n, contains $x^l_j$.

        *
                - x_u

                - is a one-dimensional array of size n and type T that holds the upper bounds $x^l$ on the variables $x$. The j-th component of ``x_u``, j = 1, ... , n, contains $x^l_j$.

        *
                - x

                - is a one-dimensional array of size n and type T that holds the values $x$ of the optimization variables. The j-th component of ``x``, j = 1, ... , n, contains $x_j$.

        *
                - c

                - is a one-dimensional array of size m and type T that holds the residual $c(x)$. The i-th component of ``c``, i = 1, ... , m, contains $c_i(x)$.

        *
                - y

                - is a one-dimensional array of size n and type T that holds the values $y$ of the Lagrange multipliers for the general linear constraints. The j-th component of ``y``, i = 1, ... , m, contains $y_i$.

        *
                - z

                - is a one-dimensional array of size n and type T that holds the values $z$ of the dual variables. The j-th component of ``z``, j = 1, ... , n, contains $z_j$.

        *
                - x_stat

                - is a one-dimensional array of size n and type INT that gives the optimal status of the problem variables. If x_stat(j) is negative, the variable $x_j$ most likely lies on its lower bound, if it is positive, it lies on its upper bound, and if it is zero, it lies between its bounds.

        *
                - c_stat

                - is a one-dimensional array of size m and type INT that gives the optimal status of the general linear constraints. If c_stat(i) is negative, the constraint value $a_i^T x$ most likely lies on its lower bound, if it is positive, it lies on its upper bound, and if it is zero, it lies between its bounds.

.. index:: pair: function; cqp_information
.. _doxid-galahad__cqp_8h_1adfb7589696e4e07fdb65f02bc42c5daf:

.. ref-code-block:: julia
        :class: doxyrest-title-code-block

        function cqp_information(T, INT, data, inform, status)

Provides output information

.. rubric:: Parameters:

.. list-table::
        :widths: 20 80

        *
                - data

                - holds private internal data

        *
                - inform

                - is a structure containing output information (see :ref:`cqp_inform_type <doxid-structcqp__inform__type>`)

        *
                - status

                - is a scalar variable of type INT that gives the exit
                  status from the package. Possible values are
                  (currently):

                  * **0**
                    The values were recorded successfully

.. index:: pair: function; cqp_terminate
.. _doxid-galahad__cqp_8h_1a84e12e9e546f51762d305333dce68e2b:

.. ref-code-block:: julia
        :class: doxyrest-title-code-block

        function cqp_terminate(T, INT, data, control, inform)

Deallocate all internal private storage

.. rubric:: Parameters:

.. list-table::
	:widths: 20 80

	*
		- data

		- holds private internal data

	*
		- control

		- is a structure containing control information (see :ref:`cqp_control_type <doxid-structcqp__control__type>`)

	*
		- inform

		- is a structure containing output information (see :ref:`cqp_inform_type <doxid-structcqp__inform__type>`)
