callable functions
------------------

.. index:: pair: function; qp_initialize
.. _doxid-galahad__qp_8h_qp_initialize:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

        function qp_initialize(T, INT, solver, data, control, status)

Select the solver, set default control values and initialize private data

.. rubric:: Parameters:

.. list-table::
	:widths: 20 80

	*
		- solver

		- is a one-dimensional array of type Vararg{Cchar} that specifies the name of the solver to be used. Possible values are "default" (or an empty string), which uses CQP if control.convex is true, or the Hessian is known to be positive semi-definite from the way that it is stored, and QPB otherwise; the GALAHAD packages "qpa", "qpb", "qpc", "cqp", "dqp" and "cdqp"; and the external packages "bpmpd", "bqpd", "clarabel", "clp", "e04nqf", "highs", "osqp", "piqp", "qpalm", "qpoases" and "scs", if they are available. Lower or upper case variants are allowed.

	*
		- data

		- holds private internal data

	*
		- control

		- is a structure containing control information (see :ref:`qp_control_type <doxid-structqp__control__type>`)

	*
		- status

		- is a scalar variable of type INT that gives the exit status from the package. Possible values are (currently):

		  * **0**
                    The initialization was successful.

		  * **-26**
                    The requested solver is unknown.

.. index:: pair: function; qp_read_specfile
.. _doxid-galahad__qp_8h_qp_read_specfile:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

        function qp_read_specfile(T, INT, control, specfile)

Read the content of a specification file, and assign values
associated with given keywords to the corresponding control
parameters. An in-depth discussion of specification files is 
:ref:`available<details-spec_file>`, and a detailed list of keywords 
with associated default values is provided in \$GALAHAD/src/qp/QP.template. 
See also Table 2.1 in the Fortran documentation provided in 
\$GALAHAD/doc/qp.pdf for a list of how these keywords 
relate to the components of the control structure.

.. rubric:: Parameters:

.. list-table::
	:widths: 20 80

	*
		- control

		- is a structure containing control information (see :ref:`qp_control_type <doxid-structqp__control__type>`)

	*
		- specfile

		- is a one-dimensional array of type Vararg{Cchar} that must give the name of the specification file

.. index:: pair: function; qp_import
.. _doxid-galahad__qp_8h_qp_import:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

        function qp_import(T, INT, control, data, status, n, m, H_type, H_ne, H_row,
                             H_col, H_ptr, A_type, A_ne, A_row, A_col, A_ptr)

Import problem data into internal storage prior to solution.

.. rubric:: Parameters:

.. list-table::
	:widths: 20 80

	*
		- control

		- is a structure whose members provide control parameters for the remaining procedures (see :ref:`qp_control_type <doxid-structqp__control__type>`)

	*
		- data

		- holds private internal data

	*
		- status

		- is a scalar variable of type INT that gives the exit status from the package. Possible values are:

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
                    'identity', 'zero' or 'none'.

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

.. index:: pair: function; qp_reset_control
.. _doxid-galahad__qp_8h_qp_reset_control:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

        function qp_reset_control(T, INT, control, data, status)

Reset control parameters after import if required.

.. rubric:: Parameters:

.. list-table::
	:widths: 20 80

	*
		- control

		- is a structure whose members provide control parameters for the remaining procedures (see :ref:`qp_control_type <doxid-structqp__control__type>`)

	*
		- data

		- holds private internal data

	*
		- status

		- is a scalar variable of type INT that gives the exit status from the package. Possible values are:

		  * **0**
                    The import was successful.

.. index:: pair: function; qp_solve_qp
.. _doxid-galahad__qp_8h_qp_solve_qp:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

        function qp_solve_qp(T, INT, data, status, n, m, h_ne, H_val, g, f, a_ne, A_val,
                               c_l, c_u, x_l, x_u, x, c, y, z, x_stat, c_stat)

Solve the quadratic program using the solver chosen by
:ref:`qp_initialize <doxid-galahad__qp_8h_qp_initialize>`.

.. rubric:: Parameters:

.. list-table::
	:widths: 20 80

	*
		- data

		- holds private internal data

	*
		- status

		- is a scalar variable of type INT that gives the entry and exit status from the package.

		  Possible exit values are:

		  * **0**
                    The run was successful.

		  * **2**
                    A solution has been found, but only to reduced accuracy (only
                    for the external solvers Clarabel and SCS).

		  * **-1**
                    An allocation error occurred. A message indicating the
                    offending array is written on unit control.error, and
                    the returned allocation status and a string containing
                    the name of the offending array are held in
                    inform.alloc_status and inform.bad_alloc respectively.

		  * **-2**
                    A deallocation error occurred. A message indicating the
                    offending array is written on unit control.error and
                    the returned allocation status and a string containing
                    the name of the offending array are held in
                    inform.alloc_status and inform.bad_alloc respectively.

		  * **-3**
                    The restriction n > 0 or m $\geq$ 0 has been violated.

		  * **-26**
                    The requested solver is unknown, or is not available.

		  * **-61**
                    Scaling the problem with SCALE failed.

		  * **-62**
                    Presolving the problem with PRESOLVE failed; its return
                    status is given in inform.presolve_inform.status.

		  * **-63, -64, -65, -66, -67 or -83**
                    The solver QPA, QPB, QPC, CQP, DQP or CDQP failed; its
                    return status is given in the corresponding component of
                    inform, for example inform.cqp_inform.status for CQP.

		  * **other values**
                    An external solver failed, and its return status is
                    returned.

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

		- is a one-dimensional array of size m and type T that holds the upper bounds $c^u$ on the constraints $A x$. The i-th component of ``c_u``, i = 1, ... , m, contains $c^u_i$.

	*
		- x_l

		- is a one-dimensional array of size n and type T that holds the lower bounds $x^l$ on the variables $x$. The j-th component of ``x_l``, j = 1, ... , n, contains $x^l_j$.

	*
		- x_u

		- is a one-dimensional array of size n and type T that holds the upper bounds $x^u$ on the variables $x$. The j-th component of ``x_u``, j = 1, ... , n, contains $x^u_j$.

	*
		- x

		- is a one-dimensional array of size n and type T that holds the values $x$ of the optimization variables. The j-th component of ``x``, j = 1, ... , n, contains $x_j$.

	*
		- c

		- is a one-dimensional array of size m and type T that holds the residual $c(x)$. The i-th component of ``c``, i = 1, ... , m, contains $c_i(x)$.

	*
		- y

		- is a one-dimensional array of size m and type T that holds the values $y$ of the Lagrange multipliers for the general linear constraints. The i-th component of ``y``, i = 1, ... , m, contains $y_i$.

	*
		- z

		- is a one-dimensional array of size n and type T that holds the values $z$ of the dual variables. The j-th component of ``z``, j = 1, ... , n, contains $z_j$.

	*
		- x_stat

		- is a one-dimensional array of size n and type INT that gives the optimal status of the problem variables. If x_stat(j) is negative, the variable $x_j$ most likely lies on its lower bound, if it is positive, it lies on its upper bound, and if it is zero, it lies between its bounds.

	*
		- c_stat

		- is a one-dimensional array of size m and type INT that gives the optimal status of the general linear constraints. If c_stat(i) is negative, the constraint value $a_i^Tx$ most likely lies on its lower bound, if it is positive, it lies on its upper bound, and if it is zero, it lies between its bounds.

.. index:: pair: function; qp_information
.. _doxid-galahad__qp_8h_qp_information:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

        function qp_information(T, INT, data, inform, status)

Provides output information

.. rubric:: Parameters:

.. list-table::
	:widths: 20 80

	*
		- data

		- holds private internal data

	*
		- inform

		- is a structure containing output information (see :ref:`qp_inform_type <doxid-structqp__inform__type>`)

	*
		- status

		- is a scalar variable of type INT that gives the exit status from the package. Possible values are (currently):

		  * **0**
                    The values were recorded successfully

.. index:: pair: function; qp_terminate
.. _doxid-galahad__qp_8h_qp_terminate:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

        function qp_terminate(T, INT, data, control, inform)

Deallocate all internal private storage

.. rubric:: Parameters:

.. list-table::
	:widths: 20 80

	*
		- data

		- holds private internal data

	*
		- control

		- is a structure containing control information (see :ref:`qp_control_type <doxid-structqp__control__type>`)

	*
		- inform

		- is a structure containing output information (see :ref:`qp_inform_type <doxid-structqp__inform__type>`)

