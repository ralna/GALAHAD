.. _global:

overview of functions provided
------------------------------

.. toctree::
	:hidden:

	struct_slblt_control_type.rst
	struct_slblt_inform_type.rst

.. ref-code-block:: cpp
	:class: doxyrest-overview-code-block

	// typedefs

	typedef float :ref:`spc_<doxid-galahad__spc_8h_>`;
	typedef double :ref:`rpc_<doxid-galahad__rpc_8h_>`;
	typedef int :ref:`ipc_<doxid-galahad__ipc_8h_>`;

	// structs

	struct :ref:`slblt_control_type<doxid-structslblt__control__type>`;
	struct :ref:`slblt_inform_type<doxid-structslblt__inform__type>`;

	// global functions

	void :ref:`slblt_initialize<doxid-galahad__slblt_8h_initialize>`(
		void **data,
		struct :ref:`slblt_control_type<doxid-structslblt__control__type>`* control,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` *status
	);

	void :ref:`slblt_read_specfile<doxid-galahad__slblt_8h_read_specfile>`(struct :ref:`slblt_control_type<doxid-structslblt__control__type>`* control, const char specfile[]);

	void :ref:`slblt_analyse_matrix<doxid-galahad__slblt_8h_analyse_matrix>`(
		struct :ref:`slblt_control_type<doxid-structslblt__control__type>`* control,
		void **data,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` *status,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` n,
		const char type[],
		:ref:`ipc_<doxid-galahad__ipc_8h_>` ne,
		const :ref:`ipc_<doxid-galahad__ipc_8h_>` row[],
		const :ref:`ipc_<doxid-galahad__ipc_8h_>` col[],
		const :ref:`ipc_<doxid-galahad__ipc_8h_>` ptr[]
	);

	void :ref:`slblt_reset_control<doxid-galahad__slblt_8h_reset_control>`(
		struct :ref:`slblt_control_type<doxid-structslblt__control__type>`* control,
		void **data,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` *status
	);

	void :ref:`slblt_factorize_matrix<doxid-galahad__slblt_8h_factorize_matrix>`(
		void **data,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` *status,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` ne,
		const :ref:`rpc_<doxid-galahad__rpc_8h_>` val[]
	);

	void :ref:`slblt_solve_system<doxid-galahad__slblt_8h_solve_system>`(void **data, :ref:`ipc_<doxid-galahad__ipc_8h_>` *status, :ref:`ipc_<doxid-galahad__ipc_8h_>` n, :ref:`rpc_<doxid-galahad__rpc_8h_>` sol[]);

	void :ref:`slblt_partial_solve_system<doxid-galahad__slblt_8h_partial_solve_system>`(
		const char part[],
		void **data,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` *status,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` n,
		:ref:`rpc_<doxid-galahad__rpc_8h_>` sol[]
	);

	void :ref:`slblt_information<doxid-galahad__slblt_8h_information>`(void **data, struct :ref:`slblt_inform_type<doxid-structslblt__inform__type>`* inform, :ref:`ipc_<doxid-galahad__ipc_8h_>` *status);

	void :ref:`slblt_terminate<doxid-galahad__slblt_8h_terminate>`(
		void **data,
		struct :ref:`slblt_control_type<doxid-structslblt__control__type>`* control,
		struct :ref:`slblt_inform_type<doxid-structslblt__inform__type>`* inform
	);

.. _details-global:

typedefs
--------

.. index:: pair: typedef; spc_
.. _doxid-galahad__spc_8h_:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	typedef float spc_

``spc_`` is real single precision

.. index:: pair: typedef; rpc_
.. _doxid-galahad__rpc_8h_:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	typedef double rpc_

``rpc_`` is the real working precision used, but may be changed to ``float`` by
defining the  preprocessor variable ``REAL_32`` or (if supported) to
``__real128`` using the variable ``REAL_128``.

.. index:: pair: typedef; ipc_
.. _doxid-galahad__ipc_8h_:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	typedef int ipc_

``ipc_`` is the default integer word length used, but may be changed to
``int64_t`` by defining the  preprocessor variable ``INTEGER_64``.

function and structure names
----------------------------

The function and structure names described below are appropriate for the
default real working precision (``double``) and integer word length
(``int32_t``). To use the functions and structures with different precisions
and integer word lengths, an additional suffix must be added to their names
(and the arguments set accordingly). The appropriate suffices are:

``_s`` for single precision (``float``) reals and
standard 32-bit (``int32_t``) integers;

``_q`` for quadruple precision (``__real128``) reals (if supported) and
standard 32-bit (``int32_t``) integers;

``_64`` for standard precision (``double``) reals and
64-bit (``int64_t``) integers;

``_s_64`` for single precision (``float``) reals and
64-bit (``int64_t``) integers; and

``_q_64`` for quadruple precision (``__real128``) reals (if supported) and
64-bit (``int64_t``) integers.

Thus a call to ``slblt_initialize`` below will instead be

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	void slblt_initialize_s_64(void **data, struct :ref:`slblt_control_type_s_64<doxid-structslblt__control__type>`* control,
                               int64_t *status)

if single precision (``float``) reals and 64-bit (``int64_t``) integers are
required. Thus it is possible to call functions for this package
with more that one precision and/or integer word length at same time. An
:ref:`example<expo-multi-calls>` is provided for the package ``expo``,
and the obvious modifications apply equally here.

function calls
--------------

.. index:: pair: function; slblt_initialize
.. _doxid-galahad__slblt_8h_initialize:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	void slblt_initialize(
		void **data,
		struct :ref:`slblt_control_type<doxid-structslblt__control__type>`* control,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` *status
	)

Set default control values and initialize private data. By default,
C-style (0-based) sparse matrix indexing is assumed, that is
``control.array_base`` is set to 0.

.. rubric:: Parameters:

.. list-table::
	:widths: 20 80

	*
		- data

		- holds private internal data

	*
		- control

		- is a struct containing control information (see :ref:`slblt_control_type <doxid-structslblt__control__type>`)

	*
		- status

		-
		  is a scalar variable of type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that gives the exit status from the package. Possible values are:

		  * **0**
                    The initialization was successful.

.. index:: pair: function; slblt_read_specfile
.. _doxid-galahad__slblt_8h_read_specfile:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	void slblt_read_specfile(struct :ref:`slblt_control_type<doxid-structslblt__control__type>`* control, const char specfile[])

Read the content of a specification file, and assign values
associated with given keywords to the corresponding control
parameters. An in-depth discussion of specification files is
:ref:`available<details-spec_file>`, and a detailed list
of keywords with associated default values is provided in
\$GALAHAD/src/slblt/SLBLT.template.
See also the specfile section of the Fortran documentation provided in
\$GALAHAD/doc/slblt.pdf for a list of how these keywords
relate to the components of the control structure.

.. rubric:: Parameters:

.. list-table::
	:widths: 20 80

	*
		- control

		- is a struct containing control information (see :ref:`slblt_control_type <doxid-structslblt__control__type>`)

	*
		- specfile

		- is a character string containing the name of the specification file

.. index:: pair: function; slblt_analyse_matrix
.. _doxid-galahad__slblt_8h_analyse_matrix:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	void slblt_analyse_matrix(
		struct :ref:`slblt_control_type<doxid-structslblt__control__type>`* control,
		void **data,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` *status,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` n,
		const char type[],
		:ref:`ipc_<doxid-galahad__ipc_8h_>` ne,
		const :ref:`ipc_<doxid-galahad__ipc_8h_>` row[],
		const :ref:`ipc_<doxid-galahad__ipc_8h_>` col[],
		const :ref:`ipc_<doxid-galahad__ipc_8h_>` ptr[]
	)

Import structural matrix data into internal storage, and analyse
the sparsity pattern prior to factorization

.. rubric:: Parameters:

.. list-table::
	:widths: 20 80

	*
		- control

		- is a struct whose members provide control paramters for the remaining prcedures (see :ref:`slblt_control_type <doxid-structslblt__control__type>`)

	*
		- data

		- holds private internal data

	*
		- status

		-
		  is a scalar variable of type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that gives the exit status from the package.

		  Possible values are:

		  * **0**
                    The import and analysis were conducted successfully.

		  * **1 to 8**
                    The analysis was conducted successfully, but with
                    a warning; see inform.status in
                    :ref:`slblt_inform_type <doxid-structslblt__inform__type>`
                    for details.

		  * **-1**
                    An allocation error occurred. A message indicating
                    the offending array is written on unit
                    control.error, and the returned allocation status
                    and a string containing the name of the offending
                    array are held in inform.alloc_status and
                    inform.bad_alloc respectively.

		  * **-3**
                    One of the restrictions n $\geq$ 0 and
                    ne $\geq$ 0 has been violated, there is an error
                    in ptr, or there are no valid entries.

		  * **-29**
                    The requested ordering is not available because
                    METIS has not been provided.

		  * **-39**
                    control.ordering = 0, but a user-supplied pivot
                    order is not available with this interface, or
                    control.ordering is out of range.

		  * **-79**
                    An array required for the requested storage
                    scheme is NULL.

		  * **-90**
                    The requested storage scheme is not one of those
                    supported.

	*
		- n

		- is a scalar variable of type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that holds the number of rows in the symmetric matrix $A$.

	*
		- type

		- is a one-dimensional array of type char that specifies the :ref:`symmetric storage scheme<details-slblt_storage__sym>` used for the matrix $A$. It should be one of 'coordinate', 'sparse_by_rows', 'sparse_by_columns', 'dense' or 'diagonal'; lower or upper case variants are allowed.

	*
		- ne

		- is a scalar variable of type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that holds the number of entries in the lower triangular part of $A$ in the sparse co-ordinate storage scheme. It need not be set for any of the other schemes.

	*
		- row

		- is a one-dimensional array of size ne and type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that holds the row indices of the lower triangular part of $A$ in either the sparse co-ordinate, or the sparse column-wise storage scheme. It need not be set for any of the other schemes, and in this case can be NULL.

	*
		- col

		- is a one-dimensional array of size ne and type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that holds the column indices of the lower triangular part of $A$ in either the sparse co-ordinate, or the sparse row-wise storage scheme. It need not be set for any of the other schemes, and in this case can be NULL.

	*
		- ptr

		- is a one-dimensional array of size n+1 and type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that holds the starting position of each row (sparse row-wise scheme) or column (sparse column-wise scheme) of the lower triangular part of $A$, as well as the total number of entries. It need not be set when the other schemes are used, and in this case can be NULL.

.. index:: pair: function; slblt_reset_control
.. _doxid-galahad__slblt_8h_reset_control:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	void slblt_reset_control(
		struct :ref:`slblt_control_type<doxid-structslblt__control__type>`* control,
		void **data,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` *status
	)

Reset control parameters after import if required.

.. rubric:: Parameters:

.. list-table::
	:widths: 20 80

	*
		- control

		- is a struct whose members provide control paramters for the remaining prcedures (see :ref:`slblt_control_type <doxid-structslblt__control__type>`)

	*
		- data

		- holds private internal data

	*
		- status

		-
		  is a scalar variable of type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that gives the exit status from the package. Possible values are:

		  * **0**
                    The reset was successful.

.. index:: pair: function; slblt_factorize_matrix
.. _doxid-galahad__slblt_8h_factorize_matrix:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	void slblt_factorize_matrix(
		void **data,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` *status,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` ne,
		const :ref:`rpc_<doxid-galahad__rpc_8h_>` val[]
	)

Factorize the symmetric matrix $A$. If control.posdef is true,
a Cholesky factorization $A = P L L^T P^T$ is sought, and otherwise
an indefinite factorization $A = P L B L^T P^T$, where $B$ is
block diagonal with $1 \times 1$ and $2 \times 2$ blocks.

.. rubric:: Parameters:

.. list-table::
	:widths: 20 80

	*
		- data

		- holds private internal data

	*
		- status

		-
		  is a scalar variable of type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that gives the exit status from the package.

		  Possible values are:

		  * **0**
                    The factors were generated successfully.

		  * **6 or 7**
                    The matrix is singular, but the factorization was
                    completed as control.action is true.

		  * **-1**
                    An allocation error occurred. A message indicating
                    the offending array is written on unit
                    control.error, and the returned allocation status
                    and a string containing the name of the offending
                    array are held in inform.alloc_status and
                    inform.bad_alloc respectively.

		  * **-3**
                    ne is smaller than the number of entries recorded
                    by slblt_analyse_matrix.

		  * **-20**
                    control.posdef is true, but the matrix is not
                    positive definite.

		  * **-31**
                    slblt_analyse_matrix has not been called
                    successfully.

		  * **-49**
                    control.scaling = 3, but a matching-based ordering
                    was not performed during the analyse phase.

		  * **-58**
                    The matrix is singular and control.action is false.

	*
		- ne

		- is a scalar variable of type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that holds the number of entries in the lower triangular part of the symmetric matrix $A$.

	*
		- val

		- is a one-dimensional array of size ne and type :ref:`rpc_<doxid-galahad__rpc_8h_>`, that holds the values of the entries of the lower triangular part of the symmetric matrix $A$ in the same order as that of the indices given to slblt_analyse_matrix.

.. index:: pair: function; slblt_solve_system
.. _doxid-galahad__slblt_8h_solve_system:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	void slblt_solve_system(void **data, :ref:`ipc_<doxid-galahad__ipc_8h_>` *status, :ref:`ipc_<doxid-galahad__ipc_8h_>` n, :ref:`rpc_<doxid-galahad__rpc_8h_>` sol[])

Solve the linear system $Ax=b$.

.. rubric:: Parameters:

.. list-table::
	:widths: 20 80

	*
		- data

		- holds private internal data

	*
		- status

		-
		  is a scalar variable of type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that gives the exit status from the package.

		  Possible values are:

		  * **0**
                    The required solution was obtained.

		  * **-1**
                    An allocation error occurred. A message indicating
                    the offending array is written on unit
                    control.error, and the returned allocation status
                    and a string containing the name of the offending
                    array are held in inform.alloc_status and
                    inform.bad_alloc respectively.

		  * **-3**
                    n is not the order of $A$.

		  * **-31**
                    slblt_factorize_matrix has not been called
                    successfully.

	*
		- n

		- is a scalar variable of type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that holds the number of entries in the vectors $b$ and $x$.

	*
		- sol

		- is a one-dimensional array of size n and type :ref:`rpc_<doxid-galahad__rpc_8h_>`. On entry, it must hold the vector $b$. On a successful exit, its contains the solution $x$.

.. index:: pair: function; slblt_partial_solve_system
.. _doxid-galahad__slblt_8h_partial_solve_system:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	void slblt_partial_solve_system(
		const char part[],
		void **data,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` *status,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` n,
		:ref:`rpc_<doxid-galahad__rpc_8h_>` sol[]
	)

Given the factorization $A = P L B L^T P^T$, solve the linear system
$Mx=b$, where $M$ is one of $P L$, $B$, $L^T P^T$ or, if $A$ was
factorized as positive definite (and thus $B = I$), $P L$.

.. rubric:: Parameters:

.. list-table::
	:widths: 20 80

	*
		- part

		- is a one-dimensional array of type char that specifies the component $M$ of the factorization that is to be used. It should be one of "L", "D" (or "B"), "U" or "S", and these correspond to the parts $P L$, $B$, $L^T P^T$ and $P L$ (positive-definite case only); lower or upper case variants are allowed. When $A$ has been factorized as positive definite, "D" (or "B") leaves $b$ unchanged.

	*
		- data

		- holds private internal data

	*
		- status

		-
		  is a scalar variable of type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that gives the exit status from the package.

		  Possible values are:

		  * **0**
                    The required solution was obtained.

		  * **-1**
                    An allocation error occurred. A message indicating
                    the offending array is written on unit
                    control.error, and the returned allocation status
                    and a string containing the name of the offending
                    array are held in inform.alloc_status and
                    inform.bad_alloc respectively.

		  * **-3**
                    part is not one of "L", "D", "B", "U" or "S" (in
                    either case), or n is not the order of $A$.

		  * **-31**
                    slblt_factorize_matrix has not been called
                    successfully.

		  * **-59**
                    part = "S" has been requested after an indefinite
                    factorization.

	*
		- n

		- is a scalar variable of type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that holds the number of entries in the vectors $b$ and $x$.

	*
		- sol

		- is a one-dimensional array of size n and type :ref:`rpc_<doxid-galahad__rpc_8h_>`. On entry, it must hold the vector $b$. On a successful exit, its contains the solution $x$.

.. index:: pair: function; slblt_information
.. _doxid-galahad__slblt_8h_information:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	void slblt_information(void **data, struct :ref:`slblt_inform_type<doxid-structslblt__inform__type>`* inform, :ref:`ipc_<doxid-galahad__ipc_8h_>` *status)

Provide output information

.. rubric:: Parameters:

.. list-table::
	:widths: 20 80

	*
		- data

		- holds private internal data

	*
		- inform

		- is a struct containing output information (see :ref:`slblt_inform_type <doxid-structslblt__inform__type>`)

	*
		- status

		-
		  is a scalar variable of type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that gives the exit status from the package. Possible values are (currently):

		  * **0**
                    The values were recorded successfully

.. index:: pair: function; slblt_terminate
.. _doxid-galahad__slblt_8h_terminate:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	void slblt_terminate(
		void **data,
		struct :ref:`slblt_control_type<doxid-structslblt__control__type>`* control,
		struct :ref:`slblt_inform_type<doxid-structslblt__inform__type>`* inform
	)

Deallocate all internal private storage

.. rubric:: Parameters:

.. list-table::
	:widths: 20 80

	*
		- data

		- holds private internal data

	*
		- control

		- is a struct containing control information (see :ref:`slblt_control_type <doxid-structslblt__control__type>`)

	*
		- inform

		- is a struct containing output information (see :ref:`slblt_inform_type <doxid-structslblt__inform__type>`)
