.. _global:

overview of functions provided
------------------------------

.. toctree::
	:hidden:

	struct_slls_control_type.rst
	struct_slls_inform_type.rst
	struct_slls_time_type.rst


.. ref-code-block:: cpp
	:class: doxyrest-overview-code-block

	

	// typedefs

	typedef float :ref:`spc_<doxid-galahad__spc_8h_>`;
	typedef double :ref:`rpc_<doxid-galahad__rpc_8h_>`;
	typedef int :ref:`ipc_<doxid-galahad__ipc_8h_>`;

	// structs

	struct :ref:`slls_control_type<doxid-structslls__control__type>`;
	struct :ref:`slls_inform_type<doxid-structslls__inform__type>`;
	struct :ref:`slls_time_type<doxid-structslls__time__type>`;

	// function calls

	void :ref:`slls_initialize<doxid-galahad__slls_8h_1a12708c98f2473e03cd46f4dcfdb03409>`(
		void **data,
		struct :ref:`slls_control_type<doxid-structslls__control__type>`* control,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` *status
	);

	void :ref:`slls_read_specfile<doxid-galahad__slls_8h_1aa24c9c2fdaaaac84df5b98abbf84c859>`(
		struct :ref:`slls_control_type<doxid-structslls__control__type>`* control,
		const char specfile[]
	);

	void :ref:`slls_import<doxid-galahad__slls_8h_1afacd84f0b7592f4532cf7b77d278282f>`(
		struct :ref:`slls_control_type<doxid-structslls__control__type>`* control,
		void **data,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` *status,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` n,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` o,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` m,
		const char A_type[],
		:ref:`ipc_<doxid-galahad__ipc_8h_>` Ao_ne,
		const :ref:`ipc_<doxid-galahad__ipc_8h_>` Ao_row[],
		const :ref:`ipc_<doxid-galahad__ipc_8h_>` Ao_col[],
		:ref:`ipc_<doxid-galahad__ipc_8h_>` Ao_ptr_ne,
		const :ref:`ipc_<doxid-galahad__ipc_8h_>` Ao_ptr[],
		const :ref:`ipc_<doxid-galahad__ipc_8h_>` cohort[]
	);

	void :ref:`slls_import_without_a<doxid-galahad__slls_8h_1a419f9b0769b4389beffbbc5f7d0fd58c>`(
		struct :ref:`slls_control_type<doxid-structslls__control__type>`* control,
		void **data,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` *status,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` n,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` o
		:ref:`ipc_<doxid-galahad__ipc_8h_>` m,
		const :ref:`ipc_<doxid-galahad__ipc_8h_>` cohort[]
	);

	void :ref:`slls_reset_control<doxid-galahad__slls_8h_1a96981ac9a0e3f44b2b38362fc3ab9991>`(
		struct :ref:`slls_control_type<doxid-structslls__control__type>`* control,
		void **data,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` *status
	);

	void :ref:`slls_solve_given_a<doxid-galahad__slls_8h_1acf6d292989a5ac09f7f3e507283fb5bf>`(
		void **data,
		void *userdata,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` *status,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` n,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` o,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` m,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` Ao_ne,
		const :ref:`rpc_<doxid-galahad__rpc_8h_>` Ao_val[],
		const :ref:`rpc_<doxid-galahad__rpc_8h_>` b[],
		const :ref:`rpc_<doxid-galahad__rpc_8h_>` regularization_weight,
		:ref:`rpc_<doxid-galahad__rpc_8h_>` x[],
		:ref:`rpc_<doxid-galahad__rpc_8h_>` y[],
		:ref:`rpc_<doxid-galahad__rpc_8h_>` z[],
		:ref:`rpc_<doxid-galahad__rpc_8h_>` r[],
		:ref:`rpc_<doxid-galahad__rpc_8h_>` g[],
		:ref:`ipc_<doxid-galahad__ipc_8h_>` x_stat[],
		const :ref:`rpc_<doxid-galahad__rpc_8h_>` w[],
		const :ref:`rpc_<doxid-galahad__rpc_8h_>` x_s[],
		:ref:`ipc_<doxid-galahad__ipc_8h_>`(*)(:ref:`ipc_<doxid-galahad__ipc_8h_>`, const :ref:`rpc_<doxid-galahad__rpc_8h_>`[], :ref:`rpc_<doxid-galahad__rpc_8h_>`[], const void*) eval_prec
	);

	void :ref:`slls_solve_reverse_a_prod<doxid-galahad__slls_8h_1ac139bc1c65cf12cb532c4ab09f3af9d0>`(
		void **data,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` *status,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` *eval_status,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` n,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` o,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` m,
		const :ref:`rpc_<doxid-galahad__rpc_8h_>` b[],
		const :ref:`rpc_<doxid-galahad__rpc_8h_>` regularization_weight,
		:ref:`rpc_<doxid-galahad__rpc_8h_>` x[],
		:ref:`rpc_<doxid-galahad__rpc_8h_>` y[],
		:ref:`rpc_<doxid-galahad__rpc_8h_>` z[],
		:ref:`rpc_<doxid-galahad__rpc_8h_>` r[],
		:ref:`rpc_<doxid-galahad__rpc_8h_>` g[],
		:ref:`ipc_<doxid-galahad__ipc_8h_>` x_stat[],
		:ref:`rpc_<doxid-galahad__rpc_8h_>` v[],
		const :ref:`rpc_<doxid-galahad__rpc_8h_>` p[],
		:ref:`ipc_<doxid-galahad__ipc_8h_>` iv[],
		:ref:`ipc_<doxid-galahad__ipc_8h_>` *lvl,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` *lvu,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` *index,
		const :ref:`ipc_<doxid-galahad__ipc_8h_>` ip[],
		:ref:`ipc_<doxid-galahad__ipc_8h_>` lp,
		const :ref:`rpc_<doxid-galahad__rpc_8h_>` w[],
		const :ref:`rpc_<doxid-galahad__rpc_8h_>` x_s[]
	);

	void :ref:`slls_information<doxid-galahad__slls_8h_1a457b8ee7c630715bcb43427f254b555f>`(void **data, struct :ref:`slls_inform_type<doxid-structslls__inform__type>`* inform, :ref:`ipc_<doxid-galahad__ipc_8h_>` *status);

	void :ref:`slls_terminate<doxid-galahad__slls_8h_1ade863ffb6b142bfce669729f56911ac1>`(
		void **data,
		struct :ref:`slls_control_type<doxid-structslls__control__type>`* control,
		struct :ref:`slls_inform_type<doxid-structslls__inform__type>`* inform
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

Thus a call to ``slls_initialize`` below will instead be

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	void slls_initialize_s_64(void **data, struct :ref:`slls_control_type_s_64<doxid-structslls__control__type>`* control, 
                             int64_t *status)

if single precision (``float``) reals and 64-bit (``int64_t``) integers are 
required. Thus it is possible to call functions for this package 
with more that one precision and/or integer word length at same time. An 
:ref:`example<expo-multi-calls>` is provided for the package ``expo``,
and the obvious modifications apply equally here.

function calls
--------------

.. index:: pair: function; slls_initialize
.. _doxid-galahad__slls_8h_1a12708c98f2473e03cd46f4dcfdb03409:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	void slls_initialize(
		void **data,
		struct :ref:`slls_control_type<doxid-structslls__control__type>`* control,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` *status
	)

Set default control values and initialize private data



.. rubric:: Parameters:

.. list-table::
	:widths: 20 80

	*
		- data

		- holds private internal data

	*
		- control

		- is a struct containing control information (see :ref:`slls_control_type <doxid-structslls__control__type>`)

	*
		- status

		- 
		  is a scalar variable of type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that gives the exit status from the package. Possible values are (currently):
		  
		  * **0**
                    The initialization was successful.

.. index:: pair: function; slls_read_specfile
.. _doxid-galahad__slls_8h_1aa24c9c2fdaaaac84df5b98abbf84c859:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	void slls_read_specfile(
		struct :ref:`slls_control_type<doxid-structslls__control__type>`* control,
		const char specfile[]
	)

Read the content of a specification file, and assign values associated
with given keywords to the corresponding control parameters.
An in-depth discussion of specification files is 
:ref:`available<details-spec_file>`, and a detailed list of keywords 
with associated default values is provided in \$GALAHAD/src/slls/SLLS.template. 
See also Table 2.1 in the Fortran documentation provided in 
\$GALAHAD/doc/slls.pdf for a list of how these keywords relate to the 
components of the control structure.

.. rubric:: Parameters:

.. list-table::
	:widths: 20 80

	*
		- control

		- is a struct containing control information (see :ref:`slls_control_type <doxid-structslls__control__type>`)

	*
		- specfile

		- is a character string containing the name of the specification file

.. index:: pair: function; slls_import
.. _doxid-galahad__slls_8h_1afacd84f0b7592f4532cf7b77d278282f:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	void slls_import(
		struct :ref:`slls_control_type<doxid-structslls__control__type>`* control,
		void **data,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` *status,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` n,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` o,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` m,
		const char Ao_type[],
		:ref:`ipc_<doxid-galahad__ipc_8h_>` Ao_ne,
		const :ref:`ipc_<doxid-galahad__ipc_8h_>` Ao_row[],
		const :ref:`ipc_<doxid-galahad__ipc_8h_>` Ao_col[],
		:ref:`ipc_<doxid-galahad__ipc_8h_>` Ao_ptr_ne,
		const :ref:`ipc_<doxid-galahad__ipc_8h_>` Ao_ptr[],
		const :ref:`ipc_<doxid-galahad__ipc_8h_>` cohort[]
	)

Import problem data into internal storage prior to solution.



.. rubric:: Parameters:

.. list-table::
	:widths: 20 80

	*
		- control

		- is a struct whose members provide control paramters for the remaining prcedures (see :ref:`slls_control_type <doxid-structslls__control__type>`)

	*
		- data

		- holds private internal data

	*
		- status

		- 
		  is a scalar variable of type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that gives the exit status from the package. Possible values are:
		  
		  * **1**
                    The import was successful, and the package is ready
                    for the solve phase
		  
		  * **-1**
                    An allocation error occurred**
                    A message indicating the offending array is written
                    on unit control.error, and the returned allocation
                    status and a string containing the name of the
                    offending array are held in inform.alloc_status and
                    inform.bad_alloc respectively.
		  
		  * **-2**
                    A deallocation error occurred
                    A message indicating the offending array is written
                    on unit control.error and the returned allocation
                    status and a string containing the name of the
                    offending array are held in inform.alloc_status and
                    inform.bad_alloc respectively.

		  * **-79**
                    An optional array required by the chosen storage
                    scheme (for example Ao_ptr for 'sparse_by_rows')
                    has not been provided.

		  * **-90**
                    A storage type does not contain one of the
                    relevant strings 'dense', 'dense_by_rows',
                    'dense_by_columns', 'coordinate', 'sparse_by_rows'
                    or 'sparse_by_columns'.

                  

	*
		- n

		- is a scalar variable of type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that holds the number of variables.

	*
		- o

		- is a scalar variable of type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that holds the number of residuals.

	*
		- m

		- is a scalar variable of type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that holds the number of cohorts; this will be ignored if cohort (see later) is None.

	*
		- Ao_type

		- is a one-dimensional array of type char that specifies the :ref:`symmetric storage scheme<details-slls_storage__unsym>` used for the design matrix $A_o$. It should be one of 'coordinate', 'sparse_by_rows', 'sparse_by_columns', 'dense_by_rows', or 'dense_by_columns'; lower or upper case variants are allowed.

	*
		- Ao_ne

		- is a scalar variable of type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that holds the number of entries in $A_o$ in the sparse co-ordinate storage scheme. It need not be set for any of the other schemes.

	*
		- Ao_row

		- is a one-dimensional array of size Ao_ne and type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that holds the row indices of $A_o$ in the sparse co-ordinate or sparse column-wise storage scheme. It need not be set for any of the other schemes, and in this case can be NULL.

	*
		- Ao_col

		- is a one-dimensional array of size Ao_ne and type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that holds the column indices of $A_o$ in either the sparse co-ordinate, or the sparse row-wise storage scheme. It need not be set for any of the other schemes, and in this case can be NULL.

	*
		- Ao_ptr_ne

		- is a scalar variable of type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that holds the length of the pointer array if sparse row or column storage scheme is used for $A_o$. For the sparse row scheme, Ao_ptr_ne should be at least o+1, while for the sparse column scheme, it should be at least n+1, It need not be set when the other schemes are used.

	*
		- Ao_ptr

		- is a one-dimensional array of size Ao_ptr_ne and type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that holds the starting position of each row of $A_o$, as well as the total number of entries, in the sparse row-wise storage scheme. By contrast, it holds the starting position of each column of $A_o$, as well as the total number of entries, in the sparse column-wise storage scheme. It need not be set when the other schemes are used, and in this case can be NULL.

	*
		- cohort

		- is a one-dimensional array of size n and type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that specifies which cohort each variable is associated with. If variable $x_j$ is associated with cohort $\cal C_i$, $0 \leq i \leq m-1$, cohort[j] should be set to i, while if $x_j$ is unconstrained cohort[j] < 0 should be assigned. At least one value cohort[j] for $j = 0,\ldots\,n-1$ is expected to take the value $i$ for every $0 \leq i \leq m-1$, that is no empty cohorts are allowed. If all the variables lie in a single cohort, cohort can be NULL.

.. index:: pair: function; slls_import_without_a
.. _doxid-galahad__slls_8h_1a419f9b0769b4389beffbbc5f7d0fd58c:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	void slls_import_without_a(
		struct :ref:`slls_control_type<doxid-structslls__control__type>`* control,
		void **data,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` *status,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` n,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` o
		:ref:`ipc_<doxid-galahad__ipc_8h_>` m,
		const :ref:`ipc_<doxid-galahad__ipc_8h_>` cohort[]
	)

Import problem data into internal storage prior to solution.



.. rubric:: Parameters:

.. list-table::
	:widths: 20 80

	*
		- control

		- is a struct whose members provide control paramters for the remaining prcedures (see :ref:`slls_control_type <doxid-structslls__control__type>`)

	*
		- data

		- holds private internal data

	*
		- status

		- 
		  is a scalar variable of type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that gives the exit status from the package. Possible values are:
		  
		  * **1**
                    The import was successful, and the package is ready
                    for the solve phase
		  
		  * **-1**
                    An allocation error occurred
                    A message indicating the offending array is written
                    on unit control.error, and the returned allocation
                    status and a string containing the name of the
                    offending array are held in inform.alloc_status and
                    inform.bad_alloc respectively.
		  
		  * **-2**
                    A deallocation error occurred
                    A message indicating the offending array is written
                    on unit control.error and the returned allocation
                    status and a string containing the name of the
                    offending array are held in inform.alloc_status and
                    inform.bad_alloc respectively.

	*
		- n

		- is a scalar variable of type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that holds the number of variables.

	*
		- o

		- is a scalar variable of type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that holds the number of residuals.

	*
		- m

		- is a scalar variable of type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that holds the number of cohorts; this will be ignored if cohort (see next) is None.

	*
		- cohort

		- is a one-dimensional array of size n and type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that specifies which cohort each variable is associated with. If variable $x_j$ is associated with cohort $\cal C_i$, $0 \leq i \leq m-1$, cohort[j] should be set to i, while if $x_j$ is unconstrained cohort[j] < 0 should be assigned. At least one value cohort[j] for $j = 0,\ldots\,n-1$ is expected to take the value $i$ for every $0 \leq i \leq m-1$, that is no empty cohorts are allowed. If all the variables lie in a single cohort, cohort can be NULL.

.. index:: pair: function; slls_reset_control
.. _doxid-galahad__slls_8h_1a96981ac9a0e3f44b2b38362fc3ab9991:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	void slls_reset_control(
		struct :ref:`slls_control_type<doxid-structslls__control__type>`* control,
		void **data,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` *status
	)

Reset control parameters after import if required.



.. rubric:: Parameters:

.. list-table::
	:widths: 20 80

	*
		- control

		- is a struct whose members provide control paramters for the remaining prcedures (see :ref:`slls_control_type <doxid-structslls__control__type>`)

	*
		- data

		- holds private internal data

	*
		- status

		- 
		  is a scalar variable of type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that gives the exit status from the package. Possible values are:
		  
		  * 1. The import was successful, and the package is ready for the solve phase

.. index:: pair: function; slls_solve_given_a
.. _doxid-galahad__slls_8h_1acf6d292989a5ac09f7f3e507283fb5bf:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	void slls_solve_given_a(
		void **data,
		void *userdata,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` *status,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` n,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` o,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` m,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` Ao_ne,
		const :ref:`rpc_<doxid-galahad__rpc_8h_>` Ao_val[],
		const :ref:`rpc_<doxid-galahad__rpc_8h_>` b[],
		const :ref:`rpc_<doxid-galahad__rpc_8h_>` regularization_weight,
		:ref:`rpc_<doxid-galahad__rpc_8h_>` x[],
		:ref:`rpc_<doxid-galahad__rpc_8h_>` y[],
		:ref:`rpc_<doxid-galahad__rpc_8h_>` z[],
		:ref:`rpc_<doxid-galahad__rpc_8h_>` r[],
		:ref:`rpc_<doxid-galahad__rpc_8h_>` g[],
		:ref:`ipc_<doxid-galahad__ipc_8h_>` x_stat[],
		const :ref:`rpc_<doxid-galahad__rpc_8h_>` w[],
		const :ref:`rpc_<doxid-galahad__rpc_8h_>` x_s[],
		:ref:`ipc_<doxid-galahad__ipc_8h_>`(*)(:ref:`ipc_<doxid-galahad__ipc_8h_>`, const :ref:`rpc_<doxid-galahad__rpc_8h_>`[], :ref:`rpc_<doxid-galahad__rpc_8h_>`[], const void*) eval_prec
	)

Solve the simplex-constrained linear least-squares problem when the design matrix $A_o$ is available.

.. rubric:: Parameters:

.. list-table::
	:widths: 20 80

	*
		- data

		- holds private internal data

	*
		- userdata

		- is a structure that allows data to be passed into the function and derivative evaluation programs.

	*
		- status

		- 
		  is a scalar variable of type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that gives the entry and exit status from the package.
		  
		  On initial entry, status must be set to 1.
		  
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
                    The restrictions n > 0, o > 0 or requirement that a
                    type contains its relevant string 'coordinate',
                    'sparse_by_rows', 'sparse_by_columns',
                    'dense_by_rows' or 'dense_by_columns' has been
                    violated.
		  
		  * **-4**
                    The simple-bound constraints are inconsistent.
		  
		  * **-9**
                    The analysis phase of the factorization failed; the
                    return status from the factorization package is
                    given in the component inform.factor_status
		  
		  * **-10**
                    The factorization failed; the return status from the
                    factorization package is given in the component
                    inform.factor_status.
		  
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

		- is a scalar variable of type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that holds the number of variables

	*
		- o

		- is a scalar variable of type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that holds the number of residuals.

	*
		- m

		- is a scalar variable of type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that holds the number of cohorts.

	*
		- Ao_ne

		- is a scalar variable of type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that holds the number of entries in the design matrix $A_o$.

	*
		- Ao_val

		- is a one-dimensional array of size Ao_ne and type :ref:`rpc_<doxid-galahad__rpc_8h_>`, that holds the values of the entries in the design matrix $A_o$ in any of the available storage schemes.

	*
		- b

		- is a one-dimensional array of size o and type :ref:`rpc_<doxid-galahad__rpc_8h_>`, that holds the constant term $b$ in the residuals. The i-th component of b, i = 0, ... , o-1, contains $b_i$.

	*
		- regularization_weight

		- is a scalar of type :ref:`rpc_<doxid-galahad__rpc_8h_>`, that holds the non-negative regularization weight $\sigma \geq 0$.

	*
		- x

		- is a one-dimensional array of size n and type :ref:`rpc_<doxid-galahad__rpc_8h_>`, that holds the values $x$ of the optimization variables. The j-th component of x, j = 0, ... , n-1, contains $x_j$.

	*
		- y

		- is a one-dimensional array of size m and type :ref:`rpc_<doxid-galahad__rpc_8h_>`, that holds the values $y$ of the Lagrange multipliers. The i-th component of y, i = 0, ... , m-1, contains $y_j$.

	*
		- z

		- is a one-dimensional array of size n and type :ref:`rpc_<doxid-galahad__rpc_8h_>`, that holds the values $z$ of the dual variables. The j-th component of z, j = 0, ... , n-1, contains $z_j$.

	*
		- r

		- is a one-dimensional array of size o and type :ref:`rpc_<doxid-galahad__rpc_8h_>`, that holds the values of the residuals $r = A_o x - b$. The i-th component of r, i = 0, ... , o-1, contains $r_i$.

	*
		- g

		- is a one-dimensional array of size n and type :ref:`rpc_<doxid-galahad__rpc_8h_>`, that holds the values of the gradient $g = A_o^T c$. The j-th component of g, j = 0, ... , n-1, contains $g_j$.

	*
		- x_stat

		- is a one-dimensional array of size n and type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that gives the optimal status of the problem variables. If x_stat(j) is negative, the variable $x_j$ most likely lies on its lower bound, if it is positive, it lies on its upper bound, and if it is zero, it lies between its bounds.

	*
		- w

		- is an optional one-dimensional array of size o and type :ref:`rpc_<doxid-galahad__rpc_8h_>`, that holds the values $w$ of the weights on the residuals in the least-squares objective function. It need not be set if the weights are all ones, and in this case can be NULL.
	*
		- x_s

		- is an optional one-dimensional array of size n and type :ref:`rpc_<doxid-galahad__rpc_8h_>`, that holds the values $x_s$ of the shifts in the least-squares objective function. It need not be set if the shifts are all zeros, and in this case can be NULL.

	*
		- eval_prec

		- 
		  is an optional user-supplied function that may be NULL. If non-NULL, it must have the following signature:
		  
		  .. ref-code-block:: cpp
		  
		  	:ref:`ipc_<doxid-galahad__ipc_8h_>` eval_prec( :ref:`ipc_<doxid-galahad__ipc_8h_>` n, const :ref:`rpc_<doxid-galahad__rpc_8h_>` v[], :ref:`rpc_<doxid-galahad__rpc_8h_>` p[],
		  	               const void *userdata )
		  
		  The product $p = P^{-1} v$ involving the user's preconditioner $P$ with the vector v = $v$, the result $p$ must be retured in p, and the function return value set to 0. If the evaluation is impossible, return should be set to a nonzero value. Data may be passed into ``eval_prec`` via the structure ``userdata``.

.. index:: pair: function; slls_solve_reverse_a_prod
.. _doxid-galahad__slls_8h_1ac139bc1c65cf12cb532c4ab09f3af9d0:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	void slls_solve_reverse_a_prod(
		void **data,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` *status,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` *eval_status,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` n,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` o,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` m,
		const :ref:`rpc_<doxid-galahad__rpc_8h_>` b[],
		const :ref:`rpc_<doxid-galahad__rpc_8h_>` regularization_weight,
		:ref:`rpc_<doxid-galahad__rpc_8h_>` x[],
		:ref:`rpc_<doxid-galahad__rpc_8h_>` y[],
		:ref:`rpc_<doxid-galahad__rpc_8h_>` z[],
		:ref:`rpc_<doxid-galahad__rpc_8h_>` r[],
		:ref:`rpc_<doxid-galahad__rpc_8h_>` g[],
		:ref:`ipc_<doxid-galahad__ipc_8h_>` x_stat[],
		:ref:`rpc_<doxid-galahad__rpc_8h_>` v[],
		const :ref:`rpc_<doxid-galahad__rpc_8h_>` p[],
		:ref:`ipc_<doxid-galahad__ipc_8h_>` iv[],
		:ref:`ipc_<doxid-galahad__ipc_8h_>` *lvl,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` *lvu,
		:ref:`ipc_<doxid-galahad__ipc_8h_>` *index,
		const :ref:`ipc_<doxid-galahad__ipc_8h_>` ip[],
		:ref:`ipc_<doxid-galahad__ipc_8h_>` lp,
		const :ref:`rpc_<doxid-galahad__rpc_8h_>` w[],
		const :ref:`rpc_<doxid-galahad__rpc_8h_>` x_s[]
	)

Solve the simplex-constrained linear least-squares problem when the products of the Jacobian $A_o$ and its transpose with specified vectors may be computed by the calling program.



.. rubric:: Parameters:

.. list-table::
	:widths: 20 80

	*
		- data

		- holds private internal data

	*
		- status

		- 
		  is a scalar variable of type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that gives the entry and exit status from the package.
		  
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
                    The restriction n > 0 or requirement that a type
                    contains its relevant string 'coordinate',
                    'sparse_by_rows', 'sparse_by_columns',
                    'dense_by_rows' or 'dense_by_columns' has been
                    violated.
		  
		  * **-4**
                    The simple-bound constraints are inconsistent.
		  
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
		  
		  * **-18**
                    Too many iterations have been performed. This may
                    happen if control.maxit is too small, but may also
                    be symptomatic of a badly scaled problem.
		  
		  * **-19**
                    The CPU time limit has been reached. This may happen
                    if control.cpu_time_limit is too small, but may also
                    be symptomatic of a badly scaled problem.

		  * **2**
                    The product $A_ov$ of the design matrix
                    $A_o$ with a given output vector $v$ is
                    required from the user. The vector $v$ will be
                    stored in v and the product $A_ov$ must be
                    returned in p, status_eval should be set to 0, and
                    slls_solve_reverse_a_prod re-entered with all other
                    arguments unchanged. If the product cannot be
                    formed, v need not be set, but
                    slls_solve_reverse_a_prod should be re-entered with
                    eval_status set to a nonzero value.
		  
		  * **3**
                    The product $A_o^Tv$ of the transpose of the
                    design matrix $A_o$ with a given output
                    vector $v$ is required from the user. The
                    vector $v$ will be stored in v and the product
                    $A_o^Tv$ must be returned in p, status_eval
                    should be set to 0, and slls_solve_reverse_a_prod
                    re-entered with all other arguments unchanged. If
                    the product cannot be formed, v need not be set, but
                    slls_solve_reverse_a_prod should be re-entered with
                    eval_status set to a nonzero value.
		  
		  * **4**
                    The $j$-th column of the residual Jacobian $Av_o$ is 
                    required from the user, where index holds the 
                    value of $j$. The resulting **nonzeros** and their
                    correspinding row indices of the j-th column of $Av_o$ 
                    must be placed in p[0:lp-1] and ip[0:lp-1], 
                    respectively, with lp set accordingly. Additionally 
                    eval_status should be set to 0, and 
                    slls_solve_reverse_a_prod re-entered with all 
                    other arguments unchanged. If the column cannot be formed, 
                    p, nz_out and nz_out_end need not be set, but 
                    slls_solve_reverse_a_prod should be re-entered with 
                    eval_status set to a nonzero value.

		  * **5**
                    The product $A_ov$ of the design matrix
                    $A_o$ with a given sparse output vector
                    $v$ is required from the user. The nonzero
                    components of the vector $v$ will be stored as
                    entries iv[lvl-1:lvu-1] of v and
                    the product $A_ov$ must be returned in p,
                    status_eval should be set to 0, and
                    slls_solve_reverse_a_prod re-entered with all other
                    arguments unchanged; The remaining components of v
                    should be ignored. If the product cannot be formed,
                    v need not be set, but slls_solve_reverse_a_prod
                    should be re-entered with eval_status set to a
                    nonzero value.
		  
		  * **6**
                    A subset of the product $A_o^T v$ of the
                    transpose of the design matrix $A_o$ with a
                    given output vector $v$ is required from the
                    user. The vector $v$ will be stored in v and
                    components iv[lvl-1:lvu-1] of the
                    product $A_o^Tv$ must be returned in the
                    relevant components of p (the remaining components
                    should not be set), status_eval should be set to 0,
                    and slls_solve_reverse_a_prod re-entered with all
                    other arguments unchanged. If the product cannot be
                    formed, v need not be set, but
                    slls_solve_reverse_a_prod should be re-entered with
                    eval_status set to a nonzero value.
		  
		  * **7**
                    The product $P^{-1}v$ of the inverse of the
                    preconditioner $P$ with a given output vector
                    $v$ is required from the user. The vector
                    $v$ will be stored in v and the product
                    $P^{-1} v$ must be returned in p, status_eval
                    should be set to 0, and slls_solve_reverse_a_prod
                    re-entered with all other arguments unchanged. If
                    the product cannot be formed, v need not be set, but
                    slls_solve_reverse_a_prod should be re-entered with
                    eval_status set to a nonzero value. This value of
                    status can only occur if the user has set
                    control.preconditioner = 2.

	*
		- eval_status

		- is a scalar variable of type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that is used to indicate if the matrix products can be provided (see ``status`` above)

	*
		- n

		- is a scalar variable of type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that holds the number of variables

	*
		- o

		- is a scalar variable of type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that holds the number of residuals.

	*
		- m

		- is a scalar variable of type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that holds the number of cohorts.

	*
		- b

		- is a one-dimensional array of size o and type :ref:`rpc_<doxid-galahad__rpc_8h_>`, that holds the constant term $b$ in the residuals. The i-th component of b, i = 0, ... , o-1, contains $b_i$.

	*
		- regularization_weight

		- is a scalar of type :ref:`rpc_<doxid-galahad__rpc_8h_>`, that holds the non-negative regularization weight $\sigma \geq 0$.

	*
		- x

		- is a one-dimensional array of size n and type :ref:`rpc_<doxid-galahad__rpc_8h_>`, that holds the values $x$ of the optimization variables. The j-th component of x, j = 0, ... , n-1, contains $x_j$.

	*
		- y

		- is a one-dimensional array of size m and type :ref:`rpc_<doxid-galahad__rpc_8h_>`, that holds the values $y$ of the Lagrange multipliers. The i-th component of y, i = 0, ... , m-1, contains $y_j$.

	*
		- z

		- is a one-dimensional array of size n and type :ref:`rpc_<doxid-galahad__rpc_8h_>`, that holds the values $z$ of the dual variables. The j-th component of z, j = 0, ... , n-1, contains $z_j$.

	*
		- r

		- is a one-dimensional array of size m and type :ref:`rpc_<doxid-galahad__rpc_8h_>`, that holds the values of the residuals $r = A_o x - b$. The i-th component of r, i = 0, ... , o-1, contains $r_i$.

	*
		- g

		- is a one-dimensional array of size n and type :ref:`rpc_<doxid-galahad__rpc_8h_>`, that holds the values of the gradient $g = A_o^T W r$. The j-th component of g, j = 0, ... , n-1, contains $g_j$.

	*
		- x_stat

		- is a one-dimensional array of size n and type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that gives the optimal status of the problem variables. If x_stat(j) is negative, the variable $x_j$ most likely lies on its lower bound, if it is positive, it lies on its upper bound, and if it is zero, it lies between its bounds.

	*
		- v

		- is a one-dimensional array of size n and type :ref:`rpc_<doxid-galahad__rpc_8h_>`, that is used for reverse communication (see status=2-7 above for details).

	*
		- p

		- is a one-dimensional array of size n and type :ref:`rpc_<doxid-galahad__rpc_8h_>`, that is used for reverse communication (see status=2-7 above for details).

	*
		- iv

		- is a one-dimensional array of size n and type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that is used for reverse communication (see status=5-6 above for details).

	*
		- lvl

		- is a scalar of type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that is used for reverse communication (see status=5-6 above for details).

	*
		- lvu

		- is a scalar of type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that is used for reverse communication (see status=5-6 above for details).

	*
		- index

		- is a scalar of type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that is used for reverse communication (see status=4 above for details).

	*
		- ip

		- is a one-dimensional array of size n and type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that is used for reverse communication (see status=4 above for details).

	*
		- lp

		- is a scalar of type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that is used for reverse communication (see status=4 above for details).

	*
		- w

		- is an optional one-dimensional array of size o and type :ref:`rpc_<doxid-galahad__rpc_8h_>`, that holds the values $w$ of the weights on the residuals in the least-squares objective function. It need not be set if the weights are all ones, and in this case can be NULL.

	*
		- x_s

		- is an optional one-dimensional array of size n and type :ref:`rpc_<doxid-galahad__rpc_8h_>`, that holds the values $x_s$ of the shifts in the least-squares objective function. It need not be set if the shifts are all zeros, and in this case can be NULL.

.. index:: pair: function; slls_information
.. _doxid-galahad__slls_8h_1a457b8ee7c630715bcb43427f254b555f:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	void slls_information(void **data, struct :ref:`slls_inform_type<doxid-structslls__inform__type>`* inform, :ref:`ipc_<doxid-galahad__ipc_8h_>` *status)

Provides output information



.. rubric:: Parameters:

.. list-table::
	:widths: 20 80

	*
		- data

		- holds private internal data

	*
		- inform

		- is a struct containing output information (see :ref:`slls_inform_type <doxid-structslls__inform__type>`)

	*
		- status

		- 
		  is a scalar variable of type :ref:`ipc_<doxid-galahad__ipc_8h_>`, that gives the exit status from the package. Possible values are (currently):
		  
		  * **0**
                    The values were recorded successfully

.. index:: pair: function; slls_terminate
.. _doxid-galahad__slls_8h_1ade863ffb6b142bfce669729f56911ac1:

.. ref-code-block:: cpp
	:class: doxyrest-title-code-block

	void slls_terminate(
		void **data,
		struct :ref:`slls_control_type<doxid-structslls__control__type>`* control,
		struct :ref:`slls_inform_type<doxid-structslls__inform__type>`* inform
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

		- is a struct containing control information (see :ref:`slls_control_type <doxid-structslls__control__type>`)

	*
		- inform

		- is a struct containing output information (see :ref:`slls_inform_type <doxid-structslls__inform__type>`)

