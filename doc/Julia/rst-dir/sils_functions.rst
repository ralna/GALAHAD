callable functions
------------------

.. index:: pair: function; sils_initialize
.. _doxid-galahad__sils_8h_1adfa46fc519194d9acfbeccac4c5a1af3:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

        function sils_initialize(T, INT, data, control, status)

Set default control values and initialize private data

.. rubric:: Parameters:

.. list-table::
	:widths: 20 80

	*
		- data

		- holds private internal data

	*
		- control

		- is a structure containing control information (see :ref:`sils_control_type <doxid-structsils__control__type>`)

	*
		- status

		- is a scalar variable of type INT that gives the exit
		  status from the package. Possible values are
		  (currently):

		  * **0**
                    The values were recorded successfully

.. index:: pair: function; sils_reset_control
.. _doxid-galahad__sils_8h_1a34e5304b29c89525543cd512f426ac4f:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

        function sils_reset_control(T, INT, control, data, status)

Reset control parameters if required.

.. rubric:: Parameters:

.. list-table::
	:widths: 20 80

	*
		- control

		- is a structure whose members provide control parameters for the remaining procedures (see :ref:`sils_control_type <doxid-structsils__control__type>`)

	*
		- data

		- holds private internal data

	*
		- status

		- is a scalar variable of type INT that gives the exit
		  status from the package. Possible values are:

		  * **0**
                    The control parameters were reset.

.. index:: pair: function; sils_information
.. _doxid-galahad__sils_8h_1a27320b6d18c7508283cfb19dc8fecf37:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

        function sils_information(T, INT, data, ainfo, finfo, sinfo, status)

Provides output information

.. rubric:: Parameters:

.. list-table::
	:widths: 20 80

	*
		- data

		- holds private internal data

	*
		- ainfo

		- is a structure containing output information (see :ref:`sils_ainfo_type <doxid-structsils__ainfo__type>`)

	*
		- finfo

		- is a structure containing output information (see :ref:`sils_finfo_type <doxid-structsils__finfo__type>`)

	*
		- sinfo

		- is a structure containing output information (see :ref:`sils_sinfo_type <doxid-structsils__sinfo__type>`)

	*
		- status

		- is a scalar variable of type INT that gives the exit
		  status from the package. Possible values are
		  (currently):

		  * **0**
                    The values were recorded successfully

.. index:: pair: function; sils_finalize
.. _doxid-galahad__sils_8h_1aa862612cd37fce35b1d35bd6ad295d82:

.. ref-code-block:: julia
	:class: doxyrest-title-code-block

        function sils_finalize(T, INT, data, control, status)

Deallocate all internal private storage

.. rubric:: Parameters:

.. list-table::
	:widths: 20 80

	*
		- data

		- holds private internal data

	*
		- control

		- is a structure containing control information (see :ref:`sils_control_type <doxid-structsils__control__type>`)

	*
		- status

		- is a scalar variable of type INT that gives the exit
		  status from the package. Possible values are
		  (currently):

		  * **0**
                    The values were recorded successfully

		  * $\neq$ **0**
                    The Fortran STAT value of a deallocate statement that has failed
