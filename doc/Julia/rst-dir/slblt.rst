.. _doxid-index_slblt:

GALAHAD SLBLT package
=====================

.. module:: galahad.slblt

.. include:: ../../Python/slblt_intro.rst

.. include:: slblt_storage.rst

.. toctree::
	:hidden:

	slblt_functions.rst

introduction to function calls
------------------------------

To solve a given problem, functions from the slblt package must be
called in the following order:

* :ref:`slblt_initialize <doxid-galahad__slblt_8h_initialize>` - provide default control parameters and set up initial data structures

* :ref:`slblt_read_specfile <doxid-galahad__slblt_8h_read_specfile>` (optional) - override control values by reading replacement values from a file

* :ref:`slblt_analyse_matrix <doxid-galahad__slblt_8h_analyse_matrix>` - set up matrix data structures and analyse the structure to choose a suitable order for factorization

* :ref:`slblt_reset_control <doxid-galahad__slblt_8h_reset_control>` (optional) - possibly change control parameters if a sequence of problems are being solved

* :ref:`slblt_factorize_matrix <doxid-galahad__slblt_8h_factorize_matrix>` - form and factorize the matrix $A$

* one of

  * :ref:`slblt_solve_system <doxid-galahad__slblt_8h_solve_system>` - solve the linear system of equations $Ax=b$

  * :ref:`slblt_partial_solve_system <doxid-galahad__slblt_8h_partial_solve_system>` - solve a linear system $Mx=b$ involving one of the matrix factors $M$ of $A$

* :ref:`slblt_information <doxid-galahad__slblt_8h_information>` (optional) - recover information about the solution and solution process

* :ref:`slblt_terminate <doxid-galahad__slblt_8h_terminate>` - deallocate data structures

See the :ref:`examples <doxid-index_slblt_examples>` section for
illustrations of use.

The package also provides lower-level functions (``slblt_analyse``,
``slblt_factor``, ``slblt_solve``, ``slblt_free``, ...) that accept
matrices in co-ordinate or CSC (compressed sparse-column) format,
as inherited from the originating ``SSIDS`` package; these are
described in the Fortran documentation provided in
\$GALAHAD/doc/slblt.pdf.

.. include:: irt.rst

.. include:: slblt_functions.rst

available structures
--------------------

.. include :: struct_slblt_control_type.rst

.. include :: struct_slblt_inform_type.rst

|	:ref:`genindex`

.. _doxid-index_slblt_examples:

example calls
-------------

This is an example of how to use the package to solve a symmetric system of
linear equations; the code is available in
$GALAHAD/src/slblt/Julia/test_slblt.jl .
A variety of supported matrix storage formats are shown in the function
``test_slblt_high_level``, while ``test_slblt`` illustrates the
lower-level interface.

.. include :: ../../../src/slblt/Julia/test_slblt.jl
   :code: julia
