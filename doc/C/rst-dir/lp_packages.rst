.. GALAHAD C Interface documentation master file
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.
   TODO:
   DLP - linear programming using a dual gradient-projection method <>

Linear Programming
------------------

**Release:** 1.0

**Date:** |today|

**Author:** `Jaroslav Fowkes <jaroslav.fowkes@stfc.ac.uk>`_ and `Nick Gould <nick.gould@stfc.ac.uk>`_

GALAHAD [1]_ is a suite of open-source routines for large-scale continuous
optimization.  Currently there are five packages designed to solve linear
programming problems, or to find a feasible point within a polyhedral
set (one defined by a finite number of linear inequalities).

.. toctree::
   :maxdepth: 1
   :caption: Contents
   :titlesonly:

   DLP - linear programming using a dual gradient-projection method <dlp>
   LP - a common interface to a variety of linear programming solvers <lp>
   LPA - linear programming using the simplex method <lpa>
   LPB - linear programming using an interior-point method <lpb>
   WCP - find a well-centered point within a polyhedral set <wcp>


References
^^^^^^^^^^

.. [1]
   Gould, N. I. M., Orban, D., & Toint, Ph. L. (2003). GALAHAD, a library of thread-safe Fortran 90 packages for large-scale nonlinear optimization. ACM Transactions on Mathematical Software (TOMS), 29(4), 353-372.
