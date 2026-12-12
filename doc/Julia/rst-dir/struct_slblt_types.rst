.. index:: pair: struct; slblt_control_type
.. index:: pair: struct; slblt_inform_type
.. _doxid-structslblt__controlinform:

.. _details-structslblt__options:

slblt_control_type and slblt_inform_type structures
---------------------------------------------------

.. toctree::
	:hidden:

.. ref-code-block:: julia
	:class: doxyrest-overview-code-block

        struct slblt_control_type{T,INT}
          array_base::INT
          print_level::INT
          out::INT
          error::INT
          warning::INT
          ordering::INT
          nemin::INT
          ignore_numa::Bool
          max_load_inbalance::Float32
          scaling::INT
          small_subtree_threshold::Int64
          block_size::INT
          action::Bool
          pivot_method::INT
          absolute_pivot_tolerance::T
          relative_pivot_tolerance::T
          nodend_control::nodend_control_type{INT}
          multiplier::T
          min_loadbalance::Float32
          failed_pivot_method::INT
        end

        struct slblt_inform_type{T,INT}
          status::INT
          matrix_dup::INT
          matrix_missing_diag::INT
          matrix_outrange::INT
          matrix_rank::INT
          maxdepth::INT
          maxfront::INT
          maxsupernode::INT
          num_delay::INT
          num_factor::Int64
          num_flops::Int64
          num_neg::INT
          num_sup::INT
          num_two::INT
          alloc_status::INT
          bad_alloc::NTuple{81,Cchar}
          nodend_inform::nodend_inform_type{T,INT}
          not_first_pass::INT
          not_second_pass::INT
          nparts::INT
          flops::Int64
        end

detailed documentation
----------------------

SLBLT package control and inform derived types as Julia structures.
See the Fortran documentation for details of the individual components.
