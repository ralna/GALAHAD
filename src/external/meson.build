subdir('hsl')
subdir('metis4')

libgalahad_src += files('mkl_pardiso/mkl_pardiso_interface.F90', 
                        'mumps/mumps_types.F90',
                        'pastix/spmf_interfaces.F90', 
                        'pastix/pastixf_interfaces.F90')

galahad_tests += [['mkl_pardiso', 'mkl_pardisot', files('mkl_pardiso/mkl_pardisot.F90')],
                  ['mumps', 'mumpst', files('mumps/mumpst.F90')],
                  ['pardiso', 'pardisot', files('pardiso/pardisot.F90')],
                  ['wsmp', 'wsmpt', files('wsmp/wsmpt.F90')],
                  ['pastix', 'pastixt', files('pastix/pastixt.F90')]]

# interfaces to the external QP solvers used by the QP ubersolver. If a
# solver is not found, a dummy version (see src/dum) is used instead

libgalahad_src += files('bpmpd/bpmpd.F90',
                        'bqpd/bqpd.F90',
                        'bqpd/bqpd_gdotx.F90',
                        'highs/highs_interface.F90',
                        'highs/highs.F90',
                        'naglib/naglib_interface.F90',
                        'osqp/osqp.F90',
                        'qpalm/qpalm.F90',
                        'qpoases/qpoases_types.F90',
                        'qpoases/qpoases.F90',
                        'scs/scs_types.F90',
                        'scs/scs_fortran.F90',
                        'scs/scs.F90',
                        'clarabel/clarabel.F90',
                        'clp/clp.F90',
                        'soplex/soplex.F90',
                        'piqp/piqp.F90')

# Clarabel is called through a C interface (a dummy if Clarabel is not found)

libgalahad_cc_src += files('clarabel/galahad_clarabel.c')

# PIQP is called through a C interface that is only compiled if the library
# is found (a dummy is used otherwise)

if libpiqp_found
  libgalahad_cc_src += files('piqp/galahad_piqp.c')
endif

# smf is called by SLS through a C interface that is only compiled if the
# library is found (a dummy is used otherwise)

if libsmf_found
  libgalahad_cc_src += files('smf/galahad_smf.c')
endif

# SoPlex is C++, and is called through a C interface that is only compiled
# if the library is found (a dummy is used otherwise). It is compiled
# separately, without the implicit include directories, as the file
# 'version' at the top of the source tree would otherwise hide the C++
# standard header <version>, and is then linked into each library. Its
# symbols (including the SoPlex code inlined from its headers) are hidden,
# so that the libraries do not export them

if libsoplex_found
  libgalahad_soplex_cpp = static_library('galahad_soplex_cpp',
                                         'soplex/galahad_soplex.cpp',
                                         dependencies : libsoplex_deps,
                                         include_directories : libsoplex_include,
                                         implicit_include_directories : false,
                                         gnu_symbol_visibility : 'hidden',
                                         pic : true)
  libgalahad_link_whole += libgalahad_soplex_cpp
endif

# qpOASES is C++, and is called through a C++ interface with C linkage that
# is only compiled if the library is found (a dummy is used otherwise). The
# interface passes data with the types of qpOASES (see the top-level
# meson.build), and is compiled separately, for the same reasons as that to
# SoPlex, and then linked into the single and double precision libraries

if libqpoases_found
  libgalahad_qpoases_cpp = static_library('galahad_qpoases_cpp',
                                          'qpoases/qpoases_c_interface.cpp',
                                          include_directories : include_directories('qpoases/include'),
                                          implicit_include_directories : false,
                                          cpp_args : libqpoases_args,
                                          gnu_symbol_visibility : 'hidden',
                                          pic : true)
  libgalahad_single_src += files('qpoases/qpoases_f_interface.F90')
  libgalahad_double_src += files('qpoases/qpoases_f_interface.F90')
  libgalahad_qpoases_dep = declare_dependency(link_whole : libgalahad_qpoases_cpp)
  libgalahad_single_private_deps += libgalahad_qpoases_dep
  libgalahad_double_private_deps += libgalahad_qpoases_dep
endif

galahad_tests += [['bpmpd', 'bpmpdt', files('bpmpd/bpmpdt.F90')],
                  ['bqpd', 'bqpdt', files('bqpd/bqpdt.F90')],
                  ['highs', 'highst', files('highs/highst.F90')],
                  ['naglib', 'e04nqt', files('naglib/e04nqt.F90')],
                  ['osqp', 'osqpt', files('osqp/osqpt.F90')],
                  ['qpalm', 'qpalmt', files('qpalm/qpalmt.F90')],
                  ['qpoases', 'qpoasest', files('qpoases/qpoasest.F90')],
                  ['scs', 'scst', files('scs/scst.F90')],
                  ['clarabel', 'clarabelt', files('clarabel/clarabelt.F90')],
                  ['clp', 'clpt', files('clp/clpt.F90')],
                  ['soplex', 'soplext', files('soplex/soplext.F90')],
                  ['piqp', 'piqpt', files('piqp/piqpt.F90')]]

