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
                        'clp/clp.F90')

# Clarabel is called through a C interface (a dummy if Clarabel is not found)

libgalahad_cc_src += files('clarabel/galahad_clarabel.c')

# qpOASES is C++, and is called through a C interface that is only compiled
# if the library is found

if libqpoases.found()
  add_languages('cpp', required : true, native : false)
  libgalahad_single_src += files('qpoases/qpoases_f_interface.F90',
                                 'qpoases/qpoases_c_interface.cpp')
  libgalahad_double_src += files('qpoases/qpoases_f_interface.F90',
                                 'qpoases/qpoases_c_interface.cpp')
  libgalahad_include += include_directories('qpoases/include')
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
                  ['clp', 'clpt', files('clp/clpt.F90')]]

