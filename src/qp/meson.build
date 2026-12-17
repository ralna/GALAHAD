libgalahad_src += files('qp.F90')

libgalahad_c_src += files('C/qp_ciface.F90')

libgalahad_python_src += [['qp', files('Python/qp_pyiface.c',
                                       '../presolve/Python/presolve_pyiface.c',
                                       '../qpa/Python/qpa_pyiface.c',
                                       '../qpb/Python/qpb_pyiface.c',
                                       '../cqp/Python/cqp_pyiface.c',
                                       '../dqp/Python/dqp_pyiface.c',
                                       '../lsqp/Python/lsqp_pyiface.c',
                                       '../nodend/Python/nodend_pyiface.c',
                                       '../sbls/Python/sbls_pyiface.c',
                                       '../sls/Python/sls_pyiface.c',
                                       '../sils/Python/sils_pyiface.c',
                                       '../uls/Python/uls_pyiface.c',
                                       '../gls/Python/gls_pyiface.c',
                                       '../gltr/Python/gltr_pyiface.c',
                                       '../fit/Python/fit_pyiface.c',
                                       '../fdc/Python/fdc_pyiface.c',
                                       '../roots/Python/roots_pyiface.c',
                                       '../scu/Python/scu_pyiface.c',
                                       '../ir/Python/ir_pyiface.c',
                                       '../cro/Python/cro_pyiface.c',
                                       '../rpd/Python/rpd_pyiface.c',
                                       '../lms/Python/lms_pyiface.c')]]

galahad_qplib_packages += [['qp', files('runqp_qplib.F90')]]

libgalahad_cutest_src += files('useqp.F90')

galahad_sif_packages += ['qp']

galahad_tests += [['qp', 'qpt', files('qpt.F90')],
                  ['qp', 'qpti', files('qpti.F90')]]

galahad_c_tests += [['qp', 'qpt_c', files('C/qpt.c')],
                    ['qp', 'qptf_c', files('C/qptf.c')]]

galahad_python_tests += [['qp', 'qp_py', files('Python/test_qp.py')]]

galahad_examples += [['qps', files('qps.f90')]]
