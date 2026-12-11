galahad_qplib_packages += [['l1qp', files('runl1qp_qplib.F90')]]

libgalahad_src += files('l1qp.F90')

libgalahad_c_src += files('C/l1qp_ciface.F90')

libgalahad_python_src += [['l1qp', files('Python/l1qp_pyiface.c',
                                         '../lpqp/Python/lpqp_pyiface.c',
                                         '../cqp/Python/cqp_pyiface.c',
                                         '../dqp/Python/dqp_pyiface.c',
                                         '../nodend/Python/nodend_pyiface.c',
                                         '../sbls/Python/sbls_pyiface.c',
                                         '../sls/Python/sls_pyiface.c',
                                         '../uls/Python/uls_pyiface.c',
                                         '../roots/Python/roots_pyiface.c',
                                         '../sils/Python/sils_pyiface.c',
                                         '../gls/Python/gls_pyiface.c',
                                         '../gltr/Python/gltr_pyiface.c',
                                         '../fdc/Python/fdc_pyiface.c',
                                         '../scu/Python/scu_pyiface.c',
                                         '../fit/Python/fit_pyiface.c',
                                         '../ir/Python/ir_pyiface.c',
                                         '../cro/Python/cro_pyiface.c',
                                         '../rpd/Python/rpd_pyiface.c',
                                         '../lms/Python/lms_pyiface.c',)]]

libgalahad_cutest_src += files('usel1qp.F90')

galahad_sif_packages += ['l1qp']

galahad_tests += [['l1qp', 'l1qpt', files('l1qpt.F90')],
                  ['l1qp', 'l1qpti', files('l1qpti.F90')]]

galahad_c_tests += [['l1qp', 'l1qpt_c', files('C/l1qpt.c')],
                    ['l1qp', 'l1qptf_c', files('C/l1qptf.c')]]

galahad_python_tests += [['l1qp', 'l1qp_py', files('Python/test_l1qp.py')]]

galahad_examples += [['l1qps', files('l1qps.f90')]]
