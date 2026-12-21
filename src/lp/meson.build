libgalahad_src += files('lp.F90')

libgalahad_c_src += files('C/lp_ciface.F90')

libgalahad_python_src += [['lp', files('Python/lp_pyiface.c',
                                       '../presolve/Python/presolve_pyiface.c',
                                       '../lpa/Python/lpa_pyiface.c',
                                       '../lpb/Python/lpb_pyiface.c',
                                       '../dqp/Python/dqp_pyiface.c',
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

galahad_qplib_packages += [['lp', files('runlp_qplib.F90')]]

libgalahad_cutest_src += files('uselp.F90')

galahad_sif_packages += ['lp']

galahad_tests += [['lp', 'lpt', files('lpt.F90')],
                  ['lp', 'lpti', files('lpti.F90')]]

galahad_c_tests += [['lp', 'lpt_c', files('C/lpt.c')],
                    ['lp', 'lptf_c', files('C/lptf.c')]]

galahad_python_tests += [['lp', 'lp_py', files('Python/test_lp.py')]]

galahad_examples += [['lps', files('lps.f90')]]
