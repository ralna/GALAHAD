libgalahad_src += files('dlp.F90')

galahad_qplib_packages += [['dlp', files('rundlp_qplib.F90')]]

libgalahad_c_src += files('C/dlp_ciface.F90')

libgalahad_python_src += [['dlp', files('Python/dlp_pyiface.c',
                                        '../dqp/Python/dqp_pyiface.c',
                                        '../nodend/Python/nodend_pyiface.c',
                                        '../sls/Python/sls_pyiface.c',
                                        '../sbls/Python/sbls_pyiface.c',
                                        '../gltr/Python/gltr_pyiface.c',
                                        '../scu/Python/scu_pyiface.c',
                                        '../rpd/Python/rpd_pyiface.c',
                                        '../sils/Python/sils_pyiface.c',
                                        '../lms/Python/lms_pyiface.c',
                                        '../fdc/Python/fdc_pyiface.c',
                                        '../uls/Python/uls_pyiface.c',
                                        '../gls/Python/gls_pyiface.c')]]

libgalahad_cutest_src += files('usedlp.F90')

galahad_sif_packages += ['dlp']

galahad_tests += [['dlp', 'dlpt', files('dlpt.F90')],
                  ['dlp', 'dlpti', files('dlpti.F90')]]

galahad_c_tests += [['dlp', 'dlpt_c', files('C/dlpt.c')],
                    ['dlp', 'dlptf_c', files('C/dlptf.c')]]

galahad_python_tests += [['dlp', 'dlp_py', files('Python/test_dlp.py')]]

galahad_examples += [['dlps', files('dlps.f90')]]
