libgalahad_src += files('qp.F90')

libgalahad_c_src += files('C/qp_ciface.F90')

galahad_qplib_packages += [['qp', files('runqp_qplib.F90')]]

libgalahad_cutest_src += files('useqp.F90')

galahad_sif_packages += ['qp']

galahad_tests += [['qp', 'qpt', files('qpt.F90')],
                  ['qp', 'qpti', files('qpti.F90')]]

galahad_c_tests += [['qp', 'qpt_c', files('C/qpt.c')],
                    ['qp', 'qptf_c', files('C/qptf.c')]]

galahad_examples += [['qps', files('qps.f90')]]
