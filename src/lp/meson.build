libgalahad_src += files('lp.F90')

libgalahad_c_src += files('C/lp_ciface.F90')

galahad_qplib_packages += [['lp', files('runlp_qplib.F90')]]

libgalahad_cutest_src += files('uselp.F90')

galahad_sif_packages += ['lp']

galahad_tests += [['lp', 'lpt', files('lpt.F90')],
                  ['lp', 'lpti', files('lpti.F90')]]

galahad_c_tests += [['lp', 'lpt_c', files('C/lpt.c')],
                    ['lp', 'lptf_c', files('C/lptf.c')]]

galahad_examples += [['lps', files('lps.f90')]]
