libgalahad_src += files('dlp.F90')

galahad_qplib_packages += [['dlp', files('rundlp_qplib.F90')]]

libgalahad_c_src += files('C/dlp_ciface.F90')

libgalahad_cutest_src += files('usedlp.F90')

galahad_sif_packages += ['dlp']

galahad_tests += [['dlp', 'dlpt', files('dlpt.F90')],
                  ['dlp', 'dlpti', files('dlpti.F90')]]

galahad_c_tests += [['dlp', 'dlpt_c', files('C/dlpt.c')],
                    ['dlp', 'dlptf_c', files('C/dlptf.c')]]

galahad_examples += [['dlps', files('dlps.f90')]]
