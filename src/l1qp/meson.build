libgalahad_src += files('l1qp.F90')

libgalahad_c_src += files('C/l1qp_ciface.F90')

libgalahad_cutest_src += files('usel1qp.F90')

galahad_cutest_binaries += [['runl1qp_sif', files('runl1qp_sif.F90')]]

galahad_tests += [['l1qp', 'l1qpt', files('l1qpt.F90')],
                  ['l1qp', 'l1qpti', files('l1qpti.F90')]]

galahad_c_tests += [['l1qp', 'l1qpt_c', files('C/l1qpt.c')],
                    ['l1qp', 'l1qptf_c', files('C/l1qptf.c')]]

galahad_examples += [['l1qps', files('l1qps.f90')]]
