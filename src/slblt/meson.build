libgalahad_src += files('slblt.F90')

libgalahad_cc_src += files('slblt_hugepage.c')

libgalahad_c_src += files('C/slblt_ciface.F90')

libgalahad_python_src += [['slblt', files('Python/slblt_pyiface.c',
                                          '../nodend/Python/nodend_pyiface.c')]]

galahad_tests += [['slblt', 'slbltt', files('slbltt.F90')],
                  ['slblt', 'slbltti', files('slbltti.F90')],
                  ['slblt', 'slblt_factort', files('slblt_factort.F90')]]

galahad_c_tests += [['slblt', 'slbltt_c', files('C/slbltt.c')],
                    ['slblt', 'slblttf_c', files('C/slblttf.c')]]

galahad_python_tests += [['slblt', 'slblt_py', files('Python/test_slblt.py')]]

galahad_examples += [['slblts', files('slblts.f90')]]
