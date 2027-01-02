libgalahad_src += files('mpi.F90')
libgalahad_cutest_dummy_src = files('cutest_dummy.F90')

if not libwsmp.found()
  libgalahad_single_src += files('wsmp.F90')
  libgalahad_double_src += files('wsmp.F90')
endif
libgalahad_quadruple_src += files('wsmp.F90')

if not libpardiso.found()
  libgalahad_single_src += files('pardiso.F90')
  libgalahad_double_src += files('pardiso.F90')
endif
libgalahad_quadruple_src += files('pardiso.F90')

libgalahad_single_src += files('spmf_enums.F90', 'pastixf_enums.F90')
libgalahad_double_src += files('spmf_enums.F90', 'pastixf_enums.F90')
if not (libpastixf.found() and libspmf.found())
  libgalahad_single_src += files('spmf.F90', 'pastixf.F90')
  libgalahad_double_src += files('spmf.F90', 'pastixf.F90')
endif
libgalahad_quadruple_src += files('spmf.F90', 'spmf_enums.F90', 'pastixf.F90', 'pastixf_enums.F90')

if not libsmumps.found()
  libgalahad_single_src += files('mumps.F90')
endif
if not libdmumps.found()
  libgalahad_double_src += files('mumps.F90')
endif
libgalahad_quadruple_src += files('mumps.F90')

if not (libblas_name == 'mkl_rt' or liblapack_name == 'mkl_rt')
  libgalahad_single_src += files('mkl_pardiso.F90')
  libgalahad_double_src += files('mkl_pardiso.F90')
endif
libgalahad_quadruple_src += files('mkl_pardiso.F90')


# external QP solvers used by the QP ubersolver: dummy versions are used if
# the libraries are not found (and always in quadruple precision). BPMPD,
# BQPD and the NAG library are only available in double precision (and
# BPMPD and BQPD are disabled with 64-bit integers in ../../meson.build),
# so their dummy versions are also always used in single precision

foreach stub : [[libbpmpd, 'dummy_bpmpd.F90'],
                [libbqpd, 'dummy_bqpd.F90'],
                [libnag, 'naglib.F90']]
  libgalahad_single_src += files(stub[1])
  if not stub[0].found()
    libgalahad_double_src += files(stub[1])
  endif
  libgalahad_quadruple_src += files(stub[1])
endforeach

foreach stub : [[libosqp, 'dummy_osqp.F90'],
                [libqpalm, 'dummy_qpalm.F90'],
                [libscs, 'dummy_scs.F90']]
  if not stub[0].found()
    libgalahad_single_src += files(stub[1])
    libgalahad_double_src += files(stub[1])
  endif
  libgalahad_quadruple_src += files(stub[1])
endforeach

# the HiGHS C API dummy is plain C and independent of the precision

if libhighs.found()
  libgalahad_quadruple_deps += libhighs
else
  libgalahad_cc_src += files('C/highs_c_api.c')
endif

# the CLP C API dummy is plain C and independent of the precision

if libclp.found()
  libgalahad_quadruple_deps += libclp
else
  libgalahad_cc_src += files('C/clp_c_api.c')
endif

# the SoPlex interface dummy is plain C and independent of the precision

if not libsoplex_found
  libgalahad_cc_src += files('C/galahad_soplex_dummy.c')
endif

# the PIQP interface dummy is plain C and independent of the precision

if not libpiqp_found
  libgalahad_cc_src += files('C/galahad_piqp_dummy.c')
endif

# the smf interface dummy is plain C and independent of the precision

if not libsmf_found
  libgalahad_cc_src += files('C/galahad_smf_dummy.c')
endif

if not libqpoases_found
  libgalahad_single_src += files('qpoases_f.F90')
  libgalahad_double_src += files('qpoases_f.F90')
endif
libgalahad_quadruple_src += files('qpoases_f.F90')
