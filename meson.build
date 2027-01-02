project(
  'GALAHAD',
  'c', 'fortran',
  version: '5.5.5',
  license: 'BSD-3',
  meson_version: '>= 0.63.0',
  default_options: [
    'buildtype=release',
    'libdir=lib',
    'default_library=shared',
    'warning_level=0',
    'c_std=c99',
  ],
)

cc = meson.get_compiler('c')
fc = meson.get_compiler('fortran')
fc_compiler = find_program(fc.cmd_array())
fs = import('fs')
py = import('python').find_installation()
host_system = host_machine.system()

# Ensure --prefix is not the GALAHAD source root
if fs.is_samepath(get_option('prefix'), meson.project_source_root())
  error('The option --prefix must not be the GALAHAD source directory.')
endif

# Remove messages about deprecated Intel compilers
if cc.get_id() == 'intel'
  add_global_arguments('-diag-disable=10441', language : 'c')
  add_global_link_arguments('-diag-disable=10441', language : 'c')
endif
if cc.get_id() == 'intel-cl'
  add_global_arguments('/Qdiag-disable=10441', language : 'c')
  add_global_link_arguments('/Qdiag-disable=10441', language : 'c')
endif

# Recognise old non-standard double complex intrinsics
if fc.get_id() == 'nagfor'
  add_global_arguments('-dcfuns', language : 'fortran')
endif

# Silence gfortran's padding warning for the COMMON blocks that the BPMPD
# interface shares with the external BPMPD library; the default (padded)
# layout must be kept to match the library, so -fno-align-commons is wrong
add_global_arguments(fc.get_supported_arguments('-Wno-align-commons'),
                     language : 'fortran')

# Preprocessing
if fc.get_id() == 'intel-cl' or fc.get_id() == 'intel-llvm-cl'
  output_generator = '/Fi:@OUTPUT@'
else
  output_generator = ['-o', '@OUTPUT@']
endif

pp_options = []
pp_flag = []
if fc.get_id() == 'gcc' or fc.get_id() == 'llvm-flang'
  pp_flag += '-cpp'
  pp_options += ['-cpp', '-E']
elif fc.get_id() == 'intel' or fc.get_id() == 'intel-llvm'
  pp_flag += '-fpp'
  pp_options += ['-fpp', '-P']
elif fc.get_id() == 'intel-cl' or fc.get_id() == 'intel-llvm-cl'
  pp_flag += '/fpp'
  pp_options += ['/fpp', '/P']
elif fc.get_id() == 'nagfor'
  pp_flag += '-fpp'
  pp_options += ['-fpp', '-F']
elif fc.get_id() == 'nvidia_hpc'
  pp_flag += '-Mcpp'
  pp_options += ['-Mcpp', '-F']
endif

# Options
install_modules = get_option('modules')
int64 = get_option('int64')
build_ciface = get_option('ciface')
build_pythoniface = get_option('pythoniface')
build_single = get_option('single')
build_double = get_option('double')
build_quadruple = get_option('quadruple')
build_tests = get_option('tests')
build_examples = get_option('examples')
build_binaries = get_option('binaries')
build_openmp = get_option('openmp')

libblas_name = get_option('libblas')
liblapack_name = get_option('liblapack')
libhsl_name = get_option('libhsl')
libwsmp_name = get_option('libwsmp')
libpardiso_name = get_option('libpardiso')
libpastixf_name = get_option('libpastixf')
libspmf_name = get_option('libspmf')
libsmumps_name = get_option('libsmumps')
libdmumps_name = get_option('libdmumps')
libasl_name = get_option('libasl')
libcutest_single_name = get_option('libcutest_single')
libcutest_double_name = get_option('libcutest_double')
libcutest_quadruple_name = get_option('libcutest_quadruple')

libmumps_path = get_option('libmumps_path')
libblas_path = get_option('libblas_path')
liblapack_path = get_option('liblapack_path')
libhsl_path = get_option('libhsl_path')
libwsmp_path = get_option('libwsmp_path')
libpardiso_path = get_option('libpardiso_path')
libasl_path = get_option('libasl_path')
libpastixf_path = get_option('libpastixf_path')
libspmf_path = get_option('libspmf_path')
libcutest_path = get_option('libcutest_path')

libasl_include = include_directories(get_option('libasl_include'))
libhsl_modules = include_directories(get_option('libhsl_modules'))
libcutest_modules = include_directories(get_option('libcutest_modules'))

# Dependencies
libblas = fc.find_library(libblas_name, dirs : libblas_path, required : false)
liblapack = fc.find_library(liblapack_name, dirs : liblapack_path, required : false)
libhsl = fc.find_library(libhsl_name, dirs : libhsl_path, required : false)
libcutest_single = fc.find_library(libcutest_single_name, dirs : libcutest_path, required : false)
libcutest_double = fc.find_library(libcutest_double_name, dirs : libcutest_path, required : false)
libcutest_quadruple = fc.find_library(libcutest_quadruple_name, dirs : libcutest_path, required : false)
libwsmp = fc.find_library(libwsmp_name, dirs : libwsmp_path, required : false)
libpardiso = fc.find_library(libpardiso_name, dirs : libpardiso_path, required : false)
libpastixf = fc.find_library(libpastixf_name, dirs : libpastixf_path, required : false)
libspmf = fc.find_library(libspmf_name, dirs : libspmf_path, required : false)
libsmumps = fc.find_library(libsmumps_name, dirs : libmumps_path, required : false)
libdmumps = fc.find_library(libdmumps_name, dirs : libmumps_path, required : false)
libasl = fc.find_library(libasl_name, dirs : libasl_path, required : false)

# external QP solvers used by the QP ubersolver (stubs are used if absent)
libbpmpd_name = get_option('libbpmpd')
libbpmpd_path = get_option('libbpmpd_path')
libbqpd_name = get_option('libbqpd')
libbqpd_path = get_option('libbqpd_path')
libhighs_name = get_option('libhighs')
libhighs_path = get_option('libhighs_path')
libnag_name = get_option('libnag')
libnag_path = get_option('libnag_path')
libosqp_name = get_option('libosqp')
libosqp_path = get_option('libosqp_path')
libqpalm_name = get_option('libqpalm')
libqpalm_path = get_option('libqpalm_path')
libqpoases_name = get_option('libqpoases')
libqpoases_path = get_option('libqpoases_path')
libscs_name = get_option('libscs')
libscs_path = get_option('libscs_path')
libclp_name = get_option('libclp')
libclp_path = get_option('libclp_path')
libsoplex_name = get_option('libsoplex')
libsoplex_path = get_option('libsoplex_path')
libpiqp_name = get_option('libpiqp')
libpiqp_path = get_option('libpiqp_path')
libsmf_name = get_option('libsmf')
libsmf_path = get_option('libsmf_path')
libclarabel_name = get_option('libclarabel')
libclarabel_path = get_option('libclarabel_path')
libbpmpd = fc.find_library(libbpmpd_name, dirs : libbpmpd_path, required : false)
libbqpd = fc.find_library(libbqpd_name, dirs : libbqpd_path, required : false)
libhighs = fc.find_library(libhighs_name, dirs : libhighs_path, required : false)
libnag = fc.find_library(libnag_name, dirs : libnag_path, required : false)
libosqp = fc.find_library(libosqp_name, dirs : libosqp_path, required : false)
libqpalm = fc.find_library(libqpalm_name, dirs : libqpalm_path, required : false)
libqpoases = fc.find_library(libqpoases_name, dirs : libqpoases_path, required : false)
libscs = fc.find_library(libscs_name, dirs : libscs_path, required : false)
libclp = fc.find_library(libclp_name, dirs : libclp_path, required : false)
libsoplex = fc.find_library(libsoplex_name, dirs : libsoplex_path, required : false)
# the Debian/Ubuntu package names SoPlex's shared library libsoplexshared,
# but a SoPlex built from source with CMake names it libsoplex. If the
# default name is not found, try the other (shared only, as the package's
# static libsoplex.a is not position independent)
if not libsoplex.found() and libsoplex_name == 'soplexshared'
  libsoplex = fc.find_library('soplex', dirs : libsoplex_path,
                              required : false, static : false)
endif
libpiqp = fc.find_library(libpiqp_name, dirs : libpiqp_path, required : false)
libsmf = fc.find_library(libsmf_name, dirs : libsmf_path, required : false)

# The BPMPD and BQPD libraries are only available for double-precision reals
# and 32-bit integers, and the NAG library only for double-precision reals
# (NAG provides separate libraries for 32- and 64-bit integers). Their
# interfaces pass real and integer data and COMMON blocks of GALAHAD's kinds,
# so they are only linked with the double-precision library (and BPMPD and
# BQPD not at all with 64-bit integers); the dummy versions are used otherwise
if int64
  libbpmpd = dependency('', required : false)
  libbqpd = dependency('', required : false)
endif
libclarabel = fc.find_library(libclarabel_name, dirs : libclarabel_path, required : false)
libosqp_modules = include_directories(get_option('libosqp_modules'))
libqpalm_modules = include_directories(get_option('libqpalm_modules'))
libclarabel_include = include_directories(get_option('libclarabel_include'))
libsoplex_include = include_directories(get_option('libsoplex_include'))
libpiqp_include = include_directories(get_option('libpiqp_include'))
libsmf_include = include_directories(get_option('libsmf_include'))
lm = cc.find_library('m', required : false)
# dlopen and dlsym (in libdl for glibc before 2.34), used by SLBLT to find
# the OpenBLAS thread functions at run time
libdl = dependency('dl', required : false)

# Quadmath
if build_quadruple
  libquadmath = cc.find_library('quadmath', required : true)
else
  libquadmath = cc.find_library('quadmath', required : false)
endif

# METIS
if host_machine.system() == 'windows'
  add_global_arguments('-DUSE_GKREGEX', language : 'c')
else
  add_global_arguments('-D_POSIX_C_SOURCE=200112L', language : 'c')
endif
add_global_arguments('-DNDEBUG', language : 'c')

# OpenMP
if build_openmp
  if fc.get_id() == 'nvidia_hpc'
    add_global_arguments('-mp', language : 'fortran')
  elif fc.get_id() == 'nagfor'
    add_global_arguments('-openmp', language : 'fortran')
  elif fc.get_id() == 'gcc' or fc.get_id() == 'llvm-flang'
    add_global_arguments('-fopenmp', language : 'fortran')
  elif fc.get_id() == 'intel' or fc.get_id() == 'intel-llvm'
    add_global_arguments('-qopenmp', language : 'fortran')
  elif fc.get_id() == 'intel-cl' or fc.get_id() == 'intel-llvm-cl'
    add_global_arguments('/Qopenmp', language : 'fortran')
  endif

  if cc.get_id() == 'nvidia_hpc'
    add_global_arguments('-mp', language : 'c')
  elif cc.get_id() == 'gcc' or cc.get_id() == 'clang' or cc.get_id() == 'clang-cl'
    # Apple clang, the default C compiler on macOS, rejects -fopenmp; stop
    # here rather than half way through the compilation
    if not cc.has_argument('-fopenmp')
      error('The C compiler ' + cc.get_id() + ' ' + cc.version() +
            ' does not support -fopenmp. Select a C compiler with OpenMP' +
            ' support, for instance CC=gcc-15 with the Homebrew GCC on macOS,' +
            ' or configure GALAHAD without OpenMP with -Dopenmp=false.')
    endif
    add_global_arguments('-fopenmp', language : 'c')
  elif cc.get_id() == 'intel' or cc.get_id() == 'intel-llvm'
    add_global_arguments('-qopenmp', language : 'c')
  elif cc.get_id() == 'intel-cl' or cc.get_id() == 'intel-llvm-cl'
    add_global_arguments('/Qopenmp', language : 'c')
  endif

  lomp = '-lgomp'
  if cc.get_id() == 'intel' or cc.get_id() == 'intel-llvm'
    lomp = '-liomp5'
  endif
  if cc.get_id() == 'nvidia_hpc'
    lomp = '-lomp'
  endif
  if host_machine.system() == 'darwin' or host_machine.system() == 'freebsd'
    if cc.get_id() == 'clang'
      lomp = '-lomp'
    endif
  endif
  add_global_link_arguments(lomp, language : 'fortran')
  add_global_link_arguments(lomp, language : 'c')
endif

libgalahad_single_deps = [libsmumps, libcutest_single, libblas, liblapack,
                          libhsl, libwsmp, libpardiso, libpastixf, libspmf,
                          libasl, libhighs, libosqp, libqpalm,
                          libscs, libclarabel, libclp, libdl]

libgalahad_double_deps = [libdmumps, libcutest_double, libblas, liblapack,
                          libhsl, libwsmp, libpardiso, libpastixf, libspmf,
                          libasl, libbpmpd, libbqpd, libhighs, libnag, libosqp, libqpalm,
                          libscs, libclarabel, libclp, libdl]

libgalahad_quadruple_deps = [libcutest_quadruple, libhsl, libquadmath,
                             libdl]

# dependencies of the libraries that are linked into them, and so must not
# be linked again into programs that use them
libgalahad_single_private_deps = []
libgalahad_double_private_deps = []

# BLAS and LAPACK
libblas_src = []
liblapack_src = []

# Fortran files *.F90 or *.f90
libgalahad_src = []
libgalahad_single_src = []
libgalahad_double_src = []
libgalahad_quadruple_src = []

# Fortran files *.f
libgalahad_f_src = []

# Fortran files that contain programs and are precision dependent
galahad_binaries = []

# Fortran files that contain programs and are precision independent
galahad_multi_binaries = []

# Header files to install
galahad_headers = []

# Fortran files for the C interfaces
libgalahad_c_src = []
libgalahad_c_single_src = []
libgalahad_c_double_src = []
libgalahad_c_quadruple_src = []

# C files for the Python interfaces
libgalahad_python_src = []

# Files related to the AMPL interfaces
libgalahad_ampl_src = []
libgalahad_ampl_cc_src = []
galahad_ampl_headers = []

# Files related to the CUTEst interfaces
libgalahad_cutest_src = []

# Packages with a SIF interface (src/<package>/use<package>.F90), run by the
# generic driver src/run/run_sif.F90
galahad_sif_packages = []

# Packages with a QPLIB interface ([package, src/<package>/run<package>_qplib.F90]),
# run by the generic driver src/run/run_qplib.F90
galahad_qplib_packages = []

# C files required by GALAHAD
libgalahad_cc_src = []
libgalahad_link_whole = []

# Fortran examples and tests
galahad_examples = []
galahad_tests = []

# C examples and tests for the C interfaces
galahad_c_examples = []
galahad_c_tests = []

# Python tests for the Python interfaces
galahad_python_tests = []

# Environment of every test, so that a bare "meson test" passes: the tests
# that read the QPLIB example examples/ALLINIT.qplib find it through
# $GALAHAD, and SSIDS (selected by default) aborts unless the OpenMP
# variables OMP_CANCELLATION and OMP_PROC_BIND are both TRUE
add_test_setup('galahad',
               env : ['GALAHAD=' + meson.project_source_root(),
                      'OMP_CANCELLATION=TRUE',
                      'OMP_PROC_BIND=TRUE'],
               is_default : true)

# Folders that contain headers and Fortran modules
libgalahad_include = [include_directories('include'),
                      include_directories('src/dum/include'),
                      include_directories('src/external/metis4/include'),
                      include_directories('src/nodend/metis51/include'),
                      include_directories('src/nodend/metis52/include'),
                      include_directories('src/ampl')]
libgalahad_include = (libgalahad_include + libasl_include + libhsl_modules +
                      libcutest_modules + libosqp_modules + libqpalm_modules)

# HSL
if libhsl.found()
  add_global_arguments('-DLANCELOT_USE_MA57', language : 'fortran')
endif

extra_args_single = ['-DREAL_32']
extra_args_double = []
extra_args_quadruple = ['-DREAL_128']

# BLAS
if not libblas.found()
  extra_args_single += '-DGALAHAD_BLAS'
  extra_args_double += '-DGALAHAD_BLAS'
endif
extra_args_quadruple += '-DGALAHAD_BLAS'

# LAPACK
if not liblapack.found()
  extra_args_single += '-DGALAHAD_LAPACK'
  extra_args_double += '-DGALAHAD_LAPACK'
endif
extra_args_quadruple += '-DGALAHAD_LAPACK'

# MUMPS
if not libsmumps.found()
  extra_args_single += '-DDUMMY_SMUMPS'
endif
if not libdmumps.found()
  extra_args_double += '-DDUMMY_DMUMPS'
endif
extra_args_quadruple += '-DDUMMY_QMUMPS'

# MKL PARDISO
if not (libblas_name == 'mkl_rt' or liblapack_name == 'mkl_rt')
  extra_args_single += '-DDUMMY_MKL_PARDISO'
  extra_args_double += '-DDUMMY_MKL_PARDISO'
endif
extra_args_quadruple += '-DDUMMY_MKL_PARDISO'

# PARDISO
if not libpardiso.found()
  extra_args_single += '-DDUMMY_PARDISO'
  extra_args_double += '-DDUMMY_PARDISO'
endif
extra_args_quadruple += '-DDUMMY_PARDISO'

# PaStiX
if not (libpastixf.found() and libspmf.found())
  extra_args_single += '-DDUMMY_PASTIX'
  extra_args_double += '-DDUMMY_PASTIX'
endif
extra_args_quadruple += '-DDUMMY_PASTIX'

# WSMP
if not libwsmp.found()
  extra_args_single += '-DDUMMY_WSMP'
  extra_args_double += '-DDUMMY_WSMP'
endif
extra_args_quadruple += '-DDUMMY_WSMP'

# HSL
if not libhsl.found()
  extra_args_single += '-DDUMMY_HSL'
  extra_args_double += '-DDUMMY_HSL'
  extra_args_quadruple += '-DDUMMY_HSL'
endif
if libcutest_single.found()
  extra_args_single += '-DCUTEST_SHARED'
endif
if libcutest_double.found()
  extra_args_double += '-DCUTEST_SHARED'
endif
if libcutest_quadruple.found()
  extra_args_quadruple += '-DCUTEST_SHARED'
endif
if libasl.found()
  extra_args_single += '-DGALAHAD_AMPL'
  extra_args_double += '-DGALAHAD_AMPL'
endif

# Compilation with Meson (as opposed to the legacy make build)
extra_args_single += '-DGALAHAD_MESON'
extra_args_double += '-DGALAHAD_MESON'
extra_args_quadruple += '-DGALAHAD_MESON'

# MPI
extra_args_single += '-DDUMMY_MPI'
extra_args_double += '-DDUMMY_MPI'
extra_args_quadruple += '-DDUMMY_MPI'

# Clarabel is called through the C interface in src/external/clarabel, which
# needs the header clarabel.h; a dummy version is compiled otherwise (and
# always in quadruple precision)
if libclarabel.found() and cc.has_header('clarabel.h', include_directories : libclarabel_include)
  libgalahad_include += libclarabel_include
else
  extra_args_single += '-DDUMMY_CLARABEL'
  extra_args_double += '-DDUMMY_CLARABEL'
endif

# SoPlex is C++, and is called through the C interface in src/external/soplex,
# which is only compiled if the library and its header soplex.h are found (a
# dummy is used otherwise). Code inlined from SoPlex's headers also needs
# zlib and GMP. The interface passes C ints and doubles, so the library
# is used by every precision
libsoplex_found = false
if libsoplex.found()
  add_languages('cpp', required : true, native : false)
  cpp = meson.get_compiler('cpp')
  if cpp.has_header('soplex.h', include_directories : libsoplex_include)
    libsoplex_found = true
    libsoplex_deps = [libsoplex,
                      dependency('zlib', required : false),
                      cpp.find_library('gmp', required : false)]
    libgalahad_include += libsoplex_include
    # the C++ code inlined from the headers of SoPlex and of the C++
    # standard library is not exported from the libraries, where the linker
    # allows this
    if cpp.has_link_argument('-Wl,--exclude-libs,libgalahad_soplex_cpp.a')
      add_global_link_arguments('-Wl,--exclude-libs,libgalahad_soplex_cpp.a',
                                language : 'cpp')
    endif
    libgalahad_single_deps += libsoplex_deps
    libgalahad_double_deps += libsoplex_deps
    libgalahad_quadruple_deps += libsoplex_deps
  endif
endif

# PIQP is called through the C interface in src/external/piqp, which is only
# compiled if the library and its header piqp_c/piqp.h are found (a dummy is
# used otherwise). The interface passes C ints and doubles, so the library
# is used by every precision
libpiqp_found = false
if libpiqp.found() and cc.has_header('piqp_c/piqp.h', include_directories : libpiqp_include)
  libpiqp_found = true
  libgalahad_include += libpiqp_include
  libgalahad_single_deps += libpiqp
  libgalahad_double_deps += libpiqp
  libgalahad_quadruple_deps += libpiqp
endif

# smf is called by SLS through the C interface in src/external/smf, which is
# only compiled if the library and its header smf/smf_c.h are found (a dummy
# is used otherwise). smf only handles double-precision reals and 32-bit
# integers; SLS copies the matrix to 32-bit indices, and reports smf as
# unavailable in single and quadruple precision. The C interface is compiled
# into every library, so the library is linked into each of them
libsmf_found = false
if libsmf.found() and cc.has_header('smf/smf_c.h', include_directories : libsmf_include)
  libsmf_found = true
  libgalahad_include += libsmf_include
  libgalahad_single_deps += libsmf
  libgalahad_double_deps += libsmf
  libgalahad_quadruple_deps += libsmf
endif

# qpOASES is C++, and is called through the C++ interface in
# src/external/qpoases, which is only compiled if the library is found (a
# dummy is used otherwise). The data are converted to and from the types of
# qpOASES, so the library is used by the single and double precision
# libraries, but not by the quadruple one, which uses the dummy. qpOASES
# uses int_t = int when built with CMake, but int_t = long when built with
# its makefile under Linux. Which is used is found by linking a program that
# calls a qpOASES procedure with int_t arguments, with weak substitutes for
# the BLAS and LAPACK procedures that qpOASES might need. The program is
# then linked without the substitutes, to check that these procedures are
# available (GALAHAD's own BLAS and LAPACK do not provide them under their
# usual names), as they are if qpOASES contains its own replacements for
# them, as it does when built with CMake. These replacements must not be
# used instead of the BLAS and LAPACK procedures that GALAHAD needs, so
# qpOASES is linked only into the GALAHAD libraries, and its symbols are not
# exported from them, where the linker allows this
libqpoases_found = false
libqpoases_args = []
if libqpoases.found()
  add_languages('cpp', required : true, native : false)
  cpp = meson.get_compiler('cpp')
  qpoases_check = '''
#include <qpOASES/QProblem.hpp>
int main( void ) {
  qpOASES::QProblem qp( 1, 1 );
  return 0;
}
'''
  qpoases_stubs = '''
extern "C" {
  void __attribute__((weak)) dgemm_( void ) {}
  void __attribute__((weak)) dpotrf_( void ) {}
  void __attribute__((weak)) dtrcon_( void ) {}
  void __attribute__((weak)) dtrtrs_( void ) {}
}
'''
  qpoases_check_inc = include_directories('src/external/qpoases/include')
  qpoases_long_args = ['-DQPOASES_LONG_INTEGERS', '-D__USE_LONG_INTEGERS__',
                       '-D__USE_LONG_FINTS__']
  qpoases_int_type = ''
  if cpp.links(qpoases_stubs + qpoases_check,
               name : 'qpOASES with int_t = int',
               dependencies : [libqpoases, libhsl],
               include_directories : qpoases_check_inc)
    qpoases_int_type = 'int'
    qpoases_check_args = []
  elif cpp.links(qpoases_stubs + qpoases_check,
                 name : 'qpOASES with int_t = long',
                 args : qpoases_long_args,
                 dependencies : [libqpoases, libhsl],
                 include_directories : qpoases_check_inc)
    qpoases_int_type = 'long'
    qpoases_check_args = qpoases_long_args
  endif
  if qpoases_int_type == ''
    warning('qpOASES was found, but a program calling it could not be ' +
            'linked; the qpOASES dummy will be used')
  elif not cpp.links(qpoases_check,
                     name : 'qpOASES with BLAS and LAPACK',
                     args : qpoases_check_args,
                     dependencies : [libqpoases, libhsl, liblapack, libblas],
                     include_directories : qpoases_check_inc)
    warning('qpOASES needs the BLAS and LAPACK procedures dgemm, dpotrf, ' +
            'dtrcon and dtrtrs, which were not found (see ' +
            'src/external/qpoases/README.qpoases); the qpOASES dummy will ' +
            'be used')
  else
    libqpoases_found = true
    if qpoases_int_type == 'long'
      libqpoases_args = ['-DQPOASES_LONG_INTEGERS']
      extra_args_single += libqpoases_args
      extra_args_double += libqpoases_args
    endif
  endif
endif
if libqpoases_found
  libgalahad_single_private_deps += libqpoases
  libgalahad_double_private_deps += libqpoases
  foreach lib : ['libgalahad_qpoases_cpp.a', 'libqpOASES.a']
    if cpp.has_link_argument('-Wl,--exclude-libs,' + lib)
      add_global_link_arguments('-Wl,--exclude-libs,' + lib,
                                language : 'cpp')
    endif
  endforeach
endif

# Libraries that contain C++ code are linked by the C++ compiler, which
# then also needs the OpenMP runtime library
if build_openmp and (libsoplex_found or libqpoases_found)
  add_global_link_arguments(lomp, language : 'cpp')
endif

# Compile GALAHAD with 64-bit integer
if int64
  extra_args_single += '-DINTEGER_64'
  extra_args_double += '-DINTEGER_64'
  extra_args_quadruple += '-DINTEGER_64'
endif

# Sources
subdir('bin')
subdir('include')
subdir('src/clock')
subdir('src/common')
subdir('src/copyright')
subdir('src/cutest_functions')
subdir('src/dum')
subdir('src/external')
subdir('src/kinds')
subdir('src/smt')
subdir('src/sort')
subdir('src/specfile')
subdir('src/space')
subdir('src/string')
subdir('src/symbols')

subdir('src/amd')
subdir('src/ampl')
subdir('src/arc')
subdir('src/band')
subdir('src/bgo')
subdir('src/blls')
subdir('src/bllsb')
subdir('src/bnls')
subdir('src/bqp')
subdir('src/bqpb')
subdir('src/bsc')
subdir('src/buildspec')
subdir('src/cdqp')
subdir('src/check')
subdir('src/checkpoint')
subdir('src/clls')
subdir('src/convert')
subdir('src/cqp')
subdir('src/cro')
subdir('src/demo')
subdir('src/dgo')
subdir('src/dlp')
subdir('src/dps')
subdir('src/dqp')
subdir('src/eqp')
subdir('src/extend')
subdir('src/fdc')
subdir('src/fdh')
subdir('src/filter')
subdir('src/filtrane')
subdir('src/fit')
subdir('src/forthcoming/expo')
subdir('src/glrt')
subdir('src/gls')
subdir('src/gltr')
subdir('src/hash')
subdir('src/icfs')
subdir('src/ir')
subdir('src/l1qp')
subdir('src/l2rt')
subdir('src/lancelot')
subdir('src/lancelot_simple')
subdir('src/lapack')
subdir('src/lhs')
subdir('src/lls')
subdir('src/llsr')
subdir('src/llst')
subdir('src/lms')
subdir('src/lmt')
subdir('src/lp')
subdir('src/lpa')
subdir('src/lpb')
subdir('src/lpqp')
subdir('src/lsp')
subdir('src/lsqp')
# subdir('src/lsrb')
subdir('src/lsrt')
subdir('src/lstr')
subdir('src/lusol')
subdir('src/miqr')
subdir('src/mo')
subdir('src/mop')
subdir('src/ms')
subdir('src/mu')
subdir('src/nlpt')
subdir('src/nls')
subdir('src/nodend')
subdir('src/norms')
subdir('src/nrek')
subdir('src/oblivion')
subdir('src/opt')
subdir('src/presolve')
subdir('src/problem')
subdir('src/psls')
subdir('src/ptrans')
subdir('src/qp')
subdir('src/qpa')
subdir('src/qpb')
subdir('src/qpc')
subdir('src/qpd')
subdir('src/qpp')
subdir('src/qpt')
subdir('src/rand')
subdir('src/reverse')
subdir('src/rb')
subdir('src/roots')
subdir('src/rpd')
subdir('src/rqs')
subdir('src/sbls')
subdir('src/scale')
subdir('src/scu')
subdir('src/sec')
subdir('src/sha')
subdir('src/sils')
subdir('src/slblt')
subdir('src/slls')
subdir('src/sllsb')
subdir('src/sls')
subdir('src/snls')
subdir('src/ssls')
subdir('src/svt')
subdir('src/tools')
subdir('src/topology')
subdir('src/trans')
subdir('src/trb')
subdir('src/trek')
subdir('src/trs')
subdir('src/tru')
subdir('src/ugo')
subdir('src/uls')
subdir('src/userdata')
subdir('src/version')
subdir('src/wcp')

# Libraries
if build_single
  gen_single = generator(fc_compiler,
                         output : 'single_@BASENAME@.f90',
                         arguments : pp_options + extra_args_single +
                                     ['-I', '@CURRENT_SOURCE_DIR@/include',
                                      '-I', '@CURRENT_SOURCE_DIR@/src/dum/include',
                                      '@INPUT@'] + output_generator)

  gen_f_single = generator(fc_compiler,
                           output : 'single_@BASENAME@.f',
                           arguments : pp_options + extra_args_single +
                                       ['-I', '@CURRENT_SOURCE_DIR@/include',
                                        '-I', '@CURRENT_SOURCE_DIR@/src/dum/include',
                                        '@INPUT@'] + output_generator)

  to_process_single = [libgalahad_src, libgalahad_single_src]
  if build_ciface
    to_process_single += libgalahad_c_src
    to_process_single += libgalahad_c_single_src
  endif
  if libcutest_single.found()
    to_process_single += libgalahad_cutest_src
  else
    to_process_single += libgalahad_cutest_dummy_src
  endif
  # if libcutest_single.found() and libasl.found()
  #   to_process_single += libgalahad_ampl_src
  # endif
  pp_sources_single = gen_single.process(to_process_single)

  to_process_f_single = [libgalahad_f_src]
  if to_process_f_single == [[]]
    pp_sources_f_single = []
  else
    pp_sources_f_single = gen_f_single.process(to_process_f_single)
  endif

  sources_single = [pp_sources_single, pp_sources_f_single, libgalahad_cc_src]
  # if libcutest_single.found() and libasl.found()
  #   sources_single += libgalahad_ampl_cc_src
  #   galahad_headers += galahad_ampl_headers
  # endif

  libgalahad_single_name = 'galahad_single'
  if int64
    libgalahad_single_name += '_64'
  endif

  libgalahad_single = library(libgalahad_single_name,
                              sources : sources_single,
                              dependencies : libgalahad_single_deps +
                                             libgalahad_single_private_deps,
                              link_whole : libgalahad_link_whole,
                              fortran_args : extra_args_single,
                              c_args : extra_args_single,
                              include_directories: libgalahad_include,
                              install : true)
endif

if build_double
  gen_double = generator(fc_compiler,
                         output : 'double_@BASENAME@.f90',
                         arguments : pp_options + extra_args_double +
                                     ['-I', '@CURRENT_SOURCE_DIR@/include',
                                      '-I', '@CURRENT_SOURCE_DIR@/src/dum/include',
                                      '@INPUT@'] + output_generator)

  gen_f_double = generator(fc_compiler,
                           output : 'double_@BASENAME@.f',
                           arguments : pp_options + extra_args_double +
                                       ['-I', '@CURRENT_SOURCE_DIR@/include',
                                        '-I', '@CURRENT_SOURCE_DIR@/src/dum/include',
                                        '@INPUT@'] + output_generator)

  to_process_double = [libgalahad_src, libgalahad_double_src]
  if build_ciface
    to_process_double += libgalahad_c_src
    to_process_double += libgalahad_c_double_src
  endif
  if libcutest_double.found()
    to_process_double += libgalahad_cutest_src
  else
    to_process_double += libgalahad_cutest_dummy_src
  endif
  if libcutest_double.found() and libasl.found()
    to_process_double += libgalahad_ampl_src
  endif
  pp_sources_double = gen_double.process(to_process_double)

  to_process_f_double = [libgalahad_f_src]
  if to_process_f_double == [[]]
    pp_sources_f_double = []
  else
    pp_sources_f_double = gen_f_double.process(to_process_f_double)
  endif

  sources_double = [pp_sources_double, pp_sources_f_double, libgalahad_cc_src]
  if libcutest_single.found() and libasl.found()
    sources_double += libgalahad_ampl_cc_src
    galahad_headers += galahad_ampl_headers
  endif

  libgalahad_double_name = 'galahad_double'
  if int64
    libgalahad_double_name += '_64'
  endif

  libgalahad_double = library(libgalahad_double_name,
                              sources : sources_double,
                              dependencies : libgalahad_double_deps +
                                             libgalahad_double_private_deps,
                              link_whole : libgalahad_link_whole,
                              fortran_args : extra_args_double,
                              c_args : extra_args_double,
                              include_directories: libgalahad_include,
                              install : true)
endif

if build_quadruple
  gen_quadruple = generator(fc_compiler,
                            output : 'quadruple_@BASENAME@.f90',
                            arguments : pp_options + extra_args_quadruple +
                                        ['-I', '@CURRENT_SOURCE_DIR@/include',
                                         '-I', '@CURRENT_SOURCE_DIR@/src/dum/include',
                                         '@INPUT@'] + output_generator)

  gen_f_quadruple = generator(fc_compiler,
                              output : 'quadruple_@BASENAME@.f',
                              arguments : pp_options + extra_args_quadruple +
                                          ['-I', '@CURRENT_SOURCE_DIR@/include',
                                           '-I', '@CURRENT_SOURCE_DIR@/src/dum/include',
                                           '@INPUT@'] + output_generator)

  to_process_quadruple = [libgalahad_src, libgalahad_quadruple_src]
  if build_ciface
    to_process_quadruple += libgalahad_c_src
    to_process_quadruple += libgalahad_c_quadruple_src
  endif
  if libcutest_quadruple.found()
    to_process_quadruple += libgalahad_cutest_src
  else
    to_process_quadruple += libgalahad_cutest_dummy_src
  endif
  pp_sources_quadruple = gen_quadruple.process(to_process_quadruple)

  to_process_f_quadruple = [libgalahad_f_src]
  if to_process_f_quadruple == [[]]
    pp_sources_f_quadruple = []
  else
    pp_sources_f_quadruple = gen_f_quadruple.process(to_process_f_quadruple)
  endif

  sources_quadruple = [pp_sources_quadruple, pp_sources_f_quadruple, libgalahad_cc_src]

  libgalahad_quadruple_name = 'galahad_quadruple'
  if int64
    libgalahad_quadruple_name += '_64'
  endif

  libgalahad_quadruple = library(libgalahad_quadruple_name,
                                 sources : sources_quadruple,
                                 dependencies : libgalahad_quadruple_deps,
                                 link_whole : libgalahad_link_whole,
                                 fortran_args : extra_args_quadruple,
                                 c_args : extra_args_quadruple,
                                 include_directories: libgalahad_include,
                                 install : true)
endif

# Python interface
if build_pythoniface and build_ciface and build_double and (not int64)
  incdir_numpy = run_command(py,
    ['-c', 'import numpy; print(numpy.get_include())'],
    check : true
  ).stdout().strip()

  # patch PATH on windows to allow libgalahad_double.dll to be found
  py.install_sources('src/__init__.py',
                     subdir : 'galahad',
                     pure: false)

  # compile and install python interfaces
  foreach interface: libgalahad_python_src
    name = interface[0]
    file = interface[1]

    py.extension_module(name,
                        sources : file,
                        link_with : libgalahad_double,
                        link_language : 'c',
                        include_directories : libgalahad_include + incdir_numpy,
                        subdir : 'galahad',
                        install : true)
  endforeach
endif

# Binaries (suffixed by _64 with 64-bit integers, like the libraries)
if build_binaries
  binaries_suffix = int64 ? '_64' : ''

  binaries_precisions = []
  if build_single
    binaries_precisions += [['single', gen_single, libgalahad_single,
                             libcutest_single.found(), [libhsl]]]
  endif
  if build_double
    binaries_precisions += [['double', gen_double, libgalahad_double,
                             libcutest_double.found(), [libhsl]]]
  endif
  if build_quadruple
    binaries_precisions += [['quadruple', gen_quadruple, libgalahad_quadruple,
                             libcutest_quadruple.found(), [libhsl, libquadmath]]]
  endif

  galahad_qplib_drivers = []
  foreach package: galahad_qplib_packages
    galahad_qplib_drivers += package[1]
  endforeach

  # Tests of run_qplib_<precision> and run_sif_<precision> on the examples, run
  # by src/run/run_test.py. Each entry is [package, problem, spec, statuses].
  # spec is the section of a specfile asking for a solution file ('' if the
  # driver writes none), and statuses are the accepted values of the first
  # status printed ('' to accept any, or if the driver prints none)
  galahad_qplib_tests = [['bqp', 'BQPBAND', 'RUNBQP', '0'],
                         ['bqpb', 'BQPBAND', 'RUNBQPB', '0'],
                         ['cdqp', 'QPBAND', 'RUNCDQP', '0'],
                         ['cqp', 'QPBAND', 'RUNCQP', '0'],
                         ['dlp', 'LPBAND', 'RUNDLP', '0'],
                         ['dqp', 'QPBAND', 'RUNDQP', '0'],
                         ['l1qp', 'QPBAND', 'RUNL1QP', '0'],
                         ['lpa', 'LPBAND', 'RUNLPA', '0,-29'],
                         ['lp', 'LPBAND', 'RUNLP', '0'],
                         ['lpb', 'LPBAND', 'RUNLPB', '0'],
                         ['qp', 'QPBAND', 'RUNQP', '0'],
                         ['qpa', 'QPBAND', 'RUNQPA', '0'],
                         ['qpb', 'QPBAND', 'RUNQPB', '0'],
                         ['qpc', 'QPBAND', 'RUNQPC', '0']]

  # LANCELOT needs problems decoded for it (L_<problem>, sifdecoder -p 0)
  galahad_sif_tests = [['arc', 'ALLINITU', 'RUNARC', ''],
                       ['bgo', 'CAMEL6', 'RUNBGO', ''],
                       ['blls', 'CLUSTER', 'RUNBLLS', '0'],
                       ['bllsb', 'AQP', 'RUNBLLSB', '0'],
                       ['bnls', 'MGH09', 'RUNBNLS', ''],
                       ['bqp', 'BQPBAND', 'RUNBQP', '0'],
                       ['bqpb', 'BQPBAND', 'RUNBQPB', '0'],
                       ['cdqp', 'QPBAND', 'RUNCDQP', '0'],
                       ['clls', 'AQP', 'RUNCLLS', '0'],
                       ['cqp', 'QPBAND', 'RUNCQP', '0'],
                       ['demo', 'ALLINITU', '', ''],
                       ['dgo', 'CAMEL6', 'RUNDGO', ''],
                       ['dlp', 'LPBAND', 'RUNDLP', '0'],
                       ['dps', 'ALLINITU', '', ''],
                       ['dqp', 'QPBAND', 'RUNDQP', '0'],
                       ['eqp', 'AQP', 'RUNEQP', '0'],
                       ['expo', 'CLUSTER', 'RUNEXPO', ''],
                       ['fdh', 'ALLINITU', 'RUNFDH', ''],
                       ['filtrane', 'CLUSTER', 'RUNFILTRANE', ''],
                       ['glrt', 'ALLINITU', '', ''],
                       ['gltr', 'ALLINITU', '', ''],
                       ['l1qp', 'QPBAND', 'RUNL1QP', '0'],
                       ['l2rt', 'ALLINITU', 'RUNL2RT', ''],
                       ['lancelot', 'L_ALLINITC', 'RUNLANCELOT', ''],
                       ['lancelot_steering', 'L_ALLINITC', 'RUNLANCELOT', ''],
                       ['lls', 'AQP', 'RUNLLS', '0'],
                       ['lpa', 'LPBAND', 'RUNLPA', '0,-29'],
                       ['lp', 'LPBAND', 'RUNLP', '0'],
                       ['lpb', 'LPBAND', 'RUNLPB', '0'],
                       ['lpqp', 'AQP', '', ''],
                       ['lsrt', 'ALLINITU', 'RUNLSRT', ''],
                       ['lstr', 'ALLINITU', 'RUNLSTR', ''],
                       ['miqr', 'AQP', 'RUNMIQR', '0'],
                       ['nls', 'MGH09', 'RUNNLS', ''],
                       ['nodend', 'QPBAND', '', ''],
                       ['nrek', 'ALLINITU', '', ''],
                       ['presolve', 'QPBAND', '', ''],
                       ['qp', 'QPBAND', 'RUNQP', '0'],
                       ['qpa', 'QPBAND', 'RUNQPA', '0'],
                       ['qpb', 'QPBAND', 'RUNQPB', '0'],
                       ['qpc', 'QPBAND', 'RUNQPC', '0'],
                       ['rqs', 'ALLINITU', '', ''],
                       ['sbls', 'AQP', 'RUNSBLS', '0'],
                       ['sha', 'ALLINITU', 'RUNSHA', ''],
                       ['sils', 'AQP', 'RUNSILS', '0,-26'],
                       ['slls', 'AQP', 'RUNSLLS', '0'],
                       ['sllsb', 'AQP', 'RUNSLLSB', '0'],
                       ['sls', 'AQP', 'RUNSLS', '0'],
                       ['snls', 'MGH09', 'RUNSNLS', ''],
                       ['ssls', 'AQP', 'RUNSSLS', '0'],
                       ['trb', 'ALLINIT', 'RUNTRB', ''],
                       ['trek', 'ALLINITU', '', ''],
                       ['trs', 'ALLINITU', '', ''],
                       ['tru', 'ALLINITU', 'RUNTRU', ''],
                       ['ugo', 'ALLINITU', 'RUNUGO', ''],
                       ['wcp', 'QPBAND', 'RUNWCP', '0']]

  # The SIF examples are decoded by sifdecoder (from SIFDecode), if found, and
  # compiled into the shared libraries loaded by run_sif_<precision>.
  #
  # These tests are not run with 64-bit integers. sifdecoder writes ELFUN,
  # GROUP and RANGE with default INTEGERs and LOGICALs, so they would have to
  # be compiled with -fdefault-integer-8 (or -i8), which also makes the
  # default LOGICAL 8 bytes long. But a 64-bit-integer CUTEst (meson
  # -Dint64=true, which only defines INTEGER_64) passes the evaluation flag
  # of ELFUN as a default-integer literal (CALL ELFUN_r( ..., 1, ifstat ) and
  # so on), and DERIVS (GROUP) and TRANSP (RANGE) as default LOGICALs, all 4
  # bytes long. ELFUN then reads garbage as its flag and evaluates nothing
  # (the Hessian of QPBAND is zero, for example), and RANGE and GROUP may
  # read .TRUE. for .FALSE. Supporting this properly needs 64-bit-integer
  # variants of SIFDecode and CUTEst
  run_test = files('src/run/run_test.py')
  sifdecoder = find_program('sifdecoder', required : false)

  foreach val: binaries_precisions
    precision = val[0]
    gen_precision = val[1]
    libgalahad_precision = val[2]
    cutest_found = val[3]
    deps_binaries = val[4]

    # The QPLIB drivers are subroutines when GALAHAD_MESON is defined
    run_qplib = executable('run_qplib_' + precision + binaries_suffix,
               gen_precision.process(files('src/run/run_qplib.F90') + galahad_qplib_drivers),
               dependencies : deps_binaries,
               link_with : libgalahad_precision,
               include_directories: libgalahad_include,
               install : true)

    if build_tests
      foreach val_test: galahad_qplib_tests
        args_test = ['run']
        if val_test[2] != ''
          args_test += ['--spec', val_test[2]]
        endif
        if val_test[3] != ''
          args_test += ['--status', val_test[3]]
        endif
        test('run_qplib_' + val_test[0] + '_' + precision, py,
             args : [run_test] + args_test +
                    [run_qplib, val_test[0], files('examples/' + val_test[1] + '.qplib')],
             suite : ['run', 'qplib', precision])
      endforeach
      # an unknown package is rejected, with the list of the known ones
      test('run_qplib_unknown_' + precision, py,
           args : [run_test, 'reject', run_qplib, 'unknown_package'],
           suite : ['run', 'qplib', precision])
    endif

    if cutest_found
      run_sif = executable('run_sif_' + precision + binaries_suffix,
                           gen_precision.process(files('src/run/run_sif.F90')),
                           dependencies : deps_binaries,
                           link_with : libgalahad_precision,
                           include_directories: libgalahad_include,
                           install : true)

      # the package name is checked before the SIF library is loaded, so no
      # library is needed to check that an unknown package is rejected
      if build_tests
        test('run_sif_unknown_' + precision, py,
             args : [run_test, 'reject', run_sif, 'unknown_package', 'none.so'],
             suite : ['run', 'sif', precision])
      endif

      if build_tests and sifdecoder.found() and not int64
        sif_problems = {}
        foreach val_test: galahad_sif_tests
          problem = val_test[1]
          if problem not in sif_problems
            lancelot = problem.startswith('L_')
            sif_file = lancelot ? problem.substring(2) : problem
            tag = 'sif_' + problem + '_' + precision
            decoded = custom_target(tag,
                                    input : 'examples/' + sif_file + '.SIF',
                                    output : [tag + '_ELFUN.f', tag + '_GROUP.f',
                                              tag + '_RANGE.f', tag + '_OUTSDIF.d'],
                                    command : [py, run_test, 'decode', sifdecoder,
                                               precision, lancelot ? 'true' : 'false',
                                               '@INPUT@', '@OUTPUT0@', '@OUTPUT1@',
                                               '@OUTPUT2@', '@OUTPUT3@'])
            libsif = shared_module(tag, decoded[0], decoded[1], decoded[2])
            sif_problems += {problem: [libsif, decoded[3]]}
          endif
        endforeach

        foreach val_test: galahad_sif_tests
          args_test = ['run']
          if val_test[2] != ''
            args_test += ['--spec', val_test[2]]
          endif
          if val_test[3] != ''
            args_test += ['--status', val_test[3]]
          endif
          test('run_sif_' + val_test[0] + '_' + precision, py,
               args : [run_test] + args_test +
                      [run_sif, val_test[0]] + sif_problems[val_test[1]],
               suite : ['run', 'sif', precision],
               timeout : 120)
        endforeach
      endif
    endif

    foreach binary: galahad_binaries
      binname = binary[0]
      binfile = binary[1]
      executable(binname + '_' + precision + binaries_suffix, gen_precision.process(binfile),
                 dependencies : deps_binaries,
                 link_with : libgalahad_precision,
                 include_directories: libgalahad_include,
                 install : true)
    endforeach
  endforeach

  if build_double
    foreach binary: galahad_multi_binaries
      binname = binary[0]
      binfile = binary[1]
      pp_binfile = gen_double.process(binfile)
      executable(binname + binaries_suffix, pp_binfile,
                 link_with : libgalahad_double,
                 include_directories: libgalahad_include,
                 install : true)
    endforeach
  endif
endif

# Headers
install_headers(galahad_headers)

# Fortran modules
if install_modules
  meson.add_install_script(script_modules)
endif

# Precisions
precisions = []
if build_single
  precisions += [['single', extra_args_single, libgalahad_single]]
endif
if build_double
  precisions += [['double', extra_args_double, libgalahad_double]]
endif
if build_quadruple
  precisions += [['quadruple', extra_args_quadruple, libgalahad_quadruple]]
endif

# Fortran tests
if build_tests

  fortran_tests_folder = 'tests/Fortran'

  foreach test: galahad_tests
    foreach val: precisions
      precision = val[0]
      args_precision = val[1]
      libgalahad_precision = val[2]
      package = test[0]
      name = test[1] + '_' + precision
      file = test[2]

      if precision == 'single'
        deps_tests = libgalahad_single_deps
        pp_file = gen_single.process(file)
      endif
      if precision == 'double'
        deps_tests = libgalahad_double_deps
        pp_file = gen_double.process(file)
      endif
      if precision == 'quadruple'
        deps_tests = libgalahad_quadruple_deps
        pp_file = gen_quadruple.process(file)
      endif

      if not (name == 'croti_single' or name == 'croti_quadruple')
        test(name,
             executable(name, pp_file,
                        link_with : libgalahad_precision,
                        dependencies : deps_tests,
                        include_directories: libgalahad_include,
                        install : true,
                        install_dir : fortran_tests_folder),
             suite : [package, precision, 'fortran'],
             is_parallel : false)
      endif
    endforeach
  endforeach
endif

# C tests
if build_tests and build_ciface

  c_tests_folder = 'tests/C'

  foreach test: galahad_c_tests
    foreach val: precisions
      precision = val[0]
      args_precision = val[1]
      libgalahad_precision = val[2]
      package = test[0]
      name = test[1] + '_' + precision
      file = test[2]
      test(name,
           executable(name, file,
                      c_args : args_precision,
                      link_with : libgalahad_precision,
                      dependencies : [lm, libquadmath],
                      include_directories : libgalahad_include,
                      install : true,
                      install_dir : c_tests_folder),
           suite : [package, precision, 'C'],
           is_parallel : false)
    endforeach
  endforeach
endif

# Python tests
if build_tests and build_pythoniface and build_ciface and build_double and (not int64) and (host_system != 'windows')

  # The scripts test_<package>.py only print their results; the unit tests
  # <package>_test.py check them, and are run with pytest when it is available
  pytest_found = run_command(py, '-c', 'import pytest',
                             check : false).returncode() == 0
  if not pytest_found
    warning('pytest was not found, so the Python unit tests ' +
            '<package>_test.py will not be run')
  endif
  pytest_packages = []

  foreach test: galahad_python_tests
    package = test[0]
    name = test[1]
    file = test[2]
    test(name,
         py,
         args : file,
         suite : [package, 'Python'],
         env : ['PYTHONPATH=' + py.get_install_dir()],
         is_parallel : false)

    pytest_file = join_paths('src', package, 'Python', package + '_test.py')
    if pytest_found and package not in pytest_packages and fs.exists(pytest_file)
      pytest_packages += package
      test(package + '_pytest',
           py,
           args : ['-m', 'pytest', '-q', '-p', 'no:cacheprovider',
                   files(pytest_file)],
           suite : [package, 'Python'],
           env : ['PYTHONPATH=' + py.get_install_dir(),
                  'PYTHONDONTWRITEBYTECODE=1'],
           is_parallel : false)
    endif
  endforeach
endif

# Fortran examples
if build_examples and build_double and (not int64)

  fortran_examples_folder = 'examples/Fortran'

  foreach example: galahad_examples
    name = example[0]
    file = example[1]
    executable(name, file,
               link_with : libgalahad_double,
               dependencies : libgalahad_double_deps,
               include_directories : libgalahad_include,
               install : true,
               install_dir : fortran_examples_folder)
  endforeach
endif

# C examples
if build_examples and build_ciface

  c_examples_folder = 'examples/C'

  foreach example: galahad_c_examples
    foreach val: precisions
      precision = val[0]
      args_precision = val[1]
      libgalahad_precision = val[2]
      name = example[0] + '_' + precision
      file = example[1]
      executable(name, file,
                 c_args : args_precision,
                 link_with : libgalahad_precision,
                 dependencies : [lm, libquadmath],
                 include_directories : libgalahad_include,
                 install : true,
                 install_dir : c_examples_folder)
    endforeach
  endforeach
endif
