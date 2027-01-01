/* THIS VERSION: GALAHAD 5.6 - 2027-01-01 AT 12:56 GMT */
/* SPDX-License-Identifier: BSD-3-Clause */

/*  Memory helpers for SLBLT.

    galahad_slblt_hugepage:
    Ask the kernel to back a large array with transparent huge pages.
    Used by SLBLT for its frontal and contribution arrays: where huge pages
    are enabled in "madvise" mode (the default in many Linux
    distributions), the kernel otherwise uses ordinary pages, and the many
    page faults incurred when several threads allocate large fronts at once
    can dominate the factorization. The advice is only a hint, so failure
    is harmless and is ignored. Elsewhere this does nothing.

    galahad_slblt_release_memory:
    Return free memory to the operating system. Memory freed in the middle
    of the heap otherwise remains resident, so that the resident size of a
    multifrontal factorization, which frees many large contribution blocks
    in an irregular order, may be much larger than the memory in use. With
    the GNU C library this calls malloc_trim, which releases the free pages
    throughout the heap; elsewhere it does nothing.

    galahad_slblt_blas_threads:
    Set the number of threads used by the BLAS, and return the number used
    before. SLBLT calls this while its factorization runs several OpenMP
    threads, each of which calls the BLAS, since a BLAS that then starts
    threads of its own oversubscribes the processors. Only OpenBLAS is
    handled (the OpenMP build of OpenBLAS and MKL already use one thread
    inside an OpenMP parallel region, but the pthreads build of OpenBLAS
    does not); its functions are looked up at run time among the symbols
    visible to the program, so that no particular BLAS is required. If
    they are not found, or on systems without dlopen, nothing is done and
    -1 is returned.

    Nick Gould, for GALAHAD productions, December 2026 */

/*  madvise, MADV_HUGEPAGE and sysconf are not part of C99, and are hidden
    by strict -std=c99 unless the default (glibc) features are requested */

#if defined(__linux__) && !defined(_DEFAULT_SOURCE)
#define _DEFAULT_SOURCE
#endif

#include <stddef.h>
#include <stdint.h>
#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif
#if defined(__GLIBC__)
#include <malloc.h>
#endif
#if defined(__unix__) || defined(__APPLE__)
#define GALAHAD_SLBLT_DLOPEN
#include <dlfcn.h>
#endif

/*  a separate symbol for each precision and integer size, so that several
    GALAHAD libraries may be linked together */

#ifdef INTEGER_64
#ifdef REAL_32
#define galahad_slblt_hugepage galahad_slblt_hugepage_s_64
#define galahad_slblt_release_memory galahad_slblt_release_memory_s_64
#define galahad_slblt_blas_threads galahad_slblt_blas_threads_s_64
#elif REAL_128
#define galahad_slblt_hugepage galahad_slblt_hugepage_q_64
#define galahad_slblt_release_memory galahad_slblt_release_memory_q_64
#define galahad_slblt_blas_threads galahad_slblt_blas_threads_q_64
#else
#define galahad_slblt_hugepage galahad_slblt_hugepage_64
#define galahad_slblt_release_memory galahad_slblt_release_memory_64
#define galahad_slblt_blas_threads galahad_slblt_blas_threads_64
#endif
#else
#ifdef REAL_32
#define galahad_slblt_hugepage galahad_slblt_hugepage_s
#define galahad_slblt_release_memory galahad_slblt_release_memory_s
#define galahad_slblt_blas_threads galahad_slblt_blas_threads_s
#elif REAL_128
#define galahad_slblt_hugepage galahad_slblt_hugepage_q
#define galahad_slblt_release_memory galahad_slblt_release_memory_q
#define galahad_slblt_blas_threads galahad_slblt_blas_threads_q
#endif
#endif

/*  advise that the whole pages inside the nbytes bytes starting at addr
    be backed by huge pages */

void galahad_slblt_hugepage( void *addr, int64_t nbytes ) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
  long page = sysconf( _SC_PAGESIZE );
  uintptr_t first, last;
  if ( addr == NULL || nbytes <= 0 || page <= 0 ) return;
  first = (uintptr_t) addr;
  last = first + (uintptr_t) nbytes;
  first = ( ( first + (uintptr_t) page - 1 ) / (uintptr_t) page )
            * (uintptr_t) page;
  last = ( last / (uintptr_t) page ) * (uintptr_t) page;
  if ( last > first )
    (void) madvise( (void *) first, (size_t) ( last - first ),
                    MADV_HUGEPAGE );
#else
  (void) addr;
  (void) nbytes;
#endif
}

/*  return free memory to the operating system */

void galahad_slblt_release_memory( void ) {
#if defined(__GLIBC__)
  (void) malloc_trim( 0 );
#endif
}

/*  set the number of threads used by the BLAS to nthreads (if positive),
    and return the number used before, or -1 if this is not possible.
    OpenBLAS built with 64-bit integers may append 64_ to its names */

int galahad_slblt_blas_threads( int nthreads ) {
#if defined(GALAHAD_SLBLT_DLOPEN)
  static const char *get_names[] = { "openblas_get_num_threads",
                                     "openblas_get_num_threads64_" };
  static const char *set_names[] = { "openblas_set_num_threads",
                                     "openblas_set_num_threads64_" };
  int ( *get_threads )( void ) = NULL;
  void ( *set_threads )( int ) = NULL;
  int i, old = -1;
  void *handle = dlopen( NULL, RTLD_LAZY );
  if ( handle == NULL ) return -1;
  for ( i = 0; i < 2; i++ ) {
    *(void **) ( &get_threads ) = dlsym( handle, get_names[i] );
    *(void **) ( &set_threads ) = dlsym( handle, set_names[i] );
    if ( get_threads != NULL && set_threads != NULL ) break;
  }
  if ( get_threads != NULL && set_threads != NULL ) {
    old = get_threads( );
    if ( nthreads > 0 && nthreads != old ) set_threads( nthreads );
  }
  (void) dlclose( handle );
  return old;
#else
  (void) nthreads;
  return -1;
#endif
}
