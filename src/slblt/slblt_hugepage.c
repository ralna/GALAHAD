/* THIS VERSION: GALAHAD 5.6 - 2026-12-31 AT 11:41 GMT */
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

/*  a separate symbol for each precision and integer size, so that several
    GALAHAD libraries may be linked together */

#ifdef INTEGER_64
#ifdef REAL_32
#define galahad_slblt_hugepage galahad_slblt_hugepage_s_64
#define galahad_slblt_release_memory galahad_slblt_release_memory_s_64
#elif REAL_128
#define galahad_slblt_hugepage galahad_slblt_hugepage_q_64
#define galahad_slblt_release_memory galahad_slblt_release_memory_q_64
#else
#define galahad_slblt_hugepage galahad_slblt_hugepage_64
#define galahad_slblt_release_memory galahad_slblt_release_memory_64
#endif
#else
#ifdef REAL_32
#define galahad_slblt_hugepage galahad_slblt_hugepage_s
#define galahad_slblt_release_memory galahad_slblt_release_memory_s
#elif REAL_128
#define galahad_slblt_hugepage galahad_slblt_hugepage_q
#define galahad_slblt_release_memory galahad_slblt_release_memory_q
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
