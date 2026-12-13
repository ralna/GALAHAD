from galahad import slblt
import numpy as np
import pytest


# slblt solves A x = b for a symmetric matrix A, given its lower triangle,
# by factorizing A = P L B L^T P^T, or A = P L L^T P^T when
# options['posdef'] is True. solve_system overwrites b by x, and
# partial_solve_system solves one of P L x = b ('L'), B x = b ('D'),
# L^T P^T x = b ('U') or, after a positive-definite factorization,
# P L x = b ('S'), again in place. Both return b.

#      ( 2  3          )        (  8 )
#      ( 3     4     6 )        ( 45 )
#  A = (    4  1  5    ),   b = ( 31 ),   x = ( 1, 2, 3, 4, 5 ).
#      (       5       )        ( 15 )
#      (    6        1 )        ( 17 )

N = 5
NE = 7
ROW = np.array([0, 1, 1, 2, 2, 3, 4])
COL = np.array([0, 0, 4, 1, 2, 2, 4])
PTR = np.array([0, 1, 3, 5, 6, 7])
VAL = np.array([2.0, 3.0, 6.0, 4.0, 1.0, 5.0, 1.0])
ROWC = np.array([0, 1, 2, 4, 2, 3, 4])
PTRC = np.array([0, 2, 4, 6, 6, 7])
VALC = np.array([2.0, 3.0, 4.0, 6.0, 1.0, 5.0, 1.0])
DENSE = np.array([2.0, 3.0, 0.0, 0.0, 4.0, 1.0, 0.0,
                  0.0, 5.0, 0.0, 0.0, 6.0, 0.0, 0.0, 1.0])
RHS = np.array([8.0, 45.0, 31.0, 15.0, 17.0])
SOL = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
TOL = np.finfo(float).eps ** (1.0 / 3.0)


def quiet(options):
    options['print_level'] = -1
    options['error'] = -1
    options['warning'] = -1
    return options


@pytest.mark.parametrize("A_type, A_ne, A_row, A_col, A_ptr, A_val", [
    ('coordinate', NE, ROW, COL, None, VAL),
    ('sparse_by_rows', NE, None, COL, PTR, VAL),
    ('sparse_by_columns', NE, ROWC, None, PTRC, VALC),
    ('dense', 15, None, None, None, DENSE),
])
def test_storage_schemes(A_type, A_ne, A_row, A_col, A_ptr, A_val):
    options = quiet(slblt.initialize())
    slblt.analyse_matrix(N, A_type, A_ne, A_row, A_col, A_ptr, options)
    slblt.factorize_matrix(A_ne, A_val)
    x = slblt.solve_system(N, RHS.copy())
    assert np.max(np.abs(x - SOL)) < TOL
    x = RHS.copy()
    for part in ('L', 'd', 'U'):
        x = slblt.partial_solve_system(part, N, x)
    assert np.max(np.abs(x - SOL)) < TOL
    inform = slblt.information()
    assert inform['status'] >= 0
    slblt.terminate()


def test_positive_definite_diagonal():
    diag = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    options = quiet(slblt.initialize())
    options['posdef'] = True
    slblt.analyse_matrix(N, 'diagonal', N, None, None, None, options)
    slblt.factorize_matrix(N, diag)
    x = slblt.solve_system(N, diag * SOL)
    assert np.max(np.abs(x - SOL)) < TOL
    x = slblt.partial_solve_system('S', N, diag * SOL)
    x = slblt.partial_solve_system('U', N, x)
    assert np.max(np.abs(x - SOL)) < TOL
    slblt.terminate()


def test_unknown_storage_scheme():
    options = quiet(slblt.initialize())
    with pytest.raises(ValueError):
        slblt.analyse_matrix(N, 'unknown', NE, None, None, None, options)
    slblt.terminate()


def test_unrecognised_option():
    options = quiet(slblt.initialize())
    options['no_such_option'] = 1
    with pytest.raises(ValueError):
        slblt.analyse_matrix(N, 'coordinate', NE, ROW, COL, None, options)
    slblt.terminate()
