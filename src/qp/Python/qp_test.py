from galahad import qp
import numpy as np
import pytest


# test problem (as in test_qp.py):
# minimize f + g^T x + 1/2 x^T H x subject to c_l <= A x <= c_u and
# x_l <= x <= x_u, where
#                             ( 1 0 0 )
# f = 1, g = ( 0, 2, 0 ), H = ( 0 2 1 ),
#                             ( 0 1 3 )
# A = ( 2 1 0 ), c_l = ( 1, 2 ), c_u = ( 2, 2 ),
#     ( 0 1 1 )
# -1 <= x_0 <= 1, x_1 is free and x_2 <= 2
n = 3
m = 2
infinity = float("inf")
f = 1.0
g = np.array([0.0, 2.0, 0.0])
H = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 1.0], [0.0, 1.0, 3.0]])
A = np.array([[2.0, 1.0, 0.0], [0.0, 1.0, 1.0]])
c_l = np.array([1.0, 2.0])
c_u = np.array([2.0, 2.0])
x_l = np.array([-1.0, -infinity, -infinity])
x_u = np.array([1.0, infinity, 2.0])

# H is positive definite, so the problem is strictly convex and its
# minimizer is unique. Both constraints are active at their lower bounds
# and no bounds are active: solving H x + g = A^T y, 2 x_0 + x_1 = 1 and
# x_1 + x_2 = 2 gives x = ( 2, 9, 17 ) / 13 and y = ( 1, 60 ) / 13. Then x
# satisfies its bounds, y_0 >= 0 as needed at a lower bound (y_1 may have
# either sign as c_l = c_u for the second constraint), z = 0 and f = 165 / 26
x_star = np.array([2.0, 9.0, 17.0]) / 13.0
y_star = np.array([1.0, 60.0]) / 13.0
z_star = np.zeros(n)
f_star = 165.0 / 26.0

# the solvers stop when their default stopping tolerances are met, and the
# interior-point solvers (QPB in particular) give x, y and z to about
# 1.0e-5, so compare with the tolerance eps^(1/4) used by the C test
tol = np.finfo(float).eps ** 0.25

SOLVERS = ['default', 'qpa', 'qpb', 'cqp', 'dqp']
H_STORAGE = ['coordinate', 'sparse_by_rows', 'sparse_by_columns', 'dense']
A_STORAGE = ['coordinate', 'sparse_by_rows', 'sparse_by_columns', 'dense']

def h_storage(H, H_type):
    # return H_type, H_ne, H_row, H_col, H_ptr, H_val for the lower triangle
    # of H in the given storage scheme
    rows, cols = np.tril_indices(n)
    if H_type == 'dense':
        return H_type, len(rows), None, None, None, H[rows, cols]
    nz = H[rows, cols] != 0.0
    rows, cols = rows[nz], cols[nz]
    if H_type == 'coordinate':
        return H_type, len(rows), rows, cols, None, H[rows, cols]
    if H_type == 'sparse_by_columns':
        order = np.lexsort((rows, cols))
        rows, cols = rows[order], cols[order]
        ptr = np.r_[0, np.cumsum(np.bincount(cols, minlength=n))]
        return H_type, len(rows), rows, None, ptr, H[rows, cols]
    ptr = np.r_[0, np.cumsum(np.bincount(rows, minlength=n))]
    return H_type, len(rows), None, cols, ptr, H[rows, cols]

def a_storage(A, A_type):
    # return A_type, A_ne, A_row, A_col, A_ptr, A_val for A in the given
    # storage scheme
    if A_type == 'dense':
        return A_type, A.size, None, None, None, A.ravel()
    rows, cols = np.nonzero(A)
    if A_type == 'coordinate':
        return A_type, len(rows), rows, cols, None, A[rows, cols]
    if A_type == 'sparse_by_columns':
        order = np.lexsort((rows, cols))
        rows, cols = rows[order], cols[order]
        ptr = np.r_[0, np.cumsum(np.bincount(cols, minlength=n))]
        return A_type, len(rows), rows, None, ptr, A[rows, cols]
    ptr = np.r_[0, np.cumsum(np.bincount(rows, minlength=m))]
    return A_type, len(rows), None, cols, ptr, A[rows, cols]

def use_lapack(options):
    # use the LAPACK solver sytr for every symmetric and definite linear
    # system, rather than the defaults, which may not be available
    for key, value in options.items():
        if isinstance(value, dict):
            use_lapack(value)
        elif key in ('symmetric_linear_solver', 'definite_linear_solver'):
            options[key] = 'sytr'

def solve_twice(solver, H_type, H_ne, H_row, H_col, H_ptr, H_val, A_type):
    # load the problem once and solve it twice, returning both results
    A_type, A_ne, A_row, A_col, A_ptr, A_val = a_storage(A, A_type)
    options = qp.initialize(solver)
    use_lapack(options)
    options['print_level'] = 0
    qp.load(n, m, H_type, H_ne, H_row, H_col, H_ptr,
            A_type, A_ne, A_row, A_col, A_ptr, options)
    results = []
    for solve in range(2):
        x, c, y, z, x_stat, c_stat \
            = qp.solve_qp(n, m, f, g, H_ne, H_val, A_ne, A_val,
                          c_l, c_u, x_l, x_u, np.zeros(n), np.zeros(m),
                          np.zeros(n))
        inform = qp.information()
        results.append((x, c, y, z, x_stat, c_stat, inform))
    qp.terminate()
    return results

@pytest.fixture(params=[(solver, H_type, A_type) for solver in SOLVERS
                        for H_type in H_STORAGE for A_type in A_STORAGE],
                ids=lambda p: f'{p[0]},H={p[1]},A={p[2]}')
def solutions(request):
    solver, H_type, A_type = request.param
    return request.param, solve_twice(solver, *h_storage(H, H_type), A_type)


def test_qp_status(solutions):
    for x, c, y, z, x_stat, c_stat, inform in solutions[1]:
        assert inform['status'] == 0


def test_qp_solution(solutions):
    for x, c, y, z, x_stat, c_stat, inform in solutions[1]:
        assert inform['obj'] == pytest.approx(f + g @ x + 0.5 * x @ H @ x,
                                              rel=tol)
        assert c == pytest.approx(A @ x, abs=tol)
        assert x == pytest.approx(x_star, abs=tol)
        assert y == pytest.approx(y_star, abs=tol)
        assert z == pytest.approx(z_star, abs=tol)
        assert inform['obj'] == pytest.approx(f_star, rel=tol)
        assert np.all(x_stat == 0)
        assert np.all(c_stat < 0)


def test_qp_solves_agree(solutions):
    # the second solve, after a single load, must reproduce the first
    first, second = solutions[1]
    for v1, v2 in zip(first[:4], second[:4]):
        assert v1 == pytest.approx(v2, abs=tol)


# the convex option makes the default solver CQP, which must give the
# same solution
def test_qp_convex_default():
    options = qp.initialize()
    use_lapack(options)
    options['print_level'] = 0
    options['convex'] = True
    H_type, H_ne, H_row, H_col, H_ptr, H_val = h_storage(H, 'coordinate')
    A_type, A_ne, A_row, A_col, A_ptr, A_val = a_storage(A, 'coordinate')
    qp.load(n, m, H_type, H_ne, H_row, H_col, H_ptr,
            A_type, A_ne, A_row, A_col, A_ptr, options)
    x, c, y, z, x_stat, c_stat \
        = qp.solve_qp(n, m, f, g, H_ne, H_val, A_ne, A_val, c_l, c_u,
                      x_l, x_u, np.zeros(n), np.zeros(m), np.zeros(n))
    inform = qp.information()
    qp.terminate()
    assert inform['status'] == 0
    assert inform['cqp_inform']['iter'] > 0
    assert x == pytest.approx(x_star, abs=tol)
    assert inform['obj'] == pytest.approx(f_star, rel=tol)


# the problem with H = 0, a linear program, is solved by the default
# solver. As x_2 = 2 - x_1 <= 2, x_1 >= 0, and so the minimum value of
# f + 2 x_1 is 1, attained for x_1 = 0, x_2 = 2 and any 1/2 <= x_0 <= 1
def test_qp_zero_hessian():
    options = qp.initialize()
    use_lapack(options)
    options['print_level'] = 0
    A_type, A_ne, A_row, A_col, A_ptr, A_val = a_storage(A, 'coordinate')
    qp.load(n, m, 'zero', 0, None, None, None,
            A_type, A_ne, A_row, A_col, A_ptr, options)
    x, c, y, z, x_stat, c_stat \
        = qp.solve_qp(n, m, f, g, 0, None, A_ne, A_val, c_l, c_u,
                      x_l, x_u, np.zeros(n), np.zeros(m), np.zeros(n))
    inform = qp.information()
    qp.terminate()
    assert inform['status'] == 0
    assert inform['obj'] == pytest.approx(f + g @ x, rel=tol)
    assert inform['obj'] == pytest.approx(1.0, rel=tol)


def test_qp_unknown_solver():
    # an unknown solver is reported, with status -26, when the problem is
    # solved
    options = qp.initialize('unknown')
    options['print_level'] = 0
    H_type, H_ne, H_row, H_col, H_ptr, H_val = h_storage(H, 'coordinate')
    A_type, A_ne, A_row, A_col, A_ptr, A_val = a_storage(A, 'coordinate')
    qp.load(n, m, H_type, H_ne, H_row, H_col, H_ptr,
            A_type, A_ne, A_row, A_col, A_ptr, options)
    with pytest.warns(RuntimeWarning):
        qp.solve_qp(n, m, f, g, H_ne, H_val, A_ne, A_val, c_l, c_u,
                    x_l, x_u, np.zeros(n), np.zeros(m), np.zeros(n))
    inform = qp.information()
    qp.terminate()
    assert inform['status'] == -26
