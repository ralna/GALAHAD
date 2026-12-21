from galahad import lp
import numpy as np
import pytest


# test problem (as in test_lp.py):
# minimize f + g^T x subject to c_l <= A x <= c_u and x_l <= x <= x_u, where
# f = 1, g = ( 1, 2, 0 ), A = ( 2 1 0 ), c_l = ( 1, 2 ), c_u = ( 2, 2 ),
#                             ( 0 1 1 )
# -1 <= x_0 <= 1, x_1 is free and x_2 <= 2
n = 3
m = 2
infinity = float("inf")
f = 1.0
g = np.array([1.0, 2.0, 0.0])
A = np.array([[2.0, 1.0, 0.0], [0.0, 1.0, 1.0]])
c_l = np.array([1.0, 2.0])
c_u = np.array([2.0, 2.0])
x_l = np.array([-1.0, -infinity, -infinity])
x_u = np.array([1.0, infinity, 2.0])

# As x_1 = 2 - x_2 >= 0 and x_1 >= 1 - 2 x_0, the objective
# f + x_0 + 2 x_1 is minimized, uniquely, at x = ( 1/2, 0, 2 ), where the
# first constraint and the upper bound on x_2 are active. The multipliers
# satisfy g = A^T y + z with z_0 = z_1 = 0, so y = ( 1/2, 3/2 ) and
# z = ( 0, 0, -3/2 ), with y_0 >= 0 at a lower bound and z_2 <= 0 at an
# upper bound (y_1 may have either sign as c_l = c_u for the second
# constraint), and the optimal value is 3/2. The solution is
# nondegenerate, so all the solvers must find it
x_star = np.array([0.5, 0.0, 2.0])
y_star = np.array([0.5, 1.5])
z_star = np.array([0.0, 0.0, -1.5])
f_star = 1.5

# the solvers stop when their default stopping tolerances are met, and the
# interior-point solvers give x, y and z to about 1.0e-5, so compare with
# the tolerance eps^(1/4) used by the C test
tol = np.finfo(float).eps ** 0.25

SOLVERS = ['default', 'lpa', 'lpb', 'dlp']
A_STORAGE = ['coordinate', 'sparse_by_rows', 'sparse_by_columns', 'dense',
             'dense_by_columns']

def a_storage(A, A_type):
    # return A_type, A_ne, A_row, A_col, A_ptr, A_val for A in the given
    # storage scheme
    if A_type == 'dense':
        return A_type, A.size, None, None, None, A.ravel()
    if A_type == 'dense_by_columns':
        return A_type, A.size, None, None, None, A.ravel(order='F')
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

def unavailable(inform):
    # LP, or the solver it calls, could not find a linear solver (LPA, for
    # example, needs the HSL package LA04)
    return inform['status'] != 0 and any(
        i['status'] in (-26, -29) for i in
        [inform] + [inform[s + '_inform'] for s in SOLVERS[1:]])

def solve_twice(solver, A_type):
    # load the problem once and solve it twice, returning both results
    A_type, A_ne, A_row, A_col, A_ptr, A_val = a_storage(A, A_type)
    options = lp.initialize(solver)
    use_lapack(options)
    options['print_level'] = 0
    lp.load(n, m, A_type, A_ne, A_row, A_col, A_ptr, options)
    results = []
    for solve in range(2):
        x, c, y, z, x_stat, c_stat \
            = lp.solve_lp(n, m, f, g, A_ne, A_val, c_l, c_u, x_l, x_u,
                          np.zeros(n), np.zeros(m), np.zeros(n))
        inform = lp.information()
        results.append((x, c, y, z, x_stat, c_stat, inform))
    lp.terminate()
    if unavailable(results[0][6]):
        pytest.skip(f'{solver}: a required linear solver is unavailable')
    return results

@pytest.fixture(params=[(solver, A_type) for solver in SOLVERS
                        for A_type in A_STORAGE],
                ids=lambda p: f'{p[0]},A={p[1]}')
def solutions(request):
    solver, A_type = request.param
    return request.param, solve_twice(solver, A_type)


def test_lp_status(solutions):
    for x, c, y, z, x_stat, c_stat, inform in solutions[1]:
        assert inform['status'] == 0


def test_lp_solution(solutions):
    for x, c, y, z, x_stat, c_stat, inform in solutions[1]:
        assert inform['obj'] == pytest.approx(f + g @ x, rel=tol)
        assert c == pytest.approx(A @ x, abs=tol)
        assert x == pytest.approx(x_star, abs=tol)
        assert y == pytest.approx(y_star, abs=tol)
        assert z == pytest.approx(z_star, abs=tol)
        assert inform['obj'] == pytest.approx(f_star, rel=tol)
        assert list(x_stat) == [0, 0, 1]
        assert c_stat[0] < 0 and c_stat[1] != 0


def test_lp_solves_agree(solutions):
    # the second solve, after a single load, must reproduce the first
    first, second = solutions[1]
    for v1, v2 in zip(first[:4], second[:4]):
        assert v1 == pytest.approx(v2, abs=tol)


def test_lp_unknown_solver():
    # an unknown solver is rejected when LP is initialized
    with pytest.raises(ValueError):
        lp.initialize('unknown')
