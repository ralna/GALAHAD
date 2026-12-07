from galahad import l1qp
import numpy as np
import pytest


# test problem (as in test_l1qp.py):
# minimize f + g^T x + 1/2 x^T H x + rho || max( c_l - A x, A x - c_u, 0 ) ||_1
# subject to x_l <= x <= x_u, where
#                             ( 1 0 0 )
# f = 1, g = ( 0, 2, 0 ), H = ( 0 2 1 ),
#                             ( 0 1 3 )
# A = ( 2 1 0 ), c_l = ( 1, 2 ), c_u = ( 2, 2 ),
#     ( 0 1 1 )
# -1 <= x_0 <= 1, x_1 is free and x_2 <= 2, both with rho = 0 (when the
# constraints c_l <= A x <= c_u are explicit) and rho = 10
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

# with rho = 0, H is positive definite, so the problem is strictly convex
# and its minimizer is unique. Both constraints are active at their lower
# bounds and no bounds are active: solving H x + g = A^T y, 2 x_0 + x_1 = 1
# and x_1 + x_2 = 2 gives x = ( 2, 9, 17 ) / 13 and y = ( 1, 60 ) / 13.
# Then x satisfies its bounds, y_0 >= 0 as needed at a lower bound (y_1
# may have either sign as c_l = c_u for the second constraint), z = 0 and
# f = 165 / 26. As rho = 10 exceeds || y ||_inf = 60 / 13, the l_1 penalty
# function is exact, and its minimizer is the same
x_star = np.array([2.0, 9.0, 17.0]) / 13.0
y_star = np.array([1.0, 60.0]) / 13.0
z_star = np.zeros(n)
f_star = 165.0 / 26.0

RHO = [0.0, 10.0]
H_STORAGE = ['coordinate', 'sparse_by_rows', 'sparse_by_columns', 'dense']
A_STORAGE = ['coordinate', 'coordinate_unsorted', 'sparse_by_rows',
             'sparse_by_columns', 'dense']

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
    # storage scheme. 'coordinate_unsorted' gives the co-ordinate entries
    # in reverse order, so that they are not ordered by rows
    if A_type == 'dense':
        return A_type, A.size, None, None, None, A.ravel()
    rows, cols = np.nonzero(A)
    if A_type == 'coordinate':
        return A_type, len(rows), rows, cols, None, A[rows, cols]
    if A_type == 'coordinate_unsorted':
        rows, cols = rows[::-1], cols[::-1]
        return 'coordinate', len(rows), rows, cols, None, A[rows, cols]
    if A_type == 'sparse_by_columns':
        order = np.lexsort((rows, cols))
        rows, cols = rows[order], cols[order]
        ptr = np.r_[0, np.cumsum(np.bincount(cols, minlength=n))]
        return A_type, len(rows), rows, None, ptr, A[rows, cols]
    ptr = np.r_[0, np.cumsum(np.bincount(rows, minlength=m))]
    return A_type, len(rows), None, cols, ptr, A[rows, cols]

def initialize(rho):
    options = l1qp.initialize()
    options['print_level'] = 0
    options['rho'] = rho
    # use the LAPACK solvers sytr and potr rather than the defaults, which
    # need the environment variables OMP_CANCELLATION and OMP_PROC_BIND set
    cqp_options = options['cqp_options']
    cqp_options['fdc_options']['symmetric_linear_solver'] = 'sytr'
    for sbls in ('sbls_options', 'sbls_pounce_options'):
        cqp_options[sbls]['symmetric_linear_solver'] = 'sytr'
        cqp_options[sbls]['definite_linear_solver'] = 'potr'
    for dqp in ('dqp_options', 'dlp_options'):
        options[dqp]['symmetric_linear_solver'] = 'sytr'
        options[dqp]['definite_linear_solver'] = 'sytr'
        options[dqp]['sbls_options']['symmetric_linear_solver'] = 'sytr'
        options[dqp]['sbls_options']['definite_linear_solver'] = 'sytr'
        options[dqp]['fdc_options']['symmetric_linear_solver'] = 'sytr'
    return options

def solve_twice(rho, H_type, H_ne, H_row, H_col, H_ptr, H_val, A_type, g):
    # load the problem once and solve it twice, returning both results
    A_type, A_ne, A_row, A_col, A_ptr, A_val = a_storage(A, A_type)
    options = initialize(rho)
    l1qp.load(n, m, H_type, H_ne, H_row, H_col, H_ptr,
              A_type, A_ne, A_row, A_col, A_ptr, options)
    results = []
    for solve in range(2):
        x, c, y, z, x_stat, c_stat \
            = l1qp.solve_qp(n, m, f, g, H_ne, H_val, A_ne, A_val,
                            c_l, c_u, x_l, x_u, np.zeros(n), np.zeros(m),
                            np.zeros(n))
        inform = l1qp.information()
        results.append((x, c, y, z, x_stat, c_stat, inform))
    l1qp.terminate()
    return results

def check_optimality(x, y, z, grad):
    # x is feasible and the first-order conditions hold:
    # grad = A^T y + z, with y_i and z_j zero, at least zero or at most zero
    # when the constraint or bound is inactive, active at its lower bound or
    # active at its upper bound respectively (y_i may have either sign for
    # an equality constraint)
    tol = 1e-8
    c = A @ x
    assert np.all(x >= x_l - tol) and np.all(x <= x_u + tol)
    assert np.all(c >= c_l - tol) and np.all(c <= c_u + tol)
    assert grad == pytest.approx(A.T @ y + z, abs=tol)
    at_l, at_u = x <= x_l + tol, x >= x_u - tol
    assert z[~at_l & ~at_u] == pytest.approx(np.zeros(np.sum(~at_l & ~at_u)),
                                             abs=tol)
    assert np.all(z[at_l & ~at_u] >= -tol)
    assert np.all(z[at_u & ~at_l] <= tol)
    at_l, at_u = c <= c_l + tol, c >= c_u - tol
    assert y[~at_l & ~at_u] == pytest.approx(np.zeros(np.sum(~at_l & ~at_u)),
                                             abs=tol)
    assert np.all(y[at_l & ~at_u] >= -tol)
    assert np.all(y[at_u & ~at_l] <= tol)

@pytest.fixture(params=[(rho, H_type, A_type) for rho in RHO
                        for H_type in H_STORAGE for A_type in A_STORAGE],
                ids=lambda p: f'rho={p[0]},H={p[1]},A={p[2]}')
def solutions(request):
    rho, H_type, A_type = request.param
    return request.param, solve_twice(rho, *h_storage(H, H_type), A_type, g)


def test_l1qp_status(solutions):
    for x, c, y, z, x_stat, c_stat, inform in solutions[1]:
        assert inform['status'] == 0


def test_l1qp_solution(solutions):
    for x, c, y, z, x_stat, c_stat, inform in solutions[1]:
        assert inform['obj'] == pytest.approx(f + g @ x + 0.5 * x @ H @ x,
                                              abs=1e-8)
        check_optimality(x, y, z, H @ x + g)
        assert x == pytest.approx(x_star, abs=1e-8)
        assert y == pytest.approx(y_star, abs=1e-8)
        assert z == pytest.approx(z_star, abs=1e-8)
        assert inform['obj'] == pytest.approx(f_star, abs=1e-8)


def test_l1qp_constraint_values(solutions):
    # the constraint values returned must be c = A x. When rho > 0 and A is
    # stored by rows or as a dense matrix, L1QP currently returns c_0 = 0
    # rather than A_0 x = 1 unless the solution is refined
    (rho, H_type, A_type), results = solutions
    for x, c, y, z, x_stat, c_stat, inform in results:
        if rho > 0.0 and A_type in ('sparse_by_rows', 'dense') \
          and c != pytest.approx(A @ x, abs=1e-8):
            pytest.xfail('wrong c for rho > 0 with A stored by rows or dense')
        assert c == pytest.approx(A @ x, abs=1e-8)


def test_l1qp_solves_agree(solutions):
    # the second solve, after a single load, must reproduce the first
    first, second = solutions[1]
    for v1, v2 in zip(first[:4], second[:4]):
        assert v1 == pytest.approx(v2, abs=1e-8)
    assert first[6]['obj'] == pytest.approx(second[6]['obj'], abs=1e-8)


# the diagonal, scaled_identity and identity schemes cannot store the H
# above, so solve the problem with H = diag(d) instead, given H_type, H_ne
# and H_val for each case. As for H above, both constraints are active at
# their lower bounds and no bounds are active, and solving
# diag(d) x + g = A^T y, 2 x_0 + x_1 = 1 and x_1 + x_2 = 2 gives x, y and f.
# In each case || y ||_inf < 10, so rho = 10 gives the same solution
SEPARABLE = {
    'diagonal': ('diagonal', np.array([1.0, 2.0, 3.0]), 3,
                 np.array([1.0, 2.0, 3.0]), np.array([2.0, 17.0, 25.0]) / 21.0,
                 np.array([1.0, 75.0]) / 21.0, 227.0 / 42.0),
    'scaled_identity': ('scaled_identity', np.array([2.0, 2.0, 2.0]), 1,
                        np.array([2.0]), np.array([2.0, 5.0, 13.0]) / 9.0,
                        np.array([2.0, 26.0]) / 9.0, 41.0 / 9.0),
    'identity': ('identity', np.array([1.0, 1.0, 1.0]), 0, None,
                 np.array([4.0, 1.0, 17.0]) / 9.0, np.array([2.0, 17.0]) / 9.0,
                 28.0 / 9.0),
}

@pytest.mark.parametrize('rho', RHO)
@pytest.mark.parametrize('case', SEPARABLE)
def test_l1qp_separable(case, rho):
    H_type, d, H_ne, H_val, x_star_s, y_star_s, f_star_s = SEPARABLE[case]
    for x, c, y, z, x_stat, c_stat, inform \
          in solve_twice(rho, H_type, H_ne, None, None, None, H_val,
                         'coordinate', g):
        assert inform['status'] == 0
        assert inform['obj'] == pytest.approx(f + g @ x + 0.5 * d @ x**2,
                                              abs=1e-8)
        assert c == pytest.approx(A @ x, abs=1e-8)
        check_optimality(x, y, z, d * x + g)
        assert x == pytest.approx(x_star_s, abs=1e-8)
        assert y == pytest.approx(y_star_s, abs=1e-8)
        assert z == pytest.approx(np.zeros(n), abs=1e-8)
        assert inform['obj'] == pytest.approx(f_star_s, abs=1e-8)


# with a penalty weight smaller than the multipliers, the l_1 penalty
# function is no longer exact. With rho = 1, the second (equality)
# constraint, whose multiplier 60/13 exceeds rho, is violated. The
# objective returned includes the penalty term, and is smaller than the
# value 165/26 obtained when the constraints are enforced
def test_l1qp_inexact_penalty():
    rho = 1.0
    for x, c, y, z, x_stat, c_stat, inform \
          in solve_twice(rho, *h_storage(H, 'coordinate'), 'coordinate', g):
        assert inform['status'] == 0
        violation = np.sum(np.maximum(0.0, np.maximum(c_l - A @ x,
                                                      A @ x - c_u)))
        assert violation > 1e-4
        assert inform['obj'] == pytest.approx(
            f + g @ x + 0.5 * x @ H @ x + rho * violation, abs=1e-8)
        assert inform['obj'] < f_star - 1e-4
        assert np.all(np.abs(y) <= rho + 1e-8)
