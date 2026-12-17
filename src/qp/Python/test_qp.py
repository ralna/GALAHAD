from galahad import qp
import numpy as np
np.set_printoptions(precision=4,suppress=True,floatmode='fixed')
print("\n** python test: qp")

# solve the problem
#
#   minimize 1/2 x^T H x + g^T x + f
#
# subject to c_l <= A x <= c_u and x_l <= x <= x_u with each of the GALAHAD
# solvers that the Python interface provides options for, and every sparse
# and dense storage scheme. Each problem is loaded once and solved twice,
# and the objective values must agree with each other and with the known
# optimal value 165/26. A status of -26 (unknown solver) or -29 (unavailable
# option), from QP or the solver it calls, means that a required linear
# solver is missing, and the solve is skipped

# set parameters
n = 3
m = 2
infinity = float("inf")
tol = np.finfo(float).eps ** 0.25
f_star = 165.0 / 26.0

#  describe objective function

f = 1.0
g = np.array([0.0,2.0,0.0])
H_ne = 4
H_row = np.array([0,1,2,2])
H_col = np.array([0,1,1,2])
H_ptr = np.array([0,1,2,4])
H_val = np.array([1.0,2.0,1.0,3.0])
H_row_c = np.array([0,2,1,2])
H_ptr_c = np.array([0,1,3,4])
H_val_c = np.array([1.0,1.0,2.0,3.0])
H_dense = np.array([1.0,0.0,2.0,0.0,1.0,3.0])

#  describe constraints

A_ne = 4
A_row = np.array([0,0,1,1])
A_col = np.array([0,1,1,2])
A_ptr = np.array([0,2,4])
A_val = np.array([2.0,1.0,1.0,1.0])
A_row_c = np.array([0,1,0,1])
A_ptr_c = np.array([0,1,3,4])
A_val_c = np.array([2.0,1.0,1.0,1.0])
A_dense = np.array([2.0,1.0,0.0,0.0,1.0,1.0])
c_l = np.array([1.0,2.0])
c_u = np.array([2.0,2.0])
x_l = np.array([-1.0,-infinity,-infinity])
x_u = np.array([1.0,infinity,2.0])

# storage schemes: name, H_type, H_ne, H_row, H_col, H_ptr, H_val,
#                  A_type, A_ne, A_row, A_col, A_ptr, A_val

schemes = [
  ['coordinate',
   'coordinate', H_ne, H_row, H_col, None, H_val,
   'coordinate', A_ne, A_row, A_col, None, A_val],
  ['sparse by rows',
   'sparse_by_rows', H_ne, None, H_col, H_ptr, H_val,
   'sparse_by_rows', A_ne, None, A_col, A_ptr, A_val],
  ['sparse by columns',
   'sparse_by_columns', H_ne, H_row_c, None, H_ptr_c, H_val_c,
   'sparse_by_columns', A_ne, A_row_c, None, A_ptr_c, A_val_c],
  ['dense',
   'dense', 6, None, None, None, H_dense,
   'dense', 6, None, None, None, A_dense]]

solvers = ['default', 'qpa', 'qpb', 'cqp', 'dqp']

def use_lapack(options):
  # use the LAPACK solver sytr for every symmetric and definite linear
  # system, rather than the defaults, which may not be available
  for key, value in options.items():
    if isinstance(value, dict):
      use_lapack(value)
    elif key in ('symmetric_linear_solver', 'definite_linear_solver'):
      options[key] = 'sytr'

def skipped(inform):
  # QP, or the solver it calls, could not find a linear solver
  return any(i['status'] in (-26, -29) for i in
             [inform] + [inform[s + '_inform'] for s in solvers[1:]])

failures = 0
for solver in solvers:
  for scheme in schemes:
    name, H_type, H_ne_s, H_row_s, H_col_s, H_ptr_s, H_val_s, \
      A_type, A_ne_s, A_row_s, A_col_s, A_ptr_s, A_val_s = scheme

    # allocate internal data and set default options for the chosen solver
    options = qp.initialize(solver)

    # set some non-default options
    use_lapack(options)
    options['print_level'] = 0
    #print("options:", options)

    # load data (and optionally non-default options)
    qp.load(n, m, H_type, H_ne_s, H_row_s, H_col_s, H_ptr_s,
            A_type, A_ne_s, A_row_s, A_col_s, A_ptr_s, options)

    # solve the problem twice, reusing the loaded structure
    objs = []
    skip = False
    for solve in range(2):

      #  provide starting values (not crucial)

      x = np.array([0.0,0.0,0.0])
      y = np.array([0.0,0.0])
      z = np.array([0.0,0.0,0.0])

      # find optimum of qp
      x, c, y, z, x_stat, c_stat \
        = qp.solve_qp(n, m, f, g, H_ne_s, H_val_s, A_ne_s, A_val_s,
                      c_l, c_u, x_l, x_u, x, y, z)

      # get information
      inform = qp.information()
      if inform['status'] != 0 and skipped(inform):
        skip = True
        break
      objs.append(inform['obj'])
      if inform['status'] != 0:
        print(" %s %s solve %d: status = %d FAILED" \
              % (solver, name, solve + 1, inform['status']))
        failures += 1

    # deallocate internal data

    qp.terminate()

    if skip:
      print(" %s %s: status %d skipped" % (solver, name, inform['status']))
      continue
    print(" %s %s: f = %.4f, %.4f" % (solver, name, objs[0], objs[1]))
    if solver == 'default' and name == 'coordinate':
      print(" x:",x)
      print(" c:",c)
      print(" y:",y)
      print(" z:",z)
      print(" x_stat:",x_stat)
      print(" c_stat:",c_stat)
    for obj in objs:
      if abs(obj - f_star) > tol * max(1.0, abs(f_star)):
        print(" %s %s: f = %.6f differs from %.6f FAILED" \
              % (solver, name, obj, f_star))
        failures += 1
    if abs(objs[0] - objs[1]) > tol * max(1.0, abs(objs[0])):
      print(" %s %s: the two solves disagree FAILED" % (solver, name))
      failures += 1

# an unknown solver is reported, with status -26, when the problem is solved

import warnings
options = qp.initialize('unknown')
options['print_level'] = 0
qp.load(n, m, 'coordinate', H_ne, H_row, H_col, None,
        'coordinate', A_ne, A_row, A_col, None, options)
with warnings.catch_warnings():
  warnings.simplefilter('ignore', RuntimeWarning)
  qp.solve_qp(n, m, f, g, H_ne, H_val, A_ne, A_val, c_l, c_u, x_l, x_u,
              np.zeros(n), np.zeros(m), np.zeros(n))
inform = qp.information()
qp.terminate()
if inform['status'] == -26:
  print(" unknown solver: status -26")
else:
  print(" unknown solver: status = %d FAILED" % inform['status'])
  failures += 1

print('** qp failures:', failures)
if failures > 0:
  raise SystemExit("qp: %d failures" % failures)
