from galahad import l1qp
import numpy as np
np.set_printoptions(precision=4,suppress=True,floatmode='fixed')
print("\n** python test: l1qp")

# solve the problem
#
#   minimize 1/2 x^T H x + g^T x + f
#            + rho || max( c_l - A x, A x - c_u, 0 ) ||_1
#
# subject to x_l <= x <= x_u, both directly (rho = 0, when the constraints
# c_l <= A x <= c_u are explicit) and as an l_1 penalty problem (rho = 10).
# As rho = 10 exceeds the largest Lagrange multiplier, 60/13, of the
# constraints, both give the same solution. Each problem is loaded once
# and solved twice, and the objective values must agree with each other
# and with the known optimal value 165/26 for every storage scheme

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
# the same co-ordinate entries, but not ordered by rows
A_row_u = np.array([1,0,1,0])
A_col_u = np.array([2,1,1,0])
A_val_u = np.array([1.0,1.0,1.0,2.0])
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
  ['coordinate (A unsorted)',
   'coordinate', H_ne, H_row, H_col, None, H_val,
   'coordinate', A_ne, A_row_u, A_col_u, None, A_val_u],
  ['sparse by rows',
   'sparse_by_rows', H_ne, None, H_col, H_ptr, H_val,
   'sparse_by_rows', A_ne, None, A_col, A_ptr, A_val],
  ['sparse by columns',
   'sparse_by_columns', H_ne, H_row_c, None, H_ptr_c, H_val_c,
   'sparse_by_columns', A_ne, A_row_c, None, A_ptr_c, A_val_c],
  ['dense',
   'dense', 6, None, None, None, H_dense,
   'dense', 6, None, None, None, A_dense]]

failures = 0
for rho in [0.0, 10.0]:
  for scheme in schemes:
    name, H_type, H_ne_s, H_row_s, H_col_s, H_ptr_s, H_val_s, \
      A_type, A_ne_s, A_row_s, A_col_s, A_ptr_s, A_val_s = scheme

    # allocate internal data and set default options
    options = l1qp.initialize()

    # set some non-default options
    options['print_level'] = 0
    options['rho'] = rho
    options['cqp_options']['fdc_options']['symmetric_linear_solver'] = 'sytr'
    for sbls in ('sbls_options', 'sbls_pounce_options'):
      options['cqp_options'][sbls]['symmetric_linear_solver'] = 'sytr'
      options['cqp_options'][sbls]['definite_linear_solver'] = 'potr'
    for dqp in ('dqp_options', 'dlp_options'):
      options[dqp]['symmetric_linear_solver'] = 'sytr'
      options[dqp]['definite_linear_solver'] = 'sytr'
      options[dqp]['sbls_options']['symmetric_linear_solver'] = 'sytr'
      options[dqp]['sbls_options']['definite_linear_solver'] = 'sytr'
      options[dqp]['fdc_options']['symmetric_linear_solver'] = 'sytr'
    #print("options:", options)

    # load data (and optionally non-default options)
    l1qp.load(n, m, H_type, H_ne_s, H_row_s, H_col_s, H_ptr_s,
              A_type, A_ne_s, A_row_s, A_col_s, A_ptr_s, options)

    # solve the problem twice, reusing the loaded structure
    objs = []
    for solve in range(2):

      #  provide starting values (not crucial)

      x = np.array([0.0,0.0,0.0])
      y = np.array([0.0,0.0])
      z = np.array([0.0,0.0,0.0])

      # find optimum of qp
      x, c, y, z, x_stat, c_stat \
        = l1qp.solve_qp(n, m, f, g, H_ne_s, H_val_s, A_ne_s, A_val_s,
                        c_l, c_u, x_l, x_u, x, y, z)

      # get information
      inform = l1qp.information()
      objs.append(inform['obj'])
      if inform['status'] != 0:
        print(" %s rho = %4.1f solve %d: status = %d FAILED" \
              % (name, rho, solve + 1, inform['status']))
        failures += 1

    print(" %s rho = %4.1f: f = %.4f, %.4f" % (name, rho, objs[0], objs[1]))
    if name == 'coordinate' and rho == 0.0:
      print(" x:",x)
      print(" c:",c)
      print(" y:",y)
      print(" z:",z)
      print(" x_stat:",x_stat)
      print(" c_stat:",c_stat)
    for obj in objs:
      if abs(obj - f_star) > tol * max(1.0, abs(f_star)):
        print(" %s rho = %4.1f: f = %.6f differs from %.6f FAILED" \
              % (name, rho, obj, f_star))
        failures += 1
    if abs(objs[0] - objs[1]) > tol * max(1.0, abs(objs[0])):
      print(" %s rho = %4.1f: the two solves disagree FAILED" % (name, rho))
      failures += 1

    # deallocate internal data

    l1qp.terminate()

print('** l1qp failures:', failures)
if failures > 0:
  raise SystemExit("l1qp: %d failures" % failures)
