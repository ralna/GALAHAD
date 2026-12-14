#!/usr/bin/env python3
"""Helper for the meson tests of the executables run_sif_<precision> and
run_qplib_<precision>.

  run_test.py decode SIFDECODER PRECISION LANCELOT SIF ELFUN GROUP RANGE OUTSDIF

decodes the SIF file SIF for the given precision (for LANCELOT if LANCELOT is
"true", i.e. with sifdecoder -p 0) and copies the generated files to ELFUN,
GROUP, RANGE and OUTSDIF.

  run_test.py run [--spec NAME] [--status S ...] EXE PACKAGE INPUT...

runs "EXE PACKAGE INPUT..." in a new temporary directory. With --spec, a
specfile NAME.SPC asking for the solution to be written is created first, and
the solution file must exist afterwards. The test fails if the executable
fails, if a Fortran runtime error or a CUTEst error occurs, or if --status
is given and the first "status = <value>" printed is not one of the values S.

  run_test.py reject EXE PACKAGE INPUT...

runs "EXE PACKAGE INPUT..." for a package that EXE does not know, and checks
that EXE stops with exit code 1 after naming the package and listing the
packages it knows.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile

SOLUTION = 'GALAHAD_TEST.SOL'


def decode(sifdecoder, precision, lancelot, sif, *outputs):
    flags = {'single': ['-sp'], 'double': [], 'quadruple': ['-qp']}[precision]
    if lancelot == 'true':
        flags += ['-p', '0']
    with tempfile.TemporaryDirectory() as tmp:
        result = subprocess.run([sifdecoder] + flags + [os.path.abspath(sif)],
                                cwd=tmp, capture_output=True, text=True)
        print(result.stdout, result.stderr, sep='\n')
        files = os.listdir(tmp)
        for prefix, output in zip(('ELFUN', 'GROUP', 'RANGE', 'OUTSDIF'),
                                  outputs):
            names = [f for f in files if re.fullmatch(prefix + r'(_[sq])?\.[fd]', f)]
            if len(names) != 1:
                sys.exit(f'sifdecoder did not produce {prefix} for {sif}: {files}')
            shutil.copyfile(os.path.join(tmp, names[0]), output)


def run(args):
    spec, statuses = None, None
    while args and args[0].startswith('--'):
        option = args.pop(0)
        if option == '--spec':
            spec = args.pop(0)
        elif option == '--status':
            statuses = args.pop(0).split(',')
        else:
            sys.exit(f'unknown option {option}')
    exe, package, inputs = os.path.abspath(args[0]), args[1], args[2:]
    with tempfile.TemporaryDirectory() as tmp:
        if spec:
            with open(os.path.join(tmp, spec + '.SPC'), 'w') as f:
                f.write(f'BEGIN {spec} SPECIFICATIONS\n'
                        f'  write-solution                          YES\n'
                        f'  solution-file-name                      {SOLUTION}\n'
                        f'END {spec} SPECIFICATIONS\n')
        result = subprocess.run([exe, package] + [os.path.abspath(i) for i in inputs],
                                cwd=tmp, stdin=subprocess.DEVNULL,
                                capture_output=True, text=True, errors='replace')
        output = result.stdout + result.stderr
        print(output)
        errors = []
        if result.returncode != 0:
            errors.append(f'exit code {result.returncode}')
        if re.search(r'Fortran runtime error|Backtrace for this error', output):
            errors.append('Fortran runtime error')
        # the drivers stop with exit code 0 when CUTEst rejects the problem,
        # for example a problem with constraints given to an unconstrained solver
        if re.search(r'CUTEst error', output):
            errors.append('CUTEst error')
        status = None
        if statuses is not None:
            match = re.search(r'status\s*=\s*(-?\d+)', output)
            status = match.group(1) if match else 'none'
            if status not in statuses:
                errors.append(f'status {status}, expected one of {statuses}')
        # an accepted nonzero status (such as an unavailable solver) has no solution
        if spec and status in (None, '0'):
            solution = os.path.join(tmp, SOLUTION)
            if not os.path.isfile(solution) or os.path.getsize(solution) == 0:
                errors.append(f'{spec}.SPC was ignored: no solution file {SOLUTION}')
    if errors:
        sys.exit(f'{package}: ' + '; '.join(errors))


def reject(args):
    exe, package, inputs = os.path.abspath(args[0]), args[1], args[2:]
    result = subprocess.run([exe, package] + inputs, stdin=subprocess.DEVNULL,
                            capture_output=True, text=True, errors='replace')
    output = result.stdout + result.stderr
    print(output)
    errors = []
    if result.returncode != 1:
        errors.append(f'exit code {result.returncode}, expected 1')
    if f'unknown GALAHAD package {package}' not in output:
        errors.append('the unknown package is not reported')
    if 'known packages are' not in output:
        errors.append('the known packages are not listed')
    if errors:
        sys.exit(f'{package}: ' + '; '.join(errors))


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'decode':
        decode(*sys.argv[2:])
    elif len(sys.argv) > 1 and sys.argv[1] == 'run':
        run(sys.argv[2:])
    elif len(sys.argv) > 1 and sys.argv[1] == 'reject':
        reject(sys.argv[2:])
    else:
        sys.exit(__doc__)
