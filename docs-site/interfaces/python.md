# Python

Install the precompiled wheels from
[PyPI](https://pypi.org/project/galahad-optrove/):

```bash
pip install galahad-optrove
```

To build the interface from source instead, enable it in Meson:

```bash
meson setup builddir -Dpythoniface=true -Dpython.install_env=auto
meson compile -C builddir
meson install -C builddir
meson test -C builddir --suite=Python
```

Each package is a module of the `galahad` package, taking and returning
NumPy arrays:

```python
from galahad import arc
```

Examples for each package are in `src/<package>/Python/`, for instance
`src/arc/Python/test_arc.py`.

- <a href="../../reference/Python/">Python reference</a>: every function and
  option, package by package.
- [Packages](../packages.md): the packages that have a Python interface.
