# Port notes: ds6021b R package → Python

## Claude Prompt

> The code in this repository generates a dataset that can be read into an R
> session using the require(ds6021b) command. Can you re-write this so it can
> be loaded in Python? Please don't modify any folders in this subdirectory.
> Instead, create a new directory and put your code there.

This directory, **`ds6021b_py`**, contains a Python package that replicates the
[ds6021b](../ds6021b) R package exactly — the original R repo was left untouched.

One note on framing: the R package doesn't ship a dataset per se — it ships
five fitted prediction models (`f1`–`f5`) that students query to generate
data. The Python port exposes the same five functions, and like the original
leaves them anonymous: which model family sits behind each one is not
documented here on purpose.

## How it works

- `tools/export_sysdata.R` extracts the fitted parameters from the R package's
  `R/sysdata.rda` and writes them as raw little-endian binary (bit-exact
  doubles), and `tools/build_npz.py` packs them into
  `src/ds6021b/_data/ds6021b_data.npz`, which ships inside the package. Both
  have already been run, so the package is ready to use.
- `src/ds6021b/__init__.py` reimplements the C++ prediction logic in NumPy
  (only dependency).

## Usage

Mirrors `require(ds6021b); f1(W)` in R:

```python
import pandas as pd
from ds6021b import f1, f2, f3, f4, f5

W = pd.DataFrame({"x1": [0.5, -1.2], "x2": [1.0, 0.3], "x3": [1, 0]})
f1(W)
```

Install with `pip install /Users/pjs8ph/code/clones/ds6021b_py`, or run in
place with `uv run python` from that directory.

## Verification

The original R package was compiled and installed into a scratch library
(installing Rcpp, which the local R setup lacked), predictions were generated
from all five R functions on 300 random inputs, and compared against the
Python port — all five agree to within 1e-10 absolute tolerance
(`tests/test_against_r.py`, 5/5 passing). One earlier test run passed
vacuously due to a CSV quoting issue that parsed everything as NaN; the
reference export was fixed and a NaN guard added, so the final results are
genuine.

## Caveat

`f1` breaks distance ties by training-row order to match the C++
`partial_sort` behavior, and the spline/tree comparisons involve exact
floating-point thresholds — the shipped parameters are bit-exact copies of the
R data, so agreement holds tightly across the tested input range.
