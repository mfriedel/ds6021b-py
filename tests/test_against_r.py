"""Compare f1..f5 against reference predictions from the original R package.

Generate the reference with the original ds6021b R package installed:

    Rscript -e 'library(ds6021b); set.seed(123); n <- 300
      W <- data.frame(x1=rnorm(n,0,1.5), x2=rnorm(n,0,1.5), x3=rbinom(n,1,0.4))
      res <- data.frame(W, f1=f1(W), f2=f2(W), f3=f3(W), f4=f4(W), f5=f5(W))
      res[] <- lapply(res, function(x) sprintf("%.17g", x))
      write.csv(res, "r_reference.csv", row.names=FALSE, quote=FALSE)'

then run:  DS6021B_R_REFERENCE=r_reference.csv python -m pytest tests/
"""

import os

import numpy as np
import pytest

import ds6021b

REF = os.environ.get("DS6021B_R_REFERENCE")
pytestmark = pytest.mark.skipif(
    not REF, reason="set DS6021B_R_REFERENCE to the reference CSV path"
)


@pytest.mark.parametrize("name", ["f1", "f2", "f3", "f4", "f5"])
def test_matches_r(name):
    data = np.genfromtxt(REF, delimiter=",", names=True)
    assert not np.isnan(data[name]).any(), "reference CSV failed to parse"
    W = {c: data[c] for c in ("x1", "x2", "x3")}
    got = getattr(ds6021b, name)(W)
    np.testing.assert_allclose(got, data[name], rtol=0, atol=1e-10)
