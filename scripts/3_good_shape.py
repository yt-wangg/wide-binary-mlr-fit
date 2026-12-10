"""Shape of p(u~) for bound orbits: alpha_e = 1.233, dN/dln a ~ a^-0.6, reweighted to the observed (s, d).
The adopted constants are those of the paper (shape.ADOPTED); the fit to the (s, d) of this table is written for
comparison.  Output: results/good_shape.json.  CPU, about a minute."""
import json

import numpy as np

from _common import RESULTS
from wbfit import sample, shape

t = sample.read_table()
fit = shape.fit_good_shape(np.asarray(t["sep_AU"], float), 1000.0 / np.asarray(t["parallax1"], float))
res = {"fit_this_table": fit, "fit_this_table_rounded": shape.rounded(fit), "adopted": shape.ADOPTED}
(RESULTS / "good_shape.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
