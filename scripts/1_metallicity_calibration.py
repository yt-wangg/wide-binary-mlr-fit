"""Stage 1a: relative calibration of J-CaPS (b_G, s_z, nu) from the metallicity differences within pairs.
Fitted on the pairs of the Stage-1 sample.  Output: results/stage1a.json.  CPU, a few minutes."""
import json

from _common import RESULTS
from wbfit import metallicity, sample

t = sample.read_table()
res = metallicity.fit_stage1a(t, sample.metallicity_sample(t)["rows"])
(RESULTS / "stage1a.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
