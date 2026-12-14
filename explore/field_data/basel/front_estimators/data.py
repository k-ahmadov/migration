"""Basel events up to the rate cut, days since injection start (as crossover.py)."""
import numpy as np, pandas as pd
from fracinj import io, paths
DAY = 86_400
hyd = pd.read_csv(paths.DATA / "basel1_2006_digitized_WHP_and_rate.csv", comment="#")
t_q = hyd["hours_since_injection_start"].to_numpy() / 24
q = hyd["flow_rate_Lpm"].to_numpy() / 60
inj = (hyd["phase"] == "injection").to_numpy()
i_peak = np.argmax(np.where(inj, q, 0))
RATE_CUT = t_q[i_peak:][q[i_peak:] < 0.90 * q[i_peak]].min()
t_all, r_all = io.load("basel")
t_all = t_all / DAY
T = t_all[t_all < RATE_CUT]; R = r_all[t_all < RATE_CUT]
