
import matplotlib.pyplot as plt
import numpy as np

from fracinj import io, paths, physics

# %%
RUN_PATH = paths.results_dir("halfspace", "ramp", "long") / "m_q-1e-13.hdf5"
run = io.read_halfspace(RUN_PATH)

# %%
