import numpy as np
import matplotlib.pyplot as plt
import scipy.io

CAT_PATH = "/home/kahmadov/phd/migration/data/cooper/Cooper_Basin_Catalog_HAB_4.mat"
FLOW_PATH = "/home/kahmadov/phd/migration/data/cooper/Cooper_Basin_HAB_4_Injection_Rate.mat"

# %%
cat = scipy.io.loadmat(CAT_PATH)["Catalog"][0]

flow = scipy.io.loadmat(FLOW_PATH)['d'][0][0]

date_inj = flow[0]
q_inj = flow[1]

date_cat = cat[1][2]

# %%

CW, GR = 3.25, 1.618
fig = plt.figure(figsize=(2*CW, CW/GR), dpi=150, layout='constrained', clear=True, num=1)
ax = fig.subplots()
ax.plot(date_inj, q_inj, 'k')
ax.set(
    xlabel = "x label",
    ylabel = "y label",
    title = "title",
)
fig.canvas.draw_idle()
plt.pause(0.01)
