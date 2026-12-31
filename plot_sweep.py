import os
import pandas as pd
import matplotlib.pyplot as plt

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
t = pd.read_csv(f"{D}/sweep.csv").pivot(index="n", columns="variant", values="median_us")
print(t.round(2).to_string())

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
t[["separate", "fused", "empty"]].plot(ax=ax[0], logx=True, logy=True, marker="o", ylabel="µs")
cols = [c for c in ("scalar2d", "vec4") if c in t]
if cols:
    t[cols].plot(ax=ax[1], logx=True, logy=True, marker="o", ylabel="µs")
plt.tight_layout()
plt.savefig(f"{D}/sweep.png", dpi=150)
