"""Smoke v3 check on a six-month AIMIP file (1979-01 to 1979-06): every field
finite, and the global-mean positivity add-back (cap_water_flux) averaged over
February-June below 0.05 mm/day. Exit 0 = pass."""
import sys

import numpy as np
import xarray as xr

MM_PER_DAY = 86400.0
LIMIT = 0.05

path = sys.argv[1]
ds = xr.open_dataset(path)
finite = all(bool(np.isfinite(ds[v].values).all()) for v in ("tas", "pr", "ta500", "hus700"))
w = np.cos(np.deg2rad(ds.lat))
glob = lambda v: ds[v].weighted(w).mean(("lat", "lon")) * MM_PER_DAY
spun = ds.time.dt.month >= 2
cap = float(glob("cap_water_flux").sel(time=spun).mean())
pr = float(glob("pr").sel(time=spun).mean())
ev = float(glob("evspsbl").sel(time=spun).mean())
rain = float(glob("term_rain").sel(time=spun).mean()) if "term_rain" in ds else 0.0
print(f"{path}: months={ds.sizes['time']} finite={finite} Feb-Jun cap={cap:.4f} "
      f"P={pr:.3f} term_rain={rain:.3f} E={ev:.3f} mm/day")
sys.exit(0 if finite and ds.sizes["time"] == 6 and cap < LIMIT else 1)
