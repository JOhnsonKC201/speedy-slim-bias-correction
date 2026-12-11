"""Calendar-month means from a stream of interval-mean model frames.

``Model.run(output_averages=True)`` saves the mean of every step inside each
save interval, stamped with that interval's ``time_bounds``. A long AIMIP run
integrates in segments that do not line up with months, so the frames are
folded into per-month sums as each segment arrives and divided at the end.

A frame belongs to the month that contains the midpoint of its interval. With
a one-day save interval starting at 00 UTC every frame lies inside one month,
so the monthly mean is the exact mean of the steps in that month.
"""
from __future__ import annotations

import numpy as np
import xarray as xr


def frame_midpoints(ds: xr.Dataset) -> np.ndarray:
    """Midpoint of each frame's averaging interval, as ``datetime64[ns]``.

    Uses ``time_bounds`` when the file carries it. Otherwise the frame is
    assumed to end at its ``time`` stamp and to be as long as the spacing of
    the stamps, which is how ``output_averages`` labels its frames.
    """
    if "time_bounds" in ds:
        b = np.asarray(ds["time_bounds"].values).astype("datetime64[ns]")
        return b[:, 0] + (b[:, 1] - b[:, 0]) / 2
    t = np.asarray(ds["time"].values).astype("datetime64[ns]")
    if t.size < 2:
        raise ValueError("one frame without time_bounds: interval unknown")
    step = t[1] - t[0]
    return t - step / 2


class MonthlyMeans:
    """Accumulate interval-mean frames into calendar-month means."""

    def __init__(self) -> None:
        self._sum: dict[np.datetime64, xr.Dataset] = {}
        self._count: dict[np.datetime64, int] = {}

    def add(self, ds: xr.Dataset) -> None:
        """Fold one segment of frames (dimension ``time``) in."""
        months = frame_midpoints(ds).astype("datetime64[M]")
        fields = ds.drop_vars(["time_bounds"], errors="ignore")
        for month in np.unique(months):
            part = fields.isel(time=np.flatnonzero(months == month))
            total = part.sum("time")
            n = part.sizes["time"]
            if month in self._sum:
                self._sum[month] = self._sum[month] + total
                self._count[month] += n
            else:
                self._sum[month] = total
                self._count[month] = n

    def result(self, frames_per_day: int = 1) -> xr.Dataset:
        """Monthly means, ``time`` = first day of each month.

        Also returns ``n_frames`` per month and ``complete``, true when the
        month got every frame its length implies, so a partial first or last
        month is visible rather than silently averaged over fewer days.
        """
        if not self._sum:
            raise ValueError("no frames added")
        months = sorted(self._sum)
        means = [self._sum[m] / self._count[m] for m in months]
        out = xr.concat(means, dim="time")
        starts = np.array(months, dtype="datetime64[M]")
        days = ((starts + np.timedelta64(1, "M")).astype("datetime64[D]")
                - starts.astype("datetime64[D]")).astype(int)
        counts = np.array([self._count[m] for m in months])
        out = out.assign_coords(time=starts.astype("datetime64[ns]"))
        out["n_frames"] = ("time", counts)
        out["complete"] = ("time", counts == days * frames_per_day)
        return out
