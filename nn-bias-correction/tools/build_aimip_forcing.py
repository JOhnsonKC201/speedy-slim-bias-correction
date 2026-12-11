"""Build the full-period AIMIP forcing files for tools/run_aimip.py.

Wraps ``tooling/aimip-forcing/prepare_forcing.py`` (Duncan's builder, used
unchanged) for the whole AIMIP period. That builder loads every requested
0.25 degree month at once, which for 1978-10 to 2025-01 is several GB of
float64 per field, so this script calls it on blocks of a few years and joins
the T31 results along time.

The +2 K and +4 K files are the control file with ``sst`` shifted uniformly
and sea ice unchanged. That equals running the builder with ``--delta-sst``:
its nearest-ocean fill copies values and its conservative remap is linear, so
the shift commutes with both.

Usage (any cwd):

    python tools/build_aimip_forcing.py \\
        --aimip-file /root/jcm/data/ERA5-0.25deg-monthly-mean-forcing-1978-2024.nc \\
        --out /root/jcm/data/forcing_aimip_t31_7810_2501.nc --deltas 2,4

writes the control file, ``<out stem>_p2K.nc`` and ``<out stem>_p4K.nc``, and
an empty ``<out>.done`` marker once everything is in place.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import tempfile

import pandas as pd
import xarray as xr

HERE = os.path.dirname(os.path.abspath(__file__))
BUILDER = os.path.normpath(os.path.join(
    HERE, "..", "..", "..", "tooling", "aimip-forcing", "prepare_forcing.py"))


def load_builder():
    spec = importlib.util.spec_from_file_location("prepare_forcing", BUILDER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def month_blocks(first: str, last: str, years_per_block: int):
    """``(first, last)`` YYYY-MM pairs covering the span in blocks."""
    months = pd.period_range(first, last, freq="M")
    step = 12 * years_per_block
    for i in range(0, len(months), step):
        chunk = months[i:i + step]
        yield str(chunk[0]), str(chunk[-1])


def shifted(path: str, delta: float) -> str:
    stem, ext = os.path.splitext(path)
    return f"{stem}_p{delta:g}K{ext}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--aimip-file", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--first", default="1978-10")
    p.add_argument("--last", default="2025-01")
    p.add_argument("--years-per-block", type=int, default=5)
    p.add_argument("--deltas", default="2,4")
    a = p.parse_args()

    builder = load_builder()
    with tempfile.TemporaryDirectory(dir=os.path.dirname(a.out)) as tmp:
        parts = []
        for lo, hi in month_blocks(a.first, a.last, a.years_per_block):
            part = os.path.join(tmp, f"block_{lo}_{hi}.nc")
            try:
                builder.build(a.aimip_file, lo, hi, 0.0, part)
            except ValueError as err:          # e.g. no samples past the file's end
                print(f"skip {lo}..{hi}: {err}", flush=True)
                continue
            parts.append(part)
        ds = xr.open_mfdataset(parts, combine="nested", concat_dim="time",
                               data_vars="minimal", coords="minimal",
                               compat="override").load()
        # Static albedo has no time axis; take it from the first block.
        ds["alb"] = xr.open_dataset(parts[0])["alb"].load()
        ds = ds.sortby("time")
        attrs = xr.open_dataset(parts[0]).attrs
    ds.attrs = {**attrs, "built_by": "tools/build_aimip_forcing.py",
                "span": f"{a.first}..{a.last}"}
    enc = {"time": {"units": "days since 1850-01-01", "dtype": "float64"}}
    ds.to_netcdf(a.out, encoding=enc)
    times = pd.DatetimeIndex(ds.time.values)
    print(f"wrote {a.out}: {len(times)} months, {times[0]:%Y-%m-%d} .. "
          f"{times[-1]:%Y-%m-%d}", flush=True)

    for delta in (float(d) for d in a.deltas.split(",") if d):
        warm = ds.copy()
        warm["sst"] = ds["sst"] + delta
        warm.attrs = {**ds.attrs, "delta_sst_K": delta}
        warm.to_netcdf(shifted(a.out, delta), encoding=enc)
        print("wrote", shifted(a.out, delta), flush=True)
    open(a.out + ".done", "w").close()


if __name__ == "__main__":
    main()
