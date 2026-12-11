"""Per-year on-disk cache of ERA5 targets and nudged start states.

Training on two decades cannot hold its inputs in memory. One year of
6-hourly ERA5 on the T31 grid is ~860 MB and a year of saved nudged states
another ~215 MB; notebook 08 already deletes its target mid-run at *one*
year. So the multi-year path builds the same per-year products once, writes
them to local disk, and every later experiment reads from there instead of
re-streaming the cloud store.

Each year is independent: it loads that year's ERA5, runs a nudged model
from 1 January to get near-ERA5 start states, and writes both. Years are
restarted rather than chained into one continuous run, which makes the build
resumable and parallelisable across GPUs; the cost is the first
``spinup_days`` of each year's states being unconverged, which the training
side already discards.

Three safeguards, each earned by a past failure in this project:

* **Atomic writes.** Arrays go to a temporary name and are renamed into
  place, and a year's manifest is written *last*. An interrupted build leaves
  no file that looks complete but is not.
* **Metadata validation.** Every year records the grid, cadence, nudging
  strength and time step it was built with, and :func:`load_year` refuses a
  mismatch. Silently reusing products built for a different grid is exactly
  what produced all-NaN scores when a T63 evaluation read T31 references.
* **Finiteness checks.** A nudged year that went non-finite is never written.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from jcm.forcing import BY_DATE, make_time_series
from jcm.model import Model
from jcm.nudging import NudgingConfig, NudgingTarget, with_nudging
from bias_correction.era5_data import (
    DAYS_PER_CACHED_YEAR,
    VARS_3D,
    load_era5,
    seconds_to_datetime64,
)
from bias_correction.nn_bias_correction import TERM_Q_PER_STATE_Q
from jcm.physics.speedy.speedy_terms import speedy_physics

# Bumped when the on-disk layout or the meaning of a stored product changes,
# so an old cache is rejected rather than silently reinterpreted.
#   2: store fields as float32 (see STORE_DTYPE).
#   3: jax-gcm v3. Real Gregorian clock (29 February kept, the first 365 days
#      of each year cached), states stored with q in g/kg although the v3
#      model state is kg/kg, and the ocean forcing the nudged run saw is
#      recorded, so a cache built under the SST climatology is never read by
#      an observed-SST training run or the other way round.
CACHE_VERSION = 3

# Label recorded for the packaged SPEEDY T30 climatology forcing, the default
# every term before the AIMIP retrain was trained under.
CLIM_FORCING_LABEL = "speedy_t30_clim"

# The SPEEDY land the nudged run used. jax-gcm 3.1 made the prognostic slab
# land the default (``speedy_physics()``), and every training stage runs that
# default, so a new cache records "slab". Manifests written before this key
# existed were all built on the older jax-gcm, whose land was prescribed, and
# are read as such: a slab retrain then refuses them instead of silently
# learning prescribed-land nudges. No CACHE_VERSION bump, so those caches
# stay usable for a deliberately prescribed run.
#
# "slim" is SLIM's buckets and soil column under SPEEDY (jax-gcm branch
# speedy-slim); it needs SLIM's surface properties on the T31 grid
# (``--slim-file``, made by ``jcm.data.mirror.make_slim_gaussian``).
LAND_MODELS = ("slab", "prescribed", "slim")
DEFAULT_LAND_MODEL = "slab"
LEGACY_LAND_MODEL = "prescribed"


def add_land_args(parser) -> None:
    """Add ``--land-model`` and ``--slim-file`` to a training or run tool.

    Every stage that runs the model (cache build, online training, the
    climatology fine-tune) and every stage that reads the cache must name
    the same land, so they all take it from these two options.
    """
    parser.add_argument("--land-model", default=DEFAULT_LAND_MODEL,
                        choices=LAND_MODELS,
                        help="SPEEDY land the nudged and free runs use "
                             f"(default {DEFAULT_LAND_MODEL})")
    parser.add_argument("--slim-file", default=None,
                        help="SLIM surface properties on the model grid; "
                             "required with --land-model slim")


def check_land_args(args) -> None:
    """Refuse ``--land-model slim`` without ``--slim-file`` (and the reverse)."""
    if (args.land_model == "slim") != (args.slim_file is not None):
        raise SystemExit("--slim-file goes with --land-model slim, and only with it")


def attach_slim(forcing, coords, slim_file: str | None):
    """Return ``forcing`` with SLIM's surface properties read from ``slim_file``."""
    if slim_file is None:
        return forcing
    import xarray as xr
    from jcm.forcing_assembly import _model_latlon_deg
    from jcm.physics.surface.slim.properties import read_slim_properties

    lat, lon = _model_latlon_deg(coords)
    with xr.open_dataset(slim_file) as ds:
        props = read_slim_properties(ds.load(), np.asarray(lat), np.asarray(lon),
                                     source=str(slim_file))
    return forcing.copy(slim_properties=props)

# The regrid promotes to float64 -- xarray's interp and the log-pressure remap
# both run against float64 pressure axes -- but the model is float32, so the
# extra bits are discarded on the first jnp.asarray. Storing them doubled the
# cache (1.94 GB/year measured against 1.08 predicted). Casting here is exactly
# what JAX would do on load, so it changes no result, and it halves both the
# footprint and the read time of every later experiment.
STORE_DTYPE = np.float32

# PhysicsState leaves that are persisted. `tracers` is deliberately excluded:
# SPEEDY carries humidity as its own field and the dict is empty in every run
# this cache serves, so storing it would add an empty branch that later reads
# would have to special-case.
STATE_FIELDS = ("u_wind", "v_wind", "temperature", "specific_humidity",
                "geopotential", "normalized_surface_pressure")


def cache_meta(coords, *, cadence_hours: int, save_days: float,
               tau_seconds: float, time_step_minutes: float,
               spinup_days: float, forcing: str = CLIM_FORCING_LABEL,
               land_model: str = DEFAULT_LAND_MODEL) -> dict:
    """Describe the settings a cached year is only valid for.

    ``forcing`` names the boundary forcing the nudged run saw (see
    :func:`forcing_label`); a start state nudged under one SST field is a
    different product from one nudged under another. ``land_model`` is the
    SPEEDY land it ran with (see :data:`LEGACY_LAND_MODEL`).
    """
    if land_model not in LAND_MODELS:
        raise ValueError(f"unknown land_model {land_model!r}; "
                         f"choose from {LAND_MODELS}")
    nlon, nlat = coords.horizontal.nodal_shape
    return {
        "cache_version": CACHE_VERSION,
        "nlon": int(nlon),
        "nlat": int(nlat),
        "layers": int(coords.vertical.layers),
        "cadence_hours": int(cadence_hours),
        "save_days": float(save_days),
        "tau_seconds": float(tau_seconds),
        "time_step_minutes": float(time_step_minutes),
        "spinup_days": float(spinup_days),
        "forcing": str(forcing),
        "land_model": land_model,
    }


def forcing_label(forcing_file: str | None) -> str:
    """Cache label for a ``--forcing-file`` option; None is the climatology."""
    if forcing_file is None:
        return CLIM_FORCING_LABEL
    return os.path.basename(str(forcing_file))


def load_forcing(coords, forcing_file: str | None = None,
                 slim_file: str | None = None):
    """Boundary forcing for a nudged or training run, plus its cache label.

    ``slim_file`` adds SLIM's surface properties (``--land-model slim``).

    ``None`` is the packaged SPEEDY T30 climatology (a repeating seasonal SST),
    which every term before the AIMIP retrain used. A path is a jcm forcing
    file built by ``tooling/aimip-forcing/prepare_forcing.py``: observed
    monthly SST and sea ice stamped at month starts, read with
    ``by_date_interp`` so the model sees AIMIP's prescribed linear
    interpolation between them, exactly as the AIMIP runs do.
    """
    from importlib import resources

    from jcm.forcing import ForcingData

    if forcing_file is None:
        bc = resources.files("jcm.data.bc.t30.clim")
        forcing = ForcingData.from_file(bc / "forcing.nc", coords=coords)
    else:
        forcing = ForcingData.from_file(str(forcing_file), coords=coords,
                                        align_mode="by_date_interp")
    return attach_slim(forcing, coords, slim_file), forcing_label(forcing_file)


def nudging_target(fields: dict, time_seconds) -> NudgingTarget:
    """Date-aligned nudging target in MODEL units from project-unit fields.

    ``fields`` hold q in g/kg (project units, see era5_data). A v3
    :class:`NudgingTarget` is in PhysicsState units, kg/kg, so q is divided
    by :data:`TERM_Q_PER_STATE_Q` here. Handing g/kg straight over relaxes the
    model toward a thousand times the real humidity.
    """
    times = seconds_to_datetime64(time_seconds)
    scale = {"specific_humidity": 1.0 / TERM_Q_PER_STATE_Q}
    return NudgingTarget(**{
        k: make_time_series(jnp.asarray(np.asarray(v) * scale.get(k, 1.0)),
                            times, align_mode=BY_DATE)
        for k, v in fields.items()})


def states_for_cache(states) -> dict:
    """Saved PhysicsState trajectory -> float32 arrays in project units.

    The v3 model state carries q in kg/kg; the cache stores g/kg like every
    other product here, so that the offline features, the recomputed nudge
    and the ERA5 targets read from one cache are all in one unit.
    """
    out = {}
    for name in STATE_FIELDS:
        a = np.asarray(getattr(states, name), dtype=np.float64)
        if name == "specific_humidity":
            a = a * TERM_Q_PER_STATE_Q
        out[f"state__{name}"] = a.astype(STORE_DTYPE)
    return out


def _era5_path(root, year):
    return Path(root) / f"era5_{year}.npz"


def _states_path(root, year):
    return Path(root) / f"states_{year}.npz"


def _manifest_path(root, year):
    return Path(root) / f"year_{year}.json"


def _save_atomic(path: Path, **arrays):
    """Write an npz via a temporary name so a partial file is never visible."""
    tmp = path.with_suffix(".tmp.npz")
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
    os.replace(tmp, path)


def _read_manifest(path: Path) -> dict:
    """A stored manifest, with the land model filled in for legacy caches."""
    stored = json.loads(path.read_text())
    stored.setdefault("land_model", LEGACY_LAND_MODEL)
    return stored


def is_cached(root, year: int, meta: dict | None = None) -> bool:
    """Is ``year`` present, complete, and built with matching settings?

    The manifest is written last, so its presence is what marks a year done.
    """
    manifest = _manifest_path(root, year)
    if not (manifest.exists() and _era5_path(root, year).exists()
            and _states_path(root, year).exists()):
        return False
    if meta is None:
        return True
    return _read_manifest(manifest) == meta


# Manifest keys the stored ERA5 targets depend on. Everything else in the
# manifest (nudging tau, forcing, land model, save spacing) only shapes the
# nudged run, so a rebuild that changes those can keep the reanalysis.
ERA5_KEYS = ("cache_version", "nlon", "nlat", "layers", "cadence_hours")


def reuse_era5_targets(src_root, year: int, meta: dict):
    """The ERA5 targets of an existing cached year, for a rebuild.

    Raises if ``src_root`` holds no complete ``year`` or if it was cached on a
    different grid, cadence or storage version than ``meta`` asks for.

    Returns:
        ``(fields, time_seconds)`` exactly as :func:`build_year` would stream
        them (project units, q in g/kg).
    """
    src_root = Path(src_root)
    if not is_cached(src_root, year):
        raise FileNotFoundError(f"{year} is not cached under {src_root}")
    stored = _read_manifest(_manifest_path(src_root, year))
    diff = {k: (stored.get(k), meta.get(k)) for k in ERA5_KEYS
            if stored.get(k) != meta.get(k)}
    if diff:
        raise ValueError(f"cannot reuse {year}'s ERA5 from {src_root}: stored "
                         f"vs required {diff}")
    fields, time_seconds, _ = load_year(src_root, year, with_states=False)
    return fields, time_seconds


def build_year(year: int, *, root, coords, terrain, base_forcing,
               cadence_hours: int = 6, save_days: float = 1.25,
               tau_seconds: float = 21600.0, time_step_minutes: float = 30.0,
               spinup_days: float = 10.0, forcing: str = CLIM_FORCING_LABEL,
               land_model: str = DEFAULT_LAND_MODEL,
               era5_from=None, overwrite: bool = False) -> dict:
    """Stream, nudge and cache a single calendar year.

    Returns the year's metadata. Re-running with a cached year is a no-op
    unless ``overwrite``, which is what makes a multi-hour span build safe to
    interrupt and restart. ``forcing`` is the label of ``base_forcing``
    (:func:`forcing_label`) and is recorded in the metadata. ``era5_from``
    names an existing cache whose ERA5 targets are reused instead of streamed
    (:func:`reuse_era5_targets`), for a rebuild that only changes the model.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    meta = cache_meta(coords, cadence_hours=cadence_hours, save_days=save_days,
                      tau_seconds=tau_seconds,
                      time_step_minutes=time_step_minutes,
                      spinup_days=spinup_days, forcing=forcing,
                      land_model=land_model)

    if is_cached(root, year, meta) and not overwrite:
        print(f"  {year}: cached, skipping", flush=True)
        return meta

    # Each stage is announced before it starts and timed after. A year takes
    # minutes, dominated by cloud streaming and one JIT compile, so without
    # this a long build is indistinguishable from a hang -- and someone
    # watching a silent terminal reasonably kills it.
    t0 = time.time()
    print(f"  {year}: streaming ERA5 ...", flush=True)

    # The first DAYS_PER_CACHED_YEAR days from 00 UTC 1 January, on the real
    # calendar the v3 model runs on, so ERA5 slot k and model time
    # Jan 1 + k * cadence are the same instant in every year, leap or not.
    # load_era5 also raises on a year the source cannot fill
    # (check_year_is_complete), which is what stops a partial year reaching
    # the expensive nudged run below and then being written out as whole.
    if era5_from is not None:
        fields, time_seconds = reuse_era5_targets(era5_from, year, meta)
    else:
        fields, time_seconds = load_era5(coords, year, DAYS_PER_CACHED_YEAR,
                                         cadence_hours=cadence_hours)
    t_era5 = time.time() - t0
    print(f"  {year}: {len(time_seconds)} era5 slots in {t_era5:.0f}s;"
          f" nudged run (compiles first, then ~1 model year) ...", flush=True)

    target = nudging_target(fields, time_seconds)
    config = NudgingConfig.temp_humidity(int(coords.vertical.layers),
                                         tau_seconds=tau_seconds)
    nudged = Model(coords=coords, terrain=terrain,
                   physics=with_nudging(speedy_physics(land_model=land_model),
                                        config),
                   start_time=f"{year}-01-01", time_step=time_step_minutes)
    t1 = time.time()
    preds = nudged.run(forcing=base_forcing.copy(nudging_target=target),
                       save_interval=save_days,
                       total_time=float(DAYS_PER_CACHED_YEAR))
    states = preds.dynamics
    del preds, target

    state_arrays = states_for_cache(states)
    for name, a in state_arrays.items():
        if not np.isfinite(a).all():
            raise ValueError(f"{year}: nudged run went non-finite in {name}")
    n_frames = state_arrays["state__temperature"].shape[0]
    print(f"  {year}: {n_frames} state frames in {time.time() - t1:.0f}s,"
          f" all finite; writing ...", flush=True)

    t2 = time.time()
    _save_atomic(_era5_path(root, year),
                 # The clock stays float64: it counts seconds since 1970, which
                 # is ~1e9 and would lose sub-hour resolution in float32.
                 time_seconds=np.asarray(time_seconds, dtype=np.float64),
                 **{f"era5__{k}": np.asarray(v, dtype=STORE_DTYPE)
                    for k, v in fields.items()})
    _save_atomic(_states_path(root, year), **state_arrays)
    # Written last: this is what `is_cached` treats as the completion marker.
    _manifest_path(root, year).write_text(json.dumps(meta, indent=2))

    written = (_era5_path(root, year).stat().st_size
               + _states_path(root, year).stat().st_size) / 1e9
    print(f"  {year}: wrote {written:.2f} GB in {time.time() - t2:.0f}s"
          f"  [year total {time.time() - t0:.0f}s]", flush=True)
    return meta


def build_span(years, **kwargs) -> list[int]:
    """Cache every year in ``years``, skipping those already complete."""
    built = []
    for year in years:
        build_year(year, **kwargs)
        built.append(year)
    return built


def state_slot_indices(n_frames: int, save_days: float, cadence_hours: int,
                       n_slots: int) -> np.ndarray:
    """ERA5 slot index matching each saved state frame.

    A run's frame ``i`` is the state after ``i + 1`` saves, not ``i`` -- the
    first save lands at ``t = save_interval``, never at ``t = 0``. Pairing
    frame ``i`` with the slot at day ``i * save_days`` is therefore off by one
    save interval, which is the label-lag bug: nothing errors, every label
    is just shifted, and the trained term is quietly wrong.

    The last frames of a year have no target inside that year (frame 291 of a
    292-frame year wants slot 1460 of 1460) and are dropped rather than
    clipped, since clipping would silently pair the final frames with the same
    stale target.

    Returns:
        ``(n_paired,)`` slot indices, one per usable frame, in frame order.

    """
    slots_per_save = save_days * 24.0 / cadence_hours
    if not float(slots_per_save).is_integer():
        raise ValueError(
            f"save_days={save_days} at {cadence_hours} h cadence gives "
            f"{slots_per_save} slots per save; the pairing needs a whole "
            f"number of ERA5 slots per saved frame")
    idx = (np.arange(n_frames) + 1) * int(slots_per_save)
    return idx[idx < n_slots]


def load_year(root, year: int, *, meta: dict | None = None,
              with_states: bool = True):
    """Read a cached year back.

    Args:
        root: cache directory.
        year: calendar year to read.
        meta: if given, the settings the caller requires. A cached year built
            with anything else raises rather than being silently reused.
        with_states: skip loading the nudged states when only the ERA5
            targets are wanted (the offline stage does not need them).

    Returns:
        ``(fields, time_seconds, states)`` where ``states`` is a dict of
        PhysicsState arrays, or ``None`` when ``with_states`` is false.

    """
    root = Path(root)
    manifest = _manifest_path(root, year)
    if not manifest.exists():
        raise FileNotFoundError(
            f"{year} is not cached under {root} (no manifest; an interrupted "
            f"build leaves the arrays but no marker, so rebuild that year)")
    stored = _read_manifest(manifest)
    if meta is not None and stored != meta:
        diff = {k: (stored.get(k), v) for k, v in meta.items()
                if stored.get(k) != v}
        raise ValueError(
            f"{year} was cached with different settings; stored vs required: "
            f"{diff}. Rebuild it rather than mixing products.")

    with np.load(_era5_path(root, year)) as z:
        fields = {v: z[f"era5__{v}"] for v in VARS_3D}
        time_seconds = z["time_seconds"]

    states = None
    if with_states:
        with np.load(_states_path(root, year)) as z:
            states = {name: z[f"state__{name}"] for name in STATE_FIELDS}
    return fields, time_seconds, states
