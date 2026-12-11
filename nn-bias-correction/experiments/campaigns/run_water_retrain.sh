#!/usr/bin/env bash
# Water-constrained retrain on slab-land SPEEDY (jax-gcm 3.1), laptop GPU.
# The November AIMIP chain (/root/jcm/retrain_chain.sh, MODE=full) with two
# changes only: --water-constraint WC at stage 1 (later stages inherit it) and
# the slab-land cache. Usage: retrain_wc.sh MODE WC SEED
#   MODE=mini : 2003 train / 2010 val, a few updates per stage, out to
#               /root/jcm/water_check/mini (checks the chain runs for WC)
#   MODE=full : 1995-2009 train / 2010-2014 val, the November settings,
#               out to the experiment's terms/
# Stops at the first failing stage; status lines in $LOG/STATUS.
set -uo pipefail
MODE="$1"; WC="$2"; SEED="$3"
E="/mnt/c/Main JCM/jcm-experiments/experiments/nn-bias-correction"
PY=/root/jcm/venv-310-gpu/bin/python
CACHE=/root/jcm/era5_cache_aimip_slab
F=/root/jcm/data/forcing_aimip_t31_7810_2501.nc
SHORT=$([ "$WC" = column_zero ] && echo cz || echo "$WC")
TAG=t31_aimip_slab_${SHORT}_s${SEED}
LOG=/root/jcm/logs/retrain_wc_${MODE}_${SHORT}_s${SEED}
mkdir -p "$LOG"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
cd "$E"

if [ "$MODE" = mini ]; then
  OUT=/root/jcm/water_check/mini; TRAIN=2003; VAL=2010
  POOL=3; CPOOL=2; OFF_STEPS=(--steps 50); UPDATES=3,3,3,3; CUPDATES=2
else
  OUT="$E/terms"; TRAIN=1995-2009; VAL=2010-2014
  POOL=15; CPOOL=15; OFF_STEPS=(); UPDATES=500,500,500,250; CUPDATES=210
fi
mkdir -p "$OUT"

stage() {   # stage NAME cmd...
  local name="$1"; shift
  echo "$(date -Is) START $name" >> "$LOG/STATUS"
  local t0=$SECONDS
  "$@" > "$LOG/$name.log" 2>&1
  local rc=$?
  echo "$(date -Is) END $name rc=$rc wall=$((SECONDS - t0))s" >> "$LOG/STATUS"
  if [ $rc -ne 0 ]; then
    echo "CHAIN STOPPED at $name (rc=$rc)" >> "$LOG/STATUS"; exit $rc
  fi
}

stage offline $PY tools/train_offline_multiyear.py --years "$TRAIN" --val-years "$VAL" \
    --hidden 256,256,256 --root "$CACHE" --forcing-file "$F" "${OFF_STEPS[@]}" \
    --seed "$SEED" --max-year 2014 --water-constraint "$WC" \
    --out "$OUT/offline_term_${TAG}.npz"

stage online $PY tools/train_online_multiyear.py \
    "$OUT/offline_term_${TAG}.npz" "$OUT/online_term_${TAG}.npz" \
    --years "$TRAIN" --start-pool "$POOL" --updates "$UPDATES" --seed "$SEED" \
    --cache-root "$CACHE" --forcing-file "$F"

stage finetune $PY tools/finetune_climatology.py \
    "$OUT/online_term_${TAG}.npz" "$OUT/online_term_${TAG}_insol.npz" \
    --years "$TRAIN" --start-pool "$CPOOL" --n-steps 1440 --rollout-steps 48 \
    --lam 1.0 --updates "$CUPDATES" --lr 2.5e-5 --pole-floor 0.3 \
    --context insol --cache-root "$CACHE" --forcing-file "$F"

stage taper env CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu $PY tools/add_surface_taper.py \
    "$OUT/online_term_${TAG}_insol.npz" "$OUT/online_term_${TAG}_insol_vt.npz" 0.7 1.0

# The saved term must still carry the constraint after every rebuild.
stage check env JAX_PLATFORMS=cpu $PY -c "
import sys; sys.path.insert(0, '.')
from bias_correction import load_bias_correction
t = load_bias_correction('$OUT/online_term_${TAG}_insol_vt.npz')
print('water_constraint', t.water_constraint)
assert t.water_constraint == '$WC', t.water_constraint
"
echo "$(date -Is) CHAIN DONE -> $OUT/online_term_${TAG}_insol_vt.npz" >> "$LOG/STATUS"
