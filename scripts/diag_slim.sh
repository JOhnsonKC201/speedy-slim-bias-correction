#!/usr/bin/env bash
# Plain SPEEDY+SLIM vs plain slab: AIMIP diagnostics. Usage: diag_slim.sh [p4k]
set -euo pipefail
cd "/mnt/c/Main JCM/jcm-experiments/experiments/nn-bias-correction"
export PYTHONPATH="/mnt/c/Main JCM/jax-gcm-slim"
PY=/root/jcm/venv/bin/python
ERA=/root/jcm/era5_monthly/era5_monthly_64x32_1979-2022.nc
F=/root/jcm/data/forcing_aimip_t31_7810_2501.nc
O=/root/jcm/aimip_out; D=/root/jcm/aimip_diag_slim; mkdir -p $D
if [ "${1:-}" != p4k ]; then
  $PY tools/aimip_diagnostics.py --era5 $ERA --forcing $F --control plain_slab \
    --run plain_slab=$O/aimip_plain_slab_r1.nc --run plain_slim=$O/aimip_plain_slim_r1.nc \
    --out-dir $D/r1 > $D/r1.log 2>&1
  echo r1 done
fi
WARM="--run p2k=$O/aimip_plain_slim_p2k.nc"
[ -f $O/aimip_plain_slim_p4k.nc ] && WARM="$WARM --run p4k=$O/aimip_plain_slim_p4k.nc"
$PY tools/aimip_diagnostics.py --era5 $ERA --forcing $F --control plain \
  --run plain=$O/aimip_plain_slim_r1.nc $WARM --out-dir $D/warm > $D/warm.log 2>&1
echo warm done
