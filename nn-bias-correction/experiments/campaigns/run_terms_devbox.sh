#!/bin/bash
# AIMIP r1/+2K/+4K on ds-serv8 CPUs for each water-constrained term given by
# tag (e.g. cz_s0 rain_s0), terms in ~/jcm31/terms. Same command as the plain
# slab-land runs (run_plain_slab.sh) plus --term. 16 cores and nice 10 each.
set -u
J=$HOME/jcm31
PY=$HOME/jcm31/venv-310/bin/python
D=$J/data
L=$J/logs
cd "$J/code/nn-bias-correction"
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
first=${CORE0:-96}
i=0
for tag in "$@"; do
    term=$J/terms/online_term_t31_aimip_slab_${tag}_insol_vt.npz
    [ -s "$term" ] || { echo "term_$tag missing $(date +%F_%H:%M)" >> "$L/status.txt"; continue; }
    for exp in r1 p2k p4k; do
        f=$D/forcing_aimip_t31_7810_2501.nc
        [ "$exp" = p2k ] && f=$D/forcing_aimip_t31_7810_2501_p2K.nc
        [ "$exp" = p4k ] && f=$D/forcing_aimip_t31_7810_2501_p4K.nc
        c0=$((first + 16 * i)); c1=$((c0 + 15)); i=$((i + 1))
        (nice -n 10 taskset -c "$c0-$c1" "$PY" tools/run_aimip.py --land-model slab \
            --chunk-days 30 --forcing "$f" --term "$term" \
            --out "$J/out/aimip_term_slab_${tag}_${exp}.nc" > "$L/term_${tag}_${exp}.log" 2>&1
         echo "term_${tag}_${exp} exit $? $(date +%F_%H:%M)" >> "$L/status.txt") &
    done
done
wait
echo "terms done $* $(date +%F_%H:%M)" >> "$L/status.txt"
