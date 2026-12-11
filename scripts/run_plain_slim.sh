#!/bin/bash
# Plain SPEEDY+SLIM, AIMIP 1979-2025 (r1, +2K, +4K) on ds-serv8 CPUs, with
# SLIM's surface maps unchanged. Same command as run_plain_slab.sh apart from
# the land; code from code/nnbc-slim and code/jax-gcm-slim, outputs in /scr.
set -u
J=$HOME/jcm31
S=/scr/johnsonkc201/jcm31
PY=$J/venv-310/bin/python
D=$J/data
L=$S/logs
cd "$J/code/nnbc-slim"
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONPATH=$J/code/jax-gcm-slim
run() {
    name=$1; cores=$2; shift 2
    nice -n 10 taskset -c "$cores" "$PY" tools/run_aimip.py --land-model slim \
        --slim-file "$D/slim_t31.nc" --chunk-days 30 "$@" > "$L/$name.log" 2>&1
    echo "$name exit $? $(date +%F_%H:%M)" >> "$L/status.txt"
}
echo "start $(date +%F_%H:%M)" >> "$L/status.txt"
run plain_slim_r1  192-207 --forcing "$D/forcing_aimip_t31_7810_2501.nc"     --out "$S/out/aimip_plain_slim_r1.nc" &
run plain_slim_p2k 208-223 --forcing "$D/forcing_aimip_t31_7810_2501_p2K.nc" --out "$S/out/aimip_plain_slim_p2k.nc" &
run plain_slim_p4k 224-239 --forcing "$D/forcing_aimip_t31_7810_2501_p4K.nc" --out "$S/out/aimip_plain_slim_p4k.nc" &
wait
echo "all done $(date +%F_%H:%M)" >> "$L/status.txt"
