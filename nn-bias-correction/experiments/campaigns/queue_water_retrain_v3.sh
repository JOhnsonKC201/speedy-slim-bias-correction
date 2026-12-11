#!/usr/bin/env bash
# Smoke v3 (configs/smoke-water-constraint-v3.yaml), then seed 7, then the
# AIMIP runs on ds-serv8. Waits for the v2 queue (jcm-retrain) to finish the
# rain seed-0 chain. One heavy job at a time on the laptop.
set -u
E="/mnt/c/Main JCM/jcm-experiments/experiments/nn-bias-correction"
EWIN="C:/Main JCM/jcm-experiments/experiments/nn-bias-correction"
W=/root/jcm/water_check
L=$W/logs
F=/root/jcm/data/forcing_aimip_t31_7810_2501.nc
PY=/root/jcm/venv-310/bin/python
SSH=/mnt/c/Windows/System32/OpenSSH/ssh.exe
SCP=/mnt/c/Windows/System32/OpenSSH/scp.exe
note() { echo "$1 $(date +%F_%H:%M)" >> "$L/status.txt"; }

server_runs() {   # server_runs TAG CORE0: send the term, start r1/p2K/p4K
    local tag=$1 core0=$2
    local term="online_term_t31_aimip_slab_${tag}_insol_vt.npz"
    (cd /mnt/c && $SCP -q -o BatchMode=yes "$EWIN/terms/$term" climate-lab:jcm31/terms/)
    note "v3 upload_$tag exit $?"
    $SSH -o BatchMode=yes climate-lab "cd ~/jcm31; CORE0=$core0 setsid nohup bash run_terms.sh $tag > logs/run_terms_$tag.out 2>&1 < /dev/null &"
    note "v3 server_runs_$tag exit $?"
}

while systemctl is-active --quiet jcm-retrain; do sleep 60; done
note "v3 start"

pass=0
for short in cz rain; do
    term="$E/terms/online_term_t31_aimip_slab_${short}_s0_insol_vt.npz"
    out=$W/smoke/aimip_6month_v3_${short}_s0.nc
    [ -s "$term" ] || { note "v3 term_${short}_s0 missing"; continue; }
    (cd "$E" && JAX_PLATFORMS=cpu $PY tools/run_aimip.py --land-model slab \
        --forcing "$F" --term "$term" --start 1979-01-01 --end 1979-07-01 \
        --chunk-days 31 --out "$out" > "$L/smoke_v3_aimip_$short.log" 2>&1)
    note "v3 aimip_${short}_s0 exit $?"
    JAX_PLATFORMS=cpu $PY $W/check_months.py "$out" >> "$L/status.txt" 2>&1
    rc=$?; note "v3 smoke_check_${short} exit $rc"
    [ $rc -eq 0 ] && pass=$((pass + 1))
done

if [ $pass -ne 2 ]; then
    note "smoke v3 did not pass both arms ($pass of 2); seed 7 NOT run"
    exit 1
fi
note "smoke v3 PASSED both arms"
server_runs rain_s0 144
for wc in column_zero rain; do
    short=$([ "$wc" = column_zero ] && echo cz || echo rain)
    bash $W/retrain_wc.sh full "$wc" 7; rc=$?; note "full_${wc}_s7 exit $rc"
    [ $rc -eq 0 ] || continue
    [ "$short" = cz ] && server_runs cz_s7 192 || server_runs rain_s7 48
done
note "v3 queue done"
