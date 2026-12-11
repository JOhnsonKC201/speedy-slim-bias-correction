#!/usr/bin/env bash
# After the formal smoke: a mini chain per arm, then the four full retrains
# (column_zero and rain, seeds 0 and 7), strictly one at a time.
set -u
W=/root/jcm/water_check
L=$W/logs
while systemctl is-active --quiet jcm-slab-cache || systemctl is-active --quiet jcm-smoke; do
    sleep 60
done
grep -q "^smoke done" "$L/status.txt" || { echo "retrain queue skipped: smoke did not finish $(date +%F_%H:%M)" >> "$L/status.txt"; exit 1; }
for wc in column_zero rain; do
    bash $W/retrain_wc.sh mini "$wc" 0
    rc=$?; echo "mini_$wc exit $rc $(date +%F_%H:%M)" >> "$L/status.txt"
    [ $rc -eq 0 ] || { echo "retrain queue stopped at mini_$wc" >> "$L/status.txt"; exit $rc; }
done
for seed in 0 7; do
    for wc in column_zero rain; do
        bash $W/retrain_wc.sh full "$wc" "$seed"
        echo "full_${wc}_s$seed exit $? $(date +%F_%H:%M)" >> "$L/status.txt"
    done
done
echo "retrain queue done $(date +%F_%H:%M)" >> "$L/status.txt"
