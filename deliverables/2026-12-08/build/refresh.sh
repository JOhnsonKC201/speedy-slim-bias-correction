#!/usr/bin/env bash
# Rebuild the 8 Dec Duncan update from the scored runs in WSL.
# Run from Git Bash: bash "C:/JCM update for Duncan - 8 Dec/build/refresh.sh"
# The scoring itself: tools/score_falsifier.py and tools/aimip_diagnostics.py
# in jcm-experiments (see LOG.md 2026-12-07T11:30), outputs in
# /root/jcm/aimip_diag_water and /root/jcm/aimip_diag_slab.
set -euo pipefail
ROOT="C:/JCM update for Duncan - 8 Dec"
WROOT="/mnt/c/JCM update for Duncan - 8 Dec"
PY="C:/Users/johns/AppData/Local/Programs/Python/Python313/python.exe"

# 1. Copy the CSVs and figures out of WSL.
MSYS_NO_PATHCONV=1 wsl.exe -e bash -c "set -e; R=\"$WROOT/build\"; D=/root/jcm/aimip_diag_water
cp \$D/falsifier.csv \$D/verdict.json \"\$R/data/\"
for a in cz rain; do for f in water_budget metrics trends enso; do cp \$D/r1_\$a/\$f.csv \"\$R/data/r1_\${a}_\$f.csv\"; done; done
for t in cz_s0 cz_s7 rain_s0 rain_s7; do cp \$D/warm_\$t/sst_response.csv \"\$R/data/warm_\$t.csv\"; done
cp /root/jcm/aimip_diag_slab/sst_response.csv \"\$R/data/warm_plain.csv\""

# 2. Numbers, figure, PDF.
cd "$ROOT/build"
"$PY" make_numbers.py
~/.local/bin/tectonic.exe -X compile progress_note.tex 2>&1 | grep -E "Writing|error" || true
cp progress_note.pdf "$ROOT/attachments/progress_note.pdf"

# 3. PDF check: no undefined references, no em or en dashes.
MSYS_NO_PATHCONV=1 wsl.exe -e bash -c '/root/jcm/tools/bin/python - <<"EOF"
import pymupdf
d = pymupdf.open("/mnt/c/JCM update for Duncan - 8 Dec/attachments/progress_note.pdf")
t = "".join(p.get_text() for p in d)
bad = t.count("??") + t.count("\u2014") + t.count("\u2013")
print("pages", len(d), "problems", bad)
raise SystemExit(1 if bad else 0)
EOF'

# 4. Workbook (attachments/ holds only what Duncan gets) and zip.
"$PY" make_workbook.py
powershell.exe -NoProfile -Command "Compress-Archive -Path '$ROOT\\attachments\\*' -DestinationPath '$ROOT\\attachments.zip' -Force"
ls -la "$ROOT/attachments"
