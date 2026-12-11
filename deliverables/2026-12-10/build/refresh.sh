#!/usr/bin/env bash
# Rebuild the 10 Dec Duncan update (plain SPEEDY+SLIM vs plain slab).
# Run from Git Bash: bash "C:/JCM update for Duncan - 10 Dec/build/refresh.sh"
# The diagnostics themselves (rerun when the +4K SLIM run lands):
#   C:/jcm_stage/diag_slim.sh in WSL -> /root/jcm/aimip_diag_slim/{r1,warm}
#   tools/land_water.py              -> /root/jcm/aimip_diag_slim/land_water.csv
set -euo pipefail
ROOT="C:/JCM update for Duncan - 10 Dec"
WROOT="/mnt/c/JCM update for Duncan - 10 Dec"
NNBC="/mnt/c/Main JCM/jcm-experiments/experiments/nn-bias-correction"
PY="C:/Users/johns/AppData/Local/Programs/Python/Python313/python.exe"

# 1. CSVs out of WSL, and the two the tools do not write.
MSYS_NO_PATHCONV=1 wsl.exe -e bash -c "set -e; R=\"$WROOT/build/data\"; D=/root/jcm/aimip_diag_slim
for f in metrics water_budget trends enso; do cp \$D/r1/\$f.csv \"\$R/r1_\$f.csv\"; done
cp \$D/warm/sst_response.csv \"\$R/warm_slim.csv\"
cp /root/jcm/aimip_diag_slab/sst_response.csv \"\$R/warm_slab.csv\"
cp \$D/land_water.csv \"\$R/land_water.csv\"
cd \"$NNBC\" && PYTHONPATH=\"/mnt/c/Main JCM/jax-gcm-slim:.\" /root/jcm/venv/bin/python \"$WROOT/build/extra_metrics.py\" \"\$R\" > /dev/null 2>&1"

# 2. Numbers, figure, PDF.
cd "$ROOT/build"
"$PY" make_numbers.py
~/.local/bin/tectonic.exe -X compile progress_note.tex 2>&1 | grep -E "Writing|error" || true
cp progress_note.pdf "$ROOT/attachments/progress_note.pdf"

# 3. PDF check: no undefined references, no em or en dashes.
MSYS_NO_PATHCONV=1 wsl.exe -e bash -c '/root/jcm/tools/bin/python - <<"EOF"
import pymupdf
d = pymupdf.open("/mnt/c/JCM update for Duncan - 10 Dec/attachments/progress_note.pdf")
t = "".join(p.get_text() for p in d)
bad = t.count("??") + t.count("\u2014") + t.count("\u2013")
print("pages", len(d), "problems", bad)
raise SystemExit(1 if bad else 0)
EOF'

# 4. Workbook (attachments/ holds only what Duncan gets) and zip.
"$PY" make_workbook.py
powershell.exe -NoProfile -Command "Compress-Archive -Path '$ROOT\\attachments\\*' -DestinationPath '$ROOT\\attachments.zip' -Force"
ls -la "$ROOT/attachments"
