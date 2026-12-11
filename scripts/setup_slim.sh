#!/bin/bash
# Unpack the SPEEDY+SLIM code next to the slab copies (which stay untouched)
# and stage SLIM's T31 surface properties. Outputs go to /scr.
set -eu
J=$HOME/jcm31
C=$J/code
I=$J/incoming
S=/scr/johnsonkc201/jcm31
mkdir -p "$S/out" "$S/logs"

# jax-gcm: a copy of the 3.1.0 tree with the speedy-slim files over it.
rm -rf "$C/jax-gcm-slim"
cp -a "$C/jax-gcm-3.1.0" "$C/jax-gcm-slim"
tar -xzf "$I/jaxgcm_slim_files.tgz" -C "$C/jax-gcm-slim"

# Experiments code at the slim-land commit.
rm -rf "$C/nnbc-slim" "$C/nnbc-slim.tmp"
mkdir -p "$C/nnbc-slim.tmp"
tar -xzf "$I/nnbc_slim.tgz" -C "$C/nnbc-slim.tmp"
mv "$C/nnbc-slim.tmp/experiments/nn-bias-correction" "$C/nnbc-slim"
rm -rf "$C/nnbc-slim.tmp"

xz -dc "$I/slim_t31.nc.xz" > "$J/data/slim_t31.nc"
md5sum "$J/data/slim_t31.nc"

cd "$C/nnbc-slim"
PYTHONPATH="$C/jax-gcm-slim" JAX_PLATFORMS=cpu "$J/venv-310/bin/python" -c "
import jcm, jcm.physics.surface.speedy_slim_land as m
from jcm.physics.speedy.speedy_terms import SPEEDY_LAND_MODELS
print(jcm.__file__, SPEEDY_LAND_MODELS)"
