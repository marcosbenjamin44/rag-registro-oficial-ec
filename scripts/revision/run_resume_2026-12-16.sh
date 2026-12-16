#!/bin/sh
# Reanudación 2026-12-16 tras la interrupción nocturna: corre en serie (memoria) y cada script retoma su salida.
cd /c/IAProyectoNestor
O=scripts/revision/out
export PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_SYMLINKS_WARNING=1
echo "[$(date +%H:%M)] 1) corregido_fuentes"
E2E_CTXS=8192 REV_TAG=corregido_fuentes python scripts/revision/e2e_numctx.py 5 >> $O/e2e_corregido_fuentes.log 2>&1 || echo "corregido FALLÓ"
echo "[$(date +%H:%M)] 2) maxpassage"
bash scripts/revision/run_maxpassage_chain.sh >> $O/maxpassage_chain.log 2>&1 || echo "maxpassage FALLÓ"
echo "[$(date +%H:%M)] 3) chunk_sizes 400/600"
python scripts/revision/chunk_sizes.py >> $O/chunk_sizes.log 2>&1 || echo "chunk_sizes FALLÓ"
echo "[$(date +%H:%M)] FIN"
