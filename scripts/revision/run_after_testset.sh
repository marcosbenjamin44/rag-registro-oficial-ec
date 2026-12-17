#!/bin/sh
# 16/12 20:30: la cadena de chunk_sizes y la de latencia se detuvieron por falta de memoria. Se relanzan en serie
# cuando termine run_testset_chain.sh (línea FIN en testset_chain.log), una sola tarea a la vez.
cd /c/IAProyectoNestor
O=scripts/revision/out
export PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_SYMLINKS_WARNING=1
until grep -q "FIN" $O/testset_chain.log; do sleep 300; done
echo "[$(date +%H:%M)] chunk_sizes 400/600 (retoma)"
python scripts/revision/chunk_sizes.py >> $O/chunk_sizes.log 2>&1 || echo "chunk_sizes FALLÓ"
sleep 120
echo "[$(date +%H:%M)] latency_clean"
python scripts/revision/latency_clean.py 3 > $O/latency_clean.log 2>&1 || echo "latency FALLÓ"
echo "[$(date +%H:%M)] FIN"
