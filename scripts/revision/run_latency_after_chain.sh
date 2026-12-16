#!/bin/sh
# Espera a que termine run_resume_2026-12-16.sh (línea FIN en resume_chain.log) y mide latencias con la máquina dedicada (R1.10).
cd /c/IAProyectoNestor
O=scripts/revision/out
until grep -q "FIN" $O/resume_chain.log; do sleep 300; done
sleep 120
echo "[$(date +%H:%M)] latency_clean"
PYTHONIOENCODING=utf-8 python scripts/revision/latency_clean.py 3 > $O/latency_clean.log 2>&1 || echo "latency FALLÓ"
echo "[$(date +%H:%M)] FIN latency"
