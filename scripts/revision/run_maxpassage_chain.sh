#!/usr/bin/env bash
# Cadena R2.02a: max-passage en el conjunto base (referencia + ampliado) y luego en el parafraseado.
# Cada fase retoma donde quedó y se reintenta hasta 5 veces si falla (p. ej. timeout de Qdrant).
cd /c/IAProyectoNestor
export PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_SYMLINKS_WARNING=1
O=scripts/revision/out
for fase in base para; do
  log=$O/maxpassage.log; [ $fase = para ] && log=$O/maxpassage_para.log
  for intento in 1 2 3 4 5; do
    echo "[$(date +%H:%M)] $fase intento $intento"
    python scripts/revision/maxpassage.py $fase >> $log 2>&1 && break
    echo "[$(date +%H:%M)] $fase falló (intento $intento)"; sleep 30
  done
  tail -1 $log | grep -q "^FIN" || { echo "$fase NO terminó"; exit 1; }
done
echo "[$(date +%H:%M)] FIN cadena"
