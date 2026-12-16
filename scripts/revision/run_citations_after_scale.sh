#!/bin/sh
# R1.18: espera a que termine scale_curve.py y corre original/corregido a 8192 guardando las fuentes (5 semillas).
cd /c/IAProyectoNestor
O=scripts/revision/out
# scale_curve corre como el proceso 4744 (lanzado 14:34); termina cuando el proceso sale o hay 936 filas
while ps -p 4744 >/dev/null 2>&1 && [ "$(wc -l < $O/scale_curve.jsonl)" -lt 936 ]; do sleep 120; done
sleep 60
echo "[$(date +%H:%M)] scale_curve terminó; empieza original_fuentes"
E2E_CTXS=8192 REV_TAG=original_fuentes RAG_SPARSE_MODE=tfidf RAG_CITE_REPAIR=0 RAG_JUDGE=rule PYTHONIOENCODING=utf-8 python scripts/revision/e2e_numctx.py 5 > $O/e2e_original_fuentes.log 2>&1 || echo "original FALLÓ"
echo "[$(date +%H:%M)] corregido_fuentes"
E2E_CTXS=8192 REV_TAG=corregido_fuentes PYTHONIOENCODING=utf-8 python scripts/revision/e2e_numctx.py 5 > $O/e2e_corregido_fuentes.log 2>&1 || echo "corregido FALLÓ"
echo "[$(date +%H:%M)] fin"
