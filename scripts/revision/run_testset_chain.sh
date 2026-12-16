#!/bin/sh
# Conjunto de prueba congelado (anotacion/CONGELADO.txt, 2026-12-16): primero 1 repetición de cada sistema para
# armar ya las hojas de evaluación ciega de los abogados; luego el pool TREC; luego las repeticiones 2-5 (retoma).
cd /c/IAProyectoNestor
O=scripts/revision/out
export PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_SYMLINKS_WARNING=1 EVAL_SET=test
for R in 1 5; do
  echo "[$(date +%H:%M)] original_fuentes reps=$R"
  E2E_CTXS=8192 REV_TAG=original_fuentes RAG_SPARSE_MODE=tfidf RAG_CITE_REPAIR=0 RAG_JUDGE=rule python scripts/revision/e2e_numctx.py $R >> $O/e2e_test_original.log 2>&1 || echo "original FALLÓ"
  echo "[$(date +%H:%M)] corregido_fuentes reps=$R"
  E2E_CTXS=8192 REV_TAG=corregido_fuentes python scripts/revision/e2e_numctx.py $R >> $O/e2e_test_corregido.log 2>&1 || echo "corregido FALLÓ"
  if [ $R = 1 ]; then
    echo "[$(date +%H:%M)] RONDA1 LISTA"
    echo "[$(date +%H:%M)] pool corregido"
    python scripts/revision/build_pool.py run ai/eval/test_set.json >> $O/pool_test.log 2>&1 || echo "pool corregido FALLÓ"
    echo "[$(date +%H:%M)] pool original"
    RAG_SPARSE_MODE=tfidf RAG_JUDGE=rule python scripts/revision/build_pool.py run ai/eval/test_set.json >> $O/pool_test.log 2>&1 || echo "pool original FALLÓ"
  fi
done
echo "[$(date +%H:%M)] FIN"
