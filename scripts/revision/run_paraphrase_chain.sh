#!/usr/bin/env bash
# Cadena R2.03b: espera a que termine e2e_numctx (usa la GPU), genera las paráfrasis y evalúa la recuperación.
cd /c/IAProyectoNestor
export PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_SYMLINKS_WARNING=1
O=scripts/revision/out
until grep -q "^FIN" $O/e2e_numctx_corregido.log 2>/dev/null; do
  if grep -q "Traceback" $O/e2e_numctx_original.log $O/e2e_numctx_corregido.log 2>/dev/null; then echo "e2e con error; sigo igual"; break; fi
  sleep 60
done
echo "[$(date +%H:%M)] generando paráfrasis"
python scripts/revision/gen_paraphrase.py > $O/gen_paraphrase.log 2>&1 || { echo "gen_paraphrase FALLÓ"; exit 1; }
echo "[$(date +%H:%M)] baselines léxicos (sistema original)"
SYNTH_SET=synthetic_paraphrased.json REV_TAG=para RAG_SPARSE_MODE=tfidf python scripts/revision/baselines.py lexico > $O/baselines_lex_para.log 2>&1 || echo "lexico FALLÓ"
echo "[$(date +%H:%M)] re-ranker (sistema original)"
SYNTH_SET=synthetic_paraphrased.json REV_TAG=para RAG_SPARSE_MODE=tfidf BASELINES_BGE=0 python scripts/revision/baselines.py rerank > $O/baselines_rr_para.log 2>&1 || echo "rerank original FALLÓ"
echo "[$(date +%H:%M)] re-ranker (sistema corregido)"
SYNTH_SET=synthetic_paraphrased.json REV_TAG=para_corregido RAG_SPARSE_MODE=bm25 BASELINES_BGE=0 python scripts/revision/baselines.py rerank > $O/baselines_rr_para_corregido.log 2>&1 || echo "rerank corregido FALLÓ"
echo "[$(date +%H:%M)] FIN cadena"
