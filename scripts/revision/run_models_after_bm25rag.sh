#!/bin/bash
# Espera a que termine e2e_bm25rag (GPU) y a que estén descargados los modelos; luego corre e2e_models.py (R1.13).
cd /c/IAProyectoNestor
until grep -q "^FIN" scripts/revision/out/e2e_bm25rag.log; do sleep 60; done
until ollama list | grep -q "qwen2.5:3b" && ollama list | grep -q "mistral:7b"; do sleep 60; done
echo "[$(date +%H:%M)] inicio e2e_models"
PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_SYMLINKS_WARNING=1 python scripts/revision/e2e_models.py 5 > scripts/revision/out/e2e_models.log 2>&1
echo "[$(date +%H:%M)] fin e2e_models: $(tail -1 scripts/revision/out/e2e_models.log)"
