#!/bin/bash
# Resumable probe runs on the COCO-Counterfactuals set (Phase 7).
cd /home/user/project && . .venv/bin/activate
for m in qwen3b smol500m; do
  until python src/extract.py $m cococf >> results/log_${m}_cococf.txt 2>&1 && [ "$(wc -l < results/probes_${m}_cococf.jsonl)" -ge 2400 ]; do sleep 5; done
done
echo ALLDONE > results/RUN_DONE_cococf
