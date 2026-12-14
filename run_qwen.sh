#!/bin/bash
# Resumable: Qwen probes, then combined (per-fact) probes for both models.
cd /home/user/project && . .venv/bin/activate
until python src/extract.py qwen3b >> results/log_qwen3b.txt 2>&1 && [ "$(wc -l < results/probes_qwen3b.jsonl)" -ge 4800 ]; do sleep 5; done
for m in qwen3b smol500m; do
  until python src/extract_combined.py $m >> results/log_$m.txt 2>&1 && [ "$(wc -l < results/combined_$m.jsonl)" -ge 800 ]; do sleep 5; done
done
echo ALLDONE > results/RUN_DONE
