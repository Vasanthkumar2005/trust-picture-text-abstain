#!/bin/bash
# Runs probe extraction for both models; resumes where it stopped.
cd /home/user/project && . .venv/bin/activate
for m in smol500m qwen3b; do
  until python src/extract.py $m >> results/log_$m.txt 2>&1 && [ "$(wc -l < results/probes_$m.jsonl)" -ge 4800 ]; do sleep 5; done
  until python src/extract_combined.py $m >> results/log_$m.txt 2>&1 && [ "$(wc -l < results/combined_$m.jsonl)" -ge 800 ]; do sleep 5; done
done
echo ALLDONE >> results/log_qwen3b.txt
