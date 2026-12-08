#!/bin/zsh
# Zero-shot evaluation of several small models in turn; each is removed from the HF cache afterwards to save disk.
cd "${0:A:h}/../.."
for m in mlx-community/Qwen3.5-4B-4bit mlx-community/granite-4.1-3b-4bit mlx-community/gemma-4-e4b-it-4bit \
         mlx-community/Ministral-3-3B-Instruct-2512-4bit mlx-community/Phi-4-mini-instruct-4bit \
         mlx-community/Qwen3.5-2B-4bit; do
  echo "=== $m $(date +%T)"
  .venv-eval/bin/python src/evaluation/run_eval.py "$m" 2>&1 | grep -vE "Fetching|it/s\]" | tail -3
  rm -rf ~/.cache/huggingface/hub/models--${m//\//--}
done
echo "ALL DONE $(date +%T)"
