#!/usr/bin/env bash
# One-shot setup on a RunPod pytorch 2.8 / CUDA 12.8 / Ubuntu 24.04 pod. Run from /workspace.
# Needs HF_TOKEN with access to meta-llama/Llama-3.2-3B-Instruct.
set -ex
cd /workspace
[ -d sipit-psr-steering ] || git clone https://github.com/jinfanfrankhu/sipit-psr-steering
cd sipit-psr-steering && git pull --ff-only
[ -d third_party/steer-like-the-llm ] || git clone https://github.com/Nokia-Bell-Labs/steer-like-the-llm third_party/steer-like-the-llm
git -C third_party/steer-like-the-llm checkout -q 3d916c618d146c5d657f055e432a432b0fa493c6
mkdir -p data
[ -d data/persona_vectors ] || git clone https://github.com/safety-research/persona_vectors data/persona_vectors
git -C data/persona_vectors checkout -q 5faebb1c94b60509acb2f118d8ae85ab3b522fb4
# venv on local container disk: the /workspace volume is a network FS and pip is very slow there
python3 -m venv --system-site-packages /root/venv
. /root/venv/bin/activate
pip install -q 'transformers>=4.52.3,<5' einops 'pandas==2.3.1' matplotlib seaborn pytest tqdm accelerate
pip install -q --no-deps -e third_party/steer-like-the-llm
pip install -q --no-deps -e .
pip install -q hf_transfer  # image sets HF_HUB_ENABLE_HF_TRANSFER=1
# Imported (not called) by the paper's training entry points, plus the Claude judge SDK.
pip install -q anthropic 'openai==1.99.1' backoff 'absl-py==2.3.1' 'langdetect==1.0.9' 'nltk==3.9.2' 'immutabledict==4.2.2'
if [ ! -d data/google-research ]; then
  git clone -q --filter=blob:none --no-checkout https://github.com/google-research/google-research.git data/google-research
  git -C data/google-research sparse-checkout init --cone
  git -C data/google-research sparse-checkout set instruction_following_eval
  git -C data/google-research checkout -q b58316bfe718ba898b4a6f332624186b17140061
fi
python -c "from huggingface_hub import snapshot_download; snapshot_download('meta-llama/Llama-3.2-3B-Instruct', ignore_patterns=['original/*'])"
echo SETUP_DONE
