#!/bin/zsh
# fetch_texts.sh DEST: the source texts make_tokens.py reads (QB_TEXTS), all public. Run on the laptop, then rsync DEST
# to the test machine. Hamlet and wikitext-2 come from local copies (hamlet-cached, the HF datasets cache).
set -e
mkdir -p $1 && cd $1
HF=https://huggingface.co/datasets
curl -sfL -o gsm8k_test.parquet $HF/openai/gsm8k/resolve/main/main/test-00000-of-00001.parquet                # MIT
curl -sfL -o math_intalg_test.parquet $HF/EleutherAI/hendrycks_math/resolve/main/intermediate_algebra/test-00000-of-00001.parquet  # MIT
curl -sfL -o math_numtheory_test.parquet $HF/EleutherAI/hendrycks_math/resolve/main/number_theory/test-00000-of-00001.parquet       # MIT
curl -sfL -o ultrachat_test_sft.parquet $HF/HuggingFaceH4/ultrachat_200k/resolve/main/data/test_sft-00000-of-00001-f7dfac4afe5b93f4.parquet  # MIT
cp ~/dev/hamlet-cached/data/hamlet_gutenberg.txt .                                                             # public domain
cp ~/.cache/huggingface/datasets/wikitext/wikitext-2-raw-v1/0.0.0/*/wikitext-test.arrow .                     # CC BY-SA
shasum -a 256 * > SHA256SUMS; cat SHA256SUMS
