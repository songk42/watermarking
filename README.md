# Qwen + KGW watermark CLI

Generate a watermarked response or check existing text. The active code is one file, `qwen_watermark.py`, plus `configs/kgw.json`. MarkLLM lives inside `.venv/share/markllm`, keeping third-party source out of the project tree. Its license and source revision remain with the library.

## Install

Use Python 3.11. The existing `.venv` already contains the dependencies and MarkLLM runtime. For a fresh environment:

```sh
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
git clone https://github.com/THU-BPM/MarkLLM.git .venv/share/markllm
git -C .venv/share/markllm checkout 0a4fe8c642b31b8a8c4993615b1c70a0c300d918
```

MarkLLM is distributed as source in this setup rather than a pip package. The CLI locates it relative to the active Python environment (`sys.prefix`); use `.venv/bin/python`. Recreating `.venv` also removes this dependency, so repeat the clone step. `--markllm` can override its location.

## Generate

```sh
.venv/bin/python qwen_watermark.py generate "Explain photosynthesis in simple terms."
.venv/bin/python qwen_watermark.py generate "Explain 光合作用 in simple terms." --output answer.txt
```

The terminal prints only the response to stdout; model-loading messages go to stderr. KGW is always enabled. Defaults: Qwen2.5-1.5B-Instruct, CPU, seed 42, 180–220 new tokens, temperature .8, top-p .95, top-k 20. No extra language instruction is appended. Text may end mid-sentence at the token limit.

## Check

```sh
.venv/bin/python qwen_watermark.py check --file answer.txt
.venv/bin/python qwen_watermark.py check "Text to inspect here."
cat answer.txt | .venv/bin/python qwen_watermark.py check
```

Example JSON fields: `is_watermarked`, `z_score`, `threshold`, `token_count`. Detection loads only the tokenizer and model configuration, not the model weights, and re-tokenizes the supplied text. The rule is strictly `z_score > 4`. Short texts can produce unreliable decisions; this is statistical detection, not proof of provenance.

## Options

Use `--offline` for cached files only, `--device cuda` on a GPU, and `--model`, `--revision`, `--config`, or `--markllm` to select compatible assets. Generation also accepts `--seed`, `--min-tokens`, `--max-tokens`, and `--output`. Both commands accept positional text, `--file`, or stdin.

```sh
.venv/bin/python qwen_watermark.py generate --help
.venv/bin/python qwen_watermark.py check --help
```

Generation and detection must use the same tokenizer, model vocabulary size, KGW configuration/key and device. Default config is unchanged: gamma=.5, delta=2, prefix_length=1, time/left scheme, z-threshold=4. CPU and CUDA are supported; MarkLLM's KGW RNG is not MPS compatible. Reusing a seed does not guarantee identical results across devices or library versions. `configs/kgw.json` contains an experiment key, not a protected production secret.
