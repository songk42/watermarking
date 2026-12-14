"""Run GLUECoS MT_EN_HI (CMU Hinglish DoG) dialogue snippets through KGW.

For each parallel English/Hinglish snippet:
  human_en / human_hi   detection on the unwatermarked human text (false-positive baseline)
  wm_hi                 watermarked continuation of the Hinglish (code-switched) snippet
  wm_en                 watermarked continuation of the English snippet
  wm_hi->en             wm_hi translated to English by the same model, no watermark
  wm_en->hi             wm_en translated to Hinglish by the same model, no watermark
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import qwen_watermark as qw  # noqa: E402

PROMPTS = {
    'hi': ('Continue this conversation about a movie. Reply as the next speaker in Hinglish '
           '(romanized Hindi mixed with English, like the messages below).\n\n{}'),
    'en': 'Continue this conversation about a movie. Reply as the next speaker in English.\n\n{}',
}
TRANSLATE = {
    'en': 'Translate the following text into English. Output only the translation.\n\n{}',
    'hi': ('Translate the following text into Hinglish (romanized Hindi mixed with English, '
           'written in Latin script). Output only the translation.\n\n{}'),
}


def load_snippets(path, n, turns):
    pairs = [line.split('\t') for line in path.read_text(encoding='utf-8').splitlines()]
    pairs = [(en.strip(), hi.strip()) for en, hi in pairs if len(en.split()) > 2 and len(hi.split()) > 2]
    stride = max(turns, len(pairs) // n)
    snippets = []
    for start in range(0, len(pairs) - turns + 1, stride)[:n]:
        chunk = pairs[start:start + turns]
        snippets.append(dict(index=start,
                             en='\n'.join(f'{"AB"[i % 2]}: {en}' for i, (en, _) in enumerate(chunk)),
                             hi='\n'.join(f'{"AB"[i % 2]}: {hi}' for i, (_, hi) in enumerate(chunk))))
    return snippets


def chat(tokenizer, model, prompt, processors, max_tokens, min_tokens=0, seed=None):
    import torch
    seed = SEED if seed is None else seed
    from transformers import LogitsProcessorList
    torch.manual_seed(seed)
    text = tokenizer.apply_chat_template([{'role': 'user', 'content': prompt}],
                                         tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors='pt').to(model.device)
    with torch.inference_mode():
        ids = model.generate(**inputs, min_new_tokens=min_tokens, max_new_tokens=max_tokens,
                             do_sample=True, temperature=0.8, top_p=0.95, top_k=20,
                             pad_token_id=tokenizer.eos_token_id,
                             logits_processor=LogitsProcessorList(processors))
    return tokenizer.decode(ids[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()


# --method name -> (MarkLLM algorithm, config). sirm = X-SIR without cross-lingual clusters (ablation).
METHODS = {'kgw': ('KGW', 'kgw.json'), 'unigram': ('Unigram', 'unigram.json'),
           'xsir': ('XSIR', 'xsir.json'), 'sirm': ('XSIR', 'sirm.json')}
# Replicates (experiments/make_replicate.py): WM_SEED sets the sampling seed of every chat() call and
# WM_CONFIG_DIR the directory of watermark configs, i.e. the key. Defaults are replicate 0 (seed 42, configs/).
SEED = int(os.environ.get('WM_SEED', 42))
CONFIG_DIR = Path(os.environ.get('WM_CONFIG_DIR', ROOT/'configs'))
if 'WM_SEED' in os.environ or 'WM_CONFIG_DIR' in os.environ:
    print(f'replicate: sampling seed {SEED}, watermark configs {CONFIG_DIR}', file=sys.stderr, flush=True)


def method_args(method):
    algorithm, config = METHODS[method]
    return ['--algorithm', algorithm, '--config', str(CONFIG_DIR/config)]


def scored_units(watermark, n):
    """Number of per-token values the detector averages or counts (0 = too short to score)."""
    if watermark.config.algorithm_name == 'XSIR':  # first chunk is context only
        return max(n - watermark.config.chunk_length, 0)
    return max(n - getattr(watermark.config, 'prefix_length', 0), 0)


def detect(tokenizer, watermark, text):
    n = len(tokenizer.encode(text, add_special_tokens=False))
    m = scored_units(watermark, n)
    if m < 1:
        return dict(z=None, flagged=None, tokens=n)
    r = watermark.detect_watermark(text, return_dict=True)
    det = dict(z=round(float(r['score']), 3 if watermark.config.algorithm_name != 'XSIR' else 5),
               flagged=bool(r['is_watermarked']), tokens=n)
    if watermark.config.algorithm_name != 'KGW':
        det['scored'] = m
    return det


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, default=Path.home()/'GLUECoS/Data/Processed_Data/MT_EN_HI/valid.txt')
    p.add_argument('--n', type=int, default=12, help='Number of snippets')
    p.add_argument('--turns', type=int, default=6, help='Utterances per snippet')
    p.add_argument('--min-tokens', type=int, default=180)
    p.add_argument('--max-tokens', type=int, default=220)
    p.add_argument('--out', type=Path, default=ROOT/'results/gluecos_mt.jsonl')
    p.add_argument('--model', default='Qwen/Qwen2.5-1.5B-Instruct', help='Generator, detector tokenizer and translator')
    p.add_argument('--method', default='kgw', choices=['kgw', 'unigram', 'xsir', 'sirm'], help='Watermark (default: kgw)')
    p.add_argument('--offline', action='store_true')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu',
                   help='KGW green lists differ between CPU and CUDA; detect on the device used to generate')
    cli = p.parse_args()

    args = qw.build_parser().parse_args(['generate', 'x', '--device', cli.device, '--model', cli.model] + method_args(cli.method) + (['--offline'] if cli.offline else []))
    tokenizer, model, watermark = qw.load_watermark(args)
    cli.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if cli.out.exists():
        done = {json.loads(line)['index'] for line in cli.out.read_text().splitlines() if line.strip()}

    for snip in load_snippets(cli.data, cli.n, cli.turns):
        if snip['index'] in done:
            continue
        t0 = time.time()
        rec = dict(index=snip['index'], src_en=snip['en'], src_hi=snip['hi'], texts={}, det={})
        for lang in ('en', 'hi'):
            rec['det'][f'human_{lang}'] = detect(tokenizer, watermark, snip[lang])
        for lang, other in (('hi', 'en'), ('en', 'hi')):
            wm = chat(tokenizer, model, PROMPTS[lang].format(snip[lang]), [watermark.logits_processor],
                      cli.max_tokens, cli.min_tokens)
            tr = chat(tokenizer, model, TRANSLATE[other].format(wm), [], int(cli.max_tokens * 1.5))
            rec['texts'][f'wm_{lang}'], rec['texts'][f'wm_{lang}->{other}'] = wm, tr
            rec['det'][f'wm_{lang}'] = detect(tokenizer, watermark, wm)
            rec['det'][f'wm_{lang}->{other}'] = detect(tokenizer, watermark, tr)
        rec['seconds'] = round(time.time() - t0, 1)
        with cli.out.open('a', encoding='utf-8') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        print(snip['index'], {k: v['z'] for k, v in rec['det'].items()}, rec['seconds'], 's', flush=True)


if __name__ == '__main__':
    main()
