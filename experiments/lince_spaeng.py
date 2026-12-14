"""Run LinCE Spanish-English code-switched tweets through KGW.

LinCE carries the Spanish-English tweets of the 2016 code-switching LID shared task (Molina et al.) that GLUECoS references by ID. There is no
parallel translation, so monolingual conditions are generated or machine-translated. Per snippet:
  human_cs              detection on the human code-switched tweets (false-positive baseline)
  wm_cs, wm_en, wm_es   watermarked tweet thread prompted in Spanglish / English / Spanish
  wm_cs->en, wm_cs->es  wm_cs translated by the same model, no watermark
"""
import argparse
import json
from pathlib import Path
import re
import time

from gluecos_mt import ROOT, method_args, chat, detect, qw

CONTEXT = 'Here are some tweets written in a mix of English and Spanish.\n\n{}\n\n'
PROMPTS = {
    'cs': CONTEXT + ('Write a new thread of tweets in the same mixed English-Spanish style (Spanglish), '
                     'switching between the two languages within sentences.'),
    'en': CONTEXT + 'Write a new thread of tweets on similar topics, entirely in English.',
    'es': CONTEXT + 'Write a new thread of tweets on similar topics, entirely in Spanish.',
}
TRANSLATE = {
    'en': 'Translate the following text into English. Output only the translation.\n\n{}',
    'es': 'Translate the following text into Spanish. Output only the translation.\n\n{}',
}


def clean(words):
    text = ' '.join(words)
    text = re.sub(r'https?://\S+', '', text)
    text = re.sub(r'@\w+', '@user', text)
    text = re.sub(r" (n't|'s|'m|'re|'ll|'ve|'d|[.,!?:;)])", r'\1', text)
    return re.sub(r'\s+', ' ', text).strip()


def load_snippets(path, n, per):
    import pyarrow.parquet as pq
    rows = pq.read_table(path).to_pylist()
    cs = [r for r in rows if len(r['words']) >= 8
          and sum(l == 'lang1' for l in r['lid']) >= 2 and sum(l == 'lang2' for l in r['lid']) >= 2]
    return [dict(index=cs[i]['idx'], cs='\n'.join(clean(r['words']) for r in cs[i:i + per]))
            for i in range(0, len(cs) - per + 1, per)][:n]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path,
                   default=Path.home()/'GLUECoS/Data/Original_Data/LinCE_spaeng/lid_spaeng_validation.parquet')
    p.add_argument('--n', type=int, default=200, help='Max number of snippets')
    p.add_argument('--per', type=int, default=5, help='Tweets per snippet')
    p.add_argument('--min-tokens', type=int, default=180)
    p.add_argument('--max-tokens', type=int, default=220)
    p.add_argument('--out', type=Path, default=ROOT/'results/lince_spaeng.jsonl')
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

    for snip in load_snippets(cli.data, cli.n, cli.per):
        if snip['index'] in done:
            continue
        t0 = time.time()
        rec = dict(index=snip['index'], src_cs=snip['cs'], texts={},
                   det=dict(human_cs=detect(tokenizer, watermark, snip['cs'])))
        for lang in ('cs', 'en', 'es'):
            wm = chat(tokenizer, model, PROMPTS[lang].format(snip['cs']), [watermark.logits_processor],
                      cli.max_tokens, cli.min_tokens)
            rec['texts'][f'wm_{lang}'], rec['det'][f'wm_{lang}'] = wm, detect(tokenizer, watermark, wm)
        for lang in ('en', 'es'):
            tr = chat(tokenizer, model, TRANSLATE[lang].format(rec['texts']['wm_cs']), [], int(cli.max_tokens * 1.5))
            rec['texts'][f'wm_cs->{lang}'], rec['det'][f'wm_cs->{lang}'] = tr, detect(tokenizer, watermark, tr)
        rec['seconds'] = round(time.time() - t0, 1)
        with cli.out.open('a', encoding='utf-8') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        print(snip['index'], {k: v['z'] for k, v in rec['det'].items()}, rec['seconds'], 's', flush=True)


if __name__ == '__main__':
    main()
