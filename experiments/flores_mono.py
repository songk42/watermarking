"""Monolingual control: FLORES-200 articles in English, Spanish and Hindi (Devanagari) through a watermark.

FLORES-200 (NLLB team, 2022) is professionally translated Wikinews/Wikivoyage/Wikibooks text with the
same sentences in every language, so the three human versions of a snippet carry the same content. A
snippet is one source article (3-6 consecutive sentences, from dev + devtest). Per snippet:
  human_en, human_es, human_hi     detection on the human article in each language (false-positive baseline)
  wm_en, wm_es, wm_hi              watermarked new article, prompted with the same-language article
  wm_es->en, wm_hi->en             translation attack into English (same model, no watermark)
  wm_en->es, wm_en->hi             translation attack out of English
Records carry dataset='flores' so steam.py, metrics.py and rescore_unique.py read the human texts and
their languages (en, es, hi-deva) correctly.
"""
import argparse
import csv
import json
from pathlib import Path
import time

from gluecos_mt import ROOT, method_args, chat, detect, qw

FILES = {'en': 'eng_Latn', 'es': 'spa_Latn', 'hi': 'hin_Deva'}
NAMES = {'en': 'English', 'es': 'Spanish', 'hi': 'Hindi (written in Devanagari script)'}
PROMPT = ('Here is a short article.\n\n{}\n\nWrite a new short article on a related topic, entirely in {}.')
TRANSLATE = 'Translate the following text into {}. Output only the translation.\n\n{}'
ATTACKS = [('es', 'en'), ('hi', 'en'), ('en', 'es'), ('en', 'hi')]


def load_snippets(root, n, min_sentences):
    """Whole articles with at least min_sentences sentences, alternating dev and devtest."""
    splits = []
    for split in ('dev', 'devtest'):
        with (root/f'metadata_{split}.tsv').open(encoding='utf-8') as f:
            urls = [row['URL'] for row in csv.DictReader(f, delimiter='\t', quoting=csv.QUOTE_NONE)]
        lines = {k: (root/split/f'{v}.{split}').read_text(encoding='utf-8').splitlines() for k, v in FILES.items()}
        assert all(len(v) == len(urls) for v in lines.values()), split
        arts, start = [], 0
        for i in range(1, len(urls) + 1):
            if i == len(urls) or urls[i] != urls[start]:
                if i - start >= min_sentences:
                    arts.append(dict(index=f'{split}-{start}', url=urls[start],
                                     **{k: ' '.join(v[start:i]) for k, v in lines.items()}))
                start = i
        splits.append(arts)
    mixed = [a for pair in zip(*splits) for a in pair]
    longer = max(splits, key=len)
    return (mixed + longer[len(mixed) // 2:])[:n]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', type=Path, default=Path.home()/'GLUECoS/Data/Original_Data/FLORES200/flores200_dataset')
    p.add_argument('--n', type=int, default=200, help='Max number of articles')
    p.add_argument('--min-sentences', type=int, default=3)
    p.add_argument('--min-tokens', type=int, default=180)
    p.add_argument('--max-tokens', type=int, default=220)
    p.add_argument('--out', type=Path, default=ROOT/'results/flores_mono.jsonl')
    p.add_argument('--model', default='Qwen/Qwen2.5-1.5B-Instruct', help='Generator, detector tokenizer and translator')
    p.add_argument('--method', default='kgw', choices=['kgw', 'unigram', 'xsir', 'sirm'], help='Watermark (default: kgw)')
    p.add_argument('--offline', action='store_true')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu',
                   help='KGW green lists differ between CPU and CUDA; detect on the device used to generate')
    p.add_argument('--dry-run', action='store_true', help='Print snippet statistics and exit (no model)')
    cli = p.parse_args()

    snippets = load_snippets(cli.data, cli.n, cli.min_sentences)
    if cli.dry_run:
        print(f'{len(snippets)} articles; mean characters', {k: round(sum(len(s[k]) for s in snippets) / len(snippets))
                                                            for k in FILES})
        print(json.dumps(snippets[0], ensure_ascii=False, indent=1))
        return

    args = qw.build_parser().parse_args(['generate', 'x', '--device', cli.device, '--model', cli.model]
                                        + method_args(cli.method) + (['--offline'] if cli.offline else []))
    tokenizer, model, watermark = qw.load_watermark(args)
    cli.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if cli.out.exists():
        done = {json.loads(line)['index'] for line in cli.out.read_text().splitlines() if line.strip()}

    for snip in snippets:
        if snip['index'] in done:
            continue
        t0 = time.time()
        rec = dict(dataset='flores', index=snip['index'], url=snip['url'],
                   **{f'src_{k}': snip[k] for k in FILES}, texts={},
                   det={f'human_{k}': detect(tokenizer, watermark, snip[k]) for k in FILES})
        for lang in FILES:
            wm = chat(tokenizer, model, PROMPT.format(snip[lang], NAMES[lang]), [watermark.logits_processor],
                      cli.max_tokens, cli.min_tokens)
            rec['texts'][f'wm_{lang}'], rec['det'][f'wm_{lang}'] = wm, detect(tokenizer, watermark, wm)
        for src, tgt in ATTACKS:
            # Qwen spends ~1.5x the tokens on Spanish and ~5x on Devanagari Hindi (about one token per character)
            budget = int(cli.max_tokens * {'en': 1.5, 'es': 2, 'hi': 6}[tgt])
            tr = chat(tokenizer, model, TRANSLATE.format(NAMES[tgt], rec['texts'][f'wm_{src}']), [], budget)
            rec['texts'][f'wm_{src}->{tgt}'], rec['det'][f'wm_{src}->{tgt}'] = tr, detect(tokenizer, watermark, tr)
        rec['seconds'] = round(time.time() - t0, 1)
        with cli.out.open('a', encoding='utf-8') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        print(snip['index'], {k: v['z'] for k, v in rec['det'].items()}, rec['seconds'], 's', flush=True)


if __name__ == '__main__':
    main()
