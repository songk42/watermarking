"""One-step translation attack into a language outside the code-switched pair (default Turkish, German, Chinese).

The main attacks translate code-switched text into one of its own languages (Hinglish -> English, Spanglish ->
Spanish, ...). Here every watermarked text is translated directly into a third language, and so is every human
text, so that the third-language translations of human text serve as negatives and calibration for that language.

  translate  python third_lang.py translate --gen gluecos_mt_7b_cuda ... --methods kgw ...
             Translator: the generating model (default Qwen2.5-7B-Instruct), i.e. the same attacker as the main
             runs; prompt 'Translate the following text into {language}. Output only the translation.'; sampled
             (temperature 0.8, top-p 0.95, top-k 20, seed WM_SEED or 42), human and watermarked texts alike.
             Writes results/third_<stem>.jsonl in the STEAM-file format (one item per source text, translations
             under 'back'), so rescore_unique.py --steam can rescore KGW/Unigram files.
  score      python third_lang.py score --files third_gluecos_mt_7b_cuda ... --families kgw ...
             Per file and language: null calibration (z_l) fitted on translations of even-numbered human snippets,
             negatives = translations of odd-numbered human snippets, positives = translations of watermarked
             texts. A positive counts as 'changed' if character similarity to its source is < 0.5; Chinese outputs
             must also be mostly CJK. Reports AUC and TPR at 1% FPR, all and changed.
"""
import argparse
import json
import re
import sys
import time

from gluecos_mt import ROOT, SEED, method_args, detect, qw
from langcheck import human_texts, sim
from steam import CANDIDATES

PROMPT = 'Translate the following text into {}. Output only the translation.\n\n{}'
SOURCES = {'gluecos': ['wm_hi', 'wm_en'], 'lince': ['wm_cs'], 'flores': ['wm_en', 'wm_es', 'wm_hi']}


def dataset(r):
    return 'lince' if 'src_cs' in r else 'flores' if r.get('dataset') == 'flores' else 'gluecos'


def translate(cli):
    import torch
    from llm_translate import Translator
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    stem = lambda g: f'third_{g}'
    recs = {g: [json.loads(line) for line in (ROOT/f'results/{g}.jsonl').read_text(encoding='utf-8').splitlines()
                if line.strip()][:cli.limit] for g in cli.gen}
    items = {g: [] for g in cli.gen}
    for g, rs in recs.items():
        for i, r in enumerate(rs):
            for cond, (text, _) in human_texts(r).items():
                items[g].append(dict(file=stem(g), index=r['index'], i=i, cond=cond, text=text))
            for cond in SOURCES[dataset(r)]:
                items[g].append(dict(file=stem(g), index=r['index'], i=i, cond=cond, text=r['texts'][cond]))
    texts = sorted({it['text'] for its in items.values() for it in its})
    tr = Translator(cli.translator, cli.batch)
    for lang in cli.languages:
        t0 = time.time()
        out = dict(zip(texts, tr.run([PROMPT.format(CANDIDATES[lang], t) for t in texts], cli.tokens, True)))
        for its in items.values():
            for it in its:
                it.setdefault('back', {})[lang] = dict(text=out[it['text']])
        print(f'translation into {lang}: {len(texts)} texts, {time.time() - t0:.0f}s', flush=True)
    tr.close()
    for g, method in zip(cli.gen, cli.methods):
        t0 = time.time()
        args = qw.build_parser().parse_args(['check', 'x', '--device', 'cuda', '--model', cli.model, '--offline']
                                            + method_args(method))
        tokenizer, _, watermark = qw.load_watermark(args)
        for it in items[g]:
            for b in it['back'].values():
                b['det'] = detect(tokenizer, watermark, b['text'])
        with (ROOT/f'results/{stem(g)}.jsonl').open('w', encoding='utf-8') as f:
            f.writelines(json.dumps(it, ensure_ascii=False) + '\n' for it in items[g])
        print(f'{stem(g)} ({method}): detection {time.time() - t0:.0f}s', flush=True)
        del watermark


def cjk_share(text):
    letters = [c for c in text if c.isalpha()]
    return sum(bool(re.match(r'[一-鿿]', c)) for c in letters) / max(1, len(letters))


def score(cli):
    import metrics as m
    result = {}
    for f, fam in zip(cli.files, cli.families):
        m.FAMILY = fam
        path = (ROOT/'results/unique' if fam == 'kgw' and not cli.no_unique else ROOT/'results')/f'{f}.jsonl'
        items = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
        langs = sorted(set.intersection(*(set(it['back']) for it in items)))
        print(f'\n=== {f} ({fam}, {path.parent.name}) ===')
        print(f'{"source":<8} {"lang":<4} {"subset":<8} {"n":>4} | {"AUC":>5} {"TPR@1%":>6} | thr')
        rows = []
        for lang in langs:
            ok = lambda it: it['back'][lang]['det']['z'] is not None
            hum = [it for it in items if it['cond'].startswith('human') and ok(it)]
            cal = m.fit([it['back'][lang]['det'] for it in hum if it['i'] % 2 == 0])
            neg = [m.z_lang(it['back'][lang]['det'], cal) for it in hum if it['i'] % 2 == 1]
            for cond in sorted({it['cond'] for it in items if not it['cond'].startswith('human')}):
                pos = [it for it in items if it['cond'] == cond and ok(it)]
                for it in pos:
                    t = it['back'][lang]['text']
                    it['changed'] = sim(it['text'], t) < .5 and (lang != 'zh' or cjk_share(t) >= .5)
                for subset, sel in (('all', pos), ('changed', [it for it in pos if it['changed']])):
                    if not sel:
                        continue
                    z = [m.z_lang(it['back'][lang]['det'], cal) for it in sel]
                    a, (t, thr) = m.auc(z, neg), m.tpr_at(z, neg)
                    rows.append(dict(source=cond, lang=lang, subset=subset, n=len(sel), auc=a, tpr_1pct=t, thr=thr,
                                     n_negatives=len(neg)))
                    print(f'{cond:<8} {lang:<4} {subset:<8} {len(sel):>4} | {a:5.3f} {t:6.3f} | {thr:.2f}')
        result[f] = rows
    if cli.json:
        cli.json.write_text(json.dumps(result, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('translate')
    t.add_argument('--gen', nargs='+', required=True, help='generation file stems, e.g. gluecos_mt_7b_xsir_cuda')
    t.add_argument('--methods', nargs='+', required=True, choices=['kgw', 'unigram', 'xsir', 'sirm'])
    t.add_argument('--model', default='Qwen/Qwen2.5-7B-Instruct', help='generator (detector tokenizer)')
    t.add_argument('--translator', default='Qwen/Qwen2.5-7B-Instruct')
    t.add_argument('--languages', nargs='+', default=['tr', 'de', 'zh'], choices=list(CANDIDATES))
    t.add_argument('--tokens', type=int, default=600)
    t.add_argument('--batch', type=int, default=48)
    t.add_argument('--limit', type=int, help='only the first N records per file (smoke test)')
    s = sub.add_parser('score')
    s.add_argument('--files', nargs='+', required=True, help='third_* stems')
    s.add_argument('--families', nargs='+', required=True, choices=['kgw', 'mean'],
                   help="'kgw' for KGW/Unigram (read from results/unique/), 'mean' for X-SIR/SIR-m")
    s.add_argument('--no-unique', action='store_true', help='score kgw-family files from results/ instead')
    s.add_argument('--json')
    cli = p.parse_args()
    if cli.cmd == 'translate':
        assert len(cli.gen) == len(cli.methods)
        translate(cli)
    else:
        assert len(cli.files) == len(cli.families)
        if cli.json:
            from pathlib import Path
            cli.json = Path(cli.json)
        score(cli)


if __name__ == '__main__':
    main()
