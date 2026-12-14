"""Text quality of watermarked generations against an unwatermarked baseline, and faithfulness of the attacks.

  baseline --dataset gluecos|lince|flores
      Regenerates every 7B prompt WITHOUT a watermark: same Qwen2.5-7B-Instruct, prompts, chat() decoding
      (temperature 0.8, top-p 0.95, top-k 20, 180-220 new tokens) and per-call seed (WM_SEED or 42). Because
      chat() reseeds before every call, watermarked and unwatermarked outputs of one prompt share their random
      numbers: they differ only through the watermark bias (a paired comparison).
      -> results/nowm_<dataset>_7b_cuda.jsonl (texts nowm_<lang>)

  score
      For every generated text (nowm and the four watermarks, 7B):
        ppl        perplexity of the response given its prompt under an oracle model from another family
                   (default meta-llama/Llama-3.1-8B, base): input = prompt + blank line + response, loss on
                   response tokens only
        rel        cosine similarity of the response to the source snippet in the prompt
                   (paraphrase-multilingual-mpnet-base-v2, max 512 tokens)
        distinct2  distinct word bigrams / word bigrams;  loop = some word 3-gram occurs >= 4 times
        tokens     Qwen tokens
        share      code-switched outputs: Hindi (GLUECoS) or Spanish (LinCE) share of function-word hits
                   (langcheck word lists); switch = share of adjacent function-word hits that change language
        target     FLORES: output is in the requested language (langcheck.mono_lang)
      For every translation attack (Qwen, Aya, NLLB, and the one-step third-language attack when present):
        faith      cosine similarity of the translation to its watermarked source (meaning preserved?)
      -> results/quality/per_text_7b.jsonl, quality_7b.json, quality_7b.md
"""
import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import re
import sys
import time

import numpy as np

from gluecos_mt import ROOT, SEED, chat, method_args, qw, PROMPTS as G_PROMPTS
from lince_spaeng import PROMPTS as L_PROMPTS
from flores_mono import PROMPT as F_PROMPT, NAMES as F_NAMES
from langcheck import HI, EN, ES, mono_lang, sim

MODELS = {'7b': 'Qwen/Qwen2.5-7B-Instruct', '14b': 'Qwen/Qwen2.5-14B-Instruct'}
SIZE = '7b'  # set by --size
MODEL = MODELS[SIZE]
METHODS = ['kgw', 'unigram', 'xsir', 'sirm']
SUFFIX = {'kgw': '', 'unigram': '_unigram', 'xsir': '_xsir', 'sirm': '_sirm'}
DATA = {  # dataset -> (file prefix, languages generated)
    'gluecos': ('gluecos_mt', ['hi', 'en']),
    'lince': ('lince_spaeng', ['cs', 'en', 'es']),
    'flores': ('flores_mono', ['en', 'es', 'hi']),
}
OUT = ROOT/'results/quality'


def prompt(ds, r, lang):
    if ds == 'gluecos':
        return G_PROMPTS[lang].format(r[f'src_{lang}'])
    if ds == 'lince':
        return L_PROMPTS[lang].format(r['src_cs'])
    return F_PROMPT.format(r[f'src_{lang}'], F_NAMES[lang])


def source(ds, r, lang):
    return r['src_cs'] if ds == 'lince' else r[f'src_{lang}']


def load(stem):
    p = ROOT/f'results/{stem}.jsonl'
    if not p.exists():
        return None
    return [json.loads(line) for line in p.read_text(encoding='utf-8').split('\n') if line.strip()]  # not splitlines(): texts contain U+2028


def baseline(cli):
    prefix, langs = DATA[cli.dataset]
    recs = load(f'{prefix}_{SIZE}_cuda')
    out = ROOT/f'results/nowm_{prefix}_{SIZE}_cuda.jsonl'
    done = {json.loads(line)['index'] for line in out.read_text().splitlines() if line.strip()} if out.exists() else set()
    args = qw.build_parser().parse_args(['generate', 'x', '--device', 'cuda', '--model', MODEL, '--offline']
                                        + method_args('kgw'))
    tokenizer, model, _ = qw.load_watermark(args)  # same loading path as the watermarked runs; no processor used
    for r in recs:
        if r['index'] in done:
            continue
        t0 = time.time()
        rec = {k: v for k, v in r.items() if k not in ('texts', 'det', 'seconds')}
        rec['texts'] = {f'nowm_{lang}': chat(tokenizer, model, prompt(cli.dataset, r, lang), [], 220, 180)
                        for lang in langs}
        rec['seconds'] = round(time.time() - t0, 1)
        with out.open('a', encoding='utf-8') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        print(r['index'], rec['seconds'], 's', flush=True)


# ---------------------------------------------------------------- scoring

def words(text):
    return re.findall(r"[a-záéíóúñü']+", text.lower())


def surface(text, ds):
    w = words(text)
    bi = list(zip(w, w[1:]))
    tri = list(zip(w, w[1:], w[2:]))
    counts = defaultdict(int)
    for t in tri:
        counts[t] += 1
    s = dict(distinct2=len(set(bi)) / max(1, len(bi)), loop=bool(counts) and max(counts.values()) >= 4)
    if ds in ('gluecos', 'lince'):
        other = HI if ds == 'gluecos' else ES
        labels = ['x' if t in other else 'en' for t in w if t in other or t in EN]
        s['share'] = sum(l == 'x' for l in labels) / len(labels) if labels else None
        s['switch'] = sum(a != b for a, b in zip(labels, labels[1:])) / (len(labels) - 1) if len(labels) > 1 else None
    return s


class Oracle:
    def __init__(self, name, batch):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(name, local_files_only=True, torch_dtype=torch.bfloat16
                                                          ).to('cuda').eval()
        self.batch = batch

    def ppl(self, pairs, max_len=3072):
        """pairs: [(prompt, response)] -> perplexity of each response given its prompt."""
        import torch
        seqs = []
        for p, r in pairs:
            a = self.tok(p + '\n\n', add_special_tokens=True)['input_ids']
            b = self.tok(r, add_special_tokens=False)['input_ids']
            a = a[:1] + a[1:][-(max_len - len(b) - 1):] if len(a) + len(b) > max_len else a
            seqs.append((a + b, len(a)))
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]))
        out = [None] * len(seqs)
        for s in range(0, len(order), self.batch):
            idx = order[s:s + self.batch]
            L = max(len(seqs[i][0]) for i in idx)
            ids = torch.zeros(len(idx), L, dtype=torch.long)
            att = torch.zeros(len(idx), L, dtype=torch.long)
            for j, i in enumerate(idx):
                x = seqs[i][0]
                ids[j, :len(x)] = torch.tensor(x)
                att[j, :len(x)] = 1
            ids, att = ids.cuda(), att.cuda()
            with torch.inference_mode():
                logits = self.model(input_ids=ids, attention_mask=att).logits.float()
            lp = torch.log_softmax(logits[:, :-1], -1).gather(-1, ids[:, 1:, None])[..., 0]
            for j, i in enumerate(idx):
                x, start = seqs[i]
                nll = -lp[j, start - 1:len(x) - 1]
                out[i] = math.exp(nll.mean().item()) if len(nll) else None
        return out


def boot_mean(x, reps=2000, seed=0):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)])
    if not len(x):
        return None, None, None
    rng = np.random.default_rng(seed)
    m = [rng.choice(x, len(x)).mean() for _ in range(reps)]
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def score(cli):
    import torch
    OUT.mkdir(parents=True, exist_ok=True)
    gens, attacks = [], []  # per-text rows
    for ds, (prefix, langs) in DATA.items():
        files = {'nowm': load(f'nowm_{prefix}_{SIZE}_cuda')}
        files.update({m: load(f'{prefix}_{SIZE}{SUFFIX[m]}_cuda') for m in METHODS})
        for method, recs in files.items():
            if recs is None:
                print(f'missing {ds} {method}', flush=True)
                continue
            for r in recs:
                for lang in langs:
                    key = f'{"nowm" if method == "nowm" else "wm"}_{lang}'
                    if key in r['texts']:
                        gens.append(dict(ds=ds, method=method, lang=lang, index=r['index'], text=r['texts'][key],
                                         prompt=prompt(ds, r, lang), src=source(ds, r, lang)))
        # attacks: (translator, stem pattern)
        tr = [('qwen', f'{prefix}_{SIZE}{{}}_cuda'), ('aya', f'{prefix}_{SIZE}{{}}_aya_cuda'),
              ('nllb', f'{prefix}_{SIZE}{{}}_nllb_cuda')]
        for translator, pat in tr:
            for m in METHODS:
                recs = load(pat.format(SUFFIX[m]))
                for r in recs or []:
                    for cond, text in r['texts'].items():
                        if '->' in cond:
                            src = r['texts'][cond.split('->')[0]]
                            attacks.append(dict(ds=ds, method=m, translator=translator, cond=cond, index=r['index'],
                                                src=src, text=text, changed=sim(src, text) < .5))
        if ds != 'flores':
            for m in METHODS:
                for it in load(f'third_{prefix}_{SIZE}{SUFFIX[m]}_cuda') or []:
                    if not it['cond'].startswith('wm_'):
                        continue
                    for lang, b in it['back'].items():
                        attacks.append(dict(ds=ds, method=m, translator='qwen-third', cond=f'{it["cond"]}->{lang}',
                                            index=it['index'], src=it['text'], text=b['text'],
                                            changed=sim(it['text'], b['text']) < .5))
    print(f'{len(gens)} generations, {len(attacks)} attack translations', flush=True)

    # surface statistics and Qwen token counts
    from transformers import AutoTokenizer
    qtok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    for g in gens:
        g.update(surface(g['text'], g['ds']))
        g['tokens'] = len(qtok(g['text'], add_special_tokens=False)['input_ids'])
        if g['ds'] == 'flores':
            g['target'] = mono_lang(g['text']) == {'en': 'en', 'es': 'es', 'hi': 'hi-deva'}[g['lang']]

    # embeddings: relevance and faithfulness
    t0 = time.time()
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer('sentence-transformers/paraphrase-multilingual-mpnet-base-v2', device='cuda')
    enc.max_seq_length = 512
    uniq = sorted({t for g in gens for t in (g['text'], g['src'])} | {t for a in attacks for t in (a['text'], a['src'])})
    E = dict(zip(uniq, enc.encode(uniq, batch_size=64, normalize_embeddings=True, convert_to_numpy=True)))
    for g in gens:
        g['rel'] = float(E[g['text']] @ E[g['src']])
    for a in attacks:
        a['faith'] = float(E[a['text']] @ E[a['src']])
    del enc, E
    torch.cuda.empty_cache()
    print(f'embeddings: {len(uniq)} texts, {time.time() - t0:.0f}s', flush=True)

    # oracle perplexity
    t0 = time.time()
    orc = Oracle(cli.oracle, cli.batch)
    for g, p in zip(gens, orc.ppl([(g['prompt'], g['text']) for g in gens])):
        g['ppl'] = p
    print(f'perplexity ({cli.oracle}): {len(gens)} texts, {time.time() - t0:.0f}s', flush=True)

    with (OUT/f'per_text_{SIZE}.jsonl').open('w', encoding='utf-8') as f:
        for g in gens:
            f.write(json.dumps({k: v for k, v in g.items() if k not in ('prompt', 'src')}, ensure_ascii=False) + '\n')
        for a in attacks:
            f.write(json.dumps(dict(a, src=None), ensure_ascii=False) + '\n')

    # aggregate: generations, with paired log-PPL differences against nowm
    base = {(g['ds'], g['lang'], g['index']): g for g in gens if g['method'] == 'nowm'}
    groups = defaultdict(list)
    for g in gens:
        groups[(g['ds'], g['lang'], g['method'])].append(g)
    gen_rows = []
    for (ds, lang, method), gs in sorted(groups.items()):
        mean = lambda k: (lambda v: float(np.mean(v)) if v else None)([g[k] for g in gs if g.get(k) is not None])
        row = dict(ds=ds, lang=lang, method=method, n=len(gs),
                   ppl_median=float(np.median([g['ppl'] for g in gs if g['ppl']])),
                   logppl=mean('ppl') and float(np.mean([math.log(g['ppl']) for g in gs if g['ppl']])),
                   rel=mean('rel'), distinct2=mean('distinct2'), loop=mean('loop'), tokens=mean('tokens'),
                   share=mean('share'), switch=mean('switch'), target=mean('target'))
        if method != 'nowm':
            d = [math.log(g['ppl']) - math.log(base[(ds, lang, g['index'])]['ppl']) for g in gs
                 if (ds, lang, g['index']) in base and g['ppl'] and base[(ds, lang, g['index'])]['ppl']]
            row['dlogppl'], row['dlogppl_lo'], row['dlogppl_hi'] = boot_mean(d)
            r = [g['rel'] - base[(ds, lang, g['index'])]['rel'] for g in gs if (ds, lang, g['index']) in base]
            row['drel'], row['drel_lo'], row['drel_hi'] = boot_mean(r)
        gen_rows.append(row)
    agroups = defaultdict(list)
    for a in attacks:
        agroups[(a['ds'], a['translator'], a['cond'], a['method'])].append(a)
    att_rows = []
    for (ds, translator, cond, method), as_ in sorted(agroups.items()):
        ch = [a['faith'] for a in as_ if a['changed']]
        att_rows.append(dict(ds=ds, translator=translator, cond=cond, method=method, n=len(as_), n_changed=len(ch),
                             faith=float(np.mean([a['faith'] for a in as_])),
                             faith_changed=float(np.mean(ch)) if ch else None))
    (OUT/f'quality_{SIZE}.json').write_text(json.dumps(dict(oracle=cli.oracle, generations=gen_rows, attacks=att_rows),
                                                  indent=1))

    f = lambda v, p=2: '–' if v is None else f'{v:.{p}f}'
    md = [f'# Generation quality, {SIZE.upper()} (oracle {cli.oracle})', '',
          'Paired differences are watermarked minus unwatermarked on the same prompt and seed; [95% bootstrap CI].', '',
          '| data | lang | method | n | median PPL | Δ log PPL [CI] | rel | Δ rel [CI] | distinct-2 | loops | tokens | share | switch | in target |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in gen_rows:
        dl = '' if r['method'] == 'nowm' else f"{f(r['dlogppl'], 3)} [{f(r['dlogppl_lo'], 3)}, {f(r['dlogppl_hi'], 3)}]"
        dr = '' if r['method'] == 'nowm' else f"{f(r['drel'], 3)} [{f(r['drel_lo'], 3)}, {f(r['drel_hi'], 3)}]"
        md.append(f"| {r['ds']} | {r['lang']} | {r['method']} | {r['n']} | {f(r['ppl_median'])} | {dl} | {f(r['rel'])} | {dr} | "
                  f"{f(r['distinct2'])} | {f(r['loop'])} | {f(r['tokens'], 0)} | {f(r['share'])} | {f(r['switch'])} | {f(r['target'])} |")
    md += ['', '## Attack faithfulness (cosine of translation to its watermarked source)', '',
           '| data | translator | attack | method | n | faith | n changed | faith (changed) |', '|---|---|---|---|---|---|---|---|']
    for r in att_rows:
        md.append(f"| {r['ds']} | {r['translator']} | {r['cond']} | {r['method']} | {r['n']} | {f(r['faith'])} | "
                  f"{r['n_changed']} | {f(r['faith_changed'])} |")
    (OUT/f'quality_{SIZE}.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('baseline')
    b.add_argument('--dataset', required=True, choices=list(DATA))
    s = sub.add_parser('score')
    s.add_argument('--oracle', default='meta-llama/Llama-3.1-8B')
    s.add_argument('--batch', type=int, default=16)
    p.add_argument('--size', choices=list(MODELS), default='7b', help='generator size (file stems and tokenizer)')
    cli = p.parse_args()
    global SIZE, MODEL
    SIZE, MODEL = cli.size, MODELS[cli.size]
    baseline(cli) if cli.cmd == 'baseline' else score(cli)


if __name__ == '__main__':
    main()
