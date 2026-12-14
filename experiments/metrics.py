"""Detection metrics from Mohamed & Gubri (2025), "Is Multilingual LLM Watermarking Truly Multilingual?"
(arXiv 2510.18019, multilingual-watermarking.pdf in the repo root):

  AUC        area under the ROC curve, watermarked condition (positives) vs human text (negatives)
  TPR@1%     true-positive rate at the threshold where 1% of human texts are flagged
  z_l        their Eq. 1: the KGW z-score with gamma replaced by gamma_l, the green-token fraction
             measured on human text of the same language under the same key

Green-token counts are recovered exactly from the stored z: MarkLLM computes z = (g - gamma*n) /
sqrt(n*gamma*(1-gamma)) over n = tokens - prefix_length scored tokens. Human texts are split by
snippet parity: even snippets calibrate gamma_l, odd snippets are the negatives, so no text is both.
Pass result files that share one key and device (e.g. both *_cuda.jsonl), since green lists differ.
"""
import argparse
from collections import defaultdict
import json
from math import floor, sqrt
from pathlib import Path

import numpy as np

from langcheck import devanagari, hinglish, human_texts, mono_lang, sim, spaeng_lang

GAMMA, PREFIX = 0.5, 1
FAMILY = 'kgw'  # 'kgw': green-count z (KGW, Unigram); 'mean': score is a mean of per-token values (X-SIR)
ROOT = Path(__file__).resolve().parents[1]


def hinglish_lang(text):
    return 'hi-deva' if devanagari(text) else 'hinglish' if hinglish(text) >= .10 else 'en'


def load(path):
    """Yield (snippet number, condition, text, language, det) for every scored text in a result file."""
    recs = [json.loads(line) for line in path.read_text(encoding='utf-8').split('\n') if line.strip()]
    detect_lang = (spaeng_lang if 'src_cs' in recs[0] else mono_lang if recs[0].get('dataset') == 'flores'
                   else hinglish_lang)
    for i, r in enumerate(recs):
        humans = human_texts(r)
        texts = dict(r['texts'], **{c: t for c, (t, _) in humans.items()})
        for cond, det in r['det'].items():
            if det['z'] is None:
                continue
            text = texts[cond]
            if cond.startswith('human'):
                lang = humans[cond][1]
            else:
                lang = detect_lang(text)
            src = cond.split('->')[0] if '->' in cond else None
            yield dict(file=path.stem, i=i, index=r['index'], cond=cond, text=text, lang=lang, det=det,
                       flores=r.get('dataset') == 'flores',
                       copied=src is not None and sim(r['texts'][src], text) >= .5,
                       src_lang=None if src is None else detect_lang(r['texts'][src]))


def green(det):
    """(sum of per-token values, number of scored tokens). For KGW-family scores the sum is the green count,
    recovered exactly from z; for mean scores (X-SIR) it is score * count."""
    n = det.get('scored', det['tokens'] - PREFIX)
    if FAMILY == 'kgw':
        return GAMMA * n + det['z'] * sqrt(n * GAMMA * (1 - GAMMA)), n
    return det['z'] * n, n


def fit(dets):
    """Null calibration from human-text dets: per-token mean mu and variance var. For KGW-family scores
    mu = gamma_l and var = gamma_l(1-gamma_l) (the paper's z_l); otherwise var is estimated from the spread."""
    sg = [green(d) for d in dets]
    mu = sum(g for g, _ in sg) / sum(n for _, n in sg)
    var = mu * (1 - mu) if FAMILY == 'kgw' else sum((g - mu * n) ** 2 for g, n in sg) / sum(n for _, n in sg)
    return mu, var


def z_lang(det, cal):
    g, n = green(det)
    mu, var = cal
    return (g - mu * n) / sqrt(n * var)


def auc(pos, neg):
    """Mann-Whitney AUC, ties counted half."""
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float((pos > neg).mean() + .5 * (pos == neg).mean())


def tpr_at(pos, neg, fpr=.01):
    """Threshold = (k+1)-th highest negative with k = floor(fpr*n), so at most k negatives exceed it."""
    thr = np.sort(neg)[::-1][floor(fpr * len(neg))]
    return float((np.asarray(pos) > thr).mean()), float(thr)


def boot_auc(pos, neg, reps=1000, seed=0):
    rng = np.random.default_rng(seed)
    pos, neg = np.asarray(pos), np.asarray(neg)
    vals = [auc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(reps)]
    return np.percentile(vals, [2.5, 97.5])


def steam_report(rows, cal_l, files, languages=None, select_k=(1, 3)):
    """STEAM-style detection: max language-calibrated z over the raw text and its back-translations.

    gamma for back-translation language l is measured on back-translations into l of the calibration
    (even) human texts, so it reflects unwatermarked model output in l under this key. The decision
    threshold tau* is the 99th percentile of the max statistic over held-out (odd) human texts.
    """
    meta = {(r['file'], r['index'], r['cond']): r for r in rows}
    merged = {}  # several steam files may hold different languages for the same texts
    unscored = set()  # source text too short to score (z None), e.g. a one-line 'translation'; skipped
    for f in files:
        for line in f.read_text(encoding='utf-8').split('\n'):
            if not line.strip():
                continue
            it = json.loads(line)
            k = (it['file'], it['index'], it['cond'])
            if k in merged:
                merged[k]['back'].update(it['back'])
            elif k not in meta:
                unscored.add(k)
            else:
                it['row'] = meta[k]
                merged[k] = it
    if unscored:
        print(f'STEAM: skipped {len(unscored)} texts whose source was too short to score: {sorted(unscored)[:5]}')
    items = list(merged.values())
    langs = sorted(set.intersection(*(set(it['back']) for it in items)))
    if languages:
        langs = [l for l in langs if l in languages]
    cal_bt = {lang: fit([it['back'][lang]['det'] for it in items if it['cond'].startswith('human')
                         and it['row']['i'] % 2 == 0 and it['back'][lang]['det']['z'] is not None]) for lang in langs}
    gamma_bt = {lang: mu for lang, (mu, _) in cal_bt.items()}
    print('\n=== STEAM-style back-translation detection ===')
    print('gamma_l on back-translations of calibration human text: ' +
          ', '.join(f'{lang} {g:.4f}' for lang, g in gamma_bt.items()))

    def scores(it):
        row = it['row']
        s = {'raw': z_lang(row['det'], cal_l.get(row['lang'], cal_l[None]))}
        for lang in langs:
            det = it['back'][lang]['det']
            s[lang] = -np.inf if det['z'] is None else z_lang(det, cal_bt[lang])
        s['max'] = max(s.values())
        s['best'] = max((k for k in s if k != 'max'), key=s.get)
        return s

    for it in items:
        it['s'] = scores(it)
    negs = [it for it in items if it['cond'].startswith('human') and it['row']['i'] % 2 == 1]
    neg_max = [it['s']['max'] for it in negs]
    tau = tpr_at([0], neg_max)[1]
    print(f'Negatives: {len(negs)} held-out human texts, each back-translated into {len(langs)} languages.')
    print(f'Null max statistic: FPR at z=2.33 (naive 1%) {np.mean(np.asarray(neg_max) > 2.33):.3f}, '
          f'at z=4 {np.mean(np.asarray(neg_max) > 4):.3f}; calibrated tau* (99th pct) = {tau:.2f}')

    groups = defaultdict(list)
    for it in items:
        if '->' in it['cond']:
            groups[(it['file'], it['cond'], 'all')].append(it)
            groups[(it['file'], it['cond'], 'copied' if it['row']['copied'] else 'changed')].append(it)
    head = (f'{"file":<18} {"condition":<11} {"subset":<8} {"n":>4} | {"AUC raw":>7} {"TPR raw":>7} | '
            f'{"AUC max":>7} {"TPR@tau*":>8} | ' + ' '.join(f'{"AUC " + c:>12}' for c in langs) + ' | best language')
    print('\n' + head + '\n' + '-' * len(head))
    out = []
    for (file, cond, subset), its in sorted(groups.items()):
        raw = [it['s']['raw'] for it in its]
        mx = [it['s']['max'] for it in its]
        per = {lang: auc([it['s'][lang] for it in its], [n['s'][lang] for n in negs]) for lang in langs}
        best = defaultdict(int)
        for it in its:
            best[it['s']['best']] += 1
        a_raw, (t_raw, _) = auc(raw, [n['s']['raw'] for n in negs]), tpr_at(raw, [n['s']['raw'] for n in negs])
        a_max, t_max = auc(mx, neg_max), float(np.mean(np.asarray(mx) > tau))
        out.append(dict(file=file, condition=cond, subset=subset, n=len(its), auc_raw=a_raw, tpr_raw=t_raw,
                        auc_max=a_max, tpr_tau=t_max, auc_per_language=per, best_language=dict(best)))
        print(f'{file:<18} {cond:<11} {subset:<8} {len(its):>4} | {a_raw:7.3f} {t_raw:7.3f} | {a_max:7.3f} {t_max:8.3f} | '
              + ' '.join(f'{per[c]:12.3f}' for c in langs) + ' | '
              + ', '.join(f'{k} {v}' for k, v in sorted(best.items(), key=lambda kv: -kv[1])))
    sel = select_report(items, negs, langs, select_k)
    return dict(gamma_bt=gamma_bt, tau=tau, n_negatives=len(negs), languages=langs, rows=out, selected=sel)


def select_report(items, negs, langs, ks):
    """Held-out language selection: for each attack, rank languages by AUC on even snippets (attacked texts
    vs calibration humans), then score max(raw, top-k languages) on odd snippets vs held-out humans, with
    tau* recomputed for that k-language max. Uses knowledge of the attack type, so it is an upper-bound-ish
    variant of STEAM's per-text search, not a replacement for it."""
    calib_h = [it for it in items if it['cond'].startswith('human') and it['row']['i'] % 2 == 0]
    groups = defaultdict(list)
    for it in items:
        if '->' in it['cond'] and not it['row']['copied']:
            groups[(it['file'], it['cond'])].append(it)
    print(f'\nHeld-out language selection (changed outputs; pick top-k on even snippets, evaluate on odd):')
    print(f'{"file":<20} {"condition":<11} {"n odd":>5} | ' + ' | '.join(f'k={k}: {"chosen":<26} {"AUC":>5} {"TPR@tau":>7}' for k in ks))
    out = []
    for (file, cond), its in sorted(groups.items()):
        tr, te = [it for it in its if it['row']['i'] % 2 == 0], [it for it in its if it['row']['i'] % 2 == 1]
        rank = sorted(langs, key=lambda l: -auc([it['s'][l] for it in tr], [h['s'][l] for h in calib_h]))
        cells, rec = [], dict(file=file, condition=cond, n_test=len(te))
        for k in ks:
            chosen = rank[:k]
            score = lambda it: max([it['s']['raw']] + [it['s'][l] for l in chosen])
            nmax = [score(n) for n in negs]
            tau = tpr_at([0], nmax)[1]
            a, t = auc([score(it) for it in te], nmax), float(np.mean([score(it) > tau for it in te]))
            rec[f'k{k}'] = dict(chosen=chosen, auc=a, tpr_tau=t, tau=tau)
            cells.append(f'k={k}: {",".join(chosen):<26} {a:5.3f} {t:7.3f}')
        out.append(rec)
        print(f'{file:<20} {cond:<11} {len(te):>5} | ' + ' | '.join(cells))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('files', type=Path, nargs='*',
                   default=[ROOT/'results/gluecos_mt_cuda.jsonl', ROOT/'results/lince_spaeng_cuda.jsonl'])
    p.add_argument('--steam', type=Path, nargs='*',
                   default=sorted((ROOT/'results').glob('steam_*_cuda.jsonl')), help='Back-translation files from steam.py')
    p.add_argument('--steam-languages', nargs='+', help='Restrict STEAM to these back-translation languages')
    p.add_argument('--family', choices=['kgw', 'mean'], default='kgw',
                   help="Score type: 'kgw' green-count z (KGW, Unigram), 'mean' per-token mean (X-SIR, SIR-m)")
    p.add_argument('--json', type=Path, help='Also write the metrics table here')
    cli = p.parse_args()
    global FAMILY
    FAMILY = cli.family

    rows = [row for f in cli.files for row in load(f)]
    humans = [r for r in rows if r['cond'].startswith('human')]
    calib, negs = [r for r in humans if r['i'] % 2 == 0], [r for r in humans if r['i'] % 2 == 1]

    by_lang = defaultdict(list)
    for r in calib:
        by_lang[r['lang']].append(r['det'])
    cal_l = {lang: fit(ds) for lang, ds in by_lang.items()}
    cal_l[None] = (GAMMA, GAMMA * (1 - GAMMA)) if FAMILY == 'kgw' else fit([r['det'] for r in calib])
    gamma_l = {lang: mu for lang, (mu, _) in cal_l.items() if lang}
    print(f'Null calibration on calibration human text ({FAMILY} scores; mean per token, nominal 0.5 for KGW):')
    for lang, ds in sorted(by_lang.items()):
        mu, var = cal_l[lang]
        print(f'  {lang:<9} mean {mu:.4f}  sd {sqrt(var):.4f}  ({sum(green(d)[1] for d in ds)} tokens)')
    missing = sorted({r['lang'] for r in rows} - set(gamma_l) - {'none'})
    print(f'  no human text for {missing}: those use the default calibration' if missing else '')

    def zl(r):
        return z_lang(r['det'], cal_l.get(r['lang'], cal_l[None]))

    neg_z, neg_zl = [r['det']['z'] for r in negs], [zl(r) for r in negs]
    print(f'\nNegatives: {len(negs)} held-out human texts ({", ".join(sorted({r["cond"] for r in negs}))}); '
          f'1% FPR leaves {floor(.01 * len(negs))} false positive(s) allowed, so TPR@1% is coarse.')

    groups = defaultdict(list)
    for r in rows:
        if r['cond'].startswith('human'):
            continue
        groups[(r['file'], r['cond'], 'all')].append(r)
        if '->' in r['cond']:
            groups[(r['file'], r['cond'], 'copied' if r['copied'] else 'changed')].append(r)
        elif r['flores']:  # monolingual prompts: did the output come out in the requested language?
            want = {'wm_en': 'en', 'wm_es': 'es', 'wm_hi': 'hi-deva'}[r['cond']]
            groups[(r['file'], r['cond'], 'in target language' if r['lang'] == want else 'other language')].append(r)
        elif r['cond'] in ('wm_hi', 'wm_cs'):
            groups[(r['file'], r['cond'], 'is code-switched' if r['lang'] in ('hinglish', 'cs') else 'not code-switched')].append(r)

    out = []
    head = f'{"file":<18} {"condition":<11} {"subset":<17} {"n":>4} | {"AUC":>5} {"95% CI":>13} {"TPR@1%":>7} {"TPR z>4":>8} | {"AUC_l":>5} {"TPR@1%_l":>8}'
    print('\n' + head + '\n' + '-' * len(head))
    for (file, cond, subset), rs in sorted(groups.items()):
        pos, pos_l = [r['det']['z'] for r in rs], [zl(r) for r in rs]
        a, (lo, hi), (t, _) = auc(pos, neg_z), boot_auc(pos, neg_z), tpr_at(pos, neg_z)
        a_l, (t_l, _) = auc(pos_l, neg_zl), tpr_at(pos_l, neg_zl)
        t4 = float(np.mean(np.asarray(pos) > 4))
        out.append(dict(file=file, condition=cond, subset=subset, n=len(rs), auc=a, auc_ci=[lo, hi], tpr_1pct=t,
                        tpr_z4=t4, auc_lang=a_l, tpr_1pct_lang=t_l))
        print(f'{file:<18} {cond:<11} {subset:<17} {len(rs):>4} | {a:5.3f} [{lo:5.3f},{hi:5.3f}] {t:7.3f} {t4:8.3f} | {a_l:5.3f} {t_l:8.3f}')
    print(f'\nHuman false-positive rate at z > 4: {np.mean(np.asarray(neg_z) > 4):.3f} '
          f'(1% threshold on raw z = {tpr_at([0], neg_z)[1]:.2f}, on z_l = {tpr_at([0], neg_zl)[1]:.2f})')
    result = dict(gamma_l=gamma_l, n_negatives=len(negs), rows=out)
    if cli.steam:
        result['steam'] = steam_report(rows, cal_l, cli.steam, cli.steam_languages)
    if cli.json:
        cli.json.write_text(json.dumps(result, indent=1))


if __name__ == '__main__':
    main()
