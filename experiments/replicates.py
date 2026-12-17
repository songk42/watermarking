"""Score every replicate the same way and average the metrics over replicates.

  score <rep>   unique-unit rescoring (KGW on CUDA, Unigram) of replicate <rep>'s result files, then metrics.py
                for every run below -> results/replicates/metrics_<run>_r<rep>.{json,log}
  summarize     mean and standard deviation over the replicates found, per run, condition and metric
                -> results/replicates/summary.json and summary.md

Replicate 0 is the original run (seed 42, configs/); replicate r > 0 comes from experiments/run_replicate.sh r
and carries the suffix _r<r> before _cuda. KGW green lists are device-specific, so run `score` on a GPU node.
"""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/replicates'
PY = sys.executable
CS = ['gluecos_mt', 'lince_spaeng']
M = {'1.5b': 'Qwen/Qwen2.5-1.5B-Instruct', '7b': 'Qwen/Qwen2.5-7B-Instruct', '14b': 'Qwen/Qwen2.5-14B-Instruct'}


def runs(r):
    """name -> dict(model, method, gen stems, steam stems) for replicate r."""
    R = f'_r{r}' if r else ''
    out = {}
    cs15 = [f'{d}_1.5b{R}_cuda' for d in CS] if r else [f'{d}_cuda' for d in CS]
    out['1.5b'] = dict(model=M['1.5b'], method='kgw', gen=cs15,
                       steam=[f'steam_{d}_1.5b{R}_cuda' for d in CS] if r else [f'steam_{d}_tr_cuda' for d in CS])
    for m in ('kgw', 'unigram', 'xsir', 'sirm'):
        sfx = '' if m == 'kgw' else f'_{m}'
        gen = [f'{d}_7b{sfx}{R}_cuda' for d in CS]
        out[f'7b{sfx}'] = dict(model=M['7b'], method=m, gen=gen, steam=[f'steam_{g}' for g in gen])
        # 21-language pool: the 5 default languages plus two halves of 8 (experiments/run_7b_wide.sh)
        out[f'7b{sfx}_wide'] = dict(model=M['7b'], method=m, gen=gen, steam=[f'steam_{g}' for g in gen] +
                                    [f'steam_{d}_7b{sfx}{R}_wide{h}_cuda' for d in CS for h in 'AB'])
        aya = [f'{d}_7b{sfx}{R}_aya_cuda' for d in CS]  # Aya-Expanse-8B translator (experiments/llm_translate.py)
        out[f'7b{sfx}_aya'] = dict(model=M['7b'], method=m, gen=aya, steam=[f'steam_{g}' for g in aya])
        g = f'flores_mono_7b{sfx}{R}_cuda'
        out[f'flores_7b{sfx}'] = dict(model=M['7b'], method=m, gen=[g], steam=[f'steam_{g}'])
        g = f'flores_mono_7b{sfx}{R}_nllb_cuda'
        out[f'flores_7b{sfx}_nllb'] = dict(model=M['7b'], method=m, gen=[g], steam=[f'steam_{g}'])
    gen = [f'{d}_14b{R}_cuda' for d in CS]
    out['14b'] = dict(model=M['14b'], method='kgw', gen=gen, steam=[f'steam_{g}' for g in gen])
    out['14b_wide'] = dict(model=M['14b'], method='kgw', gen=gen,
                           steam=[f'steam_{g}' for g in gen] + [f'steam_{d}_14b{R}_wide{h}_cuda' for d in CS for h in 'AB'])
    # 14B counterparts of the 7B runs (experiments/run_14b.sh); KGW code-switched is '14b' above
    for m in ('kgw', 'unigram', 'xsir', 'sirm'):
        sfx = '' if m == 'kgw' else f'_{m}'
        if m != 'kgw':
            gen = [f'{d}_14b{sfx}{R}_cuda' for d in CS]
            out[f'14b{sfx}'] = dict(model=M['14b'], method=m, gen=gen, steam=[f'steam_{g}' for g in gen])
        aya = [f'{d}_14b{sfx}{R}_aya_cuda' for d in CS]
        out[f'14b{sfx}_aya'] = dict(model=M['14b'], method=m, gen=aya, steam=[f'steam_{g}' for g in aya])
        g = f'flores_mono_14b{sfx}{R}_cuda'
        out[f'flores_14b{sfx}'] = dict(model=M['14b'], method=m, gen=[g], steam=[f'steam_{g}'])
        g = f'flores_mono_14b{sfx}{R}_nllb_cuda'
        out[f'flores_14b{sfx}_nllb'] = dict(model=M['14b'], method=m, gen=[g], steam=[f'steam_{g}'])
    return out


def unique(method):
    return method in ('kgw', 'unigram')


def score(r, device, only=None):
    OUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    if r:
        env.update(WM_SEED=str(42 + r), WM_CONFIG_DIR=str(ROOT/f'configs/rep{r}'))
    rs = runs(r)
    if only:
        assert set(only) <= set(rs), f'unknown runs: {set(only) - set(rs)}'
        rs = {k: v for k, v in rs.items() if k in only}
    # rescoring: one call per (model, method) with every file of that pair, skipping copies already made
    todo = defaultdict(lambda: (set(), set()))
    for run in rs.values():
        if unique(run['method']):
            g, s = todo[(run['model'], run['method'])]
            g.update(x for x in run['gen'] if not (ROOT/f'results/unique/{x}.jsonl').exists())
            s.update(x for x in run['steam'] if not (ROOT/f'results/unique/{x}.jsonl').exists())
    for (model, method), (g, s) in todo.items():
        if g or s:
            subprocess.run([PY, 'experiments/rescore_unique.py', '--model', model, '--method', method,
                            '--device', device if method == 'kgw' else 'cpu',
                            '--gen', *sorted(g), '--steam', *sorted(s)], cwd=ROOT, env=env, check=True)
    for name, run in rs.items():
        base = ROOT/('results/unique' if unique(run['method']) else 'results')
        files = [base/f'{x}.jsonl' for x in run['gen']] + [base/f'{x}.jsonl' for x in run['steam']]
        missing = [f.name for f in files if not f.exists()]
        if missing:
            print(f'skip {name} r{r}: missing {missing}', flush=True)
            continue
        stem = OUT/f'metrics_{name}_r{r}'
        cmd = [PY, 'experiments/metrics.py', *map(str, files[:len(run['gen'])]),
               '--steam', *map(str, files[len(run['gen']):]), '--json', f'{stem}.json']
        if not unique(run['method']):
            cmd[2:2] = ['--family', 'mean']
        with open(f'{stem}.log', 'w') as log:
            subprocess.run(cmd, cwd=ROOT, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)
        print(f'{name} r{r}: done', flush=True)


def flatten(d):
    """metrics JSON -> {(section, dataset, condition, subset, metric): value}."""
    norm = lambda f: next(d for d in CS + ['flores_mono'] if f.startswith(d))  # within a run, file = dataset
    out = {}
    for row in d['rows']:
        for k in ('auc', 'tpr_1pct', 'tpr_z4', 'auc_lang', 'tpr_1pct_lang'):
            if row.get(k) is not None:
                out[('detect', norm(row['file']), row['condition'], row['subset'], k)] = row[k]
    st = d.get('steam')
    if st:
        out[('steam', '', '', '', 'tau')] = st['tau']
        for row in st['rows']:
            for k in ('auc_raw', 'tpr_raw', 'auc_max', 'tpr_tau'):
                out[('steam', norm(row['file']), row['condition'], row['subset'], k)] = row[k]
            for lang, v in row['auc_per_language'].items():
                out[('steam', norm(row['file']), row['condition'], row['subset'], f'auc_{lang}')] = v
        for row in st['selected']:
            for k in ('k1', 'k3'):
                for m in ('auc', 'tpr_tau'):
                    out[('select', norm(row['file']), row['condition'], k, m)] = row[k][m]
                out[('select', norm(row['file']), row['condition'], k, 'chosen')] = ','.join(row[k]['chosen'])
    return out


def summarize():
    by_run = defaultdict(dict)
    for f in sorted(OUT.glob('metrics_*_r*.json')):
        name, r = f.stem[len('metrics_'):].rsplit('_r', 1)
        by_run[name][int(r)] = flatten(json.loads(f.read_text()))
    summary, lines = {}, ['# Metrics averaged over replicates', '',
                          'mean ± sd over replicates (n = number of replicates found); `chosen` lists the language picked in each replicate.', '']
    for name, reps in sorted(by_run.items()):
        keys = sorted(set().union(*reps.values()), key=str)
        rows = []
        for key in keys:
            vals = [reps[r][key] for r in sorted(reps) if key in reps[r]]
            if isinstance(vals[0], str):
                rows.append(dict(key=list(key), values=vals))
            else:
                a = np.asarray(vals, dtype=float)
                rows.append(dict(key=list(key), n=len(a), mean=float(a.mean()),
                                 sd=float(a.std(ddof=1)) if len(a) > 1 else None, values=vals))
        summary[name] = dict(replicates=sorted(reps), rows=rows)
        lines += [f'## {name} (replicates {sorted(reps)})', '', '| section | file | condition | subset/k | metric | n | mean ± sd | per replicate |',
                  '|---|---|---|---|---|---|---|---|']
        for row in rows:
            k = row['key']
            if 'mean' in row:
                sd = f' ± {row["sd"]:.3f}' if row['sd'] is not None else ''
                lines.append(f'| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {k[4]} | {row["n"]} | {row["mean"]:.3f}{sd} | '
                             + ', '.join(f'{v:.3f}' for v in row['values']) + ' |')
            else:
                lines.append(f'| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {k[4]} | {len(row["values"])} | | {"; ".join(row["values"])} |')
        lines.append('')
    (OUT/'summary.json').write_text(json.dumps(summary, indent=1))
    (OUT/'summary.md').write_text('\n'.join(lines))
    print(f'{len(by_run)} runs summarized -> {OUT}/summary.md')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('score')
    s.add_argument('rep', type=int)
    s.add_argument('--device', choices=['cpu', 'cuda'], default='cuda', help='for KGW rescoring (must match generation)')
    s.add_argument('--only', nargs='+', help='score only these runs (names as in runs())')
    sub.add_parser('summarize')
    cli = p.parse_args()
    score(cli.rep, cli.device, cli.only) if cli.cmd == 'score' else summarize()


if __name__ == '__main__':
    main()
