"""Summarize results/lince_spaeng*.jsonl: z-scores per condition, split by the language actually written."""
import json
from pathlib import Path
from statistics import mean, median
import sys

from langcheck import sim, spaeng_lang as lang

path = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]/'results/lince_spaeng_cuda.jsonl')
recs = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
order = ['human_cs', 'wm_cs', 'wm_en', 'wm_es', 'wm_cs->en', 'wm_cs->es']


def table(title, groups):
    print(f'\n{title}\n{"condition":<24} {"n":>4} {"mean z":>7} {"median z":>9} {"min z":>6} {"max z":>6} {"detected":>9} {"tokens":>7}')
    for key, rows in groups:
        rows = [d for d in rows if d['z'] is not None]
        if rows:
            zs = [d['z'] for d in rows]
            print(f'{key:<24} {len(rows):>4} {mean(zs):7.2f} {median(zs):9.2f} {min(zs):6.2f} {max(zs):6.2f} '
                  f'{sum(d["flagged"] for d in rows):>4}/{len(rows):<4} {mean(d["tokens"] for d in rows):7.0f}')


print(f'n={len(recs)} snippets from {path.name}')
table('All outputs', [(k, [r['det'][k] for r in recs]) for k in order])

print('\nLanguage actually written (Spanish share of function words: <0.15 en, >0.85 es, else cs):')
for key in ['human_cs'] + order[1:]:
    texts = [r['src_cs'] if key == 'human_cs' else r['texts'][key] for r in recs]
    counts = {l: sum(lang(t) == l for t in texts) for l in ('cs', 'en', 'es', 'none')}
    print(f'  {key:<11} ' + '  '.join(f'{l} {c:>3}' for l, c in counts.items()))

table('wm_cs split by language actually written',
      [(f'wm_cs [{l}]', [r['det']['wm_cs'] for r in recs if lang(r['texts']['wm_cs']) == l]) for l in ('cs', 'en', 'es')])
table('Translations of wm_cs, split by whether the text changed (char similarity to source < 0.5)',
      [(f'{k} [{label}]', [r['det'][k] for r in recs if keep(sim(r['texts']['wm_cs'], r['texts'][k]))])
       for k in ('wm_cs->en', 'wm_cs->es')
       for label, keep in (('translated', lambda s: s < .5), ('near-copy', lambda s: s >= .5))])
real = [r for r in recs if lang(r['texts']['wm_cs']) == 'cs']
table('Clean test: genuinely code-switched wm_cs and its real translations',
      [('wm_cs [cs]', [r['det']['wm_cs'] for r in real])] +
      [(f'{k} [changed]', [r['det'][k] for r in real if sim(r['texts']['wm_cs'], r['texts'][k]) < .5 and lang(r['texts'][k]) == k[-2:]])
       for k in ('wm_cs->en', 'wm_cs->es')])
