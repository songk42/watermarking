"""Summarize results/gluecos_mt.jsonl: mean/median z, detection rate, tokens per condition."""
import json
from pathlib import Path
from statistics import mean, median
import sys

path = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]/'results/gluecos_mt.jsonl')
recs = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
order = ['human_en', 'human_hi', 'wm_en', 'wm_hi', 'wm_en->hi', 'wm_hi->en']
print(f'n={len(recs)} snippets\n{"condition":<11} {"mean z":>7} {"median z":>9} {"min z":>6} {"max z":>6} {"detected":>9} {"tokens":>7}')
for key in order:
    rows = [r['det'][key] for r in recs if r['det'][key]['z'] is not None]
    zs = [d['z'] for d in rows]
    print(f'{key:<11} {mean(zs):7.2f} {median(zs):9.2f} {min(zs):6.2f} {max(zs):6.2f} '
          f'{sum(d["flagged"] for d in rows):>4}/{len(rows):<4} {mean(d["tokens"] for d in rows):7.0f}')

# Qwen often ignores the Hinglish instruction, and then "translation" is a near copy. Split on that.
from langcheck import hinglish, sim
print('\nHindi function-word share (>=0.10 counts as Hinglish):')
for key in order[2:]:
    print(f'  {key:<11} median {median(hinglish(r["texts"][key]) for r in recs):.2f}, '
          f'Hinglish {sum(hinglish(r["texts"][key]) >= .10 for r in recs)}/{len(recs)}')
print('\nTranslation split by whether the text actually changed (char similarity to source < 0.5):')
for key, src in (('wm_hi->en', 'wm_hi'), ('wm_en->hi', 'wm_en')):
    for label, keep in (('translated', lambda s: s < .5), ('near-copy ', lambda s: s >= .5)):
        rows = [r['det'][key] for r in recs if keep(sim(r['texts'][src], r['texts'][key]))]
        if rows:
            print(f'  {key:<11} {label} n={len(rows):<3} mean z {mean(d["z"] for d in rows):5.2f}  '
                  f'detected {sum(d["flagged"] for d in rows)}/{len(rows)}')
gen = [r for r in recs if hinglish(r['texts']['wm_hi']) >= .10]
if gen:
    print(f'\nwm_hi restricted to genuinely code-switched outputs: n={len(gen)}, '
          f'mean z {mean(r["det"]["wm_hi"]["z"] for r in gen):.2f}, detected {sum(r["det"]["wm_hi"]["flagged"] for r in gen)}/{len(gen)}')
