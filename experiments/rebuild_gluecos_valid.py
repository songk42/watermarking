"""Rebuild GLUECoS MT_EN_HI valid.txt (filtered pairs) from the snippets stored in an existing results file.

The original source (festvox.org CMUHinglishDoG.zip) was unreachable when moving to a new cluster, and
GLUECoS's preprocessing orders conversations by os.listdir, which is filesystem-dependent. Every
results/gluecos_mt_*.jsonl stores all 141 snippets (6 consecutive turns, non-overlapping, covering every
filtered pair but the last <6), so concatenating them gives a valid.txt from which gluecos_mt.load_snippets
(--n 200, --turns 6) reproduces exactly the same snippets and indices. The check at the end asserts this.

    python experiments/rebuild_gluecos_valid.py results/gluecos_mt_14b_cuda.jsonl \
        ~/GLUECoS/Data/Processed_Data/MT_EN_HI/valid.txt
"""
import json
import re
import sys
from pathlib import Path


def load_snippets(path, n, turns):  # copy of gluecos_mt.load_snippets (that module imports torch)
    pairs = [line.split('\t') for line in path.read_text(encoding='utf-8').splitlines()]
    pairs = [(en.strip(), hi.strip()) for en, hi in pairs if len(en.split()) > 2 and len(hi.split()) > 2]
    stride = max(turns, len(pairs) // n)
    out = []
    for start in range(0, len(pairs) - turns + 1, stride)[:n]:
        chunk = pairs[start:start + turns]
        out.append(dict(index=start,
                        en='\n'.join(f'{"AB"[i % 2]}: {en}' for i, (en, _) in enumerate(chunk)),
                        hi='\n'.join(f'{"AB"[i % 2]}: {hi}' for i, (_, hi) in enumerate(chunk))))
    return out


def main(src, dst):
    recs = sorted((json.loads(l) for l in Path(src).read_text(encoding='utf-8').splitlines() if l.strip()),
                  key=lambda r: r['index'])
    pairs = []
    for r in recs:
        en, hi = r['src_en'].split('\n'), r['src_hi'].split('\n')
        assert len(en) == len(hi) == 6 and r['index'] == len(pairs), r['index']
        for i, (e, h) in enumerate(zip(en, hi)):
            tag = f'{"AB"[i % 2]}: '
            assert e.startswith(tag) and h.startswith(tag)
            pairs.append((e[len(tag):], h[len(tag):]))
    assert not any(re.search('\t|\n', x) for p in pairs for x in p)
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text('\n'.join('\t'.join(p) for p in pairs), encoding='utf-8')
    got = load_snippets(dst, 200, 6)
    assert [(s['index'], s['en'], s['hi']) for s in got] == [(r['index'], r['src_en'], r['src_hi']) for r in recs]
    print(f'{dst}: {len(pairs)} pairs, {len(got)} snippets identical to {src}')


if __name__ == '__main__':
    main(*sys.argv[1:3])
