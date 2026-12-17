"""Check a fresh environment against the existing results (run on a GPU node, from the repo root):

    .venv/bin/python experiments/check_setup.py

1. Data: the GLUECoS / LinCE / FLORES loaders reproduce the snippets stored in existing result files.
2. Models: every model the 14B experiments need is in the HF cache.
3. Watermarks: CUDA detection here reproduces the stored z-scores (KGW, Unigram, X-SIR, SIR-m; replicate 0 and 1
   keys), i.e. green lists / mappings match the cluster the results were generated on.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT/'experiments'))
import gluecos_mt, lince_spaeng, flores_mono  # noqa: E402
from gluecos_mt import detect, qw  # noqa: E402

FAIL = []


def check(ok, msg):
    print(('ok    ' if ok else 'FAIL  ') + msg, flush=True)
    if not ok:
        FAIL.append(msg)


def records(stem, k=None):
    rs = [json.loads(l) for l in (ROOT/f'results/{stem}.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    return rs[:k] if k else rs


def data():
    home = Path.home()/'GLUECoS/Data'
    g = gluecos_mt.load_snippets(home/'Processed_Data/MT_EN_HI/valid.txt', 200, 6)
    rs = records('gluecos_mt_14b_cuda')
    check([(s['index'], s['en'], s['hi']) for s in g] == [(r['index'], r['src_en'], r['src_hi']) for r in rs],
          f'GLUECoS MT_EN_HI: {len(g)} snippets match results/gluecos_mt_14b_cuda.jsonl')
    l = lince_spaeng.load_snippets(home/'Original_Data/LinCE_spaeng/lid_spaeng_validation.parquet', 200, 5)
    rs = records('lince_spaeng_14b_cuda')
    check([(s['index'], s['cs']) for s in l] == [(r['index'], r['src_cs']) for r in rs],
          f'LinCE spaeng: {len(l)} snippets match results/lince_spaeng_14b_cuda.jsonl')
    f = flores_mono.load_snippets(home/'Original_Data/FLORES200/flores200_dataset', 200, 3)
    rs = records('flores_mono_7b_cuda')
    same = len(f) == len(rs) and all(a['index'] == r['index'] and a['url'] == r['url'] and
                                     all(r[k] == v for k, v in a.items() if k in r) for a, r in zip(f, rs))
    check(same, f'FLORES-200: {len(f)} articles match results/flores_mono_7b_cuda.jsonl')


def models():
    from huggingface_hub import snapshot_download
    for m in ['Qwen/Qwen2.5-14B-Instruct', 'Qwen/Qwen2.5-7B-Instruct', 'Qwen/Qwen2.5-1.5B-Instruct',
              'facebook/nllb-200-distilled-1.3B', 'facebook/nllb-200-distilled-600M',
              'sentence-transformers/paraphrase-multilingual-mpnet-base-v2',
              'CohereLabs/aya-expanse-8b', 'meta-llama/Llama-3.1-8B']:
        try:
            p = snapshot_download(m, local_files_only=True)
            check(True, f'{m}: {p}')
        except Exception as e:  # noqa: BLE001
            check(False, f'{m}: not in cache ({type(e).__name__})')


def watermarks(k=4):
    cases = [  # (results stem, algorithm, config, generator)
        ('gluecos_mt_14b_cuda', 'KGW', 'configs/kgw.json', 'Qwen/Qwen2.5-14B-Instruct'),
        ('gluecos_mt_14b_r1_cuda', 'KGW', 'configs/rep1/kgw.json', 'Qwen/Qwen2.5-14B-Instruct'),
        ('gluecos_mt_7b_unigram_cuda', 'Unigram', 'configs/unigram.json', 'Qwen/Qwen2.5-7B-Instruct'),
        ('gluecos_mt_7b_xsir_cuda', 'XSIR', 'configs/xsir.json', 'Qwen/Qwen2.5-7B-Instruct'),
        ('gluecos_mt_7b_sirm_cuda', 'XSIR', 'configs/sirm.json', 'Qwen/Qwen2.5-7B-Instruct'),
        ('gluecos_mt_7b_xsir_r1_cuda', 'XSIR', 'configs/rep1/xsir.json', 'Qwen/Qwen2.5-7B-Instruct'),
    ]
    for stem, alg, cfg, model in cases:
        if not (ROOT/f'results/{stem}.jsonl').exists():
            check(False, f'{stem}: results file missing')
            continue
        args = qw.build_parser().parse_args(['check', 'x', '--device', 'cuda', '--model', model, '--offline',
                                             '--algorithm', alg, '--config', str(ROOT/cfg)])
        tok, _, wm = qw.load_watermark(args)
        diffs = []
        for r in records(stem, k):
            for key in ('wm_hi', 'wm_en', 'human_hi'):
                old = r['det'][key]['z']
                if old is not None:
                    diffs.append(abs(detect(tok, wm, r['texts'][key] if key in r['texts'] else r['src_' + key[-2:]])['z'] - old))
        tol = 1e-4 if alg == 'XSIR' else 2e-3
        check(max(diffs) <= tol, f'{alg} {cfg} on {stem}: max |z - stored z| = {max(diffs):.2g} over {len(diffs)} texts')


if __name__ == '__main__':
    print(f'HF_HOME={os.environ.get("HF_HOME")}')
    data()
    models()
    watermarks()
    print(f'\n{len(FAIL)} check(s) failed' if FAIL else '\nall checks passed')
    sys.exit(1 if FAIL else 0)
