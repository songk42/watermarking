"""Rescore every text with KGW counting each unique (previous token, token) pair once.

Standard KGW scores every position, so a back-translation stuck in a loop ("Ne oldu? Ne oldu? ...") repeats
the same few pairs hundreds of times; if one of them is green, z explodes with no watermark present. Here a
pair contributes at most once (the repeated-n-gram rule of Kirchenbauer et al., "On the Reliability of
Watermarks", 2023). z = (g_u - gamma*n_u) / sqrt(n_u*gamma*(1-gamma)) over the n_u distinct pairs.

Green lists come from MarkLLM's own get_greenlist_ids, so they match generation exactly; they are
device-specific, so run on the device that generated (CUDA). As a check, the all-positions z is recomputed
and compared with the stored z.

Writes copies of the result files to results/unique/ with the same names, every `det` replaced by the
unique-pair score (`tokens` = n_u + 1, so metrics.py recovers green counts unchanged; the original values are
kept as z_all / tokens_all). metrics.py and the summaries run on these copies as-is.
"""
import argparse
from collections import defaultdict
import json
from math import sqrt
from pathlib import Path
import time

from gluecos_mt import ROOT, method_args, qw
from langcheck import human_texts

RUNS = {  # model -> (generation files, STEAM files); 1.5B uses the Turkish-decoy STEAM run
    'Qwen/Qwen2.5-1.5B-Instruct': (['gluecos_mt_cuda', 'lince_spaeng_cuda'],
                                   ['steam_gluecos_mt_tr_cuda', 'steam_lince_spaeng_tr_cuda']),
    'Qwen/Qwen2.5-7B-Instruct': (['gluecos_mt_7b_cuda', 'lince_spaeng_7b_cuda'],
                                 ['steam_gluecos_mt_7b_cuda', 'steam_lince_spaeng_7b_cuda']),
    'Qwen/Qwen2.5-14B-Instruct': (['gluecos_mt_14b_cuda', 'lince_spaeng_14b_cuda'],
                                  ['steam_gluecos_mt_14b_cuda', 'steam_lince_spaeng_14b_cuda']),
}


def slots(path, steam):
    """Yield (text, det-holder dict) for every scored text in a result file, in place."""
    recs = [json.loads(line) for line in path.read_text(encoding='utf-8').split('\n') if line.strip()]
    out = []
    for r in recs:
        if steam:
            out += [(b['text'], b) for b in r['back'].values()]
        else:
            src = {c: t for c, (t, _) in human_texts(r).items()}
            out += [(src[c] if c.startswith('human') else r['texts'][c], (r['det'], c)) for c in r['det']]
    return recs, out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--models', nargs='+', default=list(RUNS), choices=list(RUNS))
    p.add_argument('--model', help='Rescore only these files with this model instead of the RUNS table')
    p.add_argument('--gen', nargs='*', default=[], help='with --model: generation file stems (results/<stem>.jsonl)')
    p.add_argument('--steam', nargs='*', default=[], help='with --model: STEAM file stems')
    p.add_argument('--method', default='kgw', choices=['kgw', 'unigram'],
                   help='kgw: unique (previous token, token) pairs; unigram: unique tokens (green depends on token only)')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--out-dir', type=Path, default=ROOT/'results/unique')
    cli = p.parse_args()
    cli.out_dir.mkdir(parents=True, exist_ok=True)
    import torch

    runs = {cli.model: (cli.gen, cli.steam)} if cli.model else {m: RUNS[m] for m in cli.models}
    for model, (gen, steam) in runs.items():
        t0 = time.time()
        args = qw.build_parser().parse_args(['check', 'x', '--device', cli.device, '--model', model, '--offline']
                                          + method_args(cli.method))
        tokenizer, _, watermark = qw.load_watermark(args)
        utils, gamma = watermark.utils, watermark.config.gamma
        files = [(n, False) for n in gen] + [(n, True) for n in steam]
        loaded = {n: slots(ROOT/f'results/{n}.jsonl', s) for n, s in files}

        ids = {}
        for _, (_, sl) in loaded.items():
            for text, _ in sl:
                if text not in ids:
                    ids[text] = tokenizer(text, add_special_tokens=False)['input_ids']
        unigram = cli.method == 'unigram'
        units = (lambda seq: list(seq)) if unigram else (lambda seq: list(zip(seq, seq[1:])))
        followers = defaultdict(set)
        green = {}
        if unigram:
            mask = watermark.utils.mask
            green = {t: bool(mask[t]) for seq in ids.values() for t in seq}
        else:
            for seq in ids.values():
                for a, b in zip(seq, seq[1:]):
                    followers[a].add(b)
        for prev, toks in followers.items():
            g = utils.get_greenlist_ids(torch.tensor([prev], device=cli.device))
            mask = torch.zeros(watermark.config.vocab_size, dtype=torch.bool, device=cli.device)
            mask[g] = True
            hit = mask[torch.tensor(sorted(toks), device=cli.device)].tolist()
            green.update({(prev, t): h for t, h in zip(sorted(toks), hit)})

        worst = 0.
        for name, (recs, sl) in loaded.items():
            for text, holder in sl:
                det = holder[0][holder[1]] if isinstance(holder, tuple) else holder['det']
                seq = ids[text]
                pairs = units(seq)
                new = dict(det)
                if pairs and det.get('z') is not None:
                    n, g = len(pairs), sum(green[q] for q in pairs)
                    z_all = (g - gamma * n) / sqrt(n * gamma * (1 - gamma))
                    worst = max(worst, abs(z_all - det['z']))
                    uniq = set(pairs)
                    nu, gu = len(uniq), sum(green[q] for q in uniq)
                    zu = (gu - gamma * nu) / sqrt(nu * gamma * (1 - gamma))
                    new = dict(z=round(zu, 3), flagged=zu > watermark.config.z_threshold, tokens=nu + 1,
                               z_all=det['z'], tokens_all=det['tokens'])
                    if unigram:
                        new.update(tokens=det['tokens'], scored=nu)
                if isinstance(holder, tuple):
                    holder[0][holder[1]] = new
                else:
                    holder['det'] = new
            with (cli.out_dir/f'{name}.jsonl').open('w', encoding='utf-8') as f:
                f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in recs)
        print(f'{model} {cli.method}: {len(ids)} texts, {len(followers)} distinct previous tokens, '
              f'max |recomputed z - stored z| = {worst:.4f}, {time.time() - t0:.0f}s', flush=True)
        if worst > 0.01:
            raise SystemExit('Recomputed z does not match stored z: wrong device or key')


if __name__ == '__main__':
    main()
