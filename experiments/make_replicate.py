"""Write the watermark configs of one replicate (a new key) to configs/rep<r>/.

Replicate 0 is the original run: sampling seed 42, configs/ (KGW/Unigram hash key 15485863, X-SIR slot
assignment from MarkLLM seed 0, SIR-m from seed 1). Replicate r > 0 changes the key of every method:
  KGW, Unigram  hash_key = KEYS[r] (new green lists)
  X-SIR         same dictionary clusters, re-drawn random cluster -> slot assignment (seed 100*r)
  SIR-m         re-drawn random token -> slot assignment (seed 100*r + 1)
Its sampling seed is SEEDS[r]. Run the pipeline with WM_SEED and WM_CONFIG_DIR set (run_model.sh REP=r does this).
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
KEYS = {0: 15485863, 1: 32452843, 2: 49979687, 3: 67867967, 4: 86028121}  # the 1M-th .. 5M-th primes
SEEDS = {r: 42 + r for r in KEYS}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('rep', type=int, choices=[r for r in KEYS if r > 0])
    p.add_argument('--model', default='Qwen/Qwen2.5-7B-Instruct', help='tokenizer for the X-SIR / SIR-m mappings')
    cli = p.parse_args()
    out = ROOT/f'configs/rep{cli.rep}'
    (out/'xsir').mkdir(parents=True, exist_ok=True)
    # MarkLLM orders same-size clusters by set iteration, which depends on PYTHONHASHSEED; pin it so the
    # mapping is reproducible (the original configs/xsir mapping was built with a random hash seed).
    env = dict(os.environ, PYTHONHASHSEED=str(100 * cli.rep))
    subprocess.run([sys.executable, str(ROOT/'experiments/xsir_qwen_mapping.py'), '--model', cli.model,
                    '--out-dir', str(out/'xsir'), '--seed', str(100 * cli.rep)], check=True, env=env)
    for name in ('kgw', 'unigram', 'xsir', 'sirm'):
        cfg = json.loads((ROOT/f'configs/{name}.json').read_text())
        if 'hash_key' in cfg:
            cfg['hash_key'] = KEYS[cli.rep]
        if 'mapping_name' in cfg:
            cfg['mapping_name'] = str(out/'xsir'/Path(cfg['mapping_name']).name)
        (out/f'{name}.json').write_text(json.dumps(cfg) + '\n')
    (out/'replicate.json').write_text(json.dumps(dict(rep=cli.rep, seed=SEEDS[cli.rep], hash_key=KEYS[cli.rep],
                                                      xsir_slot_seed=100 * cli.rep,
                                                      sirm_slot_seed=100 * cli.rep + 1)) + '\n')
    print(f'wrote {out}: sampling seed {SEEDS[cli.rep]}, hash key {KEYS[cli.rep]}')


if __name__ == '__main__':
    main()
