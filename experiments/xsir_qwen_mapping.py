"""Build X-SIR token->cluster mappings for the Qwen2.5 tokenizer.

X-SIR gives tokens that translate each other the same watermark bias, by clustering the vocabulary over a
bilingual-dictionary graph. Its shipped dictionary is written in SentencePiece form (U+2581 word prefix),
which does not match Qwen's byte-level BPE: there, a leading space is 'Ġ' and every non-ASCII character is
spelled as byte symbols. So each dictionary word is re-encoded with the Qwen tokenizer, and a pair is kept
for every variant (as is / Capitalized, with / without leading space) that is a single Qwen token.

Dictionaries: the MUSE ground-truth lists X-SIR uses (de, fr, ja, zh <-> en), plus en<->es and en<->hi
(Devanagari) for this project. Romanized Hinglish has no dictionary, so 'philm' and 'film' are not linked.

Writes configs/xsir/{xsir,sirm}_qwen_mapping.json, padded to the model's logit width:
  xsir: clusters from the dictionary graph (MarkLLM's generate_semantic_mappings: connected components,
        Louvain-split above 250 tokens, one random dimension in 0..299 per cluster)
  sirm: the ablation with no dictionary, every token its own cluster (SIR with a multilingual embedder)
"""
import argparse
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
XSIR = ROOT/'.venv/share/markllm/watermark/xsir'
PAIRS = ['de-en', 'de-fr', 'en-de', 'en-fr', 'en-ja', 'en-zh', 'fr-de', 'fr-en', 'ja-en', 'zh-en',
         'en-es', 'es-en', 'en-hi', 'hi-en']


def single_tokens(tokenizer, word, cache):
    if word not in cache:
        out = set()
        for v in {word, word.capitalize(), ' ' + word, ' ' + word.capitalize()}:
            ids = tokenizer.encode(v, add_special_tokens=False)
            if len(ids) == 1:
                out.add(tokenizer.convert_ids_to_tokens(ids[0]))
        cache[word] = out
    return cache[word]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', default='Qwen/Qwen2.5-7B-Instruct')
    p.add_argument('--out-dir', type=Path, default=ROOT/'configs/xsir')
    p.add_argument('--seed', type=int, help='watermark key for replicates: re-draws the random cluster->slot '
                   'assignment (X-SIR; clusters unchanged) and token->slot assignment (SIR-m). '
                   'Default: MarkLLM seed 0 for X-SIR and 1 for SIR-m, the original mapping')
    cli = p.parse_args()
    from transformers import AutoConfig, AutoTokenizer
    sys.path.insert(0, str(ROOT/'.venv/share/markllm'))
    from watermark.xsir.generate_semantic_mappings import generate_semantic_mappings

    tok = AutoTokenizer.from_pretrained(cli.model, local_files_only=True)
    width = AutoConfig.from_pretrained(cli.model, local_files_only=True).vocab_size
    cli.out_dir.mkdir(parents=True, exist_ok=True)

    cache, edges, per_pair = {}, set(), {}
    for pair in PAIRS:
        n0 = len(edges)
        for line in (XSIR/f'dictionary/download/{pair}.txt').read_text(encoding='utf-8').splitlines():
            parts = line.split()
            if len(parts) != 2:
                continue
            for a in single_tokens(tok, parts[0], cache):
                for b in single_tokens(tok, parts[1], cache):
                    if a != b:
                        edges.add((a, b))
        per_pair[pair] = len(edges) - n0
    print('new token pairs per dictionary:', per_pair, 'total', len(edges))
    dict_path = cli.out_dir/'qwen_dictionary.txt'
    dict_path.write_text(''.join(f'{a} {b}\n' for a, b in sorted(edges)), encoding='utf-8')

    vocab = len(tok.get_vocab())
    seed_fn = random.seed
    if cli.seed is not None:  # generate_semantic_mappings calls random.seed(0) itself; substitute the key
        random.seed = lambda *_a, **_k: seed_fn(cli.seed)
    try:
        xsir = generate_semantic_mappings(dictionary=str(dict_path), output_file=str(cli.out_dir/'xsir_raw.json'),
                                          dimension=300, tokenizer=tok)
    finally:
        random.seed = seed_fn
    random.seed(1 if cli.seed is None else cli.seed + 1)
    sirm = [random.randint(0, 299) for _ in range(vocab)]
    for name, m in (('xsir', xsir), ('sirm', sirm)):
        assert len(m) == vocab
        m = m + [random.randint(0, 299) for _ in range(width - vocab)]  # unused ids up to the logit width
        (cli.out_dir/f'{name}_qwen_mapping.json').write_text(json.dumps(m))
        print(f'{name}: {len(m)} entries ({vocab} real tokens)')
    (cli.out_dir/'xsir_raw.json').unlink()

    # Sanity: do common translation pairs share a cluster?
    for a, b in [('Ġmovie', 'Ġpelícula'), ('Ġfilm', 'Ġpelícula'), ('Ġgood', 'Ġbueno'), ('Ġhouse', 'Ġcasa'),
                 ('Ġwater', 'Ġagua'), ('Ġfilm', 'Ġफिल्म'), ('Ġwater', 'Ġपानी'), ('Ġmovie', 'Ġphilm')]:
        ids = [tok.convert_tokens_to_ids(t.replace('Ġ', ' ')) for t in (a, b)]
        ta = tok.encode(a.replace('Ġ', ' '), add_special_tokens=False)
        tb = tok.encode(b.replace('Ġ', ' '), add_special_tokens=False)
        if len(ta) == 1 and len(tb) == 1:
            print(f'  {a!r:>12} {b!r:>14}: same dimension = {xsir[ta[0]] == xsir[tb[0]]}')
        else:
            print(f'  {a!r:>12} {b!r:>14}: not single tokens ({len(ta)}, {len(tb)})')


if __name__ == '__main__':
    main()
