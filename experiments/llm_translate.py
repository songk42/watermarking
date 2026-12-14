"""Translation attack and STEAM back-translation with a separate chat LLM (default Aya-Expanse-8B) in place of
the generating Qwen model. Same prompts and decoding as the Qwen runs, so only the translator changes.

Reuses existing generation files (nothing is regenerated); works for GLUECoS, LinCE and FLORES records:
  attack    every wm_* -> * translation is redone with the translator, using the original attack prompt
            (sampled: temperature 0.8, top-p 0.95, top-k 20, seed WM_SEED or 42)
  defender  every attacked and human text is back-translated into the STEAM pool (steam.py prompt and pool,
            default en, es, hi-deva, hinglish, tr; greedy)
  detect    each file's watermark scores the new texts with the generator's tokenizer, on CUDA
Unlike NLLB, a chat LLM can write romanized Hinglish, so the code-switched attacks and the Hinglish candidate work.

Writes, per generation file results/<stem>.jsonl: results/<stem with _<tag> before _cuda>.jsonl and
results/steam_<that stem>.jsonl, in the formats metrics.py reads. Human back-translations are shared by all
files of one call (translated once).
"""
import argparse
import gc
import json
import time

from gluecos_mt import ROOT, SEED, method_args, detect, qw, TRANSLATE as GLUECOS_TR
from lince_spaeng import TRANSLATE as LINCE_TR
from flores_mono import NAMES as FLORES_NAMES, TRANSLATE as FLORES_TR
from langcheck import human_texts
from steam import CANDIDATES, DEFAULT_LANGUAGES, PROMPT as BACK_PROMPT

# dataset -> [(condition, source text key, target language for STEAM bookkeeping, prompt builder)]
ATTACKS = {
    'gluecos': [('wm_hi->en', 'wm_hi', 'en', lambda t: GLUECOS_TR['en'].format(t)),
                ('wm_en->hi', 'wm_en', 'hinglish', lambda t: GLUECOS_TR['hi'].format(t))],
    'lince': [('wm_cs->en', 'wm_cs', 'en', lambda t: LINCE_TR['en'].format(t)),
              ('wm_cs->es', 'wm_cs', 'es', lambda t: LINCE_TR['es'].format(t))],
    'flores': [(f'wm_{s}->{t}', f'wm_{s}', 'hi-deva' if t == 'hi' else t,
                lambda x, t=t: FLORES_TR.format(FLORES_NAMES[t], x))
               for s, t in [('es', 'en'), ('hi', 'en'), ('en', 'es'), ('en', 'hi')]],
}


LATIN = {'hinglish', 'ur-roman'}  # targets that must be written in Latin script


def dataset(r):
    return 'lince' if 'src_cs' in r else 'flores' if r.get('dataset') == 'flores' else 'gluecos'


class Translator:
    def __init__(self, name, batch):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
        self.tok.padding_side = 'left'
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(name, local_files_only=True, torch_dtype=torch.float16
                                                          ).to('cuda').eval()
        self.batch = batch
        # Aya ignores "romanized" in the prompt and writes Devanagari; for Latin-script targets we block every
        # byte-level token that encodes (part of) a Devanagari character (U+0900-U+097F = UTF-8 E0 A4/A5 xx)
        from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode
        dec = {v: k for k, v in bytes_to_unicode().items()}
        self.no_deva = []
        for tok_str, i in self.tok.get_vocab().items():
            if all(c in dec for c in tok_str):
                b = bytes(dec[c] for c in tok_str)
                if b'\xe0\xa4' in b or b'\xe0\xa5' in b or b.endswith(b'\xe0'):
                    self.no_deva.append(i)

    def run(self, prompts, max_tokens, sample, latin=False):
        """prompts: list of user messages -> list of replies (same order). latin: forbid Devanagari tokens."""
        import torch
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        out = [None] * len(prompts)
        opts = (dict(do_sample=True, temperature=0.8, top_p=0.95, top_k=20) if sample
                else dict(do_sample=False, temperature=None, top_p=None, top_k=None))
        if latin:
            opts['suppress_tokens'] = self.no_deva
        for b in range(0, len(order), self.batch):
            idx = order[b:b + self.batch]
            texts = [self.tok.apply_chat_template([{'role': 'user', 'content': prompts[i]}], tokenize=False,
                                                  add_generation_prompt=True) for i in idx]
            enc = self.tok(texts, return_tensors='pt', padding=True, add_special_tokens=False).to('cuda')
            with torch.inference_mode():
                ids = self.model.generate(**enc, max_new_tokens=max_tokens, pad_token_id=self.tok.pad_token_id, **opts)
            for i, row in zip(idx, ids[:, enc['input_ids'].shape[1]:]):
                out[i] = self.tok.decode(row, skip_special_tokens=True).strip()
        return out

    def close(self):
        import torch
        del self.model
        gc.collect()
        torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--gen', nargs='+', required=True, help='generation file stems, e.g. gluecos_mt_7b_xsir_cuda')
    p.add_argument('--methods', nargs='+', required=True, choices=['kgw', 'unigram', 'xsir', 'sirm'],
                   help='watermark of each --gen file, in the same order')
    p.add_argument('--model', default='Qwen/Qwen2.5-7B-Instruct', help='generator (detector tokenizer only)')
    p.add_argument('--translator', default='CohereLabs/aya-expanse-8b')
    p.add_argument('--tag', default='aya', help='inserted into output stems before _cuda')
    p.add_argument('--languages', nargs='+', default=DEFAULT_LANGUAGES, choices=list(CANDIDATES))
    p.add_argument('--attack-tokens', type=int, default=600, help='translator tokens (Aya: ~0.7 per Devanagari char)')
    p.add_argument('--back-tokens', type=int, default=1000)
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--limit', type=int, help='only the first N records per file (smoke test)')
    cli = p.parse_args()
    assert len(cli.gen) == len(cli.methods)
    import torch
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    stem = lambda g: (g[:-len('_cuda')] if g.endswith('_cuda') else g) + f'_{cli.tag}_cuda'

    recs = {g: [json.loads(line) for line in (ROOT/f'results/{g}.jsonl').read_text(encoding='utf-8').splitlines()
                if line.strip()][:cli.limit] for g in cli.gen}
    tr = Translator(cli.translator, cli.batch)

    # attack (sampled, one translation per watermarked text)
    t0 = time.time()
    jobs = [(r, cond, src, build, tgt in LATIN) for rs in recs.values() for r in rs
            for cond, src, tgt, build in ATTACKS[dataset(r)]]
    for latin in (False, True):
        sub = [j for j in jobs if j[4] == latin]
        if sub:
            outs = tr.run([build(r['texts'][src]) for r, _, src, build, _ in sub], cli.attack_tokens, True, latin)
            for (r, cond, _, _, _), text in zip(sub, outs):
                r['texts'][cond] = text
    print(f'attack: {len(jobs)} translations, {time.time() - t0:.0f}s', flush=True)

    # back-translation (greedy) of human and attacked texts; identical texts translated once
    items = {g: [] for g in cli.gen}
    for g, rs in recs.items():
        for r in rs:
            for cond, (text, _) in human_texts(r).items():
                items[g].append(dict(file=stem(g), index=r['index'], cond=cond, text=text))
            for cond, _, _, _ in ATTACKS[dataset(r)]:
                items[g].append(dict(file=stem(g), index=r['index'], cond=cond, text=r['texts'][cond]))
    texts = sorted({it['text'] for its in items.values() for it in its})
    for lang in cli.languages:
        t0 = time.time()
        out = dict(zip(texts, tr.run([BACK_PROMPT.format(CANDIDATES[lang], t) for t in texts], cli.back_tokens, False,
                                         lang in LATIN)))
        for its in items.values():
            for it in its:
                it.setdefault('back', {})[lang] = dict(text=out[it['text']])
        print(f'back-translation into {lang}: {len(texts)} texts, {time.time() - t0:.0f}s', flush=True)
    tr.close()

    # detection, one watermark at a time
    for g, method in zip(cli.gen, cli.methods):
        t0 = time.time()
        args = qw.build_parser().parse_args(['check', 'x', '--device', 'cuda', '--model', cli.model, '--offline']
                                            + method_args(method))
        tokenizer, _, watermark = qw.load_watermark(args)
        for r in recs[g]:
            for cond, _, _, _ in ATTACKS[dataset(r)]:
                r['det'][cond] = detect(tokenizer, watermark, r['texts'][cond])
            r.pop('seconds', None)
        for it in items[g]:
            for b in it['back'].values():
                b['det'] = detect(tokenizer, watermark, b['text'])
        with (ROOT/f'results/{stem(g)}.jsonl').open('w', encoding='utf-8') as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in recs[g])
        with (ROOT/f'results/steam_{stem(g)}.jsonl').open('w', encoding='utf-8') as f:
            f.writelines(json.dumps(it, ensure_ascii=False) + '\n' for it in items[g])
        print(f'{stem(g)} ({method}): detection {time.time() - t0:.0f}s', flush=True)
        del watermark
        gc.collect()


if __name__ == '__main__':
    main()
