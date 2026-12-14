"""Translation attack and STEAM back-translation with NLLB-200 instead of the generating Qwen model.

Reuses the watermarked outputs and human texts of existing FLORES generation files (nothing is regenerated):
  attack    every wm_src->tgt translation is redone with the attacker model (default NLLB-200 distilled 1.3B)
  defender  every attacked and human text is back-translated into the pool (en, es, hi-deva, tr) with the
            defender model (default NLLB-200 distilled 600M, the local translator of Mohamed & Gubri 2025, App. C.5)
  detect    each method's watermark scores the new texts on CUDA (KGW green lists are device-specific)
Attacker and defender are different models, as with Google Translate vs NLLB in the paper.
NLLB is sentence-level, so texts are split into sentences (., !, ?, Hindi danda) within paragraphs, translated
in length-sorted batches with beam search, and rejoined. NLLB cannot write romanized Hinglish, so the pool drops
it. A text already in the target language is used as its own back-translation.

Writes, per generation file results/<stem>.jsonl (stem like flores_mono_7b_xsir_cuda):
  results/<stem with _nllb before _cuda>.jsonl        same records, attack texts and det replaced
  results/steam_<that stem>.jsonl                     STEAM records in steam.py format
Translations are cached per sentence in results/nllb_cache/, so reruns and the four methods share work.
"""
import argparse
import gc
import json
from pathlib import Path
import re
import time

from gluecos_mt import ROOT, method_args, detect, qw
from langcheck import human_texts

CODES = {'en': 'eng_Latn', 'es': 'spa_Latn', 'hi': 'hin_Deva', 'hi-deva': 'hin_Deva', 'tr': 'tur_Latn'}
ATTACKS = [('es', 'en'), ('hi', 'en'), ('en', 'es'), ('en', 'hi')]
POOL = ['en', 'es', 'hi-deva', 'tr']
SENT = re.compile(r'(?<=[.!?।])\s+')


def split(text):
    """Paragraphs -> sentences; returns (sentences, layout) where layout rebuilds the text."""
    sents, layout = [], []
    for para in text.split('\n'):
        parts = [s for s in SENT.split(para.strip()) if s.strip()]
        layout.append(len(parts))
        sents += parts
    return sents, layout


def join(outs, layout):
    paras, i = [], 0
    for n in layout:
        paras.append(' '.join(outs[i:i + n]))
        i += n
    return '\n'.join(paras)


class Translator:
    def __init__(self, name, device, beams, batch):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.name, self.device, self.beams, self.batch = name, device, beams, batch
        self.tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(name, local_files_only=True, torch_dtype=torch.float16
                                                           ).to(device).eval()
        self.cache_path = ROOT/'results/nllb_cache'/(name.split('/')[-1] + '.jsonl')
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache = {}
        if self.cache_path.exists():
            for line in self.cache_path.read_text(encoding='utf-8').splitlines():
                c = json.loads(line)
                self.cache[(c['src'], c['tgt'], c['in'])] = c['out']

    def sentences(self, sents, src, tgt):
        import torch
        todo = sorted({s for s in sents if (src, tgt, s) not in self.cache}, key=len)
        self.tok.src_lang = CODES[src]
        bos = self.tok.convert_tokens_to_ids(CODES[tgt])
        new = []
        for i in range(0, len(todo), self.batch):
            chunk = todo[i:i + self.batch]
            enc = self.tok(chunk, return_tensors='pt', padding=True, truncation=True, max_length=400).to(self.device)
            with torch.inference_mode():
                out = self.model.generate(**enc, forced_bos_token_id=bos, num_beams=self.beams,
                                          max_new_tokens=int(enc['input_ids'].shape[1] * 2 + 20))
            for s, o in zip(chunk, self.tok.batch_decode(out, skip_special_tokens=True)):
                self.cache[(src, tgt, s)] = o
                new.append(dict(src=src, tgt=tgt, **{'in': s, 'out': o}))
        if new:
            with self.cache_path.open('a', encoding='utf-8') as f:
                f.writelines(json.dumps(c, ensure_ascii=False) + '\n' for c in new)
        return len(todo)

    def docs(self, texts, src, tgt):
        """Translate whole texts (list) from src to tgt; returns {text: translation}."""
        if CODES[src] == CODES[tgt]:
            return {t: t for t in texts}
        parts = {t: split(t) for t in set(texts)}
        t0 = time.time()
        n = self.sentences([s for sents, _ in parts.values() for s in sents], src, tgt)
        print(f'  {self.name.split("/")[-1]} {src}->{tgt}: {len(parts)} texts, {n} new sentences, '
              f'{time.time() - t0:.0f}s', flush=True)
        return {t: join([self.cache[(src, tgt, s)] for s in sents], layout) for t, (sents, layout) in parts.items()}

    def close(self):
        import torch
        del self.model
        gc.collect()
        torch.cuda.empty_cache()


def nllb_stem(stem):
    return stem[:-len('_cuda')] + '_nllb_cuda' if stem.endswith('_cuda') else stem + '_nllb'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--gen', nargs='+', required=True, help='generation file stems, e.g. flores_mono_7b_cuda')
    p.add_argument('--methods', nargs='+', required=True, choices=['kgw', 'unigram', 'xsir', 'sirm'],
                   help='watermark of each --gen file, in the same order')
    p.add_argument('--model', default='Qwen/Qwen2.5-7B-Instruct', help='generator (detector tokenizer only)')
    p.add_argument('--attacker', default='facebook/nllb-200-distilled-1.3B')
    p.add_argument('--defender', default='facebook/nllb-200-distilled-600M')
    p.add_argument('--beams', type=int, default=4)
    p.add_argument('--batch', type=int, default=64, help='sentences per batch')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--limit', type=int, help='only the first N records per file (smoke test)')
    cli = p.parse_args()
    assert len(cli.gen) == len(cli.methods)

    recs = {g: [json.loads(line) for line in (ROOT/f'results/{g}.jsonl').read_text(encoding='utf-8').splitlines()
                if line.strip()][:cli.limit] for g in cli.gen}
    for g, rs in recs.items():
        assert all(r.get('dataset') == 'flores' for r in rs), f'{g}: only FLORES files are supported'

    # attack
    tr = Translator(cli.attacker, cli.device, cli.beams, cli.batch)
    for src, tgt in ATTACKS:
        out = tr.docs([r['texts'][f'wm_{src}'] for rs in recs.values() for r in rs], src, tgt)
        for rs in recs.values():
            for r in rs:
                r['texts'][f'wm_{src}->{tgt}'] = out[r['texts'][f'wm_{src}']]
    tr.close()

    # defender back-translation: human texts (shared by all files) and attacked texts
    items = {g: [] for g in cli.gen}
    for g, rs in recs.items():
        for r in rs:
            for cond, (text, lang) in human_texts(r).items():
                items[g].append(dict(file=nllb_stem(g), index=r['index'], cond=cond, text=text, lang=lang))
            for src, tgt in ATTACKS:
                cond = f'wm_{src}->{tgt}'
                items[g].append(dict(file=nllb_stem(g), index=r['index'], cond=cond, text=r['texts'][cond], lang=tgt))
    tr = Translator(cli.defender, cli.device, cli.beams, cli.batch)
    for lang in sorted({it['lang'] for its in items.values() for it in its}):
        texts = [it['text'] for its in items.values() for it in its if it['lang'] == lang]
        for tgt in POOL:
            out = tr.docs(texts, lang, tgt)
            for its in items.values():
                for it in its:
                    if it['lang'] == lang:
                        it.setdefault('back', {})[tgt] = dict(text=out[it['text']])
    tr.close()

    # detection, one watermark at a time
    for g, method in zip(cli.gen, cli.methods):
        t0 = time.time()
        args = qw.build_parser().parse_args(['check', 'x', '--device', cli.device, '--model', cli.model, '--offline']
                                            + method_args(method))
        tokenizer, _, watermark = qw.load_watermark(args)
        for r in recs[g]:
            for src, tgt in ATTACKS:
                cond = f'wm_{src}->{tgt}'
                r['det'][cond] = detect(tokenizer, watermark, r['texts'][cond])
            r.pop('seconds', None)
        for it in items[g]:
            for b in it['back'].values():
                b['det'] = detect(tokenizer, watermark, b['text'])
        stem = nllb_stem(g)
        with (ROOT/f'results/{stem}.jsonl').open('w', encoding='utf-8') as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in recs[g])
        with (ROOT/f'results/steam_{stem}.jsonl').open('w', encoding='utf-8') as f:
            f.writelines(json.dumps({k: v for k, v in it.items() if k != 'lang'}, ensure_ascii=False) + '\n'
                         for it in items[g])
        print(f'{stem} ({method}): detection {time.time() - t0:.0f}s', flush=True)
        del watermark
        gc.collect()


if __name__ == '__main__':
    main()
