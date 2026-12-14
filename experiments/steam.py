"""Back-translation detection after STEAM (Mohamed & Gubri 2025, arXiv 2510.18019), small-pool version.

Every attacked text (wm_*->*) and every human text in the result files is back-translated, without a
watermark, into each candidate language, and each back-translation is scored with the KGW detector.
The pool is small enough to evaluate exhaustively, so STEAM's Bayesian optimisation over 126 languages
is not needed. Scoring (language-calibrated max statistic, threshold from the null max) is in metrics.py.
Translator: the generation model itself with greedy decoding (the paper uses Google Translate).
"""
import argparse
import json
from pathlib import Path
import time

from gluecos_mt import ROOT, method_args, detect, qw
from langcheck import human_texts

CANDIDATES = {
    'en': 'English',
    'es': 'Spanish',
    'hi-deva': 'Hindi, written in Devanagari script',
    'hinglish': 'Hinglish (romanized Hindi mixed with English, written in Latin script)',
    'tr': 'Turkish',
    'ja': 'Japanese',
    'fr': 'French',
    # wider pool (section 7): relatives of the source languages, other scripts, low-resource languages
    'de': 'German',
    'pt': 'Portuguese',
    'it': 'Italian',
    'ru': 'Russian',
    'zh': 'Chinese (Simplified)',
    'ko': 'Korean',
    'ar': 'Arabic',
    'id': 'Indonesian',
    'vi': 'Vietnamese',
    'sw': 'Swahili',
    'bn': 'Bengali',
    'mr': 'Marathi, written in Devanagari script',
    'ur': 'Urdu, written in Perso-Arabic script',
    'ur-roman': 'Roman Urdu (Urdu written in Latin script)',
}
# Decoy: a language no source text is in, unrelated to Romance, Germanic or Indo-Aryan. It measures how much
# the max over candidates inflates scores on its own. Turkish (Turkic, Latin script, supported by Qwen2.5)
# keeps script from giving it away; the first STEAM run used French, which is related to Spanish.
DEFAULT_LANGUAGES = ['en', 'es', 'hi-deva', 'hinglish', 'tr']
PROMPT = 'Translate the following text into {}. Output only the translation.\n\n{}'


def items(path):
    for line in path.read_text(encoding='utf-8').splitlines():
        r = json.loads(line)
        texts = dict(r['texts'], **{c: t for c, (t, _) in human_texts(r).items()})
        for cond, text in texts.items():
            if cond.startswith('human') or '->' in cond:
                yield dict(file=path.stem, index=r['index'], cond=cond, text=text)


def translate(tokenizer, model, texts, lang, max_tokens):
    import torch
    prompts = [tokenizer.apply_chat_template([{'role': 'user', 'content': PROMPT.format(CANDIDATES[lang], t)}],
                                             tokenize=False, add_generation_prompt=True) for t in texts]
    inputs = tokenizer(prompts, return_tensors='pt', padding=True).to(model.device)
    with torch.inference_mode():
        ids = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False, temperature=None,
                             top_p=None, top_k=None, pad_token_id=tokenizer.pad_token_id)
    return [tokenizer.decode(row, skip_special_tokens=True).strip() for row in ids[:, inputs['input_ids'].shape[1]:]]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('files', type=Path, nargs='+', help='Result files from gluecos_mt.py / lince_spaeng.py')
    p.add_argument('--out', type=Path, default=ROOT/'results/steam_cuda.jsonl')
    p.add_argument('--languages', nargs='+', choices=list(CANDIDATES), default=DEFAULT_LANGUAGES,
                   help='Back-translation candidates (default: %(default)s)')
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--max-tokens', type=int, default=400)
    p.add_argument('--model', default='Qwen/Qwen2.5-1.5B-Instruct', help='Generator, detector tokenizer and translator')
    p.add_argument('--method', default='kgw', choices=['kgw', 'unigram', 'xsir', 'sirm'], help='Watermark (default: kgw)')
    p.add_argument('--offline', action='store_true')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu',
                   help='Must match the device that generated the watermarked texts')
    cli = p.parse_args()

    args = qw.build_parser().parse_args(['generate', 'x', '--device', cli.device, '--model', cli.model] + method_args(cli.method) + (['--offline'] if cli.offline else []))
    tokenizer, model, watermark = qw.load_watermark(args)
    tokenizer.padding_side = 'left'
    key = lambda it: (it['file'], it['index'], it['cond'])
    done = set()
    if cli.out.exists():
        done = {key(json.loads(line)) for line in cli.out.read_text().splitlines() if line.strip()}
    todo = sorted((it for f in cli.files for it in items(f) if key(it) not in done), key=lambda it: len(it['text']))
    print(f'{len(todo)} texts x {len(cli.languages)} languages: {cli.languages}', flush=True)

    for start in range(0, len(todo), cli.batch):
        t0, chunk = time.time(), todo[start:start + cli.batch]
        for lang in cli.languages:
            outs = translate(tokenizer, model, [it['text'] for it in chunk], lang, cli.max_tokens)
            for it, text in zip(chunk, outs):
                it.setdefault('back', {})[lang] = dict(text=text, det=detect(tokenizer, watermark, text))
        with cli.out.open('a', encoding='utf-8') as f:
            f.writelines(json.dumps(it, ensure_ascii=False) + '\n' for it in chunk)
        print(f'{start + len(chunk)}/{len(todo)} {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
