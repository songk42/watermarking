"""Generate KGW-watermarked Qwen text or detect KGW in text."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('generate', 'check'):
        command = commands.add_parser(name)
        command.add_argument('text', nargs='?', help='Prompt or text; otherwise read stdin')
        command.add_argument('--file', type=Path, help='Read UTF-8 input from a file')
        command.add_argument('--model', default='Qwen/Qwen2.5-1.5B-Instruct')
        command.add_argument('--revision', default='main')
        command.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
        command.add_argument('--offline', action='store_true', help='Use cached model files only')
        command.add_argument('--algorithm', default='KGW', help='MarkLLM algorithm name (KGW, Unigram, XSIR, ...)')
        command.add_argument('--config', type=Path, help='Algorithm config (default: configs/<algorithm>.json)')
        command.add_argument('--markllm', type=Path, default=Path(sys.prefix)/'share/markllm')
    generate = commands.choices['generate']
    generate.add_argument('--seed', type=int, default=42)
    generate.add_argument('--min-tokens', type=int, default=180)
    generate.add_argument('--max-tokens', type=int, default=220)
    generate.add_argument('--output', type=Path, help='Also save the response to this file')
    return parser


def read_input(args):
    if args.text is not None and args.file is not None:
        raise ValueError('Use either text or --file, not both')
    text = args.file.read_text(encoding='utf-8') if args.file else args.text
    if text is None:
        if sys.stdin.isatty():
            raise ValueError('Provide text, --file, or piped stdin')
        text = sys.stdin.read()
    if not text.strip():
        raise ValueError('Input must not be empty')
    return text


def load_watermark(args):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    if not (args.markllm/'watermark/auto_watermark.py').is_file():
        raise ValueError('MarkLLM library missing from this Python environment; see README installation instructions')
    sys.path.insert(0, str(args.markllm.resolve()))
    from watermark.auto_watermark import AutoWatermark
    from utils.transformers_config import TransformersConfig
    options = dict(revision=args.revision, local_files_only=args.offline)
    tokenizer = AutoTokenizer.from_pretrained(args.model, **options)
    config = AutoConfig.from_pretrained(args.model, **options)
    model = None
    if args.command == 'generate':
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.float32 if args.device == 'cpu' else torch.float16,
            **options).to(args.device).eval()
    adapter = TransformersConfig(model, tokenizer, vocab_size=config.vocab_size, device=args.device)
    config = args.config or ROOT/f'configs/{args.algorithm.lower()}.json'
    watermark = AutoWatermark.load(args.algorithm, algorithm_config=str(config), transformers_config=adapter)
    return tokenizer, model, watermark


def generate(args, text, tokenizer, model, watermark):
    import torch
    from transformers import LogitsProcessorList
    torch.manual_seed(args.seed)
    if args.device == 'cuda':
        torch.cuda.manual_seed_all(args.seed)
    prompt = tokenizer.apply_chat_template(
        [{'role': 'user', 'content': text}], tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors='pt').to(args.device)
    with torch.inference_mode():
        ids = model.generate(
            **inputs, min_new_tokens=args.min_tokens, max_new_tokens=args.max_tokens,
            do_sample=True, temperature=0.8, top_p=0.95, top_k=20,
            pad_token_id=tokenizer.eos_token_id,
            logits_processor=LogitsProcessorList([watermark.logits_processor]))
    # Detect only response text, never the input prompt or generation metadata.
    return tokenizer.decode(ids[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()


def main():
    parser = build_parser()
    args = parser.parse_args()
    try:
        text = read_input(args)
        if args.command == 'generate' and not (0 <= args.min_tokens <= args.max_tokens and args.max_tokens > 0):
            raise ValueError('Require 0 <= min-tokens <= max-tokens and max-tokens > 0')
        tokenizer, model, watermark = load_watermark(args)
        if args.command == 'generate':
            response = generate(args, text, tokenizer, model, watermark)
            if args.output:
                args.output.write_text(response+'\n', encoding='utf-8')
            print(response)
        else:
            tokens = tokenizer.encode(text, add_special_tokens=False)
            if len(tokens) <= getattr(watermark.config, 'prefix_length', 0):
                raise ValueError('Text is too short for the configured KGW detector')
            result = watermark.detect_watermark(text, return_dict=True)
            print(json.dumps(dict(is_watermarked=bool(result['is_watermarked']),
                                  z_score=float(result['score']), threshold=watermark.config.z_threshold,
                                  token_count=len(tokens)), indent=2))
    except (ValueError, OSError, ImportError) as error:
        parser.exit(1, f'Error: {error}\n')


if __name__ == '__main__':
    main()
