#!/usr/bin/env python3
"""Benchmark local Bengali ASR models on identical speech chunks."""
import argparse
import json
import os
from pathlib import Path
import re
from time import perf_counter

from inference import (INDIC_FILES, MODELS, RATE, ROOT, WHISPER_FILES, distance,
                       model_is_available, normalize, recognize_indic, run_model, speech_chunks)

def read_reference(path):
    text = path.read_text(encoding='utf-8-sig')
    timing = r'^\s*(?:\d+[ \t]*\n[ \t]*)?\d+:\d{2}:\d{2}[,.]\d{3}\s*-->[^\n]*'
    text = re.sub(timing, '', text, flags=re.MULTILINE)
    return re.sub(r'^\s*\x60\x60\x60[^\n]*', '', text, flags=re.MULTILINE)


def score_text(text):
    return normalize(text.replace('♪', ' '))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('audio', type=Path)
    parser.add_argument('reference', type=Path, help='Plain text or SRT-style reference')
    parser.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS),
                        help='Choose a subset (default: all five models)')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--beam', type=int, default=3)
    parser.add_argument('--vad-threshold', type=float, default=.5)
    parser.add_argument('--output', type=Path,
                        help='Report path (default: <audio-stem>-benchmark.json beside the audio)')
    args = parser.parse_args()
    if args.threads < 1 or args.beam < 1 or not 0 < args.vad_threshold < 1:
        parser.error('invalid threshold, threads or beam')
    for path in (args.audio, args.reference):
        if not path.is_file():
            parser.error(f'Input file not found: {path}')
    if args.output is None:
        args.output = args.audio.with_name(f'{args.audio.stem}-benchmark.json')
    models = {name: ROOT / 'models' / MODELS[name] for name in args.models}
    for name, model in models.items():
        files = INDIC_FILES if name == 'indicconformer' else WHISPER_FILES
        if not model_is_available(model, files):
            parser.error(f'Missing files for {name} in {model}. Run bash setup.sh first.')

    reference = score_text(read_reference(args.reference))
    if not reference:
        parser.error('Reference is empty after normalization')
    reference_words = reference.split()
    reference_chars = reference.replace(' ', '')
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    from faster_whisper.audio import decode_audio

    audio = decode_audio(str(args.audio), sampling_rate=RATE)
    chunks = speech_chunks(audio, args.vad_threshold) if len(audio) else []
    if not chunks:
        parser.error('No speech chunks detected')
    args.device, args.compute_type, args.offline = 'cpu', 'int8', True

    results = []
    for name, model in models.items():
        print(f'Benchmarking {name}', flush=True)
        started = perf_counter()
        if name == 'indicconformer':
            hypotheses = recognize_indic(model, audio, chunks, args.threads)
        else:
            hypotheses = run_model(str(model), audio, chunks, args)
        elapsed = perf_counter() - started
        transcript = score_text(' '.join(item['text'] for item in hypotheses))
        results.append({
            'model': name, 'model_directory': str(model),
            'wer': distance(reference_words, transcript.split()) / len(reference_words),
            'cer': distance(reference_chars, transcript.replace(' ', '')) / len(reference_chars),
            'seconds': elapsed,
            'hypotheses': [item['text'] for item in hypotheses],
        })

    results.sort(key=lambda result: (result['wer'], result['cer']))
    report = {
        'audio': str(args.audio), 'reference': str(args.reference),
        'reference_words': len(reference_words), 'reference_characters': len(reference_chars),
        'audio_seconds': len(audio) / RATE,
        'vad_seconds': sum(end - start for start, end in chunks) / RATE,
        'chunks': [[start / RATE, end / RATE] for start, end in chunks],
        'threads': args.threads, 'whisper_beam': args.beam, 'vad_threshold': args.vad_threshold,
        'results': results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    for result in results:
        print(f"{result['model']:15} WER {result['wer']:6.1%}  CER {result['cer']:6.1%}  "
              f"{result['seconds']:7.1f} s")
    print(f'Report written to {args.output}')


if __name__ == '__main__':
    main()
