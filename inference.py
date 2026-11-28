#!/usr/bin/env python3
"""Offline Bengali ASR with local model selection and timestamped exports."""
import argparse
import csv
import gc
import json
import os
import unicodedata
from pathlib import Path
from difflib import SequenceMatcher

RATE = 16000
ROOT = Path(__file__).resolve().parent
DEFAULT_PREFERRED_MODEL = 'specialist'
MODELS = {
    'small': 'whisper-small',
    'medium': 'bengali-medium-ct2',
    'mozilla': 'mozilla-whisper-large-v3-bn',
    'turbo': 'whisper-large-v3-turbo',
    'indicconformer': 'indicconformer-bn',
}
INDIC_FILES = ('indicconformer-bn.int8.onnx', 'indicconformer-tokens.txt')
WHISPER_FILES = ('model.bin', 'config.json', 'tokenizer.json')


def normalize(text):
    # Preserve Bengali vowel signs and other combining marks; ignore punctuation.
    text = unicodedata.normalize('NFC', text)
    return ' '.join(''.join(' ' if unicodedata.category(c).startswith('P') else c
                           for c in text if c not in '\u200b\ufeff').split())


def distance(a, b):
    if len(a) < len(b):
        a, b = b, a
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        nxt = [i]
        for j, y in enumerate(b, 1):
            nxt.append(min(nxt[-1] + 1, row[j] + 1, row[j-1] + (x != y)))
        row = nxt
    return row[-1]


def compare(a, b, preferred=DEFAULT_PREFERRED_MODEL):
    x, y = normalize(a['text']), normalize(b['text'])
    char_a, char_b = x.replace(' ', ''), y.replace(' ', '')
    disagreement = distance(char_a, char_b) / max(len(char_a), len(char_b), 1)
    word_disagreement = distance(x.split(), y.split()) / max(len(x.split()), len(y.split()), 1)
    if preferred == 'general':
        chosen = a['text'] if x else b['text'] if y else ''
    else:
        chosen = b['text'] if y else a['text'] if x else ''
    if not x and not y:
        status = 'both_empty_review'
    elif not x or not y:
        status = 'one_empty_review'
    elif x == y:
        status = 'agree_provisional'
    else:
        status = 'disagree_review'
    edits = []
    wa, wb = x.split(), y.split()
    for op, i, j, k, l in SequenceMatcher(None, wa, wb, autojunk=False).get_opcodes():
        if op != 'equal':
            edits.append({'operation': op, 'general': ' '.join(wa[i:j]),
                          'specialist': ' '.join(wb[k:l])})
    return {'general': a, 'specialist': b, 'draft': chosen, 'status': status,
            'character_disagreement': round(disagreement, 4),
            'word_disagreement': round(word_disagreement, 4), 'edits': edits}


def merge_chunks(chunks, max_seconds=25, max_gap_seconds=1.0):
    merged = []
    for c in chunks:
        start, end = int(c['start']), int(c['end'])
        if end <= start:
            continue
        if (merged and start - merged[-1][1] <= max_gap_seconds * RATE
                and end - merged[-1][0] <= max_seconds * RATE):
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    limit = int(max_seconds * RATE)
    return [(a, min(a + limit, end)) for start, end in merged for a in range(start, end, limit)]


def speech_chunks(audio, threshold):
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    vad = VadOptions(threshold=threshold, min_speech_duration_ms=0,
                     min_silence_duration_ms=650, speech_pad_ms=250, max_speech_duration_s=24)
    return merge_chunks(get_speech_timestamps(audio, vad_options=vad, sampling_rate=RATE))


def run_model(model_id, audio, chunks, args):
    from faster_whisper import WhisperModel
    model = WhisperModel(model_id, device=args.device, compute_type=args.compute_type,
                         cpu_threads=args.threads, local_files_only=args.offline)
    results = []
    try:
        for i, (start, end) in enumerate(chunks, 1):
            segments, _ = model.transcribe(audio[start:end], language='bn', task='transcribe',
                beam_size=args.beam, vad_filter=False, without_timestamps=True,
                condition_on_previous_text=False, temperature=0.0)
            segments = list(segments)
            scores = [float(s.avg_logprob) for s in segments]
            results.append({'text': unicodedata.normalize('NFC', ' '.join(s.text.strip() for s in segments).strip()),
                            'mean_segment_logprob': sum(scores)/len(scores) if scores else None})
            print(f'{model_id}: {i}/{len(chunks)}', flush=True)
    finally:
        del model
        gc.collect()
    return results


def recognize_indic(model, audio, chunks, threads):
    import sherpa_onnx

    recognizer = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
        model=str(model / INDIC_FILES[0]), tokens=str(model / INDIC_FILES[1]),
        num_threads=threads, decoding_method='greedy_search',
    )
    results = []
    for start, end in chunks:
        stream = recognizer.create_stream()
        stream.accept_waveform(RATE, audio[start:end])
        recognizer.decode_stream(stream)
        results.append({'text': stream.result.text})
    return results


def model_is_available(path, files):
    return all((path / name).is_file() and (path / name).stat().st_size > 0
               for name in files)


def select_model(parser, requested):
    available = {}
    for name, directory in MODELS.items():
        path = ROOT / 'models' / directory
        files = INDIC_FILES if name == 'indicconformer' else WHISPER_FILES
        if model_is_available(path, files):
            available[name] = path
    if requested:
        if requested not in available:
            parser.error(f'Missing or incomplete local model: {requested}. Run bash setup.sh.')
        return requested, available[requested]
    if not available:
        parser.error('No complete local models found. Run bash setup.sh.')
    print('Downloaded models:')
    options = {str(number): name for number, name in enumerate(available, 1)}
    for number, name in options.items():
        print(f'  {number}. {name} ({available[name].name})')
    while True:
        try:
            choice = input('Choose a model by number or name: ').strip().lower()
        except EOFError:
            parser.error('No model selected. Use --model for unattended runs or --dual for comparison.')
        except KeyboardInterrupt:
            parser.exit(130, '\nModel selection cancelled.\n')
        name = options.get(choice, choice)
        if name in available:
            return name, available[name]
        print('Choose one of the downloaded models listed above.')


def srt_time(seconds):
    ms = round(seconds * 1000)
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f'{h:02}:{m:02}:{s:02},{ms:03}'


def export(out, rows, meta):
    out.mkdir(parents=True, exist_ok=True)
    (out/'audit.json').write_text(json.dumps({'metadata': meta, 'segments': rows}, ensure_ascii=False, indent=2), encoding='utf-8')
    def draft_line(r):
        return (r['draft'] or '[NO TRANSCRIPT]') + (' [REVIEW]' if r['status'] not in ('agree_provisional', 'single_model') else '')
    (out/'draft.txt').write_text('\n'.join(draft_line(r) for r in rows), encoding='utf-8')
    (out/'draft.srt').write_text('\n'.join(f"{i}\n{srt_time(r['start'])} --> {srt_time(r['end'])}\n{draft_line(r)}\n" for i,r in enumerate(rows,1)), encoding='utf-8')
    fields = ['id','start','end','status','character_disagreement','word_disagreement','general','specialist','draft','corrected_text']
    with (out/'review.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            if r['status'] in ('agree_provisional', 'single_model'):
                continue
            flat = {k: r[k] for k in fields if k in r}
            flat.update(general=r.get('general', {}).get('text', ''),
                        specialist=r.get('specialist', {}).get('text', ''), corrected_text='')
            writer.writerow(flat)


def self_test():
    import tempfile
    def obj(s): return {'text': s, 'mean_segment_logprob': None}
    assert compare(obj('আমি বাড়ি যাব।'), obj('আমি বাড়ি যাব'))['status'] == 'agree_provisional'
    r = compare(obj('সে যাবে'), obj('সে আসবে'))
    assert r['status'] == 'disagree_review' and r['character_disagreement'] > 0 and r['edits']
    assert r['draft'] == 'সে আসবে'
    assert compare(obj('সে যাবে'), obj('সে আসবে'), 'general')['draft'] == 'সে যাবে'
    assert compare(obj(''), obj('আমি'))['draft'] == 'আমি'
    assert compare(obj('।'), obj('আমি'))['draft'] == 'আমি'
    assert compare(obj('আমি'), obj('।'), 'specialist')['draft'] == 'আমি'
    assert compare(obj('।'), obj(','))['draft'] == ''
    assert compare(obj(''), obj(''))['status'] == 'both_empty_review'
    assert merge_chunks([{'start': 0, 'end': 26 * RATE}]) == [(0, 25 * RATE), (25 * RATE, 26 * RATE)]
    assert distance('abc', 'axc') == 1
    assert srt_time(3661.125) == '01:01:01,125'
    assert merge_chunks([{'start':0,'end':RATE},{'start':2*RATE,'end':3*RATE}]) == [(0,3*RATE)]
    with tempfile.TemporaryDirectory() as d:
        export(Path(d), [dict(r,id=1,start=0,end=2)], {})
        assert '[REVIEW]' in (Path(d)/'draft.txt').read_text()
        assert json.loads((Path(d)/'audit.json').read_text())['segments'][0]['id'] == 1
    print('Self-tests passed (comparison, timestamps, chunk merging, exports).')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('audio', nargs='?')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--model', choices=MODELS, help='Use one downloaded model without prompting')
    mode.add_argument('--dual', action='store_true', help='Compare the general and specialist models')
    p.add_argument('--specialist', type=Path, help='Local BengaliAI CTranslate2 model directory')
    p.add_argument('--general', type=Path, help='Local general CTranslate2 model directory')
    p.add_argument('--output', type=Path)
    p.add_argument('--prefer', choices=['general', 'specialist'],
                   help='Preferred draft model when both hypotheses are usable (default: specialist)')
    p.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    p.add_argument('--compute-type', default='int8')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--beam', type=int, default=3)
    p.add_argument('--vad-threshold', type=float, default=.5)
    p.add_argument('--offline', action='store_true', default=True, help='Offline inference (always enabled)')
    p.add_argument('--self-test', action='store_true')
    args = p.parse_args()
    if args.self_test:
        self_test(); return
    if not args.audio:
        p.error('audio is required unless --self-test is used')
    if not 0 < args.vad_threshold < 1 or args.threads < 1 or args.beam < 1:
        p.error('invalid threshold, threads or beam')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    source = Path(args.audio).expanduser()
    if not source.is_file():
        p.error(f'Input file not found: {source}')
    dual = args.dual or any((args.general, args.specialist, args.prefer))
    if dual and args.model:
        p.error('--model cannot be combined with --general, --specialist or --prefer')
    if dual:
        for key, name in (('general', 'small'), ('specialist', 'medium')):
            path = getattr(args, key) or ROOT / 'models' / MODELS[name]
            path = path.expanduser().resolve()
            if not model_is_available(path, WHISPER_FILES):
                p.error(f'Missing or incomplete local model: {path}. Run bash setup.sh first.')
            setattr(args, key, str(path))
        args.prefer = args.prefer or DEFAULT_PREFERRED_MODEL
    else:
        model_name, model_path = select_model(p, args.model)
        if model_name == 'indicconformer' and args.device != 'cpu':
            p.error('The installed IndicConformer model runs on CPU. Use --device cpu.')
    from faster_whisper.audio import decode_audio

    audio = decode_audio(str(source), sampling_rate=RATE)
    if not len(audio):
        p.error('empty audio')
    chunks = speech_chunks(audio, args.vad_threshold)
    if not chunks:
        p.error('VAD found no speech; try lowering --vad-threshold and inspect the audio')
    meta = {'source': str(source), 'duration_seconds': len(audio) / RATE,
            'vad_threshold': args.vad_threshold, 'speech_chunk_count': len(chunks),
            'timestamps': 'shared chunk boundaries, not word-level'}
    if dual:
        print(f'{len(chunks)} shared speech chunks; processing models sequentially.', flush=True)
        general = run_model(args.general, audio, chunks, args)
        specialist = run_model(args.specialist, audio, chunks, args)
        rows = [compare(a, b, args.prefer) for a, b in zip(general, specialist)]
        meta.update(general_model=args.general, specialist_model=args.specialist,
                    preferred_draft_model=args.prefer, compute_type=args.compute_type,
                    beam_size=args.beam,
                    note='Disagreement is not measured error rate; agreement is not verified accuracy.')
        suffix = '_dual_asr'
    else:
        print(f'{len(chunks)} speech chunks; running {model_name}.', flush=True)
        if model_name == 'indicconformer':
            try:
                hypotheses = recognize_indic(model_path, audio, chunks, args.threads)
            except ModuleNotFoundError as error:
                if error.name != 'sherpa_onnx':
                    raise
                p.error('IndicConformer requires sherpa-onnx. Run bash setup.sh --benchmark-models.')
        else:
            hypotheses = run_model(str(model_path), audio, chunks, args)
            meta.update(compute_type=args.compute_type, beam_size=args.beam)
        rows = [dict(hypothesis=h, draft=h['text'],
                     status='single_model' if normalize(h['text']) else 'empty_review')
                for h in hypotheses]
        meta.update(model=model_name, model_directory=str(model_path))
        suffix = f'_{model_name}_asr'
    for index, (row, (start, end)) in enumerate(zip(rows, chunks), 1):
        row.update(id=index, start=round(start / RATE, 3), end=round(end / RATE, 3))
    out = args.output or source.with_name(source.stem + suffix)
    export(out, rows, meta)
    flagged = sum(row['status'].endswith('_review') for row in rows)
    print(f'Wrote {out}; {flagged} of {len(rows)} chunks flagged for review.')


if __name__ == '__main__':
    main()
