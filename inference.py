#!/usr/bin/env python3
"""Offline-capable dual Bengali ASR, with shared VAD chunks and audit exports."""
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


def compare(a, b, preferred='general'):
    x, y = normalize(a['text']), normalize(b['text'])
    char_a, char_b = x.replace(' ', ''), y.replace(' ', '')
    disagreement = distance(char_a, char_b) / max(len(char_a), len(char_b), 1)
    word_disagreement = distance(x.split(), y.split()) / max(len(x.split()), len(y.split()), 1)
    chosen = a['text'] if preferred == 'general' else b['text']
    if not chosen.strip():
        chosen = b['text'] if preferred == 'general' else a['text']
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
        return (r['draft'] or '[NO TRANSCRIPT]') + (' [REVIEW]' if r['status'] != 'agree_provisional' else '')
    (out/'draft.txt').write_text('\n'.join(draft_line(r) for r in rows), encoding='utf-8')
    (out/'draft.srt').write_text('\n'.join(f"{i}\n{srt_time(r['start'])} --> {srt_time(r['end'])}\n{draft_line(r)}\n" for i,r in enumerate(rows,1)), encoding='utf-8')
    fields = ['id','start','end','status','character_disagreement','word_disagreement','general','specialist','draft','corrected_text']
    with (out/'review.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            if r['status'] == 'agree_provisional':
                continue
            flat = {k: r[k] for k in fields if k in r}
            flat.update(general=r['general']['text'], specialist=r['specialist']['text'], corrected_text='')
            writer.writerow(flat)


def self_test():
    import tempfile
    def obj(s): return {'text': s, 'mean_segment_logprob': None}
    assert compare(obj('আমি বাড়ি যাব।'), obj('আমি বাড়ি যাব'))['status'] == 'agree_provisional'
    r = compare(obj('সে যাবে'), obj('সে আসবে'))
    assert r['status'] == 'disagree_review' and r['character_disagreement'] > 0 and r['edits']
    assert compare(obj(''), obj('আমি'))['draft'] == 'আমি'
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
    p.add_argument('--specialist', type=Path, default=ROOT / 'models/bengali-medium-ct2', help='Local BengaliAI CTranslate2 model directory')
    p.add_argument('--general', type=Path, default=ROOT / 'models/whisper-small', help='Local general CTranslate2 model directory')
    p.add_argument('--output', type=Path)
    p.add_argument('--prefer', choices=['general','specialist'], default='general')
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
    for key in ('general', 'specialist'):
        path = getattr(args, key).expanduser().resolve()
        if not all((path / name).is_file() for name in ('model.bin', 'config.json', 'tokenizer.json')):
            p.error(f'Missing or incomplete local model: {path}. Run bash setup.sh first.')
        setattr(args, key, str(path))
    from faster_whisper.audio import decode_audio
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    source = Path(args.audio).expanduser()
    if not source.is_file():
        p.error(f'Input file not found: {source}')
    audio = decode_audio(str(source), sampling_rate=RATE)
    if not len(audio):
        p.error('empty audio')
    vad = VadOptions(threshold=args.vad_threshold, min_speech_duration_ms=0,
                     min_silence_duration_ms=650, speech_pad_ms=250, max_speech_duration_s=24)
    chunks = merge_chunks(get_speech_timestamps(audio, vad_options=vad, sampling_rate=RATE))
    if not chunks:
        p.error('VAD found no speech; try lowering --vad-threshold and inspect the audio')
    print(f'{len(chunks)} shared speech chunks; processing models sequentially.', flush=True)
    a = run_model(args.general, audio, chunks, args)
    b = run_model(args.specialist, audio, chunks, args)
    rows = [dict(compare(x,y,args.prefer), id=i, start=round(s/RATE,3), end=round(e/RATE,3))
            for i,((s,e),x,y) in enumerate(zip(chunks,a,b),1)]
    meta = {'source':str(source),'duration_seconds':len(audio)/RATE,'general_model':args.general,
            'specialist_model':args.specialist,'preferred_draft_model':args.prefer,
            'compute_type':args.compute_type,'beam_size':args.beam,'vad_threshold':args.vad_threshold,
            'speech_chunk_count':len(chunks),'timestamps':'shared chunk boundaries, not word-level',
            'note':'Disagreement is not measured error rate; agreement is not verified accuracy.'}
    out = args.output or source.with_name(source.stem+'_dual_asr')
    export(out, rows, meta)
    print(f'Wrote {out}; {sum(r["status"] != "agree_provisional" for r in rows)} of {len(rows)} chunks flagged for review.')


if __name__ == '__main__':
    main()
