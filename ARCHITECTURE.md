# Bengali Dual-Model Speech Recognition
## Software Architecture Specification

**Version:** 0.1 — MVP architecture and target design  
**Platform:** Linux, Python 3.10+, CPU-first  
**Existing entry points:** `setup.sh`, `inference.py`  
**Primary output:** Bengali-script transcripts, timestamped subtitles and auditable alternatives

## 1. Purpose and scope

Build an offline-capable Bengali automatic speech recognition (ASR) system that independently decodes the same audio with a general multilingual model and a Bengali-specialized model. The system exposes disagreement, preserves the original hypotheses and produces a provisional transcript for correction. Its intended applications include interviews, lectures, oral histories, literary recitations and regional-language archives.

The system must not equate agreement with accuracy or automatically treat a larger model as authoritative. A shared Whisper ancestry also means the models can make correlated errors. The system is a review aid, not a guarantee of faithful transcription.

### Requirements

- Accept common local audio/video formats supported by PyAV.
- Generate Bengali Unicode text, preserve meaningful dialectal forms and retain the original model output.
- Use identical source-audio intervals for both models.
- Run offline after successful installation and model provisioning.
- Target an older four-core Intel i5 with 8–16 GB RAM; load one ASR model at a time.
- Preserve timestamps, disagreement metrics, model provenance and correction history.
- Provide understandable failures for missing models, unsupported audio and no detected speech.

### Out of scope for the MVP

Real-time streaming, speaker identification, translation, automatic linguistic rewriting, word-level forced alignment, training new ASR models, graphical interfaces and cloud services. These are optional later extensions.

## 2. Architecture at a glance

```mermaid
flowchart TD
    S[setup.sh: install dependencies and provision models] --> M[(Local model directories)]
    I[Audio or video file] --> D[PyAV decode: mono 16 kHz]
    D --> V[Silero VAD]
    V --> C[Shared chunk boundaries]
    M --> A[Whisper Small multilingual]
    M --> B[BengaliAI regional Whisper Medium]
    C --> A
    C --> B
    A --> H[Paired hypotheses by chunk ID]
    B --> H
    H --> N[Comparison-only normalization]
    N --> R[Disagreement detection and draft policy]
    R --> E[TXT / SRT / CSV / JSON]
    R -. future .-> J[Selective contextual adjudication]
    E -. future .-> U[Human review and correction]
    J -. future .-> U
    U -. future .-> F[Verified transcript and evaluation corpus]
```

The branches represent independent recognition, not concurrent execution. The MVP completes the general model pass, releases the model, and then loads the specialist model. Both passes use the same ordered chunk list and the same decoded waveform.

## 3. Components and responsibilities

| Component | Technology | Responsibility | Status |
|---|---|---|---|
| Provisioner | Bash, venv, pip, Hugging Face, CTranslate2 converter | Install and provision local models | Implemented; full setup unverified |
| Decoder | faster-whisper / PyAV | Decode source into mono 16 kHz waveform | Implemented; real input unverified |
| Segmenter | Silero VAD via faster-whisper | Detect speech; merge and split shared intervals | Implemented; helper tested |
| ASR adapter | faster-whisper / CTranslate2 | Run each model sequentially | Implemented; real inference unverified |
| Normalizer | Python unicodedata | NFC and comparison-only punctuation/space normalization | Implemented; basic tests |
| Reconciler | Levenshtein, difflib | Pair hypotheses, flag differences, select provisional text | Implemented; basic tests |
| Exporter | Python csv/json/pathlib | UTF-8 TXT, SRT, review CSV and audit JSON | Implemented; basic tests |
| Run store | SQLite or per-chunk checkpoint files | Recovery, durable results and review state | Planned |
| Adjudicator | Optional KenLM, lexicon, calibrated model reliability | Rank disputed readings | Planned |
| Review UI | Optional PySide6 | Replay chunks, select or edit text, track corrections | Planned |

## 4. Model strategy

| Property | General model | Specialist model |
|---|---|---|
| Model | Whisper Small multilingual | BengaliAI Tugstugi Regional Whisper Medium |
| Approximate parameters | 244M | 769M |
| Local directory | `models/whisper-small/` | `models/bengali-medium-ct2/` |
| Runtime | CTranslate2 / faster-whisper | CTranslate2 / faster-whisper |
| Default inference | CPU, INT8 | CPU, INT8 |
| Language and task | `bn`, transcribe | `bn`, transcribe |
| Role | Baseline and default provisional draft | Independent Bengali-specialized hypothesis |

Model references: `https://huggingface.co/Systran/faster-whisper-small`, `https://huggingface.co/bengaliAI/tugstugi_bengaliai-regional-asr_whisper-medium`, `https://github.com/SYSTRAN/faster-whisper`.

The specialist is provisioned by converting the source Transformers checkpoint to CTranslate2 with INT8 quantization. Model loading, tokenizer compatibility, language/task tokens, actual Bengali decoding, license terms and performance on the intended dialects must be checked before calling this production-ready. The current scripts use the named repositories without revision pins; a later provisioning manifest must record immutable revisions and hashes.

## 5. Provisioning and operational interface

```bash
bash setup.sh
.venv/bin/python inference.py --self-test
.venv/bin/python inference.py recording.mp3 --threads 4 --beam 3 --compute-type int8
.venv/bin/python inference.py recording.mp3 --prefer specialist --output transcripts/
```

`setup.sh` installs CPU-only PyTorch, faster-whisper and Transformers, provisions both models, checks local loading and invokes the inference self-test. It avoids repeating a completed specialist conversion. Inference sets offline environment variables, checks local model directories and uses no remote ASR endpoint. PyAV handles decoding, so system FFmpeg is not required by the current inference implementation. The current offline flag is effectively always enabled.

Setup requires internet and substantial disk space for downloaded and converted weights and caches. An initial planning allowance of 15 GB free disk and 8–16 GB RAM is reasonable, not a measured minimum. The setup is CPU-focused; the inference CUDA option is not validated by the CPU setup.

## 6. Audio preprocessing and shared segmentation

The decoder loads the complete waveform into memory as mono samples at 16,000 Hz. The MVP does not perform noise reduction, source separation or speaker diarization.

| Parameter | Current default |
|---|---:|
| Sample rate | 16,000 Hz |
| VAD threshold | 0.5 (CLI configurable) |
| Minimum silence | 650 ms |
| Speech padding | 250 ms |
| VAD max speech duration | 24 s |
| Merge gap limit | 1.0 s |
| Final chunk duration limit | 25 s |

Speech intervals are represented by integer sample offsets `(start, end)` with an exclusive end. Convert to source seconds as `sample_offset / 16000`. Merge nearby intervals only within the duration bound; split intervals longer than the limit. Each model receives the same waveform slice for the corresponding chunk.

**Invariants:** intervals are ordered, positive-length, in bounds and paired exactly once across models. Validate those properties explicitly before production use; the current helper assumes ordered VAD output and the final pairing uses `zip` without a length assertion. Speech omitted by VAD is not represented as an empty ASR hypothesis. A later coverage report must distinguish unprocessed gaps from silence and potential missed speech.

Hard splitting at 25 seconds may cut words and lose context. The target design should prefer nearby silence boundaries and optionally use context padding with deterministic overlap reconciliation. Do not remove content using fuzzy matching without tracking which tokens were discarded.

## 7. Recognition and hypothesis contract

Current defaults: beam size 3, temperature 0, `condition_on_previous_text=False`, `vad_filter=False` for each shared chunk and `without_timestamps=True`. Disabling per-model VAD prevents differing source intervals. Disabling previous-text conditioning reduces cross-chunk error propagation, but may harm discourse continuity. Timestamps in the current output refer to chunk boundaries, not individual utterances or words.

Each model returns the concatenated segment text and mean segment log probability. The latter is diagnostic only: it is an unweighted mean across decoder segments, not a calibrated probability of correctness and not directly comparable between checkpoints.

Target adapter interface:

```python
class ASRBackend(Protocol):
    def transcribe(self, audio, chunk, config) -> Hypothesis: ...
```

Keep heavyweight imports in adapter/provisioning code so unit tests can run without weights or a GPU. Raise a structured failure on decode errors; do not silently substitute an empty hypothesis for a crashed model.

## 8. Comparison and draft selection

Apply NFC normalization, map Unicode punctuation to spaces, remove zero-width space and BOM, and collapse whitespace for comparison. Preserve Bengali vowel signs, combining characters, joiners and meaningful script distinctions. The recognizer text itself is stored after NFC normalization and trimming; future raw diagnostic output may retain exact decoder segments.

Define symmetric disagreement for non-space code-point strings and whitespace-delimited tokens:

```text
D_char = edit_distance(characters_A, characters_B) / max(len(A), len(B), 1)
D_word = edit_distance(tokens_A, tokens_B) / max(len(tokens_A), len(tokens_B), 1)
```

Both scores lie in [0, 1]. They are not CER or WER against a reference. Code-point distance can count Bengali combining marks separately; grapheme-cluster comparison is a potential later metric. `SequenceMatcher` provides readable word-level edit spans, not necessarily a minimum-edit alignment.

| Condition | Status | Draft policy |
|---|---|---|
| Both normalized texts nonempty and equal | `agree_provisional` | Use configured preferred model |
| Both nonempty and different | `disagree_review` | Use preferred model, mark for review |
| One normalized text empty | `one_empty_review` | Prefer usable text, mark for review |
| Both normalized texts empty | `both_empty_review` | Flag missing transcript |

MVP caveat: the draft fallback currently checks raw whitespace emptiness rather than normalized emptiness; punctuation-only hypotheses can consequently be selected. Fix this and test the edge case. The MVP does not splice words from the two outputs or automatically adjudicate disagreements.

## 9. Data contracts and outputs

### Existing audit format (illustrative)

```json
{
  "metadata": {
    "source": "recording.mp3",
    "duration_seconds": 63.4,
    "timestamps": "shared chunk boundaries, not word-level"
  },
  "segments": [
    {
      "id": 1,
      "start": 0.5,
      "end": 4.2,
      "general": {"text": "আমি বাড়ি যাব।", "mean_segment_logprob": -0.4},
      "specialist": {"text": "আমি বাড়ি যাব।", "mean_segment_logprob": -0.3},
      "draft": "আমি বাড়ি যাব।",
      "status": "agree_provisional",
      "character_disagreement": 0.0,
      "word_disagreement": 0.0,
      "edits": []
    }
  ]
}
```

| Artifact | Intended use |
|---|---|
| `draft.txt` | Readable provisional text; `[REVIEW]` markers |
| `draft.srt` | Chunk-level subtitles with original source times |
| `review.csv` | Only flagged chunks, alternatives and empty `corrected_text` field |
| `audit.json` | Complete paired hypotheses, metrics, edits and run configuration |

CSV is UTF-8 with BOM for spreadsheet compatibility. JSON and text are UTF-8. The current CSV correction column is not consumed by any import mechanism. No file is a verified transcript merely because it was exported successfully.

Target versioned schema adds `schema_version`, `run_id`, input SHA-256, source audio metadata, model revisions and runtime versions, `start_sample`, `end_sample`, individual hypothesis state, per-chunk latency, normalization version and explicit review status. Preserve raw hypotheses separately from corrected text. A correction event includes chunk ID, replacement text, origin, timestamp and optional note.

## 10. Target repository structure

```text
bengali-asr/
  setup.sh                  # stable one-time provisioning entry point
  inference.py              # stable CLI wrapper
  pyproject.toml            # planned
  requirements.lock        # planned
  src/bengali_asr/
    audio.py                # decoding / timebase
    segmentation.py         # VAD and chunk contracts
    models.py               # model adapter and provenance
    reconciliation.py       # normalization, metrics, draft policy
    storage.py              # run state and checkpointing
    export.py               # artifact generation
    review.py               # correction import/export
    evaluation.py           # reference metrics
    cli.py                  # arguments and orchestration
  tests/
    unit/
    integration/
    fixtures/
  docs/
    ARCHITECTURE.md
    IMPLEMENTATION_PLAN.md
  models/                   # generated; ignored by Git
  .venv/                    # generated; ignored by Git
  runs/                     # user data; ignored by Git
```

Only the two top-level scripts currently exist as the operational implementation; the package layout is proposed and should be introduced incrementally. Preserve command-line compatibility.

## 11. Resilience, resource management and privacy

- Use sequential ASR passes; measure peak RSS, CPU time and real-time factor on the actual i5. INT8 reduces weight memory but does not guarantee speed or a particular RAM limit.
- The MVP holds the whole waveform and all hypotheses in memory. Future chunked decoding and disk checkpoints should bound memory and allow resumption of long recordings. A checkpoint is reusable only when input hash, chunk plan, model identity and decoding settings match.
- Use a staging directory and atomic replacement for model provisioning and completed exports; retain partial-run state separately. Never label a partial run complete. Report model-specific failures and allow controlled retry.
- Protect recordings and transcripts as local personal data. Avoid logging full transcript content by default; avoid telemetry or network access in inference; use consented audio and respect dataset/model licensing.
- Escape or otherwise safely handle spreadsheet formula prefixes in user-controlled CSV text when opened in spreadsheet software. Preserve the unmodified string in JSON.

## 12. Future contextual adjudication

Use a deterministic, conservative candidate-ranking stage only for disputed chunks. Candidate text can come from the two original hypotheses or a targeted re-decode; it must remain traceable to audio-derived evidence. A Bengali n-gram model such as KenLM may score contextual plausibility. A dictionary or named-entity lexicon may supply features, not authoritative substitutions. Do not convert dialect or poetry to standard Bengali merely because standard forms are more frequent.

If calibrated reference data exists, estimate model reliability by recording type and dialect; combine reliability with length-normalized LM evidence and ASR diagnostics. Tune weights and abstention thresholds on a development split and evaluate once on a held-out test split. Do not compare raw log probabilities as interchangeable confidence scores. Keep a human review route for unsupported or closely ranked candidates. Record every adjudication decision and candidate score.

Optional later enhancements: speaker diarization (anonymous speaker labels), word-level alignment with Bengali-capable models, playback-based review, search indexing and batch transcription. These are separate modules, not mandatory runtime dependencies.

## 13. Validation and quality targets

Use consented human-transcribed Bengali recordings with dialect, noise, genre and speaker variation. Report WER/CER for each model and the final policy, disagreement precision/recall against reference-derived errors, error rates among agreed chunks, speech coverage, review burden, runtime and peak memory. Specify normalization rules and report both strict and normalized metrics where useful.

No numerical ASR accuracy, processing speed or memory guarantee is established. The first release gate is successful model conversion and real end-to-end Bengali decoding, followed by reproducible evaluation and user correction. See `IMPLEMENTATION_PLAN.md` for phase-by-phase acceptance criteria.
