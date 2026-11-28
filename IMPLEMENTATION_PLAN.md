# Bengali Dual-Model ASR
## Detailed Implementation Plan

**Version:** 0.1  
**Companion specification:** `ARCHITECTURE.md`  
**Target:** offline Linux CLI first; optional desktop review later

## 1. Baseline and project strategy

The current MVP consists of `setup.sh` and `inference.py`. It implements local model provisioning, shared VAD segmentation, sequential two-model decoding, text comparison, draft selection and four output files. Helper tests exist, but full setup, conversion, real ASR inference and accuracy have not been established in this environment. Do not rebuild the system from scratch. First make the two existing entry points reproducible, then refactor into modules and add evaluation and recovery.

The default target is CPU INT8 on a four-thread Intel i5 with 8–16 GB RAM. The exact dependency/model compatibility, hardware throughput and disk requirements must be measured. Prefer completing phases in order; advanced features should not delay a functioning baseline.

## 2. Milestones and dependencies

| Phase | Deliverable | Depends on | Priority |
|---|---|---|---|
| 0 | Baseline smoke test and issue register | Existing scripts | P0 |
| 1 | Reproducible local setup and pinned models | 0 | P0 |
| 2 | Validated shared audio chunking and ASR adapters | 1 | P0 |
| 3 | Reliable reconciliation, audit and exports | 2 | P0 |
| 4 | Bengali benchmark and model-selection evidence | 3 | P0 |
| 5 | Checkpointing, batch mode and resource optimization | 3, baseline from 4 | P1 |
| 6 | Correction workflow and optional desktop UI | 3, 5 | P1 |
| 7 | Selective adjudication experiments | 4, 6 | P2 |
| 8 | Packaging, documentation and release | 1–6; 7 optional | P1 |

## 3. Phase 0 — Verify the baseline

1. Place `setup.sh` and `inference.py` in the same project directory. Create a Git repository with a `.gitignore` for `.venv`, `models`, caches, temporary conversion directories and private audio/transcript outputs.
2. Run shell syntax checks and the existing dependency-free self-test. Record the OS, Python version, CPU flags, RAM and disk availability.
3. Execute setup on the actual Linux machine with internet access. Capture installation and converter failures, if any, without exposing credentials.
4. Use a short consented, manually transcribed Bengali clip containing clear speech and a pause. Confirm both model outputs are nonempty where speech is present, contain Bengali text and are written to the audit file. Listen to the corresponding source intervals.
5. Disconnect networking or run under an appropriate network-isolated test environment and repeat inference. Verify that the model loading and actual decoding work without a network.
6. Record actual output quality, runtime, peak memory, model disk size and open issues. In case of model conversion failure, investigate repository files, tokenizer/processor compatibility and supported dependency versions before substituting any model.

```bash
bash -n setup.sh
python3 inference.py --self-test
bash setup.sh
/usr/bin/time -v .venv/bin/python inference.py sample_bn.wav --threads 4 --beam 3
```

**Gate:** both models load and actually decode the same real Bengali audio offline; all exports are readable. If blocked, resolve the model provisioning issue before developing additional features. A different specialist checkpoint is an explicit model choice requiring a documented evaluation, not a silent fallback.

### Phase 0 baseline record

- Both entry points are present. `bash -n setup.sh` and the dependency-free self-test passed.
- The baseline ran on x86-64 Fedora Linux 46 Workstation Prerelease with an Intel Core i5-4570 (SSE4.1, SSE4.2, AVX, AVX2 and FMA), 15 GiB RAM and 211 GiB free workspace disk. The default Python is 3.15.2. Provisioning used the installed Python 3.12.16 via `PYTHON_BIN=python3.12 bash setup.sh`.
- Setup created the virtual environment, then stopped during CPU PyTorch installation. This runtime could not resolve PyPI, the PyTorch wheel index or Hugging Face. Dependency installation, model conversion and local model loading remain open.
- Git is now initialized. Ignore rules cover local provisioning artifacts, `samples/`, and private work under `private/`, `runs/`, or `transcripts/`.
- On retry, the package and model hosts still failed DNS resolution. The local Hugging Face cache had neither model and the workspace model directory was empty.
- FFmpeg decoded the audio from both local sample containers to mono 16 kHz. This verifies the input media independently of the application's PyAV path. Before scoring a smoke test, confirm permission to use the clip and verify that the reference matches the selected audio interval.
- This runtime denied `unshare --net`. Run the network-isolated smoke test in a runtime that permits network isolation, or disconnect the test machine after provisioning.
- After provisioning completed on the host, both models were present locally (464 MiB for Whisper Small and 743 MiB for BengaliAI Medium). The installed environment used Python 3.12.16, torch 2.15.0+cpu, faster-whisper 1.2.1, CTranslate2 4.9.1, Transformers 4.57.6, and PyAV 19.0.2.
- The first CLI smoke test exposed a decoder incompatibility. PyAV 19 removed the `metadata_errors` argument used by faster-whisper 1.2.1. Setup now constrains PyAV to versions below 19. The package index was unreachable from the session, so smoke tests used a temporary in-process shim that drops that argument.
- A user and network namespace (`unshare -Urn`) allowed offline testing. Both models processed the same shared speech chunk in a 24-second sample and wrote four exports in 19.31 seconds with a peak RSS of 2,011,944 KiB. Whisper Small returned only punctuation and the specialist returned Bengali text. Draft selection now falls back to the usable hypothesis, retains both raw hypotheses, and keeps the review flag.
- A second offline run on a 20-second dialogue excerpt produced two paired chunks in 59.93 seconds with a peak RSS of 1,844,800 KiB. The specialist produced Bengali text in both chunks. Whisper Small produced no Bengali characters in either chunk. Both chunks were flagged for review. Checks passed for JSON pairing, SRT cue count, CSV review IDs, and draft text.
- The direct CLI passed in a network namespace after applying the upstream PyAV compatibility change to the installed faster-whisper decoder in the local virtual environment. The package index was still unavailable for installing the PyAV version constrained by setup. A clean install and a quality check against a confirmed time-aligned reference remain open.
- On the full local sample, scoring against the 164-word reference in transcript order gave 95.7% WER for Whisper Small, 32.9% for BengaliAI Medium, and 41.5% for the general-preferred draft. BengaliAI Medium is now preferred by default. Its stored hypotheses recover the football and closing dialogue lines that the old selection garbled. Neither model transcribed the opening or closing song cues. Confirm their audio boundaries before attributing those omissions to VAD or decoding. The AAC and MP4 are versions of the same sample, so additional independent recordings with aligned references are needed for a cross-recording evaluation.

## 4. Phase 1 — Reproducible setup

- [ ] Add `pyproject.toml` and a tested dependency lock or platform-specific constraints. Capture the versions of Python, faster-whisper, CTranslate2, PyAV, Transformers and PyTorch used in the successful smoke test.
- [ ] Pin the upstream model IDs to tested immutable revisions and write a provisioning manifest with model revision, converter version, quantization and hashes of required artifacts.
- [ ] Validate the model licenses and document redistribution restrictions, if any.
- [ ] Add preflight checks for virtual environment support, architecture, free disk and required model artifacts. Provide actionable errors for older CPU incompatibilities.
- [ ] Make setup idempotent: skip completed provisioning with a matching manifest; stage incomplete conversions and safely resume or replace them. Avoid deleting user model directories without a clear migration policy.
- [ ] Add a local-only verification command that checks both manifests and loads each model sequentially. Run actual short Bengali inference in a separately marked integration test.
- [ ] Keep CPU-only provisioning as default. Consider a separate optional CUDA profile after CPU validation, with explicit compatible libraries and compute-type detection.

**Acceptance:** fresh setup succeeds on a documented Linux/Python combination; rerunning a completed setup does not repeat model conversion; missing/corrupt model artifacts are reported; offline inference requires no downloads. Lock and manifest reproduce the tested configuration.

## 5. Phase 2 — Audio, segmentation and model adapters

Refactor into `audio.py`, `segmentation.py`, `models.py` and an orchestration CLI without changing the existing command line. Define immutable chunk records with `chunk_id`, `start_sample`, `end_sample`, and source-time conversion. Define a hypothesis record that distinguishes recognized text, empty recognition and backend failure.

### Audio and VAD

- [ ] Validate mono 16 kHz decoding from WAV, MP3, M4A and an MP4 fixture when supported by the installed decoder.
- [ ] Test empty, silent, corrupt, very short, quiet and noisy recordings.
- [ ] Validate sorted, non-overlapping, in-bounds chunks with positive duration. Guard against anomalous VAD output and zero or invalid chunk sizes.
- [ ] Expose configurable max chunk duration, silence gap, padding and minimum speech duration while retaining existing defaults. Record them in run metadata.
- [ ] Add speech coverage and gap diagnostics. Offer an explicit VAD-disabled or fixed-window fallback for recordings with speech that VAD misses; distinguish its behavior in metadata.
- [ ] Experiment with silence-preferred splitting and optional context padding only after the baseline is benchmarked. If overlap is introduced, implement deterministic ownership of boundary tokens and test duplicates and omissions.

### ASR backend

- [ ] Introduce a backend interface for general and specialist models, and a fake backend for unit tests.
- [ ] Use explicit local paths, Bengali language and transcribe task. Keep model-internal VAD off when using shared segmentation.
- [ ] Load one model at a time, materialize lazy segment iterators while the model is alive and release resources safely.
- [ ] Validate one hypothesis per chunk per model; pair by chunk ID rather than silently truncating arrays with `zip`.
- [ ] Preserve original decoder diagnostics (including segment log probabilities where available); log errors separately from empty outputs.
- [ ] Check whether the specialist checkpoint actually supports the requested decoder options after conversion. Document any necessary per-model settings.

**Acceptance:** both adapters process identical source sample intervals; a missing hypothesis or decoder failure is never silently dropped; valid timestamps match the original audio; no-speech and malformed-input cases produce clear diagnostics. Unit tests run without model downloads.

## 6. Phase 3 — Comparison, decision policy and exports

1. Extract pure comparison functions from `inference.py`. Define comparison normalization separately from exported text. Retain combining marks and meaningful joiners; test Bengali punctuation, Unicode equivalence, Bengali numerals, code switching and non-Bengali words.
2. Preserve the symmetric character/word disagreement measures. Document the denominator and add tests for identical, substituted, inserted, deleted, reordered and empty strings. Evaluate grapheme-cluster distance as a separate future feature, not a change to historical scores.
3. Fix the normalized-empty fallback: if one hypothesis contains punctuation only, select the other nonempty normalized hypothesis. Keep both original texts in the audit.
4. Apply the four existing statuses; ensure every unresolved disagreement is marked. Add a distinct run/backend error state rather than treating failures as empty speech recognition.
5. Introduce a versioned JSON schema with input identity, model and config manifests, stable chunk IDs and explicit provisional/reviewed states. Keep backwards-compatible export fields or document migrations.
6. Generate UTF-8 TXT and JSON, UTF-8-BOM review CSV and valid SRT. Make exports atomic. Add an optional `--overwrite` policy or unique run directory to avoid destroying prior results. Address spreadsheet formula injection while preserving exact hypotheses in JSON.
7. Add tests for subtitle formatting across minute/hour boundaries, Unicode round-trips, row counts, sorted timestamps, and all review statuses. Treat draft subtitles as chunk-level, not word-level.

**Acceptance:** every planned chunk appears in the audit; both hypotheses are retained; punctuation-only differences can be accepted provisionally, while substantive differences and missing text are reviewable. Export tests pass and outputs cannot silently replace prior runs. A complete run can be reconstructed from its audit.

## 7. Phase 4 — Evaluation on real Bengali recordings

### Dataset design

Construct a small pilot first (for example, 30–60 minutes distributed across multiple speakers and conditions). Expand to several hours only after the pipeline is stable. These are proposed collection targets, not existing data. Include clear read speech, conversational Bengali, regional dialects relevant to the intended archive, literary recitation, background noise and code switching. Record rights, consent, dialect labels where appropriate, recording quality and source metadata. Keep speaker identities out of public evaluation artifacts unless authorized.

Have fluent Bengali annotators prepare reference transcripts with the audio. Define conventions for dialectal variants, fillers, repetitions, punctuation, numerals, code switching and inaudible passages. Double-annotate a subset and adjudicate differences. Partition development and held-out test data by speaker/recording to reduce leakage; use development data for all thresholds and weights.

### Evaluation matrix

| Run | Configuration | Purpose |
|---|---|---|
| A | General Whisper Small INT8 | Baseline |
| B | Bengali specialist INT8 | Specialist baseline |
| C | Dual pipeline, general preferred | Measure review flags and draft quality |
| D | Dual pipeline, specialist preferred | Compare default draft policy |
| E | Oracle best of two per chunk | Estimate upper bound of choosing existing hypotheses; uses reference only in evaluation |
| F | Reviewed transcript | Measure achievable post-review accuracy and effort |

Use `jiwer` or a validated equivalent for reference-based metrics. Ensure Bengali normalization is explicit and identical for reference and hypothesis. WER can exceed 100% when insertions are numerous; do not confuse it with bounded inter-model disagreement.

- WER and CER for each model and draft policy, with strict and normalized variants where meaningful.
- Error rate on agreed versus disputed chunks; flag precision and recall using reference-derived errors.
- Review burden: flagged chunks and flagged audio duration as fractions of the full recording.
- VAD speech coverage and errors caused by missing speech or boundaries. Report whole-recording accuracy so omitted VAD regions are not hidden by scoring only recognized chunks.
- Real-time factor (wall-clock processing time / source audio duration), model load time, peak RSS and disk usage.
- Per-genre/dialect breakdown with sample counts; uncertainty intervals or speaker-level resampling where data volume permits.

**Acceptance:** publish reproducible baseline results with configuration and dataset manifest. Choose the preferred model based on evidence, not parameter count. Set performance and review thresholds after observing the baseline; no arbitrary accuracy promise is justified before measurement.

## 8. Phase 5 — Long recordings, batch execution and recovery

Add a run store, initially SQLite or append-only structured checkpoints, with separate records for audio identity, chunks, per-model results, reconciliation decisions and export completion. Use transactions or atomic writes. Store a configuration fingerprint that incorporates input SHA-256, model revisions, chunk settings and decoding parameters.

- [ ] Add `--resume` that resumes only compatible missing work, and test recovery after interruption during either model pass.
- [ ] Add `--batch` or directory input; support deterministic ordering and per-file outputs; write a batch summary of successes/failures.
- [ ] Reduce peak memory by decoding long recordings into local disk-backed sample blocks or chunking with a stable source timebase. Benchmark correctness against the in-memory version.
- [ ] Keep model loading sequential. For batch processing, evaluate a model-first strategy across multiple files if disk-backed intermediate results are available.
- [ ] Measure beam sizes 1/3/5, CPU thread counts 2/4, VAD settings and decoding options on development data. Compare latency and error rates before changing defaults.
- [ ] Add progress events, elapsed timings and clear partial-run status. Do not promise precise completion estimates.

**Acceptance:** interrupted runs can resume with no duplicated or missing chunk results; changed input or settings invalidate incompatible checkpoints; failed files do not corrupt successful batch outputs; long-audio memory use is measured and bounded by the chosen design.

## 9. Phase 6 — Human correction workflow

Begin with a CLI correction import before investing in a GUI.

- [ ] Implement `review export` and `review import` (or equivalent subcommands) with stable chunk IDs and run fingerprints. Validate IDs, reject duplicates and distinguish a deliberately empty correction from an untouched field.
- [ ] Preserve immutable original hypotheses. Record corrections as events with origin, timestamp and optional reason. Generate `verified.txt` and `verified.srt` only when the review policy is satisfied; otherwise label outputs partial/provisional.
- [ ] Provide sampling of agreed chunks for quality assurance, since both models can make the same mistake.
- [ ] Add an optional local review application using PySide6 and a compatible local media player. Show timeline, source audio playback, both hypotheses, highlighted edits, current draft and editable correction field. Include keyboard shortcuts for replay, accept A, accept B, edit, skip, and mark inaudible.
- [ ] Preserve dialectal speech unless the reviewer explicitly requests a separate normalized reading version. Never overwrite verbatim text with translation or spelling modernization.

**Acceptance:** corrections round-trip without losing Unicode, timestamps, original alternatives or provenance; playback seeks to the intended source interval; review progress persists across application restarts; unreviewed text is distinguishable from verified text.

## 10. Phase 7 — Optional adjudication research

This is an experiment, not a prerequisite for an operational tool.

1. Build a licensed Bengali text corpus representative of the target genre and dialects. Remove benchmark transcripts from the training material and document provenance.
2. Train a lightweight word or subword n-gram LM using KenLM or an equivalent. Retain tokenization and model versions. Measure language-model perplexity on held-out text, but do not interpret it as ASR accuracy.
3. Start with ranking the two existing chunk hypotheses using calibrated per-model reliability, length-normalized contextual LM features and optional lexicon evidence. Raw log probabilities are not cross-model confidence scores. Use deterministic candidate selection and a calibrated abstention policy.
4. Add targeted re-decoding of disputed audio only if development results justify the cost. Keep any new candidate linked to acoustic decoding evidence. Test for hallucinated words, dialect erasure and context-induced substitutions.
5. Compare against the fixed preferred-model policy and review-only workflow on the same held-out evaluation set. Report accuracy, runtime, review workload and errors introduced by adjudication. Perform feature ablations and analyze errors separately by dialect/genre.
6. Enable automatic decisions only if evaluation shows a meaningful improvement without unacceptable increases in false acceptance; otherwise keep ranking suggestions for human review.

**Acceptance:** reproducible experimental results and explicit abstention; original hypotheses and scores remain in the audit. If the adjudicator fails to improve the baseline, leave it disabled.

## 11. Phase 8 — Release and maintenance

- [ ] Move modular code into `src/bengali_asr/` and retain the existing top-level scripts as wrappers. Add package metadata and a stable CLI entry point.
- [ ] Write a README covering installation, troubleshooting, offline operation, model licenses, output examples, review workflow and known limitations. Add the two architecture documents under `docs/`.
- [ ] Add CI for syntax, linting and fast unit tests using synthetic hypotheses. Keep heavyweight model/inference integration tests optional and locally runnable; do not require CI to download private recordings.
- [ ] Add a changelog, schema migration policy and reproducible benchmark command. Store no model weights or private recordings in Git.
- [ ] Tag an MVP release after phases 1–4 pass. Subsequent releases add resilience, review and optional adjudication. Test an installation from a clean environment before tagging each release.

## 12. Test and acceptance matrix

| Test area | Minimum coverage | Release condition |
|---|---|---|
| Provisioning | Clean setup, rerun, incomplete files, offline load | Reproducible; no hidden downloads |
| Decode | Multiple formats, corrupt file, silence, short clip | Explicit status and correct timebase |
| Segmentation | Boundary, merge, split, overlap, gap, no speech | In-bounds ordered shared chunks |
| ASR pairing | Fake backend, actual two-model smoke test, failed hypothesis | No lost or mismatched chunks |
| Bengali text | NFC, punctuation, combining marks, empty and mixed scripts | No unintended text corruption |
| Reconciliation | Agreement, disagreement, substitutions, insertions, deletion | Auditable statuses and alternatives |
| Export | Unicode, SRT timing, CSV, JSON schema, overwrite | Complete valid artifacts |
| Offline operation | Network-isolated real inference | Both models operate locally |
| Evaluation | Reference metrics, per-condition report, VAD coverage | Reproducible measured baseline |
| Recovery | Interrupt, resume, config mismatch, batch failure | No silent duplicates or data loss |
| Review | Correction import, replay, empty correction, state persistence | Original hypotheses retained |

## 13. Risk register

| Risk | Consequence | Mitigation |
|---|---|---|
| Specialist conversion or tokenizer incompatibility | Setup fails or decoding produces invalid output | Real smoke test; pin compatible revisions; inspect processor artifacts |
| Models agree on the same wrong text | False acceptance | Review sampled agreements; reference-based calibration |
| VAD misses quiet speech or poetry | Missing passages | Coverage diagnostics, fallback windowing, review |
| Long recordings exceed RAM | Crash or swapping | Disk-backed decoding, checkpoints, sequential loading |
| Hard chunk boundaries | Truncated words/context | Silence-aware boundaries; tested overlap policy |
| Domain/dialect mismatch | High error rate or standardization bias | Representative evaluation; preserve dialectal variants |
| Unpinned dependencies/models | Irreproducible results | Version lock and hashed manifests |
| LM prefers fluent but incorrect alternatives | Hallucination or meaning changes | Acoustic candidates only; abstention; human review |
| Transcript contains personal information | Privacy or licensing harm | Local processing; controlled storage; consent; no private data in Git |

## 14. Immediate next development tasks

**First:** execute Phase 0 on the actual Linux PC. The most important unresolved question is whether the chosen specialist model converts and recognizes real Bengali audio correctly in this runtime. Existing helper tests do not establish that.

**Then:** create the repository layout and provisioning manifest; modularize audio/chunking, ASR and reconciliation; fix the normalized-empty selection and pairing invariants; add integration fixtures; implement a reproducible Bengali benchmark before introducing KenLM, a GUI or a third model.

The deliverables of the first usable release are a tested one-time setup script, an offline inference CLI, paired model hypotheses, explicit review flags, valid exports, a reproducible evaluation report and documented limitations. A fully corrected transcript remains a human-reviewed artifact unless a later evaluation supports a carefully scoped alternative.
