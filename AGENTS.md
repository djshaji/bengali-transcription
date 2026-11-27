# Repository Guidelines

## Project Structure

- [ARCHITECTURE.md](ARCHITECTURE.md) defines the offline Bengali dual-model speech recognition pipeline, shared segmentation, model interfaces, and export contracts.
- [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) defines milestones and acceptance criteria. Start with Phase 0, which verifies setup and offline inference on real Bengali audio.
- `samples/` contains `vid.mp4`, `vid.aac`, and timestamped Bengali subtitles in `vid.txt`. Confirm permission before redistributing these files.
- This checkout contains the design documents and samples. The planned layout places Python modules in `src/bengali_asr/` and tests in `tests/unit/`, `tests/integration/`, and `tests/fixtures/`.

## Build, Test, and Development Commands

The plan assumes two scripts that are currently absent from this checkout. Once they are added, use these commands from the repository root.

```bash
bash -n setup.sh
python3 inference.py --self-test
bash setup.sh
.venv/bin/python inference.py sample_bn.wav --threads 4 --beam 3
```

The first two commands check shell syntax and run the dependency-free self-test. Setup provisions the CPU environment and downloads model weights. The final command runs both models locally on a short Bengali recording.

## Coding Style and Naming

Use four spaces for Python indentation and `snake_case` for functions, variables, and modules. Keep `inference.py` as the CLI entry point when moving logic into the package. Preserve a shared chunk plan across both models and keep timestamps and raw hypotheses available for audit.

## Testing Guidelines

Use fake model adapters for unit tests of chunk pairing, Bengali normalization, and draft selection. Keep real model checks in integration tests. For the offline smoke test, isolate networking, decode a short consented Bengali recording with both models, and verify the audit output and subtitle timings. Follow the acceptance matrix in the implementation plan. This checkout has no configured test runner or numeric coverage threshold.

## Commits and Pull Requests

Git history is unavailable in this checkout. Use concise, imperative commit subjects. In pull requests, describe the affected milestone, link related issues where applicable, and report the checks you ran. Keep generated model weights, virtual environments, and private recordings or transcripts out of commits.
