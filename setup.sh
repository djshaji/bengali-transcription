#!/usr/bin/env bash
# One-time setup for the local Bengali dual-ASR pipeline (Linux, CPU).
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VENV="$ROOT/.venv"
MODELS="$ROOT/models"
PYTHON_BIN="${PYTHON_BIN:-python3}"
SPECIALIST_REPO='bengaliAI/tugstugi_bengaliai-regional-asr_whisper-medium'

command -v "$PYTHON_BIN" >/dev/null || { echo 'Python 3.10+ is required.' >&2; exit 1; }
"$PYTHON_BIN" -c 'import sys; assert sys.version_info >= (3,10), "Python 3.10+ is required"'
if [[ ! -x "$VENV/bin/python" ]]; then
    "$PYTHON_BIN" -m venv "$VENV" || { echo 'Install python3-venv (Debian/Ubuntu), then retry.' >&2; exit 1; }
fi
PY="$VENV/bin/python"
mkdir -p "$MODELS"

echo 'Installing dependencies (CPU-only PyTorch)...'
"$PY" -m pip install --upgrade pip
"$PY" -m pip install 'torch>=2.6,<3' --index-url https://download.pytorch.org/whl/cpu
"$PY" -m pip install 'faster-whisper>=1.2.0,<2' 'transformers>=4.48,<5' 'safetensors>=0.4' 

# PyAV, installed by faster-whisper, handles decoding without a system ffmpeg binary.
# Download the already-converted multilingual Whisper Small model.
echo 'Downloading Whisper Small...'
"$PY" - "$MODELS/whisper-small" <<'PY'
import sys
from faster_whisper.utils import download_model
download_model('small', output_dir=sys.argv[1])
PY

# Avoid repeating the expensive conversion on a successful rerun.
DEST="$MODELS/bengali-medium-ct2"
if [[ ! -s "$DEST/model.bin" || ! -s "$DEST/tokenizer.json" || ! -s "$DEST/config.json" || ! -s "$DEST/preprocessor_config.json" ]]; then
    echo 'Downloading and converting BengaliAI Medium to INT8...'
    TMP="$MODELS/.bengali-medium-converting"
    # Converter refuses existing directories unless --force is supplied.
    "$VENV/bin/ct2-transformers-converter" \
      --model "$SPECIALIST_REPO" \
      --output_dir "$TMP" \
      --copy_files tokenizer.json preprocessor_config.json \
      --quantization int8 --force
    # Only replace an existing incomplete model after conversion succeeds.
    for f in model.bin tokenizer.json config.json preprocessor_config.json; do
        [[ -s "$TMP/$f" ]] || { echo "Conversion missing $f" >&2; exit 1; }
    done
    if [[ -e "$DEST" ]]; then
        mv -- "$DEST" "$(mktemp -d "$MODELS/.incomplete-XXXXXX")/model"
    fi
    mv -- "$TMP" "$DEST"
else
    echo 'BengaliAI model already converted.'
fi

echo 'Checking local model loading...'
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$PY" - "$MODELS" <<'PY'
import gc
import sys
from pathlib import Path
from faster_whisper import WhisperModel
root = Path(sys.argv[1])
for name in ('whisper-small', 'bengali-medium-ct2'):
    path = root / name
    for file in ('model.bin', 'config.json', 'tokenizer.json'):
        if not (path / file).is_file():
            raise RuntimeError(f'Missing local model file: {path / file}')
    model = WhisperModel(str(path), device='cpu', compute_type='int8', cpu_threads=4, local_files_only=True)
    del model
    gc.collect()
    print(f'Loaded {name} successfully')
PY

if [[ -f "$ROOT/inference.py" ]]; then
    "$PY" "$ROOT/inference.py" --self-test
fi
printf '\nSetup complete. Run:\n  %q %q /path/to/recording.mp3\n' "$PY" "$ROOT/inference.py"
