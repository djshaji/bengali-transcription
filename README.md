# bengali-transcription

## Transcribe audio

Run `.venv/bin/python inference.py samples/vid.mp4` and choose a downloaded model by number or name. Pass `--model medium` to skip the prompt or `--dual` to compare Whisper Small and BengaliAI Whisper Medium. Single-model runs save the transcript, subtitles, and audit files in a folder named for the recording and model.

## Compare local models

Default setup installs all five CPU models. Run the benchmark to compare all five on the same recording and reference.

```bash
bash setup.sh
.venv/bin/python benchmark.py samples/vid.mp4 samples/vid-reference.txt
```

Setup downloads Whisper Small, BengaliAI Whisper Medium, Whisper Large v3 Turbo, and the Bengali INT8 CTC export of IndicConformer for sherpa-onnx. It also downloads the Mozilla Bengali Whisper Large v3 checkpoint (6.18 GB before conversion) and converts it to CTranslate2 INT8. Provisioning requires network access. Use `bash setup.sh --base-only` to install the two models used by `inference.py`, or `bash setup.sh --benchmark-models` to add the three benchmark models to an existing base installation.

The benchmark uses one shared VAD chunk plan and ranks the models by word error rate, then character error rate. It saves the report beside the audio as `<audio-stem>-benchmark.json`, with elapsed time per model including loading, chunk timestamps, and hypotheses. Use `--output` to choose another report path, or `--models medium mozilla` to benchmark a subset. Use a reference for the exact recording. Full-transcript scores include words missed by shared speech detection, so inspect the saved chunk boundaries when investigating omissions.
