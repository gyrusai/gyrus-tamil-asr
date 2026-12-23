# Gyrus Tamil speech-to-text

A guide to using the Gyrus AI Tamil speech recognition models. The models are hosted on Hugging Face and are built on
[OpenAI Whisper](https://github.com/openai/whisper), with added Tamil tokens and Tamil fine-tuning.

| Model | Choose it for | Base model | Parameters | Download (greedy / best) | License |
|---|---|---|---|---|---|
| [**gyrus-tamil-large**](https://huggingface.co/GyrusAI/gyrus-tamil-large) | Highest accuracy | [whisper-large-v3](https://huggingface.co/openai/whisper-large-v3) | 1.55 B | 6.2 GB / 9.2 GB | Apache-2.0 |
| [**gyrus-tamil-large-turbo**](https://huggingface.co/GyrusAI/gyrus-tamil-large-turbo) | Highest speed, especially in `best` mode | [whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) | 0.81 B | 3.3 GB / 6.3 GB | MIT |
| [**gyrus-tamil-medium**](https://huggingface.co/GyrusAI/gyrus-tamil-medium) | Better accuracy than turbo, fast in greedy mode | [whisper-medium](https://huggingface.co/openai/whisper-medium) | 0.76 B | 3.1 GB / 6.1 GB | Apache-2.0 |

> **Do not use `pipeline()` or `model.generate()` from transformers with these models.** The added Tamil token ids lie above Whisper's
> timestamp ids, so the standard decoding cuts the text. Use `transcribe.py` from this repository, or the `infer.py` in each model repository.

## Install

```bash
git clone https://github.com/GyrusAI/gyrus-tamil-asr.git
cd gyrus-tamil-asr
pip install -r requirements.txt
```

- **transformers 5.0 or newer is required.** Version 4.x cannot load the tokenizer.
- **ffmpeg** is recommended (`sudo apt install ffmpeg`). Without it, use wav or flac files.
- **For `--mode best`**, also install KenLM, which needs a C++ compiler:

```bash
pip install https://github.com/kpu/kenlm/archive/master.zip
```

## Transcribe

The model is downloaded into `models/` the first time you use it.

```bash
python transcribe.py audio.wav                                  # gyrus-tamil-large
python transcribe.py audio.wav --model large-turbo              # or: medium
python transcribe.py audio.wav --mode best                      # most accurate decoding
python transcribe.py meeting.m4a --timestamps                   # start and end time for each piece
python transcribe.py recordings/ --out_dir transcripts          # every audio file in a folder
```

| Option | Meaning | Default |
|---|---|---|
| `--model` | `large`, `large-turbo` or `medium` | `large` |
| `--mode` | `greedy` (fast) or `best` (most accurate) | `greedy` |
| `--batch_size` | pieces decoded together; lower it if the GPU runs out of memory (`best` uses at most 6) | 8 |
| `--timestamps` | show start and end time for each piece of up to 30 s | off |
| `--out_dir` | also write `<name>.txt`, plus `<name>.tsv` with `--timestamps` | none |
| `--device` | `cuda` or `cpu` | `cuda` if available |
| `--models_dir` | where downloaded models are stored | `models` |

## Use from Python

Each model repository is self-contained: `infer.py` sits next to the weights. Download one and import it.

```bash
hf download GyrusAI/gyrus-tamil-large --local-dir models/gyrus-tamil-large
```

```python
import sys
sys.path.insert(0, "models/gyrus-tamil-large")
from infer import Transcriber

t = Transcriber(mode="greedy")                   # or mode="best"
print(t.transcribe("audio.wav"))

for seg in t.transcribe("long.mp3", return_segments=True):
    print(seg["start"], seg["end"], seg["text"])
```

`transcribe()` also accepts a mono 16 kHz float32 NumPy array instead of a file path.

## Which decoding mode?

- **greedy** picks the most likely token at each step. It is the fastest and needs no extra packages.
- **best** runs a beam search with 8 beams, guided by a Tamil token-level language model, and re-ranks the results with a word-level one. It
  lowers the error rate in most cases, but is slower.

## Results

Word error rate / character error rate in %, with Gyrus Tamil text normalisation. Lower is better.

| Model | Mode | FLEURS Tamil | Common Voice Tamil | Speed (× real time, FLEURS / Common Voice) |
|---|---|---|---|---|
| Whisper large-v3 (original) | greedy | 44.27 / 10.56 | 49.72 / 11.26 | 13.4× / 11.1× |
| gyrus-tamil-large | greedy | 16.07 / 3.34 | 23.50 / 3.95 | 33.4× / 19.4× |
| **gyrus-tamil-large** | **best** | **15.32 / 3.17** | **22.89 / 3.79** | 7.3× / 5.5× |
| gyrus-tamil-large-turbo | greedy | 18.37 / 4.27 | 26.52 / 4.69 | **59.3×** / 27.7× |
| gyrus-tamil-large-turbo | best | 17.04 / 4.11 | 25.12 / 4.33 | 28.4× / 18.0× |
| gyrus-tamil-medium | greedy | 17.83 / 4.33 | 24.34 / 4.00 | 55.5× / **33.3×** |
| gyrus-tamil-medium | best | 16.36 / 3.66 | 24.34 / 4.10 | 10.7× / 9.0× |

Measured on 582 FLEURS and 500 Common Voice test clips, in FP32 on one RTX 3090. `infer.py` uses bf16 on GPU, which is about 2× faster.
Each model page also has results scored with Whisper's own text normaliser, which are not comparable with this table.

## Good to know

- Audio longer than 30 s is split at quiet points, transcribed in batches and joined.
- There is no voice-activity detection, so long music or silence can produce spurious text.
- The models are made for Tamil, including common English words used in Tamil speech. They are not meant for English-only audio.

## Troubleshooting

| Problem | Fix |
|---|---|
| `'list' object has no attribute 'keys'`, or `preprocessor_config.json` not found | `pip install -U "transformers>=5.0"` |
| Text is cut short | You are using `pipeline()` or `generate()`; use `transcribe.py` or `infer.py` |
| `--mode best needs the kenlm module` | Install KenLM as shown under [Install](#install) |
| GPU out of memory | Lower `--batch_size`, use `--mode greedy`, or choose a smaller model |

## Credits and licenses

These models are built on **Whisper** by OpenAI ([code](https://github.com/openai/whisper), [paper](https://arxiv.org/abs/2212.04356)).
Gyrus AI added the Tamil tokens, the fine-tuning, the language models and the decoding code. This is not an OpenAI release and is not
endorsed by OpenAI. The language models use [KenLM](https://github.com/kpu/kenlm).

Each model's license is listed in the table at the top and on its Hugging Face page.
