# voiceprint

Speaker embeddings in pure Go. Give it a few seconds of speech and it gives
back a vector that describes the *voice*, not the words: two recordings of
the same person score close to 1 on cosine similarity, two different people
score much lower.

- **Pure Go.** No cgo, no onnxruntime, no Python, no dependencies outside
  the standard library. It cross-compiles anywhere and runs in a
  `FROM scratch` container.
- **Uses published models.** It runs speaker-verification networks exported
  to ONNX (tested with 3D-Speaker's CAM++), with a small interpreter for the
  operators they use.
- **Matches the reference.** Its features match kaldi-native-fbank and its
  embeddings match onnxruntime's at cosine similarity 1.0000000 (see
  [Parity](#parity)).
- **Handles telephone audio.** 8 kHz audio is upsampled to the model's 16 kHz
  first, so phone calls work as input.

```go
f, err := os.Open("3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx")
if err != nil {
	return err
}
m, err := voiceprint.Load(f)
f.Close()
if err != nil {
	return err
}

// Mono samples in [-1, 1], at the model's rate (16 kHz) or half of it.
enrolled, err := m.Embed(readingAloud, 16000)
if err != nil {
	return err
}
caller, err := m.Embed(phoneCall, 8000) // upsampled first
if err != nil {
	return err
}
fmt.Printf("similarity %.2f\n", voiceprint.Similarity(enrolled, caller))
```

## Install

```sh
go get github.com/jespern/voiceprint
```

Requires Go 1.27 or later.

## Getting a model

The model is not included: download it and check its licence. CAM++ trained
on VoxCeleb (English, 16 kHz, 512-dimensional embeddings, about 30 MB) is
published by the sherpa-onnx project with the metadata this package reads:

```sh
curl -LO https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx
```

(The misspelling in the release tag is upstream's.) The 3D-Speaker toolkit
the model comes from is Apache-2.0; read the model's own card for its terms.

`Load` reads the sample rate and normalisation from the model's metadata
(`sample_rate`, `normalize_samples`, `feature_normalize_type`), expects one
input of 80-bin features shaped `[batch, frames, 80]`, and refuses a model
that uses an operator it does not implement. Other sherpa-onnx speaker models
may work; only CAM++ is tested.

## Choosing a threshold

`Similarity` returns a score, not a decision. Where to put the line between
"same speaker" and "different speaker" depends on the model, the microphone,
the channel and how much speech you have. Measure it on recordings like the
ones you will see:

- **Use more audio.** Enrol with a minute or two of clean speech (reading a
  few paragraphs aloud works well) and compare against at least 5 seconds.
  Scores from 2–3 s of speech vary a lot.
- **Telephone audio scores lower.** Narrowband, µ-law audio loses
  much of what tells voices apart. Enrolling over the same kind of channel
  you will verify on helps more than anything else.
- **Remove silence and other voices first.** The embedding describes
  everything it is given: hold music, an IVR or a second speaker pull it
  away from the voice you want.
- **Keep a margin.** Pick a threshold from your own same-speaker and
  different-speaker scores, and treat the band between them as "not sure"
  rather than forcing a yes or no.

Speaker verification is evidence, not proof: a good recording or a voice
clone of the enrolled speaker can pass. Do not use a similarity score as the
only lock on anything that matters.

## How it works

```
samples ──▶ upsample (8 → 16 kHz, if needed)
        ──▶ fbank: 25 ms frames every 10 ms, 80 log-mel bins
        ──▶ subtract the mean over frames
        ──▶ ONNX network (CAM++)  ──▶ embedding ──▶ unit length
```

| Package | What it is |
|---|---|
| `voiceprint` | `Load`, `Embed`, `Similarity`, `Upsample2`, and `Features` for running the network on rows you prepared yourself. |
| `voiceprint/fbank` | Kaldi-compatible log mel filterbank: povey window, pre-emphasis 0.97, DC removal, snip-edges framing, no dither, matching `compute-fbank-feats` and kaldi-native-fbank. |
| `voiceprint/onnx` | A small ONNX reader and interpreter: a protobuf wire decoder, float and integer tensors with broadcasting, and the 26 operators speaker networks use (Conv 1-D and 2-D, BatchNormalization, AveragePool, ReduceMean, and the shape arithmetic exporters emit). Conv runs as im2col and a parallel matrix multiply. |

A `Model` is safe for concurrent use: each `Embed` keeps its own
intermediate values.

## Parity

`testdata/ref.py` computes the reference: features with kaldi-native-fbank
and embeddings with onnxruntime, for a wideband recording and a
phone-band copy of it (low-passed, decimated to 8 kHz and µ-law encoded).
Point `VOICEPRINT_REF` at its output and `go test` compares:

```sh
python3 -m venv /tmp/vp/venv
/tmp/vp/venv/bin/pip install numpy onnxruntime kaldi-native-fbank
cp 3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx /tmp/vp/model.onnx
(cd /tmp/vp && venv/bin/python /path/to/voiceprint/testdata/ref.py model.onnx speech.wav)
VOICEPRINT_REF=/tmp/vp go test ./...
```

Last run (Apple M-series):

| | Features (max difference) | Embedding (cosine to onnxruntime) |
|---|---|---|
| 16 kHz | 0.00038 | 1.0000000 |
| 8 kHz phone band | 0.0011 | 1.0000000 |

8.5 seconds of audio embeds in 0.3–0.5 s on one Apple M-series machine.
Without `VOICEPRINT_REF` the parity tests skip and the operator unit tests
still run.

## Limits

- Mono only, at the model's rate or half of it. Resample other rates first.
- Only the ONNX operators listed above, opset 13 or later in the default
  domain. `Load` names the first one it does not know.
- The whole model is read into memory (about 30 MB for CAM++, plus its
  weights unpacked as float32).
- No voice activity detection: trim silence yourself.
