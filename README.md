# voiceprint

Speaker embeddings in pure Go. Give it a few seconds of speech and it gives
back a vector that describes the *voice*, not the words: two recordings of
the same person score close to 1 on cosine similarity, two different people
score much lower.

- **Pure Go.** No cgo, no onnxruntime, no Python, no dependencies outside
  the standard library. It cross-compiles anywhere and runs in a
  `FROM scratch` container.
- **Uses published models.** It runs speaker-verification networks exported
  to ONNX (3D-Speaker CAM++, WeSpeaker ResNet34 and CAM++), with a small
  interpreter for the operators they use.
- **Matches the reference.** Its features match kaldi-native-fbank and, on
  every tested model, its embeddings match onnxruntime's at cosine
  similarity 1.0000000 (see [Parity](#parity)).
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

The model is not included: download one and check its licence. These are
published by the sherpa-onnx project with the metadata this package reads,
and are tested:

| Model | Embedding | Size | 8.5 s of audio |
|---|---|---|---|
| `3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx` (3D-Speaker CAM++) | 512 | 30 MB | 0.3 s |
| `wespeaker_en_voxceleb_CAM++.onnx` | 512 | 29 MB | 0.3 s |
| `wespeaker_en_voxceleb_resnet34.onnx` | 256 | 27 MB | 0.9 s |
| `wespeaker_en_voxceleb_resnet34_LM.onnx` (large-margin fine-tuned) | 256 | 27 MB | 0.9 s |

All are English, trained on VoxCeleb, at 16 kHz. Timings are from one
Apple M-series machine.

```sh
curl -LO https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx
```

(The misspelling in the release tag is upstream's; the other files are in
the same release.) The 3D-Speaker and WeSpeaker toolkits are Apache-2.0;
read each model's own card for its terms.

`Load` reads the sample rate and preprocessing from the model's metadata
the way sherpa-onnx does: `sample_rate`; `normalize_samples` (`0` scales
samples to 16-bit range); and `feature_normalize_type` (`global-mean`
subtracts the mean over frames). It expects one input of 80-bin features
shaped `[batch, frames, 80]`, and refuses a model that uses an operator it
does not implement, naming it. Other sherpa-onnx speaker models may work.

One deliberate difference from sherpa-onnx: a WeSpeaker model (`framework`
`wespeaker`) with no `feature_normalize_type` also has the mean over frames
subtracted. WeSpeaker's own runtime does this (`SpeakerEngine::ApplyMean`),
but sherpa-onnx's WeSpeaker exports do not say so, and sherpa-onnx feeds them
raw features. On the telephone calls below, that made different speakers
score a median 0.6–0.75 against each other, nearly as high as the same
speaker; with the mean subtracted, about 0.2.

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

## On real telephone calls

A small measurement, to show what to expect rather than to rank the models.
The far end of eight real outbound phone calls (8 kHz µ-law, each a
different person or business), with silence removed by a simple energy
gate. From each call, a 5 s clip was compared against the next 6–30 s of
the same call ("same speaker") and against that stretch of every other call
("different speaker"). The error rate is where wrongly accepting a different
speaker is as likely as wrongly rejecting the same one (equal error rate).

| Model | Same speaker, median | Different speaker, median | Error rate |
|---|---|---|---|
| 3D-Speaker CAM++ | 0.76 | 0.16 | 14% |
| WeSpeaker ResNet34-LM | 0.72 | 0.19 | 12.5% |
| WeSpeaker ResNet34 | 0.74 | 0.22 | 14% |
| WeSpeaker CAM++ | 0.78 | 0.16 | 25% |

- **With eight calls the models do not separate.** One call moves the error
  rate by about 12 points. Two calls scored low as "same speaker" on every
  model, most likely an automated menu or a transfer partway through, and
  those two set the error rate for all of them.
- **On phone audio, same-speaker scores spread widely, from about 0.3 to
  0.95,** while different speakers stayed mostly under 0.3, with a few
  near 0.5–0.6. A threshold around 0.3–0.4 sits between them; a
  verification system should want a long enrolment over the same kind of
  line and treat the middle band as "not sure".
- **A 3 s clip did about as well as 5 s; 10 s raised the typical
  same-speaker score** (median about 0.87) but left the outliers where they
  were.
- **Without the WeSpeaker mean subtraction above,** the WeSpeaker models'
  error rates were 25–45%.

Measure on your own recordings before trusting any of these numbers.

## Memory

The loaded CAM++ model takes about 31 MB. Running it takes memory in
proportion to the audio: its first layers are 2-D convolutions over the
whole spectrogram, and one of their activations is about 10 MB per second
of audio. Peak live memory, measured on CAM++:

| Audio | Peak heap |
|---|---|
| 10 s | 108 MB |
| 30 s | 177 MB |
| 100 s | 233 MB with `GOMEMLIMIT=200MiB`, 450 MB without |

Two things keep it there. A convolution lays out its input windows a block
of about 4 MB at a time rather than all at once. Elementwise operators
(Relu, Sigmoid, Add, Mul, BatchNormalization) write over an input that no
later node reads, unless a weight, a constant, the caller's input or
another live value shares its buffer.

For long enrolment audio under a memory limit, embed it in segments and
average the embeddings (each weighted by its length, then scaled back to
unit length). On two synthetic voices reading about 100 s, the mean of 5 s
segments scored 0.999 against one pass over the whole, and later 5 s
probes scored the same against either, within 0.01. Each segment then
needs only its own length's memory. Set `GOMEMLIMIT` near the limit as
well: Go's collector otherwise lets the heap grow to twice what is live.

## How it works

```
samples ──▶ upsample (8 → 16 kHz, if needed)
        ──▶ fbank: 25 ms frames every 10 ms, 80 log-mel bins
        ──▶ subtract the mean over frames (if the model asks)
        ──▶ ONNX network  ──▶ embedding ──▶ unit length
```

| Package | What it is |
|---|---|
| `voiceprint` | `Load`, `Embed`, `Similarity`, `Upsample2`, and `Features` for running the network on rows you prepared yourself. |
| `voiceprint/fbank` | Kaldi-compatible log mel filterbank: povey window, pre-emphasis 0.97, DC removal, snip-edges framing, no dither, matching `compute-fbank-feats` and kaldi-native-fbank. |
| `voiceprint/onnx` | A small ONNX reader and interpreter: a protobuf wire decoder, float and integer tensors with broadcasting, and the 29 operators speaker networks use (Conv 1-D and 2-D, Gemm, BatchNormalization, AveragePool, ReduceMean, and the shape arithmetic exporters emit). Conv runs as im2col, in blocks, and a parallel matrix multiply. |

A `Model` is safe for concurrent use: each `Embed` keeps its own
intermediate values.

## Parity

`testdata/ref.py` computes the reference: features with kaldi-native-fbank
and embeddings with onnxruntime, preparing each model's input from its
metadata as sherpa-onnx does. It runs a wideband recording and a
phone-band copy of it (low-passed, decimated to 8 kHz and µ-law encoded).
Point `VOICEPRINT_REF` at its output and `go test` compares:

```sh
python3 -m venv /tmp/vp/venv
/tmp/vp/venv/bin/pip install numpy onnxruntime kaldi-native-fbank
mkdir -p /tmp/vp/ref && cp model.onnx /tmp/vp/ref/model.onnx
(cd /tmp/vp/ref && /tmp/vp/venv/bin/python /path/to/voiceprint/testdata/ref.py model.onnx speech.wav)
VOICEPRINT_REF=/tmp/vp/ref go test ./...
```

Last run: features within 0.00038 of kaldi-native-fbank at 16 kHz and
0.0011 for the phone band. Embeddings at cosine similarity 1.0000000 to
onnxruntime's, wideband and phone band alike, for all four models in the
table above. (The reference applies the same WeSpeaker mean subtraction as
`Load`, above.)

Without `VOICEPRINT_REF` the parity tests skip and the operator unit tests
still run.

## Limits

- Mono only, at the model's rate or half of it. Resample other rates first.
- Only the ONNX operators listed above, opset 13 or later in the default
  domain. `Load` names the first one it does not know.
- The whole model is read into memory (about 30 MB for CAM++, plus its
  weights unpacked as float32).
- Memory grows with the audio (see [Memory](#memory)).
- No voice activity detection: trim silence yourself.

## Licence

MIT, see [LICENSE](LICENSE). Models are not included and carry their own
licences.
