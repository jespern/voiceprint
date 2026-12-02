# voiceprint

Speaker embeddings in pure Go: no cgo, no dependencies. It loads a published
speaker-verification network exported to ONNX and turns speech into a vector;
two recordings of the same voice score high on cosine similarity, whatever was
said.

```go
f, _ := os.Open("3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx")
m, _ := voiceprint.Load(f)
a, _ := m.Embed(samples16k, 16000) // samples in [-1, 1]
b, _ := m.Embed(phoneAudio, 8000)  // telephone audio is upsampled first
score := voiceprint.Similarity(a, b)
```

## What is inside

- `fbank`: Kaldi-compatible log mel filterbank (povey window, pre-emphasis,
  DC removal, snip-edges framing), matching kaldi-native-fbank.
- `onnx`: a small ONNX reader and interpreter for the operators these networks
  use (Conv 1-D/2-D, BatchNormalization, pooling, reductions, and the shape
  arithmetic exporters emit). Load fails on any operator it does not know.
- `Upsample2`: 8 kHz to 16 kHz for telephone audio.

## Models

Tested with 3D-Speaker's CAM++ (VoxCeleb, English), as exported by sherpa-onnx:
<https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models>.
The model file is not included; each model has its own licence.

## Parity

`testdata/ref.py` computes features with kaldi-native-fbank and embeddings with
onnxruntime. With its output in `$VOICEPRINT_REF` (and the model there as
`model.onnx`), `go test` checks this package against it: features within
0.002, embeddings at cosine similarity 1.0000000. On an Apple M-series CPU,
8.5 s of audio embeds in about 0.35 s.

The thresholds for "same speaker" depend on the model and on the audio
(telephone audio scores lower); measure them on your own recordings.
