"""Reference for the Go voiceprint library: kaldi-native-fbank + onnxruntime.

ref.py <model.onnx> <wav...>: prints a cosine similarity matrix for 16 kHz
and phone-band (8 kHz mu-law, upsampled) versions, and writes parity vectors
for the first wav to vectors/.
"""
import sys, os, wave, numpy as np
import kaldi_native_fbank as knf
import onnxruntime as ort


def read(path):
    with wave.open(path) as w:
        assert w.getsampwidth() == 2 and w.getnchannels() == 1
        rate = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
    return x, rate


def lowpass(taps=63, cutoff=0.25):
    # windowed sinc, cutoff as a fraction of the sample rate (0.25 = rate/4)
    n = np.arange(taps) - (taps - 1) / 2
    h = 2 * cutoff * np.sinc(2 * cutoff * n) * np.hamming(taps)
    return (h / h.sum()).astype(np.float32)


def mulaw(x):
    # G.711 mu-law round trip through 14-bit linear, as the line does
    mu = 255.0
    y = np.sign(x) * np.log1p(mu * np.abs(np.clip(x, -1, 1))) / np.log1p(mu)
    q = np.round(y * 127) / 127
    return (np.sign(q) * ((1 + mu) ** np.abs(q) - 1) / mu).astype(np.float32)


def phone(x16):
    h = lowpass()
    x8 = np.convolve(x16, h, mode="same")[::2]
    x8 = mulaw(x8)
    return x8


def up2(x8):
    # 8 kHz -> 16 kHz: zero-stuff then the same low-pass, gain 2
    y = np.zeros(len(x8) * 2, np.float32)
    y[::2] = x8
    return (np.convolve(y, lowpass(), mode="same") * 2).astype(np.float32)


def fbank(x):
    o = knf.FbankOptions()
    o.frame_opts.dither = 0
    o.frame_opts.snip_edges = True
    o.frame_opts.samp_freq = 16000
    o.mel_opts.num_bins = 80
    o.mel_opts.low_freq = 20
    o.mel_opts.high_freq = 0
    f = knf.OnlineFbank(o)
    f.accept_waveform(16000, x.tolist())
    f.input_finished()
    return np.array([f.get_frame(i) for i in range(f.num_frames_ready)], np.float32)


def model_features(meta, x):
    # As sherpa-onnx prepares them from the model's metadata, except that
    # WeSpeaker models get the mean subtraction WeSpeaker's runtime applies.
    if meta.get("normalize_samples", "1") == "0":
        x = x * 32768
    m = fbank(x)
    norm = meta.get("feature_normalize_type", "")
    if not norm and meta.get("framework") == "wespeaker":
        norm = "global-mean"  # as WeSpeaker's runtime does; its exports omit it
    if norm == "global-mean":
        m = m - m.mean(axis=0, keepdims=True)
    elif norm:
        raise SystemExit(f"feature_normalize_type {norm!r}")
    return m


def main():
    model, wavs = sys.argv[1], sys.argv[2:]
    s = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    meta = s.get_modelmeta().custom_metadata_map
    name = s.get_inputs()[0].name
    embs = {}
    for p in wavs:
        x, rate = read(p)
        assert rate == 16000
        for kind, sig in (("wide", x), ("phone", up2(phone(x)))):
            e = s.run(None, {name: model_features(meta, sig)[None]})[0][0]
            embs[(os.path.basename(p), kind)] = e / np.linalg.norm(e)
            if p == wavs[0]:
                os.makedirs("vectors", exist_ok=True)
                if kind == "phone":
                    x8 = phone(x)
                    x8.tofile("vectors/phone8k.f32")
                    up2(x8).tofile("vectors/phone16k.f32")
                else:
                    x.tofile("vectors/wide16k.f32")
                # The fbank check is the model's own: normalised samples,
                # the mean over frames subtracted.
                feats = fbank(sig)
                (feats - feats.mean(axis=0, keepdims=True)).tofile(f"vectors/{kind}.fbank.f32")
                e.tofile(f"vectors/{kind}.emb.f32")
    names = sorted({k[0] for k in embs})
    for kind in ("wide", "phone"):
        print(f"\n{kind}: cosine similarity")
        print("      " + " ".join(n[:5].rjust(6) for n in names))
        for a in names:
            print(a[:5].ljust(6) + " ".join(f"{embs[(a, kind)] @ embs[(b, kind)]:6.2f}" for b in names))


main()
