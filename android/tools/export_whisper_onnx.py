"""Export a Whisper checkpoint to the two ONNX files the Pocket Voice Agent expects, plus its tokenizer files.

    pip install torch transformers onnx onnxruntime
    python export_whisper_onnx.py --model openai/whisper-tiny.en --out whisper_tiny_en [--int8] [--check audio.wav]

Writes  <out>/encoder_model.onnx  input  input_features (1, 80, 3000) → last_hidden_state (1, 1500, d)
        <out>/decoder_model.onnx  inputs input_ids (1, L) int64, encoder_hidden_states (1, 1500, d) → logits (1, L, V)
        <out>/vocab.json, <out>/added_tokens.json
Then copy the folder's files to the phone:
    adb push <out>/. /sdcard/Android/data/com.raikar.pocketvoice/files/models/whisper/

--int8 adds dynamic int8 weight quantisation (smaller, usually faster on phone CPUs; compare WER).
--check runs the exported files with onnxruntime using the same greedy loop as the app and compares the transcript
with transformers' generate().
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


class Encoder(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.enc = m.model.encoder

    def forward(self, input_features):
        return self.enc(input_features).last_hidden_state


class Decoder(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.dec, self.proj = m.model.decoder, m.proj_out

    def forward(self, input_ids, encoder_hidden_states):
        h = self.dec(input_ids=input_ids, encoder_hidden_states=encoder_hidden_states, use_cache=False).last_hidden_state
        return self.proj(h)


def export(model, tok, out: Path, int8: bool):
    out.mkdir(parents=True, exist_ok=True)
    n_mels = model.config.num_mel_bins
    feats = torch.zeros(1, n_mels, 3000)
    with torch.no_grad():
        hidden = Encoder(model)(feats)
    try:   # torch >= 2.6: the dynamo-based exporter handles the ops used by recent transformers versions
        from torch.export import Dim
        torch.onnx.export(Encoder(model), (feats,), str(out / "encoder_model.onnx"), dynamo=True, external_data=False,
                          input_names=["input_features"], output_names=["last_hidden_state"])
        ids = torch.tensor([[model.config.decoder_start_token_id, 1, 2]], dtype=torch.long)
        torch.onnx.export(Decoder(model), (ids, hidden), str(out / "decoder_model.onnx"), dynamo=True,
                          external_data=False, input_names=["input_ids", "encoder_hidden_states"],
                          output_names=["logits"],
                          dynamic_shapes={"input_ids": {1: Dim("seq", min=1, max=448)}, "encoder_hidden_states": None})
    except Exception as e:   # older torch: TorchScript exporter
        print("dynamo export failed (", type(e).__name__, ") — falling back to the TorchScript exporter")
        torch.onnx.export(Encoder(model), (feats,), str(out / "encoder_model.onnx"), opset_version=17,
                          input_names=["input_features"], output_names=["last_hidden_state"])
        ids = torch.tensor([[model.config.decoder_start_token_id, 1]], dtype=torch.long)
        torch.onnx.export(Decoder(model), (ids, hidden), str(out / "decoder_model.onnx"), opset_version=17,
                          input_names=["input_ids", "encoder_hidden_states"], output_names=["logits"],
                          dynamic_axes={"input_ids": {1: "seq"}, "logits": {1: "seq"}})
    if int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        for name in ("encoder_model", "decoder_model"):
            src, dst = out / f"{name}.onnx", out / f"{name}.int8.onnx"
            quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8)
            dst.replace(src)
    vocab = tok.get_vocab()
    added = tok.get_added_vocab()
    base = {k: v for k, v in vocab.items() if k not in added}
    (out / "vocab.json").write_text(json.dumps(base, ensure_ascii=False), encoding="utf-8")
    (out / "added_tokens.json").write_text(json.dumps(added, ensure_ascii=False), encoding="utf-8")
    print("wrote", sorted(p.name for p in out.iterdir()))


def greedy_onnx(out: Path, feats: np.ndarray, prompt: list[int], eot: int, first_special: int, max_tokens=120):
    """The same loop as the app's GreedyDecoder: argmax over non-special tokens (plus EOT), stop at EOT."""
    import onnxruntime as ort
    enc = ort.InferenceSession(str(out / "encoder_model.onnx"))
    dec = ort.InferenceSession(str(out / "decoder_model.onnx"))
    hidden = enc.run(None, {"input_features": feats.astype(np.float32)})[0]
    ids = list(prompt)
    out_tokens = []
    for _ in range(max_tokens):
        logits = dec.run(None, {"input_ids": np.array([ids], dtype=np.int64), "encoder_hidden_states": hidden})[0][0, -1]
        eot_logit = logits[eot]
        logits[first_special:] = -np.inf
        logits[eot] = eot_logit
        best = int(np.argmax(logits))
        if best == eot:
            break
        ids.append(best)
        out_tokens.append(best)
    return out_tokens


def app_prompt(tok):
    v = tok.get_vocab()
    p = [v["<|startoftranscript|>"]]
    if "<|en|>" in v and not tok.name_or_path.endswith(".en"):
        p += [v["<|en|>"], v["<|transcribe|>"]]
    return p + [v["<|notimestamps|>"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/whisper-tiny.en")
    ap.add_argument("--out", default="whisper_tiny_en")
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--check", help="a 16 kHz mono WAV to compare onnx greedy vs transformers generate")
    a = ap.parse_args()
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    proc = WhisperProcessor.from_pretrained(a.model)
    model = WhisperForConditionalGeneration.from_pretrained(a.model).eval()
    out = Path(a.out)
    export(model, proc.tokenizer, out, a.int8)
    if a.check:
        from scipy.io import wavfile
        sr, x = wavfile.read(a.check)
        x = (x / 32768.0 if x.dtype == np.int16 else x).astype(np.float32)
        x = x.mean(1) if x.ndim == 2 else x
        assert sr == 16000, "resample to 16 kHz first"
        feats = proc(x, sampling_rate=16000, return_tensors="np").input_features
        tok = proc.tokenizer
        eot = tok.convert_tokens_to_ids("<|endoftext|>")
        toks = greedy_onnx(out, feats, app_prompt(tok), eot, eot)
        print("onnx greedy :", tok.decode(toks, skip_special_tokens=True).strip())
        with torch.no_grad():
            ref = model.generate(torch.tensor(feats), max_new_tokens=120)
        print("transformers:", tok.decode(ref[0], skip_special_tokens=True).strip())


if __name__ == "__main__":
    main()
