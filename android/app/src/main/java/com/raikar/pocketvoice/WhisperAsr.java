package com.raikar.pocketvoice;

import java.io.File;
import java.nio.FloatBuffer;
import java.nio.LongBuffer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.HashMap;
import java.util.Map;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;

import com.raikar.pocketvoice.core.GreedyDecoder;
import com.raikar.pocketvoice.core.WhisperLogMel;
import com.raikar.pocketvoice.core.WhisperTokenizer;

/**
 * Whisper ASR on ONNX Runtime with our own front-end and decoding loop.
 * Expected files in {@code dir}: encoder_model.onnx, decoder_model.onnx (the non-merged decoder without KV-cache
 * inputs), vocab.json and (optional but recommended) added_tokens.json — produced by tools/export_whisper_onnx.py,
 * or taken from the Hugging Face repo onnx-community/whisper-tiny.en (folder onnx/ + vocab.json from the repo root;
 * without added_tokens.json the English-only special-token ids are assumed).
 * Input/output names are discovered at load time.
 */
public final class WhisperAsr implements AutoCloseable {
    public static final String[] FILES = {"encoder_model.onnx", "decoder_model.onnx", "vocab.json"};
    private final OrtEnvironment env = OrtEnvironment.getEnvironment();
    private final OrtSession encoder, decoder;
    private final String encIn, decIds, decHidden;
    private final WhisperTokenizer tok;
    private final WhisperLogMel mel = new WhisperLogMel();
    public long lastMelMs, lastEncoderMs, lastDecoderMs;
    public int lastTokens;

    public static boolean available(File dir) {
        for (String f : FILES) if (!new File(dir, f).exists()) return false;
        return true;
    }

    public WhisperAsr(File dir, int threads) throws Exception {
        OrtSession.SessionOptions o = new OrtSession.SessionOptions();
        o.setIntraOpNumThreads(threads);
        o.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
        encoder = env.createSession(new File(dir, "encoder_model.onnx").getAbsolutePath(), o);
        decoder = env.createSession(new File(dir, "decoder_model.onnx").getAbsolutePath(), o);
        encIn = encoder.getInputNames().iterator().next();
        String ids = null, hid = null;
        for (String n : decoder.getInputNames()) {
            if (n.contains("input_ids")) ids = n;
            else if (n.contains("encoder_hidden_states")) hid = n;
            else throw new IllegalStateException("Decoder needs extra input '" + n + "'. Use the non-merged decoder_model.onnx "
                    + "(no KV cache) or export one with tools/export_whisper_onnx.py.");
        }
        if (ids == null || hid == null) throw new IllegalStateException("Decoder inputs not recognised: " + decoder.getInputNames());
        decIds = ids;
        decHidden = hid;
        String vocab = new String(Files.readAllBytes(new File(dir, "vocab.json").toPath()), StandardCharsets.UTF_8);
        File addedF = new File(dir, "added_tokens.json");
        String added = addedF.exists() ? new String(Files.readAllBytes(addedF.toPath()), StandardCharsets.UTF_8) : null;
        tok = new WhisperTokenizer(vocab, added);
    }

    /** Transcribe up to 30 s of 16 kHz audio. */
    public String transcribe(float[] audio) throws Exception {
        long t0 = System.nanoTime();
        float[] feats = mel.compute(audio);
        long t1 = System.nanoTime();
        try (OnnxTensor in = OnnxTensor.createTensor(env, FloatBuffer.wrap(feats), new long[]{1, 80, 3000});
             OrtSession.Result enc = encoder.run(single(encIn, in))) {
            OnnxTensor hidden = (OnnxTensor) enc.get(0);
            long t2 = System.nanoTime();
            GreedyDecoder.Step step = prefix -> {
                try (OnnxTensor idsT = OnnxTensor.createTensor(env, LongBuffer.wrap(prefix), new long[]{1, prefix.length})) {
                    Map<String, OnnxTensor> inputs = new HashMap<>();
                    inputs.put(decIds, idsT);
                    inputs.put(decHidden, hidden);
                    try (OrtSession.Result r = decoder.run(inputs)) {
                        OnnxTensor logits = (OnnxTensor) r.get(0);
                        long[] shape = logits.getInfo().getShape();
                        int vocab = (int) shape[2];
                        FloatBuffer fb = logits.getFloatBuffer();
                        float[] last = new float[vocab];
                        fb.position((prefix.length - 1) * vocab);
                        fb.get(last);
                        return last;
                    }
                }
            };
            GreedyDecoder.Result res = GreedyDecoder.decode(step, tok.prompt(), tok.eot, tok.firstSpecial, 120);
            long t3 = System.nanoTime();
            lastMelMs = (t1 - t0) / 1_000_000;
            lastEncoderMs = (t2 - t1) / 1_000_000;
            lastDecoderMs = (t3 - t2) / 1_000_000;
            lastTokens = res.count;
            return tok.decode(res.tokens, res.count);
        }
    }

    private static Map<String, OnnxTensor> single(String name, OnnxTensor t) {
        Map<String, OnnxTensor> m = new HashMap<>();
        m.put(name, t);
        return m;
    }

    @Override
    public void close() throws Exception {
        encoder.close();
        decoder.close();
    }
}
