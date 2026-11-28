package com.raikar.pocketvoice;

import java.io.File;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.HashMap;
import java.util.Map;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;

import com.raikar.pocketvoice.core.BandGains;
import com.raikar.pocketvoice.core.GainPredictor;

/**
 * The second capstone's band-gain network (android/tools/train_neural_ns.py → neural_ns.onnx) on ONNX Runtime.
 * One shared {@link OrtSession}; each {@link Stream} owns its GRU state, so the live DSP thread and the offline A/B
 * renderer can run independently. Input tensors wrap direct buffers that are reused every frame; ONNX Runtime still
 * allocates small result objects per call — the cost shows up in perf.csv's frame times.
 */
public final class OnnxGainPredictor implements AutoCloseable {
    public static final String FILE = "neural_ns.onnx";
    private static final int LAYERS = 2, HIDDEN = 96;
    private final OrtEnvironment env = OrtEnvironment.getEnvironment();
    private final OrtSession session;

    public static boolean available(File dir) { return new File(dir, FILE).exists(); }

    public OnnxGainPredictor(File dir) throws Exception {
        OrtSession.SessionOptions o = new OrtSession.SessionOptions();
        o.setIntraOpNumThreads(1);   // ~0.1 MMAC per frame: threading overhead would dominate
        o.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
        session = env.createSession(new File(dir, FILE).getAbsolutePath(), o);
    }

    public Stream newStream() throws Exception { return new Stream(); }

    @Override public void close() throws Exception { session.close(); }

    public final class Stream implements GainPredictor {
        private final FloatBuffer feat = direct(BandGains.N_FEAT), hIn = direct(LAYERS * HIDDEN);
        private final OnnxTensor featT, hT;
        private final Map<String, OnnxTensor> inputs = new HashMap<>();

        Stream() throws Exception {
            featT = OnnxTensor.createTensor(env, feat, new long[]{1, 1, BandGains.N_FEAT});
            hT = OnnxTensor.createTensor(env, hIn, new long[]{LAYERS, 1, HIDDEN});
            inputs.put("features", featT);
            inputs.put("h_in", hT);
        }

        @Override
        public void predict(float[] features, float[] gainsOut) {
            feat.clear();
            feat.put(features).rewind();
            try (OrtSession.Result r = session.run(inputs)) {
                float[][][] g = (float[][][]) r.get(0).getValue();
                float[][][] h = (float[][][]) r.get(1).getValue();
                System.arraycopy(g[0][0], 0, gainsOut, 0, gainsOut.length);
                hIn.clear();
                for (int l = 0; l < LAYERS; l++) hIn.put(h[l][0]);
                hIn.rewind();
            } catch (Exception e) {
                java.util.Arrays.fill(gainsOut, 1f);   // fail open: never mute the user because of a model error
            }
        }

        @Override
        public void reset() {
            hIn.clear();
            for (int i = 0; i < LAYERS * HIDDEN; i++) hIn.put(0f);
            hIn.rewind();
        }
    }

    private static FloatBuffer direct(int n) {
        return ByteBuffer.allocateDirect(4 * n).order(ByteOrder.nativeOrder()).asFloatBuffer();
    }
}
