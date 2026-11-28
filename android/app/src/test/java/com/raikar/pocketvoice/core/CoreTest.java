package com.raikar.pocketvoice.core;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import java.io.DataInputStream;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Random;

import org.junit.Test;

/** Unit tests for the real-time core. Run in Android Studio (app → Run 'Tests') or `./gradlew test`. */
public class CoreTest {

    @Test
    public void fftMatchesNaiveDft() {
        Random r = new Random(0);
        for (int n : new int[]{8, 12, 320, 400, 512, 75}) {
            Fft f = new Fft(n);
            double[] re = new double[n], im = new double[n], xr = new double[n], xi = new double[n];
            for (int i = 0; i < n; i++) { xr[i] = re[i] = r.nextGaussian(); xi[i] = im[i] = r.nextGaussian(); }
            f.forward(re, im);
            for (int k = 0; k < n; k++) {
                double sr = 0, si = 0;
                for (int t = 0; t < n; t++) {
                    double a = -2 * Math.PI * k * t / n;
                    sr += xr[t] * Math.cos(a) - xi[t] * Math.sin(a);
                    si += xr[t] * Math.sin(a) + xi[t] * Math.cos(a);
                }
                assertEquals(sr, re[k], 1e-8);
                assertEquals(si, im[k], 1e-8);
            }
            f.inverse(re, im);
            for (int i = 0; i < n; i++) assertEquals(xr[i], re[i], 1e-9);
        }
    }

    @Test
    public void ringBufferWrapsAndCountsDrops() {
        RingBufferF rb = new RingBufferF(8);
        float[] a = {1, 2, 3, 4, 5, 6};
        assertEquals(6, rb.write(a, 0, 6));
        float[] o = new float[4];
        assertTrue(rb.readExact(o, 0, 4));
        assertEquals(4f, o[3], 0);
        assertEquals(6, rb.write(a, 0, 6));
        assertEquals(8, rb.available());
        assertEquals(0, rb.write(a, 0, 2));
        assertEquals(2, rb.dropped());
        assertTrue(!rb.readExact(new float[9], 0, 9));
    }

    @Test
    public void suppressorPassThroughIsPerfectReconstruction() {
        NoiseSuppressor ns = new NoiseSuppressor();
        ns.enabled = false;
        Random r = new Random(1);
        float[] x = new float[16000];
        for (int i = 0; i < x.length; i++) x[i] = (float) (0.3 * r.nextGaussian());
        float[] y = new float[x.length], in = new float[160], out = new float[160];
        for (int h = 0; h < x.length / 160; h++) {
            System.arraycopy(x, h * 160, in, 0, 160);
            ns.process(in, out);
            System.arraycopy(out, 0, y, h * 160, 160);
        }
        for (int i = 320; i < x.length; i++) assertEquals(x[i - 160], y[i], 1e-5);   // delay = one hop
    }

    @Test
    public void suppressorReducesStationaryNoise() {
        NoiseSuppressor ns = new NoiseSuppressor();
        Random r = new Random(2);
        int n = 16000 * 3;
        float[] in = new float[160], out = new float[160];
        double eIn = 0, eOut = 0;
        for (int h = 0; h < n / 160; h++) {
            for (int i = 0; i < 160; i++) in[i] = (float) (0.05 * r.nextGaussian());
            ns.process(in, out);
            if (h > 150) for (int i = 0; i < 160; i++) { eIn += in[i] * in[i]; eOut += out[i] * out[i]; }
        }
        assertTrue("noise reduction should exceed 8 dB", 10 * Math.log10(eIn / eOut) > 8);
    }

    @Test
    public void vadAndEndpointerFindAToneBurst() {
        NoiseSuppressor ns = new NoiseSuppressor();
        Vad vad = new Vad(NoiseSuppressor.BINS, 16000, NoiseSuppressor.WIN);
        Endpointer ep = new Endpointer();
        ep.setTimeoutMs(300);
        Random r = new Random(3);
        float[] in = new float[160], out = new float[160];
        int start = -1, end = -1;
        for (int h = 0; h < 400; h++) {
            for (int i = 0; i < 160; i++) {
                double t = (h * 160 + i) / 16000.0;
                double tone = (h >= 150 && h < 250) ? 0.3 * Math.sin(2 * Math.PI * 300 * t) + 0.2 * Math.sin(2 * Math.PI * 900 * t) : 0;
                in[i] = (float) (tone + 0.01 * r.nextGaussian());
            }
            ns.process(in, out);
            double p = vad.process(ns.power(), ns.noise(), in);
            Endpointer.Event ev = ep.push(p);
            if (ev == Endpointer.Event.SPEECH_START && start < 0) start = h;
            if (ev == Endpointer.Event.TURN_END) { end = h; }
        }
        assertTrue("start near 150, got " + start, Math.abs(start - 151) <= 3);
        assertTrue("turn end ~30 frames after 250, got " + end, Math.abs(end - 280) <= 6);
    }

    @Test
    public void endpointerHysteresisAndMinSpeech() {
        Endpointer ep = new Endpointer();
        ep.minSpeechFrames = 3;
        ep.silenceTimeoutFrames = 2;
        double[] p = {0.9, 0.5, 0.5, 0.1, 0.1, 0.9, 0.1, 0.1};
        Endpointer.Event[] ev = new Endpointer.Event[p.length];
        for (int i = 0; i < p.length; i++) ev[i] = ep.push(p[i]);
        assertEquals(Endpointer.Event.SPEECH_START, ev[0]);
        assertEquals(Endpointer.Event.TURN_END, ev[4]);
        assertEquals(Endpointer.Event.DISCARDED, ev[7]);   // single-frame blip
    }

    @Test
    public void whisperLogMelMatchesHuggingFace() throws Exception {
        float[] x = new float[24000];
        for (int n = 0; n < x.length; n++)
            x[n] = (float) (0.3 * Math.sin(2 * Math.PI * 440 * n / 16000.0) + 0.2 * Math.sin(2 * Math.PI * 1234.5 * n / 16000.0 + 0.3)
                    + 0.1 * Math.sin(2 * Math.PI * (200 + 0.05 * n) * n / 16000.0));
        float[] mel = new WhisperLogMel().compute(x);
        InputStream is = getClass().getClassLoader().getResourceAsStream("whisper_mel_ref.bin");
        byte[] all = new DataInputStream(is).readAllBytes();
        ByteBuffer b = ByteBuffer.wrap(all).order(ByteOrder.LITTLE_ENDIAN);
        int m = b.getInt(), f = b.getInt();
        double maxErr = 0;
        for (int i = 0; i < m; i++)
            for (int j = 0; j < f; j++) maxErr = Math.max(maxErr, Math.abs(b.getFloat() - mel[i * 3000 + j]));
        assertTrue("max abs error vs HF WhisperFeatureExtractor: " + maxErr, maxErr < 2e-3);
        assertEquals(mel[0 * 3000 + 2999], mel[79 * 3000 + 2000], 1e-6);   // padded frames = silence value
    }

    @Test
    public void tokenizerDecodesByteLevelBpe() {
        String vocab = "{\"\\u0120hello\": 0, \"\\u0120world\": 1, \"!\": 2, \"\\u00c3\\u00a9\": 3, \"<|endoftext|>\": 4}";
        String added = "{\"<|startoftranscript|>\": 5, \"<|notimestamps|>\": 6}";
        WhisperTokenizer t = new WhisperTokenizer(vocab, added);
        assertEquals("hello world!", t.decode(new int[]{0, 1, 2, 4, 5}, 5));
        assertEquals("é", t.decode(new int[]{3}, 1));
        assertEquals(2, t.prompt().length);
        assertEquals(5L, t.prompt()[0]);
    }

    @Test
    public void greedyDecoderStopsAtEotAndSkipsSpecials() throws Exception {
        final int[] script = {7, 3, 9, 1};    // 9 is "special" (>= firstSpecial=8) except eot=8
        GreedyDecoder.Step step = ids -> {
            float[] l = new float[12];
            int pos = ids.length - 2;
            if (pos < script.length) l[script[pos]] = 5;
            if (pos == 2) l[3] = 4;           // the special 9 wins raw, so 3 must be chosen
            if (pos >= script.length) l[8] = 5;
            return l;
        };
        GreedyDecoder.Result r = GreedyDecoder.decode(step, new long[]{10, 11}, 8, 8, 20);
        assertEquals(4, r.count);
        assertEquals(7, r.tokens[0]);
        assertEquals(3, r.tokens[2]);
    }

    @Test
    public void greedyDecoderBreaksRepetitionLoops() throws Exception {
        GreedyDecoder.Step step = ids -> { float[] l = new float[10]; l[(int) (ids.length % 4)] = 1; return l; };
        GreedyDecoder.Result r = GreedyDecoder.decode(step, new long[]{9}, 8, 8, 50);
        assertTrue(r.looped);
        assertTrue(r.count < 12);
    }

    @Test
    public void turnRecordCsvHasAllColumns() {
        TurnRecord t = new TurnRecord();
        t.turn = 1; t.speechEnd = 100; t.endpoint = 400; t.transcript = "hi, \"there\"";
        String[] cols = TurnRecord.HEADER.split(",");
        assertEquals(18, cols.length);
        assertTrue(t.toCsv().contains("\"hi, \"\"there\"\"\""));
    }

    @Test
    public void perfStatsCountsDeadlineMisses() {
        PerfStats p = new PerfStats(4, 10_000_000L);
        p.add(1_000_000); p.add(2_000_000); p.add(20_000_000);
        assertTrue(p.add(3_000_000));
        double[] s = p.snapshot();
        assertEquals(1.0, s[4], 0);
        assertEquals(20_000.0, s[3], 1e-6);
        assertEquals(1, p.totalMisses());
    }
}
