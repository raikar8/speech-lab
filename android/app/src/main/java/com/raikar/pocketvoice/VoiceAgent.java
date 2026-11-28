package com.raikar.pocketvoice;

import android.os.Process;

import java.io.File;
import java.io.FileWriter;
import java.io.IOException;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.locks.LockSupport;

import com.raikar.pocketvoice.core.Endpointer;
import com.raikar.pocketvoice.core.NoiseSuppressor;
import com.raikar.pocketvoice.core.PerfStats;
import com.raikar.pocketvoice.core.RingBufferF;
import com.raikar.pocketvoice.core.TurnRecord;
import com.raikar.pocketvoice.core.Vad;
import com.raikar.pocketvoice.core.Wav;

/**
 * The cascaded voice agent: capture → noise suppression → VAD → endpointing (real-time thread, 10 ms hops) →
 * Whisper ASR → LLM → TTS (worker thread). Every stage boundary is timestamped with a monotonic clock and written to
 * turns.csv; front-end compute per frame is aggregated per second into perf.csv.
 */
public final class VoiceAgent {
    public interface Listener {
        void onStatus(String s);
        void onMeter(double vadProb, double frameUs, boolean inSpeech);
        void onTurn(TurnRecord t, String waterfall);
    }

    public static final class Config {
        public boolean ownNs = true, platformFx = false, asrUsesEnhanced = true, speak = true, saveWavs = false,
                bargeIn = false;
        public int timeoutMs = 700;
        /** 0 = Wiener, 1 = neural (needs neural_ns.onnx), 2 = A/B: alternate Wiener/neural every turn. */
        public int nsMode = 0;
    }

    private static final int HOP = NoiseSuppressor.HOP, SR = AudioCapture.SR;
    private static final int PREROLL = SR * 3 / 10, MAX_UTT = SR * 30;

    private final Config cfg;
    private final Listener ui;
    private final WhisperAsr asr;
    private final LlmEngine llm;
    private final Speaker speaker;
    private final File sessionDir;
    private final RingBufferF ring = new RingBufferF(SR * 2);
    private final AudioCapture capture;
    private final NoiseSuppressor ns = new NoiseSuppressor();
    private final Vad vad = new Vad(NoiseSuppressor.BINS, SR, NoiseSuppressor.WIN);
    private final Endpointer ep = new Endpointer();
    private final PerfStats perf = new PerfStats(100, 10_000_000L);
    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private final long t0 = System.nanoTime();
    private final float[] history = new float[MAX_UTT + PREROLL];   // circular store of recent audio for ASR
    private long written = 0;                                         // samples written into history
    private final double[] frameWallMs = new double[4096];            // processing time of each frame (ring)
    private Thread dsp;
    private volatile boolean running;
    private volatile long muteUntilNs = 0;
    private int turnNo = 0;
    private FileWriter turnsCsv, perfCsv;

    private final float[] rawHistory = new float[MAX_UTT + PREROLL];  // unprocessed audio, for offline A/B renders
    private final OnnxGainPredictor neural;

    public VoiceAgent(Config cfg, Listener ui, WhisperAsr asr, LlmEngine llm, Speaker speaker, File sessionDir,
                      OnnxGainPredictor neural) {
        this.cfg = cfg; this.ui = ui; this.asr = asr; this.llm = llm; this.speaker = speaker; this.sessionDir = sessionDir;
        this.neural = neural;
        this.capture = new AudioCapture(ring, cfg.platformFx);
        ns.enabled = cfg.ownNs;
        if (neural != null && cfg.nsMode > 0) {
            try { ns.setPredictor(neural.newStream()); } catch (Exception e) { ui.onStatus("Neural NS unavailable: " + e); }
        }
        ns.mode = cfg.nsMode == 1 ? NoiseSuppressor.Mode.NEURAL : NoiseSuppressor.Mode.WIENER;
        ep.setTimeoutMs(cfg.timeoutMs);
    }

    double nowMs() { return (System.nanoTime() - t0) / 1e6; }

    public void start() throws IOException {
        sessionDir.mkdirs();
        turnsCsv = new FileWriter(new File(sessionDir, "turns.csv"));
        turnsCsv.write(TurnRecord.HEADER + "\n");
        perfCsv = new FileWriter(new File(sessionDir, "perf.csv"));
        perfCsv.write("second,mean_us,p50_us,p99_us,max_us,deadline_misses,ring_dropped\n");
        capture.start();
        ui.onStatus("Listening · " + capture.info + " · NS " + (cfg.ownNs ? nsName() : "off") + " · timeout " + cfg.timeoutMs + " ms");
        running = true;
        dsp = new Thread(this::dspLoop, "dsp");
        dsp.start();
    }

    /** Real-time loop: one 10 ms hop at a time. No allocation inside the loop. */
    private void dspLoop() {
        Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_AUDIO);
        float[] in = new float[HOP], out = new float[HOP];
        int seconds = 0;
        long lastMeter = 0;
        while (running) {
            if (!ring.readExact(in, 0, HOP)) { LockSupport.parkNanos(2_000_000L); continue; }
            long s = System.nanoTime();
            ns.process(in, out);
            double p = vad.process(ns.power(), ns.noise(), in);
            float[] keep = cfg.asrUsesEnhanced ? out : in;
            for (int i = 0; i < HOP; i++) {
                int at = (int) ((written + i) % history.length);
                history[at] = keep[i];
                rawHistory[at] = in[i];
            }
            written += HOP;
            long f = ep.frame();
            frameWallMs[(int) (f % frameWallMs.length)] = nowMs();
            boolean muted = System.nanoTime() < muteUntilNs || (speaker != null && speaker.speaking() && !cfg.bargeIn);
            Endpointer.Event ev = muted ? Endpointer.Event.NONE : ep.push(p);
            if (muted) { ep.reset(); ep.push(0.0); }
            if (ev == Endpointer.Event.SPEECH_START && cfg.bargeIn && speaker != null && speaker.speaking()) speaker.stop();
            if (ev == Endpointer.Event.TURN_END) onTurnEnd();
            long dt = System.nanoTime() - s;
            if (perf.add(dt)) {
                double[] st = perf.snapshot();
                try {
                    perfCsv.write(String.format(Locale.US, "%d,%.1f,%.1f,%.1f,%.1f,%d,%d\n", seconds++, st[0], st[1], st[2],
                            st[3], (int) st[4], ring.dropped()));
                    perfCsv.flush();
                } catch (IOException ignored) { }
            }
            if (s - lastMeter > 50_000_000L) { lastMeter = s; ui.onMeter(p, dt / 1e3, ep.inSpeech()); }
        }
    }

    private void onTurnEnd() {
        TurnRecord t = new TurnRecord();
        t.turn = ++turnNo;
        long startF = ep.startFrame() < 0 ? 0 : ep.startFrame();
        long endF = ep.lastSpeechFrame();
        t.speechStart = frameWallMs[(int) (startF % frameWallMs.length)];
        t.speechEnd = frameWallMs[(int) ((endF - 1) % frameWallMs.length)];
        t.endpoint = nowMs();
        t.nsOn = cfg.ownNs; t.platformFx = cfg.platformFx; t.timeoutMs = cfg.timeoutMs; t.llmBackend = llm.name();
        t.nsType = cfg.ownNs ? nsName() : "off";
        if (cfg.nsMode == 2)   // A/B: the next turn uses the other suppressor
            ns.mode = ns.mode == NoiseSuppressor.Mode.WIENER ? NoiseSuppressor.Mode.NEURAL : NoiseSuppressor.Mode.WIENER;
        // copy the utterance (pre-roll + speech + 200 ms tail) out of the history ring
        long endS = Math.min(written, endF * HOP + SR / 5);
        long startS = Math.max(Math.max(0, written - history.length + 1), startF * HOP - PREROLL);
        int n = (int) Math.min(MAX_UTT, endS - startS);
        float[] utt = new float[Math.max(n, 0)];
        float[] raw = new float[Math.max(n, 0)];
        for (int i = 0; i < utt.length; i++) {
            utt[i] = history[(int) ((startS + i) % history.length)];
            raw[i] = rawHistory[(int) ((startS + i) % history.length)];
        }
        t.audioMs = utt.length * 1000.0 / SR;
        worker.submit(() -> runTurn(t, utt, raw));
    }

    private void runTurn(TurnRecord t, float[] utt, float[] raw) {
        try {
            if (cfg.saveWavs) {
                Wav.write(new File(sessionDir, String.format(Locale.US, "turn%03d.wav", t.turn)).getPath(), utt, utt.length, SR);
                saveAbRenders(t.turn, raw);
            }
            ui.onStatus("Turn " + t.turn + ": recognising " + Math.round(t.audioMs) + " ms of audio…");
            double a0 = nowMs();
            t.transcript = asr == null ? "" : asr.transcribe(utt);
            t.asrDone = nowMs();
            t.asrMs = t.asrDone - a0;
            ui.onStatus("Turn " + t.turn + ": \"" + t.transcript + "\" → " + llm.name());
            final Object lock = new Object();
            final boolean[] finished = {false};
            llm.generate(t.transcript, new LlmEngine.Callback() {
                @Override public void onFirstToken() { t.llmFirstToken = nowMs(); }
                @Override public void onDone(String text, int tokens) {
                    t.llmDone = nowMs(); t.reply = text; t.llmTokens = tokens;
                    synchronized (lock) { finished[0] = true; lock.notifyAll(); }
                }
                @Override public void onError(Exception e) {
                    t.reply = "LLM error: " + e.getMessage();
                    synchronized (lock) { finished[0] = true; lock.notifyAll(); }
                }
            });
            synchronized (lock) { while (!finished[0]) lock.wait(60_000); }
            if (cfg.speak && speaker != null && speaker.ready() && !t.reply.isEmpty()) {
                pendingTts = t;
                ttsRequested = nowMs();
                speaker.speak(t.reply, "turn" + t.turn);
                synchronized (ttsLock) { long until = System.currentTimeMillis() + 5000;
                    while (Double.isNaN(t.ttsFirstAudio) && System.currentTimeMillis() < until) ttsLock.wait(100); }
            }
        } catch (Exception e) {
            t.reply = "error: " + e;
        }
        finishTurn(t);
    }

    private String nsName() {
        return ns.mode == NoiseSuppressor.Mode.NEURAL && neural != null ? "neural" : "wiener";
    }

    /** Offline A/B material: the same raw utterance through fresh Wiener and neural suppressors. */
    private void saveAbRenders(int turn, float[] raw) {
        try {
            Wav.write(new File(sessionDir, String.format(Locale.US, "turn%03d_raw.wav", turn)).getPath(), raw, raw.length, SR);
            for (int m = 0; m < (neural == null ? 1 : 2); m++) {
                NoiseSuppressor s = new NoiseSuppressor();
                if (m == 1) { s.setPredictor(neural.newStream()); s.mode = NoiseSuppressor.Mode.NEURAL; }
                float[] in = new float[HOP], o = new float[HOP], y = new float[raw.length];
                for (int i = 0; i + HOP <= raw.length; i += HOP) {
                    System.arraycopy(raw, i, in, 0, HOP);
                    s.process(in, o);
                    System.arraycopy(o, 0, y, i, HOP);
                }
                Wav.write(new File(sessionDir, String.format(Locale.US, "turn%03d_%s.wav", turn, m == 0 ? "wiener" : "neural")).getPath(),
                        y, y.length, SR);
            }
        } catch (Exception e) { ui.onStatus("A/B render failed: " + e); }
    }

    private final Object ttsLock = new Object();
    private volatile TurnRecord pendingTts;
    private volatile double ttsRequested;

    /** Called by the Speaker listener when the TTS engine starts producing audio. */
    public void onTtsStart() {
        TurnRecord t = pendingTts;
        if (t != null && Double.isNaN(t.ttsFirstAudio)) {
            t.ttsFirstAudio = nowMs();
            synchronized (ttsLock) { ttsLock.notifyAll(); }
        }
    }

    /** Called when TTS playback ends; keeps the mic muted 300 ms longer so the tail of the reply isn't heard as speech. */
    public void onTtsDone() { muteUntilNs = System.nanoTime() + 300_000_000L; }

    private synchronized void finishTurn(TurnRecord t) {
        try { turnsCsv.write(t.toCsv() + "\n"); turnsCsv.flush(); } catch (IOException ignored) { }
        ui.onTurn(t, waterfall(t));
    }

    static String waterfall(TurnRecord t) {
        StringBuilder sb = new StringBuilder();
        sb.append(String.format(Locale.US, "Turn %d  \"%s\"%n  → %s%n", t.turn, t.transcript, t.reply));
        add(sb, "end-of-turn wait", t.endpoint - t.speechEnd);
        add(sb, String.format(Locale.US, "ASR (%.0f ms audio, RTF %.2f)", t.audioMs, t.asrRtf()), t.asrDone - t.endpoint);
        add(sb, "LLM first token", t.llmFirstToken - t.asrDone);
        add(sb, "TTS first audio", t.ttsFirstAudio - t.llmFirstToken);
        add(sb, "TOTAL speech end → first audio", t.ttsFirstAudio - t.speechEnd);
        return sb.toString();
    }

    private static void add(StringBuilder sb, String name, double v) {
        if (!Double.isNaN(v)) sb.append(String.format(Locale.US, "  %-34s %7.0f ms%n", name, v));
    }

    public String perfSummary() {
        return String.format(Locale.US, "%d frames, %d deadline misses (>10 ms), worst %.2f ms, ring drops %d",
                perf.totalFrames(), perf.totalMisses(), perf.worstNanos() / 1e6, ring.dropped());
    }

    public void stop() {
        running = false;
        try { if (dsp != null) dsp.join(500); } catch (InterruptedException ignored) { }
        capture.stop();
        worker.shutdown();
        try { turnsCsv.close(); perfCsv.close(); } catch (IOException ignored) { }
    }
}
