package com.raikar.pocketvoice.core;

/**
 * Streaming single-channel noise suppressor (week 13): 20 ms sqrt-Hann STFT with 10 ms hop at 16 kHz,
 * minimum-statistics noise tracking (running average during the first second), decision-directed a-priori SNR and a floored Wiener gain, weighted overlap-add.
 * In {@link Mode#NEURAL} the same framing feeds 24 band features to a {@link GainPredictor} (the second capstone's
 * RNNoise-style network) and the predicted band gains replace the Wiener gains; the noise tracker keeps running so the
 * VAD sees the same noise estimate in both modes.
 *
 * Real-time contract: {@link #process} takes exactly HOP samples and returns HOP samples, allocates nothing, and
 * carries all state (input history, overlap-add tail, noise and SNR estimates) between calls. Algorithmic latency is
 * WIN − HOP = 10 ms of buffering plus one hop of framing.
 * After each call, {@link #power()} and {@link #noise()} expose this frame's power spectrum and noise estimate so the
 * VAD can reuse them without a second FFT.
 */
public final class NoiseSuppressor {
    public static final int WIN = 320, HOP = 160, BINS = WIN / 2 + 1;
    private final Fft fft = new Fft(WIN);
    private final double[] win = new double[WIN];
    private final double[] re = new double[WIN], im = new double[WIN];
    private final float[] history = new float[WIN];
    private final double[] ola = new double[WIN];
    private final double[] power = new double[BINS], noise = new double[BINS], smooth = new double[BINS];
    private final double[] a2prev = new double[BINS], gain = new double[BINS], startSum = new double[BINS];
    private final double[][] minBuf;
    private final int minWin;
    private long frames = 0;
    public double alpha = 0.98, gMin = Math.pow(10, -15 / 20.0), bias = 1.5;
    public boolean enabled = true;

    public enum Mode { WIENER, NEURAL }

    public volatile Mode mode = Mode.WIENER;
    private GainPredictor predictor;
    private final BandGains bands = new BandGains(BINS);
    private final float[] feats = new float[BandGains.N_FEAT], bandGain = new float[BandGains.NB];
    private long predictNs;
    private Mode lastMode = Mode.WIENER;

    /** Attach the neural gain model (null detaches it; NEURAL mode then falls back to Wiener). */
    public void setPredictor(GainPredictor p) { predictor = p; }

    /** Nanoseconds spent in the neural predictor during the last {@link #process} call (0 in Wiener mode). */
    public long lastPredictNanos() { return predictNs; }

    public NoiseSuppressor() { this(120); }

    /** @param minWindowFrames minimum-statistics search window in frames (120 = 1.2 s). */
    public NoiseSuppressor(int minWindowFrames) {
        for (int i = 0; i < WIN; i++) win[i] = Math.sqrt(0.5 - 0.5 * Math.cos(2 * Math.PI * i / WIN));
        minWin = minWindowFrames;
        minBuf = new double[minWin][BINS];
        for (double[] row : minBuf) java.util.Arrays.fill(row, Double.MAX_VALUE);
    }

    public double[] power() { return power; }
    public double[] noise() { return noise; }
    public double[] gain() { return gain; }
    public float[] features() { return feats; }

    public void process(float[] in, float[] out) {
        System.arraycopy(history, HOP, history, 0, WIN - HOP);
        System.arraycopy(in, 0, history, WIN - HOP, HOP);
        for (int i = 0; i < WIN; i++) { re[i] = history[i] * win[i]; im[i] = 0; }
        fft.forward(re, im);
        for (int k = 0; k < BINS; k++) {
            power[k] = re[k] * re[k] + im[k] * im[k];
            smooth[k] = frames <= 1 ? power[k] : 0.85 * smooth[k] + 0.15 * power[k];
        }
        if (frames >= 15) {  // skip the half-empty first frame and the smoothing transient in the minimum search
            double[] slot = minBuf[(int) (frames % minWin)];
            System.arraycopy(smooth, 0, slot, 0, BINS);
        }
        for (int k = 0; k < BINS; k++) {
            if (frames >= 1 && frames < minWin) {
                // start-up: until the minimum-search window is full, assume the first second is mostly noise and
                // use the running average (the minimum of a few noisy frames would badly underestimate the noise)
                startSum[k] += power[k];
                noise[k] = Math.max(startSum[k] / frames, 1e-12);
                continue;
            }
            double m = Double.MAX_VALUE;
            for (int j = 0; j < minWin; j++) m = Math.min(m, minBuf[j][k]);
            noise[k] = Math.max(bias * m, 1e-12);
        }
        double xiMin = Math.pow(10, -25 / 10.0);
        for (int k = 0; k < BINS; k++) {
            double gamma = power[k] / noise[k];
            double xi = Math.max(alpha * a2prev[k] / noise[k] + (1 - alpha) * Math.max(gamma - 1, 0), xiMin);
            double g = enabled ? Math.max(xi / (1 + xi), gMin) : 1.0;
            gain[k] = g;
            a2prev[k] = g * g * power[k];
        }
        // features are updated every frame (so the delta feature is valid when switching modes mid-stream)
        bands.features(power, feats);
        predictNs = 0;
        Mode m = mode;
        if (m != lastMode && m == Mode.NEURAL && predictor != null) predictor.reset();   // start the GRU fresh
        lastMode = m;
        if (enabled && m == Mode.NEURAL && predictor != null) {
            long t = System.nanoTime();
            predictor.predict(feats, bandGain);
            predictNs = System.nanoTime() - t;
            bands.interpolate(bandGain, gMin, gain);
        }
        // apply gain to the full (Hermitian) spectrum
        for (int k = 0; k < WIN; k++) {
            int b = k <= WIN / 2 ? k : WIN - k;
            re[k] *= gain[b];
            im[k] *= gain[b];
        }
        fft.inverse(re, im);
        for (int i = 0; i < WIN; i++) ola[i] += re[i] * win[i];
        for (int i = 0; i < HOP; i++) out[i] = (float) ola[i];
        System.arraycopy(ola, HOP, ola, 0, WIN - HOP);
        java.util.Arrays.fill(ola, WIN - HOP, WIN, 0.0);
        frames++;
    }
}
