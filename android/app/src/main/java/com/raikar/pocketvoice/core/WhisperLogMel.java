package com.raikar.pocketvoice.core;

/**
 * Whisper's log-mel front-end, re-implemented to match Hugging Face's WhisperFeatureExtractor: pad/trim to 30 s of
 * 16 kHz audio, centred STFT (reflect padding) with a 400-sample periodic Hann window and hop 160, power spectrum,
 * 80 Slaney-scale mel filters with Slaney normalisation (0–8 kHz), log10 with a 1e-10 floor, clamp to (max − 8),
 * then (x + 4) / 4. Output layout: [80][3000] flattened row-major (mel-major), as the encoder expects.
 * Frames whose window lies entirely in the zero padding are filled with the value of digital silence directly.
 */
public final class WhisperLogMel {
    public static final int SR = 16000, N_FFT = 400, HOP = 160, N_MELS = 80, N_SAMPLES = 480000, N_FRAMES = 3000;
    private static final int BINS = N_FFT / 2 + 1;
    private final double[][] filters = melFilters(N_MELS, N_FFT, SR, 0, 8000);
    private final double[] window = new double[N_FFT];
    private final Fft fft = new Fft(N_FFT);

    public WhisperLogMel() {
        for (int i = 0; i < N_FFT; i++) window[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / N_FFT);
    }

    public float[] compute(float[] audio) {
        int len = Math.min(audio.length, N_SAMPLES);
        double[] x = new double[N_SAMPLES + N_FFT];  // centred: N_FFT/2 reflect padding on each side
        int pad = N_FFT / 2;
        for (int i = 0; i < N_SAMPLES; i++) x[pad + i] = i < len ? audio[i] : 0.0;
        for (int i = 1; i <= pad; i++) {               // reflect (excludes the edge sample)
            x[pad - i] = x[pad + i];
            x[pad + N_SAMPLES - 1 + i] = x[pad + N_SAMPLES - 1 - i];
        }
        double[][] logmel = new double[N_MELS][N_FRAMES];
        double[] re = new double[N_FFT], im = new double[N_FFT], pw = new double[BINS];
        int lastActive = Math.min(N_FRAMES - 1, (len + pad) / HOP + 1);
        double silent = Math.log10(1e-10);
        double maxVal = -Double.MAX_VALUE;
        for (int f = 0; f < N_FRAMES; f++) {
            boolean active = f <= lastActive || f >= N_FRAMES - 3;
            if (!active) {
                for (int m = 0; m < N_MELS; m++) logmel[m][f] = silent;
                maxVal = Math.max(maxVal, silent);
                continue;
            }
            int s = f * HOP;
            for (int i = 0; i < N_FFT; i++) { re[i] = x[s + i] * window[i]; im[i] = 0; }
            fft.forward(re, im);
            for (int k = 0; k < BINS; k++) pw[k] = re[k] * re[k] + im[k] * im[k];
            for (int m = 0; m < N_MELS; m++) {
                double e = 0;
                double[] fl = filters[m];
                for (int k = 0; k < BINS; k++) e += fl[k] * pw[k];
                double v = Math.log10(Math.max(e, 1e-10));
                logmel[m][f] = v;
                if (v > maxVal) maxVal = v;
            }
        }
        float[] out = new float[N_MELS * N_FRAMES];
        double floor = maxVal - 8.0;
        for (int m = 0; m < N_MELS; m++)
            for (int f = 0; f < N_FRAMES; f++)
                out[m * N_FRAMES + f] = (float) ((Math.max(logmel[m][f], floor) + 4.0) / 4.0);
        return out;
    }

    // --- Slaney mel scale (linear below 1 kHz, log above), as in librosa / HF -----------------------------------
    static double hzToMel(double f) {
        double fsp = 200.0 / 3, minLogHz = 1000.0, minLogMel = minLogHz / fsp, logstep = Math.log(6.4) / 27.0;
        return f < minLogHz ? f / fsp : minLogMel + Math.log(f / minLogHz) / logstep;
    }

    static double melToHz(double m) {
        double fsp = 200.0 / 3, minLogHz = 1000.0, minLogMel = minLogHz / fsp, logstep = Math.log(6.4) / 27.0;
        return m < minLogMel ? m * fsp : minLogHz * Math.exp(logstep * (m - minLogMel));
    }

    static double[][] melFilters(int nMels, int nFft, int sr, double fmin, double fmax) {
        int bins = nFft / 2 + 1;
        double[] fftFreqs = new double[bins];
        for (int k = 0; k < bins; k++) fftFreqs[k] = k * (double) sr / nFft;
        double[] pts = new double[nMels + 2];
        double mMin = hzToMel(fmin), mMax = hzToMel(fmax);
        for (int i = 0; i < nMels + 2; i++) pts[i] = melToHz(mMin + (mMax - mMin) * i / (nMels + 1));
        double[][] w = new double[nMels][bins];
        for (int m = 0; m < nMels; m++) {
            double lo = pts[m], c = pts[m + 1], hi = pts[m + 2];
            double enorm = 2.0 / (hi - lo);
            for (int k = 0; k < bins; k++) {
                double up = (fftFreqs[k] - lo) / (c - lo), down = (hi - fftFreqs[k]) / (hi - c);
                w[m][k] = Math.max(0, Math.min(up, down)) * enorm;
            }
        }
        return w;
    }
}
