package com.raikar.pocketvoice.core;

/**
 * Statistical-model VAD (week 4) on the noise suppressor's power spectrum and noise estimate: mean Sohn
 * log-likelihood ratio over 250–4000 Hz with decision-directed SNR, mapped to a probability with a logistic, plus an
 * energy floor so digital silence never counts as speech.
 */
public final class Vad {
    private final int lo, hi;
    private final double[] gPrev, gamPrev;
    public double alpha = 0.95, center = 0.6, slope = 4.0, minEnergyDb = -65;
    /** Frames at start-up during which the noise estimate settles and the VAD reports no speech (30 = 300 ms). */
    public int warmupFrames = 30;
    private long frames = 0;
    private double lastLlr, lastEnergyDb;

    public Vad(int bins, int sampleRate, int nFft) {
        lo = Math.max(1, (int) Math.round(250.0 * nFft / sampleRate));
        hi = Math.min(bins - 1, (int) Math.round(4000.0 * nFft / sampleRate));
        gPrev = new double[bins];
        gamPrev = new double[bins];
        java.util.Arrays.fill(gPrev, 1.0);
        java.util.Arrays.fill(gamPrev, 1.0);
    }

    public double llr() { return lastLlr; }
    public double energyDb() { return lastEnergyDb; }

    /** @return speech probability for this frame. */
    public double process(double[] power, double[] noise, float[] frame) {
        double s = 0;
        for (int k = lo; k <= hi; k++) {
            double gamma = Math.min(power[k] / noise[k], 1e4);
            double xi = Math.max(alpha * gPrev[k] * gPrev[k] * gamPrev[k] + (1 - alpha) * Math.max(gamma - 1, 0), 1e-3);
            s += gamma * xi / (1 + xi) - Math.log1p(xi);
            gPrev[k] = xi / (1 + xi);
            gamPrev[k] = gamma;
        }
        lastLlr = s / (hi - lo + 1);
        double e = 0;
        for (float v : frame) e += v * v;
        lastEnergyDb = 10 * Math.log10(e / frame.length + 1e-12);
        if (frames++ < warmupFrames || lastEnergyDb < minEnergyDb) return 0.0;
        return 1.0 / (1.0 + Math.exp(-slope * (lastLlr - center)));
    }
}
