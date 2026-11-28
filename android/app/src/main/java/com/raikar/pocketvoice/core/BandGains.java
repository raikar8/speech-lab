package com.raikar.pocketvoice.core;

/**
 * Band layout, features and gain interpolation of the neural noise suppressor — the Java twin of
 * {@code speechprep/neural_ns.py} (24 triangular bands over the 161 bins of a 320-point FFT at 16 kHz).
 * Band energy = W·power; bin gain = Wᵀ·band gain, where every bin's weights sum to 1. Allocation-free after
 * construction.
 */
public final class BandGains {
    public static final int[] CORNERS = {0, 2, 4, 6, 8, 10, 12, 14, 16, 19, 22, 26, 30, 35, 40, 46, 53, 61, 70, 82, 96,
            112, 134, 160};
    public static final int NB = CORNERS.length, N_FEAT = 2 * NB;
    public static final double LOG_OFFSET = 1.0, LOG_SCALE = 3.0, EPS = 1e-8;
    private final int bins;
    private final double[] energy = new double[NB];
    private final float[] prev = new float[NB];

    public BandGains(int bins) {
        if (bins != CORNERS[NB - 1] + 1) throw new IllegalArgumentException("band layout expects " + (CORNERS[NB - 1] + 1) + " bins");
        this.bins = bins;
    }

    /** Normalised log band energies followed by their change from the previous frame. */
    public void features(double[] power, float[] featuresOut) {
        java.util.Arrays.fill(energy, 0.0);
        for (int i = 0; i < NB - 1; i++) {
            int a = CORNERS[i], b = CORNERS[i + 1];
            for (int j = a; j < b; j++) {
                double frac = (double) (j - a) / (b - a);
                energy[i] += (1 - frac) * power[j];
                energy[i + 1] += frac * power[j];
            }
        }
        energy[NB - 1] += power[CORNERS[NB - 1]];
        for (int i = 0; i < NB; i++) {
            float f = (float) ((Math.log10(energy[i] + EPS) + LOG_OFFSET) / LOG_SCALE);
            featuresOut[i] = f;
            featuresOut[NB + i] = f - prev[i];
            prev[i] = f;
        }
    }

    /** Interpolate band gains to per-bin gains, with a floor. */
    public void interpolate(float[] bandGains, double gMin, double[] gainOut) {
        for (int i = 0; i < NB - 1; i++) {
            int a = CORNERS[i], b = CORNERS[i + 1];
            for (int j = a; j < b; j++) {
                double frac = (double) (j - a) / (b - a);
                gainOut[j] = Math.max((1 - frac) * bandGains[i] + frac * bandGains[i + 1], gMin);
            }
        }
        gainOut[bins - 1] = Math.max(bandGains[NB - 1], gMin);
    }

    public void reset() { java.util.Arrays.fill(prev, 0f); }
}
