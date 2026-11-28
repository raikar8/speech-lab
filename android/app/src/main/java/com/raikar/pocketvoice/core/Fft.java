package com.raikar.pocketvoice.core;

/**
 * Mixed-radix complex FFT for any length whose prime factors are 2, 3 and 5 (e.g. 320, 400, 512).
 * Pre-computes twiddles once; {@link #forward} works in place on separate re/im arrays and allocates nothing,
 * so it is safe to call from a real-time processing thread.
 */
public final class Fft {
    private final int n;
    private final int[] factors;
    private final double[] cos, sin;      // twiddles e^{-j2πk/n}
    private final double[] tmpRe, tmpIm;  // scratch (same length)
    private final double[] br = new double[5], bi = new double[5];  // butterfly scratch (max radix 5)

    public Fft(int n) {
        this.n = n;
        int m = n, count = 0;
        int[] f = new int[32];
        for (int p : new int[]{4, 2, 3, 5}) {
            while (m % p == 0) { f[count++] = p; m /= p; }
        }
        if (m != 1) throw new IllegalArgumentException("FFT size must factor into 2, 3, 5: " + n);
        factors = java.util.Arrays.copyOf(f, count);
        cos = new double[n];
        sin = new double[n];
        for (int k = 0; k < n; k++) {
            cos[k] = Math.cos(-2 * Math.PI * k / n);
            sin[k] = Math.sin(-2 * Math.PI * k / n);
        }
        tmpRe = new double[n];
        tmpIm = new double[n];
    }

    public int size() { return n; }

    /** In-place forward DFT: X[k] = Σ x[t]·e^{-j2πkt/n}. */
    public void forward(double[] re, double[] im) {
        System.arraycopy(re, 0, tmpRe, 0, n);
        System.arraycopy(im, 0, tmpIm, 0, n);
        rec(tmpRe, tmpIm, 0, 1, re, im, 0, n, 0);
    }

    // Decimation in time: input x[in0 + stride*t], t < len; output written to out[out0 .. out0+len).
    private void rec(double[] xr, double[] xi, int in0, int stride, double[] or, double[] oi, int out0, int len, int fi) {
        if (len == 1) { or[out0] = xr[in0]; oi[out0] = xi[in0]; return; }
        int p = factors[fi];
        int m = len / p;
        for (int q = 0; q < p; q++) rec(xr, xi, in0 + q * stride, stride * p, or, oi, out0 + q * m, m, fi + 1);
        int tw = n / len;                     // twiddle step for this level
        for (int k = 0; k < m; k++) {
            for (int q = 0; q < p; q++) {     // apply twiddles W_len^{qk}
                int idx = out0 + q * m + k;
                int t = (q * k * tw) % n;
                double c = cos[t], s = sin[t];
                br[q] = or[idx] * c - oi[idx] * s;
                bi[q] = or[idx] * s + oi[idx] * c;
            }
            for (int r = 0; r < p; r++) {     // size-p DFT of the butterflies
                double sr = 0, si = 0;
                for (int q = 0; q < p; q++) {
                    int t = (int) (((long) q * r * m * tw) % n);
                    double c = cos[t], s = sin[t];
                    sr += br[q] * c - bi[q] * s;
                    si += br[q] * s + bi[q] * c;
                }
                or[out0 + r * m + k] = sr;
                oi[out0 + r * m + k] = si;
            }
        }
    }

    /** In-place inverse DFT (includes the 1/n scale). */
    public void inverse(double[] re, double[] im) {
        for (int i = 0; i < n; i++) im[i] = -im[i];
        forward(re, im);
        for (int i = 0; i < n; i++) { re[i] /= n; im[i] = -im[i] / n; }
    }
}
