package com.raikar.pocketvoice.core;

import java.util.Arrays;

/**
 * Real-time health of the front-end: per-frame compute time and deadline misses, aggregated per window
 * (e.g. 100 frames = 1 s). Pre-allocated; safe for the processing thread.
 */
public final class PerfStats {
    private final long[] samples;
    private final long deadlineNanos;
    private int n = 0;
    private long totalFrames = 0, totalMisses = 0, worst = 0;
    private final long[] sorted;

    public PerfStats(int window, long deadlineNanos) {
        samples = new long[window];
        sorted = new long[window];
        this.deadlineNanos = deadlineNanos;
    }

    /** Record one frame. Returns true if the window is full (call {@link #snapshot} then). */
    public boolean add(long nanos) {
        samples[n++] = nanos;
        totalFrames++;
        if (nanos > deadlineNanos) totalMisses++;
        worst = Math.max(worst, nanos);
        return n == samples.length;
    }

    /** {mean_us, p50_us, p99_us, max_us, misses} for the current window, then resets the window. */
    public double[] snapshot() {
        System.arraycopy(samples, 0, sorted, 0, n);
        Arrays.sort(sorted, 0, n);
        double mean = 0;
        int miss = 0;
        for (int i = 0; i < n; i++) { mean += sorted[i]; if (sorted[i] > deadlineNanos) miss++; }
        mean /= Math.max(1, n);
        double[] r = {mean / 1e3, sorted[(int) (0.5 * (n - 1))] / 1e3, sorted[(int) (0.99 * (n - 1))] / 1e3,
                sorted[n - 1] / 1e3, miss};
        n = 0;
        return r;
    }

    public long totalFrames() { return totalFrames; }
    public long totalMisses() { return totalMisses; }
    public long worstNanos() { return worst; }
}
