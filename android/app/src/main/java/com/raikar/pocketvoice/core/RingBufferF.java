package com.raikar.pocketvoice.core;

/**
 * Single-producer single-consumer ring buffer of float samples. The capture thread only advances {@code writePos},
 * the processing thread only advances {@code readPos}; both are volatile longs, so no locks are needed and the audio
 * callback never blocks. Storage is allocated once.
 */
public final class RingBufferF {
    private final float[] buf;
    private final int cap;
    private volatile long writePos = 0, readPos = 0;
    private volatile long dropped = 0;

    public RingBufferF(int capacity) { buf = new float[capacity]; cap = capacity; }

    public int available() { return (int) (writePos - readPos); }
    public int space() { return cap - available(); }
    public long dropped() { return dropped; }

    /** Producer side. Writes as much as fits; counts the rest as dropped (overrun). */
    public int write(float[] x, int off, int len) {
        int n = Math.min(len, space());
        long w = writePos;
        for (int i = 0; i < n; i++) buf[(int) ((w + i) % cap)] = x[off + i];
        writePos = w + n;
        if (n < len) dropped += len - n;
        return n;
    }

    /** Consumer side. Reads exactly {@code len} samples if available; returns false (and reads nothing) otherwise. */
    public boolean readExact(float[] out, int off, int len) {
        if (available() < len) return false;
        long r = readPos;
        for (int i = 0; i < len; i++) out[off + i] = buf[(int) ((r + i) % cap)];
        readPos = r + len;
        return true;
    }
}
