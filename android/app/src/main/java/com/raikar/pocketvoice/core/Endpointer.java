package com.raikar.pocketvoice.core;

/**
 * Streaming segmenter (week 5): onset/offset hysteresis, minimum speech duration, and a silence timeout that ends
 * the turn. One call per 10 ms frame; O(1) per frame. Events are reported in frame indices.
 */
public final class Endpointer {
    public enum Event { NONE, SPEECH_START, TURN_END, DISCARDED }

    public double on = 0.6, off = 0.4;
    public int minSpeechFrames = 15, silenceTimeoutFrames = 60;
    private long t = 0, start = -1, lastSpeech = -1;
    private int low = 0;

    public void setTimeoutMs(int ms) { silenceTimeoutFrames = Math.max(1, ms / 10); }

    public boolean inSpeech() { return start >= 0; }
    public long startFrame() { return start; }
    /** Frame index just after the last frame judged as speech (the true end of speech, before the timeout). */
    public long lastSpeechFrame() { return lastSpeech; }
    public long frame() { return t; }

    public Event push(double p) {
        Event ev = Event.NONE;
        if (start < 0) {
            if (p >= on) { start = t; lastSpeech = t + 1; low = 0; ev = Event.SPEECH_START; }
        } else if (p < off) {
            low++;
            if (low >= silenceTimeoutFrames) {
                ev = (lastSpeech - start >= minSpeechFrames) ? Event.TURN_END : Event.DISCARDED;
                start = -1;
            }
        } else {
            low = 0;
            lastSpeech = t + 1;
        }
        t++;
        return ev;
    }

    public void reset() { start = -1; low = 0; }
}
