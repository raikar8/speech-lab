package com.raikar.pocketvoice.core;

/**
 * Greedy autoregressive decoding loop for Whisper-style encoder–decoders, independent of the inference runtime.
 * The runtime supplies {@link Step#lastLogits}: the logits of the final position for a given prefix of token ids.
 * Rules: never emit timestamp or other special tokens except end-of-text; stop at end-of-text or maxTokens; stop on a
 * 4-gram repetition loop (a classic Whisper failure on noise).
 */
public final class GreedyDecoder {
    public interface Step { float[] lastLogits(long[] ids) throws Exception; }

    public static final class Result {
        public int[] tokens; public int count; public long firstTokenNanos; public boolean looped;
    }

    public static Result decode(Step step, long[] prompt, int eot, int firstSpecial, int maxTokens) throws Exception {
        long[] ids = new long[prompt.length + maxTokens];
        System.arraycopy(prompt, 0, ids, 0, prompt.length);
        int len = prompt.length;
        Result r = new Result();
        r.tokens = new int[maxTokens];
        long t0 = System.nanoTime();
        for (int s = 0; s < maxTokens; s++) {
            float[] logits = step.lastLogits(java.util.Arrays.copyOf(ids, len));
            int best = -1;
            float bestV = -Float.MAX_VALUE;
            for (int v = 0; v < logits.length; v++) {
                if (v >= firstSpecial && v != eot) continue;
                if (logits[v] > bestV) { bestV = logits[v]; best = v; }
            }
            if (s == 0) r.firstTokenNanos = System.nanoTime() - t0;
            if (best == eot || best < 0) break;
            ids[len++] = best;
            r.tokens[r.count++] = best;
            if (r.count >= 8 && repeats(r.tokens, r.count, 4)) { r.looped = true; r.count -= 4; break; }
        }
        return r;
    }

    static boolean repeats(int[] t, int n, int k) {
        for (int i = 0; i < k; i++) if (t[n - 1 - i] != t[n - 1 - k - i]) return false;
        return true;
    }
}
