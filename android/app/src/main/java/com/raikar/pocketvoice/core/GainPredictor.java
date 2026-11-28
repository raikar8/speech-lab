package com.raikar.pocketvoice.core;

/**
 * A stateful per-frame band-gain model (the neural noise suppressor's network). Implementations must keep their own
 * recurrent state between calls; {@link #reset()} clears it. The Android app implements this with ONNX Runtime
 * (OnnxGainPredictor); tests use a replay of reference gains.
 */
public interface GainPredictor {
    /** @param features {@link BandGains#N_FEAT} values for this frame; @param gainsOut {@link BandGains#NB} gains in [0, 1]. */
    void predict(float[] features, float[] gainsOut);

    void reset();
}
