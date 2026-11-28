package com.raikar.pocketvoice;

import android.content.Context;

import com.google.mediapipe.tasks.genai.llminference.LlmInference;

/**
 * On-device LLM through MediaPipe LLM Inference (LiteRT). Put a Gemma .task file (e.g. Gemma 3 1B int4) at
 * files/models/llm/model.task. Streaming callbacks give the time to first token.
 */
public final class MediaPipeLlm implements LlmEngine {
    private final LlmInference llm;

    public MediaPipeLlm(Context ctx, String modelPath) {
        LlmInference.LlmInferenceOptions opts = LlmInference.LlmInferenceOptions.builder()
                .setModelPath(modelPath)
                .setMaxTokens(512)
                .build();
        llm = LlmInference.createFromOptions(ctx, opts);
    }

    @Override public String name() { return "MediaPipe LLM (on-device)"; }

    @Override
    public void generate(String userText, Callback cb) {
        String prompt = "<start_of_turn>user\n" + SYSTEM + "\n\n" + userText + "<end_of_turn>\n<start_of_turn>model\n";
        final StringBuilder sb = new StringBuilder();
        final boolean[] first = {true};
        final int[] chunks = {0};
        try {
            llm.generateResponseAsync(prompt, (partial, done) -> {
                if (partial != null && !partial.isEmpty()) {
                    if (first[0]) { first[0] = false; cb.onFirstToken(); }
                    sb.append(partial);
                    chunks[0]++;
                }
                if (done) cb.onDone(sb.toString().trim(), chunks[0]);
            });
        } catch (Exception e) {
            cb.onError(e);
        }
    }

    @Override public void close() { llm.close(); }
}
