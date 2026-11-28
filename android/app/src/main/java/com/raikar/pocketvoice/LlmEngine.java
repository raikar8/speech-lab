package com.raikar.pocketvoice;

/** A text LLM stage. Implementations call back on a worker thread. */
public interface LlmEngine extends AutoCloseable {
    interface Callback {
        void onFirstToken();
        void onDone(String text, int approxTokens);
        void onError(Exception e);
    }

    String name();

    void generate(String userText, Callback cb);

    @Override
    default void close() { }

    /** Keeps replies short: a voice agent should answer in one or two sentences. */
    String SYSTEM = "You are a helpful voice assistant running on a phone. Reply in one or two short spoken sentences.";
}
