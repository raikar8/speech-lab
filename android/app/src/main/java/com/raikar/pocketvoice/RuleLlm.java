package com.raikar.pocketvoice;

import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.Locale;

/** Fallback "LLM" so the pipeline works without a model file: a few rules plus an echo. Near-zero latency. */
public final class RuleLlm implements LlmEngine {
    @Override public String name() { return "rule-based fallback (no LLM model found)"; }

    @Override
    public void generate(String userText, Callback cb) {
        cb.onFirstToken();
        String t = userText.toLowerCase(Locale.US);
        String reply;
        if (t.contains("time")) reply = "It is " + new SimpleDateFormat("h:mm a", Locale.US).format(new Date()) + ".";
        else if (t.contains("hello") || t.contains("hi ")) reply = "Hello! I can hear you clearly.";
        else if (t.isEmpty()) reply = "Sorry, I didn't catch that.";
        else reply = "You said: " + userText;
        cb.onDone(reply, reply.split(" ").length);
    }
}
