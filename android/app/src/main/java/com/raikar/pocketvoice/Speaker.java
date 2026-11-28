package com.raikar.pocketvoice;

import android.content.Context;
import android.speech.tts.TextToSpeech;
import android.speech.tts.UtteranceProgressListener;

import java.util.Locale;

/** Android TextToSpeech with callbacks for first audio (onStart) and completion. */
public final class Speaker implements AutoCloseable {
    public interface Listener { void onStart(String id); void onDone(String id); }

    private TextToSpeech tts;
    private volatile boolean ready = false;
    private volatile boolean speaking = false;

    public Speaker(Context ctx, Listener l) {
        tts = new TextToSpeech(ctx, this::onInit);
        tts.setOnUtteranceProgressListener(new UtteranceProgressListener() {
            @Override public void onStart(String id) { speaking = true; l.onStart(id); }
            @Override public void onDone(String id) { speaking = false; l.onDone(id); }
            @Override public void onError(String id) { speaking = false; l.onDone(id); }
        });
    }

    private void onInit(int status) {
        ready = status == TextToSpeech.SUCCESS;
        if (ready) tts.setLanguage(Locale.US);
    }

    public boolean ready() { return ready; }
    public boolean speaking() { return speaking; }

    public void speak(String text, String id) {
        if (ready) tts.speak(text, TextToSpeech.QUEUE_FLUSH, null, id);
    }

    public void stop() { tts.stop(); speaking = false; }

    @Override public void close() { tts.shutdown(); }
}
