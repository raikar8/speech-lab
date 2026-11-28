package com.raikar.pocketvoice;

import android.Manifest;
import android.app.Activity;
import android.content.ContentValues;
import android.content.pm.PackageManager;
import android.graphics.Typeface;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.provider.MediaStore;
import android.view.WindowManager;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.SeekBar;
import android.widget.TextView;

import java.io.File;
import java.io.OutputStream;
import java.nio.file.Files;
import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.Locale;

import com.raikar.pocketvoice.core.TurnRecord;

/**
 * Pocket Voice Agent — Speech Lab capstone. A minimal, dependency-free UI around {@link VoiceAgent}.
 * Model files live in the app's external files directory (see README):
 *   files/models/whisper/{encoder_model.onnx, decoder_model.onnx, vocab.json, added_tokens.json}
 *   files/models/llm/model.task   (optional, MediaPipe LLM Inference)
 */
public final class MainActivity extends Activity implements VoiceAgent.Listener {
    private TextView status, log, meterText;
    private ProgressBar meter;
    private Button startBtn, exportBtn;
    private CheckBox ownNs, platformFx, asrEnhanced, speak, saveWavs, bargeIn;
    private android.widget.RadioGroup nsMode;
    private OnnxGainPredictor neural;
    private SeekBar timeout;
    private TextView timeoutLabel;
    private VoiceAgent agent;
    private WhisperAsr asr;
    private LlmEngine llm;
    private Speaker speaker;
    private File sessionDir;

    @Override
    protected void onCreate(Bundle b) {
        super.onCreate(b);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        int pad = (int) (16 * getResources().getDisplayMetrics().density);
        root.setPadding(pad, pad, pad, pad);
        TextView title = new TextView(this);
        title.setText("Pocket Voice Agent");
        title.setTextSize(22);
        root.addView(title);
        status = new TextView(this);
        root.addView(status);
        ownNs = box(root, "Own noise suppressor (weeks 13–15)", true);
        nsMode = new android.widget.RadioGroup(this);
        String[] modes = {"Wiener (decision-directed, week 13)", "Neural (RNNoise-style, capstone 2)", "A/B: alternate every turn"};
        for (int i = 0; i < modes.length; i++) {
            android.widget.RadioButton rb = new android.widget.RadioButton(this);
            rb.setText(modes[i]);
            rb.setId(1000 + i);
            nsMode.addView(rb);
        }
        nsMode.check(1000);
        root.addView(nsMode);
        platformFx = box(root, "Platform AEC/NS/AGC (VOICE_COMMUNICATION source)", false);
        asrEnhanced = box(root, "Feed ASR the enhanced audio (else raw)", true);
        speak = box(root, "Speak replies (Android TTS)", true);
        bargeIn = box(root, "Allow barge-in (stop TTS when you talk)", false);
        saveWavs = box(root, "Save each utterance as WAV (+ raw / Wiener / neural renders for A/B listening)", false);
        timeoutLabel = new TextView(this);
        root.addView(timeoutLabel);
        timeout = new SeekBar(this);
        timeout.setMax(26);   // 200..1500 ms in 50 ms steps
        timeout.setProgress(10);
        timeout.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            public void onProgressChanged(SeekBar s, int p, boolean u) { timeoutLabel.setText("End-of-turn silence timeout: " + timeoutMs() + " ms"); }
            public void onStartTrackingTouch(SeekBar s) { }
            public void onStopTrackingTouch(SeekBar s) { }
        });
        timeoutLabel.setText("End-of-turn silence timeout: " + timeoutMs() + " ms");
        root.addView(timeout);
        meter = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        meter.setMax(100);
        root.addView(meter);
        meterText = new TextView(this);
        root.addView(meterText);
        startBtn = new Button(this);
        startBtn.setText("Start session");
        startBtn.setOnClickListener(v -> toggle());
        root.addView(startBtn);
        exportBtn = new Button(this);
        exportBtn.setText("Copy last session CSVs to Downloads");
        exportBtn.setOnClickListener(v -> export());
        root.addView(exportBtn);
        log = new TextView(this);
        log.setTypeface(Typeface.MONOSPACE);
        log.setTextSize(12);
        root.addView(log);
        ScrollView sv = new ScrollView(this);
        sv.addView(root);
        setContentView(sv);
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED)
            requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO}, 1);
        speaker = new Speaker(this, new Speaker.Listener() {
            public void onStart(String id) { if (agent != null) agent.onTtsStart(); }
            public void onDone(String id) { if (agent != null) agent.onTtsDone(); }
        });
        new Thread(this::loadModels, "load-models").start();
    }

    private CheckBox box(LinearLayout root, String label, boolean on) {
        CheckBox c = new CheckBox(this);
        c.setText(label);
        c.setChecked(on);
        root.addView(c);
        return c;
    }

    private int timeoutMs() { return 200 + 50 * timeout.getProgress(); }

    private void loadModels() {
        File base = new File(getExternalFilesDir(null), "models");
        File wdir = new File(base, "whisper");
        StringBuilder sb = new StringBuilder();
        try {
            if (WhisperAsr.available(wdir)) {
                long t = System.nanoTime();
                asr = new WhisperAsr(wdir, 4);
                sb.append(String.format(Locale.US, "Whisper loaded (%.1f s). ", (System.nanoTime() - t) / 1e9));
            } else {
                wdir.mkdirs();
                sb.append("Whisper model missing: copy ").append(String.join(", ", WhisperAsr.FILES)).append(" to ")
                  .append(wdir.getAbsolutePath()).append(". ");
            }
        } catch (Exception e) { sb.append("Whisper failed: ").append(e.getMessage()).append(". "); }
        File ndir = new File(base, "neural_ns");
        try {
            if (OnnxGainPredictor.available(ndir)) { neural = new OnnxGainPredictor(ndir); sb.append("Neural NS loaded. "); }
            else { ndir.mkdirs(); sb.append("No neural NS (copy ").append(OnnxGainPredictor.FILE).append(" to ").append(ndir.getAbsolutePath()).append("). "); }
        } catch (Exception e) { sb.append("Neural NS failed: ").append(e.getMessage()).append(". "); }
        File task = new File(new File(base, "llm"), "model.task");
        try {
            if (task.exists()) { llm = new MediaPipeLlm(this, task.getAbsolutePath()); sb.append("LLM loaded. "); }
            else { new File(base, "llm").mkdirs(); llm = new RuleLlm(); sb.append("No LLM at ").append(task.getAbsolutePath()).append(" — using rule-based fallback. "); }
        } catch (Throwable e) { llm = new RuleLlm(); sb.append("LLM failed (").append(e.getMessage()).append(") — fallback. "); }
        String msg = sb.toString();
        runOnUiThread(() -> status.setText(msg));
    }

    private void toggle() {
        if (agent != null) {
            agent.stop();
            String summary = agent.perfSummary();
            agent = null;
            startBtn.setText("Start session");
            status.setText("Stopped. Front-end: " + summary + "\nSession files: " + sessionDir);
            return;
        }
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO}, 1);
            return;
        }
        VoiceAgent.Config c = new VoiceAgent.Config();
        c.ownNs = ownNs.isChecked(); c.platformFx = platformFx.isChecked(); c.asrUsesEnhanced = asrEnhanced.isChecked();
        c.speak = speak.isChecked(); c.saveWavs = saveWavs.isChecked(); c.bargeIn = bargeIn.isChecked(); c.timeoutMs = timeoutMs();
        c.nsMode = nsMode.getCheckedRadioButtonId() - 1000;
        if (c.nsMode > 0 && neural == null) {
            status.setText("Neural NS model not loaded — using Wiener. See the status line above for where to copy neural_ns.onnx.");
            c.nsMode = 0;
        }
        String stamp = new SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(new Date());
        sessionDir = new File(new File(getExternalFilesDir(null), "sessions"), stamp);
        agent = new VoiceAgent(c, this, asr, llm == null ? new RuleLlm() : llm, speaker, sessionDir, neural);
        try {
            agent.start();
            startBtn.setText("Stop session");
        } catch (Exception e) {
            status.setText("Could not start: " + e);
            agent = null;
        }
    }

    private void export() {
        if (sessionDir == null || Build.VERSION.SDK_INT < 29) {
            status.setText("Session files are in " + (sessionDir == null ? getExternalFilesDir("sessions") : sessionDir)
                    + " (use adb pull or Android Studio's Device Explorer).");
            return;
        }
        int copied = 0;
        for (String name : new String[]{"turns.csv", "perf.csv"}) {
            File f = new File(sessionDir, name);
            if (!f.exists()) continue;
            ContentValues v = new ContentValues();
            v.put(MediaStore.Downloads.DISPLAY_NAME, "pocketvoice-" + sessionDir.getName() + "-" + name);
            v.put(MediaStore.Downloads.MIME_TYPE, "text/csv");
            Uri uri = getContentResolver().insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, v);
            if (uri == null) continue;
            try (OutputStream os = getContentResolver().openOutputStream(uri)) {
                os.write(Files.readAllBytes(f.toPath()));
                copied++;
            } catch (Exception e) { status.setText("Export failed: " + e); return; }
        }
        status.setText("Copied " + copied + " file(s) to Downloads (pocketvoice-" + sessionDir.getName() + "-*.csv).");
    }

    @Override public void onStatus(String s) { runOnUiThread(() -> status.setText(s)); }

    @Override
    public void onMeter(double p, double frameUs, boolean inSpeech) {
        runOnUiThread(() -> {
            meter.setProgress((int) Math.round(100 * p));
            meterText.setText(String.format(Locale.US, "VAD %.2f %s · front-end %.0f µs per 10 ms frame (%.1f%% of real time)",
                    p, inSpeech ? "● speech" : "○", frameUs, frameUs / 100.0));
        });
    }

    @Override
    public void onTurn(TurnRecord t, String waterfall) {
        runOnUiThread(() -> log.setText(waterfall + "\n" + log.getText()));
    }

    @Override
    protected void onDestroy() {
        if (agent != null) agent.stop();
        try { if (asr != null) asr.close(); } catch (Exception ignored) { }
        try { if (neural != null) neural.close(); } catch (Exception ignored) { }
        if (llm != null) llm.close();
        if (speaker != null) speaker.close();
        super.onDestroy();
    }
}
