package com.raikar.pocketvoice;

import android.annotation.SuppressLint;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.MediaRecorder;
import android.media.audiofx.AcousticEchoCanceler;
import android.media.audiofx.AutomaticGainControl;
import android.media.audiofx.NoiseSuppressor;
import android.os.Process;

import com.raikar.pocketvoice.core.RingBufferF;

/**
 * Real-time capture thread: AudioRecord at 16 kHz mono float → lock-free ring buffer. The thread runs at
 * URGENT_AUDIO priority and does nothing but copy samples (no allocation, no locks, no logging in the loop).
 */
public final class AudioCapture {
    public static final int SR = 16000;
    private final RingBufferF ring;
    private final boolean platformFx;
    private AudioRecord rec;
    private Thread thread;
    private volatile boolean running;
    private AcousticEchoCanceler aec;
    private NoiseSuppressor ns;
    private AutomaticGainControl agc;
    public volatile String info = "";
    private boolean pcm16;

    public AudioCapture(RingBufferF ring, boolean platformFx) { this.ring = ring; this.platformFx = platformFx; }

    @SuppressLint("MissingPermission")
    public void start() {
        int source = platformFx ? MediaRecorder.AudioSource.VOICE_COMMUNICATION : MediaRecorder.AudioSource.VOICE_RECOGNITION;
        int minBuf = AudioRecord.getMinBufferSize(SR, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_FLOAT);
        int bufBytes = Math.max(minBuf, SR / 10 * 4);   // >= 100 ms of float samples in the driver
        rec = new AudioRecord(source, SR, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_FLOAT, bufBytes);
        pcm16 = false;
        if (rec.getState() != AudioRecord.STATE_INITIALIZED) {      // some devices only capture 16-bit: convert
            rec.release();
            int min16 = AudioRecord.getMinBufferSize(SR, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT);
            rec = new AudioRecord(source, SR, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, Math.max(min16, SR / 10 * 2));
            pcm16 = true;
            if (rec.getState() != AudioRecord.STATE_INITIALIZED) throw new IllegalStateException("AudioRecord init failed");
        }
        StringBuilder sb = new StringBuilder(platformFx ? "source VOICE_COMMUNICATION" : "source VOICE_RECOGNITION");
        if (pcm16) sb.append(" (16-bit)");
        if (platformFx) {
            int id = rec.getAudioSessionId();
            if (AcousticEchoCanceler.isAvailable()) { aec = AcousticEchoCanceler.create(id); if (aec != null) aec.setEnabled(true); sb.append(" +AEC"); }
            if (NoiseSuppressor.isAvailable()) { ns = NoiseSuppressor.create(id); if (ns != null) ns.setEnabled(true); sb.append(" +NS"); }
            if (AutomaticGainControl.isAvailable()) { agc = AutomaticGainControl.create(id); if (agc != null) agc.setEnabled(true); sb.append(" +AGC"); }
        }
        sb.append(", driver buffer ").append(bufBytes / 4 * 1000 / SR).append(" ms");
        info = sb.toString();
        running = true;
        thread = new Thread(this::loop, "audio-capture");
        thread.start();
    }

    private void loop() {
        Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_AUDIO);
        float[] block = new float[160];
        short[] block16 = new short[160];
        rec.startRecording();
        while (running) {
            int n;
            if (pcm16) {
                n = rec.read(block16, 0, block16.length, AudioRecord.READ_BLOCKING);
                for (int i = 0; i < n; i++) block[i] = block16[i] / 32768f;
            } else {
                n = rec.read(block, 0, block.length, AudioRecord.READ_BLOCKING);
            }
            if (n > 0) ring.write(block, 0, n);
        }
        rec.stop();
    }

    public void stop() {
        running = false;
        try { if (thread != null) thread.join(500); } catch (InterruptedException ignored) { }
        if (rec != null) rec.release();
        if (aec != null) aec.release();
        if (ns != null) ns.release();
        if (agc != null) agc.release();
    }
}
