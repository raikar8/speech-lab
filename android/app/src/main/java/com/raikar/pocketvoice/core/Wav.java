package com.raikar.pocketvoice.core;

import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/** Writes 16-bit mono PCM WAV files (for saving utterances to check WER offline). */
public final class Wav {
    private Wav() {}

    public static void write(String path, float[] x, int n, int sr) throws IOException {
        ByteBuffer b = ByteBuffer.allocate(44 + 2 * n).order(ByteOrder.LITTLE_ENDIAN);
        b.put("RIFF".getBytes()).putInt(36 + 2 * n).put("WAVE".getBytes()).put("fmt ".getBytes()).putInt(16)
                .putShort((short) 1).putShort((short) 1).putInt(sr).putInt(sr * 2).putShort((short) 2)
                .putShort((short) 16).put("data".getBytes()).putInt(2 * n);
        for (int i = 0; i < n; i++) b.putShort((short) Math.max(-32768, Math.min(32767, Math.round(x[i] * 32767f))));
        try (FileOutputStream f = new FileOutputStream(path)) { f.write(b.array()); }
    }
}
