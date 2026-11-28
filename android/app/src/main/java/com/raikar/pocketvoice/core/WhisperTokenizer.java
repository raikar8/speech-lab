package com.raikar.pocketvoice.core;

import java.io.ByteArrayOutputStream;
import java.nio.charset.StandardCharsets;
import java.util.HashMap;
import java.util.Map;

/**
 * Detokeniser for Whisper's byte-level BPE (GPT-2 style). vocab.json maps token strings to ids; each token string is
 * a sequence of "byte characters" (GPT-2's bytes_to_unicode mapping), so decoding = ids → strings → bytes → UTF-8.
 * Special tokens (≥ the end-of-text id) are skipped when decoding text.
 */
public final class WhisperTokenizer {
    private final String[] idToToken;
    private final Map<Character, Integer> byteDecoder = new HashMap<>();
    public final int eot, sot, noTimestamps, firstSpecial;
    public final Integer english, transcribe;   // null for English-only (.en) models

    public WhisperTokenizer(String vocabJson, String addedTokensJson) {
        Map<String, Integer> vocab = MiniJson.parseStringIntMap(vocabJson);
        Map<String, Integer> added = addedTokensJson == null ? new HashMap<>() : MiniJson.parseStringIntMap(addedTokensJson);
        Map<String, Integer> all = new HashMap<>(vocab);
        all.putAll(added);
        int max = 0;
        for (int v : all.values()) max = Math.max(max, v);
        idToToken = new String[max + 1];
        for (Map.Entry<String, Integer> e : all.entrySet()) idToToken[e.getValue()] = e.getKey();
        eot = all.getOrDefault("<|endoftext|>", 50256);
        sot = all.getOrDefault("<|startoftranscript|>", 50257);
        noTimestamps = all.getOrDefault("<|notimestamps|>", 50362);
        english = all.get("<|en|>");
        transcribe = all.get("<|transcribe|>");
        firstSpecial = eot;
        // GPT-2 bytes_to_unicode
        int[] bs = new int[256];
        int n = 0;
        for (int b = '!'; b <= '~'; b++) bs[n++] = b;
        for (int b = 0xA1; b <= 0xAC; b++) bs[n++] = b;
        for (int b = 0xAE; b <= 0xFF; b++) bs[n++] = b;
        boolean[] seen = new boolean[256];
        for (int i = 0; i < n; i++) { seen[bs[i]] = true; byteDecoder.put((char) bs[i], bs[i]); }
        int extra = 0;
        for (int b = 0; b < 256; b++) if (!seen[b]) { byteDecoder.put((char) (256 + extra), b); extra++; }
    }

    /** The decoder prompt: English-only models use [sot, notimestamps]; multilingual add language and task. */
    public long[] prompt() {
        if (english != null && transcribe != null) return new long[]{sot, english, transcribe, noTimestamps};
        return new long[]{sot, noTimestamps};
    }

    public boolean isSpecial(int id) { return id >= firstSpecial; }

    public String decode(int[] ids, int count) {
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        for (int i = 0; i < count; i++) {
            int id = ids[i];
            if (id < 0 || id >= idToToken.length || isSpecial(id) || idToToken[id] == null) continue;
            for (char c : idToToken[id].toCharArray()) {
                Integer b = byteDecoder.get(c);
                if (b != null) bytes.write(b);
            }
        }
        return new String(bytes.toByteArray(), StandardCharsets.UTF_8).trim();
    }
}
