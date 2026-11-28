package com.raikar.pocketvoice.core;

/**
 * One conversational turn, timestamped with a monotonic clock in milliseconds relative to session start.
 * The CSV columns are what the Speech Lab Capstone page and exercise w24_latency_log expect.
 */
public final class TurnRecord {
    public static final String HEADER = "turn,speech_start,speech_end,endpoint,asr_done,llm_first_token,llm_done,"
            + "tts_first_audio,audio_ms,asr_ms,asr_rtf,llm_tokens,ns_on,platform_fx,timeout_ms,llm_backend,transcript,reply,"
            + "ns_type";
    public int turn;
    public double speechStart = Double.NaN, speechEnd = Double.NaN, endpoint = Double.NaN, asrDone = Double.NaN,
            llmFirstToken = Double.NaN, llmDone = Double.NaN, ttsFirstAudio = Double.NaN;
    public double audioMs, asrMs;
    public int llmTokens, timeoutMs;
    public boolean nsOn, platformFx;
    public String llmBackend = "", transcript = "", reply = "", nsType = "";

    public double asrRtf() { return audioMs > 0 ? asrMs / audioMs : Double.NaN; }

    private static String num(double v) { return Double.isNaN(v) ? "" : String.format(java.util.Locale.US, "%.1f", v); }

    private static String quote(String s) { return '"' + s.replace("\"", "\"\"").replace("\n", " ") + '"'; }

    public String toCsv() {
        return turn + "," + num(speechStart) + "," + num(speechEnd) + "," + num(endpoint) + "," + num(asrDone) + ","
                + num(llmFirstToken) + "," + num(llmDone) + "," + num(ttsFirstAudio) + "," + num(audioMs) + ","
                + num(asrMs) + "," + (Double.isNaN(asrRtf()) ? "" : String.format(java.util.Locale.US, "%.3f", asrRtf()))
                + "," + llmTokens + "," + (nsOn ? 1 : 0) + "," + (platformFx ? 1 : 0) + "," + timeoutMs + ","
                + quote(llmBackend) + "," + quote(transcript) + "," + quote(reply) + "," + nsType;
    }
}
