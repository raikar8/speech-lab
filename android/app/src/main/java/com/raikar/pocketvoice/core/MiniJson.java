package com.raikar.pocketvoice.core;

import java.util.HashMap;
import java.util.Map;

/** Minimal parser for flat JSON objects of string keys to integers (Whisper's vocab.json / added_tokens.json). */
public final class MiniJson {
    private MiniJson() {}

    public static Map<String, Integer> parseStringIntMap(String s) {
        Map<String, Integer> out = new HashMap<>();
        int i = s.indexOf('{') + 1;
        while (true) {
            i = skipWs(s, i);
            if (i >= s.length() || s.charAt(i) == '}') break;
            if (s.charAt(i) == ',') { i++; continue; }
            StringBuilder key = new StringBuilder();
            i = readString(s, i, key);
            i = skipWs(s, i);
            if (s.charAt(i) != ':') throw new IllegalArgumentException("expected ':' at " + i);
            i = skipWs(s, i + 1);
            int j = i;
            while (j < s.length() && (Character.isDigit(s.charAt(j)) || s.charAt(j) == '-')) j++;
            out.put(key.toString(), Integer.parseInt(s.substring(i, j)));
            i = j;
        }
        return out;
    }

    private static int skipWs(String s, int i) {
        while (i < s.length() && Character.isWhitespace(s.charAt(i))) i++;
        return i;
    }

    private static int readString(String s, int i, StringBuilder sb) {
        if (s.charAt(i) != '"') throw new IllegalArgumentException("expected string at " + i);
        i++;
        while (s.charAt(i) != '"') {
            char c = s.charAt(i);
            if (c == '\\') {
                char e = s.charAt(i + 1);
                switch (e) {
                    case 'n': sb.append('\n'); i += 2; break;
                    case 't': sb.append('\t'); i += 2; break;
                    case 'r': sb.append('\r'); i += 2; break;
                    case 'b': sb.append('\b'); i += 2; break;
                    case 'f': sb.append('\f'); i += 2; break;
                    case 'u': sb.append((char) Integer.parseInt(s.substring(i + 2, i + 6), 16)); i += 6; break;
                    default: sb.append(e); i += 2;
                }
            } else { sb.append(c); i++; }
        }
        return i + 1;
    }
}
