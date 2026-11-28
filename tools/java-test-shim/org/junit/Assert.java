package org.junit;
/** Minimal stand-in for JUnit 4's Assert (only what the core tests use). */
public final class Assert {
    public static void assertTrue(boolean c) { if (!c) throw new AssertionError("expected true"); }
    public static void assertTrue(String m, boolean c) { if (!c) throw new AssertionError(m); }
    public static void assertEquals(long a, long b) { if (a != b) throw new AssertionError(a + " != " + b); }
    public static void assertEquals(Object a, Object b) { if (a == null ? b != null : !a.equals(b)) throw new AssertionError(a + " != " + b); }
    public static void assertEquals(double a, double b, double tol) { if (Math.abs(a - b) > tol) throw new AssertionError(a + " != " + b + " ±" + tol); }
}
