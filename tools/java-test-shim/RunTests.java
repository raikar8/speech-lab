import java.lang.reflect.Method;
/** Runs every @org.junit.Test method of the given classes. */
public class RunTests {
    public static void main(String[] a) throws Exception {
        int ok = 0, fail = 0;
        for (String cn : a) {
            Class<?> c = Class.forName(cn);
            for (Method m : c.getDeclaredMethods()) {
                if (!m.isAnnotationPresent(org.junit.Test.class)) continue;
                try { m.invoke(c.getDeclaredConstructor().newInstance()); ok++; System.out.println("PASS " + m.getName()); }
                catch (Exception e) { fail++; System.out.println("FAIL " + m.getName() + ": " + e.getCause()); }
            }
        }
        System.out.println(ok + " passed, " + fail + " failed");
        if (fail > 0) System.exit(1);
    }
}
