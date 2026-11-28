package org.junit;
import java.lang.annotation.*;
/** Minimal stand-in for JUnit 4's @Test, used only to run the Android core tests on a plain JDK. */
@Retention(RetentionPolicy.RUNTIME) @Target(ElementType.METHOD) public @interface Test {}
