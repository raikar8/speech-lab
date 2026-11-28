#!/usr/bin/env bash
# Compile and run the Android app's pure-Java core tests on a plain JDK (no Android SDK or Gradle needed).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$(mktemp -d)"
javac -d "$OUT" "$ROOT"/tools/java-test-shim/org/junit/*.java "$ROOT"/tools/java-test-shim/RunTests.java \
  "$ROOT"/android/app/src/main/java/com/raikar/pocketvoice/core/*.java \
  "$ROOT"/android/app/src/test/java/com/raikar/pocketvoice/core/*.java
cp -r "$ROOT"/android/app/src/test/resources/* "$OUT"/
java -cp "$OUT" RunTests com.raikar.pocketvoice.core.CoreTest
