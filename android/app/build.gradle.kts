plugins {
    id("com.android.application")
}

android {
    namespace = "com.raikar.pocketvoice"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.raikar.pocketvoice"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "1.0"
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("debug")   // so a release build installs without extra setup
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    packaging {
        jniLibs { useLegacyPackaging = false }
    }
}

dependencies {
    // ONNX Runtime for Whisper (Maven Central). Newer 1.2x versions also work.
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")
    // MediaPipe LLM Inference for the optional on-device LLM (Google Maven). If sync fails, use the latest
    // version listed at https://mvnrepository.com/artifact/com.google.mediapipe/tasks-genai
    implementation("com.google.mediapipe:tasks-genai:0.10.24")
    testImplementation("junit:junit:4.13.2")
}
