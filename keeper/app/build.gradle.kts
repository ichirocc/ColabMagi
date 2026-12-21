plugins {
    id("com.android.application")
}

// Colab を開いたまま裏で動かすための、個人用の小さなブラウザー（Firefox と同じ GeckoView）。
// 画面の操作を自動で行うことはしない。ページを開いたままにするだけ。
android {
    namespace = "cc.ichiro.colabkeeper"
    // GeckoView 162 と androidx.core 1.19 が API 37 でのコンパイルと AGP 9.1 以上を求める
    compileSdk { version = release(37) { minorApiLevel = 2 } }

    defaultConfig {
        applicationId = "cc.ichiro.colabkeeper"
        minSdk = 29
        targetSdk = 35
        versionCode = 3
        versionName = "0.1.2"
        ndk { abiFilters += "arm64-v8a" }
    }
    buildTypes {
        debug { isMinifyEnabled = false }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    packaging { jniLibs { useLegacyPackaging = true } }
    lint { checkReleaseBuilds = false; abortOnError = false }
}

dependencies {
    implementation("org.mozilla.geckoview:geckoview-arm64-v8a:162.0.20261214154921")
}
