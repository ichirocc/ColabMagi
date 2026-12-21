plugins {
    id("com.android.application")
}

// Colab を開いたまま裏で動かすための、個人用の小さなブラウザー（Firefox と同じ GeckoView）。
// 画面の操作を自動で行うことはしない。ページを開いたままにするだけ。
android {
    namespace = "cc.ichiro.colabkeeper"
    compileSdk = 36

    defaultConfig {
        applicationId = "cc.ichiro.colabkeeper"
        minSdk = 29
        targetSdk = 35
        versionCode = 1
        versionName = "0.1.0"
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
