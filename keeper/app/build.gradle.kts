plugins {
    id("com.android.application")
}

// 端末に入れるのは arm64-v8a。エミュレーターでの動作確認だけ -Pabi=x86_64 で作る
val abi = providers.gradleProperty("abi").getOrElse("arm64-v8a")
// 更新のたびに入れ直しにならないよう、いつも同じ鍵で署名する。鍵は公開リポジトリに置かず、場所を環境変数で渡す（README.md）
val keyDir: String? = System.getenv("KEEPER_KEY_DIR")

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
        versionCode = 5
        versionName = "0.2.1"
        ndk { abiFilters += abi }
    }
    buildFeatures { buildConfig = true }
    if (keyDir != null) {
        signingConfigs.create("keeper") {
            storeFile = file("$keyDir/keeper.p12")
            storePassword = file("$keyDir/password.txt").readText().trim()
            keyAlias = "keeper"
            keyPassword = storePassword
        }
    }
    buildTypes {
        debug { isMinifyEnabled = false }
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.findByName("keeper")
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    packaging { jniLibs { useLegacyPackaging = true } }
    lint { checkReleaseBuilds = false; abortOnError = false }
}

dependencies {
    implementation("org.mozilla.geckoview:geckoview-$abi:162.0.20261214154921")
}
