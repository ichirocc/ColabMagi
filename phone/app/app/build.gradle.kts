plugins {
    id("com.android.application")
}

// 署名は Actions でしない（鍵を公開リポジトリの仕組みに置かない）。未署名の版を作り、手元で apksigner をかける（phone/README.md）
android {
    namespace = "cc.ichiro.magiphone"
    compileSdk = 36

    defaultConfig {
        applicationId = "cc.ichiro.magiphone"
        minSdk = 33
        targetSdk = 35
        versionCode = 2
        versionName = "0.2.0"
    }
    buildTypes {
        release { isMinifyEnabled = false }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    lint { checkReleaseBuilds = false; abortOnError = false }
}

dependencies {
    implementation("androidx.work:work-runtime:2.10.5")
}
