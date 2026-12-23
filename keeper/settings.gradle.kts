pluginManagement {
    repositories {
        google()
        mavenCentral()
        gradlePluginPortal()
    }
}
dependencyResolutionManagement {
    repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
    repositories {
        google()
        mavenCentral()
        // GeckoView は Mozilla の置き場だけに問い合わせる（Maven Central に無いものを尋ねて、混雑の 429 で止まるのを防ぐ）
        exclusiveContent {
            forRepository { maven { url = uri("https://maven.mozilla.org/maven2/") } }
            filter { includeGroup("org.mozilla.geckoview") }
        }
    }
}
rootProject.name = "ColabKeeper"
include(":app")
