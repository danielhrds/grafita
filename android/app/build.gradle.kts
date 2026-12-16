import java.util.Properties

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "io.github.danielhrds.grafita"
    compileSdk {
        version = release(37) { minorApiLevel = 2 }
    }

    defaultConfig {
        applicationId = "io.github.danielhrds.grafita"
        minSdk = 31
        targetSdk = 36
        versionCode = 101
        versionName = "0.1"
        ndk { abiFilters += "arm64-v8a" }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("debug")
        }
    }

    buildFeatures { compose = true }

    sourceSets.getByName("main").jniLibs.directories.add("build/rust/jniLibs")
}

dependencies {
    implementation(platform("androidx.compose:compose-bom:2026.12.00"))
    implementation("androidx.activity:activity-compose:1.13.0")
    implementation("androidx.compose.foundation:foundation")
    implementation("androidx.compose.ui:ui")
}

// The render core is Rust: build it for the phone with the NDK linker and package the library.
val localProps = Properties().apply {
    rootProject.file("local.properties").takeIf { it.exists() }?.inputStream()?.use { load(it) }
}

val cargoBuild = tasks.register<Exec>("cargoBuild") {
    val ndk = localProps.getProperty("grafita.ndk") ?: System.getenv("ANDROID_NDK_ROOT")
        ?: throw GradleException("set grafita.ndk in local.properties to the Android NDK folder")
    val os = System.getProperty("os.name").lowercase()
    val host = when {
        os.contains("windows") -> "windows-x86_64"
        os.contains("mac") -> "darwin-x86_64"
        else -> "linux-x86_64"
    }
    val ext = if (os.contains("windows")) ".cmd" else ""
    workingDir = rootProject.file("native")
    environment(
        "CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER",
        "$ndk/toolchains/llvm/prebuilt/$host/bin/aarch64-linux-android31-clang$ext",
    )
    commandLine("cargo", "build", "--release", "--target", "aarch64-linux-android")
}

val copyNative = tasks.register<Copy>("copyNative") {
    dependsOn(cargoBuild)
    from(rootProject.file("native/target/aarch64-linux-android/release/libgrafita.so"))
    into(layout.buildDirectory.dir("rust/jniLibs/arm64-v8a"))
}

tasks.named("preBuild") { dependsOn(copyNative) }
