# inspo for Android

Opens an Expert RAW DNG, shows the film render as a live preview with sliders, and exports a
full-resolution JPEG to `Pictures/inspo`. All image work runs in the Rust core
(`../core`) through `native/`, a small JNI library built for arm64 phones.

## Build

Needs a JDK 17 or newer, the Android SDK (`sdk.dir`) and the Android NDK (`inspo.ndk`), both
set in `local.properties`, plus Rust with the `aarch64-linux-android` target:

```
sdk.dir=D\:/Tools/android/sdk
inspo.ndk=D\:/Tools/android/android-ndk-r30
```

```
./gradlew assembleRelease
adb install -r app/build/outputs/apk/release/app-release.apk
```

The Gradle build runs `cargo build` for the phone and packages `libinspo.so`.

## Film table and look

The film table and the look parameters are not part of the app. Copy them to the app's folder
on the phone before opening a photo:

```
adb push film.ilut /sdcard/Android/data/io.github.danielhrds.inspo/files/film.ilut
adb push look.params /sdcard/Android/data/io.github.danielhrds.inspo/files/look.params
```

`look.params` holds `key = value` lines with the core's parameter names; the sliders start at
its values and tapping a slider's name goes back to them.

DNGs can be opened with the button (system file picker) or from another app with Open with or
Share.
