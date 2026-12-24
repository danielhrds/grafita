# grafita for Android

Opens a Galaxy DNG (Expert RAW or Pro mode), shows the film render as a live preview with sliders, and exports a
full-resolution JPEG to `Pictures/grafita`. All image work runs in the Rust core
(`../core`) through `native/`, a small JNI library built for arm64 phones.

## Build

Needs a JDK 17 or newer, the Android SDK (`sdk.dir`) and the Android NDK (`grafita.ndk`), both
set in `local.properties`, plus Rust with the `aarch64-linux-android` target:

```
sdk.dir=/path/to/android/sdk
grafita.ndk=/path/to/android-ndk
```

```
./gradlew assembleRelease
adb install -r app/build/outputs/apk/release/app-release.apk
```

The Gradle build runs `cargo build` for the phone and packages `libgrafita.so`.

## Film tables and presets

The film tables are not part of the app. Copy the default one to the app's folder on the phone
before opening a photo; other tables go in `films/` next to it and are offered by name in the
Film tab:

```
adb push film.ilut /sdcard/Android/data/io.github.danielhrds.grafita/files/film.ilut
adb push other.ilut /sdcard/Android/data/io.github.danielhrds.grafita/files/films/other.ilut
```

Factory presets are `key = value` files in `app/src/main/assets/presets/`, with the core's
parameter names. Presets and sets made in the app are kept in its private storage.

DNGs can be opened from the app's gallery, from the file picker or from another app with Open
with or Share. Exports are saved to `Pictures/grafita` with the settings they were made with, so an
export can be edited again from its DNG.

## Timing on the phone

Opening a photo with the `benchmark` extra moves a few parameters back and forth after it
opens, as sliders would, and logs the median time of each (tag `grafita`) in the preview, in
the smaller one shown while a slider moves and in a zoomed part:

```
adb shell am start -a android.intent.action.VIEW -t image/x-adobe-dng   -d file:///sdcard/Android/data/io.github.danielhrds.grafita/files/photo.dng   --ez benchmark true -n io.github.danielhrds.grafita/.MainActivity
adb logcat -s grafita
```

Each preview render also logs the time of its parts at debug level. Measure on a cool phone,
not right after `adb install` (the system compiles the app in the background then).
