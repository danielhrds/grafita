package io.github.danielhrds.grafita

import android.content.Intent
import android.net.Uri
import android.os.Bundle
import android.graphics.Color
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import io.github.danielhrds.grafita.ui.Editor
import io.github.danielhrds.grafita.ui.Gallery
import io.github.danielhrds.grafita.ui.GalleryState
import io.github.danielhrds.grafita.ui.GrafitaTheme
import io.github.danielhrds.grafita.ui.ThemePrefs

/** Intent extra (boolean): after opening, time preview renders as sliders would move. */
const val EXTRA_BENCHMARK = "benchmark"

/** Parameters the benchmark moves, and by how much. */
val BENCHMARK_MOVES = mapOf(
    "halation_amount" to 0.05f,
    "exposure_ev" to 0.5f,
    "highlight_detail" to -1f,
    "light_chroma" to 0.2f,
    "chroma_vibrance" to 1f,
    "finish_saturation" to 0.1f,
    "grain_amount" to 0.015f,
)

/** Long side of the preview, in pixels. */
const val PREVIEW_LONG_SIDE = 1920

/** Long side of the preview shown while a slider moves (a quarter of the pixels). */
const val DRAG_LONG_SIDE = 960

class MainActivity : ComponentActivity() {
    private lateinit var engine: Engine
    private lateinit var store: LookStore
    private lateinit var theme: ThemePrefs
    /** the photo being edited; null shows the gallery */
    private val photo = mutableStateOf<Uri?>(null)
    private val benchmark = mutableStateOf(false)
    /** the recorded edit of an export reopened from its DNG */
    private val restore = mutableStateOf<RenderSettings?>(null)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // the theme sets the bar icon colours; the bars themselves stay transparent
        val bars = SystemBarStyle.auto(Color.TRANSPARENT, Color.TRANSPARENT)
        enableEdgeToEdge(statusBarStyle = bars, navigationBarStyle = bars)
        window.isNavigationBarContrastEnforced = false
        engine = Engine(applicationContext)
        store = LookStore(applicationContext)
        theme = ThemePrefs(applicationContext)
        photo.value = sharedUri(intent)
        benchmark.value = intent.getBooleanExtra(EXTRA_BENCHMARK, false)
        setContent {
            GrafitaTheme(theme) {
                var exported by remember { mutableIntStateOf(0) }
                val gallery = remember { GalleryState() }
                val uri by photo
                val current = uri
                if (current == null) Gallery(
                    gallery, store,
                    onOpen = { benchmark.value = false; restore.value = null; photo.value = it },
                    onReedit = { uri, settings -> benchmark.value = false; restore.value = settings; photo.value = uri },
                    refresh = exported,
                )
                else Editor(
                    engine, store, current, benchmark.value, restore.value,
                    onBack = { photo.value = null },
                    onExported = { exported++ },
                )
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        benchmark.value = intent.getBooleanExtra(EXTRA_BENCHMARK, false)
        sharedUri(intent)?.let { restore.value = null; photo.value = it }
    }

    /** A DNG opened from another app (Open with, Share). */
    private fun sharedUri(intent: Intent?): Uri? = when (intent?.action) {
        Intent.ACTION_VIEW -> intent.data
        Intent.ACTION_SEND -> intent.getParcelableExtra(Intent.EXTRA_STREAM, Uri::class.java)
        else -> null
    }

    override fun onDestroy() {
        if (isFinishing) engine.close()
        super.onDestroy()
    }
}
