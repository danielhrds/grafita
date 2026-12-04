package io.github.danielhrds.inspo

import android.content.Intent
import android.graphics.Bitmap
import android.net.Uri
import android.os.Bundle
import android.provider.OpenableColumns
import android.util.Log
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.flow.conflate
import kotlinx.coroutines.launch

/** Intent extra (boolean): after opening, time preview renders as sliders would move. */
const val EXTRA_BENCHMARK = "benchmark"

/** Parameters the benchmark moves, and by how much. */
val BENCHMARK_MOVES = mapOf(
    "halation_amount" to 0.05f,
    "exposure_ev" to 0.5f,
    "highlight_detail" to -1f,
    "light_chroma" to 0.2f,
    "finish_saturation" to 0.1f,
    "grain_amount" to 0.015f,
)

/** Long side of the preview, in pixels. */
const val PREVIEW_LONG_SIDE = 1920

/** Long side of the preview shown while a slider moves (a quarter of the pixels). */
const val DRAG_LONG_SIDE = 960

class Control(val key: String, val label: String, val min: Float, val max: Float)

val CONTROLS = listOf(
    Control("exposure_ev", "Exposição", -3f, 3f),
    Control("wb_temperature", "Temperatura", -1f, 1f),
    Control("wb_tint", "Tom", -1f, 1f),
    Control("halation_amount", "Halation", 0f, 0.5f),
    Control("light_chroma", "Cor das luzes", 0f, 2.5f),
    Control("finish_saturation", "Saturação", 0f, 1.5f),
    Control("finish_mid_darken", "Meios-tons", 0f, 0.5f),
    Control("finish_soften", "Suavidade", 0f, 1f),
    Control("grain_amount", "Grão", 0f, 0.05f),
)

class MainActivity : ComponentActivity() {
    private lateinit var engine: Engine
    private val incoming = mutableStateOf<Uri?>(null)
    private val benchmark = mutableStateOf(false)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        engine = Engine(applicationContext)
        incoming.value = sharedUri(intent)
        benchmark.value = intent.getBooleanExtra(EXTRA_BENCHMARK, false)
        setContent {
            MaterialTheme(colorScheme = darkColorScheme()) {
                Editor(engine, incoming.value, benchmark.value)
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        benchmark.value = intent.getBooleanExtra(EXTRA_BENCHMARK, false)
        sharedUri(intent)?.let { incoming.value = it }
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

private fun displayName(activity: android.content.Context, uri: Uri): String = (
    activity.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
        ?.use { c -> if (c.moveToFirst()) c.getString(0) else null }
        ?: uri.lastPathSegment?.substringAfterLast('/')
    )?.substringBeforeLast('.') ?: "photo"

@Composable
fun Editor(engine: Engine, incoming: Uri?, benchmark: Boolean = false) {
    val scope = rememberCoroutineScope()
    val context = androidx.compose.ui.platform.LocalContext.current
    var bitmap by remember { mutableStateOf<Bitmap?>(null) }
    var status by remember {
        mutableStateOf("Abra um DNG do Expert RAW. Tabela e look em ${engine.filesDir.path}")
    }
    var info by remember { mutableStateOf("") }
    var busy by remember { mutableStateOf(false) }
    var opened by remember { mutableStateOf(0) }
    var name by remember { mutableStateOf("photo") }
    val look = remember { mutableStateMapOf<String, Float>() }
    val values = remember { mutableStateMapOf<String, Float>() }
    var dragging by remember { mutableStateOf(false) }

    fun open(uri: Uri) {
        busy = true
        status = "Abrindo..."
        scope.launch {
            try {
                val t = System.nanoTime()
                val o = engine.open(uri, PREVIEW_LONG_SIDE, DRAG_LONG_SIDE)
                name = displayName(context, uri)
                info = o.info
                look.clear()
                look.putAll(engine.lookValues(CONTROLS.map { it.key }))
                values.clear()
                values.putAll(look)
                status = "Aberto em %.2f s".format((System.nanoTime() - t) / 1e9)
                if (benchmark) {
                    val keys = BENCHMARK_MOVES.keys.toList()
                    val values = engine.lookValues(keys)
                    for (view in 0..1) {
                        val r = engine.benchmark(BENCHMARK_MOVES, values, view)
                        Log.i("inspo", "benchmark view $view " + r.entries.joinToString("  ") {
                            (k, ms) -> "%s %.1f ms".format(k, ms)
                        })
                    }
                }
                opened++
            } catch (e: Exception) {
                status = "Erro: ${e.message}"
            } finally {
                busy = false
            }
        }
    }

    val picker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) open(uri)
    }
    LaunchedEffect(incoming) { incoming?.let { open(it) } }
    LaunchedEffect(status) { Log.i("inspo", status) }
    LaunchedEffect(info) { if (info.isNotEmpty()) Log.i("inspo", info) }

    // Re-render whenever a slider moves; only the latest values are rendered.
    LaunchedEffect(opened) {
        if (opened == 0) return@LaunchedEffect
        // while a slider moves, the smaller preview; once it is let go, the full one
        snapshotFlow { values.toMap() to dragging }.conflate().collect { (p, drag) ->
            try {
                val (bmp, ms) = engine.render(p, drag)
                bitmap = bmp
                status = (if (drag) "Prévia rápida %.0f ms" else "Prévia %.0f ms").format(ms)
            } catch (e: Exception) {
                status = "Erro: ${e.message}"
            }
        }
    }

    Column(
        Modifier.fillMaxSize().background(Color.Black).safeDrawingPadding().padding(8.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Button(onClick = { picker.launch(arrayOf("image/x-adobe-dng", "image/*", "*/*")) },
                enabled = !busy) { Text("Abrir DNG") }
            Button(
                onClick = {
                    busy = true
                    status = "Exportando..."
                    scope.launch {
                        try {
                            val e = engine.export(values.toMap(), "$name-inspo")
                            val size = if (e.reduced) {
                                ", reduzida a %d × %d (%.0f MP): a resolução cheia não cabe na memória"
                                    .format(e.width, e.height, e.width * e.height / 1e6)
                            } else ""
                            status = "Salvo em Pictures/inspo/${e.file} (%.1f s)%s".format(e.seconds, size)
                        } catch (e: OutOfMemoryError) {
                            status = "Erro: memória insuficiente para exportar"
                        } catch (e: Exception) {
                            status = "Erro: ${e.message}"
                        } finally {
                            busy = false
                        }
                    }
                },
                enabled = !busy && opened > 0,
            ) { Text("Exportar") }
        }
        Box(Modifier.fillMaxWidth().weight(1f), contentAlignment = Alignment.Center) {
            bitmap?.let {
                Image(it.asImageBitmap(), null, Modifier.fillMaxSize(), contentScale = ContentScale.Fit)
            }
        }
        Text(status, color = Color.White, fontSize = 13.sp)
        if (info.isNotEmpty()) Text(info, color = Color.Gray, fontSize = 11.sp)
        Column(Modifier.height(260.dp).verticalScroll(rememberScrollState())) {
            for (c in CONTROLS) {
                val v = values[c.key] ?: continue
                if (v.isNaN()) continue
                Row(verticalAlignment = Alignment.CenterVertically) {
                    // tapping the label goes back to the look's value
                    Text(
                        c.label, color = Color.White, fontSize = 13.sp,
                        modifier = Modifier.width(110.dp).clickable { look[c.key]?.let { values[c.key] = it } },
                    )
                    Slider(
                        value = v.coerceIn(c.min, c.max),
                        onValueChange = {
                            dragging = true
                            values[c.key] = it
                        },
                        onValueChangeFinished = { dragging = false },
                        valueRange = c.min..c.max,
                        enabled = !busy,
                        modifier = Modifier.weight(1f),
                    )
                    Text("%.2f".format(v), color = Color.Gray, fontSize = 12.sp,
                        textAlign = TextAlign.End, modifier = Modifier.width(48.dp))
                }
            }
        }
    }
}
