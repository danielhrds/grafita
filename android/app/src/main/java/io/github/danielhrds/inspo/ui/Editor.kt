package io.github.danielhrds.inspo.ui

import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.net.Uri
import android.provider.OpenableColumns
import android.util.Log
import androidx.activity.compose.BackHandler
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBars
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBars
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.layout.positionInRoot
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntRect
import androidx.compose.ui.unit.dp
import io.github.danielhrds.inspo.BENCHMARK_MOVES
import io.github.danielhrds.inspo.DRAG_LONG_SIDE
import io.github.danielhrds.inspo.EditState
import io.github.danielhrds.inspo.Engine
import io.github.danielhrds.inspo.LookStore
import io.github.danielhrds.inspo.PREVIEW_LONG_SIDE
import io.github.danielhrds.inspo.SECTIONS
import io.github.danielhrds.inspo.STAGES
import io.github.danielhrds.inspo.Specs
import io.github.danielhrds.inspo.formatValue
import io.github.danielhrds.inspo.textOf
import io.github.danielhrds.inspo.valuesText
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.withContext
import kotlin.math.roundToInt
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.conflate
import kotlinx.coroutines.launch

/** A rendered preview; `n` changes on every render, also when the engine reuses a bitmap. */
class Frame(val bmp: Bitmap, val n: Int)

enum class Version { Original, Film, Preset, Edited }

private fun displayName(context: Context, uri: Uri): String = (
    context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
        ?.use { c -> if (c.moveToFirst()) c.getString(0) else null }
        ?: uri.lastPathSegment?.substringAfterLast('/')
    )?.substringBeforeLast('.') ?: "photo"

val Sliders = ImageVector.Builder("sliders", 24.dp, 24.dp, 24f, 24f).apply {
    addPath(
        androidx.compose.ui.graphics.vector.addPathNodes(
            "M4 7h10M18 7h2M4 17h4M12 17h8M16 5a2 2 0 1 0 0 4a2 2 0 1 0 0-4zM10 15a2 2 0 1 0 0 4a2 2 0 1 0 0-4z",
        ),
        stroke = androidx.compose.ui.graphics.SolidColor(Color.Black), strokeLineWidth = 2f,
        strokeLineCap = androidx.compose.ui.graphics.StrokeCap.Round,
    )
}.build()

@Composable
fun Editor(
    engine: Engine,
    store: LookStore,
    uri: Uri,
    benchmark: Boolean,
    onBack: () -> Unit,
    onExported: () -> Unit,
) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val ui = remember { EditorUi(store) }
    val edit = ui.edit

    var frame by remember { mutableStateOf<Frame?>(null) }
    var frames by remember { mutableIntStateOf(0) }
    var opened by remember { mutableIntStateOf(0) }
    var busy by remember { mutableStateOf(true) }
    var dragging by remember { mutableStateOf(false) }
    var toast by remember { mutableStateOf<String?>(null) }
    var name by remember { mutableStateOf("") }
    var openedWith by remember { mutableStateOf(emptyMap<String, Float>()) }
    var compare by remember { mutableStateOf(emptyMap<Version, Bitmap>()) }
    var holding by remember { mutableStateOf(false) }

    fun atOpen(values: Map<String, Float>) = Specs.all.filter { it.atOpen }.associate { it.key to values.getValue(it.key) }

    suspend fun openWith(values: Map<String, Float>) {
        engine.open(uri, PREVIEW_LONG_SIDE, DRAG_LONG_SIDE, valuesText(values))
        openedWith = atOpen(values)
        compare = emptyMap()
    }

    // a new photo starts from the preset and the active sets, without manual changes
    LaunchedEffect(uri) {
        busy = true
        edit.manual.clear()
        try {
            val t = System.nanoTime()
            openWith(edit.values())
            name = displayName(context, uri)
            Log.i("inspo", "opened in %.2f s".format((System.nanoTime() - t) / 1e9))
            if (benchmark) {
                val keys = BENCHMARK_MOVES.keys.toList()
                val start = engine.lookValues(keys)
                for (view in 0..1) {
                    val r = engine.benchmark(BENCHMARK_MOVES, start, view)
                    Log.i("inspo", "benchmark view $view " + r.entries.joinToString("  ") { (k, ms) -> "%s %.1f ms".format(k, ms) })
                }
            }
            opened++
        } catch (e: Exception) {
            toast = "Não foi possível abrir: ${e.message}"
        } finally {
            busy = false
        }
    }

    // sets and conflict choices stay from one photo to the next
    LaunchedEffect(Unit) { snapshotFlow { edit.layersText() }.collect { store.layers = it } }

    // Re-render whenever a value moves; only the latest values are rendered. While a finger is
    // on a slider the smaller preview is used; on release, the full one.
    LaunchedEffect(opened) {
        if (opened == 0) return@LaunchedEffect
        snapshotFlow { edit.values() to dragging }.conflate().collect { (p, drag) ->
            try {
                if (atOpen(p) != openedWith) {
                    if (drag) return@collect
                    busy = true
                    openWith(p)
                    busy = false
                }
                val (bmp, _) = engine.render(p, drag)
                frame = Frame(bmp, ++frames)
            } catch (e: Exception) {
                busy = false
                toast = "Erro: ${e.message}"
            }
        }
    }

    // The photo as the phone's gallery shows it: Android's own decode of the file (for a DNG,
    // usually its embedded preview), with no inspo processing.
    var gallery by remember(uri) { mutableStateOf<Bitmap?>(null) }
    suspend fun galleryImage(): Bitmap? = gallery ?: withContext(Dispatchers.IO) {
        runCatching {
            ImageDecoder.decodeBitmap(ImageDecoder.createSource(context.contentResolver, uri)) { d, info, _ ->
                val k = PREVIEW_LONG_SIDE.toFloat() / maxOf(info.size.width, info.size.height)
                if (k < 1f) d.setTargetSize(
                    (info.size.width * k).roundToInt().coerceAtLeast(1), (info.size.height * k).roundToInt().coerceAtLeast(1),
                )
                d.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
            }
        }.getOrNull() ?: runCatching {
            context.contentResolver.loadThumbnail(uri, android.util.Size(PREVIEW_LONG_SIDE, PREVIEW_LONG_SIDE), null)
        }.getOrNull()
    }?.also { gallery = it }

    // The factory film look and the preset in use, each alone and rendered once. The engine
    // draws every render into the same bitmaps, so the result is copied and the edited values
    // are rendered again right after.
    suspend fun version(v: Version): Bitmap? = when (v) {
        Version.Edited -> null
        Version.Original -> galleryImage()
        Version.Film, Version.Preset -> compare[v] ?: runCatching {
            val values = edit.values()
            val look = if (v == Version.Film) (ui.presets.firstOrNull { it.factory } ?: edit.preset) else edit.preset
            val shot = engine.render(look.values + atOpen(values), false).first.copy(Bitmap.Config.ARGB_8888, false)
            val (bmp, _) = engine.render(values, false)
            frame = Frame(bmp, ++frames)
            shot
        }.getOrNull()?.also { compare = compare + (v to it) }
    }
    var shownVersion by remember { mutableStateOf(Version.Edited) }
    var versionBmp by remember { mutableStateOf<Bitmap?>(null) }
    var loadingVersion by remember { mutableStateOf(false) }
    val wanted = if (holding) Version.Original else if (ui.fullscreen) shownVersion else Version.Edited
    LaunchedEffect(openedWith) { compare = emptyMap() }
    LaunchedEffect(edit.preset) { compare = compare - Version.Preset }
    LaunchedEffect(wanted, edit.preset, openedWith) {
        if (wanted == Version.Edited) { versionBmp = null; return@LaunchedEffect }
        loadingVersion = true
        versionBmp = version(wanted)
        loadingVersion = false
    }

    fun export() {
        busy = true
        toast = "Exportando…"
        scope.launch {
            try {
                val e = engine.export(edit.values(), "$name-inspo")
                toast = if (e.reduced) "Salva em Pictures/inspo, reduzida a %d × %d".format(e.width, e.height)
                else "Salva em Pictures/inspo/${e.file}"
                onExported()
            } catch (e: OutOfMemoryError) {
                toast = "Memória insuficiente para exportar"
            } catch (e: Exception) {
                toast = "Erro ao exportar: ${e.message}"
            } finally {
                busy = false
            }
        }
    }
    LaunchedEffect(toast) {
        toast?.let { Log.i("inspo", it); if (!it.endsWith("…")) { delay(3500); toast = null } }
    }

    val zoom = remember { ZoomState() }
    LaunchedEffect(uri) { zoom.reset() }
    BackHandler(enabled = ui.nothingOpen && !zoom.zoomed) { onBack() }
    BackHandler(enabled = ui.nothingOpen && zoom.zoomed) { zoom.reset() }

    // The photo is drawn over the rest of the screen, in the slot left for it, so a zoomed
    // photo can grow over the header and the panel.
    var slot by remember { mutableStateOf(IntRect.Zero) }
    val density = LocalDensity.current
    Box(Modifier.fillMaxSize().background(Palette.canvas)) {
        Column(Modifier.fillMaxSize().windowInsetsPadding(WindowInsets.statusBars)) {
            Header(name, edit.preset.name, edit.hasManual, onBack, { ui.panel = Panel.Presets }, ::export, !busy)
            Box(Modifier.weight(1f).fillMaxWidth().onGloballyPositioned {
                val p = it.positionInRoot()
                slot = IntRect(p.x.roundToInt(), p.y.roundToInt(), p.x.roundToInt() + it.size.width, p.y.roundToInt() + it.size.height)
            })
            ControlPanel(ui, edit, onDrag = { dragging = it })
        }

        if (zoom.zoomed) Box(Modifier.matchParentSize().background(Palette.scrim).tap("Voltar ao tamanho normal") { zoom.reset() })

        Box(
            Modifier.offset { IntOffset(slot.left, slot.top) }
                .size(with(density) { slot.width.toDp() }, with(density) { slot.height.toDp() })
                .padding(horizontal = 16.dp, vertical = 8.dp),
            contentAlignment = Alignment.Center,
        ) {
            val bmp = versionBmp ?: frame?.bmp
            if (bmp != null) {
                val image = remember(bmp, frame?.n) { bmp.asImageBitmap() }
                Image(
                    image, "Prévia da foto",
                    Modifier.zoomable(zoom).clip(RoundedCornerShape(16.dp)).pointerInput(Unit) {
                        detectTapGestures {
                            if (zoom.zoomed) zoom.reset() else { ui.fullscreen = true; shownVersion = Version.Edited }
                        }
                    },
                    contentScale = ContentScale.Fit,
                )
            }
            if (frame == null && busy) Txt("Abrindo…", Ty.label, color = Palette.muted)
            if (frame != null && !zoom.zoomed) Box(
                Modifier.align(Alignment.BottomEnd).padding(10.dp).size(44.dp).clip(CircleShape)
                    .background(Color(0xE0FFFFFF))
                    .semantics { contentDescription = "Segure para ver a original" }
                    .pointerInput(Unit) { detectTapGestures(onPress = { holding = true; tryAwaitRelease(); holding = false }) },
                contentAlignment = Alignment.Center,
            ) { Icon(Icons.compare, Palette.ink) }
            if (holding) Tag(if (loadingVersion) "Carregando a original…" else "Original", Palette.ink, Color.White,
                Modifier.align(Alignment.TopStart).padding(10.dp))
            toast?.let {
                Box(Modifier.align(Alignment.TopCenter).padding(top = 10.dp).clip(RoundedCornerShape(50))
                    .background(Palette.ink).padding(horizontal = 14.dp, vertical = 8.dp)) {
                    Txt(it, Ty.label, color = Color.White)
                }
            }
        }

        if (ui.fullscreen) Fullscreen(
            bmp = versionBmp ?: frame?.bmp, n = frame?.n ?: 0,
            version = shownVersion, holding = holding, loading = loadingVersion,
            onVersion = { shownVersion = it }, onHold = { holding = it },
            onClose = { ui.fullscreen = false; shownVersion = Version.Edited },
        )

        Sheets(ui, edit, store, onDrag = { dragging = it })
    }
}

@Composable
private fun Header(
    name: String,
    preset: String,
    unsaved: Boolean,
    onBack: () -> Unit,
    onPreset: () -> Unit,
    onExport: () -> Unit,
    exportEnabled: Boolean,
) {
    Row(Modifier.fillMaxWidth().padding(start = 16.dp, end = 16.dp, top = 8.dp, bottom = 4.dp), verticalAlignment = Alignment.CenterVertically) {
        Box(Modifier.weight(1f), contentAlignment = Alignment.CenterStart) { RoundIcon(Icons.back, "Voltar à galeria", onBack) }
        Column(Modifier.widthIn(max = 180.dp), horizontalAlignment = Alignment.CenterHorizontally) {
            Txt(name, Ty.labelStrong, maxLines = 1)
            Row(
                Modifier.height(26.dp).clip(RoundedCornerShape(13.dp)).tap("Trocar o preset", onClick = onPreset).padding(horizontal = 8.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(5.dp),
            ) {
                if (unsaved) Dot(Palette.accent, 6.dp)
                Txt(preset, Ty.section, color = Palette.accent, maxLines = 1)
                Icon(Icons.down, Palette.accent, size = 12.dp)
            }
        }
        Box(Modifier.weight(1f), contentAlignment = Alignment.CenterEnd) { PrimaryButton("Exportar", onExport, enabled = exportEnabled) }
    }
}

@Composable
private fun CircleAction(icon: ImageVector, description: String, onClick: () -> Unit, selected: Boolean, tinted: Boolean = false, badge: Int = 0) {
    Box {
        RoundIcon(
            icon, description, onClick,
            background = if (selected) Palette.accent else if (tinted) Palette.accentSoft else Palette.canvas,
            tint = if (selected) Color.White else if (tinted) Palette.accentDeep else Palette.ink,
        )
        if (badge > 0) Box(
            Modifier.align(Alignment.TopEnd).offset(x = 2.dp, y = (-2).dp).size(20.dp).clip(CircleShape)
                .background(Palette.surface).padding(2.dp).clip(CircleShape).background(Palette.accent),
            contentAlignment = Alignment.Center,
        ) { Txt("$badge", Ty.tag, color = Color.White) }
    }
}

@Composable
private fun ControlPanel(ui: EditorUi, edit: EditState, onDrag: (Boolean) -> Unit) {
    val activeSets = edit.active.count { it.enabled }
    Column(
        Modifier.fillMaxWidth()
            .shadow(24.dp, RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp), ambientColor = Color(0x2216141F))
            .clip(RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp)).background(Palette.surface)
            .windowInsetsPadding(WindowInsets.navigationBars)
            .padding(start = 18.dp, end = 18.dp, top = 8.dp, bottom = 16.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        val sets: @Composable () -> Unit = {
            CircleAction(Icons.layers, "Sets: $activeSets ativos", { ui.panel = Panel.Sets }, false, tinted = activeSets > 0, badge = activeSets)
        }
        val advanced: @Composable () -> Unit = {
            CircleAction(Sliders, if (ui.advanced) "Voltar aos controles básicos" else "Avançado: todos os controles do motor",
                { ui.advanced = !ui.advanced }, ui.advanced)
        }
        if (ui.advanced) {
            Handle()
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Txt("Todos os controles", Ty.heading, Modifier.weight(1f))
                sets()
                advanced()
            }
        } else {
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                sets()
                Box(Modifier.weight(1f), contentAlignment = Alignment.Center) {
                    Box(Modifier.width(36.dp).height(4.dp).clip(RoundedCornerShape(2.dp)).background(Palette.handle))
                }
                advanced()
            }
            Segmented(SECTIONS.map { it.first }, ui.section, { ui.section = it }, Modifier.fillMaxWidth())
        }
        if (!ui.advanced) {
            Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                for (key in SECTIONS[ui.section].second) SliderRow(key, edit, ui, onDrag)
            }
        } else {
            LazyColumn(Modifier.fillMaxWidth().height(380.dp)) {
                for ((stage, title) in STAGES) {
                    val keys = Specs.all.filter { it.stage == stage }.map { it.key }
                    item(stage) {
                        val open = ui.openStage == stage
                        val touched = keys.count { edit.setsTouching(it) > 0 }
                        Column {
                            Divider()
                            Row(
                                Modifier.fillMaxWidth().height(48.dp).tap { ui.openStage = if (open) null else stage },
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                            ) {
                                Txt(title, Ty.labelStrong, Modifier.weight(1f))
                                if (touched > 0) Tag("sets mexem em $touched", Palette.accentSoft, Palette.accentDeep)
                                Txt("${keys.size}", Ty.value, color = Palette.muted)
                                Icon(if (open) Icons.up else Icons.down, Palette.muted, size = 16.dp)
                            }
                            if (open) {
                                for (k in keys) SliderRow(k, edit, ui, onDrag, thin = true)
                                if (keys.any { Specs[it].atOpen }) Txt(
                                    "Os marcados com “ao abrir” valem quando a foto é aberta: ao soltar, ela é reaberta.",
                                    Ty.helper, Modifier.padding(top = 6.dp),
                                )
                                Spacer(Modifier.height(10.dp))
                            }
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun SliderRow(key: String, edit: EditState, ui: EditorUi, onDrag: (Boolean) -> Unit, thin: Boolean = false) {
    val spec = Specs[key]
    val text = textOf(key)
    val b = edit.breakdown(key)
    val n = b.sets.size
    val changed = n > 0 || kotlin.math.abs(b.manual) > 1e-6f
    Column {
        Row(Modifier.height(if (thin) 28.dp else 32.dp), verticalAlignment = Alignment.CenterVertically) {
            Txt(text.label, Ty.label, maxLines = 1)
            Box(
                Modifier.size(30.dp).clip(CircleShape).semantics { contentDescription = "O que ${text.label} faz" }
                    .tap { ui.panelKey = key; ui.panel = Panel.Info },
                contentAlignment = Alignment.Center,
            ) { Icon(Icons.info, Palette.faint, size = 15.dp) }
            if (spec.atOpen) Tag("ao abrir", Palette.canvas, Palette.muted)
            if (n > 0) Tag(
                if (n > 1) "$n sets somando" else "1 set",
                if (n > 1) Palette.warnBg else Palette.accentSoft,
                if (n > 1) Palette.warnInk else Palette.accentDeep,
                Modifier.padding(start = 4.dp).tap { ui.panelKey = key; ui.panel = Panel.Origin },
            )
            Spacer(Modifier.weight(1f))
            // a fixed slot, so the value does not shift when the button appears
            Box(Modifier.size(30.dp), contentAlignment = Alignment.Center) {
                if (kotlin.math.abs(b.value - b.preset) > 1e-6f) Box(
                    Modifier.size(30.dp).clip(CircleShape).semantics { contentDescription = "Voltar ${text.label} ao valor do preset" }
                        .tap { edit.setValue(key, b.preset) },
                    contentAlignment = Alignment.Center,
                ) { Icon(Icons.reset, Palette.muted, size = 15.dp) }
            }
            Txt(
                formatValue(spec, b.value) + if (b.clipped) " · no limite" else "",
                Ty.value, Modifier.tap("De onde vem o valor") { ui.panelKey = key; ui.panel = Panel.Origin },
                color = if (b.clipped) Palette.danger else if (changed) Palette.accent else Palette.muted, maxLines = 1,
            )
        }
        ValueSlider(
            b.value, spec.min, spec.max, { edit.setValue(key, it) },
            mark = b.preset, onStart = { onDrag(true) }, onEnd = { onDrag(false) },
            description = text.label, thin = thin,
        )
    }
}

@Composable
private fun Fullscreen(
    bmp: Bitmap?,
    n: Int,
    version: Version,
    holding: Boolean,
    loading: Boolean,
    onVersion: (Version) -> Unit,
    onHold: (Boolean) -> Unit,
    onClose: () -> Unit,
) {
    val zoom = remember { ZoomState() }
    BackHandler { if (zoom.zoomed) zoom.reset() else onClose() }
    val scope = rememberCoroutineScope()
    var pressJob by remember { mutableStateOf<Job?>(null) }
    val shown = if (holding) Version.Original else version
    Box(
        Modifier.fillMaxSize().background(Palette.surface).pointerInput(Unit) {
            detectTapGestures(
                onTap = { if (zoom.zoomed) zoom.reset() else onClose() },
                onPress = {
                    // a short tap closes; holding still shows the original, unless it is a pinch
                    pressJob = scope.launch { delay(250); if (!zoom.pinching && !zoom.zoomed) onHold(true) }
                    tryAwaitRelease()
                    pressJob?.cancel()
                    onHold(false)
                },
            )
        },
        contentAlignment = Alignment.Center,
    ) {
        if (bmp != null) {
            val image = remember(bmp, n) { bmp.asImageBitmap() }
            Image(image, "Foto", Modifier.fillMaxWidth().zoomable(zoom), contentScale = ContentScale.FillWidth)
        }
        if (!zoom.zoomed) Column(
            Modifier.align(Alignment.TopCenter).windowInsetsPadding(WindowInsets.statusBars).padding(16.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Segmented(listOf("Original", "Filme", "Preset", "Editada"), shown.ordinal, { onVersion(Version.entries[it]) }, Modifier.fillMaxWidth())
            val hint = when {
                loading -> "Carregando…"
                holding -> "Segurando: original. Solte para voltar."
                shown == Version.Original -> "A foto como aparece na galeria, sem o inspo."
                shown == Version.Film -> "O filme de fábrica, sem nenhuma mudança."
                shown == Version.Preset -> "Só o preset em uso, sem sets nem ajustes seus."
                else -> "Preset, sets e seus ajustes. É o que vai ser exportado."
            }
            Box(Modifier.clip(RoundedCornerShape(10.dp)).background(Color(0xD9FFFFFF)).padding(horizontal = 10.dp, vertical = 5.dp)) {
                Txt(hint, Ty.helper, color = Palette.inkSoft)
            }
        }
        if (!zoom.zoomed) Row(
            Modifier.align(Alignment.BottomCenter).windowInsetsPadding(WindowInsets.navigationBars).padding(bottom = 20.dp)
                .height(44.dp).clip(RoundedCornerShape(22.dp)).background(Color(0xF0F4F3F8)).tap(onClick = onClose)
                .padding(horizontal = 18.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Icon(Icons.up, Palette.ink, size = 16.dp)
            Txt("Mostrar os controles", Ty.labelStrong, maxLines = 1)
        }
    }
}
