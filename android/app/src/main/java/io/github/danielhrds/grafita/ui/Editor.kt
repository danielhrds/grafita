package io.github.danielhrds.grafita.ui

import androidx.compose.ui.geometry.Rect
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.withTimeoutOrNull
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
import androidx.compose.foundation.layout.PaddingValues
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
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.statusBars
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.lazy.LazyListState
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.gestures.animateScrollBy
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.text.BasicText
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.unit.sp
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.withStyle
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
import androidx.compose.ui.draw.clipToBounds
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
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.graphics.painter.BitmapPainter
import androidx.compose.ui.graphics.painter.Painter
import androidx.compose.runtime.produceState
import androidx.compose.ui.unit.IntRect
import androidx.compose.ui.unit.dp
import io.github.danielhrds.grafita.ExportPrefs
import io.github.danielhrds.grafita.BENCHMARK_MOVES
import io.github.danielhrds.grafita.RenderSettings
import io.github.danielhrds.grafita.AutoExposure
import io.github.danielhrds.grafita.CHOICES
import io.github.danielhrds.grafita.CameraWhite
import io.github.danielhrds.grafita.Crop
import io.github.danielhrds.grafita.DRAG_LONG_SIDE
import io.github.danielhrds.grafita.EditState
import io.github.danielhrds.grafita.Engine
import io.github.danielhrds.grafita.LookStore
import io.github.danielhrds.grafita.PREVIEW_LONG_SIDE
import io.github.danielhrds.grafita.SECTIONS
import io.github.danielhrds.grafita.SUBGROUPS
import io.github.danielhrds.grafita.STAGES
import io.github.danielhrds.grafita.Specs
import io.github.danielhrds.grafita.formatValue
import io.github.danielhrds.grafita.textOf
import io.github.danielhrds.grafita.valuesText
import androidx.compose.foundation.ScrollState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.key
import androidx.compose.ui.layout.onPlaced
import androidx.compose.ui.layout.positionInParent
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.em
import androidx.compose.foundation.layout.heightIn
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.withContext
import kotlin.math.roundToInt
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.conflate
import kotlinx.coroutines.launch

/** A rendered preview; `n` changes on every render, also when the engine reuses a bitmap. */
class Frame(val bmp: Bitmap, val n: Int)

/** Everything a render of the open photo depends on; `part` is what a zoom shows of it. */
private data class RenderRequest(
    val values: Map<String, Float>, val dragging: Boolean, val film: String?, val crop: Crop, val part: PhotoPart?,
)

enum class Version { Original, Film, Preset, Edited }

private fun displayName(context: Context, uri: Uri): String = (
    context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
        ?.use { c -> if (c.moveToFirst()) c.getString(0) else null }
        ?: uri.lastPathSegment?.substringAfterLast('/')
    )?.substringBeforeLast('.') ?: "photo"

@Composable
fun Editor(
    engine: Engine,
    store: LookStore,
    uri: Uri,
    benchmark: Boolean,
    /** an export's recorded edit to start from, instead of the preset alone */
    restore: RenderSettings?,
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
    // false while the photo shown is its reduced image and the full one is still opening
    var full by remember { mutableStateOf(true) }
    var dragging by remember { mutableStateOf(false) }
    var toast by remember { mutableStateOf<String?>(null) }
    var name by remember { mutableStateOf("") }
    var openedWith by remember { mutableStateOf(emptyMap<String, Float>()) }
    var compare by remember { mutableStateOf(emptyMap<Version, Bitmap>()) }
    var holding by remember { mutableStateOf(false) }

    fun atOpen(values: Map<String, Float>) = Specs.all.filter { it.atOpen }.associate { it.key to values.getValue(it.key) }

    suspend fun openWith(values: Map<String, Float>, quick: Boolean = false) {
        val o = engine.open(uri, PREVIEW_LONG_SIDE, DRAG_LONG_SIDE, valuesText(values), edit.film, quick)
        CameraWhite.value = o.cameraWhite
        full = !o.reduced
        openedWith = atOpen(values)
        compare = emptyMap()
    }

    // a new photo starts from the preset and the active sets, without manual changes
    LaunchedEffect(uri) {
        busy = true
        if (restore != null) {
            edit.restore(restore, ui.presets, ui.sets)
            store.currentPreset = edit.preset.name
        } else {
            edit.manual.clear()
            edit.crop = Crop.FULL
            edit.cropRatio = 0
            edit.cropFlipped = false
        }
        val t = System.nanoTime()
        try {
            openWith(edit.values(), quick = true)
            name = displayName(context, uri)
            if (!full) {
                Log.i("grafita", "reduced image opened in %.2f s".format((System.nanoTime() - t) / 1e9))
                opened++
                busy = false
                if (engine.completeOpen()) {
                    full = true
                    compare = emptyMap()
                }
            }
            Log.i("grafita", "opened in %.2f s".format((System.nanoTime() - t) / 1e9))
            if (benchmark) {
                val keys = BENCHMARK_MOVES.keys.toList()
                val start = engine.lookValues(keys)
                for (view in 0..1) {
                    val r = engine.benchmark(BENCHMARK_MOVES, start, view)
                    Log.i("grafita", "benchmark view $view " + r.entries.joinToString("  ") { (k, ms) -> "%s %.1f ms".format(k, ms) })
                }
                val r = engine.benchmarkZoom(BENCHMARK_MOVES, start, 1440, 1500)
                Log.i("grafita", "benchmark zoom " + r.entries.joinToString("  ") { (k, ms) -> "%s %.1f ms".format(k, ms) })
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

    // the zoom of the photo in front: the compare screen starts its own
    val sharp = remember(ui.fullscreen) { ZoomDetail() }

    // A part of the edited photo at the resolution a zoom shows it at; `part` is within the crop.
    suspend fun detail(values: Map<String, Float>, c: Crop, part: PhotoPart): PhotoDetail? {
        val a = part.area
        val d = engine.detail(
            values,
            c.left + a.left * c.width, c.top + a.top * c.height,
            c.left + a.right * c.width, c.top + a.bottom * c.height, part.width,
        ) ?: return null
        return PhotoDetail(
            d.bitmap.asImageBitmap(),
            Rect((d.left - c.left) / c.width, (d.top - c.top) / c.height, (d.right - c.left) / c.width, (d.bottom - c.top) / c.height),
        )
    }

    // Re-render whenever a value moves; only the latest values are rendered. While a finger is
    // on a slider the smaller preview is used; on release, the full one. A zoomed photo is
    // covered by the detail, which moves with the values at its own resolution all along; the
    // preview under it follows once the finger lifts, for when the zoom ends.
    LaunchedEffect(opened, sharp) {
        if (opened == 0) return@LaunchedEffect
        var drawn: Any? = null
        snapshotFlow { RenderRequest(edit.values(), dragging, edit.film, edit.crop, sharp.wanted) }.conflate().collect { r ->
            val (p, drag, film, crop, part) = r
            try {
                if (atOpen(p) != openedWith) {
                    if (drag) return@collect
                    busy = true
                    openWith(p)
                    busy = false
                }
                engine.setFilm(film)
                if (part != null) {
                    val d = detail(p, crop, part)
                    // a zoom that ended or a crop that changed meanwhile has no place for it
                    if (d != null && sharp.wanted != null && edit.crop == crop) sharp.shown = d
                    AutoExposure.value = engine.lastAuto
                    if (d != null && drag) return@collect
                } else engine.endDetail()
                if (drawn == Triple(p, drag, film)) return@collect
                val (bmp, _) = engine.render(p, drag)
                frame = Frame(bmp, ++frames)
                drawn = Triple(p, drag, film)
                AutoExposure.value = engine.lastAuto
            } catch (e: Exception) {
                busy = false
                toast = "Erro: ${e.message}"
            }
        }
    }

    // The photo as the phone's gallery shows it: Android's own decode of the file (for a DNG,
    // usually its embedded preview), with no grafita processing.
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
        if (wanted == Version.Edited) { versionBmp = null; loadingVersion = false; return@LaunchedEffect }
        loadingVersion = true
        // a new choice cancels this load midway, so the flag is cleared here and not only after it
        try { versionBmp = version(wanted) } finally { loadingVersion = false }
    }

    fun export() {
        busy = true
        toast = "Exportando…"
        scope.launch {
            try {
                val e = engine.export(edit.values(), "$name-grafita", edit.settings(name), ExportPrefs(context).format)
                toast = if (e.reduced) "Salva em Pictures/grafita, reduzida a %d × %d".format(e.width, e.height)
                else "Salva em Pictures/grafita/${e.file}"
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
        toast?.let { Log.i("grafita", it); if (!it.endsWith("…")) { delay(3500); toast = null } }
    }

    val fullSize by produceState<Pair<Int, Int>?>(null, opened) { if (opened > 0) value = runCatching { engine.fullSize() }.getOrNull() }
    val zoom = remember { ZoomState() }
    LaunchedEffect(uri) { zoom.reset() }
    BackHandler(enabled = ui.nothingOpen && !zoom.zoomed) { onBack() }
    BackHandler(enabled = ui.nothingOpen && zoom.zoomed) { zoom.reset() }

    // The photo is drawn in the slot left for it and zooms inside it, so the controls stay
    // usable on a zoomed photo.
    var slot by remember { mutableStateOf(IntRect.Zero) }
    val density = LocalDensity.current
    Box(Modifier.fillMaxSize().background(Palette.canvas)) {
        Column(Modifier.fillMaxSize().windowInsetsPadding(WindowInsets.statusBars)) {
            Header(edit.preset.name, edit.active.count { it.enabled }, edit.hasManual, onBack, { ui.panel = Panel.Presets }, ::export, !busy && full)
            Box(Modifier.weight(1f).fillMaxWidth().onGloballyPositioned {
                val p = it.positionInRoot()
                slot = IntRect(p.x.roundToInt(), p.y.roundToInt(), p.x.roundToInt() + it.size.width, p.y.roundToInt() + it.size.height)
            })
            ControlPanel(ui, edit, remember { engine.films() }, still = { zoom.zoomed }, onDrag = { dragging = it })
        }

        Box(
            Modifier.offset { IntOffset(slot.left, slot.top) }
                .size(with(density) { slot.width.toDp() }, with(density) { slot.height.toDp() })
                .clipToBounds(),
            contentAlignment = Alignment.Center,
        ) {
            val inset = PaddingValues(horizontal = 16.dp, vertical = 8.dp)
            val bmp = versionBmp ?: frame?.bmp
            if (bmp != null) {
                val painter = croppedPainter(bmp, frame?.n ?: 0, edit.crop)
                // fills the slot whatever the bitmap's size, so the smaller frames rendered while a slider moves aren't shown smaller
                ZoomablePhoto(
                    painter, "Prévia da foto", zoom,
                    key = edit.crop, detail = sharp.takeIf { versionBmp == null && full && !ui.fullscreen },
                    modifier = Modifier.clip(RoundedCornerShape(16.dp)).pointerInput(Unit) {
                        detectTapGestures {
                            if (zoom.zoomed) zoom.reset() else { ui.fullscreen = true; shownVersion = Version.Edited }
                        }
                    },
                    inset = inset,
                )
            }
            Box(Modifier.fillMaxSize().padding(inset), contentAlignment = Alignment.Center) {
                if (frame == null && busy) Txt("Abrindo…", Ty.label, color = Palette.muted)
                if (frame != null) Box(
                    Modifier.align(Alignment.BottomEnd).padding(10.dp).size(44.dp).clip(CircleShape)
                        .background(Palette.glass)
                        .semantics { contentDescription = "Segure para ver a original" }
                        .pointerInput(Unit) { detectTapGestures(onPress = { holding = true; tryAwaitRelease(); holding = false }) },
                    contentAlignment = Alignment.Center,
                ) { Icon(Icons.compare, Palette.ink) }
                if (holding) Tag(if (loadingVersion) "Carregando a original…" else "Original", Palette.ink, Palette.onInk,
                    Modifier.align(Alignment.TopStart).padding(10.dp))
                toast?.let {
                    Box(Modifier.align(Alignment.TopCenter).padding(top = 10.dp).clip(RoundedCornerShape(50))
                        .background(Palette.ink).padding(horizontal = 14.dp, vertical = 8.dp)) {
                        Txt(it, Ty.label, color = Palette.onInk)
                    }
                }
            }
        }

        if (ui.fullscreen) Fullscreen(
            bmp = versionBmp ?: frame?.bmp, n = frame?.n ?: 0, crop = edit.crop,
            detail = sharp.takeIf { versionBmp == null && full },
            onCrop = { ui.cropping = true },
            version = shownVersion, holding = holding, loading = loadingVersion,
            onVersion = { shownVersion = it }, onHold = { holding = it },
            onClose = { ui.fullscreen = false; shownVersion = Version.Edited },
        )

        if (ui.cropping) CropScreen(
            bmp = frame?.bmp, n = frame?.n ?: 0,
            start = edit.crop, startRatio = edit.cropRatio, startFlipped = edit.cropFlipped, full = fullSize,
            onDone = { c, r, f -> edit.crop = c; edit.cropRatio = r; edit.cropFlipped = f; ui.cropping = false },
            onCancel = { ui.cropping = false },
        )

        Sheets(ui, edit, store, onDrag = { dragging = it })
    }
}

@Composable
private fun Header(
    preset: String,
    sets: Int,
    unsaved: Boolean,
    onBack: () -> Unit,
    onPreset: () -> Unit,
    onExport: () -> Unit,
    exportEnabled: Boolean,
) {
    // back and export at the ends, the preset centred on the bar as the screen's title
    Box(Modifier.fillMaxWidth().height(60.dp).padding(horizontal = 12.dp)) {
        RoundIcon(Icons.back, "Voltar à galeria", onBack, Modifier.align(Alignment.CenterStart), background = Color.Transparent)
        Column(
            Modifier.align(Alignment.Center).widthIn(max = 160.dp).clip(RoundedCornerShape(12.dp))
                .tap("Trocar o preset e os sets", onClick = onPreset).padding(horizontal = 8.dp, vertical = 4.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                if (unsaved) Dot(Palette.accent, 6.dp)
                Txt(preset, Ty.labelStrong.copy(fontSize = 15.sp, lineHeight = 20.sp), Modifier.weight(1f, fill = false), maxLines = 1)
                Icon(Icons.down, Palette.muted, size = 14.dp)
            }
            if (sets > 0) Txt("+ $sets ${if (sets == 1) "set" else "sets"}", Ty.tag, color = Palette.accentDeep, maxLines = 1)
        }
        PrimaryButton("Exportar", onExport, Modifier.align(Alignment.CenterEnd), enabled = exportEnabled, height = 40.dp)
    }
}

/** The advanced panel's groups: the core's stages, each with its controls. */
private val STAGE_KEYS = STAGES.map { (stage, title) -> title to Specs.all.filter { it.stage == stage }.map { it.key } }

/** The basic sections, then the advanced panel as one more tab. */
private val TABS = SECTIONS.map { it.first } + "Tudo"

/** A drag shorter than this is a nudge: the panel stays as it is. */
private const val COLLAPSE_AFTER_MS = 180L

/** After a release the panel waits this long before coming back, so quick nudges in a row don't make it blink. */
private const val EXPAND_AFTER_MS = 350L

/** The list's height in the basic panel; the advanced one gives the stage chips their room out of it. */
private val LIST_HEIGHT = 250.dp
private val CHIPS_HEIGHT = 36.dp
private val GAP = 14.dp

/** Scrolls so the item sits in the middle of the row, as far as the ends allow. */
private suspend fun LazyListState.center(index: Int) {
    if (index < 0) return
    if (layoutInfo.visibleItemsInfo.none { it.index == index }) scrollToItem(index)
    val info = layoutInfo
    val item = info.visibleItemsInfo.firstOrNull { it.index == index } ?: return
    animateScrollBy(item.offset + item.size / 2f - (info.viewportStartOffset + info.viewportEndOffset) / 2f)
}

/**
 * The section tabs, with "Tudo" for every control of the engine by stage, over a list of the
 * section's controls. While a finger drags one control, the panel keeps only that control, so
 * the photo gets the room; `still` keeps the whole panel, so a zoomed photo stays in place.
 */
@Composable
private fun ControlPanel(ui: EditorUi, edit: EditState, films: List<String>, still: () -> Boolean, onDrag: (Boolean) -> Unit) {
    var held by remember { mutableStateOf<String?>(null) }
    var collapsed by remember { mutableStateOf(false) }
    LaunchedEffect(held) {
        if (held != null) { delay(COLLAPSE_AFTER_MS); collapsed = !still() } else { delay(EXPAND_AFTER_MS); collapsed = false }
    }
    val scroll = rememberScrollState()
    // the list shrinks to one control while collapsed, which scrolls it to the top; where it
    // was is taken when the drag starts, before that, and comes back after
    var kept by remember { mutableIntStateOf(0) }
    val drag: (String, Boolean) -> Unit = { key, on ->
        if (on && held == null && !collapsed) kept = scroll.value
        held = if (on) key else null
        onDrag(on)
    }
    val only = if (collapsed) held else null
    val tab = if (ui.advanced) SECTIONS.size else SECTIONS.indexOfFirst { ui.selected in it.second }.coerceAtLeast(0)
    LaunchedEffect(only) {
        if (only != null) return@LaunchedEffect
        // the whole list has to be laid out again before it can scroll that far
        withTimeoutOrNull(500) { snapshotFlow { scroll.maxValue }.first { it >= kept } }
        scroll.scrollTo(kept)
    }
    LaunchedEffect(tab) { scroll.scrollTo(0) }
    Column(
        Modifier.fillMaxWidth()
            .shadow(24.dp, RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp), ambientColor = Palette.shadow)
            .clip(RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp)).background(Palette.surface)
            .windowInsetsPadding(WindowInsets.navigationBars)
            .padding(top = if (only != null) 8.dp else 14.dp, bottom = 12.dp),
        verticalArrangement = Arrangement.spacedBy(GAP),
    ) {
        if (only == null) Segmented(
            TABS, tab,
            { i -> if (i == SECTIONS.size) ui.advanced = true else { ui.advanced = false; ui.selected = SECTIONS[i].second.first() } },
            Modifier.fillMaxWidth().padding(horizontal = 18.dp), height = 40.dp,
        )
        if (ui.advanced) AdvancedList(edit, ui, scroll, only, drag)
        else {
            val (title, keys) = SECTIONS[tab]
            Column(
                Modifier.fillMaxWidth().then(if (only == null) Modifier.height(LIST_HEIGHT) else Modifier).verticalScroll(scroll),
            ) {
                if (only == null && title == "Filme" && films.isNotEmpty()) FilmChips(films, edit)
                for (key in keys) key(key) {
                    val shown = only == null || only == key || padFor(key)?.across == only
                    if (shown) {
                        if (only == null) SUBGROUPS[key]?.let { SubTitle(it) }
                        ControlItem(key, edit, ui, drag)
                    }
                }
            }
        }
    }
}

/** Every control by stage; the chips jump to a stage and follow the scroll. */
@Composable
private fun AdvancedList(edit: EditState, ui: EditorUi, scroll: ScrollState, only: String?, drag: (String, Boolean) -> Unit) {
    val scope = rememberCoroutineScope()
    val tops = remember { mutableStateMapOf<Int, Int>() }
    val current by remember { derivedStateOf { tops.entries.filter { it.value <= scroll.value + 4 }.maxByOrNull { it.value }?.key ?: 0 } }
    if (only == null) StageChips(STAGE_KEYS.map { it.first }, current) { i -> tops[i]?.let { scope.launch { scroll.animateScrollTo(it) } } }
    Column(
        Modifier.fillMaxWidth()
            .then(if (only == null) Modifier.height(LIST_HEIGHT - CHIPS_HEIGHT - GAP) else Modifier)
            .verticalScroll(scroll),
    ) {
        STAGE_KEYS.forEachIndexed { i, (title, keys) ->
            if (only == null) SubTitle(title, Modifier.onPlaced { tops[i] = it.positionInParent().y.roundToInt() })
            for (key in keys) key(key) {
                val pad = padFor(key)
                // a pad shows once, at its first control
                if (pad == null || pad.across == key) {
                    if (only == null || only == key) ControlItem(key, edit, ui, drag)
                }
            }
        }
    }
}

@Composable
private fun SubTitle(text: String, modifier: Modifier = Modifier) {
    Txt(
        text.uppercase(), Ty.tag.copy(letterSpacing = 0.05.em), modifier.padding(start = 18.dp, end = 18.dp, top = 14.dp, bottom = 2.dp),
        color = Palette.muted, maxLines = 1,
    )
}

@Composable
private fun StageChips(titles: List<String>, current: Int, onPick: (Int) -> Unit) {
    val state = rememberLazyListState()
    LaunchedEffect(current) { state.center(current) }
    LazyRow(
        Modifier.height(CHIPS_HEIGHT),
        state = state, contentPadding = PaddingValues(horizontal = 18.dp),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        itemsIndexed(titles) { i, title ->
            val on = i == current
            Box(
                Modifier.height(CHIPS_HEIGHT).clip(RoundedCornerShape(18.dp))
                    .background(if (on) Palette.ink else Palette.canvas)
                    .clickable(role = Role.Tab) { onPick(i) }.padding(horizontal = 14.dp),
                contentAlignment = Alignment.Center,
            ) { Txt(title, Ty.label, color = if (on) Palette.onInk else Palette.inkSoft, maxLines = 1) }
        }
    }
}

/** One control as a list row: a pad for the pairs edited as a colour, a slider or named choices for the rest. */
@Composable
private fun ControlItem(key: String, edit: EditState, ui: EditorUi, drag: (String, Boolean) -> Unit) {
    val pad = padFor(key)
    when {
        key == WHEEL_HUE -> WheelItem(edit, ui, drag)
        key == WHEEL_STRENGTH -> Unit
        pad == null -> SliderItem(key, edit, ui, drag)
        pad.across == key -> PadItem(pad, edit, ui, drag)
    }
}

/** The film the photo is rendered with: the default table first, then the ones in `films`. */
@Composable
private fun FilmChips(films: List<String>, edit: EditState) {
    val options = listOf<String?>(null) + films.sortedBy { f -> FILM_ORDER.indexOf(f).let { if (it < 0) FILM_ORDER.size else it } }
    val state = rememberLazyListState()
    LaunchedEffect(Unit) { state.center(options.indexOf(edit.film).coerceAtLeast(0)) }
    LazyRow(
        state = state, contentPadding = PaddingValues(horizontal = 18.dp),
        horizontalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        items(options, key = { it ?: "" }) { film ->
            val on = film == edit.film
            // not Chip: its text takes a weight, which is zero width in a scrolling row
            Box(
                Modifier.height(36.dp).clip(RoundedCornerShape(18.dp))
                    .background(if (on) Palette.accentSoft else Palette.canvas)
                    .clickable(role = Role.RadioButton) { edit.film = film }.padding(horizontal = 14.dp),
                contentAlignment = Alignment.Center,
            ) { Txt(filmLabel(film), Ty.labelStrong, color = if (on) Palette.accentDeep else Palette.ink, maxLines = 1) }
        }
    }
}

/** Cinema first (the default is one), then colour negative, then slide; others after them. */
private val FILM_ORDER = listOf(
    "kodak_vision3_50d", "kodak_vision3_200t", "kodak_vision3_500t",
    "kodak_portra_160", "kodak_portra_400", "kodak_portra_800", "kodak_ektar_100", "kodak_gold_200",
    "kodak_ultramax_400", "fujifilm_c200", "fujifilm_pro_400h", "fujifilm_xtra_400",
    "fujifilm_velvia_100", "fujifilm_provia_100f", "kodak_ektachrome_100", "kodak_kodachrome_64",
)

/** "kodak_portra_400" → "Portra 400", "fujifilm_c200" → "Fuji C200"; null is the default table. */
private fun filmLabel(film: String?): String {
    if (film == null) return "Vision3 250D"
    val words = film.split('_').drop(1).map { w ->
        when {
            w == "vision3" -> "Vision3"
            w == "xtra" -> "X-Tra"
            w == "pro" -> "Pro"
            w.any { it.isDigit() } -> w.uppercase()
            else -> w.replaceFirstChar { it.uppercase() }
        }
    }
    return (if (film.startsWith("fujifilm_")) "Fuji " else "") + words.joinToString(" ")
}

/**
 * Two controls edited together on a pad, as a colour: across from cool to warm, up and down from
 * green to magenta. The pad runs over each control's whole range.
 */
private class PadPair(val title: String, val across: String, val upDown: String, val acrossName: String, val upDownName: String) {
    val keys get() = listOf(across, upDown)
}

private val PADS = listOf(
    PadPair("Cor da luz", "wb_temperature", "wb_tint", "Temp.", "Tom"),
    PadPair("Cor das sombras", "finish_shadow_warmth", "finish_shadow_tint", "Calor", "Tom"),
)

private fun padFor(key: String) = PADS.firstOrNull { key in it.keys }

/** A value as a pad position from -1 to 1 over its range, and back. */
private fun toPad(key: String, v: Float) = Specs[key].let { (v - it.min) / (it.max - it.min) * 2 - 1 }
private fun fromPad(key: String, u: Float) = Specs[key].let { it.min + (u + 1) / 2 * (it.max - it.min) }

@Composable
private fun PadItem(pad: PadPair, edit: EditState, ui: EditorUi, drag: (String, Boolean) -> Unit) {
    val (x, y) = pad.keys.map { edit.breakdown(it) }
    val manual = pad.keys.any { kotlin.math.abs(edit.breakdown(it).manual) > 1e-6f }
    val changed = manual || x.sets.isNotEmpty() || y.sets.isNotEmpty()
    Column(Modifier.fillMaxWidth().padding(start = 18.dp, end = 18.dp, bottom = 8.dp)) {
        Row(Modifier.height(40.dp), verticalAlignment = Alignment.CenterVertically) {
            Txt(pad.title, Ty.label, Modifier.weight(1f).tap("O que ${pad.title} faz") { ui.panelKey = pad.across; ui.panel = Panel.Info }, maxLines = 1)
            ResetSlot(pad.title, manual) { pad.keys.forEach { edit.manual.remove(it) } }
            Txt(
                "${pad.acrossName} ${formatValue(Specs[pad.across], x.value)} · ${pad.upDownName} ${formatValue(Specs[pad.upDown], y.value)}",
                Ty.value, Modifier.tap("De onde vem o valor") { ui.panelKey = pad.across; ui.panel = Panel.Origin },
                color = if (changed) Palette.accent else Palette.muted, maxLines = 1,
            )
        }
        LightPad(
            toPad(pad.across, x.value), toPad(pad.upDown, y.value),
            toPad(pad.across, x.base) to toPad(pad.upDown, y.base),
            onChange = { u, v -> edit.setValue(pad.across, fromPad(pad.across, u)); edit.setValue(pad.upDown, fromPad(pad.upDown, v)) },
            onStart = { drag(pad.across, true) }, onEnd = { drag(pad.across, false) },
            // lower than the pad's own default, so the list shows more than the pad
            modifier = Modifier.height(88.dp),
            description = pad.title,
        )
    }
}

/** The streak colour, hue and strength, on one wheel. */
private const val WHEEL_HUE = "streak_hue"
private const val WHEEL_STRENGTH = "streak_color"

@Composable
private fun WheelItem(edit: EditState, ui: EditorUi, drag: (String, Boolean) -> Unit) {
    val hue = edit.breakdown(WHEEL_HUE)
    val strength = edit.breakdown(WHEEL_STRENGTH)
    val keys = listOf(WHEEL_HUE, WHEEL_STRENGTH)
    val manual = keys.any { kotlin.math.abs(edit.breakdown(it).manual) > 1e-6f }
    val changed = manual || hue.sets.isNotEmpty() || strength.sets.isNotEmpty()
    val title = textOf(WHEEL_HUE).label
    Column(Modifier.fillMaxWidth().padding(start = 18.dp, end = 18.dp, bottom = 8.dp)) {
        Row(Modifier.height(40.dp), verticalAlignment = Alignment.CenterVertically) {
            Txt(title, Ty.label, Modifier.weight(1f).tap("O que $title faz") { ui.panelKey = WHEEL_HUE; ui.panel = Panel.Info }, maxLines = 1)
            ResetSlot(title, manual) { keys.forEach { edit.manual.remove(it) } }
            Txt(
                "${formatValue(Specs[WHEEL_HUE], hue.value)} · Força ${formatValue(Specs[WHEEL_STRENGTH], strength.value)}",
                Ty.value, Modifier.tap("De onde vem o valor") { ui.panelKey = WHEEL_HUE; ui.panel = Panel.Origin },
                color = if (changed) Palette.accent else Palette.muted, maxLines = 1,
            )
        }
        ColorWheel(
            hue.value, strength.value, hue.base to strength.base,
            onChange = { h, st -> edit.setValue(WHEEL_HUE, h); edit.setValue(WHEEL_STRENGTH, st) },
            onStart = { drag(WHEEL_HUE, true) }, onEnd = { drag(WHEEL_HUE, false) },
            description = title,
            modifier = Modifier.align(Alignment.CenterHorizontally),
        )
    }
}

/** Undoes the manual change of `keys`; the same size whether shown or not, so the value beside it stays put. */
@Composable
private fun ResetSlot(label: String, manual: Boolean, onReset: () -> Unit) {
    Box(Modifier.size(32.dp), contentAlignment = Alignment.Center) {
        if (manual) Box(
            Modifier.size(32.dp).clip(CircleShape).semantics { contentDescription = "Desfazer o ajuste manual de $label" }
                .tap(onClick = onReset),
            contentAlignment = Alignment.Center,
        ) { Icon(Icons.reset, Palette.muted, size = 16.dp) }
    }
}

/**
 * Name (opens what it does), the undo and the value (opens where it comes from) on one line,
 * and the control under them across the whole width.
 */
@Composable
private fun SliderItem(key: String, edit: EditState, ui: EditorUi, drag: (String, Boolean) -> Unit) {
    val spec = Specs[key]
    val text = textOf(key)
    val b = edit.breakdown(key)
    val n = b.sets.size
    val manual = kotlin.math.abs(b.manual) > 1e-6f
    val changed = n > 0 || manual
    Column(Modifier.fillMaxWidth().padding(start = 18.dp, end = 18.dp, top = 6.dp, bottom = 4.dp)) {
        Row(Modifier.height(32.dp), verticalAlignment = Alignment.CenterVertically) {
            Row(
                Modifier.weight(1f).clip(RoundedCornerShape(8.dp)).tap("O que ${text.label} faz") { ui.panelKey = key; ui.panel = Panel.Info },
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Txt(text.label, Ty.label, Modifier.weight(1f, fill = false), maxLines = 1)
                // the exposure also tells what the automatic exposure did
                if (key == "exposure_ev") AutoExposure.label()?.let { Txt(it, Ty.helper, maxLines = 1) }
                if (n > 0) Tag(
                    if (n > 1) "$n sets somando" else "1 set",
                    if (n > 1) Palette.warnBg else Palette.accentSoft,
                    if (n > 1) Palette.warnInk else Palette.accentDeep,
                )
            }
            ResetSlot(text.label, manual) { edit.manual.remove(key) }
            if (key !in CHOICES) Txt(
                formatValue(spec, b.value) + if (b.clipped) " · no limite" else "", Ty.value,
                Modifier.widthIn(min = 48.dp).tap("De onde vem o valor") { ui.panelKey = key; ui.panel = Panel.Origin },
                color = if (b.clipped) Palette.danger else if (changed) Palette.accent else Palette.muted,
                maxLines = 1, align = TextAlign.End,
            )
        }
        val camera = CameraWhite.value
        if (key == "wb_fixed_kelvin" && b.value <= 0f && camera != null) {
            // switched on at the camera's own white, so the photo does not change at the tap
            val kelvin = camera.first.roundToInt().toFloat()
            Row(
                Modifier.height(30.dp).clip(RoundedCornerShape(15.dp)).background(Palette.canvas)
                    .tap { edit.setValue("wb_fixed_kelvin", kelvin); edit.setValue("wb_fixed_duv", camera.second) }
                    .padding(horizontal = 12.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                Icon(Icons.lock, Palette.ink, size = 14.dp)
                Txt("Fixar no branco da câmera (%.0f K)".format(kelvin), Ty.label, maxLines = 1)
            }
        } else if (key in CHOICES) ChoiceChips(CHOICES.getValue(key), b.value) { edit.setValue(key, it) }
        else ValueSlider(
            b.value, spec.min, spec.max, { edit.setValue(key, it) },
            mark = b.base, onStart = { drag(key, true) }, onEnd = { drag(key, false) },
            description = text.label,
        )
        if (spec.atOpen) Txt("Usado ao abrir a foto: ao soltar, ela é reaberta.", Ty.helper, maxLines = 1)
    }
}

/** The named values of a [CHOICES] parameter, the one at `value` marked. */
@Composable
private fun ChoiceChips(options: List<Pair<Float, String>>, value: Float, onPick: (Float) -> Unit) {
    // the slider's height, so the photo above does not move
    LazyRow(Modifier.height(30.dp), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
        items(options, key = { it.first }) { (v, label) ->
            val on = kotlin.math.abs(v - value) < 0.01f
            Box(
                Modifier.height(30.dp).clip(RoundedCornerShape(15.dp))
                    .background(if (on) Palette.accentSoft else Palette.canvas)
                    .clickable(role = Role.RadioButton) { onPick(v) }.padding(horizontal = 12.dp),
                contentAlignment = Alignment.Center,
            ) { Txt(label, Ty.label, color = if (on) Palette.accentDeep else Palette.ink, maxLines = 1) }
        }
    }
}

@Composable
private fun Fullscreen(
    bmp: Bitmap?,
    n: Int,
    crop: Crop,
    /** the edited photo in detail for a zoom; null when another version is shown */
    detail: ZoomDetail?,
    onCrop: () -> Unit,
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
    Column(Modifier.fillMaxSize().background(Palette.surface)) {
        // the version picker and its note above the photo, never over it
        Column(
            Modifier.fillMaxWidth().windowInsetsPadding(WindowInsets.statusBars).padding(16.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Segmented(listOf("Original", "Filme", "Preset", "Editada"), shown.ordinal, { onVersion(Version.entries[it]) }, Modifier.fillMaxWidth())
            val hint = when {
                loading -> "Carregando…"
                holding -> "Segurando: original. Solte para voltar."
                shown == Version.Original -> "A foto como aparece na galeria, sem o grafita."
                shown == Version.Film -> "O filme de fábrica, sem nenhuma mudança."
                shown == Version.Preset -> "Só o preset em uso, sem sets nem ajustes seus."
                else -> "Preset, sets e seus ajustes. É o que vai ser exportado."
            }
            Txt(hint, Ty.helper, color = Palette.muted, maxLines = 1)
        }
        Box(
            Modifier.weight(1f).fillMaxWidth().clipToBounds().pointerInput(Unit) {
                detectTapGestures(
                    onTap = { if (zoom.zoomed) zoom.reset() },
                    onPress = {
                        // holding shows the original, unless it is a pinch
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
                ZoomablePhoto(croppedPainter(bmp, n, crop), "Foto", zoom, key = crop,
                    detail = if (shown == Version.Edited) detail else null)
            }
        }
        // tools that act on the whole photo, apart from it; the way back to the controls at the end
        Row(
            Modifier.fillMaxWidth()
                .shadow(16.dp, ambientColor = Palette.shadow)
                .background(Palette.surface)
                .windowInsetsPadding(WindowInsets.navigationBars)
                .padding(horizontal = 12.dp, vertical = 6.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            ToolButton(Icons.crop, if (crop.isFull) "Cortar" else "Cortada", onCrop, active = !crop.isFull)
            Spacer(Modifier.weight(1f))
            ToolButton(Icons.up, "Controles", onClose)
        }
    }
}

/** An icon over its name, for the compare screen's bottom bar. */
@Composable
private fun ToolButton(icon: ImageVector, label: String, onClick: () -> Unit, active: Boolean = false) {
    val tint = if (active) Palette.accentDeep else Palette.ink
    Column(
        Modifier.widthIn(min = 72.dp).clip(RoundedCornerShape(14.dp))
            .background(if (active) Palette.accentSoft else Color.Transparent)
            .tap(onClick = onClick).padding(horizontal = 12.dp, vertical = 8.dp),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        Icon(icon, tint, size = 22.dp)
        Txt(label, Ty.tag, color = tint, maxLines = 1)
    }
}


/** The kept part of `bmp`, drawn from the bitmap itself without a copy. */
@Composable
private fun croppedPainter(bmp: Bitmap, n: Int, crop: Crop): Painter {
    val image = remember(bmp, n) { bmp.asImageBitmap() }
    return remember(image, crop) {
        val (x, y, w, h) = crop.pixels(bmp.width, bmp.height).toList()
        BitmapPainter(image, IntOffset(x, y), IntSize(w, h))
    }
}
