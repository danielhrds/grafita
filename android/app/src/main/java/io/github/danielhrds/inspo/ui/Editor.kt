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
import androidx.compose.foundation.layout.PaddingValues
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
import io.github.danielhrds.inspo.BENCHMARK_MOVES
import io.github.danielhrds.inspo.AutoExposure
import io.github.danielhrds.inspo.CHOICES
import io.github.danielhrds.inspo.CameraWhite
import io.github.danielhrds.inspo.Crop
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
        edit.manual.clear()
        edit.crop = Crop.FULL
        edit.cropRatio = 0
        edit.cropFlipped = false
        val t = System.nanoTime()
        try {
            openWith(edit.values(), quick = true)
            name = displayName(context, uri)
            if (!full) {
                Log.i("inspo", "reduced image opened in %.2f s".format((System.nanoTime() - t) / 1e9))
                opened++
                busy = false
                if (engine.completeOpen()) {
                    full = true
                    compare = emptyMap()
                }
            }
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
        snapshotFlow { Triple(edit.values(), dragging, edit.film) }.conflate().collect { (p, drag, film) ->
            try {
                if (atOpen(p) != openedWith) {
                    if (drag) return@collect
                    busy = true
                    openWith(p)
                    busy = false
                }
                engine.setFilm(film)
                val (bmp, _) = engine.render(p, drag)
                frame = Frame(bmp, ++frames)
                AutoExposure.value = engine.lastAuto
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
                val e = engine.export(edit.values(), "$name-inspo", edit.settings(name))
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
            Header(name, edit.preset.name, edit.hasManual, onBack, { ui.panel = Panel.Presets }, ::export, !busy && full)
            Box(Modifier.weight(1f).fillMaxWidth().onGloballyPositioned {
                val p = it.positionInRoot()
                slot = IntRect(p.x.roundToInt(), p.y.roundToInt(), p.x.roundToInt() + it.size.width, p.y.roundToInt() + it.size.height)
            })
            ControlPanel(ui, edit, remember { engine.films() }, onDrag = { dragging = it })
        }

        Box(
            Modifier.offset { IntOffset(slot.left, slot.top) }
                .size(with(density) { slot.width.toDp() }, with(density) { slot.height.toDp() })
                .clipToBounds()
                .padding(horizontal = 16.dp, vertical = 8.dp),
            contentAlignment = Alignment.Center,
        ) {
            val bmp = versionBmp ?: frame?.bmp
            if (bmp != null) {
                val painter = croppedPainter(bmp, frame?.n ?: 0, edit.crop)
                // fill the slot whatever the bitmap's size, so the smaller frames rendered while a slider moves aren't shown smaller
                Image(
                    painter, "Prévia da foto",
                    Modifier.aspectRatio(painter.intrinsicSize.width / painter.intrinsicSize.height)
                        .zoomable(zoom).clip(RoundedCornerShape(16.dp)).pointerInput(Unit) {
                        detectTapGestures {
                            if (zoom.zoomed) zoom.reset() else { ui.fullscreen = true; shownVersion = Version.Edited }
                        }
                    },
                    contentScale = ContentScale.Fit,
                )
            }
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

        if (ui.fullscreen) Fullscreen(
            bmp = versionBmp ?: frame?.bmp, n = frame?.n ?: 0, crop = edit.crop,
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

/** The advanced panel's groups: the core's stages, each with its controls. */
private val STAGE_KEYS = STAGES.map { (stage, title) -> title to Specs.all.filter { it.stage == stage }.map { it.key } }

private val CardLabel get() = Ty.label.copy(fontSize = 13.sp, lineHeight = 16.sp, color = Palette.ink)

/** Scrolls so the item sits in the middle of the row, as far as the ends allow. */
private suspend fun LazyListState.center(index: Int) {
    if (index < 0) return
    if (layoutInfo.visibleItemsInfo.none { it.index == index }) scrollToItem(index)
    val info = layoutInfo
    val item = info.visibleItemsInfo.firstOrNull { it.index == index } ?: return
    animateScrollBy(item.offset + item.size / 2f - (info.viewportStartOffset + info.viewportEndOffset) / 2f)
}

/**
 * One control at a time: the section tabs (basic) or stage chips (advanced), a row of cards
 * with each control's name and value, and the picked control's slider.
 */
@Composable
private fun ControlPanel(ui: EditorUi, edit: EditState, films: List<String>, onDrag: (Boolean) -> Unit) {
    val activeSets = edit.active.count { it.enabled }
    val groups = if (ui.advanced) STAGE_KEYS else SECTIONS
    val group = groups.indexOfFirst { ui.selected in it.second }.coerceAtLeast(0)
    // a control the basic panel lacks stays picked for when the advanced one comes back
    val selected = groups[group].second.let { if (ui.selected in it) ui.selected else it.first() }
    Column(
        Modifier.fillMaxWidth()
            .shadow(24.dp, RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp), ambientColor = Palette.shadow)
            .clip(RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp)).background(Palette.surface)
            .windowInsetsPadding(WindowInsets.navigationBars)
            .padding(top = 8.dp, bottom = 16.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Row(Modifier.fillMaxWidth().padding(horizontal = 18.dp), verticalAlignment = Alignment.CenterVertically) {
            CircleAction(Icons.layers, "Sets: $activeSets ativos", { ui.panel = Panel.Sets }, false, tinted = activeSets > 0, badge = activeSets)
            Box(Modifier.weight(1f), contentAlignment = Alignment.Center) {
                if (ui.advanced) Txt("Todos os controles", Ty.heading, maxLines = 1)
                else Box(Modifier.width(36.dp).height(4.dp).clip(RoundedCornerShape(2.dp)).background(Palette.handle))
            }
            CircleAction(Sliders, if (ui.advanced) "Voltar aos controles básicos" else "Avançado: todos os controles do motor",
                { ui.advanced = !ui.advanced }, ui.advanced)
        }
        if (ui.advanced) StageChips(groups.map { it.first }, group) { ui.selected = groups[it].second.first() }
        else Segmented(groups.map { it.first }, group, { ui.selected = groups[it].second.first() },
            Modifier.fillMaxWidth().padding(horizontal = 18.dp), height = 40.dp)
        if (!ui.advanced && groups[group].first == "Filme" && films.isNotEmpty()) FilmChips(films, edit)
        ControlStrip(
            if (ui.advanced) groups else listOf(groups[group]), selected, edit,
            onInfo = { ui.panelKey = it; ui.panel = Panel.Info },
        ) { ui.selected = it }
        Box(Modifier.padding(horizontal = 18.dp)) {
            val pad = padFor(selected)
            if (pad != null) PadRow(pad, selected, edit, ui, onDrag)
            else SliderRow(selected, edit, ui, onDrag, reserveNote = ui.advanced)
        }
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

@Composable
private fun StageChips(titles: List<String>, current: Int, onPick: (Int) -> Unit) {
    val state = rememberLazyListState()
    LaunchedEffect(current) { state.center(current) }
    LazyRow(
        state = state, contentPadding = PaddingValues(horizontal = 18.dp),
        horizontalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        itemsIndexed(titles) { i, title ->
            val on = i == current
            Box(
                Modifier.height(32.dp).clip(RoundedCornerShape(16.dp))
                    .background(if (on) Palette.accentSoft else Color.Transparent)
                    .clickable(role = Role.Tab) { onPick(i) }.padding(horizontal = 12.dp),
                contentAlignment = Alignment.Center,
            ) { Txt(title, Ty.section, color = if (on) Palette.accentDeep else Palette.muted, maxLines = 1) }
        }
    }
}

/** Cards of the same size for every control; names take up to two lines and are never cut. */
@Composable
private fun ControlStrip(
    groups: List<Pair<String, List<String>>>,
    selected: String,
    edit: EditState,
    onInfo: (String) -> Unit,
    onPick: (String) -> Unit,
) {
    val keys = groups.flatMap { it.second }
    val firsts = groups.drop(1).map { it.second.first() }.toSet()
    val state = rememberLazyListState()
    LaunchedEffect(selected, keys) { state.center(keys.indexOf(selected)) }
    val shape = RoundedCornerShape(14.dp)
    LazyRow(
        state = state, contentPadding = PaddingValues(horizontal = 18.dp),
        horizontalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        items(keys, key = { it }) { key ->
            val b = edit.breakdown(key)
            val on = key == selected
            val changed = b.sets.isNotEmpty() || kotlin.math.abs(b.manual) > 1e-6f
            Column(
                Modifier.padding(start = if (key in firsts) 12.dp else 0.dp).width(118.dp).clip(shape)
                    .background(if (on) Palette.picked else Palette.surface)
                    .border(if (on) 1.5.dp else 1.dp, if (on) Palette.accent else Palette.line, shape)
                    .clickable(role = Role.Tab, onClickLabel = textOf(key).label) { onPick(key) }
                    .padding(start = 10.dp, top = 9.dp),
            ) {
                // the exposure card also tells what the automatic exposure did, on the name's second line
                val auto = if (key == "exposure_ev") AutoExposure.value else null
                val label = buildAnnotatedString {
                    append(textOf(key).label)
                    if (auto != null) withStyle(SpanStyle(fontSize = 12.sp, color = Palette.muted)) {
                        append("\n" + AutoExposure.label())
                    }
                }
                BasicText(label, Modifier.padding(end = 10.dp), style = CardLabel, minLines = 2, maxLines = 2)
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Txt(
                        formatValue(Specs[key], b.value), Ty.value, Modifier.weight(1f), maxLines = 1,
                        color = if (b.clipped) Palette.danger else if (changed) Palette.accent else Palette.muted,
                    )
                    // its own target, so the explanation opens without picking the control
                    Box(
                        Modifier.size(34.dp).clip(CircleShape)
                            .semantics { contentDescription = "O que ${textOf(key).label} faz" }
                            .tap { onInfo(key) },
                        contentAlignment = Alignment.Center,
                    ) { Icon(Icons.info, Palette.faint, size = 15.dp) }
                }
            }
        }
    }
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
private fun PadRow(pad: PadPair, selected: String, edit: EditState, ui: EditorUi, onDrag: (Boolean) -> Unit) {
    val (x, y) = pad.keys.map { edit.breakdown(it) }
    val manual = pad.keys.any { kotlin.math.abs(edit.breakdown(it).manual) > 1e-6f }
    val changed = manual || x.sets.isNotEmpty() || y.sets.isNotEmpty()
    Column {
        Row(Modifier.height(40.dp), verticalAlignment = Alignment.CenterVertically) {
            Txt(pad.title, Ty.labelStrong, maxLines = 1)
            Box(
                Modifier.size(30.dp).clip(CircleShape).semantics { contentDescription = "O que ${textOf(selected).label} faz" }
                    .tap { ui.panelKey = selected; ui.panel = Panel.Info },
                contentAlignment = Alignment.Center,
            ) { Icon(Icons.info, Palette.faint, size = 15.dp) }
            Spacer(Modifier.weight(1f))
            Box(Modifier.size(30.dp), contentAlignment = Alignment.Center) {
                if (manual) Box(
                    Modifier.size(30.dp).clip(CircleShape).semantics { contentDescription = "Desfazer o ajuste manual de ${pad.title}" }
                        .tap { pad.keys.forEach { edit.manual.remove(it) } },
                    contentAlignment = Alignment.Center,
                ) { Icon(Icons.reset, Palette.muted, size = 15.dp) }
            }
            Txt(
                "${pad.acrossName} ${formatValue(Specs[pad.across], x.value)} · ${pad.upDownName} ${formatValue(Specs[pad.upDown], y.value)}",
                Ty.value, Modifier.tap("De onde vem o valor") { ui.panelKey = selected; ui.panel = Panel.Origin },
                color = if (changed) Palette.accent else Palette.muted, maxLines = 1,
            )
        }
        LightPad(
            toPad(pad.across, x.value), toPad(pad.upDown, y.value),
            toPad(pad.across, x.base) to toPad(pad.upDown, y.base),
            onChange = { u, v -> edit.setValue(pad.across, fromPad(pad.across, u)); edit.setValue(pad.upDown, fromPad(pad.upDown, v)) },
            onStart = { onDrag(true) }, onEnd = { onDrag(false) },
            description = pad.title,
        )
    }
}

@Composable
private fun SliderRow(key: String, edit: EditState, ui: EditorUi, onDrag: (Boolean) -> Unit, reserveNote: Boolean) {
    val spec = Specs[key]
    val text = textOf(key)
    val b = edit.breakdown(key)
    val n = b.sets.size
    val changed = n > 0 || kotlin.math.abs(b.manual) > 1e-6f
    Column {
        // two lines' height, so a long name wrapping does not move the photo
        Row(Modifier.height(40.dp), verticalAlignment = Alignment.CenterVertically) {
            Row(Modifier.weight(1f), verticalAlignment = Alignment.CenterVertically) {
            Txt(text.label, Ty.labelStrong, Modifier.weight(1f, fill = false), maxLines = 2)
            Box(
                Modifier.size(30.dp).clip(CircleShape).semantics { contentDescription = "O que ${text.label} faz" }
                    .tap { ui.panelKey = key; ui.panel = Panel.Info },
                contentAlignment = Alignment.Center,
            ) { Icon(Icons.info, Palette.faint, size = 15.dp) }
            if (n > 0) Tag(
                if (n > 1) "$n sets somando" else "1 set",
                if (n > 1) Palette.warnBg else Palette.accentSoft,
                if (n > 1) Palette.warnInk else Palette.accentDeep,
                Modifier.tap { ui.panelKey = key; ui.panel = Panel.Origin },
            )
            }
            // a fixed slot, so the value does not shift when the button appears
            Box(Modifier.size(30.dp), contentAlignment = Alignment.Center) {
                if (kotlin.math.abs(b.manual) > 1e-6f) Box(
                    Modifier.size(30.dp).clip(CircleShape).semantics { contentDescription = "Desfazer o ajuste manual de ${text.label}" }
                        .tap { edit.manual.remove(key) },
                    contentAlignment = Alignment.Center,
                ) { Icon(Icons.reset, Palette.muted, size = 15.dp) }
            }
            Txt(
                formatValue(spec, b.value) + if (b.clipped) " · no limite" else "",
                Ty.value, Modifier.tap("De onde vem o valor") { ui.panelKey = key; ui.panel = Panel.Origin },
                color = if (b.clipped) Palette.danger else if (changed) Palette.accent else Palette.muted, maxLines = 1,
            )
        }
        val camera = CameraWhite.value
        if (key == "wb_fixed_kelvin" && b.value <= 0f && camera != null) {
            // switched on at the camera's own white, so the photo does not change at the tap
            val kelvin = camera.first.roundToInt().toFloat()
            // the slider's height, so the photo above does not move when it appears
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
            mark = b.base, onStart = { onDrag(true) }, onEnd = { onDrag(false) },
            description = text.label,
        )
        // the advanced panel keeps this line for every control, so its height stays put
        if (spec.atOpen || reserveNote) Txt(if (spec.atOpen) "Usado ao abrir a foto: ao soltar, ela é reaberta." else "", Ty.helper, maxLines = 1)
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
                Image(croppedPainter(bmp, n, crop), "Foto", Modifier.fillMaxWidth().zoomable(zoom), contentScale = ContentScale.Fit)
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
                Box(Modifier.clip(RoundedCornerShape(10.dp)).background(Palette.glass).padding(horizontal = 10.dp, vertical = 5.dp)) {
                    Txt(hint, Ty.helper, color = Palette.inkSoft)
                }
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
