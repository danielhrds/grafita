package io.github.danielhrds.grafita.ui

import android.app.Activity
import android.content.ContextWrapper
import android.graphics.Bitmap
import androidx.activity.compose.BackHandler
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.systemGestureExclusion
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBars
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBars
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.PathFillType
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalView
import androidx.core.view.WindowCompat
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import io.github.danielhrds.grafita.Crop
import io.github.danielhrds.grafita.CropGrip
import io.github.danielhrds.grafita.RATIOS
import io.github.danielhrds.grafita.dragged
import kotlin.math.abs
import kotlin.math.min
import kotlin.math.roundToInt

private val Dark = Color(0xFF121116)
private val Shade = Color(0xA6000000)

/**
 * The whole photo with the crop drawn over it: the part left out stays visible under a shade,
 * so it can be brought back. Corners and sides resize, the inside moves; a 3 × 3 grid helps to
 * place things. `full` is the size of a full export, to show what the crop leaves.
 */
@Composable
fun CropScreen(
    bmp: Bitmap?,
    n: Int,
    start: Crop,
    startRatio: Int,
    startFlipped: Boolean,
    full: Pair<Int, Int>?,
    onDone: (Crop, Int, Boolean) -> Unit,
    onCancel: () -> Unit,
) {
    BackHandler { onCancel() }
    // light bar icons on the dark screen, whatever the app theme
    val view = LocalView.current
    DisposableEffect(view) {
        val window = generateSequence(view.context) { (it as? ContextWrapper)?.baseContext }
            .filterIsInstance<Activity>().firstOrNull()?.window
        val bars = window?.let { WindowCompat.getInsetsController(it, view) }
        val status = bars?.isAppearanceLightStatusBars
        val navigation = bars?.isAppearanceLightNavigationBars
        bars?.isAppearanceLightStatusBars = false
        bars?.isAppearanceLightNavigationBars = false
        onDispose {
            status?.let { bars.isAppearanceLightStatusBars = it }
            navigation?.let { bars.isAppearanceLightNavigationBars = it }
        }
    }
    var crop by remember { mutableStateOf(start) }
    var ratio by remember { mutableStateOf(startRatio) }
    var flipped by remember { mutableStateOf(startFlipped) }
    var grip by remember { mutableStateOf(CropGrip.None) }
    val frame = bmp?.let { it.width.toFloat() / it.height } ?: 1f
    // the locked shape in fractions of the frame (0: free)
    fun shape(i: Int = ratio, f: Boolean = flipped): Float =
        RATIOS[i].let { if (it.free) 0f else it.pixels(frame, f) / frame }

    fun pick(i: Int, f: Boolean) {
        ratio = i
        flipped = f
        val k = shape(i, f)
        if (k > 0f) crop = crop.fitted(k)
    }

    Column(Modifier.fillMaxSize().background(Dark).windowInsetsPadding(WindowInsets.statusBars)) {
        Row(
            Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 8.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Box(Modifier.weight(1f)) {
                Txt("Cancelar", Ty.labelStrong, color = Color.White,
                    modifier = Modifier.clip(RoundedCornerShape(18.dp)).tap(onClick = onCancel).padding(horizontal = 6.dp, vertical = 10.dp))
            }
            Txt("Cortar", Ty.heading, color = Color.White, maxLines = 1)
            Box(Modifier.weight(1f), contentAlignment = Alignment.CenterEnd) {
                PrimaryButton("Concluir", { onDone(crop, ratio, flipped) })
            }
        }

        BoxWithConstraints(Modifier.weight(1f).fillMaxWidth(), contentAlignment = Alignment.Center) {
            if (bmp == null) return@BoxWithConstraints
            val density = LocalDensity.current
            val boxW = with(density) { maxWidth.toPx() }
            val boxH = with(density) { maxHeight.toPx() }
            val padX = with(density) { 28.dp.toPx() }
            val padY = with(density) { 20.dp.toPx() }
            val scale = min((boxW - 2 * padX) / bmp.width, (boxH - 2 * padY) / bmp.height)
            val imgW = bmp.width * scale
            val imgH = bmp.height * scale
            // where the photo sits in the box
            val ox = (boxW - imgW) / 2
            val oy = (boxH - imgH) / 2
            val image = remember(bmp, n) { bmp.asImageBitmap() }
            val reach = with(density) { 28.dp.toPx() }
            Box(Modifier.size(with(density) { imgW.toDp() }, with(density) { imgH.toDp() })) {
                Image(image, "Foto inteira", Modifier.fillMaxSize(), contentScale = ContentScale.FillBounds)
                Canvas(
                    Modifier.fillMaxSize().semantics { contentDescription = "Área do corte" },
                ) {
                    val r = Rect(crop.left * size.width, crop.top * size.height, crop.right * size.width, crop.bottom * size.height)
                    // the shade over what the crop leaves out
                    val outside = Path().apply {
                        fillType = PathFillType.EvenOdd
                        addRect(Rect(Offset.Zero, size))
                        addRect(r)
                    }
                    drawPath(outside, Shade)
                    val thin = 1.dp.toPx()
                    val gridAlpha = if (grip == CropGrip.None) 0.45f else 0.8f
                    for (i in 1..2) {
                        val x = r.left + r.width * i / 3
                        val y = r.top + r.height * i / 3
                        drawLine(Color.White.copy(alpha = gridAlpha), Offset(x, r.top), Offset(x, r.bottom), thin)
                        drawLine(Color.White.copy(alpha = gridAlpha), Offset(r.left, y), Offset(r.right, y), thin)
                    }
                    drawRect(Color.White, r.topLeft, r.size, style = Stroke(1.5.dp.toPx()))
                    // corner marks
                    val arm = min(22.dp.toPx(), min(r.width, r.height) / 3)
                    val w = 4.dp.toPx()
                    for ((cx, sx) in listOf(r.left to 1f, r.right to -1f)) for ((cy, sy) in listOf(r.top to 1f, r.bottom to -1f)) {
                        drawLine(Color.White, Offset(cx, cy), Offset(cx + sx * arm, cy), w, StrokeCap.Square)
                        drawLine(Color.White, Offset(cx, cy), Offset(cx, cy + sy * arm), w, StrokeCap.Square)
                    }
                }
            }
            // Touches are taken over the whole box, not just the photo, so a side lying on the
            // photo's edge can be grabbed from outside it too; the sides are kept from the
            // system's back gesture, which starts at the screen's edges.
            Box(
                Modifier.fillMaxSize()
                    .systemGestureExclusion {
                        val t = oy + crop.top * imgH - reach
                        val b = oy + crop.bottom * imgH + reach
                        Rect(ox + crop.left * imgW - reach, t, ox + crop.left * imgW + reach, b)
                    }
                    .systemGestureExclusion {
                        val t = oy + crop.top * imgH - reach
                        val b = oy + crop.bottom * imgH + reach
                        Rect(ox + crop.right * imgW - reach, t, ox + crop.right * imgW + reach, b)
                    }
                    .pointerInput(imgW, imgH, ox, oy) {
                        var last = Offset.Zero
                        detectDragGestures(
                            onDragStart = { at ->
                                val p = at - Offset(ox, oy)
                                grip = gripAt(crop, p, imgW, imgH, reach)
                                last = p
                            },
                            onDragEnd = { grip = CropGrip.None },
                            onDragCancel = { grip = CropGrip.None },
                        ) { change, amount ->
                            if (grip == CropGrip.None) return@detectDragGestures
                            change.consume()
                            last += amount
                            crop = if (grip == CropGrip.Move) crop.moved(amount.x / imgW, amount.y / imgH)
                            else crop.dragged(grip, last.x / imgW, last.y / imgH, shape())
                        }
                    },
            )
        }

        val size = full?.let { (w, h) -> crop.pixels(w, h).let { "${it[2]} × ${it[3]} px" } } ?: ""
        Row(
            Modifier.fillMaxWidth().padding(horizontal = 18.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            Txt(size, Ty.helper, color = Color(0xFFB9B6C6), modifier = Modifier.weight(1f), maxLines = 1)
            val canFlip = !RATIOS[ratio].free && RATIOS[ratio].value != 1f
            DarkChip("Girar", on = false, enabled = canFlip,
                description = "Girar a proporção entre retrato e paisagem") { pick(ratio, !flipped) }
            DarkChip("Redefinir", on = false, enabled = !crop.isFull || ratio != 0) {
                crop = Crop.FULL; ratio = 0; flipped = false
            }
        }
        Spacer(Modifier.height(10.dp))
        val state = rememberLazyListState()
        LaunchedEffect(Unit) { if (ratio > 0) state.scrollToItem((ratio - 1).coerceAtLeast(0)) }
        LazyRow(
            state = state,
            contentPadding = PaddingValues(horizontal = 18.dp),
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            modifier = Modifier.windowInsetsPadding(WindowInsets.navigationBars).padding(bottom = 16.dp),
        ) {
            itemsIndexed(RATIOS) { i, r ->
                DarkChip(r.label(flipped && i == ratio), on = i == ratio) { pick(i, if (i == ratio) flipped else false) }
            }
        }
    }
}

@Composable
private fun DarkChip(text: String, on: Boolean, enabled: Boolean = true, description: String? = null, onClick: () -> Unit) {
    Box(
        Modifier.height(36.dp).clip(RoundedCornerShape(18.dp))
            .background(if (on) Color.White else Color(0xFF2A2833))
            .clickable(enabled = enabled, role = Role.Button, onClickLabel = description, onClick = onClick)
            .padding(horizontal = 14.dp),
        contentAlignment = Alignment.Center,
    ) {
        Txt(text, Ty.labelStrong, maxLines = 1,
            color = when { on -> LightColors.ink; enabled -> Color.White; else -> Color(0xFF6D6A78) })
    }
}

/** The part of the crop under a finger at `p`, in pixels of a `w` × `h` drawing. */
private fun gripAt(c: Crop, p: Offset, w: Float, h: Float, reach: Float): CropGrip {
    val l = c.left * w; val t = c.top * h; val r = c.right * w; val b = c.bottom * h
    val nearL = abs(p.x - l) < reach; val nearR = abs(p.x - r) < reach
    val nearT = abs(p.y - t) < reach; val nearB = abs(p.y - b) < reach
    val withinX = p.x > l - reach && p.x < r + reach
    val withinY = p.y > t - reach && p.y < b + reach
    return when {
        nearT && nearL -> CropGrip.TopLeft
        nearT && nearR -> CropGrip.TopRight
        nearB && nearL -> CropGrip.BottomLeft
        nearB && nearR -> CropGrip.BottomRight
        nearL && withinY -> CropGrip.Left
        nearR && withinY -> CropGrip.Right
        nearT && withinX -> CropGrip.Top
        nearB && withinX -> CropGrip.Bottom
        p.x in l..r && p.y in t..b -> CropGrip.Move
        else -> CropGrip.None
    }
}
