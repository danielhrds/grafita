package io.github.danielhrds.grafita.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.graphics.FilterQuality
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.drawscope.withTransform
import androidx.compose.ui.graphics.painter.Painter
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onPlaced
import androidx.compose.ui.layout.positionInParent
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.collectLatest
import kotlin.math.roundToInt

/** How long the zoom has to rest before the part on screen is rendered in detail. */
private const val SETTLE_MS = 60L

/** The part on screen is rendered a little wider, so the smallest pans need no new render. */
private const val DETAIL_MARGIN = 0.03f

/** A part of the photo rendered at the resolution the zoom shows it at; `area` runs from 0 to 1 of the photo. */
class PhotoDetail(val image: ImageBitmap, val area: Rect)

/** The part of the photo a zoom shows, 0 to 1 of the photo, and the width in pixels it is shown at. */
data class PhotoPart(val area: Rect, val width: Int)

/**
 * What a zoomed photo needs rendered and what is there. [ZoomablePhoto] sets `wanted`, null while
 * the photo's own pixels are enough; whoever renders sets `shown`, which stays on screen until
 * the next one takes its place.
 */
class ZoomDetail {
    var wanted by mutableStateOf<PhotoPart?>(null)
    var shown by mutableStateOf<PhotoDetail?>(null)
    private var key: Any? = null

    /** Drops what is there unless it was made for `key`. */
    fun keep(key: Any?) {
        if (key != this.key) clear()
        this.key = key
    }

    fun clear() {
        wanted = null
        shown = null
    }
}

/**
 * The photo, zoomable. Once a zoom rests past what `painter` has pixels for, the part on screen
 * is asked for in `detail` and drawn over the photo when it comes. A null `detail` leaves the
 * photo as it is; a new `key` (another crop) drops the detail there is. `inset` is the room
 * around the photo at rest, which a zoom fills up to the parent's edges. `modifier` goes after
 * the zoom, so clips and taps follow the photo.
 */
@Composable
fun ZoomablePhoto(
    painter: Painter,
    description: String,
    zoom: ZoomState,
    key: Any?,
    detail: ZoomDetail?,
    modifier: Modifier = Modifier,
    inset: PaddingValues = PaddingValues(0.dp),
) {
    val ratio = painter.intrinsicSize.width / painter.intrinsicSize.height
    // where the photo sits in its parent and its size, before the zoom is applied
    var placed by remember { mutableStateOf<Triple<Offset, IntSize, IntSize>?>(null) }
    val pixels by rememberUpdatedState(painter.intrinsicSize.width)
    LaunchedEffect(key, detail) {
        if (detail == null) return@LaunchedEffect
        detail.keep(key)
        snapshotFlow { Triple(zoom.scale, zoom.offset, placed) }.collectLatest { (scale, offset, at) ->
            if (at == null) return@collectLatest
            val (pos, size, parent) = at
            // nothing to add at rest or while the photo's own pixels cover the screen
            if (!zoom.zoomed || scale * size.width <= pixels * 1.1f) { detail.clear(); return@collectLatest }
            delay(SETTLE_MS)
            val area = visible(pos, size, parent, scale, offset) ?: return@collectLatest
            val there = detail.wanted
            if (there != null && there.area.contains(area.topLeft) && there.area.contains(area.bottomRight) &&
                there.width / there.area.width in size.width * scale * 0.95f..size.width * scale * 1.5f
            ) return@collectLatest
            val wide = Rect(
                (area.left - area.width * DETAIL_MARGIN).coerceAtLeast(0f),
                (area.top - area.height * DETAIL_MARGIN).coerceAtLeast(0f),
                (area.right + area.width * DETAIL_MARGIN).coerceAtMost(1f),
                (area.bottom + area.height * DETAIL_MARGIN).coerceAtMost(1f),
            )
            detail.wanted = PhotoPart(wide, (wide.width * size.width * scale).roundToInt())
        }
    }
    Box(
        Modifier.padding(inset).aspectRatio(ratio)
            .onPlaced { c ->
                val parent = c.parentLayoutCoordinates?.size ?: c.size
                placed = Triple(c.positionInParent(), c.size, parent)
            }
            .zoomable(zoom)
            .then(modifier),
    ) {
        Image(painter, description, Modifier.fillMaxSize(), contentScale = ContentScale.FillBounds)
        val d = detail?.shown
        if (d != null && zoom.zoomed) Canvas(Modifier.fillMaxSize()) {
            // placed by a transform: whole layout pixels would be several screen pixels off
            withTransform({
                translate(d.area.left * size.width, d.area.top * size.height)
                scale(d.area.width * size.width / d.image.width, d.area.height * size.height / d.image.height, Offset.Zero)
            }) { drawImage(d.image, dstSize = IntSize(d.image.width, d.image.height), filterQuality = FilterQuality.High) }
        }
    }
}

/**
 * The part of the photo inside its parent, from 0 to 1 of the photo, under a zoom that scales
 * by `scale` about the photo's centre and then moves it by `offset`.
 */
private fun visible(pos: Offset, size: IntSize, parent: IntSize, scale: Float, offset: Offset): Rect? {
    if (size.width == 0 || size.height == 0) return null
    val c = Offset(size.width / 2f, size.height / 2f)
    fun local(x: Float, y: Float) = c + (Offset(x, y) - pos - c - offset) / scale
    val a = local(0f, 0f)
    val b = local(parent.width.toFloat(), parent.height.toFloat())
    val r = Rect(
        (a.x / size.width).coerceIn(0f, 1f), (a.y / size.height).coerceIn(0f, 1f),
        (b.x / size.width).coerceIn(0f, 1f), (b.y / size.height).coerceIn(0f, 1f),
    )
    return if (r.width <= 0f || r.height <= 0f) null else r
}
