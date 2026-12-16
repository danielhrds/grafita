package io.github.danielhrds.grafita.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.graphics.FilterQuality
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.painter.Painter
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onPlaced
import androidx.compose.ui.layout.positionInParent
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.collectLatest
import kotlin.math.roundToInt

/** How long the zoom has to rest before the part on screen is rendered in detail. */
private const val SETTLE_MS = 250L

/** The part on screen is rendered a little wider, so a short pan stays sharp. */
private const val DETAIL_MARGIN = 0.15f

/** A part of the photo rendered at the resolution the zoom shows it at; `area` runs from 0 to 1 of the photo. */
class PhotoDetail(val image: ImageBitmap, val area: Rect)

/**
 * The photo, zoomable. Once a zoom rests past what `painter` has pixels for, `render` is asked
 * for the part on screen at the size it is shown, and that part is drawn over the photo until
 * the zoom leaves it or `key` changes (a new render of the photo). `render` gets the part from
 * 0 to 1 of the photo and the width in pixels it is shown at; null leaves the photo as it is.
 * `modifier` goes after the zoom, so clips and taps follow the photo.
 */
@Composable
fun ZoomablePhoto(
    painter: Painter,
    description: String,
    zoom: ZoomState,
    key: Any?,
    render: (suspend (Rect, Int) -> PhotoDetail?)?,
    modifier: Modifier = Modifier,
) {
    val ratio = painter.intrinsicSize.width / painter.intrinsicSize.height
    // where the photo sits in its parent and its size, before the zoom is applied
    var placed by remember { mutableStateOf<Triple<Offset, IntSize, IntSize>?>(null) }
    var detail by remember { mutableStateOf<PhotoDetail?>(null) }
    LaunchedEffect(key, render != null) {
        detail = null
        if (render == null) return@LaunchedEffect
        snapshotFlow { Triple(zoom.scale, zoom.offset, placed) }.collectLatest { (scale, offset, at) ->
            if (at == null) return@collectLatest
            val (pos, size, parent) = at
            // nothing to add while the photo's own pixels cover the screen
            if (scale * size.width <= painter.intrinsicSize.width * 1.1f) { detail = null; return@collectLatest }
            delay(SETTLE_MS)
            val area = visible(pos, size, parent, scale, offset) ?: return@collectLatest
            val shown = detail?.area
            if (shown != null && shown.contains(area.topLeft) && shown.contains(area.bottomRight) &&
                detail!!.image.width >= area.width * size.width * scale * 0.9f
            ) return@collectLatest
            val wide = Rect(
                (area.left - area.width * DETAIL_MARGIN).coerceAtLeast(0f),
                (area.top - area.height * DETAIL_MARGIN).coerceAtLeast(0f),
                (area.right + area.width * DETAIL_MARGIN).coerceAtMost(1f),
                (area.bottom + area.height * DETAIL_MARGIN).coerceAtMost(1f),
            )
            render(wide, (wide.width * size.width * scale).roundToInt())?.let { detail = it }
        }
    }
    Box(
        Modifier.aspectRatio(ratio)
            .onPlaced { c ->
                val parent = c.parentLayoutCoordinates?.size ?: c.size
                placed = Triple(c.positionInParent(), c.size, parent)
            }
            .zoomable(zoom)
            .then(modifier),
    ) {
        Image(painter, description, Modifier.fillMaxSize(), contentScale = ContentScale.FillBounds)
        val d = detail
        if (d != null && zoom.zoomed) Canvas(Modifier.fillMaxSize()) {
            drawImage(
                d.image,
                dstOffset = IntOffset((d.area.left * size.width).roundToInt(), (d.area.top * size.height).roundToInt()),
                dstSize = IntSize((d.area.width * size.width).roundToInt(), (d.area.height * size.height).roundToInt()),
                filterQuality = FilterQuality.High,
            )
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
