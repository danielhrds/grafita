package io.github.danielhrds.grafita.ui

import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.calculateCentroid
import androidx.compose.foundation.gestures.calculatePan
import androidx.compose.foundation.gestures.calculateZoom
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.input.pointer.positionChanged

/** Scale and pan of a zoomable image; the offset is from the image's resting centre, in pixels. */
class ZoomState {
    var scale by mutableFloatStateOf(1f)
    var offset by mutableStateOf(Offset.Zero)
    /** two fingers are down: a press in progress is a pinch, not a hold */
    var pinching by mutableStateOf(false)
    val zoomed get() = scale > 1.01f

    fun reset() {
        scale = 1f
        offset = Offset.Zero
    }
}

/**
 * Pinch to zoom around the fingers and, once zoomed, drag with one finger to pan. On an
 * unzoomed image a single finger is left alone, so taps and holds still reach the image.
 * The transform is drawn in a layer, so the image can grow past its container.
 */
fun Modifier.zoomable(state: ZoomState, maxScale: Float = 6f): Modifier = pointerInput(state) {
    awaitEachGesture {
        awaitFirstDown(requireUnconsumed = false)
        do {
            val event = awaitPointerEvent()
            val down = event.changes.count { it.pressed }
            if (down >= 2) state.pinching = true
            if (down >= 2 || state.zoomed) {
                val zoom = event.calculateZoom()
                val pan = event.calculatePan()
                if (zoom != 1f || pan != Offset.Zero) {
                    val scale = (state.scale * zoom).coerceIn(1f, maxScale)
                    val k = scale / state.scale
                    val centroid = event.calculateCentroid(useCurrent = true)
                    val c = if (centroid == Offset.Unspecified) Offset.Zero
                    else centroid - Offset(size.width / 2f, size.height / 2f)
                    state.offset = c + (state.offset - c) * k + pan
                    state.scale = scale
                    event.changes.forEach { if (it.positionChanged()) it.consume() }
                }
            }
        } while (event.changes.any { it.pressed })
        state.pinching = false
        if (state.scale < 1.05f) state.reset()
    }
}.graphicsLayer {
    scaleX = state.scale
    scaleY = state.scale
    translationX = state.offset.x
    translationY = state.offset.y
}
