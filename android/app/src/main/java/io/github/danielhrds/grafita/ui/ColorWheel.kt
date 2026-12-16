package io.github.danielhrds.grafita.ui

import android.graphics.Bitmap
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.border
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.drag
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sin

/** Pixels across the drawn wheel; the image is scaled to the wheel's size. */
private const val WHEEL_PIXELS = 256

/**
 * A colour as a point on a wheel: the angle is the Oklab hue in degrees (counterclockwise from
 * the right), the distance from the centre the strength from 0 (white) to 1 (full colour).
 * `base` is where the point rests without manual changes.
 */
@Composable
fun ColorWheel(
    hue: Float,
    strength: Float,
    base: Pair<Float, Float>,
    onChange: (hue: Float, strength: Float) -> Unit,
    onStart: () -> Unit,
    onEnd: () -> Unit,
    description: String,
    modifier: Modifier = Modifier,
    diameter: Dp = 148.dp,
) {
    val change by rememberUpdatedState(onChange)
    val start by rememberUpdatedState(onStart)
    val end by rememberUpdatedState(onEnd)
    val dark = Palette.dark
    val wheel = remember(dark) { wheelImage(if (dark) 0.62f else 0.80f).asImageBitmap() }
    Box(
        modifier.size(diameter).semantics { contentDescription = "$description: arraste para mudar a cor e a força" },
    ) {
        Image(wheel, null, Modifier.fillMaxSize().clip(CircleShape).border(1.dp, Palette.line, CircleShape))
        Canvas(
            Modifier.fillMaxSize().pointerInput(Unit) {
                fun at(p: Offset): Pair<Float, Float> {
                    val r = size.width / 2f
                    val x = (p.x - r) / r
                    val y = (r - p.y) / r
                    val h = Math.toDegrees(atan2(y, x).toDouble()).toFloat().let { if (it < 0) it + 360f else it }
                    return h to hypot(x, y).coerceIn(0f, 1f)
                }
                awaitEachGesture {
                    val down = awaitFirstDown()
                    down.consume()
                    start()
                    at(down.position).let { (h, s) -> change(h, s) }
                    drag(down.id) { c -> c.consume(); at(c.position).let { (h, s) -> change(h, s) } }
                    end()
                }
            },
        ) {
            val r = size.width / 2f
            fun pos(h: Float, s: Float): Offset {
                val a = Math.toRadians(h.toDouble())
                val d = s.coerceIn(0f, 1f) * r
                return Offset(r + d * cos(a).toFloat(), r - d * sin(a).toFloat())
            }
            drawCircle(Palette.ink, 4.dp.toPx(), pos(base.first, base.second), style = Stroke(1.5.dp.toPx()))
            val p = pos(hue, strength)
            drawCircle(Palette.shadow, 12.5.dp.toPx(), p + Offset(0f, 1.dp.toPx()))
            drawCircle(Palette.surface, 11.dp.toPx(), p)
            drawCircle(Palette.accent, 10.dp.toPx(), p, style = Stroke(2.dp.toPx()))
        }
    }
}

/**
 * The wheel at Oklab lightness `lightness`: chroma grows from 0 at the centre to the edge, so
 * the hues read as the engine applies them. Colours outside sRGB are clipped.
 */
private fun wheelImage(lightness: Float): Bitmap {
    val n = WHEEL_PIXELS
    val px = IntArray(n * n)
    val maxChroma = 0.15f
    for (j in 0 until n) for (i in 0 until n) {
        val x = (i + 0.5f) / n * 2 - 1
        val y = 1 - (j + 0.5f) / n * 2
        val d = hypot(x, y).coerceAtMost(1f)
        val h = atan2(y, x)
        val a = maxChroma * d * cos(h)
        val b = maxChroma * d * sin(h)
        px[j * n + i] = oklabToArgb(lightness, a, b)
    }
    return Bitmap.createBitmap(px, n, n, Bitmap.Config.ARGB_8888)
}

private fun oklabToArgb(lightness: Float, a: Float, b: Float): Int {
    val l = (lightness + 0.3963377774f * a + 0.2158037573f * b).pow(3)
    val m = (lightness - 0.1055613458f * a - 0.0638541728f * b).pow(3)
    val s = (lightness - 0.0894841775f * a - 1.2914855480f * b).pow(3)
    val rgb = floatArrayOf(
        4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s,
        -1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s,
        -0.0044196150f * l - 0.7034186147f * m + 1.7076147010f * s,
    ).map { v ->
        val c = v.coerceIn(0f, 1f)
        val e = if (c <= 0.0031308f) 12.92f * c else 1.055f * c.pow(1 / 2.4f) - 0.055f
        (e * 255).roundToInt()
    }
    return (0xFF shl 24) or (rgb[0] shl 16) or (rgb[1] shl 8) or rgb[2]
}
