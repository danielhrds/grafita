package io.github.danielhrds.grafita

import java.util.Locale
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * A crop as fractions of the rendered (already oriented) frame, so the same crop fits the
 * preview, the gallery's own decode and the full-size export.
 */
data class Crop(val left: Float, val top: Float, val right: Float, val bottom: Float) {
    val width get() = right - left
    val height get() = bottom - top
    val isFull get() = left <= EPS && top <= EPS && right >= 1 - EPS && bottom >= 1 - EPS

    /** x, y, width, height in pixels of a `w` × `h` frame, at least one pixel each. */
    fun pixels(w: Int, h: Int): IntArray {
        val x = (left * w).roundToInt().coerceIn(0, w - 1)
        val y = (top * h).roundToInt().coerceIn(0, h - 1)
        val cw = ((right * w).roundToInt() - x).coerceIn(1, w - x)
        val ch = ((bottom * h).roundToInt() - y).coerceIn(1, h - y)
        return intArrayOf(x, y, cw, ch)
    }

    fun text(): String = String.format(Locale.ROOT, "%.5f,%.5f,%.5f,%.5f", left, top, right, bottom)

    /** The same size moved by (dx, dy), kept inside the frame. */
    fun moved(dx: Float, dy: Float): Crop {
        val x = (left + dx).coerceIn(0f, 1 - width)
        val y = (top + dy).coerceIn(0f, 1 - height)
        return Crop(x, y, x + width, y + height)
    }

    /**
     * The largest crop of shape `k` (width / height in fractions of the frame) around this
     * one's centre, moved inside the frame where it would cross an edge.
     */
    fun fitted(k: Float): Crop {
        val h = min(1f, 1f / k)
        val w = k * h
        val cx = (left + right) / 2
        val cy = (top + bottom) / 2
        val x = (cx - w / 2).coerceIn(0f, 1 - w)
        val y = (cy - h / 2).coerceIn(0f, 1 - h)
        return Crop(x, y, x + w, y + h)
    }

    companion object {
        private const val EPS = 1e-4f
        val FULL = Crop(0f, 0f, 1f, 1f)

        fun parse(s: String): Crop? {
            val f = s.split(',').mapNotNull { it.toFloatOrNull() }
            if (f.size != 4) return null
            val c = Crop(f[0].coerceIn(0f, 1f), f[1].coerceIn(0f, 1f), f[2].coerceIn(0f, 1f), f[3].coerceIn(0f, 1f))
            return c.takeIf { it.width > 0 && it.height > 0 }
        }
    }
}

/** A crop shape: width over height in pixels; 0 is free, a negative value the photo's own. */
class Ratio(val label: String, val value: Float) {
    val free get() = value == 0f
    val original get() = value < 0f

    /** Width over height in pixels of a `frame` (its own width over height) photo. */
    fun pixels(frame: Float, flipped: Boolean): Float {
        val r = if (original) frame else value
        return if (flipped) 1f / r else r
    }

    fun label(flipped: Boolean): String {
        if (!flipped || free || original || !label.contains(':')) return label
        return label.substringAfter(':') + ":" + label.substringBefore(':')
    }
}

val RATIOS = listOf(
    Ratio("Livre", 0f),
    Ratio("Original", -1f),
    Ratio("1:1", 1f),
    Ratio("4:5", 4f / 5f),
    Ratio("5:4", 5f / 4f),
    Ratio("3:4", 3f / 4f),
    Ratio("4:3", 4f / 3f),
    Ratio("2:3", 2f / 3f),
    Ratio("3:2", 3f / 2f),
    Ratio("9:16", 9f / 16f),
    Ratio("16:9", 16f / 9f),
    Ratio("1,85:1", 1.85f),
    Ratio("2:1", 2f),
    Ratio("2,39:1", 2.39f),
)

/** Which part of the crop a finger holds. */
enum class CropGrip { None, Move, Left, Top, Right, Bottom, TopLeft, TopRight, BottomLeft, BottomRight }

/**
 * Moves the held part to the finger at (px, py), in fractions of the frame. `k` is the locked
 * shape (width / height in fractions), or 0 when free; the side or corner opposite the grip
 * stays, and no side gets shorter than `least`.
 */
fun Crop.dragged(grip: CropGrip, px: Float, py: Float, k: Float, least: Float = 0.05f): Crop {
    val x = px.coerceIn(0f, 1f)
    val y = py.coerceIn(0f, 1f)
    fun corner(ax: Float, ay: Float, towardRight: Boolean, towardBottom: Boolean): Crop {
        val roomW = if (towardRight) 1 - ax else ax
        val roomH = if (towardBottom) 1 - ay else ay
        var w = (if (towardRight) x - ax else ax - x).coerceIn(least, roomW)
        var h = (if (towardBottom) y - ay else ay - y).coerceIn(least, roomH)
        if (k > 0f) {
            w = min(max(w, h * k), min(roomW, roomH * k))
            h = w / k
        }
        val l = if (towardRight) ax else ax - w
        val t = if (towardBottom) ay else ay - h
        return Crop(l, t, l + w, t + h)
    }
    // a side with the shape locked: the far side stays, the other two follow around the centre
    fun across(l: Float, w: Float): Crop {
        val h = w / k
        val t = ((top + bottom) / 2 - h / 2).coerceIn(0f, 1 - h)
        return Crop(l, t, l + w, t + h)
    }
    fun along(t: Float, h: Float): Crop {
        val w = h * k
        val l = ((left + right) / 2 - w / 2).coerceIn(0f, 1 - w)
        return Crop(l, t, l + w, t + h)
    }
    return when (grip) {
        CropGrip.None, CropGrip.Move -> this
        CropGrip.TopLeft -> corner(right, bottom, towardRight = false, towardBottom = false)
        CropGrip.TopRight -> corner(left, bottom, towardRight = true, towardBottom = false)
        CropGrip.BottomLeft -> corner(right, top, towardRight = false, towardBottom = true)
        CropGrip.BottomRight -> corner(left, top, towardRight = true, towardBottom = true)
        CropGrip.Left -> if (k <= 0f) copy(left = min(x, right - least))
            else (right - x).coerceIn(least, min(right, k)).let { w -> across(right - w, w) }
        CropGrip.Right -> if (k <= 0f) copy(right = max(x, left + least))
            else across(left, (x - left).coerceIn(least, min(1 - left, k)))
        CropGrip.Top -> if (k <= 0f) copy(top = min(y, bottom - least))
            else (bottom - y).coerceIn(least, min(bottom, 1f / k)).let { h -> along(bottom - h, h) }
        CropGrip.Bottom -> if (k <= 0f) copy(bottom = max(y, top + least))
            else along(top, (y - top).coerceIn(least, min(1 - top, 1f / k)))
    }
}