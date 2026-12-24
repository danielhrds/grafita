package io.github.danielhrds.grafita

import android.graphics.Bitmap
import java.nio.ByteBuffer

/**
 * The Rust render core (libgrafita.so). Buffers must be direct; calls on the same handle must not
 * overlap, while [open] may run beside calls on another handle.
 */
object Native {
    init {
        System.loadLibrary("grafita")
    }

    external fun open(
        dng: ByteBuffer, dngLen: Int,
        lut: ByteBuffer, lutLen: Int,
        look: ByteBuffer, lookLen: Int,
        longSide: Int, dragSide: Int, reduced: Boolean,
    ): Long

    external fun close(handle: Long)

    /** 0, 1: preview size; 2, 3: full image size; 4, 5: size of the preview while dragging. */
    external fun size(handle: Long, which: Int): Int

    /** view 0: the preview at rest; 1: the smaller one shown while a slider moves.
     *  Microseconds taken, or -1. */
    external fun render(
        handle: Long, params: ByteBuffer, paramsLen: Int, out: ByteBuffer, view: Int,
    ): Long

    /** Renders the part of the photo at (`x`, `y`) as large as `bitmap` (RGBA 8888) into it, from
     *  the photo reduced to `longSide` (0: full size). Rendering the same part again runs only
     *  what the parameters changed. Microseconds taken, or -1. */
    external fun zoom(
        handle: Long, params: ByteBuffer, paramsLen: Int, bitmap: Bitmap, longSide: Int, x: Int, y: Int,
    ): Long

    /** Drops the part kept by [zoom]. */
    external fun endZoom(handle: Long)

    /** Renders a band of rows at a time, each peaking near `budget` bytes, and writes the part
     *  of the image at (`x`, `y`) as large as `bitmap` (RGBA 8888) into it, with `dither` the
     *  noise that keeps JPEG compression from banding smooth gradients. Microseconds taken,
     *  or -1. */
    external fun export(
        handle: Long, params: ByteBuffer, paramsLen: Int, bitmap: Bitmap, longSide: Int,
        x: Int, y: Int, budget: Long, dither: Boolean,
    ): Long

    /** Writes `bitmap` (RGBA 8888) as a JPEG with full-resolution colour to the open file `fd`.
     *  Microseconds taken, or -1. */
    external fun encodeJpeg(bitmap: Bitmap, quality: Int, fd: Int): Long

    /** Upright export size for a long side of at most `longSide` (0: full), as width shl 32 or height. */
    external fun exportSize(handle: Long, longSide: Int): Long

    /** 0: photo summary; 1: last error; 2: timings of the last preview or zoom render. Returns bytes written. */
    external fun text(handle: Long, what: Int, out: ByteBuffer): Int

    external fun get(handle: Long, key: ByteBuffer, keyLen: Int): Float

    /** Replaces the film table of the open photo. Returns 0, or -1 on error (see [text] 1). */
    external fun setLut(handle: Long, lut: ByteBuffer, lutLen: Int): Int
}
