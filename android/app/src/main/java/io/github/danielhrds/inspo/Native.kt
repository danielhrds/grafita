package io.github.danielhrds.inspo

import java.nio.ByteBuffer

/** The Rust render core (libinspo.so). Buffers must be direct; calls must not overlap. */
object Native {
    init {
        System.loadLibrary("inspo")
    }

    external fun open(
        dng: ByteBuffer, dngLen: Int,
        lut: ByteBuffer, lutLen: Int,
        look: ByteBuffer, lookLen: Int,
        longSide: Int, dragSide: Int,
    ): Long

    external fun close(handle: Long)

    /** 0, 1: preview size; 2, 3: full image size; 4, 5: size of the preview while dragging. */
    external fun size(handle: Long, which: Int): Int

    /** view 0: the preview at rest; 1: the smaller one shown while a slider moves.
     *  Microseconds taken, or -1. */
    external fun render(
        handle: Long, params: ByteBuffer, paramsLen: Int, out: ByteBuffer, view: Int,
    ): Long

    /** Microseconds taken, or -1. */
    external fun export(
        handle: Long, params: ByteBuffer, paramsLen: Int, out: ByteBuffer, longSide: Int,
    ): Long

    /** Upright export size for a long side of at most `longSide` (0: full), as width shl 32 or height. */
    external fun exportSize(handle: Long, longSide: Int): Long

    /** 0: photo summary; 1: last error; 2: timings of the last preview render. Returns bytes written. */
    external fun text(handle: Long, what: Int, out: ByteBuffer): Int

    external fun get(handle: Long, key: ByteBuffer, keyLen: Int): Float
}
