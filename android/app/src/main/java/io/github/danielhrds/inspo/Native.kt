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
        longSide: Int,
    ): Long

    external fun close(handle: Long)

    /** 0, 1: preview width and height; 2, 3: full image width and height. */
    external fun size(handle: Long, which: Int): Int

    /** Microseconds taken, or -1. */
    external fun render(handle: Long, params: ByteBuffer, paramsLen: Int, out: ByteBuffer): Long

    /** Microseconds taken, or -1. */
    external fun export(handle: Long, params: ByteBuffer, paramsLen: Int, out: ByteBuffer): Long

    /** 0: photo summary; 1: last error; 2: timings of the last preview render. Returns bytes written. */
    external fun text(handle: Long, what: Int, out: ByteBuffer): Int

    external fun get(handle: Long, key: ByteBuffer, keyLen: Int): Float
}
