package io.github.danielhrds.inspo

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import android.provider.MediaStore
import java.io.File
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.util.concurrent.Executors
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.withContext

/** One open photo at a time; every native call runs on a single thread. */
class Engine(private val context: Context) {
    private val thread = Executors.newSingleThreadExecutor().asCoroutineDispatcher()
    private var handle = 0L
    /** Capture metadata of the open photo, copied into exports. */
    private var exif = emptyMap<String, String>()
    /** Per view (0 at rest, 1 while dragging): RGBA buffer and two bitmaps used in turn. */
    private val pixels = arrayOfNulls<ByteBuffer>(2)
    private val bitmaps = Array(2) { arrayOfNulls<Bitmap>(2) }
    private val next = IntArray(2)

    /** Where the film table and the look are read from (adb push target). */
    val filesDir: File = context.getExternalFilesDir(null) ?: context.filesDir
    private val lutFile get() = File(filesDir, "film.ilut")
    private val lookFile get() = File(filesDir, "look.params")

    class Opened(val width: Int, val height: Int, val info: String)

    private fun direct(n: Int): ByteBuffer = ByteBuffer.allocateDirect(maxOf(n, 1))

    private fun utf8(s: String): Pair<ByteBuffer, Int> {
        val b = s.toByteArray()
        return direct(b.size).put(b).flip() as ByteBuffer to b.size
    }

    private fun readFile(f: File): Pair<ByteBuffer, Int> =
        FileInputStream(f).channel.use { ch -> readAll(ch, ch.size()) }

    private fun readAll(ch: java.nio.channels.FileChannel, size: Long): Pair<ByteBuffer, Int> {
        val buf = direct(size.toInt())
        while (buf.hasRemaining() && ch.read(buf) >= 0) continue
        return buf to size.toInt()
    }

    private fun text(what: Int): String {
        val b = direct(4096)
        val n = Native.text(handle, what, b)
        val bytes = ByteArray(n)
        b.get(bytes)
        return String(bytes)
    }

    private fun error(): Exception = Exception(text(1))

    suspend fun open(uri: Uri, longSide: Int, dragSide: Int): Opened = withContext(thread) {
        if (!lutFile.exists()) throw Exception("film table missing: ${lutFile.path}")
        val look = if (lookFile.exists()) lookFile.readText() else ""
        val dng = context.contentResolver.openFileDescriptor(uri, "r")!!.use { fd ->
            FileInputStream(fd.fileDescriptor).channel.use { ch -> readAll(ch, ch.size()) }
        }
        val lut = readFile(lutFile)
        val (lookBuf, lookLen) = utf8(look)
        val tags = runCatching {
            context.contentResolver.openFileDescriptor(uri, "r")!!.use { Exif.read(it.fileDescriptor) }
        }.getOrElse {
            android.util.Log.w("inspo", "no EXIF read: $it")
            emptyMap()
        }
        close()
        val h = Native.open(
            dng.first, dng.second, lut.first, lut.second, lookBuf, lookLen, longSide, dragSide,
        )
        if (h == 0L) throw error()
        handle = h
        exif = tags
        for (view in 0..1) {
            val w = Native.size(h, if (view == 0) 0 else 4)
            val ht = Native.size(h, if (view == 0) 1 else 5)
            pixels[view] = direct(w * ht * 4)
            for (i in 0..1) bitmaps[view][i] = Bitmap.createBitmap(w, ht, Bitmap.Config.ARGB_8888)
        }
        Opened(Native.size(h, 0), Native.size(h, 1), text(0))
    }

    /** The look's value of each key (NaN when unknown). */
    suspend fun lookValues(keys: List<String>): Map<String, Float> = withContext(thread) {
        keys.associateWith { k -> utf8(k).let { (b, n) -> Native.get(handle, b, n) } }
    }

    private fun overrides(params: Map<String, Float>) =
        params.entries.joinToString("\n") { (k, v) -> "$k = $v" }

    /** Renders the preview (the smaller one while dragging); returns the bitmap and the time
     *  in milliseconds. */
    suspend fun render(params: Map<String, Float>, dragging: Boolean = false): Pair<Bitmap, Double> =
        withContext(thread) {
        val view = if (dragging) 1 else 0
        val out = pixels[view] ?: throw Exception("no photo open")
        val (pb, pn) = utf8(overrides(params))
        val us = Native.render(handle, pb, pn, out, view)
        if (us < 0) throw error()
        val bmp = bitmaps[view][next[view]]!!
        next[view] = 1 - next[view]
        val t = System.nanoTime()
        out.rewind()
        bmp.copyPixelsFromBuffer(out)
        out.rewind()
        android.util.Log.d(
            "inspo", "%s  bitmap %.1f ms".format(text(2), (System.nanoTime() - t) / 1e6),
        )
        bmp to us / 1000.0
    }

    /** Renders at full resolution and saves a JPEG in Pictures/inspo; returns its name and seconds. */
    suspend fun export(params: Map<String, Float>, name: String): Pair<String, Double> =
        withContext(thread) {
            val w = Native.size(handle, 2)
            val h = Native.size(handle, 3)
            val out = direct(w * h * 4)
            val (pb, pn) = utf8(overrides(params))
            val t = System.nanoTime()
            if (Native.export(handle, pb, pn, out) < 0) throw error()
            val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
            out.rewind()
            bmp.copyPixelsFromBuffer(out)
            val values = ContentValues().apply {
                put(MediaStore.Images.Media.DISPLAY_NAME, "$name.jpg")
                put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
                put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/inspo")
                // hidden from other apps until the metadata is written
                put(MediaStore.Images.Media.IS_PENDING, 1)
            }
            val resolver = context.contentResolver
            val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
                ?: throw Exception("could not create the output file")
            resolver.openOutputStream(uri)!!.use { bmp.compress(Bitmap.CompressFormat.JPEG, 95, it) }
            bmp.recycle()
            runCatching {
                resolver.openFileDescriptor(uri, "rw")!!.use { Exif.write(it.fileDescriptor, exif, w, h) }
            }.onFailure { android.util.Log.w("inspo", "no EXIF written: $it") }
            val done = ContentValues().apply { put(MediaStore.Images.Media.IS_PENDING, 0) }
            resolver.update(uri, done, null, null)
            "$name.jpg" to (System.nanoTime() - t) / 1e9
        }

    /**
     * Moves each key back and forth from the look's value, as a slider would, and returns the
     * median time of a preview render (milliseconds) per key. Nothing is drawn meanwhile.
     */
    suspend fun benchmark(
        moves: Map<String, Float>, look: Map<String, Float>, view: Int,
    ): Map<String, Double> =
        withContext(thread) {
            val out = pixels[view] ?: throw Exception("no photo open")
            moves.mapValues { (key, delta) ->
                val base = look[key] ?: 0f
                val times = (0 until 7).map { i ->
                    val v = if (i % 2 == 0) base + delta else base
                    val (pb, pn) = utf8(overrides(look + (key to v)))
                    val us = Native.render(handle, pb, pn, out, view)
                    if (us < 0) throw error()
                    us / 1000.0
                }.drop(1).sorted()
                times[times.size / 2]
            }
        }

    fun close() {
        if (handle != 0L) Native.close(handle)
        handle = 0L
    }
}
