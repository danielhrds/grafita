package io.github.danielhrds.inspo

import android.app.ActivityManager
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
import kotlin.math.sqrt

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

    /** Where the film table is read from (adb push target). */
    val filesDir: File = context.getExternalFilesDir(null) ?: context.filesDir
    private val lutFile get() = File(filesDir, "film.ilut")

    /** `cameraWhite`: the light the camera estimated, as correlated colour temperature (K) and Duv. */
    class Opened(val width: Int, val height: Int, val info: String, val cameraWhite: Pair<Float, Float>?)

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

    /** Opens a DNG with `look` (`key = value` lines) as the values renders start from. */
    suspend fun open(uri: Uri, longSide: Int, dragSide: Int, look: String): Opened = withContext(thread) {
        if (!lutFile.exists()) throw Exception("film table missing: ${lutFile.path}")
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
        val white = text(4).split(' ').mapNotNull { it.toFloatOrNull() }.takeIf { it.size == 2 }?.let { it[0] to it[1] }
        Opened(Native.size(h, 0), Native.size(h, 1), text(0), white)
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
        lastAuto = text(5).split(' ').takeIf { it.size == 2 }?.let { (ev, held) -> ev.toFloatOrNull()?.let { it to (held == "1") } }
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

    /** Automatic exposure of the last preview render (EV) and whether a limit held it back. */
    var lastAuto: Pair<Float, Boolean>? = null
        private set

    class Exported(val file: String, val seconds: Double, val width: Int, val height: Int,
                   val reduced: Boolean)

    private fun exportSize(longSide: Int): Pair<Int, Int> {
        val s = Native.exportSize(handle, longSide)
        return (s ushr 32).toInt() to (s and 0xffffffffL).toInt()
    }

    /**
     * The long side to export at: 0 (full size) when the render fits in the memory free now,
     * otherwise the largest that does. A render needs about [RENDER_BYTES_PER_PIXEL] of native
     * memory per output pixel, and the RGBA pixels come from the Java heap.
     */
    private fun exportLongSide(): Int {
        val (w, h) = exportSize(0)
        val px = w.toLong() * h
        val mem = ActivityManager.MemoryInfo()
        (context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager).getMemoryInfo(mem)
        val rt = Runtime.getRuntime()
        val heap = rt.maxMemory() - (rt.totalMemory() - rt.freeMemory())
        val fit = minOf(
            MEMORY_SHARE * mem.availMem / RENDER_BYTES_PER_PIXEL,
            MEMORY_SHARE * heap / 4,
        )
        if (px <= fit) return 0
        return (maxOf(w, h) * sqrt(fit / px)).toInt()
    }

    /**
     * Moves the `cw` × `ch` RGBA block at (x, y) of a `w` pixels wide image to the start of
     * the buffer, row after row. Each row lands at or before where it was read, and is read
     * whole before it is written, so the copy can share the buffer.
     */
    private fun compact(buf: ByteBuffer, w: Int, x: Int, y: Int, cw: Int, ch: Int) {
        val row = ByteArray(cw * 4)
        for (r in 0 until ch) {
            buf.position(((y + r) * w + x) * 4)
            buf.get(row)
            buf.position(r * cw * 4)
            buf.put(row)
        }
        buf.position(0)
        buf.limit(cw * ch * 4)
    }

    /** Width and height of a full-size export. */
    suspend fun fullSize(): Pair<Int, Int> = withContext(thread) { exportSize(0) }

    /**
     * Renders at full resolution, or reduced when the full render does not fit in memory, cuts
     * out the crop and saves a JPEG in Pictures/inspo.
     */
    suspend fun export(params: Map<String, Float>, name: String, settings: RenderSettings): Exported =
        withContext(thread) {
            val long = exportLongSide()
            val (w, h) = exportSize(long)
            val out = direct(w * h * 4)
            val (pb, pn) = utf8(overrides(params))
            val t = System.nanoTime()
            if (Native.export(handle, pb, pn, out, long) < 0) throw error()
            // the whole frame is rendered, so effects that reach across it look as in the preview
            val (x, y, cw, ch) = settings.crop.pixels(w, h).toList()
            if (cw != w || ch != h) compact(out, w, x, y, cw, ch)
            val bmp = Bitmap.createBitmap(cw, ch, Bitmap.Config.ARGB_8888)
            out.rewind()
            bmp.copyPixelsFromBuffer(out)
            val now = java.time.ZonedDateTime.now()
            val values = ContentValues().apply {
                put(MediaStore.Images.Media.DISPLAY_NAME, "$name.jpg")
                put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
                put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/inspo")
                put(MediaStore.Images.Media.DATE_TAKEN, now.toInstant().toEpochMilli())
                // hidden from other apps until the metadata is written
                put(MediaStore.Images.Media.IS_PENDING, 1)
            }
            val resolver = context.contentResolver
            val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
                ?: throw Exception("could not create the output file")
            resolver.openOutputStream(uri)!!.use { bmp.compress(Bitmap.CompressFormat.JPEG, 95, it) }
            bmp.recycle()
            runCatching {
                resolver.openFileDescriptor(uri, "rw")!!.use { Exif.write(it.fileDescriptor, exif, cw, ch, settings, now) }
            }.onFailure { android.util.Log.w("inspo", "no EXIF written: $it") }
            val done = ContentValues().apply { put(MediaStore.Images.Media.IS_PENDING, 0) }
            resolver.update(uri, done, null, null)
            Exported("$name.jpg", (System.nanoTime() - t) / 1e9, cw, ch, long > 0)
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

    companion object {
        /** Peak native memory of an export per output pixel: about 89 bytes measured for a full
         *  24 MP render, 108 for a 200 MP photo reduced to 24 MP (the reduction included). */
        const val RENDER_BYTES_PER_PIXEL = 110.0
        /** Share of the free memory an export may take. */
        const val MEMORY_SHARE = 0.75
    }
}
