package io.github.danielhrds.grafita

import android.app.ActivityManager
import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import android.provider.MediaStore
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import java.io.File
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.util.concurrent.Executors
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.withContext
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.sqrt

/**
 * One open photo at a time; every native call runs on a single thread, except the opening of
 * the full image in [completeOpen], which builds a session of its own beside the open one.
 */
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

    /** Other film tables (adb push target), one `<film>.ilut` each; see [films]. */
    private val filmsDir get() = File(filesDir, "films")

    /** The film tables available besides the default one, by name, sorted. */
    fun films(): List<String> =
        filmsDir.listFiles { f -> f.extension == "ilut" }?.map { it.nameWithoutExtension }?.sorted().orEmpty()

    /** The table of `film`, or the default one when it is null or missing. */
    private fun lutFor(film: String?): File =
        film?.let { File(filmsDir, "$it.ilut") }?.takeIf { it.exists() } ?: lutFile

    /** The film whose table the open photo renders with (null: the default table). */
    private var loadedFilm: String? = null

    /**
     * `cameraWhite`: the light the camera estimated, as correlated colour temperature (K) and Duv.
     * `reduced`: opened from the file's reduced image; [completeOpen] then opens the full one.
     */
    class Opened(
        val width: Int, val height: Int, val info: String, val cameraWhite: Pair<Float, Float>?,
        val reduced: Boolean,
    )

    /** What [completeOpen] opens the full image from, while the reduced one is open. */
    private class Pending(
        val dng: Pair<ByteBuffer, Int>, val look: Pair<ByteBuffer, Int>, val longSide: Int, val dragSide: Int,
    )
    private var pending: Pending? = null
    /** Counts opens, so that a full image opened for an earlier one is dropped. */
    private var generation = 0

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

    /**
     * Opens a DNG with `look` (`key = value` lines) as the values renders start from. With
     * `quick`, files that hold a reduced image open from it in a fraction of the time, for a
     * first preview; [completeOpen] then opens the full image.
     */
    suspend fun open(
        uri: Uri, longSide: Int, dragSide: Int, look: String, film: String?, quick: Boolean = false,
    ): Opened = withContext(thread) {
        if (!lutFile.exists()) throw Exception("film table missing: ${lutFile.path}")
        val dng = context.contentResolver.openFileDescriptor(uri, "r")!!.use { fd ->
            FileInputStream(fd.fileDescriptor).channel.use { ch -> readAll(ch, ch.size()) }
        }
        val lut = readFile(lutFor(film))
        val (lookBuf, lookLen) = utf8(look)
        val tags = runCatching {
            context.contentResolver.openFileDescriptor(uri, "r")!!.use { Exif.read(it.fileDescriptor) }
        }.getOrElse {
            android.util.Log.w("grafita", "no EXIF read: $it")
            emptyMap()
        }
        close()
        generation++
        var h = if (quick) {
            Native.open(dng.first, dng.second, lut.first, lut.second, lookBuf, lookLen, longSide, dragSide, true)
        } else 0L
        val isReduced = h != 0L
        if (!isReduced) {
            h = Native.open(dng.first, dng.second, lut.first, lut.second, lookBuf, lookLen, longSide, dragSide, false)
        }
        if (h == 0L) throw error()
        install(h)
        exif = tags
        loadedFilm = film
        pending = if (isReduced) Pending(dng, lookBuf to lookLen, longSide, dragSide) else null
        val white = text(4).split(' ').mapNotNull { it.toFloatOrNull() }.takeIf { it.size == 2 }?.let { it[0] to it[1] }
        android.util.Log.i("grafita", "open: ${text(0)}")
        Opened(Native.size(h, 0), Native.size(h, 1), text(0), white, isReduced)
    }

    /**
     * Opens the full image of a photo opened from its reduced one and puts it in its place.
     * The decoding runs off the render thread, so previews of the reduced image go on meanwhile.
     * False when there is nothing to complete or another photo was opened in the meantime.
     */
    suspend fun completeOpen(): Boolean {
        val (p, gen, film) = withContext(thread) { Triple(pending, generation, loadedFilm) }
        if (p == null) return false
        val h = withContext(Dispatchers.Default) {
            val lut = readFile(lutFor(film))
            Native.open(p.dng.first, p.dng.second, lut.first, lut.second, p.look.first, p.look.second,
                p.longSide, p.dragSide, false)
        }
        return withContext(thread) {
            if (gen != generation) {
                if (h != 0L) Native.close(h)
                return@withContext false
            }
            if (h == 0L) throw error()
            if (loadedFilm != film) {
                val (buf, n) = readFile(lutFor(loadedFilm))
                if (Native.setLut(h, buf, n) != 0) {
                    Native.close(h)
                    throw error()
                }
            }
            Native.close(handle)
            install(h)
            pending = null
            android.util.Log.i("grafita", "open: ${text(0)}")
            true
        }
    }

    private fun install(h: Long) {
        handle = h
        for (view in 0..1) {
            val w = Native.size(h, if (view == 0) 0 else 4)
            val ht = Native.size(h, if (view == 0) 1 else 5)
            pixels[view] = direct(w * ht * 4)
            for (i in 0..1) bitmaps[view][i] = Bitmap.createBitmap(w, ht, Bitmap.Config.ARGB_8888)
        }
    }

    /** Renders the open photo with the table of `film` from now on (null: the default table). */
    suspend fun setFilm(film: String?) = withContext(thread) {
        if (handle == 0L || film == loadedFilm) return@withContext
        val (buf, n) = readFile(lutFor(film))
        if (Native.setLut(handle, buf, n) != 0) throw error()
        loadedFilm = film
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
        readAuto()
        val bmp = bitmaps[view][next[view]]!!
        next[view] = 1 - next[view]
        val t = System.nanoTime()
        out.rewind()
        bmp.copyPixelsFromBuffer(out)
        out.rewind()
        android.util.Log.d(
            "grafita", "%s  bitmap %.1f ms".format(text(2), (System.nanoTime() - t) / 1e6),
        )
        bmp to us / 1000.0
    }

    /** Automatic exposure of the last preview or zoom render (EV) and whether a limit held it back. */
    var lastAuto: Pair<Float, Boolean>? = null
        private set

    private fun readAuto() {
        lastAuto = text(5).split(' ').takeIf { it.size == 2 }?.let { (ev, held) -> ev.toFloatOrNull()?.let { it to (held == "1") } }
    }

    class Exported(val file: String, val seconds: Double, val width: Int, val height: Int,
                   val reduced: Boolean)

    private fun exportSize(longSide: Int): Pair<Int, Int> {
        val s = Native.exportSize(handle, longSide)
        return (s ushr 32).toInt() to (s and 0xffffffffL).toInt()
    }

    /**
     * The long side to export at, 0 for full size, and the memory for the band being rendered.
     * Full size when the export fits in the memory free now, otherwise the largest that does.
     * The render goes a band of rows at a time, so it needs at least [BAND_BUDGET] for the
     * band, [FRAME_BYTES_PER_PIXEL] per pixel of the frame for what is kept for all of it, and
     * 4 bytes per pixel of the crop for the bitmap; a reduced export also holds the reduced
     * frame, [REDUCED_BYTES_PER_PIXEL] per pixel. What is left over goes to the band, up to
     * [BAND_BUDGET_MAX]: taller bands recompute fewer margin rows.
     */
    private fun exportPlan(crop: Crop): Pair<Int, Long> {
        val (w, h) = exportSize(0)
        val px = w.toLong() * h
        val (_, _, cw, ch) = crop.pixels(w, h).toList()
        val share = cw.toDouble() * ch / px
        val mem = ActivityManager.MemoryInfo()
        (context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager).getMemoryInfo(mem)
        val free = MEMORY_SHARE * mem.availMem - BAND_BUDGET
        val full = px * (FRAME_BYTES_PER_PIXEL + 4 * share)
        if (full <= free) {
            val band = BAND_BUDGET + (free - full).toLong().coerceIn(0, BAND_BUDGET_MAX - BAND_BUDGET)
            return 0 to band
        }
        val fit = free / (FRAME_BYTES_PER_PIXEL + REDUCED_BYTES_PER_PIXEL + 4 * share)
        if (fit <= 0) throw Exception("not enough memory to export")
        return (maxOf(w, h) * sqrt(fit / px)).toInt() to BAND_BUDGET
    }

    /** A part of the frame rendered for a zoomed view, and where it is, from 0 to 1 of the whole frame. */
    class Detail(val bitmap: Bitmap, val left: Float, val top: Float, val right: Float, val bottom: Float)

    /** Bitmaps for [detail], used in turn so that the one on screen is never drawn into. */
    private val details = arrayOfNulls<Bitmap>(2)
    private var nextDetail = 0

    /**
     * Renders the part of the frame from (`left`, `top`) to (`right`, `bottom`), each from 0 to
     * 1, with about `width` pixels across: at full size when that many or more are needed,
     * otherwise from the frame reduced to fit. The same part again takes only what the
     * parameters changed. Its bitmap is reused by the second render after this one. Null while
     * the photo is still opening.
     */
    suspend fun detail(params: Map<String, Float>, left: Float, top: Float, right: Float, bottom: Float, width: Int): Detail? =
        withContext(thread) {
            val (fw, fh) = exportSize(0)
            val across = width / (right - left).coerceAtLeast(1e-3f)
            val long = if (across >= fw) 0 else (maxOf(fw, fh) * across / fw).toInt().coerceAtLeast(1)
            val (w, h) = exportSize(long)
            val x0 = floor(left * w).toInt().coerceIn(0, w - 1)
            val y0 = floor(top * h).toInt().coerceIn(0, h - 1)
            val x1 = ceil(right * w).toInt().coerceIn(x0 + 1, w)
            val y1 = ceil(bottom * h).toInt().coerceIn(y0 + 1, h)
            val bmp = details[nextDetail]?.takeIf { it.width == x1 - x0 && it.height == y1 - y0 }
                ?: Bitmap.createBitmap(x1 - x0, y1 - y0, Bitmap.Config.ARGB_8888).also { details[nextDetail] = it }
            nextDetail = 1 - nextDetail
            val (pb, pn) = utf8(overrides(params))
            val us = Native.zoom(handle, pb, pn, bmp, long, x0, y0)
            if (us < 0) return@withContext null
            readAuto()
            android.util.Log.d("grafita", "%s  total %.1f ms".format(text(2), us / 1000.0))
            Detail(bmp, x0.toFloat() / w, y0.toFloat() / h, x1.toFloat() / w, y1.toFloat() / h)
        }

    /** Frees what [detail] keeps between renders, once the zoom is over. */
    suspend fun endDetail() = withContext(thread) {
        if (handle != 0L) Native.endZoom(handle)
        details.fill(null)
    }

    /** Width and height of a full-size export. */
    suspend fun fullSize(): Pair<Int, Int> = withContext(thread) { Native.size(handle, 2) to Native.size(handle, 3) }

    /**
     * Renders at full resolution, or reduced when the full render does not fit in memory, cuts
     * out the crop and saves it in Pictures/grafita as `format`.
     */
    suspend fun export(
        params: Map<String, Float>, name: String, settings: RenderSettings, format: ExportFormat,
    ): Exported =
        withContext(thread) {
            val (long, band) = exportPlan(settings.crop)
            val (w, h) = exportSize(long)
            val (pb, pn) = utf8(overrides(params))
            val t = System.nanoTime()
            // the whole frame is rendered, so effects that reach across it look as in the preview
            val (x, y, cw, ch) = settings.crop.pixels(w, h).toList()
            val bmp = Bitmap.createBitmap(cw, ch, Bitmap.Config.ARGB_8888)
            val us = Native.export(handle, pb, pn, bmp, long, x, y, band, format == ExportFormat.Jpeg)
            if (us < 0) {
                bmp.recycle()
                throw error()
            }
            val now = java.time.ZonedDateTime.now()
            val values = ContentValues().apply {
                put(MediaStore.Images.Media.DISPLAY_NAME, "$name.${format.extension}")
                put(MediaStore.Images.Media.MIME_TYPE, format.mime)
                put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/grafita")
                put(MediaStore.Images.Media.DATE_TAKEN, now.toInstant().toEpochMilli())
                // hidden from other apps until the metadata is written
                put(MediaStore.Images.Media.IS_PENDING, 1)
            }
            val resolver = context.contentResolver
            val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
                ?: throw Exception("could not create the output file")
            val tj = System.nanoTime()
            when (format) {
                ExportFormat.Jpeg -> resolver.openFileDescriptor(uri, "w")!!.use {
                    if (Native.encodeJpeg(bmp, JPEG_QUALITY, it.fd) < 0) throw error()
                }
                ExportFormat.Png -> {
                    // opaque, so the file holds RGB without an alpha channel
                    bmp.setHasAlpha(false)
                    resolver.openOutputStream(uri)!!.use { bmp.compress(Bitmap.CompressFormat.PNG, 100, it) }
                }
            }
            val encode = (System.nanoTime() - tj) / 1e9
            bmp.recycle()
            runCatching {
                resolver.openFileDescriptor(uri, "rw")!!.use { Exif.write(it.fileDescriptor, exif, cw, ch, settings, now) }
            }.onFailure { android.util.Log.w("grafita", "no EXIF written: $it") }
            val done = ContentValues().apply { put(MediaStore.Images.Media.IS_PENDING, 0) }
            resolver.update(uri, done, null, null)
            android.util.Log.i(
                "grafita", "export %d x %d (long side %d, band budget %d MB): render %.2f s, %s %.2f s, total %.2f s"
                    .format(cw, ch, long, band shr 20, us / 1e6, format, encode, (System.nanoTime() - t) / 1e9),
            )
            Exported("$name.${format.extension}", (System.nanoTime() - t) / 1e9, cw, ch, long > 0)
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
            moveEach(moves, look) { pb, pn -> Native.render(handle, pb, pn, out, view) }
        }

    /**
     * [benchmark] of a `width` x `height` part of the photo at full size, as a zoom renders it.
     * "new" is the first render of a part and "moved" that of a part next to it.
     */
    suspend fun benchmarkZoom(
        moves: Map<String, Float>, look: Map<String, Float>, width: Int, height: Int,
    ): Map<String, Double> =
        withContext(thread) {
            val (w, h) = Native.size(handle, 2) to Native.size(handle, 3)
            val bmp = Bitmap.createBitmap(minOf(width, w), minOf(height, h), Bitmap.Config.ARGB_8888)
            val (x, y) = (w - bmp.width) / 2 to (h - bmp.height) / 2
            val at = { left: Int -> { pb: ByteBuffer, pn: Int -> Native.zoom(handle, pb, pn, bmp, 0, left, y) } }
            val fresh = median {
                Native.endZoom(handle)
                timed(look, at(x))
            }
            val moved = median { i -> timed(look, at(if (i % 2 == 0) x / 2 else x)) }
            val each = moveEach(moves, look, at(x))
            Native.endZoom(handle)
            mapOf("new" to fresh, "moved" to moved) + each
        }

    private fun moveEach(
        moves: Map<String, Float>, look: Map<String, Float>, render: (ByteBuffer, Int) -> Long,
    ): Map<String, Double> = moves.mapValues { (key, delta) ->
        val base = look[key] ?: 0f
        median { i -> timed(look + (key to if (i % 2 == 0) base + delta else base), render) }
    }

    private fun timed(params: Map<String, Float>, render: (ByteBuffer, Int) -> Long): Double {
        val (pb, pn) = utf8(overrides(params))
        val us = render(pb, pn)
        if (us < 0) throw error()
        return us / 1000.0
    }

    /** The median of six runs after a first one. */
    private fun median(run: (Int) -> Double): Double = List(7, run).drop(1).sorted()[3]

    fun close() {
        if (handle != 0L) Native.close(handle)
        handle = 0L
        pending = null
    }

    companion object {
        /** Least memory for the band being rendered (see `pipeline::band_rows`). */
        const val BAND_BUDGET = 1L shl 30
        /** Most memory for the band: on the S25 a 200 MP render takes 20-22 s with 1 GB, 16-18 s
         *  with 1.5 to 2.5 GB. */
        const val BAND_BUDGET_MAX = 2L shl 30
        /** What an export keeps for the whole frame, per pixel: the reduced halation, highlight
         *  and grain fields come to about 1 byte. */
        const val FRAME_BYTES_PER_PIXEL = 2.0
        /** The reduced camera frame of a reduced export, per pixel. */
        const val REDUCED_BYTES_PER_PIXEL = 12.0
        /** Share of the free memory an export may take. */
        const val MEMORY_SHARE = 0.75
    }
}

/**
 * File format of exports. JPEG is the one to share; PNG keeps every pixel as rendered, at about
 * four times the size, for keeping.
 */
enum class ExportFormat(val extension: String, val mime: String) {
    Jpeg("jpg", "image/jpeg"),
    Png("png", "image/png"),
}

/** Quality of exported JPEGs (1..100, as libjpeg scales its tables). */
const val JPEG_QUALITY = 95

/** The export format chosen in the app, kept between sessions. */
class ExportPrefs(context: Context) {
    private val prefs = context.getSharedPreferences("settings", Context.MODE_PRIVATE)
    var format by mutableStateOf(
        runCatching { ExportFormat.valueOf(prefs.getString("export_format", null) ?: "") }.getOrDefault(ExportFormat.Jpeg)
    )
        private set

    fun set(f: ExportFormat) {
        format = f
        prefs.edit().putString("export_format", f.name).apply()
    }
}
