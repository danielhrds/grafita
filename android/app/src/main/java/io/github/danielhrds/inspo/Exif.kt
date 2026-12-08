package io.github.danielhrds.inspo

import android.media.ExifInterface
import java.io.FileDescriptor
import java.net.URLDecoder
import java.net.URLEncoder
import java.time.ZonedDateTime
import java.time.format.DateTimeFormatter

/** Capture metadata carried from the DNG to an exported JPEG. */
object Exif {
    // The exposure bias is left out: it describes the camera's metering, not this render.
    private val COPIED = listOf(
        ExifInterface.TAG_MAKE,
        ExifInterface.TAG_MODEL,
        ExifInterface.TAG_DATETIME,
        ExifInterface.TAG_DATETIME_ORIGINAL,
        ExifInterface.TAG_DATETIME_DIGITIZED,
        ExifInterface.TAG_OFFSET_TIME,
        ExifInterface.TAG_OFFSET_TIME_ORIGINAL,
        ExifInterface.TAG_OFFSET_TIME_DIGITIZED,
        ExifInterface.TAG_SUBSEC_TIME,
        ExifInterface.TAG_SUBSEC_TIME_ORIGINAL,
        ExifInterface.TAG_SUBSEC_TIME_DIGITIZED,
        ExifInterface.TAG_EXPOSURE_TIME,
        ExifInterface.TAG_F_NUMBER,
        ExifInterface.TAG_APERTURE_VALUE,
        ExifInterface.TAG_SHUTTER_SPEED_VALUE,
        ExifInterface.TAG_ISO_SPEED_RATINGS,
        ExifInterface.TAG_EXPOSURE_PROGRAM,
        ExifInterface.TAG_METERING_MODE,
        ExifInterface.TAG_FLASH,
        ExifInterface.TAG_FOCAL_LENGTH,
        ExifInterface.TAG_FOCAL_LENGTH_IN_35MM_FILM,
        ExifInterface.TAG_WHITE_BALANCE,
        "LensMake",
        "LensModel",
        ExifInterface.TAG_GPS_LATITUDE,
        ExifInterface.TAG_GPS_LATITUDE_REF,
        ExifInterface.TAG_GPS_LONGITUDE,
        ExifInterface.TAG_GPS_LONGITUDE_REF,
        ExifInterface.TAG_GPS_ALTITUDE,
        ExifInterface.TAG_GPS_ALTITUDE_REF,
        ExifInterface.TAG_GPS_TIMESTAMP,
        ExifInterface.TAG_GPS_DATESTAMP,
        ExifInterface.TAG_GPS_IMG_DIRECTION,
        ExifInterface.TAG_GPS_IMG_DIRECTION_REF,
        ExifInterface.TAG_GPS_PROCESSING_METHOD,
    )

    /** The tags of [COPIED] the DNG has. */
    fun read(dng: FileDescriptor): Map<String, String> {
        val src = ExifInterface(dng)
        return COPIED.mapNotNull { tag -> src.getAttribute(tag)?.let { tag to it } }.toMap()
    }

    /**
     * Writes `tags` and the render settings into the JPEG; the pixels are already upright, so
     * orientation is normal.
     */
    fun write(
        jpeg: FileDescriptor, tags: Map<String, String>, width: Int, height: Int, settings: RenderSettings,
        exported: ZonedDateTime,
    ) {
        val dst = ExifInterface(jpeg)
        tags.forEach { (tag, value) -> dst.setAttribute(tag, value) }
        // Galleries sort by these dates; the export's place among other exports is when it was
        // made. When the photo was taken goes into the settings.
        val date = exported.format(DateTimeFormatter.ofPattern("yyyy:MM:dd HH:mm:ss"))
        val offset = exported.format(DateTimeFormatter.ofPattern("xxx"))
        DATES.forEach { dst.setAttribute(it, date) }
        OFFSETS.forEach { dst.setAttribute(it, offset) }
        SUBSECS.forEach { dst.setAttribute(it, null) }
        dst.setAttribute(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL.toString())
        dst.setAttribute(ExifInterface.TAG_PIXEL_X_DIMENSION, width.toString())
        dst.setAttribute(ExifInterface.TAG_PIXEL_Y_DIMENSION, height.toString())
        dst.setAttribute(ExifInterface.TAG_SOFTWARE, "inspo")
        dst.setAttribute(ExifInterface.TAG_USER_COMMENT, ASCII_CODE + settings.text(taken(tags)))
        dst.saveAttributes()
    }

    /** The render settings an inspo export carries, or null for any other JPEG. */
    fun settings(jpeg: FileDescriptor): RenderSettings? =
        ExifInterface(jpeg).getAttribute(ExifInterface.TAG_USER_COMMENT)?.let(RenderSettings::parse)

    /** When the photo was taken, with its UTC offset when known, or "". */
    private fun taken(tags: Map<String, String>) =
        listOfNotNull(tags[ExifInterface.TAG_DATETIME_ORIGINAL], tags[ExifInterface.TAG_OFFSET_TIME_ORIGINAL]).joinToString(" ")

    private val DATES = listOf(
        ExifInterface.TAG_DATETIME, ExifInterface.TAG_DATETIME_ORIGINAL, ExifInterface.TAG_DATETIME_DIGITIZED,
    )
    private val OFFSETS = listOf(
        ExifInterface.TAG_OFFSET_TIME, ExifInterface.TAG_OFFSET_TIME_ORIGINAL, ExifInterface.TAG_OFFSET_TIME_DIGITIZED,
    )
    private val SUBSECS = listOf(
        ExifInterface.TAG_SUBSEC_TIME, ExifInterface.TAG_SUBSEC_TIME_ORIGINAL, ExifInterface.TAG_SUBSEC_TIME_DIGITIZED,
    )

    // The user comment starts with its character code. ExifInterface turns every byte below
    // 0x20 into '?' in the text it returns, so the settings are kept on one line.
    private const val ASCII_CODE = "ASCII\u0000\u0000\u0000"
}

/**
 * Everything needed to render an export again: the value of every parameter, and where each
 * came from (preset, sets, manual changes).
 */
class RenderSettings(
    val values: Map<String, Float>,
    val preset: String,
    /** set id, amount, enabled */
    val sets: List<Triple<String, Float, Boolean>>,
    val manual: Map<String, Float>,
    val source: String,
    /** when the photo was taken, as EXIF writes it */
    val taken: String = "",
    /** the part of the frame kept */
    val crop: Crop = Crop.FULL,
) {
    /** `key=value` fields separated by `; `, ASCII only. */
    fun text(taken: String = this.taken): String = buildList {
        add("inspo=$VERSION")
        add("source=${enc(source)}")
        if (taken.isNotEmpty()) add("taken=${enc(taken)}")
        add("preset=${enc(preset)}")
        sets.forEach { (id, amount, on) -> add("set=${enc(id)},$amount,${if (on) "on" else "off"}") }
        manual.forEach { (k, v) -> add("manual=$k,$v") }
        if (!crop.isFull) add("crop=${crop.text()}")
        Specs.all.forEach { s -> values[s.key]?.let { add("${s.key}=$it") } }
    }.joinToString("; ")

    companion object {
        private const val VERSION = 1

        private fun enc(s: String) = URLEncoder.encode(s, "UTF-8")
        private fun dec(s: String) = URLDecoder.decode(s, "UTF-8")

        fun parse(text: String): RenderSettings? {
            val fields = text.split("; ").map { it.substringBefore('=') to it.substringAfter('=', "") }
            if (fields.firstOrNull()?.first != "inspo") return null
            val values = mutableMapOf<String, Float>()
            val sets = mutableListOf<Triple<String, Float, Boolean>>()
            val manual = mutableMapOf<String, Float>()
            var preset = ""
            var source = ""
            var taken = ""
            var crop = Crop.FULL
            for ((k, v) in fields) when (k) {
                "source" -> source = dec(v)
                "preset" -> preset = dec(v)
                "taken" -> taken = dec(v)
                "crop" -> Crop.parse(v)?.let { crop = it }
                "set" -> v.split(',').takeIf { it.size == 3 }?.let { f ->
                    f[1].toFloatOrNull()?.let { sets += Triple(dec(f[0]), it, f[2] == "on") }
                }
                "manual" -> v.split(',').takeIf { it.size == 2 }?.let { f ->
                    f[1].toFloatOrNull()?.let { manual[f[0]] = it }
                }
                else -> if (k in Specs.byKey) v.toFloatOrNull()?.let { values[k] = it }
            }
            return RenderSettings(values, preset, sets, manual, source, taken, crop)
        }
    }
}
