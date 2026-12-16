package io.github.danielhrds.grafita

import android.content.Context
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import java.io.File
import kotlin.math.abs

/** `key = value` lines, `#` comments; unknown keys are kept out. */
fun parseValues(text: String): Map<String, Float> = buildMap {
    for (raw in text.lines()) {
        val line = raw.substringBefore('#').trim()
        val k = line.substringBefore('=', "").trim()
        val v = line.substringAfter('=', "").trim().toFloatOrNull()
        if (k.isNotEmpty() && v != null && k in Specs.byKey) put(k, v)
    }
}

fun valuesText(values: Map<String, Float>): String =
    Specs.all.mapNotNull { s -> values[s.key]?.let { "${s.key} = $it" } }.joinToString("\n")

/** A look: a value for every parameter, read from a `.params` file over the engine defaults. */
class Preset(val name: String, val factory: Boolean, values: Map<String, Float>) {
    val values: Map<String, Float> = Specs.all.associate { it.key to (values[it.key] ?: it.default) }
}

/** A group of offsets added on top of any preset; `amount` scales them when active. */
class LookSet(val id: String, val name: String, val description: String, val offsets: Map<String, Float>)

/** Presets and sets kept as text files in the app's folder; factory presets come from assets. */
class LookStore(private val context: Context) {
    private val presetDir = File(context.filesDir, "presets").apply { mkdirs() }
    private val setDir = File(context.filesDir, "sets").apply { mkdirs() }
    private val prefs = context.getSharedPreferences("looks", Context.MODE_PRIVATE)

    fun presets(): List<Preset> {
        val factory = context.assets.list("presets").orEmpty().filter { it.endsWith(".params") }.sorted().map { f ->
            Preset(f.removeSuffix(".params"), true,
                parseValues(context.assets.open("presets/$f").bufferedReader().readText()))
        }
        val own = presetDir.listFiles { f -> f.extension == "params" }.orEmpty().sortedBy { it.name }.map {
            Preset(it.nameWithoutExtension, false, parseValues(it.readText()))
        }
        return factory + own
    }

    fun savePreset(name: String, values: Map<String, Float>) =
        File(presetDir, "$name.params").writeText(valuesText(values) + "\n")

    fun renamePreset(from: String, to: String) =
        File(presetDir, "$from.params").renameTo(File(presetDir, "$to.params"))

    fun deletePreset(name: String) = File(presetDir, "$name.params").delete()

    var currentPreset: String
        get() = prefs.getString("preset", DEFAULT_PRESET) ?: DEFAULT_PRESET
        set(v) = prefs.edit().putString("preset", v).apply()

    fun sets(): List<LookSet> {
        if (prefs.getBoolean("seeded", false).not()) {
            STARTER_SETS.forEach { saveSet(it) }
            prefs.edit().putBoolean("seeded", true).apply()
        }
        return setDir.listFiles { f -> f.extension == "set" }.orEmpty().sortedBy { it.name }.map { f ->
            val lines = f.readLines()
            fun meta(k: String) = lines.firstOrNull { it.startsWith("# $k:") }?.substringAfter(':')?.trim().orEmpty()
            LookSet(f.nameWithoutExtension, meta("name"), meta("description"), parseValues(f.readText()))
        }
    }

    fun saveSet(s: LookSet) = File(setDir, "${s.id}.set").writeText(
        "# name: ${s.name}\n# description: ${s.description}\n" + valuesText(s.offsets) + "\n",
    )

    fun deleteSet(id: String) = File(setDir, "$id.set").delete()

    /** Active sets, as `id amount enabled` lines, and per-parameter conflict choices. */
    var layers: String
        get() = prefs.getString("layers", "") ?: ""
        set(v) = prefs.edit().putString("layers", v).apply()

    companion object {
        const val DEFAULT_PRESET = "filme-chroma-v6"

        // Starter sets; their offsets are first guesses, not measured.
        val STARTER_SETS = listOf(
            LookSet("postes-menos-estourados", "Postes menos estourados",
                "Geralmente deixa os postes menos claros",
                mapOf("highlight_headroom_ev" to -0.2f, "highlight_detail" to 0.5f,
                    "halation_amount" to -0.05f, "exposure_ev" to -0.1f)),
            LookSet("mais-contaminacao-local", "Mais contaminação de cor local",
                "Espalha a cor das luzes em volta delas",
                mapOf("light_hue_area" to 0.5f, "light_floor" to 0.8f,
                    "light_chroma" to 0.2f, "halation_amount" to 0.05f)),
            LookSet("tirar-ambar", "Tirar a sensação âmbar",
                "Esfria de leve e tira o amarelo dos claros",
                mapOf("finish_highlight_warmth" to -0.015f, "wb_temperature" to -0.08f)),
        )
    }
}

class ActiveSet(val set: LookSet, amount: Float, enabled: Boolean) {
    var amount by mutableStateOf(amount)
    var enabled by mutableStateOf(enabled)
}

/** Where a parameter's value comes from. */
class Breakdown(
    val preset: Float,
    /** each active set touching the parameter, its scaled offset, and whether it counts */
    val sets: List<Triple<ActiveSet, Float, Boolean>>,
    val manual: Float,
    val raw: Float,
    val value: Float,
) {
    val clipped get() = abs(raw - value) > 1e-6f
    /** where the control rests without manual changes: the preset plus the sets that count */
    val base get() = raw - manual
    val counted get() = sets.count { it.third }
}

/**
 * The values of one edit: preset + sum of active sets (each scaled by its amount) + manual
 * changes, kept inside each parameter's range. Manual changes sit on top: moving a slider
 * never changes a set.
 */
class EditState(preset: Preset) {
    var preset by mutableStateOf(preset)
    val active = mutableStateListOf<ActiveSet>()
    /** parameter -> id of the only set that counts for it (absent: all sets add up) */
    val only = mutableStateMapOf<String, String>()
    val manual = mutableStateMapOf<String, Float>()
    /** the part of the frame kept, with the shape picked for it in the crop screen */
    var crop by mutableStateOf(Crop.FULL)
    var cropRatio by mutableStateOf(0)
    var cropFlipped by mutableStateOf(false)

    /** Film table the edit renders with (null: the default one); kept from one photo to the next. */
    var film by mutableStateOf<String?>(null)

    private fun setsFor(key: String) = active.filter { it.enabled && it.set.offsets.containsKey(key) }

    fun breakdown(key: String): Breakdown {
        val spec = Specs[key]
        val base = preset.values.getValue(key)
        val choice = only[key]
        val sets = setsFor(key).map { a ->
            Triple(a, a.set.offsets.getValue(key) * a.amount, choice == null || choice == a.set.id)
        }
        val m = manual[key] ?: 0f
        val raw = base + sets.filter { it.third }.sumOf { it.second.toDouble() }.toFloat() + m
        return Breakdown(base, sets, m, raw, spec.clamp(raw))
    }

    fun value(key: String) = breakdown(key).value

    /** Moves a slider: the manual part becomes whatever reaches `v` over preset and sets. */
    fun setValue(key: String, v: Float) {
        val b = breakdown(key)
        manual[key] = Specs[key].clamp(v) - (b.raw - b.manual)
    }

    fun values(): Map<String, Float> = Specs.all.associate { it.key to value(it.key) }

    fun setsTouching(key: String) = setsFor(key).size

    val hasManual get() = manual.values.any { abs(it) > 1e-6f }

    /** What an export of `source` records about this edit. */
    fun settings(source: String) = RenderSettings(
        values(), preset.name,
        active.map { Triple(it.set.id, it.amount, it.enabled) },
        manual.filterValues { abs(it) > 1e-6f }, source, crop = crop, film = film.orEmpty(),
    )

    fun layersText(): String =
        active.joinToString("\n") { "set ${it.set.id} ${it.amount} ${it.enabled}" } +
            only.entries.joinToString("") { "\nonly ${it.key} ${it.value}" }

    /**
     * The edit an export recorded: its preset, sets, manual changes, crop and film. A preset or
     * set changed or deleted since then is made up for with manual changes, so every value comes
     * back as it was exported.
     */
    fun restore(s: RenderSettings, presets: List<Preset>, sets: List<LookSet>) {
        presets.firstOrNull { it.name == s.preset }?.let { preset = it }
        active.clear()
        only.clear()
        for ((id, amount, on) in s.sets) sets.firstOrNull { it.id == id }?.let { active.add(ActiveSet(it, amount, on)) }
        manual.clear()
        s.manual.forEach { (k, v) -> if (Specs.all.any { it.key == k }) manual[k] = v }
        crop = s.crop
        cropRatio = 0
        cropFlipped = false
        film = s.film.ifEmpty { null }
        for ((k, v) in s.values) {
            if (Specs.all.none { it.key == k }) continue
            val gap = v - value(k)
            if (abs(gap) > 1e-5f) manual[k] = (manual[k] ?: 0f) + gap
        }
    }

    fun restoreLayers(text: String, sets: List<LookSet>) {
        active.clear()
        only.clear()
        for (line in text.lines()) {
            val f = line.split(' ')
            when {
                f.size == 4 && f[0] == "set" -> sets.firstOrNull { it.id == f[1] }?.let {
                    active.add(ActiveSet(it, f[2].toFloatOrNull() ?: 1f, f[3] == "true"))
                }
                f.size == 3 && f[0] == "only" -> only[f[1]] = f[2]
            }
        }
    }
}
