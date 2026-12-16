package io.github.danielhrds.grafita.ui

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxScope
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicTextField
import androidx.compose.foundation.verticalScroll
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import io.github.danielhrds.grafita.ActiveSet
import io.github.danielhrds.grafita.EditState
import io.github.danielhrds.grafita.LookSet
import io.github.danielhrds.grafita.LookStore
import io.github.danielhrds.grafita.Preset
import io.github.danielhrds.grafita.SECTIONS
import io.github.danielhrds.grafita.Specs
import io.github.danielhrds.grafita.formatValue
import io.github.danielhrds.grafita.textOf
import java.text.Normalizer
import kotlin.math.abs
import kotlin.math.roundToInt

enum class Panel { None, Info, Origin, Sets, Presets, Unsaved, Rename, ConfirmDelete, SetCreate, SavePreset }

/** What the editor shows besides the photo, and the looks it edits. */
class EditorUi(val store: LookStore) {
    var presets by mutableStateOf(store.presets())
    var sets by mutableStateOf(store.sets())
    val edit = EditState(presets.firstOrNull { it.name == store.currentPreset } ?: presets.first())
        .also { it.restoreLayers(store.layers, sets) }
    var panel by mutableStateOf(Panel.None)
    var panelKey by mutableStateOf("halation_amount")
    var advanced by mutableStateOf(false)
    /** the control the panel shows; its section or stage follows from it */
    var selected by mutableStateOf("exposure_ev")
    var fullscreen by mutableStateOf(false)
    var cropping by mutableStateOf(false)
    /** the preset a dialog is about: to switch to, rename or delete */
    var target by mutableStateOf<Preset?>(null)
    var menuFor by mutableStateOf<String?>(null)

    val nothingOpen get() = panel == Panel.None && !fullscreen && !cropping

    fun switchTo(p: Preset) {
        edit.preset = p
        edit.manual.clear()
        store.currentPreset = p.name
    }

    fun reload() {
        presets = store.presets()
        sets = store.sets()
    }

    fun preset(name: String) = presets.firstOrNull { it.name == name }

    fun freeName(base: String): String {
        if (preset(base) == null) return base
        var i = 2
        while (preset("$base-$i") != null) i++
        return "$base-$i"
    }
}

private val PT = java.util.Locale.forLanguageTag("pt-BR")
private fun pct(a: Float) = "${(a * 100).roundToInt()} %"
private fun signed(spec: io.github.danielhrds.grafita.ParamSpec, d: Float): String {
    val s = formatValue(spec, abs(d)).removePrefix("+")
    return (if (d < 0) "−" else "+") + s
}

@Composable
fun BoxScope.Sheets(ui: EditorUi, edit: EditState, store: LookStore, onDrag: (Boolean) -> Unit) {
    val close = { ui.panel = Panel.None; ui.menuFor = null }
    Sheet(ui.panel == Panel.Info, close) { InfoContent(ui.panelKey, edit, close) }
    Sheet(ui.panel == Panel.Origin, close) { OriginContent(ui.panelKey, edit, close) }
    Sheet(ui.panel == Panel.Sets, close) { SetsContent(ui, edit, onDrag, close) }
    Sheet(ui.panel == Panel.Presets || ui.panel == Panel.Unsaved || ui.panel == Panel.ConfirmDelete, close) {
        PresetsContent(ui, edit, close)
    }
    Sheet(ui.panel == Panel.Rename, { ui.panel = Panel.Presets }) { RenameContent(ui) }
    if (ui.panel == Panel.Unsaved) UnsavedDialog(ui, edit)
    if (ui.panel == Panel.ConfirmDelete) DeleteDialog(ui)
    if (ui.panel == Panel.SetCreate) SetCreatePage(ui, edit)
    if (ui.panel == Panel.SavePreset) SavePresetPage(ui, edit)
}

// ---------- explanation ----------

@Composable
private fun ColumnScope.InfoContent(key: String, edit: EditState, close: () -> Unit) {
    val spec = Specs[key]
    val t = textOf(key)
    SheetHeader(t.label, close)
    Txt(t.about, Ty.body)
    Column(Modifier.fillMaxWidth().border(1.dp, Palette.line, RoundedCornerShape(18.dp))) {
        Effect(Icons.arrowUp, "Subir", t.up)
        Divider()
        Effect(Icons.arrowDown, "Descer", t.down)
    }
    if (t.example.isNotEmpty()) Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        SectionLabel("Na prática")
        Txt(t.example, Ty.body)
    }
    if (spec.atOpen) Notice(Icons.info,
        "Este controle é usado quando a foto é aberta. Ao soltar o slider, a foto é reaberta, o que leva menos de um segundo.",
        Palette.canvas, Palette.inkSoft)
    Row(horizontalArrangement = Arrangement.spacedBy(16.dp)) {
        Pair("Preset", formatValue(spec, edit.preset.values.getValue(key)))
            .let { (a, b) -> Labeled(a, b) }
        Labeled("Faixa", "${formatValue(spec, spec.min)} a ${formatValue(spec, spec.max)}")
    }
}

@Composable
private fun Effect(icon: androidx.compose.ui.graphics.vector.ImageVector, title: String, text: String) {
    Row(Modifier.padding(horizontal = 16.dp, vertical = 14.dp), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
        Box(Modifier.size(28.dp).clip(CircleShape).background(Palette.accentSoft), contentAlignment = Alignment.Center) {
            Icon(icon, Palette.accent, size = 14.dp)
        }
        Column {
            Txt(title, Ty.labelStrong)
            Txt(text, Ty.helper)
        }
    }
}

@Composable
private fun Labeled(label: String, value: String) = Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
    Txt(label, Ty.helper)
    Txt(value, Ty.value)
}

// ---------- where a value comes from ----------

@Composable
private fun ColumnScope.OriginContent(key: String, edit: EditState, close: () -> Unit) {
    val spec = Specs[key]
    val b = edit.breakdown(key)
    SheetHeader(textOf(key).label, close, value = formatValue(spec, b.value))
    Column {
        Line(Palette.ink, "Preset ${edit.preset.name}", formatValue(spec, b.preset))
        for ((a, d, counts) in b.sets) Line(
            Palette.accentMid, "${a.set.name} · ${pct(a.amount)}",
            if (counts) signed(spec, d) else "ignorado", dim = !counts,
        )
        Line(Palette.accent, "Ajuste manual", signed(spec, b.manual))
    }
    if (b.sets.size > 1) {
        SectionLabel("Quando há mais de um set")
        val options = listOf<String?>(null) + b.sets.map { it.first.set.id }
        Column(Modifier.clip(RoundedCornerShape(14.dp)).background(Palette.canvas).padding(4.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
            for (o in options) {
                val on = edit.only[key] == o
                val label = if (o == null) "Somar todos" else "Usar só " + b.sets.first { it.first.set.id == o }.first.set.name
                Box(
                    Modifier.fillMaxWidth().heightIn(min = 40.dp).clip(RoundedCornerShape(10.dp))
                        .background(if (on) Palette.surface else Color.Transparent)
                        .tap { if (o == null) edit.only.remove(key) else edit.only[key] = o }
                        .padding(horizontal = 12.dp, vertical = 10.dp),
                ) { Txt(label, Ty.labelStrong, color = if (on) Palette.accent else Palette.inkSoft) }
            }
        }
    }
    if (b.clipped) Notice(
        Icons.warn,
        "A soma dá ${formatValue(spec, b.raw)}, mas a faixa vai até ${formatValue(spec, if (b.raw > spec.max) spec.max else spec.min)}: parte do efeito foi cortada.",
        Palette.dangerBg, Palette.danger,
    )
    if (abs(b.manual) > 1e-6f) GhostButton("Tirar o ajuste manual", { edit.manual.remove(key) }, Modifier.fillMaxWidth())
}

@Composable
private fun Line(dot: Color, label: String, value: String, dim: Boolean = false) {
    Column {
        Row(
            Modifier.fillMaxWidth().height(40.dp).padding(end = 2.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Dot(if (dim) Palette.handle else dot)
            Txt(label, Ty.label, Modifier.weight(1f), color = if (dim) Palette.faint else Palette.ink, maxLines = 1)
            Txt(value, Ty.value, color = if (dim) Palette.faint else Palette.ink)
        }
        Divider()
    }
}

@Composable
private fun Notice(icon: androidx.compose.ui.graphics.vector.ImageVector, text: String, bg: Color, ink: Color) {
    Row(
        Modifier.fillMaxWidth().clip(RoundedCornerShape(14.dp)).background(bg).padding(12.dp),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        Icon(icon, ink, size = 16.dp)
        Txt(text, Ty.helper, color = ink)
    }
}

// ---------- sets ----------

@Composable
private fun ColumnScope.SetsContent(ui: EditorUi, edit: EditState, onDrag: (Boolean) -> Unit, close: () -> Unit) {
    SheetHeader("Sets", close)
    Column(Modifier.heightIn(max = 520.dp).verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(12.dp)) {
        if (ui.sets.isEmpty()) Txt("Nenhum set salvo ainda.", Ty.helper)
        for (s in ui.sets) SetCard(ui, edit, s, onDrag)
    }
    PrimaryButton("Criar set", { ui.panel = Panel.SetCreate }, Modifier.fillMaxWidth(), height = 52.dp)
}

/** A saved set: switched on, it is applied over the preset at its intensity. */
@Composable
private fun SetCard(ui: EditorUi, edit: EditState, set: LookSet, onDrag: (Boolean) -> Unit) {
    val a = edit.active.firstOrNull { it.set.id == set.id }
    val on = a?.enabled == true
    Column(
        Modifier.fillMaxWidth().clip(RoundedCornerShape(18.dp))
            .border(if (on) 1.5.dp else 1.dp, if (on) Palette.accentMid else Palette.line, RoundedCornerShape(18.dp))
            .padding(horizontal = 14.dp, vertical = 12.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Column(Modifier.weight(1f)) {
                Txt(set.name, Ty.labelStrong)
                if (set.description.isNotEmpty()) Txt(set.description, Ty.helper)
            }
            Toggle(on, { v ->
                if (a == null) edit.active.add(ActiveSet(set, 1f, true)) else a.enabled = v
            }, "Ligar ou desligar ${set.name}")
            RoundIcon(Icons.more, "Mais opções", { ui.menuFor = if (ui.menuFor == set.id) null else set.id },
                background = Color.Transparent, tint = Palette.muted, size = 36.dp)
        }
        if (ui.menuFor == set.id) Row(Modifier.padding(top = 8.dp), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            Chip("Apagar set", {
                a?.let { edit.active.remove(it) }
                ui.store.deleteSet(set.id)
                ui.reload()
                ui.menuFor = null
            }, color = Palette.danger)
        }
        if (on && a != null) {
            Row(Modifier.padding(top = 12.dp).height(30.dp), verticalAlignment = Alignment.CenterVertically) {
                Txt("Intensidade", Ty.label, Modifier.weight(1f))
                Box(Modifier.size(30.dp), contentAlignment = Alignment.Center) {
                    if (abs(a.amount - 1f) > 1e-6f) Box(
                        Modifier.size(30.dp).clip(CircleShape).semantics { contentDescription = "Voltar a intensidade a 100 %" }
                            .tap { a.amount = 1f },
                        contentAlignment = Alignment.Center,
                    ) { Icon(Icons.reset, Palette.muted, size = 15.dp) }
                }
                Txt(pct(a.amount), Ty.value, color = Palette.accent)
            }
            ValueSlider(
                a.amount * 100f, 0f, 150f, { a.amount = (it / 5f).roundToInt() * 5f / 100f },
                mark = 100f, bipolar = false,
                onStart = { onDrag(true) }, onEnd = { onDrag(false) }, description = "Intensidade de ${set.name}",
            )
            Txt("100 % aplica o set como foi salvo.", Ty.helper)
        }
        // one row per control: wrapped "a · b · c" runs leave ragged gaps
        Column(
            Modifier.padding(top = 10.dp).fillMaxWidth().clip(RoundedCornerShape(14.dp)).background(Palette.canvas)
                .padding(horizontal = 12.dp, vertical = 6.dp),
        ) {
            val amount = if (on && a != null) a.amount else 1f
            for ((k, d) in set.offsets) Row(Modifier.fillMaxWidth().height(28.dp), verticalAlignment = Alignment.CenterVertically) {
                Txt(textOf(k).label, Ty.label, Modifier.weight(1f), color = Palette.inkSoft, maxLines = 1)
                Txt(signed(Specs[k], d * amount), Ty.value, color = if (on) Palette.ink else Palette.muted)
            }
        }
    }
}

// ---------- text fields ----------

@Composable
fun Field(label: String, value: String, onChange: (String) -> Unit, minHeight: Dp = 48.dp, singleLine: Boolean = true, error: String? = null, hint: String? = null) {
    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        SectionLabel(label)
        BasicTextField(
            value, onChange,
            textStyle = Ty.label,
            singleLine = singleLine,
            cursorBrush = SolidColor(Palette.accent),
            decorationBox = { inner ->
                Box(
                    Modifier.fillMaxWidth().heightIn(min = minHeight).clip(RoundedCornerShape(14.dp))
                        .border(if (error != null) 1.5.dp else 1.dp, if (error != null) Palette.danger else Palette.handle, RoundedCornerShape(14.dp))
                        .padding(horizontal = 14.dp, vertical = 12.dp),
                    contentAlignment = if (singleLine) Alignment.CenterStart else Alignment.TopStart,
                ) { inner() }
            },
        )
        (error ?: hint)?.let { Txt(it, Ty.helper, color = if (error != null) Palette.danger else Palette.muted) }
    }
}

@Composable
private fun Page(title: String, onCancel: () -> Unit, onSave: () -> Unit, saveEnabled: Boolean, content: @Composable ColumnScope.() -> Unit) {
    BackHandler(onBack = onCancel)
    Column(Modifier.fillMaxSize().background(Palette.surface).windowInsetsPadding(WindowInsets.safeDrawing)) {
        Row(Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 10.dp), verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.weight(1f), contentAlignment = Alignment.CenterStart) { RoundIcon(Icons.close, "Cancelar", onCancel, background = Palette.canvas) }
            Txt(title, Ty.heading)
            Box(Modifier.weight(1f), contentAlignment = Alignment.CenterEnd) { PrimaryButton("Salvar", onSave, enabled = saveEnabled) }
        }
        Column(
            Modifier.weight(1f).verticalScroll(rememberScrollState()).padding(horizontal = 20.dp, vertical = 6.dp),
            verticalArrangement = Arrangement.spacedBy(18.dp), content = content,
        )
    }
}

private fun slug(name: String): String =
    Normalizer.normalize(name.lowercase(PT), Normalizer.Form.NFD).replace(Regex("\\p{M}"), "")
        .replace(Regex("[^a-z0-9]+"), "-").trim('-').ifEmpty { "set" }

// ---------- creating a set ----------

@Composable
private fun SetCreatePage(ui: EditorUi, edit: EditState) {
    var name by remember { mutableStateOf("") }
    var description by remember { mutableStateOf("") }
    var source by remember { mutableIntStateOf(0) }
    var showAll by remember { mutableStateOf(false) }
    val picked = remember { mutableStateMapOf<String, Boolean>() }
    val zero = remember { mutableStateMapOf<String, Float>() }
    val changes = remember {
        Specs.all.mapNotNull { s ->
            val b = edit.breakdown(s.key)
            val d = b.value - b.preset
            if (abs(d) > 1e-6f) Triple(s.key, d, b) else null
        }
    }
    val offsets = if (source == 0) changes.filter { picked[it.first] ?: true }.associate { it.first to it.second }
    else zero.filterValues { abs(it) > 1e-6f }
    val back = { ui.panel = Panel.Sets }
    Page("Novo set", back, {
        var id = slug(name)
        val ids = ui.sets.map { it.id }.toSet()
        if (id in ids) { var i = 2; while ("$id-$i" in ids) i++; id = "$id-$i" }
        ui.store.saveSet(LookSet(id, name.trim(), description.trim(), offsets))
        ui.reload()
        back()
    }, name.isNotBlank() && offsets.isNotEmpty()) {
        Field("Nome", name, { name = it })
        Field("Descrição curta", description, { description = it }, minHeight = 76.dp, singleLine = false,
            hint = "O que costuma acontecer, por exemplo “geralmente deixa os postes menos claros”.")
        Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Segmented(listOf("Das mudanças da foto", "Do zero"), source, { source = it })
            Txt(
                if (source == 0) "O set guarda quanto cada controle mudou em relação ao preset, por isso funciona com qualquer foto e qualquer preset."
                else "Mova cada controle o quanto o set deve subir ou descer.",
                Ty.helper,
            )
        }
        if (source == 0) {
            if (changes.isEmpty()) Txt("Esta foto ainda não tem mudanças em relação ao preset.", Ty.helper)
            else Column {
                Row {
                    SectionLabel("Mudanças desta foto", Modifier.weight(1f))
                    Txt("${offsets.size} de ${changes.size}", Ty.value, color = Palette.muted)
                }
                for ((k, d, b) in changes) {
                    val on = picked[k] ?: true
                    val from = when {
                        b.sets.isEmpty() -> "ajuste manual"
                        abs(b.manual) > 1e-6f -> "sets e ajuste manual"
                        b.counted == 1 -> "do set " + b.sets.first { it.third }.first.set.name
                        else -> "soma de ${b.counted} sets"
                    }
                    Row(
                        Modifier.fillMaxWidth().heightIn(min = 52.dp).tap(role = androidx.compose.ui.semantics.Role.Checkbox) { picked[k] = !on },
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(12.dp),
                    ) {
                        Box(
                            Modifier.size(22.dp).clip(RoundedCornerShape(6.dp))
                                .background(if (on) Palette.accent else Palette.surface)
                                .border(if (on) 0.dp else 1.5.dp, Palette.handle, RoundedCornerShape(6.dp)),
                            contentAlignment = Alignment.Center,
                        ) { if (on) Icon(Icons.check, Color.White, size = 14.dp) }
                        Column(Modifier.weight(1f)) {
                            Txt(textOf(k).label, Ty.label)
                            Txt(from, Ty.helper)
                        }
                        Txt(signed(Specs[k], d), Ty.value, color = Palette.accent)
                    }
                    Divider()
                }
            }
        } else {
            val keys = if (showAll) Specs.all.filter { !it.atOpen }.map { it.key } else SECTIONS.flatMap { it.second }
            for (k in keys) {
                val s = Specs[k]
                val half = (s.max - s.min) / 2f
                val d = zero[k] ?: 0f
                Column {
                    Row {
                        Txt(textOf(k).label, Ty.label, Modifier.weight(1f).tap { zero.remove(k) })
                        Txt(signed(s, d), Ty.value, color = if (abs(d) > 1e-6f) Palette.accent else Palette.muted)
                    }
                    ValueSlider(d, -half, half, { zero[k] = it }, mark = 0f, bipolar = true, description = textOf(k).label, thin = true)
                }
            }
            if (!showAll) GhostButton("Mostrar todos os controles", { showAll = true }, Modifier.fillMaxWidth())
        }
    }
}

// ---------- presets ----------

@Composable
private fun ColumnScope.PresetsContent(ui: EditorUi, edit: EditState, close: () -> Unit) {
    SheetHeader("Preset e sets", close)
    val active = edit.active.count { it.enabled }
    val manual = edit.manual.count { abs(it.value) > 1e-6f }
    // the sets sit on top of the preset, so they are reached from here
    Row(
        Modifier.fillMaxWidth().height(52.dp).clip(RoundedCornerShape(14.dp)).background(Palette.canvas)
            .tap("Abrir os sets") { ui.panel = Panel.Sets }.padding(horizontal = 16.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Icon(Icons.layers, Palette.ink, size = 18.dp)
        Txt("Sets", Ty.labelStrong, Modifier.weight(1f))
        Txt(if (active == 0) "nenhum ativo" else "$active ${if (active == 1) "ativo" else "ativos"}", Ty.value,
            color = if (active > 0) Palette.accent else Palette.muted)
        Icon(Icons.next, Palette.muted, size = 16.dp)
    }
    Row(
        Modifier.fillMaxWidth().height(52.dp).clip(RoundedCornerShape(14.dp)).background(Palette.picked)
            .border(1.5.dp, Palette.accentMid, RoundedCornerShape(14.dp))
            .tap { ui.target = null; ui.panel = Panel.SavePreset },
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(8.dp, Alignment.CenterHorizontally),
    ) {
        Icon(Icons.save, Palette.accentDeep, size = 18.dp)
        Txt("Salvar o estado atual como preset", Ty.labelStrong, color = Palette.accentDeep)
    }
    Txt("Preset, $active ${if (active == 1) "set" else "sets"} e $manual ${if (manual == 1) "ajuste manual" else "ajustes manuais"} viram valores fixos no novo preset.",
        Ty.helper, Modifier.offset(y = (-6).dp))
    Column(Modifier.heightIn(max = 380.dp).verticalScroll(rememberScrollState())) {
        val (factory, own) = ui.presets.partition { it.factory }
        SectionLabel("De fábrica", Modifier.padding(vertical = 6.dp))
        for (p in factory) PresetRow(ui, edit, p)
        SectionLabel("Seus", Modifier.padding(top = 14.dp, bottom = 6.dp))
        if (own.isEmpty()) Txt("Nenhum preset salvo ainda.", Ty.helper)
        for (p in own) PresetRow(ui, edit, p)
    }
}

@Composable
private fun PresetRow(ui: EditorUi, edit: EditState, p: Preset) {
    val current = edit.preset.name == p.name
    Column {
        Row(Modifier.fillMaxWidth().heightIn(min = 60.dp), verticalAlignment = Alignment.CenterVertically) {
            Row(
                Modifier.weight(1f).heightIn(min = 60.dp).tap {
                    if (!current) {
                        if (edit.hasManual) { ui.target = p; ui.panel = Panel.Unsaved } else ui.switchTo(p)
                    }
                },
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                Box(
                    Modifier.size(22.dp).clip(CircleShape)
                        .border(if (current) 6.dp else 2.dp, if (current) Palette.accent else Palette.handle, CircleShape),
                )
                Column(Modifier.weight(1f)) {
                    Txt(p.name, Ty.labelStrong, maxLines = 1)
                    Txt(
                        if (current) (if (edit.hasManual) "Em uso, com mudanças não salvas" else "Em uso")
                        else if (p.factory) "De fábrica" else "Salvo por você",
                        Ty.helper,
                    )
                }
                if (p.factory) Icon(Icons.lock, Palette.muted, size = 16.dp)
            }
            RoundIcon(Icons.more, "Opções de ${p.name}", { ui.menuFor = if (ui.menuFor == p.name) null else p.name },
                background = Color.Transparent, tint = Palette.muted, size = 40.dp)
        }
        if (ui.menuFor == p.name) Row(Modifier.padding(start = 34.dp, bottom = 10.dp), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            if (!p.factory) Chip("Renomear", { ui.target = p; ui.panel = Panel.Rename; ui.menuFor = null })
            Chip("Duplicar", {
                ui.store.savePreset(ui.freeName(p.name.replace(Regex("-v\\d+$"), "") + "-copia"), p.values)
                ui.reload()
                ui.menuFor = null
            })
            if (!p.factory) Chip("Apagar", { ui.target = p; ui.panel = Panel.ConfirmDelete; ui.menuFor = null }, color = Palette.danger)
        }
        Divider()
    }
}

@Composable
private fun ColumnScope.RenameContent(ui: EditorUi) {
    val p = ui.target ?: return
    var name by remember(p.name) { mutableStateOf(p.name) }
    val error = nameError(ui, name, p.name)
    SheetHeader("Renomear preset", { ui.panel = Panel.Presets })
    Field("Nome", name, { name = it.lowercase(PT) }, error = error)
    PrimaryButton("Salvar", {
        ui.store.renamePreset(p.name, name)
        val wasCurrent = ui.edit.preset.name == p.name
        ui.reload()
        if (wasCurrent) ui.preset(name)?.let { ui.edit.preset = it; ui.store.currentPreset = name }
        ui.panel = Panel.Presets
    }, Modifier.fillMaxWidth(), enabled = error == null && name != p.name, height = 52.dp)
}

private fun nameError(ui: EditorUi, name: String, current: String? = null): String? = when {
    name.isBlank() -> "Dê um nome ao preset."
    !Regex("[a-z0-9-]+").matches(name) -> "Use só letras minúsculas sem acento, números e hífen."
    name != current && ui.preset(name) != null -> "Já existe um preset com esse nome."
    else -> null
}

@Composable
private fun BoxScope.Dialog(content: @Composable ColumnScope.() -> Unit) {
    Box(Modifier.matchParentSize().background(Palette.scrim).tap { })
    Column(
        Modifier.align(Alignment.Center).padding(20.dp).fillMaxWidth().clip(RoundedCornerShape(28.dp)).background(Palette.surface)
            .padding(start = 22.dp, end = 22.dp, top = 24.dp, bottom = 20.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp), content = content,
    )
}

@Composable
private fun BoxScope.UnsavedDialog(ui: EditorUi, edit: EditState) {
    val p = ui.target ?: return
    val n = edit.manual.count { abs(it.value) > 1e-6f }
    val sets = edit.active.count { it.enabled }
    BackHandler { ui.panel = Panel.Presets }
    Dialog {
        Txt("Trocar para ${p.name}?", Ty.title)
        Txt("Você tem $n ${if (n == 1) "ajuste manual" else "ajustes manuais"} que não estão salvos em nenhum preset. Eles se perdem na troca.",
            Ty.body)
        if (sets > 0) Notice(Icons.layers, "Os $sets sets ativos continuam aplicados por cima do novo preset.", Palette.accentSoft, Palette.accentDeep)
        Spacer(Modifier.height(4.dp))
        PrimaryButton("Salvar como preset e trocar", { ui.panel = Panel.SavePreset }, Modifier.fillMaxWidth(), height = 50.dp)
        GhostButton("Descartar ajustes e trocar", { ui.switchTo(p); ui.target = null; ui.panel = Panel.Presets },
            Modifier.fillMaxWidth(), color = Palette.danger, height = 50.dp)
        Box(Modifier.fillMaxWidth().height(50.dp).tap { ui.target = null; ui.panel = Panel.Presets }, contentAlignment = Alignment.Center) {
            Txt("Cancelar", Ty.labelStrong)
        }
    }
}

@Composable
private fun BoxScope.DeleteDialog(ui: EditorUi) {
    val p = ui.target ?: return
    BackHandler { ui.panel = Panel.Presets }
    Dialog {
        Txt("Apagar ${p.name}?", Ty.title)
        Txt("O arquivo do preset é apagado do celular. Não dá para desfazer.",
            Ty.body)
        Spacer(Modifier.height(4.dp))
        PrimaryButton("Apagar", {
            val wasCurrent = ui.edit.preset.name == p.name
            ui.store.deletePreset(p.name)
            ui.reload()
            if (wasCurrent) ui.preset(LookStore.DEFAULT_PRESET)?.let { ui.switchTo(it) }
            ui.target = null
            ui.panel = Panel.Presets
        }, Modifier.fillMaxWidth(), height = 50.dp)
        Box(Modifier.fillMaxWidth().height(50.dp).tap { ui.target = null; ui.panel = Panel.Presets }, contentAlignment = Alignment.Center) {
            Txt("Cancelar", Ty.labelStrong)
        }
    }
}

// ---------- saving a preset ----------

@Composable
private fun SavePresetPage(ui: EditorUi, edit: EditState) {
    val then = ui.target
    var name by remember { mutableStateOf(ui.freeName(edit.preset.name.replace(Regex("-v\\d+$"), "") + "-v1")) }
    val error = nameError(ui, name)
    val active = edit.active.filter { it.enabled }
    val manual = edit.manual.count { abs(it.value) > 1e-6f }
    val back = { ui.panel = if (then != null) Panel.Unsaved else Panel.Presets }
    Page("Novo preset", back, {
        ui.store.savePreset(name, edit.values())
        ui.reload()
        if (then != null) {
            // switching after saving: the sets stay on over the preset switched to
            ui.switchTo(ui.preset(then.name) ?: then)
        } else {
            // the sets' effect is now inside the new preset; keeping them on would add it twice
            ui.preset(name)?.let { ui.switchTo(it) }
            active.forEach { it.enabled = false }
        }
        ui.target = null
        ui.panel = Panel.None
    }, error == null) {
        Field("Nome", name, { name = it.lowercase(PT) }, error = error,
            hint = "Letras minúsculas, números e hífen. Termine com uma versão (-v1, -v2).")
        Column {
            SectionLabel("O que entra no preset")
            Line(Palette.ink, "Base", edit.preset.name)
            for (a in active) Line(Palette.accentMid, a.set.name, pct(a.amount))
            Line(Palette.accent, "Ajustes manuais", "$manual ${if (manual == 1) "controle" else "controles"}")
            Txt(
                if (then != null) "Tudo vira valor fixo no novo preset. Depois, a edição troca para ${then.name}, com os sets ainda ligados."
                else "Tudo vira valor fixo no novo preset. Depois de salvar, ele passa a ser o preset em uso e os sets são desligados, porque o efeito deles já está dentro do preset. Eles continuam salvos para outras fotos.",
                Ty.helper, Modifier.padding(top = 8.dp),
            )
        }
    }
}
