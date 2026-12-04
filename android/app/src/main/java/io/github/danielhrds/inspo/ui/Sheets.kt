package io.github.danielhrds.inspo.ui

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
import androidx.compose.ui.unit.dp
import io.github.danielhrds.inspo.ActiveSet
import io.github.danielhrds.inspo.EditState
import io.github.danielhrds.inspo.LookSet
import io.github.danielhrds.inspo.LookStore
import io.github.danielhrds.inspo.Preset
import io.github.danielhrds.inspo.SECTIONS
import io.github.danielhrds.inspo.Specs
import io.github.danielhrds.inspo.formatValue
import io.github.danielhrds.inspo.textOf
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
    var section by mutableIntStateOf(0)
    var advanced by mutableStateOf(false)
    var openStage by mutableStateOf<String?>("light")
    var fullscreen by mutableStateOf(false)
    /** the preset a dialog is about: to switch to, rename or delete */
    var target by mutableStateOf<Preset?>(null)
    var menuFor by mutableStateOf<String?>(null)

    val nothingOpen get() = panel == Panel.None && !fullscreen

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
private fun signed(spec: io.github.danielhrds.inspo.ParamSpec, d: Float): String {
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
    Txt(t.about, Ty.label.copy(fontWeight = Ty.body.fontWeight, lineHeight = Ty.label.lineHeight * 1.12f), color = Palette.inkSoft)
    Column(Modifier.fillMaxWidth().border(1.dp, Palette.line, RoundedCornerShape(18.dp))) {
        Effect(Icons.arrowUp, "Subir", t.up)
        Divider()
        Effect(Icons.arrowDown, "Descer", t.down)
    }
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
            Txt(text, Ty.label.copy(fontWeight = Ty.body.fontWeight), color = Palette.inkSoft)
        }
    }
}

@Composable
private fun Labeled(label: String, value: String) = Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
    Txt(label, Ty.caption.copy(fontSize = Ty.value.fontSize), color = Palette.muted)
    Txt(value, Ty.value)
}

// ---------- where a value comes from ----------

@Composable
private fun ColumnScope.OriginContent(key: String, edit: EditState, close: () -> Unit) {
    val spec = Specs[key]
    val b = edit.breakdown(key)
    SheetHeader("${textOf(key).label}  ${formatValue(spec, b.value)}", close, kicker = "De onde vem o valor")
    if (b.sets.size > 1) Notice(Icons.warn, "${b.sets.size} sets mexem neste controle.", Palette.warnBg, Palette.warnInk)
    Column {
        Line(Palette.ink, "Preset ${edit.preset.name}", formatValue(spec, b.preset))
        for ((a, d, counts) in b.sets) Line(
            Palette.accentMid, "${a.set.name} · ${pct(a.amount)}",
            if (counts) signed(spec, d) else "ignorado", dim = !counts,
        )
        Line(Palette.accent, "Ajuste manual", signed(spec, b.manual))
    }
    if (b.sets.size > 1) {
        Txt("Quando há mais de um set", Ty.labelStrong.copy(fontSize = Ty.value.fontSize))
        val options = listOf<String?>(null) + b.sets.map { it.first.set.id }
        Column(Modifier.clip(RoundedCornerShape(16.dp)).background(Palette.canvas).padding(4.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
            for (o in options) {
                val on = edit.only[key] == o
                val label = if (o == null) "Somar todos" else "Usar só " + b.sets.first { it.first.set.id == o }.first.set.name
                Box(
                    Modifier.fillMaxWidth().heightIn(min = 40.dp).clip(RoundedCornerShape(12.dp))
                        .background(if (on) Palette.surface else Color.Transparent)
                        .tap { if (o == null) edit.only.remove(key) else edit.only[key] = o }
                        .padding(horizontal = 12.dp, vertical = 10.dp),
                ) { Txt(label, Ty.labelStrong.copy(fontSize = Ty.value.fontSize), color = if (on) Palette.accent else Palette.inkSoft) }
            }
        }
    }
    if (b.clipped) Notice(
        Icons.warn,
        "A soma dá ${formatValue(spec, b.raw)}, mas a faixa vai até ${formatValue(spec, if (b.raw > spec.max) spec.max else spec.min)}: parte do efeito foi cortada.",
        Color(0xFFFDECEA), Palette.danger,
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
            Txt(label, Ty.label.copy(fontWeight = Ty.body.fontWeight), Modifier.weight(1f), color = if (dim) Palette.faint else Palette.ink, maxLines = 1)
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
        Txt(text, Ty.caption.copy(fontSize = Ty.value.fontSize, lineHeight = Ty.label.lineHeight), color = ink)
    }
}

// ---------- sets ----------

@Composable
private fun ColumnScope.SetsContent(ui: EditorUi, edit: EditState, onDrag: (Boolean) -> Unit, close: () -> Unit) {
    SheetHeader("Sets", close)
    Column(Modifier.heightIn(max = 520.dp).verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(12.dp)) {
        SectionLabel("Ativos · em camadas sobre o preset")
        if (edit.active.isEmpty()) Txt("Nenhum set aplicado.", Ty.label, color = Palette.muted)
        for (a in edit.active.toList()) ActiveCard(ui, edit, a, onDrag)
        val saved = ui.sets.filter { s -> edit.active.none { it.set.id == s.id } }
        if (saved.isNotEmpty()) SectionLabel("Salvos", Modifier.padding(top = 4.dp))
        for (s in saved) Row(
            Modifier.fillMaxWidth().clip(RoundedCornerShape(18.dp)).border(1.dp, Palette.line, RoundedCornerShape(18.dp))
                .padding(horizontal = 14.dp, vertical = 12.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Column(Modifier.weight(1f)) {
                Txt(s.name, Ty.labelStrong)
                if (s.description.isNotEmpty()) Txt(s.description, Ty.caption, color = Palette.muted)
            }
            Chip("Aplicar", { edit.active.add(ActiveSet(s, 1f, true)) }, background = Palette.accentSoft, color = Palette.accentDeep)
        }
    }
    PrimaryButton("Criar set", { ui.panel = Panel.SetCreate }, Modifier.fillMaxWidth(), height = 52.dp)
}

@Composable
private fun ActiveCard(ui: EditorUi, edit: EditState, a: ActiveSet, onDrag: (Boolean) -> Unit) {
    Column(
        Modifier.fillMaxWidth().clip(RoundedCornerShape(18.dp)).border(1.dp, Palette.line, RoundedCornerShape(18.dp))
            .background(if (a.enabled) Palette.surface else Palette.canvas)
            .padding(horizontal = 14.dp, vertical = 12.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Column(Modifier.weight(1f)) {
                Txt(a.set.name, Ty.labelStrong.copy(fontSize = Ty.body.fontSize))
                if (a.set.description.isNotEmpty()) Txt(a.set.description, Ty.caption, color = Palette.muted)
            }
            Toggle(a.enabled, { a.enabled = it }, "Ligar ou desligar ${a.set.name}")
            RoundIcon(Icons.more, "Mais opções", { ui.menuFor = if (ui.menuFor == a.set.id) null else a.set.id },
                background = Color.Transparent, tint = Palette.muted, size = 36.dp)
        }
        if (ui.menuFor == a.set.id) Row(Modifier.padding(top = 8.dp), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            Chip("Tirar desta edição", { edit.active.remove(a); ui.menuFor = null })
            Chip("Apagar set", {
                edit.active.remove(a)
                ui.store.deleteSet(a.set.id)
                ui.reload()
                ui.menuFor = null
            }, color = Palette.danger)
        }
        Row(Modifier.padding(top = 10.dp)) {
            Txt("Intensidade", Ty.caption, Modifier.weight(1f), color = Palette.muted)
            Txt("100 % = como foi salvo", Ty.caption, color = Palette.muted)
        }
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            ValueSlider(
                a.amount * 100f, 0f, 150f, { a.amount = (it / 5f).roundToInt() * 5f / 100f },
                Modifier.weight(1f), mark = 100f, bipolar = false,
                onStart = { onDrag(true) }, onEnd = { onDrag(false) }, description = "Intensidade de ${a.set.name}",
            )
            Txt(pct(a.amount), Ty.value, Modifier.width(48.dp), color = Palette.accent)
        }
        Txt(
            a.set.offsets.entries.joinToString(" · ") { (k, d) -> textOf(k).label + " " + signed(Specs[k], d * a.amount) },
            Ty.caption.copy(lineHeight = Ty.label.lineHeight), color = Palette.inkSoft,
        )
    }
}

// ---------- text fields ----------

@Composable
fun Field(label: String, value: String, onChange: (String) -> Unit, minHeight: Dp = 48.dp, singleLine: Boolean = true, error: String? = null, hint: String? = null) {
    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Txt(label, Ty.labelStrong.copy(fontSize = Ty.value.fontSize))
        BasicTextField(
            value, onChange,
            textStyle = Ty.label.copy(fontSize = Ty.body.fontSize, fontWeight = Ty.label.fontWeight, lineHeight = Ty.body.lineHeight),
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
        (error ?: hint)?.let { Txt(it, Ty.caption, color = if (error != null) Palette.danger else Palette.muted) }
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
        Segmented(listOf("Das mudanças da foto", "Do zero"), source, { source = it })
        if (source == 0) {
            if (changes.isEmpty()) Txt("Esta foto ainda não tem mudanças em relação ao preset.", Ty.label, color = Palette.muted)
            else Column {
                Row {
                    Txt("Mudanças desta foto", Ty.labelStrong.copy(fontSize = Ty.value.fontSize), Modifier.weight(1f))
                    Txt("${offsets.size} de ${changes.size} escolhidas", Ty.caption, color = Palette.muted)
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
                            Txt(from, Ty.caption, color = Palette.muted)
                        }
                        Txt(signed(Specs[k], d), Ty.value, color = Palette.accent)
                    }
                    Divider()
                }
            }
        } else {
            Txt("Mova cada controle o quanto o set deve subir ou descer. Fica guardado o deslocamento, não o valor final.",
                Ty.label.copy(fontWeight = Ty.body.fontWeight), color = Palette.inkSoft)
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
        Txt("O set guarda quanto cada controle muda em relação ao preset, por isso funciona em qualquer foto e com qualquer preset.",
            Ty.caption, color = Palette.muted)
    }
}

// ---------- presets ----------

@Composable
private fun ColumnScope.PresetsContent(ui: EditorUi, edit: EditState, close: () -> Unit) {
    SheetHeader("Presets", close)
    val active = edit.active.count { it.enabled }
    val manual = edit.manual.count { abs(it.value) > 1e-6f }
    Row(
        Modifier.fillMaxWidth().height(52.dp).clip(RoundedCornerShape(16.dp)).background(Color(0xFFF8F6FF))
            .border(1.5.dp, Palette.accentMid, RoundedCornerShape(16.dp))
            .tap { ui.target = null; ui.panel = Panel.SavePreset },
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(8.dp, Alignment.CenterHorizontally),
    ) {
        Icon(Icons.save, Palette.accentDeep, size = 18.dp)
        Txt("Salvar o estado atual como preset", Ty.labelStrong, color = Palette.accentDeep)
    }
    Txt("Preset, $active ${if (active == 1) "set" else "sets"} e $manual ${if (manual == 1) "ajuste manual" else "ajustes manuais"} viram valores fixos no novo preset.",
        Ty.caption, Modifier.offset(y = (-4).dp), color = Palette.muted)
    Column(Modifier.heightIn(max = 380.dp).verticalScroll(rememberScrollState())) {
        val (factory, own) = ui.presets.partition { it.factory }
        SectionLabel("De fábrica", Modifier.padding(vertical = 6.dp))
        for (p in factory) PresetRow(ui, edit, p)
        SectionLabel("Seus", Modifier.padding(top = 14.dp, bottom = 6.dp))
        if (own.isEmpty()) Txt("Nenhum preset salvo ainda.", Ty.label, color = Palette.muted)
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
                    Txt(p.name, Ty.labelStrong.copy(fontSize = Ty.body.fontSize), maxLines = 1)
                    Txt(
                        if (current) (if (edit.hasManual) "Em uso · com mudanças não salvas" else "Em uso")
                        else if (p.factory) "De fábrica" else "Salvo por você",
                        Ty.caption, color = Palette.muted,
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
        Txt("Trocar para ${p.name}?", Ty.title.copy(fontSize = Ty.heading.fontSize * 20 / 17))
        Txt("Você tem $n ${if (n == 1) "ajuste manual" else "ajustes manuais"} que não estão salvos em nenhum preset. Eles se perdem na troca.",
            Ty.label.copy(fontWeight = Ty.body.fontWeight, lineHeight = Ty.body.lineHeight), color = Palette.inkSoft)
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
        Txt("Apagar ${p.name}?", Ty.title.copy(fontSize = Ty.heading.fontSize * 20 / 17))
        Txt("O arquivo do preset é apagado do celular. Não dá para desfazer.",
            Ty.label.copy(fontWeight = Ty.body.fontWeight, lineHeight = Ty.body.lineHeight), color = Palette.inkSoft)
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
            Txt("O que entra no preset", Ty.labelStrong.copy(fontSize = Ty.value.fontSize))
            Line(Palette.ink, "Base", edit.preset.name)
            for (a in active) Line(Palette.accentMid, a.set.name, "set · ${pct(a.amount)}")
            Line(Palette.accent, "Ajustes manuais", "$manual ${if (manual == 1) "controle" else "controles"}")
        }
        Box(Modifier.fillMaxWidth().clip(RoundedCornerShape(16.dp)).background(Palette.canvas).padding(16.dp)) {
            Txt(
                if (then != null) "Tudo vira valor fixo no novo preset. Depois, a edição troca para ${then.name}, com os sets ainda ligados."
                else "Tudo vira valor fixo no novo preset. Depois de salvar, ele passa a ser o preset em uso e os sets são desligados, porque o efeito deles já está dentro do preset. Eles continuam salvos para outras fotos.",
                Ty.label.copy(fontWeight = Ty.body.fontWeight, lineHeight = Ty.body.lineHeight), color = Palette.inkSoft,
            )
        }
    }
}
