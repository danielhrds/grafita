package io.github.danielhrds.grafita.ui

import androidx.activity.compose.BackHandler
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInVertically
import androidx.compose.animation.slideOutVertically
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.awaitHorizontalTouchSlopOrCancellation
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.horizontalDrag
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxScope
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBars
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.BasicText
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ColorFilter
import androidx.compose.ui.graphics.SolidColor
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.graphics.vector.addPathNodes
import androidx.compose.ui.graphics.vector.rememberVectorPainter
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp

// ---------- text ----------

@Composable
fun Txt(
    text: String,
    style: TextStyle,
    modifier: Modifier = Modifier,
    color: Color = Color.Unspecified,
    maxLines: Int = Int.MAX_VALUE,
    align: TextAlign? = null,
) {
    BasicText(
        text, modifier,
        style = style.merge(TextStyle(color = color, textAlign = align ?: TextAlign.Unspecified)),
        maxLines = maxLines, overflow = TextOverflow.Ellipsis,
    )
}

// ---------- icons (24 x 24 stroke paths) ----------

object Icons {
    private fun icon(name: String, vararg paths: String, filled: Boolean = false, width: Float = 2f) =
        ImageVector.Builder(name, 24.dp, 24.dp, 24f, 24f).apply {
            for (p in paths) addPath(
                addPathNodes(p),
                fill = if (filled) SolidColor(Color.Black) else null,
                stroke = if (filled) null else SolidColor(Color.Black),
                strokeLineWidth = width, strokeLineCap = StrokeCap.Round, strokeLineJoin = StrokeJoin.Round,
            )
        }.build()

    val back = icon("back", "M15 18l-6-6 6-6")
    val next = icon("next", "M9 6l6 6-6 6")
    val close = icon("close", "M6 6l12 12M18 6L6 18")
    val plus = icon("plus", "M12 5v14M5 12h14")
    val down = icon("down", "M6 9l6 6 6-6")
    val up = icon("up", "M18 15l-6-6-6 6")
    val info = icon("info", "M12 3a9 9 0 1 0 0 18a9 9 0 1 0 0-18", "M12 11v5M12 8h0.01")
    val layers = icon("layers", "M12 3l9 5-9 5-9-5 9-5z", "M3 13l9 5 9-5")
    val arrowUp = icon("arrowUp", "M12 19V5M5 12l7-7 7 7", width = 2.4f)
    val arrowDown = icon("arrowDown", "M12 5v14M5 12l7 7 7-7", width = 2.4f)
    val compare = icon("compare", "M5 4h14a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2z", "M12 4v16")
    val more = icon("more", "M12 3.2a1.8 1.8 0 1 0 0 3.6a1.8 1.8 0 1 0 0-3.6zM12 10.2a1.8 1.8 0 1 0 0 3.6a1.8 1.8 0 1 0 0-3.6zM12 17.2a1.8 1.8 0 1 0 0 3.6a1.8 1.8 0 1 0 0-3.6z", filled = true)
    val lock = icon("lock", "M7 11h10a2 2 0 0 1 2 2v6a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2v-6a2 2 0 0 1 2-2z", "M8 11V7a4 4 0 0 1 8 0v4")
    val warn = icon("warn", "M12 9v4M12 17h0.01", "M10.3 3.9L1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z")
    val save = icon("save", "M5 3h11l3 3v15H5z", "M8 3v6h8V3M8 21v-7h8v7")
    val check = icon("check", "M5 12l5 5 9-10")
    val crop = icon("crop", "M6 2v14a2 2 0 0 0 2 2h14", "M18 22V8a2 2 0 0 0-2-2H2")
    val reset = icon("reset", "M3.5 12a8.5 8.5 0 1 0 2.5-6L3.5 8.5", "M3.5 3.5v5h5")
    val sun = icon("sun", "M12 8a4 4 0 1 0 0 8a4 4 0 1 0 0-8z", "M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4")
    val moon = icon("moon", "M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5z")
    val options = icon("options", "M4 7h9M17 7h3M4 17h3M11 17h9", "M15 5a2 2 0 1 0 0 4a2 2 0 1 0 0-4zM9 15a2 2 0 1 0 0 4a2 2 0 1 0 0-4z")
    val external = icon("external", "M14 4h6v6M20 4l-9 9", "M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5")
}

@Composable
fun Icon(icon: ImageVector, tint: Color, modifier: Modifier = Modifier, size: Dp = 20.dp) {
    Image(rememberVectorPainter(icon), null, modifier.size(size), colorFilter = ColorFilter.tint(tint))
}

// ---------- buttons ----------

@Composable
fun Modifier.tap(label: String? = null, role: Role = Role.Button, onClick: () -> Unit): Modifier =
    this.clickable(role = role, onClickLabel = label, onClick = onClick)

@Composable
fun RoundIcon(
    icon: ImageVector,
    description: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    background: Color = Palette.surface,
    tint: Color = Palette.ink,
    size: Dp = 44.dp,
) {
    Box(
        modifier.size(size).clip(CircleShape).background(background)
            .semantics { contentDescription = description }.tap(onClick = onClick),
        contentAlignment = Alignment.Center,
    ) { Icon(icon, tint, size = 20.dp) }
}

@Composable
fun PrimaryButton(text: String, onClick: () -> Unit, modifier: Modifier = Modifier, enabled: Boolean = true, height: Dp = 44.dp) {
    Box(
        modifier.height(height).clip(RoundedCornerShape(height / 2))
            .background(if (enabled) Palette.accent else Palette.accentMid)
            .clickable(enabled = enabled, role = Role.Button, onClick = onClick)
            .padding(horizontal = 18.dp),
        contentAlignment = Alignment.Center,
    ) { Txt(text, Ty.labelStrong, color = Color.White, maxLines = 1) }
}

@Composable
fun GhostButton(text: String, onClick: () -> Unit, modifier: Modifier = Modifier, color: Color = Palette.ink, height: Dp = 44.dp) {
    Box(
        modifier.height(height).clip(RoundedCornerShape(height / 2)).background(Palette.canvas)
            .tap(onClick = onClick).padding(horizontal = 16.dp),
        contentAlignment = Alignment.Center,
    ) { Txt(text, Ty.labelStrong, color = color, maxLines = 1) }
}

/** All chips share height and corner: 36 dp, fully round, no border. */
@Composable
fun Chip(
    text: String,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    background: Color = Palette.canvas,
    color: Color = Palette.ink,
    leading: (@Composable () -> Unit)? = null,
    trailing: (@Composable () -> Unit)? = null,
) {
    Row(
        modifier.height(36.dp).clip(RoundedCornerShape(18.dp)).background(background)
            .tap(onClick = onClick).padding(horizontal = 12.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        leading?.invoke()
        Txt(text, Ty.labelStrong,
            color = color, maxLines = 1, modifier = Modifier.weight(1f, fill = false))
        trailing?.invoke()
    }
}

/** Segmented control: outer corner = inner corner + padding, so the corners stay concentric. */
@Composable
fun Segmented(
    options: List<String>,
    selected: Int,
    onSelect: (Int) -> Unit,
    modifier: Modifier = Modifier,
    height: Dp = 44.dp,
) {
    val pad = 4.dp
    val inner = (height - pad * 2) / 2.5f
    Row(
        modifier.height(height).clip(RoundedCornerShape(inner + pad)).background(Palette.canvas).padding(pad),
        horizontalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        options.forEachIndexed { i, label ->
            val on = i == selected
            Box(
                Modifier.weight(1f).height(height - pad * 2)
                    .then(if (on) Modifier.shadow(1.dp, RoundedCornerShape(inner)) else Modifier)
                    .clip(RoundedCornerShape(inner))
                    .background(if (on) Palette.surface else Color.Transparent)
                    .clickable(role = Role.Tab) { onSelect(i) },
                contentAlignment = Alignment.Center,
            ) { Txt(label, Ty.labelStrong, color = if (on) Palette.accent else Palette.muted, maxLines = 1) }
        }
    }
}

@Composable
fun Toggle(checked: Boolean, onChange: (Boolean) -> Unit, description: String) {
    Box(
        Modifier.width(48.dp).height(28.dp).clip(RoundedCornerShape(14.dp))
            .background(if (checked) Palette.accent else Palette.handle)
            .semantics { contentDescription = description }
            .clickable(role = Role.Switch) { onChange(!checked) }
            .padding(3.dp),
        contentAlignment = if (checked) Alignment.CenterEnd else Alignment.CenterStart,
    ) { Box(Modifier.size(22.dp).clip(CircleShape).background(Palette.surface)) }
}

@Composable
fun Tag(text: String, background: Color, color: Color, modifier: Modifier = Modifier) {
    Box(modifier.clip(RoundedCornerShape(50)).background(background).padding(horizontal = 8.dp, vertical = 3.dp)) {
        Txt(text, Ty.tag,
            color = color, maxLines = 1)
    }
}

// ---------- slider ----------

/**
 * A slider drawn by hand: fill from zero (or the centre, for ranges around zero), a tick at the
 * preset's value, and a round thumb. `onStart`/`onEnd` bracket a drag so the caller can show
 * the fast preview meanwhile.
 */
@Composable
fun ValueSlider(
    value: Float,
    min: Float,
    max: Float,
    onChange: (Float) -> Unit,
    modifier: Modifier = Modifier,
    mark: Float? = null,
    bipolar: Boolean = min < 0f && max > 0f,
    onStart: () -> Unit = {},
    onEnd: () -> Unit = {},
    description: String = "",
    thin: Boolean = false,
) {
    val change by rememberUpdatedState(onChange)
    val start by rememberUpdatedState(onStart)
    val end by rememberUpdatedState(onEnd)
    val thumbR = if (thin) 9.dp else 11.dp
    fun at(x: Float, w: Float, pad: Float) = min + ((x - pad) / (w - 2 * pad)).coerceIn(0f, 1f) * (max - min)
    Canvas(
        modifier.fillMaxWidth().height(if (thin) 26.dp else 30.dp)
            .semantics { contentDescription = description }
            .pointerInput(min, max) {
                val pad = thumbR.toPx()
                fun at(x: Float) = at(x, size.width.toFloat(), pad)
                awaitEachGesture {
                    val down = awaitFirstDown(requireUnconsumed = false)
                    val drag = awaitHorizontalTouchSlopOrCancellation(down.id) { c, _ -> c.consume() }
                    if (drag != null) {
                        start()
                        change(at(drag.position.x))
                        horizontalDrag(drag.id) { c -> change(at(c.position.x)); c.consume() }
                        end()
                    } else {
                        val up = currentEvent.changes.firstOrNull { it.id == down.id }
                        if (up != null && !up.pressed && !up.isConsumed) {
                            start(); change(at(up.position.x)); end()
                        }
                    }
                }
            },
    ) {
        val pad = thumbR.toPx()
        val w = size.width - 2 * pad
        val cy = size.height / 2
        val th = if (thin) 3.dp.toPx() else 4.dp.toPx()
        fun x(v: Float) = pad + (v - min) / (max - min) * w
        drawRoundRect(Palette.track, Offset(pad, cy - th / 2), Size(w, th), CornerRadius(th / 2))
        val zero = if (bipolar) x(0f) else pad
        val xv = x(value.coerceIn(min, max))
        drawRect(Palette.accent, Offset(minOf(zero, xv), cy - th / 2), Size(kotlin.math.abs(xv - zero), th))
        mark?.let {
            val xm = x(it.coerceIn(min, max))
            drawRect(Palette.ink, Offset(xm - 1.dp.toPx(), cy - 5.dp.toPx()), Size(2.dp.toPx(), 10.dp.toPx()))
        }
        drawCircle(Palette.shadow, thumbR.toPx() + 1.5.dp.toPx(), Offset(xv, cy + 1.dp.toPx()))
        drawCircle(Palette.surface, thumbR.toPx(), Offset(xv, cy))
        drawCircle(Palette.accent, thumbR.toPx() - 1.dp.toPx(), Offset(xv, cy),
            style = androidx.compose.ui.graphics.drawscope.Stroke(2.dp.toPx()))
    }
}

// ---------- sheets ----------

/** A bottom sheet over a scrim; tapping the scrim or Back closes it. */
@Composable
fun BoxScope.Sheet(
    visible: Boolean,
    onDismiss: () -> Unit,
    modifier: Modifier = Modifier,
    content: @Composable ColumnScope.() -> Unit,
) {
    if (visible) BackHandler(onBack = onDismiss)
    AnimatedVisibility(visible, enter = fadeIn(), exit = fadeOut(), modifier = Modifier.matchParentSize()) {
        Box(
            Modifier.fillMaxSize().background(Palette.scrim).pointerInput(Unit) {
                detectTapGestures { onDismiss() }
            },
        )
    }
    AnimatedVisibility(
        visible, enter = slideInVertically { it }, exit = slideOutVertically { it },
        modifier = Modifier.align(Alignment.BottomCenter),
    ) {
        Column(
            modifier.fillMaxWidth()
                .clip(RoundedCornerShape(topStart = 28.dp, topEnd = 28.dp))
                .background(Palette.surface)
                .pointerInput(Unit) { detectTapGestures { } }
                .windowInsetsPadding(WindowInsets.navigationBars)
                .padding(start = 22.dp, end = 22.dp, top = 10.dp, bottom = 22.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp),
        ) {
            Handle()
            content()
        }
    }
}

@Composable
fun ColumnScope.Handle() {
    Box(Modifier.align(Alignment.CenterHorizontally).width(36.dp).height(4.dp).clip(RoundedCornerShape(2.dp)).background(Palette.handle))
}

@Composable
fun SheetHeader(title: String, onClose: () -> Unit, value: String? = null) {
    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
        Row(Modifier.weight(1f), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Txt(title, Ty.title, maxLines = 1)
            value?.let { Txt(it, Ty.title, color = Palette.accent, maxLines = 1) }
        }
        RoundIcon(Icons.close, "Fechar", onClose, background = Palette.canvas)
    }
}

@Composable
fun SectionLabel(text: String, modifier: Modifier = Modifier) =
    Txt(text, Ty.section, modifier)

@Composable
fun Divider() = Box(Modifier.fillMaxWidth().height(1.dp).background(Palette.line))

@Composable
fun Dot(color: Color, size: Dp = 8.dp) = Box(Modifier.size(size).clip(CircleShape).background(color))

