package io.github.danielhrds.grafita.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.border
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.drag
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp

/**
 * A colour as one point: across, blue to amber; up and down, magenta to green. Both values
 * run from -1 to 1; dragging moves both at once.
 * `base` is where the point rests without manual changes.
 */
@Composable
fun LightPad(
    temperature: Float,
    tint: Float,
    base: Pair<Float, Float>,
    onChange: (Float, Float) -> Unit,
    onStart: () -> Unit,
    onEnd: () -> Unit,
    modifier: Modifier = Modifier,
    description: String = "Cor da luz",
) {
    val change by rememberUpdatedState(onChange)
    val start by rememberUpdatedState(onStart)
    val end by rememberUpdatedState(onEnd)
    val shape = RoundedCornerShape(14.dp)
    val inset = 12.dp
    Box(
        modifier.fillMaxWidth().height(112.dp).clip(shape).border(1.dp, Palette.line, shape)
            .semantics { contentDescription = "$description: arraste para mudar calor e tom" },
    ) {
        Canvas(
            Modifier.fillMaxSize().pointerInput(Unit) {
                val pad = inset.toPx()
                fun at(p: Offset): Pair<Float, Float> {
                    val x = ((p.x - pad) / (size.width - 2 * pad)).coerceIn(0f, 1f) * 2 - 1
                    val y = 1 - ((p.y - pad) / (size.height - 2 * pad)).coerceIn(0f, 1f) * 2
                    return x to y
                }
                awaitEachGesture {
                    val down = awaitFirstDown()
                    down.consume()
                    start()
                    at(down.position).let { (x, y) -> change(x, y) }
                    drag(down.id) { c -> c.consume(); at(c.position).let { (x, y) -> change(x, y) } }
                    end()
                }
            },
        ) {
            val pad = inset.toPx()
            val w = size.width - 2 * pad
            val h = size.height - 2 * pad
            fun pos(x: Float, y: Float) = Offset(pad + (x.coerceIn(-1f, 1f) + 1) / 2 * w, pad + (1 - y.coerceIn(-1f, 1f)) / 2 * h)
            if (Palette.dark) {
                drawRect(Brush.horizontalGradient(listOf(Color(0xFF29405F), Color(0xFF2A2930), Color(0xFF5C4620))))
                drawRect(Brush.verticalGradient(listOf(Color(0x66A0488F), Color(0x00000000), Color(0x66447F3A))))
            } else {
                drawRect(Brush.horizontalGradient(listOf(Color(0xFFB9D3FF), Color(0xFFF7F6F2), Color(0xFFFFD99A))))
                drawRect(Brush.verticalGradient(listOf(Color(0x66F29AE0), Color(0x00FFFFFF), Color(0x6699D98A))))
            }
            val c = pos(0f, 0f)
            drawLine(Palette.shadow, Offset(c.x, 0f), Offset(c.x, size.height), 1.dp.toPx())
            drawLine(Palette.shadow, Offset(0f, c.y), Offset(size.width, c.y), 1.dp.toPx())
            val b = pos(base.first, base.second)
            drawCircle(Palette.ink, 4.dp.toPx(), b, style = Stroke(1.5.dp.toPx()))
            val p = pos(temperature, tint)
            drawCircle(Palette.shadow, 12.5.dp.toPx(), p + Offset(0f, 1.dp.toPx()))
            drawCircle(Palette.surface, 11.dp.toPx(), p)
            drawCircle(Palette.accent, 10.dp.toPx(), p, style = Stroke(2.dp.toPx()))
        }
        Txt("Magenta", Ty.helper, Modifier.align(Alignment.TopCenter).padding(top = 2.dp), color = Palette.muted)
        Txt("Verde", Ty.helper, Modifier.align(Alignment.BottomCenter).padding(bottom = 2.dp), color = Palette.muted)
        Txt("Azul", Ty.helper, Modifier.align(Alignment.CenterStart).padding(start = 6.dp), color = Palette.muted)
        Txt("Âmbar", Ty.helper, Modifier.align(Alignment.CenterEnd).padding(end = 6.dp), color = Palette.muted)
    }
}
