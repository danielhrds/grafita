package io.github.danielhrds.inspo.ui

import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.Font
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.TextUnit
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.em
import androidx.compose.ui.unit.sp
import io.github.danielhrds.inspo.R

object Palette {
    val accent = Color(0xFF5B34D6)
    val accentDeep = Color(0xFF4523B0)
    val accentSoft = Color(0xFFEEE9FF)
    val accentMid = Color(0xFFA58BF5)
    val ink = Color(0xFF16141F)
    val inkSoft = Color(0xFF3E3B4A)
    val muted = Color(0xFF6B6878)
    val faint = Color(0xFF8C899A)
    val canvas = Color(0xFFF4F3F8)
    val surface = Color(0xFFFFFFFF)
    val line = Color(0xFFECEAF2)
    val track = Color(0xFFE8E6EF)
    val handle = Color(0xFFE3E1EA)
    val warnBg = Color(0xFFFFF1E0)
    val warnInk = Color(0xFF8A4B00)
    val danger = Color(0xFFB42318)
    val scrim = Color(0x7316141F)
}

val Inter = FontFamily(
    Font(R.font.inter_regular, FontWeight.Normal),
    Font(R.font.inter_medium, FontWeight.Medium),
    Font(R.font.inter_semibold, FontWeight.SemiBold),
    Font(R.font.inter_bold, FontWeight.Bold),
)

/**
 * Text roles. Every text in the app uses one of these as is:
 * - section: names a group or a form field, sentence case, above its content;
 * - helper: explains the element right above it (a field, slider, button or list);
 * - body: a paragraph that is the content itself (a control's description, a dialog's question).
 */
class Type(
    val display: TextStyle,
    val title: TextStyle,
    val heading: TextStyle,
    val body: TextStyle,
    val label: TextStyle,
    val labelStrong: TextStyle,
    val section: TextStyle,
    val helper: TextStyle,
    val value: TextStyle,
    val tag: TextStyle,
)

private fun style(size: Int, weight: FontWeight, line: TextUnit = TextUnit.Unspecified, track: Double = 0.0) =
    TextStyle(
        fontFamily = Inter, fontSize = size.sp, fontWeight = weight, lineHeight = line,
        letterSpacing = track.em, color = Palette.ink,
    )

val InspoType = Type(
    display = style(30, FontWeight.Bold, 34.sp, -0.027),
    title = style(22, FontWeight.Bold, 28.sp, -0.018),
    heading = style(17, FontWeight.SemiBold, 22.sp),
    body = style(14, FontWeight.Normal, 20.sp).copy(color = Palette.inkSoft),
    label = style(14, FontWeight.Medium, 18.sp),
    labelStrong = style(14, FontWeight.SemiBold, 18.sp),
    section = style(13, FontWeight.SemiBold, 18.sp).copy(color = Palette.muted),
    helper = style(13, FontWeight.Normal, 18.sp).copy(color = Palette.muted),
    value = style(13, FontWeight.SemiBold, 18.sp).copy(fontFeatureSettings = "tnum"),
    tag = style(12, FontWeight.SemiBold, 16.sp),
)

object Space {
    val xs = 4.dp
    val s = 8.dp
    val m = 12.dp
    val l = 16.dp
    val xl = 20.dp
}

val Ty get() = InspoType

val LocalType = staticCompositionLocalOf { InspoType }

@Composable
fun InspoTheme(content: @Composable () -> Unit) {
    CompositionLocalProvider(LocalType provides InspoType, content = content)
}
