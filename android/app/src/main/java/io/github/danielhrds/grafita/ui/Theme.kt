package io.github.danielhrds.grafita.ui

import android.app.Activity
import android.content.Context
import android.content.ContextWrapper
import android.graphics.drawable.ColorDrawable
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.SideEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.Font
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.TextUnit
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.em
import androidx.compose.ui.unit.sp
import androidx.core.view.WindowCompat
import io.github.danielhrds.grafita.R

class Colors(
    val accent: Color,
    val accentDeep: Color,
    val accentSoft: Color,
    val accentMid: Color,
    val ink: Color,
    val inkSoft: Color,
    val muted: Color,
    val faint: Color,
    val canvas: Color,
    val surface: Color,
    val line: Color,
    val track: Color,
    val handle: Color,
    val warnBg: Color,
    val warnInk: Color,
    val danger: Color,
    val dangerBg: Color,
    val scrim: Color,
    /** text and icons on an ink background */
    val onInk: Color,
    /** a picked card or row */
    val picked: Color,
    /** a translucent chip over the photo */
    val glass: Color,
    val shadow: Color,
)

val LightColors = Colors(
    accent = Color(0xFF5B34D6),
    accentDeep = Color(0xFF4523B0),
    accentSoft = Color(0xFFEEE9FF),
    accentMid = Color(0xFFA58BF5),
    ink = Color(0xFF16141F),
    inkSoft = Color(0xFF3E3B4A),
    muted = Color(0xFF6B6878),
    faint = Color(0xFF8C899A),
    canvas = Color(0xFFF4F3F8),
    surface = Color(0xFFFFFFFF),
    line = Color(0xFFECEAF2),
    track = Color(0xFFE8E6EF),
    handle = Color(0xFFE3E1EA),
    warnBg = Color(0xFFFFF1E0),
    warnInk = Color(0xFF8A4B00),
    danger = Color(0xFFB42318),
    dangerBg = Color(0xFFFDECEA),
    scrim = Color(0x7316141F),
    onInk = Color(0xFFFFFFFF),
    picked = Color(0xFFF8F6FF),
    glass = Color(0xE0FFFFFF),
    shadow = Color(0x2216141F),
)

val DarkColors = Colors(
    accent = Color(0xFF7552EC),
    accentDeep = Color(0xFFC3B3FF),
    accentSoft = Color(0xFF2D2645),
    accentMid = Color(0xFF4E3F8F),
    ink = Color(0xFFF1EFF7),
    inkSoft = Color(0xFFD0CDDB),
    muted = Color(0xFF9E9BAC),
    faint = Color(0xFF7B7889),
    canvas = Color(0xFF24232C),
    surface = Color(0xFF16151B),
    line = Color(0xFF2C2B34),
    track = Color(0xFF3A3844),
    handle = Color(0xFF45434F),
    warnBg = Color(0xFF3B2A12),
    warnInk = Color(0xFFFFC37E),
    danger = Color(0xFFFF8070),
    dangerBg = Color(0xFF3C1F1B),
    scrim = Color(0x99000000),
    onInk = Color(0xFF16141F),
    picked = Color(0xFF221E33),
    glass = Color(0xE024232C),
    shadow = Color(0x66000000),
)

/** The app's colours. They follow [colors], so whatever reads them recomposes or redraws when the theme changes. */
object Palette {
    var colors by mutableStateOf(LightColors)
    val dark get() = colors === DarkColors
    val accent get() = colors.accent
    val accentDeep get() = colors.accentDeep
    val accentSoft get() = colors.accentSoft
    val accentMid get() = colors.accentMid
    val ink get() = colors.ink
    val inkSoft get() = colors.inkSoft
    val muted get() = colors.muted
    val faint get() = colors.faint
    val canvas get() = colors.canvas
    val surface get() = colors.surface
    val line get() = colors.line
    val track get() = colors.track
    val handle get() = colors.handle
    val warnBg get() = colors.warnBg
    val warnInk get() = colors.warnInk
    val danger get() = colors.danger
    val dangerBg get() = colors.dangerBg
    val scrim get() = colors.scrim
    val onInk get() = colors.onInk
    val picked get() = colors.picked
    val glass get() = colors.glass
    val shadow get() = colors.shadow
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

private fun style(c: Colors, size: Int, weight: FontWeight, line: TextUnit = TextUnit.Unspecified, track: Double = 0.0) =
    TextStyle(
        fontFamily = Inter, fontSize = size.sp, fontWeight = weight, lineHeight = line,
        letterSpacing = track.em, color = c.ink,
    )

private fun typeFor(c: Colors) = Type(
    display = style(c, 30, FontWeight.Bold, 34.sp, -0.027),
    title = style(c, 22, FontWeight.Bold, 28.sp, -0.018),
    heading = style(c, 17, FontWeight.SemiBold, 22.sp),
    body = style(c, 14, FontWeight.Normal, 20.sp).copy(color = c.inkSoft),
    label = style(c, 14, FontWeight.Medium, 18.sp),
    labelStrong = style(c, 14, FontWeight.SemiBold, 18.sp),
    section = style(c, 13, FontWeight.SemiBold, 18.sp).copy(color = c.muted),
    helper = style(c, 13, FontWeight.Normal, 18.sp).copy(color = c.muted),
    value = style(c, 13, FontWeight.SemiBold, 18.sp).copy(fontFeatureSettings = "tnum"),
    tag = style(c, 12, FontWeight.SemiBold, 16.sp),
)

private val LightType = typeFor(LightColors)
private val DarkType = typeFor(DarkColors)

object Space {
    val xs = 4.dp
    val s = 8.dp
    val m = 12.dp
    val l = 16.dp
    val xl = 20.dp
}

val Ty get() = if (Palette.dark) DarkType else LightType

/** Which theme the app uses; [System] follows the phone. */
enum class ThemeMode { System, Light, Dark }

class ThemePrefs(context: Context) {
    private val prefs = context.getSharedPreferences("settings", Context.MODE_PRIVATE)
    var mode by mutableStateOf(
        runCatching { ThemeMode.valueOf(prefs.getString("theme", null) ?: "") }.getOrDefault(ThemeMode.System)
    )
        private set

    fun set(m: ThemeMode) {
        mode = m
        prefs.edit().putString("theme", m.name).apply()
    }
}

val LocalThemePrefs = staticCompositionLocalOf<ThemePrefs> { error("no theme prefs") }

@Composable
fun GrafitaTheme(prefs: ThemePrefs, content: @Composable () -> Unit) {
    val dark = when (prefs.mode) {
        ThemeMode.System -> isSystemInDarkTheme()
        ThemeMode.Light -> false
        ThemeMode.Dark -> true
    }
    Palette.colors = if (dark) DarkColors else LightColors
    val view = LocalView.current
    SideEffect {
        val window = generateSequence(view.context) { (it as? ContextWrapper)?.baseContext }
            .filterIsInstance<Activity>().firstOrNull()?.window ?: return@SideEffect
        window.setBackgroundDrawable(ColorDrawable(Palette.surface.toArgb()))
        WindowCompat.getInsetsController(window, view).apply {
            isAppearanceLightStatusBars = !dark
            isAppearanceLightNavigationBars = !dark
        }
    }
    CompositionLocalProvider(LocalThemePrefs provides prefs, content = content)
}
