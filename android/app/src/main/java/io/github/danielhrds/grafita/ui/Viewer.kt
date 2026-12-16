package io.github.danielhrds.grafita.ui

import io.github.danielhrds.grafita.Exif
import io.github.danielhrds.grafita.LookStore
import io.github.danielhrds.grafita.RenderSettings
import android.content.ActivityNotFoundException
import android.content.Context
import android.content.Intent
import android.graphics.ImageDecoder
import android.net.Uri
import androidx.activity.compose.BackHandler
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlin.math.roundToInt

/** Long side the viewer decodes exports to: enough to zoom in, far less than a 200 MP file. */
private const val VIEW_LONG_SIDE = 3200

/** Opens a photo in the phone's gallery app, or lets the system ask when there is none. */
fun openInGallery(context: Context, uri: Uri) {
    val view = Intent(Intent.ACTION_VIEW).setDataAndType(uri, context.contentResolver.getType(uri) ?: "image/*").addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
    for (app in listOf("com.sec.android.gallery3d", "com.google.android.apps.photos")) {
        try {
            context.startActivity(Intent(view).setPackage(app))
            return
        } catch (_: ActivityNotFoundException) {
        }
    }
    context.startActivity(Intent.createChooser(view, null))
}

@Composable
fun Viewer(
    photo: Photo,
    store: LookStore,
    /** the DNG an export was made from, found by its name; null when it is not on the phone */
    source: (String) -> Uri?,
    onReedit: (Uri, RenderSettings) -> Unit,
    onClose: () -> Unit,
) {
    val context = LocalContext.current
    val zoom = remember(photo.uri) { ZoomState() }
    BackHandler { if (zoom.zoomed) zoom.reset() else onClose() }
    val bmp by produceState<android.graphics.Bitmap?>(null, photo.uri) {
        value = withContext(Dispatchers.IO) {
            runCatching {
                ImageDecoder.decodeBitmap(ImageDecoder.createSource(context.contentResolver, photo.uri)) { d, info, _ ->
                    val k = VIEW_LONG_SIDE.toFloat() / maxOf(info.size.width, info.size.height)
                    if (k < 1f) d.setTargetSize(
                        (info.size.width * k).roundToInt().coerceAtLeast(1), (info.size.height * k).roundToInt().coerceAtLeast(1),
                    )
                }
            }.getOrNull()
        }
    }
    val settings by produceState<RenderSettings?>(null, photo.uri) {
        value = withContext(Dispatchers.IO) {
            runCatching {
                context.contentResolver.openFileDescriptor(photo.uri, "r")!!.use { Exif.settings(it.fileDescriptor) }
            }.getOrNull()
        }
    }
    var saved by remember(photo.uri) { mutableStateOf<String?>(null) }
    Box(
        Modifier.fillMaxSize().background(Palette.surface).pointerInput(Unit) {
            detectTapGestures { if (zoom.zoomed) zoom.reset() }
        },
        contentAlignment = Alignment.Center,
    ) {
        val image = remember(bmp) { bmp?.asImageBitmap() }
        if (image != null) Image(image, photo.name, Modifier.fillMaxWidth().zoomable(zoom), contentScale = ContentScale.Fit)
        else Txt("Carregando…", Ty.label, color = Palette.muted)
        if (!zoom.zoomed) Row(
            Modifier.align(Alignment.TopCenter).fillMaxWidth().windowInsetsPadding(WindowInsets.safeDrawing)
                .padding(horizontal = 16.dp, vertical = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            RoundIcon(Icons.back, "Voltar", onClose, background = Palette.canvas)
            Txt(photo.name.substringBeforeLast('.'), Ty.labelStrong, Modifier.weight(1f), maxLines = 1)
            Row(
                Modifier.height(44.dp).clip(RoundedCornerShape(22.dp)).background(Palette.canvas)
                    .tap("Abrir na galeria do celular") { openInGallery(context, photo.uri) }.padding(horizontal = 16.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Icon(Icons.external, Palette.ink, size = 16.dp)
                Txt("Galeria", Ty.labelStrong)
            }
        }
        val s = settings
        if (s != null && !zoom.zoomed) Column(
            Modifier.align(Alignment.BottomCenter).fillMaxWidth().windowInsetsPadding(WindowInsets.safeDrawing)
                .padding(16.dp).clip(RoundedCornerShape(20.dp)).background(Palette.canvas).padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Txt("Ajustes desta foto", Ty.labelStrong)
            Txt(summary(s), Ty.helper, color = Palette.muted)
            val raw = remember(s) { s.source.takeIf { it.isNotEmpty() }?.let(source) }
            val done = saved
            if (done != null) Txt("Salvo como o preset \"$done\".", Ty.body)
            if (raw == null) Txt("O DNG desta foto não está no celular, então ela não pode ser editada de novo.", Ty.helper,
                color = Palette.muted)
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                if (done == null) GhostButton("Salvar como preset", {
                    val taken = store.presets().map { it.name }.toSet()
                    val base = s.source.ifEmpty { photo.name.substringBeforeLast('.') }
                    val name = generateSequence(1) { it + 1 }.map { if (it == 1) base else "$base $it" }.first { it !in taken }
                    store.savePreset(name, s.values)
                    saved = name
                }, Modifier.weight(1f).border(1.dp, Palette.line, RoundedCornerShape(22.dp)))
                if (raw != null) PrimaryButton("Editar de novo", { onReedit(raw, s) }, Modifier.weight(1f))
            }
        }
    }
}

/** Where the values of an export came from, in one line. */
private fun summary(s: RenderSettings): String {
    val sets = s.sets.count { it.third }
    val manual = s.manual.size
    return (listOf(
        "Preset ${s.preset}",
        "$sets ${if (sets == 1) "set" else "sets"}",
        "$manual ${if (manual == 1) "ajuste manual" else "ajustes manuais"}",
        "${s.values.size} controles gravados",
    ) + listOfNotNull(if (s.crop.isFull) null else "cortada")).joinToString(" · ")
}
