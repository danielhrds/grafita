package io.github.danielhrds.grafita.ui

import io.github.danielhrds.grafita.ExportFormat
import io.github.danielhrds.grafita.ExportPrefs
import io.github.danielhrds.grafita.LookStore
import io.github.danielhrds.grafita.RenderSettings
import android.Manifest
import android.content.ContentUris
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.net.Uri
import android.os.Build
import android.provider.MediaStore
import android.util.LruCache
import android.util.Size
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBars
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.GridItemSpan
import androidx.compose.foundation.lazy.grid.LazyGridState
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.shadow
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

class Photo(val uri: Uri, val name: String, val taken: Long)

private val PT = Locale.forLanguageTag("pt-BR")

private fun query(context: Context, selection: String, args: Array<String>): List<Photo> {
    val cols = arrayOf(
        MediaStore.Images.Media._ID, MediaStore.Images.Media.DISPLAY_NAME,
        MediaStore.Images.Media.DATE_TAKEN, MediaStore.Images.Media.DATE_MODIFIED,
    )
    val out = mutableListOf<Photo>()
    context.contentResolver.query(
        MediaStore.Images.Media.EXTERNAL_CONTENT_URI, cols, selection, args,
        null,
    )?.use { c ->
        while (c.moveToNext()) {
            val id = c.getLong(0)
            val taken = c.getLong(2).takeIf { it > 0 } ?: (c.getLong(3) * 1000)
            out += Photo(ContentUris.withAppendedId(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, id),
                c.getString(1) ?: "", taken)
        }
    }
    // Newest first by when the photo was taken, which is also how the list is grouped into days.
    // Without that date, the file's modification time stands in: the date a file was added
    // changes whenever it is copied or moved.
    return out.sortedByDescending { it.taken }
}

fun dngs(context: Context) = query(
    context, "${MediaStore.Images.Media.MIME_TYPE} IN (?, ?)", arrayOf("image/x-adobe-dng", "image/dng"),
)

fun exports(context: Context) = query(
    context, "${MediaStore.Images.Media.RELATIVE_PATH} LIKE ?", arrayOf("Pictures/grafita%"),
)

private val thumbs = LruCache<Uri, Bitmap>(120)

@Composable
private fun Thumb(photo: Photo, modifier: Modifier) {
    val context = LocalContext.current
    val bmp by produceState(thumbs.get(photo.uri), photo.uri) {
        if (value == null) value = withContext(Dispatchers.IO) {
            runCatching { context.contentResolver.loadThumbnail(photo.uri, Size(360, 480), null) }
                .getOrNull()?.also { thumbs.put(photo.uri, it) }
        }
    }
    Box(modifier.clip(RoundedCornerShape(14.dp)).background(Palette.line)) {
        bmp?.let { Image(it.asImageBitmap(), photo.name, Modifier.fillMaxSize(), contentScale = ContentScale.Crop) }
    }
}

private fun hasAccess(context: Context): Boolean {
    val perms = if (Build.VERSION.SDK_INT >= 34) listOf(
        Manifest.permission.READ_MEDIA_IMAGES, Manifest.permission.READ_MEDIA_VISUAL_USER_SELECTED,
    ) else if (Build.VERSION.SDK_INT >= 33) listOf(Manifest.permission.READ_MEDIA_IMAGES)
    else listOf(Manifest.permission.READ_EXTERNAL_STORAGE)
    return perms.any { context.checkSelfPermission(it) == PackageManager.PERMISSION_GRANTED }
}

/** What the gallery keeps while the editor is open: the tab, the photo lists and where the grid was scrolled to. */
class GalleryState {
    val grid = LazyGridState()
    var tab by mutableIntStateOf(0)
    var raws by mutableStateOf(emptyList<Photo>())
    var outs by mutableStateOf(emptyList<Photo>())
}

@Composable
fun Gallery(
    state: GalleryState,
    store: LookStore,
    onOpen: (Uri) -> Unit,
    onReedit: (Uri, RenderSettings) -> Unit,
    refresh: Int,
) {
    val context = LocalContext.current
    var tab by state::tab
    var viewing by remember { mutableStateOf<Photo?>(null) }
    var options by remember { mutableStateOf(false) }
    var access by remember { mutableStateOf(hasAccess(context)) }
    var asked by remember { mutableIntStateOf(0) }
    val ask = rememberLauncherForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) {
        access = hasAccess(context)
        asked++
    }
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { it?.let(onOpen) }
    // the lists from last time are shown while they reload, so the grid keeps its scroll
    LaunchedEffect(access, asked, refresh) {
        state.raws = if (access) withContext(Dispatchers.IO) { dngs(context) } else emptyList()
    }
    LaunchedEffect(refresh) { state.outs = withContext(Dispatchers.IO) { exports(context) } }
    val raws = state.raws
    val outs = state.outs
    val edited = remember(outs) { outs.map { it.name.substringBeforeLast('.').removeSuffix("-grafita") }.toSet() }
    val shown = if (tab == 0) raws else outs
    val day = SimpleDateFormat("d 'de' MMMM", PT)
    val groups = remember(shown) { shown.groupBy { day.format(Date(it.taken)) } }

    Box(Modifier.fillMaxSize().background(Palette.surface)) {
        LazyVerticalGrid(
            GridCells.Fixed(3),
            Modifier.fillMaxSize().windowInsetsPadding(WindowInsets.safeDrawing),
            state = state.grid,
            contentPadding = PaddingValues(start = 20.dp, end = 20.dp, bottom = 110.dp),
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            item(span = { GridItemSpan(3) }) {
                Column(Modifier.padding(top = 20.dp, bottom = 6.dp), verticalArrangement = Arrangement.spacedBy(14.dp)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Txt("grafita", Ty.display, Modifier.weight(1f))
                        RoundIcon(Icons.options, "Opções", { options = true }, background = Palette.canvas)
                        Spacer(Modifier.width(8.dp))
                        val theme = LocalThemePrefs.current
                        // the first tap leaves "follow the phone" for the opposite of what is shown
                        RoundIcon(
                            if (Palette.dark) Icons.sun else Icons.moon,
                            if (Palette.dark) "Usar o tema claro" else "Usar o tema escuro",
                            { theme.set(if (Palette.dark) ThemeMode.Light else ThemeMode.Dark) },
                            background = Palette.canvas,
                        )
                    }
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        listOf("DNGs", "Exportadas").forEachIndexed { i, l ->
                            Chip(l, { tab = i },
                                background = if (tab == i) Palette.ink else Palette.canvas,
                                color = if (tab == i) Palette.onInk else Palette.ink)
                        }
                    }
                }
            }
            if (tab == 0 && !access) item(span = { GridItemSpan(3) }) {
                Column(
                    Modifier.padding(top = 24.dp).clip(RoundedCornerShape(20.dp)).background(Palette.canvas).padding(20.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp),
                ) {
                    Txt("Ver seus DNGs aqui", Ty.heading)
                    Txt("O grafita lista as fotos RAW do Expert RAW e do modo Pro. Para isso, precisa de acesso às fotos do celular.",
                        Ty.body)
                    PrimaryButton("Permitir acesso às fotos", {
                        ask.launch(
                            if (Build.VERSION.SDK_INT >= 34) arrayOf(Manifest.permission.READ_MEDIA_IMAGES, Manifest.permission.READ_MEDIA_VISUAL_USER_SELECTED)
                            else if (Build.VERSION.SDK_INT >= 33) arrayOf(Manifest.permission.READ_MEDIA_IMAGES)
                            else arrayOf(Manifest.permission.READ_EXTERNAL_STORAGE),
                        )
                    })
                }
            }
            if (shown.isEmpty() && (tab == 1 || access)) item(span = { GridItemSpan(3) }) {
                Txt(if (tab == 0) "Nenhum DNG encontrado." else "Nada exportado ainda.", Ty.helper,
                    Modifier.padding(top = 24.dp))
            }
            for ((label, photos) in groups) {
                item(span = { GridItemSpan(3) }) {
                    SectionLabel(label, Modifier.padding(top = 14.dp, bottom = 4.dp))
                }
                items(photos, key = { it.uri.toString() }) { p ->
                    Box(Modifier.aspectRatio(3f / 4f).tap {
                        if (tab == 0) onOpen(p.uri) else viewing = p
                    }) {
                        Thumb(p, Modifier.fillMaxSize())
                        if (tab == 0 && p.name.substringBeforeLast('.') in edited) {
                            Tag("exportada", Palette.accent, Color.White, Modifier.align(Alignment.BottomStart).padding(6.dp))
                        }
                    }
                }
            }
        }
        Row(
            Modifier.align(Alignment.BottomEnd).windowInsetsPadding(WindowInsets.navigationBars)
                .padding(20.dp).height(56.dp)
                .shadow(16.dp, RoundedCornerShape(28.dp), ambientColor = Palette.accent, spotColor = Palette.accent)
                .clip(RoundedCornerShape(28.dp)).background(Palette.accent)
                .tap { picker.launch(arrayOf("image/x-adobe-dng", "image/dng", "image/*")) }
                .padding(horizontal = 22.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Icon(Icons.plus, Color.White)
            Txt("Abrir DNG", Ty.labelStrong, color = Color.White)
        }
        Sheet(options, { options = false }) {
            SheetHeader("Opções", { options = false })
            ExportOptions()
        }
        viewing?.let {
            Viewer(
                it, store,
                source = { name -> raws.firstOrNull { p -> p.name.substringBeforeLast('.') == name }?.uri },
                onReedit = { uri, settings -> viewing = null; onReedit(uri, settings) },
            ) { viewing = null }
        }
    }
}

@Composable
private fun ExportOptions() {
    val context = LocalContext.current
    val prefs = remember { ExportPrefs(context) }
    Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
        SectionLabel("Formato da exportação")
        Segmented(listOf("JPEG", "PNG"), prefs.format.ordinal, { prefs.set(ExportFormat.entries[it]) })
        Txt(
            when (prefs.format) {
                ExportFormat.Jpeg -> "Cerca de 5 MB por foto de 24 MP. É o formato para compartilhar: redes e apps de mensagem aceitam e recomprimem."
                ExportFormat.Png -> "Cada pixel como foi revelado, sem compressão com perda. Cerca de 20 MB por foto de 24 MP; para guardar, não para compartilhar."
            },
            Ty.helper, color = Palette.muted,
        )
    }
}
