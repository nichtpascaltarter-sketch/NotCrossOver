package local.strata.tablet.ui

import android.Manifest
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import java.util.Locale
import local.strata.tablet.data.ModelFile
import local.strata.tablet.work.ModelRepository
import local.strata.tablet.work.ModelState
import local.strata.tablet.work.WorkService

/** The first start: the model has to be downloaded once. */
@Composable
fun SetupPane(repository: ModelRepository, state: ModelState, onMenu: (() -> Unit)?) {
    val context = LocalContext.current
    var askMetered by remember { mutableStateOf(false) }
    val notifications = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { allowed ->
        if (allowed && state.busy) WorkService.start(context)      // Android did not show the notification without the permission: once more
    }
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? -> uri?.let(repository::import) }

    fun download() {
        repository.download()
        // the notification shows the progress while another app is in front; the download works without it as well
        if (Build.VERSION.SDK_INT >= 33 && context.checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) {
            notifications.launch(Manifest.permission.POST_NOTIFICATIONS)
        }
    }

    Box(Modifier.fillMaxSize(), contentAlignment = Alignment.TopCenter) {
        if (onMenu != null) Box(Modifier.fillMaxWidth().padding(12.dp)) { SmallIconButton(Icons.Menu, "Chats", onClick = onMenu) }
        Column(Modifier.verticalScroll(rememberScrollState()).padding(24.dp).padding(top = 48.dp).widthIn(max = 640.dp).fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(18.dp)) {
            Text("One download, then everything runs on this tablet", style = MaterialTheme.typography.headlineMedium)
            Text(
                "Strata Tablet answers with a language model that lives on the storage of the tablet. After the download it needs no internet connection, and your chats never leave the device.",
                style = MaterialTheme.typography.bodyLarge, color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Surface(Modifier.fillMaxWidth(), shape = RoundedCornerShape(20.dp), color = MaterialTheme.colorScheme.surfaceContainer) {
                Column(Modifier.padding(20.dp), verticalArrangement = Arrangement.spacedBy(14.dp)) {
                    Text(ModelFile.TITLE, style = MaterialTheme.typography.titleLarge)
                    Text(
                        "${gb(ModelFile.SIZE)} GB from Hugging Face (strata-engine/Inkling-2-Mini-Strata), Apache License 2.0",
                        style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    when (state) {
                        is ModelState.Missing -> {
                            state.message?.let { Text(it, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.error) }
                            if (state.done > 0) Bar(state.done, "${gb(state.done)} of ${gb(ModelFile.SIZE)} GB are already here")
                            Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                                Button({ if (repository.metered()) askMetered = true else download() }) {
                                    Icon(Icons.Download, null, Modifier.size(20.dp))
                                    Text(if (state.done > 0) "Go on" else "Download", Modifier.padding(start = 8.dp))
                                }
                                OutlinedButton({ picker.launch(arrayOf("*/*")) }) {
                                    Icon(Icons.Folder, null, Modifier.size(20.dp))
                                    Text("I have the file", Modifier.padding(start = 8.dp))
                                }
                            }
                        }
                        is ModelState.Downloading -> {
                            Bar(state.done, if (state.waiting) "Waiting for the network…" else "${gb(state.done)} of ${gb(ModelFile.SIZE)} GB${speed(state)}")
                            OutlinedButton(repository::stop) { Text("Pause") }
                            Text("You can use other apps in the meantime.", style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                        is ModelState.Importing -> {
                            Bar(state.done, "Copying: ${gb(state.done)} of ${gb(ModelFile.SIZE)} GB")
                            OutlinedButton(repository::stop) { Text("Cancel") }
                        }
                        is ModelState.Checking -> Bar(state.done, "Checking that every byte is right…")
                        ModelState.Ready -> Unit
                    }
                }
            }
        }
    }
    if (askMetered) AlertDialog(
        onDismissRequest = { askMetered = false },
        title = { Text("Download over a limited connection?") },
        text = { Text("Android reports that this connection is metered, for example mobile data or a hotspot. The download needs ${gb(ModelFile.SIZE)} GB.") },
        confirmButton = { TextButton({ askMetered = false; download() }) { Text("Download anyway") } },
        dismissButton = { TextButton({ askMetered = false }) { Text("Cancel") } },
    )
}

@Composable
private fun Bar(done: Long, text: String) {
    Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        LinearProgressIndicator({ (done.toDouble() / ModelFile.SIZE).toFloat() }, Modifier.fillMaxWidth())
        Text(text, style = MaterialTheme.typography.bodyMedium)
    }
}

private fun speed(s: ModelState.Downloading): String {
    if (s.bytesPerSecond < 1000) return ""
    val seconds = (ModelFile.SIZE - s.done) / s.bytesPerSecond
    val left = when {
        seconds < 90 -> "about a minute left"
        seconds < 100 * 60 -> "about ${(seconds + 30) / 60} minutes left"
        else -> String.format(Locale.US, "about %.1f hours left", seconds / 3600.0)
    }
    return String.format(Locale.US, " · %.1f MB/s · %s", s.bytesPerSecond / 1e6, left)
}
