package local.strata.tablet.ui

import android.content.Intent
import android.net.Uri
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.WindowInsetsSides
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.only
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.SegmentedButton
import androidx.compose.material3.SegmentedButtonDefaults
import androidx.compose.material3.SingleChoiceSegmentedButtonRow
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderState
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import java.util.Locale
import kotlin.math.roundToInt
import local.strata.tablet.App
import local.strata.tablet.BuildConfig
import local.strata.tablet.data.ModelFile
import local.strata.tablet.data.Settings
import local.strata.tablet.engine.EngineStats
import local.strata.tablet.engine.Thinking
import local.strata.tablet.work.ModelState

@Composable
fun SettingsPane(app: App, settings: Settings, model: ModelState, stats: EngineStats?, answering: Boolean, onMenu: (() -> Unit)?, onBack: () -> Unit) {
    val context = LocalContext.current
    var ask by remember { mutableStateOf<Question?>(null) }
    var licences by rememberSaveable { mutableStateOf(false) }
    fun change(f: (Settings) -> Settings) = app.changeSettings(f)

    Column(Modifier.fillMaxSize(), horizontalAlignment = Alignment.CenterHorizontally) {
        Row(Modifier.fillMaxWidth().heightIn(min = 64.dp).padding(horizontal = 12.dp), verticalAlignment = Alignment.CenterVertically) {
            SmallIconButton(if (onMenu == null) Icons.Back else Icons.Menu, if (onMenu == null) "Back" else "Chats", onClick = onMenu ?: onBack)
            Text("Settings", Modifier.padding(horizontal = 8.dp), style = MaterialTheme.typography.titleMedium)
        }
        Column(
            Modifier.weight(1f).verticalScroll(rememberScrollState()).windowInsetsPadding(WindowInsets.safeDrawing.only(WindowInsetsSides.Bottom)).padding(horizontal = 24.dp).padding(bottom = 24.dp)
                .widthIn(max = 760.dp).fillMaxWidth(),
            verticalArrangement = Arrangement.spacedBy(16.dp),
        ) {
            Section("Answers") {
                Choice("Thinking", Thinking.entries, settings.thinking, { it.name }) { t -> change { it.copy(thinking = t) } }
                Hint(settings.thinking.explained + ". The model writes its thoughts first, at the same speed as the answer.")
                Steps("Variety", settings.temperature, 0f..1.5f, 14, { if (it < 0.05f) "always the most likely word" else String.format(Locale.US, "%.1f", it) }) { v -> change { it.copy(temperature = (v * 10).roundToInt() / 10f) } }
                Hint("1.0 is what the model was made for. Lower values give more predictable answers.")
                OutlinedTextField(
                    settings.instructions, { v -> change { it.copy(instructions = v.take(8000)) } }, Modifier.fillMaxWidth(),
                    label = { Text("Instructions for every chat") }, placeholder = { Text("For example: Answer in German and keep it short.") }, minLines = 2, maxLines = 8,
                )
            }
            Section("Memory and speed") {
                if (stats != null) {
                    Value("Model in RAM", "${ramGb(stats.hotBytes + stats.expertBytesInRam)} of ${ramGb(stats.hotBytes + stats.expertBytes)} GB")
                    Value("RAM of the tablet", "${ramGb(stats.ram)} GB, ${ramGb(stats.ramAvailable)} GB available")
                    if (stats.swap > 0) Value("Virtual memory", "${ramGb(stats.swap)} GB, ${ramGb(stats.swapFree)} GB free")
                }
                Hint(
                    "The more of the model is in RAM, the faster it answers; the rest is read from storage while it works. Leave Memory Boost (RAM Plus) on: Android can move other apps there and leave more RAM to " +
                        "the model. The model itself never goes there, because reading it from its own file is faster.",
                )
                Steps("RAM for the model", settings.cacheGb.toFloat(), 0f..9f, 8, { if (it < 0.5f) "automatic" else "up to ${it.roundToInt()} GB" }) { v -> change { it.copy(cacheGb = v.roundToInt()) } }
                Choice("Length of a chat", Settings.CONTEXTS, settings.context, { "${it / 1024}k" }, enabled = !answering) { n -> change { it.copy(context = n) } }
                Hint(
                    "The model can keep ${"%,d".format(Locale.US, settings.context)} tokens in mind, about ${"%,d".format(Locale.US, settings.context * 3 / 4 / 1000 * 1000)} English words. That takes up to " +
                        "${String.format(Locale.US, "%.1f", contextGb(settings.context))} GB of RAM. Longer chats go on without their oldest messages.",
                )
                Steps(
                    "Processor cores", settings.threads.toFloat(), 0f..8f, 7,
                    { if (it >= 0.5f) it.roundToInt().toString() else if (settings.tunedThreads > 0) "automatic (${settings.tunedThreads})" else "automatic" },
                ) { v -> change { it.copy(threads = v.roundToInt()) } }
                Toggle("Keep the screen on while the model works", settings.keepScreenOn) { on -> change { it.copy(keepScreenOn = on) } }
            }
            if (model is ModelState.Ready) Section("Model") {
                Value(ModelFile.TITLE, "${gb(ModelFile.SIZE)} GB")
                Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                    OutlinedButton({ app.checkModel() }, enabled = !answering) { Text("Check the file") }
                    OutlinedButton(
                        { ask = Question("Delete the model?", "This frees ${gb(ModelFile.SIZE)} GB. Your chats stay, but you need the download again before the next answer.", app::deleteModel) },
                        enabled = !answering,
                    ) { Text("Delete the model") }
                }
            }
            Section("Chats") {
                OutlinedButton({ ask = Question("Delete all chats?", "All chats on this tablet will be deleted. This cannot be undone.", app.chat::deleteAll) }) { Text("Delete all chats") }
            }
            Section("About") {
                Text(
                    "Strata Tablet ${BuildConfig.VERSION_NAME} is an unofficial port of Strata by Niko1221 to Android tablets. It is not made or supported by the authors of Strata or of the model.",
                    style = MaterialTheme.typography.bodyMedium,
                )
                Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                    OutlinedButton({ context.startActivity(Intent(Intent.ACTION_VIEW, Uri.parse("https://github.com/Niko1221/Strata"))) }) { Text("Strata on GitHub") }
                    OutlinedButton({ licences = true }) { Text("Licences") }
                }
            }
        }
    }
    ask?.let { q ->
        AlertDialog(
            onDismissRequest = { ask = null },
            title = { Text(q.title) },
            text = { Text(q.text) },
            confirmButton = { TextButton({ ask = null; q.yes() }) { Text("Delete", color = MaterialTheme.colorScheme.error) } },
            dismissButton = { TextButton({ ask = null }) { Text("Cancel") } },
        )
    }
    if (licences) {
        val text = remember { runCatching { context.assets.open("licences.txt").use { it.readBytes().decodeToString() } }.getOrDefault("") }
        AlertDialog(
            onDismissRequest = { licences = false },
            title = { Text("Licences") },
            text = { Text(text, Modifier.verticalScroll(rememberScrollState()), style = MaterialTheme.typography.bodySmall) },
            confirmButton = { TextButton({ licences = false }) { Text("Close") } },
        )
    }
}

private class Question(val title: String, val text: String, val yes: () -> Unit)

/** What the engine allocates for a full context: 160 MB for the recent tokens and 32 KB for every token. */
fun contextGb(tokens: Int): Double = (160e6 + tokens * 32768.0) / 1073741824.0

@Composable
private fun Section(title: String, content: @Composable ColumnScope.() -> Unit) {
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Text(title, Modifier.padding(start = 4.dp, top = 8.dp), style = MaterialTheme.typography.titleSmall, color = MaterialTheme.colorScheme.primary)
        Surface(Modifier.fillMaxWidth(), shape = RoundedCornerShape(20.dp), color = MaterialTheme.colorScheme.surfaceContainerLow) {
            Column(Modifier.padding(20.dp), verticalArrangement = Arrangement.spacedBy(12.dp), content = content)
        }
    }
}

@Composable
private fun Hint(text: String) = Text(text, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)

@Composable
private fun Value(name: String, value: String) {
    Row(Modifier.fillMaxWidth()) {
        Text(name, Modifier.weight(1f), style = MaterialTheme.typography.bodyLarge)
        Text(value, style = MaterialTheme.typography.bodyLarge, color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}

@Composable
private fun <T> Choice(name: String, options: List<T>, selected: T, label: (T) -> String, enabled: Boolean = true, onChange: (T) -> Unit) {
    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
        Text(name, Modifier.weight(1f), style = MaterialTheme.typography.bodyLarge)
        SingleChoiceSegmentedButtonRow {
            options.forEachIndexed { i, o ->
                SegmentedButton(o == selected, { onChange(o) }, SegmentedButtonDefaults.itemShape(i, options.size), enabled = enabled) { Text(label(o)) }
            }
        }
    }
}

/** A slider that reports its value when the finger is lifted. */
@Composable
private fun Steps(name: String, value: Float, range: ClosedFloatingPointRange<Float>, steps: Int, label: (Float) -> String, onChange: (Float) -> Unit) {
    val state = remember(value) { SliderState(value, steps, range) }
    Column {
        Value(name, label(state.value))
        Slider(state, { state.value = it }, Modifier.semantics { contentDescription = name }, onValueChangeFinished = { onChange(state.value) })
    }
}

@Composable
private fun Toggle(name: String, on: Boolean, onChange: (Boolean) -> Unit) {
    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
        Text(name, Modifier.weight(1f), style = MaterialTheme.typography.bodyLarge)
        Switch(on, onChange, Modifier.semantics { contentDescription = name })
    }
}
