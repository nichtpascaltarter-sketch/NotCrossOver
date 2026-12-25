package local.strata.tablet.ui

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.WindowInsetsSides
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.only
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.DrawerValue
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalDrawerSheet
import androidx.compose.material3.ModalNavigationDrawer
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberDrawerState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.repeatOnLifecycle
import java.util.Locale
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import local.strata.tablet.App
import local.strata.tablet.data.Conversation
import local.strata.tablet.data.ModelFile
import local.strata.tablet.engine.EngineState
import local.strata.tablet.engine.EngineStats
import local.strata.tablet.work.ModelState

enum class Page { Chat, Settings }

/** Sizes of files, like Android shows them. */
fun gb(bytes: Long): String = String.format(Locale.US, "%.1f", bytes / 1e9)

/** Sizes of memory: the "16 GB" of a tablet are 16 x 1024 x 1024 x 1024 bytes. */
fun ramGb(bytes: Long): String = String.format(Locale.US, "%.1f", bytes / 1073741824.0)

@Composable
fun MainScreen(app: App) {
    val chat by app.chat.state.collectAsStateWithLifecycle()
    val model by app.model.state.collectAsStateWithLifecycle()
    val engine by app.engine.state.collectAsStateWithLifecycle()
    val settings by app.settings.settings.collectAsStateWithLifecycle()
    val stats = engineStats(app, engine)
    var page by rememberSaveable { mutableStateOf(Page.Chat) }

    KeepScreenOn(settings.keepScreenOn && (chat.answering != null || model.busy))
    BackHandler(page == Page.Settings) { page = Page.Chat }

    // the surface also sets the colour of all text on it
    Surface(Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.surface) { BoxWithConstraints {
        val wide = maxWidth >= 840.dp
        val drawer = rememberDrawerState(DrawerValue.Closed)
        val scope = rememberCoroutineScope()
        val openDrawer: (() -> Unit)? = if (wide) null else ({ scope.launch { drawer.open() } })
        val sidebar = @Composable {
            Sidebar(
                conversations = chat.conversations, current = chat.current?.takeIf { page == Page.Chat }, answering = chat.answering?.conversation,
                onNew = { app.chat.newChat(); page = Page.Chat },
                onOpen = { app.chat.open(it); page = Page.Chat },
                onRename = app.chat::rename, onDelete = app.chat::delete,
                onSettings = { page = Page.Settings }, settingsOpen = page == Page.Settings,
                navigated = { if (!wide) scope.launch { drawer.close() } },
            ) { EngineCard(model, engine, stats, app::startEngine) }
        }
        val content = @Composable {
            when {
                page == Page.Settings -> SettingsPane(app, settings, model, stats, chat.answering != null, openDrawer) { page = Page.Chat }
                model !is ModelState.Ready -> SetupPane(app.model, model, openDrawer)
                else -> ChatPane(app, chat, engine, settings, openDrawer)
            }
        }
        if (wide) {
            Row(Modifier.fillMaxSize()) {
                Surface(Modifier.width(320.dp).fillMaxHeight(), color = MaterialTheme.colorScheme.surfaceContainerLow) {
                    Box(Modifier.windowInsetsPadding(WindowInsets.safeDrawing.only(WindowInsetsSides.Vertical + WindowInsetsSides.Start))) { sidebar() }
                }
                Box(Modifier.weight(1f).fillMaxHeight().windowInsetsPadding(WindowInsets.safeDrawing.only(WindowInsetsSides.Top + WindowInsetsSides.End))) { content() }
            }
        } else {
            BackHandler(drawer.isOpen) { scope.launch { drawer.close() } }
            ModalNavigationDrawer(drawerContent = { ModalDrawerSheet(Modifier.width(320.dp)) { sidebar() } }, drawerState = drawer) {
                Box(Modifier.fillMaxSize().windowInsetsPadding(WindowInsets.safeDrawing.only(WindowInsetsSides.Top + WindowInsetsSides.Horizontal))) { content() }
            }
        }
    } }
}

/** The numbers of the engine, once per second while they can be seen. */
@Composable
private fun engineStats(app: App, engine: EngineState): EngineStats? {
    var stats by remember { mutableStateOf<EngineStats?>(null) }
    val lifecycle = LocalLifecycleOwner.current.lifecycle
    val running = engine is EngineState.Ready
    LaunchedEffect(running, lifecycle) {
        if (!running) stats = null
        else lifecycle.repeatOnLifecycle(Lifecycle.State.STARTED) {
            while (true) {
                stats = app.engine.stats()
                delay(1000)
            }
        }
    }
    return stats
}

@Composable
private fun KeepScreenOn(on: Boolean) {
    val view = LocalView.current
    DisposableEffect(view, on) {
        view.keepScreenOn = on
        onDispose { view.keepScreenOn = false }
    }
}

@Composable
private fun Sidebar(
    conversations: List<Conversation>, current: Conversation?, answering: Long?,
    onNew: () -> Unit, onOpen: (Conversation) -> Unit, onRename: (Conversation, String) -> Unit, onDelete: (Conversation) -> Unit,
    onSettings: () -> Unit, settingsOpen: Boolean, navigated: () -> Unit, status: @Composable () -> Unit,
) {
    var renaming by remember { mutableStateOf<Conversation?>(null) }
    var deleting by remember { mutableStateOf<Conversation?>(null) }
    Column(Modifier.fillMaxSize().padding(horizontal = 12.dp, vertical = 12.dp)) {
        Text("Strata Tablet", Modifier.padding(start = 12.dp, top = 8.dp, bottom = 16.dp), style = MaterialTheme.typography.titleLarge)
        FilledTonalButton({ onNew(); navigated() }, Modifier.fillMaxWidth().heightIn(min = 48.dp)) {
            Icon(Icons.Add, null, Modifier.size(20.dp))
            Text("New chat", Modifier.padding(start = 8.dp))
        }
        LazyColumn(Modifier.weight(1f).padding(vertical = 12.dp), verticalArrangement = Arrangement.spacedBy(2.dp)) {
            items(conversations, key = { it.id }) { c ->
                ConversationRow(c, c.id == current?.id, c.id == answering, { onOpen(c); navigated() }, { renaming = c }, { deleting = c })
            }
        }
        status()
        SidebarRow(settingsOpen, { onSettings(); navigated() }, Modifier.padding(top = 8.dp)) {
            Icon(Icons.Settings, null, Modifier.size(20.dp), tint = MaterialTheme.colorScheme.onSurfaceVariant)
            Text("Settings", Modifier.padding(start = 12.dp), style = MaterialTheme.typography.labelLarge)
        }
    }
    renaming?.let { c ->
        var title by remember(c) { mutableStateOf(c.title) }
        AlertDialog(
            onDismissRequest = { renaming = null },
            title = { Text("Rename the chat") },
            text = { OutlinedTextField(title, { title = it }, singleLine = true, modifier = Modifier.fillMaxWidth()) },
            confirmButton = { TextButton({ onRename(c, title); renaming = null }, enabled = title.isNotBlank()) { Text("Rename") } },
            dismissButton = { TextButton({ renaming = null }) { Text("Cancel") } },
        )
    }
    deleting?.let { c ->
        AlertDialog(
            onDismissRequest = { deleting = null },
            title = { Text("Delete this chat?") },
            text = { Text("“${c.title}” will be deleted from this tablet. This cannot be undone.") },
            confirmButton = { TextButton({ onDelete(c); deleting = null }) { Text("Delete", color = MaterialTheme.colorScheme.error) } },
            dismissButton = { TextButton({ deleting = null }) { Text("Cancel") } },
        )
    }
}

@Composable
private fun SidebarRow(selected: Boolean, onClick: () -> Unit, modifier: Modifier = Modifier, content: @Composable RowScope.() -> Unit) {
    val colors = MaterialTheme.colorScheme
    Row(
        modifier.fillMaxWidth().clip(RoundedCornerShape(24.dp)).background(if (selected) colors.secondaryContainer else Color.Transparent).clickable(onClick = onClick)
            .heightIn(min = 48.dp).padding(start = 16.dp, end = 4.dp),
        verticalAlignment = Alignment.CenterVertically, content = content,
    )
}

@Composable
private fun ConversationRow(c: Conversation, selected: Boolean, answering: Boolean, onOpen: () -> Unit, onRename: () -> Unit, onDelete: () -> Unit) {
    var menu by remember { mutableStateOf(false) }
    SidebarRow(selected, onOpen) {
        Text(c.title, Modifier.weight(1f), style = MaterialTheme.typography.bodyMedium, maxLines = 1, overflow = TextOverflow.Ellipsis)
        if (answering) Box(Modifier.padding(start = 8.dp).size(8.dp).clip(RoundedCornerShape(4.dp)).background(MaterialTheme.colorScheme.primary))
        Box {
            SmallIconButton(Icons.More, "Options for ${c.title}") { menu = true }
            DropdownMenu(menu, { menu = false }) {
                DropdownMenuItem({ Text("Rename") }, { menu = false; onRename() }, leadingIcon = { Icon(Icons.Edit, null, Modifier.size(20.dp)) })
                DropdownMenuItem({ Text("Delete") }, { menu = false; onDelete() }, leadingIcon = { Icon(Icons.Delete, null, Modifier.size(20.dp)) })
            }
        }
    }
}

/** Small card: is the model ready, and how much of it is in RAM. */
@Composable
private fun EngineCard(model: ModelState, engine: EngineState, stats: EngineStats?, onStart: () -> Unit) {
    if (model !is ModelState.Ready) return
    val colors = MaterialTheme.colorScheme
    Surface(Modifier.fillMaxWidth(), shape = RoundedCornerShape(16.dp), color = colors.surfaceContainerHigh) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(ModelFile.TITLE, Modifier.weight(1f), style = MaterialTheme.typography.labelLarge)
                val failed = engine is EngineState.Failed
                Text(
                    when (engine) {
                        EngineState.Off -> "Closed"
                        is EngineState.Opening -> "Loading"
                        EngineState.Ready -> "Ready"
                        is EngineState.Failed -> if (engine.closed) "Closed" else "Error"
                    },
                    style = MaterialTheme.typography.labelMedium, color = if (failed) colors.error else colors.onSurfaceVariant,
                )
            }
            when (engine) {
                is EngineState.Opening -> LinearProgressIndicator({ engine.progress }, Modifier.fillMaxWidth())
                EngineState.Ready -> if (stats != null) {
                    LinearProgressIndicator({ stats.inRam }, Modifier.fillMaxWidth())
                    Text(
                        if (stats.expertsInRam == stats.experts) "The whole model is in RAM"
                        else "${ramGb(stats.hotBytes + stats.expertBytesInRam)} of ${ramGb(stats.hotBytes + stats.expertBytes)} GB in RAM, the rest comes from storage",
                        style = MaterialTheme.typography.bodySmall, color = colors.onSurfaceVariant,
                    )
                }
                else -> {
                    if (engine is EngineState.Failed) Text(engine.message, style = MaterialTheme.typography.bodySmall, color = colors.onSurfaceVariant)
                    TextButton(onStart) { Text("Load the model") }
                }
            }
        }
    }
}
