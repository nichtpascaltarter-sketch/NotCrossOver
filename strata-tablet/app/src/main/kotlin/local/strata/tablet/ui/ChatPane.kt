package local.strata.tablet.ui

import android.view.KeyEvent as AndroidKeyEvent
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.WindowInsetsSides
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.only
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.FilledIconButton
import androidx.compose.material3.FilledTonalIconButton
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TextField
import androidx.compose.material3.TextFieldDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.key.Key
import androidx.compose.ui.input.key.KeyEventType
import androidx.compose.ui.input.key.isShiftPressed
import androidx.compose.ui.input.key.key
import androidx.compose.ui.input.key.onPreviewKeyEvent
import androidx.compose.ui.input.key.type
import androidx.compose.ui.input.nestedscroll.NestedScrollConnection
import androidx.compose.ui.input.nestedscroll.NestedScrollSource
import androidx.compose.ui.input.nestedscroll.nestedScroll
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.TextRange
import androidx.compose.ui.text.input.TextFieldValue
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.flow.distinctUntilChanged
import kotlinx.coroutines.launch
import local.strata.tablet.Answering
import local.strata.tablet.App
import local.strata.tablet.ChatState
import local.strata.tablet.data.Message
import local.strata.tablet.data.Settings
import local.strata.tablet.engine.EngineClient
import local.strata.tablet.engine.EngineState
import local.strata.tablet.engine.Thinking

private val examples = listOf(
    "Explain how a heat pump works to a curious twelve-year-old.",
    "Write a friendly e-mail asking the landlord to repair the heating.",
    "Give me a packing list for a rainy hiking weekend.",
    "Write a Python function that finds duplicate files in a folder.",
)

@Composable
fun ChatPane(app: App, chat: ChatState, engine: EngineState, settings: Settings, onMenu: (() -> Unit)?) {
    val context = LocalContext.current
    val focus = remember { FocusRequester() }
    var draft by rememberSaveable(stateSaver = TextFieldValue.Saver) { mutableStateOf(TextFieldValue("")) }
    var editing by rememberSaveable { mutableStateOf<Long?>(null) }
    val busy = chat.answering != null
    val edited = editing?.let { id -> chat.messages.firstOrNull { it.id == id } }

    fun submit() {
        val done = if (edited != null) app.chat.edit(edited, draft.text) else app.chat.send(draft.text)
        if (!done) return
        draft = TextFieldValue("")
        editing = null
    }

    Column(Modifier.fillMaxSize().windowInsetsPadding(WindowInsets.safeDrawing.only(WindowInsetsSides.Bottom)), horizontalAlignment = Alignment.CenterHorizontally) {
        Row(Modifier.fillMaxWidth().heightIn(min = 64.dp).padding(start = if (onMenu == null) 24.dp else 8.dp, end = 12.dp), verticalAlignment = Alignment.CenterVertically) {
            if (onMenu != null) SmallIconButton(Icons.Menu, "Chats", onClick = onMenu)
            Text(chat.current?.title ?: "New chat", Modifier.weight(1f).padding(horizontal = 8.dp), style = MaterialTheme.typography.titleMedium, maxLines = 1, overflow = TextOverflow.Ellipsis)
            ThinkingMenu(settings.thinking) { level -> app.settings.update { it.copy(thinking = level) } }
        }
        if (chat.messages.isEmpty()) {
            Welcome(Modifier.weight(1f)) {
                draft = TextFieldValue(it, TextRange(it.length))
                focus.requestFocus()
            }
        } else {
            Messages(
                chat, engine, Modifier.weight(1f),
                onCopy = { copyText(context, it) }, onRegenerate = { app.chat.regenerate() }, onAnswerNow = app.chat::answerNow,
                onEdit = {
                    editing = it.id
                    draft = TextFieldValue(it.text, TextRange(it.text.length))
                    focus.requestFocus()
                },
            )
        }
        Composer(
            draft, { draft = it }, busy, chat.answering?.stopping == true, edited != null, focus, ::submit, app.chat::stop,
            onCancelEdit = {
                editing = null
                draft = TextFieldValue("")
            },
        )
        Text(
            if (draft.text.length > EngineClient.MAX_CHARS) "This text is too long." else "The model runs on this tablet. It can make mistakes.",
            Modifier.padding(top = 6.dp, bottom = 10.dp), style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
    }
}

@Composable
private fun ThinkingMenu(level: Thinking, onChange: (Thinking) -> Unit) {
    var open by remember { mutableStateOf(false) }
    Box {
        TextButton({ open = true }) {
            Text("Thinking: ${level.name.lowercase()}")
            Icon(Icons.Expand, null, Modifier.padding(start = 4.dp).size(18.dp))
        }
        DropdownMenu(open, { open = false }) {
            for (t in Thinking.entries) DropdownMenuItem(
                {
                    Column(Modifier.padding(vertical = 6.dp)) {
                        Text(t.name, style = MaterialTheme.typography.bodyLarge)
                        Text(t.explained, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                    }
                },
                { onChange(t); open = false },
                trailingIcon = { if (t == level) Icon(Icons.Check, "Selected", Modifier.size(20.dp)) },
            )
        }
    }
}

val Thinking.explained: String
    get() = when (this) {
        Thinking.Off -> "Answers at once"
        Thinking.Low -> "Thinks briefly when a question needs it"
        Thinking.Medium -> "Takes more time, for harder questions"
        Thinking.High -> "Slowest, for maths, logic and code"
    }

@Composable
private fun Welcome(modifier: Modifier, onExample: (String) -> Unit) {
    // reversed, so that a small space (with the keyboard open) hides the top and not the bottom
    LazyColumn(modifier.fillMaxWidth(), reverseLayout = true, verticalArrangement = Arrangement.spacedBy(10.dp, Alignment.CenterVertically), horizontalAlignment = Alignment.CenterHorizontally, contentPadding = PaddingValues(24.dp)) {
        items(examples.reversed()) { e ->
            Surface(Modifier.widthIn(max = 560.dp).fillMaxWidth().clip(RoundedCornerShape(16.dp)).clickable { onExample(e) }, color = MaterialTheme.colorScheme.surfaceContainer) {
                Text(e, Modifier.padding(horizontal = 20.dp, vertical = 14.dp), style = MaterialTheme.typography.bodyLarge)
            }
        }
        item {
            Text("What would you like to know?", Modifier.padding(bottom = 14.dp), style = MaterialTheme.typography.headlineMedium, textAlign = TextAlign.Center)
        }
    }
}

@Composable
private fun Messages(
    chat: ChatState, engine: EngineState, modifier: Modifier,
    onCopy: (String) -> Unit, onRegenerate: () -> Unit, onAnswerNow: () -> Unit, onEdit: (Message) -> Unit,
) {
    val conversation = chat.current?.id
    val list = rememberLazyListState()
    val scope = rememberCoroutineScope()
    // the text stays at its end while it grows, until the user scrolls up
    var follow by remember(conversation) { mutableStateOf(true) }
    val watch = remember(list, conversation) {
        object : NestedScrollConnection {
            override fun onPostScroll(consumed: Offset, available: Offset, source: NestedScrollSource): Offset {
                if (consumed.y > 0) follow = false
                else if (available.y < 0 || !list.canScrollForward) follow = true
                return Offset.Zero
            }
        }
    }
    val last = chat.messages.last()
    val answering = chat.answering?.takeIf { it.conversation == conversation }
    LaunchedEffect(conversation, chat.messages.size, last.text.length, last.thinking.length, answering?.phase, follow) { if (follow) list.scrollToItem(chat.messages.size) }
    LaunchedEffect(list, chat.messages.size) {                     // the keyboard opens or closes
        snapshotFlow { list.layoutInfo.viewportSize.height }.distinctUntilChanged().collect { if (follow) list.scrollToItem(chat.messages.size) }
    }
    // a new question goes to the end, also when the user was reading further up
    LaunchedEffect(last.fromUser, chat.messages.size) { if (answering != null) follow = true }

    Box(modifier.fillMaxWidth(), contentAlignment = Alignment.BottomCenter) {
        LazyColumn(Modifier.fillMaxSize().nestedScroll(watch), list, horizontalAlignment = Alignment.CenterHorizontally, contentPadding = PaddingValues(horizontal = 24.dp, vertical = 8.dp)) {
            items(chat.messages, key = { it.id }, contentType = { it.fromUser }) { m ->
                Box(Modifier.widthIn(max = 840.dp).fillMaxWidth().padding(vertical = 8.dp)) {
                    if (m.fromUser) UserMessage(m, chat.answering == null, onCopy, onEdit)
                    else AssistantMessage(m, answering?.takeIf { it.message == m.id }, engine, m.id == last.id && chat.answering == null, onCopy, onRegenerate, onAnswerNow)
                }
            }
            item("end") { Spacer(Modifier.size(1.dp)) }
        }
        if (!follow && list.canScrollForward) {
            FilledTonalIconButton({ follow = true; scope.launch { list.scrollToItem(chat.messages.size) } }, Modifier.padding(8.dp)) { Icon(Icons.Down, "To the end", Modifier.size(20.dp)) }
        }
    }
}

@Composable
private fun UserMessage(m: Message, idle: Boolean, onCopy: (String) -> Unit, onEdit: (Message) -> Unit) {
    Column(Modifier.fillMaxWidth(), horizontalAlignment = Alignment.End) {
        Surface(Modifier.widthIn(max = 640.dp), shape = RoundedCornerShape(20.dp, 20.dp, 6.dp, 20.dp), color = MaterialTheme.colorScheme.secondaryContainer) {
            SelectionContainer { Text(m.text, Modifier.padding(horizontal = 18.dp, vertical = 12.dp), style = MaterialTheme.typography.bodyLarge) }
        }
        Row {
            SmallIconButton(Icons.Copy, "Copy the message") { onCopy(m.text) }
            SmallIconButton(Icons.Edit, "Edit the message", enabled = idle) { onEdit(m) }
        }
    }
}

@Composable
private fun AssistantMessage(m: Message, answering: Answering?, engine: EngineState, redo: Boolean, onCopy: (String) -> Unit, onRegenerate: () -> Unit, onAnswerNow: () -> Unit) {
    val colors = MaterialTheme.colorScheme
    val phase = answering?.phase
    Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        if (m.thinking.isNotEmpty() || phase == Answering.Phase.Thinking) Thoughts(m.thinking, phase == Answering.Phase.Thinking, onAnswerNow)
        if (m.text.isNotEmpty()) SelectionContainer { Markdown(m.text.trimEnd(), onCopy = onCopy) }
        when (phase) {
            Answering.Phase.Loading -> Progress("Loading the model…", (engine as? EngineState.Opening)?.progress)
            is Answering.Phase.Reading -> Progress(if (phase.total > 0) "Reading ${phase.done} of ${phase.total} tokens…" else "Reading…", if (phase.total > 0) phase.done.toFloat() / phase.total else null)
            Answering.Phase.Writing -> if (m.text.isBlank()) Progress("Writing…", null)
            else -> Unit
        }
        if (phase == null) {
            val problem = m.problem.ifEmpty { if (m.note.isEmpty()) "The app was closed before the answer was complete." else "" }
            if (problem.isNotEmpty()) Text(problem, style = MaterialTheme.typography.bodyMedium, color = if (problem == "Stopped.") colors.onSurfaceVariant else colors.error)
            Row(verticalAlignment = Alignment.CenterVertically) {
                if (m.text.isNotEmpty()) SmallIconButton(Icons.Copy, "Copy the answer") { onCopy(m.text.trim()) }
                if (redo) SmallIconButton(Icons.Refresh, "Answer again", onClick = onRegenerate)
                Text(m.note, Modifier.padding(start = 6.dp), style = MaterialTheme.typography.labelSmall, color = colors.onSurfaceVariant)
            }
        }
    }
}

@Composable
private fun Progress(text: String, fraction: Float?) {
    Column(Modifier.widthIn(max = 320.dp).padding(vertical = 4.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Text(text, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
        if (fraction != null) LinearProgressIndicator({ fraction }, Modifier.fillMaxWidth()) else LinearProgressIndicator(Modifier.fillMaxWidth())
    }
}

@Composable
private fun Thoughts(text: String, active: Boolean, onAnswerNow: () -> Unit) {
    var open by rememberSaveable { mutableStateOf(false) }
    val colors = MaterialTheme.colorScheme
    Surface(Modifier.fillMaxWidth(), shape = RoundedCornerShape(16.dp), color = colors.surfaceContainerLow) {
        Column {
            Row(Modifier.fillMaxWidth().clickable { open = !open }.heightIn(min = 48.dp).padding(start = 16.dp, end = 12.dp), verticalAlignment = Alignment.CenterVertically) {
                if (active) CircularProgressIndicator(Modifier.padding(end = 12.dp).size(16.dp), strokeWidth = 2.dp)
                Text(if (active) "Thinking…" else "Thoughts", Modifier.weight(1f), style = MaterialTheme.typography.labelLarge, color = colors.onSurfaceVariant)
                if (active) TextButton(onAnswerNow) { Text("Answer now") }
                Icon(if (open) Icons.Collapse else Icons.Expand, if (open) "Hide" else "Show", Modifier.size(20.dp), tint = colors.onSurfaceVariant)
            }
            if (open) SelectionContainer { Text(text.trim(), Modifier.padding(start = 16.dp, end = 16.dp, bottom = 14.dp), style = MaterialTheme.typography.bodyMedium, color = colors.onSurfaceVariant) }
            else if (active && text.isNotBlank()) Text(
                text.trim().takeLast(400).substringAfterLast('\n').takeLast(160), Modifier.padding(start = 16.dp, end = 16.dp, bottom = 14.dp),
                style = MaterialTheme.typography.bodyMedium, color = colors.onSurfaceVariant, maxLines = 2,
            )
        }
    }
}

@Composable
private fun Composer(
    draft: TextFieldValue, onChange: (TextFieldValue) -> Unit, busy: Boolean, stopping: Boolean, editing: Boolean, focus: FocusRequester,
    onSubmit: () -> Unit, onStop: () -> Unit, onCancelEdit: () -> Unit,
) {
    val colors = MaterialTheme.colorScheme
    val ready = draft.text.isNotBlank() && draft.text.length <= EngineClient.MAX_CHARS
    Surface(Modifier.padding(horizontal = 16.dp).widthIn(max = 856.dp).fillMaxWidth(), shape = RoundedCornerShape(28.dp), color = colors.surfaceContainerHigh) {
        Column {
            if (editing) Row(Modifier.fillMaxWidth().background(colors.secondaryContainer).padding(start = 20.dp, end = 8.dp), verticalAlignment = Alignment.CenterVertically) {
                Text("Changing your message. Everything after it will be replaced.", Modifier.weight(1f), style = MaterialTheme.typography.labelMedium, color = colors.onSecondaryContainer)
                SmallIconButton(Icons.Close, "Keep the message as it was", onClick = onCancelEdit)
            }
            Row(Modifier.padding(6.dp), verticalAlignment = Alignment.Bottom) {
                TextField(
                    draft, onChange,
                    Modifier.weight(1f).focusRequester(focus).onPreviewKeyEvent { e ->
                        // Enter on a real keyboard sends, Shift+Enter and the Enter key of the on-screen keyboard start a new line
                        val sends = (e.key == Key.Enter || e.key == Key.NumPadEnter) && !e.isShiftPressed && e.nativeKeyEvent.flags and AndroidKeyEvent.FLAG_SOFT_KEYBOARD == 0
                        if (sends && e.type == KeyEventType.KeyDown && ready && !busy) onSubmit()
                        sends
                    },
                    placeholder = { Text("Message") }, maxLines = 8,
                    colors = TextFieldDefaults.colors(
                        focusedContainerColor = Color.Transparent, unfocusedContainerColor = Color.Transparent, disabledContainerColor = Color.Transparent,
                        focusedIndicatorColor = Color.Transparent, unfocusedIndicatorColor = Color.Transparent,
                    ),
                )
                if (busy) FilledTonalIconButton(onStop, Modifier.padding(4.dp).size(48.dp), enabled = !stopping) { Icon(Icons.Stop, "Stop the answer") }
                else FilledIconButton(onSubmit, Modifier.padding(4.dp).size(48.dp), enabled = ready) { Icon(Icons.Up, "Send") }
            }
        }
    }
}
