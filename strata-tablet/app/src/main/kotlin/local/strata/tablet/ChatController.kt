package local.strata.tablet

import java.util.Locale
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import local.strata.tablet.data.ChatStore
import local.strata.tablet.data.Conversation
import local.strata.tablet.data.Message
import local.strata.tablet.data.SettingsStore
import local.strata.tablet.engine.AnswerEvent
import local.strata.tablet.engine.AnswerInfo
import local.strata.tablet.engine.AnswerOptions
import local.strata.tablet.engine.End
import local.strata.tablet.engine.Engine
import local.strata.tablet.engine.EngineClient
import local.strata.tablet.engine.EngineState
import local.strata.tablet.engine.PromptMessage
import local.strata.tablet.engine.Role

/** What the model is doing for the answer [message] of [conversation]. */
data class Answering(val conversation: Long, val message: Long, val phase: Phase, val stopping: Boolean = false) {
    sealed interface Phase {
        data object Loading : Phase
        data class Reading(val done: Int, val total: Int) : Phase
        data object Thinking : Phase
        data object Writing : Phase
    }
}

data class ChatState(
    val conversations: List<Conversation> = emptyList(),
    val current: Conversation? = null,
    val messages: List<Message> = emptyList(),
    val answering: Answering? = null,
)

/** The conversations and the answer that is being written.  Lives as long as the app, not as long as its window. */
class ChatController(
    private val store: ChatStore,
    private val settings: SettingsStore,
    private val engine: Engine,
    private val scope: CoroutineScope,
    private val io: CoroutineDispatcher = Dispatchers.IO,
    private val startEngine: () -> Unit,
) {
    private val flow = MutableStateFlow(ChatState())
    val state: StateFlow<ChatState> = flow
    private var job: Job? = null

    /** Called with the title of the chat when an answer has been completed. */
    var onFinished: (String) -> Unit = {}

    init {
        scope.launch { reload() }
    }

    private suspend fun reload() {
        val all = withContext(io) { store.conversations() }
        flow.update { s -> s.copy(conversations = all, current = s.current?.let { c -> all.firstOrNull { it.id == c.id } }) }
    }

    fun newChat() = flow.update { it.copy(current = null, messages = emptyList()) }

    fun restore(id: Long) {
        if (flow.value.current != null) return
        scope.launch { withContext(io) { store.conversations() }.firstOrNull { it.id == id }?.let(::open) }
    }

    fun open(c: Conversation) {
        scope.launch {
            val messages = withContext(io) { store.messages(c.id) }
            // the answer that is being written is newer here than in the database
            flow.update { s ->
                val live = live?.takeIf { it.conversation == c.id }
                s.copy(current = c, messages = if (live == null) messages else messages.map { if (it.id == live.id) live else it })
            }
        }
    }

    fun rename(c: Conversation, title: String) {
        val t = title.trim().ifEmpty { return }
        scope.launch {
            withContext(io) { store.rename(c.id, t) }
            reload()
        }
    }

    fun delete(c: Conversation) {
        scope.launch {
            if (flow.value.answering?.conversation == c.id) finishAnswer()
            withContext(io) { store.delete(c.id) }
            if (flow.value.current?.id == c.id) newChat()
            reload()
        }
    }

    fun deleteAll() {
        scope.launch {
            finishAnswer()
            withContext(io) { store.deleteAll() }
            newChat()
            reload()
        }
    }

    private suspend fun finishAnswer() {
        job?.let {
            it.cancel()
            it.join()
        }
    }

    /** Sends a message; returns false if that is not possible now. */
    fun send(text: String): Boolean {
        val t = text.trim()
        if (t.isEmpty() || t.length > EngineClient.MAX_CHARS || job?.isActive == true) return false
        job = scope.launch {
            val c = flow.value.current ?: withContext(io) { store.newConversation(titleOf(t)) }.also { new -> flow.update { it.copy(current = new, messages = emptyList()) } }
            val question = withContext(io) { store.add(c.id, true, t) }
            flow.update { if (it.current?.id == c.id) it.copy(messages = it.messages + question) else it }
            reload()
            answer(c)
        }
        return true
    }

    /** Writes the last answer once more. */
    fun regenerate(): Boolean {
        val s = flow.value
        val c = s.current ?: return false
        val last = s.messages.lastOrNull() ?: return false
        if (job?.isActive == true) return false
        job = scope.launch {
            if (!last.fromUser) {
                withContext(io) { store.deleteFrom(last) }
                flow.update { it.copy(messages = it.messages - last) }
            }
            answer(c)
        }
        return true
    }

    /** Replaces a message of the user and answers again; what came after it is deleted. */
    fun edit(message: Message, text: String): Boolean {
        val c = flow.value.current ?: return false
        val t = text.trim()
        if (t.isEmpty() || t.length > EngineClient.MAX_CHARS || job?.isActive == true || message.conversation != c.id || !message.fromUser) return false
        job = scope.launch {
            val question = withContext(io) {
                store.deleteFrom(message)
                store.add(c.id, true, t)
            }
            flow.update { s -> s.copy(messages = s.messages.takeWhile { it.id < message.id } + question) }
            reload()
            answer(c)
        }
        return true
    }

    fun stop() {
        flow.update { it.copy(answering = it.answering?.copy(stopping = true)) }
        if (flow.value.answering?.phase == Answering.Phase.Loading) job?.cancel() else engine.stop()
    }

    fun answerNow() = engine.answerNow()

    // ---- one answer ----

    private var live: Message? = null

    private fun show(m: Message, phase: Answering.Phase) {
        live = m
        flow.update { s ->
            s.copy(
                messages = if (s.current?.id == m.conversation) s.messages.map { if (it.id == m.id) m else it } else s.messages,
                answering = Answering(m.conversation, m.id, phase, s.answering?.stopping == true),
            )
        }
    }

    private suspend fun answer(c: Conversation) {
        val o = settings.settings.value
        val history = buildList {
            if (o.instructions.isNotBlank()) add(PromptMessage(Role.System, 0, o.instructions.trim()))
            for (m in withContext(io) { store.messages(c.id) })
                if (m.fromUser || m.text.isNotEmpty() || m.thinking.isNotEmpty()) add(PromptMessage(if (m.fromUser) Role.User else Role.Assistant, m.id, m.text))
        }
        var m = withContext(io) { store.add(c.id, false, "") }
        flow.update { s -> if (s.current?.id == c.id) s.copy(messages = s.messages + m) else s }
        var saved = System.nanoTime()
        try {
            show(m, Answering.Phase.Loading)
            startEngine()
            val ready = engine.state.first { it is EngineState.Ready || it is EngineState.Failed }
            if (ready is EngineState.Failed) {
                m = m.copy(problem = ready.message)
                return
            }
            show(m, Answering.Phase.Reading(0, 0))
            val text = StringBuilder()
            val thinking = StringBuilder()
            engine.answer(history, m.id, AnswerOptions(thinking = o.thinking, temperature = o.temperature.toDouble())).collect { e ->
                when (e) {
                    is AnswerEvent.Reading -> show(m, Answering.Phase.Reading(e.done, e.total))
                    is AnswerEvent.Text -> {
                        (if (e.thinking) thinking else text).append(e.text)
                        m = m.copy(text = text.toString(), thinking = thinking.toString())
                        show(m, if (e.thinking) Answering.Phase.Thinking else Answering.Phase.Writing)
                        if (System.nanoTime() - saved > 3_000_000_000L) {
                            saved = System.nanoTime()
                            val copy = m
                            withContext(io) { store.save(copy) }
                        }
                    }
                    // the text stays exactly as it came: the engine recognises its own answers by it
                    is AnswerEvent.Done -> m = m.copy(note = note(e.info), problem = problem(e.info))
                    is AnswerEvent.Failed -> m = m.copy(problem = e.message)
                }
            }
            engine.stats()?.tunedThreads?.takeIf { it > 0 }?.let { n -> settings.update { it.copy(tunedThreads = n) } }
        } finally {
            withContext(NonCancellable) {
                if (m.problem.isEmpty() && m.note.isEmpty()) m = m.copy(problem = "Stopped.")
                val copy = m
                withContext(io) { store.save(copy) }
                show(m, Answering.Phase.Writing)
                live = null
                flow.update { it.copy(answering = null) }
                if (m.note.isNotEmpty() && m.problem.isEmpty()) onFinished(c.title)
            }
        }
    }

    companion object {
        fun titleOf(text: String): String {
            val line = text.lineSequence().map { it.trim() }.firstOrNull { it.isNotEmpty() }.orEmpty()
            return if (line.length <= 60) line else line.take(60).substringBeforeLast(' ').ifEmpty { line.take(60) } + "…"
        }

        fun note(i: AnswerInfo): String = buildList {
            add(String.format(Locale.US, "%.1f tokens/s", i.tokensPerSecond))
            add(if (i.newTokens == 1) "1 token" else "${i.newTokens} tokens")
            val read = i.promptTokens - i.reusedTokens
            if (i.promptSeconds >= 1) add(String.format(Locale.US, "read %d tokens in %.0f s", read, i.promptSeconds))
            if (i.droppedMessages > 0) add("the first ${i.droppedMessages} messages no longer fit into the context")
        }.joinToString(" · ")

        fun problem(i: AnswerInfo): String = when (i.end) {
            End.Finished -> ""
            End.Stopped -> "Stopped."
            End.Limit -> "The answer reached its maximum length."
            End.ContextFull -> "The context is full. The next message continues with a shortened history."
        }
    }
}
