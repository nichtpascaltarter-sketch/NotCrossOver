package local.strata.tablet.engine

import android.app.ActivityManager
import android.app.ApplicationExitInfo
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.os.IBinder
import android.os.RemoteException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.buffer
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.withContext

/** What the user interface needs from the engine; tests use a stand-in. */
interface Engine {
    val state: StateFlow<EngineState>

    /** Starts the engine process if necessary and opens the model. */
    fun start(config: EngineConfig)

    /** Ends the engine process and gives its memory back. */
    fun shutDown()
    fun configure(threads: Int, cacheBytes: Long)

    /** Answers the last message.  One at a time; stopping the collection stops the answer. */
    fun answer(history: List<PromptMessage>, answerId: Long, options: AnswerOptions): Flow<AnswerEvent>

    /** Ends the running answer; it still reports Done. */
    fun stop()

    /** Ends the thinking of the running answer. */
    fun answerNow()
    fun visible(on: Boolean)
    suspend fun stats(): EngineStats?
}

/** Talks to [EngineService] in the other process. */
class EngineClient(private val context: Context) : Engine {
    override val state = MutableStateFlow<EngineState>(EngineState.Off)

    private class Running(val request: Long, val send: (AnswerEvent) -> Unit)

    private val lock = Any()
    private var bound = false
    private var config: EngineConfig? = null
    private var isVisible = true
    @Volatile private var engine: IEngine? = null
    @Volatile private var running: Running? = null
    private var requests = System.currentTimeMillis()              // larger than those of an earlier user interface process

    private val listener = object : IEngineListener.Stub() {
        override fun state(s: Int, progress: Float, message: String?) {
            state.value = when (s) {
                EngineService.OPENING -> EngineState.Opening(progress)
                EngineService.READY -> EngineState.Ready
                EngineService.FAILED -> EngineState.Failed(message ?: "The model could not be opened.", closed = false)
                else -> return
            }
        }

        override fun reading(request: Long, done: Int, total: Int) = emit(request, AnswerEvent.Reading(done, total))
        override fun text(request: Long, thinking: Boolean, text: String) = emit(request, AnswerEvent.Text(thinking, text))
        override fun done(request: Long, numbers: DoubleArray?, error: String?) =
            emit(request, if (numbers != null) AnswerEvent.Done(AnswerInfo.of(numbers)) else AnswerEvent.Failed(error ?: "Unknown error", engineClosed = false))
    }

    private fun emit(request: Long, event: AnswerEvent) {
        running?.takeIf { it.request == request }?.send?.invoke(event)
    }

    private val connection = object : ServiceConnection {
        override fun onServiceConnected(name: ComponentName, binder: IBinder) = synchronized(lock) {
            val e = IEngine.Stub.asInterface(binder)
            engine = e
            attempt {
                e.listen(listener)
                e.visible(isVisible)
                config?.let { e.open(it.path, it.context, it.threads, it.tunedThreads, it.cacheBytes) }
            }
            Unit
        }

        override fun onServiceDisconnected(name: ComponentName) = gone()
        override fun onBindingDied(name: ComponentName) = gone()
    }

    /** The engine process has ended without being asked to. */
    private fun gone() {
        synchronized(lock) {
            if (!bound) return
            release()                                              // no automatic restart: if it is the memory, it would only happen again
        }
        val why = exitReason()
        state.value = EngineState.Failed(why, closed = true)
        running?.send?.invoke(AnswerEvent.Failed(why, engineClosed = true))
    }

    private fun release() {
        engine = null
        if (bound) {
            bound = false
            runCatching { context.unbindService(connection) }
        }
    }

    private inline fun attempt(block: () -> Unit): Boolean = try {
        block()
        true
    } catch (_: RemoteException) {
        false                                                      // onServiceDisconnected follows
    }

    override fun start(config: EngineConfig) {
        synchronized(lock) {
            this.config = config
            val e = engine
            if (e != null) {
                if (state.value !is EngineState.Ready) state.value = EngineState.Opening(0f)
                attempt { e.open(config.path, config.context, config.threads, config.tunedThreads, config.cacheBytes) }
                return
            }
            if (bound) return                                      // onServiceConnected will open the model
            state.value = EngineState.Opening(0f)
            bound = context.bindService(Intent(context, EngineService::class.java), connection, Context.BIND_AUTO_CREATE or Context.BIND_IMPORTANT)
            if (!bound) state.value = EngineState.Failed("Android did not start the engine.", closed = true)
        }
    }

    override fun shutDown() {
        synchronized(lock) {
            val e = engine
            release()
            if (e != null) attempt { e.quit() }
            state.value = EngineState.Off
        }
        running?.send?.invoke(AnswerEvent.Failed("The engine was closed.", engineClosed = true))
    }

    override fun configure(threads: Int, cacheBytes: Long) {
        synchronized(lock) { config = config?.copy(threads = threads, cacheBytes = cacheBytes) }
        attempt { engine?.configure(threads, cacheBytes) }
    }

    override fun visible(on: Boolean) {
        synchronized(lock) { isVisible = on }
        attempt { engine?.visible(on) }
    }

    override fun answer(history: List<PromptMessage>, answerId: Long, options: AnswerOptions): Flow<AnswerEvent> = callbackFlow {
        val messages = limited(history)
        val request = synchronized(lock) { ++requests }
        var over = false
        running = Running(request) { event ->
            trySend(event)
            if (event is AnswerEvent.Done || event is AnswerEvent.Failed) {
                over = true
                close()
            }
        }
        val texts = messages.map { it.text.encodeToByteArray() }
        val all = ByteArray(texts.sumOf { it.size })
        var at = 0
        for (t in texts) {
            t.copyInto(all, at)
            at += t.size
        }
        val e = engine
        val sent = e != null && attempt {
            e.answer(
                request, IntArray(messages.size) { messages[it].role.ordinal }, LongArray(messages.size) { messages[it].id }, all, IntArray(texts.size) { texts[it].size }, answerId,
                options.toArray(),
            )
        }
        if (!sent && !over) {
            over = true
            trySend(AnswerEvent.Failed((state.value as? EngineState.Failed)?.message ?: "The model is not loaded.", engineClosed = true))
            close()
        }
        awaitClose {
            if (!over) attempt { e?.stop(request) }
            if (running?.request == request) running = null
        }
    }.buffer(kotlinx.coroutines.channels.Channel.UNLIMITED)

    override fun stop() {
        running?.let { r -> attempt { engine?.stop(r.request) } }
    }

    override fun answerNow() {
        running?.let { r -> attempt { engine?.answerNow(r.request) } }
    }

    override suspend fun stats(): EngineStats? = withContext(Dispatchers.IO) {
        try {
            engine?.stats()?.let(EngineStats::of)
        } catch (_: RemoteException) {
            null
        }
    }

    private fun exitReason(): String {
        val exits = runCatching { context.getSystemService(ActivityManager::class.java).getHistoricalProcessExitReasons(null, 0, 12) }.getOrDefault(emptyList())
        val info = exits.firstOrNull { it.processName.endsWith(":engine") && System.currentTimeMillis() - it.timestamp < 60_000 }
        return explain(info?.reason, info?.status ?: 0, info?.description)
    }

    companion object {
        /** Binder can carry about 1 MB; more text than this never fits into the context of the model anyway. */
        const val MAX_CHARS = 300_000

        fun limited(history: List<PromptMessage>): List<PromptMessage> {
            var chars = 0
            var from = history.size
            while (from > 0 && (from == history.size || chars + history[from - 1].text.length <= MAX_CHARS)) chars += history[--from].text.length
            val system = history.takeWhile { it.role == Role.System }
            return if (from <= system.size) history else system + history.subList(from, history.size)
        }

        fun explain(reason: Int?, status: Int, description: String?): String = when {
            reason == ApplicationExitInfo.REASON_LOW_MEMORY || (reason == ApplicationExitInfo.REASON_SIGNALED && status == 9) ->
                "Android closed the model because the tablet was short of memory. Closing other apps or a smaller “RAM for the model” in the settings helps."
            description?.contains("MemoryLimiter") == true || reason == 17 ->
                "Android closed the model because of its memory limit for apps. A shorter context in the settings helps."
            reason == ApplicationExitInfo.REASON_CRASH_NATIVE || reason == ApplicationExitInfo.REASON_CRASH || reason == ApplicationExitInfo.REASON_SIGNALED ->
                "The engine crashed (${description ?: "signal $status"})."
            else -> "The engine process has ended${if (description.isNullOrBlank()) "" else " ($description)"}."
        }
    }
}
