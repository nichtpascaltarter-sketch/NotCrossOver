package local.strata.tablet.engine

import android.app.Service
import android.content.Intent
import android.os.DeadObjectException
import android.os.IBinder
import android.os.RemoteException
import android.util.Log
import java.util.concurrent.Executors

/**
 * Runs the model in the process ":engine".  If Android needs memory and closes that process, the chat window stays open and can say
 * what has happened.
 *
 * The model lives on one thread; stop() and answerNow() come in on binder threads and reach the running answer directly.
 */
class EngineService : Service() {
    private val work = Executors.newSingleThreadExecutor { Thread(it, "strata-main") }
    private val lock = Any()

    // the native engine; changed only on the work thread and while holding the lock
    private var handle = 0L
    private var opened: List<Any>? = null
    @Volatile private var listener: IEngineListener? = null
    @Volatile private var state = OFF
    @Volatile private var message: String? = null
    @Volatile private var visible = true

    // both only while holding the lock: the request that is being answered (0 = none), and the newest one that was stopped
    private var running = 0L
    private var cancelled = 0L

    override fun onBind(intent: Intent): IBinder = binder

    override fun onUnbind(intent: Intent): Boolean {
        listener = null
        return false
    }

    override fun onDestroy() {
        super.onDestroy()
        // nobody needs the model any more: give all memory back at once
        android.os.Process.killProcess(android.os.Process.myPid())
    }

    private fun tell(what: (IEngineListener) -> Unit) {
        val l = listener ?: return
        try {
            what(l)
        } catch (e: DeadObjectException) {
            listener = null
        } catch (e: RemoteException) {
            Log.w(TAG, "listener", e)
        }
    }

    private fun report(s: Int, progress: Float = 0f, text: String? = null) {
        state = s
        message = text
        tell { it.state(s, progress, text) }
    }

    private inline fun withEngine(block: (Long) -> Unit) = synchronized(lock) { if (handle != 0L) block(handle) }

    private fun openNow(path: String, context: Int, threads: Int, tuned: Int, cache: Long) {
        val wanted = listOf<Any>(path, context)
        if (handle != 0L && opened == wanted) {
            Native.configure(handle, threads, cache)
            report(READY)
            return
        }
        closeNow()
        report(OPENING)
        try {
            val vocab = assets.open("inkling2.vocab").use { it.readBytes() }
            var last = 0f
            val h = Native.open(path, vocab, context, threads, tuned, cache, object : OpenListener {
                override fun progress(fraction: Float) {
                    if (fraction < last + 0.02f) return
                    last = fraction
                    tell { it.state(OPENING, fraction, null) }
                }
            })
            synchronized(lock) { handle = h }
            opened = wanted
            Native.visible(h, visible)
            Log.i(TAG, "model open, kernels ${Native.kernels()}")
            report(READY)
        } catch (e: Throwable) {
            Log.e(TAG, "open", e)
            report(FAILED, 0f, e.message ?: e.toString())
        }
    }

    private fun closeNow() {
        val h = handle
        synchronized(lock) { handle = 0 }
        opened = null
        if (h != 0L) Native.close(h)
        state = OFF
    }

    private fun answerNowOnThread(request: Long, roles: IntArray, ids: LongArray, texts: Array<ByteArray>, answerId: Long, options: DoubleArray) {
        val h = handle
        if (h == 0L) {
            tell { it.done(request, null, message ?: "The model is not loaded.") }
            return
        }
        val start = synchronized(lock) {
            (cancelled < request).also {
                if (!it) return@also
                Native.arm(h)                                      // from here on stop() reaches the engine
                running = request
            }
        }
        if (!start) {
            tell { it.done(request, doubleArrayOf(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), null) }
            return
        }
        try {
            val numbers = Native.answer(h, roles, ids, texts, answerId, options, object : AnswerListener {
                override fun reading(done: Int, total: Int) = tell { it.reading(request, done, total) }
                override fun text(thinking: Boolean, utf8: ByteArray) = tell { it.text(request, thinking, String(utf8, Charsets.UTF_8)) }
            })
            tell { it.done(request, numbers, null) }
        } catch (e: Throwable) {
            Log.e(TAG, "answer", e)
            tell { it.done(request, null, e.message ?: e.toString()) }
        } finally {
            synchronized(lock) { running = 0 }
        }
    }

    private val binder = object : IEngine.Stub() {
        override fun listen(l: IEngineListener?) {
            listener = l
            tell { it.state(state, 0f, message) }
        }

        override fun open(path: String, context: Int, threads: Int, tunedThreads: Int, cacheBytes: Long) {
            work.execute { openNow(path, context, threads, tunedThreads, cacheBytes) }
        }

        override fun answer(request: Long, roles: IntArray, ids: LongArray, text: ByteArray, lengths: IntArray, answerId: Long, options: DoubleArray) {
            var at = 0
            val texts = Array(lengths.size) { i -> text.copyOfRange(at, at + lengths[i]).also { at += lengths[i] } }
            work.execute { answerNowOnThread(request, roles, ids, texts, answerId, options) }
        }

        override fun stop(request: Long) {
            synchronized(lock) {
                cancelled = maxOf(cancelled, request)
                if (running == request && handle != 0L) Native.stop(handle)
            }
        }

        override fun answerNow(request: Long) = withEngine { if (running == request) Native.answerNow(it) }

        override fun configure(threads: Int, cacheBytes: Long) = withEngine { Native.configure(it, threads, cacheBytes) }

        override fun visible(on: Boolean) {
            visible = on
            withEngine { Native.visible(it, on) }
        }

        override fun stats(): LongArray {
            withEngine { return Native.stats(it) }
            return LongArray(0)
        }

        override fun quit() {
            android.os.Process.killProcess(android.os.Process.myPid())
        }
    }

    companion object {
        const val OFF = 0
        const val OPENING = 1
        const val READY = 2
        const val FAILED = 3
        private const val TAG = "strata"
    }
}
