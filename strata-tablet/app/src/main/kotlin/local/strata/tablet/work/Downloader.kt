package local.strata.tablet.work

import java.io.File
import java.io.IOException
import java.io.InputStream
import java.io.InterruptedIOException
import java.io.RandomAccessFile
import java.net.HttpURLConnection
import java.net.URL
import java.nio.ByteBuffer
import java.nio.channels.FileChannel
import java.security.MessageDigest
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong

/** The file on the server does not have the expected size: trying again does not help. */
class WrongFileException(message: String) : IOException(message)

/**
 * Downloads one large file with several connections and can go on after any interruption.
 *
 * The file is written to "<target>.part"; "<target>.part.done" has one byte per [CHUNK] that is safely on the storage.  Nothing here
 * depends on Android, the tests run it against a local server that misbehaves.
 */
class Downloader(
    private val url: String,
    private val target: File,
    private val size: Long,
    private val connections: Int = 4,
    private val onlyHttps: Boolean = true,
    private val pause: (Long) -> Unit = { Thread.sleep(it) },
) {
    private val part = File(target.path + ".part")
    private val doneFile = File(target.path + ".part.done")
    private val chunks = ((size + CHUNK - 1) / CHUNK).toInt()
    private val state = ByteArray(chunks)                        // 0 missing, 1 being loaded, 2 done
    private val received = AtomicLong(stored(target, size))       // so that a resumed download does not seem to start at zero
    private val cancelled = AtomicBoolean(false)
    private val failures = AtomicInteger(0)                      // in a row, without any data in between
    @Volatile private var fatal: IOException? = null
    @Volatile private var direct: String? = null                 // where the redirect of the server leads; expires after some time
    private val open = java.util.Collections.synchronizedSet(mutableSetOf<HttpURLConnection>())

    /** Bytes on the storage or on the way there. */
    val bytes: Long get() = received.get()

    /** Stops [run] soon, from any thread; what has arrived is kept. */
    fun cancel() {
        cancelled.set(true)
        synchronized(open) { open.toList() }.forEach { runCatching { it.disconnect() } }
    }

    private fun chunkBytes(i: Int) = minOf(CHUNK, size - i * CHUNK)

    private fun loadState() {
        if (part.exists() && part.length() == size && doneFile.exists() && doneFile.length() == chunks.toLong()) {
            doneFile.readBytes().forEachIndexed { i, b -> state[i] = if (b.toInt() == 2) 2 else 0 }
        } else {
            doneFile.delete()
            part.delete()
            part.parentFile?.mkdirs()
            RandomAccessFile(part, "rw").use { it.setLength(size) }
            doneFile.writeBytes(ByteArray(chunks))
        }
        received.set((0 until chunks).sumOf { if (state[it].toInt() == 2) chunkBytes(it) else 0L })
    }

    /** Takes the first missing chunks that follow each other, at most [RUN]. */
    private fun take(): IntRange? = synchronized(state) {
        val a = state.indexOf(0)
        if (a < 0) return null
        var b = a
        while (b + 1 < chunks && b + 1 - a < RUN && state[b + 1].toInt() == 0) b++
        for (i in a..b) state[i] = 1
        a..b
    }

    /** Returns when the file is complete; throws if that is impossible at the moment. */
    fun run() {
        if (target.exists() && target.length() == size) return
        loadState()
        val error = arrayOfNulls<IOException>(1)
        RandomAccessFile(part, "rw").channel.use { data ->
            RandomAccessFile(doneFile, "rw").channel.use { done ->
                val threads = List(connections) {
                    Thread({
                        try {
                            work(data, done)
                        } catch (e: IOException) {
                            synchronized(error) { if (error[0] == null || e is WrongFileException) error[0] = e }
                        }
                    }, "download-$it").apply { start() }
                }
                try {
                    threads.forEach { it.join() }
                } catch (e: InterruptedException) {
                    cancel()
                    threads.forEach { it.join() }
                    throw InterruptedIOException()
                }
            }
        }
        if (cancelled.get()) throw InterruptedIOException("cancelled")
        if (synchronized(state) { state.any { it.toInt() != 2 } }) throw error[0] ?: IOException("The download is incomplete.")
        doneFile.delete()
        if (!part.renameTo(target)) throw IOException("The finished file could not be renamed.")
    }

    private fun work(data: FileChannel, done: FileChannel) {
        while (true) {
            if (cancelled.get()) return
            fatal?.let { throw it }
            val run = take() ?: return
            var next = run.first                                  // first chunk that is not complete
            var have = 0L                                         // bytes of it that have arrived
            try {
                while (next <= run.last) {
                    if (cancelled.get()) return
                    try {
                        val from = next * CHUNK + have
                        val to = run.last * CHUNK + chunkBytes(run.last)
                        request(from, to).use { input ->
                            val buffer = ByteArray(256 * 1024)
                            var at = from
                            while (at < to) {
                                val n = input.read(buffer, 0, minOf(buffer.size.toLong(), next * CHUNK + chunkBytes(next) - at).toInt())
                                if (n < 0) throw IOException("The connection was closed early.")
                                if (cancelled.get()) return
                                val b = ByteBuffer.wrap(buffer, 0, n)
                                while (b.hasRemaining()) data.write(b, at + b.position())
                                at += n
                                have += n
                                received.addAndGet(n.toLong())
                                failures.set(0)
                                if (have == chunkBytes(next)) {
                                    data.force(false)               // first the data, then the note that it is there
                                    done.write(ByteBuffer.wrap(byteArrayOf(2)), next.toLong())
                                    synchronized(state) { state[next] = 2 }
                                    next++
                                    have = 0
                                }
                            }
                        }
                    } catch (e: WrongFileException) {
                        fatal = e
                        throw e
                    } catch (e: IOException) {
                        if (cancelled.get()) return
                        val n = failures.incrementAndGet()
                        if (n > MAX_FAILURES) throw e
                        pause(minOf(15_000L, 500L shl minOf(n / connections, 5)))
                    }
                }
            } finally {
                synchronized(state) { for (i in next..run.last) if (state[i].toInt() == 1) state[i] = 0 }
                received.addAndGet(-have)
            }
        }
    }

    private inner class Body(private val c: HttpURLConnection, private val stream: InputStream) : java.io.Closeable {
        fun read(b: ByteArray, off: Int, len: Int) = stream.read(b, off, len)
        override fun close() {
            open.remove(c)
            // the rest of an unfinished answer can be large: close the connection instead of reading it
            c.disconnect()
        }
    }

    /** Opens the bytes [from, to) of the file. */
    private fun request(from: Long, to: Long): Body {
        var address = direct ?: url
        var hops = 0
        while (true) {
            val u = URL(address)
            if (onlyHttps && u.protocol != "https") throw WrongFileException("The server redirected to an address without encryption.")
            val c = u.openConnection() as HttpURLConnection
            c.instanceFollowRedirects = false
            c.connectTimeout = 20_000
            c.readTimeout = 30_000
            c.setRequestProperty("Range", "bytes=$from-${to - 1}")
            c.setRequestProperty("Accept-Encoding", "identity")
            open.add(c)
            var keep = false
            try {
                when (val code = c.responseCode) {
                    301, 302, 303, 307, 308 -> {
                        if (++hops > 5) throw IOException("Too many redirects.")
                        address = URL(u, c.getHeaderField("Location") ?: throw IOException("Redirect without an address.")).toString()
                        direct = address
                        continue
                    }
                    206 -> {
                        val range = c.getHeaderField("Content-Range").orEmpty()
                        if (range != "bytes $from-${to - 1}/$size") {
                            if (range.startsWith("bytes $from-") && !range.endsWith("/$size")) throw WrongFileException("The file on the server has another size ($range).")
                            throw IOException("Unexpected answer: $range")
                        }
                        keep = true
                        return Body(c, c.inputStream)
                    }
                    200 -> throw WrongFileException("The server cannot send parts of the file.")
                    else -> {
                        // the address behind the redirect is valid for a limited time only
                        if (direct != null) direct = null
                        if (code == 404 || code == 410) throw WrongFileException("The file is no longer on the server (error $code).")
                        throw IOException("The server answered with error $code.")
                    }
                }
            } finally {
                if (!keep) {
                    open.remove(c)
                    c.disconnect()
                }
            }
        }
    }

    companion object {
        const val CHUNK = 8L shl 20
        const val RUN = 16
        const val MAX_FAILURES = 24

        fun discard(target: File) {
            File(target.path + ".part").delete()
            File(target.path + ".part.done").delete()
        }

        /** Bytes that an interrupted download has already stored, 0 if there is none. */
        fun stored(target: File, size: Long): Long {
            val done = File(target.path + ".part.done")
            if (!done.exists() || !File(target.path + ".part").exists()) return 0
            return minOf(size, done.readBytes().count { it.toInt() == 2 } * CHUNK)
        }

        /** SHA-256 of a stream as hex text; [copy] gets everything that was read. */
        fun sha256(input: InputStream, progress: (Long) -> Unit, copy: ((ByteArray, Int) -> Unit)? = null): String {
            val digest = MessageDigest.getInstance("SHA-256")
            val buffer = ByteArray(4 shl 20)
            var total = 0L
            while (true) {
                if (Thread.interrupted()) throw InterruptedIOException()
                val n = input.read(buffer)
                if (n < 0) break
                digest.update(buffer, 0, n)
                copy?.invoke(buffer, n)
                total += n
                progress(total)
            }
            return digest.digest().joinToString("") { "%02x".format(it) }
        }
    }
}
