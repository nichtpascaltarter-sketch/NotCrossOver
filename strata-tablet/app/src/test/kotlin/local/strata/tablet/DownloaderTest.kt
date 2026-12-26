package local.strata.tablet

import com.sun.net.httpserver.HttpExchange
import com.sun.net.httpserver.HttpServer
import java.io.File
import java.io.IOException
import java.io.InterruptedIOException
import java.net.InetSocketAddress
import java.nio.file.Files
import java.util.Random
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicInteger
import kotlin.concurrent.thread
import local.strata.tablet.work.Downloader
import local.strata.tablet.work.ModelState
import local.strata.tablet.work.Progress
import local.strata.tablet.work.WrongFileException
import org.junit.After
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

/** The downloader against a server that behaves like the real one, or worse. */
class DownloaderTest {
    private val size = 37 * 1024 * 1024 + 12345
    private val data = ByteArray(size).also { Random(1).nextBytes(it) }
    private lateinit var server: HttpServer
    private lateinit var dir: File
    private val requests = AtomicInteger()
    private val served = java.util.concurrent.atomic.AtomicLong()

    /** Decides what happens to request number n for the bytes [from, to); returns true if it has answered itself. */
    @Volatile private var trouble: (HttpExchange, Int, Long, Long) -> Boolean = { _, _, _, _ -> false }
    @Volatile private var validLink = 0

    @Before fun start() {
        dir = Files.createTempDirectory("dl").toFile()
        server = HttpServer.create(InetSocketAddress("127.0.0.1", 0), 0)
        server.executor = Executors.newCachedThreadPool()
        // like Hugging Face: the address of the file redirects to a storage address that is valid for a while
        server.createContext("/resolve") { x ->
            x.responseHeaders.add("Location", "/storage?link=$validLink")
            x.sendResponseHeaders(302, -1)
            x.close()
        }
        server.createContext("/storage") { x ->
            val n = requests.incrementAndGet()
            val (from, last) = Regex("bytes=(\\d+)-(\\d+)").find(x.requestHeaders.getFirst("Range"))!!.destructured
            val a = from.toLong()
            val b = last.toLong() + 1
            try {
                if (x.requestURI.query != "link=$validLink") {
                    x.sendResponseHeaders(403, -1)
                } else if (!trouble(x, n, a, b)) {
                    x.responseHeaders.add("Content-Range", "bytes $a-${b - 1}/$size")
                    x.sendResponseHeaders(206, b - a)
                    x.responseBody.write(data, a.toInt(), (b - a).toInt())
                    served.addAndGet(b - a)
                }
            } catch (_: IOException) {
            } finally {
                x.close()
            }
        }
        server.start()
    }

    @After fun stop() {
        server.stop(0)
        dir.deleteRecursively()
    }

    private val target get() = File(dir, "model")
    private fun downloader(connections: Int = 4) = Downloader("http://127.0.0.1:${server.address.port}/resolve", target, size.toLong(), connections, onlyHttps = false, pause = { Thread.sleep(minOf(it, 5)) })

    private fun assertComplete() {
        assertArrayEquals(data, target.readBytes())
        assertEquals("only the finished file is left", listOf("model"), dir.list()!!.toList())
    }

    @Test fun plain() {
        val d = downloader()
        d.run()
        assertComplete()
        assertEquals(size.toLong(), d.bytes)
        assertEquals("nothing was loaded twice", size.toLong(), served.get())
    }

    @Test fun badConnection() {
        val r = Random(3)
        trouble = { x, _, a, b ->
            when (synchronized(r) { r.nextInt(5) }) {
                0 -> { x.sendResponseHeaders(503, -1); true }
                1, 2 -> {                                                // breaks off somewhere
                    x.responseHeaders.add("Content-Range", "bytes $a-${b - 1}/$size")
                    x.sendResponseHeaders(206, b - a)
                    x.responseBody.write(data, a.toInt(), synchronized(r) { r.nextInt((b - a).toInt()) })
                    x.responseBody.flush()
                    throw IOException("broken")
                }
                3 -> { validLink++; false }                               // the storage address expires
                else -> false
            }
        }
        downloader().run()
        assertComplete()
    }

    @Test fun stopAndGoOn() {
        var rounds = 0
        while (!target.exists()) {
            assertTrue(++rounds < 100)
            val d = downloader()
            val before = Downloader.stored(target, size.toLong())
            assertEquals("counts what is already there from the start", before, d.bytes)
            trouble = { x, _, a, b ->                                    // slow enough to be interrupted
                x.responseHeaders.add("Content-Range", "bytes $a-${b - 1}/$size")
                x.sendResponseHeaders(206, b - a)
                var at = a
                while (at < b) {
                    val n = minOf(b - at, 1L shl 20)
                    x.responseBody.write(data, at.toInt(), n.toInt())
                    at += n
                    Thread.sleep(1)
                }
                true
            }
            thread { Thread.sleep(60); d.cancel() }
            try {
                d.run()
            } catch (_: InterruptedIOException) {
            }
            if (!target.exists()) assertTrue("never goes back", Downloader.stored(target, size.toLong()) >= before)
        }
        assertComplete()
        assertTrue("it was interrupted at least once", rounds > 1)
    }

    @Test fun whatTheUserSees() {
        var at = 9_000_000_000                                            // a download that goes on
        val p = Progress(at)
        assertEquals("what was there before is not speed", ModelState.Downloading(at, 0, waiting = false), p.next(at))
        at += 50_000_000
        assertEquals(ModelState.Downloading(at, 50_000_000, waiting = false), p.next(at))
        at += 30_000_000
        assertEquals("the speed is smoothed", ModelState.Downloading(at, 47_000_000, waiting = false), p.next(at))
        repeat(Progress.QUIET - 1) { assertFalse(p.next(at).waiting) }
        repeat(3) { assertEquals("nothing arrives any more", ModelState.Downloading(at, 0, waiting = true), p.next(at)) }
        at += 20_000_000
        assertEquals(ModelState.Downloading(at, 20_000_000, waiting = false), p.next(at))
    }

    @Test fun anotherFileOnTheServer() {
        trouble = { x, _, a, b ->
            x.responseHeaders.add("Content-Range", "bytes $a-${b - 1}/${size + 1}")
            x.sendResponseHeaders(206, b - a)
            true
        }
        assertThrows(WrongFileException::class.java) { downloader().run() }
        assertFalse(target.exists())
    }

    @Test fun serverWithoutRanges() {
        trouble = { x, _, _, _ -> x.sendResponseHeaders(200, size.toLong()); x.responseBody.write(data); true }
        assertThrows(WrongFileException::class.java) { downloader().run() }
    }

    @Test fun givesUpWhenNothingWorks() {
        trouble = { x, _, _, _ -> x.sendResponseHeaders(500, -1); true }
        val e = assertThrows(IOException::class.java) { downloader().run() }
        assertFalse(e is WrongFileException)
        assertTrue(requests.get() in Downloader.MAX_FAILURES..2 * Downloader.MAX_FAILURES)
        // and works again as soon as the server does
        trouble = { _, _, _, _ -> false }
        downloader().run()
        assertComplete()
    }

    @Test fun damagedState() {
        File(target.path + ".part").writeBytes(ByteArray(100))
        File(target.path + ".part.done").writeBytes(ByteArray(3) { 2 })
        downloader().run()
        assertComplete()
    }

    @Test fun refusesPlainHttp() {
        val d = Downloader("http://127.0.0.1:${server.address.port}/resolve", target, size.toLong())
        assertThrows(WrongFileException::class.java) { d.run() }
        assertEquals(0, requests.get())
    }

    @Test fun checksum() {
        val copy = java.io.ByteArrayOutputStream()
        val sum = Downloader.sha256("abc".byteInputStream(), {}) { b, n -> copy.write(b, 0, n) }
        assertEquals("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", sum)
        assertEquals("abc", copy.toString())
    }
}
