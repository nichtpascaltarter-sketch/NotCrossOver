package local.strata.tablet

import android.content.ComponentName
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.Canvas
import android.os.Looper
import androidx.compose.ui.test.hasSetTextAction
import androidx.compose.ui.test.junit4.v2.createEmptyComposeRule
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performTextInput
import androidx.test.core.app.ActivityScenario
import androidx.test.core.app.ApplicationProvider
import java.io.File
import java.io.RandomAccessFile
import java.nio.file.Files
import local.strata.tablet.data.Message
import local.strata.tablet.data.ModelFile
import local.strata.tablet.engine.EngineClient
import local.strata.tablet.engine.EngineConfig
import local.strata.tablet.engine.EngineService
import local.strata.tablet.engine.EngineState
import local.strata.tablet.engine.Thinking
import local.strata.tablet.work.Downloader
import local.strata.tablet.work.ModelRepository
import local.strata.tablet.work.ModelState
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode

/** The app with the real engine and the real model, if the build is told where they are (-Pstrata.model=..., -Pstrata.lib=...). */
class RealApp : App() {
    override fun onCreate() {
        System.getProperty("strata.model")?.let {
            Files.createSymbolicLink(ModelFile.file(this).toPath(), File(it).toPath())
            ModelFile.setReady(this)
        }
        super.onCreate()
    }
}

@RunWith(RobolectricTestRunner::class)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
@Config(application = RealApp::class, sdk = [36], qualifiers = "w1392dp-h870dp-land-xhdpi")
class RealModelTest {
    @get:Rule val compose = createEmptyComposeRule()
    private val app get() = ApplicationProvider.getApplicationContext<RealApp>()
    private val chat get() = app.chat.state.value

    private fun waitFor(what: String, seconds: Long = 60, condition: () -> Boolean) = compose.waitUntil(what, seconds * 1000) {
        shadowOf(Looper.getMainLooper()).idle()
        condition()
    }

    private fun ask(text: String): Message {
        val n = chat.messages.size
        compose.onNode(hasSetTextAction()).performTextInput(text)
        compose.onNodeWithContentDescription("Send").performClick()
        waitFor("start of the answer") { chat.messages.size >= n + 2 }
        waitFor("end of the answer", 100) { chat.answering == null }
        return chat.messages.last().also { println("> $text\n[${it.thinking}]\n${it.text}\n(${it.note}) ${it.problem}\n") }
    }

    /** The checksum of the real file is right, that of a file with a wrong content is not. */
    @Test fun checksum() {
        assumeTrue(System.getProperty("strata.model") != null)
        val t = System.nanoTime()
        app.checkModel()
        assertTrue(app.model.state.value is ModelState.Checking)
        waitFor("check", 100) { app.model.state.value !is ModelState.Checking }
        assertEquals(ModelState.Ready, app.model.state.value)
        println("checked in ${(System.nanoTime() - t) / 1_000_000} ms")
        app.deleteModel()
        RandomAccessFile(ModelFile.file(app), "rw").use { it.setLength(ModelFile.SIZE) }
        val again = ModelRepository(app, app.scope) {}
        waitFor("check", 100) { again.state.value !is ModelState.Checking }
        assertTrue(again.state.value.toString(), (again.state.value as ModelState.Missing).message!!.contains("wrong checksum"))
        assertFalse(ModelFile.file(app).exists())
    }

    /** Hugging Face: everything is there already except the first, the last and some chunks in between. */
    @Test fun downloadsFromTheRealServer() {
        val model = System.getProperty("strata.model")
        assumeTrue(model != null)
        val target = File(app.cacheDir, ModelFile.NAME)
        val chunks = ((ModelFile.SIZE + Downloader.CHUNK - 1) / Downloader.CHUNK).toInt()
        val missing = listOf(0, 1, 2, 600, chunks - 2, chunks - 1)
        RandomAccessFile(target.path + ".part", "rw").use { it.setLength(ModelFile.SIZE) }
        File(target.path + ".part.done").writeBytes(ByteArray(chunks) { if (it in missing) 0 else 2 })
        val t = System.nanoTime()
        Downloader(ModelFile.URL, target, ModelFile.SIZE).run()
        println("${missing.size} chunks in ${(System.nanoTime() - t) / 1_000_000} ms")
        assertEquals(ModelFile.SIZE, target.length())
        RandomAccessFile(target, "r").use { got ->
            RandomAccessFile(File(model!!), "r").use { want ->
                for (c in missing) {
                    val n = minOf(Downloader.CHUNK, ModelFile.SIZE - c * Downloader.CHUNK).toInt()
                    fun read(f: RandomAccessFile) = ByteArray(n).also { f.seek(c * Downloader.CHUNK); f.readFully(it) }
                    assertArrayEquals("chunk $c", read(want), read(got))
                }
            }
        }
        target.delete()
    }

    @Test fun talks() {
        assumeTrue(System.getProperty("strata.model") != null && System.getProperty("strata.lib") != null)
        // without a second process: the service answers directly
        val service = Robolectric.buildService(EngineService::class.java).create().get()
        shadowOf(app).setComponentNameAndServiceForBindService(ComponentName(app, EngineService::class.java), service.onBind(Intent()))

        // a wrong file is reported and does no harm
        val junk = File(app.cacheDir, "junk").apply { writeBytes(ByteArray(10_000) { it.toByte() }) }
        app.engine.start(EngineConfig(junk.path, 4096, 0, 0, 0))
        waitFor("error") { app.engine.state.value is EngineState.Failed }
        println(app.engine.state.value)

        app.settings.update { it.copy(thinking = Thinking.Off, temperature = 0f, context = 4096) }
        ActivityScenario.launch(MainActivity::class.java).use {
            compose.onNodeWithText("Load the model").performClick()
            waitFor("model") { app.engine.state.value is EngineState.Ready }
            val a = ask("What is the capital of France? Answer with one word.")
            assertTrue(a.text, a.text.contains("Paris"))
            assertEquals("", a.problem)
            val b = ask("Write its name with a waving hand emoji 👋 and the German word \"Grüße\".")
            assertTrue(b.text, b.text.contains("Paris") && b.text.contains("👋") && b.text.contains("Grüße"))
            val read = Regex("read (\\d+) tokens").find(b.note)?.groupValues?.get(1)?.toInt() ?: 0
            assertTrue("the first question was not read again: ${b.note}", read < 60)

            // stop an answer in the middle, and go on
            val n = chat.messages.size
            compose.onNode(hasSetTextAction()).performTextInput("Tell me a long story about a lighthouse.")
            compose.onNodeWithContentDescription("Send").performClick()
            waitFor("some text") { chat.messages.size >= n + 2 && chat.messages.last().text.length > 60 }
            compose.onNodeWithContentDescription("Stop the answer").performClick()
            waitFor("stop", 5) { chat.answering == null }
            assertEquals("Stopped.", chat.messages.last().problem)
            println("stopped: ${chat.messages.last().text}\n(${chat.messages.last().note})\n")

            // thinking, cut short
            app.settings.update { it.copy(thinking = Thinking.High) }
            val m = chat.messages.size
            compose.onNode(hasSetTextAction()).performTextInput("What was the first question I asked you?")
            compose.onNodeWithContentDescription("Send").performClick()
            waitFor("thoughts") { chat.messages.size >= m + 2 && chat.messages.last().thinking.length > 20 }
            app.chat.answerNow()
            waitFor("end of the answer", 100) { chat.answering == null }
            val c = chat.messages.last()
            println("[${c.thinking}]\n${c.text}\n(${c.note}) ${c.problem}\n")
            assertTrue(c.text, c.text.contains("capital", ignoreCase = true) || c.text.contains("France"))

            waitFor("numbers", 5) { compose.waitForIdle(); true }
            System.getProperty("strata.shots")?.let { dir ->
                compose.runOnIdle {
                    it.onActivity { activity ->
                        val v = activity.window.decorView
                        val b2 = Bitmap.createBitmap(v.width, v.height, Bitmap.Config.ARGB_8888)
                        v.draw(Canvas(b2))
                        File(dir, "real.png").outputStream().use { out -> b2.compress(Bitmap.CompressFormat.PNG, 100, out) }
                    }
                }
            }
        }
        (app.engine as EngineClient).let { e -> kotlinx.coroutines.runBlocking { println(e.stats()) } }
    }
}
