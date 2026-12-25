package local.strata.tablet

import android.graphics.Bitmap
import android.graphics.Canvas
import android.os.Looper
import android.view.inspector.WindowInspector
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.assertIsEnabled
import androidx.compose.ui.test.assertIsNotEnabled
import androidx.compose.ui.test.hasSetTextAction
import androidx.compose.ui.test.hasText
import androidx.compose.ui.test.junit4.v2.createEmptyComposeRule
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.onFirst
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.compose.ui.test.performTextInput
import androidx.compose.ui.test.performTextReplacement
import androidx.test.core.app.ActivityScenario
import androidx.test.core.app.ApplicationProvider
import java.io.File
import local.strata.tablet.data.ChatStore
import local.strata.tablet.engine.AnswerEvent
import local.strata.tablet.engine.EngineState
import local.strata.tablet.engine.Role
import local.strata.tablet.engine.Thinking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TestName
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode

/** The whole app with a stand-in for the engine, on a screen like that of a 14.6-inch tablet. */
@RunWith(RobolectricTestRunner::class)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
@Config(application = TestApp::class, sdk = [36], qualifiers = "w1392dp-h870dp-land-xhdpi")
class ScreenTest {
    @get:Rule val compose = createEmptyComposeRule()
    @get:Rule val name = TestName()
    private val app get() = ApplicationProvider.getApplicationContext<TestApp>()
    private val engine get() = app.fake

    /** Saves what the screen shows, dialogs included, if a folder for that is given. */
    private fun shot(label: String) {
        compose.waitForIdle()
        val dir = System.getProperty("strata.shots") ?: return
        compose.runOnIdle {
            val views = WindowInspector.getGlobalWindowViews()
            val main = views.first()
            val b = Bitmap.createBitmap(main.width, main.height, Bitmap.Config.ARGB_8888)
            val c = Canvas(b)
            for (v in views) {
                val at = IntArray(2).also(v::getLocationOnScreen)
                c.save()
                c.translate(at[0].toFloat(), at[1].toFloat())
                v.draw(c)
                c.restore()
            }
            File(dir, "${name.methodName}-$label.png").outputStream().use { b.compress(Bitmap.CompressFormat.PNG, 100, it) }
        }
    }

    private fun run(block: (ActivityScenario<MainActivity>) -> Unit) = ActivityScenario.launch(MainActivity::class.java).use {
        compose.waitForIdle()
        block(it)
    }

    // work that other threads have handed to the main thread runs only when the test lets it
    private fun waitFor(what: String, condition: () -> Boolean) = compose.waitUntil(what, 10_000) {
        shadowOf(Looper.getMainLooper()).idle()
        condition()
    }
    private fun waitForText(t: String) = waitFor(t) { compose.onAllNodesWithText(t, substring = true).fetchSemanticsNodes().isNotEmpty() }
    private fun input() = compose.onNode(hasSetTextAction())

    private fun send(text: String): FakeEngine.Request {
        val before = engine.requests.size
        input().performTextInput(text)
        compose.onNodeWithContentDescription("Send").performClick()
        waitFor("request") { engine.requests.size == before + 1 }
        return engine.requests.last()
    }

    @Test fun firstStart() {
        app.model.delete()
        run {
            compose.onNodeWithText("One download, then everything runs on this tablet").assertIsDisplayed()
            compose.onNodeWithText("Download").assertIsEnabled()
            compose.onNodeWithText("I have the file").assertIsEnabled()
            shot("setup")
        }
    }

    @Test fun conversation() = run {
        compose.onNodeWithText("What would you like to know?").assertIsDisplayed()
        shot("welcome")
        val r = send("How do heat pumps work? Compare them with gas heating.")
        assertEquals(listOf(Role.User to "How do heat pumps work? Compare them with gas heating."), r.history.map { it.role to it.text })
        assertEquals(Thinking.Low, r.options.thinking)
        r.events.trySend(AnswerEvent.Reading(96, 431))
        waitForText("Reading 96 of 431 tokens")
        shot("reading")
        r.text("The user wants a comparison.\nI should explain the refrigerant cycle first and then give a small table with the costs.", thinking = true)
        waitForText("Thinking…")
        shot("thinking")
        compose.onNodeWithText("Answer now").performClick()
        assertEquals(1, engine.answerNows)
        r.text(answer)
        waitForText("coefficient of performance")
        compose.onNodeWithContentDescription("Stop the answer").assertIsDisplayed()
        r.done()
        waitForText("9.6 tokens/s · 87 tokens · read 311 tokens in 4 s")
        shot("answer")

        // the second question carries the conversation; the answer has the same id and exactly the same text
        val r2 = send("And in winter?")
        assertEquals(listOf(Role.User, Role.Assistant, Role.User), r2.history.map { it.role })
        assertEquals(answer, r2.history[1].text)
        assertEquals(r.answerId, r2.history[1].id)
        assertTrue(r2.answerId > r2.history[2].id && r2.history[2].id > r2.history[1].id)
        r2.text("Even at -10 °C the outside air ")
        waitForText("Even at -10 °C")
        compose.onNodeWithContentDescription("Stop the answer").performClick()
        waitForText("Stopped.")
        assertEquals(1, engine.stops)
        assertTrue(app.getSystemService(android.app.NotificationManager::class.java).activeNotifications.isEmpty())

        // once more
        compose.onNodeWithContentDescription("Answer again").performClick()
        waitFor("third request") { engine.requests.size == 3 }
        val r3 = engine.requests.last()
        assertEquals(listOf("How do heat pumps work? Compare them with gas heating.", answer, "And in winter?"), r3.history.map { it.text })
        assertTrue("a new answer has a new id", r3.answerId > r2.answerId)
        r3.text("Yes, it works.")
        r3.done()
        waitForText("Yes, it works.")
        shot("second")
    }

    @Test fun editAndSwitch() = run {
        val r = send("First question")
        r.text("First answer")
        r.done()
        waitForText("First answer")
        compose.onNodeWithContentDescription("Edit the message").performClick()
        compose.onNodeWithText("Changing your message. Everything after it will be replaced.").assertIsDisplayed()
        shot("edit")
        input().performTextReplacement("Better question")
        compose.onNodeWithContentDescription("Send").performClick()
        waitFor("request") { engine.requests.size == 2 }
        val r2 = engine.requests.last()
        assertEquals(listOf("Better question"), r2.history.map { it.text })
        r2.text("Better ")
        waitForText("Better ")
        // another chat while the answer is being written, and back again
        compose.onNodeWithText("New chat").performClick()
        compose.onNodeWithText("What would you like to know?").assertIsDisplayed()
        r2.text("answer")
        compose.onNodeWithText("First question").performClick()
        waitForText("Better answer")
        r2.done()
        waitFor("end") { app.chat.state.value.answering == null }
        assertEquals(listOf("Better question", "Better answer"), app.chat.state.value.messages.map { it.text })
        // everything is in the database
        val store = ChatStore(app)
        assertEquals(listOf("Better question", "Better answer"), store.messages(store.conversations().single().id).map { it.text })
        store.close()
        // rename, delete
        compose.onNodeWithContentDescription("Options for First question").performClick()
        shot("menu")
        compose.onNodeWithText("Delete").performClick()
        compose.onNodeWithText("Delete this chat?").assertIsDisplayed()
        shot("delete")
        compose.onNodeWithText("Delete").performClick()
        waitFor("deleted") { app.chat.state.value.conversations.isEmpty() }
        compose.onNodeWithText("What would you like to know?").assertIsDisplayed()
    }

    @Test fun engineIsClosedByAndroid() {
        app.fake.opensAtOnce = false
        run {
            input().performTextInput("Hello")
            compose.onNodeWithContentDescription("Send").performClick()
            waitForText("Loading the model…")
            shot("loading")
            engine.state.value = EngineState.Ready
            waitFor("request") { engine.requests.size == 1 }
            engine.requests.last().text("Half an ")
            waitForText("Half an")
            val why = "Android closed the model because the tablet was short of memory."
            engine.state.value = EngineState.Failed(why, closed = true)
            engine.requests.last().events.trySend(AnswerEvent.Failed(why, engineClosed = true))
            waitFor("end") { app.chat.state.value.answering == null }
            assertEquals("Half an " to why, app.chat.state.value.messages.last().let { it.text to it.problem })
            shot("closed")
            // the button in the side bar starts it again
            engine.opensAtOnce = true
            compose.onNodeWithText("Load the model").performClick()
            waitForText("GB in RAM")
        }
    }

    @Test fun settings() = run {
        compose.onAllNodesWithText("Settings").onFirst().performClick()
        waitForText("RAM of the tablet")
        shot("top")
        compose.onNodeWithText("16k").performClick()
        assertEquals(16384, app.settings.settings.value.context)
        assertEquals("the model is opened again with the new length", 16384, engine.starts.last().context)
        compose.onNodeWithText("Medium").performClick()
        compose.onNode(hasSetTextAction() and hasText("Instructions for every chat")).performTextInput("Answer in German.")
        compose.onNodeWithText("Licences").performScrollTo()
        shot("bottom")
        compose.onNodeWithText("Licences").performClick()
        waitForText("Thinking Machines Lab")
        shot("licences")
        compose.onNodeWithText("Close").performClick()
        compose.onNodeWithContentDescription("Back").performClick()
        val r = send("Hello")
        assertEquals(listOf(Role.System to "Answer in German.", Role.User to "Hello"), r.history.map { it.role to it.text })
        assertEquals(Thinking.Medium, r.options.thinking)
        r.done()
    }

    @Test @Config(qualifiers = "w1392dp-h870dp-land-night-xhdpi") fun dark() = run {
        val r = send("How do heat pumps work?")
        r.text(answer)
        r.done()
        waitForText("9.6 tokens/s")
        shot("answer")
    }

    @Test @Config(qualifiers = "w870dp-h1392dp-port-xhdpi") fun portrait() = run {
        val r = send("How do heat pumps work?")
        r.text(answer)
        r.done()
        waitForText("9.6 tokens/s")
        shot("answer")
    }

    @Test @Config(qualifiers = "w600dp-h870dp-port-xhdpi") fun halfOfTheScreen() = run {
        val r = send("How do heat pumps work?")
        r.text("Fine.")
        r.done()
        waitForText("Fine.")
        shot("answer")
        compose.onNodeWithContentDescription("Chats").performClick()
        compose.onNodeWithText("New chat").assertIsDisplayed()
        shot("drawer")
    }

    private val answer = """
        A heat pump moves heat instead of making it. It works like a **refrigerator in reverse**:

        1. A cold refrigerant takes up heat from the outside air.
        2. The compressor raises its pressure and *temperature*.
        3. The heat goes into the heating water.

        The measure for this is the coefficient of performance (`COP`):

        ```python
        def cop(heat_kwh, power_kwh):
            return heat_kwh / power_kwh   # 3 to 5 for a good system
        ```

        | | Heat pump | Gas boiler |
        |---|---|---|
        | Energy for 10,000 kWh of heat | about 2,900 kWh of electricity | about 10,500 kWh of gas |
        | Best with | large radiators or floor heating | any radiators |

        > The colder it is outside, the more electricity it needs.
    """.trimIndent()
}
