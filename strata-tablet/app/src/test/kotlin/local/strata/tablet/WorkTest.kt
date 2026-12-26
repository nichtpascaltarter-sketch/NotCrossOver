package local.strata.tablet

import android.Manifest
import android.app.Notification
import android.app.NotificationManager
import android.content.pm.ServiceInfo
import android.net.Uri
import android.os.Looper
import androidx.lifecycle.Lifecycle
import androidx.test.core.app.ActivityScenario
import androidx.test.core.app.ApplicationProvider
import java.io.File
import local.strata.tablet.data.ModelFile
import local.strata.tablet.engine.EngineState
import local.strata.tablet.work.ModelState
import local.strata.tablet.work.WorkService
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows.shadowOf
import org.robolectric.android.controller.ServiceController
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowStatFs

/** What goes on while the app is not on the screen, and the way of a file into the app. */
@RunWith(RobolectricTestRunner::class)
@Config(application = TestApp::class, sdk = [36], qualifiers = "w1392dp-h870dp-land-xhdpi")
class WorkTest {
    private val app = ApplicationProvider.getApplicationContext<TestApp>()
    private val notifications = shadowOf(app.getSystemService(NotificationManager::class.java))

    @Before fun permissions() {
        shadowOf(app).grantPermissions(Manifest.permission.POST_NOTIFICATIONS)
        ShadowStatFs.registerStats(app.filesDir, 10_000_000, 9_000_000, 9_000_000)
    }

    private fun waitFor(what: String, condition: () -> Boolean) {
        val end = System.nanoTime() + 10_000_000_000
        while (true) {
            shadowOf(Looper.getMainLooper()).idle()
            if (condition()) return
            if (System.nanoTime() > end) throw AssertionError("still not true: $what (${app.model.state.value}, ${app.chat.state.value.answering})")
            Thread.sleep(5)
        }
    }

    /** Android starts the service that the app has asked for. */
    private fun startedService(): ServiceController<WorkService> {
        val intent = shadowOf(app).nextStartedService
        assertEquals(WorkService::class.java.name, intent?.component?.className)
        return Robolectric.buildService(WorkService::class.java, intent).create().startCommand(0, 1)
    }

    private fun text(n: Notification, key: String) = n.extras.getCharSequence(key).toString()

    private fun ask(question: String): FakeEngine.Request {
        waitFor("engine") { app.fake.state.value is EngineState.Ready }
        assertTrue(app.chat.send(question))
        waitFor("request") { app.fake.requests.isNotEmpty() }
        return app.fake.requests.last()
    }

    @Test fun answerGoesOnInTheBackground() = ActivityScenario.launch(MainActivity::class.java).use { window ->
        val r = ask("A question")
        r.text("Half ")
        waitFor("text") { app.chat.state.value.messages.last().text == "Half " }
        assertNull("no notification while the chat can be seen", shadowOf(app).nextStartedService)
        window.moveToState(Lifecycle.State.CREATED)
        val service = startedService()
        val n = shadowOf(service.get()).lastForegroundNotification
        assertEquals("Writing an answer", text(n, Notification.EXTRA_TITLE))
        assertEquals("Stop", n.actions.single().title.toString())
        assertEquals(ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE, service.get().foregroundServiceType)
        assertEquals("the engine keeps its memory while it writes", true, app.fake.shown)
        r.text("and half")
        r.done()
        waitFor("end") { app.chat.state.value.answering == null }
        waitFor("engine told") { app.fake.shown == false }
        shadowOf(Looper.getMainLooper()).idleFor(java.time.Duration.ofSeconds(1))
        assertTrue(shadowOf(service.get()).isStoppedBySelf)
        assertEquals(listOf("The answer is ready" to "A question"), notifications.allNotifications.filter { it.actions == null }.map { text(it, Notification.EXTRA_TITLE) to text(it, Notification.EXTRA_TEXT) })
        assertEquals("Half and half", app.chat.state.value.messages.last().text)
        window.moveToState(Lifecycle.State.RESUMED)
        waitFor("notice gone") { notifications.allNotifications.none { it.actions == null } }
        assertEquals(true, app.fake.shown)
        service.destroy()
        Unit
    }

    @Test fun stopInTheNotification() = ActivityScenario.launch(MainActivity::class.java).use { window ->
        ask("A question").text("Half ")
        waitFor("text") { app.chat.state.value.messages.last().text == "Half " }
        window.moveToState(Lifecycle.State.CREATED)
        val service = startedService()
        shadowOf(service.get()).lastForegroundNotification.actions.single().actionIntent.send()
        val stop = shadowOf(app).nextStartedService
        assertNotNull(stop)
        service.get().onStartCommand(stop, 0, 2)
        waitFor("end") { app.chat.state.value.answering == null }
        assertEquals("Stopped.", app.chat.state.value.messages.last().problem)
        shadowOf(Looper.getMainLooper()).idleFor(java.time.Duration.ofSeconds(1))
        assertTrue(shadowOf(service.get()).isStoppedBySelf)
        assertTrue("no notice about an answer that the user has stopped", notifications.allNotifications.none { it.actions == null })
        service.destroy()
        Unit
    }

    @Test fun closingTheAppFreesTheMemory() {
        ActivityScenario.launch(MainActivity::class.java).use { waitFor("engine") { app.fake.state.value is EngineState.Ready } }
        waitFor("closed") { app.fake.state.value is EngineState.Off }
    }

    @Test fun wrongFile() {
        app.deleteModel()
        assertFalse(ModelFile.file(app).exists())
        val junk = File(app.cacheDir, "junk.strata").apply { writeBytes(ByteArray(100_000)) }
        app.model.import(Uri.fromFile(junk))
        waitFor("message") { (app.model.state.value as? ModelState.Missing)?.message != null }
        val message = (app.model.state.value as ModelState.Missing).message!!
        assertTrue(message, message.startsWith("This is not the right file, or it is damaged"))
        assertEquals(emptyList<String>(), app.filesDir.list()!!.filter { it.contains(".strata") })
        assertTrue("the file of the user is still there", junk.length() == 100_000L)
    }

    @Test fun fullStorage() {
        app.deleteModel()
        ShadowStatFs.registerStats(app.filesDir, 10_000_000, 2_000_000, 2_000_000)                    // 8.2 GB free
        app.model.download()
        assertEquals(ModelState.Missing(0, "Not enough free storage: please free up another 3.4 GB."), app.model.state.value)
        assertNull(shadowOf(app).nextStartedService)
    }
}
