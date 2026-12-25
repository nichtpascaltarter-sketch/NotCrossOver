package local.strata.tablet

import android.app.ApplicationExitInfo
import local.strata.tablet.engine.EngineClient
import local.strata.tablet.engine.EngineClient.Companion.MAX_CHARS
import local.strata.tablet.engine.PromptMessage
import local.strata.tablet.engine.Role
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class EngineClientTest {
    private fun m(role: Role, id: Long, length: Int) = PromptMessage(role, id, "x".repeat(length))

    @Test fun shortHistoriesStayAsTheyAre() {
        val h = listOf(m(Role.System, 0, 10), m(Role.User, 1, 10), m(Role.Assistant, 2, 10), m(Role.User, 3, 10))
        assertEquals(h, EngineClient.limited(h))
        assertEquals(h.drop(1), EngineClient.limited(h.drop(1)))
        assertEquals(h.takeLast(1), EngineClient.limited(h.takeLast(1)))
    }

    @Test fun longHistoriesLoseTheirOldestMessages() {
        val system = m(Role.System, 0, 1000)
        val h = listOf(system) + List(40) { m(if (it % 2 == 0) Role.User else Role.Assistant, it + 1L, 20_000) } + m(Role.User, 41, 50)
        val r = EngineClient.limited(h)
        assertEquals(system, r.first())
        assertEquals(h.takeLast(r.size - 1), r.drop(1))
        assertTrue(r.drop(1).sumOf { it.text.length } in MAX_CHARS - 20_000..MAX_CHARS)
        // a single message that is too long is still sent, the engine shortens or refuses it
        val one = listOf(m(Role.User, 1, 100), m(Role.Assistant, 2, 100), m(Role.User, 3, MAX_CHARS + 5))
        assertEquals(one.takeLast(1), EngineClient.limited(one))
    }

    @Test fun reasons() {
        assertTrue(EngineClient.explain(ApplicationExitInfo.REASON_LOW_MEMORY, 0, null).contains("short of memory"))
        assertTrue(EngineClient.explain(ApplicationExitInfo.REASON_SIGNALED, 9, null).contains("short of memory"))
        assertTrue(EngineClient.explain(ApplicationExitInfo.REASON_OTHER, 0, "MemoryLimiter:AnonSwap").contains("memory limit"))
        assertEquals("The engine crashed (signal 11).", EngineClient.explain(ApplicationExitInfo.REASON_CRASH_NATIVE, 11, null))
        assertEquals("The engine process has ended.", EngineClient.explain(null, 0, null))
    }
}
