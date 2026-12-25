package local.strata.tablet.data

import android.content.Context
import android.content.SharedPreferences
import androidx.core.content.edit
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import local.strata.tablet.engine.Thinking

data class Settings(
    val thinking: Thinking = Thinking.Low,
    val temperature: Float = 1.0f,
    val instructions: String = "",
    val context: Int = 8192,
    /** GiB of RAM for the experts, 0 = automatic. */
    val cacheGb: Int = 0,
    /** 0 = automatic. */
    val threads: Int = 0,
    /** What the engine has measured to be fastest, 0 = not yet known. */
    val tunedThreads: Int = 0,
    val keepScreenOn: Boolean = true,
) {
    val cacheBytes: Long get() = cacheGb.toLong() shl 30

    companion object {
        val CONTEXTS = listOf(4096, 8192, 16384, 32768)
    }
}

class SettingsStore(context: Context) {
    private val prefs: SharedPreferences = context.getSharedPreferences("settings", Context.MODE_PRIVATE)
    private val flow = MutableStateFlow(load())
    val settings: StateFlow<Settings> = flow

    private fun load() = Settings(
        thinking = Thinking.entries.firstOrNull { it.name == prefs.getString("thinking", null) } ?: Settings().thinking,
        temperature = prefs.getFloat("temperature", 1f).coerceIn(0f, 2f),
        instructions = prefs.getString("instructions", "").orEmpty(),
        context = prefs.getInt("context", 8192).takeIf { it in Settings.CONTEXTS } ?: 8192,
        cacheGb = prefs.getInt("cacheGb", 0).coerceIn(0, 9),
        threads = prefs.getInt("threads", 0).coerceIn(0, 16),
        tunedThreads = prefs.getInt("tunedThreads", 0).coerceIn(0, 16),
        keepScreenOn = prefs.getBoolean("keepScreenOn", true),
    )

    fun update(change: (Settings) -> Settings) {
        val s = change(flow.value)
        if (s == flow.value) return
        flow.value = s
        prefs.edit {
            putString("thinking", s.thinking.name)
            putFloat("temperature", s.temperature)
            putString("instructions", s.instructions)
            putInt("context", s.context)
            putInt("cacheGb", s.cacheGb)
            putInt("threads", s.threads)
            putInt("tunedThreads", s.tunedThreads)
            putBoolean("keepScreenOn", s.keepScreenOn)
        }
    }
}
