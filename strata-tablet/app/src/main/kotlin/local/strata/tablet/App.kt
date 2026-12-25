package local.strata.tablet

import android.app.Application
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch
import local.strata.tablet.data.ChatStore
import local.strata.tablet.data.ModelFile
import local.strata.tablet.data.Settings
import local.strata.tablet.data.SettingsStore
import local.strata.tablet.engine.Engine
import local.strata.tablet.engine.EngineClient
import local.strata.tablet.engine.EngineConfig
import local.strata.tablet.engine.EngineState
import local.strata.tablet.work.AnswerNotice
import local.strata.tablet.work.ModelRepository
import local.strata.tablet.work.ModelRepository.Companion.gigabytes
import local.strata.tablet.work.ModelState
import local.strata.tablet.work.Work
import local.strata.tablet.work.WorkService

open class App : Application() {
    val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    lateinit var settings: SettingsStore
        private set
    lateinit var model: ModelRepository
        private set
    lateinit var engine: Engine
        private set
    lateinit var chat: ChatController
        private set
    lateinit var work: StateFlow<Work?>
        private set
    private val visible = MutableStateFlow(false)

    protected open fun createEngine(): Engine = EngineClient(this)

    override fun onCreate() {
        super.onCreate()
        if (getProcessName().endsWith(":engine")) return            // that process only runs the model
        settings = SettingsStore(this)
        engine = createEngine()
        chat = ChatController(ChatStore(this), settings, engine, scope, startEngine = ::startEngine)
        model = ModelRepository(this, scope) { scope.launch { WorkService.start(this@App) } }
        work = combine(model.state, chat.state, visible) { m, c, v -> workOf(m, c, v) }.stateIn(scope, SharingStarted.Eagerly, null)
        scope.launch { work.collect { if (it == null && !visible.value) engine.visible(false) } }
        chat.onFinished = { title -> if (!visible.value) AnswerNotice.show(this, title) }
        // open the model as soon as it is there, not only with the first message
        scope.launch { model.state.collect { if (it is ModelState.Ready && visible.value) startEngine() } }
    }

    private fun workOf(m: ModelState, c: ChatState, visible: Boolean): Work? = when {
        m is ModelState.Downloading -> Work(
            getString(R.string.work_download), if (m.waiting) getString(R.string.waiting_for_network) else "${gigabytes(m.done)} / ${gigabytes(ModelFile.SIZE)}", percent(m.done),
            getString(R.string.pause), transfer = true,
        )
        m is ModelState.Importing -> Work(getString(R.string.work_import), "", percent(m.done), getString(R.string.cancel), transfer = true)
        m is ModelState.Checking -> Work(getString(R.string.work_check), "", percent(m.done), "", transfer = true)
        c.answering != null && !visible -> Work(getString(R.string.work_answer), "", null, getString(R.string.stop), transfer = false)
        else -> null
    }

    private fun percent(done: Long) = (done * 100 / ModelFile.SIZE).toInt()

    fun startEngine() {
        if (model.state.value !is ModelState.Ready) return
        val s = settings.settings.value
        engine.start(EngineConfig(ModelFile.file(this).path, s.context, s.threads, s.tunedThreads, s.cacheBytes))
    }

    fun changeSettings(change: (Settings) -> Settings) {
        val before = settings.settings.value
        settings.update(change)
        val now = settings.settings.value
        if (now.threads != before.threads || now.cacheGb != before.cacheGb) engine.configure(now.threads, now.cacheBytes)
        // another context length needs the model to be opened again
        if (now.context != before.context && chat.state.value.answering == null && engine.state.value !is EngineState.Off) startEngine()
    }

    /** The "Stop" button of the notification. */
    fun stopWork() {
        if (model.state.value.busy) model.stop() else chat.stop()
    }

    fun shown() {
        visible.value = true
        engine.visible(true)
        AnswerNotice.cancel(this)
        // Android may have ended the engine while the app was away
        if (engine.state.value is EngineState.Off || (engine.state.value as? EngineState.Failed)?.closed == true) startEngine()
    }

    fun hidden() {
        // an answer that is still being written goes on with a notification
        if (chat.state.value.answering != null) WorkService.start(this) else engine.visible(false)
        visible.value = false
    }

    /** The user has closed the app: give the memory of the model back. */
    fun closed() {
        if (chat.state.value.answering == null) engine.shutDown()
    }

    fun checkModel() {
        engine.shutDown()                                          // reading 10 GB next to a loaded model would push it out of the RAM anyway
        model.checkAgain()
    }

    fun deleteModel() {
        engine.shutDown()
        model.delete()
    }
}
