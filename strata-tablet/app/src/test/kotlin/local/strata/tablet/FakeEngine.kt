package local.strata.tablet

import java.io.RandomAccessFile
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.flow
import local.strata.tablet.data.ModelFile
import local.strata.tablet.engine.AnswerEvent
import local.strata.tablet.engine.AnswerInfo
import local.strata.tablet.engine.AnswerOptions
import local.strata.tablet.engine.End
import local.strata.tablet.engine.Engine
import local.strata.tablet.engine.EngineConfig
import local.strata.tablet.engine.EngineState
import local.strata.tablet.engine.EngineStats
import local.strata.tablet.engine.PromptMessage

/** Answers with what the test tells it to. */
class FakeEngine : Engine {
    class Request(val history: List<PromptMessage>, val answerId: Long, val options: AnswerOptions) {
        val events = Channel<AnswerEvent>(Channel.UNLIMITED)
        fun text(t: String, thinking: Boolean = false) = events.trySend(AnswerEvent.Text(thinking, t))
        fun done(end: End = End.Finished) = events.trySend(AnswerEvent.Done(AnswerInfo(end, 431, 120, 87, 0, 0, 4.2, 9.1)))
    }

    override val state = MutableStateFlow<EngineState>(EngineState.Off)
    val starts = mutableListOf<EngineConfig>()
    val requests = mutableListOf<Request>()
    var stops = 0
    var answerNows = 0
    var shown: Boolean? = null
    var opensAtOnce = true
    var stats = EngineStats(2611, 3072, 7_310_000_000, 8_600_000_000, 7_400_000_000, 0, 0, 0, 0, 0, 4, 5, 512, 8192, 1_040_000_000, 15_700_000_000, 8_900_000_000, 17_100_000_000, 12_300_000_000)

    override fun start(config: EngineConfig) {
        starts += config
        if (state.value !is EngineState.Ready) state.value = if (opensAtOnce) EngineState.Ready else EngineState.Opening(0.43f)
    }

    override fun shutDown() { state.value = EngineState.Off }
    override fun configure(threads: Int, cacheBytes: Long) {}
    override fun visible(on: Boolean) { shown = on }
    override suspend fun stats(): EngineStats? = if (state.value is EngineState.Ready) stats else null
    override fun answerNow() { answerNows++ }

    override fun stop() {
        stops++
        requests.last().done(End.Stopped)
    }

    override fun answer(history: List<PromptMessage>, answerId: Long, options: AnswerOptions): Flow<AnswerEvent> = flow {
        val r = Request(history, answerId, options)
        requests += r
        for (e in r.events) {
            emit(e)
            if (e is AnswerEvent.Done || e is AnswerEvent.Failed) break
        }
    }
}

/** The app without the native engine; the model file is an empty one of the right size. */
class TestApp : App() {
    val fake = FakeEngine()
    override fun createEngine(): Engine = fake

    override fun onCreate() {
        RandomAccessFile(ModelFile.file(this), "rw").use { it.setLength(ModelFile.SIZE) }
        ModelFile.setReady(this)
        super.onCreate()
    }
}
