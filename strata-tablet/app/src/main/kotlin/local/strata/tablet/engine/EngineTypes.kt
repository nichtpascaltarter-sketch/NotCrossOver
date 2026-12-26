package local.strata.tablet.engine

/** What Native.stats() reports. */
data class EngineStats(
    val expertsInRam: Int, val experts: Int,
    val expertBytesInRam: Long, val expertBytes: Long, val budgetBytes: Long,
    val hits: Long, val misses: Long,
    val readBytes: Long, val stallMillis: Long, val droppedBySystem: Long,
    val threads: Int, val tunedThreads: Int,
    val context: Int, val maxContext: Int,
    val hotBytes: Long,
    val ram: Long, val ramAvailable: Long, val swap: Long, val swapFree: Long,
) {
    /** How much of the whole model is in RAM, 0..1. */
    val inRam: Float get() = if (expertBytes <= 0) 0f else ((hotBytes + expertBytesInRam).toDouble() / (hotBytes + expertBytes)).toFloat()

    companion object {
        fun of(v: LongArray): EngineStats? = if (v.size < 19) null else EngineStats(
            v[0].toInt(), v[1].toInt(), v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10].toInt(), v[11].toInt(), v[12].toInt(), v[13].toInt(), v[14], v[15], v[16], v[17], v[18],
        )
    }
}

enum class Role { System, User, Assistant }

data class PromptMessage(val role: Role, val id: Long, val text: String)

/** "Thinking effort level" of the model. */
enum class Thinking(val effort: Double) { Off(0.0), Low(0.2), Medium(0.7), High(0.9) }

data class AnswerOptions(
    val thinking: Thinking = Thinking.Low,
    val thinkingLimit: Int = 0,
    val temperature: Double = 1.0,
    val topP: Double = 1.0,
    val topK: Int = 64,
) {
    fun toArray() = doubleArrayOf(thinking.effort, thinkingLimit.toDouble(), 0.0, temperature, topP, 0.0, topK.toDouble())
}

enum class End { Finished, Stopped, ContextFull, Limit }

data class AnswerInfo(
    val end: End,
    val promptTokens: Int, val reusedTokens: Int, val newTokens: Int, val thinkingTokens: Int, val droppedMessages: Int,
    val promptSeconds: Double, val answerSeconds: Double,
) {
    val tokensPerSecond: Double get() = if (answerSeconds > 0) newTokens / answerSeconds else 0.0

    companion object {
        fun of(v: DoubleArray) = AnswerInfo(
            End.entries.getOrElse(v[0].toInt()) { End.Finished }, v[1].toInt(), v[2].toInt(), v[3].toInt(), v[4].toInt(), v[5].toInt(), v[6], v[7],
        )
    }
}

sealed interface AnswerEvent {
    /** The engine reads the prompt. */
    data class Reading(val done: Int, val total: Int) : AnswerEvent
    data class Text(val thinking: Boolean, val text: String) : AnswerEvent
    data class Done(val info: AnswerInfo) : AnswerEvent
    data class Failed(val message: String, val engineClosed: Boolean) : AnswerEvent
}

sealed interface EngineState {
    data object Off : EngineState
    data class Opening(val progress: Float) : EngineState
    data object Ready : EngineState
    /** closed = Android or a crash has ended the engine process. */
    data class Failed(val message: String, val closed: Boolean) : EngineState
}

data class EngineConfig(val path: String, val context: Int, val threads: Int, val tunedThreads: Int, val cacheBytes: Long)
