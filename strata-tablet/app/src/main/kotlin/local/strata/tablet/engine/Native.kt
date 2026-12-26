package local.strata.tablet.engine

interface OpenListener {
    fun progress(fraction: Float)
}

interface AnswerListener {
    fun reading(done: Int, total: Int)
    fun text(thinking: Boolean, utf8: ByteArray)
}

/** The C++ engine (engine/src/android/jni.cpp).  Only the ":engine" process loads it. */
object Native {
    init {
        System.loadLibrary("strata_tablet")
    }

    /** Returns a handle, throws IOException.  threads and cacheBytes: 0 = automatic. */
    @JvmStatic external fun open(path: String, vocab: ByteArray, maxContext: Int, threads: Int, tunedThreads: Int, cacheBytes: Long, listener: OpenListener?): Long
    @JvmStatic external fun close(handle: Long)

    /** Prepares an answer: call it before [answer], after that [stop] and [answerNow] work from any thread. */
    @JvmStatic external fun arm(handle: Long)
    @JvmStatic external fun stop(handle: Long)
    @JvmStatic external fun answerNow(handle: Long)

    @JvmStatic external fun configure(handle: Long, threads: Int, cacheBytes: Long)
    @JvmStatic external fun visible(handle: Long, on: Boolean)

    /**
     * roles: 0 system, 1 user, 2 assistant.  options: effort, thinkingLimit, maxNew, temperature, topP, minP, topK.
     * Returns end, promptTokens, reusedTokens, newTokens, thinkingTokens, droppedMessages, promptSeconds, answerSeconds.
     */
    @JvmStatic external fun answer(
        handle: Long, roles: IntArray, ids: LongArray, texts: Array<ByteArray>, answerId: Long, options: DoubleArray, listener: AnswerListener,
    ): DoubleArray?

    @JvmStatic external fun stats(handle: Long): LongArray
    @JvmStatic external fun kernels(): String
}
