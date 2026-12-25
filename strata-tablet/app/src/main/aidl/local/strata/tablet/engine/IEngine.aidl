package local.strata.tablet.engine;

import local.strata.tablet.engine.IEngineListener;

interface IEngine {
    void listen(IEngineListener listener);
    void open(String path, int context, int threads, int tunedThreads, long cacheBytes);
    // text: all messages in UTF-8, one after the other; lengths: bytes of each message
    void answer(long request, in int[] roles, in long[] ids, in byte[] text, in int[] lengths, long answerId, in double[] options);
    void stop(long request);
    void answerNow(long request);
    void configure(int threads, long cacheBytes);
    void visible(boolean on);
    long[] stats();
    void quit();
}
