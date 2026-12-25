package local.strata.tablet.engine;

oneway interface IEngineListener {
    // state: EngineService.OFF, OPENING, READY or FAILED
    void state(int state, float progress, String message);
    void reading(long request, int done, int total);
    void text(long request, boolean thinking, String text);
    // numbers: see Native.answer(); error is null if there was none
    void done(long request, in double[] numbers, String error);
}
