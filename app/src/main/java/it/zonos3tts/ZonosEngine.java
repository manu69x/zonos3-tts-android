package it.zonos3tts;

/** JNI wrapper around the ZONOS3-Mini engine (one instance per process).
 *  init() loads the backbone and the first voice once (~1-4 s); every call is serialized
 *  natively, and the service keeps a single synthesis thread on top of that. */
public final class ZonosEngine {
    static { System.loadLibrary("zonos3tts"); }

    public static final int ERR_OK = 0;
    public static final int ERR_MODEL = -1;
    public static final int ERR_CODES = -2;
    public static final int ERR_VOCODER = -3;

    /** @param logPath         timing.log inside the app's files dir ("" = no log)
     *  @param externalLogPath mirror readable over adb from a release build ("" = none) */
    public final int init(String backbonePath, String codesPath, String logPath, String externalLogPath) {
        return nativeInit(backbonePath, codesPath, logPath, externalLogPath);
    }

    /** Loads another reference voice; the prefix cache is rebuilt on the next synthesis. */
    public final int setVoice(String codesPath) {
        return nativeSetVoice(codesPath);
    }

    /** @param language Zonos3 language code for text normalization ("it", "en_us", ...), or null
     *                  to feed the text as typed.
     *  @return f32 PCM in [-1,1] at sampleRate(), or null on failure. */
    public final float[] synthesize(String text, int maxFrames, String language) {
        return nativeSynthesize(text, maxFrames, language);
    }

    public final int sampleRate() { return nativeSampleRate(); }

    /** Engine state for the UI, e.g. "mmap=on;vocoder=npu;npu=ready;threads=4;rate=44100". */
    public final String info() { return nativeInfo(); }

    /** Loads the QNN runtime from {@code libDir} (ADSP_LIBRARY_PATH = {@code adspPath}) and
     *  the two DSP contexts from {@code npuDir} (models/npu). Returns "" on success, an
     *  error description otherwise. Takes ~0.3-1.1 s. */
    public final String prepareNpu(String libDir, String adspPath, String npuDir) {
        return nativePrepareNpu(libDir, adspPath, npuDir);
    }

    /** Use the DSP vocoder on the next syntheses (only effective after a successful prepareNpu;
     *  any runtime failure automatically falls back to the CPU vocoder). */
    public final void setNpuMode(boolean on) { nativeSetNpuMode(on); }

    /** One-line NPU state ("ready" / error description). */
    public final String npuState() { return nativeNpuState(); }

    /** Drops the prefix cache (frees its memory; the next sentence re-prefills). */
    public final void reset() { nativeReset(); }

    public final void free() { nativeFree(); }

    private native int nativeInit(String backbonePath, String codesPath, String logPath, String externalLogPath);
    private native int nativeSetVoice(String codesPath);
    private native float[] nativeSynthesize(String text, int maxFrames, String language);
    private native int nativeSampleRate();
    private native String nativeInfo();
    private native String nativePrepareNpu(String libDir, String adspPath, String npuDir);
    private native void nativeSetNpuMode(boolean on);
    private native String nativeNpuState();
    private native void nativeReset();
    private native void nativeFree();
}
