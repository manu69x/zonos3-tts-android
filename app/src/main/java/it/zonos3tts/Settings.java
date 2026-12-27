package it.zonos3tts;

import android.content.Context;

/** User settings (SharedPreferences "settings"): engine mode and default voice. */
final class Settings {
    private static final String KEY_MODE = "engine_mode";          // "cpu" | "npu"
    private static final String KEY_VOICE = "default_voice_name";  // Android voice name, or ""

    private Settings() {}

    static android.content.SharedPreferences p(Context c) {
        return c.getSharedPreferences("settings", Context.MODE_PRIVATE);
    }

    /** True when the user switched the vocoder to the NPU (DSP). The engine still falls
     *  back to the CPU vocoder automatically when the NPU is unavailable or fails. */
    static boolean npuRequested(Context c) { return "npu".equals(p(c).getString(KEY_MODE, "cpu")); }

    static void setNpuRequested(Context c, boolean on) {
        p(c).edit().putString(KEY_MODE, on ? "npu" : "cpu").apply();
    }

    /** The voice the engine keeps loaded: the user's pick, or "" (catalog default). */
    static String defaultVoiceName(Context c) { return p(c).getString(KEY_VOICE, ""); }

    static void setDefaultVoiceName(Context c, String name) {
        p(c).edit().putString(KEY_VOICE, name == null ? "" : name).apply();
    }
}
