package it.zonos3tts;

import android.content.Context;

import java.io.File;
import java.io.FileWriter;

/** Diagnostic log (debug.log): the app's private folder plus a mirror on app-specific
 *  external storage, so a release build can be read over adb. Rotates at 4 MB. */
final class Diag {
    private static final long MAX_BYTES = 4 * 1024 * 1024;
    static final String FILE = "debug.log";
    private static final Object LOCK = new Object();
    private static volatile boolean enabled = true;

    static void setEnabled(boolean on) { enabled = on; }

    static boolean isEnabled() { return enabled; }

    static File internalFile(Context ctx) { return new File(ctx.getFilesDir(), FILE); }

    static File externalFile(Context ctx) {
        final File ext = ctx.getExternalFilesDir(null);
        return ext == null ? null : new File(ext, FILE);
    }

    static void log(Context ctx, String msg) {
        if (!enabled) return;
        final String line = System.currentTimeMillis() + " " + msg + "\n";
        synchronized (LOCK) {
            append(internalFile(ctx), line);
            final File ext = externalFile(ctx);
            if (ext != null) append(ext, line);
        }
    }

    private static void append(File f, String line) {
        try {
            if (f.length() > MAX_BYTES) {
                final File old = new File(f.getPath() + ".1");
                old.delete();
                f.renameTo(old);
            }
            try (FileWriter w = new FileWriter(f, true)) { w.write(line); }
        } catch (Exception ignored) {
            // logging must never break synthesis
        }
    }

    static void clear(Context ctx) {
        for (File f : new File[]{internalFile(ctx), externalFile(ctx),
                new File(Models.dir(ctx).getParentFile(), "timing.log")}) {
            if (f == null) continue;
            f.delete();
            new File(f.getPath() + ".1").delete();
        }
    }
}
