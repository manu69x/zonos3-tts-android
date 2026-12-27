package it.zonos3tts;

import android.content.Context;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;

/** NPU (Qualcomm Hexagon DSP) vocoder setup shared by the service, the setup screen and
 *  the self-test: extracts the DSP skeleton from assets and initializes the QNN runtime. */
final class Npu {
    private static final String SKEL_ASSET = "qnn/libQnnHtpV79Skel.so";
    private static final String SKEL_NAME = "libQnnHtpV79Skel.so";

    private Npu() {}

    /** The Hexagon skeleton ships in assets (a non-ARM ELF cannot live in jniLibs);
     *  the DSP loads it from the app's private dir at context-restore time. */
    static File skelDir(Context ctx) {
        try {
            final File dir = new File(ctx.getFilesDir(), "qnn");
            final File dst = new File(dir, SKEL_NAME);
            if (!dst.isFile() || dst.length() == 0) {
                dir.mkdirs();
                try (InputStream in = ctx.getAssets().open(SKEL_ASSET);
                     FileOutputStream out = new FileOutputStream(dst)) {
                    final byte[] buf = new byte[64 * 1024];
                    for (int n; (n = in.read(buf)) > 0; ) out.write(buf, 0, n);
                }
            }
            return dst.isFile() && dst.length() > 0 ? dst.getParentFile() : null;
        } catch (Throwable t) {
            Diag.log(ctx, "npu skel extract failed: " + t);
            return null;
        }
    }

    /** Initializes the QNN runtime and applies the current NPU setting to the engine.
     *  Returns "" on success, an error description otherwise ("disabled" = switch is off). */
    static String prepare(ZonosEngine engine, Context ctx) {
        if (!Settings.npuRequested(ctx)) return "disabled";
        if (!Models.npuComplete(ctx)) return "context binaries missing in models/npu";
        final File skel = skelDir(ctx);
        final String libDir = ctx.getApplicationInfo().nativeLibraryDir;
        final String adsp = (skel != null ? skel.getPath() + ";" : "") + libDir;
        final String err = engine.prepareNpu(libDir, adsp, Models.npuDir(ctx).getPath());
        if (err.isEmpty()) engine.setNpuMode(true);
        return err;
    }
}
