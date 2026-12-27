package it.zonos3tts;

import android.content.Context;

import java.io.File;

/**
 * Where the model files live and how they are found.
 *
 * Everything sits in one folder: the backbone GGUF, the vocoder (ONNX export or ggml
 * decoder) and voices/&lt;language&gt;/&lt;Name&gt;.codes.npy. The app's private folder
 * (files/models) is preferred — f2fs, where the memory-mapped backbone is at its best — then
 * the app-specific external folder, which can be filled over adb without root:
 *   adb push backbone-ptq.gguf /sdcard/Android/data/it.zonos3tts/files/models/
 */
final class Models {

    static final String[] BACKBONES = {"backbone-ptq.gguf", "backbone-f16.gguf"};
    /** The ONNX vocoder: the published name, then the legacy one of earlier builds. */
    static final String[] VOCODER_ONNX = {"zonos3-vocoder.onnx", "zac_t112_fp16.onnx"};
    static final String VOCODER_GGUF = "zac-keep2.gguf";

    /** NPU (DSP) vocoder context binaries, in models/npu (Qualcomm QAIRT format, SoC-specific).
     *  Generated on-device from the vocoder ONNX with qnn-context-binary-generator; ~400 MB. */
    static final String NPU_DIR = "npu";
    static final String NPU_BACKBONE_CTX = "zac_sub9_rope.bin";
    static final String NPU_HEAD_CTX = "zac_head_v2.bin";

    /** What has been found, once the engine is located. */
    static final class Location {
        final File backbone;       // null when missing
        final File vocoder;        // null when missing
        final boolean vocoderOnnx;

        Location(File backbone, File vocoder, boolean vocoderOnnx) {
            this.backbone = backbone;
            this.vocoder = vocoder;
            this.vocoderOnnx = vocoderOnnx;
        }

        boolean complete() { return backbone != null && vocoder != null; }
    }

    static File dir(Context ctx) { return new File(ctx.getFilesDir(), "models"); }

    private static File externalDir(Context ctx) {
        final File ext = ctx.getExternalFilesDir(null);
        return ext == null ? null : new File(ext, "models");
    }

    /** The folder holding {@code name}, searched private first, then external. */
    static File folderContaining(Context ctx, String name) {
        final File priv = new File(dir(ctx), name);
        if (priv.isFile()) return dir(ctx);
        final File ext = externalDir(ctx);
        if (ext != null && new File(ext, name).isFile()) return ext;
        return null;
    }

    static File in(Context ctx, String name) {
        final File priv = new File(dir(ctx), name);
        if (priv.isFile()) return priv;
        final File ext = externalDir(ctx);
        if (ext != null && new File(ext, name).isFile()) return new File(ext, name);
        return null;
    }

    /** The models folder in use: the one with a backbone, else the private one. */
    static File activeDir(Context ctx) {
        for (String b : BACKBONES) {
            final File dir = folderContaining(ctx, b);
            if (dir != null) return dir;
        }
        return dir(ctx);
    }

    /** Looks for a backbone and a vocoder lying next to it (the native loader only searches there). */
    static Location locate(Context ctx) {
        for (String b : BACKBONES) {
            final File dir = folderContaining(ctx, b);
            if (dir == null) continue;
            for (String o : VOCODER_ONNX)
                if (new File(dir, o).isFile()) return new Location(new File(dir, b), new File(dir, o), true);
            if (new File(dir, VOCODER_GGUF).isFile())
                return new Location(new File(dir, b), new File(dir, VOCODER_GGUF), false);
            return new Location(new File(dir, b), null, false);
        }
        return new Location(null, null, false);
    }

    // ---------------------------------------------------------------- NPU contexts

    /** models/npu inside the first folder that holds both context binaries (private, then external). */
    static File npuDir(Context ctx) {
        final File priv = new File(new File(dir(ctx), NPU_DIR), NPU_BACKBONE_CTX);
        if (priv.isFile()) return new File(dir(ctx), NPU_DIR);
        final File ext = externalDir(ctx);
        if (ext != null && new File(new File(ext, NPU_DIR), NPU_BACKBONE_CTX).isFile())
            return new File(ext, NPU_DIR);
        return null;
    }

    /** True when both DSP contexts are present (the head context is checked by size sanity). */
    static boolean npuComplete(Context ctx) {
        final File d = npuDir(ctx);
        return d != null
                && new File(d, NPU_BACKBONE_CTX).isFile() && new File(d, NPU_BACKBONE_CTX).length() > 100_000_000
                && new File(d, NPU_HEAD_CTX).isFile() && new File(d, NPU_HEAD_CTX).length() > 10_000_000;
    }
}
