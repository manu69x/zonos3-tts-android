package it.zonos3tts;

import android.app.DownloadManager;
import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.database.Cursor;
import android.net.Uri;
import android.os.Environment;

import java.io.File;

/** Fetches the model files into the app's external models folder with DownloadManager
 *  (no storage permission: the destination is app-specific external storage).
 *
 *  Files land next to the ones a user can push over adb, so both setup paths are
 *  equivalent to the engine:
 *    adb push backbone-ptq.gguf /sdcard/Android/data/it.zonos3tts/files/models/
 */
final class ModelDownloader {

    static final class Item {
        final String url;        // Hugging Face resolve URL
        final long bytes;        // expected size, for the sanity check on completion
        final String outName;    // file name inside the models folder

        Item(String url, long bytes, String outName) {
            this.url = url;
            this.bytes = bytes;
            this.outName = outName;
        }
    }

    // The Zonos3-Mini release files on Hugging Face (Apache-2.0), plus the vocoder
    // ONNX export quantized for ONNX Runtime (see README, "Model files").
    static final Item BACKBONE = new Item(
            "https://huggingface.co/Zyphra/ZONOS3-Mini/resolve/main/gguf/backbone-ptq.gguf",
            663_150_624L, "backbone-ptq.gguf");
    static final Item VOCODER = new Item(
            "https://github.com/manu69x/zonos3-tts-android/releases/download/v0.1.0-alpha/zonos3-vocoder.onnx.data",
            382_358_648L, "zonos3-vocoder.onnx.data");
    static final Item VOCODER_PROTO = new Item(
            "https://github.com/manu69x/zonos3-tts-android/releases/download/v0.1.0-alpha/zonos3-vocoder.onnx",
            374_665L, "zonos3-vocoder.onnx");

    static File modelsDir(Context ctx) {
        final File ext = ctx.getExternalFilesDir(null);
        return ext == null ? new File(ctx.getFilesDir(), "models") : new File(ext, "models");
    }

    static boolean have(Context ctx, String name) {
        final File f = new File(modelsDir(ctx), name);
        return f.isFile() && f.length() > 0;
    }

    static boolean queued(Context ctx, String outName) {
        final long id = id(ctx, outName);
        if (id < 0) return false;
        final DownloadManager dm = (DownloadManager) ctx.getSystemService(Context.DOWNLOAD_SERVICE);
        if (dm == null) return false;
        try (Cursor c = dm.query(new DownloadManager.Query().setFilterById(id))) {
            if (c == null || !c.moveToFirst()) return false;
            final int status = c.getInt(c.getColumnIndexOrThrow(DownloadManager.COLUMN_STATUS));
            return status == DownloadManager.STATUS_RUNNING
                    || status == DownloadManager.STATUS_PENDING
                    || status == DownloadManager.STATUS_PAUSED;
        }
    }

    private static long id(Context ctx, String outName) {
        return ctx.getSharedPreferences("downloads", Context.MODE_PRIVATE).getLong(outName, -1);
    }

    /** Starts (or resumes) a download; returns a human-readable state. */
    static String download(Context ctx, Item item) {
        final DownloadManager dm = (DownloadManager) ctx.getSystemService(Context.DOWNLOAD_SERVICE);
        if (dm == null) return "Download manager unavailable";
        modelsDir(ctx).mkdirs();
        final DownloadManager.Request req = new DownloadManager.Request(Uri.parse(item.url))
                .setTitle(item.outName)
                .setDescription("zonos3-tts model")
                .setNotificationVisibility(DownloadManager.Request.VISIBILITY_VISIBLE)
                .setAllowedOverRoaming(false)
                .setDestinationInExternalFilesDir(ctx, null,
                        new File("models", item.outName).getPath());
        final long id = dm.enqueue(req);
        ctx.getSharedPreferences("downloads", Context.MODE_PRIVATE)
                .edit().putLong(item.outName, id).apply();
        return "Download queued (" + (item.bytes / 1_000_000) + " MB): " + item.outName;
    }

    /** True when the file arrived complete; a truncated leftover is deleted. */
    static boolean finished(Context ctx, Item item) {
        final File f = new File(modelsDir(ctx), item.outName);
        if (!f.isFile()) return false;
        if (f.length() >= item.bytes * 99 / 100) return true;
        f.delete();
        return false;
    }

    /** Moves a manually downloaded file from the public Downloads folder into models/. */
    static String adoptFromDownloads(Context ctx, String name) {
        final File src = new File(Environment.getExternalStoragePublicDirectory(
                Environment.DIRECTORY_DOWNLOADS), name);
        if (!src.isFile()) return name + " not found in Downloads";
        final File dst = new File(modelsDir(ctx), name);
        if (src.renameTo(dst)) return "Moved " + name + " into the models folder";
        return "Could not move " + name + " (copy it manually over adb)";
    }

    /** Keeps the queued ids across reboot-free restarts; nothing to clean up. */
    static final class Receiver extends BroadcastReceiver {
        @Override public void onReceive(Context ctx, Intent intent) { /* statuses are polled */ }
    }
}
