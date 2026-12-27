package it.zonos3tts;

import android.app.Activity;
import android.app.DownloadManager;
import android.content.Intent;
import android.net.Uri;
import android.os.Bundle;
import android.view.View;
import android.widget.LinearLayout;
import android.widget.RadioGroup;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

import java.io.File;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** Setup and control screen: engine mode (CPU/NPU), voices (default pick + import),
 *  model downloads, diagnostics. The UI is built in code on Material3. */
public class MainActivity extends Activity {
    private static final int REQ_IMPORT = 41;

    private LinearLayout cards;
    private TextView status;

    @Override protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        final LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setPadding(Ui.dp(this, 28), Ui.dp(this, 32), Ui.dp(this, 28), Ui.dp(this, 24));

        Ui.title(this, root, getString(R.string.app_name), 30f, getColor(R.color.brand_primary));
        status = new TextView(this);
        status.setTextSize(14f);
        status.setPadding(0, Ui.dp(this, 6), 0, Ui.dp(this, 8));
        root.addView(status);

        final ScrollView scroll = new ScrollView(this);
        cards = new LinearLayout(this);
        cards.setOrientation(LinearLayout.VERTICAL);
        scroll.addView(cards);
        root.addView(scroll, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));
        setContentView(root);
    }

    @Override protected void onResume() {
        super.onResume();
        // app visible: startForegroundService is allowed — brings the FGS back after a
        // vendor-ROM process kill without waiting for a synthesis request
        try {
            startForegroundService(new Intent(this, ZonosTtsService.class));
        } catch (Throwable ignored) {}
        requestBatteryExemption();
        rebuild();
        new Thread(this::refreshEngineState, "status").start();
    }

    private void requestBatteryExemption() {
        try {
            final android.os.PowerManager pm = (android.os.PowerManager) getSystemService(POWER_SERVICE);
            if (pm != null && !pm.isIgnoringBatteryOptimizations(getPackageName())) {
                startActivity(new Intent(
                        android.provider.Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS,
                        android.net.Uri.parse("package:" + getPackageName())));
            }
        } catch (Throwable ignored) {}
    }

    // ---------------------------------------------------------------- cards

    private void rebuild() {
        cards.removeAllViews();
        // the card builders attach themselves to `cards` (Ui.card adds the card)
        engineCard();
        voicesCard();
        modelsCard();
        helpCard();
    }

    /** Engine card: vocoder mode switch (CPU / NPU-DSP) and the self-test entry point. */
    private View engineCard() {
        final LinearLayout card = Ui.card(this, cards, getString(R.string.card_engine));
        final boolean npu = Settings.npuRequested(this);
        Ui.caption(this, card, getString(R.string.engine_caption));
        Ui.switchRow(this, card, getString(R.string.npu_switch), npu, (b, on) -> {
            Settings.setNpuRequested(this, on);
            Diag.log(this, "settings: npu " + (on ? "on" : "off") + " -> reload");
            try {
                final Intent i = new Intent(this, ZonosTtsService.class).setAction(ZonosTtsService.ACTION_RELOAD);
                startForegroundService(i);
            } catch (Throwable ignored) {}
            toast(on ? getString(R.string.npu_applying) : getString(R.string.cpu_applied));
            cards.postDelayed(this::rebuildSafe, 1200);
        });
        final String npuLine;
        if (!npu) npuLine = getString(R.string.npu_status_off);
        else if (Models.npuComplete(this)) npuLine = getString(R.string.npu_status_on);
        else npuLine = getString(R.string.npu_missing);
        final TextView st = Ui.caption(this, card, npuLine);
        st.setTextSize(12f);
        st.setPadding(0, 0, 0, Ui.dp(this, 6));
        Ui.button(this, card, getString(R.string.test_engine), v ->
                startActivity(new Intent(this, TestActivity.class)));
        return card;
    }

    /** Voices card: default-voice picker (grouped by language) + import for cloned voices. */
    private View voicesCard() {
        final LinearLayout card = Ui.card(this, cards, getString(R.string.card_voices));
        final VoiceCatalog cat = VoiceCatalog.load(this, Models.activeDir(this));
        Ui.caption(this, card, getString(R.string.voices_pick_hint));

        final String current = defaultVoiceName(cat);
        final RadioGroup group = new RadioGroup(this);
        group.setOrientation(RadioGroup.VERTICAL);
        // group by language for readability; custom (cloned) voices come first per language
        final Map<String, List<VoiceCatalog.Voice>> byLang = new LinkedHashMap<>();
        for (VoiceCatalog.Voice v : cat.voices) {
            final VoiceCatalog.Lang l = VoiceCatalog.lang(
                    v.language(null, cat.deviceLang) != null ? v.language(null, cat.deviceLang) : "en_us");
            final String key = v.lang == null ? getString(R.string.lang_unknown)
                    : (l != null ? l.label : v.lang);
            List<VoiceCatalog.Voice> bucket = byLang.get(key);
            if (bucket == null) { bucket = new java.util.ArrayList<>(); byLang.put(key, bucket); }
            bucket.add(v);
        }
        int idSeed = 1000;
        for (Map.Entry<String, List<VoiceCatalog.Voice>> e : byLang.entrySet()) {
            Ui.section(this, group, e.getKey());
            for (VoiceCatalog.Voice v : e.getValue()) {
                final int rid = idSeed++;
                final com.google.android.material.radiobutton.MaterialRadioButton rb =
                        Ui.radioRow(this, group, v.describe(), v.name.equals(current), 12);
                rb.setId(rid);
                rb.setOnCheckedChangeListener((b, on) -> {
                    if (!on) return;
                    Settings.setDefaultVoiceName(this, v.name);
                    Diag.log(this, "settings: default voice -> " + v.name);
                    toast(getString(R.string.voice_default_set, v.label));
                    // the next request switches voices (one prefix re-prefill, ~2-4 s)
                });
            }
        }
        card.addView(group);
        if (cat.voices.isEmpty()) Ui.caption(this, card, getString(R.string.no_voices));
        Ui.button(this, card, getString(R.string.import_voice), v -> {
            final Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT)
                    .addCategory(Intent.CATEGORY_OPENABLE).setType("*/*");
            try {
                startActivityForResult(Intent.createChooser(i, getString(R.string.import_voice)), REQ_IMPORT);
            } catch (Throwable t) {
                toast(getString(R.string.import_err));
            }
        });
        final TextView hint = Ui.caption(this, card, getString(R.string.custom_voice_hint));
        hint.setTextSize(12f);
        return card;
    }

    private String defaultVoiceName(VoiceCatalog cat) {
        final String pref = Settings.defaultVoiceName(this);
        if (!pref.isEmpty() && cat.find(pref) != null) return pref;
        final VoiceCatalog.Voice v = cat.initial();
        return v != null ? v.name : "";
    }

    private android.view.ViewGroup modelsCard() {
        final LinearLayout card = Ui.card(this, cards, getString(R.string.card_models));
        final Models.Location loc = Models.locate(this);
        final String bb = loc.backbone == null ? "missing"
                : loc.backbone.getName() + " (" + mb(loc.backbone.length()) + " MB)";
        final String voc = loc.vocoder == null ? "missing"
                : loc.vocoder.getName() + " (" + mb(loc.vocoder.length()) + " MB, "
                + (loc.vocoderOnnx ? "ONNX" : "ggml") + ")";
        Ui.caption(this, card, "Backbone: " + bb);
        Ui.caption(this, card, "Vocoder: " + voc);
        Ui.caption(this, card, "Folder: " + Models.dir(this).getPath());
        if (Models.npuComplete(this)) {
            final TextView n = Ui.caption(this, card, getString(R.string.npu_models_ok));
            n.setTextSize(12f);
        }

        if (!loc.complete()) {
            Ui.caption(this, card, " ");
            Ui.caption(this, card, getString(R.string.models_missing_hint));
            Ui.button(this, card, getString(R.string.download_backbone),
                    v -> toast(download(ModelDownloader.BACKBONE)));
            if (ModelDownloader.queued(this, ModelDownloader.BACKBONE.outName))
                Ui.caption(this, card, downloadProgress(ModelDownloader.BACKBONE));
            Ui.button(this, card, getString(R.string.download_vocoder),
                    v -> {
                        toast(download(ModelDownloader.VOCODER_PROTO));
                        toast(download(ModelDownloader.VOCODER));
                    });
            if (ModelDownloader.queued(this, ModelDownloader.VOCODER.outName))
                Ui.caption(this, card, downloadProgress(ModelDownloader.VOCODER));
        }
        Ui.button(this, card, getString(R.string.open_system_tts_settings),
                v -> startActivity(new Intent("com.android.settings.TTS_SETTINGS")
                        .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)));
        return card;
    }

    private String download(ModelDownloader.Item item) {
        if (ModelDownloader.finished(this, item)) return "Already present: " + item.outName;
        final String msg = ModelDownloader.download(this, item);
        cards.postDelayed(this::rebuildSafe, 1500);
        return msg;
    }

    private String downloadProgress(ModelDownloader.Item item) {
        final DownloadManager dm = (DownloadManager) getSystemService(DOWNLOAD_SERVICE);
        if (dm == null) return "";
        try (android.database.Cursor c = dm.query(new DownloadManager.Query()
                .setFilterById(getSharedPreferences("downloads", MODE_PRIVATE)
                        .getLong(item.outName, -1)))) {
            if (c == null || !c.moveToFirst()) return "";
            final int status = c.getInt(c.getColumnIndexOrThrow(DownloadManager.COLUMN_STATUS));
            if (status != DownloadManager.STATUS_RUNNING && status != DownloadManager.STATUS_PAUSED) return "";
            final long soFar = c.getLong(c.getColumnIndexOrThrow(DownloadManager.COLUMN_BYTES_DOWNLOADED_SO_FAR));
            final long total = c.getLong(c.getColumnIndexOrThrow(DownloadManager.COLUMN_TOTAL_SIZE_BYTES));
            final int pct = total > 0 ? (int) (100 * soFar / total) : 0;
            return item.outName + ": " + pct + "% (" + mb(soFar) + " / " + mb(total) + " MB)";
        }
    }

    private android.view.ViewGroup helpCard() {
        final LinearLayout card = Ui.card(this, cards, getString(R.string.card_diagnostics));
        Ui.button(this, card, getString(R.string.show_diagnostics), v -> showDiagnostics());
        Ui.button(this, card, getString(R.string.clear_diagnostics),
                v -> {
                    Diag.clear(this);
                    toast("Diagnostics cleared");
                });
        Ui.button(this, card, getString(R.string.battery_settings),
                v -> startActivity(new Intent(
                        android.provider.Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS,
                        android.net.Uri.parse("package:" + getPackageName()))));
        final TextView foot = Ui.caption(this, card, getString(R.string.help_footer));
        foot.setTextSize(12f);
        return card;
    }

    // ---------------------------------------------------------------- import (clone)

    @Override protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode != REQ_IMPORT || resultCode != RESULT_OK || data == null || data.getData() == null) return;
        importVoice(data.getData());
    }

    /** Copies the picked reference-codes file into voices/&lt;device language&gt;/ of the models folder. */
    private void importVoice(Uri uri) {
        try {
            String name = new File(uri.getPath() == null ? "" : uri.getPath()).getName();
            if (name == null || name.isEmpty()) name = "voice";
            final int cut = name.indexOf('?');                       // strip content-provider suffixes
            if (cut > 0) name = name.substring(0, cut);
            name = name.replaceAll("[^A-Za-z0-9_.-]", "_");
            if (name.endsWith(".codes.npy")) name = name.substring(0, name.length() - ".codes.npy".length());
            else if (name.endsWith(".npy")) name = name.substring(0, name.length() - ".npy".length());
            if (name.isEmpty()) name = "voice";

            final VoiceCatalog cat = VoiceCatalog.load(this, Models.activeDir(this));
            final File dir = new File(Models.activeDir(this),
                    new File("voices", cat.deviceLang != null ? cat.deviceLang : "it").getPath());
            dir.mkdirs();
            final File dst = new File(dir, name + ".codes.npy");
            try (InputStream in = getContentResolver().openInputStream(uri);
                 OutputStream out = new java.io.FileOutputStream(dst)) {
                final byte[] buf = new byte[64 * 1024];
                for (int n; (n = in.read(buf)) > 0; ) out.write(buf, 0, n);
            }
            if (dst.length() < 1000) {                                // sanity: codes files are KB-sized
                dst.delete();
                toast(getString(R.string.import_err));
                return;
            }
            Diag.log(this, "voice imported: " + dst.getPath());
            toast(getString(R.string.import_ok, name));
            Settings.setDefaultVoiceName(this,
                    name.toLowerCase(java.util.Locale.ROOT).replaceAll("[^a-z0-9]+", "-"));
            rebuild();
        } catch (Throwable t) {
            Diag.log(this, "import failed: " + t);
            toast(getString(R.string.import_err));
        }
    }

    // ---------------------------------------------------------------- misc

    private void rebuildSafe() {
        try {
            rebuild();
        } catch (Throwable ignored) {}
    }

    private void showDiagnostics() {
        final StringBuilder sb = new StringBuilder();
        for (String name : new String[]{"debug.log", "timing.log"}) {
            final File ext = getExternalFilesDir(null);
            File f = ext == null ? null : new File(ext, name);
            if (f == null || !f.isFile()) f = new File(getFilesDir(), name);
            sb.append("--- ").append(name).append(" (").append(f.getPath()).append(")\n");
            sb.append(Ui.tail(f, 12000));
            sb.append('\n');
        }
        final TextView tv = new TextView(this);
        tv.setTextSize(11f);
        tv.setTextIsSelectable(true);
        tv.setText(sb.length() == 0 ? "no logs yet" : sb.toString());
        final ScrollView sc = new ScrollView(this);
        sc.addView(tv);
        new android.app.AlertDialog.Builder(this)
                .setTitle(R.string.card_diagnostics)
                .setView(sc)
                .setPositiveButton(android.R.string.ok, null)
                .show();
    }

    private void refreshEngineState() {
        final VoiceCatalog cat = VoiceCatalog.load(this, Models.activeDir(this));
        final String pref = defaultVoiceName(cat);
        final VoiceCatalog.Voice v = pref.isEmpty() ? null : cat.find(pref);
        final String state = cat.voices.size() + " voices; default: "
                + (v != null ? v.label : "-")
                + "; vocoder: " + (Settings.npuRequested(this) ? "NPU" : "CPU");
        runOnUiThread(() -> status.setText(state));
    }

    private void toast(String s) { Toast.makeText(this, s, Toast.LENGTH_LONG).show(); }

    private static long mb(long bytes) { return bytes / 1_000_000; }
}
