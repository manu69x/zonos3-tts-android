package it.zonos3tts;

import android.app.Activity;
import android.app.DownloadManager;
import android.content.Intent;
import android.os.Bundle;
import android.view.Gravity;
import android.view.View;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

import java.io.File;

/** Setup screen: model state, downloads, voices, diagnostics, links to the system settings. */
public class MainActivity extends Activity {
    private TextView status;
    private LinearLayout cards;
    private View cardModels, cardVoices, cardHelp;

    @Override protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        final LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setGravity(Gravity.CENTER_HORIZONTAL);
        root.setPadding(48, 48, 48, 48);

        final TextView title = new TextView(this);
        title.setText(R.string.app_name);
        title.setTextSize(24f);
        root.addView(title);

        status = new TextView(this);
        status.setTextSize(14f);
        status.setPadding(0, 24, 0, 24);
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

    // ---------------------------------------------------------------- UI

    private void rebuild() {
        cards.removeAllViews();
        cardModels = modelsCard();
        cards.addView(cardModels);
        cardVoices = voicesCard();
        cards.addView(cardVoices);
        cardHelp = helpCard();
        cards.addView(cardHelp);
    }

    private android.view.ViewGroup modelsCard() {
        final LinearLayout card = Ui.card(this, cards, getString(R.string.card_models));
        final Models.Location loc = Models.locate(this);
        final String bb = loc.backbone == null ? "missing"
                : loc.backbone.getName() + " (" + mb(loc.backbone.length()) + " MB)";
        final String voc = loc.vocoder == null ? "missing"
                : loc.vocoder.getName() + " (" + mb(loc.vocoder.length()) + " MB, "
                + (loc.vocoderOnnx ? "ONNX" : "ggml") + ")";
        addLine(card, "Backbone: " + bb);
        addLine(card, "Vocoder: " + voc);
        addLine(card, "Folder: " + Models.dir(this).getPath());

        if (!loc.complete()) {
            addLine(card, "");
            addLine(card, getString(R.string.models_missing_hint));
            Ui.button(this, card, getString(R.string.download_backbone),
                    v -> toast(download(ModelDownloader.BACKBONE)));
            if (ModelDownloader.queued(this, ModelDownloader.BACKBONE.outName))
                addLine(card, downloadProgress(ModelDownloader.BACKBONE));
            Ui.button(this, card, getString(R.string.download_vocoder),
                    v -> {
                        toast(download(ModelDownloader.VOCODER_PROTO));
                        toast(download(ModelDownloader.VOCODER));
                    });
            if (ModelDownloader.queued(this, ModelDownloader.VOCODER.outName))
                addLine(card, downloadProgress(ModelDownloader.VOCODER));
        }
        Ui.button(this, card, getString(R.string.open_system_tts_settings),
                v -> startActivity(new Intent("com.android.settings.TTS_SETTINGS")
                        .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)));
        return card;
    }

    private String download(ModelDownloader.Item item) {
        if (ModelDownloader.finished(this, item)) return "Already present: " + item.outName;
        final String msg = ModelDownloader.download(this, item);
        onResumeOnIdle();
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

    private void onResumeOnIdle() {
        cards.postDelayed(this::rebuildSafe, 1500);
    }

    private void rebuildSafe() {
        try {
            cardModels = modelsCard();
            cardVoices = voicesCard();
            cardHelp = helpCard();
            cards.removeAllViews();
            cards.addView(cardModels);
            cards.addView(cardVoices);
            cards.addView(cardHelp);
        } catch (Throwable ignored) {}
    }

    private android.view.ViewGroup voicesCard() {
        final LinearLayout card = Ui.card(this, cards, getString(R.string.card_voices));
        final VoiceCatalog cat = VoiceCatalog.load(this, Models.activeDir(this));
        int builtin = 0, custom = 0;
        for (VoiceCatalog.Voice v : cat.voices) if (v.builtin) builtin++; else custom++;
        addLine(card, cat.voices.size() + " voices (" + builtin + " bundled, " + custom + " custom)");
        final StringBuilder sb = new StringBuilder();
        for (VoiceCatalog.Voice v : cat.voices) sb.append("  ").append(v.describe()).append('\n');
        final TextView list = addLine(card, sb.toString().trim());
        list.setTextSize(12f);
        addLine(card, "");
        addLine(card, getString(R.string.custom_voice_hint));
        Ui.button(this, card, getString(R.string.test_engine), v -> startActivity(
                new Intent(this, TestActivity.class)));
        return card;
    }

    private android.view.ViewGroup helpCard() {
        final LinearLayout card = Ui.card(this, cards, getString(R.string.card_diagnostics));
        Ui.button(this, card, getString(R.string.show_diagnostics),
                v -> showDiagnostics());
        Ui.button(this, card, getString(R.string.clear_diagnostics),
                v -> {
                    Diag.clear(this);
                    toast("Diagnostics cleared");
                });
        Ui.button(this, card, getString(R.string.battery_settings),
                v -> startActivity(new Intent(
                        android.provider.Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS,
                        android.net.Uri.parse("package:" + getPackageName()))));
        addLine(card, "");
        final TextView foot = addLine(card, getString(R.string.help_footer));
        foot.setTextSize(12f);
        return card;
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
        final String state = cat.voices.size() + " voices on device; default language: "
                + (cat.deviceLang != null ? cat.deviceLang : "en_us (fallback)");
        runOnUiThread(() -> status.setText(state));
    }

    private TextView addLine(android.view.ViewGroup parent, String text) {
        final TextView tv = new TextView(this);
        tv.setTextSize(13f);
        tv.setText(text);
        parent.addView(tv);
        return tv;
    }

    private void toast(String s) { Toast.makeText(this, s, Toast.LENGTH_LONG).show(); }

    private static long mb(long bytes) { return bytes / 1_000_000; }
}
