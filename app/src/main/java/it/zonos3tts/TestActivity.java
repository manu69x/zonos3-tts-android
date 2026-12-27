package it.zonos3tts;

import android.app.Activity;
import android.media.AudioAttributes;
import android.media.AudioFormat;
import android.media.AudioTrack;
import android.os.Bundle;
import android.view.View;
import android.widget.AdapterView;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.Spinner;
import android.widget.TextView;

import java.io.File;
import java.io.FileOutputStream;
import java.util.ArrayList;
import java.util.List;

/** Engine self-test: synthesize a sentence with the chosen voice and language, play it
 *  through the speaker and report timings (also written to the diagnostic log). */
public class TestActivity extends Activity {
    private TextView log;
    private Spinner voices;
    private Spinner langs;
    private VoiceCatalog catalog;
    private Button go;
    private String sentence;
    private android.widget.EditText editRef;

    @Override protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        final LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setPadding(48, 48, 48, 48);

        final TextView title = new TextView(this);
        title.setText(R.string.test_title);
        title.setTextSize(20f);
        root.addView(title);

        voices = new Spinner(this);
        root.addView(voices);
        langs = new Spinner(this);
        root.addView(langs);

        sentence = "This is the on device voice engine speaking, with text normalization for numbers like 42 and dates like December 6.";

        // optional pre-loaded text: intent extra "text" (used to reproduce specific sentences)
        final String extra = getIntent() == null ? null : getIntent().getStringExtra("text");
        if (extra != null && !extra.trim().isEmpty()) sentence = extra;

        // editable text field so long test sentences can be pasted/typed
        final android.widget.EditText edit = new android.widget.EditText(this);
        edit.setText(sentence);
        edit.setSingleLine(false);
        edit.setMinLines(2);
        root.addView(edit);
        editRef = edit;

        go = new Button(this);
        go.setText(R.string.test_run);
        go.setOnClickListener(v -> new Thread(this::runTest, "selftest").start());
        root.addView(go);

        log = new TextView(this);
        log.setTextSize(12f);
        final ScrollView sc = new ScrollView(this);
        sc.addView(log);
        root.addView(sc, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));
        setContentView(root);
        fillPickers();
    }

    private void fillPickers() {
        catalog = VoiceCatalog.load(this, Models.activeDir(this));
        final List<String> names = new ArrayList<>();
        for (VoiceCatalog.Voice v : catalog.voices) names.add(v.describe());
        voices.setAdapter(new ArrayAdapter<>(this, android.R.layout.simple_spinner_dropdown_item,
                names.isEmpty() ? java.util.Collections.singletonList("(no voices — install models)") : names));
        final List<String> langNames = new ArrayList<>();
        for (VoiceCatalog.Lang l : VoiceCatalog.LANGS) langNames.add(l.code + " — " + l.label);
        langs.setAdapter(new ArrayAdapter<>(this, android.R.layout.simple_spinner_dropdown_item, langNames));
        final VoiceCatalog.Voice def = catalog.initial();
        if (def != null) voices.setSelection(Math.max(0, catalog.voices.indexOf(def)));
        final String dev = catalog.deviceLang;
        if (dev != null)
            for (int i = 0; i < VoiceCatalog.LANGS.length; i++)
                if (VoiceCatalog.LANGS[i].code.equals(dev)) { langs.setSelection(i); break; }
    }

    private void say(String s) {
        runOnUiThread(() -> {
            log.append(s + "\n");
            Diag.log(this, s);
        });
    }

    private void runTest() {
        runOnUiThread(() -> go.setEnabled(false));
        try {
            sentence = editRef != null ? editRef.getText().toString() : sentence;
            final Models.Location loc = Models.locate(this);
            if (!loc.complete() || catalog.voices.isEmpty()) {
                say("Models or voices missing — complete the setup screen first.");
                return;
            }
            final int vi = voices.getSelectedItemPosition();
            final int li = langs.getSelectedItemPosition();
            if (vi < 0 || li < 0) return;
            final VoiceCatalog.Voice voice = catalog.voices.get(vi);
            final VoiceCatalog.Lang lang = VoiceCatalog.LANGS[li];

            final ZonosEngine engine = new ZonosEngine();
            final File logExt = getExternalFilesDir(null);
            long t0 = System.currentTimeMillis();
            final int rc = engine.init(loc.backbone.getAbsolutePath(), voice.file.getAbsolutePath(),
                    new File(getFilesDir(), "timing.log").getPath(),
                    logExt == null ? "" : new File(logExt, "timing.log").getPath());
            if (rc != ZonosEngine.ERR_OK) {
                say("init rc=" + rc);
                return;
            }
            final String npuErr = Npu.prepare(engine, this);
            say("init rc=" + rc + " in " + (System.currentTimeMillis() - t0) + " ms ["
                    + engine.info() + "]"
                    + (npuErr.isEmpty() ? " vocoder=NPU" : " vocoder=CPU (" + npuErr + ")"));

            t0 = System.currentTimeMillis();
            final float[] pcm = engine.synthesize(sentence, 900, lang.code);
            final long genMs = System.currentTimeMillis() - t0;
            if (pcm == null || pcm.length == 0) {
                say("Synthesis failed (see diagnostics on the setup screen)");
                return;
            }
            final float seconds = pcm.length / (float) engine.sampleRate();
            say(String.format("voice=%s lang=%s: %.1f s of audio in %d ms (RTF %.2f)",
                    voice.name, lang.code, seconds, genMs, genMs / 1000f / seconds));
            saveWav(new File(getExternalFilesDir(null), "selftest.wav"), pcm, engine.sampleRate());
            play(pcm, engine.sampleRate());
            engine.free();
            say("Done — the audio played on the speaker; selftest.wav is in the app folder.");
        } catch (Throwable t) {
            say("EXCEPTION: " + t);
        } finally {
            runOnUiThread(() -> go.setEnabled(true));
        }
    }

    private void play(float[] pcm, int sampleRate) {
        final byte[] data = new byte[pcm.length * 2];
        for (int i = 0; i < pcm.length; i++) {
            final float v = Math.max(-1f, Math.min(1f, pcm[i]));
            final int s = (int) (v * 32767f);
            data[i * 2] = (byte) (s & 0xFF);
            data[i * 2 + 1] = (byte) ((s >> 8) & 0xFF);
        }
        final AudioTrack at = new AudioTrack.Builder()
                .setAudioAttributes(new AudioAttributes.Builder()
                        .setUsage(AudioAttributes.USAGE_MEDIA)
                        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build())
                .setAudioFormat(new AudioFormat.Builder()
                        .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                        .setSampleRate(sampleRate).setChannelMask(AudioFormat.CHANNEL_OUT_MONO).build())
                .setTransferMode(AudioTrack.MODE_STATIC)
                .setBufferSizeInBytes(data.length)
                .build();
        at.write(data, 0, data.length);
        at.play();
    }

    private static void saveWav(File path, float[] pcm, int sampleRate) {
        try (FileOutputStream out = new FileOutputStream(path)) {
            final byte[] data = new byte[pcm.length * 2];
            for (int i = 0; i < pcm.length; i++) {
                final float v = Math.max(-1f, Math.min(1f, pcm[i]));
                final int s = (int) (v * 32767f);
                data[i * 2] = (byte) (s & 0xFF);
                data[i * 2 + 1] = (byte) ((s >> 8) & 0xFF);
            }
            int dataSize = data.length;
            java.io.ByteArrayOutputStream h = new java.io.ByteArrayOutputStream();
            h.write("RIFF".getBytes("US-ASCII"));
            int riffSize = 36 + dataSize;
            h.write(new byte[]{(byte) riffSize, (byte) (riffSize >> 8),
                    (byte) (riffSize >> 16), (byte) (riffSize >> 24)});
            h.write("WAVE".getBytes("US-ASCII"));
            h.write("fmt ".getBytes("US-ASCII"));
            h.write(new byte[]{16, 0, 0, 0, 1, 0, 1, 0});
            h.write(new byte[]{(byte) sampleRate, (byte) (sampleRate >> 8),
                    (byte) (sampleRate >> 16), (byte) (sampleRate >> 24)});
            final int byteRate = sampleRate * 2;
            h.write(new byte[]{(byte) byteRate, (byte) (byteRate >> 8),
                    (byte) (byteRate >> 16), (byte) (byteRate >> 24)});
            h.write(new byte[]{2, 0, 16, 0});
            h.write("data".getBytes("US-ASCII"));
            h.write(new byte[]{(byte) dataSize, (byte) (dataSize >> 8),
                    (byte) (dataSize >> 16), (byte) (dataSize >> 24)});
            h.write(data);
            out.write(h.toByteArray());
        } catch (Exception ignored) {}
    }
}
