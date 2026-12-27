package it.zonos3tts;

import android.content.Intent;
import android.media.AudioFormat;
import android.speech.tts.SynthesisCallback;
import android.speech.tts.SynthesisRequest;
import android.speech.tts.TextToSpeech;
import android.speech.tts.TextToSpeechService;
import android.speech.tts.Voice;
import android.util.Log;

import java.io.File;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * On-device ZONOS3-Mini system TTS engine (CPU only).
 *
 * Robustness notes carried from field testing on Android 16 / nubia MyOS:
 *  - the service is a persistent foreground service from onCreate: vendor ROMs lose the
 *    framework's binds to cached background services during idle ("Speech engine problem");
 *  - every synthesis is serialized on one worker thread: the engine holds a continuous
 *    prefix cache, and concurrent syntheses would interleave contexts;
 *  - a canceled request drops the prefix cache so no canceled text leaks into the next one;
 *  - onTrimMemory releases the cache while idle instead of dying mid-sentence.
 */
public class ZonosTtsService extends TextToSpeechService {
    private static final String TAG = "ZonosTts";
    private static final String CH_READY = "engine";
    private static final String CH_SYNTH = "synthesis";
    private static final int NOTIF_READY = 1;
    private static final int NOTIF_SYNTH = 2;
    /** Decode budget per sentence group (15 fps): 900 frames = 60 s of audio
     *  (the model registry's own cap is 2000; groupSentences splits first anyway). */
    private static final int MAX_FRAMES = 900;
    /** Sentences are grouped up to this many characters to keep first-audio latency low. */
    private static final int GROUP_CHARS = 220;
    private static final int GROUP_CHARS_UNSPACED = 100;

    /** Extra command from the UI: re-apply engine settings (NPU mode) without a rebind. */
    static final String ACTION_RELOAD = "it.zonos3tts.RELOAD_ENGINE";

    private static final Object ENGINE_LOCK = new Object();
    private static final ExecutorService SYNTH_POOL = Executors.newSingleThreadExecutor(r -> {
        Thread t = new Thread(r, "zonos3-synth");
        t.setPriority(Thread.MAX_PRIORITY);
        return t;
    });
    private static final ExecutorService MAINT_POOL = Executors.newSingleThreadExecutor(r -> {
        Thread t = new Thread(r, "zonos3-maint");
        t.setPriority(Thread.MIN_PRIORITY);
        return t;
    });

    private final AtomicInteger requestGen = new AtomicInteger();
    private final AtomicBoolean stopped = new AtomicBoolean();

    private volatile ZonosEngine engine;
    private volatile VoiceCatalog catalog;
    private volatile String loadedVoice;      // voice name currently loaded in the engine
    private volatile String loadedCodesPath;

    @Override public void onCreate() {
        super.onCreate();
        startForegroundReady();
        new Thread(this::initEngine, "zonos3-init").start();
    }

    /** Foreground from the first bind: a bind from the background cannot call
     *  startForeground (Android 12+ FGS launch restrictions), so this is the only
     *  reliable moment. START_STICKY restarts are system-initiated and allowed. */
    private void startForegroundReady() {
        try {
            android.app.NotificationManager nm =
                    (android.app.NotificationManager) getSystemService(NOTIFICATION_SERVICE);
            if (nm == null) return;
            android.app.NotificationChannel ch = new android.app.NotificationChannel(CH_READY,
                    "TTS engine", android.app.NotificationManager.IMPORTANCE_MIN);
            ch.setShowBadge(false);
            nm.createNotificationChannel(ch);
            android.app.Notification n = new android.app.Notification.Builder(this, CH_READY)
                    .setSmallIcon(R.drawable.ic_stat_synth)
                    .setColor(getColor(R.color.notification_accent))
                    .setContentTitle(getString(R.string.notif_ready_title))
                    .setContentText(getString(R.string.notif_ready_text))
                    .setOngoing(true)
                    .setOnlyAlertOnce(true)
                    .setCategory(android.app.Notification.CATEGORY_SERVICE)
                    .build();
            startForeground(NOTIF_READY, n);
            Diag.log(this, "onCreate: foreground service active");
        } catch (Throwable t) {
            Diag.log(this, "onCreate startForeground ERR: " + t);
        }
    }

    @Override public int onStartCommand(Intent intent, int flags, int startId) {
        // MainActivity sends RELOAD_ENGINE after the user flips the NPU switch or imports
        // a voice: apply the new settings to the already-running engine.
        if (intent != null && ACTION_RELOAD.equals(intent.getAction())) {
            MAINT_POOL.execute(() -> {
                final ZonosEngine e = engine;
                if (e == null) return;
                catalog = VoiceCatalog.load(this, Models.activeDir(this));   // imported voices
                if (Settings.npuRequested(this)) {
                    final String err = Npu.prepare(e, this);
                    Diag.log(this, err.isEmpty() ? "reload: npu ready"
                            : "reload: npu not enabled (" + err + ")");
                } else {
                    e.setNpuMode(false);
                    Diag.log(this, "reload: npu off (cpu vocoder)");
                }
                // a default-voice change is picked up by the next request (switchVoice)
            });
        }
        return START_STICKY;
    }

    /** Engine load in background; a bind is never blocked by the 1-4 s load. */
    private void initEngine() {
        synchronized (ENGINE_LOCK) {
            if (engine != null) return;
            final Models.Location loc = Models.locate(this);
            catalog = VoiceCatalog.load(this, Models.activeDir(this));
            final VoiceCatalog.Voice first = preferredVoice(catalog);
            if (!loc.complete() || first == null) {
                Diag.log(this, "initEngine: not ready (backbone=" + (loc.backbone != null)
                        + " vocoder=" + (loc.vocoder != null) + " voices=" + catalog.voices.size() + ")");
                return;
            }
            final ZonosEngine e = new ZonosEngine();
            final File logExt = getExternalFilesDir(null);
            final long t0 = System.currentTimeMillis();
            final int rc = e.init(loc.backbone.getAbsolutePath(), first.file.getAbsolutePath(),
                    new File(getFilesDir(), "timing.log").getPath(),
                    logExt == null ? "" : new File(logExt, "timing.log").getPath());
            Diag.log(this, "initEngine rc=" + rc + " in " + (System.currentTimeMillis() - t0)
                    + " ms voice=" + first.name + " [" + e.info() + "]");
            if (rc == ZonosEngine.ERR_OK) {
                engine = e;
                loadedVoice = first.name;
                loadedCodesPath = first.file.getAbsolutePath();
                final String npuErr = Npu.prepare(e, this);
                Diag.log(this, npuErr.isEmpty() ? "initEngine: npu ready"
                        : "initEngine: npu not enabled (" + npuErr + ")");
            } else {
                e.free();
            }
        }
    }

    @Override public void onDestroy() {
        synchronized (ENGINE_LOCK) {
            final ZonosEngine e = engine;
            engine = null;
            if (e != null) e.free();
        }
        super.onDestroy();
    }

    @Override public void onTrimMemory(int level) {
        super.onTrimMemory(level);
        // Real memory pressure: drop the prefix cache while idle (the backbone stays
        // mapped; its pages are file-backed and the kernel evicts them on its own).
        if (level == TRIM_MEMORY_RUNNING_MODERATE || level == TRIM_MEMORY_RUNNING_LOW
                || level == TRIM_MEMORY_RUNNING_CRITICAL) {
            final ZonosEngine e = engine;
            if (e != null) {
                MAINT_POOL.execute(() -> {
                    e.reset();
                    Diag.log(this, "onTrimMemory " + level + " -> cache dropped");
                });
            }
        }
    }

    // ---------------------------------------------------------------- language / voices

    @Override public int onIsLanguageAvailable(String lang, String country, String variant) {
        return VoiceCatalog.requestLanguage(lang, country) != null
                ? TextToSpeech.LANG_COUNTRY_AVAILABLE : TextToSpeech.LANG_NOT_SUPPORTED;
    }

    @Override public String[] onGetLanguage() {
        final VoiceCatalog.Voice v = catalog != null ? catalog.resolve(null, null) : null;
        final VoiceCatalog.Lang l = v != null && v.lang != null ? VoiceCatalog.lang(v.lang) : null;
        return new String[]{l != null ? l.iso3 : "eng", l != null && l.region != null ? l.region : "", ""};
    }

    @Override protected int onLoadLanguage(String lang, String country, String variant) {
        return onIsLanguageAvailable(lang, country, variant);
    }

    @Override public List<Voice> onGetVoices() {
        final VoiceCatalog cat = catalog;
        final List<Voice> out = new ArrayList<>();
        if (cat != null) {
            for (VoiceCatalog.Voice v : cat.voices) {
                final VoiceCatalog.Lang l = VoiceCatalog.lang(
                        v.language(null, cat.deviceLang) != null ? v.language(null, cat.deviceLang) : "en_us");
                final Locale loc = l != null ? l.locale() : Locale.US;
                final HashSet<String> features = new HashSet<>();
                out.add(new Voice(v.name, loc, Voice.QUALITY_HIGH, Voice.LATENCY_NORMAL,
                        false /* requires no network */, features));
            }
        }
        return out;
    }

    @Override public String onGetDefaultVoiceNameFor(String lang, String country, String variant) {
        final VoiceCatalog cat = catalog;
        if (cat == null) return null;
        final String code = VoiceCatalog.requestLanguage(lang, country);
        final VoiceCatalog.Voice v = cat.defaultVoice(code);
        return v != null ? v.name : null;
    }

    @Override public int onIsValidVoiceName(String voiceName) {
        return catalog != null && catalog.find(voiceName) != null
                ? TextToSpeech.SUCCESS : TextToSpeech.ERROR;
    }

    @Override public int onLoadVoice(String voiceName) { return onIsValidVoiceName(voiceName); }

    /** The client stopped listening: any queued group still being produced is discarded
     *  by the request-generation check, and the already-produced audio is not played. */
    @Override protected void onStop() { stopped.set(true); }

    // ---------------------------------------------------------------- synthesis

    @Override protected void onSynthesizeText(SynthesisRequest request, SynthesisCallback callback) {
        stopped.set(false);
        final String text = request.getText() == null ? "" : request.getText();
        Diag.log(this, "onSynthesizeText ENTER chars=" + text.length()
                + " voice=" + request.getVoiceName()
                + " lang=" + request.getLanguage() + "-" + request.getCountry());
        try {
            if (text.trim().isEmpty()) {
                Diag.log(this, "empty text request, no-op done");
                notifyDone();
                callback.done();
                return;
            }
            final ZonosEngine e = ensureEngine();
            if (e == null) {
                Diag.log(this, "engine not ready (missing models or voices)");
                callback.error(TextToSpeech.ERROR);
                return;
            }
            final VoiceCatalog cat = catalog;
            final String reqLang = VoiceCatalog.requestLanguage(request.getLanguage(), request.getCountry());
            // the requested voice when the client asks for one, else the user's default pick,
            // else the catalog default for the language
            VoiceCatalog.Voice voice = null;
            if (request.getVoiceName() != null) voice = cat.find(request.getVoiceName());
            if (voice == null) voice = preferredVoice(cat);
            if (voice == null) voice = cat.resolve(null, reqLang);
            if (voice == null) {
                Diag.log(this, "no voice available");
                callback.error(TextToSpeech.ERROR);
                return;
            }
            switchVoice(e, voice);
            e.setNpuMode(Settings.npuRequested(this));

            final long t0 = System.currentTimeMillis();
            notifyStart(text);
            final int sr = e.sampleRate();
            if (callback.start(sr, AudioFormat.ENCODING_PCM_16BIT, 1) != TextToSpeech.SUCCESS) return;
            final int chunk = Math.max(1024, callback.getMaxBufferSize());

            // normalization language: the request's registry code, else the voice's own
            final String normLang = voice.language(reqLang, cat.deviceLang);
            final List<String> groups = groupSentences(text, normLang);

            final ZonosEngine eng = e;
            final LinkedBlockingQueue<byte[]> queue = new LinkedBlockingQueue<>();
            final AtomicBoolean prodDone = new AtomicBoolean(false);
            final int myGen = requestGen.incrementAndGet();  // invalidates any older producer
            SYNTH_POOL.execute(() -> {
                int gi = 0;
                for (String grp : groups) {
                    if (stopped.get() || requestGen.get() != myGen) break;
                    final long s0 = System.currentTimeMillis();
                    final float[] pcm = eng.synthesize(grp, MAX_FRAMES, normLang);
                    if (requestGen.get() != myGen) break;  // canceled mid-synthesis: discard
                    if (pcm == null || pcm.length == 0) {
                        Diag.log(this, "group " + gi + ": no audio (" + grp.length() + " chars)");
                    } else {
                        final byte[] data = f32ToPcm16(pcm);
                        Diag.log(this, "group " + gi + ": " + data.length + " B in "
                                + (System.currentTimeMillis() - s0) + " ms (" + grp.length() + " chars)");
                        try { queue.put(data); } catch (InterruptedException ignored) { break; }
                    }
                    gi++;
                    // natural pause between groups (the model's lead-in silence is dropped)
                    if (gi < groups.size()) {
                        try {
                            queue.put(new byte[(int) (sr * 0.15f) * 2]);
                        } catch (InterruptedException ignored) { break; }
                    }
                }
                prodDone.set(true);
            });

            int sent = 0;
            while (!stopped.get() && (!prodDone.get() || !queue.isEmpty())) {
                final byte[] data = queue.poll(500, java.util.concurrent.TimeUnit.MILLISECONDS);
                if (data == null) continue;
                for (int pos = 0; pos < data.length && !stopped.get(); pos += chunk) {
                    final int len = Math.min(chunk, data.length - pos);
                    if (callback.audioAvailable(data, pos, len) != TextToSpeech.SUCCESS) {
                        requestGen.incrementAndGet();
                        SYNTH_POOL.execute(eng::reset);
                        return;
                    }
                }
                sent++;
            }
            requestGen.incrementAndGet();  // orphan this request's producer on cancel/late-stop
            if (stopped.get()) {
                // canceled mid-way: its text was in the context but never played — drop the
                // cache or the next phrase inherits it
                SYNTH_POOL.execute(eng::reset);
                Diag.log(this, "stopped late (cache dropped)");
                notifyDone();
                return;
            }
            Diag.log(this, "done in " + (System.currentTimeMillis() - t0) + " ms (" + sent + " parts)");
            notifyDone();
            callback.done();
        } catch (Throwable t) {
            Diag.log(this, "EXCEPTION: " + t);
            Log.e(TAG, "synthesis failed", t);
            notifyDone();
            callback.error(TextToSpeech.ERROR);
        }
    }

    private ZonosEngine ensureEngine() {
        ZonosEngine e = engine;
        if (e == null) {
            initEngine();
            e = engine;
        }
        return e;
    }

    /** The voice to keep loaded: the user's default pick when valid, else the catalog default. */
    private VoiceCatalog.Voice preferredVoice(VoiceCatalog cat) {
        final String pref = Settings.defaultVoiceName(this);
        if (!pref.isEmpty()) {
            final VoiceCatalog.Voice v = cat.find(pref);
            if (v != null) return v;
        }
        return cat.initial();
    }

    /** The prefix cache belongs to one voice: switching costs one prefix prefill (~2-4 s). */
    private void switchVoice(ZonosEngine e, VoiceCatalog.Voice voice) {
        if (voice == null) return;
        if (voice.name.equals(loadedVoice) && voice.file.getAbsolutePath().equals(loadedCodesPath)) return;
        final int rc = e.setVoice(voice.file.getAbsolutePath());
        Diag.log(this, "voice -> " + voice.name + " rc=" + rc);
        if (rc == ZonosEngine.ERR_OK) {
            loadedVoice = voice.name;
            loadedCodesPath = voice.file.getAbsolutePath();
        }
    }

    /** Sentences (., !, ?, ; and the CJK equivalents), grouped to bound latency.
     *  A space is kept between grouped sentences: joining them as "word.Word" (no space) makes the
     *  text normalizer read the pair as a domain name and spell it letter by letter. */
    private static List<String> groupSentences(String text, String lang) {
        final String delims = "!?;.\n，。！？；、";
        final boolean unspaced = VoiceCatalog.unspaced(lang);
        final int maxChars = unspaced ? GROUP_CHARS_UNSPACED : GROUP_CHARS;
        final java.util.StringTokenizer st = new java.util.StringTokenizer(text, delims, true);
        final List<String> sentences = new ArrayList<>();
        final StringBuilder cur = new StringBuilder();
        while (st.hasMoreTokens()) {
            final String tok = st.nextToken();
            cur.append(tok);
            if (tok.length() == 1 && delims.indexOf(tok.charAt(0)) >= 0 && cur.toString().trim().length() > 0) {
                sentences.add(cur.toString().trim());
                cur.setLength(0);
            }
        }
        final String rest = cur.toString().trim();
        if (!rest.isEmpty()) sentences.add(rest);
        if (sentences.isEmpty()) sentences.add(text.trim());

        final List<String> groups = new ArrayList<>();
        final StringBuilder g = new StringBuilder();
        for (String part : sentences) {
            final int sep = g.length() > 0 && !unspaced ? 1 : 0;
            if (g.length() > 0 && g.length() + sep + part.length() > maxChars) {
                groups.add(g.toString());
                g.setLength(0);
            }
            if (g.length() > 0 && !unspaced) g.append(' ');
            g.append(part);
        }
        if (g.length() > 0) groups.add(g.toString());
        return groups;
    }

    private void notifyStart(String text) {
        try {
            android.app.NotificationManager nm =
                    (android.app.NotificationManager) getSystemService(NOTIFICATION_SERVICE);
            if (nm == null) return;
            android.app.NotificationChannel ch =
                    new android.app.NotificationChannel(CH_SYNTH, "Speech synthesis",
                            android.app.NotificationManager.IMPORTANCE_LOW);
            ch.setShowBadge(false);
            nm.createNotificationChannel(ch);
            final String body = text.length() > 60 ? text.substring(0, 60) + "…" : text;
            final android.app.Notification n = new android.app.Notification.Builder(this, CH_SYNTH())
                    .setSmallIcon(R.drawable.ic_stat_synth)
                    .setColor(getColor(R.color.notification_accent))
                    .setContentTitle(getString(R.string.notif_synth_title))
                    .setContentText(body)
                    .setOnlyAlertOnce(true)
                    .setCategory(android.app.Notification.CATEGORY_PROGRESS)
                    .setProgress(0, 0, true)
                    .build();
            nm.notify(NOTIF_SYNTH, n);
        } catch (Throwable ignored) {}
    }

    private void notifyDone() {
        try {
            final android.app.NotificationManager nm =
                    (android.app.NotificationManager) getSystemService(NOTIFICATION_SERVICE);
            if (nm != null) nm.cancel(NOTIF_SYNTH);
        } catch (Throwable ignored) {}
    }

    private static String CH_SYNTH() { return CH_SYNTH; }

    private static byte[] f32ToPcm16(float[] pcm) {
        final byte[] out = new byte[pcm.length * 2];
        for (int i = 0; i < pcm.length; i++) {
            final float v = Math.max(-1f, Math.min(1f, pcm[i]));
            final int s = (int) (v * 32767f);
            out[i * 2] = (byte) (s & 0xFF);
            out[i * 2 + 1] = (byte) ((s >> 8) & 0xFF);
        }
        return out;
    }
}
