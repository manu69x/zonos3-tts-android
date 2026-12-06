package it.zonos3tts;

import android.content.Context;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * The voices on disk and the Zonos3 language registry.
 *
 * Layout under the models folder:
 *   voices/&lt;language-code&gt;/&lt;Name&gt;.codes.npy   the bundled Zonos3 voices and the imported ones
 *   &lt;Name&gt;.codes.npy                           legacy: placed by hand, language unknown
 *
 * Language codes are the TTS codes of ZONOS3-Mini (model/src/zonos3/registries/languages.json):
 * each one selects a text-normalization grammar. A voice's folder is the language it was
 * recorded in; a request may still synthesize in any registry language.
 */
final class VoiceCatalog {

    /** A registry language: TTS code, its ISO codes and the Android locale. */
    static final class Lang {
        final String code;    // "en_us"
        final String iso2;    // "en"
        final String iso3;    // "eng"
        final String tag;     // "en-US"
        final String region;  // "US", or null
        final String label;   // "English (US)"

        Lang(String code, String iso2, String iso3, String tag, String label) {
            this.code = code;
            this.iso2 = iso2;
            this.iso3 = iso3;
            this.tag = tag;
            this.label = label;
            final int dash = tag.indexOf('-');
            this.region = dash > 0 ? tag.substring(dash + 1) : null;
        }

        Locale locale() { return Locale.forLanguageTag(tag); }
    }

    // The 43 registry languages, in registry order.
    static final Lang[] LANGS = {
        L("en_us", "en", "eng", "en-US", "English (US)"),
        L("en_gb", "en", "eng", "en-GB", "English (UK)"),
        L("fr_fr", "fr", "fra", "fr-FR", "French"),
        L("de", "de", "deu", "de-DE", "German"),
        L("es", "es", "spa", "es-ES", "Spanish"),
        L("it", "it", "ita", "it-IT", "Italian"),
        L("pt_br", "pt", "por", "pt-BR", "Portuguese (Brazil)"),
        L("ja", "ja", "jpn", "ja-JP", "Japanese"),
        L("cmn", "zh", "zho", "zh-CN", "Chinese (Mandarin)"),
        L("ko", "ko", "kor", "ko-KR", "Korean"),
        L("ar", "ar", "ara", "ar", "Arabic"),
        L("bn", "bn", "ben", "bn-BD", "Bengali"),
        L("bg", "bg", "bul", "bg-BG", "Bulgarian"),
        L("cs", "cs", "ces", "cs-CZ", "Czech"),
        L("da", "da", "dan", "da-DK", "Danish"),
        L("nl", "nl", "nld", "nl-NL", "Dutch"),
        L("fi", "fi", "fin", "fi-FI", "Finnish"),
        L("ka", "ka", "kat", "ka-GE", "Georgian"),
        L("el", "el", "ell", "el-GR", "Greek"),
        L("gu", "gu", "guj", "gu-IN", "Gujarati"),
        L("he", "he", "heb", "he-IL", "Hebrew"),
        L("hi", "hi", "hin", "hi-IN", "Hindi"),
        L("hu", "hu", "hun", "hu-HU", "Hungarian"),
        L("id", "id", "ind", "id-ID", "Indonesian"),
        L("kn", "kn", "kan", "kn-IN", "Kannada"),
        L("ms", "ms", "msa", "ms-MY", "Malay"),
        L("ml", "ml", "mal", "ml-IN", "Malayalam"),
        L("mr", "mr", "mar", "mr-IN", "Marathi"),
        L("no", "no", "nob", "nb-NO", "Norwegian"),
        L("or", "or", "ori", "or-IN", "Odia"),
        L("pl", "pl", "pol", "pl-PL", "Polish"),
        L("pa", "pa", "pan", "pa-IN", "Punjabi"),
        L("ro", "ro", "ron", "ro-RO", "Romanian"),
        L("ru", "ru", "rus", "ru-RU", "Russian"),
        L("sk", "sk", "slk", "sk-SK", "Slovak"),
        L("sv", "sv", "swe", "sv-SE", "Swedish"),
        L("tl", "tl", "tgl", "fil-PH", "Tagalog / Filipino"),
        L("ta", "ta", "tam", "ta-IN", "Tamil"),
        L("te", "te", "tel", "te-IN", "Telugu"),
        L("th", "th", "tha", "th-TH", "Thai"),
        L("tr", "tr", "tur", "tr-TR", "Turkish"),
        L("uk", "uk", "ukr", "uk-UA", "Ukrainian"),
        L("ur", "ur", "urd", "ur-PK", "Urdu"),
        L("vi", "vi", "vie", "vi-VN", "Vietnamese"),
    };

    private static Lang L(String code, String iso2, String iso3, String tag, String label) {
        return new Lang(code, iso2, iso3, tag, label);
    }

    // Other spellings a client may send for the same language.
    private static final String[][] ALIASES = {
        {"chi", "cmn"}, {"zho", "cmn"}, {"nb", "no"}, {"nor", "no"}, {"in", "id"}, {"iw", "he"},
        {"cze", "cs"}, {"dut", "nl"}, {"gre", "el"}, {"may", "ms"}, {"rum", "ro"}, {"slo", "sk"},
        {"fre", "fr"}, {"ger", "de"}, {"fil", "tl"},
    };

    private static final Map<String, List<Lang>> BY_LANGUAGE = new HashMap<>();
    static {
        for (Lang l : LANGS) {
            BY_LANGUAGE.put(l.iso2, add(BY_LANGUAGE.get(l.iso2), l));
            BY_LANGUAGE.put(l.iso3, add(BY_LANGUAGE.get(l.iso3), l));
        }
        for (String[] a : ALIASES)
            for (Lang l : LANGS)
                if (l.code.equals(a[1])) BY_LANGUAGE.put(a[0], add(BY_LANGUAGE.get(a[0]), l));
    }

    private static List<Lang> add(List<Lang> list, Lang l) {
        List<Lang> out = list == null ? new ArrayList<>() : new ArrayList<>(list);
        out.add(l);
        return out;
    }

    static Lang lang(String code) {
        for (Lang l : LANGS) if (l.code.equals(code)) return l;
        return null;
    }

    /**
     * The registry code for a request locale. {@code language} and {@code country} are what
     * SynthesisRequest reports (ISO 639-3 and ISO 3166-3 codes, 2-letter codes also accepted);
     * "it-IT" style language strings work too.
     *
     * @return the best registry code ("en-US" -> "en_us", "en" -> "en_us", "de-AT" -> "de"), or
     *         null when the language has no registry entry.
     */
    static String requestLanguage(String language, String country) {
        if (language == null) return null;
        String l = language.trim().toLowerCase(Locale.ROOT).replace('_', '-');
        if (l.isEmpty()) return null;
        String c = "";
        final int dash = l.indexOf('-');
        if (dash > 0) {
            c = l.substring(dash + 1);
            l = l.substring(0, dash);
        }
        if (country != null && !country.trim().isEmpty()) c = country.trim();
        final List<Lang> cands = BY_LANGUAGE.get(l);
        if (cands == null || cands.isEmpty()) return null;
        final String region = regionOf(c.toUpperCase(Locale.ROOT));
        if (!region.isEmpty())
            for (Lang g : cands) if (region.equals(g.region)) return g.code;
        for (Lang g : cands) if (g.region == null) return g.code;
        return cands.get(0).code;
    }

    /** "USA"/"US" -> "US" (ISO 3166-3 reduced to its two-letter code when it has one). */
    private static String regionOf(String country) {
        if (country.length() == 3) {
            final String two = new Locale("", country).getCountry();
            return two.isEmpty() ? country : two;
        }
        return country;
    }

    /** Languages written without spaces between words: shorter sentence groups. */
    static boolean unspaced(String code) { return "ja".equals(code) || "cmn".equals(code); }

    /** A voice: a reference-codes file plus what the file name tells about it. */
    static final class Voice {
        final String name;      // Android voice name (unique, stable)
        final String label;     // display name
        final String lang;      // registry language code, or null when unknown (legacy files)
        final String gender;    // "female"/"male", or null
        final File file;
        final boolean builtin;  // one of the Zonos3 default voices shipped with the app

        Voice(String name, String label, String lang, String gender, File file, boolean builtin) {
            this.name = name;
            this.label = label;
            this.lang = lang;
            this.gender = gender;
            this.file = file;
            this.builtin = builtin;
        }

        /** Language for text normalization: the request's when it has a registry entry, else the
         *  voice's own (legacy files fall back to the device language). */
        String language(String requestLang, String deviceLang) {
            return requestLang != null ? requestLang : (lang != null ? lang : deviceLang);
        }

        String describe() {
            final Lang l = lang != null ? lang(lang) : null;
            return label + " — " + (l != null ? l.label : "language unknown")
                    + (gender != null ? ", " + gender : "") + (builtin ? "" : " (custom)");
        }
    }

    final List<Voice> voices;          // custom and legacy voices first, then the built-in ones
    final String deviceLang;          // registry code of the device locale, or null

    private VoiceCatalog(List<Voice> voices, String deviceLang) {
        this.voices = Collections.unmodifiableList(voices);
        this.deviceLang = deviceLang;
    }

    static String deviceLanguage() {
        final Locale loc = Locale.getDefault();
        return requestLanguage(loc.getLanguage(), loc.getCountry());
    }

    /** Installs the bundled voices that are missing and lists everything on disk. */
    static VoiceCatalog load(Context ctx, File modelsDir) {
        final Set<String> bundled = installBundled(ctx, modelsDir);
        final String deviceLang = deviceLanguage();
        final Map<String, String> names = new HashMap<>();
        final List<Voice> custom = new ArrayList<>();
        final List<Voice> builtin = new ArrayList<>();

        final File voicesDir = new File(modelsDir, "voices");
        final File[] langDirs = voicesDir.listFiles(File::isDirectory);
        if (langDirs != null) {
            for (File dir : langDirs) {
                final Lang l = folderLanguage(dir.getName());
                if (l == null) continue;
                final File[] files = dir.listFiles((d, n) -> n.endsWith(".codes.npy"));
                if (files == null) continue;
                for (File f : files) {
                    final String stem = stem(f.getName());
                    final Voice v = new Voice(uniqueName(stem, l.code, names), labelOf(stem), l.code,
                            genderOf(stem), f, bundled.contains(dir.getName() + "/" + f.getName()));
                    (v.builtin ? builtin : custom).add(v);
                }
            }
        }
        // legacy: codes files placed straight into the models folder
        final File[] loose = modelsDir.listFiles((d, n) -> n.endsWith(".codes.npy"));
        if (loose != null) {
            for (File f : loose) {
                final String stem = stem(f.getName());
                custom.add(new Voice(uniqueName(stem, null, names), stem, null, null, f, false));
            }
        }
        final Comparator<Voice> byName = Comparator.comparing(v -> v.name.toLowerCase(Locale.ROOT));
        Collections.sort(custom, byName);
        Collections.sort(builtin, byName);
        final List<Voice> all = new ArrayList<>(custom.size() + builtin.size());
        all.addAll(custom);
        all.addAll(builtin);
        return new VoiceCatalog(all, deviceLang);
    }

    private static String stem(String fileName) {
        return fileName.substring(0, fileName.length() - ".codes.npy".length());
    }

    private static String labelOf(String stem) {
        final int cut = stem.indexOf('_');
        return cut > 0 ? stem.substring(0, cut) : stem;
    }

    // The default voices are named <Name>_<lang>_<style>_F|M_<n>.
    private static String genderOf(String stem) {
        if (stem.matches(".*_F(_\\d+)?$")) return "female";
        if (stem.matches(".*_M(_\\d+)?$")) return "male";
        return null;
    }

    private static String uniqueName(String stem, String lang, Map<String, String> taken) {
        String base = stem.toLowerCase(Locale.ROOT).trim().replaceAll("[^a-z0-9]+", "-");
        if (base.isEmpty()) base = "voice";
        String name = base;
        if (taken.containsKey(name)) {
            name = base + "-" + (lang != null ? lang : "x");
            for (int i = 2; taken.containsKey(name); i++) name = base + "-" + (lang != null ? lang : "x") + "-" + i;
        }
        taken.put(name, name);
        return name;
    }

    /** A voices/ sub-folder name: a registry code, or a locale tag such as "it-IT". */
    private static Lang folderLanguage(String name) {
        for (Lang l : LANGS) if (l.code.equals(name)) return l;
        final String code = requestLanguage(name, null);
        return code != null ? lang(code) : null;
    }

    private static Set<String> installBundled(Context ctx, File modelsDir) {
        final Set<String> out = new HashSet<>();
        try {
            final File voicesDir = new File(modelsDir, "voices");
            for (String code : ctx.getAssets().list("voices")) {
                for (String file : ctx.getAssets().list("voices/" + code)) {
                    out.add(code + "/" + file);
                    final File dst = new File(new File(voicesDir, code), file);
                    if (dst.isFile() && dst.length() > 0) continue;
                    final File parent = dst.getParentFile();
                    if (!parent.isDirectory() && !parent.mkdirs()) continue;
                    try (InputStream in = ctx.getAssets().open("voices/" + code + "/" + file);
                         FileOutputStream fos = new FileOutputStream(dst)) {
                        final byte[] buf = new byte[64 * 1024];
                        for (int n; (n = in.read(buf)) > 0; ) fos.write(buf, 0, n);
                    } catch (IOException e) {
                        dst.delete();   // a partial file would fail to load
                    }
                }
            }
        } catch (IOException ignored) {
            // no bundled voices in this build
        }
        return out;
    }

    // ---------------------------------------------------------------- queries

    Voice find(String voiceName) {
        if (voiceName == null) return null;
        for (Voice v : voices) if (v.name.equals(voiceName)) return v;
        return null;
    }

    /** The voice to use for a request: the requested one when valid, else the default for its language. */
    Voice resolve(String voiceName, String requestLang) {
        final Voice v = find(voiceName);
        if (v != null) return v;
        return defaultVoice(requestLang);
    }

    /** Default voice for a language: the user's own voices first, then the bundled ones. */
    Voice defaultVoice(String requestLang) {
        final String want = requestLang != null ? requestLang : deviceLang;
        if (want != null)
            for (Voice v : voices) if (want.equals(v.language(null, deviceLang))) return v;
        return voices.isEmpty() ? null : voices.get(0);
    }

    boolean hasVoice(String langCode) {
        for (Voice v : voices) if (langCode.equals(v.language(null, deviceLang))) return true;
        return false;
    }

    List<Voice> forLanguage(String langCode) {
        final List<Voice> out = new ArrayList<>();
        for (Voice v : voices) if (langCode.equals(v.language(null, deviceLang))) out.add(v);
        return out;
    }

    /** The voice whose reference the engine should keep loaded: the default one. */
    Voice initial() {
        return defaultVoice(null);
    }
}
