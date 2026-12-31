package nie.translator.rtranslator.jane;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.Reader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import nie.translator.rtranslator.plamo.PlamoEngine;
import nie.translator.rtranslator.voice_translation.neural_networks.voice.NanoViCheck;

/**
 * アプリと同じ道筋で文を訳す（ColabMagi の道具。アプリ MagiTranslator の jane のソースと一緒にコンパイルして使う）。
 * 規則やヒントを写して作り直すのでなく、アプリ本体の PlamoTranslator をそのまま呼ぶ。だから、定型文の表、例文、
 * やり直し、数や打ち消しの直しまで、アプリと同じになる。
 *
 * モデルはここでは動かさない。モデルへの問い合わせ（プロンプトと最大トークン数）の答えを表（cache）から引き、表に無ければ
 * 「要る問い合わせ」に書き出して、その文は保留にする。Python 側（tools/app_form.py）がまとめて答えを作り、表に足して、
 * 保留が無くなるまで繰り返す。モデルは同じプロンプトに同じ答えを返すので、何度やり直しても同じ訳になる。
 *
 * 引数: <入力.tsv> <表.tsv> <出力.tsv> <要る問い合わせ.tsv>
 *   入力: 番号, 元の言語, 訳す言語, 文
 *   表:   最大トークン数, プロンプト, 長すぎ(0/1), トークンごとの文字数(コンマ区切り), 生成した文
 *   出力: 番号, どの道で訳したか, モデルを呼んだ回数, 印, 訳
 *     印: アプリなら別のモデル（HY-MT・Madlad）に回す場合の理由。ここではそのモデルを動かせないので、PLaMo の訳を残して数える
 *   タブ・改行・\ は \t \n \\ と書く
 * 1 文ごとに新しい PlamoTranslator を作る（前の会話を持ち越さない）。設定はアプリの初期値。
 */
public final class AppForm {
    private AppForm() {}

    /** 表に無い問い合わせ。Exception でも RuntimeException でもないので、アプリ側の catch に飲まれない */
    static final class Miss extends Error {
        Miss() { super("not in the table", null, false, false); }
    }

    static final class Answer {
        final boolean tooLong;
        final int[] cuts;
        final String text;
        Answer(boolean tooLong, int[] cuts, String text) { this.tooLong = tooLong; this.cuts = cuts; this.text = text; }
    }

    static final Map<String, Answer> TABLE = new HashMap<>();
    static final Map<String, String> NEED = Collections.synchronizedMap(new LinkedHashMap<>());

    static String key(String prompt, int maxTokens) { return maxTokens + "\t" + esc(prompt); }

    /** アプリの PlamoEngine.complete と同じ返し方: 長すぎは IOException、同じ言葉の繰り返しは途中で切る */
    static final class Model implements TextCompletion {
        int calls;

        @Override
        public String complete(String prompt, int maxTokens, String... stops) throws Exception {
            return complete(0, prompt, maxTokens, null, 0, stops);
        }

        @Override
        public String complete(int slot, String prompt, int maxTokens, java.util.function.Consumer<String> draft, int sourceRepeats, String... stops) throws Exception {
            calls++;
            String k = key(prompt, maxTokens);
            Answer a = TABLE.get(k);
            if (a == null) {
                NEED.putIfAbsent(k, k);
                throw new Miss();
            }
            if (a.tooLong) throw new IOException("PLaMo generation failed (prompt too long or decode error)");
            for (int c : a.cuts) {   // PlamoEngine.DraftBridge: トークンが 1 つ出るたびに、そこまでの文を見る
                String t = a.text.substring(0, Math.min(c, a.text.length()));
                int at = PlamoEngine.loopCut(t, sourceRepeats);
                if (at >= 0) return t.substring(0, at).trim();
            }
            return a.text;
        }
    }

    /** アプリの Translator.ensureJaneLibrary と同じ順で読む（利用者が足した辞書は無し） */
    static final class Books {
        final Glossary glossary = Glossary.withDefaults();
        final PhraseBook phrases;
        final List<String[]> jaVi = new ArrayList<>();
        final ViPhrases vi;

        Books() throws IOException {
            for (DictOverlay.Dict d : new DictOverlay.Dict[]{DictOverlay.TERMS_JA_NE, DictOverlay.TERMS_NE_JA}) {
                UserDictionary.Parsed p = UserDictionary.parse(open(d));
                if (p.kind != UserDictionary.Kind.PHRASES) UserDictionary.apply(p, glossary, null);
            }
            PhraseBook builtin = new PhraseBook();
            UserDictionary.apply(UserDictionary.parse(open(DictOverlay.PHRASES_JA_NE)), null, builtin);
            phrases = new PhraseBook().withFallback(builtin);
            UserDictionary.Parsed extra = UserDictionary.parse(open(DictOverlay.TERMS_EXTRA_NE_JA));
            if (extra.kind == UserDictionary.Kind.NE_JA_TERMS) for (UserDictionary.Entry e : extra.entries) glossary.putUserReverseIfAbsent(e.source, e.target);
            vi = ViPhrases.load(open(DictOverlay.PHRASES_JA_VI));
            try (BufferedReader r = new BufferedReader(open(DictOverlay.TERMS_JA_VI))) {
                for (String l; (l = r.readLine()) != null; ) {
                    if (l.startsWith("#")) continue;
                    String[] f = l.split("\t");
                    if (f.length >= 2 && !f[0].trim().isEmpty() && !f[1].trim().isEmpty()) jaVi.add(new String[]{f[0].trim(), f[1].trim()});
                }
            }
        }

        private static Reader open(DictOverlay.Dict d) throws IOException {
            Reader r = DictOverlay.open(d.id, AppForm.class.getResourceAsStream("/" + d.path));
            if (r == null) throw new IOException("辞書がありません: " + d.path);
            return r;
        }
    }

    /** Translator.sentences と同じ */
    static int sentences(String t) {
        int k = 0;
        for (String x : (t == null ? "" : t).split("(?<=[。？！?!])|(?<=[^.]\\.)(?![\\d.])")) if (!x.trim().isEmpty() && !x.trim().matches("[\\d.]+")) k++;
        return k;
    }

    /** {道, 印, 訳}。Translator.performTextTranslationLocked の、PLaMo を使う道だけ（Nano と利用者の辞書は無し） */
    static String[] translate(Books b, Model m, String sl, String tl, String shown) throws Exception {
        String text = "ja".equals(sl) ? Glossary.nameTablets(ShinshuDialect.toStandard(shown), tl) : shown;
        String label, flag = "", out;
        boolean ne = "ne".equals(sl) || "ne".equals(tl);
        if (ne) {   // translateJaNeWithPlamo
            PlamoTranslator pt = new PlamoTranslator(m, b.glossary);
            pt.setPhraseBook(b.phrases);
            JaNeTranslator.Result r;
            try {
                r = pt.translate(text, sl, tl);
            } catch (Exception e) {   // アプリは Madlad に回す
                return new String[]{"error", "madlad:" + e.getClass().getSimpleName(), ""};
            }
            label = r.candidates.isEmpty() ? "empty" : r.candidates.get(0).label;
            if ("ja".equals(sl) && JaNormalizer.normalize(text).isEmpty()) out = "";
            else if (r.text == null || r.text.isEmpty()) { out = ""; flag = "madlad:empty"; }
            else { out = r.text; if (r.needsReview()) flag = "review"; }
        } else {
            String hit = "ja".equals(sl) ? b.vi.lookupJaVi(text) : null;
            if (hit != null) {
                label = "phrase";
                out = hit;
            } else {   // translateJaViWithPlamo
                label = "plamo_vi";
                String read = READ != null ? (String) READ.invoke(null, text, sl) : "ja".equals(sl) ? closed(JaNumberPhrases.forVietnamese(text)) : ViNormalizer.forViJa(text);
                List<Glossary.Term> hints = FixedTerms.add(sl, tl, read, "ja".equals(sl) ? Glossary.longestHints(read, b.jaVi) : new ArrayList<>());
                String prompt = PlamoPrompt.build(sl, tl, read, null, hints, "ja".equals(tl));
                int maxTokens = 48 + 2 * read.getBytes(StandardCharsets.UTF_8).length;
                try {
                    out = m.complete(PlamoTranslator.SLOT_RETRY, prompt, maxTokens, null,
                            "ja".equals(sl) ? nie.translator.rtranslator.jane.ir.Traps.jaRepeats(text) : 0, PlamoPrompt.STOPS);
                } catch (Exception e) {
                    return new String[]{"error", "hymt:" + e.getClass().getSimpleName(), ""};
                }
                out = out == null ? "" : out.trim();
                if ("ja".equals(tl)) out = AddedDay.without(text, out);
                if (out.isEmpty()) flag = "hymt:empty";
                else if (sentences(text) >= 2 && sentences(out) < sentences(text)) flag = "hymt:sentence";
                else if ("ja".equals(sl) && !"ok".equals(NanoViCheck.numbers(read, out))) flag = "hymt:number";
                else if ("ja".equals(sl) && LIST != null && (Boolean) LIST.invoke(null, text, out, "vi")) flag = "again:list";   // アプリは温度をつけて引き直す。ここでは引けないので数だけ
            }
        }
        if (!out.isEmpty() && "ja".equals(sl) && "vi".equals(tl)) out = rule(UNSAID, text, out);
        if (!out.isEmpty() && "ja".equals(tl)) out = rule("vi".equals(sl) ? PERSON : ABOUT, text, out);
        if (!out.isEmpty() && "ja".equals(tl)) out = JaTone.fit(text, sl, out);
        if (!out.isEmpty()) { String d = NeDigits.shown(tl, out); if (d != null) out = d; }
        return new String[]{label, flag, out};
    }

    /** アプリの版によって在る・無いが分かれる規則。無い版では何もしない */
    private static final java.lang.reflect.Method UNSAID = since("ViUnsaidSubject", true, "drop", String.class, String.class);   // PR 518、magi.627 の後から
    private static final java.lang.reflect.Method CLOSED = since("JaNumberPhrases", false, "closed", String.class);              // 2d917efc から
    private static final java.lang.reflect.Method READ = since("JaViTranslator", true, "read", String.class, String.class);      // 日本語とベトナム語の道が別のクラスに移った版から
    private static final java.lang.reflect.Method PERSON = since("JaUnsaidPerson", true, "drop", String.class, String.class);    // ベトナム語 → 日本語
    private static final java.lang.reflect.Method ABOUT = since("JaAboutPerson", true, "say", String.class, String.class);       // ネパール語 → 日本語
    private static final java.lang.reflect.Method LIST = since("ListItems", false, "dropped", String.class, String.class, String.class);

    /** @param whole 規則がクラスごと増えたもの: クラスは在るのに名前が違うときは、黙って抜かさず止める */
    private static java.lang.reflect.Method since(String cls, boolean whole, String name, Class<?>... types) {
        try {
            return Class.forName("nie.translator.rtranslator.jane." + cls).getMethod(name, types);
        } catch (ClassNotFoundException e) {
            return null;
        } catch (NoSuchMethodException e) {
            if (whole) throw new IllegalStateException(e);
            return null;
        }
    }

    static String rule(java.lang.reflect.Method m, String source, String out) throws Exception { return m == null ? out : (String) m.invoke(null, source, out); }

    static String closed(String ja) throws Exception { return CLOSED == null ? ja : (String) CLOSED.invoke(null, ja); }

    static String esc(String s) { return s.replace("\\", "\\\\").replace("\n", "\\n").replace("\t", "\\t").replace("\r", "\\r"); }

    static String unesc(String s) {
        if (s.indexOf('\\') < 0) return s;
        StringBuilder b = new StringBuilder(s.length());
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c != '\\' || i + 1 == s.length()) { b.append(c); continue; }
            char n = s.charAt(++i);
            b.append(n == 'n' ? '\n' : n == 't' ? '\t' : n == 'r' ? '\r' : n);
        }
        return b.toString();
    }

    public static void main(String[] a) throws Exception {
        // アプリが翻訳のたびに設定から入れる値（初期値）
        for (String p : new String[]{"jane.jaPhrases", "jane.userGlossary", "jane.fixedTerms", "jane.neRequests", "jane.viWords", "jane.jaTone"}) System.setProperty(p, "true");
        System.setProperty("jane.safetyCheck", "false");   // クラスだけで動かすと入になる。アプリの初期値は切
        JaBelowZero.enabled = false;
        ViPhrases.countingFix = false;
        if (Files.exists(Paths.get(a[1]))) for (String l : Files.readAllLines(Paths.get(a[1]), StandardCharsets.UTF_8)) {
            String[] f = l.split("\t", -1);
            if (f.length < 5) continue;
            int[] cuts = f[3].isEmpty() ? new int[0] : Arrays.stream(f[3].split(",")).mapToInt(Integer::parseInt).toArray();
            TABLE.put(f[0] + "\t" + f[1], new Answer("1".equals(f[2]), cuts, unesc(f[4])));
        }
        Books books = new Books();
        List<String> rows = Files.readAllLines(Paths.get(a[0]), StandardCharsets.UTF_8);
        String[] done = new String[rows.size()];
        java.util.stream.IntStream.range(0, rows.size()).parallel().forEach(i -> {
            String[] f = rows.get(i).split("\t", -1);
            if (f.length < 4) return;
            Model m = new Model();
            try {
                String[] r = translate(books, m, f[1], f[2], unesc(f[3]));
                done[i] = f[0] + "\t" + r[0] + "\t" + m.calls + "\t" + r[1] + "\t" + esc(r[2]);
            } catch (Miss wait) {
                done[i] = null;
            } catch (Exception e) {
                done[i] = f[0] + "\terror\t" + m.calls + "\tharness:" + e.getClass().getSimpleName() + "\t";
            }
        });
        List<String> out = new ArrayList<>();
        for (String d : done) if (d != null) out.add(d);
        Files.write(Paths.get(a[2]), out, StandardCharsets.UTF_8);
        Files.write(Paths.get(a[3]), new ArrayList<>(NEED.values()), StandardCharsets.UTF_8);
        System.out.println("done " + out.size() + " / " + rows.size() + ", need " + NEED.size());
    }
}
