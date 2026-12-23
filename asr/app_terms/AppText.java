package nie.translator.rtranslator.voice_translation.neural_networks.voice;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.io.PrintStream;
import java.io.Reader;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashSet;

import nie.translator.rtranslator.jane.Glossary;
import nie.translator.rtranslator.jane.UserDictionary;

/**
 * What the app does around Parakeet, for measuring outside Android (the app's own classes, compiled beside this file).
 *   terms ASSETS  the care terms it favours, in the order of Translator.ensureJaneLibrary (no user files)
 *   names         the built-in names
 *   fix           stdin to stdout, line by line: the repairs of Recognizer.careFixed (rules, care frames, names)
 * The dictionaries are private: the output stays on the machine that measures.
 */
public final class AppText {
    public static void main(String[] a) throws Exception {
        PrintStream out = new PrintStream(System.out, true, "UTF-8");
        String names = NameHints.withDefaults("");
        if (a[0].equals("names")) {
            for (String e : NameHints.entries(names)) out.println(NameHints.name(e));
        } else if (a[0].equals("terms")) {
            Glossary glossary = Glossary.withDefaults();
            LinkedHashSet<String> terms = new LinkedHashSet<>();
            for (String f : new String[]{"terms_builtin_ja_ne.tsv", "terms_builtin_ne_ja.tsv"}) {
                try (Reader r = Files.newBufferedReader(Path.of(a[1], "jane", f))) {
                    UserDictionary.Parsed p = UserDictionary.parse(r);
                    UserDictionary.apply(p, glossary, null);
                    boolean neSource = p.kind == UserDictionary.Kind.NE_JA_TERMS;
                    for (UserDictionary.Entry e : p.entries) terms.add((neSource ? e.target : e.source).trim());
                }
            }
            terms.addAll(glossary.japaneseTerms());
            for (String t : terms) out.println(t);
        } else {
            BufferedReader in = new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));
            for (String s; (s = in.readLine()) != null; )
                out.println(s.isEmpty() ? s : NameHints.fix(CareFrameFix.fix(JaCareAsrFix.fixRules(s), new java.util.ArrayList<>()), names));
        }
    }
}
