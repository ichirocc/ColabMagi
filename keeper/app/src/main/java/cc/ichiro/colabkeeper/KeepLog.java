package cc.ichiro.colabkeeper;

import android.content.Context;
import android.util.Log;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.text.SimpleDateFormat;
import java.util.ArrayDeque;
import java.util.Date;
import java.util.List;
import java.util.Locale;

/**
 * 記録（メニューの「記録」で見る・共有する）。ページの中身や入力は記録しない。
 * アプリごと止められた前後の様子が分かるよう、端末の中のファイルにも残す。
 */
final class KeepLog {
    private static final int KEEP = 300;
    private static KeepLog instance;

    static synchronized KeepLog get(Context c) {
        if (instance == null) {
            instance = new KeepLog(new File(c.getApplicationContext().getFilesDir(), "log.txt"));
        }
        return instance;
    }

    private final File file;
    private final ArrayDeque<String> lines = new ArrayDeque<>();

    private KeepLog(File file) {
        this.file = file;
        try {
            if (file.exists()) {
                List<String> old = Files.readAllLines(file.toPath(), StandardCharsets.UTF_8);
                lines.addAll(old.subList(Math.max(0, old.size() - KEEP), old.size()));
                Files.write(file.toPath(), lines, StandardCharsets.UTF_8);      // 起動のたびに、古い行を捨てて短くする
            }
        } catch (IOException | RuntimeException e) {
            Log.w("ColabKeeper", "記録を読めません", e);
        }
    }

    synchronized void add(String msg) {
        String line = new SimpleDateFormat("MM-dd HH:mm:ss", Locale.US).format(new Date()) + " " + msg.replace('\n', ' ');
        Log.i("ColabKeeper", msg);
        lines.addLast(line);
        while (lines.size() > KEEP) {
            lines.removeFirst();
        }
        try (FileOutputStream o = new FileOutputStream(file, true)) {
            o.write((line + "\n").getBytes(StandardCharsets.UTF_8));
        } catch (IOException e) {
            Log.w("ColabKeeper", "記録を書けません", e);
        }
    }

    synchronized String text() {
        return String.join("\n", lines);
    }

    /** ? と # より後ろ（アカウントなどの情報が入りうる）は記録しない。 */
    static String shortUrl(String url) {
        if (url == null) {
            return "(なし)";
        }
        String u = url.split("[?#]", 2)[0];
        return u.length() > 140 ? u.substring(0, 140) + "…" : u;
    }
}
