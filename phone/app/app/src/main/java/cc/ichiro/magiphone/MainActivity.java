package cc.ichiro.magiphone;

import android.app.Activity;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.view.View;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

import java.util.concurrent.Executors;

/** 準備の 3 段と、回す・止める・記録を見る。 */
public final class MainActivity extends Activity {
    static final String SETUP = "curl -fsSL https://raw.githubusercontent.com/ichirocc/ColabMagi/"
            + "claude/project-thread-gsdg8a-phone/phone/setup.sh | bash -s claude/project-thread-gsdg8a-phone";

    private TextView status, log;
    private volatile String latestName = "";
    private Button toggle;

    @Override
    protected void onCreate(Bundle s) {
        super.onCreate(s);
        LinearLayout col = new LinearLayout(this);
        col.setOrientation(LinearLayout.VERTICAL);
        int pad = (int) (16 * getResources().getDisplayMetrics().density);
        col.setPadding(pad, pad, pad, pad);
        status = new TextView(this);
        status.setTextSize(16);
        col.addView(status);
        col.addView(button("1. Termux を入れる・新しくする", v -> getTermux()));
        col.addView(button("2. Termux に貼る 1 行をコピーして Termux を開く", v -> copySetup()));
        col.addView(button("3. Termux を呼ぶ許可・通知・電池の最適化を外す", v -> {
            TickWorker.prefs(this).edit().putBoolean("asked", true).apply();
            requestPermissions(new String[]{Termux.PERMISSION, "android.permission.POST_NOTIFICATIONS"}, 1);
            // 裏から通知つきで動き始めるには、このアプリが電池の最適化の対象外である必要がある（Android 12 以降）
            if (!getSystemService(android.os.PowerManager.class).isIgnoringBatteryOptimizations(getPackageName()))
                startActivity(new Intent(android.provider.Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS, Uri.parse("package:" + getPackageName())));
        }));
        toggle = button("", v -> {
            boolean on = TickWorker.prefs(this).getBoolean("on", false);
            if (on) TickWorker.stop(this); else TickWorker.start(this);
            TickWorker.prefs(this).edit().putBoolean("on", !on).apply();
            refresh();
        });
        col.addView(toggle);
        col.addView(button("今すぐ 1 回（充電中のとき）", v -> { TickWorker.once(this); toast("頼みました"); }));
        col.addView(button("Termux の記録を見る", v -> showLog()));
        col.addView(button("動いている仕事を止める", v -> Executors.newSingleThreadExecutor().execute(() -> {
            try { Termux.tick(this, "stop", "手で止めた"); } catch (Exception e) { runOnUiThread(() -> toast(e.getMessage())); }
        })));
        log = new TextView(this);
        log.setTextIsSelectable(true);
        col.addView(log);
        ScrollView sv = new ScrollView(this);
        sv.addView(col);
        // Android 15 は画面の端まで描くので、上の時計の帯と下の操作の帯の分だけ空ける
        sv.setOnApplyWindowInsetsListener((v, in) -> {
            android.graphics.Insets b = in.getInsets(android.view.WindowInsets.Type.systemBars());
            v.setPadding(b.left, b.top, b.right, b.bottom);
            return in;
        });
        setContentView(sv);
    }

    @Override
    protected void onResume() {
        super.onResume();
        refresh();
        if (latestName.isEmpty()) Executors.newSingleThreadExecutor().execute(() -> {   // 最新の版を一度だけ尋ねて並べる
            try { latestName = TermuxGet.check(this).latestName; runOnUiThread(this::refresh); } catch (Exception ignored) { }
        });
    }

    @Override
    public void onRequestPermissionsResult(int code, String[] p, int[] r) { refresh(); }

    private void refresh() {
        boolean termux = installed();
        boolean allowed = checkSelfPermission(Termux.PERMISSION) == PackageManager.PERMISSION_GRANTED;
        boolean on = TickWorker.prefs(this).getBoolean("on", false);
        status.setText("Termux: " + (termux ? TermuxGet.installedName(this) : "なし") + (latestName.isEmpty() ? "" : "（最新 " + latestName + "）") + "\n呼ぶ許可: " + (allowed ? "あり" : "なし")
                + "\n電池の最適化: " + (getSystemService(android.os.PowerManager.class).isIgnoringBatteryOptimizations(getPackageName()) ? "外した" : "かかっている（裏で始められないことがある）")
                + "\n" + (on ? "回している（充電中に 15 分ごと）" : "止めている")
                + "\nいま: " + Battery.now(this) + "\n最後: " + TickWorker.prefs(this).getString("last", "まだ"));
        toggle.setText(on ? "止める" : "回し始める");
        if (termux && !allowed && getPackageManager().checkPermission(Termux.PERMISSION, getPackageName()) != PackageManager.PERMISSION_GRANTED
                && TickWorker.prefs(this).getBoolean("asked", false))
            log.setText("Termux を呼ぶ許可が出せない状態です。計算係を Termux より先に入れたときに起きます。"
                    + "計算係をアンインストールして入れ直し、ボタン 3 を押してください（Termux とトークンはそのまま）。");
    }

    /** F-Droid の版と比べ、古いか無ければ取ってきて入れる。 */
    private void getTermux() {
        if (!getPackageManager().canRequestPackageInstalls()) {
            toast("このアプリに「不明なアプリのインストール」を許可して、もう一度押してください");
            startActivity(new Intent(android.provider.Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES, Uri.parse("package:" + getPackageName())));
            return;
        }
        log.setText("F-Droid に版を尋ねています…");
        Executors.newSingleThreadExecutor().execute(() -> {
            try {
                TermuxGet.Versions v = TermuxGet.check(this);
                latestName = v.latestName;
                if (!v.needed()) { say("Termux は最新です（" + v.installedName + "）"); return; }
                TermuxGet.install(this, v.latest, this::say);
            } catch (Exception e) { say("失敗: " + e.getMessage()); }
        });
    }

    private void say(String s) { runOnUiThread(() -> { log.setText(s); refresh(); }); }

    private boolean installed() {
        try { getPackageManager().getPackageInfo(Termux.PKG, 0); return true; }
        catch (PackageManager.NameNotFoundException e) { return false; }
    }

    private void copySetup() {
        getSystemService(ClipboardManager.class).setPrimaryClip(ClipData.newPlainText("setup", SETUP));
        toast("コピーしました。Termux に貼って Enter。途中で GitHub のトークンを聞かれます");
        Intent i = getPackageManager().getLaunchIntentForPackage(Termux.PKG);
        if (i != null) startActivity(i);
    }

    private void showLog() {
        log.setText("読んでいます…");
        Executors.newSingleThreadExecutor().execute(() -> {
            String t;
            try {
                Termux.Pending p = Termux.tick(this, "status", "20");
                t = p.await(30) ? p.text() : "Termux から返事がない";
            } catch (Exception e) { t = "失敗: " + e.getMessage(); }
            String shown = t.isEmpty() ? "（まだ記録なし）" : t;
            new Handler(Looper.getMainLooper()).post(() -> log.setText(shown));
        });
    }

    private Button button(String text, View.OnClickListener l) {
        Button b = new Button(this);
        b.setText(text);
        b.setAllCaps(false);
        b.setOnClickListener(l);
        return b;
    }

    private void toast(String s) { Toast.makeText(this, s, Toast.LENGTH_LONG).show(); }
}
