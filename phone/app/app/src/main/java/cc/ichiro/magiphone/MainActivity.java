package cc.ichiro.magiphone;

import android.app.Activity;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Typeface;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.PowerManager;
import android.provider.Settings;
import android.view.View;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.Switch;
import android.widget.TextView;
import android.widget.Toast;

import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/** 上に「いまの様子」、準備が残っていれば次の 1 段だけ、そのあとに操作と記録。開いている間は 15 秒ごとに読み直す。 */
public final class MainActivity extends Activity {
    static final String SETUP = "curl -fsSL https://raw.githubusercontent.com/ichirocc/ColabMagi/"
            + "claude/project-thread-gsdg8a-phone/phone/setup.sh | bash -s claude/project-thread-gsdg8a-phone";
    private static final long EVERY_MS = 15000;

    private final Handler ui = new Handler(Looper.getMainLooper());
    private final ExecutorService bg = Executors.newSingleThreadExecutor();
    private TextView now, battery, steps, last, log;
    private Button next, stopJob;
    private Switch auto;
    private volatile String latestName = "", state = "", runnerVersion = "";
    private final Runnable tick = new Runnable() {
        @Override public void run() { readTermux(); ui.postDelayed(this, EVERY_MS); }
    };

    @Override
    protected void onCreate(Bundle s) {
        super.onCreate(s);
        float dp = getResources().getDisplayMetrics().density;
        LinearLayout col = new LinearLayout(this);
        col.setOrientation(LinearLayout.VERTICAL);
        col.setPadding((int) (20 * dp), (int) (16 * dp), (int) (20 * dp), (int) (16 * dp));

        TextView title = text(col, 24);
        title.setText(R.string.app_name);
        title.setTypeface(Typeface.DEFAULT_BOLD);
        now = text(col, 18);
        battery = text(col, 14);
        last = text(col, 14);

        steps = text(col, 16);
        steps.setPadding(0, (int) (16 * dp), 0, 0);
        next = button(col, "", v -> doNext());

        auto = new Switch(this);
        auto.setText("充電中に自動で回す（15 分ごと）");
        auto.setTextSize(16);
        auto.setPadding(0, (int) (16 * dp), 0, (int) (8 * dp));
        auto.setOnCheckedChangeListener((b, on) -> {
            if (on == prefs().getBoolean("on", false)) return;
            if (on) TickWorker.start(this); else TickWorker.stop(this);
            prefs().edit().putBoolean("on", on).apply();
            refresh();
        });
        col.addView(auto);
        button(col, "今すぐ 1 回", v -> { TickWorker.once(this); toast("頼みました。充電中なら 1 分ほどで始まります"); });
        stopJob = button(col, "動いている仕事を止める", v -> bg.execute(() -> {
            try { Termux.tick(this, "stop", "手で止めた"); } catch (Exception e) { say(e.getMessage()); }
        }));

        TextView h = text(col, 14);
        h.setText("Termux の記録");
        h.setTypeface(Typeface.DEFAULT_BOLD);
        h.setPadding(0, (int) (16 * dp), 0, 0);
        log = text(col, 13);
        log.setTypeface(Typeface.MONOSPACE);
        log.setTextIsSelectable(true);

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
        ui.post(tick);
        if (latestName.isEmpty()) bg.execute(() -> {   // 最新の版を一度だけ尋ねる
            try { latestName = TermuxGet.check(this).latestName; ui.post(this::refresh); } catch (Exception ignored) { }
        });
    }

    @Override
    protected void onPause() { super.onPause(); ui.removeCallbacks(tick); }

    @Override
    public void onRequestPermissionsResult(int code, String[] p, int[] r) { refresh(); }

    private android.content.SharedPreferences prefs() { return TickWorker.prefs(this); }

    // ---- 準備の段 ----

    private enum Step { TERMUX, SETUP, PERMISSION, BATTERY, AUTO, DONE }

    private boolean termux() { return TermuxGet.installedCode(this) >= 0 && !playTermux(); }
    /** Google Play 版の Termux には RUN_COMMAND が無く、ほかのアプリから呼べない（F-Droid 版が要る）。 */
    private boolean playTermux() { return TermuxGet.installedName(this).startsWith("googleplay"); }
    private boolean allowed() { return checkSelfPermission(Termux.PERMISSION) == PackageManager.PERMISSION_GRANTED; }
    private boolean batteryFree() { return getSystemService(PowerManager.class).isIgnoringBatteryOptimizations(getPackageName()); }
    private boolean ready() { return !runnerVersion.isEmpty() || prefs().getBoolean("ready", false); }

    private Step step() {
        if (!termux()) return Step.TERMUX;
        if (!allowed()) return Step.PERMISSION;   // 許可が無いと Termux の準備を確かめられない
        if (!ready()) return Step.SETUP;
        if (!batteryFree()) return Step.BATTERY;
        if (!prefs().getBoolean("on", false)) return Step.AUTO;
        return Step.DONE;
    }

    private void doNext() {
        switch (step()) {
            case TERMUX:
                if (playTermux()) startActivity(new Intent(Intent.ACTION_DELETE, Uri.parse("package:" + Termux.PKG)));
                else getTermux();
                break;
            case PERMISSION:
                prefs().edit().putBoolean("asked", true).apply();
                requestPermissions(new String[]{Termux.PERMISSION, "android.permission.POST_NOTIFICATIONS"}, 1);
                break;
            case SETUP: copySetup(); break;
            case BATTERY:
                startActivity(new Intent(Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS, Uri.parse("package:" + getPackageName())));
                break;
            case AUTO: auto.setChecked(true); break;
            default: break;
        }
    }

    private void refresh() {
        Battery b = Battery.now(this);
        boolean on = prefs().getBoolean("on", false);
        boolean running = state.startsWith("running ");
        if (running) {
            String[] w = state.split(" ");
            now.setText("回している: " + w[1] + "（" + w[2] + " 分）");
        } else {
            String why = b.whyNot(false);
            now.setText(!on ? "止めている" : why == null ? "待っている（次の仕事を 15 分ごとに見に行く）" : "待っている: " + why);
        }
        battery.setText((b.plugged ? "充電中 " : "電池 ") + b.pct + "%・" + b.celsius + "℃");
        last.setText("最後: " + prefs().getString("last", "まだ"));
        stopJob.setVisibility(running ? View.VISIBLE : View.GONE);
        if (auto.isChecked() != on) auto.setChecked(on);

        Step st = step();
        String tv = TermuxGet.installedCode(this) >= 0 ? TermuxGet.installedName(this) : "なし";
        steps.setText("準備\n"
                + mark(termux()) + " Termux " + tv + (tv.startsWith("googleplay") ? "（Google Play 版は呼べないので入れ替えが要る）" : latestName.isEmpty() || latestName.equals(tv) ? "" : "（F-Droid の最新 " + latestName + "）") + "\n"
                + mark(allowed()) + " Termux を呼ぶ許可\n"
                + mark(ready()) + " Termux の中の準備" + (runnerVersion.isEmpty() ? "" : "（版 " + runnerVersion + "）") + "\n"
                + mark(batteryFree()) + " 電池の最適化を外す\n"
                + mark(on) + " 自動で回す");
        String label;
        switch (st) {
            case TERMUX: label = playTermux() ? "Google Play 版の Termux を消す（次に F-Droid 版を入れる）" : "Termux を入れる（F-Droid、約 110 MB）"; break;
            case PERMISSION: label = "Termux を呼ぶ許可を出す"; break;
            case SETUP: label = "1 行をコピーして Termux を開く（貼って Enter）"; break;
            case BATTERY: label = "電池の最適化を外す"; break;
            case AUTO: label = "自動で回し始める"; break;
            default: label = "";
        }
        next.setText(label);
        next.setVisibility(st == Step.DONE ? View.GONE : View.VISIBLE);
        if (playTermux())
            log.setText("Google Play 版の Termux は、ほかのアプリから呼ぶ仕組みがありません。消して F-Droid 版を入れ、そのあと計算係も入れ直してください。");
        else if (termux() && !allowed() && prefs().getBoolean("asked", false))
            log.setText("Termux を呼ぶ許可が出ない状態です。計算係を Termux より先に入れたときに起きます。"
                    + "計算係をアンインストールして入れ直してください（Termux とトークンはそのまま）。");
    }

    private static String mark(boolean ok) { return ok ? "✓" : "○"; }

    /** Termux に、いまの様子と記録を尋ねる（許可があるときだけ）。 */
    private void readTermux() {
        if (!termux() || !allowed()) return;
        bg.execute(() -> {
            try {
                Termux.Pending p = Termux.tick(this, "state");
                if (p.await(20)) {
                    String[] l = p.text().split("\n");
                    state = l.length > 0 ? l[0].trim() : "";
                    runnerVersion = l.length > 1 ? l[1].trim() : "?";
                    prefs().edit().putBoolean("ready", true).apply();
                }
                Termux.Pending q = Termux.tick(this, "status", "12");
                String t = q.await(20) ? q.text() : "Termux から返事がない（Termux を一度開くと直ることがあります）";
                ui.post(() -> { log.setText(t.isEmpty() ? "（まだ記録なし）" : t); refresh(); });
            } catch (Exception e) { say("Termux を呼べない: " + e.getMessage()); }
        });
    }

    /** F-Droid の版と比べ、古いか無ければ取ってきて入れる。 */
    private void getTermux() {
        if (!getPackageManager().canRequestPackageInstalls()) {
            toast("このアプリに「不明なアプリのインストール」を許可して、もう一度押してください");
            startActivity(new Intent(Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES, Uri.parse("package:" + getPackageName())));
            return;
        }
        log.setText("F-Droid に版を尋ねています…");
        bg.execute(() -> {
            try {
                TermuxGet.Versions v = TermuxGet.check(this);
                latestName = v.latestName;
                if (v.installedName.startsWith("googleplay")) { say("Google Play 版の Termux です。更新は Play ストアでしてください"); return; }
                if (!v.needed()) { say("Termux は最新です（" + v.installedName + "）"); return; }
                TermuxGet.install(this, v.latest, this::say);
            } catch (Exception e) { say("失敗: " + e.getMessage()); }
        });
    }

    private void copySetup() {
        getSystemService(ClipboardManager.class).setPrimaryClip(ClipData.newPlainText("setup", SETUP));
        toast("コピーしました。Termux の画面を長押しして Paste、Enter");
        Intent i = getPackageManager().getLaunchIntentForPackage(Termux.PKG);
        if (i != null) startActivity(i);
    }

    private void say(String s) { ui.post(() -> { log.setText(s); refresh(); }); }

    private TextView text(LinearLayout col, float sp) {
        TextView t = new TextView(this);
        t.setTextSize(sp);
        col.addView(t);
        return t;
    }

    private Button button(LinearLayout col, String label, View.OnClickListener l) {
        Button b = new Button(this);
        b.setText(label);
        b.setAllCaps(false);
        b.setOnClickListener(l);
        col.addView(b);
        return b;
    }

    private void toast(String s) { Toast.makeText(this, s, Toast.LENGTH_LONG).show(); }
}
