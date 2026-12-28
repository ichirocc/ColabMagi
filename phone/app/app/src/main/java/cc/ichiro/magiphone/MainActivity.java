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
        col.addView(button("1. Termux を入れる（F-Droid）", v -> open("https://f-droid.org/packages/com.termux/")));
        col.addView(button("2. Termux に貼る 1 行をコピーして Termux を開く", v -> copySetup()));
        col.addView(button("3. Termux を呼ぶ許可と通知の許可", v -> requestPermissions(
                new String[]{Termux.PERMISSION, "android.permission.POST_NOTIFICATIONS"}, 1)));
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
        setContentView(sv);
    }

    @Override
    protected void onResume() { super.onResume(); refresh(); }

    @Override
    public void onRequestPermissionsResult(int code, String[] p, int[] r) { refresh(); }

    private void refresh() {
        boolean termux = installed();
        boolean allowed = checkSelfPermission(Termux.PERMISSION) == PackageManager.PERMISSION_GRANTED;
        boolean on = TickWorker.prefs(this).getBoolean("on", false);
        status.setText("Termux: " + (termux ? "あり" : "なし") + "\n呼ぶ許可: " + (allowed ? "あり" : "なし")
                + "\n" + (on ? "回している（充電中に 15 分ごと）" : "止めている")
                + "\nいま: " + Battery.now(this) + "\n最後: " + TickWorker.prefs(this).getString("last", "まだ"));
        toggle.setText(on ? "止める" : "回し始める");
    }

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

    private void open(String url) { startActivity(new Intent(Intent.ACTION_VIEW, Uri.parse(url))); }

    private void toast(String s) { Toast.makeText(this, s, Toast.LENGTH_LONG).show(); }
}
