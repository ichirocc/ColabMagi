package cc.ichiro.colabkeeper;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.graphics.Typeface;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.PowerManager;
import android.provider.Settings;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.PopupMenu;
import android.widget.TextView;

import java.util.EnumMap;
import java.util.Map;

import org.mozilla.geckoview.GeckoSession;
import org.mozilla.geckoview.GeckoView;

/** 画面。上に小さなボタンの列、下に Colab のページ。ページそのものは Keeper が持つ（画面が無くなっても続く）。 */
public class MainActivity extends Activity {
    private static final int ON = 0xFF8AB4F8;       // いま開いているページのボタンの色
    private static final int WARN = 0xFFFFB74D;
    private static final int ASK_NOTIFY = 1;
    private static final int ASK_CAMERA = 2;

    private Keeper keeper;
    private KeepLog log;
    private GeckoView view;
    private TextView status;
    private final Map<Keeper.Page, Button> tabs = new EnumMap<>(Keeper.Page.class);
    private int tabColor;
    private boolean onScreen;

    @Override
    protected void onCreate(Bundle b) {
        super.onCreate(b);
        log = KeepLog.get(this);
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setFitsSystemWindows(true);
        LinearLayout bar = new LinearLayout(this);
        bar.setOrientation(LinearLayout.HORIZONTAL);
        bar.setGravity(Gravity.CENTER_VERTICAL);
        for (Keeper.Page p : Keeper.Page.values()) {
            Button t = button(p.label, () -> keeper.open(p));
            tabs.put(p, t);
            tabColor = t.getCurrentTextColor();
            bar.addView(t);
        }
        bar.addView(button("再読込", () -> keeper.reload()));
        status = new TextView(this);
        status.setTextSize(12);
        status.setPadding(16, 0, 0, 0);
        status.setOnClickListener(v -> {
            if (!batteryFree()) {
                askBattery();
            }
        });
        bar.addView(status, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1));
        Button more = button("︙", null);
        more.setContentDescription("メニュー");
        more.setOnClickListener(this::showMenu);
        bar.addView(more);
        root.addView(bar, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        view = new GeckoView(this);
        root.addView(view, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1));
        setContentView(root);

        keeper = Keeper.get(this);
        keeper.attach(this);
        openTestPage(getIntent());
        if (Build.VERSION.SDK_INT >= 33 && checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[] {Manifest.permission.POST_NOTIFICATIONS}, ASK_NOTIFY);
        } else {
            askBatteryOnce();
        }
    }

    @Override
    public void onRequestPermissionsResult(int code, String[] permissions, int[] results) {
        super.onRequestPermissionsResult(code, permissions, results);
        if (code == ASK_CAMERA) {
            keeper.cameraAnswered();
        } else {
            askBatteryOnce();
        }
    }

    void askCamera() {
        requestPermissions(new String[] {Manifest.permission.CAMERA}, ASK_CAMERA);
    }

    private Button button(String label, Runnable r) {
        Button bt = new Button(this);
        bt.setText(label);
        bt.setTextSize(13);
        bt.setMinWidth(0);
        bt.setMinimumWidth(0);
        bt.setOnClickListener(v -> {
            log.add("ボタン「" + label + "」");
            try {
                r.run();
            } catch (RuntimeException e) {
                log.add("ボタン「" + label + "」で失敗: " + e);
            }
        });
        return bt;
    }

    private void showMenu(View anchor) {
        PopupMenu m = new PopupMenu(this, anchor);
        m.getMenu().add("記録").setOnMenuItemClickListener(i -> {
            showLog();
            return true;
        });
        if (!batteryFree()) {
            m.getMenu().add("電池の制限を外す").setOnMenuItemClickListener(i -> {
                askBattery();
                return true;
            });
        }
        m.show();
    }

    private void showLog() {
        final String text = "Colab キーパー " + BuildConfig.VERSION_NAME + " / Android " + Build.VERSION.RELEASE + "\n" + log.text();
        new AlertDialog.Builder(this)
                .setTitle("記録")
                .setMessage(text)
                .setPositiveButton("共有", (d, w) -> {
                    Intent i = new Intent(Intent.ACTION_SEND);
                    i.setType("text/plain");
                    i.putExtra(Intent.EXTRA_SUBJECT, "Colab キーパーの記録");
                    i.putExtra(Intent.EXTRA_TEXT, text);
                    startActivity(Intent.createChooser(i, "記録を共有"));
                })
                .setNegativeButton("閉じる", null)
                .show();
    }

    /** Keeper の今の状態を画面に映す。 */
    void refresh() {
        GeckoSession s = keeper == null ? null : keeper.top();
        if (onScreen && s != null && s.isOpen() && view.getSession() != s) {
            view.releaseSession();
            view.setSession(s);
        }
        Keeper.Page now = keeper == null ? null : keeper.page();
        for (Map.Entry<Keeper.Page, Button> e : tabs.entrySet()) {
            boolean on = e.getKey() == now;
            e.getValue().setTextColor(on ? ON : tabColor);
            e.getValue().setTypeface(on ? Typeface.DEFAULT_BOLD : Typeface.DEFAULT);
        }
        String note = keeper == null ? null : keeper.note();
        boolean free = batteryFree();
        status.setText(note != null ? note : free ? "維持中\nv" + BuildConfig.VERSION_NAME : "電池の制限あり\n（押して外す）");
        status.setTextColor(note == null && free ? 0xFF9AA0A6 : WARN);
    }

    void releaseView() {
        view.releaseSession();
    }

    boolean isOnScreen() {
        return onScreen;
    }

    private boolean batteryFree() {
        return ((PowerManager) getSystemService(POWER_SERVICE)).isIgnoringBatteryOptimizations(getPackageName());
    }

    /** 入れて最初に開いたときだけ、こちらから聞く（以後は、上の「電池の制限あり」を押したとき）。 */
    private void askBatteryOnce() {
        SharedPreferences prefs = getPreferences(MODE_PRIVATE);
        if (!batteryFree() && !prefs.getBoolean("askedBattery", false)) {
            prefs.edit().putBoolean("askedBattery", true).apply();
            askBattery();
        }
    }

    private void askBattery() {
        try {
            startActivity(new Intent(Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS, Uri.parse("package:" + getPackageName())));
        } catch (RuntimeException e) {
            startActivity(new Intent(Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS));
        }
    }

    /** 動作確認用（開発版だけ）: adb から渡したページを開く。渡す版では使えない。 */
    private void openTestPage(Intent i) {
        String test = BuildConfig.DEBUG && i != null ? i.getStringExtra("url") : null;
        if (test != null) {
            keeper.top().loadUri(test);
        }
    }

    @Override
    protected void onNewIntent(Intent i) {
        super.onNewIntent(i);
        openTestPage(i);
    }

    @Override
    protected void onStart() {
        super.onStart();
        onScreen = true;
        startForegroundService(new Intent(this, KeepService.class));
        keeper.ensureOpen("画面を開いた", false);
        keeper.keepActive();
    }

    @Override
    protected void onResume() {
        super.onResume();
        refresh();      // 電池の設定から戻ったとき
    }

    @Override
    protected void onStop() {
        super.onStop();
        onScreen = false;
        view.releaseSession();  // 付けたままだと、このあと描く場所が消えるときに GeckoView がページを「見えていない」扱いにする
        keeper.keepActive();
    }

    @Override
    protected void onDestroy() {
        keeper.detach(this);
        super.onDestroy();
    }

    @Override
    public void onBackPressed() {
        if (!keeper.back()) {
            moveTaskToBack(true);       // 終了せず裏へ回す
        }
    }
}
