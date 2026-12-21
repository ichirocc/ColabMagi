package cc.ichiro.colabkeeper;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.PowerManager;
import android.provider.Settings;
import android.view.Gravity;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.TextView;

import java.util.ArrayDeque;

import org.mozilla.geckoview.AllowOrDeny;
import org.mozilla.geckoview.GeckoResult;
import org.mozilla.geckoview.GeckoRuntime;
import org.mozilla.geckoview.GeckoSession;
import org.mozilla.geckoview.GeckoView;

/**
 * Colab のページを開いたままにする個人用ブラウザー。
 * - 中身は Firefox と同じ GeckoView（Google のログインがふつうのブラウザーとして通る）
 * - KeepService の通知が出ている間、画面を消しても別のアプリに移ってもページは動き続ける
 * - ページの操作（クリックや入力）を自動で行うことはしない
 */
public class MainActivity extends Activity {
    static final String URL_TRANSLATE =
            "https://colab.research.google.com/github/ichirocc/ColabMagi/blob/claude/project-thread-uqmpqm/notebooks/magi_colab_run.ipynb";
    static final String URL_ASR =
            "https://colab.research.google.com/github/ichirocc/ColabMagi/blob/claude/project-thread-eqbu74/notebooks/asr_colab_run.ipynb";

    private static GeckoRuntime sRuntime;
    private static final ArrayDeque<GeckoSession> sSessions = new ArrayDeque<>();   // 末尾 = いま表示中（ログインなどの別窓を重ねる）
    private final Handler ui = new Handler(Looper.getMainLooper());
    private GeckoView view;
    private TextView status;
    private boolean canGoBack;

    @Override
    protected void onCreate(Bundle b) {
        super.onCreate(b);
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setFitsSystemWindows(true);
        LinearLayout bar = new LinearLayout(this);
        bar.setOrientation(LinearLayout.HORIZONTAL);
        bar.setGravity(Gravity.CENTER_VERTICAL);
        bar.addView(button("翻訳", () -> open(URL_TRANSLATE)));
        bar.addView(button("音声", () -> open(URL_ASR)));
        bar.addView(button("再読込", () -> current().reload()));
        bar.addView(button("電池", this::askBattery));
        status = new TextView(this);
        status.setTextSize(11);
        status.setPadding(12, 0, 0, 0);
        bar.addView(status, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1));
        root.addView(bar, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));
        view = new GeckoView(this);
        root.addView(view, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1));
        setContentView(root);

        if (sRuntime == null) {
            sRuntime = GeckoRuntime.create(getApplicationContext());
        }
        if (sSessions.isEmpty()) {
            GeckoSession s = newSession();
            s.open(sRuntime);
            sSessions.addLast(s);
            s.loadUri(URL_TRANSLATE);
        }
        show();

        if (Build.VERSION.SDK_INT >= 33 && checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[] {Manifest.permission.POST_NOTIFICATIONS}, 1);
        }
        startForegroundService(new Intent(this, KeepService.class));
        refreshStatus();
    }

    private Button button(String label, Runnable r) {
        Button bt = new Button(this);
        bt.setText(label);
        bt.setTextSize(12);
        bt.setMinWidth(0);
        bt.setMinimumWidth(0);
        bt.setOnClickListener(v -> r.run());
        return bt;
    }

    private GeckoSession current() {
        return sSessions.getLast();
    }

    private void open(String url) {
        while (sSessions.size() > 1) {      // 別窓は閉じて、最初のページで開く
            sSessions.removeLast().close();
        }
        show();
        current().loadUri(url);
    }

    private void show() {
        GeckoSession s = current();
        if (view.getSession() != s) {
            view.releaseSession();
            view.setSession(s);
        }
        keepActive();
    }

    /** 裏に回ってもページを止めない（タイマーや通信を続けさせる）。 */
    private void keepActive() {
        for (GeckoSession s : sSessions) {
            if (s.isOpen()) {
                s.setActive(true);
                s.setPriorityHint(GeckoSession.PRIORITY_HIGH);
            }
        }
    }

    private GeckoSession newSession() {
        GeckoSession s = new GeckoSession();
        // ページからの確認（「このページを離れますか」など）を受け取る。受け取り手が無いと、Colab の実行中は
        // 再読込・別ページへの移動が黙って取り消される（再読込ボタンが反応しなかった原因）
        s.setPromptDelegate(new GeckoSession.PromptDelegate() {
            @Override
            public GeckoResult<PromptResponse> onBeforeUnloadPrompt(GeckoSession session, BeforeUnloadPrompt prompt) {
                GeckoResult<PromptResponse> res = new GeckoResult<>();
                new AlertDialog.Builder(MainActivity.this)
                        .setMessage("このページを読み込み直します（または離れます）。Colab の裏の学習は止まりません。")
                        .setPositiveButton("読み込み直す", (d, w) -> res.complete(prompt.confirm(AllowOrDeny.ALLOW)))
                        .setNegativeButton("やめる", (d, w) -> res.complete(prompt.confirm(AllowOrDeny.DENY)))
                        .setOnCancelListener(d -> res.complete(prompt.confirm(AllowOrDeny.DENY)))
                        .show();
                return res;
            }

            @Override
            public GeckoResult<PromptResponse> onAlertPrompt(GeckoSession session, AlertPrompt prompt) {
                GeckoResult<PromptResponse> res = new GeckoResult<>();
                new AlertDialog.Builder(MainActivity.this)
                        .setMessage(prompt.message)
                        .setPositiveButton("OK", (d, w) -> res.complete(prompt.dismiss()))
                        .setOnCancelListener(d -> res.complete(prompt.dismiss()))
                        .show();
                return res;
            }

            @Override
            public GeckoResult<PromptResponse> onButtonPrompt(GeckoSession session, ButtonPrompt prompt) {
                GeckoResult<PromptResponse> res = new GeckoResult<>();
                new AlertDialog.Builder(MainActivity.this)
                        .setMessage(prompt.message)
                        .setPositiveButton("OK", (d, w) -> res.complete(prompt.confirm(ButtonPrompt.Type.POSITIVE)))
                        .setNegativeButton("キャンセル", (d, w) -> res.complete(prompt.confirm(ButtonPrompt.Type.NEGATIVE)))
                        .setOnCancelListener(d -> res.complete(prompt.dismiss()))
                        .show();
                return res;
            }
        });
        s.setNavigationDelegate(new GeckoSession.NavigationDelegate() {
            @Override
            public void onCanGoBack(GeckoSession session, boolean can) {
                if (session == current()) {
                    canGoBack = can;
                }
            }

            @Override
            public GeckoResult<GeckoSession> onNewSession(GeckoSession session, String uri) {
                // ログインやドライブの許可は別窓で開く。開いた窓を上に重ねて表示し、閉じたら元のページへ戻る
                final GeckoSession child = newSession();
                sSessions.addLast(child);
                showWhenOpen(child, 0);
                return GeckoResult.fromValue(child);
            }
        });
        s.setContentDelegate(new GeckoSession.ContentDelegate() {
            @Override
            public void onCloseRequest(GeckoSession session) {
                closeSession(session);
            }

            @Override
            public void onCrash(GeckoSession session) {
                // ページの処理が落ちたら開き直す（Colab は同じ実行に再接続する）
                ui.post(() -> {
                    if (!session.isOpen()) {
                        session.open(sRuntime);
                    }
                    session.loadUri(session == sSessions.getFirst() ? URL_TRANSLATE : "about:blank");
                    show();
                });
            }

            @Override
            public void onKill(GeckoSession session) {
                onCrash(session);
            }
        });
        return s;
    }

    private void showWhenOpen(GeckoSession child, int tries) {
        ui.postDelayed(() -> {
            if (!sSessions.contains(child)) {
                return;
            }
            if (child.isOpen()) {
                show();
            } else if (tries < 40) {
                showWhenOpen(child, tries + 1);
            }
        }, 100);
    }

    private void closeSession(GeckoSession session) {
        if (sSessions.size() <= 1 || !sSessions.contains(session)) {
            return;
        }
        boolean top = session == current();
        sSessions.remove(session);
        if (top) {
            view.releaseSession();
        }
        session.close();
        show();
    }

    private void askBattery() {
        try {
            startActivity(new Intent(Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS, Uri.parse("package:" + getPackageName())));
        } catch (Exception e) {
            startActivity(new Intent(Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS));
        }
    }

    private void refreshStatus() {
        PowerManager pm = (PowerManager) getSystemService(POWER_SERVICE);
        boolean ok = pm.isIgnoringBatteryOptimizations(getPackageName());
        status.setText(ok ? "維持中（電池の制限なし）" : "「電池」を押して制限を外してください");
    }

    @Override
    protected void onResume() {
        super.onResume();
        startForegroundService(new Intent(this, KeepService.class));
        keepActive();
        refreshStatus();
    }

    @Override
    protected void onStop() {
        super.onStop();
        keepActive();   // 画面から外れても止めない
    }

    @Override
    public void onBackPressed() {
        if (sSessions.size() > 1) {
            closeSession(current());
        } else if (canGoBack) {
            current().goBack();
        } else {
            moveTaskToBack(true);   // 終了せず裏へ回す
        }
    }
}
