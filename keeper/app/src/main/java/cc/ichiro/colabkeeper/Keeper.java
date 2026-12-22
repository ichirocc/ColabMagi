package cc.ichiro.colabkeeper;

import android.Manifest;
import android.app.ActivityManager;
import android.app.AlertDialog;
import android.app.ApplicationExitInfo;
import android.content.Context;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.net.ConnectivityManager;
import android.net.Network;
import android.net.Uri;
import android.os.Build;
import android.os.Handler;
import android.os.Looper;
import android.os.SystemClock;
import android.view.View;
import android.view.ViewGroup;
import android.widget.ArrayAdapter;
import android.widget.EditText;
import android.widget.ListView;

import java.text.SimpleDateFormat;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Date;
import java.util.List;
import java.util.Locale;
import java.util.function.Supplier;

import org.mozilla.geckoview.AllowOrDeny;
import org.mozilla.geckoview.GeckoResult;
import org.mozilla.geckoview.GeckoRuntime;
import org.mozilla.geckoview.GeckoSession;
import org.mozilla.geckoview.GeckoSession.PermissionDelegate;
import org.mozilla.geckoview.GeckoSession.PermissionDelegate.ContentPermission;
import org.mozilla.geckoview.GeckoSession.PromptDelegate.PromptResponse;
import org.mozilla.geckoview.SlowScriptResponse;
import org.mozilla.geckoview.WebRequestError;

/**
 * 開いているページの持ち主（アプリに 1 つ）。
 * 画面（MainActivity）が作り直されても、画面が無く常駐（KeepService）だけになっても、ページはここで保つ。
 * - 中身は Firefox と同じ GeckoView（Google のログインがふつうのブラウザーとして通る）
 * - ページが落ちた・アプリごと止められたときは、最後に開いていた Colab のページを開き直す
 * - ページの操作（クリックや入力）を自動で行うことはしない
 * すべてメインスレッドから呼ぶ。
 */
final class Keeper {
    /** ボタンで開くページ。 */
    enum Page {
        TRANSLATE("翻訳", "https://colab.research.google.com/github/ichirocc/ColabMagi/blob/claude/project-thread-uqmpqm/notebooks/magi_colab_run.ipynb"),
        ASR("音声", "https://colab.research.google.com/github/ichirocc/ColabMagi/blob/claude/project-thread-eqbu74/notebooks/asr_colab_run.ipynb");

        final String label;
        final String url;

        Page(String label, String url) {
            this.label = label;
            this.url = url;
        }

        static Page of(String url) {
            for (Page p : values()) {
                if (url.startsWith(p.url)) {
                    return p;
                }
            }
            return null;        // 自分で開いた別の Colab のページ
        }
    }

    private static final String COLAB = "https://colab.research.google.com/";
    private static final long START_WAIT_MS = 4000;             // 読み込みがこの時間で始まらなければ、窓を作り直す
    private static final long RECOVER_WINDOW_MS = 30 * 60_000;  // この間に何度も落ちるときは、間をあけて開き直す
    private static Keeper instance;

    static Keeper get(Context c) {
        if (instance == null) {
            instance = new Keeper(c.getApplicationContext());
        }
        return instance;
    }

    private final Context app;
    private final SharedPreferences prefs;
    private final KeepLog log;
    private final Handler ui = new Handler(Looper.getMainLooper());
    private final GeckoRuntime runtime;
    private final ArrayDeque<GeckoSession> sessions = new ArrayDeque<>();  // 先頭 = Colab のページ、末尾 = いま見せる窓（ログインなど）
    private MainActivity front;         // 画面（無ければ null）
    private AlertDialog dialog;         // ページからの問いを表示中
    private String url;                 // Colab のページの今の場所（開き直すときに使う）
    private String pendingUrl;          // ボタンで開こうとしている場所（読み込みが始まったら null）
    private boolean canGoBack;
    private int navSeq;                 // 移動の要求の通し番号（新しい要求や取り消しがあれば、前の要求の後始末はしない）
    private String note;                // 開き直しを待っているときの説明（画面の上に出す）
    private boolean tell;               // 裏で開き直しているところ（読み込めたら通知する）
    private long recoverStart;
    private int recoveries;
    private boolean offline;            // ネットにつながらず読み込めなかった（つながったら、待たずに開き直す）
    private int offlineTries;
    private final List<PermissionDelegate.Callback> cameraAsks = new ArrayList<>();     // カメラの許可を Android に聞いている間、待たせているページ

    private Keeper(Context app) {
        this.app = app;
        prefs = app.getSharedPreferences("keeper", Context.MODE_PRIVATE);
        log = KeepLog.get(app);
        url = prefs.getString("url", Page.TRANSLATE.url);
        log.add("起動 v" + BuildConfig.VERSION_NAME + "（Android " + Build.VERSION.RELEASE + "）" + lastExit());
        runtime = GeckoRuntime.create(app);
        app.getSystemService(ConnectivityManager.class).registerDefaultNetworkCallback(new ConnectivityManager.NetworkCallback() {
            @Override
            public void onAvailable(Network network) {
                if (offline) {
                    offline = false;
                    log.add("ネットにつながりました");
                    reopenIn(3, "ネットにつながりました");
                }
            }
        }, ui);
    }

    /** 前回アプリが止まった理由（裏で止められたかどうかを記録で分かるように）。 */
    private String lastExit() {
        if (Build.VERSION.SDK_INT < 30) {
            return "";
        }
        try {
            ActivityManager am = (ActivityManager) app.getSystemService(Context.ACTIVITY_SERVICE);
            for (ApplicationExitInfo i : am.getHistoricalProcessExitReasons(null, 0, 8)) {
                if (app.getPackageName().equals(i.getProcessName())) {      // ページの処理（別プロセス）は除く
                    return " 前回の終了: 理由 " + i.getReason() + "・" + new SimpleDateFormat("MM-dd HH:mm", Locale.US).format(new Date(i.getTimestamp()));
                }
            }
        } catch (RuntimeException e) {
            return "";
        }
        return "";
    }

    // ---- 画面とのやりとり ----

    void attach(MainActivity a) {
        if (front != null && front != a) {
            front.releaseView();        // 作り直される前の画面が窓を持ったままだと、新しい画面に出せない
        }
        front = a;
        ensureOpen("起動", false);
        changed();
    }

    void detach(MainActivity a) {
        a.releaseView();
        if (front == a) {
            front = null;
            if (dialog != null) {
                dialog.dismiss();
            }
        }
    }

    /** 開いているページ（「翻訳」「音声」以外なら null）。 */
    Page page() {
        return Page.of(url);
    }

    private String label() {
        return page() == null ? "Colab" : page().label;
    }

    GeckoSession top() {
        return sessions.peekLast();
    }

    String note() {
        return note;
    }

    /** 窓が無ければ、最後に開いていたページを開く。 */
    void ensureOpen(String why, boolean restarted) {
        if (sessions.isEmpty()) {
            log.add(why + ": 「" + label() + "」を開きます");
            openFresh(url);
            tell = restarted;
        }
    }

    void open(Page p) {
        while (sessions.size() > 1) {       // ログインなどの別窓は閉じて、Colab のページで開く
            sessions.removeLast().close();
        }
        changed();
        navigate(p.url);
    }

    void reload() {
        GeckoSession s = top();
        if (s != null && s.isOpen()) {
            s.reload();
            watchStart(url);
        } else {
            openFresh(url);
        }
    }

    /** 戻る。戻る先が無ければ false。 */
    boolean back() {
        if (sessions.size() > 1) {
            closeSession(top());
            return true;
        }
        if (canGoBack && top() != null) {
            top().goBack();
            return true;
        }
        return false;
    }

    /** 終了（通知の「終了」）: ページを閉じて、画面も閉じる。 */
    void shutdown() {
        log.add("終了します");
        navSeq++;
        MainActivity a = front;
        if (a != null) {
            a.releaseView();
            a.finishAndRemoveTask();
        }
        closeAll();
    }

    // ---- 開く・作り直す ----

    private void navigate(String to) {
        GeckoSession s = sessions.peekFirst();
        if (s == null || !s.isOpen()) {
            openFresh(to);
            return;
        }
        s.loadUri(to);
        watchStart(to);
    }

    private void openFresh(String to) {
        navSeq++;
        pendingUrl = null;
        note = null;
        tell = false;
        closeAll();
        GeckoSession s = newSession();
        s.open(runtime);
        sessions.addLast(s);
        changed();
        s.loadUri(to);
    }

    private void closeAll() {
        if (front != null) {
            front.releaseView();
        }
        while (!sessions.isEmpty()) {
            sessions.removeLast().close();
        }
        canGoBack = false;
    }

    /** 読み込みが始まらないとき（ページが固まっているなど）は、窓を作り直して開く。ページからの問いを表示中・「やめる」を選んだときは何もしない。 */
    private void watchStart(String to) {
        final int seq = ++navSeq;
        pendingUrl = to;
        ui.postDelayed(() -> {
            if (seq == navSeq && pendingUrl != null && dialog == null) {
                log.add("読み込みが始まらないので、窓を作り直して開きます");
                openFresh(to);
            }
        }, START_WAIT_MS);
    }

    /** 画面・通知の表示を今の状態に合わせ、裏に回ってもページが止まらないようにする（タイマーや通信を続けさせる）。 */
    private void changed() {
        for (GeckoSession s : sessions) {
            if (s.isOpen()) {
                s.setActive(true);
                s.setPriorityHint(GeckoSession.PRIORITY_HIGH);
            }
        }
        if (front != null) {
            front.refresh();
        }
        KeepService.refresh(app, label());
    }

    void keepActive() {
        changed();
    }

    /** ページの処理が落ちた（または Android に止められた）。Colab の学習は裏で続いているので、同じページを開き直す。 */
    private void lost(GeckoSession session, String how) {
        final boolean base = session == sessions.peekFirst();
        log.add(how + (base ? "" : "（別窓）"));
        ui.post(() -> {
            if (!base) {
                closeSession(session);
                return;
            }
            long now = SystemClock.elapsedRealtime();
            if (recoverStart == 0 || now - recoverStart > RECOVER_WINDOW_MS) {
                recoverStart = now;
                recoveries = 0;
            }
            recoveries++;
            reopenIn(recoveries <= 3 ? 0 : 15 << Math.min(4, recoveries - 4), "ページが何度も落ちています");
        });
    }

    /** 最後に開いていた Colab のページを、時間をおいて開き直す。待っている間にボタンで開いたら、そちらを優先する。 */
    private void reopenIn(int seconds, String why) {
        if (seconds > 0) {
            note = why + "\n（" + (seconds < 60 ? seconds + " 秒" : seconds / 60 + " 分") + "後に開き直します）";
            changed();
        }
        final int seq = ++navSeq;
        ui.postDelayed(() -> {
            if (seq != navSeq) {
                return;
            }
            log.add("「" + label() + "」を開き直します");
            openFresh(url);
            tell = true;
        }, seconds * 1000L);
    }

    private void closeSession(GeckoSession session) {
        if (sessions.size() <= 1 || !sessions.contains(session) || session == sessions.peekFirst()) {
            return;
        }
        if (front != null) {
            front.releaseView();
        }
        sessions.remove(session);
        session.close();
        changed();
    }

    // ---- ページからの知らせ ----

    /** 裏に回っても、ページには「見えている」と伝え続ける窓。GeckoView は、描く場所が消えるたびに「見えていない」を送ろうとする。 */
    private static final class KeptSession extends GeckoSession {
        @Override
        public void setActive(boolean active) {
            super.setActive(true);
        }
    }

    private GeckoSession newSession() {
        GeckoSession s = new KeptSession();
        s.setPromptDelegate(prompts);
        s.setPermissionDelegate(permissions);
        s.setNavigationDelegate(new GeckoSession.NavigationDelegate() {
            @Override
            public void onCanGoBack(GeckoSession session, boolean can) {
                if (session == top()) {
                    canGoBack = can;
                }
            }

            @Override
            public void onLocationChange(GeckoSession session, String to, List<ContentPermission> perms, Boolean userGesture) {
                if (session == sessions.peekFirst()) {
                    remember(to);
                }
            }

            @Override
            public GeckoResult<GeckoSession> onNewSession(GeckoSession session, String to) {
                // ログインやドライブの許可は別窓で開く。開いた窓を上に重ねて表示し、閉じたら元のページへ戻る
                final GeckoSession child = newSession();
                sessions.addLast(child);
                showWhenOpen(child, 0);
                return GeckoResult.fromValue(child);
            }

            @Override
            public GeckoResult<String> onLoadError(GeckoSession session, String to, WebRequestError error) {
                log.add("読み込めませんでした（" + error.category + "/" + error.code + "）");
                if (session == sessions.peekFirst()
                        && (error.category == WebRequestError.ERROR_CATEGORY_NETWORK || error.code == WebRequestError.ERROR_UNKNOWN_HOST)) {
                    offline = true;
                    reopenIn(60 << Math.min(4, offlineTries++), "ネットにつながりません");     // 1・2・4・8・16 分と間をあける
                }
                return null;
            }
        });
        s.setProgressDelegate(new GeckoSession.ProgressDelegate() {
            private boolean blank;      // 新しい窓は、まず空のページを読む（開けたことに数えない）

            @Override
            public void onPageStart(GeckoSession session, String to) {
                blank = "about:blank".equals(to);
                if (blank) {
                    return;
                }
                pendingUrl = null;
                offline = false;
                log.add("読み込み開始 " + KeepLog.shortUrl(to));
                if (note != null) {
                    note = null;
                    changed();
                }
                if (session == sessions.peekFirst()) {
                    remember(to);
                }
            }

            @Override
            public void onPageStop(GeckoSession session, boolean success) {
                if (blank) {
                    return;
                }
                log.add("読み込み" + (success ? "完了" : "中断"));
                if (success && session == sessions.peekFirst()) {
                    offlineTries = 0;
                    if (tell && builder() == null) {
                        KeepService.tellReopened(app, label());
                    }
                    tell = false;
                }
            }
        });
        s.setContentDelegate(new GeckoSession.ContentDelegate() {
            @Override
            public void onCloseRequest(GeckoSession session) {
                closeSession(session);
            }

            @Override
            public void onCrash(GeckoSession session) {
                lost(session, "ページの処理が落ちました");
            }

            @Override
            public void onKill(GeckoSession session) {
                lost(session, "ページの処理が Android に止められました");
            }

            @Override
            public GeckoResult<SlowScriptResponse> onSlowScript(GeckoSession session, String script) {
                // 答えないと GeckoView はページの処理を打ち切る（出力の多い Colab のページが、押しても反応しなくなる）→ 続けさせる
                log.add("ページの処理が重くなっています（続けます）");
                return GeckoResult.fromValue(SlowScriptResponse.CONTINUE);
            }
        });
        return s;
    }

    /** 今いる Colab のページを覚える（開き直すときに使う）。ログインなど Colab 以外は覚えない。 */
    private void remember(String to) {
        if (to == null || !to.startsWith(COLAB) || to.equals(url)) {
            return;             // Colab は画面を動かすたびに # の後ろを変えるので、同じなら何もしない
        }
        Page before = page();
        url = to;
        prefs.edit().putString("url", url).apply();
        if (page() != before) {
            changed();
        }
    }

    private void showWhenOpen(GeckoSession child, int tries) {
        ui.postDelayed(() -> {
            if (!sessions.contains(child)) {
                return;
            }
            if (child.isOpen()) {
                changed();
            } else if (tries < 40) {
                showWhenOpen(child, tries + 1);
            } else {
                sessions.remove(child);     // 開かれなかった窓を残すと、戻るボタンや再読込が空の窓に向かう
            }
        }, 100);
    }

    // ---- ページからの問い（受け取り手が無いと GeckoView は黙って「いいえ」と答える） ----

    /** 1 つの問いに 1 度だけ答える。 */
    private static final class Ask<T> {
        final GeckoResult<T> result = new GeckoResult<>();
        private boolean done;

        void answer(Supplier<T> r) {
            if (!done) {
                done = true;
                result.complete(r.get());
            }
        }
    }

    /** 問いを出す画面。見えていないときは null（答えを待つ間ページが止まるので、裏では問いを出さずに答える）。 */
    private AlertDialog.Builder builder() {
        return front == null || !front.isOnScreen() ? null : new AlertDialog.Builder(front);
    }

    /** 問いを画面に出す。出せないとき・答えずに閉じたときは closed を答えにする。 */
    private <T> GeckoResult<T> show(Ask<T> ask, AlertDialog.Builder b, Supplier<T> closed) {
        try {
            AlertDialog d = b.create();
            d.setOnDismissListener(x -> {
                if (dialog == d) {
                    dialog = null;
                }
                ask.answer(closed);
            });
            dialog = d;
            d.show();
        } catch (RuntimeException e) {
            log.add("問いを画面に出せません: " + e);
            dialog = null;
            ask.answer(closed);
        }
        return ask.result;
    }

    private final GeckoSession.PromptDelegate prompts = new GeckoSession.PromptDelegate() {
        @Override
        public GeckoResult<PromptResponse> onBeforeUnloadPrompt(GeckoSession session, BeforeUnloadPrompt p) {
            // Colab は、保存していない変更があると（セルを実行しただけでも）離れる前に問いを出す。
            // 0.1.0 はこれを受け取らず、GeckoView が黙って「離れない」と答えていた（翻訳・音声・再読込が効かなかった原因）
            Ask<PromptResponse> ask = new Ask<>();
            AlertDialog.Builder b = builder();
            if (b == null) {        // 裏で離れるのは、Colab が自分で読み込み直すときなど。止めると古いページのまま固まる
                return GeckoResult.fromValue(p.confirm(AllowOrDeny.ALLOW));
            }
            log.add("問い: ページを離れますか");
            return show(ask, b.setMessage("ページを開き直しますか？\n「翻訳」「音声」の学習は、開き直しても裏で続きます。")
                    .setPositiveButton("開き直す", (d, w) -> {
                        log.add("答え: 開き直す");
                        ask.answer(() -> p.confirm(AllowOrDeny.ALLOW));
                        if (pendingUrl != null) {       // 答えたあとも始まらないことがあれば、窓を作り直す
                            watchStart(pendingUrl);
                        }
                    })
                    .setNegativeButton("やめる", null), () -> {
                log.add("答え: やめる");
                navSeq++;               // 窓の作り直しも取りやめる
                pendingUrl = null;
                return p.confirm(AllowOrDeny.DENY);
            });
        }

        @Override
        public GeckoResult<PromptResponse> onAlertPrompt(GeckoSession session, AlertPrompt p) {
            AlertDialog.Builder b = builder();
            return b == null ? GeckoResult.fromValue(p.dismiss())
                    : show(new Ask<>(), b.setMessage(p.message).setPositiveButton("OK", null), p::dismiss);
        }

        @Override
        public GeckoResult<PromptResponse> onButtonPrompt(GeckoSession session, ButtonPrompt p) {
            AlertDialog.Builder b = builder();
            Ask<PromptResponse> ask = new Ask<>();
            return b == null ? GeckoResult.fromValue(p.dismiss())
                    : show(ask, b.setMessage(p.message)
                    .setPositiveButton("OK", (d, w) -> ask.answer(() -> p.confirm(ButtonPrompt.Type.POSITIVE)))
                    .setNegativeButton("キャンセル", (d, w) -> ask.answer(() -> p.confirm(ButtonPrompt.Type.NEGATIVE))), p::dismiss);
        }

        @Override
        public GeckoResult<PromptResponse> onTextPrompt(GeckoSession session, TextPrompt p) {
            AlertDialog.Builder b = builder();
            if (b == null) {
                return GeckoResult.fromValue(p.dismiss());
            }
            Ask<PromptResponse> ask = new Ask<>();
            EditText text = new EditText(b.getContext());
            text.setText(p.defaultValue);
            return show(ask, b.setMessage(p.message).setView(text)
                    .setPositiveButton("OK", (d, w) -> ask.answer(() -> p.confirm(text.getText().toString())))
                    .setNegativeButton("キャンセル", null), p::dismiss);
        }

        @Override
        public GeckoResult<PromptResponse> onPopupPrompt(GeckoSession session, PopupPrompt p) {
            AlertDialog.Builder b = builder();
            if (b == null) {
                return GeckoResult.fromValue(p.confirm(AllowOrDeny.DENY));
            }
            Ask<PromptResponse> ask = new Ask<>();
            String host = p.targetUri == null ? null : Uri.parse(p.targetUri).getHost();
            log.add("問い: 別の窓を開きますか " + host);
            return show(ask, b.setMessage("ページが別の窓を開こうとしています。\n" + (host == null ? "" : host))
                    .setPositiveButton("開く", (d, w) -> ask.answer(() -> p.confirm(AllowOrDeny.ALLOW)))
                    .setNegativeButton("開かない", null), () -> p.confirm(AllowOrDeny.DENY));
        }

        @Override
        public GeckoResult<PromptResponse> onChoicePrompt(GeckoSession session, ChoicePrompt p) {
            AlertDialog.Builder b = builder();
            if (b == null) {
                return GeckoResult.fromValue(p.dismiss());
            }
            return choose(b, p);
        }
    };

    // ---- カメラ（Google のログインで、顔を映す本人確認を求められることがある。0.2.0 は受け取り手が無く、黙って断っていた） ----

    private final PermissionDelegate permissions = new PermissionDelegate() {
        @Override
        public void onAndroidPermissionsRequest(GeckoSession session, String[] wanted, Callback c) {
            // カメラだけ。マイクや位置情報はマニフェストに無いので断る
            if (wanted.length != 1 || !Manifest.permission.CAMERA.equals(wanted[0]) || builder() == null) {
                c.reject();
                return;
            }
            cameraAsks.add(c);
            if (cameraAllowed()) {
                cameraAnswered();
            } else if (cameraAsks.size() == 1) {
                front.askCamera();
            }
        }

        @Override
        public void onMediaPermissionRequest(GeckoSession session, String uri, MediaSource[] video, MediaSource[] audio, MediaCallback c) {
            AlertDialog.Builder b = builder();
            if (b == null || video == null || video.length == 0 || audio != null) {
                c.reject();
                return;
            }
            String host = uri == null ? null : Uri.parse(uri).getHost();
            log.add("問い: カメラを使いますか " + host);
            Ask<Boolean> ask = new Ask<>();
            show(ask, b.setMessage((host == null ? "ページ" : host) + " がカメラを使おうとしています。")
                    .setPositiveButton("許可", (d, w) -> ask.answer(() -> true))
                    .setNegativeButton("許可しない", null), () -> false).accept(ok -> {
                log.add("答え: " + (ok ? "許可" : "許可しない"));
                if (ok) {
                    c.grant(frontCamera(video), null);
                } else {
                    c.reject();
                }
            });
        }
    };

    private static PermissionDelegate.MediaSource frontCamera(PermissionDelegate.MediaSource[] cameras) {
        for (PermissionDelegate.MediaSource s : cameras) {
            if (s.name != null && s.name.toLowerCase(Locale.ROOT).contains("front")) {
                return s;
            }
        }
        return cameras[0];
    }

    private boolean cameraAllowed() {
        return app.checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED;
    }

    /** カメラの許可を Android に聞いた答えを、待っているページに返す。 */
    void cameraAnswered() {
        boolean ok = cameraAllowed();
        log.add("カメラの許可: " + (ok ? "あり" : "なし"));
        for (PermissionDelegate.Callback c : cameraAsks) {
            if (ok) {
                c.grant();
            } else {
                c.reject();
            }
        }
        cameraAsks.clear();
    }

    /** 選択欄（select）の一覧。 */
    private GeckoResult<PromptResponse> choose(AlertDialog.Builder b, GeckoSession.PromptDelegate.ChoicePrompt p) {
        Ask<PromptResponse> ask = new Ask<>();
        List<GeckoSession.PromptDelegate.ChoicePrompt.Choice> flat = new ArrayList<>();
        List<String> labels = new ArrayList<>();
        flatten(p.choices, "", flat, labels);
        boolean many = p.type == GeckoSession.PromptDelegate.ChoicePrompt.Type.MULTIPLE;
        ListView list = new ListView(b.getContext());
        list.setAdapter(new ArrayAdapter<String>(b.getContext(),
                many ? android.R.layout.simple_list_item_multiple_choice : android.R.layout.simple_list_item_single_choice, labels) {
            @Override
            public boolean areAllItemsEnabled() {
                return false;
            }

            @Override
            public boolean isEnabled(int i) {
                return !flat.get(i).disabled && flat.get(i).items == null && !flat.get(i).separator;
            }

            @Override
            public View getView(int i, View old, ViewGroup parent) {
                View v = super.getView(i, old, parent);
                v.setAlpha(isEnabled(i) ? 1f : 0.5f);
                return v;
            }
        });
        list.setChoiceMode(many ? ListView.CHOICE_MODE_MULTIPLE : ListView.CHOICE_MODE_SINGLE);
        for (int i = 0; i < flat.size(); i++) {
            list.setItemChecked(i, flat.get(i).selected);
        }
        b.setView(list).setNegativeButton("キャンセル", null);
        if (many) {
            b.setPositiveButton("OK", (d, w) -> {
                List<String> ids = new ArrayList<>();
                for (int i = 0; i < flat.size(); i++) {
                    if (list.isItemChecked(i)) {
                        ids.add(flat.get(i).id);
                    }
                }
                ask.answer(() -> p.confirm(ids.toArray(new String[0])));
            });
        }
        GeckoResult<PromptResponse> r = show(ask, b, p::dismiss);
        final AlertDialog shown = dialog;
        if (!many) {
            list.setOnItemClickListener((parent, v, i, id) -> {
                ask.answer(() -> p.confirm(flat.get(i).id));
                if (shown != null) {
                    shown.dismiss();
                }
            });
        }
        return r;
    }

    private static void flatten(GeckoSession.PromptDelegate.ChoicePrompt.Choice[] from, String indent,
                                List<GeckoSession.PromptDelegate.ChoicePrompt.Choice> flat, List<String> labels) {
        for (GeckoSession.PromptDelegate.ChoicePrompt.Choice c : from) {
            flat.add(c);
            labels.add(indent + (c.separator ? "――" : c.label));
            if (c.items != null) {
                flatten(c.items, indent + "　", flat, labels);
            }
        }
    }
}
