package cc.ichiro.magiphone;

import android.app.PendingIntent;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageInfo;
import android.content.pm.PackageInstaller;
import android.content.pm.PackageManager;

import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.util.function.Consumer;

/** Termux の版を F-Droid に尋ね、入っている版より新しければ取ってきて入れる（入れる前に Android が利用者に確かめる）。 */
final class TermuxGet {
    private static final String API = "https://f-droid.org/api/v1/packages/com.termux";
    private static final String APK = "https://f-droid.org/repo/com.termux_%d.apk";

    static final class Versions {
        final long installed, latest;
        final String installedName, latestName;

        Versions(long installed, String installedName, long latest, String latestName) {
            this.installed = installed; this.installedName = installedName; this.latest = latest; this.latestName = latestName;
        }

        /** Google Play 版は作り手の署名が F-Droid 版と違い上書きできないので、Play ストアに任せる。 */
        boolean needed() { return latest > 0 && installed < latest && !installedName.startsWith("googleplay"); }
    }

    private TermuxGet() {}

    static long installedCode(Context c) {
        try { return c.getPackageManager().getPackageInfo(Termux.PKG, 0).getLongVersionCode(); }
        catch (PackageManager.NameNotFoundException e) { return -1; }
    }

    static String installedName(Context c) {
        try { PackageInfo p = c.getPackageManager().getPackageInfo(Termux.PKG, 0); return p.versionName; }
        catch (PackageManager.NameNotFoundException e) { return ""; }
    }

    /** ネットにつなぐので、画面の流れの外で呼ぶ。F-Droid がすすめる版（安定版）を最新とする。 */
    static Versions check(Context c) throws IOException {
        JSONObject j;
        try { j = new JSONObject(new String(read(API), java.nio.charset.StandardCharsets.UTF_8)); }
        catch (org.json.JSONException e) { throw new IOException("F-Droid の答えが読めない", e); }
        long want = j.optLong("suggestedVersionCode", -1);
        String name = "";
        org.json.JSONArray ps = j.optJSONArray("packages");
        for (int i = 0; ps != null && i < ps.length(); i++) {
            JSONObject p = ps.optJSONObject(i);
            if (p != null && p.optLong("versionCode") == want) name = p.optString("versionName");
        }
        return new Versions(installedCode(c), installedName(c), want, name.isEmpty() ? String.valueOf(want) : name);
    }

    /** 取ってきて、Android の「インストールしますか」を出す。通信が切れたら 3 回までやり直す。 */
    static void install(Context c, long versionCode, Consumer<String> progress) throws IOException {
        for (int i = 1; ; i++) {
            try { installOnce(c, versionCode, progress); return; }
            catch (IOException e) {
                if (i >= 3) throw e;
                progress.accept("通信が切れたので、やり直します（" + i + " 回目）");
                try { Thread.sleep(5000L * i); } catch (InterruptedException x) { throw new IOException(x); }
            }
        }
    }

    private static void installOnce(Context c, long versionCode, Consumer<String> progress) throws IOException {
        PackageInstaller pi = c.getPackageManager().getPackageInstaller();
        PackageInstaller.SessionParams sp = new PackageInstaller.SessionParams(PackageInstaller.SessionParams.MODE_FULL_INSTALL);
        sp.setAppPackageName(Termux.PKG);
        int id = pi.createSession(sp);
        boolean ok = false;
        try (PackageInstaller.Session s = pi.openSession(id)) {
            HttpURLConnection h = open(String.format(java.util.Locale.ROOT, APK, versionCode));
            long total = h.getContentLengthLong(), got = 0, shown = -1;
            try (InputStream in = h.getInputStream(); OutputStream out = s.openWrite("termux.apk", 0, total)) {
                byte[] b = new byte[1 << 16];
                for (int n; (n = in.read(b)) > 0; ) {
                    out.write(b, 0, n);
                    got += n;
                    long mb = got >> 20;
                    if (mb / 10 != shown) { shown = mb / 10; progress.accept("Termux を取っています " + mb + " / " + (total >> 20) + " MB"); }
                }
                s.fsync(out);
            } finally { h.disconnect(); }
            if (total > 0 && got != total) throw new IOException("途中で切れた（" + got + " / " + total + "）");
            Intent back = new Intent(c, InstallReceiver.class);
            PendingIntent done = PendingIntent.getBroadcast(c, id, back, PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_MUTABLE);
            s.commit(done.getIntentSender());
            ok = true;
            progress.accept("Android の確認画面で「インストール」を押してください");
        } finally {
            if (!ok) pi.abandonSession(id);
        }
    }

    private static HttpURLConnection open(String url) throws IOException {
        HttpURLConnection h = (HttpURLConnection) new URL(url).openConnection();
        h.setConnectTimeout(20000);
        h.setReadTimeout(60000);
        h.setRequestProperty("User-Agent", "magi-phone");
        if (h.getResponseCode() != 200) { h.disconnect(); throw new IOException(url + " → " + h.getResponseCode()); }
        return h;
    }

    private static byte[] read(String url) throws IOException {
        HttpURLConnection h = open(url);
        try (InputStream in = h.getInputStream()) {
            ByteArrayOutputStream o = new ByteArrayOutputStream();
            in.transferTo(o);
            return o.toByteArray();
        } finally { h.disconnect(); }
    }
}
