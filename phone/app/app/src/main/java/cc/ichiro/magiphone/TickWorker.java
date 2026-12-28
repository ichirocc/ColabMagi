package cc.ichiro.magiphone;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.content.Context;
import android.content.SharedPreferences;
import android.content.pm.ServiceInfo;

import androidx.annotation.NonNull;
import androidx.work.Constraints;
import androidx.work.ExistingPeriodicWorkPolicy;
import androidx.work.ExistingWorkPolicy;
import androidx.work.ForegroundInfo;
import androidx.work.OneTimeWorkRequest;
import androidx.work.PeriodicWorkRequest;
import androidx.work.WorkManager;
import androidx.work.Worker;
import androidx.work.WorkerParameters;

import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.Locale;
import java.util.concurrent.TimeUnit;

/**
 * 15 分ごと（充電中だけ）に起き、条件がそろえば Termux に仕事を 1 つ回させる。
 * 回している間は通知を出し、20 秒ごとに電池と温度を見て、外れたら Termux に止めさせる。
 */
public final class TickWorker extends Worker {
    static final String PERIODIC = "magi-phone-tick";
    static final String ONCE = "magi-phone-once";
    private static final String CHANNEL = "run";
    private static final long MAX_RUN_SEC = 6 * 3600;

    public TickWorker(@NonNull Context c, @NonNull WorkerParameters p) { super(c, p); }

    static Constraints constraints() {
        return new Constraints.Builder().setRequiresCharging(true).setRequiresBatteryNotLow(true).build();
    }

    static void start(Context c) {
        PeriodicWorkRequest r = new PeriodicWorkRequest.Builder(TickWorker.class, 15, TimeUnit.MINUTES)
                .setConstraints(constraints()).build();
        WorkManager.getInstance(c).enqueueUniquePeriodicWork(PERIODIC, ExistingPeriodicWorkPolicy.UPDATE, r);
    }

    static void once(Context c) {
        OneTimeWorkRequest r = new OneTimeWorkRequest.Builder(TickWorker.class).build();
        WorkManager.getInstance(c).enqueueUniqueWork(ONCE, ExistingWorkPolicy.KEEP, r);
    }

    static void stop(Context c) {
        WorkManager.getInstance(c).cancelUniqueWork(PERIODIC);
    }

    /** 充電が外れたなどで WorkManager がこの回を止めたとき、Termux の仕事も止める。 */
    @Override
    public void onStopped() {
        try { Termux.tick(getApplicationContext(), "stop", "WorkManager が止めた（" + getStopReason() + "）"); } catch (Exception ignored) { }
    }

    static SharedPreferences prefs(Context c) { return c.getSharedPreferences("state", Context.MODE_PRIVATE); }

    static void note(Context c, String s) {
        String t = new SimpleDateFormat("MM-dd HH:mm", Locale.JAPAN).format(new Date());
        prefs(c).edit().putString("last", t + " " + s).apply();
    }

    @NonNull
    @Override
    public Result doWork() {
        Context c = getApplicationContext();
        Battery b = Battery.now(c);
        String why = b.whyNot(false);
        if (why != null) { note(c, "待つ: " + why); return Result.success(); }
        if (c.checkSelfPermission(Termux.PERMISSION) != android.content.pm.PackageManager.PERMISSION_GRANTED) {
            note(c, "Termux を呼ぶ許可がない"); return Result.success();
        }
        try {
            setForegroundAsync(foreground(c, "仕事を取りに行っています")).get();
            Termux.Pending p = Termux.tick(c);
            long waited = 0, stoppedAt = -1;
            while (!p.await(20)) {
                waited += 20;
                if (waited % 60 == 0) showState(c);
                String w = Battery.now(c).whyNot(true);
                if (w == null && waited >= MAX_RUN_SEC) w = "6 時間を超えた";
                if (w != null && stoppedAt < 0) {
                    stoppedAt = waited;
                    Termux.tick(c, "stop", w);
                }
                if (stoppedAt >= 0 && waited - stoppedAt >= 300) { note(c, "止めたが Termux から返事がない"); return Result.success(); }
            }
            String out = p.text();
            int nl = out.lastIndexOf('\n');
            note(c, (nl >= 0 ? out.substring(nl + 1) : out) + (p.exitCode > 0 ? " (終了コード " + p.exitCode + ")" : ""));
        } catch (Exception e) {
            note(c, "失敗: " + e.getMessage());
        }
        return Result.success();
    }

    /** 通知に、いま回している仕事と経過時間を出す。 */
    private void showState(Context c) {
        try {
            Termux.Pending s = Termux.tick(c, "state");
            if (!s.await(15)) return;
            String[] w = s.text().split("\n")[0].trim().split(" ");
            if (w.length == 3 && w[0].equals("running")) setForegroundAsync(foreground(c, w[1] + " を回しています（" + w[2] + " 分）"));
        } catch (Exception ignored) { }
    }

    private static ForegroundInfo foreground(Context c, String text) {
        NotificationManager nm = c.getSystemService(NotificationManager.class);
        nm.createNotificationChannel(new NotificationChannel(CHANNEL, "計算中", NotificationManager.IMPORTANCE_LOW));
        Notification n = new Notification.Builder(c, CHANNEL)
                .setSmallIcon(android.R.drawable.ic_menu_manage)
                .setContentTitle("MAGI 計算係")
                .setContentText(text + "（充電を外すと止まります）")
                .setOngoing(true)
                .build();
        return new ForegroundInfo(7101, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE);
    }
}
