package cc.ichiro.magiphone;

import android.app.PendingIntent;
import android.content.Context;
import android.content.Intent;
import android.os.Bundle;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

/** Termux の RUN_COMMAND で ~/.magi-phone/tick.sh を走らせ、結果を待つ。 */
final class Termux {
    static final String PKG = "com.termux";
    static final String PERMISSION = "com.termux.permission.RUN_COMMAND";
    private static final String PREFIX = "/data/data/com.termux/files";
    private static final String TICK = PREFIX + "/home/.magi-phone/tick.sh";
    private static final AtomicInteger NEXT = new AtomicInteger(1);
    private static final Map<Integer, Pending> WAITING = new ConcurrentHashMap<>();

    static final class Pending {
        final CountDownLatch done = new CountDownLatch(1);
        volatile String stdout = "", stderr = "", err = "";
        volatile int exitCode = -1;

        boolean await(long sec) throws InterruptedException { return done.await(sec, TimeUnit.SECONDS); }

        String text() {
            String s = stdout.trim();
            if (s.isEmpty()) s = stderr.trim();
            if (s.isEmpty()) s = err.trim();
            return s;
        }
    }

    private Termux() {}

    /** tick.sh を引数つきで始める。電池と温度はこのアプリが見るので MAGI_PHONE_EXT=1。 */
    static Pending tick(Context c, String... args) {
        int id = NEXT.getAndIncrement();
        Pending p = new Pending();
        WAITING.put(id, p);
        Intent back = new Intent(c, ResultReceiver.class).putExtra("id", id);
        PendingIntent pi = PendingIntent.getBroadcast(c, id, back,
                PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_MUTABLE);
        String[] argv = new String[args.length + 3];
        argv[0] = "MAGI_PHONE_EXT=1";
        argv[1] = PREFIX + "/usr/bin/bash";
        argv[2] = TICK;
        System.arraycopy(args, 0, argv, 3, args.length);
        Intent i = new Intent("com.termux.RUN_COMMAND")
                .setClassName(PKG, "com.termux.app.RunCommandService")
                .putExtra("com.termux.RUN_COMMAND_PATH", PREFIX + "/usr/bin/env")
                .putExtra("com.termux.RUN_COMMAND_ARGUMENTS", argv)
                .putExtra("com.termux.RUN_COMMAND_WORKDIR", PREFIX + "/home")
                .putExtra("com.termux.RUN_COMMAND_BACKGROUND", true)
                .putExtra("com.termux.RUN_COMMAND_PENDING_INTENT", pi);
        c.startForegroundService(i);
        return p;
    }

    static void deliver(int id, Bundle result) {
        Pending p = WAITING.remove(id);
        if (p == null || result == null) return;
        p.stdout = result.getString("stdout", "");
        p.stderr = result.getString("stderr", "");
        p.err = result.getString("errmsg", "");
        p.exitCode = result.getInt("exitCode", -1);
        p.done.countDown();
    }
}
