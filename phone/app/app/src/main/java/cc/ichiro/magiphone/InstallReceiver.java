package cc.ichiro.magiphone;

import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageInstaller;

/** Termux を入れる途中の知らせ。利用者の確認が要るときは確認画面を出し、終わったら結果を残す。 */
public final class InstallReceiver extends BroadcastReceiver {
    @Override
    public void onReceive(Context c, Intent i) {
        int st = i.getIntExtra(PackageInstaller.EXTRA_STATUS, PackageInstaller.STATUS_FAILURE);
        if (st == PackageInstaller.STATUS_PENDING_USER_ACTION) {
            Intent confirm = i.getParcelableExtra(Intent.EXTRA_INTENT, Intent.class);
            if (confirm != null) c.startActivity(confirm.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
            return;
        }
        String msg = i.getStringExtra(PackageInstaller.EXTRA_STATUS_MESSAGE);
        TickWorker.note(c, st == PackageInstaller.STATUS_SUCCESS ? "Termux を入れました"
                : "Termux を入れられなかった（" + st + " " + (msg == null ? "" : msg) + "）"
                  + (st == PackageInstaller.STATUS_FAILURE_CONFLICT ? "。別の所から入れた Termux があるときは、先に消してください" : ""));
    }
}
