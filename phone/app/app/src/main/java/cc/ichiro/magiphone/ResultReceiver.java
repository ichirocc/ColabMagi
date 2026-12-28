package cc.ichiro.magiphone;

import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;

/** Termux が仕事を終えたときに呼ぶ（PendingIntent 経由）。 */
public final class ResultReceiver extends BroadcastReceiver {
    @Override
    public void onReceive(Context c, Intent i) {
        Termux.deliver(i.getIntExtra("id", -1), i.getBundleExtra("result"));
    }
}
