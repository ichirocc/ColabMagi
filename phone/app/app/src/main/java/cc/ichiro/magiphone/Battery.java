package cc.ichiro.magiphone;

import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.os.BatteryManager;
import android.os.PowerManager;

/** 回してよいか：充電中・電池 50% 以上・電池 40℃ 未満・端末が熱で抑えていない。 */
final class Battery {
    static final int MIN_PCT = 50;
    static final float START_C = 38f, STOP_C = 40f;   // 始めるのは 38℃ 未満、回している間は 40℃ まで（行ったり来たりしないように）

    final boolean plugged;
    final int pct;
    final float celsius;
    final int thermal;

    private Battery(boolean plugged, int pct, float celsius, int thermal) {
        this.plugged = plugged; this.pct = pct; this.celsius = celsius; this.thermal = thermal;
    }

    static Battery now(Context c) {
        Intent b = c.registerReceiver(null, new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
        int level = b == null ? 0 : b.getIntExtra(BatteryManager.EXTRA_LEVEL, 0);
        int scale = b == null ? 100 : Math.max(1, b.getIntExtra(BatteryManager.EXTRA_SCALE, 100));
        int plug = b == null ? 0 : b.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0);
        int temp = b == null ? 999 : b.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 999);
        int thermal = c.getSystemService(PowerManager.class).getCurrentThermalStatus();
        return new Battery(plug != 0, level * 100 / scale, temp / 10f, thermal);
    }

    /** 回せないときはその理由、回せるときは null。running = すでに回している（少し熱くても続ける）。 */
    String whyNot(boolean running) {
        if (!plugged) return "充電していない";
        if (pct < MIN_PCT) return "電池 " + pct + "%";
        if (celsius >= (running ? STOP_C : START_C)) return "電池の温度 " + celsius + "℃";
        if (thermal >= (running ? PowerManager.THERMAL_STATUS_SEVERE : PowerManager.THERMAL_STATUS_MODERATE)) return "端末が熱い（" + thermal + "）";
        return null;
    }

    @Override
    public String toString() {
        return (plugged ? "充電中" : "電池") + " " + pct + "% " + celsius + "℃";
    }
}
