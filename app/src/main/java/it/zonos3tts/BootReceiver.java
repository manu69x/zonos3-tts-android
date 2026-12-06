package it.zonos3tts;

import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;

/** Restarts the foreground service after a reboot or app update: a framework bind from the
 *  background would not be allowed to call startForeground (FGS launch restrictions). */
public class BootReceiver extends BroadcastReceiver {
    @Override public void onReceive(Context ctx, Intent i) {
        final String a = i == null || i.getAction() == null ? "" : i.getAction();
        if (Intent.ACTION_BOOT_COMPLETED.equals(a) || Intent.ACTION_MY_PACKAGE_REPLACED.equals(a)) {
            try {
                ctx.startForegroundService(new Intent(ctx, ZonosTtsService.class));
            } catch (Throwable ignored) {}
        }
    }
}
