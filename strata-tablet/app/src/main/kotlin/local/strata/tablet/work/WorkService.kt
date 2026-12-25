package local.strata.tablet.work

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import android.util.Log
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.launch
import local.strata.tablet.App
import local.strata.tablet.MainActivity
import local.strata.tablet.R

/** What goes on while the app may be in the background. */
data class Work(val title: String, val text: String, val percent: Int?, val stopLabel: String, val transfer: Boolean)

/** Shows a notification for [App.work] and so keeps Android from freezing the app until it is done. */
class WorkService : Service() {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private var wakeLock: PowerManager.WakeLock? = null
    private val app get() = application as App

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        getSystemService(NotificationManager::class.java).createNotificationChannel(
            NotificationChannel(CHANNEL, getString(R.string.channel_work), NotificationManager.IMPORTANCE_LOW),
        )
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val first = app.work.value
        // always go to the foreground first: Android insists on it after startForegroundService()
        if (!foreground(first ?: Work(getString(R.string.app_name), "", null, "", transfer = false))) {
            stopSelf()
            return START_NOT_STICKY
        }
        if (intent?.action == STOP) app.stopWork()
        if (wakeLock == null) {
            wakeLock = getSystemService(PowerManager::class.java).newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "strata:work")
            scope.launch {
                app.work.collectLatest { w ->
                    if (w == null) {
                        delay(700)                                 // the next piece of work may follow at once
                        finish()
                    } else {
                        wakeLock?.acquire(10 * 60_000L)
                        foreground(w)
                    }
                }
            }
        }
        return START_NOT_STICKY
    }

    private fun finish() {
        ServiceCompat.stopForeground(this, ServiceCompat.STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    private fun foreground(w: Work): Boolean = try {
        val type = when {
            w.transfer -> ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC
            Build.VERSION.SDK_INT >= 34 -> ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE
            else -> 0
        }
        ServiceCompat.startForeground(this, 1, notification(w), type)
        true
    } catch (e: Exception) {                                      // for example started too late from the background
        Log.w("strata", "foreground service", e)
        false
    }

    private fun notification(w: Work): Notification {
        val open = PendingIntent.getActivity(this, 0, Intent(this, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP), PendingIntent.FLAG_IMMUTABLE)
        val b = NotificationCompat.Builder(this, CHANNEL)
            .setSmallIcon(R.drawable.ic_notification)
            .setContentTitle(w.title)
            .setContentText(w.text)
            .setContentIntent(open)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setSilent(true)
            .setForegroundServiceBehavior(NotificationCompat.FOREGROUND_SERVICE_IMMEDIATE)
        if (w.percent != null) b.setProgress(100, w.percent, false)
        if (w.stopLabel.isNotEmpty()) {
            val stop = PendingIntent.getForegroundService(this, 1, Intent(this, WorkService::class.java).setAction(STOP), PendingIntent.FLAG_IMMUTABLE)
            b.addAction(0, w.stopLabel, stop)
        }
        return b.build()
    }

    /** Android 15 and later: a transfer may run in the background for six hours a day. */
    override fun onTimeout(startId: Int, fgsType: Int) {
        app.stopWork()
        finish()
    }

    override fun onDestroy() {
        super.onDestroy()
        scope.cancel()
        wakeLock?.let { if (it.isHeld) it.release() }
        wakeLock = null
    }

    companion object {
        private const val CHANNEL = "work"
        private const val STOP = "stop"

        fun start(context: Context) {
            try {
                context.startForegroundService(Intent(context, WorkService::class.java))
            } catch (e: IllegalStateException) {                   // not allowed from the background: go on without it
                Log.w("strata", "foreground service", e)
            }
        }
    }
}
