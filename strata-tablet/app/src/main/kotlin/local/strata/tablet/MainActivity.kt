package local.strata.tablet

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import local.strata.tablet.ui.MainScreen
import local.strata.tablet.ui.StrataTheme

class MainActivity : ComponentActivity() {
    private val app get() = application as App

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        // Android has closed the app in the background: go back to the chat that was open
        savedInstanceState?.getLong(CHAT, 0)?.takeIf { it != 0L }?.let(app.chat::restore)
        setContent { StrataTheme { MainScreen(app) } }
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        app.chat.state.value.current?.let { outState.putLong(CHAT, it.id) }
    }

    override fun onStart() {
        super.onStart()
        app.shown()
    }

    override fun onStop() {
        super.onStop()
        if (!isChangingConfigurations) app.hidden()
    }

    override fun onDestroy() {
        super.onDestroy()
        if (isFinishing) app.closed()
    }

    private companion object {
        const val CHAT = "chat"
    }
}
