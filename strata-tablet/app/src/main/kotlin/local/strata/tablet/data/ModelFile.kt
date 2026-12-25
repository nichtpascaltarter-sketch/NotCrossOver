package local.strata.tablet.data

import android.content.Context
import java.io.File

/** The one model this app supports, pinned to an exact revision. */
object ModelFile {
    const val TITLE = "Inkling-2-Mini"
    const val NAME = "Inkling-2-Mini-SQ-10.strata"
    const val SIZE = 10_471_526_400L
    const val SHA256 = "ac4d452ad03e4930abd9d46f9c5eec22b2f75a1da45a1e49bd24ccd58b065934"
    const val PAGE = "https://huggingface.co/strata-engine/Inkling-2-Mini-Strata"
    const val URL = "$PAGE/resolve/5623ceb47d7a01db827460ce1c23e7818a75661b/$NAME"

    /** Space that must stay free on the tablet after the download. */
    const val RESERVE = 1L shl 30

    fun file(context: Context) = File(context.filesDir, NAME)

    /** Written after the checksum of the complete file was right. */
    private fun mark(context: Context) = File(context.filesDir, "$NAME.ok")

    fun ready(context: Context): Boolean = file(context).length() == SIZE && runCatching { mark(context).readText() }.getOrNull() == SHA256

    fun setReady(context: Context) = mark(context).writeText(SHA256)

    fun setUnchecked(context: Context) {
        mark(context).delete()
    }

    fun delete(context: Context) {
        mark(context).delete()
        file(context).delete()
    }
}
