package local.strata.tablet.work

import android.content.Context
import android.net.ConnectivityManager
import android.net.Network
import android.net.NetworkCapabilities
import android.net.Uri
import android.os.StatFs
import android.os.storage.StorageManager
import android.provider.OpenableColumns
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.runInterruptible
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import local.strata.tablet.data.ModelFile

sealed interface ModelState {
    /** Not on the tablet; done = bytes of an interrupted download, message = why it stopped. */
    data class Missing(val done: Long = 0, val message: String? = null) : ModelState
    data class Downloading(val done: Long, val bytesPerSecond: Long, val waiting: Boolean) : ModelState
    data class Importing(val done: Long) : ModelState
    data class Checking(val done: Long) : ModelState
    data object Ready : ModelState

    val busy: Boolean get() = this is Downloading || this is Importing || this is Checking
}

/** Turns the number of bytes on the tablet, looked at once per second, into what the user sees of a download. */
class Progress(private var last: Long) {
    private var speed = 0.0
    private var quiet = 0                                          // seconds without any data

    fun next(now: Long): ModelState.Downloading {
        val new = maxOf(0L, now - last)
        last = now
        quiet = if (new > 0) 0 else quiet + 1
        speed = if (quiet >= QUIET) 0.0 else if (speed == 0.0) new.toDouble() else speed * 0.85 + new * 0.15
        return ModelState.Downloading(now, speed.toLong(), waiting = quiet >= QUIET)
    }

    companion object {
        const val QUIET = 6
    }
}

/** Gets the model file onto the tablet: download, copy of an existing file, checksum. */
class ModelRepository(private val context: Context, private val scope: CoroutineScope, private val onStart: () -> Unit) {
    private val target: File = ModelFile.file(context)
    private val flow = MutableStateFlow<ModelState>(if (ModelFile.ready(context)) ModelState.Ready else missing())
    val state: StateFlow<ModelState> = flow
    private var job: Job? = null

    init {
        // the app was closed between the download and the end of the check
        if (flow.value !is ModelState.Ready && target.length() == ModelFile.SIZE) begin(ModelState.Checking(0)) { check() }
    }

    private fun missing(message: String? = null) = ModelState.Missing(Downloader.stored(target, ModelFile.SIZE), message)

    private fun begin(first: ModelState, work: suspend () -> Unit) {
        if (job?.isActive == true) return
        flow.value = first
        job = scope.launch(Dispatchers.IO) {
            try {
                work()
            } catch (e: IOException) {
                flow.value = missing(e.message ?: e.toString())
            } finally {
                withContext(NonCancellable) { if (flow.value.busy) flow.value = missing() }
            }
        }
        onStart()
    }

    /** null = enough space, otherwise what to tell the user. */
    fun spaceProblem(alreadyThere: Long = Downloader.stored(target, ModelFile.SIZE)): String? {
        val storage = context.getSystemService(StorageManager::class.java)
        val free = runCatching { storage.getAllocatableBytes(storage.getUuidForPath(context.filesDir)) }.getOrElse { StatFs(context.filesDir.path).availableBytes }
        val missing = ModelFile.SIZE - alreadyThere + ModelFile.RESERVE - free
        return if (missing <= 0) null else "Not enough free storage: please free up another ${gigabytes(missing)}."
    }

    fun metered(): Boolean = context.getSystemService(ConnectivityManager::class.java).isActiveNetworkMetered

    fun download() {
        spaceProblem()?.let {
            flow.value = missing(it)
            return
        }
        begin(ModelState.Downloading(Downloader.stored(target, ModelFile.SIZE), 0, waiting = false)) {
            while (true) {
                val d = Downloader(ModelFile.URL, target, ModelFile.SIZE)
                try {
                    withProgress(d) { runInterruptible { d.run() } }
                    break
                } catch (e: WrongFileException) {
                    throw e
                } catch (e: IOException) {
                    if (spaceProblem() != null || isFull(e)) throw IOException("The storage of the tablet is full.")
                    flow.value = ModelState.Downloading(d.bytes, 0, waiting = true)
                    awaitNetwork()
                } finally {
                    d.cancel()
                }
            }
            check()
        }
    }

    private fun isFull(e: IOException) = e.message?.contains("ENOSPC") == true || e.message?.contains("No space left") == true

    private suspend fun withProgress(d: Downloader, run: suspend () -> Unit) {
        val ticker = scope.launch(Dispatchers.Default) {
            val progress = Progress(d.bytes)
            while (isActive) {
                delay(1000)
                flow.value = progress.next(d.bytes)
            }
        }
        try {
            run()
        } finally {
            ticker.cancel()
        }
    }

    /** Waits for a working connection, or a while in case Android does not know about the problem. */
    private suspend fun awaitNetwork() {
        delay(3000)
        val connectivity = context.getSystemService(ConnectivityManager::class.java)
        fun works(n: Network?) = connectivity.getNetworkCapabilities(n)?.hasCapability(NetworkCapabilities.NET_CAPABILITY_VALIDATED) == true
        if (works(connectivity.activeNetwork)) {
            delay(7000)
            return
        }
        val back = CompletableDeferred<Unit>()
        val callback = object : ConnectivityManager.NetworkCallback() {
            override fun onCapabilitiesChanged(network: Network, capabilities: NetworkCapabilities) {
                if (capabilities.hasCapability(NetworkCapabilities.NET_CAPABILITY_VALIDATED)) back.complete(Unit)
            }
        }
        connectivity.registerDefaultNetworkCallback(callback)
        try {
            withTimeoutOrNull(60_000) { back.await() }
        } finally {
            connectivity.unregisterNetworkCallback(callback)
        }
    }

    private suspend fun check() {
        flow.value = ModelState.Checking(0)
        val sum = runInterruptible { target.inputStream().use { s -> Downloader.sha256(s, { flow.value = ModelState.Checking(it) }) } }
        if (sum != ModelFile.SHA256) {
            ModelFile.delete(context)
            throw IOException("The file arrived damaged (wrong checksum) and was deleted. Please download it again.")
        }
        ModelFile.setReady(context)
        flow.value = ModelState.Ready
    }

    fun checkAgain() {
        if (flow.value !is ModelState.Ready) return
        ModelFile.setUnchecked(context)
        begin(ModelState.Checking(0)) { check() }
    }

    /** Copies a file that the user already has. */
    fun import(uri: Uri) = begin(ModelState.Importing(0)) {
        val resolver = context.contentResolver
        val size = runCatching {
            resolver.query(uri, arrayOf(OpenableColumns.SIZE), null, null, null)?.use { if (it.moveToFirst() && !it.isNull(0)) it.getLong(0) else null }
        }.getOrNull()
        if (size != null && size != ModelFile.SIZE) throw IOException("This is not the right file. The app needs ${ModelFile.NAME} with exactly ${"%,d".format(ModelFile.SIZE)} bytes.")
        spaceProblem(0)?.let { throw IOException(it) }
        val copy = File(target.path + ".import")
        try {
            val sum = runInterruptible {
                (resolver.openInputStream(uri) ?: throw IOException("The file could not be opened.")).use { input ->
                    FileOutputStream(copy).use { out ->
                        Downloader.sha256(input, { flow.value = ModelState.Importing(it) }) { b, n -> out.write(b, 0, n) }.also { out.fd.sync() }
                    }
                }
            }
            if (sum != ModelFile.SHA256) throw IOException("This is not the right file, or it is damaged (wrong checksum). The app needs ${ModelFile.NAME}.")
            if (!copy.renameTo(target)) throw IOException("The copy could not be renamed.")
            Downloader.discard(target)
            ModelFile.setReady(context)
            flow.value = ModelState.Ready
        } catch (e: SecurityException) {
            throw IOException("Android did not allow reading the file.")
        } finally {
            copy.delete()
        }
    }

    /** Pauses a download, or cancels a copy or a check. */
    fun stop() {
        job?.cancel()
    }

    fun delete() {
        job?.cancel()
        Downloader.discard(target)
        ModelFile.delete(context)
        flow.value = ModelState.Missing()
    }

    companion object {
        fun gigabytes(bytes: Long): String = "%.1f GB".format(bytes / 1e9)
    }
}
