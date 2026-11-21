package com.antigravity.screentranslator.util

import android.content.Context
import android.net.Uri
import android.os.Build
import android.util.Log
import androidx.documentfile.provider.DocumentFile
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.ArrayDeque
import java.util.Date
import java.util.Locale
import java.util.concurrent.Executors

object AppLogger {

    private const val PREFS = "ar_translator_prefs"
    private const val KEY_TREE_URI = "log_tree_uri"
    private const val TAG = "ScreenTranslatorAR"

    private val ioExec = Executors.newSingleThreadExecutor()
    private val lock = Any()
    private val recentEvents = ArrayDeque<JSONObject>(200)
    private var appCtx: Context? = null
    private var sessionName: String = ""
    private var lastFlushMs: Long = 0L
    private var crashHookInstalled = false

    fun init(context: Context) {
        synchronized(lock) {
            if (appCtx == null) {
                appCtx = context.applicationContext
                sessionName = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
            }
            if (!crashHookInstalled) {
                crashHookInstalled = true
                val prev = Thread.getDefaultUncaughtExceptionHandler()
                Thread.setDefaultUncaughtExceptionHandler { thread, throwable ->
                    try {
                        writeCrashSync(thread.name, throwable)
                    } catch (_: Throwable) {
                    }
                    prev?.uncaughtException(thread, throwable)
                }
            }
        }
    }

    fun getSavedTreeUri(context: Context): Uri? {
        val raw = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
            .getString(KEY_TREE_URI, null) ?: return null
        return try {
            Uri.parse(raw)
        } catch (_: Exception) {
            null
        }
    }

    fun saveTreeUri(context: Context, uri: Uri): Boolean {
        return try {
            context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
                .edit()
                .putString(KEY_TREE_URI, uri.toString())
                .apply()
            init(context)
            event("LOG_DIR_SELECTED", mapOf("uri" to uri.toString()), flushNow = true)
            true
        } catch (_: Exception) {
            false
        }
    }

    fun getFolderDisplayName(context: Context): String {
        val uri = getSavedTreeUri(context) ?: return "Не выбрана (пишет только во внутреннюю память)"
        return try {
            val doc = DocumentFile.fromTreeUri(context, uri)
            val name = doc?.name
            if (name.isNullOrBlank()) uri.lastPathSegment ?: uri.toString() else "$name (Syncthing OK)"
        } catch (_: Exception) {
            uri.toString()
        }
    }

    fun event(type: String, fields: Map<String, Any?> = emptyMap(), flushNow: Boolean = false) {
        val obj = JSONObject()
        try {
            obj.put("ts", SimpleDateFormat("yyyy-MM-dd HH:mm:ss.SSS", Locale.US).format(Date()))
            obj.put("t_ms", System.currentTimeMillis())
            obj.put("type", type)
            obj.put("device", "${Build.MANUFACTURER} ${Build.MODEL} (SDK ${Build.VERSION.SDK_INT})")
            for ((k, v) in fields) {
                when (v) {
                    null -> obj.put(k, JSONObject.NULL)
                    is JSONObject, is JSONArray, is Number, is Boolean, is String -> obj.put(k, v)
                    else -> obj.put(k, v.toString())
                }
            }
        } catch (_: Exception) {
        }

        Log.i(TAG, obj.toString())

        val shouldFlush: Boolean
        synchronized(lock) {
            if (recentEvents.size >= 160) recentEvents.removeFirst()
            recentEvents.addLast(obj)
            val now = System.currentTimeMillis()
            shouldFlush = flushNow || (now - lastFlushMs) >= 1800L
            if (shouldFlush) lastFlushMs = now
        }

        if (shouldFlush) {
            ioExec.execute { flushToDisk() }
        }
    }

    fun flushNow() {
        ioExec.execute { flushToDisk() }
    }

    private fun buildPayload(): String {
        val sb = StringBuilder(8192)
        synchronized(lock) {
            for (ev in recentEvents) {
                sb.append(ev.toString()).append('\n')
            }
        }
        return sb.toString()
    }

    private fun flushToDisk() {
        val ctx = appCtx ?: return
        val content = buildPayload()
        if (content.isEmpty()) return

        // Always keep local copy inside filesDir/logs
        try {
            val localDir = File(ctx.filesDir, "logs").apply { mkdirs() }
            File(localDir, "android_latest.txt").writeText(content, Charsets.UTF_8)
        } catch (_: Exception) {
        }

        // Write to user-picked SAF / Syncthing folder
        val treeUri = getSavedTreeUri(ctx) ?: return
        try {
            val rootDoc = DocumentFile.fromTreeUri(ctx, treeUri) ?: return
            writeTextToSafFile(ctx, rootDoc, "android_latest.txt", content)
        } catch (exc: Exception) {
            Log.w(TAG, "SAF log write failed: ${exc.message}")
        }
    }

    private fun writeCrashSync(threadName: String, throwable: Throwable) {
        val ctx = appCtx ?: return
        val msg = "CRASH [$threadName] @ ${Date()}\n${Log.getStackTraceString(throwable)}\n"
        try {
            val localDir = File(ctx.filesDir, "logs").apply { mkdirs() }
            File(localDir, "android_crash.txt").writeText(msg, Charsets.UTF_8)
        } catch (_: Exception) {
        }
        val treeUri = getSavedTreeUri(ctx) ?: return
        val rootDoc = DocumentFile.fromTreeUri(ctx, treeUri) ?: return
        writeTextToSafFile(ctx, rootDoc, "android_crash.txt", msg)
    }

    private fun writeTextToSafFile(
        ctx: Context,
        rootDoc: DocumentFile,
        fileName: String,
        content: String
    ) {
        val existing = rootDoc.findFile(fileName) ?: rootDoc.findFile("$fileName.txt")
        val target = existing ?: rootDoc.createFile("text/plain", fileName) ?: return
        ctx.contentResolver.openOutputStream(target.uri, "wt")?.use { os ->
            os.write(content.toByteArray(Charsets.UTF_8))
            os.flush()
        } ?: ctx.contentResolver.openOutputStream(target.uri, "w")?.use { os ->
            os.write(content.toByteArray(Charsets.UTF_8))
            os.flush()
        }
    }
}
