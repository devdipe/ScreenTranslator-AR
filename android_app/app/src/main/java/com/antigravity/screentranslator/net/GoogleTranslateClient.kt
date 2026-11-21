package com.antigravity.screentranslator.net

import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import java.net.URLEncoder
import java.util.Locale
import java.util.concurrent.Callable
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors
import java.util.concurrent.Future

class GoogleTranslateClient(
    private val cacheFile: File,
    @Volatile var sourceLang: String = "auto",
    @Volatile var targetLang: String = "ru"
) {
    private val memCache = ConcurrentHashMap<String, String>()
    private val chunkPool = Executors.newFixedThreadPool(4)
    private val linePool = Executors.newFixedThreadPool(8)
    private val saveExecutor = Executors.newSingleThreadExecutor()
    @Volatile private var savePending = false
    private val shortOverridesRu = mapOf(
        "hide ui" to "Скрыть UI",
        "auto" to "Авто",
        "skip" to "Пропустить",
        "review" to "Обзор",
        "add bookmark" to "Добавить закладку"
    )

    init {
        loadCache()
    }

    private fun normKey(text: String): String {
        val cleaned = text.trim().lowercase(Locale.ROOT).replace(Regex("[^a-zа-яё0-9]+"), " ").trim()
        return "$sourceLang->$targetLang::${cleaned.ifEmpty { text.trim().lowercase(Locale.ROOT) }}"
    }

    fun isTranslatableText(raw: String, minLen: Int = 3): Boolean {
        val s = raw.trim()
        if (s.length < minLen) return false
        val low = s.lowercase(Locale.ROOT)
        if (low in IGNORED_TOKENS || "ar translate" in low) return false
        if (!HAS_LETTERS.containsMatchIn(s)) return false
        if (ONLY_DIGITS_PUNCT.matches(s)) return false
        if (targetLang.lowercase(Locale.ROOT) in listOf("ru", "uk", "bg", "be") && isMostlyCyrillic(s)) {
            return false
        }
        return true
    }

    private fun isMostlyCyrillic(text: String): Boolean {
        var letters = 0
        var cyr = 0
        for (ch in text) {
            if (ch.isLetter()) {
                letters++
                if (ch in '\u0400'..'\u04FF') cyr++
            }
        }
        return letters == 0 || (cyr.toFloat() / letters.toFloat()) > 0.75f
    }

    fun translateLines(lines: List<String>): List<String> {
        if (lines.isEmpty()) return emptyList()
        val out = MutableList(lines.size) { "" }
        val uniqueOrder = ArrayList<String>()
        val uniqueIndices = HashMap<String, MutableList<Int>>()

        for (i in lines.indices) {
            val trimmed = lines[i].trim().replace('\n', ' ')
            if (trimmed.isEmpty() || !isTranslatableText(trimmed, minLen = 2)) {
                out[i] = trimmed
                continue
            }
            val low = trimmed.lowercase(Locale.ROOT)
            if (targetLang == "ru") {
                val ov = shortOverridesRu[low]
                if (ov != null) {
                    out[i] = ov
                    continue
                }
            }
            val key = normKey(trimmed)
            val cached = memCache[key]
            if (cached != null) {
                out[i] = cached
                continue
            }
            val list = uniqueIndices[key]
            if (list == null) {
                uniqueIndices[key] = arrayListOf(i)
                uniqueOrder.add(trimmed)
            } else {
                list.add(i)
            }
        }

        if (uniqueOrder.isNotEmpty()) {
            // Chunk unique uncached texts (<= 12 lines and <= 1100 chars per request) and run chunks concurrently
            val chunks = ArrayList<List<String>>()
            var cur = ArrayList<String>()
            var curChars = 0
            for (txt in uniqueOrder) {
                if (cur.isNotEmpty() && (cur.size >= 12 || curChars + txt.length > 1100)) {
                    chunks.add(cur)
                    cur = ArrayList()
                    curChars = 0
                }
                cur.add(txt)
                curChars += txt.length + 1
            }
            if (cur.isNotEmpty()) chunks.add(cur)

            val chunkFutures = chunks.map { chunk ->
                chunkPool.submit(Callable { translateChunk(chunk) })
            }
            for (f in chunkFutures) {
                val resolved = try {
                    f.get()
                } catch (_: Exception) {
                    emptyList()
                }
                for ((src, tr) in resolved) {
                    val key = normKey(src)
                    if (tr != src) memCache[key] = tr
                    uniqueIndices[key]?.forEach { idx -> out[idx] = tr }
                }
            }
            // Guarantee every uncached slot got a value even if a chunk future threw
            for (txt in uniqueOrder) {
                val key = normKey(txt)
                val tr = memCache[key] ?: txt
                uniqueIndices[key]?.forEach { idx ->
                    if (out[idx].isEmpty()) out[idx] = tr
                }
            }
            saveCacheAsync()
        }
        return out
    }

    private fun translateChunk(chunk: List<String>): List<Pair<String, String>> {
        if (chunk.size == 1) {
            val s = chunk[0]
            return listOf(s to (fetchGtx(s) ?: s))
        }
        val joined = chunk.joinToString("\n")
        val batchRes = fetchGtx(joined)
        if (batchRes != null) {
            val split = batchRes.split('\n').map { it.trim() }
            if (split.size == chunk.size) {
                return chunk.indices.map { k ->
                    val tr = split[k].ifEmpty { chunk[k] }
                    chunk[k] to tr
                }
            }
        }
        val futures = chunk.map { txt -> linePool.submit(Callable { txt to (fetchGtx(txt) ?: txt) }) }
        return futures.mapIndexed { k, f ->
            try {
                f.get()
            } catch (_: Exception) {
                chunk[k] to chunk[k]
            }
        }
    }

    private fun fetchGtx(text: String): String? {
        var conn: HttpURLConnection? = null
        return try {
            val encoded = URLEncoder.encode(text, "UTF-8")
            val url = URL(
                "https://translate.googleapis.com/translate_a/single?client=gtx" +
                    "&sl=${URLEncoder.encode(sourceLang, "UTF-8")}" +
                    "&tl=${URLEncoder.encode(targetLang, "UTF-8")}&dt=t&q=$encoded"
            )
            conn = (url.openConnection() as HttpURLConnection).apply {
                connectTimeout = 1800
                readTimeout = 2200
                setRequestProperty("User-Agent", "Mozilla/5.0")
            }
            val code = conn.responseCode
            if (code !in 200..299) return null
            val body = conn.inputStream.bufferedReader(Charsets.UTF_8).use { it.readText() }
            val arr = JSONArray(body)
            val chunks = arr.optJSONArray(0) ?: return null
            val sb = StringBuilder()
            for (i in 0 until chunks.length()) {
                val part = chunks.optJSONArray(i)?.optString(0) ?: continue
                sb.append(part)
            }
            val res = sb.toString().trim()
            if (res.isEmpty()) null else res
        } catch (_: Exception) {
            null
        } finally {
            conn?.disconnect()
        }
    }

    private fun loadCache() {
        try {
            if (!cacheFile.exists()) return
            val json = JSONObject(cacheFile.readText(Charsets.UTF_8))
            val keys = json.keys()
            while (keys.hasNext()) {
                val k = keys.next()
                memCache[k] = json.optString(k)
            }
        } catch (_: Exception) {
        }
    }

    @Synchronized
    fun saveCache() {
        try {
            val json = JSONObject()
            var count = 0
            for ((k, v) in memCache) {
                json.put(k, v)
                count++
                if (count >= 4000) break
            }
            cacheFile.writeText(json.toString(), Charsets.UTF_8)
        } catch (_: Exception) {
        }
    }

    private fun saveCacheAsync() {
        if (savePending) return
        savePending = true
        saveExecutor.execute {
            savePending = false
            saveCache()
        }
    }

    fun close() {
        chunkPool.shutdownNow()
        linePool.shutdownNow()
        saveExecutor.shutdownNow()
        saveCache()
    }

    companion object {
        private val HAS_LETTERS = Regex("[A-Za-zА-Яа-яЁё]{2,}")
        private val ONLY_DIGITS_PUNCT = Regex("^[\\d\\s.,:/\\\\\\-+%\$€£#!?()\\[\\]{}|×xX]+$")
        private val IGNORED_TOKENS = setOf(
            "esc", "tab", "shift", "ctrl", "alt", "space",
            "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9", "f10", "f11", "f12"
        )
    }
}
