package com.antigravity.screentranslator.ocr

import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.RectF
import com.antigravity.screentranslator.model.OcrLineBox
import com.antigravity.screentranslator.model.RenderedLineSlot
import com.antigravity.screentranslator.net.GoogleTranslateClient
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.text.Text
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import java.util.Locale
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

data class TextCluster(
    val lines: List<OcrLineBox>,
    val bounds: RectF,
    val signature: String
)

class OcrProcessor(private val translator: GoogleTranslateClient) {

    private val recognizer = TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS)

    fun detectLines(bitmap: Bitmap, excludeRects: List<RectF> = emptyList()): List<OcrLineBox> {
        val w = bitmap.width
        val h = bitmap.height
        if (w < 32 || h < 32) return emptyList()

        val maxSide = max(w, h)
        val scale = if (maxSide > 960) 960f / maxSide.toFloat() else 1f
        val invScale = 1f / scale
        val inp = if (scale < 0.99f) {
            Bitmap.createScaledBitmap(
                bitmap,
                (w * scale).roundToInt().coerceAtLeast(32),
                (h * scale).roundToInt().coerceAtLeast(32),
                true
            )
        } else {
            bitmap
        }

        val latch = CountDownLatch(1)
        var visionText: Text? = null
        recognizer.process(InputImage.fromBitmap(inp, 0))
            .addOnSuccessListener { res ->
                visionText = res
                latch.countDown()
            }
            .addOnFailureListener {
                latch.countDown()
            }
        latch.await(2500, TimeUnit.MILLISECONDS)
        if (inp !== bitmap && !inp.isRecycled) {
            inp.recycle()
        }

        val res = visionText ?: return emptyList()
        val out = ArrayList<OcrLineBox>()
        for (block in res.textBlocks) {
            for (line in block.lines) {
                // Split horizontally wide gaps inside a single ML Kit line (like "Review   Auto   Skip")
                val elements = line.elements
                if (elements.isEmpty()) continue
                val groups = ArrayList<MutableList<Text.Element>>()
                groups.add(mutableListOf(elements[0]))
                for (i in 1 until elements.size) {
                    val prev = elements[i - 1].boundingBox
                    val cur = elements[i].boundingBox
                    if (prev != null && cur != null) {
                        val avgH = max(6f, 0.5f * (prev.height() + cur.height()))
                        val gapX = cur.left - prev.right
                        if (gapX > 3.6f * avgH) {
                            groups.add(mutableListOf(elements[i]))
                        } else {
                            groups.last().add(elements[i])
                        }
                    } else {
                        groups.last().add(elements[i])
                    }
                }

                for (grp in groups) {
                    val rawTxt = grp.joinToString(" ") { it.text.trim() }.trim()
                    val cleaned = cleanOcrText(rawTxt)
                    if (!translator.isTranslatableText(cleaned, minLen = 3)) continue

                    var l = Float.MAX_VALUE
                    var t = Float.MAX_VALUE
                    var r = -Float.MAX_VALUE
                    var b = -Float.MAX_VALUE
                    for (el in grp) {
                        val bb = el.boundingBox ?: continue
                        l = min(l, bb.left * invScale)
                        t = min(t, bb.top * invScale)
                        r = max(r, bb.right * invScale)
                        b = max(b, bb.bottom * invScale)
                    }
                    if (!l.isFinite() || (r - l) < 16f || (b - t) < 8f) continue
                    val cx = 0.5f * (l + r)
                    val cy = 0.5f * (t + b)
                    val topBarRatio = if (h > w) 0.036f else 0.025f
                    if (cy < topBarRatio * h) continue
                    if (cy < 0.085f * h && CLOCK_STATUS_RE.containsMatchIn(cleaned)) continue
                    if (excludeRects.any { ex -> cx in ex.left..ex.right && cy in ex.top..ex.bottom }) {
                        continue
                    }

                    // Estimate baseline tilt angle from first and last cornerPoints if available
                    var angDeg = 0f
                    val ptsFirst = grp.first().cornerPoints
                    val ptsLast = grp.last().cornerPoints
                    if (ptsFirst != null && ptsFirst.size >= 4 && ptsLast != null && ptsLast.size >= 4) {
                        val dx = (ptsLast[1].x - ptsFirst[0].x).toFloat()
                        val dy = (ptsLast[1].y - ptsFirst[0].y).toFloat()
                        if (dx > 20f) {
                            angDeg = Math.toDegrees(atan2(dy.toDouble(), dx.toDouble())).toFloat()
                                .coerceIn(-35f, 35f)
                        }
                    }

                    out.add(OcrLineBox(l, t, r, b, angDeg, cleaned))
                }
            }
        }
        return out
    }

    fun clusterLines(lines: List<OcrLineBox>, frameBitmap: Bitmap? = null): List<TextCluster> {
        if (lines.isEmpty()) return emptyList()
        val n = lines.size
        val parent = IntArray(n) { it }
        fun find(x: Int): Int {
            var cur = x
            while (parent[cur] != cur) {
                parent[cur] = parent[parent[cur]]
                cur = parent[cur]
            }
            return cur
        }
        fun union(a: Int, b: Int) {
            val ra = find(a)
            val rb = find(b)
            if (ra != rb) parent[rb] = ra
        }

        for (i in 0 until n) {
            for (j in i + 1 until n) {
                if (linesBelongTogether(lines[i], lines[j], frameBitmap)) {
                    union(i, j)
                }
            }
        }

        val groups = HashMap<Int, MutableList<OcrLineBox>>()
        for (i in 0 until n) {
            groups.getOrPut(find(i)) { ArrayList() }.add(lines[i])
        }

        val clusters = ArrayList<TextCluster>(groups.size)
        for (grp in groups.values) {
            val avgH = grp.map { it.height }.average().toFloat().coerceAtLeast(1f)
            grp.sortWith(compareBy({ (it.cy / (avgH * 0.6f)).roundToInt() }, { it.cx }))
            val bounds = RectF(Float.MAX_VALUE, Float.MAX_VALUE, -Float.MAX_VALUE, -Float.MAX_VALUE)
            for (ln in grp) {
                bounds.left = min(bounds.left, ln.left)
                bounds.top = min(bounds.top, ln.top)
                bounds.right = max(bounds.right, ln.right)
                bounds.bottom = max(bounds.bottom, ln.bottom)
            }
            val sig = grp.joinToString(" | ") { it.text.trim().lowercase(Locale.ROOT) }
            clusters.add(TextCluster(grp, bounds, sig))
        }
        if (clusters.size > 48) {
            clusters.sortByDescending { it.bounds.width() * it.bounds.height() }
            return clusters.subList(0, 48).toList()
        }
        return clusters
    }

    private fun colorDist(c1: Int, c2: Int): Float {
        val dr = (Color.red(c1) - Color.red(c2)).toFloat()
        val dg = (Color.green(c1) - Color.green(c2)).toFloat()
        val db = (Color.blue(c1) - Color.blue(c2)).toFloat()
        return sqrt(dr * dr + dg * dg + db * db)
    }

    private fun sameSurfaceBg(bitmap: Bitmap?, a: OcrLineBox, b: OcrLineBox): Boolean {
        if (bitmap == null) return true
        val bgA = sampleBorderColor(bitmap, a.rectF)
        val bgB = sampleBorderColor(bitmap, b.rectF)
        if (colorDist(bgA, bgB) > 36f) return false
        val mx = (0.5f * (a.cx + b.cx)).roundToInt().coerceIn(2, bitmap.width - 3)
        val my = (0.5f * (a.cy + b.cy)).roundToInt().coerceIn(2, bitmap.height - 3)
        val midPx = bitmap.getPixel(mx, my)
        return min(colorDist(bgA, midPx), colorDist(bgB, midPx)) <= 38f
    }

    private fun linesBelongTogether(a: OcrLineBox, b: OcrLineBox, bitmap: Bitmap?): Boolean {
        val h1 = max(1f, a.height)
        val h2 = max(1f, b.height)
        val hRatio = max(h1, h2) / min(h1, h2)
        if (hRatio > 2.85f) return false
        if (abs(a.angleDeg - b.angleDeg) > 18f) return false

        val avgH = 0.5f * (h1 + h2)
        val yGap = max(0f, max(a.top, b.top) - min(a.bottom, b.bottom))
        val xOverlap = max(0f, min(a.right, b.right) - max(a.left, b.left))
        val xGap = max(0f, max(a.left - b.right, b.left - a.right))
        if (yGap > 4.2f * avgH || xGap > 2.5f * avgH) return false

        val wa = max(1f, a.width)
        val wb = max(1f, b.width)
        val minW = min(wa, wb)
        val maxW = max(wa, wb)
        val minH = min(h1, h2)
        val yOverlap = max(0f, min(a.bottom, b.bottom) - max(a.top, b.top))

        // 1. Adjacent words on the exact same horizontal line
        if (hRatio <= 1.95f && yOverlap >= 0.55f * minH && xGap <= 0.85f * avgH) {
            return sameSurfaceBg(bitmap, a, b)
        }

        // Prevent fusing short speaker label ("Edna") above a dialogue paragraph into the dialogue cluster
        val topLn = if (a.top <= b.top) a else b
        val botLn = if (a.top <= b.top) b else a
        val topTxt = topLn.text.trim()
        if (yGap > 0.25f * avgH && topTxt.length <= 18 && !topTxt.contains(' ') && topTxt.lastOrNull() !in setOf(',', ';', '.', '!', '?')) {
            return false
        }

        val topW = if (a.top <= b.top) wa else wb
        val centerVDist = abs(a.cy - b.cy)

        // 2. Tightly stacked lines inside same card/button
        if (hRatio <= 1.95f && yGap <= 0.48f * avgH && centerVDist <= 1.58f * minH &&
            xOverlap >= 0.35f * minW && ((maxW / minW) <= 5.0f || topW >= 5.5f * avgH)
        ) {
            if (yGap <= 0.15f * avgH) return true
            return sameSurfaceBg(bitmap, a, b)
        }

        // 3. Multi-word lines on a larger board/paragraph
        if (hRatio <= 1.95f && yGap <= 1.55f * avgH && minW >= 3.8f * avgH && (xOverlap / maxW) >= 0.45f) {
            return sameSurfaceBg(bitmap, a, b)
        }

        // 4. Centered multi-word signboard/frame lines
        if (yGap <= 2.45f * avgH && wa >= 3.8f * h1 && wb >= 3.8f * h2 &&
            (xOverlap / minW) >= 0.65f && abs(a.cx - b.cx) <= 0.35f * maxW
        ) {
            return sameSurfaceBg(bitmap, a, b)
        }

        // 5. Left-aligned wrapped paragraph continuation
        if (hRatio <= 1.40f && yGap <= 0.95f * avgH && topW >= 5.5f * avgH &&
            abs(a.left - b.left) <= 1.5f * avgH
        ) {
            if (abs(a.angleDeg) <= 1.8f && abs(b.angleDeg) <= 1.8f &&
                topW >= 8.0f * avgH && abs(a.left - b.left) <= 12f && yGap <= 22f
            ) {
                return true
            }
            return sameSurfaceBg(bitmap, a, b)
        }

        return false
    }

    fun buildAllTranslatedSlots(
        bitmap: Bitmap,
        clusters: List<TextCluster>
    ): List<List<RenderedLineSlot>> {
        if (clusters.isEmpty()) return emptyList()

        val allQueries = ArrayList<String>(clusters.sumOf { it.lines.size })
        val isPara = BooleanArray(clusters.size)
        val startIdx = IntArray(clusters.size)
        val countArr = IntArray(clusters.size)

        for (ci in clusters.indices) {
            val srcLines = clusters[ci].lines
            val para = isWrappedParagraph(srcLines)
            isPara[ci] = para
            startIdx[ci] = allQueries.size
            if (para) {
                allQueries.add(srcLines.joinToString(" ") { it.text.trim() })
                countArr[ci] = 1
            } else {
                for (ln in srcLines) allQueries.add(ln.text)
                countArr[ci] = srcLines.size
            }
        }

        val allTranslated = translator.translateLines(allQueries)
        val results = ArrayList<List<RenderedLineSlot>>(clusters.size)

        for (ci in clusters.indices) {
            val srcLines = clusters[ci].lines
            val para = isPara[ci]
            val s0 = startIdx[ci]
            val trTexts: List<String> = if (para) {
                val fullRu = allTranslated.getOrElse(s0) { allQueries[s0] }
                splitAcrossLines(fullRu, srcLines.map { it.text })
            } else {
                srcLines.indices.map { i -> allTranslated.getOrElse(s0 + i) { srcLines[i].text } }
            }

            val isCyrTarget = translator.targetLang.lowercase(Locale.ROOT) in listOf("ru", "uk", "bg", "be")
            val validIndices = ArrayList<Int>(srcLines.size)
            val rawBoxes = ArrayList<RectF>(srcLines.size)
            val validRu = ArrayList<String>(srcLines.size)
            for (i in srcLines.indices) {
                val ln = srcLines[i]
                val ru = trTexts.getOrElse(i) { ln.text }.trim()
                if (ru.isEmpty()) continue
                if (isCyrTarget && isUselessCyrillicOutput(ru)) continue
                validIndices.add(i)
                rawBoxes.add(RectF(ln.left - 3f, ln.top - 1f, ln.right + 3f, ln.bottom + 1f))
                validRu.add(ru)
            }

            // PC renderer.py: extend narrow lines in left-aligned paragraphs + de-overlap stacked boxes
            if (rawBoxes.size >= 2) {
                val maxBw = rawBoxes.maxOf { it.width() }
                val avgBh = rawBoxes.map { it.height() }.average().toFloat()
                val x0Spread = rawBoxes.maxOf { it.left } - rawBoxes.minOf { it.left }
                if (maxBw >= 4.5f * avgBh && x0Spread <= max(28f, avgBh * 1.4f)) {
                    val maxX1 = rawBoxes.maxOf { it.right }
                    for (k in rawBoxes.indices) {
                        val b = rawBoxes[k]
                        val estNeedW = validRu[k].length * (b.height() * 0.56f) + 16f
                        if (b.left + estNeedW > b.right) {
                            b.right = min(maxX1, max(b.right, b.left + estNeedW))
                        }
                    }
                }
                for (aIdx in rawBoxes.indices) {
                    for (bIdx in aIdx + 1 until rawBoxes.size) {
                        val b1 = rawBoxes[aIdx]
                        val b2 = rawBoxes[bIdx]
                        val xOv = min(b1.right, b2.right) - max(b1.left, b2.left)
                        val minW = min(b1.width(), b2.width())
                        if (xOv < 0.35f * minW) continue
                        val cy1 = b1.centerY()
                        val cy2 = b2.centerY()
                        if (cy1 <= cy2 && b1.bottom > b2.top - 2f) {
                            val midY = 0.5f * (b1.bottom + b2.top)
                            b1.bottom = max(b1.top + 8f, midY - 1f)
                            b2.top = min(b2.bottom - 8f, midY + 1f)
                        } else if (cy2 < cy1 && b2.bottom > b1.top - 2f) {
                            val midY = 0.5f * (b2.bottom + b1.top)
                            b2.bottom = max(b2.top + 8f, midY - 1f)
                            b1.top = min(b1.bottom - 8f, midY + 1f)
                        }
                    }
                }
            }

            val slots = ArrayList<RenderedLineSlot>(rawBoxes.size)
            for (k in rawBoxes.indices) {
                val ln = srcLines[validIndices[k]]
                val ru = validRu[k]
                val rect = rawBoxes[k]
                val bgColor = sampleBorderColor(bitmap, rect)
                val r = Color.red(bgColor)
                val g = Color.green(bgColor)
                val b = Color.blue(bgColor)
                val lum = 0.299f * r + 0.587f * g + 0.114f * b
                val fgColor = if (lum < 132f) Color.argb(255, 246, 246, 248) else Color.argb(255, 20, 22, 26)
                val strokeColor = if (lum < 132f) Color.argb(210, 12, 12, 16) else Color.argb(175, 245, 245, 245)
                val patchBg = Color.argb(248, r, g, b)
                slots.add(
                    RenderedLineSlot(
                        rect = rect,
                        angleDeg = ln.angleDeg,
                        translatedText = ru,
                        bgColor = patchBg,
                        fgColor = fgColor,
                        strokeColor = strokeColor,
                        leftAligned = para || ln.width >= 5.5f * ln.height
                    )
                )
            }
            results.add(slots)
        }
        return results
    }

    fun buildTranslatedSlots(bitmap: Bitmap, cluster: TextCluster): List<RenderedLineSlot> =
        buildAllTranslatedSlots(bitmap, listOf(cluster)).firstOrNull() ?: emptyList()

    private fun isWrappedParagraph(lines: List<OcrLineBox>): Boolean {
        if (lines.size < 2) return false
        val hs = lines.map { it.height }
        val avgH = hs.average().toFloat()
        if ((hs.max() / max(1f, hs.min())) > 1.42f) return false
        if (lines.maxOf { it.width } < 5f * avgH) return false
        val x0s = lines.map { it.left }
        if ((x0s.max() - x0s.min()) > 1.8f * avgH) return false
        for (i in 0 until lines.size - 1) {
            val tCur = lines[i].text.trim()
            val tNxt = lines[i + 1].text.trim()
            if (tCur.isEmpty()) continue
            if (tCur.last() !in ".?!:") return true
            if (tNxt.isNotEmpty() && tNxt[0].isLowerCase()) return true
        }
        return false
    }

    private fun splitAcrossLines(fullRu: String, srcLines: List<String>): List<String> {
        val k = srcLines.size
        if (k <= 1) return listOf(fullRu)
        val words = fullRu.trim().split(Regex("\\s+")).filter { it.isNotEmpty() }
        if (words.size < k) {
            return List(k) { idx -> words.getOrElse(idx) { "" } }
        }
        val shares = srcLines.map { max(6, it.trim().length).toFloat() }
        val totalSrc = shares.sum().coerceAtLeast(1f)
        val totalRuChars = words.sumOf { it.length } + (words.size - 1).coerceAtLeast(0)
        val out = ArrayList<String>(k)
        var wi = 0
        for (li in 0 until k) {
            if (li == k - 1) {
                out.add(words.subList(wi, words.size).joinToString(" "))
                break
            }
            val remLines = k - li - 1
            val maxWi = words.size - remLines
            val target = max(4f, (shares[li] / totalSrc) * totalRuChars)
            val cur = ArrayList<String>()
            cur.add(words[wi++])
            var curLen = cur[0].length
            while (wi < maxWi) {
                val nextLen = words[wi].length + 1
                if (curLen + nextLen <= target || abs((curLen + nextLen) - target) < abs(curLen - target)) {
                    cur.add(words[wi++])
                    curLen += nextLen
                } else {
                    break
                }
            }
            out.add(cur.joinToString(" "))
        }
        return out
    }

    private fun sampleBorderColor(bitmap: Bitmap, rect: RectF): Int {
        val bw = bitmap.width
        val bh = bitmap.height
        val pad = max(4, min(14, (rect.height() * 0.26f).roundToInt()))
        val sx0 = (rect.left.roundToInt() - pad).coerceIn(0, bw - 1)
        val sy0 = (rect.top.roundToInt() - pad).coerceIn(0, bh - 1)
        val sx1 = (rect.right.roundToInt() + pad).coerceIn(sx0 + 1, bw)
        val sy1 = (rect.bottom.roundToInt() + pad).coerceIn(sy0 + 1, bh)

        val spanW = sx1 - sx0
        val spanH = sy1 - sy0
        val rs = ArrayList<Int>(48)
        val gs = ArrayList<Int>(48)
        val bs = ArrayList<Int>(48)

        fun collectPx(px: Int) {
            rs.add(Color.red(px))
            gs.add(Color.green(px))
            bs.add(Color.blue(px))
        }

        val hBuf = IntArray(spanW)
        val stepX = max(2, spanW / 16)
        bitmap.getPixels(hBuf, 0, spanW, sx0, sy0, spanW, 1)
        for (i in 0 until spanW step stepX) collectPx(hBuf[i])
        bitmap.getPixels(hBuf, 0, spanW, sx0, sy1 - 1, spanW, 1)
        for (i in 0 until spanW step stepX) collectPx(hBuf[i])

        if (spanH > 2) {
            val vBuf = IntArray(spanH)
            val stepY = max(2, spanH / 8)
            bitmap.getPixels(vBuf, 0, 1, sx0, sy0, 1, spanH)
            for (i in 0 until spanH step stepY) collectPx(vBuf[i])
            bitmap.getPixels(vBuf, 0, 1, sx1 - 1, sy0, 1, spanH)
            for (i in 0 until spanH step stepY) collectPx(vBuf[i])
        }

        if (rs.isEmpty()) return Color.rgb(24, 26, 32)
        rs.sort()
        gs.sort()
        bs.sort()
        val mid = rs.size / 2
        return Color.rgb(rs[mid], gs[mid], bs[mid])
    }

    private fun cleanOcrText(raw: String): String {
        var t = raw.trim()
        if (t.isEmpty()) return ""
        val low = t.lowercase(Locale.ROOT)
        if (t.startsWith("AR Translate") || "ocr " in low ||
            PILL_STATUS_RE.containsMatchIn(low) ||
            (("статика" in low || "пауза" in low || "живой" in low) && "скан" in low)
        ) {
            return ""
        }
        t = t.replace(Regex("^[()•*+><|#\\-~]+\\s*"), "").trim()
        if (isLikelyCyrillicMojibake(t)) return ""
        return t
    }

    private fun isLikelyCyrillicMojibake(s: String): Boolean {
        for (ch in s) {
            if (ch in MOJIBAKE_DIACRITICS) return true
        }
        val low = s.lowercase(Locale.ROOT)
        if (MIXED_DIGIT_MOJIBAKE.containsMatchIn(low)) return true
        val words = low.split(Regex("\\s+")).filter { it.length >= 4 }
        if (words.isNotEmpty()) {
            val translitHits = words.count { TRANSLIT_WORD_RE.containsMatchIn(it) }
            if (translitHits * 2 >= words.size) return true
        }
        return false
    }

    private fun isUselessCyrillicOutput(tr: String): Boolean {
        val tokens = tr.split(Regex("\\s+")).filter { it.isNotEmpty() }
        var cyr = 0
        var lat = 0
        for (tok in tokens) {
            if (CAMEL_CYRILLIC_RE.containsMatchIn(tok)) return true
            var hasCyr = false
            var hasLat = false
            var hasDigit = false
            for (ch in tok) {
                when {
                    ch in '\u0400'..'\u04FF' -> {
                        cyr++
                        hasCyr = true
                    }
                    ch in 'A'..'Z' || ch in 'a'..'z' -> {
                        lat++
                        hasLat = true
                    }
                    ch in '0'..'9' -> hasDigit = true
                }
            }
            // Mixed Cyrillic + Latin/digits glued inside a single word (e.g. НАСТРОЙКИSO, cnPsTATb, ТИЧКА3KM, Т5Н)
            if (hasCyr && hasLat) return true
            if ((hasCyr || hasLat) && hasDigit && tok.length >= 3 && !tok.all { it.isDigit() }) {
                val low = tok.lowercase(Locale.ROOT)
                if (CYR_DIGIT_MIX_RE.containsMatchIn(tok)) return true
                if (!Regex("^(\\d+[a-z]{0,2}|[a-z]{1,3}\\d+)$").matches(low)) return true
            }
        }
        val letters = cyr + lat
        if (letters == 0) return true
        // Translation didn't actually produce Russian (left as Latin / untranslated brand / gibberish)
        return (cyr.toFloat() / letters.toFloat()) < 0.35f
    }

    companion object {
        private const val MOJIBAKE_DIACRITICS = "\u0103\u0115\u012d\u014f\u016d\u0148\u0159\u011b\u010f\u0165\u015f\u011f\u0161\u017e\u010d\u0151\u0171"
        private val CLOCK_STATUS_RE = Regex("^\\d{1,2}:\\d{2}\\b")
        private val PILL_STATUS_RE = Regex("^ar\\s+\\d+\\s*\\(")
        private val CAMEL_CYRILLIC_RE = Regex("[а-яё][А-ЯЁ]")
        private val MIXED_DIGIT_MOJIBAKE = Regex("\\b[036][a-z]{2,}|[a-z]{2,}\\d[a-z]+|[a-z]{3,}[3456]\\b|[a-z]\\d[a-z]+\\d")
        private val CYR_DIGIT_MIX_RE = Regex("[А-Яа-яЁё]\\d+[А-Яа-яЁё]|\\b\\d+[А-Яа-яЁё]{1,2}\\d")
        private val TRANSLIT_WORD_RE = Regex("(?:tb|hb|bb|xb|kb|pb|akm|ikm|okm|nbm|hbi|bbi|lbi|poäkm|ehma|obka|noka|ehmm)$|^(?:cnp|bbib|lepeb|cgenan|coxpaheh|ykpamh|ykpanh|kotopb|npu|kpah|yseg|bnok|tenep|otmeh|mact)")
    }

    fun close() {
        try {
            recognizer.close()
        } catch (_: Exception) {
        }
    }
}
