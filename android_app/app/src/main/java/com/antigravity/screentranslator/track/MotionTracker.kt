package com.antigravity.screentranslator.track

import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.RectF
import com.antigravity.screentranslator.model.RenderedLineSlot
import com.antigravity.screentranslator.model.TrackedBlock
import com.antigravity.screentranslator.ocr.TextCluster
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

data class StepResult(
    val maxTileDiff: Float,
    val meanDiff: Float,
    val changed: Boolean,
    val scrollMoved: Boolean,
    val roiTopY: Float,
    val roiBotY: Float,
    val changedTileMask: Long,
    val blocks: List<TrackedBlock>
)

/**
 * Direct mechanical port of screen_translator_alt/tracker.py + pipeline.py scene gate:
 * - 30 FPS sub-pixel scroll tracking on unmasked background pixels
 * - Exact PC match / typewriterMatch / expandedSign / position-reanchor / ZNCC prune / absorb rules
 * - Thread-safe batched translation callback (single HTTP batch for all pending clusters)
 */
class MotionTracker {

    private val lock = Any()
    private val blocks = ArrayList<TrackedBlock>()
    private var nextId = 1

    private var prevGrayW = 0
    private var prevGrayH = 0
    private var prevGray: ByteArray? = null
    private var noOpTileMask: Long = 0L

    fun snapshot(): List<TrackedBlock> = synchronized(lock) {
        blocks.map {
            it.copy(
                bounds = RectF(it.bounds),
                slots = it.slots.map { s -> s.copy(rect = RectF(s.rect)) }
            )
        }
    }

    fun clear() = synchronized(lock) {
        blocks.clear()
        prevGray = null
        noOpTileMask = 0L
    }

    fun notifyOcrResult(changedMaskUsed: Long, translatedCount: Int) = synchronized(lock) {
        if (translatedCount > 0) {
            noOpTileMask = 0L
        } else if (changedMaskUsed != 0L) {
            noOpTileMask = noOpTileMask or changedMaskUsed
        }
    }

    fun updateBaselineOnly(frameBitmap: Bitmap) {
        val tw = 240
        val th = max(120, (frameBitmap.height * tw) / max(1, frameBitmap.width))
        val currGray = bitmapToGray(frameBitmap, tw, th)
        synchronized(lock) {
            prevGray = currGray
            prevGrayW = tw
            prevGrayH = th
        }
    }

    private fun bitmapToGray(frameBitmap: Bitmap, tw: Int, th: Int): ByteArray {
        val scaled = Bitmap.createScaledBitmap(frameBitmap, tw, th, false)
        val px = IntArray(tw * th)
        scaled.getPixels(px, 0, tw, 0, 0, tw, th)
        if (scaled !== frameBitmap && !scaled.isRecycled) scaled.recycle()

        val gray = ByteArray(tw * th)
        for (i in px.indices) {
            val c = px[i]
            gray[i] = ((Color.red(c) * 77 + Color.green(c) * 150 + Color.blue(c) * 29) shr 8).toByte()
        }
        return gray
    }

    /**
     * Step 1 frame: compute 9x6 local tile diffs (pipeline.py:545-558) and track smooth 2D scroll.
     */
    fun stepFrame(frameBitmap: Bitmap, excludeControlRect: RectF? = null): StepResult {
        val fw = frameBitmap.width.toFloat()
        val fh = frameBitmap.height.toFloat()
        val tw = 240
        val th = max(120, (frameBitmap.height * tw) / max(1, frameBitmap.width))
        val currGray = bitmapToGray(frameBitmap, tw, th)
        val scaleX = fw / tw.toFloat()
        val scaleY = fh / th.toFloat()

        synchronized(lock) {
            val prev = prevGray
            val rows = 9
            val cols = 6
            var maxTileDiff = 0f
            var meanDiff = 0f
            var changed = false
            var scrollMoved = false
            var roiTopY = 0f
            var roiBotY = 0f
            var changedTileMask = 0L

            if (prev != null && prev.size == currGray.size && prevGrayW == tw && prevGrayH == th) {
                val covered = BooleanArray(tw * th)
                fun markRect(r: RectF, pad: Int) {
                    val x0 = ((r.left / scaleX).toInt() - pad).coerceIn(0, tw - 1)
                    val y0 = ((r.top / scaleY).toInt() - pad).coerceIn(0, th - 1)
                    val x1 = ((r.right / scaleX).toInt() + pad).coerceIn(x0 + 1, tw)
                    val y1 = ((r.bottom / scaleY).toInt() + pad).coerceIn(y0 + 1, th)
                    for (y in y0 until y1) {
                        val row = y * tw
                        for (x in x0 until x1) covered[row + x] = true
                    }
                }
                val topMaskH = (th * 0.045f).toInt().coerceAtLeast(4)
                for (y in 0 until topMaskH) {
                    val row = y * tw
                    for (x in 0 until tw) covered[row + x] = true
                }
                for (b in blocks) {
                    for (s in b.slots) markRect(s.rect, 2)
                }
                if (excludeControlRect != null) markRect(excludeControlRect, 6)

                val tileSums = LongArray(rows * cols)
                val tileCnts = IntArray(rows * cols)
                val tileHotPx = IntArray(rows * cols)
                var totalDiff = 0L
                var totalSamples = 0
                var totalHotPx = 0
                for (y in 4 until th - 4 step 2) {
                    val tr = ((y * rows) / th).coerceIn(0, rows - 1)
                    val row = y * tw
                    for (x in 4 until tw - 4 step 2) {
                        val idx = row + x
                        if (covered[idx]) continue
                        val d = abs((currGray[idx].toInt() and 0xFF) - (prev[idx].toInt() and 0xFF))
                        totalDiff += d
                        totalSamples++
                        val tc = ((x * cols) / tw).coerceIn(0, cols - 1)
                        val tIdx = tr * cols + tc
                        tileSums[tIdx] += d
                        tileCnts[tIdx]++
                        if (d >= 22) {
                            tileHotPx[tIdx]++
                            totalHotPx++
                        }
                    }
                }

                val rowMax = FloatArray(rows)
                for (k in tileSums.indices) {
                    if (tileCnts[k] >= 6) {
                        val m = tileSums[k].toFloat() / tileCnts[k].toFloat()
                        if (m > maxTileDiff) maxTileDiff = m
                        if (m >= 1.8f && tileHotPx[k] >= 2) {
                            changedTileMask = changedTileMask or (1L shl k)
                        }
                        val r = k / cols
                        if (m > rowMax[r]) rowMax[r] = m
                    }
                }
                val changedTileCount = java.lang.Long.bitCount(changedTileMask)
                meanDiff = if (totalSamples > 0) totalDiff.toFloat() / totalSamples.toFloat() else 0f
                changed = (changedTileMask != 0L && totalHotPx >= 3) || (maxTileDiff >= 1.8f && totalHotPx >= 5)

                // Suppress recurring tiny cursor/spinner toggles in tiles that already scanned with translated == 0
                if (changed && noOpTileMask != 0L) {
                    val outsideNoOp = (changedTileMask and noOpTileMask.inv()) != 0L
                    if (!outsideNoOp && changedTileCount <= 2 && totalHotPx <= 16 && maxTileDiff < 12.0f) {
                        changed = false
                    } else if (outsideNoOp || totalHotPx > 20 || maxTileDiff >= 12.0f) {
                        noOpTileMask = 0L
                    }
                }

                // Compute localized roi_y band when 1.8 <= maxTileDiff < 18.0 (pipeline.py:548-558)
                if (changed && blocks.isNotEmpty() && maxTileDiff >= 1.8f && maxTileDiff < 18.0f) {
                    val changedRows = (0 until rows).filter { rowMax[it] >= 1.6f }
                    if (changedRows.isNotEmpty()) {
                        val r0 = changedRows.min()
                        val r1 = changedRows.max()
                        if ((r1 - r0 + 1) <= 5) {
                            roiTopY = max(0f, (r0 - 1) * (fh / rows.toFloat()))
                            roiBotY = min(fh, (r1 + 2) * (fh / rows.toFloat()))
                        }
                    }
                }

                if (changed && blocks.isNotEmpty()) {
                    val shift = estimateSmoothScroll(prev, currGray, covered, tw, th)
                    if (shift != null) {
                        val dxScr = shift.first * scaleX
                        val dyScr = shift.second * scaleY
                        if (abs(dxScr) >= 1.2f || abs(dyScr) >= 1.2f) {
                            scrollMoved = true
                            noOpTileMask = 0L
                            roiTopY = 0f
                            roiBotY = 0f
                            val survivors = ArrayList<TrackedBlock>(blocks.size)
                            for (blk in blocks) {
                                blk.bounds.offset(dxScr, dyScr)
                                for (s in blk.slots) s.rect.offset(dxScr, dyScr)
                                val visible = blk.bounds.bottom > 10f && blk.bounds.top < fh - 10f &&
                                    blk.bounds.right > 10f && blk.bounds.left < fw - 10f
                                if (visible) survivors.add(blk)
                            }
                            blocks.clear()
                            blocks.addAll(survivors)
                        }
                    }
                }
            } else {
                changed = true
            }

            prevGray = currGray
            prevGrayW = tw
            prevGrayH = th
            return StepResult(
                maxTileDiff = maxTileDiff,
                meanDiff = meanDiff,
                changed = changed,
                scrollMoved = scrollMoved,
                roiTopY = roiTopY,
                roiBotY = roiBotY,
                changedTileMask = changedTileMask,
                blocks = snapshot()
            )
        }
    }

    /**
     * Mechanical port of PC tracker.py reconcile_ocr_and_plan + apply_ocr_updates.
     * Returns (reusedCount, translatedCount).
     */
    fun reconcileOcrBatch(
        cleanBitmap: Bitmap,
        clusters: List<TextCluster>,
        roiTopY: Float = 0f,
        roiBotY: Float = 0f,
        pruneUnmatched: Boolean = true,
        isEpochCurrent: () -> Boolean,
        batchSlotBuilder: (List<TextCluster>) -> List<List<RenderedLineSlot>>
    ): Pair<Int, Int> {
        val hasRoi = roiBotY > roiTopY + 10f
        val activeClusters = if (hasRoi) {
            clusters.filter { it.bounds.bottom >= roiTopY - 24f && it.bounds.top <= roiBotY + 24f }
        } else {
            clusters
        }

        val cw = 240
        val ch = max(120, (cleanBitmap.height * cw) / max(1, cleanBitmap.width))
        val cleanGray = bitmapToGray(cleanBitmap, cw, ch)
        val scaleX = cleanBitmap.width.toFloat() / cw.toFloat()
        val scaleY = cleanBitmap.height.toFloat() / ch.toFloat()

        val matchedOldIndices = HashSet<Int>()
        val replaceIds = HashSet<Int>()
        val keptUpdated = ArrayList<TrackedBlock>(clusters.size)
        val pendingClusters = ArrayList<TextCluster>()
        val pendingReplaceId = ArrayList<Int?>()

        synchronized(lock) {
            if (!isEpochCurrent()) return 0 to 0

            for (c in activeClusters) {
                val matchIdx = findMatchingBlockIdx(c, matchedOldIndices)
                if (matchIdx == null) {
                    pendingClusters.add(c)
                    pendingReplaceId.add(null)
                    continue
                }

                matchedOldIndices.add(matchIdx)
                val ex = blocks[matchIdx]
                ex.missedOcrScans = 0
                val sim = textSim(ex.signature, c.signature)
                val exSig = ex.signature
                val prSig = c.signature

                val prefixLen = min(10, exSig.length)
                val isStrictTypewriterGrowth = exSig.length >= 3 &&
                    prSig.length >= exSig.length + 2 &&
                    prSig.take(prefixLen) == exSig.take(prefixLen)

                val exArea = max(1f, ex.bounds.width() * ex.bounds.height())
                val prArea = max(1f, c.bounds.width() * c.bounds.height())

                // Exact expanded_sign criteria from tracker.py:1304-1319 (+ smooth short typewriter completion)
                val expandedSign = c.lines.size > ex.lineCount ||
                    prSig.length >= exSig.length + 4 ||
                    isStrictTypewriterGrowth ||
                    (
                        c.lines.size <= 2 &&
                            (prSig.lastOrNull() in setOf('.', '!', '?')) &&
                            (exSig.lastOrNull() !in setOf('.', '!', '?')) &&
                            sim < 0.94f
                        ) ||
                    (c.lines.size >= 2 && prArea > exArea * 1.45f && sim < 0.92f)

                val dirtyExisting = blockNeedsRepair(ex)
                if (!dirtyExisting && sim >= 0.80f && !expandedSign && ex.slots.size == c.lines.size) {
                    val exNcc = thumbNcc(ex, cleanGray, cw, ch, scaleX, scaleY)
                    val iou = rectIoU(ex.bounds, c.bounds)
                    val centerShift = rectCenterDist(ex.bounds, c.bounds)
                    val diag = max(rectDiag(ex.bounds), rectDiag(c.bounds))

                    val targetBounds: RectF
                    val targetSlots: List<RenderedLineSlot>
                    if (exNcc >= 0.62f && iou > 0.45f && centerShift < max(16f, diag * 0.05f)) {
                        targetBounds = RectF(ex.bounds)
                        targetSlots = ex.slots.map { it.copy(rect = RectF(it.rect)) }
                    } else if (iou <= 0.45f || centerShift >= max(16f, diag * 0.05f)) {
                        targetBounds = RectF(c.bounds)
                        targetSlots = ex.slots.mapIndexed { k, s ->
                            val ln = c.lines[k]
                            s.copy(
                                rect = RectF(ln.left - 3f, ln.top - 1f, ln.right + 3f, ln.bottom + 1f),
                                angleDeg = ln.angleDeg
                            )
                        }
                    } else {
                        targetBounds = RectF(ex.bounds)
                        targetSlots = ex.slots.map { it.copy(rect = RectF(it.rect)) }
                    }

                    val th = ex.refThumb ?: extractThumb(cleanGray, cw, ch, scaleX, scaleY, targetBounds)
                    keptUpdated.add(
                        ex.copy(
                            bounds = targetBounds,
                            slots = targetSlots,
                            refThumb = th,
                            thumbW = if (th != null) THUMB_W else ex.thumbW,
                            thumbH = if (th != null) THUMB_H else ex.thumbH,
                            missedOcrScans = 0
                        )
                    )
                } else {
                    replaceIds.add(ex.id)
                    pendingClusters.add(c)
                    pendingReplaceId.add(ex.id)
                }
            }
        }

        val builtSlots = if (pendingClusters.isNotEmpty() && isEpochCurrent()) {
            batchSlotBuilder(pendingClusters)
        } else {
            emptyList()
        }

        if (!isEpochCurrent()) return keptUpdated.size to pendingClusters.size

        synchronized(lock) {
            if (!isEpochCurrent()) return keptUpdated.size to pendingClusters.size

            val resultList = ArrayList<TrackedBlock>(keptUpdated.size + pendingClusters.size + 4)

            // 1. Preserve blocks outside ROI + ZNCC/missed_ocr survivors from unmatched old blocks (tracker.py:1390-1418)
            for (i in blocks.indices) {
                val ex = blocks[i]
                if (i in matchedOldIndices || ex.id in replaceIds) continue
                if (!pruneUnmatched) {
                    resultList.add(ex)
                    continue
                }
                if (hasRoi) {
                    if (ex.bounds.bottom < roiTopY - 24f || ex.bounds.top > roiBotY + 24f) {
                        resultList.add(ex)
                        continue
                    }
                }
                val overlappedByPending = pendingClusters.any { pc ->
                    rectIoU(ex.bounds, pc.bounds) > 0.22f || rectContainment(ex.bounds, pc.bounds) >= 0.45f
                }
                if (overlappedByPending) continue

                val ncc = thumbNcc(ex, cleanGray, cw, ch, scaleX, scaleY)
                if (ncc >= 0.58f) {
                    ex.missedOcrScans = 0
                    resultList.add(ex)
                } else if (ncc >= 0.35f) {
                    ex.missedOcrScans += 1
                    if (ex.missedOcrScans < 2) {
                        resultList.add(ex)
                    }
                }
            }

            // 2. Add reused matched blocks
            resultList.addAll(keptUpdated)

            // 3. Apply newly translated updates and absorb overlapping fragments (tracker.py:1450-1495)
            for (k in pendingClusters.indices) {
                val c = pendingClusters[k]
                val repId = pendingReplaceId[k]
                val slots = builtSlots.getOrElse(k) { emptyList() }
                if (slots.isEmpty()) {
                    if (repId != null) {
                        resultList.removeAll { it.id == repId }
                    }
                    continue
                }

                val th = extractThumb(cleanGray, cw, ch, scaleX, scaleY, c.bounds)
                val newId = repId ?: run {
                    val dup = resultList.firstOrNull { rectIoU(it.bounds, c.bounds) > 0.35f }
                    dup?.id ?: nextId++
                }
                val newBlock = TrackedBlock(
                    id = newId,
                    signature = c.signature,
                    lineCount = c.lines.size,
                    bounds = RectF(c.bounds),
                    slots = slots,
                    refThumb = th,
                    thumbW = if (th != null) THUMB_W else 0,
                    thumbH = if (th != null) THUMB_H else 0
                )

                val newArea = max(1f, newBlock.bounds.width() * newBlock.bounds.height())
                resultList.removeAll { ex ->
                    if (ex.id == newBlock.id) {
                        true
                    } else {
                        val exArea = max(1f, ex.bounds.width() * ex.bounds.height())
                        rectIoU(ex.bounds, newBlock.bounds) >= 0.30f ||
                            (
                                newArea >= exArea * 0.85f &&
                                    rectContainment(ex.bounds, newBlock.bounds) >= 0.48f &&
                                    sharesText(ex.signature, newBlock.signature)
                                )
                    }
                }
                resultList.add(newBlock)
            }

            if (resultList.size > 48) {
                resultList.sortByDescending { it.bounds.width() * it.bounds.height() }
                blocks.clear()
                blocks.addAll(resultList.subList(0, 48))
            } else {
                blocks.clear()
                blocks.addAll(resultList)
            }
        }
        return keptUpdated.size to pendingClusters.size
    }

    private fun findMatchingBlockIdx(probe: TextCluster, excluded: Set<Int>): Int? {
        val probeDiag = rectDiag(probe.bounds)
        var bestIdx: Int? = null
        var bestScore = 0f
        for (idx in blocks.indices) {
            if (idx in excluded) continue
            val ex = blocks[idx]
            val iou = rectIoU(ex.bounds, probe.bounds)
            val contain = rectContainment(ex.bounds, probe.bounds)
            val sim = textSim(ex.signature, probe.signature)
            val dist = rectCenterDist(ex.bounds, probe.bounds)
            val maxD = max(probeDiag, rectDiag(ex.bounds))

            val tlDx = abs(ex.bounds.left - probe.bounds.left)
            val tlDy = abs(ex.bounds.top - probe.bounds.top)
            val prefixLen = min(8, min(ex.signature.length, probe.signature.length))
            val samePrefix = prefixLen >= 4 && probe.signature.take(prefixLen) == ex.signature.take(prefixLen)
            val xOv = max(0f, min(ex.bounds.right, probe.bounds.right) - max(ex.bounds.left, probe.bounds.left))
            val maxLineH = max(ex.bounds.height(), probe.bounds.height())
            val isTypewriterMatch = (tlDx <= 44f && tlDy <= 34f &&
                (contain >= 0.45f || (prefixLen >= 2 && probe.signature.take(prefixLen) == ex.signature.take(prefixLen)))) ||
                (samePrefix && xOv >= 0.35f * min(ex.bounds.width(), probe.bounds.width()) &&
                    abs(ex.bounds.centerY() - probe.bounds.centerY()) <= maxLineH * 1.35f)

            if (iou > 0.25f || contain >= 0.52f || isTypewriterMatch || (sim >= 0.75f && dist < maxD * 0.90f)) {
                val score = max(iou, contain * 0.85f) * 1.5f + sim + (if (isTypewriterMatch) 0.6f else 0f)
                if (score > bestScore) {
                    bestScore = score
                    bestIdx = idx
                }
            }
        }
        return bestIdx
    }

    private fun estimateSmoothScroll(
        prev: ByteArray,
        curr: ByteArray,
        covered: BooleanArray,
        tw: Int,
        th: Int
    ): Pair<Float, Float>? {
        fun sadAt(dx: Int, dy: Int): Long {
            var sad = 0L
            var samples = 0
            for (y in 20 until th - 20 step 4) {
                val ny = y + dy
                if (ny !in 0 until th) continue
                val rowP = y * tw
                val rowC = ny * tw
                for (x in 12 until tw - 12 step 4) {
                    if (covered[rowP + x]) continue
                    val nx = x + dx
                    if (nx !in 0 until tw) continue
                    val p = prev[rowP + x].toInt() and 0xFF
                    val c = curr[rowC + nx].toInt() and 0xFF
                    sad += abs(p - c)
                    samples++
                }
            }
            return if (samples < 25) Long.MAX_VALUE else (sad * 100L) / samples
        }

        val zeroSad = sadAt(0, 0)
        if (zeroSad == Long.MAX_VALUE) return null

        var bestDx = 0
        var bestDy = 0
        var bestSad = zeroSad
        for (dy in -21..21 step 3) {
            for (dx in -15..15 step 3) {
                val s = sadAt(dx, dy)
                if (s < bestSad) {
                    bestSad = s
                    bestDx = dx
                    bestDy = dy
                }
            }
        }

        val cDx = bestDx
        val cDy = bestDy
        for (dy in (cDy - 2)..(cDy + 2)) {
            for (dx in (cDx - 2)..(cDx + 2)) {
                val s = sadAt(dx, dy)
                if (s < bestSad) {
                    bestSad = s
                    bestDx = dx
                    bestDy = dy
                }
            }
        }

        if (zeroSad <= bestSad + 220L || bestSad * 100L > zeroSad * 86L) return null

        fun refine(base: Int, sMinus: Long, sCenter: Long, sPlus: Long): Float {
            if (sMinus == Long.MAX_VALUE || sPlus == Long.MAX_VALUE) return base.toFloat()
            val denom = 2.0 * (sMinus - 2.0 * sCenter + sPlus)
            if (abs(denom) < 1e-3) return base.toFloat()
            val delta = ((sMinus - sPlus) / denom).toFloat().coerceIn(-0.5f, 0.5f)
            return base + delta
        }

        val fx = refine(bestDx, sadAt(bestDx - 1, bestDy), bestSad, sadAt(bestDx + 1, bestDy))
        val fy = refine(bestDy, sadAt(bestDx, bestDy - 1), bestSad, sadAt(bestDx, bestDy + 1))
        return Pair(fx, fy)
    }

    private fun rectIoU(a: RectF, b: RectF): Float {
        val il = max(a.left, b.left)
        val it = max(a.top, b.top)
        val ir = min(a.right, b.right)
        val ib = min(a.bottom, b.bottom)
        if (ir <= il || ib <= it) return 0f
        val inter = (ir - il) * (ib - it)
        val areaA = max(1f, a.width() * a.height())
        val areaB = max(1f, b.width() * b.height())
        return inter / max(1f, areaA + areaB - inter)
    }

    private fun rectContainment(inner: RectF, outer: RectF): Float {
        val il = max(inner.left, outer.left)
        val it = max(inner.top, outer.top)
        val ir = min(inner.right, outer.right)
        val ib = min(inner.bottom, outer.bottom)
        if (ir <= il || ib <= it) return 0f
        val inter = (ir - il) * (ib - it)
        return inter / max(1f, inner.width() * inner.height())
    }

    private fun rectCenterDist(a: RectF, b: RectF): Float {
        val dx = a.centerX() - b.centerX()
        val dy = a.centerY() - b.centerY()
        return sqrt(dx * dx + dy * dy)
    }

    private fun rectDiag(r: RectF): Float = max(1f, sqrt(r.width() * r.width() + r.height() * r.height()))

    private fun sharesText(smallSig: String, bigSig: String): Boolean {
        if (smallSig.isEmpty() || bigSig.isEmpty()) return false
        if (smallSig in bigSig) return true
        val sw = smallSig.split(" ").filter { it.isNotEmpty() }.toSet()
        val bw = bigSig.split(" ").filter { it.isNotEmpty() }.toSet()
        if (sw.isEmpty() || bw.isEmpty()) return false
        return (sw.intersect(bw).size.toFloat() / sw.size.toFloat()) >= 0.45f
    }

    private fun textSim(a: String, b: String): Float {
        if (a == b) return 1f
        if (a.isEmpty() || b.isEmpty()) return 0f
        val wa = a.split(" ").filter { it.isNotEmpty() }.toSet()
        val wb = b.split(" ").filter { it.isNotEmpty() }.toSet()
        val wordDice = if (wa.isNotEmpty() && wb.isNotEmpty()) {
            (2f * wa.intersect(wb).size.toFloat()) / (wa.size + wb.size).toFloat()
        } else 0f
        val charSim = charSimilarity(a, b)
        return max(wordDice, charSim)
    }

    private fun charSimilarity(a: String, b: String): Float {
        val la = a.length
        val lb = b.length
        val maxLen = max(la, lb)
        if (maxLen == 0) return 1f
        if (la > 180 || lb > 180) {
            val common = min(la, lb).let { n -> (0 until n).count { a[it] == b[it] } }
            return common.toFloat() / maxLen.toFloat()
        }
        var prev = IntArray(lb + 1) { it }
        var cur = IntArray(lb + 1)
        for (i in 1..la) {
            cur[0] = i
            val ca = a[i - 1]
            for (j in 1..lb) {
                val cost = if (ca == b[j - 1]) 0 else 1
                cur[j] = min(min(cur[j - 1] + 1, prev[j] + 1), prev[j - 1] + cost)
            }
            val tmp = prev
            prev = cur
            cur = tmp
        }
        return (maxLen - prev[lb]).toFloat() / maxLen.toFloat()
    }

    private fun extractThumb(
        gray: ByteArray,
        gw: Int,
        gh: Int,
        scaleX: Float,
        scaleY: Float,
        bounds: RectF
    ): FloatArray? {
        val x0 = (bounds.left / scaleX).coerceIn(0f, (gw - 2).toFloat())
        val y0 = (bounds.top / scaleY).coerceIn(0f, (gh - 2).toFloat())
        val x1 = (bounds.right / scaleX).coerceIn(x0 + 1f, (gw - 1).toFloat())
        val y1 = (bounds.bottom / scaleY).coerceIn(y0 + 1f, (gh - 1).toFloat())
        val w = x1 - x0
        val h = y1 - y0
        if (w < 2f || h < 1.5f) return null

        val out = FloatArray(THUMB_W * THUMB_H)
        var sum = 0.0
        for (ty in 0 until THUMB_H) {
            val fy = ((y0 + (ty + 0.5f) * h / THUMB_H).toInt()).coerceIn(0, gh - 1)
            val rowOff = fy * gw
            for (tx in 0 until THUMB_W) {
                val fx = ((x0 + (tx + 0.5f) * w / THUMB_W).toInt()).coerceIn(0, gw - 1)
                val v = (gray[rowOff + fx].toInt() and 0xFF).toFloat()
                out[ty * THUMB_W + tx] = v
                sum += v
            }
        }
        val mean = (sum / out.size).toFloat()
        var normSq = 0f
        for (i in out.indices) {
            val d = out[i] - mean
            out[i] = d
            normSq += d * d
        }
        if (normSq < 1e-3f) return null
        val invNorm = 1f / sqrt(normSq)
        for (i in out.indices) out[i] *= invNorm
        return out
    }

    private fun blockNeedsRepair(ex: TrackedBlock): Boolean {
        if (ex.slots.isEmpty()) return true
        for (slot in ex.slots) {
            val tr = slot.translatedText.trim()
            if (tr.isEmpty()) return true
            for (tok in tr.split(Regex("\\s+"))) {
                var hasCyr = false
                var hasLat = false
                for (ch in tok) {
                    if (ch in '\u0400'..'\u04FF') hasCyr = true
                    else if (ch in 'A'..'Z' || ch in 'a'..'z') hasLat = true
                }
                if (hasCyr && hasLat) return true
            }
            var cyr = 0
            var lat = 0
            for (ch in tr) {
                if (ch in '\u0400'..'\u04FF') cyr++
                else if (ch in 'A'..'Z' || ch in 'a'..'z') lat++
            }
            val letters = cyr + lat
            if (letters > 0 && (cyr.toFloat() / letters.toFloat()) < 0.35f) return true
        }
        return false
    }

    private fun thumbNcc(
        block: TrackedBlock,
        cleanGray: ByteArray,
        gw: Int,
        gh: Int,
        scaleX: Float,
        scaleY: Float
    ): Float {
        val ref = block.refThumb ?: return 0f
        val cur = extractThumb(cleanGray, gw, gh, scaleX, scaleY, block.bounds) ?: return 0f
        if (cur.size != ref.size) return 0f
        var dot = 0f
        for (i in ref.indices) dot += ref[i] * cur[i]
        return dot
    }

    companion object {
        private const val THUMB_W = 24
        private const val THUMB_H = 12
    }
}
