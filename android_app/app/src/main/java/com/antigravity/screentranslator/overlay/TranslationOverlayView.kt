package com.antigravity.screentranslator.overlay

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.RectF
import android.text.Layout
import android.text.StaticLayout
import android.text.TextPaint
import android.util.LruCache
import android.view.View
import com.antigravity.screentranslator.model.TrackedBlock
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

class TranslationOverlayView(context: Context) : View(context) {

    @Volatile
    private var blocks: List<TrackedBlock> = emptyList()

    @Volatile
    private var paused: Boolean = false

    @Volatile
    private var captureBlankFromY: Float = Float.MAX_VALUE

    @Volatile
    private var captureBlankToY: Float = Float.MAX_VALUE

    @Volatile
    var onBlankDrawn: (() -> Unit)? = null

    private val winLoc = IntArray(2)

    private data class FittedEntry(
        val textSize: Float,
        val mainLayout: StaticLayout,
        val strokeLayout: StaticLayout?
    )

    private val layoutCache = object : LruCache<String, FittedEntry>(96) {}

    private val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val textPaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
        isSubpixelText = true
    }
    private val strokePaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
        isSubpixelText = true
        style = Paint.Style.STROKE
        strokeWidth = 2.0f
    }

    fun setCaptureBlankRange(fromY: Float, toY: Float = Float.MAX_VALUE) {
        if (captureBlankFromY == fromY && captureBlankToY == toY) return
        captureBlankFromY = fromY
        captureBlankToY = toY
        invalidate()
    }

    fun setCaptureBlankFromY(fromY: Float) {
        setCaptureBlankRange(fromY, Float.MAX_VALUE)
    }

    fun setCaptureBlank(blank: Boolean) {
        setCaptureBlankRange(if (blank) 0f else Float.MAX_VALUE, Float.MAX_VALUE)
    }

    fun updateBlocks(newBlocks: List<TrackedBlock>, isPaused: Boolean) {
        if (paused == isPaused && isSameVisualState(blocks, newBlocks)) {
            return
        }
        blocks = newBlocks
        paused = isPaused
        postInvalidate()
    }

    private fun isSameVisualState(a: List<TrackedBlock>, b: List<TrackedBlock>): Boolean {
        if (a === b) return true
        if (a.size != b.size) return false
        for (i in a.indices) {
            val ba = a[i]
            val bb = b[i]
            if (ba.slots.size != bb.slots.size) return false
            for (k in ba.slots.indices) {
                val sa = ba.slots[k]
                val sb = bb.slots[k]
                if (sa.translatedText != sb.translatedText) return false
                if (abs(sa.rect.left - sb.rect.left) > 0.8f ||
                    abs(sa.rect.top - sb.rect.top) > 0.8f ||
                    abs(sa.rect.right - sb.rect.right) > 0.8f ||
                    abs(sa.rect.bottom - sb.rect.bottom) > 0.8f
                ) {
                    return false
                }
            }
        }
        return true
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val blankY = captureBlankFromY
        val blankToY = captureBlankToY
        val isBlankingNow = blankY <= 0f || blankToY < Float.MAX_VALUE * 0.5f || blankY < Float.MAX_VALUE * 0.5f
        if (paused || (blankY <= 0f && blankToY >= Float.MAX_VALUE * 0.5f)) {
            if (!paused && isBlankingNow) {
                onBlankDrawn?.invoke()
            }
            return
        }

        // Align physical MediaProjection capture coords (0,0) with overlay window coords
        getLocationOnScreen(winLoc)
        canvas.save()
        canvas.translate(-winLoc[0].toFloat(), -winLoc[1].toFloat())

        val snap = blocks
        for (blk in snap) {
            for (slot in blk.slots) {
                val r = slot.rect
                if (r.width() < 8f || r.height() < 8f) continue
                if (r.bottom >= blankY && r.top <= blankToY) continue

                canvas.save()
                if (abs(slot.angleDeg) > 1.2f) {
                    canvas.rotate(slot.angleDeg, r.centerX(), r.centerY())
                }

                // Pure opaque surrounding-color patch (matching PC renderer.py — zero green border)
                bgPaint.color = slot.bgColor
                bgPaint.alpha = 255
                val padX = 5f
                val padY = 2f
                val box = RectF(r.left - padX, r.top - padY, r.right + padX, r.bottom + padY)
                canvas.drawRoundRect(box, 5f, 5f, bgPaint)

                drawFittedText(
                    canvas,
                    slot.translatedText,
                    box,
                    slot.fgColor,
                    slot.strokeColor,
                    slot.leftAligned
                )
                canvas.restore()
            }
        }
        canvas.restore()
        if (isBlankingNow) {
            onBlankDrawn?.invoke()
        }
    }

    private fun drawFittedText(
        canvas: Canvas,
        text: String,
        box: RectF,
        fgColor: Int,
        strokeColor: Int,
        leftAligned: Boolean
    ) {
        val availW = max(16, (box.width() - 6f).toInt())
        val availH = max(10f, box.height() - 2f)
        val availHInt = availH.toInt()
        val align = if (leftAligned) Layout.Alignment.ALIGN_NORMAL else Layout.Alignment.ALIGN_CENTER
        val key = "$availW:$availHInt:$leftAligned:$text"
        var entry = layoutCache.get(key)
        if (entry == null) {
            // Exact port of PC renderer.py _fit_wrapped_text:
            // 1. Try single line from 85% down to 55% of box height
            val maxFont = max(7f, min(96f, box.height() * 0.85f))
            val singleFloor = max(6.5f, maxFont * 0.55f)
            var chosenSize = -1f
            var chosenLayout: StaticLayout? = null

            var sz = maxFont
            while (sz >= singleFloor) {
                textPaint.textSize = sz
                if (textPaint.measureText(text) <= availW) {
                    val l = StaticLayout.Builder
                        .obtain(text, 0, text.length, textPaint, max(availW, textPaint.measureText(text).toInt() + 2))
                        .setAlignment(align)
                        .setMaxLines(1)
                        .setIncludePad(false)
                        .build()
                    if (l.height <= availH * 1.08f) {
                        chosenLayout = l
                        chosenSize = sz
                        break
                    }
                }
                sz -= 1.0f
            }

            // 2. Wrap into multiple lines ONLY if box is tall & block-shaped (not a flat 1-line row)
            if (chosenLayout == null && box.height() >= 44f && (box.width() / max(1f, box.height())) < 4.5f) {
                var wsz = max(6.5f, maxFont * 0.58f)
                while (wsz >= 6.5f) {
                    textPaint.textSize = wsz
                    val l = StaticLayout.Builder
                        .obtain(text, 0, text.length, textPaint, availW)
                        .setAlignment(align)
                        .setIncludePad(false)
                        .build()
                    if (l.height <= availH * 0.96f) {
                        chosenLayout = l
                        chosenSize = wsz
                        break
                    }
                    wsz -= 1.0f
                }
            }

            // 3. Otherwise shrink single line smoothly down to 6.5px so adjacent rows never overlap
            if (chosenLayout == null) {
                sz = singleFloor - 0.5f
                while (sz >= 6.5f) {
                    textPaint.textSize = sz
                    if (textPaint.measureText(text) <= availW * 1.05f || sz <= 7.0f) {
                        chosenLayout = StaticLayout.Builder
                            .obtain(text, 0, text.length, textPaint, max(availW, textPaint.measureText(text).toInt() + 2))
                            .setAlignment(align)
                            .setMaxLines(1)
                            .setIncludePad(false)
                            .build()
                        chosenSize = sz
                        break
                    }
                    sz -= 0.8f
                }
            }

            val mainL = chosenLayout ?: return
            val strokeL = if (chosenSize >= 13f) {
                strokePaint.textSize = chosenSize
                StaticLayout.Builder
                    .obtain(text, 0, text.length, strokePaint, mainL.width)
                    .setAlignment(align)
                    .setMaxLines(mainL.lineCount)
                    .setIncludePad(false)
                    .build()
            } else {
                null
            }
            entry = FittedEntry(chosenSize, mainL, strokeL)
            layoutCache.put(key, entry)
        }

        val layout = entry.mainLayout
        val tx = if (leftAligned) box.left + 3f else box.left + 3f - (layout.width - availW) * 0.5f
        val ty = box.top + max(0f, (box.height() - layout.height) * 0.5f)
        canvas.save()
        canvas.translate(tx, ty)

        if (entry.strokeLayout != null) {
            strokePaint.textSize = entry.textSize
            strokePaint.color = strokeColor
            entry.strokeLayout.draw(canvas)
        }

        textPaint.textSize = entry.textSize
        textPaint.color = fgColor
        layout.draw(canvas)
        canvas.restore()
    }
}
