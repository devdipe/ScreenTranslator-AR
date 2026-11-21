package com.antigravity.screentranslator.model

import android.graphics.RectF

data class OcrLineBox(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float,
    val angleDeg: Float,
    val text: String
) {
    val width: Float get() = (right - left).coerceAtLeast(1f)
    val height: Float get() = (bottom - top).coerceAtLeast(1f)
    val cx: Float get() = 0.5f * (left + right)
    val cy: Float get() = 0.5f * (top + bottom)
    val rectF: RectF get() = RectF(left, top, right, bottom)
}

data class RenderedLineSlot(
    val rect: RectF,
    val angleDeg: Float,
    val translatedText: String,
    val bgColor: Int,
    val fgColor: Int,
    val strokeColor: Int,
    val leftAligned: Boolean = false
)

data class TrackedBlock(
    val id: Int,
    val signature: String,
    val lineCount: Int,
    var bounds: RectF,
    var slots: List<RenderedLineSlot>,
    var refThumb: FloatArray?,
    var thumbW: Int,
    var thumbH: Int,
    var missedOcrScans: Int = 0,
    var badAppearFrames: Int = 0,
    var lastSeenMs: Long = System.currentTimeMillis()
)
