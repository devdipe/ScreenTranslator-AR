package com.antigravity.screentranslator.overlay

import android.content.Context
import android.graphics.Color
import android.graphics.drawable.GradientDrawable
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.widget.LinearLayout
import android.widget.TextView
import kotlin.math.abs

class FloatingControlView(
    context: Context,
    private val onMove: (dx: Int, dy: Int) -> Unit,
    private val onTogglePause: () -> Unit,
    private val onToggleMode: () -> Unit,
    private val onForceScan: () -> Unit,
    private val onStopService: () -> Unit
) : LinearLayout(context) {

    private val modeBtn: TextView
    private val pauseBtn: TextView
    private val statusDot: TextView
    private var expanded = true
    private var controlsRow: LinearLayout

    init {
        orientation = HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        setPadding(18, 10, 18, 10)
        background = GradientDrawable().apply {
            setColor(Color.argb(220, 18, 22, 30))
            cornerRadius = 40f
            setStroke(2, Color.argb(140, 80, 230, 140))
        }

        statusDot = TextView(context).apply {
            text = "AR"
            setTextColor(Color.rgb(90, 240, 150))
            textSize = 13f
            setPadding(4, 4, 12, 4)
        }
        addView(statusDot)

        controlsRow = LinearLayout(context).apply {
            orientation = HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }

        modeBtn = makePillButton("Живой", Color.rgb(70, 185, 255)) { onToggleMode() }
        pauseBtn = makePillButton("Пауза", Color.rgb(245, 210, 105)) { onTogglePause() }
        val scanBtn = makePillButton("Скан", Color.rgb(130, 240, 165)) { onForceScan() }
        val stopBtn = makePillButton("X", Color.rgb(255, 110, 110)) { onStopService() }

        controlsRow.addView(modeBtn)
        controlsRow.addView(pauseBtn)
        controlsRow.addView(scanBtn)
        controlsRow.addView(stopBtn)
        addView(controlsRow)

        var downX = 0f
        var downY = 0f
        var lastX = 0f
        var lastY = 0f
        var moved = false

        statusDot.setOnTouchListener { _, ev ->
            when (ev.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    downX = ev.rawX
                    downY = ev.rawY
                    lastX = ev.rawX
                    lastY = ev.rawY
                    moved = false
                    true
                }
                MotionEvent.ACTION_MOVE -> {
                    val dx = (ev.rawX - lastX).toInt()
                    val dy = (ev.rawY - lastY).toInt()
                    if (abs(ev.rawX - downX) > 10f || abs(ev.rawY - downY) > 10f) moved = true
                    lastX = ev.rawX
                    lastY = ev.rawY
                    onMove(dx, dy)
                    true
                }
                MotionEvent.ACTION_UP -> {
                    if (!moved) {
                        expanded = !expanded
                        controlsRow.visibility = if (expanded) View.VISIBLE else View.GONE
                    }
                    true
                }
                else -> false
            }
        }
    }

    private fun makePillButton(label: String, color: Int, onClick: () -> Unit): TextView {
        return TextView(context).apply {
            text = label
            setTextColor(color)
            textSize = 12.5f
            setPadding(14, 6, 14, 6)
            setOnClickListener { onClick() }
        }
    }

    fun updateState(staticMode: Boolean, paused: Boolean, ocrMs: Long, signs: Int) {
        post {
            modeBtn.text = if (staticMode) "Статика" else "Живой"
            pauseBtn.text = if (paused) "Показ" else "Пауза"
            statusDot.text = if (paused) "ПАУЗА" else "AR ${signs} (${ocrMs}ms)"
        }
    }
}
