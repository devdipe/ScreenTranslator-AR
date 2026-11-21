package com.antigravity.screentranslator.service

import android.app.Activity
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.res.Configuration
import android.graphics.Bitmap
import android.graphics.PixelFormat
import android.graphics.RectF
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.Image
import android.media.ImageReader
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.IBinder
import android.os.Looper
import android.util.DisplayMetrics
import android.view.Choreographer
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import androidx.core.app.NotificationCompat
import com.antigravity.screentranslator.MainActivity
import com.antigravity.screentranslator.net.GoogleTranslateClient
import com.antigravity.screentranslator.ocr.OcrProcessor
import com.antigravity.screentranslator.overlay.FloatingControlView
import com.antigravity.screentranslator.overlay.TranslationOverlayView
import com.antigravity.screentranslator.track.MotionTracker
import com.antigravity.screentranslator.util.AppLogger
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

class TranslatorOverlayService : Service() {

    private lateinit var windowManager: WindowManager
    private var overlayView: TranslationOverlayView? = null
    private var floatingControls: FloatingControlView? = null
    private var controlParams: WindowManager.LayoutParams? = null

    private var mediaProjection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null
    private var captureWidth = 1080
    private var captureHeight = 1920
    private var captureDensity = 320

    private var captureThread: HandlerThread? = null
    private var captureHandler: Handler? = null
    private var imageThread: HandlerThread? = null
    private var imageHandler: Handler? = null
    private val mainHandler = Handler(Looper.getMainLooper())
    private val ocrExecutor = Executors.newSingleThreadExecutor()

    private lateinit var translator: GoogleTranslateClient
    private lateinit var ocrProcessor: OcrProcessor
    private val tracker = MotionTracker()

    @Volatile private var running = false
    @Volatile private var paused = false
    @Volatile private var staticMode = false
    @Volatile private var ocrIntervalMs = 280L
    @Volatile private var lastOcrStartMs = 0L
    @Volatile private var lastOcrEndMs = 0L
    @Volatile private var lastOcrDurMs = 0L
    @Volatile private var lastFullVerifyMs = 0L
    @Volatile private var pendingScan = true
    @Volatile private var pendingRoiTopY = 0f
    @Volatile private var pendingRoiBotY = 0f
    @Volatile private var pendingMaxTileDiff = 0f
    @Volatile private var pendingChangedMask = 0L
    @Volatile private var cachedControlRect: RectF? = null
    @Volatile private var cachedOverlayY: Int = 0
    private val ocrBusy = AtomicBoolean(false)
    private val forceScan = AtomicBoolean(false)
    private val scanEpoch = AtomicLong(0L)
    @Volatile private var suppressCheckUntilMs = 0L
    @Volatile private var rescanAfterBusy = false
    @Volatile private var blankReadyForCapture = false
    @Volatile private var blankWaitLatch: CountDownLatch? = null
    @Volatile private var blankWaitResult: Bitmap? = null
    private val captureLock = Any()

    // Retained latest captured screen bitmap so static screens never return null when ImageReader is idle
    private var lastCapturedBitmap: Bitmap? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        AppLogger.init(this)
        windowManager = getSystemService(Context.WINDOW_SERVICE) as WindowManager
        translator = GoogleTranslateClient(File(filesDir, "translation_cache.json"))
        ocrProcessor = OcrProcessor(translator)

        captureThread = HandlerThread("CaptureThread").apply { start() }
        captureHandler = Handler(captureThread!!.looper)
        imageThread = HandlerThread("ImageListenerThread").apply { start() }
        imageHandler = Handler(imageThread!!.looper)
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) {
            stopSelf()
            return START_NOT_STICKY
        }

        val src = intent?.getStringExtra(EXTRA_SOURCE_LANG) ?: "auto"
        val dst = intent?.getStringExtra(EXTRA_TARGET_LANG) ?: "ru"
        staticMode = intent?.getBooleanExtra(EXTRA_STATIC_MODE, false) ?: false
        ocrIntervalMs = (intent?.getLongExtra(EXTRA_INTERVAL_MS, 260L) ?: 260L).coerceIn(150L, 1200L)
        translator.sourceLang = src
        translator.targetLang = dst

        startForegroundNotification()

        val resultCode = intent?.getIntExtra(EXTRA_RESULT_CODE, Activity.RESULT_CANCELED)
            ?: Activity.RESULT_CANCELED
        val dataIntent: Intent? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            intent?.getParcelableExtra(EXTRA_RESULT_DATA, Intent::class.java)
        } else {
            @Suppress("DEPRECATION")
            intent?.getParcelableExtra(EXTRA_RESULT_DATA)
        }

        if (mediaProjection == null && resultCode == Activity.RESULT_OK && dataIntent != null) {
            val mpm = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
            mediaProjection = mpm.getMediaProjection(resultCode, dataIntent)?.apply {
                registerCallback(object : MediaProjection.Callback() {
                    override fun onStop() {
                        stopSelf()
                    }
                }, mainHandler)
            }
            setupOverlayWindows()
            synchronized(captureLock) {
                setupOrResizeVirtualDisplay()
            }
            pendingScan = true
            forceScan.set(true)
            AppLogger.event(
                "SERVICE_START",
                mapOf(
                    "src" to src,
                    "dst" to dst,
                    "static" to staticMode,
                    "w" to captureWidth,
                    "h" to captureHeight,
                    "density" to captureDensity
                ),
                flushNow = true
            )
            startWorkerLoop()
        }

        return START_NOT_STICKY
    }

    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        if (mediaProjection != null && running) {
            captureHandler?.post {
                if (!running) return@post
                synchronized(captureLock) {
                    if (!running) return@synchronized
                    scanEpoch.incrementAndGet()
                    tracker.clear()
                    lastCapturedBitmap?.recycle()
                    lastCapturedBitmap = null
                    setupOrResizeVirtualDisplay()
                    pendingScan = true
                    pendingRoiTopY = 0f
                    pendingRoiBotY = 0f
                    pendingMaxTileDiff = 0f
                    pendingChangedMask = 0L
                    lastOcrStartMs = 0L
                    lastOcrEndMs = 0L
                    forceScan.set(true)
                }
                mainHandler.post {
                    overlayView?.updateBlocks(emptyList(), paused)
                    refreshControlRectOnMain()
                }
                AppLogger.event(
                    "ROTATION_RESIZE",
                    mapOf("w" to captureWidth, "h" to captureHeight, "density" to captureDensity)
                )
            }
        }
    }

    private fun startForegroundNotification() {
        val channelId = "ar_screen_translator_channel"
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val ch = NotificationChannel(
                channelId,
                "AR Переводчик экрана",
                NotificationManager.IMPORTANCE_LOW
            )
            nm.createNotificationChannel(ch)
        }

        val openIntent = PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE
        )
        val stopIntent = PendingIntent.getService(
            this,
            1,
            Intent(this, TranslatorOverlayService::class.java).apply { action = ACTION_STOP },
            PendingIntent.FLAG_IMMUTABLE
        )

        val notif: Notification = NotificationCompat.Builder(this, channelId)
            .setContentTitle("ScreenTranslator AR работает поверх окон")
            .setContentText("Нажмите, чтобы открыть настройки или остановить")
            .setSmallIcon(android.R.drawable.ic_menu_search)
            .setContentIntent(openIntent)
            .addAction(android.R.drawable.ic_menu_close_clear_cancel, "Стоп", stopIntent)
            .setOngoing(true)
            .build()

        startForeground(101, notif)
    }

    private fun refreshControlRectOnMain() {
        mainHandler.post {
            overlayView?.let { ov ->
                val ovLoc = IntArray(2)
                ov.getLocationOnScreen(ovLoc)
                cachedOverlayY = ovLoc[1]
            }
            val v = floatingControls ?: return@post
            if (v.width > 0 && v.height > 0) {
                val loc = IntArray(2)
                v.getLocationOnScreen(loc)
                cachedControlRect = RectF(
                    loc[0].toFloat() - 14f,
                    loc[1].toFloat() - 14f,
                    (loc[0] + v.width).toFloat() + 14f,
                    (loc[1] + v.height).toFloat() + 14f
                )
            }
        }
    }

    private fun setupOverlayWindows() {
        if (overlayView == null) {
            overlayView = TranslationOverlayView(this)
            val ovParams = WindowManager.LayoutParams(
                WindowManager.LayoutParams.MATCH_PARENT,
                WindowManager.LayoutParams.MATCH_PARENT,
                WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
                WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                    WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
                    WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN or
                    WindowManager.LayoutParams.FLAG_LAYOUT_NO_LIMITS,
                PixelFormat.TRANSLUCENT
            ).apply {
                gravity = Gravity.TOP or Gravity.START
                alpha = 1.0f
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                    layoutInDisplayCutoutMode =
                        WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES
                }
            }
            windowManager.addView(overlayView, ovParams)
        }

        if (floatingControls == null) {
            val ctrl = FloatingControlView(
                this,
                onMove = { dx, dy ->
                    val cp = controlParams ?: return@FloatingControlView
                    cp.x += dx
                    cp.y += dy
                    floatingControls?.let { windowManager.updateViewLayout(it, cp) }
                    refreshControlRectOnMain()
                },
                onTogglePause = {
                    paused = !paused
                    scanEpoch.incrementAndGet()
                    overlayView?.updateBlocks(if (paused) emptyList() else tracker.snapshot(), paused)
                    if (!paused) forceScan.set(true)
                    updatePill()
                },
                onToggleMode = {
                    staticMode = !staticMode
                    scanEpoch.incrementAndGet()
                    tracker.clear()
                    overlayView?.updateBlocks(emptyList(), paused)
                    forceScan.set(true)
                    updatePill()
                },
                onForceScan = {
                    paused = false
                    forceScan.set(true)
                    updatePill()
                },
                onStopService = {
                    stopSelf()
                }
            )
            val cp = WindowManager.LayoutParams(
                WindowManager.LayoutParams.WRAP_CONTENT,
                WindowManager.LayoutParams.WRAP_CONTENT,
                WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
                WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                    WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
                PixelFormat.TRANSLUCENT
            ).apply {
                gravity = Gravity.TOP or Gravity.START
                x = 24
                y = 96
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                    layoutInDisplayCutoutMode =
                        WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES
                }
            }
            floatingControls = ctrl
            controlParams = cp
            windowManager.addView(ctrl, cp)
            ctrl.addOnLayoutChangeListener { _, _, _, _, _, _, _, _, _ -> refreshControlRectOnMain() }
            ctrl.post { refreshControlRectOnMain() }
            updatePill()
        }
    }

    private fun setupOrResizeVirtualDisplay() {
        if (!running || mediaProjection == null) return
        val dm = DisplayMetrics()
        @Suppress("DEPRECATION")
        windowManager.defaultDisplay.getRealMetrics(dm)
        captureWidth = dm.widthPixels.coerceAtLeast(320)
        captureHeight = dm.heightPixels.coerceAtLeast(320)
        captureDensity = dm.densityDpi.coerceAtLeast(160)

        val oldReader = imageReader
        val newReader = ImageReader.newInstance(captureWidth, captureHeight, PixelFormat.RGBA_8888, 3)
        newReader.setOnImageAvailableListener({ r -> onReaderImage(r) }, imageHandler)
        imageReader = newReader

        val existingVd = virtualDisplay
        if (existingVd == null) {
            // Android 14-16 requires calling createVirtualDisplay strictly ONCE per MediaProjection!
            virtualDisplay = mediaProjection?.createVirtualDisplay(
                "ScreenTranslatorAR",
                captureWidth,
                captureHeight,
                captureDensity,
                DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
                newReader.surface,
                null,
                captureHandler
            )
        } else {
            try {
                existingVd.resize(captureWidth, captureHeight, captureDensity)
                existingVd.surface = newReader.surface
            } catch (e: Exception) {
                AppLogger.event("VD_RESIZE_ERR", mapOf("err" to e.toString()), flushNow = true)
            }
        }
        oldReader?.setOnImageAvailableListener(null, null)
        oldReader?.close()
    }

    private fun startWorkerLoop() {
        running = true
        val tickRunnable = object : Runnable {
            override fun run() {
                if (!running) return
                synchronized(captureLock) {
                    processOneTick()
                }
                captureHandler?.postDelayed(this, if (staticMode) 80L else 33L)
            }
        }
        captureHandler?.postDelayed(tickRunnable, 200L)
    }

    private fun onReaderImage(reader: ImageReader) {
        val latch = blankWaitLatch ?: return
        if (latch.count <= 0L) return
        val img = try {
            reader.acquireLatestImage()
        } catch (_: Exception) {
            null
        } ?: return

        if (!blankReadyForCapture) {
            img.close()
            return
        }

        // Unblank View immediately on the exact VSYNC SurfaceFlinger pushed the clean frame (~8-16ms!)
        mainHandler.post { overlayView?.setCaptureBlank(false) }
        val bmp = imageToBitmap(img)
        if (bmp != null) {
            blankWaitResult = bmp
            latch.countDown()
        }
    }

    private fun pollLatestBitmap(): Bitmap? = pollLatestBitmapWithTs()?.first

    private fun pollLatestBitmapWithTs(): Pair<Bitmap, Long>? {
        val reader = imageReader ?: return null
        val img: Image? = try {
            reader.acquireLatestImage()
        } catch (_: Exception) {
            null
        }
        if (img == null) return null
        val ts = img.timestamp
        val fresh = imageToBitmap(img) ?: return null
        lastCapturedBitmap?.let { if (!it.isRecycled) it.recycle() }
        lastCapturedBitmap = fresh
        return fresh to ts
    }

    private fun processOneTick() {
        if (paused) return
        val now = System.currentTimeMillis()
        val ctrlRect = cachedControlRect

        // Always drain newest frame from VirtualDisplay
        val freshBmp = pollLatestBitmap()
        val snapNow = tracker.snapshot()
        val hasOverlayDrawn = snapNow.isNotEmpty() && overlayView != null

        if (freshBmp != null && !staticMode) {
            if (now < suppressCheckUntilMs) {
                // Absorb compositor transition frame from overlay blank/unblank into baseline
                tracker.updateBaselineOnly(freshBmp)
            } else {
                val step = tracker.stepFrame(freshBmp, ctrlRect)
                if (step.changed) {
                    pendingChangedMask = pendingChangedMask or step.changedTileMask
                    if (!pendingScan) {
                        pendingScan = true
                        pendingRoiTopY = step.roiTopY
                        pendingRoiBotY = step.roiBotY
                        pendingMaxTileDiff = step.maxTileDiff
                    } else {
                        pendingMaxTileDiff = maxOf(pendingMaxTileDiff, step.maxTileDiff)
                        if (pendingMaxTileDiff >= 18.0f || step.scrollMoved || step.roiBotY <= 0f || pendingRoiBotY <= 0f) {
                            pendingRoiTopY = 0f
                            pendingRoiBotY = 0f
                        } else {
                            pendingRoiTopY = minOf(pendingRoiTopY, step.roiTopY)
                            pendingRoiBotY = maxOf(pendingRoiBotY, step.roiBotY)
                        }
                    }
                }
                if ((step.changed || step.scrollMoved) && !ocrBusy.get()) {
                    mainHandler.post { overlayView?.updateBlocks(step.blocks, paused) }
                }
            }
        }

        val forced = forceScan.get()
        if (staticMode && !forced) {
            return
        }

        // Only blank when pixels actually changed or user forced a scan (never re-blink idle/completed text)
        val fullVerifyDue = hasOverlayDrawn &&
            pendingScan &&
            pendingMaxTileDiff >= 5.0f &&
            (now - lastFullVerifyMs) >= 4000L
        val minGapMs = when {
            forced -> 0L
            !hasOverlayDrawn || pendingMaxTileDiff >= 18.0f -> 120L
            else -> maxOf(ocrIntervalMs, 380L)
        }
        val dueByTime = (now - lastOcrEndMs) >= minGapMs
        val wantsCleanOcr = forced || (pendingScan && dueByTime)
        if (!wantsCleanOcr || ocrBusy.get()) {
            return
        }

        // Choose full-screen vs localized ROI band (pipeline.py:548-558)
        val useFullScan = forced ||
            fullVerifyDue ||
            !hasOverlayDrawn ||
            pendingMaxTileDiff >= 18.0f ||
            pendingRoiBotY <= pendingRoiTopY
        val scanRoiTopY = if (useFullScan) 0f else pendingRoiTopY
        val scanRoiBotY = if (useFullScan) 0f else pendingRoiBotY

        // Blank ONLY the band that changed so untouched blocks above and below never blink
        var blankFromY = 0f
        var blankToY = Float.MAX_VALUE
        if (!useFullScan && hasOverlayDrawn) {
            val candFrom = (scanRoiTopY - 24f).coerceAtLeast(0f)
            val candTo = (scanRoiBotY + 24f).coerceAtMost(captureHeight.toFloat())
            val hasOutside = snapNow.any { it.bounds.bottom < candFrom || it.bounds.top > candTo }
            val hasInside = snapNow.any { it.bounds.bottom >= candFrom && it.bounds.top <= candTo }
            if (hasOutside && hasInside) {
                blankFromY = candFrom
                blankToY = candTo
            }
        }

        var ocrSourceBmp: Bitmap? = null
        if (!hasOverlayDrawn) {
            val base = lastCapturedBitmap
            if (base != null && !base.isRecycled) {
                ocrSourceBmp = base.copy(Bitmap.Config.ARGB_8888, false)
            }
        } else {
            // Single-VSYNC event-driven capture synced strictly after onDraw renders the blank frame
            val latch = CountDownLatch(1)
            try {
                pollLatestBitmap()
                suppressCheckUntilMs = System.currentTimeMillis() + 280L
                blankWaitResult?.let { if (!it.isRecycled) it.recycle() }
                blankWaitResult = null
                blankReadyForCapture = false
                blankWaitLatch = latch

                val bfY = blankFromY
                val btY = blankToY
                val ov = overlayView
                ov?.onBlankDrawn = { blankReadyForCapture = true }
                mainHandler.post {
                    ov?.setCaptureBlankRange(bfY, btY)
                }
                latch.await(60, TimeUnit.MILLISECONDS)
                val delivered = blankWaitResult
                blankWaitResult = null
                blankWaitLatch = null
                if (delivered != null && !delivered.isRecycled) {
                    lastCapturedBitmap?.let { if (!it.isRecycled) it.recycle() }
                    lastCapturedBitmap = delivered.copy(Bitmap.Config.ARGB_8888, false)
                    ocrSourceBmp = delivered
                } else {
                    val fallback = pollLatestBitmap() ?: lastCapturedBitmap
                    if (fallback != null && !fallback.isRecycled) {
                        ocrSourceBmp = fallback.copy(Bitmap.Config.ARGB_8888, false)
                    } else {
                        AppLogger.event("CLEAN_CAPTURE_MISS", mapOf("hadOv" to true), flushNow = true)
                    }
                }
            } finally {
                overlayView?.onBlankDrawn = null
                blankWaitLatch = null
                blankReadyForCapture = false
                suppressCheckUntilMs = System.currentTimeMillis() + 240L
                mainHandler.post { overlayView?.setCaptureBlank(false) }
            }
        }

        if (ocrSourceBmp == null) {
            return
        }

        if (!ocrBusy.compareAndSet(false, true)) {
            ocrSourceBmp.recycle()
            return
        }
        val myEpoch = if (forced) scanEpoch.incrementAndGet() else scanEpoch.get()
        val maskForScan = pendingChangedMask
        forceScan.set(false)
        pendingScan = false
        pendingRoiTopY = 0f
        pendingRoiBotY = 0f
        pendingMaxTileDiff = 0f
        pendingChangedMask = 0L
        rescanAfterBusy = false
        lastOcrStartMs = now
        if (useFullScan) {
            lastFullVerifyMs = now
        }

        val excludeList = buildList {
            if (ctrlRect != null) add(ctrlRect)
            if (blankFromY > 0f) add(RectF(0f, 0f, captureWidth.toFloat(), blankFromY))
            if (blankToY < captureHeight.toFloat()) add(RectF(0f, blankToY, captureWidth.toFloat(), captureHeight.toFloat()))
        }
        ocrExecutor.execute {
            val t0 = System.currentTimeMillis()
            try {
                val tDet0 = System.currentTimeMillis()
                val lines = ocrProcessor.detectLines(ocrSourceBmp, excludeList)
                if (scanEpoch.get() != myEpoch) {
                    AppLogger.event("SCAN_DISCARDED", mapOf("stage" to "det", "det_ms" to (System.currentTimeMillis() - tDet0)))
                    return@execute
                }
                val clusters = ocrProcessor.clusterLines(lines, ocrSourceBmp)
                val tDetMs = System.currentTimeMillis() - tDet0

                val tTr0 = System.currentTimeMillis()
                val (reusedCount, trCount) = tracker.reconcileOcrBatch(
                    cleanBitmap = ocrSourceBmp,
                    clusters = clusters,
                    roiTopY = scanRoiTopY,
                    roiBotY = scanRoiBotY,
                    pruneUnmatched = true,
                    isEpochCurrent = { scanEpoch.get() == myEpoch }
                ) { needClusters ->
                    ocrProcessor.buildAllTranslatedSlots(ocrSourceBmp, needClusters)
                }
                val tTrMs = System.currentTimeMillis() - tTr0
                if (scanEpoch.get() != myEpoch) {
                    AppLogger.event(
                        "SCAN_DISCARDED",
                        mapOf("stage" to "tr", "det_ms" to tDetMs, "tr_ms" to tTrMs)
                    )
                    return@execute
                }
                tracker.notifyOcrResult(maskForScan, trCount)
                lastOcrDurMs = System.currentTimeMillis() - t0
                val snap = tracker.snapshot()
                val sampleArr = JSONArray()
                for (blk in snap.take(6)) {
                    val o = JSONObject()
                    o.put("sig", blk.signature.take(50))
                    o.put("y", "${blk.bounds.top.toInt()}..${blk.bounds.bottom.toInt()}")
                    o.put("tr", blk.slots.firstOrNull()?.translatedText?.take(50) ?: "")
                    sampleArr.put(o)
                }
                AppLogger.event(
                    "OCR_DONE",
                    mapOf(
                        "total_ms" to lastOcrDurMs,
                        "det_ms" to tDetMs,
                        "tr_ms" to tTrMs,
                        "lines" to lines.size,
                        "clusters" to clusters.size,
                        "reused" to reusedCount,
                        "translated" to trCount,
                        "tracked" to snap.size,
                        "roi_y" to "${scanRoiTopY.toInt()}..${scanRoiBotY.toInt()}",
                        "ov_y" to cachedOverlayY,
                        "static" to staticMode,
                        "samples" to sampleArr
                    )
                )
                suppressCheckUntilMs = System.currentTimeMillis() + 260L
                mainHandler.post {
                    if (scanEpoch.get() == myEpoch) {
                        overlayView?.updateBlocks(snap, paused)
                    }
                    updatePill()
                }
            } catch (exc: Exception) {
                AppLogger.event("OCR_ERROR", mapOf("err" to exc.toString()), flushNow = true)
            } finally {
                if (!ocrSourceBmp.isRecycled) ocrSourceBmp.recycle()
                lastOcrEndMs = System.currentTimeMillis()
                ocrBusy.set(false)
                if (rescanAfterBusy) {
                    rescanAfterBusy = false
                    pendingScan = true
                    lastOcrEndMs = 0L
                }
            }
        }
    }

    private fun grabLatestBitmapCopy(): Bitmap? = synchronized(captureLock) {
        if (!running) return null
        val fresh = pollLatestBitmap() ?: lastCapturedBitmap
        if (fresh != null && !fresh.isRecycled) fresh.copy(Bitmap.Config.ARGB_8888, false) else null
    }

    private fun imageToBitmap(image: Image): Bitmap? {
        return try {
            val plane = image.planes[0]
            val buffer = plane.buffer
            val pixelStride = plane.pixelStride
            val rowStride = plane.rowStride
            val rowPadding = rowStride - pixelStride * image.width
            val fullBmp = Bitmap.createBitmap(
                image.width + rowPadding / pixelStride,
                image.height,
                Bitmap.Config.ARGB_8888
            )
            fullBmp.copyPixelsFromBuffer(buffer)
            if (rowPadding > 0) {
                Bitmap.createBitmap(fullBmp, 0, 0, image.width, image.height).also {
                    fullBmp.recycle()
                }
            } else {
                fullBmp
            }
        } catch (_: Exception) {
            null
        } finally {
            image.close()
        }
    }

    private fun updatePill() {
        floatingControls?.updateState(staticMode, paused, lastOcrDurMs, tracker.snapshot().size)
    }

    override fun onDestroy() {
        running = false
        AppLogger.event("SERVICE_STOP", mapOf("tracked" to tracker.snapshot().size), flushNow = true)
        captureHandler?.removeCallbacksAndMessages(null)
        synchronized(captureLock) {
            try {
                val vd = virtualDisplay
                virtualDisplay = null
                vd?.release()
                imageReader?.close()
                imageReader = null
                mediaProjection?.stop()
                mediaProjection = null
            } catch (_: Exception) {
            }
            lastCapturedBitmap?.let { if (!it.isRecycled) it.recycle() }
            lastCapturedBitmap = null
        }
        try {
            translator.close()
            ocrProcessor.close()
        } catch (_: Exception) {
        }
        mainHandler.post {
            overlayView?.let { runCatching { windowManager.removeView(it) } }
            floatingControls?.let { runCatching { windowManager.removeView(it) } }
        }
        captureThread?.quitSafely()
        imageThread?.quitSafely()
        ocrExecutor.shutdownNow()
        super.onDestroy()
    }

    companion object {
        const val ACTION_STOP = "com.antigravity.screentranslator.STOP"
        const val EXTRA_RESULT_CODE = "result_code"
        const val EXTRA_RESULT_DATA = "result_data"
        const val EXTRA_SOURCE_LANG = "source_lang"
        const val EXTRA_TARGET_LANG = "target_lang"
        const val EXTRA_STATIC_MODE = "static_mode"
        const val EXTRA_INTERVAL_MS = "interval_ms"
    }
}
