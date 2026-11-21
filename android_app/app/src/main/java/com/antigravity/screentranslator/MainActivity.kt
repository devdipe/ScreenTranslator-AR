package com.antigravity.screentranslator

import android.Manifest
import android.app.Activity
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.drawable.GradientDrawable
import android.media.projection.MediaProjectionManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import android.view.Gravity
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.Spinner
import android.widget.Switch
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import com.antigravity.screentranslator.service.TranslatorOverlayService
import com.antigravity.screentranslator.util.AppLogger

class MainActivity : AppCompatActivity() {

    private lateinit var permStatusText: TextView
    private lateinit var logFolderText: TextView
    private lateinit var logFolderBtn: Button
    private lateinit var overlayPermBtn: Button
    private lateinit var startBtn: Button
    private lateinit var stopBtn: Button
    private lateinit var srcSpinner: Spinner
    private lateinit var dstSpinner: Spinner
    private lateinit var staticSwitch: Switch

    private val srcCodes = listOf("auto", "en", "ja", "ko", "zh-CN", "de", "fr", "es")
    private val srcNames = listOf(
        "Автоопределение (auto)",
        "Английский (en)",
        "Японский / Латиница (ja)",
        "Корейский / Латиница (ko)",
        "Китайский / Латиница (zh)",
        "Немецкий (de)",
        "Французский (fr)",
        "Испанский (es)"
    )

    private val dstCodes = listOf("ru", "uk", "en", "be")
    private val dstNames = listOf("Русский (ru)", "Украинский (uk)", "Английский (en)", "Белорусский (be)")

    private val screenCaptureLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult()
    ) { res ->
        if (res.resultCode == Activity.RESULT_OK && res.data != null) {
            val svcIntent = Intent(this, TranslatorOverlayService::class.java).apply {
                putExtra(TranslatorOverlayService.EXTRA_RESULT_CODE, res.resultCode)
                putExtra(TranslatorOverlayService.EXTRA_RESULT_DATA, res.data)
                putExtra(TranslatorOverlayService.EXTRA_SOURCE_LANG, srcCodes[srcSpinner.selectedItemPosition])
                putExtra(TranslatorOverlayService.EXTRA_TARGET_LANG, dstCodes[dstSpinner.selectedItemPosition])
                putExtra(TranslatorOverlayService.EXTRA_STATIC_MODE, staticSwitch.isChecked)
            }
            ContextCompat.startForegroundService(this, svcIntent)
            Toast.makeText(this, "Переводчик запущен поверх окон!", Toast.LENGTH_SHORT).show()
            moveTaskToBack(true)
        } else {
            Toast.makeText(this, "Нужно разрешение на захват экрана", Toast.LENGTH_SHORT).show()
        }
    }

    private val notifPermLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { _ ->
        requestProjection()
    }

    private val folderPickerLauncher = registerForActivityResult(
        ActivityResultContracts.OpenDocumentTree()
    ) { uri ->
        if (uri != null) {
            try {
                val flags = Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_GRANT_WRITE_URI_PERMISSION
                contentResolver.takePersistableUriPermission(uri, flags)
            } catch (_: Exception) {
            }
            AppLogger.saveTreeUri(this, uri)
            updateLogFolderLabel()
            Toast.makeText(this, "Папка логов выбрана (android_latest.txt)", Toast.LENGTH_SHORT).show()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        AppLogger.init(this)

        val root = ScrollView(this).apply {
            setBackgroundColor(Color.rgb(18, 20, 26))
        }
        val col = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(48, 64, 48, 64)
        }
        root.addView(col)

        col.addView(TextView(this).apply {
            text = "ScreenTranslator AR (Android)"
            textSize = 24f
            setTextColor(Color.rgb(120, 245, 165))
            setPadding(0, 0, 0, 12)
        })

        col.addView(TextView(this).apply {
            text = "Перевод текста поверх любых игр, видео и приложений (живой AR-трекинг или статика по кнопке)."
            textSize = 14f
            setTextColor(Color.rgb(190, 198, 212))
            setPadding(0, 0, 0, 28)
        })

        permStatusText = TextView(this).apply {
            textSize = 14f
            setPadding(24, 20, 24, 20)
            background = GradientDrawable().apply {
                setColor(Color.rgb(28, 32, 42))
                cornerRadius = 18f
            }
        }
        col.addView(permStatusText)

        overlayPermBtn = Button(this).apply {
            text = "1. Выдать разрешение «Поверх других окон»"
            setOnClickListener {
                val intent = Intent(
                    Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
                    Uri.parse("package:$packageName")
                )
                startActivity(intent)
            }
        }
        col.addView(overlayPermBtn, lpMarginTop(20))

        logFolderText = TextView(this).apply {
            textSize = 12.5f
            setTextColor(Color.rgb(160, 210, 255))
            setPadding(0, 22, 0, 8)
        }
        col.addView(logFolderText)

        logFolderBtn = Button(this).apply {
            text = "Выбрать папку логов (Syncthing)"
            setOnClickListener {
                folderPickerLauncher.launch(AppLogger.getSavedTreeUri(this@MainActivity))
            }
        }
        col.addView(logFolderBtn)

        col.addView(label("Исходный язык:"))
        srcSpinner = Spinner(this).apply {
            adapter = ArrayAdapter(this@MainActivity, android.R.layout.simple_spinner_dropdown_item, srcNames)
        }
        col.addView(srcSpinner)

        col.addView(label("Переводить на:"))
        dstSpinner = Spinner(this).apply {
            adapter = ArrayAdapter(this@MainActivity, android.R.layout.simple_spinner_dropdown_item, dstNames)
        }
        col.addView(dstSpinner)

        staticSwitch = Switch(this).apply {
            text = "Режим статики при запуске (иначе живой AR-трекинг)"
            setTextColor(Color.rgb(235, 238, 245))
            isChecked = false
            setPadding(0, 28, 0, 20)
        }
        col.addView(staticSwitch)

        startBtn = Button(this).apply {
            text = "2. Запустить переводчик поверх окон"
            setBackgroundColor(Color.rgb(46, 175, 108))
            setTextColor(Color.WHITE)
            gravity = Gravity.CENTER
            setOnClickListener { onStartClicked() }
        }
        col.addView(startBtn, lpMarginTop(24))

        stopBtn = Button(this).apply {
            text = "Остановить оверлей"
            setBackgroundColor(Color.rgb(185, 58, 58))
            setTextColor(Color.WHITE)
            setOnClickListener {
                startService(Intent(this@MainActivity, TranslatorOverlayService::class.java).apply {
                    action = TranslatorOverlayService.ACTION_STOP
                })
                Toast.makeText(this@MainActivity, "Переводчик остановлен", Toast.LENGTH_SHORT).show()
            }
        }
        col.addView(stopBtn, lpMarginTop(14))

        setContentView(root)
    }

    override fun onResume() {
        super.onResume()
        val okOverlay = Settings.canDrawOverlays(this)
        permStatusText.text = if (okOverlay) {
            "Права «Поверх других окон»: ВЫДАНЫ (готово к запуску)"
        } else {
            "Права «Поверх других окон»: НЕ ВЫДАНЫ (нажмите кнопку 1)"
        }
        permStatusText.setTextColor(
            if (okOverlay) Color.rgb(120, 245, 165) else Color.rgb(255, 165, 110)
        )
        overlayPermBtn.isEnabled = !okOverlay
        startBtn.isEnabled = okOverlay
        updateLogFolderLabel()
    }

    private fun updateLogFolderLabel() {
        logFolderText.text = "Папка логов: ${AppLogger.getFolderDisplayName(this)}"
    }

    private fun onStartClicked() {
        if (!Settings.canDrawOverlays(this)) {
            Toast.makeText(this, "Сначала выдайте разрешение «Поверх других окон»", Toast.LENGTH_SHORT).show()
            return
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            val granted = ContextCompat.checkSelfPermission(
                this,
                Manifest.permission.POST_NOTIFICATIONS
            ) == PackageManager.PERMISSION_GRANTED
            if (!granted) {
                notifPermLauncher.launch(Manifest.permission.POST_NOTIFICATIONS)
                return
            }
        }
        requestProjection()
    }

    private fun requestProjection() {
        val mpm = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        screenCaptureLauncher.launch(mpm.createScreenCaptureIntent())
    }

    private fun label(txt: String): TextView = TextView(this).apply {
        text = txt
        textSize = 13f
        setTextColor(Color.rgb(175, 184, 200))
        setPadding(0, 22, 0, 6)
    }

    private fun lpMarginTop(px: Int): LinearLayout.LayoutParams = LinearLayout.LayoutParams(
        LinearLayout.LayoutParams.MATCH_PARENT,
        LinearLayout.LayoutParams.WRAP_CONTENT
    ).apply { topMargin = px }
}
