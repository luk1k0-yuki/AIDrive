package com.example.nedrive

import android.graphics.BitmapFactory
import android.os.Bundle
import android.util.Base64
import android.widget.Button
import android.widget.ImageView
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import kotlin.random.Random

class ResultActivity : AppCompatActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_result)

        val imgResult = findViewById<ImageView>(R.id.imgResult)
        val tvResult = findViewById<TextView>(R.id.tvResult)
        val btnSimulate = findViewById<Button>(R.id.btnSimulate)

        val imageBase64 = intent.getStringExtra("imageBase64")
        imageBase64?.let {
            val bytes = Base64.decode(it, Base64.DEFAULT)
            val bitmap = BitmapFactory.decodeByteArray(bytes, 0, bytes.size)
            imgResult.setImageBitmap(bitmap)
        }

        tvResult.text = "Ожидание ответа ИИ..."

        btnSimulate.setOnClickListener {
            val r = Random.nextInt(100)
            val status = when {
                r < 60 -> "Машина чистая ✅"
                r < 90 -> "Обнаружена грязь / лёгкие следы ⚠"
                else -> "Сильные царапины/повреждения ❌"
            }
            tvResult.text = status
        }
    }
}
