package com.example.nedrive

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Bundle
import android.widget.Button
import android.widget.ImageView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.support.tensorbuffer.TensorBuffer
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.exp

@Suppress("SameParameterValue")
class MainActivity : AppCompatActivity() {

    private lateinit var imgPreview: ImageView
    private lateinit var txtResult: TextView
    private lateinit var btnTakePhoto: Button
    private lateinit var btnUploadPhoto: Button

    private var interpreterMain: Interpreter? = null
    private var interpreterCleanDirty: Interpreter? = null

    private val MAIN_MODEL_NAME = "model.tflite"
    private val CLEAN_DIRTY_MODEL_NAME = "car_clean_dirty_model.tflite"

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        imgPreview = findViewById(R.id.imgPreview)
        txtResult = findViewById(R.id.txtResult)
        btnTakePhoto = findViewById(R.id.btnTakePhoto)
        btnUploadPhoto = findViewById(R.id.btnUploadPhoto)

        lifecycleScope.launch {
            try {
                withContext(Dispatchers.Default) {
                    interpreterMain = Interpreter(loadModelMappedFile(MAIN_MODEL_NAME))
                    interpreterCleanDirty = try {
                        Interpreter(loadModelMappedFile(CLEAN_DIRTY_MODEL_NAME))
                    } catch (e: Exception) {
                        null
                    }
                }
            } catch (e: Exception) {
                e.printStackTrace()
                Toast.makeText(
                    this@MainActivity,
                    "Ошибка при загрузке: ${e.message}",
                    Toast.LENGTH_LONG
                ).show()
            }
        }

        val takePictureLauncher =
            registerForActivityResult(ActivityResultContracts.TakePicturePreview()) { bitmap ->
                bitmap?.let { onImageReady(it) }
            }

        val pickPhotoLauncher =
            registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
                uri?.let {
                    val bmp = uriToBitmap(it)
                    bmp?.let { b -> onImageReady(b) }
                }
            }

        btnTakePhoto.setOnClickListener { takePictureLauncher.launch(null) }
        btnUploadPhoto.setOnClickListener { pickPhotoLauncher.launch("image/*") }
    }

    private fun onImageReady(bitmap: Bitmap) {
        imgPreview.setImageBitmap(bitmap)
        txtResult.text = "Обработка..."

        lifecycleScope.launch {
            val results = withContext(Dispatchers.Default) {
                val out = StringBuilder()

                interpreterMain?.let { interp ->
                    try {
                        val res = runModelAuto(bitmap, interp)
                        out.append("Дефекты: ${formatResultText(res, listOf("Есть дефекты", "Нет дефектов") )}\n")
                    } catch (e: Exception) {
                        out.append("Дефекты: ошибка (${e.message})\n")
                    }
                } ?: out.append("Дефекты: модель не загружена\n")

                interpreterCleanDirty?.let { interp ->
                    try {
                        val res = runModelAuto(bitmap, interp)
                        out.append("Чистота: ${formatResultText(res, listOf("Чистое авто", "Грязное авто") )}\n")
                    } catch (e: Exception) {
                        out.append("Чистота: ошибка (${e.message})\n")
                    }
                } ?: out.append("Чистота: модель отсутствует\n")

                out.toString()
            }

            txtResult.text = results.trim()
            Toast.makeText(this@MainActivity, "Готово", Toast.LENGTH_SHORT).show()
        }
    }

    @Throws(Exception::class)
    private fun runModelAuto(bitmap: Bitmap, interpreter: Interpreter): FloatArray {
        val inputTensor = interpreter.getInputTensor(0)
        val inputShape = inputTensor.shape()
        val inputType = inputTensor.dataType()

        val height = inputShape.getOrNull(1) ?: throw IllegalArgumentException("Invalid input shape")
        val width = inputShape.getOrNull(2) ?: throw IllegalArgumentException("Invalid input shape")
        val channels = inputShape.getOrNull(3) ?: 3

        val resized = Bitmap.createScaledBitmap(bitmap, width, height, true)

        val bytePerElement = when (inputType) {
            DataType.FLOAT32 -> 4
            DataType.UINT8 -> 1
            else -> throw IllegalArgumentException("Unsupported input data type: $inputType")
        }
        val inputBuffer = ByteBuffer.allocateDirect(width * height * channels * bytePerElement)
        inputBuffer.order(ByteOrder.nativeOrder())

        val intValues = IntArray(width * height)
        resized.getPixels(intValues, 0, width, 0, 0, width, height)

        if (inputType == DataType.FLOAT32) {
            for (pixel in intValues) {
                val r = (pixel shr 16 and 0xFF) / 255.0f
                val g = (pixel shr 8 and 0xFF) / 255.0f
                val b = (pixel and 0xFF) / 255.0f
                inputBuffer.putFloat(r)
                inputBuffer.putFloat(g)
                inputBuffer.putFloat(b)
            }
        } else {
            for (pixel in intValues) {
                val r = (pixel shr 16 and 0xFF).toByte()
                val g = (pixel shr 8 and 0xFF).toByte()
                val b = (pixel and 0xFF).toByte()
                inputBuffer.put(r)
                inputBuffer.put(g)
                inputBuffer.put(b)
            }
        }
        inputBuffer.rewind()

        val outputTensor = interpreter.getOutputTensor(0)
        val outputShape = outputTensor.shape()
        val outputBuffer = TensorBuffer.createFixedSize(outputShape, outputTensor.dataType())

        interpreter.run(inputBuffer, outputBuffer.buffer.rewind())

        return when (outputBuffer.dataType) {
            DataType.FLOAT32 -> outputBuffer.floatArray
            DataType.UINT8 -> {
                val buf = outputBuffer.buffer
                val arr = ByteArray(buf.remaining())
                buf.get(arr)
                arr.map { (it.toInt() and 0xFF).toFloat() }.toFloatArray()
            }
            else -> throw IllegalArgumentException("Unsupported output data type: ${outputBuffer.dataType}")
        }
    }

    private fun applySoftmax(values: FloatArray): FloatArray {
        if (values.isEmpty()) return values
        val expValues = values.map { exp(it.toDouble()) }
        val sumExp = expValues.sum()
        return expValues.map { (it / sumExp).toFloat() }.toFloatArray()
    }

    private fun formatResultText(output: FloatArray, labels: List<String>): String {
        if (output.isEmpty()) return "Пустой результат"

        val normalized = if (output.size > 1) applySoftmax(output) else output
        return if (normalized.size == 1) {
            if (normalized[0] > 0.5f) labels.getOrNull(1) ?: "Положительный" else labels[0]
        } else {
            val maxIndex = normalized.indices.maxByOrNull { normalized[it] } ?: 0
            labels.getOrNull(maxIndex) ?: "class_$maxIndex"
        }
    }

    private fun loadModelMappedFile(modelName: String): MappedByteBuffer {
        val afd = assets.openFd(modelName)
        FileInputStream(afd.fileDescriptor).use { fis ->
            val fc = fis.channel
            return fc.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.declaredLength)
        }
    }

    private fun uriToBitmap(uri: Uri): Bitmap? {
        return try {
            contentResolver.openInputStream(uri).use { stream ->
                BitmapFactory.decodeStream(stream)
            }
        } catch (e: Exception) {
            e.printStackTrace()
            null
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        try {
            interpreterMain?.close()
        } catch (_: Exception) {
        }
        try {
            interpreterCleanDirty?.close()
        } catch (_: Exception) {
        }
    }
}

