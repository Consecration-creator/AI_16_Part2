package com.pilldetector.app

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import java.nio.FloatBuffer
import kotlin.math.max

/** 검출된 알약 1개. box는 원본 이미지 픽셀 좌표 (x1, y1, x2, y2). */
data class Detection(
    val label: Int,
    val score: Float,
    val box: RectF,
)

data class DetectionResult(
    val detections: List<Detection>,
    val latencyMs: Long,
)

/**
 * SSDLite320 MobileNetV3 ONNX 모델 추론기.
 * 전처리는 팀 저장소 src/play_fin.py 와 동일:
 *  - 긴 변을 320에 맞춰 비율 유지 리사이즈
 *  - 320x320 검은 캔버스의 좌상단(0,0)에 붙임
 *  - RGB, 0~1 (/255), NCHW float32
 * 정규화(mean/std)와 NMS는 모델 내부(torchvision transform/postprocess)에 포함되어 있음.
 */
class PillDetector(context: Context) : AutoCloseable {

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession

    init {
        val modelBytes = context.assets.open(MODEL_FILE).use { it.readBytes() }
        val options = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(4)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        session = env.createSession(modelBytes, options)
    }

    fun detect(bitmap: Bitmap): DetectionResult {
        val scale = INPUT_SIZE.toFloat() / max(bitmap.width, bitmap.height)
        val input = preprocess(bitmap, scale)

        val start = System.nanoTime()
        val shape = longArrayOf(1, 3, INPUT_SIZE.toLong(), INPUT_SIZE.toLong())
        val detections = OnnxTensor.createTensor(env, input, shape).use { tensor ->
            session.run(mapOf(INPUT_NAME to tensor)).use { out ->
                @Suppress("UNCHECKED_CAST")
                val boxes = out.get(0).value as Array<FloatArray>
                val labels = out.get(1).value as LongArray
                val scores = out.get(2).value as FloatArray
                postprocess(boxes, labels, scores, scale, bitmap.width, bitmap.height)
            }
        }
        val latencyMs = (System.nanoTime() - start) / 1_000_000
        return DetectionResult(detections, latencyMs)
    }

    private fun preprocess(bitmap: Bitmap, scale: Float): FloatBuffer {
        val newW = max(1, (bitmap.width * scale).toInt())
        val newH = max(1, (bitmap.height * scale).toInt())
        val resized = Bitmap.createScaledBitmap(bitmap, newW, newH, true)

        val canvasBitmap = Bitmap.createBitmap(INPUT_SIZE, INPUT_SIZE, Bitmap.Config.ARGB_8888)
        Canvas(canvasBitmap).apply {
            drawColor(Color.BLACK)
            drawBitmap(resized, 0f, 0f, Paint(Paint.FILTER_BITMAP_FLAG))
        }
        if (resized !== bitmap) resized.recycle()

        val pixels = IntArray(INPUT_SIZE * INPUT_SIZE)
        canvasBitmap.getPixels(pixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)
        canvasBitmap.recycle()

        val plane = INPUT_SIZE * INPUT_SIZE
        val buffer = FloatBuffer.allocate(3 * plane)
        for (i in 0 until plane) {
            val p = pixels[i]
            buffer.put(i, ((p shr 16) and 0xFF) / 255f)
            buffer.put(plane + i, ((p shr 8) and 0xFF) / 255f)
            buffer.put(2 * plane + i, (p and 0xFF) / 255f)
        }
        buffer.rewind()
        return buffer
    }

    private fun postprocess(
        boxes: Array<FloatArray>,
        labels: LongArray,
        scores: FloatArray,
        scale: Float,
        origW: Int,
        origH: Int,
    ): List<Detection> {
        return scores.indices
            .sortedByDescending { scores[it] }
            .filter { scores[it] >= CONF_THRESHOLD }
            .take(MAX_PILLS)
            .map { i ->
                val b = boxes[i]
                Detection(
                    label = labels[i].toInt(),
                    score = scores[i],
                    box = RectF(
                        (b[0] / scale).coerceIn(0f, origW.toFloat()),
                        (b[1] / scale).coerceIn(0f, origH.toFloat()),
                        (b[2] / scale).coerceIn(0f, origW.toFloat()),
                        (b[3] / scale).coerceIn(0f, origH.toFloat()),
                    ),
                )
            }
    }

    override fun close() {
        session.close()
    }

    companion object {
        const val MODEL_FILE = "pill_mobile.onnx"
        const val INPUT_NAME = "image"
        const val INPUT_SIZE = 320

        /** 최소 합격선: 미만은 배경 잡음으로 제외 */
        const val CONF_THRESHOLD = 0.50f

        /** 확정 기준선: 미만은 재촬영/각인 확인 유도 */
        const val CONFIRM_THRESHOLD = 0.85f

        /** 프로젝트 규칙: 이미지당 최대 4개 */
        const val MAX_PILLS = 4
    }
}
