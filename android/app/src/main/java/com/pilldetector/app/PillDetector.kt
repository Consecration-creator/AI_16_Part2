package com.pilldetector.app

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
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
 *
 * 전처리: 학습 때와 똑같이 이미지를 비율 무시하고 320x320으로 바로 리사이즈(stretch), RGB /255, NCHW.
 *  - 학습 코드는 원본 이미지를 그대로 넣고 torchvision 내부 transform이 320x320으로 늘려 맞춤.
 *  - 비율 유지 + 검은 패딩(letterbox)으로 넣으면 학습 분포와 달라져 검출률이 크게 떨어짐
 *    (val 34장 기준 recall 0.34 → stretch 0.86).
 * 정규화(mean/std)와 NMS는 모델 내부에 포함.
 *
 * 멀리서 찍은 사진 대응: 학습 데이터는 알약이 화면의 약 30%를 차지하는 근접 사진이라
 * 알약이 작게 찍히면 거의 못 찾음. 그래서 전체(1.0)와 중앙 확대(0.7, 0.5) 세 가지로 추론한 뒤
 * 신뢰도 합이 가장 큰 결과를 고름 (축소 시뮬레이션에서 recall 0 → 0.87).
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
        val start = System.nanoTime()
        var best: List<Detection> = emptyList()
        var bestScore = -1f
        for (crop in CROP_SCALES) {
            val cw = max(1, (bitmap.width * crop).toInt())
            val ch = max(1, (bitmap.height * crop).toInt())
            val ox = (bitmap.width - cw) / 2
            val oy = (bitmap.height - ch) / 2
            val sub = if (crop >= 1f) bitmap else Bitmap.createBitmap(bitmap, ox, oy, cw, ch)
            val dets = runOnce(sub).map { d ->
                d.copy(box = RectF(d.box.left + ox, d.box.top + oy, d.box.right + ox, d.box.bottom + oy))
            }
            if (sub !== bitmap) sub.recycle()
            val total = dets.sumOf { it.score.toDouble() }.toFloat()
            if (total > bestScore + 1e-6f) {
                bestScore = total
                best = dets
            }
        }
        val latencyMs = (System.nanoTime() - start) / 1_000_000
        return DetectionResult(best, latencyMs)
    }

    /** 이미지 1장(또는 잘라낸 영역)을 320x320으로 늘려 한 번 추론. 박스는 그 이미지 좌표로 반환 */
    private fun runOnce(bitmap: Bitmap): List<Detection> {
        val input = preprocess(bitmap)
        val shape = longArrayOf(1, 3, INPUT_SIZE.toLong(), INPUT_SIZE.toLong())
        return OnnxTensor.createTensor(env, input, shape).use { tensor ->
            session.run(mapOf(INPUT_NAME to tensor)).use { out ->
                @Suppress("UNCHECKED_CAST")
                val boxes = out.get(0).value as Array<FloatArray>
                val labels = out.get(1).value as LongArray
                val scores = out.get(2).value as FloatArray
                postprocess(boxes, labels, scores, bitmap.width, bitmap.height)
            }
        }
    }

    private fun preprocess(bitmap: Bitmap): FloatBuffer {
        val resized = Bitmap.createScaledBitmap(bitmap, INPUT_SIZE, INPUT_SIZE, true)
        val pixels = IntArray(INPUT_SIZE * INPUT_SIZE)
        resized.getPixels(pixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)
        if (resized !== bitmap) resized.recycle()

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
        w: Int,
        h: Int,
    ): List<Detection> {
        val sx = w.toFloat() / INPUT_SIZE
        val sy = h.toFloat() / INPUT_SIZE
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
                        (b[0] * sx).coerceIn(0f, w.toFloat()),
                        (b[1] * sy).coerceIn(0f, h.toFloat()),
                        (b[2] * sx).coerceIn(0f, w.toFloat()),
                        (b[3] * sy).coerceIn(0f, h.toFloat()),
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

        /** 전체 + 중앙 확대 영역 비율. 멀리서 찍어 알약이 작을 때 확대 영역이 선택됨 */
        val CROP_SCALES = floatArrayOf(1.0f, 0.7f, 0.5f)
    }
}
