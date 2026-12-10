package com.pilldetector.app

import android.content.Context
import android.net.Uri
import android.widget.Toast
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Close
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalLifecycleOwner
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import java.io.File

/** 카메라를 열 때 기본 확대 배율. 학습 사진처럼 알약이 크게 찍히도록 2배로 시작 */
const val DEFAULT_ZOOM = 2.0f
val ZOOM_PRESETS = listOf(1.0f, 2.0f, 2.5f)

@Composable
fun CameraScreen(
    onCaptured: (Uri) -> Unit,
    onClose: () -> Unit,
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val previewView = remember { PreviewView(context).apply { scaleType = PreviewView.ScaleType.FIT_CENTER } }
    val imageCapture = remember {
        ImageCapture.Builder()
            .setCaptureMode(ImageCapture.CAPTURE_MODE_MAXIMIZE_QUALITY)
            .build()
    }
    var camera by remember { mutableStateOf<Camera?>(null) }
    var zoom by remember { mutableFloatStateOf(DEFAULT_ZOOM) }
    var maxZoom by remember { mutableFloatStateOf(DEFAULT_ZOOM) }
    var capturing by remember { mutableStateOf(false) }

    DisposableEffect(lifecycleOwner) {
        val future = ProcessCameraProvider.getInstance(context)
        future.addListener({
            val provider = future.get()
            val preview = Preview.Builder().build().also { it.surfaceProvider = previewView.surfaceProvider }
            provider.unbindAll()
            val cam = provider.bindToLifecycle(lifecycleOwner, CameraSelector.DEFAULT_BACK_CAMERA, preview, imageCapture)
            camera = cam
            val state = cam.cameraInfo.zoomState.value
            maxZoom = state?.maxZoomRatio ?: DEFAULT_ZOOM
            zoom = DEFAULT_ZOOM.coerceAtMost(maxZoom)
            cam.cameraControl.setZoomRatio(zoom)
        }, ContextCompat.getMainExecutor(context))
        onDispose {
            runCatching { future.get().unbindAll() }
        }
    }

    Box(Modifier.fillMaxSize().background(Color.Black)) {
        AndroidView({ previewView }, Modifier.fillMaxSize())

        // 가운데 가이드 프레임
        Box(
            Modifier
                .align(Alignment.Center)
                .fillMaxWidth(0.75f)
                .aspectRatio(3f / 4f)
                .border(2.dp, Color.White.copy(alpha = 0.8f), RoundedCornerShape(16.dp))
        )

        IconButton(
            onClick = onClose,
            modifier = Modifier.statusBarsPadding().padding(8.dp).align(Alignment.TopStart),
        ) { Icon(Icons.Filled.Close, "닫기", tint = Color.White) }

        Text(
            "알약을 프레임 안에 크게 담아 주세요",
            color = Color.White,
            modifier = Modifier.statusBarsPadding().padding(top = 16.dp).align(Alignment.TopCenter),
        )

        Column(
            Modifier.align(Alignment.BottomCenter).navigationBarsPadding().padding(bottom = 24.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                ZOOM_PRESETS.filter { it <= maxZoom + 0.01f }.forEach { z ->
                    val selected = kotlin.math.abs(zoom - z) < 0.05f
                    Box(
                        Modifier
                            .size(48.dp)
                            .clip(CircleShape)
                            .background(if (selected) Color.White else Color.Black.copy(alpha = 0.5f))
                            .then(Modifier.padding(0.dp)),
                        contentAlignment = Alignment.Center,
                    ) {
                        TextButton(onClick = {
                            zoom = z
                            camera?.cameraControl?.setZoomRatio(z)
                        }) {
                            Text(
                                if (z % 1f == 0f) "${z.toInt()}x" else "${z}x",
                                color = if (selected) Color.Black else Color.White,
                                fontWeight = FontWeight.Bold,
                            )
                        }
                    }
                }
            }
            Spacer(Modifier.height(20.dp))
            Box(
                Modifier
                    .size(76.dp)
                    .clip(CircleShape)
                    .background(Color.White.copy(alpha = if (capturing) 0.4f else 1f))
                    .border(4.dp, Color.White.copy(alpha = 0.5f), CircleShape),
                contentAlignment = Alignment.Center,
            ) {
                TextButton(
                    enabled = !capturing,
                    onClick = {
                        capturing = true
                        capture(context, imageCapture, onSaved = { uri ->
                            capturing = false
                            onCaptured(uri)
                        }, onError = { msg ->
                            capturing = false
                            Toast.makeText(context, "촬영 실패: $msg", Toast.LENGTH_SHORT).show()
                        })
                    },
                    modifier = Modifier.fillMaxSize(),
                ) {}
            }
        }
    }
}

private fun capture(
    context: Context,
    imageCapture: ImageCapture,
    onSaved: (Uri) -> Unit,
    onError: (String) -> Unit,
) {
    val dir = File(context.cacheDir, "captures").apply { mkdirs() }
    val file = File(dir, "pill_${System.currentTimeMillis()}.jpg")
    val options = ImageCapture.OutputFileOptions.Builder(file).build()
    imageCapture.takePicture(options, ContextCompat.getMainExecutor(context), object : ImageCapture.OnImageSavedCallback {
        override fun onImageSaved(output: ImageCapture.OutputFileResults) {
            onSaved(output.savedUri ?: Uri.fromFile(file))
        }
        override fun onError(exception: ImageCaptureException) {
            onError(exception.message ?: "알 수 없는 오류")
        }
    })
}
