package com.pilldetector.app

import android.Manifest
import android.content.pm.PackageManager
import android.widget.Toast
import androidx.activity.compose.BackHandler
import androidx.core.content.ContextCompat
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CameraAlt
import androidx.compose.material.icons.filled.PhotoLibrary
import androidx.compose.material.icons.filled.Warning
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel

val BoxColors = listOf(Color(0xFF1E6FD9), Color(0xFFE5484D), Color(0xFF30A46C), Color(0xFFF5A524))

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            MaterialTheme(colorScheme = lightColorScheme(primary = Color(0xFF1E6FD9))) {
                Surface(Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.background) {
                    PillApp()
                }
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun PillApp(vm: MainViewModel = viewModel()) {
    val context = LocalContext.current
    val state by vm.state.collectAsStateWithLifecycle()
    var showCamera by remember { mutableStateOf(false) }

    val pickImage = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        if (uri != null) vm.analyze(uri)
    }
    val requestPermission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) showCamera = true
        else Toast.makeText(context, "카메라 권한이 필요합니다", Toast.LENGTH_SHORT).show()
    }

    fun launchCamera() {
        val granted = ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED
        if (granted) showCamera = true else requestPermission.launch(Manifest.permission.CAMERA)
    }

    if (showCamera) {
        BackHandler { showCamera = false }
        CameraScreen(
            onCaptured = { uri -> showCamera = false; vm.analyze(uri) },
            onClose = { showCamera = false },
        )
        return
    }

    Scaffold(
        topBar = { CenterAlignedTopAppBar(title = { Text("알약 검출", fontWeight = FontWeight.SemiBold) }) },
        bottomBar = {
            Row(
                Modifier
                    .fillMaxWidth()
                    .navigationBarsPadding()
                    .padding(16.dp),
                horizontalArrangement = Arrangement.spacedBy(12.dp),
            ) {
                Button(onClick = { launchCamera() }, modifier = Modifier.weight(1f).height(52.dp)) {
                    Icon(Icons.Filled.CameraAlt, null); Spacer(Modifier.width(8.dp)); Text("사진 촬영")
                }
                OutlinedButton(
                    onClick = { pickImage.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) },
                    modifier = Modifier.weight(1f).height(52.dp),
                ) {
                    Icon(Icons.Filled.PhotoLibrary, null); Spacer(Modifier.width(8.dp)); Text("갤러리")
                }
            }
        },
    ) { padding ->
        Box(Modifier.padding(padding).fillMaxSize()) {
            when (val s = state) {
                UiState.Idle -> IdleView()
                UiState.Loading -> Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                    CircularProgressIndicator()
                }
                is UiState.Error -> Box(Modifier.fillMaxSize().padding(24.dp), contentAlignment = Alignment.Center) {
                    Text("오류: ${s.message}", color = MaterialTheme.colorScheme.error, textAlign = TextAlign.Center)
                }
                is UiState.Result -> ResultView(s, vm.drugs)
            }
        }
    }
}

@Composable
private fun IdleView() {
    Column(
        Modifier.fillMaxSize().padding(32.dp),
        verticalArrangement = Arrangement.Center,
        horizontalAlignment = Alignment.CenterHorizontally,
    ) {
        Text("알약 사진을 찍거나 골라 주세요", style = MaterialTheme.typography.titleMedium)
        Spacer(Modifier.height(8.dp))
        Text(
            "한 장에 최대 4개까지 인식합니다.\n알약이 화면 가운데에 오도록, 밝은 곳에서 겹치지 않게 찍어 주세요.",
            style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            textAlign = TextAlign.Center,
        )
    }
}

@Composable
private fun ResultView(s: UiState.Result, drugs: DrugRepository) {
    val dets = s.result.detections
    LazyColumn(
        Modifier.fillMaxSize(),
        contentPadding = PaddingValues(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        item { AnnotatedImage(s) }
        item {
            Text(
                "검출 ${dets.size}개 · 추론 ${s.result.latencyMs}ms",
                style = MaterialTheme.typography.labelLarge,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
        if (dets.isEmpty()) {
            item {
                Text("알약을 찾지 못했습니다. 더 가까이, 밝은 곳에서 다시 찍어 주세요.")
            }
        }
        items(s.warnings.size) { i ->
            val (a, b) = s.warnings[i]
            Card(colors = CardDefaults.cardColors(containerColor = Color(0xFFFFF1E6))) {
                Row(Modifier.padding(12.dp), verticalAlignment = Alignment.CenterVertically) {
                    Icon(Icons.Filled.Warning, null, tint = Color(0xFFD9480F))
                    Spacer(Modifier.width(8.dp))
                    Text("병용 주의: '$a'와 '$b'는 함께 복용 시 주의가 필요합니다.")
                }
            }
        }
        itemsIndexed(dets) { idx, d -> PillCard(idx, d, drugs) }
        item {
            Text(
                "이 결과는 참고용입니다. 복용 전 반드시 약사나 의사에게 확인하세요.",
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
    }
}

@Composable
private fun AnnotatedImage(s: UiState.Result) {
    val bmp = s.bitmap
    val ratio = bmp.width.toFloat() / bmp.height
    Box(
        Modifier
            .fillMaxWidth()
            .aspectRatio(ratio)
            .clip(RoundedCornerShape(12.dp))
            .background(Color.Black)
    ) {
        Image(bmp.asImageBitmap(), null, Modifier.fillMaxSize(), contentScale = ContentScale.FillBounds)
        Canvas(Modifier.fillMaxSize()) {
            val sx = size.width / bmp.width
            val sy = size.height / bmp.height
            s.result.detections.forEachIndexed { i, d ->
                val c = BoxColors[i % BoxColors.size]
                drawRect(
                    color = c,
                    topLeft = Offset(d.box.left * sx, d.box.top * sy),
                    size = Size(d.box.width() * sx, d.box.height() * sy),
                    style = Stroke(width = 3.dp.toPx()),
                )
                drawCircle(c, radius = 11.dp.toPx(), center = Offset(d.box.left * sx, d.box.top * sy))
            }
        }
        // 번호 배지
        s.result.detections.forEachIndexed { i, d ->
            val density = androidx.compose.ui.platform.LocalDensity.current
            BoxWithConstraints(Modifier.fillMaxSize()) {
                val x = with(density) { (d.box.left / bmp.width * constraints.maxWidth).toDp() }
                val y = with(density) { (d.box.top / bmp.height * constraints.maxHeight).toDp() }
                Box(
                    Modifier.offset(x - 11.dp, y - 11.dp).size(22.dp),
                    contentAlignment = Alignment.Center,
                ) { Text("${i + 1}", color = Color.White, fontSize = 12.sp, fontWeight = FontWeight.Bold) }
            }
        }
    }
}

@Composable
private fun PillCard(idx: Int, d: Detection, drugs: DrugRepository) {
    var expanded by remember { mutableStateOf(false) }
    val info = drugs.infoOf(d.label)
    val confirmed = d.score >= PillDetector.CONFIRM_THRESHOLD
    Card(onClick = { expanded = !expanded }, modifier = Modifier.fillMaxWidth()) {
        Column(Modifier.padding(14.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Box(
                    Modifier.size(26.dp).clip(CircleShape).background(BoxColors[idx % BoxColors.size]),
                    contentAlignment = Alignment.Center,
                ) { Text("${idx + 1}", color = Color.White, fontWeight = FontWeight.Bold) }
                Spacer(Modifier.width(10.dp))
                Column(Modifier.weight(1f)) {
                    Text(drugs.nameOf(d.label), style = MaterialTheme.typography.titleMedium)
                    Text(
                        "신뢰도 ${"%.1f".format(d.score * 100)}%",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                AssistChip(
                    onClick = { expanded = !expanded },
                    label = { Text(if (confirmed) "확정" else "재확인") },
                    colors = AssistChipDefaults.assistChipColors(
                        containerColor = if (confirmed) Color(0xFFE6F4EA) else Color(0xFFFFF4D6)
                    ),
                )
            }
            if (!confirmed) {
                Spacer(Modifier.height(6.dp))
                Text(
                    "확신도가 낮습니다. 각인(앞: ${info?.printFront ?: "-"} / 뒤: ${info?.printBack ?: "-"})을 직접 확인하거나 다시 찍어 주세요.",
                    style = MaterialTheme.typography.bodySmall,
                    color = Color(0xFF8A5A00),
                )
            }
            if (expanded) {
                HorizontalDivider(Modifier.padding(vertical = 10.dp))
                InfoRow("제조사", info?.company)
                InfoRow("성분", info?.material)
                InfoRow("구분", info?.otc)
                InfoRow("각인", listOfNotNull(info?.printFront?.let { "앞 $it" }, info?.printBack?.let { "뒤 $it" }).joinToString(" / ").ifBlank { null })
                InfoRow("모양 · 색", listOfNotNull(info?.shape, info?.color).joinToString(" · ").ifBlank { null })
                InfoRow("효능 · 효과", info?.efficacy)
                InfoRow("복용 방법", info?.dosage)
                InfoRow("병용 금기", info?.interaction)
            }
        }
    }
}

@Composable
private fun InfoRow(label: String, value: String?) {
    Row(Modifier.padding(vertical = 3.dp)) {
        Text(label, Modifier.width(84.dp), style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Text(value ?: "정보 없음", style = MaterialTheme.typography.bodyMedium)
    }
}
