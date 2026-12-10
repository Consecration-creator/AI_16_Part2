package com.pilldetector.app

import android.app.Application
import android.graphics.Bitmap
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

sealed interface UiState {
    data object Idle : UiState
    data object Loading : UiState
    data class Result(
        val bitmap: Bitmap,
        val result: DetectionResult,
        val warnings: List<Pair<String, String>>,
    ) : UiState
    data class Error(val message: String) : UiState
}

class MainViewModel(app: Application) : AndroidViewModel(app) {

    private val _state = MutableStateFlow<UiState>(UiState.Idle)
    val state: StateFlow<UiState> = _state.asStateFlow()

    val drugs: DrugRepository by lazy { DrugRepository(app) }
    private val detector: PillDetector by lazy { PillDetector(app) }

    fun analyze(uri: Uri) {
        _state.value = UiState.Loading
        viewModelScope.launch {
            _state.value = try {
                withContext(Dispatchers.Default) {
                    val bitmap = ImageLoader.load(getApplication(), uri)
                    val result = detector.detect(bitmap)
                    val warnings = drugs.interactionWarnings(result.detections.map { it.label })
                    UiState.Result(bitmap, result, warnings)
                }
            } catch (t: Throwable) {
                UiState.Error(t.message ?: "알 수 없는 오류")
            }
        }
    }

    fun reset() {
        _state.value = UiState.Idle
    }

    override fun onCleared() {
        runCatching { detector.close() }
    }
}
