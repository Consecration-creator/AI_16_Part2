package com.pilldetector.app

import android.content.Context
import org.json.JSONObject

data class DrugInfo(
    val label: Int,
    val name: String,
    val itemSeq: String,
    val company: String?,
    val material: String?,
    val otc: String?,
    val printFront: String?,
    val printBack: String?,
    val shape: String?,
    val color: String?,
    val efficacy: String?,
    val dosage: String?,
    val interaction: String?,
)

/** assets/class_map.json (라벨→이름) + assets/drug_full_dictionary.json (식약처 정보) */
class DrugRepository(context: Context) {

    private val byLabel: Map<Int, DrugInfo>
    private val labelNames: Map<Int, String>

    init {
        val mapJson = JSONObject(readAsset(context, "class_map.json"))
        labelNames = mapJson.keys().asSequence().associate { it.toInt() to mapJson.getString(it) }

        val dictJson = JSONObject(readAsset(context, "drug_full_dictionary.json"))
        byLabel = dictJson.keys().asSequence().map { seq ->
            val o = dictJson.getJSONObject(seq)
            DrugInfo(
                label = o.getInt("ssd_label"),
                name = o.optString("name"),
                itemSeq = seq,
                company = o.str("company"),
                material = o.str("material"),
                otc = o.str("otc"),
                printFront = o.str("print_front"),
                printBack = o.str("print_back"),
                shape = o.str("shape"),
                color = o.str("color"),
                efficacy = o.str("efficacy"),
                dosage = o.str("dosage"),
                interaction = o.str("interaction"),
            )
        }.associateBy { it.label }
    }

    fun nameOf(label: Int): String = byLabel[label]?.name ?: labelNames[label] ?: "알약 ${label}번"

    fun infoOf(label: Int): DrugInfo? = byLabel[label]

    /** play_fin.py 와 같은 방식: 한 약의 병용 금기 문구에 다른 검출 약 이름이 있으면 경고 */
    fun interactionWarnings(labels: List<Int>): List<Pair<String, String>> {
        val names = labels.distinct().map { nameOf(it) }
        val warnings = mutableListOf<Pair<String, String>>()
        for (label in labels.distinct()) {
            val me = nameOf(label)
            val text = infoOf(label)?.interaction ?: continue
            for (other in names) {
                if (other == me) continue
                val clean = other.substringBefore("(").trim()
                if (clean.isNotEmpty() && text.contains(clean)) warnings += me to other
            }
        }
        return warnings
    }

    private fun JSONObject.str(key: String): String? =
        if (isNull(key)) null else optString(key).takeIf { it.isNotBlank() }

    private fun readAsset(context: Context, name: String): String =
        context.assets.open(name).bufferedReader(Charsets.UTF_8).use { it.readText() }
}
