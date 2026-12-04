package io.github.danielhrds.inspo

import java.nio.ByteBuffer
import java.util.Locale

/** One engine parameter as the core describes it (core `params::SPECS`). */
class ParamSpec(
    val key: String,
    val stage: String,
    val min: Float,
    val max: Float,
    val default: Float,
    val unit: String,
    /** Read only when a photo is opened: a change needs the photo opened again. */
    val atOpen: Boolean,
) {
    val bipolar get() = min < 0f && max > 0f
    fun clamp(v: Float) = v.coerceIn(min, max)
}

object Specs {
    /** Every engine parameter, in render order, read once from the core. */
    val all: List<ParamSpec> by lazy {
        val b = ByteBuffer.allocateDirect(16384)
        val n = Native.text(0, 3, b)
        val bytes = ByteArray(n).also { b.get(it) }
        String(bytes).lines().filter { it.isNotBlank() }.map { line ->
            val f = line.trim().split(' ')
            ParamSpec(
                key = f[0], stage = f[1], min = f[2].toFloat(), max = f[3].toFloat(),
                default = f[4].toFloat(), unit = if (f[5] == "-") "" else f[5], atOpen = f[6] == "open",
            )
        }
    }
    val byKey by lazy { all.associateBy { it.key } }
    operator fun get(key: String) = byKey.getValue(key)
}

/** Text shown for a parameter: name, what it does, and what raising or lowering it shows. */
class ParamText(val label: String, val about: String, val up: String, val down: String)

/** The core's stages, in order, as the advanced panel groups them. */
val STAGES = listOf(
    "light" to "Luz e exposição",
    "white_balance" to "Balanço de branco",
    "halation" to "Halation",
    "highlights" to "Realces",
    "lights" to "Cor das luzes",
    "finish" to "Acabamento",
    "grain" to "Grão",
)

/** The basic controls, by section. */
val SECTIONS = listOf(
    "Luz" to listOf("exposure_ev", "wb_temperature", "wb_tint", "finish_mid_darken"),
    "Cor" to listOf("light_chroma", "finish_saturation"),
    "Filme" to listOf("halation_amount", "finish_soften", "grain_amount"),
)

fun textOf(key: String): ParamText =
    PARAM_TEXT[key] ?: ParamText(key, "", "", "")

/** Value as shown: units turned into what a person reads (percent of the side, kelvin). */
fun formatValue(spec: ParamSpec, v: Float): String {
    val pt = Locale.forLanguageTag("pt-BR")
    val sign = if (spec.bipolar && v > 0f) "+" else ""
    fun n(x: Float, d: Int) = "%.${d}f".format(pt, x)
    val range = spec.max - spec.min
    val d = when {
        range <= 0.06f -> 3
        range <= 6f -> 2
        range <= 50f -> 1
        else -> 0
    }
    return when (spec.unit) {
        "ev" -> sign + n(v, 2) + " EV"
        "s" -> n(v, 0) + " s"
        "k" -> if (v <= 0f) "desligado" else n(v, 0) + " K"
        "deg" -> sign + n(v, 0) + "°"
        "side" -> n(v * 100f, 2) + " %"
        "px4k" -> n(v, 1) + " px"
        "x" -> n(v, 2) + "×"
        else -> sign + n(v, d)
    }
}

// Written from what each core stage does (core/src/*.rs) and the notes on its effects.
private val PARAM_TEXT = mapOf(
    "exposure_ev" to ParamText("Exposição",
        "Clareia ou escurece a foto inteira por igual, em pontos de luz. +1 EV é o dobro de luz.",
        "Foto mais clara. Os realces continuam sendo comprimidos com suavidade.",
        "Foto mais escura, sombras mais fechadas."),
    "auto_exposure" to ParamText("Exposição automática",
        "Quanto da correção automática de exposição é usada. Vale ao reabrir a foto.",
        "Em 1, o motor mira um brilho médio padrão.",
        "Em 0, a foto fica com a exposição gravada no DNG."),
    "auto_key" to ParamText("Brilho-alvo automático",
        "O brilho que a exposição automática procura. Vale ao reabrir a foto.",
        "Todas as fotos saem mais claras.",
        "Todas as fotos saem mais escuras."),
    "auto_highlight_weight" to ParamText("Peso das luzes fortes",
        "Na medição automática, quanto o 1 % mais claro da cena conta contra a média. Vale ao reabrir a foto.",
        "Protege postes e janelas: em cenas com luz forte, a foto tende a escurecer.",
        "Favorece as sombras: a foto clareia, e as luzes podem estourar."),
    "auto_max_boost_ev" to ParamText("Máximo que o automático clareia",
        "Limita quanto a exposição automática pode clarear. Vale ao reabrir a foto.",
        "Noites muito escuras podem ficar bem claras.",
        "Noites continuam escuras, como foram vistas."),
    "auto_max_cut_ev" to ParamText("Máximo que o automático escurece",
        "Limita quanto a exposição automática pode escurecer. Vale ao reabrir a foto.",
        "Cenas muito claras podem ser bem escurecidas.",
        "Contraluzes e cenas claras escurecem menos."),
    "hot_pixel_sigma" to ParamText("Pixels quentes: sensibilidade",
        "Remove pontos coloridos isolados de exposições longas. 0 desliga. Vale ao reabrir a foto.",
        "Remove só os pontos mais evidentes.",
        "Remove mais pontos, e pode apagar estrelas ou luzes minúsculas."),
    "hot_pixel_ratio" to ParamText("Pixels quentes: razão",
        "Quanto um ponto precisa ser mais claro que os vizinhos para contar como defeito. Vale ao reabrir a foto.",
        "Só pontos muito mais claros que a vizinhança são removidos.",
        "Pontos pouco mais claros também são removidos."),
    "hot_pixel_min_exposure_s" to ParamText("Pixels quentes: a partir de",
        "A limpeza só roda em fotos com exposição igual ou maior que esse tempo. Vale ao reabrir a foto.",
        "Só exposições bem longas são limpas.",
        "Fotos mais curtas também passam pela limpeza."),
    "wb_adaptation" to ParamText("Neutralizar a luz da cena",
        "Em 1, a luz principal da cena sai branca. Abaixo de 1, a foto toda pega um pouco da cor dessa luz. É global, não local.",
        "Luz principal mais neutra.",
        "A foto inteira fica com a cor da luz, por exemplo amarela sob lâmpada incandescente."),
    "wb_temperature" to ParamText("Temperatura",
        "Esfria ou esquenta a foto toda, ao longo da cor das lâmpadas comuns.",
        "Foto mais quente, puxando para o amarelo.",
        "Foto mais fria, puxando para o azul."),
    "wb_tint" to ParamText("Tom",
        "Puxa a foto toda para o verde ou para o magenta.",
        "Mais magenta.",
        "Mais verde."),
    "wb_fixed_kelvin" to ParamText("Branco fixo",
        "Em vez do branco estimado pela câmera, neutraliza sempre uma luz desta temperatura. Fotos da mesma sessão ficam iguais entre si. No mínimo, desligado.",
        "Luzes mais frias passam a sair neutras: a foto esquenta.",
        "Luzes mais quentes passam a sair neutras: a foto esfria."),
    "wb_fixed_duv" to ParamText("Branco fixo: verde ↔ magenta",
        "O eixo verde–magenta do branco fixo. Só atua com o branco fixo ligado. Pendente: confirmar a direção numa foto.",
        "Neutraliza uma luz deslocada para um lado do eixo verde–magenta.",
        "Neutraliza uma luz deslocada para o outro lado."),
    "halation_amount" to ParamText("Halation",
        "Um brilho avermelhado em volta das luzes fortes, como o halo do filme de cinema. Mais visível à noite, em postes, lanternas e neon.",
        "Halo mais forte em volta das luzes. Perto delas, a foto perde um pouco de contraste.",
        "Luzes com borda limpa, cara de digital. Em 0, sem halo."),
    "halation_radius" to ParamText("Raio do halo",
        "O tamanho do halo, em porcentagem do lado maior da foto.",
        "Halo mais largo e difuso.",
        "Halo justo, colado na luz."),
    "halation_tint" to ParamText("Laranja do halo",
        "Quanto de verde entra no halo, além do vermelho. O azul nunca se espalha.",
        "Halo mais laranja, puxando para o amarelo.",
        "Halo vermelho puro."),
    "highlight_compress" to ParamText("Compressão dos realces",
        "Abaixa as regiões claras grandes (céu, janelas, postes) mantendo a textura delas, para nada estourar num branco chapado.",
        "Áreas claras mais contidas.",
        "Áreas claras podem estourar. Em 0, sem compressão."),
    "highlight_compress_ev" to ParamText("Começa em",
        "A partir de quantos pontos acima do cinza médio a compressão atua.",
        "Só as luzes mais fortes são comprimidas.",
        "Mais da foto é comprimida, inclusive claros médios."),
    "highlight_headroom_ev" to ParamText("Folga dos realces",
        "Quanto as áreas claras ainda podem subir depois do ponto onde a compressão começa.",
        "Realces com mais brilho.",
        "Realces mais achatados: postes menos estourados."),
    "highlight_compress_radius" to ParamText("Tamanho das regiões",
        "O tamanho das áreas tratadas como uma luz só, em porcentagem do lado da foto.",
        "Comprime regiões inteiras de uma vez.",
        "Compressão mais local, ponto a ponto."),
    "highlight_compress_edge" to ParamText("Respeito às bordas",
        "Como a compressão se comporta nas bordas entre áreas claras e escuras.",
        "A compressão se espalha suavemente por cima das bordas.",
        "A compressão para nas bordas: sem auréola escura em volta de janelas."),
    "highlight_detail" to ParamText("Detalhe nas áreas claras",
        "Devolve a textura dentro das regiões comprimidas: parede iluminada, letreiro, nuvem.",
        "Mais textura nas áreas claras.",
        "Áreas claras mais lisas."),
    "light_hue_keep" to ParamText("Manter a cor da cena",
        "Devolve às luzes coloridas fortes a cor que elas tinham na cena. O filme tende a deslocar LEDs e neon.",
        "LEDs e neon com a cor que tinham na cena.",
        "Luzes com a cor que o filme dá (azul puxa para ciano, vermelho para laranja)."),
    "light_chroma" to ParamText("Cor das luzes",
        "Mais ou menos cor nas luzes saturadas (LEDs, neon, lanternas), sem mexer no resto da foto.",
        "Luzes coloridas mais intensas.",
        "Luzes coloridas mais lavadas."),
    "light_hue_area" to ParamText("Cor da luz em volta",
        "Puxa a cor de cada luz para a cor média da luz ao redor. Deixa a mancha de cor mais uniforme e espalha a contaminação de cor local.",
        "Mancha de cor mais uniforme em volta das luzes.",
        "Cada ponto mantém a própria cor."),
    "light_lift" to ParamText("Clarear luzes densas",
        "Levanta o claro das luzes coloridas até o de um cinza da mesma luminância. Evita LEDs escuros e pesados; o efeito costuma ser pequeno.",
        "LEDs mais claros e leves.",
        "LEDs mais densos e escuros."),
    "light_red_hue" to ParamText("Vermelhos (matiz)",
        "Gira só a cor das luzes vermelhas, como lanternas de carro. Pendente: confirmar a direção numa foto.",
        "Vermelhos puxam para o laranja.",
        "Vermelhos puxam para o rosa/magenta."),
    "light_floor" to ParamText("Cor mínima das luzes",
        "Garante que uma luz colorida saia com pelo menos esta fração da cor que tinha na cena, para não desbotar.",
        "Luzes coloridas nunca desbotam.",
        "O filme pode desbotar luzes muito saturadas. Em 0, sem garantia."),
    "finish_mid_darken" to ParamText("Meios-tons",
        "Escurece os tons médios, sem mexer no preto nem no branco. Dá densidade de filme.",
        "Meios-tons mais densos e escuros.",
        "Meios-tons mais abertos. Em 0, sem efeito."),
    "finish_contrast" to ParamText("Contraste",
        "Curva em S na claridade, em torno do centro do contraste.",
        "Sombras mais escuras e claros mais claros.",
        "Imagem mais lavada, com menos contraste."),
    "finish_pivot" to ParamText("Centro do contraste",
        "O tom que não muda quando o contraste sobe ou desce.",
        "O contraste age mais nas sombras.",
        "O contraste age mais nos claros."),
    "finish_highlight_warmth" to ParamText("Calor nos claros",
        "Amarela ou azula só os tons claros.",
        "Claros mais amarelados.",
        "Claros mais azulados."),
    "finish_saturation" to ParamText("Saturação",
        "Mais ou menos cor na foto toda, depois do filme.",
        "Cores mais intensas.",
        "Cores mais apagadas. Em 0, preto e branco."),
    "finish_soften" to ParamText("Suavidade",
        "Mistura uma versão desfocada por cima. Tira a nitidez digital, com cara de lente e filme.",
        "Imagem mais macia.",
        "Imagem mais nítida. Em 0, sem efeito."),
    "finish_soften_radius" to ParamText("Raio da suavidade",
        "O tamanho do desfoque misturado, medido numa foto de 4000 px.",
        "Suavidade mais difusa, como um brilho.",
        "Suavidade fina, só nas bordas."),
    "grain_amount" to ParamText("Grão",
        "Quantidade de grão de filme. O mesmo arquivo sempre recebe o mesmo grão.",
        "Grão mais visível.",
        "Imagem mais limpa. Em 0, sem grão."),
    "grain_size" to ParamText("Tamanho do grão",
        "O tamanho do grão, medido numa foto de 4000 px.",
        "Grão maior, de filme mais sensível.",
        "Grão fino."),
    "grain_shadows" to ParamText("Grão nas sombras",
        "Quanto de grão aparece nas sombras. O máximo fica sempre nos tons médios.",
        "Mais grão nas partes escuras.",
        "Sombras mais limpas."),
    "grain_highlights" to ParamText("Grão nos claros",
        "Quanto de grão aparece nos claros. O máximo fica sempre nos tons médios.",
        "Mais grão nas partes claras.",
        "Claros mais limpos."),
    "grain_colour" to ParamText("Grão colorido",
        "Acrescenta grão de cor, além do grão de luminância.",
        "Grão com pontos coloridos.",
        "Grão só de luminância."),
)
