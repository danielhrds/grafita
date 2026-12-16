package io.github.danielhrds.grafita

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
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
class ParamText(val label: String, val about: String, val up: String, val down: String, val example: String = "")

/** The core's stages, in order, as the advanced panel groups them. */
val STAGES = listOf(
    "light" to "Luz e exposição",
    "white_balance" to "Balanço de branco",
    "format" to "Formato do negativo",
    "halation" to "Halation",
    "highlights" to "Realces",
    "couplers" to "Bordas do filme",
    "lights" to "Cor das luzes",
    "finish" to "Acabamento",
    "grain" to "Grão",
)

/** The basic controls, by section. */
val SECTIONS = listOf(
    "Luz" to listOf("exposure_ev", "wb_temperature", "wb_tint", "finish_shadows", "finish_blacks", "finish_whites", "finish_mid_darken"),
    "Cor" to listOf("light_chroma", "chroma_vibrance", "finish_saturation", "finish_hue", "finish_shadow_warmth", "finish_shadow_tint", "finish_shadow_reach", "finish_shadow_protect"),
    "Filme" to listOf("halation_amount", "streak_amount", "streak_length", "streak_hue", "streak_color", "couplers_amount", "finish_soften", "grain_amount", "film_format"),
)

/**
 * Titles that split a basic section into groups, each placed before the first control of its
 * group. A control that stands alone, as the exposure, needs none.
 */
val SUBGROUPS = mapOf(
    "finish_shadows" to "Tons",
    "light_chroma" to "Geral",
    "finish_shadow_warmth" to "Sombras",
    "halation_amount" to "Halo e riscos",
    "couplers_amount" to "Textura",
    "film_format" to "Negativo",
)

fun textOf(key: String): ParamText =
    PARAM_TEXT[key]?.let { ParamText(it.label, it.about, it.up, it.down, PARAM_EXAMPLE[key].orEmpty()) }
        ?: ParamText(key, "", "", "")

/** Value as shown: units turned into what a person reads (percent of the side, kelvin). */
/** The white the camera estimated for the open photo (K, Duv); the fixed white shows it while off. */
object CameraWhite {
    var value by mutableStateOf<Pair<Float, Float>?>(null)
}

/** The automatic exposure of the shown preview (EV) and whether `auto_max_*` held it back. */
object AutoExposure {
    var value by mutableStateOf<Pair<Float, Boolean>?>(null)

    /** "auto +3,0 EV", for the exposure control; null when there is none to show. */
    fun label(): String? = value?.let { (ev, _) ->
        "auto " + (if (ev > 0f) "+" else "") + "%.1f".format(Locale.forLanguageTag("pt-BR"), ev) + " EV"
    }
}

/** Parameters picked from a few named values instead of a slider. */
val CHOICES = mapOf(
    "film_format" to listOf(24f to "Meio quadro", 36f to "35 mm", 56f to "645", 70f to "6×7", 84f to "6×9"),
)

fun formatValue(spec: ParamSpec, v: Float): String {
    CHOICES[spec.key]?.firstOrNull { kotlin.math.abs(it.first - v) < 0.01f }?.let { return it.second }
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
        "k" -> if (v > 0f) n(v, 0) + " K" else CameraWhite.value?.let { "auto " + n(it.first, 0) + " K" } ?: "desligado"
        "deg" -> (if (spec.min < 0f) sign else "") + n(v, 0) + "°"
        "side" -> n(v * 100f, 2) + " %"
        "px4k" -> n(v, 1) + " px"
        "mm" -> n(v, 0) + " mm"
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
        "Quanto da correção automática de exposição é usada.",
        "Em 1, o motor mira um brilho médio padrão.",
        "Em 0, a foto fica com a exposição gravada no DNG."),
    "auto_key" to ParamText("Brilho-alvo automático",
        "O brilho que a exposição automática procura.",
        "Todas as fotos saem mais claras.",
        "Todas as fotos saem mais escuras."),
    "auto_highlight_weight" to ParamText("Peso das luzes fortes",
        "Na medição automática, quanto o 1 % mais claro da cena conta contra a média.",
        "Protege postes e janelas: em cenas com luz forte, a foto tende a escurecer.",
        "Favorece as sombras: a foto clareia, e as luzes podem estourar."),
    "auto_max_boost_ev" to ParamText("Limite para clarear",
        "Limita quanto a exposição automática pode clarear.",
        "Noites muito escuras podem ficar bem claras.",
        "Noites continuam escuras, como foram vistas."),
    "auto_max_cut_ev" to ParamText("Limite para escurecer",
        "Limita quanto a exposição automática pode escurecer.",
        "Cenas muito claras podem ser bem escurecidas.",
        "Contraluzes e cenas claras escurecem menos."),
    "hot_pixel_sigma" to ParamText("Pixels quentes: sensibilidade",
        "Remove pontos coloridos isolados de exposições longas. 0 desliga.",
        "Remove só os pontos mais evidentes.",
        "Remove mais pontos, e pode apagar estrelas ou luzes minúsculas."),
    "hot_pixel_ratio" to ParamText("Pixels quentes: razão",
        "Quanto um ponto precisa ser mais claro que os vizinhos para contar como defeito.",
        "Só pontos muito mais claros que a vizinhança são removidos.",
        "Pontos pouco mais claros também são removidos."),
    "hot_pixel_min_exposure_s" to ParamText("Pixels quentes: a partir de",
        "A limpeza só roda em fotos com exposição igual ou maior que esse tempo.",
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
        "Em vez do branco estimado pela câmera, neutraliza sempre uma luz desta temperatura. Fotos da mesma sessão ficam iguais entre si. No mínimo, desligado: vale o branco que o celular estimou para a foto, mostrado como auto.",
        "Luzes mais frias passam a sair neutras: a foto esquenta.",
        "Luzes mais quentes passam a sair neutras: a foto esfria."),
    "wb_fixed_duv" to ParamText("Branco fixo: verde–magenta",
        "O eixo verde–magenta do branco fixo. Só atua com o branco fixo ligado. Pendente: confirmar a direção numa foto.",
        "Neutraliza uma luz deslocada para um lado do eixo verde–magenta.",
        "Neutraliza uma luz deslocada para o outro lado."),
    "halation_amount" to ParamText("Halation",
        "Um brilho avermelhado em volta das luzes fortes, como o halo do filme de cinema. Mais visível à noite, em postes, lanternas e neon.",
        "Halo mais forte em volta das luzes. Perto delas, a foto perde um pouco de contraste.",
        "Luzes com borda limpa, cara de digital. Em 0, sem halo."),
    "couplers_amount" to ParamText("Bordas do filme",
        "Na revelação, cada camada do filme freia a revelação em volta de si. Por isso, nas bordas entre claro e escuro, o lado claro fica um pouco mais claro e o escuro um pouco mais escuro, e cores vizinhas se separam mais. É o que dá ao filme textura e definição sem parecer nitidez digital. Áreas lisas, como céu e parede, não mudam. O efeito vem da simulação de cada filme; em 1, é o do próprio filme.",
        "Texturas, folhas e contornos mais marcados. Muito alto, folhagem densa pode ficar áspera.",
        "Bordas mais suaves. Em 0, desligado."),
    "couplers_radius" to ParamText("Alcance das bordas do filme",
        "Até onde o freio da revelação se espalha, em fração do lado maior da foto. O padrão corresponde a 20 micrômetros num negativo de 35 mm.",
        "Realce mais largo em volta das bordas, menos no detalhe mais fino.",
        "Realce só no detalhe mais fino."),
    "film_format" to ParamText("Formato",
        "O tamanho do negativo em que a foto teria sido feita. O grão, o halo da halation e as bordas do filme têm tamanho fixo na emulsão; num negativo maior, eles ficam menores em relação à foto inteira, e o grão também mais fraco, porque cada ponto da foto reúne mais grãos. 35 mm é o padrão; 645, 6×7 e 6×9 são formatos de filme médio (120); meio quadro é metade de um 35 mm.",
        "Negativo maior: grão mais fino e discreto, halo mais justo nas luzes, bordas do filme mais finas.",
        "Negativo menor: grão mais grosso e visível, halo mais largo."),
    "streak_amount" to ParamText("Riscos anamórficos",
        "Traços horizontais azulados saindo das luzes fortes, como os de uma lente anamórfica de cinema. É uma simulação feita a partir das luzes da própria foto: só as luzes dentro do quadro riscam. Mais visível à noite, em lâmpadas e faróis.",
        "Riscos mais fortes e mais visíveis.",
        "Riscos fracos. Em 0, sem riscos."),
    "streak_length" to ParamText("Comprimento dos riscos",
        "Até onde o risco se estende para cada lado da luz, em fração do lado maior da foto. Ele vai sumindo aos poucos.",
        "Riscos longos, que atravessam a foto.",
        "Riscos curtos, perto da luz."),
    "streak_threshold_ev" to ParamText("Luz que risca",
        "O quão forte uma luz precisa ser para riscar, em EV acima do cinza médio.",
        "Só as luzes mais fortes riscam.",
        "Luzes mais fracas também riscam; com pouco, a foto ganha uma névoa horizontal."),
    "streak_hue" to ParamText("Cor dos riscos",
        "A cor dos riscos no círculo das cores: perto de 245° é o azul clássico das lentes anamórficas, perto de 70° o âmbar, perto de 300° o roxo. O brilho do risco não muda.",
        "Gira a cor no sentido azul → roxo → rosa.",
        "Gira a cor no sentido azul → ciano → verde."),
    "streak_color" to ParamText("Força da cor",
        "O quanto o risco tem a cor escolhida em Cor dos riscos. Em 0, o risco é branco neutro; em 1, a cor cheia. O brilho do risco não muda.",
        "Riscos com a cor mais forte.",
        "Riscos mais brancos. Em 0, branco neutro."),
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
    "highlight_compress_ev" to ParamText("Comprimir a partir de",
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
    "chroma_vibrance" to ParamText("Vibração",
        "Mais cor nas cores fracas da foto, como o reflexo de uma luz numa parede ou no chão, quase sem mexer nas cores já fortes. A cor da luz que cobre a cena inteira não é reforçada.",
        "Reflexos e cores fracas mais coloridos; mais contaminação de cor local.",
        "Em 0, sem efeito."),
    "chroma_vibrance_cast" to ParamText("Vibração sem a cor da cena",
        "Em 1, a vibração mede as cores a partir da cor geral da luz da cena e só reforça o que difere dela. Em 0, mede a partir do cinza e reforça também a cor geral (uma cena amarelada fica mais amarela).",
        "Só as cores diferentes da luz da cena ganham cor.",
        "A cor geral da cena também ganha cor."),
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
    "finish_shadows" to ParamText("Sombras",
        "Clareia ou fecha as partes escuras da foto, sem mexer no preto puro nem nos claros. O efeito é maior nos tons bem escuros.",
        "Sombras mais abertas: aparece mais detalhe no escuro.",
        "Sombras mais fechadas e densas. Em 0, sem efeito."),
    "finish_blacks" to ParamText("Pretos",
        "Move o ponto do preto: para baixo, as partes mais escuras afundam até o preto puro e perdem a cor; para cima, o preto vira cinza e a foto fica lavada. Quase não mexe nos claros.",
        "Preto levantado, sombras lavadas.",
        "Escuros afundam no preto puro. Em 0, sem efeito."),
    "finish_whites" to ParamText("Brancos",
        "Move o ponto do branco: para cima, os claros e os meios-tons clareiam e os mais claros estouram no branco; para baixo, o branco fica acinzentado. Quase não mexe nas sombras.",
        "Claros mais claros; os mais fortes viram branco puro.",
        "Branco acinzentado, claros apagados. Em 0, sem efeito."),
    "finish_hue" to ParamText("Matiz",
        "Gira todas as cores da foto no círculo das cores: o azul passa para o roxo ou para o ciano, a pele para o rosa ou para o amarelo. Branco, cinza e preto não mudam.",
        "Azul puxa para o roxo, verde para o ciano, pele para o amarelo.",
        "Azul puxa para o ciano, vermelho e pele para o rosa. Em 0, sem efeito."),
    "finish_shadow_warmth" to ParamText("Calor nas sombras",
        "Amarela ou azula só as partes escuras. Com Tom nas sombras, define a cor das sombras.",
        "Sombras mais amareladas.",
        "Sombras mais azuladas."),
    "finish_shadow_tint" to ParamText("Tom nas sombras",
        "Puxa só as partes escuras para o magenta ou para o verde. Com Calor nas sombras, define a cor das sombras.",
        "Sombras mais magenta.",
        "Sombras mais verdes."),
    "finish_shadow_reach" to ParamText("Alcance da cor das sombras",
        "Até que brilho a cor das sombras chega. No padrão, só as partes escuras recebem a cor. Mais alto, ela chega aos tons médios, como numa rua de filme à noite inteira esverdeada, enquanto os brancos e as partes claras continuam neutros.",
        "A cor das sombras sobe até os tons médios.",
        "A cor fica só nos escuros."),
    "finish_shadow_protect" to ParamText("Proteger cores fortes",
        "Deixa as cores fortes fora da cor das sombras: lanternas, letreiros e placas mantêm a própria cor, e só os tons neutros ou fracos se tingem.",
        "Vermelhos e outras cores fortes ficam como estão.",
        "Em 0, a cor das sombras se soma a tudo: uma lanterna vermelha puxa para o laranja sob sombras verdes."),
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

/** A situation where the control helps, in the photographer's terms. */
private val PARAM_EXAMPLE = mapOf(
    "exposure_ev" to "Foto de rua à noite que saiu escura: suba de 0,5 a 1 EV. Os postes continuam sendo comprimidos, então não estouram junto.",
    "auto_exposure" to "Se o automático clareou demais uma noite que você queria escura, desça para 0,5: a foto fica no meio do caminho entre o DNG e a correção.",
    "auto_key" to "Se todas as suas fotos saem um pouco escuras, suba isto uma vez no preset, em vez de mexer na exposição de cada foto.",
    "auto_highlight_weight" to "Rua com um poste forte no quadro: subir evita que o automático clareie a cena até estourar o poste.",
    "auto_max_boost_ev" to "Num beco quase sem luz, um limite baixo mantém a cara de noite, em vez de a foto virar dia.",
    "auto_max_cut_ev" to "Numa contraluz de janela, um limite baixo impede que quem está na frente fique escuro demais.",
    "hot_pixel_sigma" to "Numa exposição de vários segundos, os pontinhos vermelhos ou verdes isolados no céu escuro são pixels quentes. É isso que este controle remove.",
    "hot_pixel_ratio" to "Se pontinhos coloridos fracos continuam aparecendo depois da limpeza, desça um pouco.",
    "hot_pixel_min_exposure_s" to "Com 1 s, uma foto de 1/30 s não passa pela limpeza e uma de 4 s passa.",
    "wb_adaptation" to "Sob poste de sódio, um valor um pouco abaixo de 1 deixa a rua levemente alaranjada, como a cena parecia, em vez de cinza neutro.",
    "wb_temperature" to "Foto sob LED frio que ficou azulada: suba um pouco para esquentar.",
    "wb_tint" to "Luz fluorescente que deixou a foto esverdeada: suba um pouco, em direção ao magenta.",
    "wb_fixed_kelvin" to "Uma série de fotos na mesma rua: com o branco fixo ligado, todas saem com a mesma cor, mesmo que a câmera tenha estimado brancos diferentes em cada uma.",
    "wb_fixed_duv" to "Só vale a pena quando a luz da sessão tem um desvio verde ou magenta, como certas lâmpadas fluorescentes.",
    "halation_amount" to "Num poste ou numa lanterna de carro, subir faz aparecer um halo avermelhado em volta da luz. Numa foto de dia, sem luzes fortes, quase não muda nada.",
    "couplers_amount" to "Numa árvore vista de longe, subir separa as folhas umas das outras; numa toalha, os fios ganham relevo. Num céu limpo, nada muda.",
    "film_format" to "Com o grão ligado, 6×7 deixa o céu quase liso, e meio quadro deixa o grão bem visível mesmo de longe. Sem grão, halation nem bordas do filme, não muda nada.",
    "finish_shadow_reach" to "Rua à noite com Tom nas sombras puxado para o verde: em 0,8, a calçada e o asfalto ficam verdes, e o branco de uma van continua quase branco.",
    "finish_shadow_protect" to "Com sombras verdes, em 1 as lanternas dos carros e os postes vermelhos continuam vermelhos.",
    "halation_radius" to "Com raio pequeno, o halo parece um contorno vermelho na lâmpada. Com raio grande, vira um brilho que lava a área em volta.",
    "halation_tint" to "Em postes de luz branca, subir deixa o halo alaranjado; descer deixa vermelho.",
    "highlight_compress" to "Janela clara vista de dentro de um quarto: subir segura o branco e mostra a cortina e o que há lá fora, em vez de uma mancha chapada.",
    "highlight_compress_ev" to "Valor baixo comprime até paredes iluminadas. Valor alto deixa a compressão só para lâmpadas e o sol.",
    "highlight_headroom_ev" to "Postes estourando num branco chapado: desça um pouco para achatar os realces.",
    "highlight_compress_radius" to "Valor grande trata uma janela inteira como uma luz só. Valor pequeno trata cada lâmpada separadamente.",
    "highlight_compress_edge" to "Se aparecer uma auréola escura em volta de uma janela clara, desça este controle.",
    "highlight_detail" to "Letreiro iluminado que virou um borrão branco: suba para as letras voltarem a aparecer.",
    "light_hue_keep" to "Uma placa de LED azul que saiu ciano: suba para ela voltar a ficar azul.",
    "light_chroma" to "Rua com neon e lanternas: subir deixa as luzes mais vivas sem saturar a pele nem o asfalto.",
    "light_hue_area" to "Poste laranja sobre uma parede branca: subir espalha o laranja por igual na parede em volta, com mais contaminação de cor.",
    "light_lift" to "LEDs vermelhos que parecem escuros e pesados: suba um pouco. A diferença costuma ser sutil.",
    "light_red_hue" to "Lanternas traseiras de carro que saíram rosadas: mova este controle até elas voltarem ao vermelho.",
    "light_floor" to "Um neon roxo que saiu quase cinza: suba para ele manter boa parte da cor que tinha.",
    "chroma_vibrance" to "Rua à noite com uma lanterna vermelha refletida no asfalto: subir deixa o reflexo vermelho mais visível, sem saturar a lanterna nem a pele.",
    "chroma_vibrance_cast" to "Rua toda amarela de poste em que a vibração deixou tudo mais amarelo: deixe em 1.",
    "finish_mid_darken" to "Foto noturna que parece lavada e sem peso: suba um pouco para os tons médios ficarem mais densos.",
    "finish_contrast" to "Dia nublado sem vida: suba. Foto noturna com contraste duro demais: desça.",
    "finish_pivot" to "Para dar contraste sem fechar as sombras de uma cena escura, desça um pouco o centro.",
    "finish_highlight_warmth" to "Céu e paredes claras que parecem frios demais: suba para aquecer só os claros.",
    "finish_saturation" to "Cena com cores fortes demais depois do filme: desça um pouco.",
    "finish_soften" to "Foto de celular nítida demais, com cara de digital: um pouco de suavidade aproxima do aspecto de filme.",
    "finish_soften_radius" to "Raio grande deixa um brilho difuso em volta das luzes. Raio pequeno só tira a dureza das bordas.",
    "grain_amount" to "Numa foto escura com ruído de celular, um grão leve costuma deixar o ruído menos aparente e com mais cara de filme.",
    "grain_size" to "Para lembrar um filme de ISO alto, como em fotos noturnas, use grão maior.",
    "grain_shadows" to "Se o céu escuro de uma foto noturna fica granulado demais, desça este controle.",
    "grain_highlights" to "Se paredes claras ou o céu de dia ficam granulados demais, desça este controle.",
    "grain_colour" to "Subir dá o grão colorido de filme revelado. Descer deixa o grão só em tons de cinza.",
)
