"""Gera as figuras SVG do deck de defesa (HTML) a partir dos CSVs das figuras PGF.

Três figuras determinísticas, sem dados por par: curva_esforco, incerteza_ordenacoes e
curva_fusoes. As funções de dados vêm dos geradores PGF (importadas, não copiadas).
`injetar` cola cada SVG entre as linhas `<!-- FIGURA:<nome> -->` e `<!-- /FIGURA:<nome> -->`
do HTML; `verificar` acusa os trechos dessincronizados.
"""

import argparse
import csv
import math
import re
import sys
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import figura_curva_esforco as pgf_curva  # noqa: E402
from scripts import figura_incerteza_ordenacoes as pgf_inc  # noqa: E402

CURVA_CSV = ROOT / "data/comparador_mesma_carga_curva.csv"
COMPARADOR_CSV = ROOT / "data/comparador_mesma_carga.csv"
ORDENACAO_CSV = ROOT / "data/ordenacao_bootstrap_o3_o1.csv"
FUSAO_CSV = ROOT / "data/fusao_robustez_bootstrap.csv"
FILAS_CSV = ROOT / "data/fusao_filas_curva.csv"
DESTINO = ROOT / "text/slides/figures"
FIGURAS = ("curva_esforco", "incerteza_ordenacoes", "curva_fusoes")

MINUS = "\u2212"
ARM = "ASR"
XMAX_FUSOES = 2522  # limite do eixo da curva das fusões (o mesmo da curva de esforço)
FILAS_FUSOES = (
    ("O1", "O1: escore do OpenRecLink"),
    ("O3", "O3: probabilidade calibrada fora da amostra"),
    ("F3", "F3: fusão de O3, O1 e O3 com MACD"),
    ("F4", "F4: fusão de O3 e O1"),
)

# Paleta de Okabe e Ito; O1 usa a cor do texto da página (linha de base).
BASE = "currentColor"
BLUE, ORANGE, GREEN, VERMILION, PURPLE = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7"
SOLID, DASHED, DOTTED, DASHDOT = "", "13 9", "0.1 8", "13 8 0.1 8"
# Traços próprios das fusões: nenhuma série O1 a O4 usa a cor nem o traço de F3 ou de F4.
SHORTDASH, DASHDOTDOT = "5 6", "13 8 0.1 8 0.1 8"
CURVE_STYLE = {  # série -> (cor, padrão de traço)
    "O1_SCORE": (BASE, SOLID), "O2_CdR": (ORANGE, DASHED),
    "O3_p_cal_ml": (BLUE, DOTTED), "O4_P_recalibrada": (GREEN, DASHDOT),
}
CURVE_LABEL = {
    "O1_SCORE": "O1: escore do OpenRecLink",
    "O2_CdR": "O2: nota final do CdR",
    "O3_p_cal_ml": "O3: probabilidade calibrada fora da amostra",
    "O4_P_recalibrada": f"O4: probabilidade recalibrada de {ARM}",
}
# Série (data-serie) de cada curva da curva de esforço.
CURVE_SERIE = {"O1_SCORE": "O1", "O2_CdR": "O2", "O3_p_cal_ml": "O3", "O4_P_recalibrada": "O4"}
META_ANOTADA = 23  # meta da anotação `meta-23` (pares verdadeiros recuperados)
FUSION_STYLE = {"O1": (BASE, SOLID), "O3": (BLUE, DOTTED), "F3": (VERMILION, SHORTDASH), "F4": (PURPLE, DASHDOTDOT)}
CONTRAST_COLOR = {"O3": BLUE, "F3": VERMILION, "F4": PURPLE}

TITLE = "Pares verdadeiros recuperados abaixo do corte, revisor perfeito"
X_AXIS_LABEL = "Revisões humanas (escala logarítmica)"
FONT_TITLE, FONT_AXIS, FONT_TICK, FONT_LEGEND, FONT_NOTE = 20, 18, 16, 16, 15
STROKE_CURVE, STROKE_FRAME = 3, 1.5

# ---------------------------------------------------------------- variante "online" (deck novo)
# Mesmos dados, mesmas cores e mesmos números da variante padrão; muda só a geometria: letra que respeita
# o piso do deck online (1,7u, 1u = 1% da largura do palco) na largura em que a figura é exibida, traços
# mais grossos, proporção mais larga e anotações de ASR em duas linhas, sem colisão. A legenda interna é
# opcional (`legenda=True`): no deck novo a legenda são as etiquetas de fila em HTML.
VARIANTES = ("padrao", "online")
PISO_LETRA_U = 1.7
LARGURA_ONLINE_U = {"curva_esforco": 56, "curva_fusoes": 56, "incerteza_ordenacoes": 88}
# Nome curto de cada fila (etiqueta "O3 · probabilidade" no deck novo) e traço da variante online.
NOME_FILA = {"O1": "escore", "O2": "nota final", "O3": "probabilidade", "O4": "recalibrada",
             "F3": "fusão com MACD", "F4": "fusão"}
STROKE_CURVE_ONLINE, STROKE_FRAME_ONLINE = 6.5, 2.5
TRACO_ONLINE = {SOLID: "", DASHED: "24 14", DOTTED: "0.1 15", DASHDOT: "24 13 0.1 13",
                SHORTDASH: "10 11", DASHDOTDOT: "24 12 0.1 12 0.1 12"}
COR_FILA = {"O1": BASE, "O2": ORANGE, "O3": BLUE, "O4": GREEN, "F3": VERMILION, "F4": PURPLE}
TRACO_FILA = {"O1": SOLID, "O2": DASHED, "O3": DOTTED, "O4": DASHDOT, "F3": SHORTDASH, "F4": DASHDOTDOT}


def fonte_minima_online(nome):
    """Menor tamanho de letra (unidades do viewBox de 1000) que respeita o piso na largura de exibição."""
    return math.ceil(PISO_LETRA_U * 1000 / LARGURA_ONLINE_U[nome])


def traco_online(serie):
    """Padrão de traço de uma fila na variante online (as etiquetas HTML do deck novo usam o mesmo)."""
    return TRACO_ONLINE[TRACO_FILA[serie]]


def fmt(value):
    text = f"{round(value, 2):.2f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def pt(number):
    """Inteiro com ponto de milhar."""
    return f"{round(number):,}".replace(",", ".")


def signed(value, plus=False):
    rounded = round(value)
    if rounded < 0:
        return MINUS + pt(-rounded)
    return ("+" if plus and rounded > 0 else "") + pt(rounded)


def serie_attr(serie):
    """Atributo `data-serie`; vazio sem série (não altera o desenho)."""
    return f' data-serie="{serie}"' if serie else ""


def text(x, y, value, size, anchor="start", weight=None, serie=None):
    extra = f' font-weight="{weight}"' if weight else ""
    anchor_attr = "" if anchor == "start" else f' text-anchor="{anchor}"'
    return (f'<text x="{fmt(x)}" y="{fmt(y)}" font-size="{size}"{anchor_attr}{extra}'
            f'{serie_attr(serie)}>'
            f'{escape(value)}</text>')


def line_path(d, color, width, dash=SOLID, extra=""):
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}"'
            f'{dash_attr} stroke-linecap="round" stroke-linejoin="round"{extra}/>')


def svg_document(name, width, height, title, desc, body, extra=""):
    """Envelope `<svg>`; todos os ids levam o nome da figura como prefixo. `extra`: atributos da variante."""
    head = (f'<svg xmlns="http://www.w3.org/2000/svg" class="figura figura-{name}" '
            f'viewBox="0 0 {width} {height}" width="100%" role="img" '
            f'aria-labelledby="{name}-titulo {name}-desc" font-family="inherit"{extra}>')
    parts = [head, f'<title id="{name}-titulo">{escape(title)}</title>',
             f'<desc id="{name}-desc">{escape(desc)}</desc>']
    parts.extend(body)
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


# ---------------------------------------------------------------- curvas em degrau

def step_path(series, px, py):
    """Caminho em degrau: só os pontos em que a recuperação muda (colineares omitidos)."""
    d = [f"M{fmt(px(series[0][0]))},{fmt(py(series[0][1]))}"]
    last_y = series[0][1]
    for k, y in series[1:]:
        if y != last_y:
            d.append(f"H{fmt(px(k))}V{fmt(py(y))}")
            last_y = y
    d.append(f"H{fmt(px(series[-1][0]))}")
    return "".join(d)


class Frame:
    """Moldura de uma curva de esforço: eixo x logarítmico de 1 a xmax, eixo y de 0 a ymax."""
    LEFT, RIGHT, TOP, BOTTOM = 70.0, 970.0, 46.0, 290.0

    def __init__(self, xmax, ymax):
        self.xmax, self.ymax = xmax, ymax

    def px(self, k):
        return self.LEFT + (self.RIGHT - self.LEFT) * math.log10(k) / math.log10(self.xmax)

    def py(self, y):
        return self.BOTTOM - (self.BOTTOM - self.TOP) * y / self.ymax

    def axes(self, title):
        left, right, top, bottom = self.LEFT, self.RIGHT, self.TOP, self.BOTTOM
        out = [f'<rect x="{fmt(left)}" y="{fmt(top)}" width="{fmt(right - left)}" '
               f'height="{fmt(bottom - top)}" fill="none" stroke="currentColor" '
               f'stroke-width="{STROKE_FRAME}"/>']
        ticks = []
        for y in [v for v in (0, 9, 18, 27) if v < self.ymax] + [self.ymax]:
            ty = self.py(y)
            ticks.append(f"M{fmt(left - 7)},{fmt(ty)}H{fmt(left)}")
        for k in [v for v in (1, 10, 100, 1000) if v < self.xmax] + [self.xmax]:
            tx = self.px(k)
            ticks.append(f"M{fmt(tx)},{fmt(bottom)}V{fmt(bottom + 7)}")
        out.append(f'<path d="{"".join(ticks)}" fill="none" stroke="currentColor" '
                   f'stroke-width="{STROKE_FRAME}"/>')
        labels = [text(left - 12, self.py(y) + 5.5, str(y), FONT_TICK, "end")
                  for y in [v for v in (0, 9, 18, 27) if v < self.ymax] + [self.ymax]]
        labels += [text(self.px(k), bottom + 26, pt(k), FONT_TICK, "middle")
                   for k in [v for v in (1, 10, 100, 1000) if v < self.xmax] + [self.xmax]]
        labels.append(text((left + right) / 2, bottom + 52, X_AXIS_LABEL, FONT_AXIS, "middle"))
        labels.append(text(left, 26, title, FONT_TITLE, "start", "bold"))
        out.append('<g class="texto" font-family="inherit" fill="currentColor">')
        out.extend(labels)
        out.append("</g>")
        return out

    def legend(self, name, entries, col2_x, note):
        """entries: (rótulo, cor, traço, série); duas colunas, preenchidas por linha."""
        base_y = self.BOTTOM + 78
        out = ['<g class="legenda" font-family="inherit" fill="currentColor">']
        for i, (label, color, dash, serie) in enumerate(entries):
            x = self.LEFT if i % 2 == 0 else col2_x
            y = base_y + (i // 2) * 28
            out.append(f'<g class="legenda-item"{serie_attr(serie)}>')
            out.append(line_path(f"M{fmt(x)},{fmt(y)}H{fmt(x + 56)}", color, STROKE_CURVE, dash))
            out.append(text(x + 68, y + 5.5, label, FONT_LEGEND))
            out.append("</g>")
        rows = (len(entries) + 1) // 2
        out.append(text((self.LEFT + self.RIGHT) / 2, base_y + (rows - 1) * 28 + 32, note, FONT_NOTE, "middle"))
        out.append("</g>")
        return out


def first_k_at(points, target):
    """Menor k em que a série em degrau alcança `target` pares verdadeiros."""
    for k, y in points:
        if y >= target:
            return k
    raise ValueError(f"A série não alcança {target} pares verdadeiros")


def meta_annotation(frame, series, goal=META_ANOTADA):
    """Grupo `data-anotacao="meta-<goal>"`: guia horizontal e marcas de O3 e de O1 lidas das séries."""
    by_name = dict(series)
    marks = [(CURVE_SERIE[name], first_k_at(by_name[name], goal), name)
             for name in ("O3_p_cal_ml", "O1_SCORE")]
    right = frame.px(max(k for _, k, _ in marks))
    gy = frame.py(goal)
    out = [f'<g class="anotacao" data-anotacao="meta-{goal}" font-family="inherit">',
           f'<path d="M{fmt(frame.LEFT)},{fmt(gy)}H{fmt(right)}" fill="none" stroke="currentColor" '
           f'stroke-width="{STROKE_FRAME}" stroke-opacity="0.55" stroke-dasharray="6 5"/>']
    for serie, k, name in marks:
        color = CURVE_STYLE[name][0]
        x = frame.px(k)
        out.append(line_path(f"M{fmt(x)},{fmt(gy)}V{fmt(frame.BOTTOM)}", color, STROKE_FRAME,
                             "6 5", serie_attr(serie)))
        anchor, dx = ("end", -6) if serie == "O3" else ("start", 6)
        out.append(f'<text x="{fmt(x + dx)}" y="{fmt(frame.BOTTOM - 8)}" font-size="{FONT_NOTE}" '
                   f'text-anchor="{anchor}" fill="currentColor"{serie_attr(serie)}>{pt(k)}</text>')
    out.append("</g>")
    return out


def _series_curva(curve_rows):
    series = [(name, pgf_curva.curve_series(curve_rows, name)) for name, *_ in pgf_curva.ORDERS]
    if len({points[-1][0] for _, points in series}) != 1:
        raise ValueError("As ordenações precisam do mesmo limite de k")
    return series


def _pontos_asr(comparator_rows):
    """Pontos do arranjo ASR (vigilância e confirmação): (rótulo curto, k, pares, falsos positivos, LLM)."""
    asr = {}
    for mode, short in (("vigilancia", "vig."), ("confirmacao", "conf.")):
        matches = [r for r in comparator_rows if r["ordenacao"] == "O3_p_cal_ml"
                   and r["modo"] == mode and r["carga"] == "K1_humana"]
        if len(matches) != 1:
            raise ValueError(f"{ARM} sem ponto único: {mode}")
        row = matches[0]
        asr[mode] = (short, int(row["P_pares_humano"]), int(row["P_par2_recuperados"]),
                     row["P_fp"], row["P_pares_llm"])
    return asr


def render_curva_esforco(curve_rows, comparator_rows, anotacoes=False, variante="padrao", legenda=None):
    if variante == "online":
        return render_curva_esforco_online(curve_rows, comparator_rows, anotacoes=anotacoes,
                                           legenda=bool(legenda))
    if variante != "padrao":
        raise ValueError(f"Variante desconhecida: {variante}")
    series = _series_curva(curve_rows)
    xmax = series[0][1][-1][0]
    ymax = max(y for _, points in series for _, y in points)
    frame = Frame(xmax, ymax)
    body = frame.axes(TITLE)
    body.append('<g class="curvas">')
    for name, points in series:
        color, dash = CURVE_STYLE[name]
        body.append(line_path(step_path(points, frame.px, frame.py), color, STROKE_CURVE, dash,
                              serie_attr(CURVE_SERIE[name])))
    body.append("</g>")
    if anotacoes:
        body.extend(meta_annotation(frame, series))
    asr = _pontos_asr(comparator_rows)
    body.append('<g class="asr" font-family="inherit">')
    for mode, (short, k, y, fp, llm) in asr.items():
        body.append(f'<g data-serie="ASR" data-modo="{mode}">')
        cx, cy = frame.px(k), frame.py(y)
        label = f"{ARM} {short}: ({k}, {y}), {fp} falsos positivos, +{llm} LLM"
        if mode == "vigilancia":  # texto à esquerda e acima do ponto
            tx, ty, anchor = cx - 30, cy - 26, "end"
            conn = f"M{fmt(cx)},{fmt(cy)}L{fmt(tx + 6)},{fmt(ty + 6)}"
        else:  # texto na região livre, abaixo das curvas e à direita do ponto
            tx, ty, anchor = 560.0, frame.BOTTOM - 40, "start"
            conn = f"M{fmt(cx)},{fmt(cy)}L{fmt(tx - 8)},{fmt(ty - 5)}"
        body.append(line_path(conn, VERMILION, 1.5))
        body.append(f'<circle cx="{fmt(cx)}" cy="{fmt(cy)}" r="6.5" fill="{VERMILION}"/>')
        body.append(f'<text x="{fmt(tx)}" y="{fmt(ty)}" font-size="{FONT_LEGEND}" '
                    f'text-anchor="{anchor}" fill="currentColor">{escape(label)}</text>')
        body.append("</g>")
    body.append("</g>")
    entries = [(CURVE_LABEL[name], *CURVE_STYLE[name], CURVE_SERIE[name])
               for name, *_ in pgf_curva.ORDERS]
    body.extend(frame.legend("curva_esforco", entries, 540.0, f"Eixo limitado a {pt(xmax)} revisões"))
    vig, conf = asr["vigilancia"], asr["confirmacao"]
    desc = (f"Curvas em degrau do número de pares verdadeiros recuperados abaixo do corte, de 0 a {ymax}, "
            f"conforme as revisões humanas, de 1 a {pt(xmax)} em escala logarítmica, para as ordenações "
            f"O1 (escore do OpenRecLink), O2 (nota final do CdR), O3 (probabilidade calibrada fora da "
            f"amostra) e O4 (probabilidade recalibrada de {ARM}), com revisor perfeito. Dois pontos "
            f"marcam o arranjo {ARM}: vigilância, {vig[2]} pares verdadeiros com {vig[1]} revisões, "
            f"{vig[3]} falsos positivos e {vig[4]} pares avaliados pelo LLM; confirmação, "
            f"{conf[2]} pares verdadeiros com {conf[1]} revisões, {conf[3]} falsos positivos e "
            f"{conf[4]} pares avaliados pelo LLM.")
    return svg_document("curva_esforco", 1000, 440, TITLE, desc, body)


# ---------------------------------------------------------------- curva das fusões

def load_filas(rows, xmax=XMAX_FUSOES):
    """Séries (k, pares verdadeiros acumulados) por fila, até xmax."""
    wanted = {name for name, _ in FILAS_FUSOES}
    series = {name: [] for name in wanted}
    for row in rows:
        name = row["fila"]
        if name not in wanted:
            continue
        k, value = int(row["k"]), float(row["par2_acumulados"])
        if value != int(value):
            raise ValueError(f"Valor não inteiro na fila {name}, k={k}")
        if k <= xmax:
            series[name].append((k, int(value)))
    for name in sorted(wanted):
        if not series[name]:
            raise ValueError(f"Fila ausente: {name}")
    return series


def first_k_reaching(rows, name, target):
    for row in rows:
        if row["fila"] == name and float(row["par2_acumulados"]) >= target:
            return int(row["k"])
    return None


def validate_filas(series, xmax):
    for name, points in series.items():
        points.sort()
        if [k for k, _ in points] != list(range(1, len(points) + 1)):
            raise ValueError(f"Orçamento k não contínuo ou duplicado: {name}")
        if len(points) < xmax:
            raise ValueError(f"Fila {name} termina antes de k = {xmax}")
        if any(b[1] < a[1] for a, b in zip(points, points[1:])):
            raise ValueError(f"Recuperação não monotônica: {name}")
        if points[0][1] < 0:
            raise ValueError(f"Valores inválidos: {name}")


def render_curva_fusoes(fila_rows, xmax=XMAX_FUSOES, variante="padrao", legenda=None):
    """fila_rows: iterável de dicts com `fila`, `k`, `par2_acumulados`."""
    if variante == "online":
        return render_curva_fusoes_online(fila_rows, xmax=xmax, legenda=bool(legenda))
    if variante != "padrao":
        raise ValueError(f"Variante desconhecida: {variante}")
    fila_rows = list(fila_rows)
    series = load_filas(fila_rows, xmax)
    validate_filas(series, xmax)
    ymax = max(y for points in series.values() for _, y in points)
    frame = Frame(xmax, ymax)
    body = frame.axes(TITLE)
    body.append('<g class="curvas">')
    for name, _ in FILAS_FUSOES:
        color, dash = FUSION_STYLE[name]
        body.append(line_path(step_path(series[name], frame.px, frame.py), color, STROKE_CURVE, dash,
                              serie_attr(name)))
    body.append("</g>")
    entries = [(label, *FUSION_STYLE[name], name) for name, label in FILAS_FUSOES]
    note = f"Eixo limitado a {pt(xmax)} revisões"
    outside = [name for name, _ in FILAS_FUSOES if series[name][-1][1] < ymax]
    if outside:
        parts = []
        for name in outside:
            reach_k = first_k_reaching(fila_rows, name, ymax)
            if reach_k is not None:
                parts.append(f"{name} chega aos {ymax} pares verdadeiros em {pt(reach_k)} revisões")
        if parts:
            note += "; " + "; ".join(parts)
    body.extend(frame.legend("curva_fusoes", entries, 520.0, note))
    ref = 96  # ponto de leitura do texto da tese (revisões do arranjo de vigilância)
    desc = (f"Curvas em degrau do número de pares verdadeiros recuperados abaixo do corte, de 0 a {ymax}, "
            f"conforme as revisões humanas, de 1 a {pt(xmax)} em escala logarítmica, para as ordenações "
            f"O1 (escore do OpenRecLink), O3 (probabilidade calibrada fora da amostra), F3 (fusão de O3, "
            f"O1 e O3 com MACD) e F4 (fusão de O3 e O1), com revisor perfeito.")
    if ref <= xmax:
        at = {n: dict(series[n])[ref] for n in series}
        desc += (f" Com {ref} revisões, O1 recupera {at['O1']}, O3 {at['O3']}, F3 {at['F3']} "
                 f"e F4 {at['F4']}.")
    return svg_document("curva_fusoes", 1000, 440, TITLE, desc, body)


# ---------------------------------------------------------------- incerteza

PANEL_TOP, PANEL_HEIGHT = 44.0, 170.0
PANEL_LEFT, PANEL_RIGHT, PANEL_GAP = 66.0, 984.0, 40.0
CI_STROKE, TICK_HALF = 3.5, 8.0
MARKER_R = 7.0
ARROW_LEN, ARROW_HALF = 16.0, 8.0
ARROW_ROOM = 0.14  # fração do intervalo do eixo reservada do lado truncado


def render_incerteza(ordenacao_rows, fusao_rows, variante="padrao"):
    if variante == "online":
        return render_incerteza_online(ordenacao_rows, fusao_rows)
    if variante != "padrao":
        raise ValueError(f"Variante desconhecida: {variante}")
    panels = pgf_inc.load_panels(ordenacao_rows, fusao_rows)
    count = len(panels)
    width = (PANEL_RIGHT - PANEL_LEFT - (count - 1) * PANEL_GAP) / count
    bottom = PANEL_TOP + PANEL_HEIGHT
    n_rows = len(pgf_inc.CONTRASTS)
    row_y = [PANEL_TOP + PANEL_HEIGHT * (i + 1) / (n_rows + 1) for i in range(n_rows)]
    all_graphics = []
    all_labels = []
    row_labels = []  # rótulos das linhas (séries), fora dos painéis
    desc_parts = []
    for index, (goal, rows) in enumerate(panels):
        graphics = []
        labels = []
        x0 = PANEL_LEFT + index * (width + PANEL_GAP)
        values = [data for _, _, data in rows]
        truncated = pgf_inc.truncated_limits(values)
        low, high = pgf_inc.axis_range(values, truncated)
        step = pgf_inc.nice_step(high - low)
        # folga para a seta: o limite truncado não pode encostar no marcador da mediana
        axis_low, axis_high = low, high  # os rótulos ficam dentro da faixa original
        room = ARROW_ROOM * (high - low)
        if any(j == 2 for _, j in truncated):
            high += room
        if any(j == 0 for _, j in truncated):
            low -= room

        def px(value, low=low, high=high, x0=x0):
            return x0 + width * (min(max(value, low), high) - low) / (high - low)

        labels.append(text(x0 + width / 2, PANEL_TOP - 14, f"Meta de {goal} pares verdadeiros",
                           FONT_AXIS, "middle", "bold"))
        graphics.append(f'<rect x="{fmt(x0)}" y="{fmt(PANEL_TOP)}" width="{fmt(width)}" '
                        f'height="{fmt(PANEL_HEIGHT)}" fill="none" stroke="currentColor" '
                        f'stroke-width="{STROKE_FRAME}"/>')
        ticks = []
        tick = math.ceil(axis_low / step)
        while tick * step <= axis_high:
            tx = px(tick * step)
            ticks.append(f"M{fmt(tx)},{fmt(bottom)}V{fmt(bottom + 7)}")
            labels.append(text(tx, bottom + 26, signed(tick * step), FONT_TICK, "middle"))
            tick += 1
        graphics.append(f'<path d="{"".join(ticks)}" fill="none" stroke="currentColor" '
                        f'stroke-width="{STROKE_FRAME}"/>')
        zero = px(0)
        graphics.append(f'<path d="M{fmt(zero)},{fmt(PANEL_TOP)}V{fmt(bottom)}" fill="none" '
                        f'stroke="currentColor" stroke-width="{STROKE_FRAME}" stroke-opacity="0.55" '
                        f'stroke-dasharray="6 5"/>')
        summary = []
        for i, (label, (median, lo, hi)) in enumerate((r[0], r[2]) for r in rows):
            y = row_y[i]
            color = CONTRAST_COLOR[label]
            sa = serie_attr(label)
            graphics.append(f'<path d="M{fmt(px(lo))},{fmt(y)}H{fmt(px(hi))}" fill="none" '
                            f'stroke="{color}" stroke-width="{CI_STROKE}" stroke-linecap="butt"{sa}/>')
            for j, edge in ((0, lo), (2, hi)):
                ex = px(edge)
                if (i, j) in truncated:
                    sign = 1 if j == 2 else -1
                    back = ex - sign * ARROW_LEN
                    graphics.append(f'<path d="M{fmt(ex)},{fmt(y)}L{fmt(back)},{fmt(y - ARROW_HALF)}'
                                    f'L{fmt(back)},{fmt(y + ARROW_HALF)}Z" fill="{color}"{sa}/>')
                    anchor = "end" if j == 2 else "start"
                    labels.append(text(ex - sign * 6, y - 15, "até " + signed(edge, plus=True),
                                       FONT_NOTE, anchor, serie=label))
                else:
                    graphics.append(f'<path d="M{fmt(ex)},{fmt(y - TICK_HALF)}V{fmt(y + TICK_HALF)}" '
                                    f'fill="none" stroke="{color}" stroke-width="{STROKE_CURVE}"{sa}/>')
            if pgf_inc.marker_filled(hi):
                graphics.append(f'<circle cx="{fmt(px(median))}" cy="{fmt(y)}" r="{MARKER_R}" '
                                f'fill="{color}" stroke="{color}" stroke-width="{STROKE_CURVE}" '
                                f'class="cheio"{sa}/>')
            else:
                graphics.append(f'<circle cx="{fmt(px(median))}" cy="{fmt(y)}" r="{MARKER_R}" '
                                f'fill="#ffffff" stroke="{color}" stroke-width="{STROKE_CURVE}" '
                                f'class="vazado"{sa}/>')
            if index == 0:
                row_labels.append(text(x0 - 10, y + 5.5, label, FONT_AXIS, "end", serie=label))
            summary.append(f"{label}, mediana {signed(median)}, IC 95% de {signed(lo)} a {signed(hi)}"
                           + (" (marcador cheio)" if pgf_inc.marker_filled(hi) else " (marcador vazado)"))
        desc_parts.append(f"Meta de {goal} pares verdadeiros: " + "; ".join(summary) + ".")
        all_graphics.append(f'<g data-painel="{goal}">')
        all_graphics.extend(graphics)
        all_graphics.append("</g>")
        all_labels.append(f'<g data-painel="{goal}">')
        all_labels.extend(labels)
        all_labels.append("</g>")
    height = 290
    labels = row_labels + all_labels
    labels.append(text((PANEL_LEFT + PANEL_RIGHT) / 2, bottom + 62, pgf_inc.AXIS_LABEL.replace("\\%", "%"),
                       FONT_AXIS, "middle"))
    style = (f'<style>.figura-incerteza_ordenacoes .vazado{{fill:var(--figura-fundo,#ffffff)}}</style>')
    title = "Diferença de revisões frente a O1, por meta de pares verdadeiros"
    desc = ("Três painéis, um por meta de pares verdadeiros recuperados abaixo do corte, com a mediana e o "
            "intervalo de confiança de 95% da diferença de revisões humanas de O3, F3 e F4 frente a O1; "
            "valores negativos indicam menos revisões que O1. Marcador cheio quando o intervalo inteiro "
            "fica abaixo de zero. " + " ".join(desc_parts))
    body = [style] + all_graphics
    body.append('<g class="texto" font-family="inherit" fill="currentColor">')
    body.extend(labels)
    body.append("</g>")
    return svg_document("incerteza_ordenacoes", 1000, height, title, desc, body)


# ---------------------------------------------------------------- variante online

def _extra_online(nome):
    return f' data-variante="online" data-largura-u="{LARGURA_ONLINE_U[nome]}"'


class FrameOnline(Frame):
    """Moldura da variante online (viewBox 1000 x ALTURA): mesma escala, margens para letra maior.

    O título vira legenda do eixo y, numa linha acima da moldura; os rótulos dos eixos usam `fonte`."""
    LEFT, RIGHT, TOP, BOTTOM = 76.0, 948.0, 70.0, 500.0
    ALTURA = 600

    def __init__(self, xmax, ymax, fonte):
        super().__init__(xmax, ymax)
        self.fonte = fonte

    def _ticks_y(self):
        return [v for v in (0, 9, 18, 27) if v < self.ymax] + [self.ymax]

    def _ticks_x(self):
        return [v for v in (1, 10, 100, 1000) if v < self.xmax] + [self.xmax]

    def axes(self, title):
        f = self.fonte
        left, right, top, bottom = self.LEFT, self.RIGHT, self.TOP, self.BOTTOM
        out = [f'<rect x="{fmt(left)}" y="{fmt(top)}" width="{fmt(right - left)}" '
               f'height="{fmt(bottom - top)}" fill="none" stroke="currentColor" '
               f'stroke-width="{STROKE_FRAME_ONLINE}"/>']
        ticks = [f"M{fmt(left - 10)},{fmt(self.py(y))}H{fmt(left)}" for y in self._ticks_y()]
        ticks += [f"M{fmt(self.px(k))},{fmt(bottom)}V{fmt(bottom + 10)}" for k in self._ticks_x()]
        out.append(f'<path d="{"".join(ticks)}" fill="none" stroke="currentColor" '
                   f'stroke-width="{STROKE_FRAME_ONLINE}"/>')
        labels = [text(left - 16, self.py(y) + 0.36 * f, str(y), f, "end") for y in self._ticks_y()]
        labels += [text(self.px(k), bottom + f + 12, pt(k), f, "middle") for k in self._ticks_x()]
        labels.append(text((left + right) / 2, bottom + 2 * f + 26, X_AXIS_LABEL, f, "middle"))
        labels.append(text(0, f, title, f, "start", "600"))
        out.append('<g class="texto" font-family="inherit" fill="currentColor">')
        out.extend(labels)
        out.append("</g>")
        return out

    def legend(self, entries, note=None):
        """Legenda opcional, uma fila por linha, abaixo do rótulo do eixo x; devolve (partes, altura)."""
        f = self.fonte
        base_y = self.ALTURA + 0.6 * f
        out = ['<g class="legenda" font-family="inherit" fill="currentColor">']
        for i, (label, color, dash, serie) in enumerate(entries):
            y = base_y + i * 1.35 * f
            out.append(f'<g class="legenda-item"{serie_attr(serie)}>')
            out.append(line_path(f"M{fmt(self.LEFT)},{fmt(y)}H{fmt(self.LEFT + 80)}", color,
                                 STROKE_CURVE_ONLINE, TRACO_ONLINE[dash]))
            out.append(text(self.LEFT + 96, y + 0.36 * f, label, f))
            out.append("</g>")
        altura = self.ALTURA + 0.6 * f + len(entries) * 1.35 * f
        if note:
            out.append(text(self.LEFT, altura + 0.2 * f, note, f))
            altura += 1.2 * f
        out.append("</g>")
        return out, math.ceil(altura)


def _curvas_online(frame, series, estilo, serie_de):
    out = ['<g class="curvas">']
    for name, points in series:
        color, dash = estilo[name]
        out.append(line_path(step_path(points, frame.px, frame.py), color, STROKE_CURVE_ONLINE,
                             TRACO_ONLINE[dash], serie_attr(serie_de[name])))
    out.append("</g>")
    return out


def meta_annotation_online(frame, series, goal=META_ANOTADA):
    """Como `meta_annotation`, com traço e letra da variante online."""
    f = frame.fonte
    by_name = dict(series)
    marks = [(CURVE_SERIE[name], first_k_at(by_name[name], goal), name)
             for name in ("O3_p_cal_ml", "O1_SCORE")]
    right = frame.px(max(k for _, k, _ in marks))
    gy = frame.py(goal)
    out = [f'<g class="anotacao" data-anotacao="meta-{goal}" font-family="inherit">',
           f'<path d="M{fmt(frame.LEFT)},{fmt(gy)}H{fmt(right)}" fill="none" stroke="currentColor" '
           f'stroke-width="{STROKE_FRAME_ONLINE}" stroke-opacity="0.7" stroke-dasharray="10 8"/>']
    for serie, k, name in marks:
        color = CURVE_STYLE[name][0]
        x = frame.px(k)
        out.append(line_path(f"M{fmt(x)},{fmt(gy)}V{fmt(frame.BOTTOM)}", color, STROKE_FRAME_ONLINE,
                             "10 8", serie_attr(serie)))
        anchor, dx = ("end", -10) if serie == "O3" else ("start", 10)
        out.append(f'<text x="{fmt(x + dx)}" y="{fmt(frame.BOTTOM - 14)}" font-size="{f}" font-weight="600" '
                   f'text-anchor="{anchor}" fill="currentColor"{serie_attr(serie)}>{pt(k)}</text>')
    out.append("</g>")
    return out


def render_curva_esforco_online(curve_rows, comparator_rows, anotacoes=False, legenda=False):
    nome = "curva_esforco"
    f = fonte_minima_online(nome) + 2
    series = _series_curva(curve_rows)
    xmax = series[0][1][-1][0]
    ymax = max(y for _, points in series for _, y in points)
    frame = FrameOnline(xmax, ymax, f)
    body = frame.axes(TITLE)
    body.extend(_curvas_online(frame, series, CURVE_STYLE, CURVE_SERIE))
    if anotacoes:
        body.extend(meta_annotation_online(frame, series))
    asr = _pontos_asr(comparator_rows)
    body.append('<g class="asr" font-family="inherit">')
    for mode, (short, k, y, fp, llm) in asr.items():
        body.append(f'<g data-serie="ASR" data-modo="{mode}">')
        cx, cy = frame.px(k), frame.py(y)
        # só o nome do modo junto ao ponto (os números ficam no desc e no aprofundamento do deck)
        if mode == "vigilancia":  # acima e à esquerda do ponto, sobre a região vazia
            tx, anchor = cx - 24, "end"
            y2 = cy - 2 * f + 4
            conn = f"M{fmt(cx)},{fmt(cy)}L{fmt(tx + 4)},{fmt(y2 + 0.4 * f)}"
        else:  # acima do ponto, entre a guia da meta e as curvas
            tx, anchor = frame.LEFT + 16, "start"
            y2 = cy - 2.2 * f
            conn = f"M{fmt(cx)},{fmt(cy)}V{fmt(y2 + 0.45 * f)}"
        body.append(line_path(conn, VERMILION, STROKE_FRAME_ONLINE))
        body.append(f'<circle cx="{fmt(cx)}" cy="{fmt(cy)}" r="11" fill="{VERMILION}"/>')
        body.append(f'<text x="{fmt(tx)}" y="{fmt(y2)}" font-size="{f}" font-weight="600" '
                    f'text-anchor="{anchor}" fill="currentColor">{escape(f"{ARM} {short}")}</text>')
        body.append("</g>")
    body.append("</g>")
    altura = frame.ALTURA
    if legenda:
        entries = [(CURVE_LABEL[name], *CURVE_STYLE[name], CURVE_SERIE[name]) for name, *_ in pgf_curva.ORDERS]
        partes, altura = frame.legend(entries, f"Eixo limitado a {pt(xmax)} revisões")
        body.extend(partes)
    vig, conf = asr["vigilancia"], asr["confirmacao"]
    desc = (f"Curvas em degrau do número de pares verdadeiros recuperados abaixo do corte, de 0 a {ymax}, "
            f"conforme as revisões humanas, de 1 a {pt(xmax)} em escala logarítmica, para as ordenações "
            f"O1 (escore do OpenRecLink), O2 (nota final do CdR), O3 (probabilidade calibrada fora da "
            f"amostra) e O4 (probabilidade recalibrada de {ARM}), com revisor perfeito. Dois pontos "
            f"marcam o arranjo {ARM}: vigilância, {vig[2]} pares verdadeiros com {vig[1]} revisões, "
            f"{vig[3]} falsos positivos e {vig[4]} pares avaliados pelo LLM; confirmação, "
            f"{conf[2]} pares verdadeiros com {conf[1]} revisões, {conf[3]} falsos positivos e "
            f"{conf[4]} pares avaliados pelo LLM.")
    return svg_document(nome, 1000, altura, TITLE, desc, body, _extra_online(nome))


def render_curva_fusoes_online(fila_rows, xmax=XMAX_FUSOES, legenda=False):
    nome = "curva_fusoes"
    f = fonte_minima_online(nome) + 2
    fila_rows = list(fila_rows)
    series = load_filas(fila_rows, xmax)
    validate_filas(series, xmax)
    ymax = max(y for points in series.values() for _, y in points)
    frame = FrameOnline(xmax, ymax, f)
    body = frame.axes(TITLE)
    body.extend(_curvas_online(frame, [(name, series[name]) for name, _ in FILAS_FUSOES], FUSION_STYLE,
                               {name: name for name, _ in FILAS_FUSOES}))
    partes_nota = []
    for name in [n for n, _ in FILAS_FUSOES if series[n][-1][1] < ymax]:
        reach_k = first_k_reaching(fila_rows, name, ymax)
        if reach_k is not None:
            partes_nota.append((f"{name} chega aos {ymax} pares verdadeiros", f"em {pt(reach_k)} revisões", name))
    altura = frame.ALTURA
    if legenda:
        entries = [(label, *FUSION_STYLE[name], name) for name, label in FILAS_FUSOES]
        nota = "; ".join(f"{a} {b}" for a, b, _ in partes_nota) or None
        partes, altura = frame.legend(entries, nota)
        body.extend(partes)
    else:  # sem legenda: a chegada fora do eixo fica na região vazia, em cima e à esquerda
        body.append('<g class="nota" font-family="inherit" fill="currentColor">')
        y = frame.TOP + 1.9 * f
        for a, b, name in partes_nota:
            for linha in (a, b):
                body.append(text(frame.LEFT + 16, y, linha, f, "start", serie=name))
                y += 1.2 * f
        body.append("</g>")
    ref = 96
    desc = (f"Curvas em degrau do número de pares verdadeiros recuperados abaixo do corte, de 0 a {ymax}, "
            f"conforme as revisões humanas, de 1 a {pt(xmax)} em escala logarítmica, para as ordenações "
            f"O1 (escore do OpenRecLink), O3 (probabilidade calibrada fora da amostra), F3 (fusão de O3, "
            f"O1 e O3 com MACD) e F4 (fusão de O3 e O1), com revisor perfeito.")
    if ref <= xmax:
        at = {n: dict(series[n])[ref] for n in series}
        desc += (f" Com {ref} revisões, O1 recupera {at['O1']}, O3 {at['O3']}, F3 {at['F3']} "
                 f"e F4 {at['F4']}.")
    return svg_document(nome, 1000, altura, TITLE, desc, body, _extra_online(nome))


def _passo_legivel(step, unidades_por_valor, minimo):
    """Menor múltiplo "redondo" do passo cujos rótulos ficam a pelo menos `minimo` unidades."""
    for fator in (1, 2, 5, 10, 20, 50, 100):
        if step * fator * unidades_por_valor >= minimo:
            return step * fator
    return step * 100


def render_incerteza_online(ordenacao_rows, fusao_rows):
    nome = "incerteza_ordenacoes"
    f = fonte_minima_online(nome) + 4
    panels = pgf_inc.load_panels(ordenacao_rows, fusao_rows)
    count = len(panels)
    left, right, gap, top = 262.0, 994.0, 30.0, 86.0
    width = (right - left - (count - 1) * gap) / count
    n_rows = len(pgf_inc.CONTRASTS)
    altura_painel = 70.0 * n_rows
    bottom = top + altura_painel
    row_y = [top + altura_painel * (i + 1) / (n_rows + 1) for i in range(n_rows)]
    ci_stroke, tick_half, r, arrow_len, arrow_half = 8.0, 17.0, 15.0, 28.0, 15.0
    graficos, rotulos, rotulos_linha, desc_parts = [], [], [], []
    for index, (goal, rows) in enumerate(panels):
        graphics, labels = [], []
        x0 = left + index * (width + gap)
        values = [data for _, _, data in rows]
        truncated = pgf_inc.truncated_limits(values)
        low, high = pgf_inc.axis_range(values, truncated)
        step = pgf_inc.nice_step(high - low)
        axis_low, axis_high = low, high
        room = ARROW_ROOM * (high - low)
        if any(j == 2 for _, j in truncated):
            high += room
        if any(j == 0 for _, j in truncated):
            low -= room

        def px(value, low=low, high=high, x0=x0):
            return x0 + width * (min(max(value, low), high) - low) / (high - low)

        step = _passo_legivel(step, width / (high - low), 3.6 * f)
        labels.append(text(x0 + width / 2, top - 1.25 * f - 10, f"Meta de {goal}", f, "middle", "600"))
        labels.append(text(x0 + width / 2, top - 10, "pares verdadeiros", f, "middle"))
        graphics.append(f'<rect x="{fmt(x0)}" y="{fmt(top)}" width="{fmt(width)}" height="{fmt(altura_painel)}" '
                        f'fill="none" stroke="currentColor" stroke-width="{STROKE_FRAME_ONLINE}"/>')
        ticks = []
        tick = math.ceil(axis_low / step)
        while tick * step <= axis_high:
            tx = px(tick * step)
            ticks.append(f"M{fmt(tx)},{fmt(bottom)}V{fmt(bottom + 10)}")
            labels.append(text(tx, bottom + f + 10, signed(tick * step), f, "middle"))
            tick += 1
        graphics.append(f'<path d="{"".join(ticks)}" fill="none" stroke="currentColor" '
                        f'stroke-width="{STROKE_FRAME_ONLINE}"/>')
        zero = px(0)
        graphics.append(f'<path d="M{fmt(zero)},{fmt(top)}V{fmt(bottom)}" fill="none" stroke="currentColor" '
                        f'stroke-width="{STROKE_FRAME_ONLINE}" stroke-opacity="0.6" stroke-dasharray="8 6"/>')
        summary = []
        for i, (label, (median, lo, hi)) in enumerate((rw[0], rw[2]) for rw in rows):
            y = row_y[i]
            color = CONTRAST_COLOR[label]
            sa = serie_attr(label)
            graphics.append(f'<path d="M{fmt(px(lo))},{fmt(y)}H{fmt(px(hi))}" fill="none" '
                            f'stroke="{color}" stroke-width="{ci_stroke}" stroke-linecap="butt"{sa}/>')
            for j, edge in ((0, lo), (2, hi)):
                ex = px(edge)
                if (i, j) in truncated:
                    sign = 1 if j == 2 else -1
                    back = ex - sign * arrow_len
                    graphics.append(f'<path d="M{fmt(ex)},{fmt(y)}L{fmt(back)},{fmt(y - arrow_half)}'
                                    f'L{fmt(back)},{fmt(y + arrow_half)}Z" fill="{color}"{sa}/>')
                    # halo por atributos de apresentação (sem <style>): o deck online tem um único <style>
                    labels.append(text(ex - sign * (arrow_len + 10), y - r - 0.45 * f, "até " + signed(edge, plus=True),
                                       f, "end" if j == 2 else "start", serie=label)
                                  .replace("<text ", '<text class="halo" stroke="#ffffff" stroke-width="8" '
                                           'paint-order="stroke" stroke-linejoin="round" ', 1))
                else:
                    graphics.append(f'<path d="M{fmt(ex)},{fmt(y - tick_half)}V{fmt(y + tick_half)}" '
                                    f'fill="none" stroke="{color}" stroke-width="5"{sa}/>')
            cheio = pgf_inc.marker_filled(hi)
            graphics.append(f'<circle cx="{fmt(px(median))}" cy="{fmt(y)}" r="{fmt(r)}" '
                            f'fill="{color if cheio else "#ffffff"}" stroke="{color}" stroke-width="5" '
                            f'class="{"cheio" if cheio else "vazado"}"{sa}/>')
            if index == 0:
                # rótulo em cor de texto (F3 e F4 não têm contraste de texto); a linha do IC leva a cor da série
                rotulos_linha.append(text(left - 16, y + 0.36 * f, f"{label} · {NOME_FILA[label]}", f, "end")
                                     .replace("<text ", f'<text data-rotulo="{label}" ', 1))
            summary.append(f"{label}, mediana {signed(median)}, IC 95% de {signed(lo)} a {signed(hi)}"
                           + (" (marcador cheio)" if cheio else " (marcador vazado)"))
        desc_parts.append(f"Meta de {goal} pares verdadeiros: " + "; ".join(summary) + ".")
        graficos.append(f'<g data-painel="{goal}">')
        graficos.extend(graphics)
        graficos.append("</g>")
        rotulos.append(f'<g data-painel="{goal}">')
        rotulos.extend(labels)
        rotulos.append("</g>")
    eixo_y = bottom + 2 * f + 30
    labels = rotulos_linha + rotulos
    labels.append(text((left + right) / 2, eixo_y, pgf_inc.AXIS_LABEL.replace("\\%", "%"), f, "middle"))
    title = "Diferença de revisões frente a O1, por meta de pares verdadeiros"
    desc = ("Três painéis, um por meta de pares verdadeiros recuperados abaixo do corte, com a mediana e o "
            "intervalo de confiança de 95% da diferença de revisões humanas de O3, F3 e F4 frente a O1; "
            "valores negativos indicam menos revisões que O1. Marcador cheio quando o intervalo inteiro "
            "fica abaixo de zero. " + " ".join(desc_parts))
    body = list(graficos)  # sem <style>: o vazado já tem fill="#ffffff" e o deck o fixa em --cor-fundo
    body.append('<g class="texto" font-family="inherit" fill="currentColor">')
    body.extend(labels)
    body.append("</g>")
    return svg_document(nome, 1000, math.ceil(eixo_y + 0.4 * f), title, desc, body, _extra_online(nome))


# ---------------------------------------------------------------- arquivos e HTML

def stream_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def render_all(curva=CURVA_CSV, comparador=COMPARADOR_CSV, ordenacao=ORDENACAO_CSV,
               fusao=FUSAO_CSV, filas=FILAS_CSV, anotacoes=False, variante="padrao", legenda=None):
    """`anotacoes=True` acrescenta os grupos `data-anotacao` (deck novo); o deck antigo não os leva.

    `variante="online"`: geometria do deck novo (letra no piso de 1,7u na largura `LARGURA_ONLINE_U`,
    traços mais grossos, sem legenda interna salvo `legenda=True`). A saída padrão não muda."""
    if variante not in VARIANTES:
        raise ValueError(f"Variante desconhecida: {variante}")
    extra = {} if variante == "padrao" else {"variante": variante, "legenda": legenda}
    return {
        "curva_esforco": render_curva_esforco(pgf_curva.read_rows(curva), pgf_curva.read_rows(comparador),
                                              anotacoes=anotacoes, **extra),
        "incerteza_ordenacoes": render_incerteza(pgf_inc.read_rows(ordenacao), pgf_inc.read_rows(fusao),
                                                 **({"variante": variante} if extra else {})),
        "curva_fusoes": render_curva_fusoes(list(stream_rows_filtered(filas)), **extra),
    }


def stream_rows_filtered(path):
    """Linhas das filas de interesse, lidas em fluxo (o CSV completo tem centenas de milhares)."""
    wanted = {name for name, _ in FILAS_FUSOES}
    for row in stream_rows(path):
        if row["fila"] in wanted:
            yield row


def generate(destino=DESTINO, **paths):
    """Grava os SVG; `paths` aceita também `anotacoes` (padrão False)."""
    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    written = []
    for name, content in render_all(**paths).items():
        target = destino / f"{name}.svg"
        target.write_bytes(content.encode("utf-8"))
        written.append(target)
    return written


def _block_pattern(name):
    return re.compile(rf"(?P<open>^[ \t]*<!-- FIGURA:{re.escape(name)} -->[ \t]*\r?\n)"
                      rf"(?P<body>.*?)"
                      rf"(?P<close>^[ \t]*<!-- /FIGURA:{re.escape(name)} -->)",
                      re.MULTILINE | re.DOTALL)


def _find_block(html, name):
    """Casamento do bloco da figura, None se não há marcadores; ValueError se estiver malformado."""
    opens = re.findall(rf"<!-- FIGURA:{re.escape(name)} -->", html)
    closes = re.findall(rf"<!-- /FIGURA:{re.escape(name)} -->", html)
    if not opens and not closes:
        return None
    match = _block_pattern(name).search(html)
    if len(opens) != 1 or len(closes) != 1 or match is None:
        raise ValueError(f"Marcadores da figura {name} malformados: abertura sem fechamento, "
                         "duplicados ou fora de linha própria")
    return match


def _read_html(html_path):
    return Path(html_path).read_bytes().decode("utf-8")


def injetar(html_path, svgs=None):
    """Substitui o conteúdo entre os marcadores de cada figura; devolve as figuras injetadas."""
    svgs = svgs if svgs is not None else render_all()
    html = _read_html(html_path)
    eol = "\r\n" if "\r\n" in html else "\n"
    injected = []
    for name in FIGURAS:
        match = _find_block(html, name)
        if match is None:
            continue
        body = svgs[name].replace("\n", eol)
        html = html[:match.start("body")] + body + html[match.end("body"):]
        injected.append(name)
    if injected:
        Path(html_path).write_bytes(html.encode("utf-8"))
    return injected


def verificar(html_path, svgs=None):
    """Figuras com marcadores cujo conteúdo difere do gerador."""
    svgs = svgs if svgs is not None else render_all()
    html = _read_html(html_path)
    stale = []
    for name in FIGURAS:
        match = _find_block(html, name)
        if match is not None and match.group("body").replace("\r\n", "\n") != svgs[name]:
            stale.append(name)
    return stale


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--injetar", type=Path, metavar="HTML", help="Injeta os SVG entre os marcadores")
    group.add_argument("--verificar", type=Path, metavar="HTML",
                       help="Código 1 se algum trecho diferir do gerador")
    parser.add_argument("--destino", type=Path, default=DESTINO)
    parser.add_argument("--anotacoes", action="store_true",
                        help="Emite os grupos data-anotacao (deck novo); o deck antigo não os usa")
    args = parser.parse_args(argv)
    if args.injetar:
        done = injetar(args.injetar, render_all(anotacoes=args.anotacoes))
        for name in FIGURAS:
            print(f"{name}: " + ("injetada" if name in done else "marcador ausente"))
        return 0
    if args.verificar:
        stale = verificar(args.verificar, render_all(anotacoes=args.anotacoes))
        for name in stale:
            print(f"dessincronizada: {name}")
        if not stale:
            print("todas as figuras com marcador estão em sincronia")
        return 1 if stale else 0
    for path in generate(args.destino):
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
