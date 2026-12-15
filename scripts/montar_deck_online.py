"""Monta o deck online da defesa (text/slides/defesa_online.html) a partir de text/slides/online/.

Montagem determinística: lê ordem.yaml, os fragmentos de quadros/ e reservas/, espinha.svg, o glossário de
text/slides/defesa.html (dl#lista-glossario, fonte única das definições) e as figuras do gerador
scripts/figuras_deck_svg.py. Escreve um HTML autossuficiente (UTF-8 sem BOM, LF).

Uso:
  python scripts/montar_deck_online.py              # escreve defesa_online.html
  python scripts/montar_deck_online.py --verificar  # compara com o arquivo em disco; sai com 1 se diferir
  python scripts/montar_deck_online.py --estrito    # exige os 50 quadros e as 26 reservas
  python scripts/montar_deck_online.py --publico --saida <pasta>/index.html   # variante pública (GitHub Pages)
"""
from __future__ import annotations

import argparse
import base64
import difflib
import html
import math
import re
import sys
import unicodedata
from html.parser import HTMLParser
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ONLINE = ROOT / "text/slides/online"
SAIDA = ROOT / "text/slides/defesa_online.html"
MAX_TERMOS_RODAPE = 3
LIMITE_TITULO_LONGO = 80  # caracteres do título acima dos quais o título passa a --fs-titulo-longo


class ErroMontagem(Exception):
    pass


# ---------------------------------------------------------------- utilidades
def slug(texto: str) -> str:
    s = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode("ascii").lower()
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")


def sem_tags(trecho: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", trecho))).strip()


def atributos(tag: str) -> dict[str, str]:
    return {m.group(1): html.unescape(m.group(2)) for m in re.finditer(r'([\w:-]+)="([^"]*)"', tag)}


def ler(caminho: Path) -> str:
    return caminho.read_text(encoding="utf-8").replace("\r\n", "\n")


# ---------------------------------------------------------------- entradas
def carregar_ordem() -> dict:
    return yaml.safe_load(ler(ONLINE / "ordem.yaml"))


class _ParserGlossario(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.dentro = False
        self.entradas: list[dict] = []
        self._cap: str | None = None
        self._atual: dict | None = None
        self._buf: list[str] = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "dl" and a.get("id") == "lista-glossario":
            self.dentro = True
        elif self.dentro and tag == "dt":
            self._atual = {"chave": a.get("data-chave", ""), "nivel": a.get("data-nivel", ""), "def": ""}
            self._cap, self._buf = "dt", []
        elif self.dentro and tag == "dd" and "def" in (a.get("class") or "").split():
            self._cap, self._buf = "def", []

    def handle_endtag(self, tag):
        if tag == "dl" and self.dentro:
            self.dentro = False
        elif self.dentro and tag == "dt" and self._atual is not None:
            texto = re.sub(r"\s+", " ", "".join(self._buf)).strip()
            self._atual["chave"] = self._atual["chave"] or texto
            self._atual["rotulo"] = texto
            self.entradas.append(self._atual)
            self._cap = None
        elif self.dentro and tag == "dd" and self._cap == "def" and self._atual is not None:
            self._atual["def"] = re.sub(r"\s+", " ", "".join(self._buf)).strip()
            self._cap = None

    def handle_data(self, data):
        if self._cap:
            self._buf.append(data)


def carregar_glossario(caminho: Path | None = None) -> dict[str, dict]:
    ordem_fonte = (caminho or ROOT / "text/slides/defesa.html")
    p = _ParserGlossario()
    p.feed(ler(ordem_fonte))
    if not p.entradas:
        raise ErroMontagem(f"glossário vazio em {ordem_fonte}")
    gl: dict[str, dict] = {}
    for e in p.entradas:
        gl[slug(e["chave"])] = e
    return gl


PASTA_PUBLICO = "publico"  # variantes de fragmento da edição pública (quadros/publico/, reservas/publico/)


def listar_fragmentos(pasta: str, prefixo: str, publico: bool = False) -> dict[str, str]:
    """Fragmentos de `pasta`. Com `publico`, cada fragmento de `pasta/publico/` com o mesmo nome substitui o da defesa
    (o conjunto de ids não muda; variante sem fragmento correspondente é erro)."""
    base = ONLINE / pasta
    saida: dict[str, str] = {}
    if base.is_dir():
        for f in sorted(base.glob(f"{prefixo}[0-9][0-9].html")):
            saida[f.stem] = ler(f)
        variantes = base / PASTA_PUBLICO
        if publico and variantes.is_dir():
            for f in sorted(variantes.glob(f"{prefixo}[0-9][0-9].html")):
                if f.stem not in saida:
                    raise ErroMontagem(f"variante pública {pasta}/{PASTA_PUBLICO}/{f.name} sem fragmento correspondente")
                saida[f.stem] = ler(f)
    return saida


# ---------------------------------------------------------------- espinha
def espinha_svg(src: str, prefixo: str, modo: str = "completo", acesa=(), esmaecer=(), destinos=None,
                mini: bool = False) -> str:
    """Instancia a espinha: ids com prefixo (únicos no documento), modo, etapas acesas e destinos."""
    acesa, esmaecer = set(acesa), set(esmaecer)
    destinos = destinos or {}

    def etapa(m: re.Match) -> str:
        eid, classes = m.group(1), m.group(2).split()
        if eid in acesa:
            classes.append("acesa")
        if eid in esmaecer:
            classes.append("apagada")
        extra = f' data-destino="{destinos[eid]}"' if eid in destinos else ""
        return f'<g id="{eid}" data-etapa="{eid}" class="{" ".join(classes)}"{extra}'

    out = re.sub(r'<g id="(\w+)" data-etapa="\1" class="([^"]*)"', etapa, src.strip())
    out = re.sub(r'\bid="([^"]+)"', lambda m: f'id="{prefixo}{m.group(1)}"', out)
    tem = " tem-acesa" if acesa else ""
    out = out.replace('class="espinha"', f'class="espinha{tem}"', 1)
    out = out.replace("<svg ", f'<svg data-modo="{modo}" ', 1)
    if mini:
        out = re.sub(r"<text\b.*?</text>", "", out, flags=re.S)
        out = re.sub(r"<(title|desc)>.*?</\1>", "", out, flags=re.S)
        out = out.replace(' role="img"', ' aria-hidden="true"').replace('class="espinha', 'class="mini-mapa espinha', 1)
    return out


# ---------------------------------------------------------------- figuras
def renderizar_figuras() -> dict[str, str]:
    """Figuras do gerador na variante online (letra no piso na largura de exibição, sem legenda interna)."""
    from scripts import figuras_deck_svg as fsvg
    figuras = fsvg.render_all(anotacoes=True, variante="online")
    return {nome: re.sub(r"^<\?xml[^>]*\?>\s*", "", svg).strip() for nome, svg in figuras.items()}


# ---------------------------------------------------------------- componentes gerados
def etiqueta_fila(sigla: str, curta: bool = False) -> str:
    """Conteúdo da etiqueta de fila: amostra do traço do gerador, sigla e nome curto ("O3 · probabilidade").
    Na forma compacta (`data-forma="curta"`, para frases e listas depois que a etiqueta completa já apareceu no
    deck), só a amostra e a sigla."""
    from scripts import figuras_deck_svg as fsvg
    if sigla not in fsvg.NOME_FILA:
        raise ErroMontagem(f"fila desconhecida: {sigla}")
    traco = fsvg.traco_online(sigla)
    da = f' stroke-dasharray="{traco}"' if traco else ""
    amostra = f'<svg class="amostra" viewBox="0 0 60 16" aria-hidden="true"><path d="M5 8H55"{da}/></svg>'
    if curta:
        return f"{amostra}<b>{sigla}</b>"
    return (f'{amostra}<b>{sigla}</b><span class="sep-fila"> · </span>'
            f'<span class="nome-fila">{html.escape(fsvg.NOME_FILA[sigla])}</span>')


def _expandir_filas(out: str, qid: str) -> str:
    def troca(mf: re.Match) -> str:
        if mf.group(3):
            raise ErroMontagem(f"{qid}: a etiqueta de fila {mf.group(2)} deve vir vazia no fragmento")
        curta = 'data-forma="curta"' in mf.group(1)
        return f"{mf.group(1)}{etiqueta_fila(mf.group(2), curta)}</span>"
    return re.sub(r'(<span class="fila" data-fila="(\w+)"[^>]*>)(.*?)</span>', troca, out, flags=re.S)


def valor_numerico(texto: str) -> float:
    """'2.521' -> 2521; '16,0' -> 16.0 (formato brasileiro); '2521' e '16.0' também são aceitos."""
    t = texto.strip().rstrip("%")
    if "," in t:
        t = t.replace(".", "").replace(",", ".")
    elif re.fullmatch(r"\d{1,3}(\.\d{3})+", t):
        t = t.replace(".", "")
    return float(t)


def _fim_do_div(texto: str, inicio: int) -> int:
    """Índice logo após o </div> que fecha o <div> aberto em `inicio`."""
    prof = 0
    for m in re.finditer(r"<div\b|</div>", texto[inicio:]):
        prof += 1 if m.group(0) == "<div" else -1
        if prof == 0:
            return inicio + m.end()
    raise ErroMontagem("<div> sem fechamento")


TONS = ("neutro", "destaque", "alerta", "asr", "marca")   # cor por token de barras e nós de fluxo sem fila
FORMAS_RESTO = ("x", "vazio")                            # x: erro (falso positivo); vazio: "os demais", neutro
TONS_DESTAQUE = ("destaque", "alerta", "marca")          # cor do círculo cheio da grade de unidades


def _escalar_barras(out: str, qid: str) -> str:
    """Barras de comparação: cada `.barra[data-valor]` dentro de `.barras[data-max]` recebe --frac = valor / max.

    Cada barra é de uma fila (`data-fila`, com a etiqueta gerada) ou tem rótulo livre (`data-tom` em TONS e um
    `<span class="rotulo-barra">`). Dentro desse contêiner, `--frac` nunca é escrito à mão."""
    padrao = re.compile(r'<div class="barras\b[^"]*"[^>]*\bdata-max="([^"]+)"[^>]*>')
    pos = 0
    while True:
        m = padrao.search(out, pos)
        if not m:
            return out
        fim = _fim_do_div(out, m.start())
        maximo = valor_numerico(m.group(1))
        if maximo <= 0:
            raise ErroMontagem(f"{qid}: data-max deve ser positivo")
        bloco = out[m.start():fim]
        if "--frac" in bloco:
            raise ErroMontagem(f"{qid}: --frac escrito à mão dentro de .barras[data-max]; a montagem o calcula de data-valor")

        def barra(mb: re.Match) -> str:
            a = atributos(mb.group(1))
            v = valor_numerico(a["data-valor"])
            if v > maximo or v < 0:
                raise ErroMontagem(f"{qid}: barra de valor {a['data-valor']} fora de 0..{m.group(1)}")
            if ("data-fila" in a) == ("data-tom" in a):
                raise ErroMontagem(f"{qid}: cada barra tem data-fila (fila) ou data-tom (rótulo livre), não os dois nem nenhum")
            if "data-tom" in a and a["data-tom"] not in TONS:
                raise ErroMontagem(f"{qid}: data-tom '{a['data-tom']}' fora de {TONS}")
            if "style=" in mb.group(1):
                raise ErroMontagem(f"{qid}: a barra não leva style no fragmento")
            return f'{mb.group(1)} style="--frac:{v / maximo:.4f}"'
        novo = re.sub(r'(<div class="barra\b[^"]*"[^>]*\bdata-valor="[^"]+"[^>]*?)(?=>)', barra, bloco)
        for mb in re.finditer(r'<div class="barra\b[^"]*"([^>]*)>', novo):
            a = atributos(mb.group(1))
            if "data-tom" in a:
                trecho = novo[mb.start():_fim_do_div(novo, mb.start())]
                rot = re.search(r'<span class="rotulo-barra\b[^"]*">(.*?)</span>', trecho, flags=re.S)
                if not rot or not sem_tags(rot.group(1)) or 'class="fila"' in trecho:
                    raise ErroMontagem(f"{qid}: barra de rótulo livre precisa de <span class=\"rotulo-barra\"> com texto e sem etiqueta de fila")
        out = out[:m.start()] + novo + out[fim:]
        pos = m.start() + len(novo)


def grade_unidades_svg(total: int, destaque: int, colunas: int, forma_resto: str = "x") -> str:
    if forma_resto not in FORMAS_RESTO:
        raise ErroMontagem(f"data-forma-resto '{forma_resto}' fora de {FORMAS_RESTO}")
    linhas = math.ceil(total / colunas)
    partes = [f'<svg class="unidades" viewBox="0 0 {colunas * 100} {linhas * 100}" aria-hidden="true">']
    for i in range(total):
        cx, cy = (i % colunas) * 100 + 50, (i // colunas) * 100 + 50
        if i < destaque:
            partes.append(f'<g class="unidade destaque"><circle cx="{cx}" cy="{cy}" r="36"/></g>')
        elif forma_resto == "x":
            partes.append(f'<g class="unidade resto"><path d="M{cx - 27} {cy - 27}L{cx + 27} {cy + 27}'
                          f'M{cx + 27} {cy - 27}L{cx - 27} {cy + 27}"/></g>')
        else:
            partes.append(f'<g class="unidade resto vazia"><circle cx="{cx}" cy="{cy}" r="31"/></g>')
    partes.append("</svg>")
    return "".join(partes)


def _chave_unidade(classe: str, forma_resto: str) -> str:
    if classe == "destaque":
        return '<svg class="unidades chave" viewBox="0 0 100 100" aria-hidden="true"><g class="destaque"><circle cx="50" cy="50" r="40"/></g></svg>'
    if forma_resto == "x":
        return ('<svg class="unidades chave" viewBox="0 0 100 100" aria-hidden="true"><g class="resto">'
                '<path d="M20 20L80 80M80 20L20 80"/></g></svg>')
    return '<svg class="unidades chave" viewBox="0 0 100 100" aria-hidden="true"><g class="resto vazia"><circle cx="50" cy="50" r="34"/></g></svg>'


def _expandir_grades(out: str, qid: str) -> str:
    """Grade de unidades a partir de data-total e data-destaque (desenhada em escala, um símbolo por unidade)."""
    def troca(mg: re.Match) -> str:
        if mg.group(2).strip():
            raise ErroMontagem(f"{qid}: a grade de unidades deve vir vazia no fragmento")
        a = atributos(mg.group(1))
        try:
            total, dest = int(a["data-total"]), int(a["data-destaque"])
        except (KeyError, ValueError) as e:
            raise ErroMontagem(f"{qid}: grade de unidades sem data-total ou data-destaque inteiros") from e
        if not 0 <= dest <= total:
            raise ErroMontagem(f"{qid}: data-destaque fora de 0..data-total")
        colunas = int(a.get("data-colunas", "10"))
        forma = a.get("data-forma-resto", "x")
        if forma not in FORMAS_RESTO:
            raise ErroMontagem(f"{qid}: data-forma-resto '{forma}' fora de {FORMAS_RESTO}")
        if a.get("data-tom-destaque", "destaque") not in TONS_DESTAQUE:
            raise ErroMontagem(f"{qid}: data-tom-destaque fora de {TONS_DESTAQUE}")
        chave = (f'<p class="chave-unidades"><span>{_chave_unidade("destaque", forma)}'
                 f'{html.escape(a.get("data-rotulo-destaque", ""))}</span>'
                 f'<span>{_chave_unidade("resto", forma)}{html.escape(a.get("data-rotulo-resto", ""))}</span></p>')
        return f"{mg.group(1)}{grade_unidades_svg(total, dest, colunas, forma)}{chave}</div>"
    return re.sub(r'(<div class="grade-unidades"[^>]*>)(.*?)</div>', troca, out, flags=re.S)


def _validar_fluxos(out: str, qid: str) -> str:
    """Fluxo com contagens: `.no-fluxo` com `data-tom` válido e, se houver, um único `<b class="valor">` numérico."""
    for mn in re.finditer(r'<div class="no-fluxo"([^>]*)>', out):
        a = atributos(mn.group(1))
        if "data-tom" in a and a["data-tom"] not in TONS:
            raise ErroMontagem(f"{qid}: no-fluxo com data-tom '{a['data-tom']}' fora de {TONS}")
        trecho = out[mn.start():_fim_do_div(out, mn.start())]
        valores = re.findall(r'<b class="valor">(.*?)</b>', trecho, flags=re.S)
        if len(valores) > 1 or (valores and not re.fullmatch(r"\d{1,3}(\.\d{3})*(,\d+)?%?", sem_tags(valores[0]))):
            raise ErroMontagem(f"{qid}: no-fluxo com valor inválido {valores}")
        if not re.search(r'<span class="rotulo-fluxo">.*?\S.*?</span>', trecho, flags=re.S):
            raise ErroMontagem(f"{qid}: no-fluxo sem <span class=\"rotulo-fluxo\">")
    return out

ESTADOS_INCERTEZA = {
    # estado: (início e fim do IC, mediana) no glifo de 48 x 20; o zero fica em x = 34 (mesmo desenho da figura)
    "reduziu": (4, 28, 16),        # IC inteiro abaixo de zero: marcador cheio
    "pontual": (8, 44, 20),        # redução só na estimativa pontual, IC inclui zero: marcador vazado
    "nao-reduziu": (24, 46, 38),   # não reduziu: mediana à direita do zero
}


def incerteza_svg(estado: str) -> str:
    if estado not in ESTADOS_INCERTEZA:
        raise ErroMontagem(f"estado de incerteza desconhecido: {estado}")
    ini, fim, med = ESTADOS_INCERTEZA[estado]
    return (f'<svg viewBox="0 0 48 20" aria-hidden="true"><path class="zero" d="M34 1V19"/>'
            f'<path class="ic" d="M{ini} 10H{fim}M{ini} 5V15M{fim} 5V15"/><circle class="mediana" cx="{med}" cy="10" r="5"/></svg>')


def _expandir_incerteza(out: str, qid: str) -> str:
    def troca(mi: re.Match) -> str:
        if mi.group(3):
            raise ErroMontagem(f"{qid}: o marcador de incerteza deve vir vazio no fragmento")
        return f"{mi.group(1)}{incerteza_svg(mi.group(2))}</span>"
    return re.sub(r'(<span class="incerteza" data-estado="([\w-]+)"[^>]*>)(.*?)</span>', troca, out, flags=re.S)


def _posicionar_reguas(out: str, qid: str) -> str:
    """Régua: cada `.regua-marca[data-valor]` recebe --pos e cada `.regua-faixa[data-de][data-ate]` recebe --de e --ate,
    a partir de data-min e data-max da `.regua`; `data-pos` (fração de 0 a 1) vale para marcas esquemáticas, sem número."""
    pos = 0
    padrao = re.compile(r'<div class="regua\b[^"]*"([^>]*)>')
    while True:
        m = padrao.search(out, pos)
        if not m:
            return out
        fim = _fim_do_div(out, m.start())
        a = atributos(m.group(1))
        lo, hi = valor_numerico(a.get("data-min", "0")), valor_numerico(a.get("data-max", "1"))
        if hi <= lo:
            raise ErroMontagem(f"{qid}: régua com data-max <= data-min")
        bloco = out[m.start():fim]

        def frac(v: str) -> float:
            x = (valor_numerico(v) - lo) / (hi - lo)
            if not 0 <= x <= 1:
                raise ErroMontagem(f"{qid}: valor {v} fora da régua")
            return x

        def marca(mm: re.Match) -> str:
            b = atributos(mm.group(2))
            if "style=" in mm.group(2):
                raise ErroMontagem(f"{qid}: a marca da régua não leva style no fragmento")
            if "data-valor" in b:
                x = frac(b["data-valor"])
            elif "data-pos" in b:
                x = float(b["data-pos"])
                if not 0 <= x <= 1:
                    raise ErroMontagem(f"{qid}: data-pos fora de 0..1")
            else:
                raise ErroMontagem(f"{qid}: marca da régua sem data-valor nem data-pos")
            return f'{mm.group(1)}{mm.group(2)} style="--pos:{x:.4f}">'

        def faixa(mm: re.Match) -> str:
            b = atributos(mm.group(2))
            if "data-de" in b:
                de, ate = frac(b["data-de"]), frac(b["data-ate"])
            else:
                de, ate = float(b["data-pos-de"]), float(b["data-pos-ate"])
            if ate <= de:
                raise ErroMontagem(f"{qid}: faixa da régua vazia")
            return f'{mm.group(1)}{mm.group(2)} style="--de:{de:.4f};--ate:{ate:.4f}">'
        novo = re.sub(r'(<span class="regua-marca\b[^"]*")([^>]*)>', marca, bloco)
        novo = re.sub(r'(<span class="regua-faixa\b[^"]*")([^>]*)>', faixa, novo)
        out = out[:m.start()] + novo + out[fim:]
        pos = m.start() + len(novo)


def _proporcoes(out: str, qid: str) -> str:
    """Barra de proporção: cada `.segmento[data-valor]` de uma `.proporcao` recebe flex-grow = valor; com
    data-total, a soma dos segmentos tem de ser igual a ele."""
    def bloco(mp: re.Match) -> str:
        a = atributos(mp.group(1))
        fim = _fim_do_div(out, mp.start())
        trecho = out[mp.start():fim]
        valores = [valor_numerico(v) for v in re.findall(r'<div class="segmento\b[^"]*"[^>]*\bdata-valor="([^"]+)"', trecho)]
        if "data-total" in a and abs(sum(valores) - valor_numerico(a["data-total"])) > 1e-9:
            raise ErroMontagem(f"{qid}: segmentos somam {sum(valores)}, data-total diz {a['data-total']}")
        return re.sub(r'(<div class="segmento\b[^"]*"[^>]*\bdata-valor="([^"]+)")',
                      lambda ms: f'{ms.group(1)} style="flex-grow:{valor_numerico(ms.group(2)):g}"', trecho)
    pos = 0
    while True:
        mp = re.compile(r'<div class="proporcao"([^>]*)>').search(out, pos)
        if not mp:
            return out
        fim = _fim_do_div(out, mp.start())
        novo = bloco(mp)
        out = out[:mp.start()] + novo + out[fim:]
        pos = mp.start() + len(novo)


def _numeros_longos(out: str) -> str:
    """Número de cartão com cinco caracteres ou mais ganha classe que o faz caber ("11,2%", "0,846", "61.696")."""
    def troca_n(mm: re.Match) -> str:
        n = len(sem_tags(mm.group(2)))
        if n >= 6:
            classe = "numero numero-muito-longo"
        elif n >= 5:
            classe = "numero numero-longo"
        else:
            return mm.group(0)
        return f'<p class="{classe}"{mm.group(1)}>{mm.group(2)}</p>'
    return re.sub(r'<p class="numero"([^>]*)>(.*?)</p>', troca_n, out, flags=re.S)


def _selo_sem_quebra_antes_do_ponto(out: str) -> str:
    """No selo, as fichas ficam separadas por espaço: o " · " entre duas fichas vira `<span class="sep">`, oculto pela
    CSS e fora da árvore de acessibilidade, de modo que nenhuma linha termina num ponto pendurado. O texto do
    fragmento não muda."""
    def troca_s(mm: re.Match) -> str:
        return re.sub(r'(</span>) · (?=<span class="cond)', r'\1 <span class="sep" aria-hidden="true">·</span> ',
                      mm.group(0))
    out = re.sub(r'<p class="ressalva selo"[^>]*>.*?</p>', troca_s, out, flags=re.S)
    # selo longo (mais de 150 caracteres de texto): letra um pouco menor, ainda acima do piso
    return re.sub(r'<p class="ressalva selo"((?:(?!class=)[^>])*)>(.*?)</p>',
                  lambda ms: (f'<p class="ressalva selo selo-longo"{ms.group(1)}>{ms.group(2)}</p>'
                              if len(sem_tags(ms.group(2))) > 150 else ms.group(0)), out, flags=re.S)


def progresso_html(ordem: dict, qid: str) -> str:
    """Indicador discreto: rótulo do bloco e trilho de blocos (largura proporcional ao tempo), com a posição."""
    bloco = ordem["quadros"][qid]["bloco"]
    decorrido = 0
    for q, meta in ordem["quadros"].items():
        if q == qid:
            break
        if meta["bloco"] == bloco:
            decorrido += meta["tempo_s"]
    frac = (decorrido + ordem["quadros"][qid]["tempo_s"] / 2) / ordem["blocos"][bloco]["tempo_s"]
    nomes = list(ordem["blocos"])
    atual = nomes.index(bloco)
    segs = []
    for i, nome in enumerate(nomes):
        classe = "seg feito" if i < atual else ("seg atual" if i == atual else "seg")
        dentro = (f'<span class="cheio" style="width:{frac * 100:.1f}%"></span>'
                  f'<i class="pos" style="--pos:{frac * 100:.1f}%"></i>') if i == atual else ""
        segs.append(f'<span class="{classe}" style="flex-grow:{ordem["blocos"][nome]["tempo_s"]}">{dentro}</span>')
    rotulo = html.escape(ordem["blocos"][bloco]["rotulo"])
    return (f'<div class="progresso" aria-hidden="true"><span class="progresso-rotulo">{rotulo}</span>'
            f'<span class="progresso-trilho">{"".join(segs)}</span></div>')


# ---------------------------------------------------------------- quadros
def _resolver_termos(termos: list[str], glossario: dict, contexto: str) -> list[str]:
    slugs = []
    for t in termos:
        s = slug(t)
        if s not in glossario:
            raise ErroMontagem(f"{contexto}: termo '{t}' não existe no glossário de defesa.html")
        slugs.append(s)
    return slugs


def _glossa(termos_rodape: list[str], glossario: dict) -> str:
    itens = []
    for t in termos_rodape:
        e = glossario[slug(t)]
        itens.append(f'<span class="item"><button class="termo" type="button" data-chave="{slug(t)}">'
                     f'{html.escape(e["rotulo"])}</button>: {html.escape(e["def"])}</span>')
    return ('<aside class="glossa" aria-label="Glossário"><span class="rotulo">Glossário</span> '
            + " ".join(itens) + "</aside>")


def _passos_do_fragmento(frag: str) -> int:
    """Passos do quadro (data-passos) ou páginas da reserva (.pagina)."""
    a = atributos(re.match(r"\s*<section\b([^>]*)>", frag).group(1))
    if a.get("data-tipo") == "reserva":
        return max(1, len(re.findall(r'class="pagina\b', frag)))
    return max(1, int(a.get("data-passos", "1") or 1))


def _com_id_visivel(frag: str, qid: str) -> str:
    """Canto inferior direito: bolinhas de passo (só com mais de um passo) e o identificador (conferência com o
    console); fora do texto lido. O deck.js acende a bolinha do passo atual e marca as já vistas."""
    n = _passos_do_fragmento(frag)
    bolinhas = f'<span class="passos-ind">{"<i></i>" * n}</span>' if n > 1 else ""
    marca = f'<div class="canto" aria-hidden="true">{bolinhas}<span class="id-quadro">{qid}</span></div>'
    i = frag.rindex("</section>")
    return frag[:i] + marca + "\n" + frag[i:]


def _componentes(out: str, qid: str, ctx: dict) -> str:
    """Partes geradas, iguais em quadros e reservas: figuras do gerador, espinha, logotipo, etiquetas de fila,
    barras em escala, grade de unidades, marcador de incerteza e fluxo com contagens."""
    def figura(mf: re.Match) -> str:
        nome = mf.group(1)
        if nome not in ctx["figuras"]:
            raise ErroMontagem(f"{qid}: figura '{nome}' inexistente no gerador")
        return f"<!-- FIGURA:{nome} -->\n{ctx['figuras'][nome]}\n<!-- /FIGURA:{nome} -->"
    out = re.sub(r"<!-- FIGURA:(\w+) -->.*?<!-- /FIGURA:\1 -->", figura, out, flags=re.S)

    def mapa(mm: re.Match) -> str:
        # várias espinhas no mesmo quadro (miniaturas de Q09): data-instancia distingue os ids;
        # os modos "linha" e "mini" não têm texto e saem da árvore de acessibilidade
        a = atributos(mm.group(1))
        modo = a.get("data-espinha", "completo")
        inst = a.get("data-instancia", "")
        prefixo = f"{qid}-{inst}-" if inst else f"{qid}-"
        svg = espinha_svg(ctx["espinha"], prefixo, modo, a.get("data-acesa", "").split(),
                          a.get("data-esmaecer", "").split(), mini=modo in ("linha", "mini"))
        return f'{mm.group(1)}{svg}</figure>'
    out = re.sub(r'(<figure class="mapa\b[^"]*"[^>]*>)\s*<!-- ESPINHA -->\s*</figure>', mapa, out, flags=re.S)

    if "<!-- LOGO_UFRJ -->" in out:
        out = out.replace("<!-- LOGO_UFRJ -->", ctx["logo"])
    out = _expandir_filas(out, qid)
    out = _escalar_barras(out, qid)
    out = _expandir_grades(out, qid)
    out = _expandir_incerteza(out, qid)
    out = _validar_fluxos(out, qid)
    out = _posicionar_reguas(out, qid)
    out = _proporcoes(out, qid)
    out = _numeros_longos(out)
    out = _selo_sem_quebra_antes_do_ponto(out)
    return out


def montar_quadro(qid: str, frag: str, meta: dict, ctx: dict) -> str:
    m = re.match(r"\s*<section\b([^>]*)>", frag)
    if not m:
        raise ErroMontagem(f"{qid}: o fragmento deve começar por <section class=\"quadro\" ...>")
    attrs = atributos(m.group(1))
    if attrs.get("id") != qid:
        raise ErroMontagem(f"{qid}: id do fragmento é {attrs.get('id')!r}")
    for chave, esperado in (("data-tipo", meta["tipo"]), ("data-bloco", meta["bloco"])):
        if attrs.get(chave) != esperado:
            raise ErroMontagem(f"{qid}: {chave}={attrs.get(chave)!r}, ordem.yaml diz {esperado!r}")
    if set(attrs.get("data-origem", "").split()) != set(meta["origem"]):
        raise ErroMontagem(f"{qid}: data-origem difere de ordem.yaml ({meta['origem']})")
    glossario = ctx["glossario"]
    out = frag.strip()

    # termos do quadro: chaves do glossário -> slugs (o deck usa slugs)
    brutos = [t for t in attrs.get("data-termos", "").split("|") if t]
    slugs = _resolver_termos(brutos, glossario, qid)
    nova_tag = m.group(0)
    novas = nova_tag.replace(f'data-termos="{attrs.get("data-termos", "")}"', f'data-termos="{"|".join(slugs)}"')
    titulo_m = re.search(r'<h2 class="titulo"[^>]*>(.*?)</h2>', out, flags=re.S)
    if not titulo_m:
        raise ErroMontagem(f"{qid}: sem <h2 class=\"titulo\">")
    longo = len(sem_tags(titulo_m.group(1))) > LIMITE_TITULO_LONGO and attrs.get("data-tipo") != "abertura" \
        and "data-capa" not in attrs
    out = out.replace(nova_tag, novas, 1)
    if longo:
        out = out.replace('<h2 class="titulo">', '<h2 class="titulo" data-longo>', 1)

    out = _componentes(out, qid, ctx)

    # indicador de progresso no cabeçalho (bloco atual e posição); a capa não o leva. A miniatura do mapa
    # saiu do cabeçalho: no tamanho do canto ela não era legível (o modo `mini` continua disponível).
    if "data-capa" not in attrs and qid in ctx["ordem"]["quadros"]:
        ind = progresso_html(ctx["ordem"], qid)
        out = re.sub(r"(</h2>)(\s*)(</header>)", lambda mh: f"{mh.group(1)}{mh.group(2)}{ind}{mh.group(2)}{mh.group(3)}", out, count=1)

    # rodapé de glossário: estreia (e retorno) declarados em ordem.yaml, sem o que o corpo define por <dfn>
    declarados = list(meta.get("estreia") or []) + list(meta.get("retorno") or [])
    definidos = {slug(sem_tags(d)) for d in re.findall(r"<dfn\b[^>]*>(.*?)</dfn>", out, flags=re.S)}
    rodape = [t for t in declarados if slug(t) not in definidos]
    for t in declarados:
        if slug(t) not in slugs:
            raise ErroMontagem(f"{qid}: termo de rodapé '{t}' não está em data-termos")
    if len(rodape) > MAX_TERMOS_RODAPE:
        raise ErroMontagem(f"{qid}: rodapé com {len(rodape)} termos (máximo {MAX_TERMOS_RODAPE})")
    glossa = _glossa(rodape, glossario) if rodape else ""
    if "<!-- GLOSSA -->" in out:
        out = out.replace("<!-- GLOSSA -->", glossa)
    elif glossa:
        if "</footer>" in out:
            out = out.replace("</footer>", f"{glossa}\n</footer>", 1)
        else:
            out = out.replace("</section>", f'<footer class="pe">{glossa}</footer>\n</section>', 1)
    return _com_id_visivel(out, qid)


def montar_reserva(rid: str, frag: str, meta: dict, ctx: dict) -> str:
    m = re.match(r"\s*<section\b([^>]*)>", frag)
    if not m or atributos(m.group(1)).get("id") != rid:
        raise ErroMontagem(f"{rid}: fragmento de reserva inválido")
    return _com_id_visivel(_componentes(frag.strip(), rid, ctx), rid)


# ---------------------------------------------------------------- índice, glossário e mapa
def indice_html(ordem: dict, quadros: dict[str, str]) -> str:
    grupos: dict[str, list[str]] = {}
    for qid in ordem["quadros"]:
        if qid in quadros:
            grupos.setdefault(ordem["quadros"][qid]["bloco"], []).append(qid)
    partes = ['<div class="indice-colunas">']
    for bloco, ids in grupos.items():
        partes.append(f'<section class="indice-bloco"><h3>{html.escape(ordem["blocos"][bloco]["rotulo"])}</h3>')
        for qid in ids:
            frag = quadros[qid]
            a = atributos(re.match(r"\s*<section\b([^>]*)>", frag).group(1))
            rot = a.get("data-rotulo-indice") or sem_tags(re.search(r'<h2 class="titulo"[^>]*>(.*?)</h2>', frag, flags=re.S).group(1))
            partes.append(f'<button type="button" data-ir="{qid}"><b>{qid}</b>{html.escape(rot)}</button>')
        partes.append("</section>")
    partes.append("</div>")
    return "\n".join(partes)


def glossario_html(glossario: dict, quadros: dict[str, str], ordem: dict) -> str:
    ocorr: dict[str, list[str]] = {}
    for qid, frag in quadros.items():
        a = atributos(re.match(r"\s*<section\b([^>]*)>", frag).group(1))
        for t in a.get("data-termos", "").split("|"):
            if t:
                ocorr.setdefault(slug(t), []).append(qid)
    linhas = ['<dl id="gl-todos">']
    for s, e in glossario.items():
        botoes = " ".join(f'<button type="button" data-ir="{q}">{q}</button>' for q in sorted(set(ocorr.get(s, []))))
        oc = f'<dd class="gl-ocorr">Quadros: {botoes}</dd>' if botoes else ""
        linhas.append(f'<div class="gl-item" data-chave="{s}"><dt>{html.escape(e["rotulo"])}</dt>'
                      f'<dd>{html.escape(e["def"])}</dd>{oc}</div>')
    linhas.append("</dl>")
    return "\n".join(linhas)


# ---------------------------------------------------------------- montagem
def montar(estrito: bool = False, publico: bool = False) -> str:
    ordem = carregar_ordem()
    glossario = carregar_glossario()
    espinha = ler(ONLINE / "espinha.svg")
    quadros = listar_fragmentos("quadros", "Q", publico)
    reservas = listar_fragmentos("reservas", "R", publico)
    for qid in quadros:
        if qid not in ordem["quadros"]:
            raise ErroMontagem(f"fragmento {qid} fora de ordem.yaml")
    for rid in reservas:
        if rid not in ordem["reservas"]:
            raise ErroMontagem(f"fragmento {rid} fora de ordem.yaml")
    if estrito:
        faltam = [q for q in ordem["quadros"] if q not in quadros] + [r for r in ordem["reservas"] if r not in reservas]
        if faltam:
            raise ErroMontagem("faltam fragmentos: " + ", ".join(faltam))

    logo_bytes = (ROOT / ordem["logo_ufrj"]).read_bytes()
    logo = ('<img class="logo" alt="Logotipo da UFRJ" src="data:image/jpeg;base64,'
            + base64.b64encode(logo_bytes).decode("ascii") + '">')
    ctx = {"ordem": ordem, "glossario": glossario, "espinha": espinha, "logo": logo,
           "figuras": renderizar_figuras() if any("<!-- FIGURA:" in f for f in [*quadros.values(), *reservas.values()]) else {}}

    blocos_q = [montar_quadro(q, quadros[q], ordem["quadros"][q], ctx) for q in ordem["quadros"] if q in quadros]
    blocos_r = [montar_reserva(r, reservas[r], ordem["reservas"][r], ctx) for r in ordem["reservas"] if r in reservas]
    mapa = espinha_svg(espinha, "mapa-", "completo", destinos=ordem["mapa_destinos"])

    modelo = ler(ONLINE / "modelo_deck.html")
    trocas = {
        "<!--TITULO_TESE-->": html.escape(ordem["titulo_tese"]),
        "/*TOKENS_CSS*/": ler(ONLINE / "tokens.css").strip(),
        "/*DECK_CSS*/": ler(ONLINE / "deck.css").strip(),
        "/*PROTOCOLO_JS*/": ler(ONLINE / "protocolo.js").strip(),
        "/*DECK_JS*/": ler(ONLINE / "deck.js").strip(),
        "<!--QUADROS-->": "\n".join(blocos_q),
        "<!--RESERVAS-->": "\n".join(blocos_r),
        "<!--GLOSSARIO-->": glossario_html(glossario, quadros, ordem),
        "<!--INDICE-->": indice_html(ordem, quadros),
        "<!--MAPA-->": mapa,
    }
    saida = modelo
    for marca, valor in trocas.items():
        if marca not in saida:
            raise ErroMontagem(f"marcador {marca} ausente em modelo_deck.html")
        saida = saida.replace(marca, valor)
    return saida.rstrip("\n") + "\n"


def escrever(caminho: Path, texto: str) -> None:
    caminho.write_bytes(texto.encode("utf-8"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verificar", action="store_true", help="compara a saída com o arquivo em disco")
    ap.add_argument("--estrito", action="store_true", help="exige os 50 quadros e as 26 reservas")
    ap.add_argument("--publico", action="store_true",
                    help="variante pública (fragmentos de quadros/publico/, sem o nome completo da autora nem "
                         "agradecimentos nominais); exige --saida diferente da saída padrão")
    ap.add_argument("--saida", type=Path, default=SAIDA)
    args = ap.parse_args(argv)
    if args.publico and args.saida.resolve() == SAIDA.resolve():
        print("erro: --publico exige --saida diferente de text/slides/defesa_online.html (o deck da defesa não muda)",
              file=sys.stderr)
        return 2
    try:
        texto = montar(estrito=args.estrito, publico=args.publico)
    except ErroMontagem as e:
        print(f"erro de montagem: {e}", file=sys.stderr)
        return 2
    if args.verificar:
        if not args.saida.exists():
            print(f"{args.saida} não existe", file=sys.stderr)
            return 1
        atual = args.saida.read_bytes().decode("utf-8")
        if atual == texto:
            print(f"{args.saida.name}: sem diferença")
            return 0
        dif = list(difflib.unified_diff(atual.splitlines(), texto.splitlines(), "disco", "montagem", lineterm="", n=0))
        print("\n".join(l[:200] for l in dif[:40]), file=sys.stderr)
        print(f"{args.saida.name}: DIFERE da montagem ({len(dif)} linhas de diferença)", file=sys.stderr)
        return 1
    escrever(args.saida, texto)
    print(f"{args.saida} escrito ({len(texto.encode('utf-8'))} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
