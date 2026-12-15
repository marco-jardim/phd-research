"""Contratos de fidelidade do deck online da defesa (seção 5.3 de .local/docs/slides/projeto_deck_online.md).

T-COB, T-RES, T-ANC, T-NUM, T-SEMRES, T-TER, T-GLOSA e T-PAL, parametrizados por quadro (Q01 a Q50) e por
reserva (R01 a R26). Os contratos estruturais (T-EST, T-SINC, T-AUT, T-GLO, T-INT, T-ESP, T-MOV, T-TOK, T-PROT,
T-DENS) ficam em tests/test_defesa_online.py; os extratores e as funções puras vêm de tests/test_defesa_html.py
(extrair_deck, numeros_ausentes_html, termos_proibidos_html, palavras_quadro, contagem_glosas,
expressoes_ausentes) e de tests/test_defesa_slides.py (normalização de números, termos proibidos).

Como rodar
----------
    python -m pytest tests/test_defesa_online_fidelidade.py -q -p no:cacheprovider
    python -m pytest tests/test_defesa_online_fidelidade.py -q -k "Q27"          # um quadro
    python -m pytest tests/test_defesa_online_fidelidade.py -q -k "anc and Q27"  # um contrato num quadro

Fragmentos ausentes
-------------------
Enquanto um fragmento (text/slides/online/quadros/Qnn.html ou reservas/Rnn.html) não existe, os casos que
dependem dele PULAM com o motivo explícito (nunca passam em falso). Contratos globais (T-COB por S, T-GLOSA)
só decidem quando os fragmentos de que dependem existem; uma violação já visível numa parte existente falha
sempre.

Modo completo
-------------
    $env:DECK_ONLINE_COMPLETO = "1"
    python -m pytest tests/test_defesa_online_fidelidade.py -q -p no:cacheprovider

Com DECK_ONLINE_COMPLETO=1 nenhum caso pula por fragmento ausente: ele FALHA, e o teste marcado
`deck_completo` (test_completo_50_quadros_e_26_reservas) exige os 50 quadros e as 26 reservas. Sem a variável,
esse teste pula com a instrução de ativação.

Decisões de leitura do projeto (relatadas na entrega)
-----------------------------------------------------
* T-ANC: as expressões vêm das fichas da seção 1.4 (campo "Âncoras"), conferidas no título, no corpo e no selo
  do fragmento (nunca nos aprofundamentos); a etiqueta de fila vale pela sigla (o texto "O3 · probabilidade"
  que a montagem escreve conta como "O3", conforme a seção 9, item 7). Toda expressão de ANCORAS_HTML do deck
  antigo precisa de destino num quadro novo de origem igual ou de DESLOCAMENTOS_DE_ANCORA (com motivo).
* T-RES: a linha de abertura da reserva nova é o título longo da antiga; por isso o conjunto de referência é o
  do título, do corpo e da ressalva antigos (nas 26 reservas antigas, só a R15 traz número no título que o
  corpo não repete: "5.5" de Claude Haiku 5.5). O conjunto novo é o do texto visível de todas as páginas, sem
  o indicador "página n de m".
* T-PAL: o limite de 170 palavras vale para o texto próprio de cada `.pagina` de uma reserva (leitura literal da
  seção 5.3). O texto fora das páginas (linha de abertura, selo) fica de fora; `palavras_por_pagina(frag,
  com_comum=True)` o soma a cada página, e a mensagem de falha informa essa soma.
"""
from __future__ import annotations

import copy
import dataclasses
import os
import re
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from scripts import montar_deck_online as m  # noqa: E402
from scripts import figuras_deck_svg as fsvg  # noqa: E402
import test_defesa_html as dh  # noqa: E402
import test_defesa_slides as bz  # noqa: E402

ONLINE = ROOT / "text/slides/online"
Q_IDS = [f"Q{i:02d}" for i in range(1, 51)]
R_IDS = [f"R{i:02d}" for i in range(1, 27)]
S_IDS = [f"S{i:02d}" for i in range(1, 29)]
COMPLETO = os.environ.get("DECK_ONLINE_COMPLETO", "").strip().lower() not in ("", "0", "false", "não", "nao")

with warnings.catch_warnings():  # marcador próprio; sem registro em pyproject (não alterado nesta entrega)
    warnings.simplefilter("ignore")
    deck_completo = pytest.mark.deck_completo


def exigir(condicao: bool, motivo: str) -> None:
    """Pula com o motivo; no modo completo (DECK_ONLINE_COMPLETO=1) falha em vez de pular."""
    if condicao:
        return
    if COMPLETO:
        pytest.fail(f"DECK_ONLINE_COMPLETO=1: {motivo}", pytrace=False)
    pytest.skip(motivo)


# ======================================================================================
# Tabelas dos contratos
# ======================================================================================

SINTESE = {"Q09", "Q11", "Q20", "Q40", "Q41", "Q45", "Q49"}  # 90 palavras; os demais, 70
MAX_PALAVRAS_COMUM, MAX_PALAVRAS_SINTESE, MAX_PALAVRAS_TITULO, MAX_PALAVRAS_PAGINA_RESERVA = 70, 90, 24, 170
FATOR_TETO_TOTAL = 2.5  # teto do total de palavras somando os passos, em múltiplos do limite do quadro

OBJ1 = ("reimplementar em python, em código aberto, o comparador de registros (cdr) e classificar suas "
        "diferenças frente ao protótipo em java")
OBJ2 = ("estimar a probabilidade de par verdadeiro sob desbalanceamento, comparar classificadores e estratégias "
        "e calibrá-la fora da amostra")
OBJ3 = "comparar ordenações da fila pelo número de revisões, com incerteza por bootstrap agrupado por óbito"
OBJ4 = "verificar se a automação reduz a revisão além da ordenação, e a que custo em falsos positivos"
OBJ5 = "avaliar a equidade por estrato de processo e por subgrupo demográfico, em especial no passo 11"
SELO_BASE = ["post hoc", "base de pares única", "revisor perfeito simulado", "a validar"]

# Expressões que cada quadro novo traz no título, no corpo ou no selo (campo "Âncoras" das fichas, seção 1.4;
# textos dos objetivos de S05 nas aberturas e em Q09). Minúsculas; o sinal de menos (U+2212) vale como hífen.
ANCORAS_ONLINE: dict[str, list[str]] = {
    "Q02": ["4,8 por 100 mil habitantes em 2024", "terceiro maior entre as unidades da federação"],
    "Q03": ["linkage (relacionamento de registros)"],
    "Q06": ["61.485", "grey area", "referência operacional", "o custo da revisão manual não foi medido"],
    "Q07": ["grey area", "preservando os vínculos aceitos pelo corte"],
    "Q09": [OBJ1, OBJ2, OBJ3, OBJ4, OBJ5],
    "Q10": list(SELO_BASE),
    "Q11": SELO_BASE + ["sem ic que exclua zero", "seis variantes", "nenhuma superou"],
    "Q14": ["revisora única", "sem dupla revisão", "hipótese de trabalho",
            "do delineamento e da documentação disponível, não do trabalho de revisão"],
    "Q16": ["valor preditivo positivo (vpp)", "arranjo sequencial recalibrado (asr)"],
    "Q19": [OBJ1],
    "Q20": ["equivalência não demonstrada", "não equivale ao protótipo em java"],
    "Q21": [OBJ2],
    "Q22": ["depende da métrica", "inclui zero"],
    "Q23": ["otimistas", "não fundamentam adoção"],
    "Q25": ["300 árvores", "30 atributos", "29 subescores"],
    "Q26": [OBJ3],
    "Q27": ["estimativa pontual", "sem ic que exclua zero", "na recuperação integral a ordem se inverte"],
    "Q28": ["nenhuma fusão superou o3", "seis variantes", "\u221238 e \u22121.203", "\u221235 e \u2212894"],
    "Q29": ["frente a o3 em nenhuma meta", "curva de esforço, conforme o orçamento humano"],
    "Q30": [OBJ4],
    "Q31": ["344 potenciais pares", "96 ao revisor humano", "25 aceitações"],
    "Q32": ["16,0", "6,4 a 34,7", "não deve aceitar vínculos sozinho"],
    "Q34": ["do asr com 11 revisões, contra 17"],
    "Q35": ["exploração posterior", "são hipóteses exploratórias"],
    "Q36": ["não sugere vpp maior como aceitador", "não altera os 16,0%", "exploração posterior"],
    "Q37": [OBJ5],
    "Q38": ["42,5", "não demonstra paridade", "não atributo demográfico",
            "15 dos 40 pares verdadeiros do passo 11", "raça/cor"],
    "Q40": ["21 falsos positivos", "f3 e f4 escolhidas entre seis variantes, sem correção"],
    "Q41": ["outra base de pares ou para revisores humanos reais", "paridade entre subgrupos"],
    "Q42": ["2.522 de maior escore", "revisão restrita a essa faixa", "o2 a o4",
            "do delineamento e da documentação disponível, não do trabalho de revisão"],
    "Q44": ["o3 ou f4", "f3 quando houver as macd", "curva de esforço", "não examinados", "só apoia",
            "referência cega"],
    "Q45": ["não alteram a recomendação", "não alimentam os resultados", "o3 e f4 dependem de",
            "hipótese para a nova base de pares", "o1, a mais forte"],
    "Q46": ["25%", "dados à vista", "não testada"],
    "Q47": ["cálculo de poder", "nas três metas", "nenhuma dessas avaliações foi realizada"],
    "Q48": ["36 abaixo dele", "entre ordenar a fila e automatizar a decisão",
            "exercício independente de auditoria das justificativas"],
    "Q49": ["nem reproduz, por si só", "0.7.0", "experimental",
            "exercício independente de auditoria das justificativas"],
}

# Âncora do deck antigo cuja expressão a ficha do projeto leva a um quadro de OUTRA origem. Chave: (S antigo,
# expressão); valor: (quadro novo, motivo). Só entra aqui o que a ficha declara; qualquer outra expressão
# antiga sem destino na origem faz T-ANC falhar.
DESLOCAMENTOS_DE_ANCORA: dict[tuple[str, str], tuple[str, str]] = {
    ("S18", "são hipóteses exploratórias"): (
        "Q35", "ficha de Q35 (seção 1.4): 'são hipóteses exploratórias' é a ressalva do S18 (filtro de NONMATCH e "
               "usos subordinados ao revisor humano), que anunciava o filtro e passa ao selo de Q35 (origem S19)"),
}

# Orientação anexada à falha de T-NUM de um quadro (nunca exceção: o valor fica proibido até sair do quadro).
DICAS_NUMEROS: dict[str, str] = {
    "Q28": "328 e 1.041 não estão na tese: valor só existe em data/fusao_robustez_bootstrap.csv; use a descrição "
           "qualitativa, como na reserva R08",
}

# Números do corpo ou da ressalva de um S antigo que podem faltar nos quadros novos e nas notas: vazia.
# Chave: (S, número normalizado); valor: motivo (mais de 30 caracteres).
EXCECOES_COBERTURA: dict[tuple[str, str], str] = {}

GLOSAS = [("relacionamento de registros", "Q03"), ("área cinza", "Q06"), ("valor preditivo positivo", "Q16")]


# ======================================================================================
# Extração (funções puras, com teste sintético mais abaixo)
# ======================================================================================

_ATRIBUTOS_ACESSIVEIS = re.compile(
    r'(?<![\w-])(?:aria-label|aria-description|title|alt|data-rotulo-indice|data-rotulo-destaque|'
    r'data-rotulo-resto)="([^"]*)"')


@dataclass
class Partes:
    q: dh.QuadroHtml                 # texto do fragmento sem os modelos (`<template>`)
    templates: list[dict]            # aprofundamentos: id, alvo, reserva, h3, texto
    atributos: list[str]             # rótulos acessíveis (aria-label, title, alt...)

    @property
    def texto_modelos(self) -> str:
        return " ".join(t["texto"] for t in self.templates)

    @property
    def texto_visivel(self) -> str:
        """Tudo o que a plateia pode ver: quadro (sem figura SVG), cartões de aprofundamento e rótulos."""
        return " ".join(p for p in (self.q.visivel, self.texto_modelos) if p)

    @property
    def texto_acessivel(self) -> str:
        """O visível mais o texto só para leitor de tela e os rótulos acessíveis."""
        return " ".join(p for p in (self.texto_visivel, self.q.sr, " ".join(self.atributos)) if p)


def _espacar(html_: str) -> str:
    """Separa um elemento que fecha de outro que abre logo em seguida (`</span><b>`; não `</i></mark>`): na tela são itens distintos (flex, tabela), mas o extrator do deck
    antigo, feito para texto corrido, não põe espaço entre elementos de linha e juntaria "passo 6" e "95,0%"."""
    return re.sub(r"(</\w+>)(?=<\w)", r"\1 ", html_)


def _deck(html_: str) -> dh.DocumentoHtml:
    return dh.extrair_deck(_espacar(html_))


def _como_slide(html_: str) -> str:
    return re.sub(r'class="quadro\b', 'class="slide', html_, count=1)


def _extrair(html_: str) -> dh.QuadroHtml:
    d = _deck(_como_slide(html_))
    assert len(d.quadros) == 1, "fragmento sem <section class=\"quadro\"> reconhecível"
    return d.quadros[0]


def partes(frag: str) -> Partes:
    import html as _html
    sem_modelos = re.sub(r"<template\b[^>]*>.*?</template>", " ", frag, flags=re.S)
    templates = []
    for attrs, corpo in re.findall(r"<template\b([^>]*)>(.*?)</template>", frag, flags=re.S):
        a = m.atributos(attrs)
        tq = _deck(f'<section class="slide" id="t">{corpo}</section>').quadros[0]
        h3 = re.search(r"<h3\b[^>]*>(.*?)</h3>", corpo, flags=re.S)
        templates.append({"id": a.get("data-id", ""), "alvo": a.get("data-alvo", ""), "reserva": a.get("data-reserva", ""),
                          "h3": " ".join(m.sem_tags(h3.group(1)).split()) if h3 else "", "texto": tq.visivel})
    rotulos = [_html.unescape(x) for x in _ATRIBUTOS_ACESSIVEIS.findall(frag)]
    return Partes(_extrair(sem_modelos), templates, rotulos)


def _n(texto: str) -> str:
    """Minúsculas, sinal de menos como hífen, espaços únicos."""
    return " ".join(texto.replace("\u2212", "-").replace("\u00a0", " ").lower().split())


def texto_para_ancoras(frag: str) -> str:
    """Título, corpo e selo; sem aprofundamentos; a etiqueta de fila vale pela sigla."""
    sem_modelos = re.sub(r"<template\b[^>]*>.*?</template>", " ", frag, flags=re.S)
    sem_modelos = re.sub(r'<span class="fila" data-fila="(\w+)"[^>]*>.*?</span>', r"\1", sem_modelos, flags=re.S)
    return _extrair(sem_modelos).texto


def ancoras_ausentes(frag: str, expressoes: list[str]) -> list[str]:
    t = _n(texto_para_ancoras(frag))
    return [e for e in expressoes if _n(e) not in t]


def numeros_do_texto(texto: str) -> set[str]:
    """Todos os números do texto, normalizados (inclusive os inteiros pequenos); sem identificadores (O3, R05, F4,
    SHA-256), sem anos de citação entre parênteses e sem o indicador "página n de m"."""
    t = bz._limpar_numeros(texto)
    t = re.sub(r"p[áa]gina\s+\d+\s+de\s+\d+", " ", t, flags=re.I)
    anos = set()
    for par in re.finditer(r"\([^()]*\)", t):
        for a in re.finditer(r"(?<!\d)(?:19|20)\d\d(?!\d)", par.group(0)):
            anos.add(par.start() + a.start())
    saida = set()
    for mm in re.finditer(r"\d+(?:[.,]\d+)*", t):
        antes = t[max(0, mm.start() - 2):mm.start()]
        if antes[-1:].isalpha() or (antes[-1:] == "-" and antes[-2:-1].isalpha()) or antes[-1:] in ("_", "^"):
            continue
        if mm.start() in anos and re.fullmatch(r"\d{4}", mm.group(0)):
            continue
        saida.add(bz.normalizar_numero(mm.group(0)))
    return saida


def _sem_marcas_de_data_e_versao(t: str) -> str:
    return dh._sem_datas_e_versoes(t)


def violacoes_semres(texto: str) -> list[str]:
    achados = []
    for rotulo, padrao in (("id de reserva", r"\bR\d{2}\b"), ("palavra 'reserva'", r"\breservas?\b"),
                           ("'Detalhes:'", r"Detalhes:"), ("id de quadro antigo", r"\bS\d{2}\b")):
        for mm in re.finditer(padrao, texto, flags=re.I if "reserva" in rotulo else 0):
            achados.append(f"{rotulo}: ...{texto[max(0, mm.start() - 40):mm.end() + 40]}...")
    return achados


def termos_proibidos_do_fragmento(frag: str) -> list[str]:
    """dh.termos_proibidos_html sobre todo o texto visível e acessível (sem <code>), não só título, corpo e selo."""
    sem_codigo = re.sub(r"<code\b[^>]*>.*?</code>", " ", frag, flags=re.S)
    p = partes(sem_codigo)
    completo = " ".join(x for x in (p.texto_visivel, " ".join(p.atributos)) if x)
    q = dataclasses.replace(p.q, titulo_sc=completo, corpo_sc="", ressalva_sc="")
    return dh.termos_proibidos_html(q)


def palavras_expandidas(frag: str, rotulo: str) -> tuple[dh.QuadroHtml, int]:
    """Palavras de corpo mais selo no texto final: etiquetas de fila e chave da grade expandidas como na montagem."""
    sem_modelos = re.sub(r"<template\b[^>]*>.*?</template>", " ", frag, flags=re.S)
    try:
        expandido = m._expandir_grades(m._expandir_filas(sem_modelos, rotulo), rotulo)
    except m.ErroMontagem as e:
        pytest.fail(f"{rotulo}: fragmento recusado pela montagem: {e}", pytrace=False)
    q = _extrair(expandido)
    return q, dh.palavras_quadro(q)


def palavras_por_passo(frag: str, rotulo: str) -> list[int]:
    """Palavras de corpo mais selo que a plateia vê em cada passo (índice 0 = passo 1), no texto final da montagem
    (etiquetas de fila e chave da grade expandidas).

    Semântica do LEIAME ("Passos e revelação"): o passo k mostra tudo o que tem `data-passo` menor ou igual a k;
    um elemento sem `data-passo` aparece desde o passo 1; o título e o selo aparecem no passo 1 e ficam; um
    `data-passo` aninhado vale pelo maior valor entre o elemento e os seus ancestrais (a CSS esconde o pai);
    `data-passo` acima de `data-passos` nunca aparece. Não há passo exclusivo nem substituição de texto: a revelação
    é cumulativa (só figuras e mapa têm listas por passo, e são SVG, fora da contagem de palavras).
    """
    por_passo = palavras_novas_por_passo(frag, rotulo)
    visiveis, acumulado = [], 0
    for n in por_passo:
        acumulado += n
        visiveis.append(acumulado)
    return visiveis


def palavras_novas_por_passo(frag: str, rotulo: str) -> list[int]:
    """Palavras de corpo mais selo que cada passo acrescenta (índice 0 = passo 1)."""
    from bs4 import BeautifulSoup, Comment
    sem_modelos = re.sub(r"<template\b[^>]*>.*?</template>", " ", frag, flags=re.S)
    try:
        expandido = m._expandir_grades(m._expandir_filas(sem_modelos, rotulo), rotulo)
    except m.ErroMontagem as e:
        pytest.fail(f"{rotulo}: fragmento recusado pela montagem: {e}", pytrace=False)
    # espaço em volta das tags de bloco, como faz o extrator do deck antigo (dh.BLOCOS)
    blocos = "|".join(sorted(dh.BLOCOS))
    expandido = re.sub(rf"(</?(?:{blocos})\b[^>]*>)", r" \1 ", _espacar(expandido))
    raiz = BeautifulSoup(expandido, "html.parser").find("section")
    n_passos = int(m.atributos(re.match(r"\s*<section\b([^>]*)>", sem_modelos).group(1)).get("data-passos", "1") or 1)
    grupos: dict[int, list[str]] = {k: [] for k in range(1, n_passos + 1)}
    for no in raiz.find_all(string=True):
        if isinstance(no, Comment):
            continue
        pais = [no.parent, *no.parent.parents]
        if any(getattr(a, "name", None) in ("svg", "script", "style", "template") for a in pais):
            continue
        classes = [set(a.get("class", [])) for a in pais if getattr(a, "attrs", None) is not None]
        if any("sr" in c for c in classes) or not any(c & {"corpo", "ressalva"} for c in classes):
            continue
        passo = 1
        for a in pais:
            v = getattr(a, "attrs", {}).get("data-passo") if getattr(a, "attrs", None) is not None else None
            if v and str(v).isdigit():
                passo = max(passo, int(v))
        if passo in grupos:
            grupos[passo].append(str(no))
    return [bz.contar_palavras("".join(grupos[k])) for k in range(1, n_passos + 1)]


def palavras_por_pagina(frag: str, com_comum: bool = False) -> list[int]:
    """Palavras de cada página de uma reserva (`.pagina`). Com `com_comum=True`, soma o texto fora das páginas (linha
    de abertura e selo; nunca o título curto nem o controle 'voltar') a cada página (leitura conservadora, só
    informativa). Sem `.pagina`, a reserva inteira é uma página."""
    from bs4 import BeautifulSoup
    sem_modelos = re.sub(r"<template\b[^>]*>.*?</template>", " ", frag, flags=re.S)
    soup = BeautifulSoup(sem_modelos, "html.parser")
    raiz = soup.find("section")
    paginas = raiz.select(".pagina")

    def contar(html_: str) -> int:
        q = _deck(f'<section class="slide" id="t">{html_}</section>').quadros[0]
        return bz.contar_palavras(re.sub(r"p[áa]gina\s+\d+\s+de\s+\d+", " ", q.visivel, flags=re.I))

    if not paginas:
        copia = copy.copy(raiz)
        for el in copia.select(".titulo, .voltar, [data-voltar]"):
            el.decompose()
        return [contar(copia.decode_contents())]
    comum = copy.copy(raiz)
    for el in comum.select(".pagina, .titulo, .voltar, [data-voltar]"):
        el.decompose()
    palavras_comuns = contar(comum.decode_contents())
    return [(palavras_comuns if com_comum else 0) + contar(p.decode_contents()) for p in paginas]


def comparar_numeros_reserva(novo: set[str], antigo: set[str]) -> tuple[list[str], list[str]]:
    """(faltam no novo, sobram no novo), ordenados."""
    return sorted(antigo - novo), sorted(novo - antigo)


# ======================================================================================
# Fixtures
# ======================================================================================

@pytest.fixture(scope="module")
def ordem() -> dict:
    return m.carregar_ordem()


@pytest.fixture(scope="module")
def frag_q() -> dict[str, str]:
    return m.listar_fragmentos("quadros", "Q")


@pytest.fixture(scope="module")
def frag_r() -> dict[str, str]:
    return m.listar_fragmentos("reservas", "R")


@pytest.fixture(scope="module")
def antigo() -> dict[str, dh.QuadroHtml]:
    return _deck(dh.DECK.read_bytes().decode("utf-8")).por_id


@pytest.fixture(scope="module")
def tese_numeros() -> set[str]:
    return bz.numeros_da_tese()


@pytest.fixture(scope="module")
def tese_texto() -> str:
    return bz.sem_comentarios("\n".join(c.read_text(encoding="utf-8") for c in sorted(bz.TESE_DIR.rglob("*.tex"))
                                         if c.name != "tese_rev_diff.tex"))


@pytest.fixture(scope="module")
def numeros_do_deck_antigo(antigo) -> set[str]:
    todos: set[str] = set()
    for q in antigo.values():
        todos.update(bz.tokens_numericos(_sem_marcas_de_data_e_versao(q.visivel + " " + q.svg_texto)))
    return todos


@pytest.fixture(scope="module")
def notas() -> tuple[dict[str, list[str]], list[str]]:
    """Cadeias de texto das notas por quadro (só strings: chaves e números de tempo não contam) e erros de leitura."""
    def coletar(obj, saida: list[str]) -> None:
        if isinstance(obj, str):
            saida.append(obj)
        elif isinstance(obj, dict):
            for v in obj.values():
                coletar(v, saida)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                coletar(v, saida)

    por_quadro: dict[str, list[str]] = {}
    erros: list[str] = []
    for nome in ("I", "II", "III", "IV"):
        caminho = ONLINE / "notas" / f"{nome}.yaml"
        if not caminho.exists():
            continue
        try:
            dados = yaml.safe_load(caminho.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as e:  # arquivo em edição por outro agente
            erros.append(f"{caminho.name}: {type(e).__name__}")
            continue
        for qid, entrada in (dados.get("quadros") or {}).items():
            saida: list[str] = []
            coletar(entrada, saida)
            por_quadro[str(qid)] = saida
    return por_quadro, erros


@pytest.fixture(scope="module")
def montado() -> tuple[str | None, str]:
    """(HTML montado ou None, erro). A montagem provisória aceita fragmentos faltantes."""
    try:
        return m.montar(), ""
    except Exception as e:  # noqa: BLE001  qualquer falha vira motivo explícito, nunca passa em falso
        return None, f"{type(e).__name__}: {e}"


@pytest.fixture(scope="module")
def figuras_geradas() -> dict[str, str]:
    return fsvg.render_all(anotacoes=True, variante="online")


# ======================================================================================
# Modo completo
# ======================================================================================

@deck_completo
def test_completo_50_quadros_e_26_reservas(frag_q, frag_r):
    if not COMPLETO:
        pytest.skip("modo completo desligado: defina DECK_ONLINE_COMPLETO=1 para exigir os 50 quadros e as 26 reservas")
    faltam_q = [q for q in Q_IDS if q not in frag_q]
    faltam_r = [r for r in R_IDS if r not in frag_r]
    assert not faltam_q and not faltam_r, (
        f"faltam {len(faltam_q)} quadros ({', '.join(faltam_q)}) e {len(faltam_r)} reservas ({', '.join(faltam_r)})")


# ======================================================================================
# T-ANC
# ======================================================================================

def test_anc_tabela_so_traz_quadros_da_ordem_e_expressoes_em_minusculas(ordem):
    for qid, exprs in ANCORAS_ONLINE.items():
        assert qid in ordem["quadros"], qid
        assert exprs, qid
        for e in exprs:
            assert e == _n(e) or e == e.replace("\u2212", "\u2212"), f"{qid}: expressão fora da forma normal: {e!r}"
            assert e.lower() == e, f"{qid}: expressão com maiúscula: {e!r}"


@pytest.mark.parametrize("qid", sorted(ANCORAS_ONLINE))
def test_anc_quadro_traz_as_expressoes_da_ficha(qid, frag_q):
    exigir(qid in frag_q, f"{qid}: fragmento ainda não existe (text/slides/online/quadros/{qid}.html)")
    ausentes = ancoras_ausentes(frag_q[qid], ANCORAS_ONLINE[qid])
    assert not ausentes, (f"{qid}: faltam no título, no corpo ou no selo (aprofundamentos não valem): {ausentes}\n"
                          f"texto conferido: {texto_para_ancoras(frag_q[qid])}")


def test_anc_toda_expressao_do_deck_antigo_tem_destino_no_deck_novo(ordem):
    """ANCORAS_HTML do deck antigo: cada expressão precisa estar na tabela de algum quadro novo cuja origem inclui o
    S antigo (a expressão antiga pode estar contida na nova: '25' em '25%'); desvios só em DESLOCAMENTOS_DE_ANCORA."""
    sem_destino = []
    for ancora, s, exprs in dh.ANCORAS_HTML:
        for e in exprs:
            candidatos = [q for q, nova in ANCORAS_ONLINE.items() if s in ordem["quadros"][q]["origem"]
                          and any(_n(e) in _n(x) for x in nova)]
            if candidatos:
                continue
            desloc = DESLOCAMENTOS_DE_ANCORA.get((s, e))
            if desloc and any(_n(e) in _n(x) for x in ANCORAS_ONLINE.get(desloc[0], [])):
                continue
            sem_destino.append(f"{s} ({ancora}): '{e}'")
    assert not sem_destino, "âncoras do deck antigo sem destino em quadro novo de mesma origem:\n" + "\n".join(sem_destino)


def test_anc_conteudo_acrescentado_ao_quadro_antigo_tem_destino(ordem):
    """CONTEUDO_ACRESCENTADO_AO_QUADRO (expressões que o deck antigo trouxe da fala para o quadro) também migra."""
    sem_destino = []
    for s, exprs in dh.CONTEUDO_ACRESCENTADO_AO_QUADRO:
        for e in exprs:
            ok = any(s in ordem["quadros"][q]["origem"] and any(_n(e) in _n(x) for x in nova)
                     for q, nova in ANCORAS_ONLINE.items())
            if not ok:
                sem_destino.append(f"{s}: '{e}'")
    assert not sem_destino, "conteúdo do quadro antigo sem destino em quadro novo de mesma origem:\n" + "\n".join(sem_destino)


def test_anc_deslocamentos_tem_motivo_e_destino_declarado(ordem):
    antigas = {(s, e) for _, s, exprs in dh.ANCORAS_HTML for e in exprs}
    for chave, (qid, motivo) in DESLOCAMENTOS_DE_ANCORA.items():
        assert chave in antigas, f"{chave}: não é âncora antiga"
        assert len(motivo) > 30, f"{chave}: deslocamento sem motivo e fonte"
        assert any(_n(chave[1]) in _n(x) for x in ANCORAS_ONLINE[qid]), f"{chave}: {qid} não traz a expressão"
        assert chave[0] not in ordem["quadros"][qid]["origem"], f"{chave}: não é deslocamento (a origem de {qid} inclui {chave[0]})"


def test_anc_objetivos_da_tabela_estao_no_s05_antigo(antigo):
    s05 = _n(antigo["S05"].corpo)
    for o in (OBJ1, OBJ2, OBJ3, OBJ4, OBJ5):
        assert o in s05, f"objetivo fora do S05 antigo: {o}"


def test_anc_q07_traz_o_objetivo_geral_literal_do_s04(frag_q, antigo):
    exigir("Q07" in frag_q, "Q07: fragmento ainda não existe")
    objetivo = _n(antigo["S04"].corpo)
    assert objetivo.startswith("desenvolver e avaliar um pós-processamento")
    assert objetivo in _n(texto_para_ancoras(frag_q["Q07"])), "Q07 não traz o objetivo geral do S04 sem alteração"


# ======================================================================================
# T-COB
# ======================================================================================

def test_cob_todo_s_e_origem_de_algum_q(ordem, frag_q):
    origens = {s for v in ordem["quadros"].values() for s in v["origem"]}
    assert set(S_IDS) <= origens, f"S sem quadro novo de origem em ordem.yaml: {sorted(set(S_IDS) - origens)}"
    for qid, frag in frag_q.items():  # o data-origem do fragmento existente confirma o ordem.yaml
        a = m.atributos(re.match(r"\s*<section\b([^>]*)>", frag).group(1))
        assert set(a.get("data-origem", "").split()) == set(ordem["quadros"][qid]["origem"]), \
            f"{qid}: data-origem difere de ordem.yaml"


def test_cob_excecoes_so_com_motivo():
    for chave, motivo in EXCECOES_COBERTURA.items():
        assert len(motivo) > 30, f"exceção {chave} sem motivo e fonte"


@pytest.mark.parametrize("sid", S_IDS)
def test_cob_numeros_do_s_antigo_estao_nos_quadros_de_origem_ou_nas_notas(sid, ordem, frag_q, antigo, notas):
    quadros_s = [q for q, v in ordem["quadros"].items() if sid in v["origem"]]
    assert quadros_s, f"{sid} não é origem de nenhum quadro novo"
    referencia = numeros_do_texto(" ".join((antigo[sid].corpo, antigo[sid].ressalva)))
    por_nota, erros_notas = notas
    cobertos: set[str] = set()
    for qid in quadros_s:
        if qid not in frag_q:
            continue
        p = partes(frag_q[qid])
        cobertos |= numeros_do_texto(p.texto_visivel)
        cobertos |= numeros_do_texto(" ".join(por_nota.get(qid, [])))
    faltam = sorted(n for n in referencia - cobertos if (sid, n) not in EXCECOES_COBERTURA)
    ausentes = [q for q in quadros_s if q not in frag_q]
    if ausentes and (faltam or COMPLETO):
        exigir(False, f"{sid}: faltam os fragmentos {ausentes}; números do corpo e da ressalva do {sid} antigo "
                      f"ainda sem destino: {faltam}")
    assert not faltam, (f"{sid}: números do corpo e da ressalva do quadro antigo que nenhum quadro de origem "
                        f"({', '.join(quadros_s)}) nem as notas trazem: {faltam}"
                        + (f" (notas ilegíveis: {erros_notas})" if erros_notas else ""))


# ======================================================================================
# T-RES
# ======================================================================================

@pytest.mark.parametrize("rid", R_IDS)
def test_res_numeros_da_reserva_nova_iguais_aos_da_antiga(rid, frag_r, antigo):
    exigir(rid in frag_r, f"{rid}: fragmento ainda não existe (text/slides/online/reservas/{rid}.html)")
    velho = antigo[rid]
    referencia = numeros_do_texto(" ".join((velho.titulo, velho.corpo, velho.ressalva)))
    novo = numeros_do_texto(partes(frag_r[rid]).q.visivel)
    faltam, sobram = comparar_numeros_reserva(novo, referencia)
    assert not faltam and not sobram, (
        f"{rid}: o conjunto de números do texto visível (todas as páginas) difere do título, do corpo e da ressalva da "
        f"{rid} antiga.\n  faltam no deck novo: {faltam}\n  a mais no deck novo: {sobram}")


# ======================================================================================
# T-NUM
# ======================================================================================

def _numeros_fora_da_tese(texto: str, tese: set[str]) -> list[str]:
    return [f"{n} (...{t}...)" for n, t in dh.numeros_ausentes_html(texto, tese)]


@pytest.mark.parametrize("qid", Q_IDS + R_IDS)
def test_num_numero_visivel_existe_na_tese_ou_no_registro(qid, frag_q, frag_r, tese_numeros):
    frag = {**frag_q, **frag_r}.get(qid)
    exigir(frag is not None, f"{qid}: fragmento ainda não existe")
    p = partes(frag)
    # texto visível do quadro e dos aprofundamentos, sem o conteúdo de <code> (nomes de função e de arquivo)
    texto = re.sub(r"\s+", " ", p.texto_visivel)
    texto = re.sub(r"Defesa de doutorado, \d{4}", " ", texto)   # ano da defesa na capa (15/01/2027): não é número da tese
    problemas = _numeros_fora_da_tese(texto, tese_numeros)
    dica = f"\n  orientação: {DICAS_NUMEROS[qid]}" if qid in DICAS_NUMEROS and problemas else ""
    assert not problemas, f"{qid}: números fora da tese e do registro: {problemas}{dica}"


@pytest.mark.parametrize("qid", Q_IDS + R_IDS)
def test_num_aprofundamento_nao_traz_numero_novo_ao_deck_atual(qid, frag_q, frag_r, numeros_do_deck_antigo):
    """D7: o texto dos aprofundamentos só usa números que o deck atual (defesa.html) já traz."""
    frag = {**frag_q, **frag_r}.get(qid)
    exigir(frag is not None, f"{qid}: fragmento ainda não existe")
    p = partes(frag)
    novos = []
    for t in p.templates:
        for n in bz.tokens_numericos(_sem_marcas_de_data_e_versao(t["texto"])):
            if n.lstrip("-+") not in numeros_do_deck_antigo:
                novos.append(f"{t['id']}: {n}")
    assert not novos, f"{qid}: números de aprofundamento ausentes do deck atual: {novos}"


@pytest.mark.parametrize("qid", Q_IDS + R_IDS)
def test_num_datas_e_versoes_estao_na_tese(qid, frag_q, frag_r, tese_texto):
    """dh.numeros_ausentes_html tira datas e versões antes do confronto; elas têm este teste (como H9 do deck antigo)."""
    frag = {**frag_q, **frag_r}.get(qid)
    exigir(frag is not None, f"{qid}: fragmento ainda não existe")
    texto = partes(frag).texto_visivel
    ausentes = [f"{d:02d}/{mes:02d}/{a}" for d, mes, a in dh.datas_do_texto(texto)
                if dh.formato_da_data_na_tese(d, mes, a, tese_texto) is None]
    apendices = bz.sem_comentarios(dh.APENDICE_PACOTE.read_text(encoding="utf-8")
                                   + dh.APENDICE_GZCMD.read_text(encoding="utf-8"))
    versoes = [v for v in dh.versoes_do_texto(texto) if v not in apendices]
    assert not ausentes, f"{qid}: datas que a tese não traz: {ausentes}"
    assert not versoes, f"{qid}: versões que os apêndices não trazem: {versoes}"


# ======================================================================================
# T-SEMRES
# ======================================================================================

@pytest.mark.parametrize("qid", Q_IDS)
def test_semres_quadro_sem_reserva_nem_id_de_quadro_antigo(qid, frag_q):
    exigir(qid in frag_q, f"{qid}: fragmento ainda não existe")
    p = partes(frag_q[qid])
    achados = violacoes_semres(p.texto_acessivel)
    assert not achados, f"{qid}: texto visível, aprofundamentos ou rótulos acessíveis com remissão proibida: {achados}"


def test_semres_espinha_sem_reserva_nem_id_de_quadro_antigo():
    svg = (ONLINE / "espinha.svg").read_text(encoding="utf-8")
    textos = re.findall(r">([^<]+)<", svg) + re.findall(r'(?:aria-label|title|alt)="([^"]*)"', svg)
    achados = violacoes_semres(" ".join(textos))
    assert not achados, f"espinha.svg: {achados}"


@pytest.mark.parametrize("nome", ["curva_esforco", "incerteza_ordenacoes"])
def test_semres_figuras_dos_quadros_principais_sem_remissao(nome, figuras_geradas):
    svg = figuras_geradas[nome]
    textos = re.findall(r">([^<]+)<", svg) + re.findall(r'(?:aria-label|title|alt)="([^"]*)"', svg)
    achados = violacoes_semres(" ".join(textos))
    assert not achados, f"figura {nome} (variante online): {achados}"


# ======================================================================================
# T-TER
# ======================================================================================

@pytest.mark.parametrize("qid", Q_IDS + R_IDS)
def test_ter_termos_proibidos_e_coorte(qid, frag_q, frag_r):
    frag = {**frag_q, **frag_r}.get(qid)
    exigir(frag is not None, f"{qid}: fragmento ainda não existe")
    achados = termos_proibidos_do_fragmento(frag)
    p = partes(frag)
    for mm in re.finditer(r"coorte", p.texto_acessivel, flags=re.I):
        achados.append(f"{qid}: 'coorte': ...{p.texto_acessivel[max(0, mm.start() - 40):mm.end() + 40]}...")
    assert not achados, "\n".join(achados)


# ======================================================================================
# T-GLOSA
# ======================================================================================

def _ocorrencias(expr: str, texto: str) -> int:
    return len(re.findall(re.escape(expr), " ".join(texto.split()), flags=re.I))


def _textos_visiveis(frag_q: dict[str, str], frag_r: dict[str, str]) -> dict[str, str]:
    return {i: partes(f).q.visivel for i, f in {**frag_q, **frag_r}.items()}


@pytest.mark.parametrize("expressao,dono", GLOSAS, ids=[e for e, _ in GLOSAS])
def test_glosa_nenhuma_ocorrencia_fora_do_quadro_dono(expressao, dono, frag_q, frag_r):
    achadas = {i: _ocorrencias(expressao, t) for i, t in _textos_visiveis(frag_q, frag_r).items() if i != dono}
    achadas = {i: n for i, n in achadas.items() if n}
    assert not achadas, f"'{expressao}' fora de {dono} (glosa só no quadro certo): {achadas}"


@pytest.mark.parametrize("expressao,dono", GLOSAS, ids=[e for e, _ in GLOSAS])
def test_glosa_exatamente_uma_vez_no_quadro_dono(expressao, dono, frag_q, frag_r):
    exigir(dono in frag_q, f"{dono}: fragmento ainda não existe")
    n = _ocorrencias(expressao, partes(frag_q[dono]).q.visivel)
    assert n == 1, f"'{expressao}' aparece {n} vez(es) em {dono} (esperado uma, na glosa)"


def test_glosa_q03_q06_e_q16_usam_a_forma_com_parenteses(frag_q):
    formas = {"Q03": "linkage (relacionamento de registros)", "Q06": "(área cinza)", "Q16": "valor preditivo positivo (VPP)"}
    for qid, forma in formas.items():
        if qid not in frag_q:
            continue
        assert _n(forma) in _n(partes(frag_q[qid]).q.visivel), f"{qid}: glosa sem a forma '{forma}'"


def test_glosa_asr_expandido_uma_vez_e_so_em_q16(frag_q):
    """A glosa é a forma entre parênteses; um rótulo "ASR · arranjo sequencial recalibrado" depois de Q16 não é glosa."""
    exigir("Q16" in frag_q, "Q16: fragmento ainda não existe")
    expr = "arranjo sequencial recalibrado (ASR)"
    assert _ocorrencias(expr, partes(frag_q["Q16"]).q.visivel) == 1, "Q16: falta 'arranjo sequencial recalibrado (ASR)', uma vez"
    fora = {i: _ocorrencias(expr, partes(f).q.visivel) for i, f in frag_q.items() if i != "Q16"}
    fora = {i: n for i, n in fora.items() if n}
    assert not fora, f"'{expr}' fora de Q16: {fora}"


@pytest.mark.parametrize("qid", Q_IDS[:5])
def test_glosa_grey_area_nao_aparece_antes_de_q06(qid, frag_q):
    exigir(qid in frag_q, f"{qid}: fragmento ainda não existe")
    t = partes(frag_q[qid]).texto_acessivel
    assert not re.search(r"grey area", t, flags=re.I), f"{qid}: 'grey area' antes de Q06"


@pytest.mark.parametrize("qid", Q_IDS[:15])
def test_glosa_asr_e_vpp_nao_aparecem_antes_de_q16(qid, frag_q):
    exigir(qid in frag_q, f"{qid}: fragmento ainda não existe")
    t = partes(frag_q[qid]).texto_acessivel
    achados = re.findall(r"\b(?:ASR|VPP)\b", t)
    assert not achados, f"{qid}: {sorted(set(achados))} antes de Q16"


def test_glosa_rodape_de_glossario_nao_antecipa_glosas(montado, frag_q, ordem):
    """O rodapé gerado (`.glossa`) é texto visível: não pode trazer as glosas nem antecipar grey area, ASR e VPP."""
    html_, erro = montado
    exigir(html_ is not None, f"montagem indisponível: {erro}")
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html_, "html.parser")
    idx = {q: i for i, q in enumerate(ordem["quadros"])}
    problemas = []
    for qid in frag_q:
        sec = soup.find("section", id=qid)
        glossa = " ".join(g.get_text(" ") for g in sec.select(".glossa")) if sec else ""
        for expr, dono in GLOSAS:
            if glossa and re.search(re.escape(expr), glossa, flags=re.I):
                problemas.append(f"{qid}: rodapé repete a glosa '{expr}' (só em {dono})")
        if idx[qid] < idx["Q06"] and re.search(r"grey area", glossa, flags=re.I):
            problemas.append(f"{qid}: rodapé traz 'grey area' antes de Q06")
        if idx[qid] < idx["Q16"] and re.search(r"\b(?:ASR|VPP)\b", glossa):
            problemas.append(f"{qid}: rodapé traz ASR ou VPP antes de Q16")
    assert not problemas, "\n".join(problemas)


def test_glosa_openreclink_e_apresentado_como_sucessor_do_reclink_em_q05(frag_q):
    exigir("Q05" in frag_q, "Q05: fragmento ainda não existe")
    assert "sucessor do reclink" in _n(partes(frag_q["Q05"]).q.visivel), "Q05: falta 'sucessor do RecLink'"
    antes = [q for q in Q_IDS[:4] if q in frag_q and "sucessor do reclink" in _n(partes(frag_q[q]).texto_visivel)]
    assert not antes, f"'sucessor do RecLink' antes de Q05: {antes}"


# ======================================================================================
# T-PAL
# ======================================================================================

def _limite_do_quadro(qid: str) -> int:
    return MAX_PALAVRAS_SINTESE if qid in SINTESE else MAX_PALAVRAS_COMUM


@pytest.mark.parametrize("qid", Q_IDS)
def test_pal_corpo_mais_selo_visivel_num_mesmo_passo_dentro_do_limite(qid, frag_q):
    """Limite do que a banca vê de uma vez: máximo, entre os passos, de palavras de corpo mais selo visíveis."""
    exigir(qid in frag_q, f"{qid}: fragmento ainda não existe")
    visiveis = palavras_por_passo(frag_q[qid], qid)
    limite = _limite_do_quadro(qid)
    pior = max(range(len(visiveis)), key=lambda i: (visiveis[i], -i))
    novas = palavras_novas_por_passo(frag_q[qid], qid)
    assert visiveis[pior] <= limite, (
        f"{qid}: no passo {pior + 1} de {len(visiveis)} a plateia vê {visiveis[pior]} palavras de corpo mais selo "
        f"(limite {limite}). Visíveis por passo: {visiveis}; acrescentadas por passo: {novas}. "
        f"A revelação é cumulativa (LEIAME, 'Passos e revelação'): o último passo mostra o quadro inteiro.")


@pytest.mark.parametrize("qid", Q_IDS)
def test_pal_total_do_quadro_somando_os_passos_com_teto_folgado(qid, frag_q):
    """Pega o quadro que virou texto corrido em passos: total das palavras acrescentadas em todos os passos."""
    exigir(qid in frag_q, f"{qid}: fragmento ainda não existe")
    novas = palavras_novas_por_passo(frag_q[qid], qid)
    teto = int(FATOR_TETO_TOTAL * _limite_do_quadro(qid))
    assert sum(novas) <= teto, (f"{qid}: {sum(novas)} palavras de corpo mais selo somando os {len(novas)} passos "
                                f"(teto {teto} = {FATOR_TETO_TOTAL} x {_limite_do_quadro(qid)}); "
                                f"acrescentadas por passo: {novas}")


@pytest.mark.parametrize("qid", Q_IDS)
def test_pal_titulo_ate_24_palavras(qid, frag_q):
    exigir(qid in frag_q, f"{qid}: fragmento ainda não existe")
    q = _extrair(re.sub(r"<template\b[^>]*>.*?</template>", " ", frag_q[qid], flags=re.S))
    n = bz.contar_palavras(q.titulo)
    assert 1 <= n <= MAX_PALAVRAS_TITULO, f"{qid}: título com {n} palavras (limite {MAX_PALAVRAS_TITULO}): {q.titulo}"


@pytest.mark.parametrize("rid", R_IDS)
def test_pal_reserva_ate_170_palavras_por_pagina(rid, frag_r):
    exigir(rid in frag_r, f"{rid}: fragmento ainda não existe")
    por_pagina = palavras_por_pagina(frag_r[rid])
    excedidas = {i + 1: n for i, n in enumerate(por_pagina) if n > MAX_PALAVRAS_PAGINA_RESERVA}
    assert not excedidas, (f"{rid}: página(s) acima de {MAX_PALAVRAS_PAGINA_RESERVA} palavras: {excedidas} "
                           f"(palavras próprias por página: {por_pagina}; com a linha de abertura e o selo: "
                           f"{palavras_por_pagina(frag_r[rid], com_comum=True)}); passe o conteúdo para outra página (.pagina)")


@pytest.mark.parametrize("rid", R_IDS)
def test_pal_reserva_tem_as_paginas_de_ordem_yaml(rid, frag_r, ordem):
    exigir(rid in frag_r, f"{rid}: fragmento ainda não existe")
    esperado = ordem["reservas"][rid]["paginas"]
    n = len(re.findall(r'class="(?:[^"]*\s)?pagina(?:\s[^"]*)?"', re.sub(r"<template\b[^>]*>.*?</template>", " ", frag_r[rid], flags=re.S)))
    assert n == esperado, f"{rid}: {n} elemento(s) .pagina; ordem.yaml declara {esperado}"


# ======================================================================================
# Casos sintéticos: provam que os contratos falham quando devem
# ======================================================================================

FRAG_SINTETICO = (
    '<section class="quadro" id="Q99" data-tipo="principal" data-bloco="I" data-origem="S02" data-passos="1">'
    '<header><h2 class="titulo">Título com <i>linkage</i> (relacionamento de registros)</h2></header>'
    '<div class="corpo"><p>Nenhuma fusão superou <span class="fila" data-fila="O3"></span> em 61.485 potenciais pares '
    '(Brasil, 2026). Q27 e R03 não contam.</p><code>v3.1</code></div>'
    '<footer class="pe"><p class="ressalva selo"><span class="rotulo-selo">Condições</span> <i>post hoc</i> · '
    'base de pares única</p></footer>'
    '<template class="aprofundamento" data-id="Q99.x" data-alvo=".corpo" data-reserva="R03">'
    '<h3>Nome do cartão</h3><p>Cartão com 300 desempates.</p></template></section>')


def test_sintetico_partes_separa_modelos_e_rotulos():
    p = partes(FRAG_SINTETICO)
    assert "Rótulo" not in p.q.visivel and "300" not in p.q.visivel
    assert p.templates == [{"id": "Q99.x", "alvo": ".corpo", "reserva": "R03", "h3": "Nome do cartão",
                            "texto": "Nome do cartão Cartão com 300 desempates."}]
    assert "300 desempates" in p.texto_visivel
    assert partes('<section class="quadro" id="Q98"><div class="corpo"><p aria-label="rotulo R08">x</p></div>'
                  '</section>').atributos == ["rotulo R08"]


def test_sintetico_fechamentos_seguidos_nao_ganham_espaco_antes_da_pontuacao():
    frag = '<section class="quadro" id="Q96"><div class="corpo"><p>na <mark><i>grey area</i></mark>, região</p></div></section>'
    assert "na grey area, região" in partes(frag).q.corpo


def test_sintetico_elementos_adjacentes_viram_palavras_separadas():
    frag = ('<section class="quadro" id="Q98"><div class="corpo"><p><span>passo 6</span><b>95,0%</b></p>'
            '<p class="x"><b>21</b><span>falsos positivos</span> e F<sub>1</sub></p></div></section>')
    assert "passo 6 95,0%" in partes(frag).q.corpo and "21 falsos positivos e F1" in partes(frag).q.corpo
    assert ancoras_ausentes(frag, ["21 falsos positivos"]) == []


def test_sintetico_ancoras_usam_titulo_corpo_e_selo_e_a_sigla_da_etiqueta():
    assert ancoras_ausentes(FRAG_SINTETICO, ["nenhuma fusão superou o3", "base de pares única", "post hoc",
                                              "linkage (relacionamento de registros)", "61.485"]) == []
    assert ancoras_ausentes(FRAG_SINTETICO, ["300 desempates", "a validar"]) == ["300 desempates", "a validar"]
    assert ancoras_ausentes("<section class=\"quadro\" id=\"Q99\"><div class=\"corpo\"><p>\u221238 e \u22121.203</p></div></section>",
                            ["-38 e -1.203"]) == []


def test_sintetico_numeros_do_texto_incluem_pequenos_e_excluem_identificadores_e_anos_de_citacao():
    assert numeros_do_texto("meta de 9 e 23 em Q27, R03, F4, SHA-256 (Brasil, 2026), 2.522 e 0,862; página 1 de 2") \
        == {"9", "23", "2522", "0.862"}
    assert numeros_do_texto("Estudos 2 e 3; \u221238 e \u22121.203") == {"2", "3", "38", "1203"}


def test_sintetico_comparacao_de_numeros_da_reserva_acusa_falta_e_sobra():
    assert comparar_numeros_reserva({"1", "2"}, {"1", "2"}) == ([], [])
    assert comparar_numeros_reserva({"1", "3"}, {"1", "2"}) == (["2"], ["3"])


@pytest.mark.parametrize("texto", ["reserva R08", "(S14)", "Detalhes: reservas R16", "ver R03", "as reservas"])
def test_sintetico_semres_detecta(texto):
    assert violacoes_semres(texto), texto


def test_sintetico_semres_nao_acusa_preservacao_nem_ids_de_fila():
    assert violacoes_semres("preservação do corte; O3, F4 e Q27; 36 pares") == []


def test_sintetico_termos_proibidos_coorte_e_travessao():
    ruim = FRAG_SINTETICO.replace("Nenhuma fusão", "Nenhuma — fusão")
    assert termos_proibidos_do_fragmento(ruim)
    assert termos_proibidos_do_fragmento(FRAG_SINTETICO) == []
    assert re.search(r"coorte", partes(FRAG_SINTETICO.replace("Nenhuma", "Nenhuma coorte")).texto_acessivel)


def test_sintetico_palavras_expandem_etiquetas_e_ignoram_titulo_e_modelos():
    _, n = palavras_expandidas(FRAG_SINTETICO, "Q99")
    sem_etiqueta = FRAG_SINTETICO.replace('<span class="fila" data-fila="O3"></span>', "O3")
    _, n0 = palavras_expandidas(sem_etiqueta, "Q99")
    assert n == n0 + 1  # "O3 · probabilidade": "·" não é palavra; entra "probabilidade"
    assert n < 40


def test_sintetico_palavras_por_passo_sao_cumulativas_e_respeitam_aninhamento():
    frag = ('<section class="quadro" id="Q97" data-passos="3"><header><h2 class="titulo">T t t</h2></header>'
            '<div class="corpo"><p>um dois</p><p data-passo="2">três quatro cinco</p>'
            '<div data-passo="3"><p>seis <span data-passo="2">sete</span></p></div><p data-passo="9">oculto</p></div>'
            '<footer class="pe"><p class="ressalva selo">selo um</p></footer>'
            '<template class="aprofundamento" data-id="Q97.x" data-alvo=".corpo"><h3>x</h3><p>fora fora</p></template></section>')
    assert palavras_novas_por_passo(frag, "Q97") == [4, 3, 2]
    assert palavras_por_passo(frag, "Q97") == [4, 7, 9]
    plano = frag.replace(' data-passo="2"', "").replace(' data-passo="3"', "").replace(' data-passo="9"', "")
    assert palavras_por_passo(plano, "Q97")[-1] == palavras_expandidas(plano, "Q97")[1]


def test_sintetico_palavras_por_pagina_somam_o_texto_comum_e_ignoram_titulo():
    reserva = ('<section class="quadro" id="R99" data-tipo="reserva"><header><h2 class="titulo">Título curto da reserva</h2>'
               '<a class="voltar" href="#Q01">← voltar</a></header><p class="abertura">linha de abertura aqui</p>'
               '<div class="pagina"><p>um dois três</p></div><div class="pagina"><p>quatro cinco</p>'
               '<p class="ressalva selo">selo</p></div><span aria-hidden="true">página 1 de 2</span></section>')
    assert palavras_por_pagina(reserva) == [3, 2 + 1]
    assert palavras_por_pagina(reserva, com_comum=True) == [4 + 3, 4 + 3]
    sem_paginas = '<section class="quadro" id="R98"><h2 class="titulo">T t t</h2><p>a b c</p></section>'
    assert palavras_por_pagina(sem_paginas) == [3]


def test_sintetico_glosa_conta_so_texto_visivel():
    p = partes(FRAG_SINTETICO)
    assert _ocorrencias("relacionamento de registros", p.q.visivel) == 1
    assert _ocorrencias("relacionamento de registros", "relacionamento de registros e RELACIONAMENTO de  registros") == 2


def test_sintetico_exigir_pula_ou_falha_conforme_o_modo(monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "COMPLETO", False)
    with pytest.raises(pytest.skip.Exception):
        exigir(False, "falta fragmento")
    monkeypatch.setattr(sys.modules[__name__], "COMPLETO", True)
    with pytest.raises(pytest.fail.Exception):
        exigir(False, "falta fragmento")
    exigir(True, "nunca falha")
