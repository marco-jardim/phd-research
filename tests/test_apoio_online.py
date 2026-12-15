"""Contratos do console de apoio da defesa online (text/slides/defesa_online_apoio.html), fatia F8.

T-NOT (esquema das notas), T-PROT (protocolo e ações do console), T-NUM e T-TER nas notas, T-AUT e T-TOK no
console, montagem determinística e um teste de fumaça no navegador. Pula com motivo explícito quando as notas
(locais, decisão D8) não existem.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from scripts import montar_apoio_online as ma  # noqa: E402
from scripts import montar_deck_online as md  # noqa: E402
import test_defesa_html as dh  # noqa: E402
import test_defesa_slides as bz  # noqa: E402

ONLINE = ROOT / "text/slides/online"
NOTAS = ONLINE / "notas"
SAIDA = ROOT / "text/slides/defesa_online_apoio.html"
ARQUIVOS = ("banca", "I", "II", "III", "IV", "reservas", "perguntas", "gerais")

pytestmark = pytest.mark.skipif(
    not all((NOTAS / f"{a}.yaml").exists() for a in ARQUIVOS),
    reason="notas do console ausentes (online/notas/*.yaml são locais, decisão D8)",
)


def _ler(p: Path) -> str:
    return p.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def ordem() -> dict:
    return md.carregar_ordem()


@pytest.fixture(scope="module")
def notas() -> dict:
    return ma.carregar_notas()


@pytest.fixture(scope="module")
def html_montado() -> str:
    return ma.montar()


def _textos(o, caminho=""):
    """(caminho, texto) de todo campo de texto de uma estrutura de notas."""
    if isinstance(o, str):
        yield caminho, o
    elif isinstance(o, dict):
        for k, v in o.items():
            yield from _textos(v, f"{caminho}.{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from _textos(v, f"{caminho}[{i}]")


# ----------------------------------------------------------------------------- T-NOT
CAMPOS_QUADRO = {"titulo", "origem", "bloco", "tempo_s", "meta_palavras", "passos", "transicao", "ressalva_completa", "fontes",
                 "termos", "reservas", "aprofundamentos", "perguntas", "numero_falado", "nao_ler"}
CAMPOS_RESERVA = {"titulo_curto", "pergunta", "resposta", "abrir_de", "perguntas", "ressalva_completa", "fontes", "termos_lembrete"}
CAMPOS_PERGUNTA = {"perfis", "examinadores", "base", "base_nota", "origem", "pergunta", "resposta", "quadros", "reservas", "estado"}


def test_not_chaves_de_quadros_e_reservas_batem_com_a_ordem(notas, ordem):
    assert list(notas["quadros"]) == [f"Q{i:02d}" for i in range(1, 51)]
    assert sorted(notas["quadros"]) == sorted(ordem["quadros"])
    assert list(notas["reservas"]) == [f"R{i:02d}" for i in range(1, 27)]
    assert sorted(notas["reservas"]) == sorted(ordem["reservas"])


def test_not_campos_obrigatorios(notas):
    for qid, q in notas["quadros"].items():
        assert CAMPOS_QUADRO <= set(q), (qid, CAMPOS_QUADRO - set(q))
    for rid, r in notas["reservas"].items():
        assert CAMPOS_RESERVA <= set(r), (rid, CAMPOS_RESERVA - set(r))
    for pid, p in notas["perguntas"].items():
        assert CAMPOS_PERGUNTA <= set(p), (pid, CAMPOS_PERGUNTA - set(p))


def test_not_soma_dos_tempos_2400_e_por_bloco(notas, ordem):
    assert sum(q["tempo_s"] for q in notas["quadros"].values()) == 2400
    por_bloco: dict[str, int] = {}
    for qid, q in notas["quadros"].items():
        assert q["tempo_s"] == ordem["quadros"][qid]["tempo_s"], qid
        assert q["bloco"] == ordem["quadros"][qid]["bloco"], qid
        por_bloco[q["bloco"]] = por_bloco.get(q["bloco"], 0) + q["tempo_s"]
    assert por_bloco == {b: v["tempo_s"] for b, v in ordem["blocos"].items()}
    for rid, r in notas["reservas"].items():
        assert "paginas" not in r, f"{rid}: as páginas vêm de ordem.yaml na montagem, não das notas"


def test_not_todo_quadro_tem_fala_em_todos_os_passos(notas):
    for qid, q in notas["quadros"].items():
        assert q["passos"], qid
        assert all(p.get("fala") for p in q["passos"]), qid
        assert all(p.get("palavras_chave") for p in q["passos"]), qid
        assert not any("topicos" in p for p in q["passos"]), qid


def test_not_referencias_existem(notas):
    for qid, q in notas["quadros"].items():
        for pid in q["perguntas"]:
            assert pid in notas["perguntas"], (qid, pid)
        for rid in q["reservas"]:
            assert rid in notas["reservas"], (qid, rid)
        ids = [a["id"] for a in q["aprofundamentos"]]
        assert len(ids) == len(set(ids)), qid
        assert all(i.startswith(qid + ".") for i in ids), qid
        for a in q["aprofundamentos"]:
            assert not a.get("reserva") or a["reserva"] in notas["reservas"], (qid, a["id"])
        for a in q.get("atalhos_console", []):
            assert not a.get("reserva") or a["reserva"] in notas["reservas"], qid
            assert not a.get("pergunta") or a["pergunta"] in notas["perguntas"], qid
    for pid, p in notas["perguntas"].items():
        assert all(q in notas["quadros"] for q in p["quadros"]), pid
        assert all(r in notas["reservas"] for r in p["reservas"]), pid
        assert p["base"] in {"fonte", "inferencia"}, pid
        assert p["estado"] in {"pronta", "sem_cobertura_na_tese"}, pid
    for rid, r in notas["reservas"].items():
        assert all(q in notas["quadros"] for q in r["abrir_de"]), rid
        assert all(p in notas["perguntas"] for p in r["perguntas"]), rid


def test_not_examinadores_resolvem_em_banca(notas):
    chaves = {b["chave"] for b in notas["banca"]}
    assert len(chaves) == len(notas["banca"]) == 5
    for pid, p in notas["perguntas"].items():
        assert set(p["examinadores"]) <= chaves, pid


def test_not_numero_falado_no_maximo_dois(notas):
    for qid, q in notas["quadros"].items():
        assert len(q["numero_falado"]) <= 2, qid


def test_not_nomes_da_banca_so_em_banca_yaml(notas):
    nomes = [b["nome"] for b in notas["banca"]]
    for a in ARQUIVOS:
        if a == "banca":
            continue
        txt = _ler(NOTAS / f"{a}.yaml")
        for n in nomes:
            assert n not in txt, (a, n)
    quadros = ONLINE / "quadros"
    for f in sorted(quadros.glob("Q*.html")):
        txt = _ler(f)
        for n in nomes:
            if n in txt:
                assert f.stem in {"Q01", "Q50"}, (f.name, n)


# ----------------------------------------------------------------------------- T-NUM e T-TER nas notas
SO_REFERENCIA = re.compile(r"\b[\w.]+\.(?:tex|md|csv|yaml|py|html):\d+(?:-\d+)?")
CAMPOS_SEM_PROSA = (".fontes", ".base_nota", ".apontar", ".origem", ".id", ".perfis", ".chave")


def _prosa(notas: dict):
    for cam, t in _textos({k: v for k, v in notas.items() if k != "banca"}):
        if any(s in cam for s in CAMPOS_SEM_PROSA):
            continue
        yield cam, t


def test_ter_sem_coorte_e_sem_termos_proibidos_nas_notas(notas):
    # exceções documentadas: "nós do mapa" é substantivo; os lembretes de glosa citam, de propósito, a glosa que se diz em voz alta
    benignos = ("nós do mapa", "isto é, relacionamento de registros", "isto é, área cinza")
    problemas = []
    for cam, t in _prosa(notas):
        if re.search(r"coorte", t, re.I):
            problemas.append(f"{cam}: coorte")
        if re.search(r"[\u2013\u2014]", t):
            problemas.append(f"{cam}: travessão")
        if _cita_terceiros(cam, notas):
            continue   # relato de termo de terceiros (ponte de vocabulário): "padrão-ouro", "precisão", "duvidosos"
        for a in bz.termos_proibidos(t):
            if any(b in a for b in benignos):
                continue
            if RELATO_DE_TERCEIROS.search(t) and a.startswith(("'padrão-ouro'", "'precisão'")):
                continue   # tópico de fala que relata o termo da literatura ("a literatura chama de padrão-ouro")
            problemas.append(f"{cam}: {a}")
    assert problemas == []


RELATO_DE_TERCEIROS = re.compile(r"\b(?:a|parte da) literatura (?:chama|diz|fala)|de parte da literatura", re.I)


def _cita_terceiros(caminho: str, notas: dict) -> bool:
    """Campos que relatam, de propósito, o termo da literatura: frase e termo_da_banca de ponte_vocabulario e as
    perguntas marcadas com cita_termo_de_terceiros (exceção documentada; o resto segue a terminologia da tese)."""
    if ".ponte_vocabulario[" in caminho and (caminho.endswith(".frase") or caminho.endswith(".termo_da_banca")):
        return True
    m = re.match(r"\.perguntas\.(P\d+)\.", caminho)
    return bool(m and notas["perguntas"][m.group(1)].get("cita_termo_de_terceiros"))


def _numeros_do_csv(caminho: Path) -> list[float]:
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", _ler(caminho))]


def _no_artefato(numero: str, csvs: list[Path]) -> bool:
    """O número (forma normalizada de bz.normalizar_numero) aparece, no mesmo arredondamento, num dos CSV citados."""
    casas = len(numero.split(".")[1]) if "." in numero else 0
    alvo = round(float(numero), casas)
    return any(round(v, casas) == alvo or round(abs(v), casas) == alvo for c in csvs for v in _numeros_do_csv(c))


def _csvs_citados(*blocos) -> list[Path]:
    achados = []
    for b in blocos:
        for rel in re.findall(r"data/[\w./-]+\.csv", " ".join(t for _, t in _textos(b))):
            if (ROOT / rel).exists():
                achados.append(ROOT / rel)
    return achados


CAMPOS_ANO_DA_DEFESA = (".quadros.Q01.abertura", ".quadros.Q01.passos[0].palavras_chave")


def _ano_da_defesa(notas: dict) -> str | None:
    """Ano da data da defesa (dd/mm/aaaa) no lembrete de abertura das notas gerais; sem data, None (e a exceção não se aplica)."""
    texto = ((notas.get("gerais") or {}).get("lembrete_abertura") or {}).get("texto", "")
    m = re.search(r"\b\d{1,2}/\d{1,2}/(\d{4})\b", texto)
    return m.group(1) if m else None


def _numeros_pendentes(notas: dict) -> list:
    """Número fora da tese e do registro só passa se (a) vem de um data/*.csv citado em fontes/base_nota do mesmo item
    ou (b) o texto leva o rótulo 'análise posterior à tese' (decisão D7: agregados só no console)."""
    tese = bz.numeros_da_tese()
    pendentes = []
    ano = _ano_da_defesa(notas)

    def confere(cam, texto, citados):
        t2 = SO_REFERENCIA.sub("", texto)
        ausentes = [a[0] for a in dh.numeros_ausentes_html(t2, tese)]
        if not ausentes or re.search(r"an[aá]lise posterior|posterior [àa] tese", t2, re.I):
            return
        sem = [n for n in ausentes if not _no_artefato(n, citados)]
        # Logística da defesa, não número da tese: o ano da data da defesa, lido do lembrete de abertura, é aceito só na
        # abertura e nas palavras-chave de Q01 (a capa). Decisão de 15/12/2026, após a remarcação da defesa para 15/01/2027.
        if ano and cam in CAMPOS_ANO_DA_DEFESA:
            sem = [n for n in sem if n not in (ano, bz.normalizar_numero(ano))]
        if sem:
            pendentes.append((cam, sem))

    for qid, q in notas["quadros"].items():
        citados = _csvs_citados(q.get("fontes", []), q.get("ressalva_complemento", ""))
        for cam, t in _prosa({"quadros": {qid: q}}):
            confere(cam, t, citados)
    for pid, p in notas["perguntas"].items():
        citados = _csvs_citados(p.get("base_nota", ""))
        for cam, t in _prosa({"perguntas": {pid: p}}):
            confere(cam, t, citados)
    for rid, r in notas["reservas"].items():
        citados = _csvs_citados(r.get("fontes", []))
        for cam, t in _prosa({"reservas": {rid: r}}):
            confere(cam, t, citados)
    return pendentes


def test_num_numeros_das_notas_existem_na_tese_no_artefato_citado_ou_levam_o_rotulo(notas):
    """Número fora da tese e do registro só passa se (a) vem de um data/*.csv citado em fontes/base_nota do mesmo item
    ou (b) o texto leva o rótulo 'análise posterior à tese' (decisão D7: agregados só no console)."""
    pendentes = _numeros_pendentes(notas)
    assert pendentes == [], pendentes


@pytest.mark.parametrize("caso", ["base", "ano_em_outro_quadro", "ano_em_outro_campo_de_q01", "outro_numero_em_q01", "lembrete_sem_data"])
def test_num_excecao_do_ano_da_defesa_e_estreita(notas, caso):
    """A exceção vale só para o ano lido do lembrete e só na abertura e nas palavras-chave de Q01 (cópia das notas em memória)."""
    import copy
    n = copy.deepcopy(notas)
    ano = _ano_da_defesa(n)
    assert ano and ano in n["quadros"]["Q01"]["abertura"]

    def reprova(caminho, numero):
        return any(c == caminho and (numero in s or bz.normalizar_numero(numero) in s) for c, s in _numeros_pendentes(n))
    if caso == "base":
        assert _numeros_pendentes(n) == []
    elif caso == "ano_em_outro_quadro":
        n["quadros"]["Q02"]["abertura"] += f" Defesa em {ano}."
        assert reprova(".quadros.Q02.abertura", ano)
    elif caso == "ano_em_outro_campo_de_q01":
        n["quadros"]["Q01"]["passos"][0]["fala"][0] += f" Defesa em {ano}."
        assert reprova(".quadros.Q01.passos[0].fala[0]", ano)
    elif caso == "outro_numero_em_q01":
        n["quadros"]["Q01"]["abertura"] += " Eram 987.654 pares."
        assert reprova(".quadros.Q01.abertura", "987.654")
    else:   # lembrete sem data: a exceção não se aplica, e o ano em Q01 volta a reprovar
        n["gerais"]["lembrete_abertura"]["texto"] = "Defesa: data a confirmar."
        assert _ano_da_defesa(n) is None and reprova(".quadros.Q01.abertura", ano)

# ----------------------------------------------------------------------------- T-PROT
def test_prot_console_usa_o_envelope_e_so_acoes_do_protocolo():
    proto = _ler(ONLINE / "protocolo.js")
    acoes = set(re.findall(r"'([a-z-]+)'", re.search(r"var ACOES = \[(.*?)\];", proto, flags=re.S).group(1)))
    js = _ler(ONLINE / "apoio.js")
    usadas = set(re.findall(r"\bcmd\('([a-z-]+)'", js))
    assert usadas, "o console não envia nenhum comando"
    assert usadas <= acoes, usadas - acoes
    assert "de: 'apoio'" in js
    assert "P.criar(" in js and "canal.enviar('comando'" in js
    assert re.search(r"try \{\s*canal = P\.criar", js), "falha do protocolo não pode impedir a navegação manual"


def test_prot_acoes_do_palco_igual_as_do_protocolo():
    proto = _ler(ONLINE / "protocolo.js")
    acoes = re.findall(r"'([a-z-]+)'", re.search(r"var ACOES = \[(.*?)\];", proto, flags=re.S).group(1))
    deck = _ler(ONLINE / "deck.js")
    bloco = re.search(r"const EXEC = \{(.*?)\n  \};", deck, flags=re.S).group(1)
    assert sorted(acoes) == sorted(re.findall(r'^\s+"([a-z-]+)":', bloco, flags=re.M))


def test_prot_ir_envia_os_campos_que_o_palco_le():
    js = _ler(ONLINE / "apoio.js")
    assert re.search(r"cmd\('ir', \{ quadro: quadro, passo: passo, empilhar:", js)
    deck = _ler(ONLINE / "deck.js")
    assert '"ir": (d) => ir(d.quadro, d.passo, !!d.empilhar)' in deck


def test_prot_protocolo_e_embutido_sem_alteracao(html_montado):
    assert md.ler(ONLINE / "protocolo.js").strip() in html_montado


def test_prot_ligacao_e_sinal_manual_visiveis(html_montado):
    for t in ('id="sinc"', 'id="id-grande"', "sincronizado", "manual", "Abrir janela da apresentação"):
        assert t in html_montado, t


# ----------------------------------------------------------------------------- montagem e autossuficiência
def test_sinc_montagem_sem_diferenca_com_o_arquivo_em_disco(html_montado):
    assert SAIDA.exists(), "rode python scripts/montar_apoio_online.py"
    assert SAIDA.read_bytes().decode("utf-8") == html_montado


def test_montagem_utf8_sem_bom_lf_e_deterministica(html_montado):
    assert ma.montar() == html_montado
    assert "\r" not in html_montado and not html_montado.startswith("\ufeff")


def _json_embutido(html: str) -> dict:
    m = re.search(r'<script type="application/json" id="dados-apoio">(.*?)</script>', html, flags=re.S)
    assert m
    return json.loads(m.group(1))


def test_dados_embutidos_conferem_com_as_notas(html_montado, notas, ordem):
    d = _json_embutido(html_montado)
    assert list(d["quadros"]) == list(notas["quadros"]) and list(d["reservas"]) == list(notas["reservas"])
    assert [o["id"] for o in d["ordem"]] == list(ordem["quadros"])
    assert d["total_s"] == 2400 and d["deck_url"] == "defesa_online.html"
    assert d["perguntas"]["P15"]["resposta"] == notas["perguntas"]["P15"]["resposta"]
    assert {b["curto"] for b in d["banca"]} >= {"Coeli", "Camargo Jr.", "Bastos", "Souza", "Pinheiro"}


def test_nomes_da_banca_so_no_json_embutido(html_montado, notas):
    fora = re.sub(r'<script type="application/json" id="dados-apoio">.*?</script>', "", html_montado, flags=re.S)
    for b in notas["banca"]:
        assert b["nome"] not in fora, b["nome"]
        assert b["curto"] if "curto" in b else True
    # os rótulos curtos dos examinadores são derivados de banca.yaml na montagem, nunca escritos à mão no console
    assert "Rejane" not in fora and "Rômulo" not in fora and "Valéria" not in fora

def test_aut_sem_recursos_externos(html_montado, notas):
    achados = dh.violacoes_autossuficiencia(html_montado)
    # permitido: o <iframe> de prévia (sandbox, mesmo diretório) e a atribuição de src no JS; nada com URL.
    # Exceção única: o link da sala no lembrete de abertura, dado das notas que a autora abre em aba nova (não é recurso carregado)
    link = notas["gerais"]["lembrete_abertura"]["link"]
    da_sala = [a for a in achados if '"link":"https://' in a]
    assert len(da_sala) == 1 and html_montado.count('"link":"' + link + '"') == 1 and html_montado.count(link) == 1
    resto = [a for a in achados if not (a.startswith("<iframe") or a.startswith("src=")) and a not in da_sala]
    assert resto == [], resto
    assert "sandbox=\"allow-scripts\"" in html_montado
    assert not re.search(r"""(?:src|href)\s*=\s*["']?(?:https?:|//)""", html_montado)
    assert "defesa_online.html" in html_montado
    assert re.findall(r"window\.open\(([^)]*)\)", html_montado)[0].startswith("base")


def test_aut_so_executa_scripts_embutidos(html_montado):
    assert not re.search(r"<script[^>]+\bsrc=", html_montado)


# ----------------------------------------------------------------------------- tokens, contraste, movimento
def _luminancia(hexa: str) -> float:
    r, g, b = (int(hexa[i:i + 2], 16) / 255 for i in (1, 3, 5))
    f = lambda c: c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4  # noqa: E731
    return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b)


def _razao(a: str, b: str) -> float:
    la, lb = sorted((_luminancia(a), _luminancia(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def _temas(css: str) -> dict[str, dict[str, str]]:
    escuro = dict(re.findall(r"--(ap-[\w-]+):(#[0-9A-Fa-f]{6})", re.search(r":root \{(.*?)\n\}", css, flags=re.S).group(1)))
    claro = dict(escuro)
    claro.update(dict(re.findall(r"--(ap-[\w-]+):(#[0-9A-Fa-f]{6})", re.search(r':root\[data-tema="claro"\] \{(.*?)\n\}', css, flags=re.S).group(1))))
    return {"escuro": escuro, "claro": claro}


PARES_TEXTO = [("ap-tinta", "ap-bg"), ("ap-tinta", "ap-painel"), ("ap-tinta-2", "ap-bg"), ("ap-tinta-2", "ap-painel"),
               ("ap-tinta-2", "ap-painel-2"), ("ap-mudo", "ap-bg"), ("ap-mudo", "ap-painel"), ("ap-dizer", "ap-painel"),
               ("ap-dizer", "ap-destaque-bg"), ("ap-destaque", "ap-painel"), ("ap-destaque", "ap-bg"), ("ap-aviso", "ap-painel"),
               ("ap-aviso", "ap-bg"), ("ap-aviso", "ap-aviso-bg"), ("ap-perigo", "ap-painel"), ("ap-perigo", "ap-perigo-bg"),
               ("ap-bom", "ap-painel"), ("ap-bom", "ap-bom-bg"), ("ap-destaque-tinta", "ap-destaque")]


def test_tok_sem_literal_de_cor_fora_dos_blocos_de_variaveis():
    css = _ler(ONLINE / "apoio.css")
    sem_blocos = re.sub(r":root \{.*?\n\}", "", css, count=1, flags=re.S)
    sem_blocos = re.sub(r':root\[data-tema="claro"\] \{.*?\n\}', "", sem_blocos, count=1, flags=re.S)
    assert not re.search(r"#[0-9A-Fa-f]{3,8}\b|rgba?\(|hsla?\(", sem_blocos)


@pytest.mark.parametrize("tema", ["escuro", "claro"])
def test_tok_contraste_do_texto_no_minimo_4_5(tema):
    cores = _temas(_ler(ONLINE / "apoio.css"))[tema]
    ruins = [(a, b, round(_razao(cores[a], cores[b]), 2)) for a, b in PARES_TEXTO if _razao(cores[a], cores[b]) < 4.5]
    assert ruins == []


def test_mov_sem_animacao_infinita_nem_duracao_acima_de_300ms():
    css = _ler(ONLINE / "apoio.css")
    assert "infinite" not in css
    for v, un in re.findall(r"(\d+(?:\.\d+)?)(ms|s)\b", css):
        assert float(v) * (1000 if un == "s" else 1) <= 300
    assert "prefers-reduced-motion: reduce" in css


def test_impressao_existe_media_print_com_folha_por_quadro():
    css = _ler(ONLINE / "apoio.css")
    assert "@media print" in css and "break-after: page" in css
    js = _ler(ONLINE / "apoio.js")
    assert "construirImpressao" in js and "imprimir" in js and "nota-folha" in js


# ----------------------------------------------------------------------------- navegador (fumaça)
def test_navegador_console_navega_busca_e_prévia(html_montado):
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as p:
        try:
            nav = p.chromium.launch(channel="chrome")
        except Exception as e:  # noqa: BLE001
            try:
                nav = p.chromium.launch(channel="msedge")
            except Exception:  # noqa: BLE001
                pytest.skip(f"nenhum Chrome/Edge disponível: {e}")
        try:
            pg = nav.new_page(viewport={"width": 1366, "height": 768})
            erros: list[str] = []
            pg.on("pageerror", lambda e: erros.append(str(e)))
            pg.goto(SAIDA.as_uri())
            assert pg.inner_text("#id-grande") == "Q01"
            pg.keyboard.press("j")
            pg.keyboard.type("q27/2")
            pg.keyboard.press("Enter")
            assert pg.inner_text("#id-grande") == "Q27" and "2 de 4" in pg.inner_text("#passo-txt")
            assert pg.get_attribute("#previa-atual", "data-url").endswith("#Q27/2")
            assert pg.get_attribute("#previa-prox", "data-url").endswith("#Q27/3")
            assert "125 contra 501" in pg.inner_text("#numero-falado")
            assert pg.evaluate("document.scrollingElement.scrollHeight <= window.innerHeight")
            pg.keyboard.press("r"); pg.keyboard.press("0"); pg.keyboard.press("8")
            assert pg.inner_text("#id-grande") == "R08"
            pg.keyboard.press("Escape")
            assert pg.inner_text("#id-grande") == "Q27"
            pg.keyboard.press("v")
            pg.fill("#busca", "desempate")
            assert int(pg.inner_text("#arg-contagem").split()[0]) >= 3
            assert erros == []
        finally:
            nav.close()


def test_navegador_layout_perguntas_visiveis_e_condicoes_recolhidas(html_montado):
    """1920x1080: sem rolagem da página, perguntas do quadro visíveis com a primeira resposta aberta e condições e fontes
    recolhidas; 1366x768: o painel de perguntas fica a uma tecla (p); quadro sem perguntas devolve o espaço aos tópicos."""
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as p:
        try:
            nav = p.chromium.launch(channel="chrome")
        except Exception as e:  # noqa: BLE001
            try:
                nav = p.chromium.launch(channel="msedge")
            except Exception:  # noqa: BLE001
                pytest.skip(f"nenhum Chrome/Edge disponível: {e}")
        try:
            pg = nav.new_page(viewport={"width": 1920, "height": 1080})
            erros: list[str] = []
            pg.on("pageerror", lambda e: erros.append(str(e)))
            pg.goto(SAIDA.as_uri() + "?zerar=1#Q27/2")
            pg.wait_for_timeout(600)
            for i in ("dz-fala-txt", "numero-falado", "nao-ler", "lembretes", "card-perguntas"):
                assert pg.evaluate(f"(() => {{ const r = document.getElementById('{i}').getBoundingClientRect(); return r.height > 0 && r.bottom <= innerHeight + 1; }})()"), i
            assert pg.evaluate("document.scrollingElement.scrollHeight <= innerHeight")
            assert pg.locator("#perguntas details.pergunta").count() >= 3
            assert pg.locator("#perguntas details.pergunta[open]").count() == 1
            assert pg.locator("#perguntas details.pergunta").first.get_attribute("open") is not None
            assert pg.locator("#perguntas details.pergunta[open] .corpo").first.is_visible()
            assert pg.locator("#perguntas .chip.fonte, #perguntas .chip.inferencia").count() >= 3
            assert not pg.evaluate("document.getElementById('det-ressalvas').open || document.getElementById('det-fontes').open")
            assert pg.inner_text("#ressalvas-resumo").strip()
            pg.keyboard.press("n")
            assert pg.locator("#perguntas details.pergunta[open]").count() == 1
            assert pg.locator("#perguntas details.pergunta").nth(1).get_attribute("open") is not None
            pg.keyboard.press("c")
            assert pg.evaluate("document.getElementById('det-ressalvas').open")
            pg.keyboard.press("f")
            assert pg.evaluate("document.getElementById('det-fontes').open")
            pg.goto(SAIDA.as_uri() + "?zerar=1#Q01")
            pg.keyboard.press("Home")
            assert pg.evaluate("document.getElementById('vivo').classList.contains('sem-perguntas')")
            assert not pg.is_visible("#card-perguntas")
            pg.close()
            pg = nav.new_page(viewport={"width": 1366, "height": 768})
            pg.on("pageerror", lambda e: erros.append(str(e)))
            pg.goto(SAIDA.as_uri() + "?zerar=1#Q27/2")
            pg.wait_for_timeout(400)
            assert pg.evaluate("document.getElementById('card-perguntas').classList.contains('fechado')")
            assert not pg.locator("#perguntas").is_visible()
            pg.keyboard.press("p")
            assert pg.locator("#perguntas").is_visible()
            assert pg.evaluate("document.scrollingElement.scrollHeight <= innerHeight")
            assert erros == []
        finally:
            nav.close()


# ----------------------------------------------------------------------------- alinhamento das notas ao deck real
def test_alinhamento_notas_sem_diferenca_com_os_fragmentos_do_deck():
    """Passos, títulos, ids de aprofundamento e de apontar, reservas abertas e páginas das reservas batem com os
    fragmentos (scripts/conferir_notas_online.py)."""
    from scripts import conferir_notas_online as cn

    # `paginas-deck` é divergência entre fragmento e ordem.yaml (do dono das reservas), não das notas
    assert [x for x in cn.conferir() if x["tipo"] != "paginas-deck"] == []


def test_alinhamento_cada_passo_do_deck_tem_topicos(notas):
    from scripts import conferir_notas_online as cn

    for qid, q in notas["quadros"].items():
        assert len(q["passos"]) == cn.fragmento_quadro(qid)["passos"], qid
        assert all(p["fala"] for p in q["passos"]), qid


def test_alinhamento_reservas_tem_numero_falado_e_nao_ler(notas, ordem):
    for rid, r in notas["reservas"].items():
        assert isinstance(r["numero_falado"], list) and isinstance(r["nao_ler"], list), rid
        assert len(r["numero_falado"]) <= 2, rid
        assert r["abrir_de"], rid


def test_alinhamento_aprofundamentos_com_reserva_do_template_estao_nas_reservas_do_quadro(notas):
    for qid, q in notas["quadros"].items():
        for a in q["aprofundamentos"]:
            if a.get("reserva"):
                assert a["reserva"] in q["reservas"], (qid, a["id"])


def test_conteudo_correcoes_de_fidelidade_nas_notas(notas):
    q = notas["quadros"]
    texto = lambda qid: " ".join(t for _, t in _textos(q[qid]))  # noqa: E731
    assert q["Q18"]["titulo"].startswith("Antes dos resultados:") and len(q["Q18"]["passos"]) == 3 and "referência operacional" in texto("Q18")
    assert q["Q18"]["numero_falado"] == ["36 pares verdadeiros"] and "três cliques em 30 segundos" in texto("Q18") and "nunca erra" not in texto("Q18") and "não produz falso positivo" in texto("Q18")
    assert "não é um dos cinco componentes" in texto("Q08") and "cinco componentes" in texto("Q08")
    assert "combina as concordâncias" in texto("Q03") and "nome da mãe e data de nascimento" in texto("Q03")
    assert "faixa intermediária" in texto("Q25") and "não das filas O3 e O2" in texto("Q25")
    assert "acesso restrito" in texto("Q48") and "públicos, sem *labels*" not in texto("Q48")
    assert "intervalo de 95% entre partições predefinidas" in texto("Q46")
    assert "26,0% a 79,5%" in texto("Q27") and "26,0% a 79,5%" in texto("Q46") and "29,3%" in texto("Q27")
    assert "169" in texto("Q27") and "523" in texto("Q27") and "609" in texto("Q27")
    assert "579,5" in texto("Q28")
    assert "o LLM só apoia a revisão" in texto("Q11")


def test_console_tem_bolinhas_de_passo_e_retorno_destacado_sem_dicas_de_tecla_nos_paineis(html_montado):
    for t in ('id="bolinhas"', 'id="b-retorno"', "renderBolinhas", "retornoAtual", ".retorno"):
        assert t in html_montado, t
    assert "<kbd>c</kbd>" not in re.search(r'<details id="det-ressalvas".*?</details>', html_montado, flags=re.S).group(0)
    assert "teclas 1 a 9" not in html_montado.split('<section id="impressao"')[0].split('<main id="vivo"')[1]


def test_paginas_das_reservas_no_console_vem_de_ordem_yaml(html_montado, ordem):
    d = _json_embutido(html_montado)
    for rid, r in d["reservas"].items():
        assert r["paginas"] == ordem["reservas"][rid]["paginas"], rid
    assert {r["id"]: r["paginas"] for r in d["reservas_ordem"]} == {k: v["paginas"] for k, v in ordem["reservas"].items()}


def test_conteudo_q15_tese_afirma_ausencia_de_inversao_de_ordem(notas):
    """estudo4_gzcmd.tex:279: não há inversão de ordem entre estratégias com a mesma carga humana nos três cenários."""
    q15 = " ".join(t for _, t in _textos(notas["quadros"]["Q15"]))
    assert "não há inversão de ordem" in q15 and "0,95; 0,99; 1,00" in q15 and "especificidade humana perfeita" in q15
    assert "não foi medida" in q15
    assert "não estimou como o erro humano" not in " ".join(t for _, t in _textos(notas["perguntas"]))


# ----------------------------------------------------------------------------- pontes de vocabulário
PONTES_ESPERADAS = [("Q04", "vínculo"), ("Q04", "perda de vínculo"), ("Q05", "potenciais pares"), ("Q05", "ponto de corte único"),
                    ("Q06", "referência operacional"), ("Q06", "não par"), ("Q06", "grey area"), ("Q14", "referência operacional"),
                    ("Q14", "pseudonimizado"), ("Q16", "valor preditivo positivo (VPP)")]


def test_ponte_campo_presente_nos_quadros_de_estreia(notas):
    tem = {(qid, p["termo_da_tese"]) for qid, q in notas["quadros"].items() for p in q.get("ponte_vocabulario", [])}
    assert set(PONTES_ESPERADAS) <= tem, set(PONTES_ESPERADAS) - tem


def test_ponte_esquema_chaves_da_banca_e_linha_da_tese(notas):
    chaves = {b["chave"] for b in notas["banca"]}
    for qid, q in notas["quadros"].items():
        for p in q.get("ponte_vocabulario", []):
            assert {"termo_da_tese", "termo_da_banca", "frase", "quem", "base_nota"} <= set(p), (qid, p)
            assert p["quem"] and set(p["quem"]) <= chaves, (qid, p["termo_da_tese"])
            assert re.search(r"\w+\.tex:\d+", p["base_nota"]), (qid, p["termo_da_tese"], "sem linha da tese")
            assert "passo" not in p or 1 <= p["passo"] <= len(q["passos"]), (qid, p["termo_da_tese"])
            assert not re.search(r"[\u2013\u2014]|\b(eu|meu|minha|nós|nosso|nossa)\b|coorte", p["frase"], re.I), (qid, p["frase"])
    nomes = [b["nome"] for b in notas["banca"]]
    for qid, q in notas["quadros"].items():
        for p in q.get("ponte_vocabulario", []):
            assert not any(n in p["frase"] + p["base_nota"] for n in nomes)


def test_ponte_topico_de_fala_em_q05_q06_e_q14(notas):
    def fala(qid):
        return " ".join(t for ps in notas["quadros"][qid]["passos"] for t in ps["fala"])
    assert "limiar inferior do modelo de dois limiares" in fala("Q05")
    assert "padrão-ouro" in fala("Q06") and "duvidosos" in fala("Q06")
    assert "padrão-ouro" in fala("Q14")


def test_ponte_frases_mantem_o_tom_e_a_terminologia_da_tese(notas):
    q06 = {p["termo_da_tese"]: p["frase"] for p in notas["quadros"]["Q06"]["ponte_vocabulario"]}
    assert "referência operacional" in q06["referência operacional"] and "revisora única" in q06["referência operacional"]
    assert "do delineamento e da documentação disponível, não do trabalho de revisão" in q06["referência operacional"]
    assert "*grey area*" in q06["grey area"]
    q14 = {p["termo_da_tese"]: p["frase"] for p in notas["quadros"]["Q14"]["ponte_vocabulario"]}
    assert "do delineamento e da documentação disponível, não do trabalho de revisão" in q14["referência operacional"]


def test_ponte_pergunta_referencia_operacional_e_nao_padrao_ouro(notas):
    ps = [p for p in notas["perguntas"].values() if "padrão-ouro" in p["pergunta"].lower()]
    assert len(ps) == 1
    p = ps[0]
    assert {"coeli", "camargo"} <= set(p["examinadores"]) and p["estado"] == "pronta" and re.search(r"\.tex:\d+", p["base_nota"])
    assert "verdade absoluta" in p["resposta"] and "não do trabalho de revisão" in p["resposta"]


def test_ponte_console_mostra_bloco_no_painel_dizer(html_montado):
    for t in ('id="ponte"', "ponte de vocabulário", "renderPonte", "ponte-lista"):
        assert t in html_montado, t
    d = _json_embutido(html_montado)
    assert d["quadros"]["Q06"]["ponte_vocabulario"][0]["quem"]


def test_navegador_ponte_aparece_em_q05_q06_e_q14_sem_rolagem_da_pagina(html_montado):
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as p:
        try:
            nav = p.chromium.launch(channel="chrome")
        except Exception as e:  # noqa: BLE001
            try:
                nav = p.chromium.launch(channel="msedge")
            except Exception:  # noqa: BLE001
                pytest.skip(f"nenhum Chrome/Edge disponível: {e}")
        try:
            for (w, h) in ((1920, 1080), (1366, 768)):
                pg = nav.new_page(viewport={"width": w, "height": h})
                for alvo, termo in (("Q05/2", "limiares"), ("Q06/2", "padrão-ouro"), ("Q06/3", "pares duvidosos"), ("Q14/1", "padrão-ouro"), ("Q14/3", "bases não identificadas"), ("Q16/3", "precisão")):
                    pg.goto(SAIDA.as_uri() + "?zerar=1#" + alvo)
                    pg.wait_for_timeout(300)
                    assert pg.is_visible("#ponte"), alvo
                    assert termo in pg.inner_text("#ponte-lista"), (alvo, termo)
                    assert pg.evaluate("document.scrollingElement.scrollHeight <= innerHeight"), (w, alvo)
                    assert pg.evaluate("(() => { const r = document.getElementById('ponte').getBoundingClientRect(); return r.bottom <= innerHeight + 1; })()"), (w, alvo)
                pg.goto(SAIDA.as_uri() + "?zerar=1#Q27/2")
                pg.wait_for_timeout(300)
                assert not pg.is_visible("#ponte")
                pg.close()
        finally:
            nav.close()


# ----------------------------------------------------------------------------- botões que abrem algo são alternâncias
BOTOES_QUE_ABREM = ("b-glossario", "b-indice-palco", "b-mapa", "b-neutra", "b-indice", "b-vista", "b-tema", "b-ajuda", "b-espiar", "b-cron")


def test_toggle_todo_botao_que_abre_algo_tem_aria_pressed_e_manipulador(html_montado):
    js = _ler(ONLINE / "apoio.js")
    for bid in BOTOES_QUE_ABREM:
        tag = re.search(rf'<button id="{bid}"[^>]*>', html_montado)
        assert tag and 'aria-pressed="false"' in tag.group(0), bid
        assert f"$('{bid}').addEventListener('click'" in js, bid
        assert f"$('{bid}')" in js.split("function renderMarcas()")[1].split("\n  }\n")[0] or bid in ("b-cron",), bid
    for trecho in ("function alternarAprof", "function alternarPainel", "function alternarTela", "function renderMarcas", "function abertoAgora",
                   "s.aberto !== undefined", "local.aberto", "data-pedido", "'ativo'"):
        assert trecho in js or trecho in _ler(ONLINE / "apoio.css"), trecho
    assert "cmd('aprofundar', { id: id })" in js and "cmd(nome, nome === 'glossario'" in js and "cmd('tela')" in js and "cmd('destacar'" in js


def test_toggle_botoes_de_aprofundamento_apontar_e_reserva_marcam_aria_pressed():
    js = _ler(ONLINE / "apoio.js")
    assert js.count("b.dataset.aprof = a.id; b.setAttribute('aria-pressed', 'false')") == 1
    assert "b.dataset.alvo = a; b.setAttribute('aria-pressed'" in js
    assert js.count("dataset.reserva = ") >= 6, "todo botão de reserva leva data-reserva para ser marcado"
    assert "function abrirReserva(rid) { if (repeticao('reserva:' + rid)) return; if (est.quadro === rid) { voltar(true); return; }" in js
    css = _ler(ONLINE / "apoio.css")
    assert '.btn-acao[aria-pressed="true"]' in css and '[data-pedido="1"][aria-pressed="true"]' in css


def test_toggle_comandos_do_console_estao_entre_os_aceitos_pelo_deck():
    proto = _ler(ONLINE / "protocolo.js")
    acoes = set(re.findall(r"'([a-z-]+)'", re.search(r"var ACOES = \[(.*?)\];", proto, flags=re.S).group(1)))
    js = _ler(ONLINE / "apoio.js")
    usadas = set(re.findall(r"\bcmd\('([a-z-]+)'", js)) | {"indice", "mapa", "glossario"}
    assert usadas <= acoes and {"aprofundar", "glossario", "indice", "mapa", "tela", "destacar", "voltar", "fechar"} <= usadas


def test_toggle_overlays_do_console_fecham_com_clique_fora_e_esc():
    js = _ler(ONLINE / "apoio.js")
    assert "if (ev.target === $(i)) { $(i).hidden = true; renderMarcas(); }" in js
    assert "k === 'Escape' || k === 'i'" in js and "k === 'Escape' || k === '?'" in js


def test_navegador_alternancias_com_o_deck_aberto_pelo_console(html_montado):
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as p:
        try:
            nav = p.chromium.launch(channel="chrome")
        except Exception as e:  # noqa: BLE001
            try:
                nav = p.chromium.launch(channel="msedge")
            except Exception:  # noqa: BLE001
                pytest.skip(f"nenhum Chrome/Edge disponível: {e}")
        try:
            ctx = nav.new_context(viewport={"width": 1920, "height": 1080})
            pg = ctx.new_page()
            pr = lambda sel: pg.get_attribute(sel, "aria-pressed")  # noqa: E731
            pg.goto(SAIDA.as_uri() + "?zerar=1#Q27/2")
            with pg.expect_popup() as pi:
                pg.click("#b-palco")
            pop = pi.value
            pop.wait_for_load_state()
            pg.wait_for_timeout(2500)
            aberto = lambda: pop.evaluate("window.DefesaDeck.aberto()")  # noqa: E731
            o1, o3 = '[data-aprof="Q27.o1"]', '[data-aprof="Q27.o3"]'
            pg.keyboard.press("2"); pg.wait_for_timeout(500)
            assert aberto()["aprofundamento"] == "Q27.o3" and pr(o3) == "true"
            pg.keyboard.press("2"); pg.wait_for_timeout(500)
            assert aberto() is None and pr(o3) == "false"
            pg.click(o1); pg.wait_for_timeout(400); pg.click(o3); pg.wait_for_timeout(500)
            assert aberto()["aprofundamento"] == "Q27.o3" and pr(o1) == "false" and pr(o3) == "true"
            pop.bring_to_front(); pop.mouse.click(8, 8); pg.wait_for_timeout(1500)   # fechar clicando fora no deck
            assert aberto() is None and pr(o3) == "false"
            pg.bring_to_front()
            r08 = '#reservas-ligadas button[data-reserva="R08"]'
            pg.click(r08); pg.wait_for_timeout(700)
            assert pop.evaluate("window.DefesaDeck.snapshot().quadro") == "R08" and pr(r08) == "true"
            pg.click(r08); pg.wait_for_timeout(700)   # o mesmo botão volta ao quadro e ao passo de origem
            snap = pop.evaluate("(() => { const s = window.DefesaDeck.snapshot(); return [s.quadro, s.passo]; })()")
            assert snap == ["Q27", 2]
            for bid, nome in (("#b-glossario", "glossario"), ("#b-mapa", "mapa"), ("#b-indice-palco", "indice")):
                pg.click(bid); pg.wait_for_timeout(500)
                assert aberto()["painel"] == nome and pr(bid) == "true"
                pg.click(bid); pg.wait_for_timeout(500)
                assert aberto() is None and pr(bid) == "false"
            pg.click("#b-neutra"); pg.wait_for_timeout(400)
            assert pop.evaluate("window.DefesaDeck.snapshot().tela") == "neutra" and pr("#b-neutra") == "true"
            pg.click("#b-neutra")
            pop.close(); pg.wait_for_timeout(3200)
            pm = ctx.new_page(); pm.goto(SAIDA.as_uri() + "?zerar=1#Q27/2"); pm.wait_for_timeout(600)
            pm.keyboard.press("2")   # modo manual: o pedido sai, mas sem deck ligado nenhum botão do palco marca
            assert pm.get_attribute(o3, "aria-pressed") == "false" and pm.get_attribute(o3, "data-pedido") is None
            pm.wait_for_timeout(400); pm.keyboard.press("2")
            assert pm.get_attribute(o3, "aria-pressed") == "false"
        finally:
            nav.close()


# ----------------------------------------------------------------------------- fala em frases completas: abertura, fala por passo e transição
DECK_HTML = ROOT / "text/slides/defesa_online.html"
RE_NUM = re.compile(r"(?<![\w.,])\d[\d.,]*\d|(?<!\w)\d")


def _falas(q: dict) -> list[str]:
    return [q["abertura"]] + [s for p in q["passos"] for s in p["fala"]] + [q["transicao"]]


def _palavras(q: dict) -> int:
    return sum(len(s.split()) for s in _falas(q))


def test_fala_todo_quadro_tem_abertura_e_transicao_em_frases_completas(notas):
    for qid, q in notas["quadros"].items():
        for campo in ("abertura", "transicao"):
            assert isinstance(q[campo], str) and q[campo].strip(), (qid, campo)
        for s in _falas(q):
            assert re.search(r"[.!?]$", s.strip()), (qid, s)
            assert s[0].isupper() or s[0] in "“\"*", (qid, s)
        assert all(isinstance(p["fala"], list) and 1 <= len(p["fala"]) <= 5 for p in q["passos"]), qid


# Decisão da autora de 14/12/2026: as cinco aberturas que fecham um objetivo ganham fecho narrativo ("até aqui") na fala,
# com o tempo do deck inalterado (ordem.yaml e tempo_s sem mudança) e fala mais rápida nelas. Por isso o teto de tempo por
# quadro não vale para estas cinco (vale o limite próprio de 85 palavras); o teto total de 5.200 palavras vale sem exceção.
ABERTURAS_COM_FECHO = ("Q21", "Q26", "Q30", "Q37", "Q39")
FECHO_DE_OBJETIVO = {"Q21": ("Q20",), "Q26": ("Q22", "Q23", "Q24", "Q25"), "Q30": ("Q27", "Q28", "Q29"),
                     "Q37": ("Q31", "Q32", "Q33", "Q34", "Q35", "Q36"), "Q39": ("Q38",)}
OBJETIVO_QUE_FECHA = {"Q21": "primeiro objetivo", "Q26": "segundo objetivo", "Q30": "terceiro objetivo", "Q37": "quarto objetivo", "Q39": "quinto objetivo"}
OBJETIVO_QUE_ABRE = {"Q21": "segundo objetivo", "Q26": "terceiro objetivo", "Q30": "quarto objetivo", "Q37": "quinto objetivo", "Q39": "fechamento"}


def test_fala_orcamento_de_tempo_por_quadro_e_total(notas):
    """130 palavras por minuto, tolerância de 10%; no máximo 5.200 palavras nos 2.400 s. Exceção nomeada: ABERTURAS_COM_FECHO."""
    total = 0
    for qid, q in notas["quadros"].items():
        w = _palavras(q)
        total += w
        assert q["meta_palavras"] == w, qid
        if qid in ABERTURAS_COM_FECHO:
            assert w <= 85, (qid, w)
            continue
        assert w <= q["tempo_s"] * 130 / 60 * 1.10, (qid, w, q["tempo_s"])
    assert total <= 5200, total
    assert total >= 3000, total


def test_fala_aberturas_de_bloco_e_de_objetivo_tem_uma_frase(notas, ordem):
    aberturas = [qid for qid, o in ordem["quadros"].items() if o["tipo"] == "abertura"]
    assert set(ABERTURAS_COM_FECHO) <= set(aberturas) and {"Q12", "Q19"} <= set(aberturas)
    for qid in aberturas:
        if qid in ABERTURAS_COM_FECHO:
            continue   # contrato próprio em test_fala_aberturas_com_fecho_narrativo
        q = notas["quadros"][qid]
        assert len(re.findall(r"[.!?](?:\s|$)", q["abertura"])) == 1, qid
        assert _palavras(q) <= 23, qid


def test_fala_aberturas_com_fecho_narrativo(notas, ordem):
    for qid in ABERTURAS_COM_FECHO:
        assert ordem["quadros"][qid]["tipo"] == "abertura" and ordem["quadros"][qid]["tempo_s"] == notas["quadros"][qid]["tempo_s"], qid
        q = notas["quadros"][qid]
        fala = [s for p in q["passos"] for s in p["fala"]]
        assert len(q["passos"]) == 1 and 2 <= len(fala) <= 6, (qid, len(fala))
        assert _palavras(q) <= 85, qid
        assert OBJETIVO_QUE_FECHA[qid] in q["abertura"], qid                              # retoma o objetivo que terminou
        assert OBJETIVO_QUE_ABRE[qid] in (fala[-1] + " " + q["transicao"]).lower(), qid    # a última frase anuncia o que abre


def _nums_visiveis_do_quadro(html_deck: str, qid: str) -> set[str]:
    import html as _h
    m = re.search(rf'<section class="quadro"[^>]*\bid="{qid}".*?</section>', html_deck, flags=re.S)
    assert m, qid
    corpo = re.sub(r"<template.*?</template>|<script.*?</script>|<style.*?</style>", " ", m.group(0), flags=re.S)
    return {bz.normalizar_numero(x) for x in RE_NUM.findall(_h.unescape(re.sub(r"<[^>]+>", " ", corpo)))}


def test_fala_numeros_ditos_estao_no_quadro(notas):
    if not DECK_HTML.exists():
        pytest.skip("defesa_online.html ausente")
    html_deck = _ler(DECK_HTML)
    ausentes = []
    for qid, q in notas["quadros"].items():
        no_quadro = _nums_visiveis_do_quadro(html_deck, qid)
        for outro in FECHO_DE_OBJETIVO.get(qid, ()):   # só as aberturas com fecho: vale também o quadro do objetivo que se fecha
            no_quadro |= _nums_visiveis_do_quadro(html_deck, outro)
        for s in _falas(q):
            for x in RE_NUM.findall(s):
                if bz.normalizar_numero(x) not in no_quadro:
                    ausentes.append((qid, x, s[:60]))
    assert ausentes == [], ausentes


def test_fala_terminologia_primeira_pessoa_e_nomes_da_banca(notas):
    nomes = [b["nome"] for b in notas["banca"]]
    problemas = []
    for qid, q in notas["quadros"].items():
        for s in _falas(q):
            if re.search(r"[\u2013\u2014]", s) or re.search(r"coorte", s, re.I):
                problemas.append((qid, "travessão ou coorte", s))
            if any(n in s for n in nomes):
                problemas.append((qid, "nome da banca", s))
            for a in bz.termos_proibidos(s):
                if RELATO_DE_TERCEIROS.search(s) and a.startswith(("'padrão-ouro'", "'precisão'")):
                    continue
                problemas.append((qid, a[:80]))
    assert problemas == [], problemas


def test_fala_condicoes_a_dizer_em_voz_alta_estao_na_fala(notas):
    def fala(qid):
        return " ".join(_falas(notas["quadros"][qid]))
    for qid, termos in {"Q10": ("*post hoc*", "base de pares única", "revisor perfeito simulado", "a validar"),
                        "Q27": ("estimativa pontual", "sem intervalo de confiança que exclua o zero", "*post hoc*", "revisor perfeito simulado"),
                        "Q28": ("seis variantes", "sem correção", "*post hoc*"), "Q32": ("revisor perfeito simulado", "não deve aceitar vínculos sozinho"),
                        "Q38": ("não demonstra paridade", "Raça e cor não constam do extrato"),
                        "Q44": ("a validar em nova base de pares", "não examinados"), "Q47": ("Nenhuma dessas avaliações foi realizada",)}.items():
        for termo in termos:
            assert termo.lower() in fala(qid).lower(), (qid, termo)
    assert "do delineamento e da documentação disponível, não do trabalho de revisão" in fala("Q06")
    assert "do delineamento e da documentação disponível, não do trabalho de revisão" in fala("Q42")


def test_fala_console_mostra_abertura_fala_e_transicao_com_rotulos(html_montado):
    for t in ('id="dz-abertura"', ">Abertura<", 'id="dz-fala-txt"', 'id="dz-transicao"', ">Transição", 'id="dz-proximo"', "Próximo passo",
              "realcarNumeros", "n-dito", "posLeitura", "aplicarExtras"):
        assert t in html_montado, t
    for t in ("@media print",):
        assert t in html_montado
    js = _ler(ONLINE / "apoio.js")
    assert "Abertura" in js and "p.fala" in js and "q.transicao" in js and "q.abertura" in js


def test_navegador_painel_dizer_mostra_abertura_no_primeiro_passo_e_transicao_no_ultimo(html_montado):
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as p:
        try:
            nav = p.chromium.launch(channel="chrome")
        except Exception as e:  # noqa: BLE001
            try:
                nav = p.chromium.launch(channel="msedge")
            except Exception:  # noqa: BLE001
                pytest.skip(f"nenhum Chrome/Edge disponível: {e}")
        try:
            for (w, h) in ((1920, 1080), (1366, 768)):
                pg = nav.new_page(viewport={"width": w, "height": h})
                pg.goto(SAIDA.as_uri() + "?zerar=1#Q27/1")
                pg.wait_for_timeout(400)
                assert pg.is_visible("#dz-abertura") and "abertura" in pg.inner_text("#dz-abertura").lower()
                assert not pg.is_visible("#dz-transicao")
                assert pg.is_visible("#dz-proximo")
                assert pg.evaluate("document.scrollingElement.scrollHeight <= innerHeight"), w
                pg.keyboard.press("ArrowRight")
                assert not pg.is_visible("#dz-abertura")
                pg.goto(SAIDA.as_uri() + "?zerar=1#Q27/4")
                pg.wait_for_timeout(400)
                assert pg.is_visible("#dz-transicao") and "transição" in pg.inner_text("#dz-transicao").lower()
                assert pg.locator("#dz-fala-txt .dz-frase").count() >= 2
                assert pg.locator("#dz-fala-txt .n-dito, #dz-abertura .n-dito").count() >= 0
                pg.goto(SAIDA.as_uri() + "?zerar=1#Q27/2")
                pg.wait_for_timeout(300)
                assert pg.locator("#dz-fala-txt .n-dito").count() >= 1   # 125 realçado dentro do texto
                antes = pg.get_attribute("#b-extras", "aria-pressed")
                pg.keyboard.press("d")   # números e lembretes: recolhem sozinhos quando a fala não cabe; d fixa a escolha
                assert pg.get_attribute("#b-extras", "aria-pressed") != antes
                assert pg.is_visible("#fala-extras") == (antes != "true")
                pg.close()
        finally:
            nav.close()


# ----------------------------------------------------------------------------- alternância: marcação só do deck, duplo clique, sem reenvio; lembrete de abertura
ALVO_SALA = "conferencia" + "web"   # o endereço da sala mora só nas notas e no console gerado


def _corpo_funcao(js: str, nome: str) -> str:
    i = js.index(f"function {nome}(")
    return js[i:js.index("\n  }\n", i)]


def _chamadas_adiadas(js: str) -> list[str]:
    blocos = []
    for m in re.finditer(r"\b(?:setTimeout|setInterval)\(", js):
        i, nivel = m.end(), 1
        while nivel and i < len(js):
            nivel += {"(": 1, ")": -1}.get(js[i], 0)
            i += 1
        blocos.append(js[m.start():i])
    return blocos


ABRIR = re.compile(r"cmd\('(?:aprofundar|glossario|indice|mapa|tela|destacar|animacao)'|cmd\(nome|alternar(?:Aprof|Painel|Tela)\(|apontar\(|abrirReserva\(")


def test_alt_marcacao_dos_botoes_do_palco_vem_so_do_estado_publicado_pelo_deck():
    js = _ler(ONLINE / "apoio.js")
    corpo = _corpo_funcao(js, "renderMarcas")
    assert "palcoLigado()" in corpo and "abertoPalco()" in corpo
    for proibido in ("local.aberto", "local.destaque", "local.tela", "abertoAgora()", "est.quadro"):
        assert proibido not in corpo, proibido
    for t in ("pal.destaque === b.dataset.alvo", "pal.quadro === b.dataset.reserva", "pal.tela === 'neutra'"):
        assert t in corpo, t
    assert "function palcoLigado() { return viva() && !espiando && sinc.palco ? sinc.palco : null; }" in js
    assert "function abertoPalco() { const p = palcoLigado(); return p && p.aberto !== undefined ? (p.aberto || null) : null; }" in js


def test_alt_duplo_clique_ignora_a_mesma_alternancia_em_menos_de_350_ms():
    js = _ler(ONLINE / "apoio.js")
    assert "t - ultimaAlternancia.t < 350" in js
    for nome, chave in (("apontar", "'destacar:' + alvo"), ("alternarAprof", "'aprofundar:' + id"), ("alternarPainel", "'painel:' + nome"),
                        ("alternarTela", "'tela'"), ("abrirPergunta", "'pergunta:' + pid")):
        assert f"if (repeticao({chave})) return;" in _corpo_funcao(js, nome), nome
    assert "if (d.open && perguntasAbertas) { d.open = false; return; }" in _corpo_funcao(js, "abrirPergunta")
    assert "if (ehReserva(id)) abrirReserva(id); else mudar(id, 1, { empilhar: id !== est.quadro });" in js   # atalho r + número também alterna


def test_alt_nenhum_reenvio_automatico_de_comando_de_abrir_e_um_comando_por_acionamento():
    js = _ler(ONLINE / "apoio.js")
    blocos = _chamadas_adiadas(js)
    assert len(blocos) >= 4
    assert [b for b in blocos if ABRIR.search(b)] == []
    for f in ("restaurar", "adotar", "aoReceber", "abrirPalco", "renderSinc", "tick"):
        assert not ABRIR.search(_corpo_funcao(js, f)), f
    for t in ("cmd('aprofundar'", "cmd(nome, nome === 'glossario'", "cmd('tela')", "cmd('destacar'"):
        assert js.count(t) == 1, t
    assert "pointerdown" not in js and "mousedown" not in js
    assert "closest('button, summary, a') && (k === ' ' || k === 'Enter')) return;" in js   # a tecla no botão focado não duplica o clique


def test_lembrete_de_abertura_com_data_horario_e_sala_vem_das_notas(notas, html_montado):
    la = notas["gerais"]["lembrete_abertura"]
    assert la["texto"].startswith("Defesa: sexta-feira, 15/01/2027, às 9h30 (horário de Brasília). Sala (") and la["texto"].endswith(":")
    assert la["link"].startswith("https://") and ALVO_SALA in la["link"].lower()
    assert _json_embutido(html_montado)["gerais"]["lembrete_abertura"] == la
    assert 'id="lembrete-abertura"' in html_montado
    js = _ler(ONLINE / "apoio.js")
    assert "a.target = '_blank'; a.rel = 'noopener';" in js
    assert "est.quadro === ordemIds[0] || (!cron.rodando && !cron.acum)" in js


def test_lembrete_endereco_da_sala_fora_do_codigo_do_deck_e_dos_arquivos_do_git(html_montado):
    assert ALVO_SALA in html_montado.lower()
    arquivos = [ONLINE / n for n in ("apoio.js", "apoio.css", "modelo_apoio.html", "deck.js", "deck.css", "modelo_deck.html", "protocolo.js", "LEIAME.md")]
    arquivos += [ROOT / "scripts/montar_apoio_online.py", ROOT / "scripts/conferir_notas_online.py", ROOT / "scripts/montar_deck_online.py", Path(__file__)]
    arquivos += [p for p in (ROOT / "text/slides").glob("*.html") if p.name != SAIDA.name]
    arquivos += sorted((ONLINE / "quadros").rglob("*")) + sorted((ONLINE / "reservas").rglob("*"))   # inclui a variante pública (quadros/publico/)
    assert any("publico" in p.parts for p in arquivos) or not (ONLINE / "quadros/publico").exists()
    assert (ROOT / "text/slides/defesa_online.html") in arquivos
    com = [str(p.relative_to(ROOT)) for p in arquivos if p.is_file() and ALVO_SALA in p.read_text(encoding="utf-8", errors="ignore").lower()]
    assert com == [], com
    import subprocess
    try:
        r = subprocess.run(["git", "grep", "-il", ALVO_SALA], cwd=ROOT, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as e:
        pytest.skip(f"git indisponível: {e}")
    assert r.returncode == 1 and r.stdout.strip() == "", r.stdout


@pytest.mark.parametrize("canal", ["chrome", "msedge"])
def test_navegador_alternancia_com_marcacao_do_deck_reserva_duplo_clique_recarga_e_lembrete(html_montado, notas, canal):
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as p:
        try:
            nav = p.chromium.launch(channel=canal)
        except Exception as e:  # noqa: BLE001
            pytest.skip(f"{canal} indisponível: {e}")
        try:
            ctx = nav.new_context(viewport={"width": 1920, "height": 1080})
            erros = []
            pg = ctx.new_page()
            pg.on("pageerror", lambda e: erros.append(("console", str(e))))
            pr = lambda sel: pg.get_attribute(sel, "aria-pressed")  # noqa: E731
            pg.goto(SAIDA.as_uri() + "?zerar=1#Q27/2")
            pg.wait_for_timeout(600)
            # C. lembrete de abertura antes de começar, com o link das notas abrindo em aba nova
            la = notas["gerais"]["lembrete_abertura"]
            assert pg.is_visible("#lembrete-abertura")
            txt = pg.inner_text("#lembrete-abertura")
            assert "sexta-feira, 15/01/2027, às 9h30 (horário de Brasília)" in txt and la["link"] in txt
            a = pg.locator("#lembrete-abertura a")
            assert a.get_attribute("href") == la["link"] and a.get_attribute("target") == "_blank" and a.get_attribute("rel") == "noopener"
            # sem deck ligado, nenhum botão do palco marca
            o1, o3 = '[data-aprof="Q27.o1"]', '[data-aprof="Q27.o3"]'
            pg.click(o3)
            pg.wait_for_timeout(500)
            assert pr(o3) == "false"
            pg.click(o3)
            pg.wait_for_timeout(500)
            with pg.expect_popup() as pi:
                pg.click("#b-palco")
            pop = pi.value
            pop.on("pageerror", lambda e: erros.append(("deck", str(e))))
            pop.wait_for_load_state()
            pg.wait_for_timeout(2500)
            aberto = lambda: pop.evaluate("window.DefesaDeck.aberto()")  # noqa: E731
            snap = lambda: pop.evaluate("window.DefesaDeck.snapshot()")  # noqa: E731
            cmds = lambda: pg.evaluate("window.ApoioConsole.sinc.comandos")  # noqa: E731
            assert aberto() is None
            # 1. abre pelo console (marca); clique fora no deck fecha (desmarca)
            pg.click(o3)
            pg.wait_for_timeout(700)
            assert aberto()["aprofundamento"] == "Q27.o3" and pr(o3) == "true"
            pop.bring_to_front()
            pop.mouse.click(8, 8)
            pg.wait_for_timeout(1500)
            assert aberto() is None and pr(o3) == "false"
            pg.bring_to_front()
            # 2. o segundo clique no mesmo botão fecha no deck e desmarca
            pg.click(o3)
            pg.wait_for_timeout(700)
            assert aberto()["aprofundamento"] == "Q27.o3" and pr(o3) == "true"
            pg.click(o3)
            pg.wait_for_timeout(700)
            assert aberto() is None and pr(o3) == "false"
            # 3. com A aberto, o botão de B troca o cartão: B marcado, A desmarcado
            pg.click(o1)
            pg.wait_for_timeout(700)
            assert aberto()["aprofundamento"] == "Q27.o1" and pr(o1) == "true"
            pg.click(o3)
            pg.wait_for_timeout(700)
            assert aberto()["aprofundamento"] == "Q27.o3" and pr(o1) == "false" and pr(o3) == "true"
            pg.click(o3)
            pg.wait_for_timeout(700)
            assert aberto() is None
            # 4. reserva: marcada no palco; o segundo clique volta ao quadro e ao passo de origem
            r08 = '#reservas-ligadas button[data-reserva="R08"]'
            pg.click(r08)
            pg.wait_for_timeout(900)
            assert snap()["quadro"] == "R08" and pr(r08) == "true"
            pg.click(r08)
            pg.wait_for_timeout(900)
            s = snap()
            assert [s["quadro"], s["passo"]] == ["Q27", 2] and pr(r08) == "false"
            # 5. glossário, índice, mapa e tela neutra: abre e marca; fecha e desmarca
            for bid, nome in (("#b-glossario", "glossario"), ("#b-indice-palco", "indice"), ("#b-mapa", "mapa")):
                pg.click(bid)
                pg.wait_for_timeout(700)
                assert aberto()["painel"] == nome and pr(bid) == "true", nome
                pg.click(bid)
                pg.wait_for_timeout(700)
                assert aberto() is None and pr(bid) == "false", nome
            pg.click("#b-neutra")
            pg.wait_for_timeout(700)
            assert snap()["tela"] == "neutra" and pr("#b-neutra") == "true"
            pg.click("#b-neutra")
            pg.wait_for_timeout(700)
            assert snap()["tela"] == "normal" and pr("#b-neutra") == "false"
            # apontar (destaque): alterna e marca pelo campo destaque do deck
            pg.evaluate("window.ApoioConsole.ir('Q27', 4, {})")
            pg.wait_for_timeout(1000)
            if not pg.is_visible("#fala-extras"):
                pg.keyboard.press("d")
            alvo = pg.locator("#apontar [data-alvo]").first
            chave = alvo.get_attribute("data-alvo")
            alvo.click()
            pg.wait_for_timeout(700)
            assert snap()["destaque"] == chave and alvo.get_attribute("aria-pressed") == "true"
            alvo.click()
            pg.wait_for_timeout(700)
            assert snap()["destaque"] is None and alvo.get_attribute("aria-pressed") == "false"
            pg.evaluate("window.ApoioConsole.ir('Q27', 2, {})")
            pg.wait_for_timeout(1000)
            # console: sobreposições fecham no segundo clique (ponto do botão) e com clique fora
            for bid, sid in (("#b-indice", "#sobre-indice"), ("#b-ajuda", "#sobre-ajuda")):
                caixa = pg.locator(bid).bounding_box()
                cx, cy = caixa["x"] + caixa["width"] / 2, caixa["y"] + caixa["height"] / 2
                pg.mouse.click(cx, cy)
                pg.wait_for_timeout(300)
                assert pg.is_visible(sid), sid
                pg.mouse.click(cx, cy)
                pg.wait_for_timeout(300)
                assert not pg.is_visible(sid), sid
                pg.mouse.click(cx, cy)
                pg.wait_for_timeout(300)
                pg.mouse.click(5, 5)
                pg.wait_for_timeout(300)
                assert not pg.is_visible(sid), sid
            # 6. duplo clique rápido: um só comando, abre e fica aberto
            c0 = cmds()
            pg.dblclick(o3)
            pg.wait_for_timeout(800)
            assert cmds() - c0 == 1 and aberto()["aprofundamento"] == "Q27.o3" and pr(o3) == "true"
            # nenhum reenvio automático: 4 s parados, nenhum comando novo
            c1 = cmds()
            pg.wait_for_timeout(4000)
            assert cmds() == c1 and aberto()["aprofundamento"] == "Q27.o3"
            # tecla: um acionamento, um comando
            pg.keyboard.press("2")
            pg.wait_for_timeout(700)
            assert cmds() - c1 == 1 and aberto() is None and pr(o3) == "false"
            pg.keyboard.press("2")
            pg.wait_for_timeout(700)
            assert aberto()["aprofundamento"] == "Q27.o3"
            # 7. recarregar o console com o aprofundamento aberto: continua aberto e o botão marca pelo estado do deck
            pg.reload()
            marcado = False
            for _ in range(40):
                pg.wait_for_timeout(250)
                if pg.locator(o3).count() and pr(o3) == "true":
                    marcado = True
                    break
            assert marcado and aberto()["aprofundamento"] == "Q27.o3"
            assert pg.evaluate("window.ApoioConsole.sinc.comandos") == 0   # a recarga não reenviou comando
            # C. depois de começar, o lembrete sai fora de Q01 e volta em Q01
            pg.keyboard.press("t")
            pg.wait_for_timeout(600)
            assert not pg.is_visible("#lembrete-abertura")
            pg.evaluate("window.ApoioConsole.ir('Q01', 1, {})")
            pg.wait_for_timeout(800)
            assert pg.is_visible("#lembrete-abertura")
            # 8. nenhum erro de JS nas duas páginas
            assert erros == [], erros
        finally:
            nav.close()


# ----------------------------------------------------------------------------- nao_ler e numero_falado coerentes com a fala (a fala prevalece)
def _nums_ditos(q: dict) -> set[str]:
    return {bz.normalizar_numero(x) for s in _falas(q) for x in RE_NUM.findall(s)}


def test_fala_nao_ler_nao_manda_calar_numero_que_a_fala_diz(notas):
    """Nenhum item de nao_ler com números tem todos eles ditos na fala do mesmo quadro (mesma normalização de
    test_fala_numeros_ditos_estao_no_quadro; identificadores como Q32 ou O3 não contam como número)."""
    conflitos = []
    for qid, q in notas["quadros"].items():
        dito = _nums_ditos(q)
        for item in q.get("nao_ler") or []:
            ns = {bz.normalizar_numero(x) for x in RE_NUM.findall(item)}
            if ns and ns <= dito:
                conflitos.append((qid, item))
    assert conflitos == [], conflitos


def test_fala_numero_falado_esta_na_fala_do_quadro(notas):
    fora = []
    for qid, q in notas["quadros"].items():
        dito = _nums_ditos(q)
        for item in q.get("numero_falado") or []:
            falta = {bz.normalizar_numero(x) for x in RE_NUM.findall(item)} - dito
            if falta:
                fora.append((qid, item, sorted(falta)))
    assert fora == [], fora


def test_conteudo_rodada_nao_ler_rotulos_q17_e_lembretes(notas):
    q = notas["quadros"]
    assert q["Q29"]["numero_falado"] == ["25 pares com 96 revisões"] and q["Q45"]["numero_falado"] == []
    assert "passos 6 e 9: apontar" in q["Q13"]["nao_ler"] and "344 (já dito em Q31)" in q["Q33"]["nao_ler"] and "IC de 29,5 a 60,4: apontar" in q["Q35"]["nao_ler"]
    assert "300 desempates (análise posterior à tese), 29,3% e 26,0%: só se perguntarem" in q["Q46"]["nao_ler"]
    assert [x["rotulo"] for x in q["Q46"]["aprofundamentos"] if x["id"] == "Q46.desempates"] == ["300 desempates (análise posterior à tese)"]
    for qid in ("Q27", "Q46"):   # a ressalva completa é cópia literal do deck; o rótulo vem ao lado, no complemento
        assert "Análise posterior à tese" in q[qid]["ressalva_complemento"], qid
    assert "análise posterior à tese" in q["Q47"]["ressalva_complemento"]   # Q47: o complemento rotula os 300 desempates do S25
    assert ("As outras duas são fusões por posição recíproca: em cada fila, o potencial par recebe o inverso da soma de uma constante "
            "com a sua posição, e a fusão soma esses inversos.") in q["Q17"]["passos"][1]["fala"]
    assert "completar de viva voz: se o óbito não tiver outro vínculo aceito" in q["Q04"]["passos"][0]["lembretes"]
    assert "na primeira menção, o nome por extenso: Sistema de Informação de Agravos de Notificação (Sinan)" in q["Q03"]["passos"][0]["lembretes"]


def test_conteudo_aberturas_com_fecho_narrativo(notas):
    def fala(qid):
        return " ".join(_falas(notas["quadros"][qid]))
    assert "A redução veio da ordem da fila de revisão, não da automação." in fala("Q37")
    assert "não deve aceitar vínculos sozinho" in fala("Q37")
    assert "passo 11" in fala("Q39") and "esforço de revisão" in fala("Q26")
