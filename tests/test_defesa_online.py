"""Contratos do deck online da defesa (text/slides/defesa_online.html), fatias F1 a F3.

T-EST, T-SINC, T-AUT, T-GLO, T-INT, T-ESP, T-MOV, T-TOK, T-PROT, mais T-NUM, T-TER e T-GLOSA nos
fragmentos existentes. Os contratos que dependem dos 50 quadros e das 26 reservas pulam, com motivo
explícito, enquanto os fragmentos definitivos não existem (os cinco de demonstração são provisórios).
"""
from __future__ import annotations

import re
import sys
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
SAIDA = ROOT / "text/slides/defesa_online.html"
ETAPAS = ["orl", "cdr", "corte", "acima", "preserva", "prob", "fila", "parada", "decisao", "equidade", "grey"]
OBJETIVO_DA_ETAPA = {"cdr": "1", "prob": "2", "fila": "3", "decisao": "4", "equidade": "5"}
TIPOS = {"principal", "abertura", "reserva"}


def _ler(p: Path) -> str:
    return p.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def ordem() -> dict:
    return m.carregar_ordem()


@pytest.fixture(scope="module")
def fragmentos() -> dict[str, str]:
    return m.listar_fragmentos("quadros", "Q")


@pytest.fixture(scope="module")
def reservas() -> dict[str, str]:
    return m.listar_fragmentos("reservas", "R")


@pytest.fixture(scope="module")
def html_montado() -> str:
    return m.montar()


@pytest.fixture(scope="module")
def glossario() -> dict:
    return m.carregar_glossario()


def _attrs(frag: str) -> dict[str, str]:
    return m.atributos(re.match(r"\s*<section\b([^>]*)>", frag).group(1))


def _texto(trecho: str) -> str:
    t = re.sub(r"<(svg|script|style)\b.*?</\1>", " ", trecho, flags=re.S)
    t = re.sub(r"<!--.*?-->", " ", t, flags=re.S)
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", t))


def _indice(ordem: dict, qid: str) -> int:
    return list(ordem["quadros"]).index(qid)


# ----------------------------------------------------------------------------- T-EST
def test_est_ordem_yaml_tem_q01_a_q50_e_r01_a_r26_em_ordem(ordem):
    assert list(ordem["quadros"]) == [f"Q{i:02d}" for i in range(1, 51)]
    assert list(ordem["reservas"]) == [f"R{i:02d}" for i in range(1, 27)]
    assert {v["tipo"] for v in ordem["quadros"].values()} <= TIPOS
    assert {v["bloco"] for v in ordem["quadros"].values()} <= set(ordem["blocos"])
    assert sum(1 for v in ordem["quadros"].values() if v["tipo"] == "abertura") == 7


def test_est_tempos_por_bloco_e_total(ordem):
    por_bloco: dict[str, int] = {}
    for v in ordem["quadros"].values():
        por_bloco[v["bloco"]] = por_bloco.get(v["bloco"], 0) + v["tempo_s"]
    for bloco, dados in ordem["blocos"].items():
        assert por_bloco[bloco] == dados["tempo_s"], bloco
    assert sum(por_bloco.values()) == 2400


def test_est_fragmentos_existentes_batem_com_a_ordem(fragmentos, ordem):
    assert fragmentos, "nenhum fragmento em text/slides/online/quadros/"
    ids = list(fragmentos)
    assert ids == sorted(ids)
    for qid, frag in fragmentos.items():
        a = _attrs(frag)
        meta = ordem["quadros"][qid]
        assert a["id"] == qid
        assert 'class="quadro"' in frag.split(">", 1)[0]
        assert a["data-tipo"] == meta["tipo"]
        assert a["data-bloco"] == meta["bloco"]
        assert set(a["data-origem"].split()) == set(meta["origem"])
        assert len(re.findall(r'<h2 class="titulo"', frag)) == 1, f"{qid}: exatamente um título"
        assert a.get("data-passos", "").isdigit(), f"{qid}: data-passos obrigatório"
        assert 1 <= int(a["data-passos"]) <= 6


def test_est_html_montado_tem_um_section_por_fragmento(html_montado, fragmentos, reservas):
    ids = re.findall(r'<section class="quadro" id="(Q\d\d|R\d\d)"', html_montado)
    assert ids == list(fragmentos) + list(reservas)
    assert len(set(re.findall(r'\bid="([^"]+)"', html_montado))) == len(re.findall(r'\bid="([^"]+)"', html_montado)), \
        "ids duplicados no documento"


def test_est_passos_dos_quadros_batem_com_as_revelacoes(fragmentos):
    for qid, frag in fragmentos.items():
        n = int(_attrs(frag)["data-passos"])
        usados = [int(x) for x in re.findall(r'data-passo="(\d+)"', frag)]
        for fig in re.findall(r'data-revelar="([^"]+)"', frag):
            usados.append(len(fig.split("|")))
        for r in re.findall(r'data-revelar-etapas="([^"]+)"', frag):
            usados.append(len(r.split("|")))
        assert all(u <= n for u in usados), f"{qid}: passo acima de data-passos"


def test_est_cinquenta_quadros_e_vinte_e_seis_reservas(fragmentos, reservas):
    if len(fragmentos) < 50 or len(reservas) < 26:
        pytest.skip(f"fragmentos definitivos ainda não existem ({len(fragmentos)}/50 quadros, {len(reservas)}/26 reservas)")
    assert m.montar(estrito=True)


# ----------------------------------------------------------------------------- T-SINC
def test_sinc_montagem_e_deterministica(html_montado):
    assert m.montar() == html_montado


def test_sinc_arquivo_em_disco_igual_a_montagem(html_montado):
    assert SAIDA.exists(), "rode python scripts/montar_deck_online.py"
    assert SAIDA.read_bytes().decode("utf-8") == html_montado, "defesa_online.html difere da montagem"
    assert m.main(["--verificar"]) == 0


def test_sinc_saida_utf8_sem_bom_e_sem_cr():
    b = SAIDA.read_bytes()
    assert not b.startswith(b"\xef\xbb\xbf")
    assert b"\r" not in b
    b.decode("utf-8")


def test_sinc_figuras_do_deck_novo_sao_as_do_gerador(html_montado, fragmentos, reservas):
    """Quadros e reservas: toda figura marcada no fragmento chega preenchida pelo gerador (variante online)."""
    marcadores = set(re.findall(r"<!-- FIGURA:(\w+) -->", "".join([*fragmentos.values(), *reservas.values()])))
    if not marcadores:
        pytest.skip("nenhum quadro com marcador de figura")
    gerado = {n: re.sub(r"^<\?xml[^>]*\?>\s*", "", s).strip()
              for n, s in fsvg.render_all(anotacoes=True, variante="online").items()}
    for nome in marcadores:
        blocos = re.findall(rf"<!-- FIGURA:{nome} -->\n(.*?)\n<!-- /FIGURA:{nome} -->", html_montado, flags=re.S)
        assert blocos and all(b == gerado[nome] for b in blocos), nome


def test_sinc_glossario_vem_de_defesa_html_sem_copia_editavel(html_montado, glossario):
    assert not (ONLINE / "glossario.yaml").exists() and not (ONLINE / "glossario.html").exists()
    assert html_montado.count('class="gl-item"') == len(glossario)
    fonte = _ler(ROOT / "text/slides/defesa.html")
    for e in glossario.values():
        assert f'data-chave="{e["chave"]}"' in fonte


# ----------------------------------------------------------------------------- T-AUT
def _sem_logo(html: str) -> str:
    imgs = re.findall(r"<img\b[^>]*>", html)
    for img in imgs:
        assert re.search(r'src="data:image/(jpeg|png);base64,[A-Za-z0-9+/=]+"', img), "<img> só com URI data:"
        html = html.replace(img, "")
    return html


def test_aut_deck_autossuficiente(html_montado):
    assert dh.violacoes_autossuficiencia(_sem_logo(html_montado)) == []


def test_aut_um_style_e_um_script_e_sem_link_externo(html_montado):
    assert len(re.findall(r"<style\b", html_montado)) == 1
    assert len(re.findall(r"<script\b", html_montado)) == 1
    assert not re.findall(r'href="(?!#)', html_montado)


def test_aut_fontes_so_locais(html_montado):
    assert "@font-face" not in html_montado and "fonts.googleapis" not in html_montado


# ----------------------------------------------------------------------------- T-GLO
def test_glo_termos_resolvem_no_glossario_e_rodape_tem_no_maximo_tres(fragmentos, ordem, glossario, html_montado):
    for qid, frag in fragmentos.items():
        termos = [t for t in _attrs(frag).get("data-termos", "").split("|") if t]
        for t in termos:
            assert m.slug(t) in glossario, f"{qid}: '{t}' fora do glossário"
        meta = ordem["quadros"][qid]
        declarados = list(meta.get("estreia") or []) + list(meta.get("retorno") or [])
        assert {m.slug(t) for t in declarados} <= {m.slug(t) for t in termos}, f"{qid}: rodapé fora de data-termos"
        sec = re.search(rf'<section class="quadro" id="{qid}".*?</section>', html_montado, flags=re.S).group(0)
        itens = re.findall(r'<span class="item">', sec)
        assert len(itens) <= 3, f"{qid}: {len(itens)} termos no rodapé"


def test_glo_cada_termo_estreia_uma_so_vez_e_retorno_so_em_abertura(ordem):
    vistos: dict[str, str] = {}
    for qid, v in ordem["quadros"].items():
        for t in v.get("estreia") or []:
            assert m.slug(t) not in vistos, f"'{t}' estreia em {vistos[m.slug(t)]} e {qid}"
            vistos[m.slug(t)] = qid
        if v.get("retorno"):
            assert v["tipo"] == "abertura", f"{qid}: retorno só em abertura"


def test_glo_termo_definido_por_dfn_nao_se_repete_no_rodape():
    frag = ('<section class="quadro" id="Q05" data-tipo="principal" data-bloco="I" data-origem="S03" data-passos="1" '
            'data-termos="potenciais pares|passo"><header><h2 class="titulo">T</h2></header>'
            '<div class="corpo"><p><dfn>passo</dfn> de blocagem</p></div><footer class="pe"><!-- GLOSSA --></footer></section>')
    ctx = {"glossario": m.carregar_glossario(), "figuras": {}, "espinha": _ler(ONLINE / "espinha.svg"), "logo": "",
           "ordem": m.carregar_ordem()}
    meta = {"tipo": "principal", "bloco": "I", "origem": ["S03"], "estreia": ["potenciais pares", "passo"]}
    out = m.montar_quadro("Q05", frag, meta, ctx)
    assert 'data-chave="potenciais-pares"' in out and 'data-chave="passo"' not in out


def test_glo_rodape_com_quatro_termos_falha():
    ctx = {"glossario": m.carregar_glossario(), "figuras": {}, "espinha": _ler(ONLINE / "espinha.svg"), "logo": "",
           "ordem": m.carregar_ordem()}
    frag = ('<section class="quadro" id="Q05" data-tipo="principal" data-bloco="I" data-origem="S03" data-passos="1" '
            'data-termos="O1|O2|O3|O4"><header><h2 class="titulo">T</h2></header><div class="corpo"></div>'
            '<footer class="pe"></footer></section>')
    meta = {"tipo": "principal", "bloco": "I", "origem": ["S03"], "estreia": ["O1", "O2", "O3", "O4"]}
    with pytest.raises(m.ErroMontagem):
        m.montar_quadro("Q05", frag, meta, ctx)


# ----------------------------------------------------------------------------- T-INT
def test_int_todo_template_de_aprofundamento_tem_id_alvo_e_titulo(fragmentos, ordem):
    for qid, frag in fragmentos.items():
        tpls = re.findall(r'<template class="aprofundamento"([^>]*)>(.*?)</template>', frag, flags=re.S)
        ids = []
        for attrs, corpo in tpls:
            a = m.atributos(attrs)
            assert a.get("data-id", "").startswith(qid + "."), f"{qid}: data-id {a.get('data-id')}"
            assert a.get("data-alvo"), f"{qid}: template sem data-alvo"
            assert "<h3>" in corpo, f"{qid}: template sem <h3> (rótulo acessível)"
            if a.get("data-reserva"):
                assert a["data-reserva"] in ordem["reservas"]
            ids.append(a["data-id"])
        assert len(ids) == len(set(ids)), f"{qid}: ids repetidos"


def test_int_alvos_dos_templates_existem_no_quadro_montado(fragmentos, html_montado):
    pytest.importorskip("bs4")
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html_montado, "html.parser")
    for qid in fragmentos:
        sec = soup.find("section", id=qid)
        for t in sec.find_all("template", class_="aprofundamento"):
            alvos = sec.select(t["data-alvo"])
            if "data-serie" in t["data-alvo"] and not alvos:
                pytest.fail(f"{qid}/{t['data-id']}: o gerador não emitiu {t['data-alvo']}")
            assert alvos, f"{qid}/{t['data-id']}: alvo {t['data-alvo']} sem elemento"


def test_int_sem_numero_de_reserva_no_texto_dos_quadros_principais(fragmentos):
    for qid, frag in fragmentos.items():
        t = _texto(re.sub(r"<template.*?</template>", " ", frag, flags=re.S))
        assert not re.search(r"\bR\d{2}\b|\breservas?\b|Detalhes:", t), qid
        assert not re.search(r"\bS\d{2}\b", t), qid


def test_int_hover_nao_altera_display_visibility_nem_opacity():
    css = _ler(ONLINE / "deck.css")
    for regra in re.findall(r"([^{}]*:hover[^{}]*)\{([^{}]*)\}", css):
        assert not re.search(r"\b(display|visibility|opacity)\s*:", regra[1]), regra[0]


def test_int_hover_so_depois_que_o_ponteiro_se_mexe():
    css = _ler(ONLINE / "deck.css")
    assert 'html[data-ponteiro="ativo"] [data-aprofundar]:hover' in css
    js = _ler(ONLINE / "deck.js")
    assert "mousemove" in js and "3000" in js


def test_int_toda_reserva_e_alcancavel(reservas, fragmentos, ordem):
    if len(reservas) < 26 or len(fragmentos) < 50:
        pytest.skip("reservas e quadros definitivos ainda não existem")
    alvo = set(re.findall(r'data-reserva="(R\d\d)"', "".join(fragmentos.values())))
    assert alvo == set(ordem["reservas"])


def test_int_teclado_da_secao_3_2_no_deck_js():
    js = _ler(ONLINE / "deck.js")
    for tecla in ("ArrowRight", "ArrowLeft", "PageDown", "PageUp", "Home", "End", "Escape", "Backspace",
                  "'g'", "'i'", "'m'", "'b'", "'A'", "'r'", "'q'"):
        assert tecla in js, tecla
    assert "shiftKey" in js


# ----------------------------------------------------------------------------- T-ESP
def test_esp_espinha_tem_os_dez_ids_de_etapa_e_a_moldura():
    svg = _ler(ONLINE / "espinha.svg")
    ids = re.findall(r'<g id="(\w+)" data-etapa="\1"', svg)
    assert sorted(ids) == sorted(ETAPAS)
    assert "<title>" in svg and "<desc>" in svg


def test_esp_selos_de_objetivo_nas_etapas_do_s08():
    svg = _ler(ONLINE / "espinha.svg")
    for etapa, n in OBJETIVO_DA_ETAPA.items():
        g = re.search(rf'<g id="{etapa}" data-etapa="{etapa}".*?\n</g>\n(?=<g id|</svg>)', svg, flags=re.S).group(0)
        assert f'<g id="obj{n}" class="selo-obj">' in g, (etapa, n)
    assert len(re.findall(r'class="selo-obj"', svg)) == 5


def test_esp_sem_asr_vpp_nem_link_externo():
    svg = _ler(ONLINE / "espinha.svg")
    corpo = re.sub(r'xmlns="[^"]*"', "", svg)
    assert not re.search(r"\bASR\b|\bVPP\b|href|http", corpo)
    assert not re.search(r"#[0-9A-Fa-f]{3,8}\b|rgb\(", corpo), "cores só por classe"


def test_esp_cada_instancia_tem_ids_unicos_e_modo(html_montado):
    ids = re.findall(r'\bid="([^"]+)"', html_montado)
    assert len(ids) == len(set(ids))
    assert 'data-modo="completo"' in html_montado
    mini = m.espinha_svg(_ler(ONLINE / "espinha.svg"), "t-", "mini", ["fila"], mini=True)
    assert 'data-modo="mini"' in mini and "<text" not in mini and 'aria-hidden="true"' in mini


def test_esp_data_etapas_validos_e_aberturas_com_etapa_acesa(fragmentos, ordem):
    for qid, frag in fragmentos.items():
        a = _attrs(frag)
        etapas = a.get("data-etapas", "").split()
        assert set(etapas) <= set(ETAPAS), f"{qid}: {etapas}"
        if _indice(ordem, qid) >= _indice(ordem, "Q08") and a["data-tipo"] != "reserva":
            assert etapas, f"{qid}: data-etapas obrigatório a partir de Q08"
        if a["data-tipo"] == "abertura":
            acesa = a and re.search(r'data-acesa="([^"]+)"', frag)
            assert acesa and set(acesa.group(1).split()) <= set(ETAPAS), f"{qid}: abertura sem etapa acesa"
        for attr in ("data-acesa", "data-esmaecer", "data-revelar-etapas", "data-acender"):
            for val in re.findall(rf'{attr}="([^"]+)"', frag):
                assert set(re.split(r"[\s|]+", val.strip())) <= set(ETAPAS), f"{qid}: {attr}"


def test_progresso_em_todo_quadro_salvo_a_capa(html_montado, fragmentos, ordem):
    """Indicador discreto (bloco atual e posição) no cabeçalho; a miniatura do mapa saiu do cabeçalho."""
    nblocos = len(ordem["blocos"])
    for qid, frag in fragmentos.items():
        sec = re.search(rf'<section class="quadro" id="{qid}".*?</section>', html_montado, flags=re.S).group(0)
        assert 'class="indicador"' not in sec and 'data-modo="mini"' not in sec
        if "data-capa" in _attrs(frag):
            assert 'class="progresso"' not in sec, qid
            continue
        prog = re.search(r'<div class="progresso" aria-hidden="true">.*?</span></span></div>', sec, flags=re.S)
        assert prog, f"{qid}: sem indicador de progresso"
        cab = re.search(r"<header>.*?</header>", sec, flags=re.S).group(0)
        assert prog.group(0) in cab, f"{qid}: o indicador fica no cabeçalho"
        rotulo = ordem["blocos"][ordem["quadros"][qid]["bloco"]]["rotulo"]
        assert f'<span class="progresso-rotulo">{rotulo}</span>' in prog.group(0)
        segs = re.findall(r'<span class="(seg[^"]*)" style="flex-grow:(\d+)">', prog.group(0))
        assert len(segs) == nblocos and [c for c, _ in segs].count("seg atual") == 1
        assert [int(t) for _, t in segs] == [b["tempo_s"] for b in ordem["blocos"].values()]
        largura = float(re.search(r'class="cheio" style="width:([\d.]+)%"', prog.group(0)).group(1))
        assert 0 < largura <= 100
    sec27 = re.search(r'<section class="quadro" id="Q27".*?</section>', html_montado, flags=re.S).group(0)
    assert "III · objetivo 3" in sec27


# ----------------------------------------------------------------------------- T-MOV
def _duracoes(texto: str) -> list[float]:
    return [float(n) * (1 if u == "ms" else 1000) for n, u in re.findall(r"(?<![\w.-])(\d+(?:\.\d+)?)(ms|s)\b", texto)]


def test_mov_reduced_motion_zera_as_duracoes():
    tok = _ler(ONLINE / "tokens.css")
    bloco = re.search(r"@media \(prefers-reduced-motion: reduce\)\s*\{(.*?)\}\s*\}", tok, flags=re.S)
    assert bloco, "falta @media (prefers-reduced-motion: reduce)"
    for v in ("--dur-rapida", "--dur-media", "--dur-max"):
        assert re.search(rf"{v}\s*:\s*0ms", bloco.group(1))
    assert re.search(r':root\[data-animacao="desligada"\]\s*\{[^}]*--dur-max:\s*0ms', tok)


def test_mov_nenhuma_duracao_acima_de_300_ms_e_nada_infinito():
    for nome in ("tokens.css", "deck.css"):
        css = _ler(ONLINE / nome)
        assert all(d <= 300 for d in _duracoes(css)), nome
        assert "infinite" not in css and "@keyframes" not in css, nome
    assert "infinite" not in _ler(ONLINE / "deck.js")
    assert "300" in _ler(ONLINE / "deck.js")  # DUR_MAX documentado


def test_mov_so_opacidade_e_cor_nas_transicoes():
    css = _ler(ONLINE / "deck.css")
    for prop in re.findall(r"transition\s*:([^;]+);", css):
        for parte in prop.split(","):
            assert parte.split()[0] in {"opacity", "fill", "stroke", "color"}, parte


# ----------------------------------------------------------------------------- T-TOK
def _tokens() -> dict[str, str]:
    brutos = dict(re.findall(r"(--cor-[\w-]+)\s*:\s*([^;]+);", _ler(ONLINE / "tokens.css")))
    res = {}
    for k, v in brutos.items():
        v = v.strip()
        mm = re.fullmatch(r"var\((--[\w-]+)\)", v)
        res[k] = brutos[mm.group(1)].strip() if mm else v
    return res


def _lum(hexa: str) -> float:
    h = hexa.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def _razao(a: str, b: str) -> float:
    la, lb = sorted((_lum(a), _lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def test_tok_nenhum_literal_de_cor_fora_de_tokens_css():
    padrao = re.compile(r"#[0-9A-Fa-f]{3,8}\b(?![\w-])|\brgba?\(|\bhsla?\(")
    for nome in ("deck.css", "deck.js", "protocolo.js", "modelo_deck.html", "espinha.svg"):
        achados = [x for x in padrao.findall(_ler(ONLINE / nome))]
        assert not achados, (nome, achados[:3])
    for f in sorted((ONLINE / "quadros").glob("Q*.html")):
        assert not re.search(r"style=\"[^\"]*(#[0-9A-Fa-f]{3,8}|rgb)", _ler(f)), f.name


def test_tok_pares_de_contraste_declarados():
    t = _tokens()
    texto = [("--cor-tinta", "--cor-fundo"), ("--cor-marca", "--cor-fundo"), ("--cor-tinta-2", "--cor-fundo"),
             ("--cor-tinta-2", "--cor-superficie"), ("--cor-esmaecida", "--cor-fundo"),
             ("--cor-esmaecida", "--cor-superficie"), ("--cor-tinta", "--cor-superficie"),
             ("--cor-tinta", "--cor-superficie-destaque"), ("--cor-fundo", "--cor-marca"),
             ("--cor-fundo", "--cor-destaque"), ("--cor-sobre-marca", "--cor-marca")]
    for a, b in texto:
        assert _razao(t[a], t[b]) >= 4.5, (a, b, _razao(t[a], t[b]))
    grafico = ["--cor-destaque", "--cor-alerta", "--cor-o1", "--cor-o2", "--cor-o3", "--cor-o4", "--cor-f3", "--cor-f4", "--cor-asr",
               "--cor-esmaecida", "--cor-marca"]
    for a in grafico:
        assert _razao(t[a], t["--cor-fundo"]) >= 3.0, (a, _razao(t[a], t["--cor-fundo"]))


def test_tok_o2_nao_usa_o_laranja_original_do_okabe_ito():
    assert _tokens()["--cor-o2"].upper() == "#A86F00"
    assert "#E69F00" not in _ler(ONLINE / "tokens.css").upper()


def test_tok_piso_de_letra_nos_tokens():
    tok = _ler(ONLINE / "tokens.css")
    for nome, minimo in (("--fs-minimo", 1.7), ("--fs-secundario", 1.9), ("--fs-corpo", 2.3), ("--fs-tabela-reserva", 1.75)):
        assert float(re.search(rf"{nome}\s*:\s*([\d.]+)", tok).group(1)) >= minimo, nome
    css = _ler(ONLINE / "deck.css")
    for v in re.findall(r"calc\(var\(--u\) \* ([\d.]+)\)\s*;?\s*[^{}]*", css):
        pass  # medidas geométricas; o piso de letra é conferido no navegador (?verificar=1)


# ----------------------------------------------------------------------------- T-PROT
def test_prot_envelope_tem_todos_os_campos():
    js = _ler(ONLINE / "protocolo.js")
    for campo in ("p: PREFIXO", "v: VERSAO", "sessao: sessao", "de: de", "tipo: tipo", "seq: ++seq", "t: Date.now()", "dados:"):
        assert campo in js, campo
    assert "'defesa-online'" in js and "VERSAO = 1" in js
    for t in ("ola", "ola-resp", "comando", "estado", "pulso", "eco"):
        assert f"'{t}'" in js
    for transporte in ("postMessage", "BroadcastChannel", "localStorage"):
        assert transporte in js
    assert "ultimo[msg.sessao]" in js  # deduplicação por sessao e seq


def test_prot_acoes_do_protocolo_igual_as_aceitas_pelo_palco():
    js = _ler(ONLINE / "protocolo.js")
    acoes = re.findall(r"'([a-z-]+)'", re.search(r"var ACOES = \[(.*?)\];", js, flags=re.S).group(1))
    deck = _ler(ONLINE / "deck.js")
    bloco = re.search(r"const EXEC = \{(.*?)\n  \};", deck, flags=re.S).group(1)
    exec_ = re.findall(r'^\s+"([a-z-]+)":', bloco, flags=re.M)
    assert sorted(acoes) == sorted(exec_)
    assert len(acoes) == 14


def test_prot_palco_nao_depende_do_protocolo_para_navegar():
    deck = _ler(ONLINE / "deck.js")
    assert "document.addEventListener('keydown'" in deck
    assert re.search(r"try \{\s*canal = P\.criar", deck), "falha do protocolo não pode impedir a navegação manual"


def test_prot_id_do_quadro_visivel_para_conferencia(html_montado):
    assert 'class="id-quadro"' in html_montado


# ----------------------------------------------------------------------------- T-NUM, T-TER, T-GLOSA nos fragmentos
# o ano da defesa na capa (remarcada para 15/01/2027) não é número da tese: só a linha do evento fica fora da conferência
_RE_EVENTO_CAPA = re.compile(r'<p class="evento">Defesa de doutorado, \d{4}</p>')


def test_num_todo_numero_visivel_existe_na_tese(fragmentos):
    tese = bz.numeros_da_tese()
    for qid, frag in fragmentos.items():
        assert dh.numeros_ausentes_html(_texto(_RE_EVENTO_CAPA.sub(" ", frag)), tese) == [], qid


def test_capa_traz_o_ano_da_defesa(fragmentos):
    evento = '<p class="evento">Defesa de doutorado, 2027</p>'
    assert evento in fragmentos["Q01"]
    assert evento in _ler(ONLINE / "quadros" / m.PASTA_PUBLICO / "Q01.html")
    assert len(_RE_EVENTO_CAPA.findall(fragmentos["Q01"])) == 1


def test_ter_sem_travessao_coorte_e_primeira_pessoa(fragmentos, ordem):
    for qid, frag in fragmentos.items():
        t = _texto(frag)
        assert "—" not in t and "–" not in t, f"{qid}: travessão"
        assert "coorte" not in t.lower(), f"{qid}: coorte"
        assert not re.search(r"\b(eu|meu|minha|nosso|nossa|nós)\b", t, flags=re.I), f"{qid}: primeira pessoa"
    assert "coorte" not in yaml_texto(ordem).lower()


def yaml_texto(obj) -> str:
    return yaml.safe_dump(obj, allow_unicode=True)


def test_ter_termos_proibidos_do_agents_md(fragmentos):
    for qid, frag in fragmentos.items():
        achados = bz.termos_proibidos(_texto(re.sub(r"<code>.*?</code>", " ", frag, flags=re.S)))
        assert not achados, (qid, achados)


def test_glosa_expressoes_de_glosa_unica(fragmentos, ordem):
    donos = {"relacionamento de registros": "Q03", "área cinza": "Q06", "valor preditivo positivo": "Q16"}
    for expr, dono in donos.items():
        for qid, frag in fragmentos.items():
            if qid != dono:
                assert expr not in _texto(frag).lower(), f"'{expr}' fora de {dono}: {qid}"
    for qid, frag in fragmentos.items():
        t = _texto(frag)
        if _indice(ordem, qid) < _indice(ordem, "Q06"):
            assert "grey area" not in t.lower() or qid == "Q01", f"grey area antes de Q06: {qid}"
        if _indice(ordem, qid) < _indice(ordem, "Q16"):
            assert not re.search(r"\bASR\b|\bVPP\b", t), f"ASR/VPP antes de Q16: {qid}"
    if "Q16" in fragmentos:
        t = _texto(fragmentos["Q16"])
        assert "arranjo sequencial recalibrado (ASR)" in t and "valor preditivo positivo (VPP)" in t


# ----------------------------------------------------------------------------- componentes da seção 9 e T-DENS
def _soup(html_montado):
    from bs4 import BeautifulSoup  # dependência dos testes do deck (também usada em T-INT)
    return BeautifulSoup(html_montado, "html.parser")


def _secao(soup, qid):
    return soup.find("section", id=qid)


RE_NUMERO = re.compile(r"(?<![\w.,])\d+(?:[.,]\d+)*")
RE_SIGLA_FILA = re.compile(r"\b(?:O[1-4]|F[34])\b")
ANCORAS = {
    "36": re.compile(r"\b36(?= pares verdadeiros abaixo do corte| abaixo do corte| abaixo dele)"),
    "125-501": re.compile(r"\b(?:125|501)\b"),
    "4-21": re.compile(r"\b21\b(?= falsos positivos)|\b4\b(?= (?:das 25|pares verdadeiros))"),
    "42,5": re.compile(r"42,5"),
}


def numeros_densidade(texto: str) -> set[str]:
    """Números de dado no texto: sem o nível do IC ("IC 95%"), sem ano de citação e sem identificadores (O3, Q27)."""
    t = re.sub(r"\bIC 95%", "IC", texto)
    t = re.sub(r"\([^()]*?\b(?:19|20)\d\d\)", " ", t)
    return {m.group(0) for m in RE_NUMERO.finditer(t)}


def _limpa_para_densidade(sec):
    """Cópia da seção sem figura (SVG), selo, rodapé de glossário, modelos, indicador, id e decoração."""
    import copy
    s = copy.copy(sec)
    for sel in ("svg", "template", "p.selo", ".glossa", ".progresso", ".id-quadro", ".canto", ".sr", "[aria-hidden=true]"):
        for el in s.select(sel):
            el.decompose()
    # só o índice de símbolo sai (<sub> logo depois de <i> ou <var>, como o 1 de F₁); números em sub/sup nos demais
    # casos continuam conferidos
    for sub in s.select("sub"):
        if _indice_de_simbolo(sub):
            sub.decompose()
    return s


def _indice_de_simbolo(sub) -> bool:
    anterior = sub.previous_sibling
    return getattr(anterior, "name", None) in ("i", "var")


def _passo_do_texto(no) -> int:
    for pai in no.parents:
        if getattr(pai, "attrs", None) and pai.attrs.get("data-passo"):
            return int(pai.attrs["data-passo"])
    return 1


def densidade_por_passo(sec) -> dict[int, set[str]]:
    """Números novos que aparecem em cada passo (fora de figura e de selo; o título conta no passo 1)."""
    s = _limpa_para_densidade(sec)
    por_passo: dict[int, set[str]] = {}
    for no in s.find_all(string=True):
        for n in numeros_densidade(str(no)):
            por_passo.setdefault(_passo_do_texto(no), set()).add(n)
    return por_passo


def test_dens_tres_numeros_por_passo_fora_de_figura_e_de_selo(html_montado, fragmentos, ordem):
    soup = _soup(html_montado)
    for qid in fragmentos:
        sec = _secao(soup, qid)
        passos = int(sec.attrs.get("data-passos", "1"))
        por_passo = densidade_por_passo(sec)
        excecao = ordem["quadros"][qid].get("excecao_numeros")
        vistos: set[str] = set()
        for k in range(1, passos + 1):
            novos = por_passo.get(k, set()) - vistos
            assert len(novos) <= 3, f"{qid} passo {k}: {sorted(novos)} (no máximo três números novos por passo)"
            vistos |= novos
            if not excecao:
                assert len(vistos) <= 3, f"{qid} passo {k}: {sorted(vistos)} visíveis; declare excecao_numeros com motivo"
        if excecao:
            assert len(vistos) > 3 and len(excecao) > 30, f"{qid}: excecao_numeros sem necessidade ou sem motivo"


def test_dens_excecao_numeros_so_com_motivo(ordem):
    for qid, meta in ordem["quadros"].items():
        if "excecao_numeros" in meta:
            assert isinstance(meta["excecao_numeros"], str) and meta["excecao_numeros"].strip(), qid


def test_dens_numeros_densidade_regras():
    assert numeros_densidade("4 das 25 aceitações; VPP de 16,0%; IC 95% de 6,4 a 34,7") == {"4", "25", "16,0", "6,4", "34,7"}
    assert numeros_densidade("evento sentinela (Brasil, 2026); O3 e Q27") == set()
    assert numeros_densidade("por 100 mil habitantes em 2024") == {"100", "2024"}


def _corpo_sem_titulo_selo_e_modelos(sec):
    import copy
    s = copy.copy(sec)
    for sel in ("header", "svg", "template", "p.selo", ".glossa", ".progresso", ".id-quadro"):
        for el in s.select(sel):
            el.decompose()
    return s


def test_dens_nenhuma_sigla_de_fila_sem_etiqueta(html_montado, fragmentos):
    """No corpo dos quadros principais, O1 a O4, F3 e F4 só aparecem dentro da etiqueta de fila (título e selo isentos)."""
    soup = _soup(html_montado)
    for qid in fragmentos:
        s = _corpo_sem_titulo_selo_e_modelos(_secao(soup, qid))
        for el in s.select("span.fila"):
            el.decompose()
        texto = s.get_text(" ")
        assert not RE_SIGLA_FILA.search(texto), f"{qid}: sigla de fila sem etiqueta: {RE_SIGLA_FILA.findall(texto)}"


def test_dens_numeros_ancora_usam_o_componente_de_ancora(html_montado, fragmentos):
    soup = _soup(html_montado)
    for qid in fragmentos:
        s = _corpo_sem_titulo_selo_e_modelos(_secao(soup, qid))
        for chave, padrao in ANCORAS.items():
            for el in s.find_all(True):
                texto = re.sub(r"\s+", " ", el.get_text(" ")).strip()
                if not padrao.search(texto):
                    continue
                if any(padrao.search(re.sub(r"\s+", " ", f.get_text(" "))) for f in el.find_all(True)):
                    continue  # há um descendente mais fundo com a ocorrência
                dono = el if el.get("data-ancora") else el.find_parent(attrs={"data-ancora": True})
                assert dono is not None and dono.get("data-ancora") == chave and "ancora" in dono.get("class", []), \
                    f"{qid}: '{texto}' fora do componente de âncora {chave}"


# Etiqueta compacta (amostra e sigla, sem "· nome"): só em frases e listas (texto corrido), e só depois que a etiqueta
# completa da mesma fila já apareceu num quadro principal anterior ou antes no mesmo quadro (revisão visual, S1).
CONTEXTO_ETIQUETA_CURTA = (".lista-marcas li", ".frase", ".nota-apoio", ".legenda", ".caminho", "p.destaque")


def test_comp_etiquetas_de_fila_geradas(html_montado):
    soup = _soup(html_montado)
    etiquetas = soup.select("span.fila")
    assert etiquetas, "nenhuma etiqueta de fila"
    for e in etiquetas:
        sigla = e["data-fila"]
        esperado = sigla if e.get("data-forma") == "curta" else f"{sigla} · {fsvg.NOME_FILA[sigla]}"
        assert re.sub(r"\s+", " ", e.get_text(" ")).strip() == esperado
        path = e.select_one("svg.amostra path")
        assert path is not None and path.get("stroke-dasharray", "") == fsvg.traco_online(sigla)


def test_comp_etiqueta_curta_so_em_texto_corrido_depois_da_completa(html_montado):
    soup = _soup(html_montado)
    permitidos = {id(x) for x in soup.select(", ".join(CONTEXTO_ETIQUETA_CURTA))}
    vistas: set[str] = set()
    curtas = 0
    for sec in soup.select("section.quadro"):
        if sec.get("data-tipo") == "reserva":
            continue
        for e in sec.select("span.fila"):
            sigla = e["data-fila"]
            if e.get("data-forma") != "curta":
                vistas.add(sigla)
                continue
            curtas += 1
            assert any(id(p) in permitidos for p in e.parents), f"{sec['id']}: etiqueta curta de {sigla} fora de frase ou lista"
            assert sigla in vistas, f"{sec['id']}: etiqueta curta de {sigla} antes da completa"
    assert curtas, "nenhuma etiqueta curta"
    with pytest.raises(m.ErroMontagem):
        m._expandir_filas('<span class="fila" data-fila="O3">O3</span>', "Q99")
    with pytest.raises(m.ErroMontagem):
        m.etiqueta_fila("O9")


def test_comp_barras_em_escala_a_partir_de_data_valor(html_montado):
    soup = _soup(html_montado)
    grupos = soup.select("div.barras[data-max]")
    assert grupos, "nenhuma barra de comparação"
    for g in grupos:
        maximo = m.valor_numerico(g["data-max"])
        barras = g.select(".barra[data-valor]")
        assert barras
        for b in barras:
            v = m.valor_numerico(b["data-valor"])
            assert v <= maximo
            assert f"--frac:{v / maximo:.4f}" in b.get("style", "")
            assert m.valor_numerico(b.select_one(".valor").get_text()) == v, "texto da barra difere de data-valor"
            if b.get("data-fila"):
                assert b.select_one("span.fila")["data-fila"] == b["data-fila"]
            else:
                assert b.get("data-tom") in m.TONS and b.select_one(".rotulo-barra").get_text(strip=True)
    frag = '<div class="barras" data-max="10"><div class="barra" data-valor="12"></div></div>'
    with pytest.raises(m.ErroMontagem):
        m._escalar_barras(frag, "Q99")


def test_comp_grade_de_unidades_gerada_por_atributos(html_montado, fragmentos):
    soup = _soup(html_montado)
    grades = soup.select(".grade-unidades[data-total]")
    assert grades, "nenhuma grade de unidades"
    for g in grades:
        total, dest = int(g["data-total"]), int(g["data-destaque"])
        unidades = g.select("svg.unidades:not(.chave) g.unidade")
        assert len(unidades) == total
        assert len([u for u in unidades if "destaque" in u["class"]]) == dest
        sec = g.find_parent("section")
        texto = _limpa_para_densidade(sec).get_text(" ")
        for n in (total, dest):
            assert re.search(rf"(?<![\d,.]){n}(?![\d,])", texto), f"{sec['id']}: {n} da grade não aparece como texto"
        assert g.select_one(".chave-unidades").get_text(" ").split() == \
            (g["data-rotulo-destaque"] + " " + g["data-rotulo-resto"]).split()
    with pytest.raises(m.ErroMontagem):
        m._expandir_grades('<div class="grade-unidades" data-total="3" data-destaque="4"></div>', "Q99")


def test_comp_marcador_de_incerteza_de_tres_estados(html_montado):
    assert set(m.ESTADOS_INCERTEZA) == {"reduziu", "pontual", "nao-reduziu"}
    zero = 34
    for estado, (ini, fim, med) in m.ESTADOS_INCERTEZA.items():
        assert ini < med < fim
        if estado == "reduziu":
            assert fim < zero
        elif estado == "pontual":
            assert ini < zero < fim and med < zero
        else:
            assert med > zero
    css = _ler(ONLINE / "deck.css")
    assert '.incerteza[data-estado="reduziu"] .mediana' in css  # cheio só quando o IC inteiro fica abaixo de zero
    soup = _soup(html_montado)
    for e in soup.select(".incerteza"):
        assert e["data-estado"] in m.ESTADOS_INCERTEZA and e.select_one("circle.mediana") is not None
    with pytest.raises(m.ErroMontagem):
        m.incerteza_svg("talvez")


def test_comp_quadro_de_respiro_e_ancora_documentados():
    css = _ler(ONLINE / "deck.css")
    leia = _ler(ONLINE / "LEIAME.md")
    for sel in (".quadro[data-respiro]", ".conclusao", ".ancora", ".barras", ".grade-unidades", ".incerteza", ".fila"):
        assert sel in css, sel
    for termo in ("data-respiro", "data-ancora", "data-valor", "data-total", "data-estado", "data-fila",
                  "excecao_numeros", "T-DENS", "?previa=1"):
        assert termo in leia, termo


def test_fig_largura_de_exibicao_igual_a_do_gerador():
    css = _ler(ONLINE / "deck.css")
    for nome, largura in fsvg.LARGURA_ONLINE_U.items():
        regra = re.search(rf"svg\.figura-{nome}\b[^{{]*\{{\s*width:\s*calc\(var\(--u\) \* ([\d.]+)\)", css)
        assert regra and float(regra.group(1)) == largura, nome
    assert not re.search(r"figure\.figura svg text\s*\{[^}]*font-size", css), "o deck não pode sobrescrever a letra do gerador"
    regras = re.findall(r"([^{}]*\[data-serie\][^{}]*\[fill\][^{}]*)\{\s*fill:", css)
    assert regras, "regra de preenchimento por série não encontrada"
    for regra in regras:
        assert regra.count(":not(.vazado)") == regra.count("figure.figura"), "o marcador vazado não pode receber a cor da série"


def test_num_texto_montado_existe_na_tese(html_montado, fragmentos):
    """Inclui o texto gerado na montagem (etiquetas, chaves da grade, glossário fica de fora)."""
    tese = bz.numeros_da_tese()
    soup = _soup(html_montado)
    for qid in fragmentos:
        import copy
        s = copy.copy(_secao(soup, qid))
        for el in s.select("svg, template, .id-quadro, .progresso, .glossa, p.evento"):   # p.evento: ano da defesa, na capa
            el.decompose()
        assert dh.numeros_ausentes_html(s.get_text(" "), tese) == [], qid


# ----------------------------------------------------------------------------- modo de prévia
def test_previa_sem_teclado_sem_protocolo_sem_animacao():
    js = _ler(ONLINE / "deck.js")
    assert "const PREVIA = params.get('previa') === '1';" in js
    assert "if (PREVIA || ev.ctrlKey" in js, "a prévia não captura o teclado"
    assert "if (!PREVIA && !ACOMPANHAR) abrirCanal();" in js, "a prévia (e a aba que acompanha) não abre o protocolo"
    assert "animacao: !PREVIA &&" in js
    assert "window.addEventListener('hashchange'" in js, "a prévia acompanha o hash"
    css = _ler(ONLINE / "deck.css")
    for sel in ("html[data-previa] .controles", "html[data-previa] .cartao-aprof", "html[data-previa] .painel"):
        assert sel in css, sel


# ----------------------------------------------------------------------------- componentes da fundação (v3)
def _ctx_min():
    return {"glossario": {}, "figuras": {}, "espinha": _ler(ONLINE / "espinha.svg"), "logo": "", "ordem": m.carregar_ordem()}


def test_v3_reservas_passam_pelos_mesmos_componentes_que_os_quadros(reservas):
    """Etiquetas, barras, grades, incerteza e figuras também são gerados nas reservas."""
    frag = ('<section class="quadro" id="R05" data-tipo="reserva"><header><h2 class="titulo">T</h2></header><div class="corpo">'
            '<span class="fila" data-fila="O3"></span><div class="barras" data-max="10"><div class="barra" data-tom="asr" '
            'data-valor="5"><span class="rotulo-barra">ASR</span><span class="barra-linha"><span class="barra-cheia"></span>'
            '<b class="valor">5</b></span></div></div><span class="incerteza" data-estado="pontual"></span></div></section>')
    out = m.montar_reserva("R05", frag, {}, _ctx_min())
    assert 'O3</b><span class="sep-fila"> · </span><span class="nome-fila">probabilidade</span>' in out
    assert 'style="--frac:0.5000"' in out and 'class="mediana"' in out


def test_v3_grade_resto_vazado_neutro_e_x_para_erro():
    svg = m.grade_unidades_svg(5, 2, 5, "vazio")
    assert svg.count('class="unidade destaque"') == 2 and svg.count('class="unidade resto vazia"') == 3
    assert "<path" not in svg  # nenhum "×" quando o resto não é erro
    assert m.grade_unidades_svg(5, 2, 5).count("<path") == 3  # padrão: "×" (falso positivo)
    out = m._expandir_grades('<div class="grade-unidades" data-total="3" data-destaque="1" data-forma-resto="vazio" '
                             'data-tom-destaque="alerta" data-rotulo-destaque="a" data-rotulo-resto="b"></div>', "Q99")
    assert out.count('class="unidade resto vazia"') == 2 and 'class="resto vazia"' in out  # chave também vazada
    for ruim in ('data-forma-resto="circulo"', 'data-tom-destaque="verde"'):
        with pytest.raises(m.ErroMontagem):
            m._expandir_grades(f'<div class="grade-unidades" data-total="3" data-destaque="1" {ruim}></div>', "Q99")
    css = _ler(ONLINE / "deck.css")
    regra = re.search(r"\.unidades \.resto\.vazia circle \{([^}]*)\}", css).group(1)
    assert "fill: var(--cor-fundo)" in regra and "stroke: var(--cor-esmaecida)" in regra and "alerta" not in regra
    for tom in m.TONS_DESTAQUE[1:]:
        assert f'.grade-unidades[data-tom-destaque="{tom}"] .destaque circle' in css


def test_v3_barra_de_rotulo_livre_com_cor_por_token():
    base = ('<div class="barras" data-max="100"><div class="barra" {a} data-valor="42.5"><span class="rotulo-barra">passo 11'
            '</span><span class="barra-linha"><span class="barra-cheia"></span><b class="valor">42,5%</b></span></div></div>')
    out = m._escalar_barras(base.format(a='data-tom="destaque"'), "Q99")
    assert 'data-tom="destaque" data-valor="42.5" style="--frac:0.4250"' in out
    for ruim in ('data-tom="verde"', '', 'data-tom="asr" data-fila="O1"', 'data-tom="asr" style="--frac:.4"'):
        with pytest.raises(m.ErroMontagem):
            m._escalar_barras(base.format(a=ruim), "Q99")
    sem_rotulo = base.replace('<span class="rotulo-barra">passo 11</span>', "").format(a='data-tom="neutro"')
    with pytest.raises(m.ErroMontagem):
        m._escalar_barras(sem_rotulo, "Q99")
    with pytest.raises(m.ErroMontagem):  # --frac à mão dentro do contêiner com data-max
        m._escalar_barras(base.format(a='data-tom="neutro"').replace('class="barra-cheia"', 'class="barra-cheia" style="--frac:.4"'), "Q99")
    # fora de .barras[data-max] a montagem não toca (fragmentos antigos continuam válidos)
    antigo = '<div class="barras"><div class="barra"><span class="barra-cheia" style="--frac:.76"></span></div></div>'
    assert m._escalar_barras(antigo, "Q99") == antigo
    css = _ler(ONLINE / "deck.css")
    assert '[data-tom="asr"] { --cor-tom: var(--cor-asr); }' in css and ".barra[data-tom] { --cor-serie: var(--cor-tom); }" in css
    assert set(m.TONS) == {"neutro", "destaque", "alerta", "asr", "marca"}
    for tom in m.TONS:
        assert f'[data-tom="{tom}"]' in css, tom


def test_v3_fluxo_com_contagens():
    ok = ('<div class="fluxo" data-digitos="4"><div class="no-fluxo" data-tom="asr"><b class="valor">344</b>'
          '<span class="rotulo-fluxo">potenciais pares ao LLM</span></div><div class="no-fluxo"><b class="valor">2.522</b>'
          '<span class="rotulo-fluxo">de maior escore</span></div><div class="no-fluxo"><span class="rotulo-fluxo">'
          'abaixo do corte</span></div></div>')
    assert m._validar_fluxos(ok, "Q99") == ok
    for ruim in (ok.replace('data-tom="asr"', 'data-tom="roxo"'),
                 ok.replace('<b class="valor">344</b>', '<b class="valor">344</b><b class="valor">25</b>'),
                 ok.replace('<b class="valor">344</b>', '<b class="valor">muitos</b>'),
                 ok.replace('<span class="rotulo-fluxo">de maior escore</span>', "")):
        with pytest.raises(m.ErroMontagem):
            m._validar_fluxos(ruim, "Q99")
    css = _ler(ONLINE / "deck.css")
    assert "min-width: calc(var(--fluxo-digitos) * 1ch)" in css and "font-variant-numeric: tabular-nums" in css
    for d in ("4", "5"):
        assert f'.fluxo[data-digitos="{d}"]' in css
    for sel in (".fluxo > * + *::before", ".fluxo > * + *::after", ".ramos > *::after", '.fluxo[data-orientacao="vertical"]'):
        assert sel in css, sel


def test_v3_code_tem_estilo_proprio_e_respeita_o_piso():
    css = _ler(ONLINE / "deck.css")
    regra = re.search(r"(?m)^code \{([^}]*)\}", css)
    assert regra, "falta a regra de <code>"
    assert "font-family: var(--fonte-mono)" in regra.group(1)
    assert "max(.92em, calc(var(--u) * var(--fs-piso)))" in regra.group(1)
    assert '"Cascadia Mono"' in _ler(ONLINE / "tokens.css")


def test_v3_montado_tem_um_style_e_figuras_online_sem_style():
    assert all("<style" not in s for s in fsvg.render_all(anotacoes=True, variante="online").values())
    css = _ler(ONLINE / "deck.css")
    assert "figure.figura svg .halo { stroke: var(--cor-fundo); }" in css


def test_v3_fantasma_moldura_e_esmaecido():
    js = _ler(ONLINE / "deck.js")
    assert "function marcarFantasma(el, oculto)" in js and "closest('[data-fantasma]')" in js
    assert js.count("marcarFantasma(el, oculto)") >= 3  # definição, passos ([data-passo]) e séries da figura
    css = _ler(ONLINE / "deck.css")
    assert ".por-revelar.fantasma-esmaecido { visibility: visible; opacity: .18; }" in css
    assert ".por-revelar.fantasma-moldura *" in css and "color: transparent" in css
    impressao = css[css.index("@media print"):]
    assert ".por-revelar.fantasma-moldura" in impressao and ".por-revelar.fantasma-esmaecido" in impressao


def test_v3_leiame_documenta_os_componentes_novos():
    leia = _ler(ONLINE / "LEIAME.md")
    for termo in ('data-forma-resto="vazio"', "data-tom-destaque", 'data-tom="asr"', "rotulo-barra", 'class="fluxo"',
                  "no-fluxo", "ramos", "data-digitos", "<code>", "data-fantasma", "esmaecido", "moldura"):
        assert termo in leia, termo

# ----------------------------------------------------------------------------- fase 4: acabamento e fidelidade
def test_fase4_bolinhas_so_em_quadros_com_mais_de_um_passo(html_montado):
    soup = _soup(html_montado)
    for sec in soup.select("section.quadro"):
        n = (len(sec.select(".pagina")) if sec.get("data-tipo") == "reserva" else int(sec.get("data-passos", "1"))) or 1
        canto = sec.select_one(".canto")
        assert canto is not None and canto.get("aria-hidden") == "true", sec["id"]
        assert canto.select_one(".id-quadro").get_text(strip=True) == sec["id"]
        bolinhas = canto.select(".passos-ind i")
        assert len(bolinhas) == (n if n > 1 else 0), f"{sec['id']}: {len(bolinhas)} bolinhas para {n} passos"
    js = _ler(ONLINE / "deck.js")
    assert "classList.toggle('atual'" in js and "classList.toggle('visto'" in js
    assert "passos: () => ({ quadro: estado.quadro, passo: estado.passo, passos: estado.passos })" in js


def test_fase4_sem_aviso_de_tecla_nos_modais_e_teclas_continuam():
    for nome in ("deck.js", "modelo_deck.html"):
        texto = _ler(ONLINE / nome)
        assert not re.search(r"Esc (?:fecha|volta)|\(Esc\)|Esc para", texto), nome
    js = _ler(ONLINE / "deck.js")
    assert "case 'Escape': case 'Backspace': voltar(); break;" in js
    assert ".fechar-dica" not in _ler(ONLINE / "deck.css")


def test_fase4_componentes_novos_no_css():
    css = _ler(ONLINE / "deck.css")
    for seletor in (".lista-marcas", '.lista-marcas > li[data-marca="nao"]', '.lista-marcas > li[data-marca="pendente"]',
                    ".lista-marcas.compacta", ".par-cartoes", ".cartao-titulo", ".numero.numero-longo", ".regua",
                    ".proporcao", ".legenda-fluxo", ".tabela-reserva", "button[data-ir]", ".abertura-reserva",
                    ".cargas", ".selo-longo", ".ressalva.selo .sep", ".retorno-reserva", ".no-entrada", ".liga-entrada",
                    ".barras.em-linha", ".etiquetas.em-linha", ".linha-condicao.linha-referencia", ".cabeca-fluxo"):
        assert seletor in css, seletor
    objetivo = re.search(r"\.objetivo \{[^}]*\}", css).group(0)
    assert "-webkit-line-clamp: 2" in objetivo and "max-width: 100%" in objetivo


def test_fase4_regua_proporcao_numero_longo_e_selo():
    r = m._posicionar_reguas('<div class="regua" data-min="0" data-max="100"><span class="regua-marca" data-valor="25">'
                             '</span><span class="regua-faixa" data-de="10" data-ate="60"></span></div>', "T")
    assert 'style="--pos:0.2500"' in r and 'style="--de:0.1000;--ate:0.6000"' in r
    with pytest.raises(m.ErroMontagem):
        m._posicionar_reguas('<div class="regua" data-min="0" data-max="10"><span class="regua-marca" data-valor="12">'
                             '</span></div>', "T")
    p = m._proporcoes('<div class="proporcao" data-total="247"><div class="segmento" data-valor="211">a</div>'
                      '<div class="segmento" data-valor="36">b</div></div>', "T")
    assert 'style="flex-grow:211"' in p and 'style="flex-grow:36"' in p
    with pytest.raises(m.ErroMontagem):
        m._proporcoes('<div class="proporcao" data-total="250"><div class="segmento" data-valor="211">a</div></div>', "T")
    n = m._numeros_longos('<p class="numero">0,846</p><p class="numero">36</p><p class="numero">61.696</p>')
    assert '<p class="numero numero-longo">0,846</p>' in n and '<p class="numero">36</p>' in n
    assert '<p class="numero numero-muito-longo">61.696</p>' in n
    s = m._selo_sem_quebra_antes_do_ponto('<p class="ressalva selo"><span class="rotulo-selo">Condições</span> '
                                          '<span class="cond">a</span> · <span class="cond">b</span></p>')
    assert '<span class="cond">a</span> <span class="sep" aria-hidden="true">·</span> <span class="cond">b</span>' in s
    assert "selo-longo" not in s
    longo = m._selo_sem_quebra_antes_do_ponto('<p class="ressalva selo"><span class="cond">' + "x" * 160 + "</span></p>")
    assert 'class="ressalva selo selo-longo"' in longo


def test_fase4_verificar_mede_sobreposicao_cabecalho_e_retorno():
    js = _ler(ONLINE / "deck.js")
    for trecho in ("reg('sobreposicao', descrever(a.el)", "reg('cabecalho'", "reg('sobreposicao', 'cabeçalho invade o corpo')", "reg('svg-linha'",
                   "tipo: 'retorno'", "reg('letra'", "reg('fora-do-palco'", "reg('glossario'", "reg('canto'",
                   "reg('svg-texto'"):
        assert trecho in js, trecho


def test_fase4_retorno_das_reservas_no_palco_e_no_estado():
    modelo = _ler(ONLINE / "modelo_deck.html")
    assert re.search(r'<button type="button" id="retorno-reserva" class="retorno-reserva" data-controle="voltar" hidden>'
                     r'← voltar a <span class="retorno-id"></span></button>', modelo)
    js = _ler(ONLINE / "deck.js")
    # campo acrescentado ao estado; os campos antigos continuam com o mesmo nome
    assert "retorno: retorno()" in js and "retorno: retorno," in js
    assert "quadro: estado.quadro, passo: estado.passo, passos: estado.passos," in js and "pilha: estado.pilha.map(" in js
    assert "q.dataset.tipo !== 'reserva' || !estado.pilha.length" in js
    assert "botaoRetorno.hidden = !ret || PREVIA" in js
    css = _ler(ONLINE / "deck.css")
    assert ".retorno-reserva[hidden] { display: none; }" in css
    assert ".retorno-reserva { display: none; }" in css[css.index("@media print"):]
    assert "retorno" in _ler(ONLINE / "LEIAME.md")


def _caixa(g: str):
    r = re.search(r'<rect class="(?:no|moldura-caixa)\b[^"]*" x="([\d.]+)" y="([\d.]+)" width="([\d.]+)" height="([\d.]+)"', g)
    x, y, w, h = map(float, r.groups())
    return x, y, x + w, y + h


def test_fase4_espinha_cinco_componentes_na_moldura_e_cdr_fora():
    svg = _ler(ONLINE / "espinha.svg")
    grupos = dict(re.findall(r'<g id="(\w+)" data-etapa="\1"[^>]*>(.*?)\n</g>\n(?=<g id|</svg>)', svg, flags=re.S))
    mx0, my0, mx1, my1 = _caixa(grupos["grey"])
    dentro = set()
    for etapa, g in grupos.items():
        if etapa == "grey":
            continue
        x0, y0, x1, y1 = _caixa(g)
        if x0 >= mx0 and y0 >= my0 and x1 <= mx1 and y1 <= my1:
            dentro.add(etapa)
        else:
            assert x1 <= mx0 or x0 >= mx1 or y1 <= my0 or y0 >= my1, f"{etapa} cruza a moldura"
    assert dentro == {"preserva", "prob", "fila", "parada", "decisao"}
    assert "cinco componentes" in grupos["grey"]
    assert 'class="no no-entrada"' in grupos["cdr"] and "liga-entrada" in grupos["cdr"]
    assert 'class="no faixa"' in grupos["equidade"]
    desc = re.search(r"<desc>(.*?)</desc>", svg, flags=re.S).group(1)
    for parte in ("cinco componentes", "preservação do corte", "probabilidade calibrada fora da amostra",
                  "ordenação da fila", "ponto de parada pela curva de esforço",
                  "decisão por expected loss com revisão assistida por LLM", "O CdR (objetivo 1) não é componente",
                  "A equidade (objetivo 5) é transversal"):
        assert parte in desc, parte
    chamada_decisao = " ".join(re.findall(r'<text class="chamada[^"]*"[^>]*>([^<]*)</text>', grupos["decisao"]))
    assert "não reduziu além da ordenação" in chamada_decisao and "só apoia" not in svg


def _caixa_texto(t: str) -> tuple[float, float, float, float]:
    """Caixa conservadora de um <text> da espinha: largura de 0,62 em por caractere (negrito), do alto das maiúsculas
    (0,95 em acima da linha de base) ao pé das descendentes (0,28 em abaixo)."""
    x, y = float(re.search(r' x="([\d.]+)"', t).group(1)), float(re.search(r' y="([\d.]+)"', t).group(1))
    fs = 24.0 if "chamada" in t else 22.0
    texto = re.sub(r"<[^>]+>", "", t)
    largura = 0.62 * fs * len(texto)
    ancora = "end" if "chamada-dir" in t else "middle"
    x0 = x - largura if ancora == "end" else x - largura / 2
    return x0, y - 0.95 * fs, x0 + largura, y + 0.28 * fs


def test_passada_final_chamadas_do_mapa_sem_tocar_moldura_fios_nem_uma_na_outra():
    """Revisão no Edge real: as chamadas do modo contraste (Q10, Q39) não tocam a borda da moldura, o fio do nó nem a outra
    chamada; cada uma fica sob o seu nó, com o fio terminando antes do texto."""
    svg = _ler(ONLINE / "espinha.svg")
    mx0, my0, mx1, my1 = _caixa(re.search(r'<g id="grey".*?</g>', svg, flags=re.S).group(0))
    blocos = {}
    for etapa in ("fila", "decisao"):
        g = re.search(rf'<g id="{etapa}" data-etapa="{etapa}".*?\n</g>\n', svg, flags=re.S).group(0)
        caixas = [_caixa_texto(t) for t in re.findall(r'<text class="chamada[^"]*"[^>]*>[^<]*</text>', g)]
        assert len(caixas) == 2, etapa
        x0, y0 = min(c[0] for c in caixas), min(c[1] for c in caixas)
        x1, y1 = max(c[2] for c in caixas), max(c[3] for c in caixas)
        blocos[etapa] = (x0, y0, x1, y1)
        # dentro da moldura, com respiro: 20 unidades da borda direita, 8 da inferior (caixa já folgada)
        assert x0 >= mx0 + 20 and x1 <= mx1 - 20 and y0 >= my0 + 8 and y1 <= my1 - 8, (etapa, (x0, y0, x1, y1), (mx0, my0, mx1, my1))
        # o fio desce do nó e termina antes do texto, na faixa horizontal da chamada
        fx, fy0, fy1 = map(float, re.search(r'<path class="fio-chamada" d="M([\d.]+) ([\d.]+)V([\d.]+)"', g).groups())
        no = _caixa(g)
        assert fy0 == no[3] and fy1 <= y0 - 3 and x0 <= fx <= x1, (etapa, fx, fy1, y0)
        # sob o próprio nó: o bloco cruza a coluna do nó
        assert x0 < no[2] and x1 > no[0], etapa
    a, b = blocos["fila"], blocos["decisao"]
    assert a[2] + 30 <= b[0], f"chamadas a menos de 30 unidades uma da outra: {a} {b}"
    # nenhuma chamada cruza a ligação do CdR nem a faixa da equidade
    ligacao = re.search(r'class="liga liga-entrada" d="M[\d.]+ [\d.]+V([\d.]+)H([\d.]+)', svg)
    assert a[0] > float(ligacao.group(2)) + 10
    faixa = _caixa(re.search(r'<g id="equidade".*?</g>\n</g>', svg, flags=re.S).group(0))
    assert faixa[1] >= my1 + 6


def test_fase4_varias_espinhas_no_mesmo_quadro(html_montado):
    sec = _secao(_soup(html_montado), "Q09")
    minis = sec.select("figure.mapa.miniatura svg.mini-mapa")
    assert len(minis) == 5
    for i, s in enumerate(minis, 1):
        assert s.get("aria-hidden") == "true" and not s.select("text") and s.get("data-modo") == "linha"
        assert s.select_one(f"#Q09-l{i}-cdr") is not None
    assert "<svg" not in m.listar_fragmentos("quadros", "Q")["Q09"], "Q09 usa <!-- ESPINHA -->, não cópias da espinha"


def test_fase4_densidade_ignora_so_indice_de_simbolo():
    sec = _soup('<section><p><i>F</i><sub>1</sub> 0,846; 10<sup>3</sup> e H<sub>7</sub></p></section>').section
    assert numeros_densidade(_limpa_para_densidade(sec).get_text(" ")) == {"0,846", "10", "3", "7"}


def test_fase4_fantasma_so_para_filhos_diretos_fora_de_svg():
    js = _ler(ONLINE / "deck.js")
    assert "let modo = dono ? (dono.dataset.fantasma === 'moldura' ? 'moldura' : 'esmaecido') : null;" in js
    assert "if (modo === 'moldura' && !(el instanceof SVGElement) && dono !== el && dono !== el.parentElement) modo = null;" in js

def test_passada_final_acompanhar_e_so_leitura():
    """A aba ?acompanhar=1 recarrega a cada 4 s: não abre o protocolo (não publica estado nem pulso e não recebe comandos)."""
    js = _ler(ONLINE / "deck.js")
    assert "const ACOMPANHAR = params.get('acompanhar') === '1' && !PREVIA;" in js
    assert "if (!PREVIA && !ACOMPANHAR) abrirCanal();" in js
    assert js.index("const ACOMPANHAR") < js.index("if (ACOMPANHAR) {")
    assert "?acompanhar=1" in _ler(ONLINE / "LEIAME.md") and "só leitura" in _ler(ONLINE / "LEIAME.md")

def test_fechar_e_alternar_aprofundamento_e_paineis():
    """Clique fora fecha sem fazer mais nada; o mesmo alvo, tecla ou comando alterna; o estado informa o que está aberto."""
    js = _ler(ONLINE / "deck.js")
    # clique fora do cartão ou do painel: fecha e para (não avança, não abre outro aprofundamento, não aciona controle)
    assert "if (caixa && !dentroDoPainel(caixa, alvo)) { ev.preventDefault(); ev.stopPropagation(); fecharSobreposicao(); return; }" in js
    assert "return !!alvo.closest('button, a, li, h2, h3, .dica, [data-etapa]');" in js  # índice e mapa: o fundo conta como fora
    assert "{ aprofundamento: cartao, glossario: painelGlossario, indice: painelIndice, mapa: painelMapa }[so.tipo]" in js
    # alternância por alvo, tecla e comando (todos passam por aprofundar, glossario, indice e mapa)
    assert "estado.sobreposicao.tipo === 'aprofundamento' && estado.sobreposicao.id === id) { fecharSobreposicao(); return; }" in js
    assert "if (so && so.tipo === 'glossario' && (!chave || so.id === chave)) { fecharSobreposicao(); return; }" in js
    assert "if (estado.sobreposicao && estado.sobreposicao.tipo === 'indice') { fecharSobreposicao(); return; }" in js
    assert "if (estado.sobreposicao && estado.sobreposicao.tipo === 'mapa') { fecharSobreposicao(); return; }" in js
    assert '"aprofundar": (d) => aprofundar(d.id)' in js and '"glossario": (d) => glossario(d.chave)' in js
    # campo novo no estado, sem renomear os antigos
    assert "aberto: aberto()" in js and "aberto: aberto };" in js
    assert "aprofundamento: so.tipo === 'aprofundamento' ? so.id : null," in js
    assert "sobreposicao: copiaSobreposicao(estado.sobreposicao)," in js and "retorno: retorno()," in js
    leia = _ler(ONLINE / "LEIAME.md")
    assert "Campo `aberto`" in leia and "**Fechar e alternar.**" in leia


# ----------------------------------------------------------------------------- variante pública (GitHub Pages)
_RE_NOME_PROPRIO = re.compile(
    r"(?<![\wÀ-ÿ])[A-ZÁÉÍÓÚÂÊÔÃÕÇ][\wÀ-ÿ]{2,}(?:\s+(?:de\s+|da\s+|do\s+)?[A-ZÁÉÍÓÚÂÊÔÃÕÇ][\wÀ-ÿ.]{1,})+")
_RE_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_RE_CAMINHO_LOCAL = re.compile(r"\b[A-Za-z]:[\\/]|/Users/|/home/|\\\\[\w.-]+\\")


@pytest.fixture(scope="module")
def html_publico() -> str:
    return m.montar(publico=True)


def _secoes(html_doc: str) -> dict[str, str]:
    """Cada <section id="Qnn|Rnn"> do documento, pelo id."""
    partes = re.split(r'(?=<section class="quadro" id="[QR]\d\d")', html_doc)
    return {re.match(r'<section class="quadro" id="([QR]\d\d)"', p).group(1): p
            for p in partes if p.startswith("<section")}


def _nomes_agradecidos(frag_q50: str) -> list[str]:
    """Nomes de pessoas do Q50 da defesa, lidos do fragmento (nada de nome escrito neste teste)."""
    texto = _texto(frag_q50.split('<div class="texto">', 1)[1].split('<div class="convite">', 1)[0])
    return [n.strip().rstrip(",.") for n in _RE_NOME_PROPRIO.findall(texto)]


def test_publico_nao_tem_nome_completo_nem_nomes_agradecidos_nem_contato(html_publico, fragmentos):
    autor = re.search(r'<p class="autor">(.*?)</p>', fragmentos["Q01"]).group(1)
    partes_autor = autor.split()
    assert len(partes_autor) >= 3
    assert autor not in html_publico
    # nome do meio e sobrenomes juntos (o sobrenome do meio sozinho existe em citação bibliográfica de terceiros)
    assert not re.search(rf"(?<![\wÀ-ÿ]){re.escape(partes_autor[1])}(?![\wÀ-ÿ])", html_publico)
    assert " ".join(partes_autor[2:]) not in html_publico
    assert "Marco Jardim" in html_publico
    assert re.search(r'<p class="autor">Marco Jardim</p>', _secoes(html_publico)["Q01"])
    assert '<p class="orientacao">' not in _secoes(html_publico)["Q01"]   # capa pública: só "Marco Jardim" (2026-12-14)
    nomes = _nomes_agradecidos(fragmentos["Q50"])
    assert len(nomes) >= 5, nomes                     # a leitura do fragmento da defesa tem de achar as pessoas
    for nome in nomes:                                # inclusive a orientadora: nenhum nome de pessoa além do autor
        assert nome not in html_publico, "nome do Q50 da defesa no deck público"
        assert not re.search(rf"(?<![\wÀ-ÿ]){re.escape(nome.split()[0])}(?![\wÀ-ÿ])", html_publico), \
            "primeiro nome do Q50 da defesa no deck público"
    assert not _RE_EMAIL.findall(html_publico)
    assert not _RE_CAMINHO_LOCAL.findall(html_publico)


def test_publico_sem_orientadora_nem_numeros_do_caae(html_publico, fragmentos):
    """Requisito da autora (2026-12-14): nada identificável além de "Marco Jardim". O nome da orientadora e os números do
    CAAE são lidos dos fragmentos da defesa (nada de nome nem de número escrito neste teste)."""
    orientadora = re.search(r'<p class="orientacao">Orientadora: (.*?)</p>', fragmentos["Q01"]).group(1).split()
    assert len(orientadora) == 3
    for parte in orientadora[:2]:                     # prenome e sobrenome do meio: nenhuma ocorrência
        assert not re.search(rf"(?<![\wÀ-ÿ]){re.escape(parte)}(?![\wÀ-ÿ])", html_publico), "nome da orientadora"
    ultimo = orientadora[-1]                          # o último sobrenome só em citação bibliográfica (autor et al., ano)
    for oc in re.finditer(rf"(?<![\wÀ-ÿ]){re.escape(ultimo)}(?![\wÀ-ÿ])", html_publico):
        assert re.match(rf"{re.escape(ultimo)} et al\.,? \(?\d{{4}}", html_publico[oc.start():]), \
            html_publico[max(0, oc.start() - 60):oc.end() + 30]
    rx_caae = re.compile(r"\b\d{8}\.\d\.\d{4}\.\d{4}\b")
    numeros = rx_caae.findall(_ler(ONLINE / "reservas" / "R02.html"))
    assert len(numeros) == 2                          # a reserva da defesa mantém os dois números
    assert not rx_caae.findall(html_publico)
    for n in numeros:
        assert n.split(".")[0] not in html_publico
    r02 = _texto(_secoes(html_publico)["R02"])
    assert "Comitê de Ética em Pesquisa do IESC-UFRJ e da Secretaria Municipal de Saúde do Rio de Janeiro" in r02


def test_publico_so_difere_da_defesa_em_q01_q50_e_r02(html_publico, html_montado):
    pub, defesa = _secoes(html_publico), _secoes(html_montado)
    assert list(pub) == list(defesa)                  # mesmos ids de quadro (Q01 a Q50) e de reserva (R01 a R26)
    assert len(pub) == 76
    assert {q for q in pub if pub[q] != defesa[q]} == {"Q01", "Q50", "R02"}
    ids_pub = re.findall(r'\bid="([^"]+)"', html_publico)
    assert ids_pub == re.findall(r'\bid="([^"]+)"', html_montado)
    for chave in ("aprofundamento", "data-passos", "data-passo="):    # passos e aprofundamentos iguais
        assert html_publico.count(chave) == html_montado.count(chave), chave
    assert re.findall(r'data-id="(Q\d\d\.[^"]+)"', html_publico) == re.findall(r'data-id="(Q\d\d\.[^"]+)"', html_montado)
    assert re.findall(r"<title>.*?</title>", html_publico) == re.findall(r"<title>.*?</title>", html_montado)
    for qid in ("Q01", "Q50", "R02"):                 # a variante conserva a estrutura do quadro
        a, b = _attrs(_secoes(html_publico)[qid]), _attrs(_secoes(html_montado)[qid])
        assert a == b


def test_publico_q50_cita_so_instituicoes(html_publico):
    q50 = _texto(_secoes(html_publico)["Q50"])
    for instituicao in ("LinkDataPop", "IESC/UFRJ", "IMS/UERJ", "CAPES", "banca", "Convite à discussão"):
        assert instituicao in q50, instituicao
    assert "—" not in q50 and "–" not in q50


def test_publico_variantes_so_de_q01_q50_e_r02_e_defesa_inalterada(html_montado, fragmentos):
    pasta = ONLINE / "quadros" / m.PASTA_PUBLICO
    assert sorted(p.stem for p in pasta.glob("*.html")) == ["Q01", "Q50"]
    assert sorted(p.stem for p in (ONLINE / "reservas" / m.PASTA_PUBLICO).glob("*.html")) == ["R02"]
    assert m.listar_fragmentos("quadros", "Q") == fragmentos            # sem --publico, a defesa não vê a variante
    assert m.listar_fragmentos("reservas", "R") == {f.stem: m.ler(f) for f in sorted((ONLINE / "reservas").glob("R[0-9][0-9].html"))}
    assert m.montar() == html_montado
    assert SAIDA.read_bytes().decode("utf-8") == html_montado, "defesa_online.html difere da montagem"
    assert "Marco Jardim" not in html_montado


def test_publico_exige_saida_diferente_da_defesa(capsys):
    assert m.main(["--publico"]) == 2
    assert "--publico exige --saida" in capsys.readouterr().err


def test_publico_cli_escreve_o_arquivo_pedido(tmp_path, html_publico):
    destino = tmp_path / "index.html"
    assert m.main(["--publico", "--saida", str(destino)]) == 0
    assert destino.read_bytes().decode("utf-8") == html_publico
    assert m.main(["--publico", "--verificar", "--saida", str(destino)]) == 0

# ----------------------------------------------------------------------------- duplo clique (navegador)
def _estado_palco(pg) -> dict:
    return pg.evaluate("""() => { const s = DefesaDeck.snapshot(); return {q: s.quadro, p: s.passo, aberto: DefesaDeck.aberto(),
        cartao: !document.getElementById('cartao').hidden, botao: !document.getElementById('retorno-reserva').hidden}; }""")


@pytest.mark.parametrize("canal", ["chrome", "msedge"])
def test_duplo_clique_nao_abre_e_fecha_na_hora(canal):
    """Um clique de ponteiro menos de 350 ms depois de um clique que abriu, fechou ou alternou uma sobreposição, ou que
    acionou o retorno, é ignorado; dois cliques separados por mais de 350 ms continuam alternando."""
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as p:
        try:
            nav = p.chromium.launch(channel=canal)
        except Exception as e:  # canal ausente nesta máquina
            pytest.skip(f"{canal} indisponível: {e}")
        try:
            ctx = nav.new_context(viewport={"width": 1280, "height": 720})
            pg = ctx.new_page()
            erros: list[str] = []
            pg.on("pageerror", lambda e: erros.append(str(e)))
            pg.goto(SAIDA.as_uri() + "#Q27/2")
            pg.wait_for_timeout(500)
            pg.mouse.move(640, 400)
            o3, chip = "#Q27 .barra[data-fila='O3']", "#Q27 [data-cond='post-hoc']"
            aberto_o3 = {"aprofundamento": "Q27.o3", "painel": None, "termo": None}
            # 1. duplo clique no alvo: abre e continua aberto
            pg.dblclick(o3)
            pg.wait_for_timeout(200)
            s = _estado_palco(pg)
            assert s["aberto"] == aberto_o3 and s["cartao"] and (s["q"], s["p"]) == ("Q27", 2), s
            # 2. depois de 500 ms, um clique no mesmo alvo fecha (a alternância continua)
            pg.wait_for_timeout(500)
            pg.click(o3)
            pg.wait_for_timeout(200)
            s = _estado_palco(pg)
            assert s["aberto"] is None and not s["cartao"] and (s["q"], s["p"]) == ("Q27", 2), s
            # 3. clique fora fecha; duplo clique fora (sobre outro alvo) fecha e não abre o outro
            pg.wait_for_timeout(500)
            pg.click(o3)
            pg.wait_for_timeout(500)
            pg.click("#Q27 .titulo")
            pg.wait_for_timeout(200)
            s = _estado_palco(pg)
            assert s["aberto"] is None and (s["q"], s["p"]) == ("Q27", 2), s
            pg.wait_for_timeout(500)
            pg.click(o3)
            pg.wait_for_timeout(500)
            pg.dblclick(chip)
            pg.wait_for_timeout(200)
            s = _estado_palco(pg)
            assert s["aberto"] is None and not s["cartao"] and (s["q"], s["p"]) == ("Q27", 2), s
            # 4. R08 aberta por "abrir o detalhe": duplo clique no retorno volta a Q27/2 com o cartão reaberto e aberto
            pg.wait_for_timeout(500)
            pg.click(o3)
            pg.wait_for_timeout(500)
            pg.click("#cartao .abrir-detalhe")
            pg.wait_for_timeout(500)
            s = _estado_palco(pg)
            assert s["q"] == "R08" and s["botao"], s
            pg.dblclick("#retorno-reserva")
            pg.wait_for_timeout(250)
            s = _estado_palco(pg)
            assert (s["q"], s["p"]) == ("Q27", 2) and s["aberto"] == aberto_o3 and s["cartao"], s
            # 5. nenhum erro de página
            assert not erros, erros
            ctx.close()
        finally:
            nav.close()


def test_duplo_clique_filtro_no_codigo():
    js = _ler(ONLINE / "deck.js")
    assert "const DUPLO_CLIQUE_MS = 350;" in js
    assert "if (ev.timeStamp - marcaClique < DUPLO_CLIQUE_MS) { ev.preventDefault(); ev.stopImmediatePropagation(); ev.stopPropagation(); return; }" in js
    assert "}, true);" in js  # o filtro roda na captura, antes de qualquer outro ouvinte de clique
    assert "alvo.closest('#retorno-reserva'))) marcaClique = ev.timeStamp;" in js
    assert "Duplo clique:" in _ler(ONLINE / "LEIAME.md")
