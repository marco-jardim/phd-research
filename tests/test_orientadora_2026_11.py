"""Contratos das mudanças pedidas pela orientadora (PDF anotado de 28/11/2026; decisões do autor de 30/11/2026).

Cada teste fixa uma regra do ciclo: vocabulário de "coorte", expansão de ASR, referências do OpenRecLink, folha de
aprovação, Seções 1.1, 1.4 e 2.3, fórmula do F1, autoria do protótipo do CdR e frases novas do Resumo e do Abstract.
Só lê `text/latex/**`; não depende de dados locais.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LATEX = ROOT / "text/latex"

EXPANSAO_ASR = "arranjo sequencial recalibrado (ASR)"
ARQUIVOS_FORA_ASR = {"tese.tex", "siglas.tex", "glossario.tex", "tese_rev_diff.tex"}


def ler(nome: str) -> str:
    return (LATEX / nome).read_text(encoding="utf-8")


def normalizar(texto: str) -> str:
    """Junta quebras de linha do fonte em espaço simples."""
    return re.sub(r"\s+", " ", texto)


def tex_do_projeto():
    for caminho in sorted(LATEX.rglob("*.tex")):
        if caminho.name == "tese_rev_diff.tex":
            continue
        yield caminho


def sem_path(texto: str) -> str:
    """Remove o conteúdo de `\\path{...}` (nomes de artefato como `probe_haiku_sonnet_coorte.csv`)."""
    return re.sub(r"\\path\{[^}]*\}", r"\\path{}", texto)


def test_coorte_so_para_pessoas_acompanhadas():
    permitidas = ("coorte de 114 milhões de brasileiros", "coortes de notificados")
    achados = []
    for caminho in tex_do_projeto():
        texto = normalizar(sem_path(caminho.read_text(encoding="utf-8")))
        for frase in permitidas:
            texto = texto.replace(frase, "")
        for m in re.finditer(r"coorte|cohort", texto, flags=re.IGNORECASE):
            achados.append(f"{caminho.relative_to(LATEX)}: ...{texto[max(0, m.start() - 40):m.end() + 40]}...")
    assert not achados, (
        "'coorte' só vale para pessoas acompanhadas (coorte de 114 milhões de brasileiros; coortes de notificados). "
        "A base da tese é a 'base de potenciais pares', a de validação é a 'nova base de pares' e os envios aos "
        "revisores LLM são 'lotes'. Ocorrências: " + " | ".join(achados)
    )
    assert "coorte de 114 milhões de brasileiros" in normalizar(ler("capitulo2.tex"))
    assert "coorte de 114 milhões de brasileiros" in normalizar(ler("apendice_busca.tex"))
    assert "coortes de notificados" in normalizar(ler("capitulo2.tex"))


def texto_para_asr(texto: str) -> str:
    texto = re.sub(r"(?<!\\)%.*", "", texto)
    texto = re.sub(r"\\(?:label|ref|autoref|pageref)\{[^}]*\}", "", texto)
    return normalizar(texto)


def test_primeira_ocorrencia_de_asr_vem_expandida():
    verificados = []
    for caminho in tex_do_projeto():
        if caminho.name in ARQUIVOS_FORA_ASR or "tables" in caminho.relative_to(LATEX).parts:
            continue
        texto = texto_para_asr(caminho.read_text(encoding="utf-8"))
        m = re.search(r"\bASR\b", texto)
        if not m:
            continue
        verificados.append(caminho.name)
        antes = texto[max(0, m.start() - len("arranjo sequencial recalibrado (")):m.end() + 1]
        assert antes == EXPANSAO_ASR, (
            f"{caminho.name}: a primeira ocorrência de ASR tem de ser '{EXPANSAO_ASR}'; encontrado: ...{antes}..."
        )
    assert len(verificados) >= 8, verificados


def test_siglas_e_glossario_de_asr_e_rrf():
    siglas = ler("siglas.tex")
    assert re.search(r"^ASR\s+&\s+Arranjo sequencial recalibrado", siglas, flags=re.MULTILINE)
    assert re.search(r"^RRF\s+&\s+\\textit\{Reciprocal Rank Fusion\}", siglas, flags=re.MULTILINE)
    assert r"\item[ASR (arranjo sequencial recalibrado)]" in ler("glossario.tex")


def test_referencias_do_openreclink():
    bib = ler("referencias.bib")
    entrada_2015 = bib[bib.index("@article{Camargo2015openreclink,"):]
    entrada_2015 = entrada_2015[:entrada_2015.index("\n}")]
    assert "10.1590/0102-311X00041214" in entrada_2015
    entrada_2000 = bib[bib.index("@article{Camargo2000reclink,"):]
    entrada_2000 = entrada_2000[:entrada_2000.index("\n}")]
    titulo = re.search(r"title\s*=\s*\{(.*)\},", entrada_2000).group(1)
    assert titulo.endswith("probabilistic record linkage")
    apresentacao = r"OpenRecLink \cite{Camargo2015openreclink}, sucessor do RecLink \cite{Camargo2000reclink}"
    for nome in ("capitulo1.tex", "capitulo2.tex"):
        assert apresentacao in normalizar(ler(nome)), f"{nome}: frase de apresentação do OpenRecLink sem a citação"


def test_folha_de_aprovacao():
    texto = ler("tese.tex")
    assert re.search(r"Kenneth Rochel de Camargo Jr\.\\\\\s*IMS/UERJ", texto)
    assert re.search(r"Valéria Menezes Bastos\\\\\s*IC/UFRJ", texto)
    assert re.search(r"Rômulo Cristóvão de Souza\\\\\s*Faculdade de Ciências Médicas/UERJ", texto)
    assert "Myrian" not in texto


def test_secao_1_1_identifica_mesmo_individuo_e_blocagem_em_multiplos_passos():
    texto = normalizar(ler("capitulo1.tex"))
    assert "sexo usado sobretudo" not in texto
    assert "mesmo indivíduo em bases de dados distintas" in texto
    assert "múltiplos passos" in texto
    assert r"blocagem (\textit{blocking})" in texto


def test_secao_1_4_capitulos_de_estudo_trazem_metodo_resultados_e_discussao():
    assert "método, resultados e discussão próprios" in normalizar(ler("capitulo1.tex"))


def test_secao_2_3_paragrafos_e_agrupamento_por_faixa_de_escore():
    texto = ler("capitulo2.tex")
    paragrafos = re.split(r"\n\s*\n", texto)
    com_svm = [i for i, p in enumerate(paragrafos) if "Máquina de Vetores de Suporte" in p]
    com_mlp = [i for i, p in enumerate(paragrafos) if "Perceptron Multicamadas" in p]
    assert com_svm and com_mlp and set(com_svm).isdisjoint(com_mlp)
    assert "agrupados por (c)" not in normalizar(texto)
    assert "agrupados pela faixa de escore tratada, em quatro grupos" in normalizar(texto)


def test_f1_traz_a_formula():
    texto = ler("capitulo_dados.tex")
    item = next(linha for linha in texto.splitlines() if r"\item \textbf{F$_1$}" in linha)
    assert r"média harmônica entre VPP e sensibilidade, $F_1 = 2 \cdot \mathrm{VPP} \cdot \mathrm{sensibilidade}" in item
    assert r"/ (\mathrm{VPP} + \mathrm{sensibilidade})$" in item


def test_prototipo_do_cdr_cita_pecanha_e_paiva():
    texto = normalizar(ler("estudo1_comparador.tex"))
    assert r"Peçanha \citeyearpar{Pecanha2015comparador} e Paiva \citeyearpar{Paiva2025comparador}" in texto


def paragrafos_do_resumo_e_do_abstract():
    texto = ler("tese.tex")
    saida = []
    for inicio in ("A tuberculose segue como causa importante", "Tuberculosis remains an important cause"):
        b = texto.index(inicio)
        saida.append(texto[b:texto.index(r"\vspace{15pt}", b)].strip())
    return saida


def test_resumo_e_abstract_com_as_frases_do_ciclo():
    resumo, abstract = (normalizar(t) for t in paragrafos_do_resumo_e_do_abstract())
    assert "em que uma estratégia é a probabilística" in resumo
    assert "a validar em nova base de pares" in resumo
    assert "of which the probabilistic approach is one strategy" in abstract
    assert "to be validated on a new set of record pairs" in abstract
    # Frase do Comparador de Registros no parágrafo de método (o que traz a definição da referência operacional).
    paragrafo_resumo = next(
        p for p in paragrafos_do_resumo_e_do_abstract()[0].split("\n\n") if "têm PAR~=~2 na referência operacional" in p
    )
    assert "o Comparador de Registros (CdR) gerou subescores" in normalizar(paragrafo_resumo)
    paragrafo_abstract = next(
        p for p in paragrafos_do_resumo_e_do_abstract()[1].split("\n\n") if "have PAR~=~2 in the operational reference" in p
    )
    assert "the Record Comparator (CdR) generated de-identified similarity subscores" in normalizar(paragrafo_abstract)
