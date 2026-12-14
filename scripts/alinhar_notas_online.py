"""Alinha as notas do console (online/notas/*.yaml) aos fragmentos reais do deck online.

Uso único (idempotente): reescreve I.yaml, II.yaml, III.yaml, IV.yaml e reservas.yaml com
  - título de cada quadro igual ao `<h2 class="titulo">` do fragmento;
  - aprofundamentos iguais aos `<template class="aprofundamento">` do fragmento (ids, reserva aberta, rótulo da
    nota quando o id já existia, rótulo do cartão quando é novo); ids das notas sem template viram `atalhos_console`
    (se abrem reserva) ou saem;
  - `apontar` só com ids que existem como template; tópicos de fala distribuídos pelos passos do fragmento
    (`SPLIT`, abaixo); lembretes e `apontar` acompanham o passo do primeiro tópico do passo original;
  - reservas: `paginas` de ordem.yaml, `numero_falado` e `nao_ler`, `abrir_de` recalculado pelas reservas ligadas.
O que muda é listado em stdout; `scripts/conferir_notas_online.py` confirma que não restam diferenças.
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import conferir_notas_online as c  # noqa: E402

NOTAS = c.NOTAS
BLOCOS = ("I", "II", "III", "IV")

# Distribuição dos tópicos (índices da lista achatada de tópicos das notas, ou texto novo) pelos passos do fragmento.
SPLIT: dict[str, list[list]] = {
    "Q06": [[0, 2], [1, 3, 4, 7], [5, 6, 8]],
    "Q14": [[0], [1, 2], [3, 4, 5, 6]],
    "Q16": [["a medida é o número de revisões para recuperar 9, 23 ou 36 pares verdadeiros", 6], [0, 1, 2], [3, 4, 5]],
    "Q18": [[0], [1], [2], [3, "frente à referência operacional: corte mais revisão de origem, por revisora única; o viés de verificação tem direção dominante e magnitude não identificáveis", 4]],
    "Q20": [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9], [10]],
    "Q22": [[0, 1, 2], [3, 4, 5, "o selo repete: estimativas internas otimistas, que não fundamentam adoção"]],
    "Q23": [[0, 1, 2], [3, 4], [5, 6, 7, 8]],
    "Q24": [[0], [1, 2, 3]],
    "Q25": [[0, 1, 2, 3, 4], [6, "os valores são da faixa intermediária da nota final, não das filas O3 e O2"], [5, 7]],
    "Q28": [[0, 1, 2, 3, 4, 5, 6], [7, 8], [9, 10, 11], [12, 13, 14]],
    "Q29": [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9, 10, 11]],
    "Q31": [[0, 1, 2], [3, 4, 5, 6, 7], [8]],
    "Q32": [[0], [1, 2, 3], [4, 5, 6]],
    "Q33": [[0], ["o ASR, com LLM abaixo do corte, recupera 23 pares verdadeiros"], ["a O3, sem LLM, recupera 22"], [2], [3, 4, 5]],
    "Q34": [[0, "O2, a ordenação pela nota final do CdR, recupera 9 pares verdadeiros com 11 revisões"], ["o ASR recupera os mesmos 9 pares com 17 revisões"], [3, 4]],
    "Q35": [[0, 1], [2, 3], [4]],
    "Q36": [[3, 4, 5, 0], [6, 7, 8], [1, 2]],
    "Q38": [[0, 3, "no passo 6, a sensibilidade automática do ASR na vigilância é de 95,0%"], ["no passo 9, é de 96,1%"], [1], [4, 5, 6], [7, 8, 9, 10, 11]],
    "Q40": [["a ordem da fila altera o número de revisões", 0, 1, "nenhuma das duas superou O3 com IC", 2], [3], [4], [5, 6, 7]],
    "Q41": [[0, 1], [2, 3], [4], [5, 6, 7], [8, 9]],
    "Q42": [[0, 1, 2, 3], [4], [5], [6, 7, 8]],
    "Q43": [[0, 1, 2, "o ganho pontual de O3 na vigilância não se manteve com Random Forest"], [3, 4, "a sensibilidade humana real não foi medida", 5]],
    "Q45": [[0, 1, 2, 3], [4], [5, 6], [7, 8, 9, 10]],
    "Q46": [[0, 1, 2, 3], [4, 5, 6]],
    "Q47": [[0, 1], [2, 3], [4, 5, 6, 7, "concordância medida e registro dos falsos positivos humanos"]],
    "Q48": [[0, 1, 2], [3, 4], [7, 8, 9], ["agregados e arquivos por par, sem *labels*: públicos; *benchmark* e *labels*: Zenodo, acesso restrito"], [5, 6]],
    "Q49": [[0, 1, 2, 3], [4, 5], [6, 7, 8, 9, 10]],
}

SEM_ATALHO = {"Q29"}   # os cartões novos por coluna já abrem a R20

# `apontar` inexistentes no deck: troca por um id que existe (ou sai, se None)
APONTAR = {"Q24.eixo-escore": "Q24.grey", "Q24.eixo-nota-final": "Q24.faixa", "Q49.cartao-pacote": "Q49.pacote",
           "Q26.fila": None, "Q26.parada": None, "Q27.eixo-x": None}

# numero_falado e nao_ler das reservas (cada número vem da resposta da própria reserva)
RES_NUMEROS: dict[str, tuple[list[str], list[str]]] = {
    "R01": (["36 entre os 2.522 de maior escore"], ["margem de 25% e percentil 97,5: só se perguntarem"]),
    "R02": ([], ["SHA-256 do pair_id: só se perguntarem"]),
    "R03": (["61.485 potenciais pares abaixo do corte"], ["2.522 e 21.620: faixas desenhadas na reserva"]),
    "R04": ([], ["PAR = 0 reúne rejeitados e não examinados: detalhe da reserva"]),
    "R05": (["96 revisões: 32 horas, em cenário de 20 minutos por par"], ["anos de 2019 a 2022"]),
    "R06": (["0,924 contra 0,913"], ["desvios de 0,030 e 0,029 e validação cruzada 5 × 5"]),
    "R07": (["seis variantes, sem correção"], ["F1 a F4 e duas filas por amostragem de Thompson"]),
    "R08": (["2.000 réplicas"], ["971 das 2.000 réplicas com menos de 36 pares verdadeiros"]),
    "R09": (["quatro ações"], ["guardas: nota final abaixo de 5 e de 9 ou mais com probabilidade de pelo menos 0,9"]),
    "R10": (["VPP de 16,0% a 19,0%"], ["dez dos 21 falsos positivos em região sem revisão documentada"]),
    "R11": (["13 contra 6 com 22 revisões"], ["74 pares descartados, nove deles verdadeiros (12,2%)"]),
    "R12": (["15 dos 40 no passo 11"], ["95,0% e 94,5% nos passos 6 e 9", "87,0% e 88,7% globais; 42,5% e 47,5% no passo 11"]),
    "R13": ([], ["Lucena (2013): peso e divergências de critério; os números ficam na tela"]),
    "R14": (["67 contra 43 vínculos detectados"], ["teste de 18.509 potenciais pares e 74 pares verdadeiros", "27 só do Random Forest com SMOTE; 25 já aceitos pelo corte"]),
    "R15": (["16 dos 36 (44,4%)"], ["717 potenciais pares; 2 de 470 não pares", "IC de 95% de 29,5% a 60,4%"]),
    "R16": (["2 a 6 pares a mais, em uma realização"], ["IC excluiu zero em 4 das 48 combinações"]),
    "R17": (["dentro do ruído de um a três pares"], ["−7,1 a −1,6 pares entre 96 e 400 revisões; +1,2 e +2,8 com 50 e 800", "−3,5 a +5,7 pares do desempate pelo LLM"]),
    "R18": (["44,4% de falso negativo"], ["o VPP projetado não altera os 16,0%"]),
    "R19": (["versão 0.6.1 no PyPI; 0.7.0 experimental"], ["publicada em 14 de novembro de 2026; difere da 0.6.0 só na documentação"]),
    "R20": (["com 96 revisões: O1 19, O3 22, F4 18, F3 25"], ["para os 36: 2.521 (O1), 23.443 (O3), 1.387 (F4) e 1.777 (F3) revisões"]),
    "R21": (["87,0% do ASR"], ["78,5% na v3.1 e 58,3% na v3", "61.696 potenciais pares; 211 já aceitos pelo corte"]),
    "R22": (["13,0 e 18,5 contra 22 sem subamostragem"], ["21,0 e 22,5 nas razões 1:20 e 1:50"]),
    "R23": ([], ["os valores por meta (9, 23 e 36) ficam na tela"]),
    "R24": (["38,5% para a família do nome"], ["14,2% para a do nascimento"]),
    "R25": (["F₁ de 0,910 no limiar de 0,5"], ["0,908 e 0,870 no limiar de 0,5", "0,9564, 0,9726 e 0,9667 pela AUC-PR"]),
    "R26": ([], ["Sariyar e Borg (2010): a tese não reivindica a ordenação por escore"]),
}


def _cab(p: Path) -> list[str]:
    linhas = []
    for ln in p.read_text(encoding="utf-8").replace("\r\n", "\n").split("\n"):
        if ln.startswith("#"):
            linhas.append(ln)
        else:
            break
    return linhas


def _dump(p: Path, cab: list[str], dados: dict) -> None:
    corpo = yaml.safe_dump(dados, allow_unicode=True, sort_keys=False, width=100000, default_flow_style=False)
    p.write_bytes(("\n".join(cab) + "\n" + corpo).encode("utf-8"))


def _tpl_h3(qid: str) -> dict[str, str]:
    import re

    h = (c.ONLINE / "quadros" / f"{qid}.html").read_text(encoding="utf-8")
    return {re.search(r'data-id="([^"]+)"', t).group(1): c._sem_tags(h3) for t, h3 in re.findall(r'<template class="aprofundamento"([^>]*)>\s*<h3>(.*?)</h3>', h, flags=re.S)}


def migrar_quadro(qid: str, q: dict, log: list[str]) -> None:
    f = c.fragmento_quadro(qid)
    h3 = _tpl_h3(qid)
    if c._norm(q["titulo"]) != c._norm(f["titulo"]):
        log.append(f"{qid}: título")
    q["titulo"] = f["titulo"]
    # aprofundamentos
    antigos = {a["id"]: a for a in q.get("aprofundamentos", [])}
    novos = []
    for k, t in enumerate(f["templates"], 1):
        a = antigos.get(t["id"], {})
        item = {"id": t["id"], "rotulo": a.get("rotulo") or h3.get(t["id"], t["id"]), "tecla": k}
        if t["reserva"]:
            item["reserva"] = t["reserva"]
        novos.append(item)
    ids_t = {t["id"] for t in f["templates"]}
    atalhos = list(q.get("atalhos_console", []) or [])
    for i, a in antigos.items():
        if i not in ids_t:
            if qid not in SEM_ATALHO and a.get("reserva") and not any(x.get("rotulo") == a["rotulo"] for x in atalhos):
                atalhos.append({"rotulo": a["rotulo"], "reserva": a["reserva"]})
                log.append(f"{qid}: {i} sem template -> atalho do console")
            else:
                log.append(f"{qid}: {i} sem template -> removido")
    q["aprofundamentos"] = novos
    if atalhos:
        q["atalhos_console"] = atalhos
    elif "atalhos_console" in q:
        del q["atalhos_console"]
    reservas = list(q.get("reservas", []))
    for t in f["templates"]:
        if t["reserva"] and t["reserva"] not in reservas:
            reservas.append(t["reserva"])
            log.append(f"{qid}: reserva {t['reserva']} acrescentada")
    q["reservas"] = reservas
    # passos
    passos = q["passos"]
    if qid in SPLIT:
        grupos = SPLIT[qid]
        if len(grupos) != f["passos"]:
            raise SystemExit(f"{qid}: SPLIT com {len(grupos)} grupos, deck com {f['passos']}")
        achatados: list[str] = []
        origem: list[int] = []
        for k, p in enumerate(passos):
            for t in p["topicos"]:
                achatados.append(t)
                origem.append(k)
        novo_passo_de_origem: dict[int, int] = {}
        novos_passos: list[dict] = []
        for n, g in enumerate(grupos):
            tops = []
            for item in g:
                if isinstance(item, int):
                    tops.append(achatados[item])
                    novo_passo_de_origem.setdefault(origem[item], n)
                else:
                    tops.append(item)
            novos_passos.append({"topicos": tops})
        # lembretes e apontar: acompanham o passo para onde foi o primeiro tópico do passo original
        for k, p in enumerate(passos):
            n = novo_passo_de_origem.get(k, 0)
            for campo in ("lembretes", "apontar"):
                for v in p.get(campo, []) or []:
                    novos_passos[n].setdefault(campo, []).append(v)
        passos = novos_passos
        usados = {i for g in grupos for i in g if isinstance(i, int)}
        perdidos = [achatados[i] for i in range(len(achatados)) if i not in usados]
        if perdidos:
            log.append(f"{qid}: {len(perdidos)} tópico(s) substituído(s) por texto novo: {perdidos}")
    elif len(passos) != f["passos"]:
        raise SystemExit(f"{qid}: sem SPLIT e com {len(passos)} passos nas notas contra {f['passos']} no deck")
    for p in passos:
        if "apontar" in p:
            ap = []
            for a in p["apontar"]:
                a2 = APONTAR.get(a, a)
                if a2 and a2 in ids_t and a2 not in ap:
                    ap.append(a2)
                elif a2 and a2 not in ids_t:
                    log.append(f"{qid}: apontar {a} removido")
            if ap:
                p["apontar"] = ap
            else:
                del p["apontar"]
    q["passos"] = passos


def main() -> int:
    d = c.carregar()
    log: list[str] = []
    for b in BLOCOS:
        p = NOTAS / f"{b}.yaml"
        dados = yaml.safe_load(p.read_text(encoding="utf-8").replace("\r\n", "\n"))
        for qid, q in dados["quadros"].items():
            migrar_quadro(qid, q, log)
        _dump(p, _cab(p), dados)
        d["quadros"].update(dados["quadros"])
    p = NOTAS / "reservas.yaml"
    dados = yaml.safe_load(p.read_text(encoding="utf-8").replace("\r\n", "\n"))
    for rid, r in dados["reservas"].items():
        po = d["ordem"]["reservas"][rid]["paginas"]
        if r.get("paginas") != po:
            log.append(f"{rid}: paginas {r.get('paginas')} -> {po}")
        r.pop("paginas", None)   # as páginas vêm de ordem.yaml na montagem
        fal, nl = RES_NUMEROS[rid]
        r["numero_falado"] = fal
        r["nao_ler"] = nl
        r["abrir_de"] = [qid for qid, q in d["quadros"].items() if rid in q.get("reservas", [])] or r.get("abrir_de", [])
    _dump(p, _cab(p), dados)
    print("\n".join(log))
    print(f"{len(log)} alterações registradas")
    return 0


if __name__ == "__main__":
    sys.exit(main())
