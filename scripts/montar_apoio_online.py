"""Monta o console de apoio da autora para a defesa online (text/slides/defesa_online_apoio.html).

Entradas: online/modelo_apoio.html, apoio.css, protocolo.js, apoio.js, ordem.yaml e as notas
(online/notas/*.yaml, juntadas em JSON embutido). Também lê, só para saber quais quadros já existem no deck e
quantos passos têm, text/slides/defesa_online.html (o console funciona sem ele).

    python scripts/montar_apoio_online.py              # escreve text/slides/defesa_online_apoio.html
    python scripts/montar_apoio_online.py --verificar  # compara a montagem com o arquivo em disco (sai com 1 se diferir)

A montagem é determinística (UTF-8 sem BOM, LF). O console fica local (decisão D8): não é versionado.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from pathlib import Path

import yaml

try:  # importado como pacote (pytest) ou executado direto (python scripts/...)
    from scripts import montar_deck_online as m
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import montar_deck_online as m  # type: ignore[no-redef]

ROOT = m.ROOT
ONLINE = m.ONLINE
NOTAS = ONLINE / "notas"
DECK = m.SAIDA
SAIDA = ROOT / "text/slides/defesa_online_apoio.html"
DECK_URL = "defesa_online.html"
ARQUIVOS_BLOCOS = ("I", "II", "III", "IV")
SUFIXOS_NOME = {"Jr.", "Júnior", "Filho", "Neto", "Sobrinho"}


class ErroApoio(m.ErroMontagem):
    pass


def _yaml(caminho: Path) -> dict:
    return yaml.safe_load(m.ler(caminho)) or {}


def carregar_notas() -> dict:
    """Junta os YAML de notas num único dicionário (a mesma forma que o console embute)."""
    faltam = [n for n in ("banca", "perguntas", "reservas", "gerais", *ARQUIVOS_BLOCOS) if not (NOTAS / f"{n}.yaml").exists()]
    if faltam:
        raise ErroApoio(f"notas ausentes: {', '.join(faltam)}")
    quadros: dict[str, dict] = {}
    for bloco in ARQUIVOS_BLOCOS:
        quadros.update(_yaml(NOTAS / f"{bloco}.yaml")["quadros"])
    return {
        "banca": _yaml(NOTAS / "banca.yaml")["banca"],
        "quadros": quadros,
        "reservas": _yaml(NOTAS / "reservas.yaml")["reservas"],
        "perguntas": _yaml(NOTAS / "perguntas.yaml")["perguntas"],
        "gerais": _yaml(NOTAS / "gerais.yaml")["gerais"],
    }


def nome_curto(nome: str) -> str:
    """Sobrenome para rótulos curtos, derivado do nome em banca.yaml (nenhum nome é escrito à mão)."""
    partes = nome.split()
    if len(partes) >= 2 and partes[-1] in SUFIXOS_NOME:
        return " ".join(partes[-2:])
    return partes[-1]


def validar(notas: dict, ordem: dict) -> None:
    """Falha com ErroApoio quando uma referência das notas não existe (o esquema fino fica em tests/test_apoio_online.py)."""
    ids_q = list(ordem["quadros"])
    ids_r = list(ordem["reservas"])
    if sorted(notas["quadros"]) != sorted(ids_q):
        raise ErroApoio("quadros das notas diferem de ordem.yaml: "
                        f"faltam {sorted(set(ids_q) - set(notas['quadros']))}, sobram {sorted(set(notas['quadros']) - set(ids_q))}")
    if sorted(notas["reservas"]) != sorted(ids_r):
        raise ErroApoio("reservas das notas diferem de ordem.yaml")
    chaves = {b["chave"] for b in notas["banca"]}
    for pid, p in notas["perguntas"].items():
        for c in p.get("examinadores", []):
            if c not in chaves:
                raise ErroApoio(f"{pid}: examinador {c!r} não está em banca.yaml")
        for q in p.get("quadros", []):
            if q not in notas["quadros"]:
                raise ErroApoio(f"{pid}: quadro {q} inexistente")
        for r in p.get("reservas", []):
            if r not in notas["reservas"]:
                raise ErroApoio(f"{pid}: reserva {r} inexistente")
    for qid, q in notas["quadros"].items():
        for pid in q.get("perguntas", []):
            if pid not in notas["perguntas"]:
                raise ErroApoio(f"{qid}: pergunta {pid} inexistente")
        for r in q.get("reservas", []):
            if r not in notas["reservas"]:
                raise ErroApoio(f"{qid}: reserva {r} inexistente")
        for a in q.get("aprofundamentos", []):
            if not str(a["id"]).startswith(qid + "."):
                raise ErroApoio(f"{qid}: aprofundamento {a['id']} não começa pelo id do quadro")
            if a.get("reserva") and a["reserva"] not in notas["reservas"]:
                raise ErroApoio(f"{qid}: reserva {a['reserva']} de {a['id']} inexistente")
    for rid, r in notas["reservas"].items():
        for pid in r.get("perguntas", []):
            if pid not in notas["perguntas"]:
                raise ErroApoio(f"{rid}: pergunta {pid} inexistente")


def info_deck() -> dict[str, dict]:
    """Quadros presentes no deck gerado e o número de passos de cada um ({} se o deck ainda não existe)."""
    if not DECK.exists():
        return {}
    texto = m.ler(DECK)
    saida: dict[str, dict] = {}
    for tag in re.findall(r'<section\s[^>]*class="quadro"[^>]*>', texto):
        at = m.atributos(tag)
        qid = at.get("id", "")
        if re.fullmatch(r"Q\d{2}", qid):
            saida[qid] = {"passos": max(1, int(at.get("data-passos", "1") or 1)), "tipo": at.get("data-tipo", "principal")}
        elif re.fullmatch(r"R\d{2}", qid):
            saida[qid] = {"passos": 0, "tipo": "reserva"}
    return saida


def montar_dados(ordem: dict | None = None, notas: dict | None = None, deck: dict | None = None) -> dict:
    ordem = ordem or m.carregar_ordem()
    notas = notas or carregar_notas()
    deck = info_deck() if deck is None else deck
    validar(notas, ordem)
    banca = [dict(b, curto=nome_curto(b["nome"])) for b in notas["banca"]]
    seq = []
    for qid, o in ordem["quadros"].items():
        seq.append({"id": qid, "tipo": o["tipo"], "bloco": o["bloco"], "tempo_s": o["tempo_s"], "titulo": notas["quadros"][qid]["titulo"]})
    reservas = [{"id": rid, "titulo_curto": r["titulo_curto"], "paginas": r["paginas"]} for rid, r in ordem["reservas"].items()]
    return {
        "versao": 1,
        "titulo_tese": ordem["titulo_tese"],
        "deck_url": DECK_URL,
        "total_s": sum(o["tempo_s"] for o in ordem["quadros"].values()),
        "blocos": ordem["blocos"],
        "ordem": seq,
        "reservas_ordem": reservas,
        "deck": {k: v for k, v in deck.items() if v["tipo"] != "reserva"},
        "deck_reservas": sorted(k for k, v in deck.items() if v["tipo"] == "reserva"),
        "banca": banca,
        "quadros": notas["quadros"],
        "reservas": {rid: dict(r, paginas=ordem["reservas"][rid]["paginas"]) for rid, r in notas["reservas"].items()},   # páginas vêm sempre de ordem.yaml
        "perguntas": notas["perguntas"],
        "gerais": notas["gerais"],
    }


def json_embutido(dados: dict) -> str:
    texto = json.dumps(dados, ensure_ascii=False, separators=(",", ":"))
    # nada que feche o <script> ou inicie comentário HTML; separadores de linha do JavaScript
    return texto.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def montar() -> str:
    ordem = m.carregar_ordem()
    dados = montar_dados(ordem=ordem)
    modelo = m.ler(ONLINE / "modelo_apoio.html")
    trocas = {
        "<!--TITULO_TESE-->": m.html.escape(ordem["titulo_tese"]),
        "/*APOIO_CSS*/": m.ler(ONLINE / "apoio.css").strip(),
        "/*PROTOCOLO_JS*/": m.ler(ONLINE / "protocolo.js").strip(),
        "/*APOIO_JS*/": m.ler(ONLINE / "apoio.js").strip(),
        "<!--DADOS_JSON-->": json_embutido(dados),
    }
    texto = modelo
    for marcador, valor in trocas.items():
        if marcador not in texto:
            raise ErroApoio(f"modelo_apoio.html sem o marcador {marcador}")
        texto = texto.replace(marcador, valor)
    if not texto.endswith("\n"):
        texto += "\n"
    return texto


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verificar", action="store_true", help="compara a saída com o arquivo em disco")
    ap.add_argument("--saida", type=Path, default=SAIDA)
    args = ap.parse_args(argv)
    try:
        texto = montar()
    except m.ErroMontagem as e:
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
    m.escrever(args.saida, texto)
    print(f"{args.saida} escrito ({len(texto.encode('utf-8'))} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
