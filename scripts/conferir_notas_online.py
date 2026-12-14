"""Confere as notas do console (online/notas/*.yaml) contra os fragmentos do deck (quadros/, reservas/) e ordem.yaml.

    python scripts/conferir_notas_online.py            # lista as diferenças (sai com 1 se houver)
    python scripts/conferir_notas_online.py --json     # o mesmo, em JSON

Diferenças verificadas:
  paginas-deck  `.pagina` do fragmento da reserva x ordem.yaml (divergência entre deck e ordem, fora das notas);
  passos        número de passos das notas x `data-passos` do fragmento (reservas: `paginas` x ordem.yaml e x `.pagina` do fragmento);
  titulo        título das notas x `<h2 class="titulo">` do fragmento (reservas: titulo_curto x ordem.yaml);
  aprofundamento  ids de aprofundamentos, atalhos_console e `apontar` das notas x `<template class="aprofundamento" data-id>`;
  reserva       `data-reserva` dos templates x reservas ligadas e `reserva` de cada aprofundamento;
  campo         campos obrigatórios ausentes (reservas: numero_falado e nao_ler).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
ONLINE = ROOT / "text/slides/online"
NOTAS = ONLINE / "notas"


def _yaml(p: Path) -> dict:
    return yaml.safe_load(p.read_text(encoding="utf-8").replace("\r\n", "\n")) or {}


def _atributos(tag: str) -> dict[str, str]:
    return dict(re.findall(r'([\w:-]+)="([^"]*)"', tag))


def _sem_tags(h: str) -> str:
    import html as _h

    t = re.sub(r"<(?:em|i)>(.*?)</(?:em|i)>", r"*\1*", h, flags=re.S)
    t = re.sub(r"<sub>(.*?)</sub>", r"\1", t, flags=re.S)
    t = re.sub(r"<[^>]+>", "", t)
    return re.sub(r"\s+", " ", _h.unescape(t)).strip()


def _norm(s: str) -> str:
    return re.sub(r"[\s*`]+", " ", s).strip().lower()


def fragmento_quadro(qid: str) -> dict:
    h = (ONLINE / "quadros" / f"{qid}.html").read_text(encoding="utf-8")
    sec = re.search(r"<section\b[^>]*>", h)
    at = _atributos(sec.group(0))
    titulo = re.search(r'<h2 class="titulo"[^>]*>(.*?)</h2>', h, flags=re.S)
    templates = re.findall(r'<template class="aprofundamento"([^>]*)>', h)
    tpl = []
    for t in templates:
        a = _atributos(t)
        tpl.append({"id": a.get("data-id"), "reserva": a.get("data-reserva"), "alvo": a.get("data-alvo")})
    return {"passos": int(at.get("data-passos", "1")), "titulo": _sem_tags(titulo.group(1)) if titulo else "", "templates": tpl}


def fragmento_reserva(rid: str) -> dict:
    h = (ONLINE / "reservas" / f"{rid}.html").read_text(encoding="utf-8")
    return {"paginas": len(re.findall(r'class="pagina[ "]', h))}


def carregar() -> dict:
    quadros: dict = {}
    for b in ("I", "II", "III", "IV"):
        quadros.update(_yaml(NOTAS / f"{b}.yaml")["quadros"])
    return {"quadros": quadros, "reservas": _yaml(NOTAS / "reservas.yaml")["reservas"], "ordem": _yaml(ONLINE / "ordem.yaml")}


def conferir(d: dict | None = None) -> list[dict]:
    d = d or carregar()
    saida: list[dict] = []

    def add(item, tipo, detalhe, bloco=None):
        saida.append({"item": item, "tipo": tipo, "detalhe": detalhe, "bloco": bloco})

    for qid, q in d["quadros"].items():
        f = fragmento_quadro(qid)
        bl = q.get("bloco")
        if len(q["passos"]) != f["passos"]:
            add(qid, "passos", f"notas {len(q['passos'])} x deck {f['passos']}", bl)
        if _norm(q["titulo"]) != _norm(f["titulo"]):
            add(qid, "titulo", f"notas: {q['titulo']!r} | deck: {f['titulo']!r}", bl)
        ids_t = {t["id"] for t in f["templates"]}
        ids_n = {a["id"] for a in q.get("aprofundamentos", [])}
        for i in sorted(ids_n - ids_t):
            add(qid, "aprofundamento", f"id das notas sem template no deck: {i}", bl)
        for i in sorted(ids_t - ids_n):
            add(qid, "aprofundamento", f"template do deck sem nota: {i}", bl)
        for p_i, p in enumerate(q["passos"], 1):
            for a in p.get("apontar", []) or []:
                if a not in ids_t:
                    add(qid, "apontar", f"passo {p_i}: apontar {a} sem template no deck", bl)
        tpl = {t["id"]: t for t in f["templates"]}
        for a in q.get("aprofundamentos", []):
            t = tpl.get(a["id"])
            if t is not None and (t["reserva"] or None) != (a.get("reserva") or None):
                add(qid, "reserva", f"{a['id']}: notas {a.get('reserva')} x deck {t['reserva']}", bl)
        for r in {t["reserva"] for t in f["templates"] if t["reserva"]}:
            if r not in q.get("reservas", []):
                add(qid, "reserva", f"reserva {r} aberta pelo deck não está em reservas das notas", bl)
    for rid, r in d["reservas"].items():
        f = fragmento_reserva(rid)
        po = d["ordem"]["reservas"][rid]["paginas"]
        if "paginas" in r and r["paginas"] != po:
            add(rid, "passos", f"notas {r['paginas']} x ordem.yaml {po} (as notas não devem fixar as páginas)", "reserva")
        if f["paginas"] != po:
            add(rid, "paginas-deck", f"deck (.pagina) {f['paginas']} x ordem.yaml {po} (deck e ordem divergem; as notas leem ordem.yaml)", "reserva")
        if _norm(r["titulo_curto"]) != _norm(d["ordem"]["reservas"][rid]["titulo_curto"]):
            add(rid, "titulo", f"notas {r['titulo_curto']!r} x ordem {d['ordem']['reservas'][rid]['titulo_curto']!r}", "reserva")
        for c in ("numero_falado", "nao_ler"):
            if c not in r:
                add(rid, "campo", f"falta {c}", "reserva")
    return saida


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    dif = conferir()
    if args.json:
        print(json.dumps(dif, ensure_ascii=False, indent=1))
    else:
        for x in dif:
            print(f"{x['item']:>4} [{x['tipo']}] {x['detalhe']}")
        por: dict[str, dict[str, int]] = {}
        for x in dif:
            por.setdefault(x["bloco"] or "?", {}).setdefault(x["tipo"], 0)
            por[x["bloco"] or "?"][x["tipo"]] += 1
        print(f"{len(dif)} diferenças; por bloco: {por}")
    return 1 if dif else 0


if __name__ == "__main__":
    sys.exit(main())
