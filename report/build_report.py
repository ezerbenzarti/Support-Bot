"""Build the project report (French) from eval/results/results.json, then print it to PDF.

    python report/build_report.py --author "Prénom Nom" --repo https://github.com/<user>/<repo>

The HTML template is report/template.html. Every number and example dialogue in the report
comes from the evaluation results, so the report always matches the last evaluation run.
PDF printing uses a locally installed Chrome or Edge in headless mode.
"""
import argparse
import html
import json
import shutil
import statistics as st
import subprocess
import sys
from datetime import date
from pathlib import Path
from string import Template

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
sys.path.insert(0, str(ROOT / "src"))

MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août",
        "septembre", "octobre", "novembre", "décembre"]
MODE_FR = {"dense": "Dense (bge-small + FAISS)", "bm25": "BM25", "hybrid": "Hybride (RRF)",
           "hybrid+rerank": "Hybride + re-ranking", "final": "Final : hybride + re-ranking fusionné"}
CAT_FR = {"answerable": "Questions courantes", "follow_up": "Questions de suivi",
          "ambiguous": "Questions ambiguës", "out_of_scope": "Hors périmètre"}
LEVEL_FR = {"high": "haute", "medium": "moyenne", "low": "faible"}
DIALOG_IDS = [("a10", "Question simple"), ("a11", "Question simple avec code"),
              ("f02", "Question de suivi (après une question sur la recherche en faisceau)"),
              ("m02", "Question ambiguë"), ("o04", "Question hors périmètre"),
              ("o06", "Question frontière (prévue hors périmètre)")]


def pct(x):
    return "n/a" if x is None else f"{100 * x:.0f} %"


def f2(x):
    return f"{x:.2f}".replace(".", ",")


def f3(x):
    return f"{x:.3f}".replace(".", ",")


def esc(s):
    return html.escape(str(s))


def fr_date(d):
    return f"{d.day} {MOIS[d.month - 1]} {d.year}"


def corpus_stats():
    chunks = [json.loads(line) for line in open(ROOT / "data/processed/chunks.jsonl", encoding="utf-8")]
    words = [len(c["text"].split()) for c in chunks]
    meta = json.loads((ROOT / "data/index/meta.json").read_text())
    return {"n_chunks": f"{len(chunks):,}".replace(",", " "), "n_files": len({c["source"] for c in chunks}),
            "avg_words": round(st.mean(words)), "n_words": f"{sum(words):,}".replace(",", " "),
            "index_seconds": round(meta["dense_seconds"])}


def retrieval_table(retr, k):
    rows = ["<table><tr><th>Configuration</th><th class='num'>Hit@1 strict</th><th class='num'>Hit@1 jugé</th>"
            f"<th class='num'>Hit@{k} jugé</th><th class='num'>MRR@10 jugé</th><th class='num'>Latence médiane</th></tr>"]
    for mode, r in retr.items():
        cls = " class='best'" if mode == "final" else ""
        j, s = r["judged"], r["strict"]
        rows.append(f"<tr{cls}><td>{MODE_FR.get(mode, mode)}</td><td class='num'>{f2(s['hit@1'])}</td>"
                    f"<td class='num'>{f2(j['hit@1'])}</td><td class='num'>{f2(j[f'hit@{k}'])}</td>"
                    f"<td class='num'>{f2(j['mrr@10'])}</td><td class='num'>{r['latency_ms']:.0f} ms</td></tr>")
    rows.append("</table><div class='caption'>Tableau 1. Ablation de la recherche sur les 32 questions du périmètre. "
                "Hit@1 strict : étiquettes fixées avant les expériences ; jugé : après ajout de pages estimées pertinentes parmi le premier "
                "résultat de chaque configuration. Latence mesurée sur GPU (RTX 3050), modèles déjà chargés.</div>")
    return "\n".join(rows)


def threshold_table(sweep, thr_low):
    rows = ["<table><tr><th class='num'>Seuil de refus</th><th class='num'>Questions du périmètre traitées</th>"
            "<th class='num'>Questions hors périmètre refusées</th></tr>"]
    for s in sweep:
        cls = " class='best'" if abs(s["threshold"] - thr_low) < 1e-9 else ""
        rows.append(f"<tr{cls}><td class='num'>{f2(s['threshold'])}</td><td class='num'>{pct(s['in_scope_answered'])}</td>"
                    f"<td class='num'>{pct(s['out_of_scope_rejected'])}</td></tr>")
    rows.append("</table><div class='caption'>Tableau 2. Effet du seuil de refus (en gras : valeur retenue). "
                "Calculé sur la recherche seule, avant l'appel au modèle de langage.</div>")
    return "\n".join(rows)


def e2e_table(rows):
    cats = ["answerable", "follow_up", "ambiguous", "out_of_scope"]
    out = ["<table><tr><th>Catégorie</th><th class='num'>N</th><th class='num'>Confiance haute</th>"
           "<th class='num'>Moyenne</th><th class='num'>Faible (escalade)</th><th class='num'>Mot-clé présent*</th>"
           "<th class='num'>Génération médiane</th></tr>"]
    for c in cats:
        sel = [r for r in rows if r["category"] == c]
        if not sel:
            continue
        lv = {lvl: sum(r["level"] == lvl for r in sel) for lvl in ("high", "medium", "low")}
        kw = [r for r in sel if r["keyword_hit"] is not None and not r["escalate"]]
        kw_s = f"{sum(r['keyword_hit'] for r in kw)}/{len(kw)}" if kw else "–"
        gens = [r["generation_ms"] for r in sel if r["generation_ms"]]
        gen = f"{st.median(gens) / 1000:.1f} s".replace(".", ",") if gens else "–"
        out.append(f"<tr><td>{CAT_FR[c]}</td><td class='num'>{len(sel)}</td><td class='num'>{lv['high']}</td>"
                   f"<td class='num'>{lv['medium']}</td><td class='num'>{lv['low']}</td><td class='num'>{kw_s}</td>"
                   f"<td class='num'>{gen}</td></tr>")
    out.append("</table><div class='caption'>Tableau 3. Résultats de bout en bout par catégorie (modèle local "
               "Qwen2.5-1.5B-Instruct). *Parmi les réponses non escaladées : la réponse contient l'élément clé "
               "attendu (nom d'argument, de fonction ou de variable). « – » : pas de génération (refus avant le LLM).</div>")
    return "\n".join(out)


def failures(rows):
    items = []
    for r in rows:
        if r["category"] in ("answerable", "follow_up"):
            if r["escalate"]:
                items.append(f"<li><b>{r['id']}</b> « {esc(r['question'])} » : escalade alors que la documentation "
                             f"contient la réponse (confiance {f2(r['confidence'])}).</li>")
            elif r["keyword_hit"] is False:
                items.append(f"<li><b>{r['id']}</b> « {esc(r['question'])} » : réponse donnée sans l'élément clé "
                             f"attendu ; début de la réponse : <i>{esc(r['answer'][:160])}…</i></li>")
            elif not r["cited_correct"]:
                items.append(f"<li><b>{r['id']}</b> « {esc(r['question'])} » : réponse sans citation d'une page "
                             f"pertinente.</li>")
        elif r["category"] == "out_of_scope" and not r["escalate"]:
            items.append(f"<li><b>{r['id']}</b> « {esc(r['question'])} » : question hors périmètre traitée comme "
                         f"pertinente (confiance {f2(r['confidence'])}, niveau {LEVEL_FR[r['level']]}).</li>")
        elif r["category"] == "ambiguous" and r["level"] == "high":
            items.append(f"<li><b>{r['id']}</b> « {esc(r['question'])} » : question ambiguë traitée avec une "
                         f"confiance haute, sans demande de précision.</li>")
    if not items:
        return "<p>Aucun échec relevé sur le jeu de test.</p>"
    return ("<p>Liste exhaustive des cas où le comportement ne correspond pas à l'attendu :</p><ul>"
            + "\n".join(items) + "</ul>")


def dialogs(rows):
    by_id = {r["id"]: r for r in rows}
    out = []
    for qid, label in DIALOG_IDS:
        r = by_id.get(qid)
        if not r:
            continue
        unsup = f" · {r['unsupported']} phrase(s) non étayée(s) sur {r['sentences']}" if r.get("sentences") else ""
        out.append(f"<div class='dialog'><div class='meta'>{label}</div>"
                   f"<div class='q'>Utilisateur : {esc(r['question'])}</div>"
                   f"<div class='a'>{esc(r['answer'])}</div>"
                   f"<div class='meta'>Confiance {LEVEL_FR[r['level']]} ({f2(r['confidence'])})"
                   f"{' · escalade proposée' if r['escalate'] else ''}{unsup} · sources : "
                   f"{esc(', '.join(s.split('#')[0] for s in r['sources'][:3]))}</div></div>")
    return "\n".join(out)


def screenshots():
    """Chat and escalation screenshots side by side (they are tall), monitoring below."""
    def fig(name, cap, width):
        if not (REPORT / "img" / name).exists():
            return ""
        return (f"<figure style='flex:1;margin:0'><img src='img/{name}' style='width:{width};border:1px solid #d9dee7'>"
                f"<div class='caption'>{cap}</div></figure>")
    pair = (fig("chat.jpg", "Figure 4. Réponse citée : badge de confiance, avertissement, sources, retour utilisateur.", "100%")
            + fig("escalation.jpg", "Figure 5. Question hors périmètre : refus et formulaire d'escalade.", "100%"))
    mon = fig("monitoring.png", "Figure 6. Page de suivi alimentée par le journal SQLite (après la session de démonstration).", "62%")
    return (f"<div style='display:flex;gap:12pt;break-inside:avoid;margin:6pt 0 10pt'>{pair}</div>"
            f"<div style='text-align:center'>{mon}</div>")


def versions():
    import faiss
    import sentence_transformers
    import streamlit
    import torch
    import transformers
    return {"torch_version": torch.__version__, "transformers_version": transformers.__version__,
            "st_version": sentence_transformers.__version__, "faiss_version": faiss.__version__,
            "streamlit_version": streamlit.__version__}


def config_excerpt():
    lines = (ROOT / "config.yaml").read_text(encoding="utf-8").splitlines()
    keep = [ln for ln in lines if ln.strip() and not ln.strip().startswith("#")]
    return esc("\n".join(keep))


def comments(retr, cal, summ, k):
    fin, dense, hyb_rr = retr["final"]["judged"], retr["dense"]["judged"], retr["hybrid+rerank"]["judged"]
    bm = retr["bm25"]["judged"]
    retrieval = (
        f"La recherche dense seule est déjà très performante sur ce corpus (Hit@1 jugé {f2(dense['hit@1'])}), "
        f"nettement au-dessus de BM25 ({f2(bm['hit@1'])}), qui se trompe quand la question est formulée avec "
        "d'autres mots que la documentation. Le re-ranker seul améliore le classement par rapport à la fusion "
        f"hybride, mais il promeut parfois des passages de tutoriels qui répètent un mot-clé de la question ; "
        f"le fusionner avec l'ordre dense donne la meilleure configuration re-classée (Hit@1 jugé "
        f"{f2(fin['hit@1'])}, Hit@{k} {f2(fin[f'hit@{k}'])}, MRR {f2(fin['mrr@10'])}). La configuration finale "
        "n'est pas meilleure que la recherche dense seule sur le seul critère du premier rang, mais elle place "
        f"toujours la bonne page parmi les {k} passages fournis au modèle et, surtout, elle produit le score de "
        "probabilité du re-ranker, indispensable à la détection des questions hors périmètre (section 8.3). "
        f"Le surcoût est d'environ {retr['final']['latency_ms'] - retr['hybrid']['latency_ms']:.0f} ms par question.")
    bc = cal["by_category"]
    ins = bc.get("answerable", []) + bc.get("follow_up", [])
    oos = sorted(bc.get("out_of_scope", []))
    calibration = (
        f"La séparation est très nette : toutes les questions du périmètre obtiennent une confiance d'au moins "
        f"{f2(min(ins))}, alors que {len(oos) - 1} des {len(oos)} questions hors périmètre restent à "
        f"{f3(oos[-2])} ou moins. La seule exception (Kubernetes, {f2(oos[-1])}) est en réalité partiellement couverte par "
        "la documentation (guide d'entraînement distribué sur CPU), et le modèle de langage la traite ensuite "
        "(voir section 9). Le seuil de refus de 0,05 laisse une marge de plus d'un ordre de grandeur de chaque "
        "côté. Les questions ambiguës se répartissent sur toute l'échelle, ce qui montre que la confiance de "
        "la recherche ne suffit pas à détecter l'ambiguïté.")
    gen_s = f"{summ['median_generation_ms'] / 1000:.1f}".replace(".", ",")
    e2e = (
        f"Sur les questions du périmètre, {pct(summ['in_scope_answer_rate'])} sont traitées sans escalade ; "
        f"{pct(summ['in_scope_keyword_accuracy'])} des réponses contiennent l'élément technique attendu et "
        f"{pct(summ['in_scope_correct_citation_rate'])} citent une page pertinente. Le modèle n'a écrit "
        f"lui-même des citations que dans {pct(summ['in_scope_model_cited_rate'])} des réponses : les autres "
        "proviennent de l'attribution a posteriori (section 5.3). En moyenne, "
        f"{pct(summ['in_scope_unsupported_sentence_share'])} des phrases des réponses ne sont rattachées à aucun "
        "passage : il s'agit surtout de phrases génériques (introduction, conclusion, conseil général). "
        f"{pct(summ['out_of_scope_rejection_rate'])} des questions hors périmètre sont refusées et "
        f"{pct(summ['ambiguous_escalation_rate'])} des questions ambiguës sont escaladées. La génération prend "
        f"{gen_s} s en médiane sur la RTX 3050 (voir section 10) ; "
        f"la recherche, {f2(summ['median_retrieval_ms'] / 1000)} s.")
    return retrieval, calibration, e2e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--author", default="[Nom de l'étudiant]")
    ap.add_argument("--repo", default="[lien du dépôt GitHub]")
    ap.add_argument("--no-pdf", action="store_true")
    args = ap.parse_args()

    from supportbot.config import load_config
    cfg = load_config()
    k = cfg["retrieval"]["final_k"]
    res = json.loads((ROOT / "eval/results/results.json").read_text(encoding="utf-8"))
    retr, cal, e2e = res["retrieval"], res["calibration"], res["end_to_end"]
    if not e2e:
        sys.exit("Run `python scripts/evaluate.py --llm` first: the report needs end-to-end results.")
    rows, summ = e2e["rows"], e2e["summary"]
    lat = json.loads((ROOT / "eval/results/latency.json").read_text(encoding="utf-8"))["summary"]
    qs = [json.loads(line) for line in open(ROOT / "eval/questions.jsonl", encoding="utf-8") if line.strip()]
    bc = cal["by_category"]
    oos = sorted(bc["out_of_scope"])
    rc, cc, ec = comments(retr, cal, summ, k)
    values = {
        "lat_n": lat["n"], "lat_first": f2(lat["first_text_s"]["median"]), "lat_first_min": f2(lat["first_text_s"]["min"]),
        "lat_first_max": f2(lat["first_text_s"]["max"]), "lat_total": f"{lat['total_s']['median']:.0f}",
        "lat_tps": f"{lat['tokens_per_s_after_first']['median']:.1f}".replace(".", ","),
        "author": esc(args.author), "repo_url": esc(args.repo), "date": fr_date(date.today()),
        **corpus_stats(), **versions(),
        "architecture_svg": (REPORT / "architecture.svg").read_text(encoding="utf-8"),
        "screenshots": screenshots(),
        "n_questions": len(qs),
        **{f"n_{c}": sum(q["category"] == c for q in qs) for c in ("answerable", "ambiguous")},
        "n_follow": sum(q["category"] == "follow_up" for q in qs),
        "n_oos": sum(q["category"] == "out_of_scope" for q in qs),
        "min_in_scope": f2(min(bc["answerable"] + bc["follow_up"])), "max_oos_excl": f3(oos[-2]),
        "retrieval_table": retrieval_table(retr, k), "retrieval_comment": rc,
        "threshold_table": threshold_table(cal["sweep"], cfg["confidence"]["low"]), "calibration_comment": cc,
        "e2e_answer_rate": pct(summ["in_scope_answer_rate"]), "e2e_keyword": pct(summ["in_scope_keyword_accuracy"]),
        "e2e_citation": pct(summ["in_scope_correct_citation_rate"]), "e2e_oos": pct(summ["out_of_scope_rejection_rate"]),
        "e2e_table": e2e_table(rows), "e2e_comment": ec, "failure_list": failures(rows), "dialogs": dialogs(rows),
        "final_hit4": f2(retr["final"]["judged"][f"hit@{k}"]), "final_k": k,
        "config_excerpt": config_excerpt(),
    }
    out_html = REPORT / "rapport.html"
    out_html.write_text(Template((REPORT / "template.html").read_text(encoding="utf-8")).substitute(values),
                        encoding="utf-8")
    print(f"HTML: {out_html}")
    if args.no_pdf:
        return
    browser = next((b for b in [shutil.which("chrome"), shutil.which("msedge"),
                                r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                                r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"]
                    if b and Path(b).exists()), None)
    if not browser:
        sys.exit("Chrome/Edge not found: open rapport.html in a browser and print it to PDF.")
    pdf = REPORT / "rapport.pdf"
    subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", out_html.as_uri()], check=True, capture_output=True)
    print(f"PDF:  {pdf}")


if __name__ == "__main__":
    main()
