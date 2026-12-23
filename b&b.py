"""
index.py — Branch & Bound Studio (application complète en un seul fichier)

Optimisation en nombres entiers par séparation et évaluation (Branch and Bound) :
solveur PLNE/PLVM (n >= 50 variables modifiable), TSP, cours, chatbot,
rapport PDF et interface en français / anglais / arabe.

Installation :
    pip install flask numpy scipy reportlab arabic-reshaper python-bidi
    pip install anthropic        # optionnel : chatbot propulsé par Claude
Lancement :
    python index.py              ->  http://127.0.0.1:5000
"""
import heapq
import io
import json
import math
import os
import re
import textwrap
import threading
import time
import unicodedata
import uuid
from collections import deque
from datetime import datetime

import numpy as np
from flask import Flask, jsonify, render_template_string, request, send_file
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from scipy.optimize import linprog



# ============================================================================
# 1. SOLVEURS BRANCH AND BOUND (PLNE + TSP)
# ============================================================================

EPS = 1e-6


def escape(text):
    """Échappe &, < et > pour le mini-balisage des paragraphes ReportLab."""
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def fmt(v):
    """Nombre lisible : entier si proche d'un entier, sinon 4 décimales."""
    if v is None:
        return None
    r = round(v)
    return int(r) if abs(v - r) < EPS else round(float(v), 4)


# ----------------------------------------------------------------------------
# Représentation mathématique
# ----------------------------------------------------------------------------
def _ranges(idx):
    """[1,2,3,7] -> '1..3, 7' (pour écrire les contraintes d'intégrité)."""
    out, start, prev = [], None, None
    for i in idx:
        if start is None:
            start = prev = i
        elif i == prev + 1:
            prev = i
        else:
            out.append((start, prev))
            start = prev = i
    if start is not None:
        out.append((start, prev))
    return out


def linear_expr(a, latex=True, max_terms=None):
    """Expression linéaire ; au-delà de max_terms termes, le milieu est remplacé par des points de suspension."""
    terms = []
    for j, v in enumerate(a):
        if abs(v) < EPS:
            continue
        v = fmt(v)
        sign = "-" if v < 0 else "+"
        mag = abs(v)
        coef = "" if mag == 1 else str(mag)
        var = f"x_{{{j + 1}}}" if latex else f"x{j + 1}"
        terms.append((sign, f"{coef}{var}"))
    if not terms:
        return "0"
    if max_terms and len(terms) > max_terms:
        terms = terms[:max_terms - 3] + [("+", r"\cdots" if latex else "…")] + terms[-3:]
    s = ("-" if terms[0][0] == "-" else "") + terms[0][1]
    for sign, t in terms[1:]:
        s += f" {sign} {t}"
    return s


def model_text(c, constraints, sense, types, latex=True):
    """Renvoie la liste des lignes du modèle (LaTeX ou texte brut). Les très grands modèles sont abrégés."""
    le, ge = (r"\le", r"\ge") if latex else ("≤", "≥")
    ops = {"<=": le, ">=": ge, "=": "="}
    head = (r"\max" if sense == "max" else r"\min") if latex else sense
    mt = 24 if latex else 300
    lines = [f"{head}\\; Z = {linear_expr(c, latex, mt)}" if latex else f"{head} Z = {linear_expr(c, latex, mt)}"]
    shown = constraints
    keep_tail = 0
    limit = 12 if latex else 250
    if len(constraints) > limit:
        shown, keep_tail = constraints[:limit - 3], 3
    for r in shown:
        lines.append(f"{linear_expr(r['a'], latex, mt)} {ops[r.get('op', '<=')]} {fmt(float(r['b']))}")
    if keep_tail:
        lines.append(r"\vdots" if latex else "…")
        for r in constraints[-keep_tail:]:
            lines.append(f"{linear_expr(r['a'], latex, mt)} {ops[r.get('op', '<=')]} {fmt(float(r['b']))}")
    groups = {"integer": [], "binary": [], "continuous": []}
    for j, t in enumerate(types):
        groups[t].append(j + 1)
    sets = {"integer": r"\in \mathbb{Z}_+" if latex else "∈ Z+",
            "binary": r"\in \{0,1\}" if latex else "∈ {0,1}",
            "continuous": r"\ge 0" if latex else "≥ 0"}
    for t, idx in groups.items():
        if not idx:
            continue
        parts = []
        for a, b in _ranges(idx)[:6]:
            if latex:
                parts.append(f"x_{{{a}}}" if a == b else f"x_{{{a}}},\\dots,x_{{{b}}}")
            else:
                parts.append(f"x{a}" if a == b else f"x{a}..x{b}")
        if len(_ranges(idx)) > 6:
            parts.append(r"\dots" if latex else "…")
        lines.append(", ".join(parts) + " " + sets[t])
    return lines


# ----------------------------------------------------------------------------
# PLNE / PLVM
# ----------------------------------------------------------------------------
def _solve_relaxation(cm, A_ub, b_ub, A_eq, b_eq, bounds):
    for lo, hi in bounds:
        if hi is not None and lo > hi + EPS:
            return "infeasible", None, None
    res = linprog(-cm, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=bounds, method="highs")
    if res.status == 2:
        return "infeasible", None, None
    if res.status == 3:
        return "unbounded", None, None
    if res.status != 0:
        return "infeasible", None, None
    return "ok", res.x, -res.fun


def solve_milp(c, constraints, sense="max", types=None, strategy="best",
               max_nodes=3000, time_limit=60.0, log_limit=500):
    """
    c           : coefficients de l'objectif (n)
    constraints : [{"a": [...n], "op": "<=" | ">=" | "=", "b": float}, ...]
    types       : "integer" | "binary" | "continuous" pour chaque variable
    strategy    : "best" (meilleure borne), "dfs" (profondeur), "bfs" (largeur)
    """
    t0 = time.time()
    n = len(c)
    s = 1 if sense == "max" else -1          # on travaille toujours en maximisation
    cm = s * np.asarray(c, dtype=float)
    types = types or ["integer"] * n
    is_int = [t != "continuous" for t in types]
    int_mask = np.array(is_int, dtype=bool)

    ub_a, ub_b, eq_a, eq_b = [], [], [], []
    for r in constraints:
        a, b, op = np.asarray(r["a"], float), float(r["b"]), r.get("op", "<=")
        if op == "<=":
            ub_a.append(a); ub_b.append(b)
        elif op == ">=":
            ub_a.append(-a); ub_b.append(-b)
        else:
            eq_a.append(a); eq_b.append(b)
    A_ub = np.array(ub_a) if ub_a else None
    b_ub = np.array(ub_b) if ub_b else None
    A_eq = np.array(eq_a) if eq_a else None
    b_eq = np.array(eq_b) if eq_b else None

    root_bounds = [(0.0, 1.0) if t == "binary" else (0.0, None) for t in types]

    best_z, best_x = -math.inf, None
    steps, counts = [], {"fractional": 0, "integer": 0, "infeasible": 0, "pruned": 0}
    root = None
    seq = 0
    pending = [] if strategy == "best" else deque()

    def push(node):
        nonlocal seq
        seq += 1
        if strategy == "best":
            heapq.heappush(pending, (-node["pz"], seq, node))
        else:
            pending.append(node)

    def pop():
        if strategy == "best":
            return heapq.heappop(pending)[2]
        return pending.pop() if strategy == "dfs" else pending.popleft()

    def pending_bound():
        vals = [(-p[0]) if strategy == "best" else p["pz"] for p in pending]
        return max(vals) if vals else -math.inf

    push({"id": 0, "parent": None, "depth": 0, "bounds": root_bounds,
          "pz": math.inf, "label": "—"})
    next_id, explored, status = 1, 0, "optimal"

    while pending:
        if explored >= max_nodes or time.time() - t0 > time_limit:
            status = "limit"
            break
        node = pop()
        explored += 1
        rec = {"id": node["id"], "parent": node["parent"], "depth": node["depth"],
               "branch": node["label"], "z": None, "x": None, "new_best": False}

        if node["pz"] <= best_z + EPS:            # borne du parent déjà dominée
            rec["status"] = "pruned"
            rec["z"] = fmt(s * node["pz"])
        else:
            st, x, z = _solve_relaxation(cm, A_ub, b_ub, A_eq, b_eq, node["bounds"])
            if st == "unbounded":
                if node["id"] == 0:
                    return {"status": "unbounded", "nodes": 1, "steps": [],
                            "time": round(time.time() - t0, 3)}
                st = "infeasible"
            if st == "infeasible":
                rec["status"] = "infeasible"
            else:
                rec["z"] = fmt(s * z)
                nz = np.nonzero(np.abs(x) > EPS)[0]
                rec["x"] = {f"x{j + 1}": fmt(x[j]) for j in nz[:60]}
                if len(nz) > 60:
                    rec["x_more"] = int(len(nz) - 60)
                dist = np.minimum(x - np.floor(x), np.ceil(x) - x)
                frac_idx = np.nonzero(int_mask & (dist > EPS))[0]
                frac = [(int(j), float(dist[j])) for j in frac_idx]
                if node["id"] == 0:
                    root = {"z": fmt(s * z), "x": {f"x{j + 1}": fmt(x[j]) for j in nz[:200]},
                            "n_frac": len(frac), "n_nonzero": int(len(nz))}
                if z <= best_z + EPS:
                    rec["status"] = "pruned"
                elif not frac:
                    rec["status"] = "integer"
                    rec["new_best"] = True
                    best_z, best_x = z, x.copy()
                else:
                    rec["status"] = "fractional"
                    # solution entière proche (arrondi par défaut) : donne vite une borne BI réalisable
                    cand = np.where(int_mask, np.floor(x + EPS), x)
                    lo_v = np.array([b_[0] for b_ in node["bounds"]])
                    hi_v = np.array([math.inf if b_[1] is None else b_[1] for b_ in node["bounds"]])
                    ok = bool(np.all(cand >= lo_v - EPS) and np.all(cand <= hi_v + EPS))
                    if ok and A_ub is not None:
                        ok = bool(np.all(A_ub @ cand <= b_ub + EPS))
                    if ok and A_eq is not None:
                        ok = bool(np.all(np.abs(A_eq @ cand - b_eq) <= EPS))
                    if ok:
                        zc = float(cm @ cand)
                        if zc > best_z + EPS:
                            best_z, best_x = zc, cand.copy()
                            rec["heur"] = fmt(s * zc)
                    j = max(frac, key=lambda t: t[1])[0]       # la plus fractionnaire
                    v = x[j]
                    fl = math.floor(v)
                    rec["branch_var"] = f"x{j + 1}"
                    rec["branch_val"] = fmt(v)
                    lo_b = list(node["bounds"]); lo, hi = lo_b[j]
                    lo_b[j] = (lo, float(fl))
                    hi_b = list(node["bounds"])
                    hi_b[j] = (float(fl + 1), hi)
                    left = {"id": next_id, "parent": node["id"], "depth": node["depth"] + 1,
                            "bounds": lo_b, "pz": z, "label": f"x{j + 1} ≤ {fl}"}
                    right = {"id": next_id + 1, "parent": node["id"], "depth": node["depth"] + 1,
                             "bounds": hi_b, "pz": z, "label": f"x{j + 1} ≥ {fl + 1}"}
                    rec["kids"] = [{"id": next_id, "label": left["label"], "bound": fmt(s * z)},
                                   {"id": next_id + 1, "label": right["label"], "bound": fmt(s * z)}]
                    next_id += 2
                    if strategy == "dfs":          # la branche "≤" est explorée en premier
                        push(right); push(left)
                    else:
                        push(left); push(right)
        counts[rec["status"]] += 1

        bnd = max(best_z, pending_bound())
        rec["inc"] = fmt(s * best_z) if best_x is not None else None
        rec["bnd"] = fmt(s * bnd) if math.isfinite(bnd) else None
        if len(steps) < log_limit:
            steps.append(rec)
        if best_x is not None and pending_bound() <= best_z + EPS:
            pending.clear()                         # plus rien à améliorer : arrêt (BS = BI)

    elapsed = round(time.time() - t0, 3)
    if best_x is None:
        return {"status": "infeasible" if status == "optimal" else "limit_nosol",
                "nodes": explored, "steps": steps, "root": root, "counts": counts,
                "time": elapsed, "truncated": explored > len(steps)}
    bnd = max(best_z, pending_bound()) if status == "limit" else best_z
    gap = abs(bnd - best_z) / max(1.0, abs(best_z))
    return {
        "status": status,
        "z": fmt(s * best_z),
        "x": [fmt(v) for v in best_x],
        "bound": fmt(s * bnd),
        "gap": round(100 * gap, 4),
        "nodes": explored,
        "counts": counts,
        "root": root,
        "steps": steps,
        "truncated": explored > len(steps),
        "time": elapsed,
    }


# ----------------------------------------------------------------------------
# TSP (exemple « tournée de livraison » du cours)
# ----------------------------------------------------------------------------
def solve_tsp(D, names=None, max_nodes=200000, log_limit=500, time_limit=30.0):
    """D : matrice des distances (n x n), la ville 0 est le dépôt."""
    t0 = time.time()
    n = len(D)
    names = names or [chr(65 + i) if i < 26 else f"V{i}" for i in range(n)]

    def lower_bound(path, cost):
        cur = path[-1]
        rest = [k for k in range(n) if k not in path]
        if not rest:
            return cost + D[cur][0], []
        detail = [(names[cur], min(D[cur][k] for k in rest))]
        targets = set(rest) | {0}
        for u in rest:
            detail.append((names[u], min(D[u][k] for k in targets if k != u)))
        return cost + sum(d for _, d in detail), detail

    best, best_path = math.inf, None
    steps, explored, counts = [], 0, {"open": 0, "pruned": 0, "complete": 0}
    b0, det0 = lower_bound([0], 0)
    next_id = 1
    stack = [([0], 0, b0, det0, 0, None)]
    root_bound = b0
    timed_out = False

    while stack and explored < max_nodes:
        if time.time() - t0 > time_limit:
            timed_out = True
            break
        path, cost, bnd, det, nid, parent = stack.pop()
        explored += 1
        rec = {"id": nid, "parent": parent, "label": names[path[-1]],
               "path": "→".join(names[k] for k in path), "cost": fmt(cost),
               "bound": fmt(bnd), "detail": [[a, fmt(b)] for a, b in det]}
        if bnd >= best - EPS and best < math.inf:
            rec["status"] = "pruned"
        elif len(path) == n:
            total = cost + D[path[-1]][0]
            rec["path"] += "→" + names[0]
            rec["cost"] = fmt(total)
            rec["status"] = "complete"
            if total < best - EPS:
                best, best_path = total, path + [0]
                rec["new_best"] = True
        else:
            rec["status"] = "open"
            children = []
            for k in range(n):
                if k in path:
                    continue
                c2 = cost + D[path[-1]][k]
                b2, d2 = lower_bound(path + [k], c2)
                children.append((b2, k, path + [k], c2, d2))
            children.sort(key=lambda t: (-t[0], -t[1]))   # pile : plus petite borne (puis ordre alphabétique) en premier
            kids = []
            for b2, k, p2, c2, d2 in children:
                stack.append((p2, c2, b2, d2, next_id, nid))
                kids.append({"id": next_id, "label": names[k], "bound": fmt(b2)})
                next_id += 1
            rec["kids"] = sorted(kids, key=lambda q: q["id"])
        counts[rec["status"]] += 1
        rec["ub"] = fmt(best) if best < math.inf else None
        if len(steps) < log_limit:
            steps.append(rec)

    return {
        "status": "optimal" if not stack and not timed_out else "limit",
        "cost": fmt(best) if best_path else None,
        "tour": [names[k] for k in best_path] if best_path else None,
        "legs": [fmt(D[best_path[i]][best_path[i + 1]]) for i in range(n)] if best_path else None,
        "root_bound": fmt(root_bound),
        "nodes": explored,
        "counts": counts,
        "steps": steps,
        "truncated": explored > len(steps),
        "time": round(time.time() - t0, 3),
        "names": names,
    }


# ============================================================================
# 2. TEXTES : INTERFACE ET COURS (FR / EN / AR)
# ============================================================================
UI = {
    "fr": {
        "title": "Branch & Bound Studio",
        "subtitle": "Optimisation en nombres entiers par séparation et évaluation",
        "tab_milp": "Solveur PLNE", "tab_tsp": "Tournée (TSP)", "tab_course": "Cours",
        "nvars": "Variables (n)", "ncons": "Contraintes (m)", "sense": "Objectif",
        "max": "Maximiser", "min": "Minimiser", "vartype": "Type des variables",
        "integer": "Entière", "binary": "Binaire", "continuous": "Continue", "apply_all": "Appliquer à toutes",
        "strategy": "Exploration", "best": "Meilleure borne", "dfs": "Profondeur", "bfs": "Largeur",
        "max_nodes": "Nœuds max", "time_limit": "Temps max (s)",
        "resize": "Redimensionner la grille", "random": "Générer un problème aléatoire",
        "examples": "Exemples du cours", "ex01": "Exemple 0.1 (production)", "ex12": "Exemple 1.2 (bornes)",
        "ex14": "Exemple 1.4 (arbre)", "solve": "Résoudre", "objective": "Objectif c",
        "type_row": "Type", "rhs": "b", "op": "Signe",
        "model": "Modèle mathématique", "result": "Résultat", "steps": "Étapes de calcul",
        "node": "Nœud", "parent": "Parent", "branch": "Contrainte ajoutée", "status": "Décision",
        "z": "Z (relaxation)", "solution": "Solution de la relaxation", "inc": "Meilleure entière",
        "bnd": "Meilleure borne", "st_fractional": "Fractionnaire → séparation",
        "st_integer": "Entière → mise à jour", "st_infeasible": "Irréalisable → élagué",
        "st_pruned": "Borne dominée → élagué", "st_open": "Ouvert → séparation",
        "st_complete": "Tournée complète", "new_best": "nouvelle meilleure",
        "optimal": "Solution optimale prouvée", "infeasible": "Problème irréalisable",
        "unbounded": "Relaxation non bornée", "limit": "Limite atteinte (meilleure solution trouvée)",
        "limit_nosol": "Limite atteinte sans solution entière",
        "zopt": "Valeur optimale Z*", "nodes": "Nœuds explorés", "time": "Temps (s)", "gap": "Écart (%)",
        "root": "Relaxation à la racine", "nonzero": "Variables non nulles",
        "pdf": "Télécharger le rapport PDF", "truncated": "Seuls les premiers nœuds sont affichés.",
        "ncities": "Villes (dépôt = A)", "dist": "Matrice des distances", "tsp_ex": "Exemple du cours (A, B, C, D)",
        "tour": "Tournée optimale", "cost": "Coût", "bound": "Borne inférieure", "ub": "Meilleure tournée (UB)",
        "path": "Chemin partiel", "tsp_formula": "Borne d'un nœud",
        "nav_problem": "Problème",
        "nav_reason": "Raisonnement",
        "nav_course": "Cours",
        "nav_pdf": "Rapport PDF",
        "lead_problem": "Définissez votre modèle (variables, contraintes, types) ou chargez un exemple, puis lancez la résolution.",
        "lead_reason": "Le modèle, le résultat, le déroulement de l'algorithme et le tableau des nœuds explorés.",
        "lead_course": "Choisissez le sujet que vous voulez réviser.",
        "lead_pdf": "Vérifiez l'aperçu du rapport, puis choisissez de le télécharger ou non.",
        "course_topics": "Sujets du cours",
        "course_pick": "Sélectionnez un sujet dans la liste pour afficher sa définition.",
        "reason_empty": "Aucun résultat pour le moment. Définissez et résolvez d'abord un problème.",
        "go_problem": "Aller au problème",
        "pdf_none": "Aucun rapport disponible : résolvez d'abord un problème.",
        "pdf_dl": "Télécharger le PDF",
        "pdf_skip": "Ne pas télécharger",
        "pdf_again": "Afficher à nouveau l'aperçu",
        "pdf_dismissed": "Aperçu fermé : rien n'a été téléchargé.",
        "pdf_ready": "Aperçu prêt. Téléchargez-le ou fermez-le.",
        "pdf_saved": "Rapport téléchargé.",
        "nav_tree": "Arbre animé",
        "lead_tree": "Suivez l'algorithme étape par étape : chaque nœud apparaît, est évalué puis séparé ou élagué.",
        "tr_open": "Voir l'arbre animé",
        "tr_root": "Racine",
        "tr_play": "Lecture",
        "tr_pause": "Pause",
        "tr_prev": "Précédent",
        "tr_next": "Suivant",
        "tr_first": "Début",
        "tr_last": "Fin",
        "tr_speed": "Vitesse",
        "tr_fit": "Ajuster",
        "tr_zin": "Zoom +",
        "tr_zout": "Zoom −",
        "tr_step": "Étape {k} / {n}",
        "tr_ready": "Prêt. Appuyez sur « Lecture » ou sur « Suivant » pour démarrer l'animation.",
        "tr_done": "Fin de l'exploration.",
        "tr_trunc": "Arbre limité aux {n} premiers nœuds explorés.",
        "lg_current": "Nœud en cours",
        "lg_pending": "En attente",
        "lg_skipped": "Non exploré (borne)",
        "tr_state": "État des bornes",
        "n_root": "Racine : on résout la relaxation linéaire du problème complet.",
        "n_node": "Nœud {id} ({b}) : on résout la relaxation avec cette contrainte ajoutée.",
        "n_fractional": "Z = {z}, solution fractionnaire ({v} = {val}). Séparation : {l}  |  {r}.",
        "n_integer": "Z = {z}, solution entière : nouvelle meilleure solution trouvée.",
        "n_infeasible": "Aucune solution réalisable : on élague cette branche.",
        "n_pruned": "La borne {z} ne peut pas améliorer la meilleure solution entière connue : branche élaguée.",
        "n_heur": "Un arrondi réalisable donne la solution entière Z = {h} (meilleure borne entière mise à jour).",
        "n_t_root": "Départ du dépôt {a} : borne inférieure initiale = {bound}.",
        "n_t_open": "Chemin {p} : coût acquis {c}, borne = {bound} (UB = {ub}). On développe les villes suivantes.",
        "n_t_pruned": "Chemin {p} : borne {bound} ≥ meilleure tournée {ub} : on élague.",
        "n_t_complete": "Tournée complète {p} : coût {c} (UB = {ub}).",
        "n_t_best": "Nouvelle meilleure tournée !",
        "st_skipped": "Non exploré (élagué par la borne)",
        "p_import": "Import / édition en texte",
        "p_apply": "Appliquer le texte",
        "p_file": "Charger un fichier .txt / .csv",
        "p_export": "Mettre à jour depuis la grille",
        "p_text_hint": "Ligne 1 : max ou min. Ligne 2 : coefficients de l'objectif. Ensuite une contrainte par ligne : a1 a2 … an <= b (ou >=, =). Ligne facultative « types integer » (ou binary / continuous, ou une lettre i, b, c par variable).",
        "p_big": "Modèle de {n} variables : la grille est masquée au-delà de 300 variables, utilisez l'éditeur texte ci-dessous.",
        "p_nolimit": "Aucune limite sur le nombre de variables ni de contraintes.",
        "p_text_err": "Format invalide (ligne {l}).",
        "p_applied": "Modèle chargé : {n} variables, {m} contraintes.",
        "c_builtin": "Cours de base",
        "c_mine": "Mes cours",
        "c_add": "Ajouter un cours",
        "c_title": "Titre du cours",
        "c_lang": "Langue du cours",
        "c_all": "Toutes les langues",
        "c_body": "Contenu",
        "c_hint": "Mise en forme : « # Titre », « - liste », « **gras** ». Laissez vide si vous joignez un PDF.",
        "c_file": "Document PDF (facultatif)",
        "c_save": "Enregistrer",
        "c_cancel": "Annuler",
        "c_edit": "Modifier",
        "c_delete": "Supprimer",
        "c_confirm_del": "Supprimer ce cours ?",
        "c_print": "Imprimer",
        "c_preview": "Aperçu PDF",
        "c_dl": "Télécharger PDF",
        "c_dl_all": "Cours complet (PDF)",
        "c_close": "Fermer",
        "c_import": "Importer un fichier texte",
        "c_none_mine": "Aucun cours ajouté pour le moment.",
        "c_pdf_doc": "Document PDF",
        "c_new": "Nouveau cours",
        "c_edit_title": "Modifier le cours",
        "pdf_print": "Imprimer",
        "print_fail": "Impossible d'ouvrir la boîte d'impression ici : le PDF s'ouvre dans un nouvel onglet.",
        "chat_title": "Assistant", "chat_ph": "Posez une question sur la méthode…", "send": "Envoyer",
        "chat_hello": "Bonjour ! Demandez-moi une définition (relaxation, élagage, borne…) ou une explication du dernier résultat.",
        "empty": "Remplissez le modèle puis cliquez sur « Résoudre ».",
        "solving": "Résolution en cours…", "error": "Erreur",
        "pdf_title": "Rapport de résolution par Branch and Bound",
        "pdf_problem": "1. Énoncé du problème", "pdf_method": "2. Méthode et paramètres",
        "pdf_root": "3. Relaxation à la racine", "pdf_steps": "4. Étapes de l'arbre de recherche",
        "pdf_result": "5. Résultat", "pdf_reason": "6. Raisonnement",
        "pdf_principle": "On résout la relaxation linéaire de chaque nœud. Si la solution est fractionnaire, on sépare sur la variable la plus fractionnaire x_j en deux sous-problèmes x_j ≤ ⌊x*⌋ et x_j ≥ ⌈x*⌉. Un nœud est élagué s'il est irréalisable, si sa solution est entière (mise à jour de la meilleure solution) ou si sa borne ne peut pas améliorer la meilleure solution connue.",
        "pdf_tsp_principle": "On fixe progressivement la ville suivante depuis le dépôt A. La borne inférieure d'un nœud vaut la distance déjà parcourue plus la plus petite arête sortante disponible pour chaque ville restant à quitter. Une branche est abandonnée dès que sa borne atteint ou dépasse la meilleure tournée connue (UB).",
        "r_root": "La relaxation de la racine donne Z = {z} avec {k} variable(s) entière(s) fractionnaire(s).",
        "r_root_int": "La relaxation de la racine est déjà entière : elle est optimale.",
        "r_tree": "L'arbre a examiné {n} nœuds : {f} séparés, {i} solutions entières, {u} irréalisables et {p} élagués par borne.",
        "r_opt": "Aucun nœud restant ne peut dépasser Z = {z} : cette solution est optimale (BI = BS).",
        "r_lim": "La limite a été atteinte. Meilleure solution Z = {z}, meilleure borne {b}, écart {g} %.",
        "r_tsp": "Borne à la racine : {b} km. {n} nœuds examinés, {p} branches élaguées. Tournée optimale : {t} pour un coût de {c}.",
        "params": "Stratégie : {s} ; nœuds max : {m} ; temps max : {t} s",
        "size": "{n} variables, {m} contraintes",
    },
    "en": {
        "title": "Branch & Bound Studio",
        "subtitle": "Integer optimization with branch and bound",
        "tab_milp": "ILP solver", "tab_tsp": "Route (TSP)", "tab_course": "Course",
        "nvars": "Variables (n)", "ncons": "Constraints (m)", "sense": "Objective",
        "max": "Maximize", "min": "Minimize", "vartype": "Variable type",
        "integer": "Integer", "binary": "Binary", "continuous": "Continuous", "apply_all": "Apply to all",
        "strategy": "Search", "best": "Best bound", "dfs": "Depth-first", "bfs": "Breadth-first",
        "max_nodes": "Max nodes", "time_limit": "Time limit (s)",
        "resize": "Resize grid", "random": "Generate a random problem",
        "examples": "Course examples", "ex01": "Example 0.1 (production)", "ex12": "Example 1.2 (bounds)",
        "ex14": "Example 1.4 (tree)", "solve": "Solve", "objective": "Objective c",
        "type_row": "Type", "rhs": "b", "op": "Sign",
        "model": "Mathematical model", "result": "Result", "steps": "Calculation steps",
        "node": "Node", "parent": "Parent", "branch": "Added constraint", "status": "Decision",
        "z": "Z (relaxation)", "solution": "Relaxation solution", "inc": "Best integer",
        "bnd": "Best bound", "st_fractional": "Fractional → branch",
        "st_integer": "Integer → update", "st_infeasible": "Infeasible → pruned",
        "st_pruned": "Bound dominated → pruned", "st_open": "Open → branch",
        "st_complete": "Complete tour", "new_best": "new best",
        "optimal": "Proven optimal solution", "infeasible": "Infeasible problem",
        "unbounded": "Unbounded relaxation", "limit": "Limit reached (best solution found)",
        "limit_nosol": "Limit reached without an integer solution",
        "zopt": "Optimal value Z*", "nodes": "Nodes explored", "time": "Time (s)", "gap": "Gap (%)",
        "root": "Root relaxation", "nonzero": "Non-zero variables",
        "pdf": "Download PDF report", "truncated": "Only the first nodes are shown.",
        "ncities": "Cities (depot = A)", "dist": "Distance matrix", "tsp_ex": "Course example (A, B, C, D)",
        "tour": "Optimal tour", "cost": "Cost", "bound": "Lower bound", "ub": "Best tour (UB)",
        "path": "Partial path", "tsp_formula": "Node bound",
        "nav_problem": "Problem",
        "nav_reason": "Reasoning",
        "nav_course": "Course",
        "nav_pdf": "PDF report",
        "lead_problem": "Define your model (variables, constraints, types) or load an example, then run the solver.",
        "lead_reason": "The model, the result, how the algorithm unfolded and the table of explored nodes.",
        "lead_course": "Pick the topic you want to review.",
        "lead_pdf": "Check the report preview, then choose whether to download it.",
        "course_topics": "Course topics",
        "course_pick": "Select a topic from the list to see its definition.",
        "reason_empty": "No result yet. Define and solve a problem first.",
        "go_problem": "Go to the problem",
        "pdf_none": "No report available: solve a problem first.",
        "pdf_dl": "Download PDF",
        "pdf_skip": "Don't download",
        "pdf_again": "Show the preview again",
        "pdf_dismissed": "Preview closed: nothing was downloaded.",
        "pdf_ready": "Preview ready. Download it or close it.",
        "pdf_saved": "Report downloaded.",
        "nav_tree": "Animated tree",
        "lead_tree": "Follow the algorithm step by step: each node appears, is evaluated, then branched or pruned.",
        "tr_open": "View the animated tree",
        "tr_root": "Root",
        "tr_play": "Play",
        "tr_pause": "Pause",
        "tr_prev": "Previous",
        "tr_next": "Next",
        "tr_first": "Start",
        "tr_last": "End",
        "tr_speed": "Speed",
        "tr_fit": "Fit",
        "tr_zin": "Zoom +",
        "tr_zout": "Zoom −",
        "tr_step": "Step {k} / {n}",
        "tr_ready": "Ready. Press “Play” or “Next” to start the animation.",
        "tr_done": "Exploration finished.",
        "tr_trunc": "Tree limited to the first {n} explored nodes.",
        "lg_current": "Current node",
        "lg_pending": "Pending",
        "lg_skipped": "Not explored (bound)",
        "tr_state": "Bounds status",
        "n_root": "Root: we solve the linear relaxation of the full problem.",
        "n_node": "Node {id} ({b}): we solve the relaxation with this added constraint.",
        "n_fractional": "Z = {z}, fractional solution ({v} = {val}). Branching: {l}  |  {r}.",
        "n_integer": "Z = {z}, integer solution: new best solution found.",
        "n_infeasible": "No feasible solution: this branch is pruned.",
        "n_pruned": "The bound {z} cannot improve the best known integer solution: branch pruned.",
        "n_heur": "A feasible rounding gives the integer solution Z = {h} (best integer value updated).",
        "n_t_root": "Starting from depot {a}: initial lower bound = {bound}.",
        "n_t_open": "Path {p}: cost so far {c}, bound = {bound} (UB = {ub}). We expand the next cities.",
        "n_t_pruned": "Path {p}: bound {bound} ≥ best tour {ub}: pruned.",
        "n_t_complete": "Complete tour {p}: cost {c} (UB = {ub}).",
        "n_t_best": "New best tour!",
        "st_skipped": "Not explored (pruned by bound)",
        "p_import": "Text import / editor",
        "p_apply": "Apply text",
        "p_file": "Load a .txt / .csv file",
        "p_export": "Refresh from the grid",
        "p_text_hint": "Line 1: max or min. Line 2: objective coefficients. Then one constraint per line: a1 a2 … an <= b (or >=, =). Optional line “types integer” (or binary / continuous, or one letter i, b, c per variable).",
        "p_big": "Model with {n} variables: the grid is hidden above 300 variables, use the text editor below.",
        "p_nolimit": "No limit on the number of variables or constraints.",
        "p_text_err": "Invalid format (line {l}).",
        "p_applied": "Model loaded: {n} variables, {m} constraints.",
        "c_builtin": "Core course",
        "c_mine": "My courses",
        "c_add": "Add a course",
        "c_title": "Course title",
        "c_lang": "Course language",
        "c_all": "All languages",
        "c_body": "Content",
        "c_hint": "Formatting: “# Heading”, “- list”, “**bold**”. Leave empty if you attach a PDF.",
        "c_file": "PDF document (optional)",
        "c_save": "Save",
        "c_cancel": "Cancel",
        "c_edit": "Edit",
        "c_delete": "Delete",
        "c_confirm_del": "Delete this course?",
        "c_print": "Print",
        "c_preview": "PDF preview",
        "c_dl": "Download PDF",
        "c_dl_all": "Full course (PDF)",
        "c_close": "Close",
        "c_import": "Import a text file",
        "c_none_mine": "No course added yet.",
        "c_pdf_doc": "PDF document",
        "c_new": "New course",
        "c_edit_title": "Edit course",
        "pdf_print": "Print",
        "print_fail": "The print dialog can't be opened here: the PDF opens in a new tab.",
        "chat_title": "Assistant", "chat_ph": "Ask a question about the method…", "send": "Send",
        "chat_hello": "Hello! Ask me for a definition (relaxation, pruning, bound…) or an explanation of the last result.",
        "empty": "Fill in the model, then click “Solve”.",
        "solving": "Solving…", "error": "Error",
        "pdf_title": "Branch and Bound solution report",
        "pdf_problem": "1. Problem statement", "pdf_method": "2. Method and parameters",
        "pdf_root": "3. Root relaxation", "pdf_steps": "4. Search tree steps",
        "pdf_result": "5. Result", "pdf_reason": "6. Reasoning",
        "pdf_principle": "The linear relaxation of each node is solved. If the solution is fractional, we branch on the most fractional variable x_j into two subproblems x_j ≤ ⌊x*⌋ and x_j ≥ ⌈x*⌉. A node is pruned if it is infeasible, if its solution is integer (the incumbent is updated), or if its bound cannot improve the best known solution.",
        "pdf_tsp_principle": "The next city is fixed step by step from depot A. A node's lower bound is the distance already travelled plus the smallest available outgoing edge of each city still to leave. A branch is dropped as soon as its bound reaches or exceeds the best known tour (UB).",
        "r_root": "The root relaxation gives Z = {z} with {k} fractional integer variable(s).",
        "r_root_int": "The root relaxation is already integer, so it is optimal.",
        "r_tree": "The tree examined {n} nodes: {f} branched, {i} integer solutions, {u} infeasible and {p} pruned by bound.",
        "r_opt": "No remaining node can beat Z = {z}: this solution is optimal (lower bound = upper bound).",
        "r_lim": "The limit was reached. Best solution Z = {z}, best bound {b}, gap {g} %.",
        "r_tsp": "Root bound: {b}. {n} nodes examined, {p} branches pruned. Optimal tour: {t} with cost {c}.",
        "params": "Strategy: {s}; max nodes: {m}; time limit: {t} s",
        "size": "{n} variables, {m} constraints",
    },
    "ar": {
        "title": "استوديو التفرع والتقييد",
        "subtitle": "الأمثلة بالأعداد الصحيحة بطريقة الفصل والتقييم",
        "tab_milp": "حلّال البرمجة الصحيحة", "tab_tsp": "الجولة (TSP)", "tab_course": "الدرس",
        "nvars": "المتغيرات (n)", "ncons": "القيود (m)", "sense": "الهدف",
        "max": "تعظيم", "min": "تصغير", "vartype": "نوع المتغيرات",
        "integer": "صحيح", "binary": "ثنائي", "continuous": "مستمر", "apply_all": "تطبيق على الكل",
        "strategy": "الاستكشاف", "best": "أفضل حد", "dfs": "بالعمق", "bfs": "بالعرض",
        "max_nodes": "أقصى عدد للعقد", "time_limit": "الوقت الأقصى (ث)",
        "resize": "تغيير حجم الجدول", "random": "توليد مسألة عشوائية",
        "examples": "أمثلة الدرس", "ex01": "المثال 0.1 (الإنتاج)", "ex12": "المثال 1.2 (الحدود)",
        "ex14": "المثال 1.4 (الشجرة)", "solve": "حلّ", "objective": "الهدف c",
        "type_row": "النوع", "rhs": "b", "op": "الإشارة",
        "model": "النموذج الرياضي", "result": "النتيجة", "steps": "خطوات الحساب",
        "node": "العقدة", "parent": "الأصل", "branch": "القيد المضاف", "status": "القرار",
        "z": "Z (الاسترخاء)", "solution": "حل الاسترخاء", "inc": "أفضل حل صحيح",
        "bnd": "أفضل حد", "st_fractional": "كسري ← تفرع",
        "st_integer": "صحيح ← تحديث", "st_infeasible": "غير ممكن ← حذف",
        "st_pruned": "حد غير مفيد ← حذف", "st_open": "مفتوح ← تفرع",
        "st_complete": "جولة كاملة", "new_best": "أفضل جديد",
        "optimal": "حل أمثل مُثبت", "infeasible": "مسألة غير ممكنة",
        "unbounded": "استرخاء غير محدود", "limit": "تم بلوغ الحد (أفضل حل موجود)",
        "limit_nosol": "تم بلوغ الحد دون حل صحيح",
        "zopt": "القيمة المثلى *Z", "nodes": "العقد المستكشفة", "time": "الوقت (ث)", "gap": "الفجوة (%)",
        "root": "استرخاء الجذر", "nonzero": "المتغيرات غير المنعدمة",
        "pdf": "تنزيل تقرير PDF", "truncated": "تُعرض العقد الأولى فقط.",
        "ncities": "المدن (المستودع = A)", "dist": "مصفوفة المسافات", "tsp_ex": "مثال الدرس (A, B, C, D)",
        "tour": "الجولة المثلى", "cost": "التكلفة", "bound": "الحد الأدنى", "ub": "أفضل جولة (UB)",
        "path": "المسار الجزئي", "tsp_formula": "حد العقدة",
        "nav_problem": "المسألة",
        "nav_reason": "الاستدلال",
        "nav_course": "الدرس",
        "nav_pdf": "تقرير PDF",
        "lead_problem": "عرّف نموذجك (المتغيرات والقيود والأنواع) أو حمّل مثالاً ثم شغّل الحل.",
        "lead_reason": "النموذج والنتيجة وسير الخوارزمية وجدول العقد المستكشفة.",
        "lead_course": "اختر الموضوع الذي تريد مراجعته.",
        "lead_pdf": "تحقق من معاينة التقرير ثم اختر تنزيله أو عدم تنزيله.",
        "course_topics": "مواضيع الدرس",
        "course_pick": "اختر موضوعاً من القائمة لعرض تعريفه.",
        "reason_empty": "لا توجد نتيجة بعد. عرّف مسألة وحلّها أولاً.",
        "go_problem": "الذهاب إلى المسألة",
        "pdf_none": "لا يوجد تقرير: حلّ مسألة أولاً.",
        "pdf_dl": "تنزيل PDF",
        "pdf_skip": "عدم التنزيل",
        "pdf_again": "عرض المعاينة مرة أخرى",
        "pdf_dismissed": "أُغلقت المعاينة: لم يتم تنزيل أي شيء.",
        "pdf_ready": "المعاينة جاهزة. نزّلها أو أغلقها.",
        "pdf_saved": "تم تنزيل التقرير.",
        "nav_tree": "الشجرة المتحركة",
        "lead_tree": "تابع الخوارزمية خطوة بخطوة: تظهر كل عقدة ثم تُقيَّم ثم تُفصل أو تُقلَّم.",
        "tr_open": "عرض الشجرة المتحركة",
        "tr_root": "الجذر",
        "tr_play": "تشغيل",
        "tr_pause": "إيقاف مؤقت",
        "tr_prev": "السابق",
        "tr_next": "التالي",
        "tr_first": "البداية",
        "tr_last": "النهاية",
        "tr_speed": "السرعة",
        "tr_fit": "ملاءمة",
        "tr_zin": "تكبير +",
        "tr_zout": "تصغير −",
        "tr_step": "الخطوة {k} / {n}",
        "tr_ready": "جاهز. اضغط «تشغيل» أو «التالي» لبدء الحركة.",
        "tr_done": "انتهى الاستكشاف.",
        "tr_trunc": "الشجرة محدودة بأول {n} عقدة مستكشفة.",
        "lg_current": "العقدة الحالية",
        "lg_pending": "في الانتظار",
        "lg_skipped": "غير مستكشفة (الحد)",
        "tr_state": "حالة الحدود",
        "n_root": "الجذر: نحلّ الاسترخاء الخطي للمسألة كاملة.",
        "n_node": "العقدة {id} ({b}): نحلّ الاسترخاء مع هذا القيد المضاف.",
        "n_fractional": "Z = {z}، حل كسري ({v} = {val}). التفرع: {l}  |  {r}.",
        "n_integer": "Z = {z}، حل صحيح: تم العثور على أفضل حل جديد.",
        "n_infeasible": "لا يوجد حل ممكن: يُحذف هذا الفرع.",
        "n_pruned": "الحد {z} لا يمكنه تحسين أفضل حل صحيح معروف: يُحذف الفرع.",
        "n_heur": "تقريب ممكن يعطي الحل الصحيح Z = {h} (تم تحديث أفضل قيمة صحيحة).",
        "n_t_root": "الانطلاق من المستودع {a}: الحد الأدنى الابتدائي = {bound}.",
        "n_t_open": "المسار {p}: التكلفة المقطوعة {c}، الحد = {bound} (UB = {ub}). نوسّع المدن التالية.",
        "n_t_pruned": "المسار {p}: الحد {bound} ≥ أفضل جولة {ub}: يُحذف.",
        "n_t_complete": "جولة كاملة {p}: التكلفة {c} (UB = {ub}).",
        "n_t_best": "أفضل جولة جديدة!",
        "st_skipped": "غير مستكشفة (حُذفت بالحد)",
        "p_import": "استيراد / تحرير نصي",
        "p_apply": "تطبيق النص",
        "p_file": "تحميل ملف .txt / .csv",
        "p_export": "تحديث من الجدول",
        "p_text_hint": "السطر 1: max أو min. السطر 2: معاملات الهدف. ثم قيد في كل سطر: a1 a2 … an <= b (أو >= ، =). سطر اختياري «types integer» (أو binary / continuous، أو حرف i أو b أو c لكل متغير).",
        "p_big": "نموذج من {n} متغيراً: يُخفى الجدول بعد 300 متغير، استعمل المحرر النصي أدناه.",
        "p_nolimit": "لا حدّ لعدد المتغيرات أو القيود.",
        "p_text_err": "تنسيق غير صالح (السطر {l}).",
        "p_applied": "تم تحميل النموذج: {n} متغيراً، {m} قيداً.",
        "c_builtin": "الدروس الأساسية",
        "c_mine": "دروسي",
        "c_add": "إضافة درس",
        "c_title": "عنوان الدرس",
        "c_lang": "لغة الدرس",
        "c_all": "كل اللغات",
        "c_body": "المحتوى",
        "c_hint": "التنسيق: «# عنوان»، «- قائمة»، «**غامق**». اتركه فارغاً إذا أرفقت ملف PDF.",
        "c_file": "مستند PDF (اختياري)",
        "c_save": "حفظ",
        "c_cancel": "إلغاء",
        "c_edit": "تعديل",
        "c_delete": "حذف",
        "c_confirm_del": "حذف هذا الدرس؟",
        "c_print": "طباعة",
        "c_preview": "معاينة PDF",
        "c_dl": "تنزيل PDF",
        "c_dl_all": "الدرس الكامل (PDF)",
        "c_close": "إغلاق",
        "c_import": "استيراد ملف نصي",
        "c_none_mine": "لم تُضف أي دروس بعد.",
        "c_pdf_doc": "مستند PDF",
        "c_new": "درس جديد",
        "c_edit_title": "تعديل الدرس",
        "pdf_print": "طباعة",
        "print_fail": "تعذّر فتح نافذة الطباعة هنا: يُفتح ملف PDF في تبويب جديد.",
        "chat_title": "المساعد", "chat_ph": "اطرح سؤالاً حول الطريقة…", "send": "إرسال",
        "chat_hello": "مرحباً! اسألني عن تعريف (الاسترخاء، التقليم، الحد…) أو عن شرح آخر نتيجة.",
        "empty": "املأ النموذج ثم انقر على «حلّ».",
        "solving": "جارٍ الحل…", "error": "خطأ",
        "pdf_title": "تقرير الحل بطريقة التفرع والتقييد",
        "pdf_problem": "1. نص المسألة", "pdf_method": "2. الطريقة والمعاملات",
        "pdf_root": "3. استرخاء الجذر", "pdf_steps": "4. خطوات شجرة البحث",
        "pdf_result": "5. النتيجة", "pdf_reason": "6. الاستدلال",
        "pdf_principle": "نحلّ الاسترخاء الخطي لكل عقدة. إذا كان الحل كسرياً نفصل على المتغير الأكثر كسرية إلى مسألتين جزئيتين: الحد الأعلى هو الجزء الصحيح الأدنى، والحد الأدنى هو الجزء الصحيح الأعلى. تُحذف العقدة إذا كانت غير ممكنة، أو إذا كان حلها صحيحاً (مع تحديث أفضل حل)، أو إذا كان حدها لا يحسّن أفضل حل معروف.",
        "pdf_tsp_principle": "نثبّت المدينة التالية تدريجياً انطلاقاً من المستودع A. الحد الأدنى للعقدة يساوي المسافة المقطوعة مضافاً إليها أصغر حافة خارجة متاحة لكل مدينة لم تُغادر بعد. نتخلى عن الفرع بمجرد أن يبلغ حده أو يتجاوز أفضل جولة معروفة.",
        "r_root": "يعطي استرخاء الجذر Z = {z} مع {k} متغير(ات) صحيحة ذات قيمة كسرية.",
        "r_root_int": "استرخاء الجذر صحيح أصلاً، فهو إذن أمثل.",
        "r_tree": "فحصت الشجرة {n} عقدة: {f} تفرعت، {i} حلول صحيحة، {u} غير ممكنة و{p} حُذفت بالحد.",
        "r_opt": "لا يمكن لأي عقدة متبقية أن تتجاوز Z = {z}: هذا الحل أمثل (الحد الأدنى = الحد الأعلى).",
        "r_lim": "تم بلوغ الحد. أفضل حل Z = {z}، أفضل حد {b}، الفجوة {g} %.",
        "r_tsp": "حد الجذر: {b}. فُحصت {n} عقدة وحُذف {p} فرعاً. الجولة المثلى: {t} بتكلفة {c}.",
        "params": "الاستراتيجية: {s} ؛ أقصى عدد للعقد: {m} ؛ الوقت الأقصى: {t} ث",
        "size": "{n} متغيرات، {m} قيود",
    },
}

# Chaque entrée : mots-clés (toutes langues, sans accents) + titre et texte par langue.
COURSE = [
    {"key": ["plne", "olne", "nombres entiers", "integer programming", "ilp", "milp", "definition", "تعريف", "الصحيحة"],
     "fr": ("Optimisation linéaire en nombres entiers", "On optimise une fonction linéaire cᵀx sous des contraintes Ax ≤ b, avec certaines ou toutes les variables entières (x ∈ ℤⁿ). Si seules certaines le sont, on parle de programme mixte (MILP / PLVM)."),
     "en": ("Integer linear programming", "We optimize a linear function cᵀx subject to Ax ≤ b, where some or all variables must be integers (x ∈ ℤⁿ). When only some are, it is a mixed-integer program (MILP)."),
     "ar": ("البرمجة الخطية بالأعداد الصحيحة", "نُؤمثل دالة خطية cᵀx تحت القيود Ax ≤ b مع اشتراط أن تكون بعض المتغيرات أو كلها صحيحة. إذا كان بعضها فقط صحيحاً نسميها برمجة مختلطة (MILP).")},
    {"key": ["relaxation", "relax", "استرخاء"],
     "fr": ("Relaxation linéaire", "On remplace x ∈ ℤⁿ par x ∈ ℝⁿ. Le programme obtenu se résout par le simplexe et fournit une borne : supérieure en maximisation, inférieure en minimisation. Sa solution peut être fractionnaire."),
     "en": ("Linear relaxation", "Replace x ∈ ℤⁿ by x ∈ ℝⁿ. The resulting LP is solved by simplex and gives a bound: an upper bound when maximizing, a lower bound when minimizing. Its solution may be fractional."),
     "ar": ("الاسترخاء الخطي", "نستبدل شرط x ∈ ℤⁿ بـ x ∈ ℝⁿ. يُحل البرنامج الناتج بالسمبلكس ويعطي حداً: أعلى في التعظيم وأدنى في التصغير. قد يكون حله كسرياً.")},
    {"key": ["branch and bound", "separation et evaluation", "principe", "methode", "algorithme", "التفرع", "الطريقة"],
     "fr": ("Branch and Bound", "1) Résoudre la relaxation. 2) Si la solution est entière, elle est optimale pour ce nœud. 3) Sinon choisir une variable fractionnaire et créer deux sous-problèmes. 4) Répéter en élaguant les nœuds inutiles jusqu'à ce que la liste soit vide ou que BS = BI."),
     "en": ("Branch and Bound", "1) Solve the relaxation. 2) If the solution is integer, it is optimal for that node. 3) Otherwise pick a fractional variable and create two subproblems. 4) Repeat, pruning useless nodes, until the list is empty or upper bound = lower bound."),
     "ar": ("التفرع والتقييد", "1) حلّ الاسترخاء. 2) إذا كان الحل صحيحاً فهو أمثل لهذه العقدة. 3) وإلا نختار متغيراً كسرياً وننشئ مسألتين جزئيتين. 4) نكرر مع حذف العقد غير المفيدة حتى تفرغ القائمة أو يتساوى الحدان.")},
    {"key": ["separation", "branching", "brancher", "separer", "تفرع", "فصل"],
     "fr": ("Séparation (branching)", "Pour une variable x_j de valeur fractionnaire x*, on crée x_j ≤ ⌊x*⌋ et x_j ≥ ⌈x*⌉. Les deux ensembles sont disjoints et ne perdent aucune solution entière. L'application choisit la variable la plus fractionnaire."),
     "en": ("Branching", "For a variable x_j with fractional value x*, create x_j ≤ ⌊x*⌋ and x_j ≥ ⌈x*⌉. Both sets are disjoint and lose no integer solution. The app branches on the most fractional variable."),
     "ar": ("الفصل (التفرع)", "لمتغير x_j قيمته كسرية x* ننشئ x_j ≤ ⌊x*⌋ و x_j ≥ ⌈x*⌉. المجموعتان منفصلتان ولا تفقدان أي حل صحيح. يختار التطبيق المتغير الأكثر كسرية.")},
    {"key": ["borne", "bound", "bs", "bi", "encadrement", "evaluation", "bounding", "حد", "الحدود", "تقييم"],
     "fr": ("Bornes BS et BI", "En maximisation, la relaxation donne une borne supérieure BS et la meilleure solution entière connue une borne inférieure BI : BI ≤ Z* ≤ BS. La méthode réduit cet écart jusqu'à BS = BI."),
     "en": ("Upper and lower bounds", "When maximizing, the relaxation gives an upper bound and the best known integer solution a lower bound: LB ≤ Z* ≤ UB. The method closes this gap until UB = LB."),
     "ar": ("الحدّان الأعلى والأدنى", "في التعظيم يعطي الاسترخاء حداً أعلى ويعطي أفضل حل صحيح معروف حداً أدنى: الأدنى ≤ *Z ≤ الأعلى. تُضيّق الطريقة هذه الفجوة حتى يتساوى الحدان.")},
    {"key": ["elagage", "pruning", "prune", "couper", "elimine", "تقليم", "حذف"],
     "fr": ("Élagage (pruning)", "Un nœud est abandonné si : il est irréalisable ; sa solution est entière (on met à jour BI) ; ou sa borne Zᵢ ≤ BI, donc il ne peut pas faire mieux que la solution courante."),
     "en": ("Pruning", "A node is dropped if: it is infeasible; its solution is integer (the incumbent is updated); or its bound Zᵢ ≤ incumbent, so it cannot do better than the current solution."),
     "ar": ("التقليم", "تُترك العقدة إذا: كانت غير ممكنة؛ أو كان حلها صحيحاً (مع تحديث أفضل حل)؛ أو كان حدها لا يتجاوز أفضل حل حالي.")},
    {"key": ["strategie", "exploration", "profondeur", "largeur", "dfs", "bfs", "best-first", "meilleure borne", "استكشاف", "عمق", "عرض"],
     "fr": ("Stratégies d'exploration", "Profondeur : trouve vite des solutions entières, peu de mémoire. Largeur : explore niveau par niveau. Meilleure borne : traite d'abord le nœud le plus prometteur, souvent le moins de nœuds au total."),
     "en": ("Search strategies", "Depth-first finds integer solutions quickly with little memory. Breadth-first explores level by level. Best-bound processes the most promising node first and often explores the fewest nodes."),
     "ar": ("استراتيجيات الاستكشاف", "بالعمق: يجد حلولاً صحيحة بسرعة بذاكرة قليلة. بالعرض: يستكشف مستوى بعد مستوى. أفضل حد: يعالج العقدة الواعدة أولاً وغالباً بأقل عدد من العقد.")},
    {"key": ["coupe", "gomory", "cutting", "branch and cut", "قطع"],
     "fr": ("Coupes planes", "On ajoute des contraintes (coupes de Gomory par exemple) qui éliminent la solution fractionnaire sans exclure de solution entière. Combinées au Branch and Bound, elles forment le Branch and Cut des solveurs modernes."),
     "en": ("Cutting planes", "Add constraints (such as Gomory cuts) that remove the fractional solution without excluding any integer solution. Combined with branch and bound, they give the branch and cut used by modern solvers."),
     "ar": ("المستويات القاطعة", "نضيف قيوداً (مثل قطوع غوموري) تزيل الحل الكسري دون استبعاد أي حل صحيح. ومع التفرع والتقييد تشكّل طريقة Branch and Cut المستعملة في الحلّالات الحديثة.")},
    {"key": ["heuristique", "heuristic", "glouton", "metaheuristique", "recuit", "genetique", "استدلالية"],
     "fr": ("Méthodes heuristiques", "Gloutonnes, recherche locale, recuit simulé, algorithmes génétiques : elles donnent vite de bonnes solutions pour les grands problèmes, sans garantie d'optimalité."),
     "en": ("Heuristics", "Greedy, local search, simulated annealing, genetic algorithms: they quickly give good solutions to large problems, without an optimality guarantee."),
     "ar": ("الطرق الاستدلالية", "الجشعة، البحث المحلي، التلدين المحاكى، الخوارزميات الجينية: تعطي بسرعة حلولاً جيدة للمسائل الكبيرة دون ضمان الأمثلية.")},
    {"key": ["binaire", "binary", "mixte", "mixed", "0-1", "ثنائي", "مختلط"],
     "fr": ("Cas particuliers", "Programmation pure (toutes entières), binaire (0 ou 1 : choisir ou non un projet, un itinéraire) et mixte (certaines continues). L'application gère les trois via la ligne « Type »."),
     "en": ("Special cases", "Pure (all integer), binary (0 or 1: choose a project or route or not) and mixed (some continuous). The app handles all three through the “Type” row."),
     "ar": ("حالات خاصة", "برمجة صحيحة بحتة، ثنائية (0 أو 1: اختيار مشروع أو مسار أم لا)، ومختلطة (بعض المتغيرات مستمرة). يعالج التطبيق الحالات الثلاث عبر سطر «النوع».")},
    {"key": ["tsp", "voyageur", "tournee", "itineraire", "salesman", "route", "livraison", "جولة", "البائع"],
     "fr": ("TSP par Branch and Bound", "On fixe la ville suivante depuis le dépôt. Borne d'un nœud = distance parcourue + plus petite arête sortante disponible de chaque ville restant à quitter. On élague dès que la borne ≥ meilleure tournée (UB)."),
     "en": ("TSP with branch and bound", "Fix the next city from the depot. Node bound = distance travelled + smallest available outgoing edge of each city still to leave. Prune as soon as the bound ≥ best tour (UB)."),
     "ar": ("مسألة البائع المتجول", "نثبّت المدينة التالية انطلاقاً من المستودع. حد العقدة = المسافة المقطوعة + أصغر حافة خارجة متاحة لكل مدينة لم تُغادر. نحذف الفرع عندما يبلغ حده أفضل جولة.")},
    {"key": ["np", "difficile", "complexite", "hard", "complexity", "صعب", "تعقيد"],
     "fr": ("Difficulté", "L'ensemble admissible est discret et le simplexe ne garantit pas de solution entière. Ces problèmes sont NP-difficiles : le nombre de nœuds peut croître exponentiellement, d'où l'importance des bornes et d'une bonne modélisation."),
     "en": ("Difficulty", "The feasible set is discrete and simplex does not guarantee integer solutions. These problems are NP-hard: the number of nodes can grow exponentially, hence the importance of good bounds and modelling."),
     "ar": ("الصعوبة", "مجموعة الحلول متقطعة ولا تضمن السمبلكس حلاً صحيحاً. هذه المسائل NP-صعبة: قد يتزايد عدد العقد أسياً، ومن هنا أهمية الحدود والنمذجة الجيدة.")},
]


# ============================================================================
# 3. CHATBOT
# ============================================================================
LANG_NAMES = {"fr": "français", "en": "English", "ar": "العربية"}

HELP = {
    "fr": "Utilisation : choisissez n et m, remplissez la grille (ou générez un problème aléatoire), choisissez la stratégie puis « Résoudre ». Les étapes s'affichent sous le modèle et le bouton PDF exporte le rapport.",
    "en": "How to use: choose n and m, fill the grid (or generate a random problem), pick a strategy, then “Solve”. The steps appear below the model and the PDF button exports the report.",
    "ar": "طريقة الاستعمال: اختر n و m، املأ الجدول (أو ولّد مسألة عشوائية)، اختر الاستراتيجية ثم «حلّ». تظهر الخطوات تحت النموذج ويصدّر زر PDF التقرير.",
}
FALLBACK = {
    "fr": "Je n'ai pas trouvé de réponse précise. Essayez un de ces sujets : ",
    "en": "I couldn't find a precise answer. Try one of these topics: ",
    "ar": "لم أجد إجابة دقيقة. جرّب أحد هذه المواضيع: ",
}
NO_RESULT = {
    "fr": "Aucun problème n'a encore été résolu.",
    "en": "No problem has been solved yet.",
    "ar": "لم تُحل أي مسألة بعد.",
}


def _norm(s):
    s = unicodedata.normalize("NFD", s.lower())
    return "".join(ch for ch in s if unicodedata.category(ch) != "Mn")


def _result_summary(ctx, lang):
    if not ctx:
        return NO_RESULT[lang]
    t = UI[lang]
    if ctx.get("kind") == "tsp":
        return f"{t['tour']} : {' → '.join(ctx.get('tour') or [])} — {t['cost']} = {ctx.get('cost')} ; {t['nodes']} = {ctx.get('nodes')}."
    parts = [f"{t.get(ctx.get('status'), ctx.get('status'))}.", f"{t['zopt']} = {ctx.get('z')}",
             f"{t['nodes']} = {ctx.get('nodes')}"]
    if ctx.get("nonzero"):
        parts.append(f"{t['nonzero']} : {ctx['nonzero']}")
    return " ; ".join(parts)


def _rule_based(msg, lang, ctx):
    m = _norm(msg)
    if any(k in m for k in ["resultat", "result", "dernier", "last", "نتيجة"]):
        return _result_summary(ctx, lang)
    best, score = None, 0
    for entry in COURSE:
        sc = sum(len(k) for k in entry["key"] if _norm(k) in m)
        if sc > score:
            best, score = entry, sc
    if best:
        title, text = best[lang]
        return f"{title} — {text}"
    if any(k in m for k in ["aide", "help", "comment", "how", "utiliser", "مساعدة", "كيف"]):
        return HELP[lang]
    if any(k in m for k in ["bonjour", "salut", "hello", "hi", "مرحبا", "السلام"]):
        return UI[lang]["chat_hello"]
    return FALLBACK[lang] + ", ".join(e[lang][0] for e in COURSE)


def _claude(history, lang, ctx):
    import anthropic  # importé seulement si la clé est disponible

    course = "\n".join(f"- {e['fr'][0]}: {e['fr'][1]}" for e in COURSE)
    system = (
        "Tu es l'assistant pédagogique d'une application de Branch and Bound "
        "(cours M1 ISI, optimisation en nombres entiers). Réponds brièvement, "
        f"clairement et uniquement en {LANG_NAMES[lang]}.\n\nRésumé du cours :\n{course}\n\n"
        f"Dernier résultat calculé par l'application : {ctx or 'aucun'}"
    )
    client = anthropic.Anthropic()
    resp = client.messages.create(
        model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5"),
        max_tokens=700,
        system=system,
        messages=history[-10:],
    )
    return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")


def answer(history, lang="fr", ctx=None):
    """history : [{"role": "user"|"assistant", "content": str}, ...]"""
    lang = lang if lang in UI else "fr"
    if os.getenv("ANTHROPIC_API_KEY"):
        try:
            return _claude(history, lang, ctx), "claude"
        except Exception:  # repli silencieux sur le moteur local
            pass
    return _rule_based(history[-1]["content"], lang, ctx), "local"


# ============================================================================
# 4. RAPPORT PDF
# ============================================================================
FONT_CANDIDATES = [
    os.path.join(os.path.dirname(__file__), "fonts", "DejaVuSans.ttf"),
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial.ttf",
]
FONT = "Helvetica"
for path in FONT_CANDIDATES:
    if os.path.exists(path):
        pdfmetrics.registerFont(TTFont("AppFont", path))
        FONT = "AppFont"
        break

try:
    import arabic_reshaper
    from bidi.algorithm import get_display
except ImportError:  # sans ces paquets l'arabe s'affiche non lié
    arabic_reshaper = get_display = None

INK, ACCENT, RULE = colors.HexColor("#1d2b3a"), colors.HexColor("#0f6e6e"), colors.HexColor("#c9d3dc")


class Report:
    def __init__(self, lang):
        self.lang = lang if lang in UI else "fr"
        self.t = UI[self.lang]
        rtl = self.lang == "ar"
        align = TA_RIGHT if rtl else TA_LEFT
        self.body = ParagraphStyle("b", fontName=FONT, fontSize=10, leading=14, alignment=align, textColor=INK)
        self.h1 = ParagraphStyle("h1", parent=self.body, fontSize=17, leading=22, textColor=ACCENT, spaceAfter=4)
        self.h2 = ParagraphStyle("h2", parent=self.body, fontSize=12.5, leading=17, textColor=ACCENT,
                                 spaceBefore=12, spaceAfter=4)
        self.math = ParagraphStyle("m", parent=self.body, alignment=TA_LEFT, fontSize=9.5, leftIndent=12, spaceAfter=3)
        self.cell = ParagraphStyle("c", parent=self.body, fontSize=7.5, leading=9.5, alignment=TA_LEFT)
        self.flow = []

    # Texte traduit (mise en forme arabe si besoin)
    def tx(self, s):
        return escape(self.shape(s))

    def shape(self, s):
        s = str(s)
        if FONT == "Helvetica":
            s = s.replace("≤", "<=").replace("≥", ">=").replace("→", "->").replace("⌊", "floor(").replace("⌋", ")").replace("⌈", "ceil(").replace("⌉", ")")
        if self.lang == "ar" and arabic_reshaper:
            s = get_display(arabic_reshaper.reshape(s))
        return s

    def p(self, s, style=None):
        style = style or self.body
        if self.lang == "ar" and arabic_reshaper:
            # bidi ligne par ligne : sinon l'ordre des lignes s'inverse au retour à la ligne
            width = int(95 * 10 / style.fontSize)
            lines = textwrap.wrap(str(s), width) or [""]
            self.flow.append(Paragraph("<br/>".join(self.tx(x) for x in lines), style))
        else:
            self.flow.append(Paragraph(self.tx(s), style))

    def m(self, s):  # ligne mathématique : toujours gauche → droite, sans transformation bidi
        if FONT == "Helvetica":
            s = s.replace("≤", "<=").replace("≥", ">=").replace("∈", "in").replace("→", "->")
        self.flow.append(Paragraph(escape(s), self.math))

    def table(self, header, rows, widths):
        data = [[Paragraph(self.tx(h), self.cell) for h in header]]
        data += [[Paragraph(escape(str(v if v is not None else "—")), self.cell) for v in r] for r in rows]
        tb = Table(data, colWidths=widths, repeatRows=1)
        tb.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e4eef0")),
            ("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]))
        self.flow.append(tb)

    def build(self):
        buf = io.BytesIO()
        doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm,
                                topMargin=1.5 * cm, bottomMargin=1.5 * cm, title=self.t["pdf_title"])
        doc.build(self.flow)
        return buf.getvalue()


def milp_pdf(problem, res, lang):
    r = Report(lang)
    t = r.t
    n, m = len(problem["c"]), len(problem["constraints"])
    r.p(t["pdf_title"], r.h1)
    r.p(f"{datetime.now():%d/%m/%Y %H:%M} — " + t["size"].format(n=n, m=m))

    r.p(t["pdf_problem"], r.h2)
    for line in model_text(problem["c"], problem["constraints"], problem["sense"], problem["types"], latex=False):
        r.m(line)

    r.p(t["pdf_method"], r.h2)
    r.p(t["pdf_principle"])
    r.p(t["params"].format(s=t[problem.get("strategy", "best")], m=problem.get("max_nodes"), t=problem.get("time_limit")))

    root = res.get("root")
    r.p(t["pdf_root"], r.h2)
    if root:
        r.p(f"Z = {root['z']}")
        r.m(", ".join(f"{k} = {v}" for k, v in root["x"].items()) or "x = 0")

    r.p(t["pdf_steps"], r.h2)
    rows = []
    for s in res.get("steps", [])[:250]:
        sol = ", ".join(f"{k}={v}" for k, v in (s.get("x") or {}).items())
        if len(sol) > 140:
            sol = sol[:140] + "…"
        dec = t["st_" + s["status"]] + (f" ({s['branch_var']} = {s['branch_val']})" if s.get("branch_var") else "")
        rows.append([s["id"], s["parent"] if s["parent"] is not None else "—", s["branch"],
                     s["z"], sol, r.shape(dec), s["inc"], s["bnd"]])
    r.table([t["node"], t["parent"], t["branch"], "Z", t["solution"], t["status"], t["inc"], t["bnd"]],
            rows, [1.1 * cm, 1.1 * cm, 2.1 * cm, 1.6 * cm, 5.2 * cm, 3.2 * cm, 1.6 * cm, 1.6 * cm])
    if res.get("truncated") or len(res.get("steps", [])) > 250:
        r.p(t["truncated"])

    r.p(t["pdf_result"], r.h2)
    r.p(f"{t.get(res['status'], res['status'])}")
    if res.get("z") is not None:
        r.p(f"{t['zopt']} = {res['z']}")
        r.m(", ".join(f"x{j + 1} = {v}" for j, v in enumerate(res["x"]) if v != 0) or "x = 0")
        r.p(f"{t['nodes']} : {res['nodes']} — {t['time']} : {res['time']} — {t['gap']} : {res.get('gap')}")

    r.p(t["pdf_reason"], r.h2)
    c = res.get("counts", {})
    if root:
        r.p(t["r_root_int"] if root["n_frac"] == 0 else t["r_root"].format(z=root["z"], k=root["n_frac"]))
    r.p(t["r_tree"].format(n=res["nodes"], f=c.get("fractional", 0), i=c.get("integer", 0),
                           u=c.get("infeasible", 0), p=c.get("pruned", 0)))
    if res["status"] == "optimal":
        r.p(t["r_opt"].format(z=res["z"]))
    elif res["status"] == "limit":
        r.p(t["r_lim"].format(z=res["z"], b=res["bound"], g=res["gap"]))
    return r.build()


def course_pdf(title, sections, lang):
    """PDF d'un ou plusieurs cours. Mise en forme : '# titre', '- puce', '**gras**' (gras ignoré)."""
    r = Report(lang)
    r.p(title, r.h1)
    r.p(f"{datetime.now():%d/%m/%Y}")
    for sec in sections:
        if not (len(sections) == 1 and sec.get("title") == title):   # évite le titre en double
            r.p(sec.get("title", ""), r.h2)
        for line in str(sec.get("body", "")).splitlines():
            ln = line.strip().replace("**", "")
            if not ln:
                r.flow.append(Spacer(1, 5))
            elif ln.startswith("#"):
                r.p(ln.lstrip("#").strip(), r.h2)
            elif ln.startswith(("- ", "* ")):
                r.p("•  " + ln[2:])
            else:
                r.p(ln)
    return r.build()


def tsp_pdf(problem, res, lang):
    r = Report(lang)
    t = r.t
    names, D = res["names"], problem["D"]
    r.p(t["pdf_title"] + " — TSP", r.h1)
    r.p(f"{datetime.now():%d/%m/%Y %H:%M}")
    r.p(t["pdf_problem"], r.h2)
    r.p(t["dist"])
    r.table([""] + names, [[names[i]] + [("—" if i == j else fmt(D[i][j])) for j in range(len(D))] for i in range(len(D))],
            [1.4 * cm] * (len(D) + 1))
    r.p(t["pdf_method"], r.h2)
    r.p(t["pdf_tsp_principle"])
    r.p(t["pdf_steps"], r.h2)
    rows = []
    for s in res["steps"][:300]:
        det = " + ".join(f"{a}({b})" for a, b in s["detail"])
        rows.append([s["path"], s["cost"], (f"{s['cost']} + {det} = {s['bound']}" if det else s["bound"]),
                     r.shape(t["st_" + s["status"]] + (" ★" if s.get("new_best") else "")), s["ub"]])
    r.table([t["path"], t["cost"], t["bound"], t["status"], "UB"], rows,
            [3.6 * cm, 1.5 * cm, 6.6 * cm, 3.6 * cm, 1.6 * cm])
    r.p(t["pdf_result"], r.h2)
    if res.get("tour"):
        r.m(" → ".join(res["tour"]) + "   (" + " + ".join(str(x) for x in res["legs"]) + f" = {res['cost']})")
    r.p(t["pdf_reason"], r.h2)
    r.p(t["r_tsp"].format(b=res["root_bound"], n=res["nodes"], p=res["counts"]["pruned"],
                          t=" → ".join(res["tour"] or []), c=res["cost"]))
    return r.build()


# ============================================================================
# 5. INTERFACE WEB (HTML / CSS / JS)
# ============================================================================
INDEX_HTML = r'''<!DOCTYPE html>
<html lang="fr" dir="ltr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Branch & Bound Studio</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Sans+Arabic:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap" rel="stylesheet">
<script>window.MathJax = { tex: { inlineMath: [["\\(", "\\)"]] }, chtml: { scale: 0.95 } };</script>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-chtml.js"></script>
<style>
:root {
  --bg: #f1f5f7; --card: #ffffff; --ink: #172430; --muted: #64727e; --line: #e0e7ec;
  --brand: #0f766e; --brand-2: #14b8a6; --brand-soft: #e2f3f1; --gold: #b7791f; --gold-soft: #fbf0db;
  --red: #b4443f; --red-soft: #f9e5e3; --side: #10272f; --shadow: 0 1px 2px rgba(16,39,47,.06), 0 6px 20px rgba(16,39,47,.06);
  color-scheme: light;
}
@media (prefers-color-scheme: dark) {
  :root { --bg: #0d151b; --card: #16212a; --ink: #e5ecf0; --muted: #94a4b0; --line: #26343f; --brand: #2fb5a8; --brand-2: #5eead4;
    --brand-soft: #14312f; --gold: #e3ab52; --gold-soft: #372d1a; --red: #e48a85; --red-soft: #3b2322; --side: #0a1419; --shadow: 0 6px 20px rgba(0,0,0,.35); color-scheme: dark; }
}
* { box-sizing: border-box; }
html, body { min-height: 100%; }
body { margin: 0; background: var(--bg); color: var(--ink); font: 15px/1.55 "IBM Plex Sans", "IBM Plex Sans Arabic", system-ui, sans-serif; display: grid; grid-template-columns: 250px 1fr; }
html[dir="rtl"] body { font-family: "IBM Plex Sans Arabic", "IBM Plex Sans", system-ui, sans-serif; }
[hidden] { display: none !important; }

/* ---------- barre latérale ---------- */
aside { background: var(--side); color: #dbe7ea; padding: 22px 14px; display: flex; flex-direction: column; gap: 6px; position: sticky; top: 0; height: 100vh; }
.logo { display: flex; align-items: center; gap: 10px; padding: 4px 10px 18px; }
.logo i { width: 36px; height: 36px; border-radius: 10px; background: linear-gradient(135deg, var(--brand), var(--brand-2)); display: grid; place-items: center; color: #fff; font: 500 15px "IBM Plex Mono", monospace; font-style: normal; flex: none; }
.logo b { font-size: 16px; line-height: 1.2; font-weight: 600; color: #fff; }
.logo small { display: block; font-weight: 400; font-size: 11.5px; color: #8fa6ad; }
aside button.nav { all: unset; box-sizing: border-box; display: flex; align-items: center; gap: 12px; padding: 11px 12px; border-radius: 10px; cursor: pointer; color: #b9cbd0; font-size: 14.5px; }
aside button.nav:hover { background: rgba(255,255,255,.06); color: #fff; }
aside button.nav.on { background: rgba(20,184,166,.16); color: #fff; font-weight: 500; }
aside button.nav:focus-visible { outline: 2px solid var(--brand-2); }
aside .n { width: 24px; height: 24px; border-radius: 7px; background: rgba(255,255,255,.08); display: grid; place-items: center; font: 500 12px "IBM Plex Mono", monospace; flex: none; }
aside button.nav.on .n { background: var(--brand-2); color: #06302c; }
aside .spacer { flex: 1; }
aside select { background: rgba(255,255,255,.07); color: #fff; border: 1px solid rgba(255,255,255,.15); border-radius: 8px; padding: 8px 10px; font: inherit; }
aside select option { color: #172430; }

/* ---------- contenu ---------- */
main { padding: 32px 40px 110px; max-width: 1400px; width: 100%; min-width: 0; }
.space { display: none; } .space.on { display: block; animation: fade .25s ease; }
@keyframes fade { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: none; } }
.head h2 { margin: 0; font-size: 26px; font-weight: 600; letter-spacing: -.01em; }
.lead { margin: 4px 0 22px; color: var(--muted); max-width: 70ch; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: 18px 20px; margin-bottom: 18px; box-shadow: var(--shadow); }
.card h3 { margin: 0 0 12px; font-size: 16px; font-weight: 600; }
.row { display: flex; flex-wrap: wrap; gap: 14px 18px; align-items: flex-end; }
label.f { display: flex; flex-direction: column; gap: 5px; font-size: 12.5px; color: var(--muted); font-weight: 500; }
input, select, textarea { font: inherit; color: var(--ink); background: var(--card); border: 1px solid var(--line); border-radius: 9px; padding: 8px 10px; }
input:focus, select:focus, textarea:focus { outline: 2px solid var(--brand-2); outline-offset: 0; border-color: transparent; }
input.s { width: 104px; }
textarea { width: 100%; resize: vertical; font-family: "IBM Plex Mono", monospace; font-size: 12.5px; }
button.b { font: inherit; font-weight: 500; border: 1px solid var(--line); background: var(--card); color: var(--ink); padding: 9px 14px; border-radius: 9px; cursor: pointer; }
button.b:hover { border-color: var(--brand); color: var(--brand); }
button.b.primary { background: linear-gradient(135deg, var(--brand), #0d9488); border-color: transparent; color: #fff; padding: 10px 22px; }
button.b.primary:hover { filter: brightness(1.08); color: #fff; }
button.b.danger:hover { border-color: var(--red); color: var(--red); }
button.b.sm { padding: 6px 11px; font-size: 13.5px; }
button.b:disabled { opacity: .5; cursor: default; }
button:focus-visible { outline: 2px solid var(--gold); outline-offset: 2px; }
.seg { display: inline-flex; background: var(--card); border: 1px solid var(--line); border-radius: 11px; padding: 4px; margin-bottom: 18px; }
.seg button { all: unset; cursor: pointer; padding: 8px 18px; border-radius: 8px; color: var(--muted); font-weight: 500; }
.seg button.on { background: var(--brand); color: #fff; }
.seg button:focus-visible { outline: 2px solid var(--gold); }
.scroll { overflow-x: auto; max-width: 100%; }
details.card > summary { cursor: pointer; font-weight: 600; font-size: 16px; }
details.card[open] > summary { margin-bottom: 12px; }

table.grid { border-collapse: separate; border-spacing: 0; font: 12.5px "IBM Plex Mono", monospace; direction: ltr; }
table.grid th, table.grid td { border-bottom: 1px solid var(--line); border-inline-end: 1px solid var(--line); padding: 0; text-align: center; }
table.grid th { background: var(--brand-soft); padding: 6px 8px; font-weight: 500; position: sticky; top: 0; }
table.grid th.rowh { position: sticky; left: 0; z-index: 1; min-width: 74px; text-align: left; }
table.grid input, table.grid select { border: 0; border-radius: 0; width: 58px; padding: 6px 4px; text-align: center; font: inherit; background: transparent; }
table.grid select { width: 76px; }
tr.obj td, tr.obj th { background: var(--gold-soft); }

.math { overflow-x: auto; padding: 4px 0; direction: ltr; }
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; margin: 4px 0 14px; }
.kpi { background: var(--brand-soft); border-radius: 12px; padding: 12px 14px; }
.kpi b { display: block; font: 600 24px "IBM Plex Mono", monospace; }
.kpi span { font-size: 12.5px; color: var(--muted); }
.banner { padding: 10px 14px; border-radius: 10px; background: var(--brand-soft); font-weight: 500; margin-bottom: 14px; }
.banner.warn { background: var(--gold-soft); }
ol.why { margin: 0; padding-inline-start: 22px; } ol.why li { margin-bottom: 6px; }
table.steps { border-collapse: collapse; width: 100%; font-size: 13px; }
table.steps th { text-align: start; color: var(--muted); font-weight: 500; border-bottom: 2px solid var(--line); padding: 8px 6px; white-space: nowrap; }
table.steps td { border-bottom: 1px solid var(--line); padding: 7px 6px; vertical-align: top; }
td.mono { font-family: "IBM Plex Mono", monospace; direction: ltr; unicode-bidi: isolate; }
td.x { max-width: 360px; word-break: break-word; font-size: 12px; color: var(--muted); }
.chip { display: inline-block; padding: 2px 10px; border-radius: 99px; font-size: 12px; white-space: nowrap; }
.chip.fractional, .chip.open { background: var(--brand-soft); color: var(--brand); }
.chip.integer, .chip.complete { background: var(--gold-soft); color: var(--gold); }
.chip.infeasible, .chip.pruned { background: var(--red-soft); color: var(--red); }
tr.best td { background: var(--gold-soft); }
.muted { color: var(--muted); }
.tour { font: 500 22px "IBM Plex Mono", monospace; direction: ltr; margin: 4px 0 14px; }
.empty { text-align: center; padding: 44px 20px; color: var(--muted); }
.empty .b { margin-top: 12px; }

/* ---------- arbre animé ---------- */
.tbar { display: flex; flex-wrap: wrap; gap: 8px 12px; align-items: center; padding: 12px 16px; }
.tbar button.ic { width: 40px; height: 40px; padding: 0; font-size: 15px; display: grid; place-items: center; }
.tbar button.play { width: 48px; height: 48px; border-radius: 50%; font-size: 18px; }
.tbar input[type=range] { flex: 1; min-width: 160px; accent-color: var(--brand); padding: 0; border: 0; }
.tbar .lab { font: 500 13px "IBM Plex Mono", monospace; color: var(--muted); min-width: 110px; text-align: center; }
.treeGrid { display: grid; grid-template-columns: 1fr 330px; gap: 18px; align-items: start; }
.treeView { padding: 0; overflow: auto; height: 66vh; margin: 0; background-image: radial-gradient(var(--line) 1px, transparent 1px); background-size: 18px 18px; direction: ltr; }
.treeSide { margin: 0; position: sticky; top: 16px; }
.treeSide p { margin: 0 0 10px; }
#narr p { font-size: 15px; line-height: 1.6; }
.legend { display: grid; gap: 6px; margin-top: 14px; font-size: 13px; color: var(--muted); }
.legend span { display: flex; align-items: center; gap: 8px; }
.legend i { width: 16px; height: 12px; border-radius: 4px; border: 2px solid var(--line); flex: none; }
.legend i.cur { border-color: var(--gold); box-shadow: 0 0 0 2px var(--gold-soft); }
.legend i.pending { border-style: dashed; border-color: var(--muted); }
.legend i.fractional { background: var(--brand-soft); border-color: var(--brand); }
.legend i.integer { background: var(--gold-soft); border-color: var(--gold); }
.legend i.pruned { background: var(--red-soft); border-color: var(--red); }
.legend i.skipped { background: var(--red-soft); border: 2px dashed var(--red); }
svg#treeSvg { display: block; }
.tn { transition: opacity .45s ease; }
.tn.hide { opacity: 0; pointer-events: none; }
.tn .in { transform-box: fill-box; transform-origin: center; transition: transform .45s cubic-bezier(.2,1.5,.4,1); }
.tn.hide .in { transform: scale(.55); }
.tn rect { fill: var(--card); stroke: var(--line); stroke-width: 1.6; transition: fill .35s, stroke .35s; }
.tn.pending rect { fill: transparent; stroke: var(--muted); stroke-dasharray: 5 4; }
.tn.fractional rect, .tn.open rect { fill: var(--brand-soft); stroke: var(--brand); }
.tn.integer rect, .tn.complete rect { fill: var(--gold-soft); stroke: var(--gold); }
.tn.infeasible rect, .tn.pruned rect { fill: var(--red-soft); stroke: var(--red); }
.tn.skipped rect { fill: var(--red-soft); stroke: var(--red); stroke-dasharray: 5 4; opacity: .65; }
.tn.cur rect { stroke: var(--gold); stroke-width: 3.6; animation: pulse 1.3s ease-in-out infinite; }
@keyframes pulse { 50% { stroke-width: 6; stroke-opacity: .55; } }
.tn text { fill: var(--ink); font-family: "IBM Plex Sans", "IBM Plex Sans Arabic", sans-serif; text-anchor: middle; pointer-events: none; }
.tn .t1 { font-size: 10px; fill: var(--muted); } .tn .t2 { font-size: 13.5px; font-weight: 600; } .tn .t3 { font: 500 12px "IBM Plex Mono", monospace; }
.tn .star { fill: var(--gold); font-size: 16px; opacity: 0; transition: opacity .3s; } .tn.best .star { opacity: 1; }
.te { fill: none; stroke: var(--muted); stroke-opacity: .7; stroke-width: 1.6; transition: stroke-dashoffset .6s ease, stroke .3s; }
.te.cur { stroke: var(--gold); stroke-opacity: 1; stroke-width: 3; }

/* ---------- cours ---------- */
.courseWrap { display: grid; grid-template-columns: 300px 1fr; gap: 18px; align-items: start; }
.courseWrap > .card { margin: 0; }
.topics { display: flex; flex-direction: column; gap: 3px; margin-bottom: 16px; }
.topics button { all: unset; cursor: pointer; padding: 9px 12px; border-radius: 10px; color: var(--ink); display: flex; justify-content: space-between; gap: 8px; align-items: center; }
.topics button:hover { background: var(--brand-soft); }
.topics button.on { background: var(--brand); color: #fff; }
.topics button:focus-visible { outline: 2px solid var(--gold); }
.topics .tag { font: 500 10.5px "IBM Plex Mono", monospace; background: var(--gold-soft); color: var(--gold); padding: 1px 6px; border-radius: 6px; flex: none; }
.topics button.on .tag { background: rgba(255,255,255,.22); color: #fff; }
.side-actions { display: flex; flex-direction: column; gap: 8px; }
.ltool { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 18px; padding-bottom: 14px; border-bottom: 1px solid var(--line); }
.ltool .sp { flex: 1; }
.lesson h3.ttl { font-size: 24px; color: var(--brand); margin: 0 0 12px; }
.lesson p, .lesson li { font-size: 16.5px; line-height: 1.7; max-width: 66ch; }
.lesson p { margin: 0 0 10px; } .lesson h4 { margin: 18px 0 6px; font-size: 18px; } .lesson ul { padding-inline-start: 22px; }
.lesson iframe { width: 100%; height: 68vh; border: 1px solid var(--line); border-radius: 12px; background: #fff; }
.form { display: grid; gap: 14px; max-width: 760px; }

/* ---------- PDF + fenêtre d'aperçu ---------- */
#pdfFrame { width: 100%; height: 72vh; border: 1px solid var(--line); border-radius: 12px; background: #fff; }
.bar { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 14px; }
#modal { position: fixed; inset: 0; background: rgba(8,16,22,.6); z-index: 20; display: grid; place-items: center; padding: 20px; }
#modal .mbox { background: var(--card); border-radius: 16px; width: min(960px, 100%); height: min(88vh, 900px); display: flex; flex-direction: column; overflow: hidden; box-shadow: 0 20px 60px rgba(0,0,0,.4); }
#modal .mbar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; padding: 12px 16px; border-bottom: 1px solid var(--line); }
#modal .mbar b { flex: 1; min-width: 120px; }
#mFrame { flex: 1; width: 100%; border: 0; background: #fff; }
#toast { position: fixed; bottom: 90px; left: 50%; transform: translateX(-50%); background: var(--ink); color: var(--bg); padding: 10px 16px; border-radius: 10px; z-index: 30; max-width: 90vw; }

/* ---------- chat ---------- */
#chatBtn { position: fixed; inset-inline-end: 24px; bottom: 24px; border-radius: 28px; padding: 13px 20px; box-shadow: 0 8px 24px rgba(15,118,110,.4); z-index: 5; }
#chat { position: fixed; inset-inline-end: 24px; bottom: 84px; width: min(380px, calc(100vw - 32px)); height: min(520px, 70vh); background: var(--card); border: 1px solid var(--line);
  border-radius: 16px; display: none; flex-direction: column; box-shadow: 0 16px 48px rgba(0,0,0,.25); z-index: 5; overflow: hidden; }
#chat.on { display: flex; }
#chat .ch { padding: 12px 14px; border-bottom: 1px solid var(--line); font-weight: 600; display: flex; justify-content: space-between; align-items: center; }
#msgs { flex: 1; overflow-y: auto; padding: 12px; display: flex; flex-direction: column; gap: 8px; }
.msg { max-width: 88%; padding: 8px 12px; border-radius: 12px; white-space: pre-wrap; font-size: 14px; }
.msg.user { align-self: flex-end; background: var(--brand); color: #fff; }
.msg.bot { align-self: flex-start; background: var(--brand-soft); }
#chat form { display: flex; gap: 6px; padding: 10px; border-top: 1px solid var(--line); }
#chat form input { flex: 1; }

@media (max-width: 980px) { .treeGrid { grid-template-columns: 1fr; } .treeSide { position: static; } }
@media (max-width: 860px) {
  body { grid-template-columns: 1fr; }
  aside { position: static; height: auto; flex-direction: row; flex-wrap: wrap; align-items: center; padding: 10px; }
  .logo { padding: 0 8px 0 0; } .logo small, aside .spacer { display: none; }
  main { padding: 20px 14px 110px; }
  .courseWrap { grid-template-columns: 1fr; }
}
@media (prefers-reduced-motion: reduce) { .space.on { animation: none; } .tn, .tn .in, .te { transition: none; } .tn.cur rect { animation: none; } }
</style>
</head>
<body>
<aside>
  <div class="logo"><i>⊢⊣</i><b><span data-i="title"></span><small data-i="subtitle"></small></b></div>
  <button class="nav on" data-go="problem"><span class="n">1</span><span data-i="nav_problem"></span></button>
  <button class="nav" data-go="reason"><span class="n">2</span><span data-i="nav_reason"></span></button>
  <button class="nav" data-go="tree"><span class="n">3</span><span data-i="nav_tree"></span></button>
  <button class="nav" data-go="course"><span class="n">4</span><span data-i="nav_course"></span></button>
  <button class="nav" data-go="pdf"><span class="n">5</span><span data-i="nav_pdf"></span></button>
  <div class="spacer"></div>
  <select id="lang" aria-label="Language"><option value="fr">Français</option><option value="en">English</option><option value="ar">العربية</option></select>
</aside>

<main>
<!-- ================= 1. PROBLÈME ================= -->
<section class="space on" id="sp-problem">
  <div class="head"><h2 data-i="nav_problem"></h2><p class="lead" data-i="lead_problem"></p></div>
  <div class="seg" role="tablist">
    <button class="on" data-mode="milp" data-i="tab_milp"></button>
    <button data-mode="tsp" data-i="tab_tsp"></button>
  </div>

  <div id="mode-milp">
    <div class="card"><div class="row">
      <label class="f"><span data-i="nvars"></span><input id="n" type="number" class="s" min="1" value="50"></label>
      <label class="f"><span data-i="ncons"></span><input id="m" type="number" class="s" min="1" value="5"></label>
      <button class="b" id="resize" data-i="resize"></button>
      <label class="f"><span data-i="sense"></span><select id="sense"><option value="max" data-i="max"></option><option value="min" data-i="min"></option></select></label>
      <label class="f"><span data-i="vartype"></span><select id="alltype"><option value="integer" data-i="integer"></option><option value="binary" data-i="binary"></option><option value="continuous" data-i="continuous"></option></select></label>
      <button class="b" id="applyType" data-i="apply_all"></button>
    </div>
    <div class="row" style="margin-top:14px">
      <button class="b" id="random" data-i="random"></button>
      <label class="f"><span data-i="examples"></span><select id="example"><option value="">—</option><option value="ex01" data-i="ex01"></option><option value="ex12" data-i="ex12"></option><option value="ex14" data-i="ex14"></option></select></label>
      <span class="muted" data-i="p_nolimit"></span>
    </div></div>
    <div class="card" id="gridCard"><div class="scroll"><table class="grid" id="grid"></table></div></div>
    <div class="card banner warn" id="bigNote" hidden></div>
    <details class="card" id="imp">
      <summary data-i="p_import"></summary>
      <p class="muted" data-i="p_text_hint" style="margin-top:0"></p>
      <textarea id="txt" rows="8" spellcheck="false" placeholder="max&#10;3 5 2&#10;2 4 1 <= 20&#10;1 3 1 <= 15"></textarea>
      <div class="row" style="margin-top:12px">
        <button class="b primary" id="txtApply" style="padding:8px 16px" data-i="p_apply"></button>
        <button class="b" id="txtRefresh" data-i="p_export"></button>
        <label class="b" style="cursor:pointer"><span data-i="p_file"></span><input id="txtFile" type="file" accept=".txt,.csv,.tsv,text/plain" hidden></label>
        <span class="muted" id="txtMsg"></span>
      </div>
    </details>
    <div class="card"><div class="row">
      <label class="f"><span data-i="strategy"></span><select id="strategy"><option value="best" data-i="best"></option><option value="dfs" data-i="dfs"></option><option value="bfs" data-i="bfs"></option></select></label>
      <label class="f"><span data-i="max_nodes"></span><input id="maxNodes" type="number" class="s" value="3000" min="1"></label>
      <label class="f"><span data-i="time_limit"></span><input id="timeLimit" type="number" class="s" value="60" min="1"></label>
      <button class="b primary" id="solve" data-i="solve"></button>
    </div><p class="muted" id="milpErr" style="margin:10px 0 0"></p></div>
  </div>

  <div id="mode-tsp" hidden>
    <div class="card"><div class="row">
      <label class="f"><span data-i="ncities"></span><input id="nc" type="number" class="s" min="3" max="20" value="4"></label>
      <button class="b" id="tspResize" data-i="resize"></button>
      <button class="b" id="tspRandom" data-i="random"></button>
      <button class="b" id="tspEx" data-i="tsp_ex"></button>
      <button class="b primary" id="tspSolve" data-i="solve"></button>
    </div><p class="muted" id="tspErr" style="margin:10px 0 0"></p></div>
    <div class="card"><h3 data-i="dist"></h3><div class="scroll"><table class="grid" id="tspGrid"></table></div></div>
  </div>
</section>

<!-- ================= 2. RAISONNEMENT ================= -->
<section class="space" id="sp-reason">
  <div class="head"><h2 data-i="nav_reason"></h2><p class="lead" data-i="lead_reason"></p></div>
  <div id="reasonOut"></div>
</section>

<!-- ================= 3. ARBRE ANIMÉ ================= -->
<section class="space" id="sp-tree">
  <div class="head"><h2 data-i="nav_tree"></h2><p class="lead" data-i="lead_tree"></p></div>
  <div class="card empty" id="treeEmpty"></div>
  <div id="treeBox" hidden>
    <div class="card tbar">
      <button class="b ic" id="tFirst">⏮</button>
      <button class="b ic" id="tPrev">◀</button>
      <button class="b primary ic play" id="tPlay">▶</button>
      <button class="b ic" id="tNext">▶▶</button>
      <button class="b ic" id="tLast">⏭</button>
      <input type="range" id="tSlider" min="0" max="0" value="0">
      <span class="lab" id="tLabel"></span>
      <label class="f" style="flex-direction:row;align-items:center;gap:6px"><span data-i="tr_speed"></span>
        <select id="tSpeed"><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option><option value="4">4×</option><option value="8">8×</option></select></label>
      <button class="b sm" id="zOut"></button><button class="b sm" id="zIn"></button><button class="b sm" id="zFit" data-i="tr_fit"></button>
    </div>
    <div class="treeGrid">
      <div class="card treeView" id="treeView"><svg id="treeSvg" xmlns="http://www.w3.org/2000/svg"></svg></div>
      <div class="card treeSide">
        <h3 id="narrTitle"></h3>
        <div id="narr"></div>
        <div class="kpis" id="treeKpis" style="grid-template-columns:1fr 1fr"></div>
        <div class="legend" id="legend"></div>
        <p class="muted" id="treeTrunc" style="margin-top:12px"></p>
      </div>
    </div>
  </div>
</section>

<!-- ================= 4. COURS ================= -->
<section class="space" id="sp-course">
  <div class="head"><h2 data-i="nav_course"></h2><p class="lead" data-i="lead_course"></p></div>
  <div class="courseWrap">
    <div class="card">
      <h3 data-i="c_builtin"></h3><div class="topics" id="topics"></div>
      <h3 data-i="c_mine"></h3><div class="topics" id="myTopics"></div>
      <div class="side-actions">
        <button class="b primary" id="cAdd" style="padding:9px 14px" data-i="c_add"></button>
        <button class="b" id="cAll" data-i="c_dl_all"></button>
      </div>
    </div>
    <div class="card lesson" id="lesson"></div>
  </div>
</section>

<!-- ================= 5. PDF ================= -->
<section class="space" id="sp-pdf">
  <div class="head"><h2 data-i="nav_pdf"></h2><p class="lead" data-i="lead_pdf"></p></div>
  <div class="card empty" id="pdfEmpty"></div>
  <div id="pdfBox" hidden>
    <div class="bar">
      <button class="b primary" id="pdfDl" data-i="pdf_dl"></button>
      <button class="b" id="pdfPrint" data-i="pdf_print"></button>
      <button class="b" id="pdfSkip" data-i="pdf_skip"></button>
      <span class="muted" id="pdfInfo"></span>
    </div>
    <iframe id="pdfFrame" title="PDF"></iframe>
  </div>
</section>
</main>

<!-- fenêtre d'aperçu d'un document -->
<div id="modal" hidden>
  <div class="mbox">
    <div class="mbar"><b id="mTitle"></b>
      <button class="b primary sm" id="mPrint"></button><button class="b sm" id="mDl"></button><button class="b sm" id="mClose"></button></div>
    <iframe id="mFrame" title="document"></iframe>
  </div>
</div>
<div id="toast" hidden></div>

<button class="b primary" id="chatBtn" data-i="chat_title"></button>
<div id="chat" role="dialog" aria-label="Chat">
  <div class="ch"><span data-i="chat_title"></span><button class="b" id="chatClose" aria-label="close">✕</button></div>
  <div id="msgs"></div>
  <form id="chatForm"><input id="chatIn" autocomplete="off"><button class="b primary" style="padding:8px 14px" data-i="send"></button></form>
</div>

<script>
const UI = {{ ui|tojson }};
const COURSE = {{ course|tojson }};
const $ = id => document.getElementById(id);
let lang = "fr";
const t = k => (UI[lang] && UI[lang][k]) || k;
const esc = s => String(s ?? "—").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const fill = (s, o) => s.replace(/\{(\w+)\}/g, (_, k) => o[k] ?? "");
function toast(msg) { const el = $("toast"); el.textContent = msg; el.hidden = false; clearTimeout(toast.h); toast.h = setTimeout(() => el.hidden = true, 3800); }

/* ---------- navigation entre les espaces ---------- */
let space = "problem";
function go(name) {
  if (space === "tree" && name !== "tree") treePause();
  space = name;
  document.querySelectorAll("aside .nav").forEach(b => b.classList.toggle("on", b.dataset.go === name));
  document.querySelectorAll(".space").forEach(s => s.classList.toggle("on", s.id === "sp-" + name));
  window.scrollTo(0, 0);
  if (name === "reason") renderReason();
  if (name === "tree") renderTree();
  if (name === "pdf") loadPreview();
}
document.querySelectorAll("aside .nav").forEach(b => b.onclick = () => go(b.dataset.go));
document.querySelectorAll(".seg button").forEach(b => b.onclick = () => {
  document.querySelectorAll(".seg button").forEach(x => x.classList.toggle("on", x === b));
  $("mode-milp").hidden = b.dataset.mode !== "milp"; $("mode-tsp").hidden = b.dataset.mode !== "tsp";
});

/* ---------- état du modèle PLNE ---------- */
const S = { c: [], types: [], A: [], ops: [], b: [] };
let lastMilp = null, lastTsp = null, lastKind = null, runId = 0, D = [], chatHist = [];
const BIG = 300;                                   // au-delà, la grille est remplacée par l'éditeur texte

function resize(n, m) {
  const pad = (arr, len, f) => Array.from({length: len}, (_, i) => arr[i] ?? f(i));
  S.c = pad(S.c, n, () => 0);
  S.types = pad(S.types, n, () => "integer");
  S.A = pad(S.A, m, () => []).map(r => pad(r, n, () => 0));
  S.ops = pad(S.ops, m, () => "<=");
  S.b = pad(S.b, m, () => 0);
  $("n").value = n; $("m").value = m; renderGrid();
}
function renderGrid() {
  const n = S.c.length, big = n > BIG;
  $("gridCard").hidden = big; $("bigNote").hidden = !big;
  if (big) { $("grid").innerHTML = ""; $("bigNote").textContent = fill(t("p_big"), { n }); $("imp").open = true; refreshText(); return; }
  const opts = ["<=", ">=", "="];
  let h = "<tr><th class='rowh'></th>" + S.c.map((_, j) => `<th>x<sub>${j + 1}</sub></th>`).join("") + `<th>${t("op")}</th><th>${t("rhs")}</th></tr>`;
  h += `<tr class="obj"><th class="rowh">${t("objective")}</th>` + S.c.map((v, j) => `<td><input data-k="c" data-j="${j}" value="${v}"></td>`).join("") + "<td></td><td></td></tr>";
  h += `<tr><th class="rowh">${t("type_row")}</th>` + S.types.map((v, j) => `<td><select data-k="types" data-j="${j}">${["integer","binary","continuous"].map(o => `<option value="${o}" ${o===v?"selected":""}>${t(o).slice(0,5)}</option>`).join("")}</select></td>`).join("") + "<td></td><td></td></tr>";
  S.A.forEach((row, i) => {
    h += `<tr><th class="rowh">C${i + 1}</th>` + row.map((v, j) => `<td><input data-k="A" data-r="${i}" data-j="${j}" value="${v}"></td>`).join("")
      + `<td><select data-k="ops" data-r="${i}">${opts.map(o => `<option ${o===S.ops[i]?"selected":""}>${o}</option>`).join("")}</select></td>`
      + `<td><input data-k="b" data-r="${i}" value="${S.b[i]}"></td></tr>`;
  });
  $("grid").innerHTML = h;
}
$("grid").addEventListener("input", e => {
  const el = e.target, k = el.dataset.k, i = +el.dataset.r, j = +el.dataset.j;
  if (k === "c") S.c[j] = el.value; else if (k === "types") S.types[j] = el.value;
  else if (k === "A") S.A[i][j] = el.value; else if (k === "ops") S.ops[i] = el.value; else if (k === "b") S.b[i] = el.value;
});
const rint = (a, b) => a + Math.floor(Math.random() * (b - a + 1));
const dims = () => [Math.max(1, Math.floor(+$("n").value) || 50), Math.max(1, Math.floor(+$("m").value) || 5)];
$("resize").onclick = () => resize(...dims());
$("applyType").onclick = () => { S.types = S.types.map(() => $("alltype").value); renderGrid(); };
$("random").onclick = () => {
  const [n, m] = dims();
  S.c = Array.from({length: n}, () => rint(5, 40));
  S.A = Array.from({length: m}, () => Array.from({length: n}, () => rint(1, 15)));
  S.ops = Array(m).fill("<="); S.b = S.A.map(r => Math.floor(0.3 * r.reduce((s, v) => s + v, 0)));
  S.types = Array(n).fill($("alltype").value); $("sense").value = "max"; resize(n, m);
};
const EXAMPLES = { ex01: { c: [3, 5], A: [[2, 4], [1, 3]], b: [20, 15] }, ex12: { c: [3, 2], A: [[2, 1], [1, 2]], b: [4, 5] }, ex14: { c: [5, 4], A: [[1, 1], [10, 6]], b: [5, 45] } };
$("example").onchange = e => {
  const ex = EXAMPLES[e.target.value]; if (!ex) return;
  Object.assign(S, { c: ex.c.slice(), A: ex.A.map(r => r.slice()), b: ex.b.slice(), ops: ["<=", "<="], types: ["integer", "integer"] });
  $("sense").value = "max"; resize(2, 2);
};

/* ----- import / édition texte (utile pour les très grands modèles) ----- */
function toText() {
  const same = S.types.every(x => x === S.types[0]);
  const L = [$("sense").value, S.c.join(" "), same ? `types ${S.types[0]}` : "types " + S.types.map(x => x[0]).join(" ")];
  S.A.forEach((r, i) => L.push(`${r.join(" ")} ${S.ops[i]} ${S.b[i]}`));
  return L.join("\n");
}
function refreshText() { $("txt").value = toText(); }
function parseText(src) {
  const lines = src.split(/\r?\n/).map((l, i) => ({ l: l.trim(), i: i + 1 })).filter(x => x.l && !x.l.startsWith("#"));
  if (!lines.length) throw new Error(fill(t("p_text_err"), { l: 1 }));
  const num = (tok, ln) => { const v = Number(tok); if (tok === "" || Number.isNaN(v)) throw new Error(fill(t("p_text_err"), { l: ln })); return v; };
  const split = l => l.split(/[\s,;]+/).filter(Boolean);
  let sense = $("sense").value, idx = 0;
  if (/^(max|min)/i.test(lines[0].l)) { sense = lines[0].l.toLowerCase().startsWith("min") ? "min" : "max"; idx = 1; }
  if (!lines[idx]) throw new Error(fill(t("p_text_err"), { l: lines[0].i }));
  const c = split(lines[idx].l).map(x => num(x, lines[idx].i)); idx++;
  const n = c.length; let types = Array(n).fill("integer"); const A = [], ops = [], b = [];
  const word = { i: "integer", b: "binary", c: "continuous", integer: "integer", binary: "binary", continuous: "continuous" };
  for (; idx < lines.length; idx++) {
    const { l, i } = lines[idx];
    if (/^types?\b/i.test(l)) {
      const tk = split(l).slice(1).map(x => word[x.toLowerCase()]);
      if (!tk.length || tk.includes(undefined)) throw new Error(fill(t("p_text_err"), { l: i }));
      types = tk.length === 1 ? Array(n).fill(tk[0]) : tk;
      if (types.length !== n) throw new Error(fill(t("p_text_err"), { l: i }));
      continue;
    }
    const mt = l.match(/(<=|>=|==|=<|=>|≤|≥|=)/);
    if (!mt) throw new Error(fill(t("p_text_err"), { l: i }));
    const left = split(l.slice(0, mt.index)).map(x => num(x, i)), right = split(l.slice(mt.index + mt[0].length));
    if (left.length !== n || right.length !== 1) throw new Error(fill(t("p_text_err"), { l: i }));
    A.push(left); b.push(num(right[0], i));
    ops.push({ "<=": "<=", "=<": "<=", "≤": "<=", ">=": ">=", "=>": ">=", "≥": ">=" }[mt[0]] || "=");
  }
  if (!A.length) throw new Error(fill(t("p_text_err"), { l: lines[lines.length - 1].i }));
  return { sense, c, types, A, ops, b };
}
$("txtApply").onclick = () => {
  try {
    const p = parseText($("txt").value);
    Object.assign(S, { c: p.c, types: p.types, A: p.A, ops: p.ops, b: p.b }); $("sense").value = p.sense;
    resize(p.c.length, p.A.length); $("txtMsg").textContent = fill(t("p_applied"), { n: p.c.length, m: p.A.length });
  } catch (err) { $("txtMsg").textContent = err.message; }
};
$("txtRefresh").onclick = () => { refreshText(); $("txtMsg").textContent = ""; };
$("imp").addEventListener("toggle", () => { if ($("imp").open && S.c.length <= BIG) refreshText(); });
$("txtFile").onchange = e => {
  const f = e.target.files[0]; if (!f) return;
  const rd = new FileReader(); rd.onload = () => { $("txt").value = rd.result; $("txtApply").click(); }; rd.readAsText(f); e.target.value = "";
};

function milpProblem() {
  return { c: S.c, types: S.types, sense: $("sense").value, constraints: S.A.map((a, i) => ({ a, op: S.ops[i], b: S.b[i] })),
    strategy: $("strategy").value, max_nodes: +$("maxNodes").value, time_limit: +$("timeLimit").value };
}
async function post(url, body) {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok) { let m = r.statusText; try { m = (await r.json()).error; } catch (_) {} throw new Error(m); }
  return r;
}
$("solve").onclick = async () => {
  $("milpErr").textContent = t("solving"); $("solve").disabled = true;
  try {
    const problem = milpProblem();
    lastMilp = { problem, res: await (await post("/api/solve", problem)).json() };
    lastKind = "milp"; runId++; $("milpErr").textContent = ""; go("reason");
  } catch (err) { $("milpErr").textContent = t("error") + " : " + err.message; }
  finally { $("solve").disabled = false; }
};

/* ---------- TSP ---------- */
const cityName = i => String.fromCharCode(65 + i);
const clampCities = v => Math.min(20, Math.max(3, Math.floor(+v) || 4));
function tspResize(k) {
  D = Array.from({length: k}, (_, i) => Array.from({length: k}, (_, j) => (D[i] && D[i][j] !== undefined) ? D[i][j] : 0));
  $("nc").value = k; renderTspGrid();
}
function renderTspGrid() {
  let h = "<tr><th class='rowh'></th>" + D.map((_, j) => `<th>${cityName(j)}</th>`).join("") + "</tr>";
  D.forEach((row, i) => { h += `<tr><th class="rowh">${cityName(i)}</th>` + row.map((v, j) => i === j ? "<td>—</td>" : `<td><input data-r="${i}" data-j="${j}" value="${v}"></td>`).join("") + "</tr>"; });
  $("tspGrid").innerHTML = h;
}
$("tspGrid").addEventListener("input", e => {
  const i = +e.target.dataset.r, j = +e.target.dataset.j; D[i][j] = e.target.value; D[j][i] = e.target.value;
  const mirror = $("tspGrid").querySelector(`input[data-r="${j}"][data-j="${i}"]`); if (mirror) mirror.value = e.target.value;
});
$("tspResize").onclick = () => tspResize(clampCities($("nc").value));
$("tspRandom").onclick = () => {
  const k = clampCities($("nc").value);
  const pts = Array.from({length: k}, () => [Math.random() * 100, Math.random() * 100]);
  D = pts.map(p => pts.map(q => Math.round(Math.hypot(p[0] - q[0], p[1] - q[1])))); tspResize(k);
};
$("tspEx").onclick = () => { D = [[0,10,15,20],[10,0,35,25],[15,35,0,30],[20,25,30,0]]; tspResize(4); };
$("tspSolve").onclick = async () => {
  $("tspErr").textContent = t("solving");
  try {
    const problem = { D: D.map(r => r.slice()) };
    lastTsp = { problem, res: await (await post("/api/tsp", problem)).json() };
    lastKind = "tsp"; runId++; $("tspErr").textContent = ""; go("reason");
  } catch (err) { $("tspErr").textContent = t("error") + " : " + err.message; }
};

/* ---------- 2. Raisonnement ---------- */
function emptyCard(msg) {
  return `<div class="card empty"><p>${msg}</p><button class="b primary" onclick="go('problem')">${t("go_problem")}</button></div>`;
}
function renderReason() {
  if (!lastKind) { $("reasonOut").innerHTML = emptyCard(t("reason_empty")); return; }
  $("reasonOut").innerHTML = (lastKind === "milp" ? reasonMilp() : reasonTsp());
  if (window.MathJax && MathJax.typesetPromise) MathJax.typesetPromise([$("reasonOut")]);
}
const treeBtn = () => `<p><button class="b primary" onclick="go('tree')">▶ ${t("tr_open")}</button></p>`;
function reasonMilp() {
  const { problem, res } = lastMilp, max = problem.sense === "max", c = res.counts || {};
  const incL = t("inc") + (max ? " (BI)" : " (BS)"), bndL = t("bnd") + (max ? " (BS)" : " (BI)");
  let h = treeBtn() + `<div class="card"><h3>${t("model")}</h3><div class="math">\\[\\begin{array}{l}${(res.latex || []).join("\\\\[2pt] ")}\\end{array}\\]</div></div>`;
  h += `<div class="card"><h3>${t("result")}</h3><div class="banner ${res.status === "optimal" ? "" : "warn"}">${t(res.status)}</div>`;
  if (res.z !== undefined) {
    const nz = res.x.map((v, j) => v ? `x${j + 1} = ${v}` : null).filter(Boolean);
    h += `<div class="kpis"><div class="kpi"><b>${res.z}</b><span>${t("zopt")}</span></div><div class="kpi"><b>${res.root ? res.root.z : "—"}</b><span>${t("root")}</span></div>
      <div class="kpi"><b>${res.nodes}</b><span>${t("nodes")}</span></div><div class="kpi"><b>${res.gap}</b><span>${t("gap")}</span></div><div class="kpi"><b>${res.time}</b><span>${t("time")}</span></div></div>
      <p><span class="muted">${t("nonzero")} (${nz.length}) :</span> <span class="math">${esc(nz.slice(0, 200).join(", ") || "x = 0")}${nz.length > 200 ? " …" : ""}</span></p>`;
  }
  h += "</div>";
  const why = [];
  if (res.root) why.push(res.root.n_frac === 0 ? t("r_root_int") : fill(t("r_root"), { z: res.root.z, k: res.root.n_frac }));
  why.push(fill(t("r_tree"), { n: res.nodes, f: c.fractional || 0, i: c.integer || 0, u: c.infeasible || 0, p: c.pruned || 0 }));
  if (res.status === "optimal") why.push(fill(t("r_opt"), { z: res.z }));
  if (res.status === "limit") why.push(fill(t("r_lim"), { z: res.z, b: res.bound, g: res.gap }));
  h += `<div class="card"><h3>${t("pdf_reason")}</h3><ol class="why">${why.map(w => `<li>${esc(w)}</li>`).join("")}</ol></div>`;
  if (res.steps && res.steps.length) {
    h += `<div class="card"><h3>${t("steps")}</h3><div class="scroll"><table class="steps"><tr><th>${t("node")}</th><th>${t("parent")}</th><th>${t("branch")}</th><th>${t("z")}</th><th>${t("solution")}</th><th>${t("status")}</th><th>${incL}</th><th>${bndL}</th></tr>`;
    for (const s of res.steps) {
      let xs = s.x ? Object.entries(s.x).map(([k, v]) => `${k}=${v}`).join(", ") : "—";
      if (s.x_more) xs += ` … +${s.x_more}`;
      const extra = s.branch_var ? ` <span class="muted">(${s.branch_var} = ${s.branch_val})</span>` : "";
      h += `<tr class="${s.new_best ? "best" : ""}"><td class="mono">${s.id}</td><td class="mono">${s.parent ?? "—"}</td>
        <td class="mono" style="padding-inline-start:${6 + 10 * Math.min(s.depth, 20)}px">${esc(s.branch)}</td><td class="mono">${s.z ?? "—"}</td>
        <td class="mono x">${esc(xs.length > 260 ? xs.slice(0, 260) + "…" : xs)}</td>
        <td><span class="chip ${s.status}">${t("st_" + s.status)}</span>${extra}${s.new_best ? " ★" : ""}</td><td class="mono">${s.inc ?? "—"}</td><td class="mono">${s.bnd ?? "—"}</td></tr>`;
    }
    h += "</table></div>" + (res.truncated ? `<p class="muted">${t("truncated")}</p>` : "") + "</div>";
  }
  return h;
}
function reasonTsp() {
  const r = lastTsp.res;
  let h = treeBtn() + `<div class="card"><h3>${t("tsp_formula")}</h3><div class="math">\\[ BI(P) = \\sum_{(i,j) \\in P} d_{ij} + \\sum_{v \\in R(P)} \\; \\min_{w \\in W(v)} d_{vw} \\]</div><p>${t("pdf_tsp_principle")}</p></div>`;
  h += `<div class="card"><h3>${t("result")}</h3><div class="banner ${r.status === "optimal" ? "" : "warn"}">${t(r.status)}</div><p class="tour">${(r.tour || []).join(" → ")}</p>
    <div class="kpis"><div class="kpi"><b>${r.cost ?? "—"}</b><span>${t("cost")}</span></div><div class="kpi"><b>${r.root_bound}</b><span>${t("root")}</span></div>
    <div class="kpi"><b>${r.nodes}</b><span>${t("nodes")}</span></div><div class="kpi"><b>${r.time}</b><span>${t("time")}</span></div></div></div>`;
  h += `<div class="card"><h3>${t("pdf_reason")}</h3><ol class="why"><li>${esc(fill(t("r_tsp"), { b: r.root_bound, n: r.nodes, p: r.counts.pruned, t: (r.tour || []).join(" → "), c: r.cost }))}</li></ol></div>`;
  h += `<div class="card"><h3>${t("steps")}</h3><div class="scroll"><table class="steps"><tr><th>${t("path")}</th><th>${t("cost")}</th><th>${t("bound")}</th><th>${t("status")}</th><th>${t("ub")}</th></tr>`;
  for (const s of r.steps) {
    const det = s.detail.length ? `${s.cost} + ${s.detail.map(([a, b]) => `${a}(${b})`).join(" + ")} = ` : "";
    h += `<tr class="${s.new_best ? "best" : ""}"><td class="mono">${esc(s.path)}</td><td class="mono">${s.cost}</td><td class="mono">${det}<b>${s.bound}</b></td>
      <td><span class="chip ${s.status}">${t("st_" + s.status)}</span>${s.new_best ? " ★" : ""}</td><td class="mono">${s.ub ?? "—"}</td></tr>`;
  }
  return h + "</table></div>" + (r.truncated ? `<p class="muted">${t("truncated")}</p>` : "") + "</div>";
}

/* ---------- 3. Arbre animé ---------- */
const NW = 112, NH = 62, SLOT = 132, LV = 104, PAD = 24, SVGNS = "http://www.w3.org/2000/svg";
let T = null;                                        // état de l'animation
const treePlaying = () => !!(T && T.playing);

function mkEl(tag, attrs, parent) {
  const e = document.createElementNS(SVGNS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}
function buildTree() {
  const kind = lastKind, src = (kind === "milp" ? lastMilp : lastTsp).res, steps = src.steps || [];
  const nodes = new Map();
  const mk = (id, parent, label, bound) => {
    if (!nodes.has(id)) nodes.set(id, { id, parent, label, bound, children: [], stepIdx: -1, createdAt: -1 });
    return nodes.get(id);
  };
  steps.forEach((s, i) => {
    const n = mk(s.id, s.parent, null, null);
    n.stepIdx = i; n.rec = s;
    n.label = kind === "milp" ? (s.parent === null ? t("tr_root") : s.branch) : (s.parent === null ? t("tr_root") + " " + s.label : s.label);
    (s.kids || []).forEach(kd => {
      const c = mk(kd.id, s.id, kd.label, kd.bound);
      c.createdAt = i; n.children.push(kd.id);
    });
  });
  // mise en page stable (calculée une fois pour tout l'arbre)
  let leaf = 0, maxDepth = 0; const pos = new Map();
  const lay = (id, d) => {
    const n = nodes.get(id); maxDepth = Math.max(maxDepth, d);
    if (!n.children.length) { pos.set(id, { x: leaf++ * SLOT, y: d * LV }); return; }
    n.children.forEach(c => lay(c, d + 1));
    const xs = n.children.map(c => pos.get(c).x);
    pos.set(id, { x: (Math.min(...xs) + Math.max(...xs)) / 2, y: d * LV });
  };
  lay(0, 0);
  const W = Math.max(leaf, 1) * SLOT - SLOT + NW + 2 * PAD, H = maxDepth * LV + NH + 2 * PAD;
  const svg = $("treeSvg"); svg.innerHTML = "";
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const gE = mkEl("g", {}, svg), gN = mkEl("g", {}, svg);
  nodes.forEach(n => {                               // arêtes
    if (n.parent === null) return;
    const p = pos.get(n.parent), c = pos.get(n.id), x1 = p.x + PAD + NW / 2, y1 = p.y + PAD + NH, x2 = c.x + PAD + NW / 2, y2 = c.y + PAD, my = (y1 + y2) / 2;
    n.edge = mkEl("path", { class: "te", d: `M${x1} ${y1} C${x1} ${my},${x2} ${my},${x2} ${y2}` }, gE);
    n.edgeLen = n.edge.getTotalLength ? n.edge.getTotalLength() : 200;
    n.edge.style.strokeDasharray = n.edgeLen;
  });
  nodes.forEach(n => {                               // nœuds
    const p = pos.get(n.id); n.x = p.x + PAD; n.y = p.y + PAD;
    n.el = mkEl("g", { class: "tn hide", transform: `translate(${n.x},${n.y})` }, gN);
    const inn = mkEl("g", { class: "in" }, n.el);
    mkEl("rect", { width: NW, height: NH, rx: 11 }, inn);
    n.t1 = mkEl("text", { class: "t1", x: NW / 2, y: 15 }, inn);
    n.t2 = mkEl("text", { class: "t2", x: NW / 2, y: 33 }, inn);
    n.t3 = mkEl("text", { class: "t3", x: NW / 2, y: 52 }, inn);
    const st = mkEl("text", { class: "star", x: NW - 12, y: 17 }, inn); st.textContent = "★";
    n.t1.textContent = "#" + n.id; n.t2.textContent = n.label;
  });
  T = { kind, src, steps, nodes, N: steps.length, k: 0, W, H, scale: 1, playing: false, timer: null, speed: +$("tSpeed").value, run: runId, lang };
  $("tSlider").max = T.N;
  fitTree();
}
function nodeValue(n, sense) {
  const r = n.rec;
  if (!r) return n.bound != null ? (T.kind === "milp" ? (sense === "max" ? "≤ " : "≥ ") : "BI ") + n.bound : "…";
  if (T.kind === "milp") return r.status === "infeasible" ? "∅" : "Z = " + r.z;
  return r.status === "complete" ? `${t("cost")} ${r.cost}` : "BI " + r.bound;
}
function paintTree() {
  const { nodes, k, N, steps, src } = T, sense = lastMilp ? lastMilp.problem.sense : "max";
  const finished = k === N && !src.truncated && src.status === "optimal";
  nodes.forEach(n => {
    const vis = n.createdAt < k, proc = n.stepIdx >= 0 && n.stepIdx < k, cur = n.stepIdx === k - 1 && k > 0;
    let cls = "tn";
    if (!vis) cls += " hide";
    else if (proc) { cls += " " + n.rec.status + (n.rec.new_best ? " best" : "") + (cur ? " cur" : ""); }
    else cls += finished ? " skipped" : " pending";
    n.el.setAttribute("class", cls);
    n.t3.textContent = vis ? nodeValue(proc ? n : { bound: n.bound }, sense) : "";
    if (n.edge) { n.edge.style.strokeDashoffset = vis ? 0 : n.edgeLen; n.edge.setAttribute("class", "te" + (cur ? " cur" : "")); }
  });
  $("tSlider").value = k;
  $("tLabel").textContent = fill(t("tr_step"), { k, n: N });
  $("tPlay").textContent = T.playing ? "⏸" : "▶";
  renderNarration();
  const cur = nodes.get(k > 0 ? steps[k - 1].id : 0);
  if (cur) scrollToNode(cur);
}
function scrollToNode(n) {
  const v = $("treeView"), s = T.scale;
  v.scrollTo({ left: Math.max(0, (n.x + NW / 2) * s - v.clientWidth / 2), top: Math.max(0, n.y * s - v.clientHeight / 3), behavior: "smooth" });
}
function renderNarration() {
  const { k, N, steps, kind, src } = T;
  $("narrTitle").textContent = fill(t("tr_step"), { k, n: N });
  let ps = [], kp = "";
  if (k === 0) ps = [t("tr_ready")];
  else {
    const r = steps[k - 1];
    if (kind === "milp") {
      ps.push(r.parent === null ? t("n_root") : fill(t("n_node"), { id: r.id, b: r.branch }));
      if (r.status === "fractional") ps.push(fill(t("n_fractional"), { z: r.z, v: r.branch_var, val: r.branch_val, l: r.kids[0].label, r: r.kids[1].label }));
      else if (r.status === "integer") ps.push(fill(t("n_integer"), { z: r.z }));
      else if (r.status === "infeasible") ps.push(t("n_infeasible"));
      else ps.push(fill(t("n_pruned"), { z: r.z }));
      if (r.heur !== undefined) ps.push(fill(t("n_heur"), { h: r.heur }));
      const max = lastMilp.problem.sense === "max";
      kp = `<div class="kpi"><b>${r.inc ?? "—"}</b><span>${t("inc")} (${max ? "BI" : "BS"})</span></div><div class="kpi"><b>${r.bnd ?? "—"}</b><span>${t("bnd")} (${max ? "BS" : "BI"})</span></div>`;
    } else {
      const ub = r.ub ?? "∞";
      if (r.parent === null) ps.push(fill(t("n_t_root"), { a: src.names[0], bound: r.bound }));
      else if (r.status === "open") ps.push(fill(t("n_t_open"), { p: r.path, c: r.cost, bound: r.bound, ub }));
      else if (r.status === "pruned") ps.push(fill(t("n_t_pruned"), { p: r.path, bound: r.bound, ub }));
      else { ps.push(fill(t("n_t_complete"), { p: r.path, c: r.cost, ub })); if (r.new_best) ps.push("★ " + t("n_t_best")); }
      kp = `<div class="kpi"><b>${ub}</b><span>${t("ub")}</span></div><div class="kpi"><b>${r.bound}</b><span>${t("bound")}</span></div>`;
    }
    if (k === N) ps.push("✔ " + t("tr_done"));
  }
  $("narr").innerHTML = ps.map(x => `<p>${esc(x)}</p>`).join("");
  $("treeKpis").innerHTML = kp;
}
function renderLegend() {
  $("legend").innerHTML = [["cur", "lg_current"], ["pending", "lg_pending"], ["fractional", "st_fractional"], ["integer", "st_integer"], ["pruned", "st_pruned"], ["skipped", "lg_skipped"]]
    .map(([c, k]) => `<span><i class="${c}"></i>${esc(t(k))}</span>`).join("");
}
function applyZoom() { const s = T.scale; const svg = $("treeSvg"); svg.setAttribute("width", T.W * s); svg.setAttribute("height", T.H * s); }
function fitTree() { const v = $("treeView"); T.scale = Math.min(1, Math.max(0.15, (v.clientWidth - 8) / T.W)); applyZoom(); }
function zoom(f) { T.scale = Math.min(2.5, Math.max(0.15, T.scale * f)); applyZoom(); const cur = T.k > 0 ? T.nodes.get(T.steps[T.k - 1].id) : null; if (cur) scrollToNode(cur); }
function renderTree() {
  const e = $("treeEmpty");
  if (!lastKind) { $("treeBox").hidden = true; e.hidden = false; e.innerHTML = `<p>${t("reason_empty")}</p><button class="b primary" onclick="go('problem')">${t("go_problem")}</button>`; return; }
  e.hidden = true; $("treeBox").hidden = false;
  const keepK = T && T.run === runId ? T.k : 0;
  if (!T || T.run !== runId || T.lang !== lang) { treePause(); buildTree(); T.k = Math.min(keepK, T.N); }
  $("treeTrunc").textContent = T.src.truncated ? fill(t("tr_trunc"), { n: T.N }) : "";
  renderLegend(); paintTree();
}
function treeSet(k) { T.k = Math.max(0, Math.min(T.N, k)); paintTree(); }
function treePause() { if (T) { T.playing = false; clearTimeout(T.timer); if (space === "tree") $("tPlay").textContent = "▶"; } }
function treeTick() {
  clearTimeout(T.timer);
  if (!T.playing) return;
  if (T.k >= T.N) { treePause(); paintTree(); return; }
  treeSet(T.k + 1);
  T.timer = setTimeout(treeTick, 1100 / T.speed);
}
function treePlay() { if (T.k >= T.N) T.k = 0; T.playing = true; treeTick(); }
$("tPlay").onclick = () => T && (T.playing ? (treePause(), paintTree()) : treePlay());
$("tNext").onclick = () => { if (T) { treePause(); treeSet(T.k + 1); } };
$("tPrev").onclick = () => { if (T) { treePause(); treeSet(T.k - 1); } };
$("tFirst").onclick = () => { if (T) { treePause(); treeSet(0); } };
$("tLast").onclick = () => { if (T) { treePause(); treeSet(T.N); } };
$("tSlider").oninput = e => { if (T) { treePause(); treeSet(+e.target.value); } };
$("tSpeed").onchange = e => { if (T) T.speed = +e.target.value; };
$("zIn").onclick = () => T && zoom(1.25); $("zOut").onclick = () => T && zoom(0.8); $("zFit").onclick = () => T && fitTree();
document.addEventListener("keydown", e => {
  if (space !== "tree" || !T || /^(INPUT|SELECT|TEXTAREA)$/.test(e.target.tagName)) return;
  if (e.key === "ArrowRight") { treePause(); treeSet(T.k + 1); } else if (e.key === "ArrowLeft") { treePause(); treeSet(T.k - 1); }
  else if (e.key === " ") { e.preventDefault(); $("tPlay").click(); }
});

/* ---------- fenêtre d'aperçu / impression ---------- */
function printUrl(url) {
  const f = document.createElement("iframe");
  f.style.cssText = "position:fixed;right:0;bottom:0;width:0;height:0;border:0";
  f.onload = () => setTimeout(() => {
    try { f.contentWindow.focus(); f.contentWindow.print(); }
    catch (_) { window.open(url, "_blank"); toast(t("print_fail")); }
  }, 450);
  f.src = url; document.body.appendChild(f); setTimeout(() => f.remove(), 120000);
}
function saveUrl(url, name) {
  const a = Object.assign(document.createElement("a"), { href: url, download: name });
  document.body.appendChild(a); a.click(); a.remove();
}
let doc = null;
function openDoc(title, url, name) {
  doc = { url, name }; $("mTitle").textContent = title; $("mFrame").src = url; $("modal").hidden = false;
}
function closeDoc() { $("modal").hidden = true; $("mFrame").removeAttribute("src"); if (doc && doc.blob) URL.revokeObjectURL(doc.url); doc = null; }
$("mClose").onclick = closeDoc; $("mPrint").onclick = () => doc && printUrl(doc.url); $("mDl").onclick = () => doc && saveUrl(doc.dlUrl || doc.url, doc.name);
$("modal").addEventListener("click", e => { if (e.target.id === "modal") closeDoc(); });
document.addEventListener("keydown", e => { if (e.key === "Escape" && !$("modal").hidden) closeDoc(); });
async function coursePdf(title, sections) {
  const blob = await (await post("/api/course_pdf", { title, sections, lang })).blob();
  return URL.createObjectURL(blob);
}

/* ---------- 4. Cours (choix du cours, ajout, impression) ---------- */
let mine = [], sel = null, editing = null;              // sel : {type:"core", i} | {type:"mine", id}
const LANGTAG = { all: "·", fr: "FR", en: "EN", ar: "AR" };
function md(src) {
  let html = "", list = false;
  const inline = s => esc(s).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>");
  for (const raw of String(src).split(/\r?\n/)) {
    const l = raw.trim();
    if (/^[-*] /.test(l)) { if (!list) { html += "<ul>"; list = true; } html += `<li>${inline(l.slice(2))}</li>`; continue; }
    if (list) { html += "</ul>"; list = false; }
    if (!l) continue;
    html += l.startsWith("#") ? `<h4>${inline(l.replace(/^#+\s*/, ""))}</h4>` : `<p>${inline(l)}</p>`;
  }
  return html + (list ? "</ul>" : "");
}
async function loadMine() { try { mine = await (await fetch("/api/courses")).json(); } catch (_) { mine = []; } renderCourse(); }
function renderCourse() {
  $("topics").innerHTML = COURSE.map((e, i) => `<button class="${sel && sel.type === "core" && sel.i === i ? "on" : ""}" data-core="${i}">${esc(e[lang][0])}</button>`).join("");
  $("myTopics").innerHTML = mine.length ? mine.map(c => `<button class="${sel && sel.type === "mine" && sel.id === c.id ? "on" : ""}" data-mine="${c.id}"><span>${c.kind === "pdf" ? "📄 " : ""}${esc(c.title)}</span><span class="tag">${LANGTAG[c.lang] || "·"}</span></button>`).join("")
    : `<p class="muted" style="margin:4px 12px">${t("c_none_mine")}</p>`;
  renderLesson();
}
function toolbar(extra) {
  return `<div class="ltool">${extra}</div>`;
}
function renderLesson() {
  const box = $("lesson");
  if (editing) { renderForm(); return; }
  if (!sel) { box.innerHTML = `<p class="muted">${t("course_pick")}</p>`; return; }
  if (sel.type === "core") {
    const [title, body] = COURSE[sel.i][lang];
    box.innerHTML = toolbar(`<button class="b sm primary" id="lPrev">${t("c_preview")}</button><button class="b sm" id="lPrint">${t("c_print")}</button><button class="b sm" id="lDl">${t("c_dl")}</button>`)
      + `<h3 class="ttl">${esc(title)}</h3><p>${esc(body)}</p>`;
    const sec = [{ title, body }];
    $("lPrev").onclick = async () => { try { const u = await coursePdf(title, sec); doc = null; openDoc(title, u, title + ".pdf"); doc.blob = true; } catch (e) { toast(e.message); } };
    $("lPrint").onclick = async () => { try { const u = await coursePdf(title, sec); printUrl(u); } catch (e) { toast(e.message); } };
    $("lDl").onclick = async () => { try { saveUrl(await coursePdf(title, sec), title + ".pdf"); } catch (e) { toast(e.message); } };
    return;
  }
  const c = mine.find(x => x.id === sel.id);
  if (!c) { sel = null; renderLesson(); return; }
  const own = `<span class="sp"></span><button class="b sm" id="lEdit">${t("c_edit")}</button><button class="b sm danger" id="lDel">${t("c_delete")}</button>`;
  if (c.kind === "pdf") {
    const url = `/api/courses/${c.id}/file`;
    box.innerHTML = toolbar(`<button class="b sm primary" id="lPrev">${t("c_preview")}</button><button class="b sm" id="lPrint">${t("c_print")}</button><button class="b sm" id="lDl">${t("c_dl")}</button>` + own)
      + `<h3 class="ttl">${esc(c.title)}</h3>${c.body ? md(c.body) : ""}<iframe src="${url}" title="${esc(c.title)}"></iframe>`;
    $("lPrev").onclick = () => openDoc(c.title, url, c.filename || "cours.pdf");
    $("lPrint").onclick = () => printUrl(url);
    $("lDl").onclick = () => saveUrl(url + "?dl=1", c.filename || "cours.pdf");
  } else {
    box.innerHTML = toolbar(`<button class="b sm primary" id="lPrev">${t("c_preview")}</button><button class="b sm" id="lPrint">${t("c_print")}</button><button class="b sm" id="lDl">${t("c_dl")}</button>` + own)
      + `<h3 class="ttl">${esc(c.title)}</h3>${md(c.body)}`;
    const sec = [{ title: c.title, body: c.body }];
    $("lPrev").onclick = async () => { try { const u = await coursePdf(c.title, sec); doc = null; openDoc(c.title, u, c.title + ".pdf"); doc.blob = true; } catch (e) { toast(e.message); } };
    $("lPrint").onclick = async () => { try { printUrl(await coursePdf(c.title, sec)); } catch (e) { toast(e.message); } };
    $("lDl").onclick = async () => { try { saveUrl(await coursePdf(c.title, sec), c.title + ".pdf"); } catch (e) { toast(e.message); } };
  }
  $("lEdit").onclick = () => { editing = { id: c.id }; renderLesson(); };
  $("lDel").onclick = async () => {
    if (!confirm(t("c_confirm_del"))) return;
    await fetch(`/api/courses/${c.id}`, { method: "DELETE" }); sel = null; await loadMine();
  };
}
function renderForm() {
  const c = editing.id ? mine.find(x => x.id === editing.id) : null;
  $("lesson").innerHTML = `<h3 class="ttl">${t(c ? "c_edit_title" : "c_new")}</h3>
    <form class="form" id="cForm">
      <label class="f"><span>${t("c_title")}</span><input name="title" required maxlength="200" value="${esc(c ? c.title : "")}"></label>
      <label class="f"><span>${t("c_lang")}</span><select name="lang">${["all", "fr", "en", "ar"].map(l => `<option value="${l}" ${c && c.lang === l ? "selected" : ""}>${l === "all" ? t("c_all") : { fr: "Français", en: "English", ar: "العربية" }[l]}</option>`).join("")}</select></label>
      <label class="f"><span>${t("c_body")}</span><textarea name="body" rows="12">${esc(c ? c.body : "").replace(/^—$/, "")}</textarea><span class="muted">${t("c_hint")}</span></label>
      <label class="f"><span>${t("c_import")}</span><input type="file" id="cTxt" accept=".txt,.md,text/plain"></label>
      <label class="f"><span>${t("c_file")}${c && c.kind === "pdf" ? " — " + esc(c.filename || "PDF") : ""}</span><input type="file" name="file" accept="application/pdf,.pdf"></label>
      <div class="row"><button class="b primary" type="submit">${t("c_save")}</button><button class="b" type="button" id="cCancel">${t("c_cancel")}</button><span class="muted" id="cMsg"></span></div>
    </form>`;
  $("cTxt").onchange = e => {
    const f = e.target.files[0]; if (!f) return;
    const rd = new FileReader();
    rd.onload = () => { const form = $("cForm"); form.body.value = rd.result; if (!form.title.value) form.title.value = f.name.replace(/\.[^.]+$/, ""); };
    rd.readAsText(f);
  };
  $("cCancel").onclick = () => { editing = null; renderLesson(); };
  $("cForm").onsubmit = async e => {
    e.preventDefault();
    const fd = new FormData(e.target);
    try {
      const r = await fetch(editing.id ? `/api/courses/${editing.id}` : "/api/courses", { method: editing.id ? "PUT" : "POST", body: fd });
      const data = await r.json(); if (!r.ok) throw new Error(data.error);
      editing = null; sel = { type: "mine", id: data.id }; await loadMine();
    } catch (err) { $("cMsg").textContent = t("error") + " : " + err.message; }
  };
}
$("topics").onclick = e => { const b = e.target.closest("button[data-core]"); if (b) { editing = null; sel = { type: "core", i: +b.dataset.core }; renderCourse(); } };
$("myTopics").onclick = e => { const b = e.target.closest("button[data-mine]"); if (b) { editing = null; sel = { type: "mine", id: b.dataset.mine }; renderCourse(); } };
$("cAdd").onclick = () => { editing = {}; sel = null; renderCourse(); };
$("cAll").onclick = async () => {
  try { const u = await coursePdf(t("nav_course") + " — Branch and Bound", COURSE.map(e => ({ title: e[lang][0], body: e[lang][1] }))); doc = null; openDoc(t("c_dl_all"), u, "cours_branch_and_bound.pdf"); doc.blob = true; }
  catch (err) { toast(err.message); }
};

/* ---------- 5. PDF : aperçu puis choix de télécharger, imprimer ou non ---------- */
let pdf = { key: null, url: null, dismissed: false };
function clearPdf() { if (pdf.url) URL.revokeObjectURL(pdf.url); pdf = { key: null, url: null, dismissed: false }; $("pdfFrame").removeAttribute("src"); }
async function loadPreview() {
  const empty = $("pdfEmpty"), box = $("pdfBox");
  if (!lastKind) { box.hidden = true; empty.hidden = false; empty.innerHTML = `<p>${t("pdf_none")}</p><button class="b primary" onclick="go('problem')">${t("go_problem")}</button>`; return; }
  const key = `${runId}-${lang}`;
  if (pdf.dismissed && pdf.key === key) {
    box.hidden = true; empty.hidden = false;
    empty.innerHTML = `<p>${t("pdf_dismissed")}</p><button class="b" id="pdfAgain">${t("pdf_again")}</button>`;
    $("pdfAgain").onclick = () => { pdf.dismissed = false; loadPreview(); }; return;
  }
  empty.hidden = true; box.hidden = false;
  if (pdf.key === key && pdf.url) return;
  clearPdf(); $("pdfInfo").textContent = t("solving");
  try {
    const src = lastKind === "milp" ? lastMilp : lastTsp;
    const blob = await (await post("/api/pdf", { kind: lastKind, problem: src.problem, lang })).blob();
    pdf = { key, url: URL.createObjectURL(blob), dismissed: false };
    $("pdfFrame").src = pdf.url; $("pdfInfo").textContent = t("pdf_ready");
  } catch (err) { $("pdfInfo").textContent = t("error") + " : " + err.message; }
}
$("pdfDl").onclick = () => { if (pdf.url) { saveUrl(pdf.url, `branch_and_bound_${lastKind}_${lang}.pdf`); $("pdfInfo").textContent = t("pdf_saved"); } };
$("pdfPrint").onclick = () => pdf.url && printUrl(pdf.url);
$("pdfSkip").onclick = () => { const k = pdf.key; clearPdf(); pdf = { key: k, url: null, dismissed: true }; loadPreview(); };

/* ---------- Chat (inchangé) ---------- */
function addMsg(role, text) {
  const d = document.createElement("div"); d.className = "msg " + (role === "user" ? "user" : "bot"); d.textContent = text;
  $("msgs").appendChild(d); $("msgs").scrollTop = $("msgs").scrollHeight;
}
function chatContext() {
  if (lastKind === "milp") { const r = lastMilp.res;
    return { kind: "milp", status: r.status, z: r.z, nodes: r.nodes, root_z: r.root && r.root.z, gap: r.gap,
      nonzero: r.x ? r.x.map((v, j) => v ? `x${j + 1}=${v}` : null).filter(Boolean).join(", ").slice(0, 600) : "" }; }
  if (lastKind === "tsp") { const r = lastTsp.res; return { kind: "tsp", tour: r.tour, cost: r.cost, nodes: r.nodes }; }
  return null;
}
$("chatBtn").onclick = () => { $("chat").classList.toggle("on"); if (!$("msgs").children.length) addMsg("bot", t("chat_hello")); $("chatIn").focus(); };
$("chatClose").onclick = () => $("chat").classList.remove("on");
$("chatForm").onsubmit = async e => {
  e.preventDefault();
  const q = $("chatIn").value.trim(); if (!q) return;
  $("chatIn").value = ""; addMsg("user", q); chatHist.push({ role: "user", content: q });
  try {
    const r = await (await post("/api/chat", { history: chatHist, lang, context: chatContext() })).json();
    chatHist.push({ role: "assistant", content: r.reply }); addMsg("bot", r.reply);
  } catch (err) { addMsg("bot", t("error") + " : " + err.message); chatHist.pop(); }
};

/* ---------- Langue ---------- */
function applyLang() {
  document.documentElement.lang = lang; document.documentElement.dir = lang === "ar" ? "rtl" : "ltr";
  document.querySelectorAll("[data-i]").forEach(el => { if (el.tagName !== "INPUT" && el.dataset.i in UI[lang]) el.textContent = t(el.dataset.i); });
  $("chatIn").placeholder = t("chat_ph"); document.title = t("title");
  for (const [id, k] of [["tFirst", "tr_first"], ["tPrev", "tr_prev"], ["tPlay", "tr_play"], ["tNext", "tr_next"], ["tLast", "tr_last"]]) { $(id).title = t(k); $(id).setAttribute("aria-label", t(k)); }
  $("zIn").textContent = t("tr_zin"); $("zOut").textContent = t("tr_zout");
  $("mPrint").textContent = t("c_print"); $("mDl").textContent = t("c_dl"); $("mClose").textContent = t("c_close");
  renderGrid(); renderTspGrid(); renderCourse();
  if (space === "reason") renderReason();
  if (space === "tree") renderTree();
  if (space === "pdf") loadPreview();
}
$("lang").onchange = e => { lang = e.target.value; applyLang(); };

/* ---------- Démarrage : 50 variables aléatoires + exemple TSP ---------- */
$("random").click(); $("tspEx").click(); applyLang(); loadMine();
</script>
</body>
</html>
'''


# ============================================================================
# 6. APPLICATION FLASK
# ============================================================================
app = Flask(__name__)

MAX_CITIES = 20          # TSP uniquement : le nombre de variables du PLNE n'est pas limité
MAX_UPLOAD = 40 * 1024 * 1024


class BadInput(ValueError):
    pass


def _num(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise BadInput(f"valeur numérique invalide : {v!r}")
    if x != x or abs(x) > 1e9:
        raise BadInput(f"valeur hors limites : {v!r}")
    return x


def parse_milp(d):
    c = [_num(v) for v in d.get("c", [])]
    n = len(c)
    if n < 1:
        raise BadInput("au moins une variable est nécessaire")
    cons = []
    for row in d.get("constraints", []):
        a = [_num(v) for v in row.get("a", [])]
        if len(a) != n:
            raise BadInput("chaque contrainte doit avoir n coefficients")
        op = row.get("op", "<=")
        if op not in ("<=", ">=", "="):
            raise BadInput("signe de contrainte invalide")
        cons.append({"a": a, "op": op, "b": _num(row.get("b"))})
    if not cons:
        raise BadInput("au moins une contrainte est nécessaire")
    types = d.get("types") or ["integer"] * n
    if len(types) != n or any(t not in ("integer", "binary", "continuous") for t in types):
        raise BadInput("types de variables invalides")
    return {
        "c": c, "constraints": cons, "types": types,
        "sense": "min" if d.get("sense") == "min" else "max",
        "strategy": d.get("strategy") if d.get("strategy") in ("best", "dfs", "bfs") else "best",
        "max_nodes": int(max(_num(d.get("max_nodes", 3000)), 1)),
        "time_limit": max(_num(d.get("time_limit", 60)), 1),
    }


def parse_tsp(d):
    D = [[_num(v) for v in row] for row in d.get("D", [])]
    k = len(D)
    if not 3 <= k <= MAX_CITIES or any(len(r) != k for r in D):
        raise BadInput(f"matrice carrée de 3 à {MAX_CITIES} villes attendue")
    return {"D": D}


@app.errorhandler(BadInput)
def bad_input(e):
    return jsonify({"error": str(e)}), 400


@app.route("/")
def index():
    return render_template_string(INDEX_HTML, ui=UI, course=COURSE)


@app.post("/api/solve")
def api_solve():
    p = parse_milp(request.get_json(force=True))
    res = solve_milp(p["c"], p["constraints"], p["sense"], p["types"],
                     p["strategy"], p["max_nodes"], p["time_limit"])
    res["latex"] = model_text(p["c"], p["constraints"], p["sense"], p["types"], latex=True)
    return jsonify(res)


@app.post("/api/tsp")
def api_tsp():
    p = parse_tsp(request.get_json(force=True))
    return jsonify(solve_tsp(p["D"]))


@app.post("/api/chat")
def api_chat():
    d = request.get_json(force=True)
    history = [m for m in d.get("history", []) if m.get("role") in ("user", "assistant") and m.get("content")]
    if not history or history[-1]["role"] != "user":
        raise BadInput("message vide")
    text, source = answer(history, d.get("lang", "fr"), d.get("context"))
    return jsonify({"reply": text, "source": source})


@app.post("/api/pdf")
def api_pdf():
    d = request.get_json(force=True)
    lang = d.get("lang", "fr")
    if d.get("kind") == "tsp":
        p = parse_tsp(d["problem"])
        data = tsp_pdf(p, solve_tsp(p["D"]), lang)
    else:
        p = parse_milp(d["problem"])
        res = solve_milp(p["c"], p["constraints"], p["sense"], p["types"],
                         p["strategy"], p["max_nodes"], p["time_limit"])
        data = milp_pdf(p, res, lang)
    return send_file(io.BytesIO(data), mimetype="application/pdf",
                     as_attachment=True, download_name=f"branch_and_bound_{lang}.pdf")


# ---------------------------------------------------------------------------
# Cours ajoutés par l'utilisateur (texte ou document PDF), enregistrés dans ./data
# ---------------------------------------------------------------------------
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
COURSES_FILE = os.path.join(DATA_DIR, "courses.json")
FILES_DIR = os.path.join(DATA_DIR, "files")
_lock = threading.Lock()


def _load_courses():
    try:
        with open(COURSES_FILE, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return []


def _save_courses(items):
    os.makedirs(DATA_DIR, exist_ok=True)
    tmp = COURSES_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=1)
    os.replace(tmp, COURSES_FILE)


def _check_id(cid):
    if not re.fullmatch(r"[0-9a-f]{32}", cid):
        raise BadInput("identifiant de cours invalide")


def _course_from_form(existing=None):
    title = request.form.get("title", "").strip()[:200]
    if not title:
        raise BadInput("le titre est obligatoire")
    lang = request.form.get("lang", "all")
    item = dict(existing or {"id": uuid.uuid4().hex, "created": time.time(), "kind": "text"})
    item.update(title=title, lang=lang if lang in ("all", "fr", "en", "ar") else "all",
                body=request.form.get("body", "").strip())
    up = request.files.get("file")
    if up and up.filename:
        data = up.read(MAX_UPLOAD + 1)
        if len(data) > MAX_UPLOAD:
            raise BadInput("fichier trop volumineux (40 Mo maximum)")
        if not data.startswith(b"%PDF"):
            raise BadInput("le fichier doit être un PDF")
        os.makedirs(FILES_DIR, exist_ok=True)
        with open(os.path.join(FILES_DIR, item["id"] + ".pdf"), "wb") as out:
            out.write(data)
        item["kind"] = "pdf"
        item["filename"] = re.sub(r"[^\w.\- ]", "_", up.filename)[:80]
    if item["kind"] == "text" and not item["body"]:
        raise BadInput("le contenu du cours est obligatoire")
    return item


@app.get("/api/courses")
def api_courses():
    with _lock:
        return jsonify(_load_courses())


@app.post("/api/courses")
def api_course_add():
    with _lock:
        item = _course_from_form()
        items = _load_courses()
        items.append(item)
        _save_courses(items)
    return jsonify(item)


@app.put("/api/courses/<cid>")
def api_course_edit(cid):
    _check_id(cid)
    with _lock:
        items = _load_courses()
        for i, it in enumerate(items):
            if it["id"] == cid:
                items[i] = _course_from_form(it)
                _save_courses(items)
                return jsonify(items[i])
    raise BadInput("cours introuvable")


@app.delete("/api/courses/<cid>")
def api_course_delete(cid):
    _check_id(cid)
    with _lock:
        items = [it for it in _load_courses() if it["id"] != cid]
        _save_courses(items)
        try:
            os.remove(os.path.join(FILES_DIR, cid + ".pdf"))
        except OSError:
            pass
    return jsonify({"ok": True})


@app.get("/api/courses/<cid>/file")
def api_course_file(cid):
    _check_id(cid)
    path = os.path.join(FILES_DIR, cid + ".pdf")
    if not os.path.exists(path):
        raise BadInput("document introuvable")
    name = next((it.get("filename") for it in _load_courses() if it["id"] == cid), None) or "cours.pdf"
    resp = send_file(path, mimetype="application/pdf", as_attachment=request.args.get("dl") == "1",
                     download_name=name)
    resp.headers["X-Content-Type-Options"] = "nosniff"
    return resp


@app.post("/api/course_pdf")
def api_course_pdf():
    d = request.get_json(force=True)
    sections = [{"title": str(x.get("title", "")), "body": str(x.get("body", ""))} for x in d.get("sections", [])]
    if not sections:
        raise BadInput("aucun cours à exporter")
    data = course_pdf(str(d.get("title") or sections[0]["title"]), sections, d.get("lang", "fr"))
    return send_file(io.BytesIO(data), mimetype="application/pdf", as_attachment=False, download_name="cours.pdf")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)