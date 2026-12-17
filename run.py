"""Commandes du projet. Lancer `python run.py -h` pour l'aide.

Ordre conseillé (recette en 7 étapes) :
  check -> inspect -> (validation C1) -> plan -> cv -> compare -> note -> decide -> submit -> status
"""
import argparse
import json
import sys
from pathlib import Path

from quidlab.config import ConfigError, check_config, load_config
from quidlab import evaluate as ev

ROOT = Path(__file__).resolve().parent


def main(argv=None):
    p = argparse.ArgumentParser(description="Projet Kaggle — méthode QUID")
    p.add_argument("--root", default=str(ROOT), help="dossier du projet (par défaut : celui de run.py)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="vérifier config.json (point C1)")
    sub.add_parser("inspect", help="inspecter les données -> runs/inspection.md")
    s = sub.add_parser("plan", help="écrire le plan et le budget AVANT de lancer")
    s.add_argument("ids", nargs="+")
    s = sub.add_parser("cv", help="lancer des expériences en validation croisée")
    s.add_argument("ids", nargs="+")
    s.add_argument("--auteur")
    s = sub.add_parser("compare", help="comparer deux essais fold par fold")
    s.add_argument("a")
    s.add_argument("b")
    sub.add_parser("journal", help="afficher le journal des expériences")
    s = sub.add_parser("note", help="noter la décision d'un essai dans le journal")
    s.add_argument("id")
    s.add_argument("--decision", required=True, choices=["gardé", "abandonné", "à confirmer"])
    s.add_argument("--suivante", default="", help="prochaine hypothèse")
    s = sub.add_parser("decide", help="figer la version retenue (journal/decision.json)")
    s.add_argument("id")
    s.add_argument("--regle", required=True)
    s.add_argument("--preuve", required=True)
    s.add_argument("--limite", required=True)
    s = sub.add_parser("seuil", help="décision métier : choisir un seuil sur les OOF d'un essai")
    s.add_argument("id")
    s.add_argument("--rappel", type=float, default=0.90, help="rappel minimal visé (défaut 0.90)")
    s.add_argument("--capacite", type=float, help="part des patients qu'on peut tester (ex. 0.5)")
    s.add_argument("--cout-fn", type=float, help="coût d'un diabétique raté, en nombre de tests en trop")
    s.add_argument("--groupes", nargs="*", default=[], help="colonnes pour le rappel par sous-groupe")
    s = sub.add_parser("submit", help="réentraîner la version figée et écrire un CSV contrôlé")
    s.add_argument("--mode", choices=["refit", "folds"], default="refit")
    s = sub.add_parser("status", help="noter le statut RÉEL reçu sur Kaggle")
    s.add_argument("fichier")
    s.add_argument("--statut", required=True, choices=["créé", "accepté", "évalué", "refusé", "en attente"])
    s.add_argument("--score", type=float)
    s.add_argument("--note", default="")
    args = p.parse_args(argv)

    try:
        if args.cmd == "check":
            cfg = load_config(args.root)
            problems = check_config(cfg)
            if problems:
                print("À compléter avant le point C1 :\n- " + "\n- ".join(problems))
                return 1
            print("config.json complet.", "Protocole validé." if cfg.protocol_approved else
                  "Il reste à faire valider le point C1 puis passer protocol_approved à true.")
            return 0
        if args.cmd == "inspect":
            cfg = load_config(args.root)
            if check_config(cfg):
                raise ConfigError("Compléter config.json d'abord (python run.py check)")
            from quidlab.data import inspect
            out, text = inspect(cfg)
            print(text)
            print(f"\nRapport écrit : {out}")
            return 0
        cfg = load_config(args.root, require_approved=args.cmd in {"plan", "cv", "submit"})
        if args.cmd == "plan":
            print(json.dumps(ev.plan(cfg, args.ids), indent=1, ensure_ascii=False))
        elif args.cmd == "cv":
            for e in args.ids:
                r = ev.run_experiment(cfg, e, author=args.auteur)
                print(f"{e} : moyenne {r['mean']:.6f} (écart-type {r['std']:.6f}) — {r['seconds']} s")
        elif args.cmd == "compare":
            df, verdict = ev.compare(cfg, args.a, args.b)
            print(df.to_string(index=False))
            print(verdict)
        elif args.cmd == "journal":
            j = ev.read_journal(cfg)
            cols = ["experiment_id", "parent", "change", "metric_value", "metric_std", "seconds", "decision"]
            print(j[cols].to_string(index=False) if len(j) else "Journal vide.")
        elif args.cmd == "note":
            ev.set_decision(cfg, args.id, args.decision, args.suivante)
            print("Journal mis à jour.")
        elif args.cmd == "decide":
            print("Décision figée :", ev.decide(cfg, args.id, args.regle, args.preuve, args.limite))
        elif args.cmd == "seuil":
            from quidlab.threshold import report
            path, text = report(cfg, args.id, args.rappel, args.capacite, args.cout_fn, 1.0, args.groupes)
            print(text)
            print(f"\nRapport écrit : {path}")
        elif args.cmd == "submit":
            path, note = ev.submit(cfg, args.mode)
            print(f"Fichier contrôlé : {path} ({note})")
            print("À déposer À LA MAIN sur Kaggle, puis : python run.py status", path.name, "--statut ...")
        elif args.cmd == "status":
            print(ev.record_status(cfg, args.fichier, args.statut, args.score, args.note).to_string(index=False))
    except (ConfigError, FileNotFoundError, KeyError, RuntimeError, ValueError, AssertionError) as e:
        print(f"ARRÊT : {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
