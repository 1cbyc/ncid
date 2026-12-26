import argparse
import json
from pathlib import Path

from ncid.data import ROOT
from ncid.export_edge import export_edge_bundle, predict_from_edge_bundle
from ncid.iaa import compute_iaa


def main() -> None:
    parser = argparse.ArgumentParser(prog="ncid", description="NCID command-line toolkit.")
    sub = parser.add_subparsers(dest="command", required=True)

    pred = sub.add_parser("predict", help="Classify a Nigerian commerce message locally.")
    pred.add_argument("text", help="Buyer message text (1-500 chars).")
    pred.add_argument("--weights", type=Path, default=ROOT / "edge-demo/src/model-weights.json")

    exp = sub.add_parser("export-edge", help="Export lexical+calibrated+multi-label edge weights.")
    exp.add_argument("--output", type=Path, default=ROOT / "edge-demo/src/model-weights.json")

    iaa = sub.add_parser("iaa", help="Compute Cohen's/Fleiss' kappa across blind review CSVs.")
    iaa.add_argument("--reviews", nargs="+", required=True, type=Path)
    iaa.add_argument("--key", type=Path, default=None)

    args = parser.parse_args()
    if args.command == "export-edge":
        print(json.dumps(export_edge_bundle(args.output), indent=2))
        return
    if args.command == "iaa":
        print(json.dumps(compute_iaa(args.reviews, args.key), indent=2))
        return
    if not args.weights.exists():
        export_edge_bundle(args.weights)
    bundle = json.loads(args.weights.read_text())
    result = predict_from_edge_bundle(bundle, args.text)
    top3 = sorted(result["calibrated_probabilities"].items(), key=lambda kv: kv[1], reverse=True)[:3]
    multi = sorted(
        k for k, v in result["multi_label_probabilities"].items()
        if v >= bundle["multi_label"]["threshold"]
    )
    print(json.dumps({
        "prediction": result["prediction"],
        "top_calibrated": [{"label": k, "score": round(v, 4)} for k, v in top3],
        "multi_label_candidates": multi,
        "notice": bundle["notice"],
    }, indent=2))


if __name__ == "__main__":
    main()
