"""Print speaker-independent PT-BR & cross-dialect PT-PT UAR summary from artifacts/results.json."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voice_emotion.config import ARTIFACTS_DIR, PLOTS_DIR
from voice_emotion.models.factory import MODEL_METADATA
from voice_emotion.training.plotting import plot_confusion_matrix


def main() -> None:
    parser = argparse.ArgumentParser(description="Print UAR summary and optionally regenerate confusion plots.")
    parser.add_argument("--replot", action="store_true", help="Regenerate confusion matrix PNGs.")
    args = parser.parse_args()

    results_path = ARTIFACTS_DIR / "results.json"
    if not results_path.exists():
        print(f"No results found at {results_path}. Run `uv run python scripts/train.py` first.")
        sys.exit(1)

    data = json.loads(results_path.read_text(encoding="utf-8"))
    data.pop("comparison_plot", None)

    cleaned_models = {}
    for key, info in data["models"].items():
        if key not in MODEL_METADATA:
            continue
        meta = MODEL_METADATA[key]
        info["display_name"] = meta["display_name"]
        info["subtitle"] = meta["subtitle"]
        info["family"] = meta["family"]
        info["description"] = meta["description"]
        cleaned_models[key] = info
    data["models"] = cleaned_models
    data["best_model"] = max(
        cleaned_models.keys(),
        key=lambda k: float(cleaned_models[k]["oof_metrics"]["uar_pct"]),
    )

    cross = data.get("cross_dialect", {}).get("models", {})
    print(
        f"Corpus   : emoUERJ ({data['total_clips']} clips, {data['total_speakers']} speakers, "
        f"{data['n_folds']}-fold Leave-Speakers-Out CV)\n"
        f"Classes  : {data['class_names']} (chance: 25.0%)\n"
    )

    header = f"{'CNN Architecture':<24} {'Params':>22} {'PT-BR UAR':>16} {'PT-PT UAR':>12}"
    print(header)
    print("-" * len(header))
    ordered = sorted(
        cleaned_models.items(),
        key=lambda kv: float(kv[1]["oof_metrics"]["uar_pct"]),
        reverse=True,
    )
    for key, info in ordered:
        tot_m = info["params"]["total"] / 1e6
        trn_m = info["params"]["trainable"] / 1e6
        p_str = f"{tot_m:.2f}M" if info["params"]["trainable"] == info["params"]["total"] else f"{tot_m:.2f}M ({trn_m:.2f}M ft)"
        br_str = f"{info['oof_metrics']['uar_pct']:.1f}% (±{info['fold_uar_std_pct']:.1f}%)"
        pt_str = f"{cross[key]['uar_pct']:.1f}%" if key in cross else "--"
        print(f"{info['display_name']:<24} {p_str:>22} {br_str:>16} {pt_str:>12}")

    if args.replot:
        results_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        for key, info in cleaned_models.items():
            plot_confusion_matrix(
                cm_pct=info["oof_metrics"]["confusion_matrix_pct"],
                class_names=data["class_names"],
                title=f"{info['display_name']} — OOF Speaker-Independent (emoUERJ)",
                output_path=PLOTS_DIR / f"confusion_{key}.png",
            )
            if key in cross:
                plot_confusion_matrix(
                    cm_pct=cross[key]["confusion_matrix_pct"],
                    class_names=data["class_names"],
                    title=f"{info['display_name']} — PT-BR → PT-PT (EmoProsodyPort)",
                    output_path=PLOTS_DIR / f"cross_confusion_{key}.png",
                )
        print(f"\nUpdated results.json and regenerated confusion matrices in: {PLOTS_DIR}")


if __name__ == "__main__":
    main()
