"""build_paired_grid.py - paired physical on/off grid (2026-12-01).

User rule: every physics-baseline power/wind experiment must be paired, on
the SAME data and SAME cleaning setting, with a no-physics control at the
same model/state/D/H/budget. This script emits the paired queue cells:

  arms:      physics = wake ("NWP+wake-corrected baseline")
             control = none (mainline, no physics baseline) - explicitly
             runnable, same everything else
  cleaning:  teammate | original | causal (see configs/extension.env):
             - teammate: the repo parts/cold_start hard rules with the
               documented causal adaptations (l1_gap causalized; L3 stays
               diagnostic) - DEFAULT on the teammate side
             - original: our base validity only (had_raw_row & scada_valid
               & finite); this is the "no added cleaning" control, NOT a
               no-validation run
             - causal: our additional causal hard rules (NOT teammate
               cleaning; kept as a separate named arm)
  models:    chronos2, timesfm3 (QKVO; the already-approved scope)
  D x H:     7/14/30/90 x 6/24/144

Cells carry wind_arm (wake/none) and cleaning tags; cell_ids stay unique.
Report truth/mask are ONE registered reference (build_report_reference.py);
score_paired.py asserts both arms score against the same reference hash.

Usage:
  python build_paired_grid.py --run-root DIR [--cleaning teammate] \
      [--append]        # append to queue_w1/w2 (interleaved), else print
"""
import argparse
import json
from pathlib import Path

MODELS = ["chronos2", "timesfm3"]
DS = ["7", "14", "30", "90"]
HS = [6, 24, 144]
PHYS = ["none", "wake"]  # none = no-physics control (mainline)


def cells(cleaning):
    out = []
    for phys in PHYS:
        for D in DS:
            for H in HS:
                for b in MODELS:
                    wa = None if phys == "none" else phys
                    tag = {"cleaning": cleaning, "physics": phys}
                    tr = {"kind": "train", "base": b, "D": D, "H": H,
                          "arm": "attn_qkvo", **tag}
                    ev = {"kind": "eval", "base": b, "D": D, "H": H,
                          "arm": "attn_qkvo", "adapter": True, **tag}
                    if wa:
                        tr["wind_arm"] = wa
                        ev["wind_arm"] = wa
                    if cleaning != "original":
                        tr["cleaning"] = cleaning
                        ev["cleaning"] = cleaning
                    is_fp = (D in ("7", "14") and H == 144)
                    if (wa or cleaning != "original") and not is_fp:
                        tr["blocked_reason"] =                             "awaiting first-piece gate"
                        ev["blocked_reason"] =                             "awaiting first-piece gate"
                    out += [tr, ev]
                    # derived power pair: per-turbine wind -> D-fit mapping
                    # -> farm sum, depending on THIS arm's wind eval
                    pa = {"kind": "powerA", "base": f"{b}_lora",
                          "D": D, "H": H, **tag}
                    if wa:
                        pa["wind_arm"] = wa
                    if cleaning != "original":
                        pa["cleaning"] = cleaning
                    out.append(pa)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--cleaning", default="teammate",
                    choices=["teammate", "original", "causal"])
    ap.add_argument("--append", action="store_true")
    args = ap.parse_args()
    R = Path(args.run_root)
    new = cells(args.cleaning)
    if not args.append:
        print(json.dumps(new, indent=1))
        return
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from coldstart.dispatch import cell_id
    w1 = json.loads((R / "queue_w1.json").read_text())
    w2 = json.loads((R / "queue_w2.json").read_text())
    ex_ids = {cell_id(c) for c in w1 + w2}
    add, skipped_mainline = [], 0
    for c in new:
        if cell_id(c) in ex_ids:
            skipped_mainline += 1
            continue
        ex_ids.add(cell_id(c))
        add.append(c)
    for i, c in enumerate(add):
        (w1 if i % 2 == 0 else w2).append(c)
    (R / "queue_w1.json").write_text(json.dumps(w1, indent=1))
    (R / "queue_w2.json").write_text(json.dumps(w2, indent=1))
    print(json.dumps({"added": len(add),
                      "skipped_already_present_or_mainline": skipped_mainline,
                      "cleaning": args.cleaning, "physics_arms": PHYS,
                      "w1": len(w1), "w2": len(w2)}, indent=1))


if __name__ == "__main__":
    main()
