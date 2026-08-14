#!/usr/bin/env python3
"""Emit ``docs/figures/architecture.svg`` and its dark counterpart.

One template, two colour substitutions, so the diagram cannot drift between
themes. Colours match the chart palette used by ``make_figures.py``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

THEMES = {
    "": {  # light
        "surface": "#fcfcfb",
        "ink": "#0b0b0b",
        "ink2": "#52514e",
        "muted": "#898781",
        "line": "#c3c2b7",
        "s1": "#2a78d6",
        "s2": "#eb6834",
        "s3": "#1baf7a",
        "fill1": "#eaf2fc",
        "fill2": "#fdefe8",
        "fill3": "#e8f7f1",
        "card": "#ffffff",
    },
    "-dark": {
        "surface": "#1a1a19",
        "ink": "#ffffff",
        "ink2": "#c3c2b7",
        "muted": "#898781",
        "line": "#383835",
        "s1": "#3987e5",
        "s2": "#d95926",
        "s3": "#199e70",
        "fill1": "#16283d",
        "fill2": "#33190f",
        "fill3": "#12271f",
        "card": "#232322",
    },
}

TEMPLATE = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 470" width="1120" height="470" font-family="system-ui,-apple-system,'Segoe UI',sans-serif">
  <rect width="1120" height="470" fill="{surface}"/>
  <defs>
    <marker id="a" markerWidth="9" markerHeight="9" refX="7" refY="3.2" orient="auto">
      <path d="M0,0 L7,3.2 L0,6.4 z" fill="{line}"/>
    </marker>
    <marker id="a1" markerWidth="9" markerHeight="9" refX="7" refY="3.2" orient="auto">
      <path d="M0,0 L7,3.2 L0,6.4 z" fill="{s1}"/>
    </marker>
    <marker id="a2" markerWidth="9" markerHeight="9" refX="7" refY="3.2" orient="auto">
      <path d="M0,0 L7,3.2 L0,6.4 z" fill="{s2}"/>
    </marker>
    <marker id="a3" markerWidth="9" markerHeight="9" refX="7" refY="3.2" orient="auto">
      <path d="M0,0 L7,3.2 L0,6.4 z" fill="{s3}"/>
    </marker>
  </defs>

  <text x="28" y="34" font-size="17" font-weight="600" fill="{ink}">rpsi-net</text>
  <text x="106" y="34" font-size="12.5" fill="{muted}">two sensor views of one 60 s window → a strain index, constrained by physics</text>

  <!-- ============ physiology stream ============ -->
  <rect x="28" y="70" width="176" height="62" rx="9" fill="{fill1}" stroke="{s1}" stroke-width="1.4"/>
  <text x="44" y="94" font-size="13" font-weight="600" fill="{ink}">BVP · EDA</text>
  <text x="44" y="113" font-size="11" fill="{ink2}">64 / 4 Hz → 32 Hz · 2 ch</text>

  <rect x="252" y="62" width="196" height="78" rx="9" fill="{card}" stroke="{s1}" stroke-width="1.6"/>
  <text x="268" y="88" font-size="13" font-weight="600" fill="{ink}">SignalEncoder1D</text>
  <text x="268" y="107" font-size="11" fill="{ink2}">dilated residual conv</text>
  <text x="268" y="124" font-size="11" fill="{ink2}">attention pool (mean + sd)</text>

  <!-- ============ kinematics stream ============ -->
  <rect x="28" y="220" width="176" height="62" rx="9" fill="{fill2}" stroke="{s2}" stroke-width="1.4"/>
  <text x="44" y="244" font-size="13" font-weight="600" fill="{ink}">ACC x/y/z</text>
  <text x="44" y="263" font-size="11" fill="{ink2}">32 Hz · 1/64 g → g · 3 ch</text>

  <rect x="252" y="212" width="196" height="78" rx="9" fill="{card}" stroke="{s2}" stroke-width="1.6"/>
  <text x="268" y="238" font-size="13" font-weight="600" fill="{ink}">SignalEncoder1D</text>
  <text x="268" y="257" font-size="11" fill="{ink2}">shared architecture,</text>
  <text x="268" y="274" font-size="11" fill="{ink2}">separate weights</text>

  <path d="M204,101 H246" stroke="{s1}" stroke-width="1.8" fill="none" marker-end="url(#a1)"/>
  <path d="M204,251 H246" stroke="{s2}" stroke-width="1.8" fill="none" marker-end="url(#a2)"/>

  <!-- ============ contrastive coupling ============ -->
  <rect x="496" y="128" width="196" height="96" rx="9" fill="{card}" stroke="{line}" stroke-width="1.3"/>
  <text x="512" y="153" font-size="12.5" font-weight="600" fill="{ink}">masked InfoNCE</text>
  <text x="512" y="172" font-size="10.5" fill="{ink2}">anchors: moving windows only</text>
  <text x="512" y="188" font-size="10.5" fill="{ink2}">negatives: other recordings only</text>
  <text x="512" y="209" font-size="10.5" font-style="italic" fill="{muted}">silent when nobody moves</text>

  <path d="M448,110 C470,110 474,140 492,152" stroke="{s1}" stroke-width="1.6" fill="none" marker-end="url(#a1)"/>
  <path d="M448,242 C470,242 474,212 492,200" stroke="{s2}" stroke-width="1.6" fill="none" marker-end="url(#a2)"/>

  <!-- ============ head ============ -->
  <rect x="496" y="292" width="196" height="74" rx="9" fill="{card}" stroke="{line}" stroke-width="1.3"/>
  <text x="512" y="317" font-size="12.5" font-weight="600" fill="{ink}">concat → MLP → sigmoid</text>
  <text x="512" y="336" font-size="10.5" fill="{ink2}">reads unnormalised features,</text>
  <text x="512" y="352" font-size="10.5" fill="{ink2}">so amplitude survives</text>

  <path d="M448,132 C468,132 472,300 492,318" stroke="{line}" stroke-width="1.5" fill="none" marker-end="url(#a)"/>
  <path d="M448,282 C468,290 472,308 492,326" stroke="{line}" stroke-width="1.5" fill="none" marker-end="url(#a)"/>

  <!-- ============ output ============ -->
  <rect x="754" y="292" width="180" height="74" rx="9" fill="{fill3}" stroke="{s3}" stroke-width="1.6"/>
  <text x="770" y="319" font-size="14" font-weight="600" fill="{ink}">RPSI ∈ [0, 1]</text>
  <text x="770" y="340" font-size="10.5" fill="{ink2}">0 = exertion</text>
  <text x="770" y="356" font-size="10.5" fill="{ink2}">1 = psychological stress</text>
  <path d="M692,329 H748" stroke="{s3}" stroke-width="1.8" fill="none" marker-end="url(#a3)"/>

  <!-- ============ physics ============ -->
  <rect x="754" y="70" width="338" height="180" rx="9" fill="{card}" stroke="{s2}" stroke-width="1.3" stroke-dasharray="5 4"/>
  <text x="772" y="95" font-size="12.5" font-weight="600" fill="{ink}">physics residuals — label-free</text>

  <text x="772" y="121" font-size="11" fill="{ink2}">motion energy  m  ← accelerometer</text>
  <text x="772" y="141" font-size="11" fill="{ink2}">work debt  d = max(m, EWMA<tspan font-size="9">τ=180s</tspan>(m))</text>
  <text x="772" y="161" font-size="11" fill="{ink2}">arousal  a  ← EDA + HR vs baseline</text>

  <line x1="772" y1="176" x2="1074" y2="176" stroke="{line}" stroke-width="1"/>
  <text x="772" y="199" font-size="11.5" fill="{ink}">cap:  relu( RPSI − (1 − d) )²</text>
  <text x="772" y="221" font-size="11.5" fill="{ink}">floor: relu( a·(1 − d) − RPSI )²</text>
  <text x="772" y="240" font-size="10.5" font-style="italic" fill="{muted}">the (1 − d) gate is what protects recovery</text>

  <path d="M116,282 V386 H1004 V256" stroke="{s2}" stroke-width="1.5" fill="none"
        stroke-dasharray="5 4" opacity="0.9" marker-end="url(#a2)"/>
  <text x="470" y="379" font-size="10.5" fill="{muted}">raw acceleration feeds the physics terms directly — never through the encoder</text>
  <path d="M844,250 V286" stroke="{s2}" stroke-width="1.5" fill="none" stroke-dasharray="5 4"
        marker-end="url(#a2)"/>

  <!-- ============ footnote ============ -->
  <text x="28" y="404" font-size="11" fill="{muted}">loss = weighted Huber (label provenance)  +  0.1 · masked InfoNCE  +  0.5 · cap  +  0.25 · floor</text>
  <text x="28" y="426" font-size="11" fill="{muted}">evaluation: subject-wise folds; headline metric is AUROC restricted to low-motion windows</text>
  <text x="28" y="448" font-size="11" fill="{muted}">every physics quantity is computable at inference time — no labels required</text>
</svg>
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("docs/figures"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    for suffix, theme in THEMES.items():
        path = args.out / f"architecture{suffix}.svg"
        path.write_text(TEMPLATE.format(**theme))
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
