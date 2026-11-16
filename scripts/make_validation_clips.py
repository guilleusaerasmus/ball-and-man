"""Build the blind expert-validation set: 40 animated clips + a local HTML labelling page.

Clips are stratified by zone/category at pass time (zonal responsibility, threat runs), shuffled,
and shown WITHOUT any zone, circle or class, so the expert judges blind. The answer key is written
to a separate JSON that the labelling page does not read.

Usage: python scripts/make_validation_clips.py OUT_DIR [--n-per-stratum 10] [--seed 2026]
       [--exclude OLD_DIR/answer_key.json ...] [--prefix V]   # fresh clips, never seen before
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter
from mplsoccer import Pitch

from ballyouman.data import MATCH_IDS
from ballyouman.impact import V_STAR_PASS
from ballyouman.io import load_match_meta, load_tracking_frames
from ballyouman.runs import build_run_table
from ballyouman.zones import correction_category, correction_distance, zone

PRE_S, POST_S, FPS = 3.0, 1.0, 5
ATT, DEF = "#d1495b", "#2e6f95"


def pick_clips(n_per: int, seed: int, exclude: set[tuple[int, str]] = frozenset(), prefix: str = "C") -> pd.DataFrame:
    runs = pd.concat([build_run_table(m) for m in MATCH_IDS], ignore_index=True)
    t = runs[(runs.method == "zonal") & (runs.instant == "pass") & runs.is_threat & runs.paired_within_max].copy()
    t["zone"] = zone(t.sva.to_numpy(), V_STAR_PASS)
    dt = (t.pp_frame_end - t.frame_start) / 10.0
    t["category"] = [
        correction_category(correction_distance(r.def_x, r.def_y, r.ball_x, r.ball_y, r.runner_x, r.runner_y,
                                                r.goal_x)[0], a) if r.zone == "red" else r.zone
        for r, a in zip(t.itertuples(), dt)]
    t = t[[(int(m), str(e)) not in exclude for m, e in zip(t.match_id, t.event_id)]].copy()
    t["stratum"] = t.category.replace({"body_shape": "red_fixable", "readjust": "red_fixable", "dilemma": "red_dilemma"})
    rng = np.random.default_rng(seed)
    picks = [g.iloc[rng.choice(len(g), size=min(n_per, len(g)), replace=False)] for _, g in t.groupby("stratum")]
    out = pd.concat(picks).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    out["clip_id"] = [f"{prefix}{i + 1:02d}" for i in range(len(out))]
    return out


def render_clip(row, out_gif: Path) -> None:
    mid, f_pass = int(row.match_id), int(row.frame)
    step = 10 // FPS
    frames_idx = list(range(f_pass - int(PRE_S * 10), f_pass + int(POST_S * 10) + 1, step))
    frames = load_tracking_frames(mid, set(frames_idx))
    frames_idx = [f for f in frames_idx if f in frames and frames[f].ball is not None]
    meta = load_match_meta(mid)
    team_of = meta.team_of()
    pitch = Pitch(pitch_type="skillcorner", pitch_length=meta.pitch_length, pitch_width=meta.pitch_width,
                  line_color="#9aa5a0", pitch_color="white", linewidth=1)
    fig, ax = pitch.draw(figsize=(6.4, 4.6))
    fp = frames[f_pass] if f_pass in frames else frames[frames_idx[-1]]
    pos = [fp.position(int(row.player_id)), fp.position(int(row.defender_id)), fp.ball[:2]]
    cx = float(np.mean([p[0] for p in pos if p]))
    cy = float(np.mean([p[1] for p in pos if p]))
    ax.set_xlim(cx - 28, cx + 28)
    ax.set_ylim(cy - 20, cy + 20)
    arrow = "attacking goal →" if row.goal_x > 0 else "← attacking goal"
    ax.text(0.01, 0.97, f"{row.clip_id}   {arrow}", transform=ax.transAxes, fontsize=9, va="top")
    dyn = []

    def draw(k):
        for a in dyn:
            a.remove()
        dyn.clear()
        fr = frames[frames_idx[k]]
        for pid, x, y in zip(fr.player_id, fr.x, fr.y):
            att = team_of.get(int(pid)) == int(row.team_id)
            key = int(pid) in (int(row.player_id), int(row.defender_id))
            dyn.append(ax.scatter(x, y, s=150 if key else 60, c=ATT if att else DEF,
                                  edgecolors="black" if key else "none", linewidths=2, zorder=4))
        for pid, lab in ((int(row.player_id), "R"), (int(row.defender_id), "D")):
            p = fr.position(pid)
            if p:
                dyn.append(ax.text(p[0] + 1.0, p[1] + 1.0, lab, fontsize=10, weight="bold", zorder=6))
        bx, by, _ = fr.ball
        dyn.append(ax.scatter(bx, by, s=55, c="white", edgecolors="black", linewidths=1.5, zorder=5))
        t_rel = (frames_idx[k] - f_pass) / 10.0
        dyn.append(ax.text(0.99, 0.97, "PASS" if abs(t_rel) < 0.05 else f"{t_rel:+.1f} s", transform=ax.transAxes,
                           ha="right", va="top", fontsize=10, weight="bold" if abs(t_rel) < 0.05 else "normal"))
        return dyn

    anim = FuncAnimation(fig, draw, frames=len(frames_idx), interval=1000 / FPS, blit=False)
    anim.save(out_gif, writer=PillowWriter(fps=FPS))
    plt.close(fig)


PAGE = """<!doctype html><html lang="es"><meta charset="utf-8"><title>Validación Ball-You-Man</title>
<style>body{font-family:system-ui,sans-serif;max-width:900px;margin:24px auto;padding:0 16px;color:#15201b}
.clip{border:1px solid #d6dfda;border-radius:10px;padding:12px;margin:14px 0}.clip img{max-width:100%}
fieldset{border:0;padding:4px 0;margin:0}legend{font-weight:600}label{margin-right:14px}
textarea{width:100%;height:140px}button{font-size:16px;padding:8px 14px;margin:8px 8px 8px 0}</style>
<h1>Validación a ciegas: 40 jugadas</h1>
<p>Cada clip dura 4 s y termina 1 s después del <b>PASE</b>. <b>R</b> = el rival que se desmarca (rojo).
<b>D</b> = el defensor que el algoritmo cree responsable (azul). Responde con tu criterio de entrenador.</p>
<div id="clips"></div>
<button id="dl">Descargar respuestas (labels.csv)</button><button id="cp">Copiar respuestas</button>
<p>Si los botones no funcionan, copia el texto de abajo y pégamelo en el chat.</p>
<textarea id="out" readonly></textarea>
<script>
const ids=__IDS__;
const Q=[["a","¿D es el defensor responsable correcto?",["sí","no","ambiguo"]],
["b","En el momento del pase, ¿D podía colocarse para ver balón y R a la vez?",["sí","no"]],
["c","¿Lo marcarías como error defensivo corregible?",["sí","no"]]];
const box=document.getElementById("clips");
ids.forEach(id=>{const d=document.createElement("div");d.className="clip";
d.innerHTML=`<h3>${id}</h3><img src="${id}.gif" alt="clip ${id}">`+Q.map(([k,t,o])=>`<fieldset><legend>${t}</legend>`+
o.map(v=>`<label><input type="radio" name="${id}_${k}" value="${v}"> ${v}</label>`).join("")+`</fieldset>`).join("")+
`<label>Comentario <input id="${id}_n" size="60"></label>`;box.appendChild(d)});
function csv(){let s="clip_id,a_responsible,b_could_see_both,c_correctable_error,comment\\n";
ids.forEach(id=>{const g=k=>(document.querySelector(`input[name="${id}_${k}"]:checked`)||{}).value||"";
s+=[id,g("a"),g("b"),g("c"),'"'+(document.getElementById(id+"_n").value||"").replace(/"/g,"'")+'"'].join(",")+"\\n"});return s}
document.addEventListener("change",()=>{document.getElementById("out").value=csv()});
document.getElementById("dl").onclick=()=>{const a=document.createElement("a");
a.href=URL.createObjectURL(new Blob([csv()],{type:"text/csv"}));a.download="labels.csv";a.click()};
document.getElementById("cp").onclick=()=>{const t=document.getElementById("out");t.value=csv();
(navigator.clipboard?navigator.clipboard.writeText(t.value):Promise.reject()).catch(()=>{t.select()})};
document.getElementById("out").value=csv();
</script></html>"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--n-per-stratum", type=int, default=10)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--exclude", nargs="*", default=[], help="answer_key.json files of earlier sets")
    ap.add_argument("--prefix", default="C", help="clip-id prefix (use a new one for each set)")
    args = ap.parse_args()
    seen = {(int(r["match_id"]), str(r["event_id"])) for f in args.exclude
            for r in json.loads(Path(f).read_text(encoding="utf-8"))}
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    clips = pick_clips(args.n_per_stratum, args.seed, seen, args.prefix)
    for row in clips.itertuples():
        render_clip(row, out / f"{row.clip_id}.gif")
    key_cols = ["clip_id", "match_id", "event_id", "frame", "event_subtype", "stratum", "category", "zone", "sva",
                "player_id", "defender_id", "zonal_rule"]
    clips[key_cols].to_json(out / "answer_key.json", orient="records", indent=1)
    (out / "index.html").write_text(PAGE.replace("__IDS__", json.dumps(list(clips.clip_id))), encoding="utf-8")
    print(f"{len(clips)} clips -> {out}")
    print(clips.stratum.value_counts().to_dict())


if __name__ == "__main__":
    main()
