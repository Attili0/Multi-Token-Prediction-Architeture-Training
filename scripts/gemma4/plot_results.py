"""Figures for docs/gemma4/RELATORIO.md, drawn only from the measured report files (nothing is typed in by hand).

Usage:  python scripts/gemma4/plot_results.py [--data <GEMMA4_MTP_ROOT on the host>] [--out docs/gemma4/figures]
A figure whose report files do not exist yet is skipped and listed.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

# Validated categorical palette (light surface). A colour always means the same thing across figures.
CLEAN, SENS = "#257de0", "#f47230"                          # prompt sets
NO_MTP, ORIGINAL, ADAPTED = "#9a9a9a", "#6a4ce2", "#00b894"  # no MTP / Google's assistant / our H9
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS, "figure.facecolor": "white",
    "axes.facecolor": "white", "savefig.dpi": 160,
})

# Assistant generations measured end to end in llama.cpp: label -> {prompt set: (report, variant)}.
GENERATIONS: list[tuple[str, dict[str, tuple[str, str]]]] = [
    ("Original", {"clean": ("e2e_h9_clean", "google_original"), "sens": ("e2e_h9_sens", "google_original")}),
    ("Piloto 1", {"clean": ("e2e_baselines_B", "pilot1_adapted")}),
    ("H1", {"sens": ("e2e_sens_B", "h1_onpol")}),
    ("H2", {"sens": ("e2e_sens_B", "h2_onpol_ce1")}),
    ("H5", {"clean": ("e2e_h5_clean", "h5_sens_mix"), "sens": ("e2e_h5_sens", "h5_sens_mix")}),
    ("H8", {"clean": ("e2e_h9_clean", "h8_softcap"), "sens": ("e2e_h9_sens", "h8_softcap")}),
    ("H9", {"clean": ("e2e_h9_clean", "h9_long"), "sens": ("e2e_h9_sens", "h9_long")}),
]
ORIGINAL_REF = {"clean": ("e2e_h9_clean", "google_original"), "sens": ("e2e_h9_sens", "google_original")}


def pt(x: float, digits: int = 2) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def load(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def acceptance(rows: list[dict]) -> float:
    return sum(r["draft_accepted"] for r in rows) / sum(r["draft_n"] for r in rows)


def speedup(rows: list[dict], base: list[dict]) -> float:
    """Geometric mean of the per-prompt tokens/s ratio against the same engine without MTP."""
    assert [r["doc_id"] for r in rows] == [r["doc_id"] for r in base], "prompt sets differ"
    return math.exp(statistics.mean(math.log(r["tps"] / b["tps"]) for r, b in zip(rows, base)))


def delta_acceptance(rows: list[dict], ref: list[dict], n_boot: int = 4000) -> tuple[float, float, float]:
    """Acceptance difference in percentage points with a paired-by-prompt bootstrap 95% interval."""
    assert [r["doc_id"] for r in rows] == [r["doc_id"] for r in ref], "prompt sets differ"
    rng, idx = random.Random(0), range(len(rows))
    boots = []
    for _ in range(n_boot):
        s = rng.choices(idx, k=len(rows))
        boots.append(100 * (acceptance([rows[i] for i in s]) - acceptance([ref[i] for i in s])))
    boots.sort()
    return 100 * (acceptance(rows) - acceptance(ref)), boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]


def generation_stats(rep: Path) -> dict | None:
    """{label: {set: {"acc", "speedup" (None without a same-run baseline), "delta"}}}."""
    stats: dict = {}
    for label, sets in GENERATIONS:
        stats[label] = {}
        for s, (name, key) in sets.items():
            d, ref = load(rep / f"{name}.json"), load(rep / f"{ORIGINAL_REF[s][0]}.json")
            if not d or not ref:
                return None
            rows = d["variants"][key]["rows"]
            base = d["variants"].get("base")
            stats[label][s] = {
                "acc": 100 * acceptance(rows),
                "speedup": speedup(rows, base["rows"]) if base else None,
                "delta": None if label == "Original" else
                delta_acceptance(rows, ref["variants"][ORIGINAL_REF[s][1]]["rows"]),
            }
    return stats


def style(ax, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))


def grouped_bars(ax, groups: list[str], series: list[tuple[str, str, list[float | None]]], fmt, ymax: float,
                 fontsize: float = 9) -> None:
    width = min(0.8 / len(series), 0.34)
    for i, (label, color, values) in enumerate(series):
        xs = [g + (i - (len(series) - 1) / 2) * width for g in range(len(groups))]
        ax.bar(xs, [v or 0 for v in values], width=width, color=color, label=label, edgecolor="white", linewidth=2)
        for x, v in zip(xs, values):
            ax.text(x, (v or 0) + ymax * 0.015, "n/m" if v is None else fmt(v), ha="center", va="bottom",
                    fontsize=fontsize, color=INK2 if v is None else INK)
    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylim(0, ymax)


def finish(fig, handles_ax, title: str, note: str, out: Path, top: float | None = None) -> None:
    h_in = fig.get_figheight()
    fig.suptitle(title, x=0.01, y=1 - 0.05 / h_in, ha="left", fontsize=13, fontweight="semibold")
    if handles_ax is not None:
        h, lab = handles_ax.get_legend_handles_labels()
        fig.legend(h, lab, loc="upper left", bbox_to_anchor=(0.005, 1 - 0.34 / h_in), ncol=len(lab), frameon=False,
                   fontsize=9.5)
    fig.text(0.01, 0.06 / h_in, note, fontsize=8.5, color=INK2)
    head = 0.68 if handles_ax is not None else 0.36
    bottom = 0.12 + 0.17 * (note.count("\n") + 1)
    fig.tight_layout(rect=(0, bottom / h_in, 1, top or 1 - head / h_in), w_pad=3, h_pad=2)
    fig.savefig(out)
    plt.close(fig)


def fig_generations(data: Path, out: Path) -> bool:
    stats = generation_stats(data / "reports")
    if not stats:
        return False
    names = [g for g, _ in GENERATIONS]

    def values(s: str, k: str) -> list[float | None]:
        return [stats[g].get(s, {}).get(k) for g in names]

    fig, (a, b) = plt.subplots(2, 1, figsize=(10, 6.6))
    for ax, key, fmt, top, title in ((a, "acc", lambda v: pt(v, 1), 66, "Tokens propostos que são aceitos (%)"),
                                     (b, "speedup", lambda v: pt(v) + "×", 2.6,
                                      "Aceleração em relação a não usar MTP")):
        grouped_bars(ax, names, [("Prompts limpos", CLEAN, values("clean", key)),
                                 ("Prompts sensíveis", SENS, values("sens", key))], fmt, top, fontsize=8.5)
        style(ax, title)
    finish(fig, a, "Cada geração do MTP e o original no llama.cpp (TrevorJS Q8_0)",
           "100 prompts por conjunto, 128 tokens, greedy, 4 tokens por rodada. n/m: não medido (H1 e H2 foram medidos\n"
           "sem referência de velocidade na mesma placa). H6 e H7 não foram medidos no llama.cpp.", out / "geracoes.png")
    return True


def fig_generations_delta(data: Path, out: Path) -> bool:
    stats = generation_stats(data / "reports")
    if not stats:
        return False
    names = [g for g, _ in GENERATIONS if g != "Original"]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for s, color, label, off in (("clean", CLEAN, "Prompts limpos", -0.16), ("sens", SENS, "Prompts sensíveis", 0.16)):
        first = True
        for i, g in enumerate(names):
            if s not in stats[g]:
                continue
            d, lo, hi = stats[g][s]["delta"]
            ax.plot([lo, hi], [i + off, i + off], color=color, linewidth=2, solid_capstyle="round")
            ax.plot(d, i + off, "o", color=color, markersize=8, markeredgecolor="white", markeredgewidth=2,
                    label=label if first else None)
            ax.text(hi + 0.15, i + off, ("+" if d > 0 else "") + pt(d, 1), va="center", fontsize=8.5, color=INK)
            first = False
    ax.axvline(0, color=INK2, linewidth=1)
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    lo_all = min(v[s]["delta"][1] for g, v in stats.items() if g != "Original" for s in v)
    hi_all = max(v[s]["delta"][2] for g, v in stats.items() if g != "Original" for s in v)
    ax.set_xlim(lo_all - 0.5, hi_all + 1.0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Diferença na parcela aceita, em pontos percentuais (linha vertical = MTP original)", loc="left",
                 fontsize=11, pad=10)
    finish(fig, ax, "Quanto cada geração ganhou ou perdeu em relação ao MTP original",
           "llama.cpp, 100 prompts por conjunto. A barra é o intervalo de confiança de 95% (reamostragem pareada por\n"
           "prompt); se ela cruza a linha vertical, a diferença não é distinguível de zero.",
           out / "geracoes_vs_original.png")
    return True


def fig_training(data: Path, out: Path) -> bool:
    def curve(run: str) -> tuple[list[int], list[float]] | None:
        files = sorted((data / "runs" / run).glob("eval_step[0-9]*.json"))
        pts = [(int(f.stem.removeprefix("eval_step")), load(f)["overall"]["accepted_len"])
               for f in files if not f.stem.endswith("baseline")]
        return ([p[0] for p in pts], [p[1] for p in pts]) if pts else None

    short = [("H5: taxa 2e-5", "h5_sens_mix", "#f2a600", "-"), ("H7: H5 com saída congelada", "h7_frozen_head",
             "#f2a600", ":"), ("H6: taxa 5e-6", "h6_lr5e6", "#ee7fac", "-"),
             ("H8: H6 + correção de escala", "h8_softcap", "#008a17", "-")]
    curves = {run: curve(run) for _, run, _, _ in short} | {"h9_softcap_long": curve("h9_softcap_long")}
    base = load(data / "runs" / "h9_softcap_long" / "eval_step0_baseline.json")
    if not base or not all(curves.values()):
        return False
    ref = base["overall"]["accepted_len"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    for label, run, color, ls in short:
        a.plot(*curves[run], color=color, linestyle=ls, linewidth=2, marker="o", markersize=5, label=label)
    b.plot(*curves["h9_softcap_long"], color=ADAPTED, linewidth=2, marker="o", markersize=5,
           label="H9: H8 por 3000 passos")
    for ax, title in ((a, "Primeiros 600 passos"), (b, "Treino longo")):
        ax.axhline(ref, color=INK2, linewidth=1, linestyle="--")
        ax.set_xlabel("Passo de treino")
        style(ax, title)
    b.text(3000, ref - 0.022, f"MTP original: {pt(ref)}", ha="right", fontsize=8.5, color=INK2)
    a.set_ylabel("Tokens aceitos por ciclo (estimativa)")
    a.set_ylim(1.9, 2.2)
    handles = a.get_legend_handles_labels()
    extra = b.get_legend_handles_labels()
    fig.legend(handles[0] + extra[0], handles[1] + extra[1], loc="upper left", bbox_to_anchor=(0.005, 0.925),
               ncol=3, frameon=False, fontsize=9)
    finish(fig, None, "Evolução do treino de cada geração (validação)",
           "Validação feita durante o treino (200 sequências); não é a medição no llama.cpp. "
           "O eixo vertical não começa em zero.", out / "treino.png", top=0.80)
    return True


def fig_tokens_per_second(data: Path, out: Path) -> bool:
    rep = data / "reports"
    llama, vllm, hf = (load(rep / "e2e_h9_clean.json"), load(rep / "vllm_bf16_clean_n4_100p.json"),
                       load(rep / "hf8bit_clean.json"))
    if not (llama and vllm and hf) or not {"base", "original", "h9"} <= set(vllm["variants"]):
        return False

    def median(d: dict, key: str) -> float:
        return statistics.median(r["tps"] for r in d["variants"][key]["rows"])

    panels = [("llama.cpp (Q8_0)", [median(llama, k) for k in ("base", "google_original", "h9_long")]),
              ("vLLM (BF16)", [median(vllm, k) for k in ("base", "original", "h9")]),
              ("Transformers (8 bits)", [hf["modes"]["base"]["tokens_per_second"], None,
                                         hf["modes"]["mtp"]["tokens_per_second"]])]
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.2))
    for ax, (title, vals) in zip(axes, panels):
        top = max(v for v in vals if v) * 1.18
        for i, (v, color, label) in enumerate(zip(vals, (NO_MTP, ORIGINAL, ADAPTED),
                                                  ("Sem MTP", "MTP original", "H9 (adaptado)"))):
            ax.bar(i, v or 0, width=0.62, color=color, label=label, edgecolor="white", linewidth=2)
            ax.text(i, (v or 0) + top * 0.015, "n/m" if v is None else pt(v, 1), ha="center", va="bottom",
                    fontsize=9, color=INK2 if v is None else INK)
        ax.set_xticks([])
        ax.set_ylim(0, top)
        style(ax, title)
    finish(fig, axes[0], "Tokens por segundo com e sem MTP em cada engine",
           "Prompts limpos, greedy, 4 tokens por rodada, mediana por prompt (llama.cpp e vLLM: 100 prompts, 128 tokens;\n"
           "Transformers: 20 prompts, 64 tokens). Cada painel tem escala própria e cada engine usa uma precisão diferente.",
           out / "tokens_por_segundo.png")
    return True


def fig_draft_tokens(data: Path, out: Path) -> bool:
    rep = data / "reports"
    ns = [1, 2, 3, 4, 6, 8]
    series = {}
    for s in ("clean", "sens"):
        base = load(rep / "nmax" / f"{s}_base.json")
        runs = [load(rep / "nmax" / f"{s}_n{n}.json") for n in ns]
        if not base or not all(runs):
            return False
        b = base["variants"]["base"]["rows"]
        series[s] = [speedup(r["variants"]["h9"]["rows"], b) for r in runs]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for s, color, label, dy in (("clean", CLEAN, "Prompts limpos", 9), ("sens", SENS, "Prompts sensíveis", -16)):
        ax.plot(ns, series[s], color=color, linewidth=2, marker="o", markersize=8, markeredgecolor="white",
                markeredgewidth=2, label=label)
        for i in (0, 3, 4, 5):  # selective labels: start, previous default, the dip, the best
            if i == 0 and s == "sens":
                continue
            ax.annotate(pt(series[s][i]) + "×", (ns[i], series[s][i]), textcoords="offset points", xytext=(0, dy),
                        ha="center", fontsize=9, color=INK)
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.set_xlabel("Tokens propostos por rodada")
    ax.set_ylim(1.3, 2.4)
    style(ax, "Aceleração em relação a não usar MTP")
    finish(fig, ax, "Aceleração do H9 por tokens propostos em cada rodada (llama.cpp)",
           "100 prompts por conjunto, 128 tokens. 5 e 7 não foram medidos. O eixo vertical não começa em zero.",
           out / "tokens_por_rodada.png")
    return True


def fig_engines(data: Path, out: Path) -> bool:
    rep = data / "reports"
    llama = load(rep / "e2e_h9_clean.json")
    hf = load(rep / "hf8bit_clean.json")
    vllm = load(rep / "vllm_bf16_clean_n4_100p.json")
    if not vllm or "h9" not in vllm["variants"]:
        vllm = load(rep / "vllm_bf16_clean_n4.json")
    if not (llama and hf and vllm):
        return False
    lb, lh = llama["variants"]["base"]["rows"][:20], llama["variants"]["h9_long"]["rows"][:20]
    vb, vh = vllm["variants"]["base"]["rows"][:20], vllm["variants"]["h9"]["rows"][:20]
    base, mtp = hf["modes"]["base"], hf["modes"]["mtp"]
    hf_ratio = [(n2 / s2) / (n1 / s1) for n1, s1, n2, s2 in zip(
        base["n_tokens_per_prompt"], base["seconds_per_prompt"], mtp["n_tokens_per_prompt"], mtp["seconds_per_prompt"])]
    names = ["llama.cpp\nQ8_0", "vLLM\nBF16", "Transformers\n8 bits"]
    acc = [100 * acceptance(lh), 100 * acceptance(vh), 100 * mtp["acceptance"]["acceptance_rate"]]
    spd = [speedup(lh, lb), speedup(vh, vb), math.exp(statistics.mean(map(math.log, hf_ratio)))]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    for ax, vals, fmt, title in ((axes[0], acc, lambda v: pt(v, 1) + "%", "Tokens aceitos"),
                                 (axes[1], spd, lambda v: pt(v) + "×", "Aceleração com MTP")):
        grouped_bars(ax, names, [("H9", ADAPTED, vals)], fmt, max(vals) * 1.18)
        style(ax, title)
    finish(fig, None, "O mesmo MTP (H9) em três engines",
           "Os mesmos 20 prompts limpos, 4 tokens por rodada. Precisões diferentes por engine; "
           "no Transformers as respostas têm 64 tokens, nas outras 128.", out / "engines.png")
    return True


def fig_vllm_full(data: Path, out: Path) -> bool:
    acc: dict[str, list[float]] = {"original": [], "h9": []}
    spd: dict[str, list[float]] = {"original": [], "h9": []}
    for s in ("clean", "sens"):
        d = load(data / "reports" / f"vllm_bf16_{s}_n4_100p.json")
        if not d or not {"base", "original", "h9"} <= set(d["variants"]):
            return False
        v = d["variants"]
        for k in ("original", "h9"):
            acc[k].append(100 * acceptance(v[k]["rows"]))
            spd[k].append(speedup(v[k]["rows"], v["base"]["rows"]))
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.1))
    groups = ["Prompts limpos", "Prompts sensíveis"]
    for ax, vals, fmt, title in ((a, acc, lambda v: pt(v, 1) + "%", "Tokens propostos que são aceitos"),
                                 (b, spd, lambda v: pt(v) + "×", "Aceleração em relação a não usar MTP")):
        top = max(vals["original"] + vals["h9"]) * 1.18
        grouped_bars(ax, groups, [("MTP original", ORIGINAL, vals["original"]), ("H9 (adaptado)", ADAPTED, vals["h9"])],
                     fmt, top)
        style(ax, title)
    finish(fig, a, "MTP original e H9 no vLLM (TrevorJS BF16)",
           "100 prompts por conjunto, 128 tokens, greedy, 4 tokens propostos por rodada.", out / "vllm_original_h9.png")
    return True


def fig_divergence(data: Path, out: Path) -> bool:
    llama, hf = load(data / "reports" / "divergence_clean.json"), load(data / "reports" / "hf8bit_clean.json")
    if not (llama and hf):
        return False

    def share(d: dict) -> float:
        return 100 * d["diverged"] / d["prompts"]

    bars = [("llama.cpp: com MTP", share(llama["vs_base"]["mtp"]), CLEAN),
            ("llama.cpp: sem MTP, outra atenção", share(llama["vs_base"]["fa_off"]), NO_MTP),
            ("llama.cpp: sem MTP, outro lote", share(llama["vs_base"]["ubatch32"]), NO_MTP),
            ("Transformers: com MTP", share(hf["vs_base"]["mtp"]), CLEAN),
            ("Transformers: sem MTP, outra atenção", share(hf["vs_base"]["eager"]), NO_MTP)]
    fig, ax = plt.subplots(figsize=(8, 3.7))
    ys = [0, 1, 2, 3.5, 4.5]
    for y, (_, v, color) in zip(ys, bars):
        ax.barh(y, v, height=0.62, color=color, edgecolor="white", linewidth=2)
        ax.text(v + 1, y, f"{v:.0f}%", va="center", fontsize=9, color=INK)
    ax.set_yticks(ys, [b[0] for b in bars])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Parcela de respostas diferentes da referência (sem MTP, ajustes padrão)", loc="left", fontsize=11,
                 pad=10)
    finish(fig, None, "Respostas que mudam: com MTP e nos controles sem MTP",
           "Decodificação greedy. llama.cpp: 50 prompts de 128 tokens. Transformers: 20 prompts de 64 tokens.",
           out / "respostas_alteradas.png")
    return True


FIGURES = (fig_generations, fig_generations_delta, fig_training, fig_tokens_per_second, fig_vllm_full,
           fig_engines, fig_draft_tokens, fig_divergence)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path.home() / "gemma4-mtp-data" / "gemma4-12b"))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "docs" / "gemma4" / "figures"))
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in FIGURES:
        print(f.__name__, "ok" if f(data, out) else "skipped (report files not complete yet)")


if __name__ == "__main__":
    main()
