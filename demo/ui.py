"""The interactive demo (ipywidgets), in the look of the earlier demos. card() takes a pair read from light and returns
HTML, so it also works without widgets; demo(), link() and story() wire it to controls.

    import ui; ui.demo(); ui.link(); ui.story()
"""
import html
import itertools
import math

import ipywidgets as W
import matplotlib.colors as mc
import numpy as np
import torch
from IPython.display import HTML, display

import homodyne as hd

INK, MUTED, ACCENT, LINE = "#2b2f36", "#8a919a", "#d9480f", "#c9ced6"
EVIDENCE = mc.LinearSegmentedColormap.from_list(
    "evidence", ["#08306b", "#1f78d1", "#9cc9f5", "#f7f7f7", "#f9a77e", "#e8431c", "#7f0d0d"])
LABEL_FILL = dict(entailment="#d6ecd2", neutral="#dcdcf2", contradiction="#f9dcdf")
MODELS = [("TD-Born, trained with link noise", "td"), ("original model, no noise", "original"),
          ("TD-Born, no noise", "plain"), ("two settings, link noise", "both")]
_MODELS = {}


def model(name):
    if name not in _MODELS:
        _MODELS[name] = hd.load(name)
    return _MODELS[name]


def _ink(rgb):
    r, g, b = rgb[:3]
    return "#ffffff" if 0.299 * r + 0.587 * g + 0.114 * b < 0.5 else INK


def _chips(words, values, title):
    vmax = max(float(np.abs(values).max()), 1e-12)
    out = [f'<div style="color:{MUTED};font-size:12px;margin:8px 0 3px">{title}</div><div style="line-height:1.6">']
    for w, v in zip(words, values):
        if w == "<sep>":
            out.append(f'<span style="color:{MUTED};margin:0 8px">|</span>')
            continue
        rgb = EVIDENCE(float(np.clip((v / vmax + 1) / 2, 0, 1)))
        out.append(f'<span title="{v:+.4f}" style="display:inline-block;background:{mc.to_hex(rgb)};color:{_ink(rgb)};'
                   f'padding:3px 6px;margin:2px 1px;border-radius:4px;font-size:15px;line-height:1.3">'
                   f'{html.escape(w)}</span>')
    return " ".join(out) + "</div>"


def _bars(r):
    """Per class: the noiseless probability (bar) and, read from light, the mean (black tick) and 10-90 % range."""
    lo, hi = np.quantile(r["draws"], [0.1, 0.9], axis=0)
    mean, W_ = r["draws"].mean(0), 220
    rows = []
    for k, lab in enumerate(hd.LABELS):
        top = k == int(np.argmax(r["exact"]))
        rows.append(
            f'<div style="display:flex;align-items:center;margin:3px 0"><span style="width:105px;font-size:13px;'
            f'{"font-weight:600" if top else ""}">{lab}</span><span style="position:relative;display:inline-block;'
            f'width:{W_}px;height:15px;background:rgba(128,128,128,0.12);border-radius:2px">'
            f'<span style="position:absolute;left:0;top:1px;height:13px;width:{max(1, W_ * float(r["exact"][k])):.0f}px;'
            f'background:{ACCENT if top else "#adb5bd"};opacity:0.55;border-radius:2px"></span>'
            f'<span style="position:absolute;top:7px;height:2px;left:{W_ * lo[k]:.0f}px;width:{max(1, W_ * (hi[k] - lo[k])):.0f}px;'
            f'background:currentColor"></span>'
            f'<span style="position:absolute;top:0;height:15px;width:3px;left:{W_ * mean[k] - 1:.0f}px;background:currentColor">'
            f'</span></span><span style="margin-left:6px;font-size:12px;color:{MUTED};white-space:nowrap">{float(r["exact"][k]):.3f}'
            f' &rarr; {float(mean[k]):.3f}</span></div>')
    return (f'<div style="font-size:12px;color:{MUTED};margin-bottom:3px">class probabilities: bar noiseless; black, read '
            f'from light ({r["shots"]} readings per product, {len(r["draws"])} draws: mean and 10&ndash;90 %)</div>'
            + "".join(rows))


def card(r, gold=None):
    """One pair read from light as HTML: the answer, how often the light gives it, the probabilities, the exact word
    evidence of the noiseless model (if given) and what one reading costs on the machine."""
    same = 100 * r["agree"]
    head = (f'<div style="font-size:16px;margin-bottom:6px">{html.escape(r["model"])}: <span style="color:{INK};'
            f'background:{LABEL_FILL[r["answer"]]};padding:2px 8px;border-radius:4px;font-weight:600">{r["answer"]}'
            f'</span>' + (f' <span style="color:{MUTED};font-size:13px">(annotators: {gold})</span>' if gold else "")
            + f'<div style="font-size:13px;margin-top:4px">read from light, the same answer in <b>{same:.0f} %</b> of '
            f'{len(r["draws"])} draws</div></div>')
    body = ""
    if r.get("evidence") is not None:
        body += _chips(r["tokens"], r["evidence"],
                       f"exact word evidence of the noiseless model for <b>{r['answer']}</b> (red for it, blue against; "
                       f"denominators held): it sums to P &minus; b = {r['explained']:+.4f}")
    k = r["kinds"]
    body += (f'<div style="color:{MUTED};font-size:12px;margin-top:8px">{r["links"]:,} products read from links '
             f'({k.get("attention", 0):,} attention, {k.get("mlp", 0):,} MLP, {k.get("readout", 0):,} readout); one '
             f'reading of each: {r["bins"]:,} time bins, {r["ms"]:.2f} ms at 10 ns a bin</div>')
    return (f'<div style="display:flex;gap:28px;flex-wrap:wrap;font-family:sans-serif"><div style="flex:1 1 420px;'
            f'min-width:0">{head}{body}</div><div style="flex:0 0 460px">{_bars(r)}</div></div>')


def explain(m, r):
    """Add the noiseless model's exact word evidence for its answer to a read pair r (hd.read)."""
    import evidence as ev_
    ids, _ = hd.encode(*r["pair"])
    target = torch.tensor([int(np.argmax(r["exact"]))])
    with torch.enable_grad():
        e, full, zero = ev_.evidence(m, ids, target)
    r["evidence"], r["explained"] = e[0].detach().numpy(), float(full[0] - zero[0])
    return r


def read(name, premise, hypothesis, shots=10, draws=50):
    m = model(name)
    r = hd.read(m, premise, hypothesis, shots=shots, draws=draws)
    r["pair"] = (premise, hypothesis)
    return explain(m, r) if name != "original" else r


def demo(start=0, models=None):
    """Step through the e-SNLI test pairs (or type your own), choose the model and the readings per product, and see
    the answer read from simulated light."""
    pairs = hd.test_pairs()
    by = {lab: [i for i, p in enumerate(pairs) if p[2] == lab] for lab in hd.LABELS}
    turns = [i for trio in itertools.zip_longest(*by.values()) for i in trio if i is not None]
    rng = np.random.default_rng()
    prev, nxt, rand = (W.Button(description=d, layout=W.Layout(width="90px")) for d in ("◀ prev", "next ▶", "random"))
    index = W.BoundedIntText(value=start, min=0, max=len(pairs) - 1, description="test pair",
                             layout=W.Layout(width="200px"))
    prem = W.Text(description="premise", layout=W.Layout(width="760px"))
    hyp = W.Text(description="hypothesis", layout=W.Layout(width="760px"))
    which = W.Dropdown(options=models or MODELS, value=(models or MODELS)[0][1], description="model",
                       layout=W.Layout(width="420px"))
    shots = W.SelectionSlider(options=[3, 10, 20, 40, 100], value=10, description="readings",
                              layout=W.Layout(width="420px"))
    go = W.Button(description="Read from light", button_style="warning", layout=W.Layout(width="160px"))
    out = W.Output()

    def step(d):
        i = index.value
        k = (turns.index(i) + d) % len(turns) if i in turns else 0
        index.value = turns[k]

    def fill(_=None):
        p = pairs[index.value]
        prem.value, hyp.value = p[0], p[1]

    def run(_=None):
        out.clear_output()
        with out:
            if not prem.value.strip() or not hyp.value.strip():
                print("Type a premise and a hypothesis.")
                return
            print("reading ...")
            r = read(which.value, prem.value, hyp.value, shots=shots.value)
            p = pairs[index.value]
            gold = p[2] if (prem.value, hyp.value) == p[:2] else None
            out.clear_output()
            display(HTML(card(r, gold)))

    prev.on_click(lambda _: step(-1))
    nxt.on_click(lambda _: step(+1))
    rand.on_click(lambda _: setattr(index, "value", int(rng.choice(turns))))
    index.observe(lambda c: (fill(), run()), names="value")
    which.observe(lambda c: run(), names="value")
    shots.observe(lambda c: run(), names="value")
    go.on_click(run)
    fill()
    display(W.VBox([W.HBox([prev, nxt, rand, index]), prem, hyp, W.HBox([which, shots]), go, out]))
    run()


def link():
    """One link drawn from the light: move the detector angles and watch the two outcomes and their mean product."""
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(0)
    S, A = hd.S_RES, hd.A_RES
    B = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [1, 0, -1, 0], [0, 1, 0, -1]]) / math.sqrt(2)
    q = rng.multivariate_normal(np.zeros(4), B @ np.diag([S, A, A, S]) @ B.T, size=3000)
    a_deg = W.IntSlider(value=0, min=-180, max=180, step=5, description="arg a (°)", layout=W.Layout(width="420px"))
    b_deg = W.IntSlider(value=0, min=-180, max=180, step=5, description="arg b (°)", layout=W.Layout(width="420px"))
    out = W.Output()

    def draw(_=None):
        al, be = math.radians(a_deg.value), -math.radians(b_deg.value)
        m1 = q[:, 0] * math.cos(al) + q[:, 1] * math.sin(al)
        m2 = q[:, 2] * math.cos(be) + q[:, 3] * math.sin(be)
        d = al + be
        with out:
            out.clear_output(wait=True)
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.2), gridspec_kw=dict(width_ratios=[1, 1.6]))
            ax1.plot(m1[:800], m2[:800], ".", ms=2.5, color=ACCENT, alpha=0.5)
            ax1.set_xlim(-6, 6), ax1.set_ylim(-6, 6), ax1.set_aspect("equal")
            ax1.set_xlabel("m (detector at arg a)"), ax1.set_ylabel("m' (detector at −arg b)")
            ax1.set_title("one reading = one dot", fontsize=10)
            dd = np.linspace(-math.pi, math.pi, 200)
            ax2.plot(np.degrees(dd), -hd.LINK_C * np.cos(dd), color=ACCENT, lw=2, label="law: −c cos(arg a − arg b)")
            dw = (d + math.pi) % (2 * math.pi) - math.pi
            ax2.plot(math.degrees(dw), (m1 * m2).mean(), "ko", ms=7, label=f"mean of {len(m1):,} readings")
            ax2.set_xlabel("arg a − arg b (°)"), ax2.set_ylabel("⟨m m'⟩")
            ax2.legend(fontsize=8, frameon=False, loc="upper center")
            for ax in (ax1, ax2):
                for s in ("top", "right"):
                    ax.spines[s].set_visible(False)
            fig.tight_layout()
            plt.show()
            print(f"the product it stands for: Re(a b*) / (|a||b|) = cos(arg a − arg b) = {math.cos(d):+.3f}; "
                  f"from the light: −⟨m m'⟩ / c = {-(m1 * m2).mean() / hd.LINK_C:+.3f}")

    a_deg.observe(draw, names="value")
    b_deg.observe(draw, names="value")
    display(W.VBox([a_deg, b_deg, out]))
    draw()


def story(delay=0.03):
    """A TinyStories model writes, word by word, its attention and MLP products read from light at the chosen
    readings."""
    import time
    prompt = W.Text(value="Once upon a time, there was a little", description="prompt", layout=W.Layout(width="760px"))
    which = W.Dropdown(options=[("TD-Born, trained with link noise", "words_td_n40_s0"),
                                ("TD-Born, trained without noise", "words_td_s0"),
                                ("rotary, trained with link noise", "words_tdrope_n40_s0")],
                       description="model", layout=W.Layout(width="420px"))
    shots = W.SelectionSlider(options=[("noiseless", 0), ("3", 3), ("10", 10), ("40", 40), ("100", 100)], value=10,
                              description="readings", layout=W.Layout(width="420px"))
    seed = W.BoundedIntText(value=0, min=0, max=10_000, description="seed", layout=W.Layout(width="160px"))
    go = W.Button(description="Write", button_style="warning", layout=W.Layout(width="160px"))
    page = W.HTML()
    style = '<div style="font-family:sans-serif;font-size:15px;line-height:1.7;max-width:760px">'

    def run(_=None):
        go.disabled = True
        text = {"head": None, "body": ""}

        def show(piece):
            if text["head"] is None:
                text["head"] = piece
            else:
                text["body"] += piece
                time.sleep(delay)
            page.value = (style + f"<b>{html.escape(text['head'])}</b>"
                          + html.escape(text["body"]).replace("&lt;eos&gt;", "<i>[end]</i>").replace(chr(10), "<br>")
                          + "</div>")
        page.value = style + '<span style="color:#8a919a">loading the model ...</span></div>'
        try:
            hd.story(prompt.value, tag=which.value, shots=shots.value, seed=seed.value, live=show)
        finally:
            go.disabled = False

    go.on_click(run)
    display(W.VBox([prompt, W.HBox([which, shots]), seed, go, page]))
    run()


def train(cmd, cwd):
    """Run a training command (src/core/train_phase.py) and show it as it goes: a progress bar with the time left, the
    log, and the loss and accuracy after each epoch. Colab's Stop (or Ctrl-C) stops the training and keeps the model
    as it was; it can still be read in the demo."""
    import re
    import signal
    import subprocess
    import time
    import matplotlib.pyplot as plt
    bar = W.IntProgress(value=0, min=0, max=1, description="training", bar_style="warning",
                        layout=W.Layout(width="520px"))
    note = W.HTML()
    log, plot = W.Output(), W.Output()
    display(W.VBox([W.HBox([bar, note]), log, plot]))
    hist, t0 = [], time.time()

    def draw():
        with plot:
            plot.clear_output(wait=True)
            fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 2.8))
            ep = [h["epoch"] for h in hist]
            a1.plot(ep, [h["loss"] for h in hist], "o-", color=ACCENT)
            a1.set_xlabel("epoch"), a1.set_ylabel("training loss")
            a2.plot(ep, [100 * h["dev"] for h in hist], "o-", color="#1c7ed6", label="dev")
            a2.plot(ep, [100 * h["test"] for h in hist], "s--", color="#495057", label="test")
            a2.set_xlabel("epoch"), a2.set_ylabel("accuracy, noiseless (%)"), a2.legend(frameon=False, fontsize=8)
            for a in (a1, a2):
                a.set_xticks(ep)
                for sd in ("top", "right"):
                    a.spines[sd].set_visible(False)
            fig.tight_layout()
            plt.show()

    p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        for line in p.stdout:
            if line.startswith("@progress"):
                k, n = map(int, line.split()[1:3])
                bar.max, bar.value = n, k
                el = time.time() - t0
                left = el / k * (n - k) if k else 0
                note.value = (f'<span style="font-family:sans-serif;font-size:13px">&nbsp;step {k:,} of {n:,} '
                              f'({100 * k / n:.0f} %) &middot; {el / 60:.1f} min so far, about {left / 60:.1f} min left'
                              f'</span>')
                continue
            with log:
                print(line, end="")
            m = re.match(r"epoch\s+(\d+) loss ([\d.]+) dev ([\d.]+) test ([\d.]+)", line)
            if m:
                hist.append(dict(epoch=int(m[1]), loss=float(m[2]), dev=float(m[3]), test=float(m[4])))
                draw()
        p.wait()
    except KeyboardInterrupt:
        p.send_signal(signal.SIGINT)
        for line in p.stdout:
            if not line.startswith("@progress"):
                with log:
                    print(line, end="")
        p.wait()
        bar.bar_style = "danger"
        note.value = '<span style="font-family:sans-serif;font-size:13px">&nbsp;stopped; the model as it was is saved</span>'
        return "stopped"
    if p.returncode:
        bar.bar_style = "danger"
        raise RuntimeError("training failed")
    bar.bar_style = "success"
    note.value = f'<span style="font-family:sans-serif;font-size:13px">&nbsp;done in {(time.time() - t0) / 60:.1f} min</span>'
    return "done"
