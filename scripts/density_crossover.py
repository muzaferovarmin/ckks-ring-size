"""'When does a bigger ring pay off?' section: crossover map over the noise scale, and time to target per ring per target.
Usage: python crossover.py points.json time-to-target-fine.json out.html"""
import html, json, math, sys
import numpy as np

P = json.load(open(sys.argv[1]))
curves = json.load(open(sys.argv[2]))
E = {p['rows']: p['step_seconds'] for p in P if p['series'] == 'E' and p['hidden'] == [32]}
N1, N2, N3 = 16384, 32768, 65536
t1, t2, t3 = E[N1], E[N2], E[N3]
r12, r23 = t2 / t1, t3 / t2
x12 = N1 * (r12 - 1) / (1 - r12 / 2)            # B where ring 2N1 starts to beat N1
x23 = N2 * (r23 - 1) / (1 - r23 / 2)            # B where ring 2N2 starts to beat N2
x13 = (t3 / t1 - 1) / (1 / N1 - (t3 / t1) / N3)  # ring 4N1 against N1 (falls between the two, so never decisive)
W, H, L, Rm, T, B = 720, 320, 70, 120, 26, 52


def esc(s):
    return html.escape(str(s), quote=True)


def lin(d0, d1, r0, r1):
    return lambda v: r0 + (v - d0) / (d1 - d0) * (r1 - r0)


def logs(d0, d1, r0, r1):
    a, b = math.log10(d0), math.log10(d1)
    return lambda v: r0 + (math.log10(v) - a) / (b - a) * (r1 - r0)


def table(headers, rows):
    head = ''.join(f'<th>{esc(h)}</th>' for h in headers)
    body = ''.join('<tr>' + ''.join(f'<td>{esc(c)}</td>' for c in r) + '</tr>' for r in rows)
    return f'<details><summary>Table</summary><div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div></details>'


def figure(title, note, body, legend, tbl, height=H):
    leg = '<div class="legend">' + ''.join(f'<span><i class="sw {c}"></i>{esc(t)}</span>' for c, t in legend) + '</div>'
    return (f'<div class="figure chart"><h3>{esc(title)}</h3>{leg}<svg viewBox="0 0 {W} {height}" role="img" aria-label="{esc(title)}">'
            f'{"".join(body)}</svg><p class="caption">{note}</p>{tbl}</div>')


def rel(b_noise, n, t):
    """Time to target on ring n, relative to ring 16k: (1 + B/n) t(n) / ((1 + B/N1) t1)."""
    return (1 + b_noise / n) * t / ((1 + b_noise / N1) * t1)


# ---- steps to target per target (plaintext curves) and measured noise scales
batches = sorted({c['batch'] for c in curves})
targets, measured = (9.40, 9.35, 9.311, 9.30, 9.29, 9.28, 9.27), []
for target in targets:
    K = {}
    for b in batches:
        hits = [next((i + 1 for i, v in enumerate(c['rmse']) if v <= target), None) for c in curves if c['batch'] == b]
        K[b] = min(h for h in hits if h)
    slope, k_min = np.polyfit(np.array([1 / b for b in batches]), np.array([K[b] for b in batches], float), 1)
    measured.append(dict(target=target, K=K, b_noise=slope / k_min, time={n: K[n] * t for n, t in ((N1, t1), (N2, t2), (N3, t3))}))
lo, hi = min(m['b_noise'] for m in measured if m['b_noise'] > 0), max(m['b_noise'] for m in measured)

# ---- chart 1: crossover map
xs = logs(100, 1e6, L, W - Rm)
ys = lin(0.4, 2.4, H - B, T)
body = []
for v in (0.5, 1, 1.5, 2):
    y = ys(v)
    body.append(f'<line x1="{L}" x2="{W - Rm}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>')
    body.append(f'<text x="{L - 8}" y="{y + 4:.1f}" class="tick" text-anchor="end">{v:g}×</text>')
for v, label in ((100, '100'), (1000, '1k'), (10000, '10k'), (100000, '100k'), (1e6, '1M')):
    body.append(f'<line x1="{xs(v):.1f}" x2="{xs(v):.1f}" y1="{T}" y2="{H - B}" class="grid"/>')
    body.append(f'<text x="{xs(v):.1f}" y="{H - B + 18}" class="tick" text-anchor="middle">{label}</text>')
# regions where each ring is fastest
for a, b, name in ((100, x12, 'ring 16k fastest'), (x12, x23, 'ring 32k fastest'), (x23, 1e6, 'ring 64k fastest')):
    body.append(f'<text x="{(xs(a) + xs(b)) / 2:.1f}" y="{T - 8}" class="region" text-anchor="middle">{name}</text>')
body.append(f'<rect x="{xs(lo):.1f}" y="{T}" width="{xs(hi) - xs(lo):.1f}" height="{H - B - T}" class="measured-band"/>')
body.append(f'<text x="{(xs(lo) + xs(hi)) / 2:.1f}" y="{H - B - 8}" class="ref-label" text-anchor="middle">measured</text>')
body.append(f'<line x1="{L}" x2="{W - Rm}" y1="{ys(1):.1f}" y2="{ys(1):.1f}" class="line s1"/>')
for n, t, cls in ((N2, t2, 's2'), (N3, t3, 's3')):
    pts = [(b, rel(b, n, t)) for b in np.logspace(2, 6, 200)]
    body.append('<path d="' + ' '.join(f'{"M" if i == 0 else "L"}{xs(b):.1f},{ys(min(max(v, 0.4), 2.4)):.1f}' for i, (b, v) in enumerate(pts))
                + f'" class="line {cls}"/>')
for x, name in ((x12, f'{x12:,.0f} rows'), (x23, f'{x23:,.0f} rows')):
    body.append(f'<line x1="{xs(x):.1f}" x2="{xs(x):.1f}" y1="{T}" y2="{H - B}" class="ref"/>')
    body.append(f'<circle cx="{xs(x):.1f}" cy="{ys(1):.1f}" r="5" class="opt"/>')
    body.append(f'<circle cx="{xs(x):.1f}" cy="{ys(1):.1f}" r="11" class="hit" data-tip="{esc(f"crossover at B_noise = {name}")}"/>')
    body.append(f'<text x="{xs(x) + 6:.1f}" y="{ys(1) + 18:.1f}" class="direct">{esc(name)}</text>')
for m in measured:
    y = rel(m['b_noise'], N2, t2)
    body.append(f'<circle cx="{xs(max(m["b_noise"], 100)):.1f}" cy="{ys(y):.1f}" r="11" class="hit" '
                f'data-tip="{esc(f"target RMSE {m[chr(116) + chr(97) + chr(114) + chr(103) + chr(101) + chr(116)]}: B_noise {m[chr(98) + chr(95) + chr(110) + chr(111) + chr(105) + chr(115) + chr(101)]:,.0f} rows")}"/>')
labels = [[ys(1) + 4, 'ring 16k (baseline)'], [ys(rel(1e6, N2, t2)) + 4, 'ring 32k'], [ys(min(rel(1e6, N3, t3), 2.4)) + 4, 'ring 64k']]
labels.sort()
for i in range(1, len(labels)):
    labels[i][0] = max(labels[i][0], labels[i - 1][0] + 15)
for y, text in labels:
    body.append(f'<text x="{W - Rm + 8}" y="{y:.1f}" class="direct">{esc(text)}</text>')
body.append(f'<line x1="{L}" x2="{W - Rm}" y1="{H - B}" y2="{H - B}" class="axis"/>')
body.append(f'<text x="{(L + W - Rm) / 2:.1f}" y="{H - 10}" class="axis-label" text-anchor="middle">noise scale B_noise, rows (log scale)</text>')
body.append(f'<text x="14" y="{(T + H - B) / 2:.1f}" class="axis-label" text-anchor="middle" transform="rotate(-90 14 {(T + H - B) / 2:.1f})">'
            'time to target vs ring 16k</text>')
grid_rows = [[f'{b:,.0f}', f'{rel(b, N2, t2):.2f}', f'{rel(b, N3, t3):.2f}'] for b in (300, 1000, 3000, 10000, round(x12), 30000, 100000, round(x23), 300000, 1000000)]
chart1 = figure(
    'When a bigger ring pays off',
    f'Time to a target on ring 32k and 64k relative to ring 16k, from T = K_min (1 + B_noise/N) · t_step(N) with full packing and the measured '
    f'step times of 20 → 32 → 1 ({t1:.2f}, {t2:.2f}, {t3:.2f} s). Below 1× the bigger ring is faster. Ring 32k takes over at '
    f'{x12:,.0f} rows, ring 64k at {x23:,.0f}; 64k against 16k alone would cross at {x13:,.0f}, inside the 32k region. The shaded band is '
    f'the noise scale measured on this problem, {lo:,.0f} to {hi:,.0f} rows.',
    body, [('s1', 'ring 16k'), ('s2', 'ring 32k'), ('s3', 'ring 64k')],
    table(['B_noise rows', 'ring 32k vs 16k', 'ring 64k vs 16k'], grid_rows))

# ---- chart 2: time to target per ring against the target
xs = lin(9.42, 9.26, L, W - Rm)  # tighter targets to the right
ys = logs(100, 2500, H - B, T)
body = []
for v in (100, 200, 500, 1000, 2000):
    y = ys(v)
    body.append(f'<line x1="{L}" x2="{W - Rm}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>')
    body.append(f'<text x="{L - 8}" y="{y + 4:.1f}" class="tick" text-anchor="end">{v:,}</text>')
for m in measured:
    body.append(f'<text x="{xs(m["target"]):.1f}" y="{H - B + 18}" class="tick" text-anchor="middle">{m["target"]:g}</text>')
labels = []
for n, cls, name in ((N1, 's1', 'ring 16k'), (N2, 's2', 'ring 32k'), (N3, 's3', 'ring 64k')):
    pts = [(m['target'], m['time'][n]) for m in measured]
    body.append('<path d="' + ' '.join(f'{"M" if i == 0 else "L"}{xs(x):.1f},{ys(y):.1f}' for i, (x, y) in enumerate(pts)) + f'" class="line {cls}"/>')
    for m in measured:
        body.append(f'<circle cx="{xs(m["target"]):.1f}" cy="{ys(m["time"][n]):.1f}" r="4.5" class="dot {cls}"/>')
        body.append(f'<circle cx="{xs(m["target"]):.1f}" cy="{ys(m["time"][n]):.1f}" r="11" class="hit" '
                    f'data-tip="{esc(f"{name}, target {m[chr(116) + chr(97) + chr(114) + chr(103) + chr(101) + chr(116)]}: {m[chr(75)][n]} steps, {m[chr(116) + chr(105) + chr(109) + chr(101)][n]:.0f} s")}"/>')
    labels.append([ys(pts[-1][1]) + 4, name])
labels.sort()
for i in range(1, len(labels)):
    labels[i][0] = max(labels[i][0], labels[i - 1][0] + 15)
for y, text in labels:
    body.append(f'<text x="{xs(9.27) + 10:.1f}" y="{y:.1f}" class="direct">{esc(text)}</text>')
body.append(f'<line x1="{L}" x2="{W - Rm}" y1="{H - B}" y2="{H - B}" class="axis"/>')
body.append(f'<text x="{(L + W - Rm) / 2:.1f}" y="{H - 10}" class="axis-label" text-anchor="middle">validation RMSE target (tighter to the right)</text>')
body.append(f'<text x="14" y="{(T + H - B) / 2:.1f}" class="axis-label" text-anchor="middle" transform="rotate(-90 14 {(T + H - B) / 2:.1f})">'
            'encrypted time to target, s (log scale)</text>')
gap = [m['time'][N2] / m['time'][N1] for m in measured]
chart2 = figure(
    'Time to target per ring, from easy to tight targets',
    f'Steps measured for each target (plaintext, best of 19 rates) times the measured step time of each ring, full packing. Ring 16k stays '
    f'fastest; ring 32k closes in as the target tightens ({100 * (gap[0] - 1):.0f} % slower at RMSE {measured[0]["target"]:g}, '
    f'{100 * (gap[-1] - 1):.0f} % at {measured[-1]["target"]:g}), because the noise scale grows with the target but stays below the crossover.',
    body, [('s1', 'ring 16k'), ('s2', 'ring 32k'), ('s3', 'ring 64k')],
    table(['target RMSE', 'B_noise rows', 'steps 16k / 32k / 64k', 'time 16k / 32k / 64k s'],
          [[m['target'], f"{m['b_noise']:,.0f}", f"{m['K'][N1]} / {m['K'][N2]} / {m['K'][N3]}",
            f"{m['time'][N1]:.0f} / {m['time'][N2]:.0f} / {m['time'][N3]:.0f}"] for m in measured]))

section = f"""
  <section>
    <h2>When does a bigger ring pay off?</h2>
    <p>A bigger ring processes rows more cheaply (step time grows slower than the ring), but training to a target needs about the same number
      of steps at any batch size here. Which effect wins depends on the noise scale of the problem.</p>
    <div class="formulas">
      <div class="formula">
        <h3>Crossover</h3>
        <div class="eq"><math display="block"><mi>T</mi><mo>(</mo><mi>N</mi><mo>)</mo><mo>=</mo><msub><mi>K</mi><mtext>min</mtext></msub>
          <mrow><mo>(</mo><mn>1</mn><mo>+</mo><mfrac><msub><mi>B</mi><mtext>noise</mtext></msub><mi>N</mi></mfrac><mo>)</mo></mrow><mo>·</mo>
          <msub><mi>t</mi><mtext>step</mtext></msub><mo>(</mo><mi>N</mi><mo>)</mo></math>
          <math display="block"><mi>T</mi><mo>(</mo><mn>2</mn><mi>N</mi><mo>)</mo><mo>&lt;</mo><mi>T</mi><mo>(</mo><mi>N</mi><mo>)</mo>
          <mspace width="1em"/><mo>⟺</mo><mspace width="1em"/>
          <mfrac><msub><mi>B</mi><mtext>noise</mtext></msub><mi>N</mi></mfrac><mo>&gt;</mo><mfrac><mrow><mi>r</mi><mo>−</mo><mn>1</mn></mrow><mrow><mn>1</mn><mo>−</mo><mi>r</mi><mo>/</mo><mn>2</mn></mrow></mfrac>
          <mo>,</mo><mspace width="1em"/><mi>r</mi><mo>=</mo><mfrac><mrow><msub><mi>t</mi><mtext>step</mtext></msub><mo>(</mo><mn>2</mn><mi>N</mi><mo>)</mo></mrow><mrow><msub><mi>t</mi><mtext>step</mtext></msub><mo>(</mo><mi>N</mi><mo>)</mo></mrow></mfrac></math></div>
        <p class="fit">Full packing (one ring per step). Measured r = <b>{r12:.2f}</b> for 16k → 32k and <b>{r23:.2f}</b> for 32k → 64k, so ring 32k
          pays off once <math><msub><mi>B</mi><mtext>noise</mtext></msub></math> exceeds <b>{x12:,.0f} rows</b> ({x12 / N1:.2f} R), ring 64k once it
          exceeds <b>{x23:,.0f} rows</b>. Measured here: {lo:,.0f} to {hi:,.0f} rows, so ring 16k is fastest to every target this network reaches.
          If r approached 2 (a fully busy GPU), a bigger ring would never pay off for time to a target.</p>
      </div>
    </div>
    {chart1}
    {chart2}
    <p>Throughput is a different question: for a fixed amount of data (a fixed number of epochs) a bigger ring is faster, 1.9 × per epoch at
      65,536 against 16,384 here. Larger models and harder problems tend to have larger noise scales, which could move them past the crossover;
      the formula tells where. Not tested: an encrypted run trained all the way to a target, and other networks or data.</p>
  </section>
"""
open(sys.argv[3], 'w').write(section)
print(f'ok: r12 {r12:.3f} r23 {r23:.3f} crossover 32k {x12:,.0f} 64k {x23:,.0f} (64k vs 16k {x13:,.0f}); measured {lo:,.0f}-{hi:,.0f}')
