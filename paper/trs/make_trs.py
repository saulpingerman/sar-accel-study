"""Build the IEEE Transactions on Radar Systems manuscript and supplement from their sources.

    python3 paper/build.py        # records -> paper/numbers.json, paper/gen/*.tex, paper/fig/*
    python3 paper/trs/make_trs.py  # trs/main.src.tex, trs/supplement.src.tex -> trs/main.tex, trs/supplement.tex, PDFs

Every number in the text is a token @@key@@ taken from paper/numbers.json; every generated table sits between
'% BEGIN GEN name' and '% END GEN name' and comes from paper/gen/name.tex, except 'grades', a compact form of the
image-quality table built here from gen/prec.tex. References are ordered by first citation and uncited entries
dropped. The '% source:' lines of the sources (where a typed number was verified) are checked for prose that ran onto
them and left out of the written .tex files. MARKUP=1 also writes main_markup.tex/pdf: one column, double spaced, line
numbers.
"""
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)
num = json.load(open(os.path.join(PAPER, 'numbers.json')))
missing = []

WIDE = {'tab:scenes', 'tab:cost'}          # generated tables that span both columns in the manuscript


def gen_table(name):
    p = os.path.join(PAPER, 'gen', f'{name}.tex')
    return open(p).read().rstrip('\n') if os.path.exists(p) else None


def grades():
    """Compact image-quality table (main text) from the rows of gen/prec.tex."""
    src = gen_table('prec')
    rows = {}
    body = src[src.index('\\midrule') + len('\\midrule'):src.index('\\bottomrule')]
    for line in body.strip().split('\\\\'):
        f = [c.strip() for c in line.split('&')]
        if len(f) >= 10:
            rows[(f[0], f[1])] = f
    want = [(('L4', 'Exact BP, cubic'), 'Exact BP, cubic, $8\\times$ (L4)'),
            (('L4', 'Factorized BP, float32'), 'Factorized BP, float32 (L4)'),
            (('CPU', 'Factorized BP, float32, C++'), 'Factorized BP, float32 (CPU)'),
            (('TPU v6e', 'Factorized BP, three-pass'), 'Factorized BP, three-pass (v6e)'),
            (('L4', 'Factorized BP, float16'), 'Factorized BP, float16 throughout (L4)'),
            (('TPU v6e', 'Factorized BP, single-pass'), 'Factorized BP, single-pass (v6e)'),
            (('L4', 'Polar format'), 'Polar format (L4)')]
    out = []
    for (dev, prefix), label in want:
        hit = [v for k, v in rows.items() if k[0] == dev and k[1].startswith(prefix)]
        if not hit:
            sys.exit(f'grades: no row {dev} {prefix}')
        f = hit[0]
        out.append(f'{label} & {f[2]} & {f[6]} & {f[7]} & {f[9]} \\\\')
    return '\n'.join([
        r'\begin{table}[!t]', r'\centering',
        r'\caption{Every float32-class, float16-throughout and exact image is grade~1; single-pass bfloat16 fails only the amplitude threshold and polar format fails both. '
        r'Panama: whole-image error, amplitude ratio over the brighter half of the image\textquoteright s pixels and phase error over the brightest 1\% of each region\textquoteright s pixels (99th percentiles), and grade '
        r'(more statistics and processors: Supplementary Table~\ref{tab:prec}). Exact backprojection\textquoteright s whole-image error is set by the reference\textquoteright s own interpolation error.}',
        r'\label{tab:grades}', r'\footnotesize', r'\setlength{\tabcolsep}{3pt}',
        r'\begin{tabular}{lrrrr}', r'\toprule',
        r'Configuration & \begin{tabular}[b]{@{}r@{}}Error\\(dB)\end{tabular} & \begin{tabular}[b]{@{}r@{}}Amp.\\(dB)\end{tabular} & '
        r'\begin{tabular}[b]{@{}r@{}}Phase\\($^\circ$)\end{tabular} & Grade \\', r'\midrule'] + out + [r'\bottomrule', r'\end{tabular}', r'\end{table}'])


def cost_table(v):
    """Cost table with the takeaway caption of the T-RS version and a grade column (grades of tab:prec)."""
    i, j = v.index('\\caption{'), v.index('\\label{tab:cost}')
    v = v[:i] + ('\\caption{The L4 has the lowest cost for every algorithm and the H100 the shortest latency. '
                 'Panama configurations, cheapest first, with whole-image error and grade (Table~\\ref{tab:grades}); '
                 'bold rows form the cost-error Pareto front (ties within 0.05~dB). Time is the single-image time, cost comes from the timed loop (whose TPU factorized runs load the next phase history during formation), '
                 'and processor energy is measured on GPUs and estimated elsewhere.}\n') + v[j:]
    v = v.replace('\u2019', "'")
    for k in (', CUDA kernels', ', TPU kernels', ', C++ kernels'):
        v = v.replace(k, '')
    v = v.replace('Bold rows: the cost-error Pareto front. Asterisk (*): timed without a loop; cost from the single-image time. TPU energy: midpoint of the design-power band.} \\\\\\\\',
                  'Asterisk (*): timed without a loop; cost from the single-image time. TPU and CPU energies: estimates (Supplementary Section~\\ref{app:protocol}).} \\\\')
    if 'Bold rows' in v:
        sys.exit('cost note changed')
    v = v.replace('\\resizebox{\\textwidth}{!}{\\begin{tabular}{lllrrrr}', '\\fitwidth{\\begin{tabular}{lllrrrr}')   # shrink only, never enlarge
    v = v.replace('{lllrrrr}', '{lllrrrrc}').replace('& Error (dB) \\\\', '& Error (dB) & Grade \\\\').replace('\\multicolumn{7}', '\\multicolumn{8}')
    out = []
    for line in v.split('\n'):
        if line.rstrip().endswith('\\\\') and line.count('&') == 6 and 'Device' not in line:
            g = '3' if 'Polar format' in line else ('2' if 'single-pass' in line else '1')
            line = line.rstrip()[:-2].rstrip() + f' & {g} \\\\'
        out.append(line)
    v = '\n'.join(out).replace('Device & Algorithm', 'Processor & Algorithm')
    for a, b in (('cubic interpolation, $8\\times$', 'cubic, $8\\times$'), ('linear interpolation, $8\\times$', 'linear, $8\\times$')):
        v = v.replace(a, b)
    return v


TIMING = os.path.join(PAPER, '..', 'results', 'release_0_4_1', 'fastsar', 'timing')
FLOAT32_CLASS = {'TPU v5e': ('tpu-v5e', 'ffbp/fp32_high_pallas2_direct'), 'TPU v6e': ('tpu-v6e', 'ffbp/fp32_high_pallas2_direct'),
                 'L4': ('gpu-l4', 'ffbp/fp32_cuda'), 'A100': ('gpu-a100', 'ffbp/fp32_cuda'), 'H100': ('gpu-h100', 'ffbp/fp32_cuda'),
                 'CPU': ('cpu-c4d16', 'ffbp/fp32_cpp')}


def loop_seconds(lab, tag):
    """Time per float32-class Panama image in the timed loop (the basis of the cost column), from the 0.4.1 records."""
    t = json.load(open(os.path.join(TIMING, f'panama_{lab}.json')))[tag]
    return (t.get('stream') or {}).get('s_per_image') or t['run_s']


def platforms_table(v):
    """Instances and prices (main text): the prices dated, the pointer to the arithmetic dropped (Table I has it), and a
    break-even column: the hourly price at which each processor's float32-class factorized Panama image would cost as
    much as the L4's, L4 price x L4 loop time / the processor's loop time, computed here from the timing records."""
    old = 'Instances and on-demand prices (US dollars per hour, us-central1); the arithmetic timed on each is listed in Appendix~\\ref{app:formats}.}'
    if old not in v:
        sys.exit('platforms caption changed')
    v = v.replace(old, 'Instances, on-demand prices of December 2026 (US dollars per hour, us-central1) and break-even prices, at which '
                       'a processor\u2019s float32-class factorized Panama image would cost as much as on the L4 (Section~\\ref{sec:cost}).}')
    v = v.replace('from US\\$0.71 for the L4', 'from US\\$0.707 for the L4')
    rows = {}
    for line in v.split('\n'):
        f = [c.strip() for c in line.rstrip(' \\\\').split('&')]
        if len(f) == 3 and f[0] in FLOAT32_CLASS:
            rows[f[0]] = (line, float(f[2]))
    if set(rows) != set(FLOAT32_CLASS):
        sys.exit(f'platforms rows changed: {sorted(rows)}')
    l4_price, l4_s = rows['L4'][1], loop_seconds(*FLOAT32_CLASS['L4'])
    for dev, (line, price) in rows.items():
        be = '-' if dev == 'L4' else f'{l4_price * l4_s / loop_seconds(*FLOAT32_CLASS[dev]):.2f}'
        v = v.replace(line, line.rstrip()[:-2].rstrip() + f' & {be} \\\\')
    v = v.replace('{llr}', '{@{}l>{\\raggedright\\arraybackslash}p{0.46\\columnwidth}rr@{}}').replace(
        'Device & Instance & Price (\\$/h) \\\\',
        'Processor & Instance & \\begin{tabular}[b]{@{}r@{}}Price\\\\(\\$/h)\\end{tabular} & \\begin{tabular}[b]{@{}r@{}}Break-even\\\\(\\$/h)\\end{tabular} \\\\')
    if 'Break-even' not in v:
        sys.exit('platforms header changed')
    return v.replace('\u2019', "'")


def scenes_table(v):
    """Scenes (main text): the unit of the image size."""
    return v.replace('Image (az $\\times$ rg)', 'Image (az $\\times$ rg, pixels)')


SUP_FIX = {
    'arith': [
        ('Only the products and, on the GPUs, the data in memory change type between the precisions; the ramps are float32 on every device, and the geometry is float64 except for',
         'Only the product operands and, in float16 throughout and in the GPUs\u2019 linear exact backprojection, the stored data change format between the precisions; the ramps are float32 on every processor. The geometry is float64 except for'),
        ('within the tiles of exact backprojection. Floating-point type of each step in the timed configurations. Geometry means',
         'within the tiles of exact backprojection. Number format of each step in the timed configurations (BP: backprojection); geometry means'),
        ('ramps means the sines and cosines themselves; products means',
         'ramps, the sines and cosines themselves; products,'),
        ('GPUs, CPU & Exact BP, cubic or linear interpolation & float32 profiles & float64 per tile, float32 within the tile & float32 & float32 sums \\\\',
         'GPUs, CPU & Exact BP, cubic interpolation (CPU: also linear) & float32 profiles & float64 per tile, float32 within the tile & float32 & float32 sums \\\\\n'
         'GPUs & Exact BP, linear interpolation & float16 profiles$^*$ & float64 per tile, float32 within the tile & float32 & float32 sums \\\\'),
        ('\\end{tabular}\n\\end{table}',
         '\\end{tabular}\n\\par\\vspace{3pt}\\parbox{\\textwidth}{\\footnotesize $^*$On images of $2^{25}$ pixels or more, which include all three Umbra images; float32 profiles on smaller images.}\n\\end{table}'),
        ('(6 by 6 in', '($6 \\times 6$ in'),
        ('p{0.15\\textwidth}>{\\raggedright\\arraybackslash}p{0.07\\textwidth}>{\\raggedright\\arraybackslash}p{0.35\\textwidth}',
         'p{0.21\\textwidth}>{\\raggedright\\arraybackslash}p{0.07\\textwidth}>{\\raggedright\\arraybackslash}p{0.29\\textwidth}'),
    ],
    'power': [
        ('The L4\\textquoteright s factorized configurations use the least energy per image in the table, 0.17 to 0.20~kJ against at least 0.28~kJ on the other devices; the TPU figures are estimates',
         'The L4\\textquoteright s factorized configurations take 0.17 to 0.20~kJ per image, the least of the three GPUs; the TPU and CPU figures are estimates, the TPU ones'),
        ('Energy per Panama image for the processor alone over the single-image time: the power basis of each device and the energy of its configurations in Table~\\ref{tab:cost}.',
         'Energy per Panama image for the processor alone over the single-image time: the power basis of each processor and the energy of its configurations in Table~\\ref{tab:cost}, with the L4 for the GPUs.'),
    ],
    'kernels': [
        ('Device times were recorded in the development sessions and exclude the transfers and the per-collection host work, which the released library\\textquoteright s time includes; the last row of each device is therefore',
         'Device times come from the profiling runs, except the CPU\\textquoteright s JAX-program time, which is the release record\\textquoteright s host time; they exclude the transfers and the host work of each call, which the released library\\textquoteright s time includes, so the last row of each processor is'),
        ('Fusing the stages and removing per-sample sines account for most of the 1.9 to 18 times gain over the JAX program.',
         'The profiled kernels take 1.9 to 18 times less device time than the JAX program.'),
    ],
    'modes': [
        ('at float32-class accuracy on five devices.', 'in float32-class arithmetic on five processors (the v5e was not run).'),
        ('worst region error over the devices', 'worst-region error over the processors'),
        ('Rows marked with an asterisk ran with smaller first-level groups', 'Entries marked with an asterisk ran with smaller groups of first-level tiles'),
        ('more than the 23.0~GB (21.4~GiB) free on the L4', 'more than the roughly 23~GB free on the L4'),
        ('over the five devices;', 'over the five processors;'),
        ('ISCE3\\textquoteright s whole-image time is estimated from the three regions on the CPU instance.',
         'ISCE3\\textquoteright s whole-image time is estimated from the three regions on the CPU instance; column Midpoint scores it against the midpoint reference.'),
        ('under its own receive model and under the CPHD positions', 'under its own receive model and under the midpoint model (column Midpoint)'),
        ('own model (dB) & CPHD (dB)', 'own model (dB) & Midpoint (dB)'),
        ('(64~GB of host memory,', '(64~GiB of host memory,'),
        ('GRDL\\textquoteright s slant-plane images are not scored against the reference.}',
         'GRDL\\textquoteright s slant-plane images are not scored against the reference. PFA: polar format algorithm; RDA: range-Doppler algorithm; SMPFA: GRDL\\textquoteright s stripmap polar format algorithm.}'),
    ],
    'costother': [
        ('the L4 is again the cheapest device for every algorithm', 'the L4 is again the cheapest processor for every algorithm'),
    ],
    'prec': [
        ('fails only the amplitude requirement', 'fails only the amplitude threshold'),
        ('Image-quality statistics of the Panama images against the reference (definitions in Appendix~\\ref{app:protocol}): error, largest pixel difference relative to the brightest pixel (dB), 0.1 percentile and minimum of the 5 by 5 coherence, the amplitude ratio at the 99th percentile over the brighter half of the pixels (dB), the phase error at the 99th percentile and its maximum over the brightest 1\\% of the reference pixels of each region (degrees), and the resulting grade; the 16-times oversampled exact row uses the reference\\textquoteright s interpolation.',
         'Image-quality statistics of the Panama images against the reference (definitions in Section~\\ref{app:protocol}): error, largest pixel difference relative to the brightest pixel (dB), 0.1 percentile and minimum of the 5 by 5 coherence, amplitude ratio at the 99th percentile over the brighter half of the image\\textquoteright s pixels (dB), and phase error at the 99th percentile and maximum over the brightest 1\\% of each region\\textquoteright s pixels (degrees). The 16-times oversampled exact row uses the reference\\textquoteright s interpolation.'),
    ],
    'sicd': [
        ('The vendor\\textquoteright s image sits where the planar-wavefront model predicts, to 0.25 pixel RMS.',
         'After resampling through the planar-wavefront model, the vendor\\textquoteright s image registers to the reference to 0.25 pixel RMS or better.'),
    ],
}


SUP_CAPTION = {     # captions of at most three sentences and about 70 words (style check F1), replacing the generated ones
    'arith': "Only product operands, and in float16 throughout and the GPUs' linear exact backprojection (BP) the stored data, change "
             "format between configurations. Geometry (tile centers, ranges, phase-ramp coefficients, resampling positions) is float64 "
             "except for in-tile offsets, factorized final-stage directions on the GPUs and TPUs and TPU third-level remainders, all "
             "float32, as in the JAX program. Ramps: sines and cosines; products: operands of products, filters or sums, accumulated "
             "in float32 or better.",
    'sicd': "After resampling through the planar-wavefront model, the vendor's image registers to the reference to 0.25 pixel RMS "
            "or better. The reference against the vendor's polar-format complex image (SICD): windows compared, measured and predicted "
            "displacement of the vendor image, residual after resampling through the model, and coherence and log-amplitude "
            "correlation after it (columns in the note).",
    'power': "The L4's factorized configurations take 0.17 to 0.20~kJ per image, the least of the three GPUs; TPU and CPU figures "
             "are estimates, the TPU ones from design-power bands spanning a factor of 1.7 to 1.8. Energy per Panama image of the "
             "processor alone over the single-image time, the L4 standing for the GPUs (derivation in Section~\\ref{app:protocol}).",
    'prec': "Float32-class, float16-throughout and exact images are grade~1, single-pass bfloat16 grade~2 and polar format grade~3. "
            "Panama statistics against the reference (Section~\\ref{app:protocol}): error, peak pixel difference, 0.1 percentile and "
            "minimum of $5 \\times 5$ coherence, and 99th percentiles of amplitude ratio over the brighter half of the image and of "
            "phase error (with maximum) over each region's brightest 1\\%. The 16-times exact row shares the reference's interpolation.",
    'modes': "The H100 is fastest on each collection and the L4 cheapest on every one, also on the two spotlights, which it "
             "forms in smaller groups of first-level tiles on a g2-standard-16 host. Top: time "
             "and cost in float32-class arithmetic (v5e not run). Bottom: worst-region errors of FastSAR and ISCE3 (own and midpoint "
             "model), ISCE3's estimated CPU time, and GRDL's algorithm and time.",
}


def replace_caption(v, text):
    """Replace the first \\caption{...} of a float (braces balanced) by \\caption{text}."""
    i = v.index('\\caption{') + len('\\caption{')
    depth, j = 1, i
    while depth:
        depth += {'{': 1, '}': -1}.get(v[j], 0)
        j += 1
    return v[:i] + text + v[j - 1:]


def sup_fix(name, v):
    """Corrections to the generated supplement tables for the T-RS supplement."""
    for old, new in SUP_FIX.get(name, []):
        if old not in v:
            sys.exit(f'supplement table {name}: text changed: {old[:60]}')
        v = v.replace(old, new.replace('\u2019', "'"))
    if name in SUP_CAPTION:
        v = replace_caption(v, SUP_CAPTION[name])
    v = v.replace('& -- ', '& - ')          # empty-cell marks as hyphens (no en dashes)
    v = re.sub(r'(\d+) by (\d+)(~pixel| coherence)', r'$\1 \\times \2$\3', v)     # sizes as in the main text
    v = re.sub(r'(?<!US)\\\$(?=\d)', r'US\\$', v)                                  # prices in US dollars
    return v.replace('Appendix~\\ref{', 'Section~\\ref{')


def widen(flt):
    flt = re.sub(r'\\begin\{table\}(\[[^\]]*\])?', r'\\begin{table*}[!t]', flt, count=1)
    return flt.replace('\\end{table}', '\\end{table*}')


def fill(tex, wide=True):
    def gen(m):
        name = m.group(2)
        v = grades() if name == 'grades' else gen_table(name)
        if name == 'cost' and v is not None and wide:
            v = cost_table(v)
        if name == 'platforms' and v is not None and wide:
            v = platforms_table(v)
        if name == 'scenes' and v is not None and wide:
            v = scenes_table(v)
        if v is not None and not wide:
            v = sup_fix(name, v)
        if v is None:
            missing.append('GEN ' + name)
            return m.group(0)
        if wide and any(f'\\label{{{l}}}' in v for l in WIDE):
            v = widen(v)
        return m.group(1) + v + '\n' + m.group(3)
    tex = re.sub(r'(% BEGIN GEN (\w+)\n).*?(% END GEN \2\n)', gen, tex, flags=re.S)

    def sub(m):
        k = m.group(1)
        if k not in num:
            missing.append(k)
            return '??'
        v = str(num[k])
        if k.endswith('.count') and v.isdigit() and int(v) < 10:
            v = 'zero one two three four five six seven eight nine'.split()[int(v)]
        if re.fullmatch(r'-\d+(\.\d+)?', v):
            return f'${v}$'
        return v
    tex = re.sub(r'@@([^@\s]+)@@', sub, tex)
    tex = tex.replace('\\ref{sec:fastsar}', '\\ref{sec:processor}')
    if wide:
        sup = ('tab:prec', 'tab:power', 'tab:osspfa', 'tab:ossfull', 'tab:modes', 'tab:kernels', 'tab:costother', 'tab:bounds',
               'tab:sicd', 'tab:arith', 'tab:formats', 'fig:sicd', 'fig:ship')
        for l in sup:
            tex = re.sub(r'(?<!Supplementary )(Table|Fig\.|Figure)~\\ref\{%s\}' % l, lambda m: 'Supplementary ' + m.group(0), tex)
        tex = re.sub(r'Appendix~\\ref\{', 'Supplementary Section~\\\\ref{', tex)
    return tex.replace('\\textquoteright s', "'s")


def order_bibliography(tex):
    m = re.search(r'\\begin\{thebibliography\}\{99\}(.*?)\\end\{thebibliography\}', tex, re.S)
    if not m:
        return tex
    items = {}
    for b in re.finditer(r'\\bibitem\{([^}]+)\}(.*?)(?=\\bibitem\{|\Z)', m.group(1), re.S):
        items[b.group(1)] = b.group(2).strip()
    seen = []
    for c in re.finditer(r'\\cite\{([^}]+)\}', tex[:m.start()]):
        for k in c.group(1).split(','):
            k = k.strip()
            if k not in seen:
                seen.append(k)
    lost = [k for k in seen if k not in items]
    if lost:
        sys.exit(f'missing bibitems: {lost}')
    bib = '\\begin{thebibliography}{99}\n' + '\n'.join(f'\\bibitem{{{k}}} {items[k]}' for k in seen) + '\n\\end{thebibliography}'
    return tex[:m.start()] + bib + tex[m.end():]


SOURCE = '% source:'


def check_sources(tex, name):
    """Fail the build if a '% source:' line looks as if prose had run onto it: a LaTeX construct of prose (\\ref, \\cite,
    ~ or $) after its first 200 characters, or more than one sentence break ('. ' and a capital letter). Prose that
    shares a line with the comment is silently dropped from the PDF."""
    bad = []
    for i, line in enumerate(tex.split('\n'), 1):
        s = line.lstrip()
        if not s.startswith(SOURCE):
            continue
        tail = s[200:]
        hits = [t for t in ('\\ref', '\\cite', '~', '$') if t in tail]
        breaks = len(re.findall(r'\. [A-Z]', s))
        if hits or breaks > 1:
            bad.append(f'{name} line {i}: {hits or ""} {breaks} sentence breaks: {s[:100]}')
    if bad:
        sys.exit('source comment lines with prose on them:\n' + '\n'.join(bad))


def drop_sources(tex):
    """The written .tex files carry no '% source:' lines (they record where each typed number was verified)."""
    return '\n'.join(l for l in tex.split('\n') if not l.lstrip().startswith(SOURCE))


def latex(name, cwd):
    r = subprocess.run(['pdflatex', '-interaction=nonstopmode', name + '.tex'], cwd=cwd, capture_output=True, text=True)
    return r.stdout


def report(name, cwd):
    log = open(os.path.join(cwd, name + '.log'), errors='ignore').read()
    pages = re.search(r'Output written on \S+ \((\d+) pages', log)
    undef = sorted(set(re.findall(r"Reference `([^']+)' on page \d+ undefined", log)))
    over = len(re.findall(r'Overfull \\hbox', log))
    print(f'{name}.pdf: {pages.group(1) if pages else "?"} pages; undefined refs {undef}; overfull boxes {over}')


def main():
    main_tex = order_bibliography(fill(open(os.path.join(HERE, 'main.src.tex')).read()))
    sup_src = os.path.join(HERE, 'supplement.src.tex')
    sup_tex = order_bibliography(fill(open(sup_src).read(), wide=False)) if os.path.exists(sup_src) else None
    if missing:
        print('MISSING:', sorted(set(missing)))
    check_sources(main_tex, 'main')
    main_tex = drop_sources(main_tex)
    if sup_tex:
        check_sources(sup_tex, 'supplement')
        sup_tex = drop_sources(sup_tex)
    open(os.path.join(HERE, 'main.tex'), 'w').write(main_tex.replace('%MARKUP%\n', ''))
    markup_too = bool(os.environ.get('MARKUP'))
    markup = main_tex.replace('\\documentclass[journal]{IEEEtran}', '\\documentclass[journal,draftcls,onecolumn]{IEEEtran}')
    markup = markup.replace('%MARKUP%\n', '\\usepackage{lineno}\n\\linenumbers\n\\usepackage[margin=1.6in]{geometry}\n'
                                          '\\renewcommand{\\baselinestretch}{1.9}\n')
    markup = markup.replace('\\begin{figure*}', '\\begin{figure}').replace('\\end{figure*}', '\\end{figure}')
    markup = markup.replace('\\begin{table*}', '\\begin{table}').replace('\\end{table*}', '\\end{table}')
    if markup_too:
        open(os.path.join(HERE, 'main_markup.tex'), 'w').write(markup)
    if sup_tex:
        open(os.path.join(HERE, 'supplement.tex'), 'w').write(sup_tex)
    for _ in range(2):
        latex('main', HERE)
        if sup_tex:
            latex('supplement', HERE)
    latex('main', HERE)
    if markup_too:
        for _ in range(2):
            latex('main_markup', HERE)
    report('main', HERE)
    if sup_tex:
        report('supplement', HERE)
    if markup_too:
        report('main_markup', HERE)


if __name__ == '__main__':
    main()
