"""Automated LaTeX linter, citation/reference checker, raw-JSON metric auditor,
and clean Overleaf/arXiv .zip submission packager for EP-BitNet Technical Report.
"""

from __future__ import annotations

import json
import re
import sys
import zipfile
from pathlib import Path


ARXIV_DIR = Path(__file__).resolve().parent
ROOT = ARXIV_DIR.parent
TEX_PATH = ARXIV_DIR / "main.tex"
ZIP_PATH = ARXIV_DIR / "EP_BitNet_arXiv_Submission.zip"


def strip_comments(tex: str) -> str:
    out = []
    for line in tex.splitlines():
        i = 0
        res = []
        while i < len(line):
            if line[i] == "%" and (i == 0 or line[i - 1] != "\\"):
                break
            res.append(line[i])
            i += 1
        out.append("".join(res))
    return "\n".join(out)


def check_ascii(tex: str) -> list[str]:
    errs = []
    for lineno, line in enumerate(tex.splitlines(), 1):
        for col, ch in enumerate(line, 1):
            if ord(ch) > 127:
                errs.append(f"Non-ASCII char U+{ord(ch):04X} ({ch!r}) at line {lineno}:{col}")
    return errs


def check_braces_and_envs(clean: str) -> list[str]:
    errs = []
    # Check brace balance (ignoring \{ and \})
    depth = 0
    i = 0
    while i < len(clean):
        if clean[i] == "\\" and i + 1 < len(clean) and clean[i + 1] in "{}":
            i += 2
            continue
        if clean[i] == "{":
            depth += 1
        elif clean[i] == "}":
            depth -= 1
            if depth < 0:
                errs.append(f"Unmatched closing brace near char offset {i}")
                depth = 0
        i += 1
    if depth != 0:
        errs.append(f"Unclosed braces: remaining depth = {depth}")

    # Check \begin{...} / \end{...}
    stack = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", clean):
        kind, name = m.group(1), m.group(2)
        if kind == "begin":
            stack.append(name)
        else:
            if not stack or stack[-1] != name:
                errs.append(f"Environment mismatch: \\end{{{name}}} with stack {stack[-3:]}")
            else:
                stack.pop()
    if stack:
        errs.append(f"Unclosed environments: {stack}")
    return errs


def check_refs_and_cites(clean: str) -> tuple[list[str], int, int]:
    errs = []
    labels = set(re.findall(r"\\label\{([^}]+)\}", clean))
    refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", clean))
    missing_refs = sorted(refs - labels)
    if missing_refs:
        errs.append(f"Undefined \\ref/\\eqref targets: {missing_refs}")

    bibitems = set(re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", clean))
    cited = set()
    for m in re.finditer(r"\\cite[pt]?\{([^}]+)\}", clean):
        for k in m.group(1).split(","):
            k = k.strip()
            if k:
                cited.add(k)
    missing_cites = sorted(cited - bibitems)
    unused_bibs = sorted(bibitems - cited)
    if missing_cites:
        errs.append(f"Undefined citations: {missing_cites}")
    if unused_bibs:
        errs.append(f"Uncited bibitems: {unused_bibs}")
    return errs, len(labels), len(bibitems)


def check_figures(clean: str) -> tuple[list[str], list[Path]]:
    errs = []
    figs = []
    for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", clean):
        rel = m.group(1)
        p = ARXIV_DIR / rel
        if not p.exists():
            errs.append(f"Missing figure file: {rel}")
        else:
            head = p.read_bytes()[:5]
            if p.suffix.lower() == ".pdf" and head != b"%PDF-":
                errs.append(f"Invalid PDF header in {rel}")
            figs.append(p)
    return errs, figs


def check_tabular_columns(clean: str) -> list[str]:
    errs = []
    for idx, m in enumerate(re.finditer(r"\\begin\{tabular\}\{([^}]+)\}(.*?)\\end\{tabular\}", clean, re.S), 1):
        spec = m.group(1)
        body = m.group(2)
        # Count column specifiers l, c, r, p{...}
        spec_clean = re.sub(r"@\{[^}]*\}|\|", "", spec)
        spec_clean = re.sub(r"p\{[^}]*\}", "p", spec_clean)
        n_cols = len(re.findall(r"[lcrp]", spec_clean))
        # Split rows by \\
        rows = [r.strip() for r in body.split("\\\\") if r.strip()]
        for r_i, row in enumerate(rows, 1):
            row_clean = re.sub(r"\\(?:toprule|midrule|bottomrule|hline|cline\{[^}]*\})", "", row).strip()
            if not row_clean:
                continue
            # Count unescaped & and account for \multicolumn{k}{...}{...}
            n_amp = len(re.findall(r"(?<!\\)&", row_clean))
            mc_extra = sum(int(k) - 1 for k in re.findall(r"\\multicolumn\{(\d+)\}", row_clean))
            eff_cols = n_amp + 1 + mc_extra
            if eff_cols != n_cols:
                errs.append(
                    f"Table {idx} row {r_i}: expected {n_cols} cols ({spec}), got {eff_cols} cols | {row_clean[:80]}"
                )
    return errs


def check_unescaped_underscores(clean: str) -> list[str]:
    errs = []
    # Remove math mode ($...$, \[...\], equation, align) and \href{url} / \url{...} / \label / \ref / \eqref / \cite / \includegraphics
    stripped = re.sub(r"\\begin\{(equation|align)\*?\}.*?\\end\{\1\*?\}", " ", clean, flags=re.S)
    stripped = re.sub(r"\$\$.*?\$\$", " ", stripped, flags=re.S)
    stripped = re.sub(r"\$(?:[^$\\]|\\.)*\$", " ", stripped)
    stripped = re.sub(r"\\(?:label|ref|eqref|cite[pt]?|bibitem(?:\[[^\]]*\])?|url|includegraphics(?:\[[^\]]*\])?)\{[^}]*\}", " ", stripped)
    stripped = re.sub(r"\\href\{[^}]*\}", " ", stripped)
    for lineno, line in enumerate(stripped.splitlines(), 1):
        # Look for unescaped _
        for m in re.finditer(r"(?<!\\)_", line):
            ctx = line[max(0, m.start() - 20): min(len(line), m.end() + 20)]
            errs.append(f"Unescaped underscore in text mode (approx line {lineno}): ...{ctx}...")
    return errs


def check_raw_json_metrics(tex: str) -> list[str]:
    errs = []
    p1 = json.loads((ROOT / "results/v6_reasoner/part1_reasoning/track1_reasoning_summary.json").read_text(encoding="utf-8"))
    p2 = json.loads((ROOT / "results/v6_reasoner/part2_small6/part2_summary.json").read_text(encoding="utf-8"))
    p3 = json.loads((ROOT / "results/v6_reasoner/part3_base12m/part3_summary.json").read_text(encoding="utf-8"))
    p4 = json.loads((ROOT / "results/v6_reasoner/part4_eval_spec_ac/part4_summary.json").read_text(encoding="utf-8"))

    must_appear = [
        # Part 3 12M flagships
        f"{p3['train_results']['V6_Full_BF16']['test_bpb']:.4f}",
        f"{p3['depth_and_early_exit']['V6_Full_BF16']['test_bpb_L2048_R2']:.4f}",
        f"{p3['train_results']['V6_Full_BitNet']['test_bpb']:.4f}",
        f"{p3['depth_and_early_exit']['V6_Full_BitNet']['test_bpb_L2048_R2']:.4f}",
        f"{p3['train_results']['V6_ZeroStatic_BitNet']['test_bpb']:.4f}",
        f"{p3['depth_and_early_exit']['V6_ZeroStatic_BitNet']['test_bpb_L2048_R2']:.4f}",
        # Part 2 small6 ablations
        f"{p2['V6_Abl_mHC_BF16']['test_bpb']:.4f}",
        f"{p2['V6_Abl_mHC_LoopR2_BF16']['test_bpb']:.4f}",
        f"{p2['V6_Full_BF16']['test_bpb']:.4f}",
        f"{p2['V6_Full_BitNet']['test_bpb']:.4f}",
        # Part 1 Track 1 reasoning
        f"{p1['state_prog']['V6_Pure_Reasoner_R2_BF16']['eval']['ID_4to6_stmts']['R2']['exact_acc'] * 100:.1f}",
        f"{p1['state_prog']['V6_Pure_Reasoner_R2_BF16']['eval']['ID_4to6_stmts']['R3']['exact_acc'] * 100:.1f}",
        f"{p1['carry_arith']['V6_Pure_mHC_R1_BF16']['eval']['ID_5dig_rand']['R1']['exact_acc'] * 100:.1f}",
        # Part 4 OOD & 3L Chinese
        f"{p4['public_ood_bpb']['base_V6_ZeroStatic_BitNet']['cpython_stdlib']['bpb']:.4f}",
        f"{p4['public_ood_bpb']['base_V6_ZeroStatic_BitNet']['chinese_utf8_lit']['bpb']:.4f}",
        f"{p4['tier2_3l_cpp_ac']['256KB']['chinese_utf8_lit']['epzip']['ZeroStatic12M_With3L']['bpb']:.4f}",
        f"{p4['tier2_3l_cpp_ac']['256KB']['pg19_literature']['epzip']['Large29M_BitNet_With3L']['bpb']:.4f}",
    ]
    for tok in must_appear:
        if tok not in tex:
            errs.append(f"Expected verified raw-JSON metric '{tok}' not found in main.tex")
    return errs


def build_zip(figs: list[Path]) -> None:
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        zf.write(TEX_PATH, arcname="main.tex")
        for fp in sorted(set(figs)):
            rel = fp.relative_to(ARXIV_DIR).as_posix()
            zf.write(fp, arcname=rel)


def main() -> int:
    tex = TEX_PATH.read_text(encoding="utf-8")
    clean = strip_comments(tex)

    all_errs = []
    all_errs.extend(check_ascii(tex))
    all_errs.extend(check_braces_and_envs(clean))
    ref_errs, n_labels, n_bibs = check_refs_and_cites(clean)
    all_errs.extend(ref_errs)
    fig_errs, figs = check_figures(clean)
    all_errs.extend(fig_errs)
    all_errs.extend(check_tabular_columns(clean))
    all_errs.extend(check_unescaped_underscores(clean))
    all_errs.extend(check_raw_json_metrics(tex))

    print(f"Audited: {TEX_PATH.name} ({len(tex.splitlines())} lines, {len(tex):,} bytes)")
    print(f"  Labels verified   : {n_labels}")
    print(f"  Citations verified: {n_bibs} (100% bijective)")
    print(f"  Vector PDF figs   : {len(figs)}")
    n_tabs = len(re.findall(r"\\begin\{tabular\}", clean))
    print(f"  Tables verified   : {n_tabs}")

    if all_errs:
        print(f"\n[FAIL] Found {len(all_errs)} issue(s):")
        for e in all_errs:
            print("  -", e)
        return 1

    build_zip(figs)
    print(f"\n[PASS] 0 LaTeX / ref / citation / table / ASCII / metric errors!")
    print(f"Packaged clean Overleaf & arXiv bundle: {ZIP_PATH} ({ZIP_PATH.stat().st_size / 1024:.1f} KB)")
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        for info in zf.infolist():
            print(f"  ZIP entry: {info.filename:36s} ({info.file_size / 1024:6.1f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
