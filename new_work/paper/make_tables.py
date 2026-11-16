"""Paper 2 manuscript tables and number macros, written from the stored run outputs only.

Reads three records, each checked against its sha256 before use:
  ../analysis/findings.yaml             frozen real run of 2026-11-10 (tag prereg-p2-v1 plus deviation 1)
  ../analysis/findings_deviation2.yaml  robustness 11 only (deviation 2, the May 2024 end point)
  ../analysis/findings_deviation3.yaml  the whole analysis with the corrected title matcher (deviation 3)
and writes tables/macros.tex and tables/*.tex. No estimation and no new number: every value is a stored
estimate, or arithmetic on one stated where it is used (percent = 100(e^b - 1) of a stored estimate or
interval end; the magnitudes are the stored section-11 values). Numbers that are not in the three
records (rater validation, lineage, determinism, author subsample) are quoted in the .tex files from
../analysis/RESULTS.md and ../analysis/rater/, which report them.

Usage (from this directory): python make_tables.py
"""
from __future__ import annotations

import hashlib
import math
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
AN = HERE.parent / "analysis"
OUT = HERE / "tables"
RECORDS = {
    "F": ("findings.yaml", "2d3c56240d2d0df66a2f8d5802c355d25549b5c397becb0a4776e90f0bf8b7a8"),
    "T": ("findings_deviation2.yaml", "ae53243bd1805b6c8f1f987cf75dcd44d57fe8e0a0a3e92436f091abf8e2aff6"),
    "D": ("findings_deviation3.yaml", "ed669b71c6a4c35c972573c833ef58783a6abaca6b68657050f1f1a29618555e"),
}


def load(name: str, sha: str) -> dict:
    raw = (AN / name).read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != sha:
        raise SystemExit(f"{name} sha256 {got} differs from the stored record {sha}")
    return yaml.safe_load(raw)


def f(x: float, d: int = 3, plus: bool = False) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    s = str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))
    if s.startswith("-"):
        if float(s) == 0:
            s = s[1:]
        else:
            return "$-$" + s[1:]
    return ("$+$" + s) if plus and float(s) != 0 else s


def pval(p: float) -> str:
    if p < 1e-3:
        e = int(math.floor(math.log10(p)))
        m = p / 10**e
        return f"\\ensuremath{{{m:.1f}\\times10^{{{e}}}}}"
    # half-up on the decimal text, as RESULTS.md rounds (0.1765 -> 0.177)
    return str(Decimal(repr(p)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def ci(pair, d: int = 3) -> str:
    return f"[{f(pair[0], d, True)}, {f(pair[1], d, True)}]"


def pct(b: float) -> str:
    return f(100 * (math.exp(b) - 1), 1, True)


def pctci(pair) -> str:
    return f"{pct(pair[0])} to {pct(pair[1])}"


def share(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}"


def num(x: float) -> str:
    s = f"{abs(x):,.0f}"
    return ("$-$" + s) if x < 0 and round(x) != 0 else s


def write(name: str, body: str) -> None:
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text("% Written by make_tables.py from ../analysis/findings*.yaml; do not edit.\n" + body)


def h4cell(rec: dict, key: str) -> dict:
    return rec["software"][key]


def main() -> None:
    F, T, D = (load(*RECORDS[k]) for k in ("F", "T", "D"))
    M: dict[str, str] = {}

    # ---- H1: new-title gradient -----------------------------------------------------------------
    for tag, r in (("F", F), ("D", D)):
        h1 = r["h1"]
        M[f"{tag}HoneB"] = f(h1["fepois"]["est"], 4, True)
        M[f"{tag}HonePct"] = pct(h1["fepois"]["est"])
        M[f"{tag}HoneNinety"] = ci(h1["fepois"]["ci90"], 4)
        M[f"{tag}HoneNinetyFive"] = ci(h1["fepois"]["ci95"], 4)
        M[f"{tag}HoneP"] = pval(h1["permutation"]["p"])
        M[f"{tag}HonePu"] = pval(h1["permutation"]["p_unstudentised"])
        M[f"{tag}HoneSE"] = f(h1["fepois"]["se"], 4)
        M[f"{tag}HoneCRp"] = pval(h1["fepois"]["p"])
        M[f"{tag}HoneHolm"] = pval(r["holm"][0])
        M[f"{tag}HoneMDE"] = f(h1["mde"], 3)
        M[f"{tag}HoneG"] = str(h1["binomial"]["G"])
        M[f"{tag}HoneZero"] = str(h1["binomial"]["n_zero"])
        M[f"{tag}HoneKa"] = f"{h1['K19']:,}"
        M[f"{tag}HoneKb"] = f"{h1['K24']:,}"
        M[f"{tag}HoneShareA"] = share(h1["K19"] / h1["N19"], 0)
        M[f"{tag}HoneShareB"] = share(h1["K24"] / h1["N24"], 0)
        pre = h1["pretrend"]
        M[f"{tag}PreB"] = f(pre["est"], 4, True)
        M[f"{tag}PreSE"] = f(pre["se"], 4)
        M[f"{tag}PreP"] = pval(pre["p"])
        rr = h1["rr"]
        M[f"{tag}RRhalf"] = ci(rr["0.5"])
        M[f"{tag}RRone"] = ci(rr["1.0"])
        M[f"{tag}RRtwo"] = ci(rr["2.0"])
        for t in ("T2", "T3"):
            M[f"{tag}Terc{t[1] == '2' and 'Two' or 'Three'}"] = f"{f(h1['terciles'][t]['est'], 3, True)} {ci(h1['terciles'][t]['ci90'])}"
        nu = r["nu"]
        for y, w in (("2019", "A"), ("2024", "B")):
            M[f"{tag}Nu{w}"] = f"{nu[y]['nu']:.1f}"
            M[f"{tag}Nu{w}CI"] = f"[{nu[y]['ci95'][0]:.1f}, {nu[y]['ci95'][1]:.1f}]"
    M["HoneN"] = f"{F['h1']['N19']:,}"
    M["HoneNb"] = f"{F['h1']['N24']:,}"
    M["HoneUnits"] = str(F["h1"]["units"])

    # ---- H2: theta --------------------------------------------------------------------------------
    h2 = F["h2"]["primary"]
    assert h2["est"] == D["h2"]["primary"]["est"]
    M.update(
        HtwoB=f(h2["est"], 4, True), HtwoNinety=ci(h2["ci90"], 4), HtwoNinetyFive=ci(h2["ci95"], 4),
        HtwoP=pval(h2["p"]), HtwoHolm=pval(F["holm"][1]), HtwoSE=f(h2["se"], 4), HtwoCRone=f(h2["se_cr1"], 4),
        HtwoJK=f(h2["se_jk"], 4), HtwoMDE=f(h2["mde"], 3), HtwoN=str(h2["N"]), HtwoG=str(h2["G"]),
        HtwoNew=str(h2["N"] // 3), HtwoComp=str(2 * (h2["N"] // 3)),
        HtwoPctile=f"{F['magnitudes']['h2']['shelter_percentile']:.1f}",
    )
    cal = F["calibrated"]["primary"]["h2_primary"]
    M.update(CalB=f(cal["est"], 4, True), CalNinety=ci(cal["ci90"], 4), CalNinetyFive=ci(cal["ci95"], 4),
             CalP=pval(cal["p"]), CalPctile=f"{F['calibrated']['section11']['shelter_percentile']:.1f}",
             CalOcc=str(F["calibrated"]["maps"]["primary"]["validation_occupations"]))
    ni = F["noninc_statements"]["Occupational Expert"]
    M.update(NonincB=f(ni["share"], 3), NonincCI=ci(ni["ci95"]).replace("$+$", ""), NonincN=str(ni["n"]),
             NonincCal=f(F["calibrated"]["noninc_statements"]["Occupational Expert"]["share"], 3))

    # ---- H3: software new titles ------------------------------------------------------------------
    for tag, r in (("F", F), ("D", D)):
        h3 = r["h3"]
        b = h3["fit"]["S"]["est"]
        M[f"{tag}HthreeB"] = f(b, 3, True)
        M[f"{tag}HthreePct"] = pct(b)
        M[f"{tag}HthreeNinety"] = ci(h3["ci90"])
        M[f"{tag}HthreePctNinety"] = pctci(h3["ci90"])
        M[f"{tag}HthreeNinetyFive"] = ci(h3["ci95"])
        M[f"{tag}HthreeP"] = pval(h3["ri_p"])
        M[f"{tag}HthreeSets"] = f"{h3['n_placebo']:,}"
        r9 = r["r9_h3_no_exposure"]
        M[f"{tag}RnineB"] = f(r9["est"], 3, True)
        M[f"{tag}RnineP"] = pval(r9["ri_p"])
        for g, nm in (("DS", "Ds"), ("RS", "Rs")):
            M[f"{tag}Hthree{nm}"] = f"{f(h3['fit'][g]['est'], 3, True)} {ci(h3['fit'][g]['ci90'])}"

    # ---- H4: software jobs and wages --------------------------------------------------------------
    def h4row(rec_f, rec_d, name):
        out = []
        for k in ("H4a", "H4b"):
            a = rec_f["software"][k]
            dd = rec_d["software"][k] if rec_d is not None else None
            out += [f(a["est"], 3, True), ci(a["ci90"]), pval(a["p"]), pval(dd["p"]) if dd else "---"]
        return f"{name} & " + " & ".join(out) + r" \\" + "\n"

    h4F, h4D = F["h4"], D["h4"]
    for tag, h4 in (("F", h4F), ("D", h4D)):
        for k, nm in (("H4a", "a"), ("H4b", "b")):
            c = h4["main"]["software"][k]
            M[f"{tag}Hfour{nm}B"] = f(c["est"], 3, True)
            M[f"{tag}Hfour{nm}Pct"] = pct(c["est"])
            M[f"{tag}Hfour{nm}Ninety"] = ci(c["ci90"])
            M[f"{tag}Hfour{nm}NinetyFive"] = ci(c["ci95"])
            M[f"{tag}Hfour{nm}P"] = pval(c["p"])
            M[f"{tag}Hfour{nm}SE"] = f(c["se_hc1"], 3)
        M[f"{tag}HfouraBH"] = pval(h4["bh"][0])
        M[f"{tag}HfourbBH"] = pval(h4["bh"][1])
    M["HfourUnitsEmp"] = str(h4F["main"]["n_units"]["emp"])
    M["HfourUnitsWage"] = str(h4F["main"]["n_units"]["wage"])
    M["HfourDonors"] = str(h4F["main"]["software"]["H4a"]["triples"]["n_donors"])
    for g, nm in (("data_scientists", "Ds"), ("research_scientists", "Rs")):
        c = h4F["main"][g]
        M[f"Hfour{nm}"] = (f"jobs {f(c['H4a']['est'], 3, True)} (se {f(c['H4a']['se_hc1'], 3)}), "
                           f"pay {f(c['H4b']['est'], 3, True)} (se {f(c['H4b']['se_hc1'], 3)})")
    rows = h4row(h4F["main"], h4D["main"], "Main specification")
    rows += h4row(h4F["r9_no_exposure"], h4D["r9_no_exposure"], "Without the exposure term")
    rows += h4row(h4F["r10_tech_share"], h4D["r10_tech_share"], "Tech-industry share as a control")
    rows += h4row(T["r11_may2024"], D["h4"]["r11_may2024"], r"May 2024 end point (deviation 2)\textsuperscript{a}")
    rows += h4row(h4F["r_narrow_software_unit"], h4D["r_narrow_software_unit"], "Narrow software-only unit")
    rows += h4row(h4F["placebo_date"], h4D["placebo_date"], r"Placebo date 2013$\to$2019")
    write("h4.tex", rows)
    r11 = T["r11_may2024"]["software"]
    M.update(RelevenA=f(r11["H4a"]["est"], 3, True), RelevenANinety=ci(r11["H4a"]["ci90"]),
             RelevenAP=pval(r11["H4a"]["p"]), RelevenB=f(r11["H4b"]["est"], 3, True))

    # ---- headline table -----------------------------------------------------------------------------
    def hrow(name, run, est, c90, c95, p, adj, delta, mde, label):
        return f"{name} & {run} & {est} & {c90} & {c95} & {p} & {adj} & {delta} & {mde} & {label} \\\\\n"

    nd = r"\lab{no difference of practical size}\textsuperscript{b}"
    C, R = "corrected", "frozen (record)"
    body = hrow(r"Unmatched-response gradient, per sd", C, M["DHoneB"], M["DHoneNinety"], M["DHoneNinetyFive"], M["DHoneP"],
                M["DHoneHolm"], "0.223", M["DHoneMDE"], nd)
    body += hrow("", R, M["FHoneB"], M["FHoneNinety"], M["FHoneNinetyFive"], M["FHoneP"], M["FHoneHolm"], "0.223",
                 M["FHoneMDE"], nd)
    body += r"\addlinespace" + "\n"
    body += hrow(r"New minus existing tasks, $\theta$", "both", M["HtwoB"], M["HtwoNinety"], M["HtwoNinetyFive"],
                 M["HtwoP"], M["HtwoHolm"], "0.10", M["HtwoMDE"], r"\lab{inconclusive}")
    body += r"\midrule" + "\n"
    body += hrow(r"Software unmatched responses", C, M["DHthreeB"], M["DHthreeNinety"], M["DHthreeNinetyFive"], M["DHthreeP"], "---",
                 "0.223", "n.c.", r"\lab{descriptive}")
    body += hrow("", R, M["FHthreeB"], M["FHthreeNinety"], M["FHthreeNinetyFive"], M["FHthreeP"], "---", "0.223", "n.c.",
                 r"\lab{descriptive}")
    body += r"\addlinespace" + "\n"
    for k, nm, dl, lab in (("a", "Broad software-linked group: jobs", "0.05", "inconclusive"),
                           ("b", "Broad software-linked group: real pay", "0.03", "inconclusive")):
        body += hrow(nm, C, M[f"DHfour{k}B"], M[f"DHfour{k}Ninety"], M[f"DHfour{k}NinetyFive"], M[f"DHfour{k}P"],
                     M[f"DHfour{k}BH"], dl, "n.c.", rf"\lab{{{lab}}}")
        body += hrow("", R, M[f"FHfour{k}B"], M[f"FHfour{k}Ninety"], M[f"FHfour{k}NinetyFive"], M[f"FHfour{k}P"],
                     M[f"FHfour{k}BH"], dl, "n.c.", rf"\lab{{{lab}}}")
    # v9: the main table shows a descriptive reading; the registered labels, p values and MDEs are in Table S-full
    srow = lambda name, run, est, c90, c95, delta, reading: f"{name} & {run} & {est} & {c90} & {c95} & {delta} & {reading} \\\\\n"
    slim = srow(r"Unmatched-response gradient, per sd", "corrected", M["DHoneB"], M["DHoneNinety"], M["DHoneNinetyFive"],
                "0.223", r"Small change in an unvalidated proxy; pre-trend present")
    slim += srow("", "frozen (record)", M["FHoneB"], M["FHoneNinety"], M["FHoneNinetyFive"], "0.223", "As above, defective matcher")
    slim += srow(r"New minus comparator tasks, $\theta$", "both", M["HtwoB"], M["HtwoNinety"], M["HtwoNinetyFive"],
                 "0.10", r"Neither a difference nor equivalence shown; rating errors unvalidated")
    write("hyp_slim.tex", slim)
    assert F["labels"] == D["labels"] == {"H1": "no difference of practical size", "H2": "inconclusive"}
    write("hypotheses.tex", body)

    # ---- H1 robustness, measures and placebos (both runs) ---------------------------------------
    def rob(name, a, b, d=3, pkey="p"):
        def one(x):
            p = x["permutation"]["p"] if pkey == "perm" else x["p"]
            c = x.get("ci90")
            return f"{f(x['est'], d, True)} & {ci(c, d) if c else '---'} & {pval(p)}"
        return f"{name} & {one(b)} & {one(a)} \\\\\n"   # v2: corrected matcher first

    body = rob(r"Main specification (permutation $p$; CR1 interval)", F["h1"]["fepois"] | {"permutation": F["h1"]["permutation"]},
               D["h1"]["fepois"] | {"permutation": D["h1"]["permutation"]}, 4, "perm")
    body += rob("Fuzzy matching (score $\\geq 90$; CR1)", F["h1_fuzzy"], D["h1_fuzzy"])
    body += rob("One index (2016) for both samples (CR1)", F["h1_one_index"], D["h1_one_index"])
    body += rob("Matching within the occupation code (CR1)", F["h1_within_code"], D["h1_within_code"])
    body += rob("Drop COVID-keyword titles (CR1)", F["h1_no_covid"], D["h1_no_covid"], 4)
    body += rob(r"Adaptation of \citet{autor2026newwork}\textsuperscript{e} (CR1)", F["h1_acss"], D["h1_acss"])
    a14, d14 = F["additions_2022"], D["additions_2022"]
    body += (r"2022-index additions, cross-section (95\% HC1 interval) & "
             f"{f(d14['est'], 3, True)} & {ci(d14['ci95'])} & {pval(d14['p'])} & "
             f"{f(a14['est'], 3, True)} & {ci(a14['ci95'])} & {pval(a14['p'])} \\\\\n")
    body += r"\addlinespace\multicolumn{7}{@{}l}{\emph{Other exposure measures (studentised permutation $p$)}}\\" + "\n"
    names = {"eloundou_gpt4_beta": "GPT-4-rated $\\beta$ \\citep{eloundou2024}",
             "elotask_pre2022_human_beta": "Human $\\beta$, pre-2022 tasks only",
             "aioe": "AIOE \\citep{felten2021}", "sml": "SML \\citep{brynjolfsson2018sml}",
             "webb_ai": "Webb AI \\citep{webb2020}"}
    for k, nm in names.items():
        body += rob(nm, F["r12_measures"][k], D["r12_measures"][k], 3, "perm")
    bhF = sorted({round(v, 3) for v in F["bh_measures"].values()})
    bhD = sorted({round(v, 3) for v in D["bh_measures"].values()})
    M["BHmeasF"] = "--".join(f"{x:.2f}" for x in (bhF[0], bhF[-1])) if len(bhF) > 1 else f"{bhF[0]:.2f}"
    M["BHmeasD"] = "--".join(f"{x:.2f}" for x in (bhD[0], bhD[-1]))
    body += r"\addlinespace\multicolumn{7}{@{}l}{\emph{Placebo treatments (studentised permutation $p$)}}\\" + "\n"
    pn = {"webb_robot": "Webb robots \\citep{webb2020}", "webb_software": "Webb software \\citep{webb2020}",
          "ad_rti": "Routine task intensity \\citep{autordorn2013}", "aioe": "AIOE (pre-generative) \\citep{felten2021}"}
    for k, nm in pn.items():
        body += rob(nm, F["placebo_treatments"][k], D["placebo_treatments"][k], 3, "perm")
    write("h1_robustness.tex", body)
    # v6: split into outcome definitions and exposure measures; AIOE shown once in the main measures table
    lines = [l for l in body.splitlines(True)]
    cut = next(i for i, l in enumerate(lines) if "Other exposure measures" in l)
    write("h1_defs.tex", "".join(lines[:cut]))
    meas = [l for l in lines[cut:] if not l.startswith("AIOE (pre-generative)")]
    meas = [l.replace(r"\\addlinespace\\multicolumn{7}{@{}l}{\\emph{Other exposure measures (studentised permutation $p$)}}\\\\", "") for l in meas]
    write("h1_measures.tex", "".join(meas))
    M["RthirteenF"] = f(F["h1_acss"]["est"], 3, True)
    M["RthirteenD"] = f(D["h1_acss"]["est"], 3, True)
    M["RfourteenF"] = f(a14["est"], 3, True)
    M["RfourteenFCI"] = ci(a14["ci95"])
    M["RfourteenD"] = f(d14["est"], 3, True)
    M["RfourteenN"] = str(a14["n"])

    # ---- H2 robustness (identical in both runs) -------------------------------------------------
    def trow(name, x, n=True, lab=""):
        c90 = x.get("ci90")
        return (f"{name} & {f(x['est'], 3, True)} & {ci(c90) if c90 else '---'} & {ci(x['ci95'])} & {pval(x['p'])} & "
                f"{x['N']} & {x['G']} \\\\\n")

    for k in ("r6_emerging_tasks", "r7_core", "r8_second_model", "r8_human_comparators"):
        assert F[k]["est"] == D[k]["est"]
    body = trow(r"Primary: incumbent-sourced new tasks (raw labels)", h2)
    body += trow(r"Level-calibrated labels (sensitivity)", cal)
    body += trow(r"O*NET Emerging Tasks ``New''", F["r6_emerging_tasks"])
    body += trow(r"Core tasks only", F["r7_core"])
    body += trow(r"Core tasks only, calibrated", F["calibrated"]["primary"]["r7_core"])
    body += trow(r"Second rater (gpt-oss-120b)", F["r8_second_model"])
    body += trow(r"Second rater, calibrated", F["calibrated"]["check"]["r8_second_model"])
    body += trow(r"Comparators scored with human labels\textsuperscript{e}", F["r8_human_comparators"])
    body += trow(r"Comparators with human labels, calibrated", F["calibrated"]["primary"]["r8_human_comparators"])
    write("h2_robustness.tex", body)
    M["RsevenB"] = f(F["r7_core"]["est"], 3, True)
    M["RsevenNinety"] = ci(F["r7_core"]["ci90"])
    M["RsixB"] = f(F["r6_emerging_tasks"]["est"], 3, True)
    M["ReightB"] = f(F["r8_second_model"]["est"], 3, True)
    M["ReightHumB"] = f(F["r8_human_comparators"]["est"], 3, True)

    # ---- magnitudes ---------------------------------------------------------------------------------
    mF, mD = F["magnitudes"], D["magnitudes"]
    M["MagJobs"] = num(mF["h4"]["jobs"])
    M["MagJobsCI"] = f"{num(mF['h4']['jobs_ci95'][0])} to {num(mF['h4']['jobs_ci95'][1])}"
    M["MagBill"] = f"{mF['h4']['wage_bill'] / 1e9:.1f}"
    M["MagBillCI"] = f"{f(mF['h4']['wage_bill_ci95_corners'][0] / 1e9, 1)} to {f(mF['h4']['wage_bill_ci95_corners'][1] / 1e9, 1)}"
    M["MagEmpNineteen"] = f"{mF['h4']['levels']['emp19'] / 1e6:.2f}"
    M["MagWage"] = f"{mF['h4']['levels']['wage19']:,.0f}"
    M["MagWorkerUnits"] = num(mF["h4"]["worker_units_may2021_wages"])
    M["MagHthreeF"] = num(mF["h3"]["jobs"])
    M["MagHthreeFCI"] = f"{num(mF['h3']['jobs_ci95'][0])} to {num(mF['h3']['jobs_ci95'][1])}"
    M["MagHthreeD"] = num(mD["h3"]["jobs"])
    M["MagHthreeDCI"] = f"{num(mD['h3']['jobs_ci95'][0])} to {num(mD['h3']['jobs_ci95'][1])}"
    M["MagSwEmp"] = f"{mF['h3']['software_emp_may2025'] / 1e6:.3f}"
    M["MagShareF"] = f"{mF['h3']['new_title_share_2024']:.3f}"
    M["MagShareD"] = f"{mD['h3']['new_title_share_2024']:.3f}"
    for tag, m in (("F", mF), ("D", mD)):
        t = m["h1_j1_by_tercile"]
        t = {int(k): v for k, v in t.items()}
        M[f"{tag}MagTerc"] = " / ".join(num(t[k]["jobs"]) for k in (1, 2, 3))
        M[f"{tag}MagTercBill"] = f"{t[1]['wage_bill'] / 1e9:+.1f} / {t[3]['wage_bill'] / 1e9:+.1f}".replace("-", "$-$").replace("+", "$+$")
        M[f"{tag}MagWB"] = f"{m['h2']['new_title_wage_bill_above_median_E'] / 1e12:.2f} / {m['h2']['new_title_wage_bill_below_median_E'] / 1e12:.2f}"

    # ---- secondary ----------------------------------------------------------------------------------
    s1 = F["s1"]
    M.update(SoneB=f(s1["panel"]["est"], 4, True), SoneCI=ci(s1["panel"]["ci95"], 4), SoneP=pval(s1["panel"]["p"]),
             SoneQ=pval(F["bh_s1_s3"]["S1"]), SoneOcc=str(s1["panel"]["n_occ"]), SoneUpd=f"{s1['n_updates']:,}",
             SonePre=f"{f(s1['cross_section']['pre']['est'], 4, True)} (se {f(s1['cross_section']['pre']['se'], 4)})",
             SonePost=f"{f(s1['cross_section']['post']['est'], 4, True)} (se {f(s1['cross_section']['post']['se'], 4)})")
    s3 = F["s3"]
    M.update(SthreeB=f(s3["est"], 4, True), SthreeNinety=ci(s3["ci90"], 4), SthreeP=pval(s3["p"]),
             SthreeN=f"{s3['N']:,}", SthreeQ=pval(F["bh_s1_s3"]["S3"]), SthreeG=str(s3["G"]),
             SthreeCal=f(F["calibrated"]["primary"].get("s3", {}).get("est", float("nan")), 4, True))
    sh = {(x["year"], x["tercile"]): x for x in F["s2"]["shares"]}
    M.update(StwoTthreeA=f"{100 * sh[(2019, 'T3')]['share']:.2f}", StwoTthreeB=f"{100 * sh[(2024, 'T3')]['share']:.2f}",
             StwoSwA=f"{100 * sh[(2019, 'software')]['share']:.1f}", StwoSwB=f"{100 * sh[(2024, 'software')]['share']:.1f}",
             StwoSwN=str(sh[(2024, "software")]["n"]))
    s4 = F["s4"]
    s4rows = ""
    for k, nm in (("presence", "Physical presence"), ("institutions", "Institutions (licensing, liability, rules)"),
                  ("preferences", "Customers' preferences"), ("cost", "Cost (cheaper than AI)")):
        sh4 = {x["is_new"]: x for x in s4[k]["shares"]}
        dif = s4[k]["difference"]
        s4rows += (f"{nm} & {share(sh4[1]['share'])} & {share(sh4[0]['share'])} & "
                   f"{f(100 * dif['est'], 1, True)} & [{f(100 * dif['ci95'][0], 1, True)}, {f(100 * dif['ci95'][1], 1, True)}] \\\\\n")
        M[f"Sfour{k.capitalize()}"] = f"{share(sh4[1]['share'], 0)}\\% against {share(sh4[0]['share'], 0)}\\%"
    write("s4.tex", s4rows)
    s5 = F["s5"]
    s5rows = ""
    for ser, nm in (("5415", "NAICS 5415"), ("54_excl_5415", "NAICS 54 excl.\\ 5415")):
        for v, vn in (("log_emp", "log employment"), ("log_real_wage", "log real weekly wage")):
            x = s5[ser][v]
            pick = x["pretest"]["branch"]
            cells = []
            for br in ("ts", "rw"):
                y = x[br]
                q = s5["bh"][br].get(f"5415:{v}") if ser == "5415" else None
                cells += [f(y["est"], 3, True), ci(y["ci90"]), pval(q["q"]) if q else "---"]
            s5rows += f"{nm}, {vn} & " + " & ".join(cells) + f" & {'trend' if pick == 'ts' else 'random walk'} \\\\\n"
    write("s5.tex", s5rows)
    e5 = s5["5415"]["log_emp"]
    w5 = s5["5415"]["log_real_wage"]
    M.update(SfiveRW=f(e5["rw"]["est"], 3, True), SfiveRWCI=ci(e5["rw"]["ci90"]), SfiveRWQ=pval(s5["bh"]["rw"]["5415:log_emp"]["q"]),
             SfiveTS=f(e5["ts"]["est"], 3, True), SfiveTSCI=ci(e5["ts"]["ci90"]),
             SfiveWTS=f(w5["ts"]["est"], 3, True), SfiveWTSCI=ci(w5["ts"]["ci90"]), SfiveWTSQ=pval(s5["bh"]["ts"]["5415:log_real_wage"]["q"]),
             SfiveWRW=f(w5["rw"]["est"], 3, True))

    # heterogeneity, both runs
    names = {"wage_T1": "Lowest wage tercile", "wage_T2": "Middle wage tercile", "wage_T3": "Highest wage tercile",
             "majority_degree": "Majority with a degree", "not_majority_degree": "Majority without a degree"}
    het = ""
    hD = {x["group"]: x for x in D["heterogeneity"]["table"]}
    for x in F["heterogeneity"]["table"]:
        y = hD[x["group"]]
        het += (f"{names[x['group']]} & {f(x['est'], 3, True)} & {ci(x['ci90'])} & {pval(x['q_family'])} & "
                f"{f(y['est'], 3, True)} & {ci(y['ci90'])} & {pval(y['q_family'])} \\\\\n")
    write("heterogeneity.tex", het)

    # S7 composition (same in both runs)
    s7 = F["s7"]
    s7rows = ""
    for grp, gn in (("software", "Software group"), ("top_tercile", "Top exposure tercile")):
        g = s7[grp]
        s7rows += (f"\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{gn}}}: {g['employment_2019']['total'] / 1e6:.2f}M (2019) to "
                   f"{g['employment_2024']['total'] / 1e6:.2f}M (2024)}}\\\\\n")
        items = [("age", "22-29", "Ages 22--29"), ("age", "30-44", "Ages 30--44"), ("age", "45-64", "Ages 45--64"),
                 ("education", "bachelors", "Bachelor's degree"), ("education", "graduate", "Graduate degree"),
                 ("sex", "female", "Women"), ("race", "white_nh", "White, non-Hispanic"),
                 ("race", "asian_nh", "Asian, non-Hispanic"), ("race", "black_nh", "Black, non-Hispanic"),
                 ("race", "hispanic", "Hispanic")]
        for cat, key, nm in items:
            if key not in g[cat]:
                continue
            c = g[cat][key]
            s7rows += (f"\\quad {nm} & {share(c['2019']['share'])} & {share(c['2024']['share'])} & "
                       f"{f(100 * c['change']['change'], 1, True)} & [{f(100 * c['change']['ci95'][0], 1, True)}, "
                       f"{f(100 * c['change']['ci95'][1], 1, True)}] \\\\\n")
    write("s7.tex", s7rows)
    sw = s7["software"]
    M.update(SsevenA=f"{sw['employment_2019']['total'] / 1e6:.2f}", SsevenB=f"{sw['employment_2024']['total'] / 1e6:.2f}",
             SsevenYoungA=share(sw["age"]["22-29"]["2019"]["share"]), SsevenYoungB=share(sw["age"]["22-29"]["2024"]["share"]),
             SsevenWomenA=share(sw["sex"]["female"]["2019"]["share"]), SsevenWomenB=share(sw["sex"]["female"]["2024"]["share"]),
             SsevenWhiteA=share(sw["race"]["white_nh"]["2019"]["share"]), SsevenWhiteB=share(sw["race"]["white_nh"]["2024"]["share"]))

    for tag, r in (("F", F), ("D", D)):
        M[f"{tag}HonePctNinety"] = pctci(r["h1"]["fepois"]["ci90"])
    nar = F["h4"]["r_narrow_software_unit"]["software"]
    for k, nm in (("H4a", "A"), ("H4b", "B")):
        M[f"Narrow{nm}"] = f(nar[k]["est"], 3, True)
        M[f"Narrow{nm}Pct"] = pct(nar[k]["est"])
        M[f"Narrow{nm}Ninety"] = ci(nar[k]["ci90"])
        M[f"Narrow{nm}PctNinety"] = pctci(nar[k]["ci90"])
        M[f"Narrow{nm}P"] = pval(nar[k]["p"])
    M["FHfouraPctNinety"] = pctci(F["h4"]["main"]["software"]["H4a"]["ci90"])
    M["FHfourbPctNinety"] = pctci(F["h4"]["main"]["software"]["H4b"]["ci90"])
    postfreeze(M, F, D)
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(M.items())]
    write("macros.tex", "\n".join(lines) + "\n")
    print(f"wrote {len(M)} macros and the tables in {OUT}")


def tex(x: str) -> str:
    """Escape plain text (task statements, titles) for LaTeX."""
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
                 ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\^{}")):
        x = x.replace(a, b)
    return x


def _pc_title(t):
    """Title case with acronyms kept upper case (AI, LLM, NFT, COVID)."""
    up = {"ai": "AI", "llm": "LLM", "nft": "NFT", "covid": "COVID"}
    small = {"of"}
    return " ".join(up.get(w, w if w in small else w.capitalize()) for w in t.lower().split())


def postfreeze(M: dict, F: dict, D: dict) -> None:
    """v2 (2026-11-11): macros and tables from the post-freeze outputs in ../analysis/postfreeze/
    (each labelled post-freeze in the text; docs/decisions.md 2026-11-11 specifies them)."""
    import json
    PF = AN / "postfreeze"
    eq = json.loads((PF / "equivalence.json").read_text())
    for tag, k in (("frozen", "F"), ("deviation3", "D")):
        h1, h2 = eq[tag]["h1"], eq[tag]["h2"]
        M[f"{k}ToneP"] = pval(h1["p_tost"]) if h1["p_tost"] >= 1e-15 else "\\ensuremath{<10^{-15}}"
        M[f"{k}TonePow"] = f(h1["power_at_0"], 2)
    h2 = eq["deviation3"]["h2"]
    M.update(TtwoP=pval(h2["p_tost"]), TtwoPlo=pval(h2["p_lower"]), TtwoPhi=pval(h2["p_upper"]),
             TtwoPow=f(h2["power_at_0"], 3), TtwoHalf=f(h2["acceptance_halfwidth"], 4),
             TtwoHolm=pval(h2["p_tost_holm"]))
    rows = ""
    for r in eq["measurement_error"]["rows"]:
        rows += (f"{r['genuine_share']:.2f} & {f(r['false_gradient_change'], 2, True)} & {f(r['beta_g'], 3, True)} & "
                 f"[{f(r['beta_g_lo90'], 3, True)}, {f(r['beta_g_hi90'], 3, True)}] \\\\\n")
    write("measurement_error.tex", rows)
    # simulations (P2)
    sim = json.loads((PF / "tost_size_sim.json").read_text())
    rows, lab = "", {"A": "occupation-year noise", "B": "plus major-group $\\times$ year shocks", "C": "genuine share $s$, false-share change $\\gamma$"}
    for c in sim["cells"]:
        if c["set"] == "A":
            sc = f"A: $\\sigma_u={c['sigma_u']:.2f}$"
        elif c["set"] == "B":
            sc = f"B: $\\sigma_u=0.10$, $\\sigma_v={c['sigma_v']:.2f}$"
        else:
            sc = f"C: $s={c['share']:.2f}$, $\\gamma={c['gamma']:+.2f}$".replace("+", "{+}").replace("-", "{-}")
        b = "$+\\Delta$" if c["beta"] > 0 else "$-\\Delta$"
        rows += (f"{sc} & {b} & {100 * c['equiv_rate']:.1f} & {100 * c['mcse']:.1f} & {f(c['mean_est'], 3, True)} & "
                 f"{100 * c['capped_share']:.1f} \\\\\n")
    write("tost_sim.tex", rows)
    pt = {(c["set"], c["sigma_u"], c["sigma_v"], c["beta"]): c for c in json.loads((PF / "sim_pseudotrue.json").read_text())["cells"]}
    ab, cc = "", ""
    for c in sim["cells"]:
        b = "$+\\Delta$" if c["beta"] > 0 else "$-\\Delta$"
        if c["set"] in ("A", "B"):
            q = pt[(c["set"], c["sigma_u"], c["sigma_v"], c["beta"])]
            lab = f"A: $\\sigma_u={c['sigma_u']:.2f}$" if c["set"] == "A" else f"B: $\\sigma_u=0.10$, $\\sigma_v={c['sigma_v']:.2f}$"
            ab += (f"{lab} & {b} & {f(q['pseudo_true_capped'], 3, True)} & {100 * c['equiv_rate']:.1f} & {100 * c['mcse']:.1f} & "
                   f"{f(c['mean_est'], 3, True)} \\\\\n")
        else:
            lab = f"$s={c['share']:.2f}$, $\\gamma={c['gamma']:+.2f}$".replace("+", "{+}").replace("-", "{-}")
            cc += f"{lab} & {b} & {f(c['mean_est'], 3, True)} & {100 * c['equiv_rate']:.1f} \\\\\n"
    write("tost_sim_ab.tex", ab)
    write("tost_sim_c.tex", cc)
    ptv = [abs(v["pseudo_true_capped"]) for v in pt.values()]
    M["PseudoMin"], M["PseudoMax"] = f(min(ptv), 3), f(max(ptv), 3)
    A_ = [c for c in sim["cells"] if c["set"] == "A"]
    B_ = [c for c in sim["cells"] if c["set"] == "B"]
    C_ = [c for c in sim["cells"] if c["set"] == "C"]
    rng_ = lambda cs: f"{100 * min(c['equiv_rate'] for c in cs):.1f}--{100 * max(c['equiv_rate'] for c in cs):.1f}"
    M.update(SimA=rng_(A_), SimB=rng_(B_), SimC=rng_(C_),
             SimAlow=rng_([c for c in A_ if c["sigma_u"] == 0.10]), SimAhigh=rng_([c for c in A_ if c["sigma_u"] == 0.25]),
             SimBlow=rng_([c for c in B_ if c["sigma_v"] == 0.05]), SimBhigh=rng_([c for c in B_ if c["sigma_v"] == 0.10]))
    # relative magnitudes (P4, deviation 5)
    hf = json.loads((PF / "honest_fit.json").read_text())
    hr = json.loads((PF / "honest_rm.json").read_text())
    one = lambda v: v[0][0] if isinstance(v, list) else v
    rows = ""
    for fit in hf["fits"]:
        k = "D" if fit["matcher"] == "deviation3" else "F"
        b9, b4 = fit["b2009"], fit["b2024"]
        V = fit["V"]
        pre5 = -b9 / 2
        M[f"{k}StPost"] = f(b4, 4, True)
        M[f"{k}StPre"] = f(pre5, 4, True)
        M[f"{k}StCorr"] = f(V[0][1] / math.sqrt(V[0][0] * V[1][1]), 2)
        con, cse = b4 + b9 / 2, math.sqrt(V[1][1] + V[0][0] / 4 + V[0][1])
        M[f"{k}Contrast"] = f(con, 4, True)
        M[f"{k}ContrastSE"] = f(cse, 4)
        M[f"{k}ContrastCI"] = ci((con - Z90 * cse, con + Z90 * cse), 3)
    for r in hr["results"]:
        k = "D" if r["matcher"] == "deviation3" else "F"
        a = "Ninety" if abs(r["alpha"] - 0.10) < 1e-9 else "NinetyFive"
        nm = "Five" if r["normalisation"] == "five_year_step" else "Ten"
        for m in r["rm"]:
            mb = {0.5: "Half", 1.0: "One", 2.0: "Two"}[float(m["Mbar"])]
            M[f"{k}Rm{nm}{mb}{a}"] = ci((m["lb"], m["ub"]))
    M["HonestVersion"] = hr["honestdid_version"]
    # software units (P7)
    su = json.loads((PF / "software_units.json").read_text())
    rows = ""
    for unit, key in (("broad", "broad_members"), ("narrow", "narrow_members")):
        for y, mem in su[key].items():
            txt = "; ".join(f"{m['code']} {100 * m['share']:.0f}\\%" for m in mem if m["share"] is not None)
            rows += f"{unit.capitalize()} & May {y} & {len(mem)} & {txt} \\\\\n"
    write("software_members.tex", rows)
    b19 = {m["code"]: m["share"] for m in su["broad_members"]["2019"]}
    M["BroadResidShare"] = f"{100 * (b19.get('11-9198', 0) + b19.get('13-1198', 0)):.0f}"
    M["BroadSoftShare"] = f"{100 * (b19.get('15-1251', 0) + b19.get('15-1256', 0)):.0f}"
    rb = su["r10_bounds"]
    for nm, key in (("Reg", "registered_share_fresh_draws"), ("Up", "upper_bound_share")):
        for h, hh in (("H4a", "a"), ("H4b", "b")):
            x = rb[key][h]
            M[f"Bound{nm}{hh}"] = f"{f(x['est'], 3, True)} {ci(x['ci90'])}, $p={pval(x['p'])}$"
    M["BoundCells"] = str(su["tech_share_software"]["unreleased_cells"])
    M["BoundOcc"] = str(su["tech_share_software"]["unreleased_occupations"])
    tf = json.loads((PF / "title_flow.json").read_text())
    rows = ""
    for lab, key in (("Rows in the public file", "rows"), ("Blank, illegible or ``same as above''", "dropped_blank_or_invalid"),
                     ("Usable write-ins", "usable"), ("Unique normalised strings", "unique_normalised"),
                     ("Occupation codes", "codes"), ("Units with exposure", "units_with_exposure"),
                     ("Usable write-ins on units with exposure", "usable_on_units_with_exposure")):
        rows += lab + " & " + " & ".join(f"{tf[y][key]:,}" if key in tf[y] else "---" for y in ("2009", "2019", "2024")) + " \\\\\n"
    write("title_flow.tex", rows)
    # title audit (post-freeze, coded by the author 2026-11-11)
    ta = json.loads((PF / "title_audit.json").read_text())["main"]
    pc = lambda v: f"{100 * v['est']:.0f}"
    pci = lambda v: f"[{100 * v['ci95'][0]:.0f}, {100 * v['ci95'][1]:.0f}]"
    rows = ""
    for lab, key in (("2019", "unmatched_2019"), ("2024", "unmatched_2024"), ("Pooled", "unmatched_pooled")):
        x = ta[key]
        rows += f"{lab} & {x['novel']['n']} & " + " & ".join(f"{pc(x[c])} {pci(x[c])}" for c in
                                                    ("novel", "established", "spelling", "vague", "unclassifiable")) + " \\\\\n"
    write("audit.tex", rows)
    up = ta["unmatched_pooled"]
    M.update(AuEst=pc(up["established"]), AuEstCI=pci(up["established"]), AuSpell=pc(up["spelling"]),
             AuSpellCI=pci(up["spelling"]), AuVague=pc(up["vague"]), AuVagueCI=pci(up["vague"]),
             AuNovelN=str(up["novel"]["n"]), AuMatchedN=str(ta["matched_novel_pooled"]["n"]))
    # v6 post-freeze checks
    tc = json.loads((PF / "task_checks.json").read_text())
    rows = ""
    for r in tc["funnel"]:
        rows += (f"{r['stage']} & {r['statements']:,} & {r['occupations']:,} & "
                 f"{r.get('removed_statements', '---') if 'removed_statements' not in r else format(r['removed_statements'], ',')} & "
                 f"{r.get('removed_occupations', '---')} & {r['date_min']}--{r['date_max']} \\\\\n")
    write("funnel.tex", rows)
    sem = tc["semantic"]
    M.update(SemSameDup=str(sem["same_occupation"].get("near-duplicate", 0)), SemSameRel=str(sem["same_occupation"].get("related", 0)),
             SemSameNone=str(sem["same_occupation"].get("no close earlier statement", 0)),
             SemOthDup=str(sem["other_occupations"].get("near-duplicate", 0)), SemOthRel=str(sem["other_occupations"].get("related", 0)),
             SemOthNone=str(sem["other_occupations"].get("no close earlier statement", 0)),
             SemAnyDup=str(sem["either"].get("near-duplicate", 0)), SemAnyRel=str(sem["either"].get("related", 0)),
             SemAnyNone=str(sem["either"].get("no close earlier statement", 0)))
    ms = tc["months_since_previous_update"]
    M.update(GapOcc=str(ms["n_occ"]), GapNone=str(ms["no_earlier_update"]), GapMed=f"{ms['median']:.0f}")
    lc = tc["label_composition"]
    for g, k in (("new", "LcNew"), ("comparator", "LcComp")):
        tot = sum(lc[g].values())
        for lab in ("E0", "E1", "E2"):
            M[f"{k}" + {"E0": "Ezero", "E1": "Eone", "E2": "Etwo"}[lab]] = f"{100 * lc[g].get(lab, 0) / tot:.0f}"
    eg = json.loads((PF / "equiv_group.json").read_text())
    for fit in eg["fits"]:
        k = "D" if fit["matcher"] == "deviation3" else "F"
        M[f"{k}GrpSE"] = f(fit["se_group"], 4)
        M[f"{k}GrpCI"] = ci(fit["ci90_group_t"], 4)
        M[f"{k}MeanShare"] = f"{100 * fit['mean_unmatched_share']:.0f}"
        M[f"{k}MarginAbs"] = f"{100 * fit['margin_abs_share_change_per_sd'][0]:.1f} to $+${100 * fit['margin_abs_share_change_per_sd'][1]:.1f}".replace("-", "$-$")
        M[f"{k}EstAbs"] = f"{100 * fit['estimate_abs_share_change_per_sd']:.2f}".replace("-", "$-$")
    M["GrpN"] = str(eg["fits"][0]["groups"])
    pcj = json.loads((PF / "positive_control.json").read_text())
    for g, k in (("positive", "PcPos"), ("ordinary", "PcOrd")):
        x = pcj[g]
        M[f"{k}K"], M[f"{k}N"] = str(x["novel"]), str(x["n"])
        M[f"{k}CI"] = f"{100 * x['ci95'][0]:.0f}--{100 * x['ci95'][1]:.0f}"
        M[f"{k}Est"] = str(x["composition"]["established"])
        M[f"{k}Vague"] = str(x["composition"]["vague"])
    # positive-control key and codes (shown after the analysis was run and logged, author decision 2026-11-12)
    import pandas as pd
    key = pd.read_parquet(HERE.parents[2] / "data" / "interim" / "p2" / "title_audit" / "pc_key.parquet")
    pk = pd.read_csv(Path.home() / "ai-labor-papers" / "p2_title_audit" / "positive_controls" / "packet.csv", dtype={"item": str})
    cd = pd.read_csv(Path.home() / "ai-labor-papers" / "p2_title_audit" / "positive_controls" / "pc_codes.csv",
                     dtype={"item": str}).drop_duplicates("item", keep="last")
    cd["item"] = cd.item.str.zfill(2)
    t = key[["item", "group"]].merge(pk[["item", "write_in", "occupation"]], on="item").merge(cd[["item", "category"]], on="item")
    t = t.sort_values(["group", "item"], ascending=[False, True])
    rows = "".join(f"{r.item} & {r.group} & {tex(str(r.write_in))} & {tex(str(r.occupation))} & {r.category} \\\\\n" for r in t.itertuples())
    write("pc_key.tex", rows)
    # v8 checks
    rs = json.loads((PF / "positive_control_rescore.json").read_text())
    pci_ = lambda c: f"{100 * c[0]:.0f}--{100 * c[1]:.0f}"
    M.update(RsStrictK=str(rs["sensitivity_strict"]["k"]), RsStrictN=str(rs["sensitivity_strict"]["n"]), RsStrictCI=pci_(rs["sensitivity_strict"]["ci95"]),
             RsBroadK=str(rs["sensitivity_broad"]["k"]), RsBroadN=str(rs["sensitivity_broad"]["n"]), RsBroadCI=pci_(rs["sensitivity_broad"]["ci95"]),
             RsAdqN=str(rs["sensitivity_broad_adequate_evidence"]["n"]), RsAdqCI=pci_(rs["sensitivity_broad_adequate_evidence"]["ci95"]),
             RsNewTitle=str(rs["labels"].get("new title", 0)), RsPrev=str(rs["labels"].get("newly prevalent", 0)))
    import yaml as _y
    ver = _y.safe_load((PF / "positive_controls_verified.yaml").read_text())
    codes_by = {it["write_in"]: it["category"] for it in rs["items"]}
    rows = ""
    for v in ver:
        dn = {True: "yes", False: "no"}.get(v["duties_new"], v["duties_new"])
        from urllib.parse import urlparse
        hosts = "; ".join(dict.fromkeys(urlparse(u).netloc.removeprefix("www.") for u in v.get("sources", [])))
        lab = {"new title": "term after 2019", "newly prevalent": "term before 2019"}.get(v["label"], v["label"])
        rows += (f"{tex(_pc_title(v['write_in']))} & {tex(v['first_use'])} & {tex(hosts)} & {dn} & "
                 f"{lab}{' (weak evidence)' if v.get('evidence') == 'weak' else ''} & {codes_by.get(v['write_in'], '')} \\\\\n")
    write("pc_verified.tex", rows)
    v8 = json.loads((PF / "v8_checks.json").read_text())
    co = v8["comparators"]
    M.update(CoExpCore=f"{co['expected_comp_core_under_rule']:.1f}", CoMatched=str(co["pairs_type_matched"]),
             CoRepeat=str(co["repeat_rows"]), CoBeyond=str(co["updates_with_draw_beyond_pool"]), CoUpdates=str(co["updates"]))
    ts = v8["theta_type_standardised"]
    M.update(ThTypeB=f(ts["est"], 3, True), ThTypeCI=ci(ts["ci90"]), ThTypeN=str(ts["N"]), ThTypeUnadj=str(ts["occupations_unadjusted"]))
    tr = v8["theta_rerun_labels"]
    M.update(ThRerunB=f(tr["est"], 3, True), ThRerunCI=ci(tr["ci90"]), ThRerunChanged=str(tr["labels_changed"]))
    pe = v8["paired_errors_vs_author"]
    M.update(PeNew=f(pe["new"]["mean_model_minus_author"], 3, True), PeNewSE=f(pe["new"]["se"], 3),
             PeComp=f(pe["comparator"]["mean_model_minus_author"], 3, True), PeCompSE=f(pe["comparator"]["se"], 3),
             PeDiff=f(pe["difference_new_minus_comparator"], 3, True))
    ct = v8["author_rater_crosstab"]
    rows = "".join(f"Author {a} & " + " & ".join(str(ct[a].get(b, 0)) for b in ("E0", "E1", "E2")) + " \\\\\n" for a in ("E0", "E2", "E3"))
    write("author_crosstab.tex", rows)
    fl = v8["ppml_flow"]
    M.update(FlUnits=str(fl["units_with_exposure"]), FlBoth=str(fl["write_ins_in_both_years"]), FlMiss=str(fl["missing_a_year"]),
             FlFit=str(fl["with_unmatched_response"]), FlZero=str(fl["all_zero_unmatched"]))
    nv = v8["novelty"]
    M.update(NvBoth=str(nv["near_dup_both"]))
    ho = v8["held_out_composition"]
    M.update(HoCoreR=f"{ho['retained']['core_share']:.2f}", HoCoreH=f"{ho['held_out']['core_share']:.2f}",
             HoIncR=f"{ho['retained']['incumbent_share']:.2f}", HoIncH=f"{ho['held_out']['incumbent_share']:.2f}",
             HoNewR=f"{ho['retained']['new_by_similarity_share']:.3f}", HoNewH=f"{ho['held_out']['new_by_similarity_share']:.3f}")
    nd = pd.read_csv(PF / "h2_novelty_dated.csv", comment="#", dtype=str)
    rel_ = dict()
    ri = nd[nd.same_class == "near-duplicate"]
    rows = ""
    short = lambda x, n=62: tex(x if len(x) <= n else x[: n - 1] + "…")
    rr = pd.read_csv(PF / "reintro_releases.csv", dtype=str).set_index("task_id")
    rl = pd.read_csv(PF / "reintro_ledger.csv", dtype=str).set_index("task_id_new")
    for r in ri.itertuples():
        ex_ = "yes" if rl.at[r.task_id, "exact_equal_default_process"] == "True" else "no"
        rv = pd.read_csv(PF / "reintro_relevance.csv", dtype=str).set_index("task_id") if (PF / "reintro_relevance.csv").exists() else None
        rt = (f"{float(rv.at[r.task_id, 'rt_at_last_by_id']):.1f} & {float(rv.at[r.task_id, 'rt_return']):.1f} & {rv.at[r.task_id, 'rt_date_return']}"
              if rv is not None else "& &")
        lid = rv.at[r.task_id, "last_release_by_id"] if rv is not None else ""
        rows += (f"{r.occ} & {r.task_id} & {r.release} & {rr.at[r.task_id, 'prev_release']} & {rr.at[r.task_id, 'match_last_release']} & {lid} & "
                 f"{short(r.text, 58)} & {float(r.same_tsr):.0f} & {ex_} & {rt} \\\\\n")
    write("reintro.tex", rows)
    # tasks (P5)
    au = json.loads((PF / "h2_audit.json").read_text())
    fl, st, wt = au["flow"], au["structure"], au["weighting"]
    M.update(FlowAll=f"{fl['statements_in_update_events_all_windows']:,}", FlowPost=f"{fl['statements_in_post_window_updates']:,}",
             FlowHalf=f"{fl['post_in_h2_half']:,}", FlowNew=str(fl["post_h2_new_by_similarity"]),
             FlowInc=str(fl["post_h2_new_incumbent"]), FlowOcc=str(fl["occupations_post_h2_updates"]),
             FlowExpert=str(fl["post_h2_new_non_incumbent_by_source"].get("Occupational Expert", 0)),
             ThrSeventy=str(fl["new_incumbent_h2_by_threshold"]["70"]), ThrNinety=str(fl["new_incumbent_h2_by_threshold"]["90"]),
             CompReuse=str(st["comparator_rows_reusing_a_task_id_within_occupation"]),
             NewCore=str(st["new_by_task_type"].get("Core", 0)), NewSupp=str(st["new_by_task_type"].get("Supplemental", 0)),
             CompCore=str(st["comp_by_task_type"].get("Core", 0)), CompSupp=str(st["comp_by_task_type"].get("Supplemental", 0)),
             GapZero=str(wt["gaps_zero"]), GapPos=str(wt["gaps_positive"]), GapNeg=str(wt["gaps_negative"]),
             ThetaEqual=f(wt["theta_equal_occupation_weights"], 3, True),
             AuthorChanged=str(au["author_check"]["labels_changed_between_attempts_on_common_items"]))
    ex = au["examples"]["items"]
    for i, e in enumerate(ex):
        k = "ABCD"[i]
        M[f"Ex{k}Occ"] = tex(e["occ_title"])
        M[f"Ex{k}New"] = tex(e["new_text"])
        M[f"Ex{k}NewLab"] = e["new_label"]
        M[f"Ex{k}Comp"] = tex(e["comp_text"])
        M[f"Ex{k}CompLab"] = e["comp_label"]
    rows = ""
    for name, lab in (("primary_qwen", "Primary (Qwen3.5)"), ("check_gptoss", "Check (gpt-oss)")):
        cm = au["confusion_validation"][name]["rows_human_cols_rater"]
        for h in ("E0", "E1", "E2"):
            rows += f"{lab if h == 'E0' else ''} & human {h} & " + " & ".join(f"{cm[h][r]:,}" for r in ("E0", "E1", "E2")) + " \\\\\n"
    write("confusion.tex", rows)
    v9(M)


def v9(M: dict) -> None:
    """v9 (docs/decisions.md 2026-11-16): macros and tables from the v9 post-freeze outputs."""
    import json
    PF = AN / "postfreeze"
    v = json.loads((PF / "v9_checks.json").read_text())
    def th(x, k):
        M[f"{k}B"] = f(x["est"], 3, True); M[f"{k}SE"] = f(x["se"], 3); M[f"{k}CI"] = ci(x["ci90"])
        M[f"{k}CIff"] = ci(x["ci95"]); M[f"{k}N"] = str(x["N"]); M[f"{k}G"] = str(x["G"])
        M[f"{k}New"] = str(x["new"]); M[f"{k}Comp"] = str(x["comp"])
    w = v["without_reintroductions"]
    th(w["a_paired_comparators"], "NrA"); th(w["b_all_comparators_of_remaining_occupations"], "NrB")
    th(w["c_reintroductions_only_paired"], "NrC")
    M["NrOcc"] = str(w["occupations_with_a_reintroduction"]); M["NrOnly"] = str(w["occupations_with_only_reintroductions"])
    pe = v["paired_errors_aligned"]
    th(pe["theta_model_scores"], "AlMod"); th(pe["theta_author_scores"], "AlAut"); th(pe["error_regression"], "AlErr")
    th(pe["error_regression_repeats_dropped"], "AlErrRep")
    sel = pe["selection"]
    M.update(AlOccNone=str(sel["occupations_without_a_sampled_comparator"]), AlRepRows=str(sel["repeated_statement_rows_among_75"]),
             AlRepSt=str(sel["repeated_statements_among_75"]), AlRepAlike=str(sel["repeats_rated_alike_by_author"]))
    ta = v["type_standardised_account"]
    M.update(TsZero=str(ta["rows_zero_weight"]), TsZeroCore=str(ta["zero_weight_rows_by_type"].get("Core", 0)),
             TsZeroSupp=str(ta["zero_weight_rows_by_type"].get("Supplemental", 0)), TsZeroOcc=str(ta["zero_weight_rows_occupations"]),
             TsUnsup=", ".join(u["occ"] for u in ta["unsupported_occupations"]))
    th(ta["supported_subset_primary_estimator"], "TsSupP"); th(ta["supported_subset_type_standardised"], "TsSupT")
    rc = json.loads((PF / "reintro_cause.json").read_text())
    tr = {(t["from"], t["to"]): t for t in rc["transitions"]}
    t29 = tr[("28.3", "29.0")]
    M.update(RcDrop=str(t29["dropped"]), RcDropOcc=str(rc["drop_28_3_to_29_0"]["occupations"]),
             RcDropUnch=str(t29["dropped_in_occupations_with_unchanged_dates"]), RcDropRet=str(t29["dropped_that_return_later_same_occupation"]),
             RcUpdOcc=str(t29["occupations_dates_changed"]),
             RcOtherRetMax=str(max(t["dropped_that_return_later_same_occupation"] for k, t in tr.items() if k != ("28.3", "29.0"))),
             RcSameId=str(rc["per_reintroduction"]["same_task_id"]), RcExact=str(rc["per_reintroduction"]["exact_equal_default_process"]))
    rows = ""
    for t in rc["transitions"]:
        rows += (f"{t['from']} $\\to$ {t['to']} & {t['statements_from']:,} & {t['dropped']} & {t['dropped_in_occupations_with_unchanged_dates']} & "
                 f"{t['occupations_dates_changed']} & {t['dropped_that_return_later_same_occupation']} \\\\\n")
    write("transitions.tex", rows)
    sb = json.loads((PF / "sim_boundary.json").read_text())
    rows = ""
    for c in sb["cells"]:
        lab = f"A: $\\sigma_u={c['sigma_u']:.2f}$" if c["set"] == "A" else f"B: $\\sigma_u=0.10$, $\\sigma_v={c['sigma_v']:.2f}$"
        sg = "$+$" if c["sign"] > 0 else "$-$"
        rows += (f"{lab} & {sg} & {f(c['beta_input'], 4, True)} & {100 * c['equiv_rate']:.1f} ({100 * c['mcse']:.1f}) & "
                 f"{c['coverage90_marginal']:.3f} & {c['coverage90_conditional']:.3f} & {c['sd_est']:.4f} & {c['mean_se']:.4f} & "
                 f"{100 * c['share_conditional_target_inside']:.0f} & {100 * c['equiv_rate_given_conditional_outside']:.1f} \\\\\n")
    write("sim_boundary.tex", rows)
    A_ = [c for c in sb["cells"] if c["set"] == "A"]; B_ = [c for c in sb["cells"] if c["set"] == "B"]
    rg = lambda cs: f"{100 * min(c['equiv_rate'] for c in cs):.1f}--{100 * max(c['equiv_rate'] for c in cs):.1f}"
    M.update(SbA=rg(A_), SbBlow=rg([c for c in B_ if c["sigma_v"] == 0.05]), SbBhigh=rg([c for c in B_ if c["sigma_v"] == 0.10]),
             SbCovB=f"{min(c['coverage90_marginal'] for c in B_):.2f}--{max(c['coverage90_marginal'] for c in B_):.2f}",
             SbCovA=f"{min(c['coverage90_marginal'] for c in A_):.2f}--{max(c['coverage90_marginal'] for c in A_):.2f}",
             SbRatioB=f"{min(c['se_over_sd'] for c in B_):.2f}--{max(c['se_over_sd'] for c in B_):.2f}",
             SbShift=f"{max(abs(abs(c['beta_input']) - D1) for c in sb['cells']):.4f}")
    st = json.loads((PF / "sim_theta_realized.json").read_text())
    rows = ""
    for c in st["cells"]:
        lab = ("boundary: " if c.get("boundary") else "") + f"{c['theta_true']:+.3f}".replace("+", "$+$").replace("-", "$-$")
        rows += (f"{lab} & {f(c['rated_target'], 3, True)} & {f(c['bias'], 4, True)} & {c['sd']:.4f} & {c['mean_se']:.4f} & "
                 f"{c['coverage90']:.3f} & {c['coverage95']:.3f} & {100 * c['share_p_below_0_05']:.1f} & {100 * c['equiv_rate']:.1f} \\\\\n")
    write("sim_theta.tex", rows)
    cz = st["cells"][0]; bd = [c for c in st["cells"] if c.get("boundary")]
    M.update(StSize=f"{100 * cz['share_p_below_0_05']:.1f}", StEqZero=f"{100 * cz['equiv_rate']:.1f}",
             StEqBd=f"{100 * min(c['equiv_rate'] for c in bd):.1f}--{100 * max(c['equiv_rate'] for c in bd):.1f}",
             StCov=f"{min(c['coverage90'] for c in st['cells']):.3f}--{max(c['coverage90'] for c in st['cells']):.3f}",
             StRatio=f"{min(c['se_over_sd'] for c in st['cells']):.2f}--{max(c['se_over_sd'] for c in st['cells']):.2f}")
    v10(M)


def v10(M: dict) -> None:
    """v10 (docs/decisions.md 2026-11-16): V10-1 to V10-5 outputs."""
    import json
    import yaml as _y
    import pandas as pd
    PF = AN / "postfreeze"
    rc = json.loads((PF / "reintro_reconcile.json").read_text())
    M.update(RecIdUnch=str(rc["occ_taskid_pairs_dropped"]["in_unchanged_occupations"]),
             RecIdUnchOcc=str(rc["occ_taskid_pairs_dropped"]["unchanged_occupations"]),
             RecTxtUnch=str(rc["occ_text_pairs_dropped"]["in_unchanged_occupations"]),
             RecTxtUnchOcc=str(rc["occ_text_pairs_dropped"]["unchanged_occupations"]),
             RecTxtAll=str(rc["occ_text_pairs_dropped"]["all"]), RecIdAll=str(rc["occ_taskid_pairs_dropped"]["all"]),
             RecEdited=str(rc["task_ids_kept_with_edited_text"]))
    r = rc["restorations_28_3"]
    M.update(RelLastLo=f"{r['rt_last_range'][0]:.1f}", RelLastHi=f"{r['rt_last_range'][1]:.2f}",
             RelRetLo=f"{r['rt_return_range'][0]:.2f}", RelRetHi=f"{r['rt_return_range'][1]:.1f}")
    rows = ""
    for lab, k in (("(occupation, text) pairs", "occ_text_pairs_dropped"), ("(occupation, Task ID) pairs", "occ_taskid_pairs_dropped")):
        x = rc[k]
        rows += f"{lab} & {x['all']} & {x['occupations']} & {x['in_unchanged_occupations']} & {x['unchanged_occupations']} \\\\\n"
    write("reconcile.tex", rows)
    rl = pd.read_csv(PF / "reintro_relevance.csv", dtype=str)
    rows = "".join(f"{x.occ} & {x.task_id} & {x.last_release_by_id} & {float(x.rt_at_last_by_id):.1f} & {x.return_release} & "
                   f"{float(x.rt_return):.1f} & {x.rt_date_return} \\\\\n" for x in rl.itertuples())
    write("relevance.tex", rows)
    ab = json.loads((PF / "matcher_ablation.json").read_text())
    nm = ["None (original matcher)", "+1 See-references", "+2 backslash qualifiers", "+3 education/residual qualifiers",
          "+4 sorted tokens (corrected)"]
    fk = list(ab["flips"].values())
    rows = ""
    for i, st in enumerate(ab["steps"]):
        fl = "---" if i == 0 else f"{fk[i - 1]['total']:,}"
        g = st["gradient"]
        rows += (f"{nm[i]} & {st['K19']:,} & {100 * st['share19']:.1f} & {st['K24']:,} & {100 * st['share24']:.1f} & {fl} & "
                 f"{f(g['est'], 4, True)} {ci(g['ci90'], 4)} \\\\\n")
    write("ablation.tex", rows)
    M.update(AbDemo=f"{ab['demonstrably_wrong_old_nonmatches']:,}", AbRuleFour=f"{ab['plausible_not_demonstrable_rule4']:,}",
             AbRuleTwo=f"{fk[1]['total']:,}")
    mp = pd.read_csv(PF / "matcher_mappings.csv", dtype=str)
    rows = "".join(f"{x.rule} & {x.year} & {tex(x.write_in)} & {tex(x.index_entry_as_printed)} & {'yes' if x.demonstrable == 'True' else 'no'} \\\\\n"
                   for x in mp.itertuples())
    write("mappings.tex", rows)
    ev = _y.safe_load((PF / "positive_controls_evidence.yaml").read_text())
    rs = json.loads((PF / "positive_control_rescore.json").read_text())
    codes_by = {it["write_in"]: it["category"] for it in rs["items"]}
    rows = "".join(f"{tex(_pc_title(e['write_in']))} & {tex(str(e['exact_phrase']))} & {e['object']} & {tex(str(e['source']))} & "
                   f"{e['source_date']} & {tex(str(e['claimed_date']))} & {({True: 'yes', False: 'no'}).get(e['duties'], e['duties'])} & {e['status']} & {codes_by.get(e['write_in'], '')} \\\\\n"
                   for e in ev)
    write("pc_evidence.tex", rows)
    import collections
    c = collections.Counter(e["status"] for e in ev)
    M.update(EvAfter=str(c["attested after 2019"]), EvBefore=str(c["attested before 2020"]), EvUnres=str(c["unresolved"]))
    pfl = json.loads((PF / "prior_flags.json").read_text())["counts"]
    M.update(PfSame=str(pfl["same_2019_neardup"]), PfPred=str(pfl["predecessor_2010_neardup"]), PfAny=str(pfl["anywhere_neardup"]),
             PfSameId=str(pfl["same_2019_id"]), PfPredId=str(pfl["predecessor_2010_id"]), PfAnyId=str(pfl["anywhere_id"]))
    ta = json.loads((PF / "v9_title_audit.json").read_text())["counts"]
    un = {c_: ta["2019_unmatched"][c_] + ta["2024_unmatched"][c_] for c_ in ("established", "spelling", "vague")}
    M.update(AuRawEst=f"{100 * un['established'] / 212:.0f}", AuRawSpell=f"{100 * un['spelling'] / 212:.0f}",
             AuRawVague=f"{100 * un['vague'] / 212:.0f}")


Z90 = 1.6448536269514722
D1 = math.log(1.25)


if __name__ == "__main__":
    main()
