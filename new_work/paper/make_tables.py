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
    body = hrow(r"New-title gradient, per sd (H1)", "frozen", M["FHoneB"], M["FHoneNinety"], M["FHoneNinetyFive"],
                M["FHoneP"], M["FHoneHolm"], "0.223", M["FHoneMDE"], nd)
    body += hrow("", "deviation 3", M["DHoneB"], M["DHoneNinety"], M["DHoneNinetyFive"], M["DHoneP"],
                 M["DHoneHolm"], "0.223", M["DHoneMDE"], nd)
    body += r"\addlinespace" + "\n"
    body += hrow(r"New minus existing tasks, $\theta$ (H2)", "both", M["HtwoB"], M["HtwoNinety"], M["HtwoNinetyFive"],
                 M["HtwoP"], M["HtwoHolm"], "0.10", M["HtwoMDE"], r"\lab{inconclusive}")
    body += r"\midrule" + "\n"
    body += hrow(r"Software new titles (H3)", "frozen", M["FHthreeB"], M["FHthreeNinety"], M["FHthreeNinetyFive"],
                 M["FHthreeP"], "---", "0.223", "n.c.", r"\lab{descriptive}")
    body += hrow("", "deviation 3", M["DHthreeB"], M["DHthreeNinety"], M["DHthreeNinetyFive"], M["DHthreeP"], "---",
                 "0.223", "n.c.", r"\lab{descriptive}")
    body += r"\addlinespace" + "\n"
    for k, nm, dl, lab in (("a", "Software jobs (H4a)", "0.05", "inconclusive"), ("b", "Software real pay (H4b)", "0.03", "inconclusive")):
        body += hrow(nm, "frozen", M[f"FHfour{k}B"], M[f"FHfour{k}Ninety"], M[f"FHfour{k}NinetyFive"], M[f"FHfour{k}P"],
                     M[f"FHfour{k}BH"], dl, "n.c.", rf"\lab{{{lab}}}")
        body += hrow("", "deviation 3", M[f"DHfour{k}B"], M[f"DHfour{k}Ninety"], M[f"DHfour{k}NinetyFive"], M[f"DHfour{k}P"],
                     M[f"DHfour{k}BH"], dl, "n.c.", rf"\lab{{{lab}}}")
    assert F["labels"] == D["labels"] == {"H1": "no difference of practical size", "H2": "inconclusive"}
    write("hypotheses.tex", body)

    # ---- H1 robustness, measures and placebos (both runs) ---------------------------------------
    def rob(name, a, b, d=3, pkey="p"):
        def one(x):
            p = x["permutation"]["p"] if pkey == "perm" else x["p"]
            c = x.get("ci90")
            return f"{f(x['est'], d, True)} & {ci(c, d) if c else '---'} & {pval(p)}"
        return f"{name} & {one(a)} & {one(b)} \\\\\n"

    body = rob(r"Main specification (permutation $p$)", F["h1"]["fepois"] | {"permutation": F["h1"]["permutation"]},
               D["h1"]["fepois"] | {"permutation": D["h1"]["permutation"]}, 4, "perm")
    body += rob("Fuzzy matching (score $\\geq 90$)", F["h1_fuzzy"], D["h1_fuzzy"])
    body += rob("One index (2016) for both samples", F["h1_one_index"], D["h1_one_index"])
    body += rob("Matching within the occupation code", F["h1_within_code"], D["h1_within_code"])
    body += rob("Drop COVID-keyword titles", F["h1_no_covid"], D["h1_no_covid"], 4)
    body += rob(r"Definition of \citet{autor2026newwork}", F["h1_acss"], D["h1_acss"])
    a14, d14 = F["additions_2022"], D["additions_2022"]
    body += (r"2022-index additions on exposure\textsuperscript{c} & "
             f"{f(a14['est'], 3, True)} & {ci(a14['ci95'])} & {pval(a14['p'])} & "
             f"{f(d14['est'], 3, True)} & {ci(d14['ci95'])} & {pval(d14['p'])} \\\\\n")
    body += r"\addlinespace\multicolumn{7}{@{}l}{\emph{Other exposure measures (studentised permutation $p$)}}\\" + "\n"
    names = {"eloundou_gpt4_beta": "GPT-4-rated $\\beta$ \\citep{eloundou2024}",
             "elotask_pre2022_human_beta": "Human $\\beta$, pre-2022 tasks only",
             "aioe": "AIOE \\citep{felten2021}\\textsuperscript{d}", "sml": "SML \\citep{brynjolfsson2018sml}",
             "webb_ai": "Webb AI \\citep{webb2020}\\textsuperscript{d}"}
    for k, nm in names.items():
        body += rob(nm, F["r12_measures"][k], D["r12_measures"][k], 3, "perm")
    bhF = sorted({round(v, 3) for v in F["bh_measures"].values()})
    bhD = sorted({round(v, 3) for v in D["bh_measures"].values()})
    M["BHmeasF"] = "--".join(f"{x:.2f}" for x in (bhF[0], bhF[-1])) if len(bhF) > 1 else f"{bhF[0]:.2f}"
    M["BHmeasD"] = "--".join(f"{x:.2f}" for x in (bhD[0], bhD[-1]))
    body += r"\addlinespace\multicolumn{7}{@{}l}{\emph{Placebo treatments (studentised permutation $p$)}}\\" + "\n"
    pn = {"webb_robot": "Webb robots\\textsuperscript{d}", "webb_software": "Webb software\\textsuperscript{d}",
          "ad_rti": "Routine task intensity\\textsuperscript{d}", "aioe": "AIOE (pre-generative)\\textsuperscript{d}"}
    for k, nm in pn.items():
        body += rob(nm, F["placebo_treatments"][k], D["placebo_treatments"][k], 3, "perm")
    write("h1_robustness.tex", body)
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
                   f"{f(dif['est'], 3, True)} & {ci(dif['ci95'])} \\\\\n")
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

    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(M.items())]
    write("macros.tex", "\n".join(lines) + "\n")
    print(f"wrote {len(M)} macros and the tables in {OUT}")


if __name__ == "__main__":
    main()
