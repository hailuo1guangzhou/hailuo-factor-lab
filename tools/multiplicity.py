# -*- coding: utf-8 -*-
"""多重检验护栏（2026-11-29，船长点名落）：防「试得多，必然中一个」。

为什么要有它
------------
台账里已试过的族/批次有 250 节，队列已判 34 条。每单都用 |t|≥2 判，
在 m 次独立检验下，纯噪声也会给出 1-(1-0.05)^m 的「至少一次假阳性」概率
（m=250 时 ≈ 100%）。所以「单次 t≥2」只能当筛选线，不能当入池证据。

本文件做三件事
--------------
1. 数 m：台账 `###` 节数 + 队列已判条数（完成/作废/卡住）。这是**下限**——
   一节里常含多个构造（例：GIFP 一节 10 个构造），真实 m 只会更大；门槛只会更高，方向是保守的。
2. 算门槛：Bonferroni α=0.05 的 t*，与 BH-FDR q=0.10 下「本单若为已记录里第 i 显著」的 p*。
3. 记账 + 复核：每次入池判决前跑一次，把 m / 门槛 / 本单 |t| / 是否通过 写进台账判决依据行。
   历史记录每次都按当前 m 重算，m 涨了会导致「曾通过的现在不过」——必须报出来，不许隐掉。

未知项按 p=1 处理
------------------
250 次检验里我们只有少数几条记了 t。BH 排序时把没有 t 的历史检验一律当 p=1（排在最后），
于是本单实际只需满足 `p_i ≤ i/m × q`（i = 它在**已记录**里的名次）。这是「未知项全无信号」的
最保守假设，比假装它们不存在严格得多。

用法
----
    python scripts/multiplicity.py status
    python scripts/multiplicity.py record --factor "CF/P" --t 2.7 --verdict 原料 --note "单季口径"
    python scripts/multiplicity.py record --factor "..." --t 2.7 --dry   # 只看不写

退出码：0 通过 / 1 未过（未过不等于判决错，只表示「不满足多重检验，不能当入池证据」）。
"""
import argparse
import datetime as dt
import json
import os
import sys
from statistics import NormalDist

ALPHA = 0.05   # Bonferroni 族错误率
Q = 0.10       # BH 的 FDR 目标

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEDGER = os.environ.get("HAILUO_LEDGER") or os.path.join(BASE, "work_modules", "7_知识库", "因子台账.md")
QUEUE = os.path.join(BASE, "docs", "隔夜任务队列.md")
RECORD = os.environ.get("HAILUO_RECORD") or os.path.join(BASE, "analysis", "factor_eval", "multiplicity.jsonl")

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ND = NormalDist()


def count_m():
    """m 的下限：台账 ### 节 + 队列已判条数。返回 (m, 明细)。"""
    sections = 0
    if os.path.exists(LEDGER):
        with open(LEDGER, encoding="utf-8") as f:
            sections = sum(1 for line in f if line.startswith("### "))
    judged = 0
    if os.path.exists(QUEUE):
        with open(QUEUE, encoding="utf-8") as f:
            for line in f:
                if not line.startswith("|"):
                    continue
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                if len(cells) >= 3 and cells[2] in ("完成", "作废", "卡住"):
                    judged += 1
    return sections + judged, {"ledger_sections": sections, "queue_judged": judged}


def p_of_t(t):
    return 2.0 * (1.0 - ND.cdf(abs(t)))


def t_of_p(p):
    """双侧 p 反推 |t|（正态近似）。"""
    p = min(max(p, 1e-12), 1 - 1e-12)
    return ND.inv_cdf(1 - p / 2.0)


def load_records():
    rows = []
    if not os.path.exists(RECORD):
        return rows
    with open(RECORD, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def bh_verdict(rows, m, q=Q):
    """对已记录（含本单）按当前 m 做 BH。返回 (通过集合, 明细)。

    未知项按 p=1：本单只需 p_i ≤ i/m*q，i 为它在已记录里的名次（1 起）。
    """
    ordered = sorted(rows, key=lambda r: r["p"])
    detail = []
    passed_ids = set()
    for i, r in enumerate(ordered, 1):
        thr = i / float(m) * q
        ok = r["p"] <= thr
        detail.append({
            "rank": i,
            "factor": r["factor"],
            "p": r["p"],
            "bh_threshold": thr,
            "pass": bool(ok),
            "recorded": r.get("verdict", ""),
        })
        if ok:
            passed_ids.add(r.get("key"))
    return passed_ids, detail


def report(m, parts, rows):
    if m <= 0:
        print('== 多重检验护栏 ==')
        print('m = 0：台账里还没有已判检验，先跑 gate/记录再来看。')
        return
    bonf_t = t_of_p(ALPHA / m)
    bh_first_p = Q / m
    print("== 多重检验护栏 ==")
    print("m（检验次数下限）= %d = 台账节 %d + 队列已判 %d" % (
        m, parts["ledger_sections"], parts["queue_judged"]))
    print("Bonferroni α=%.2f  → 过线需 |t| ≥ %.2f" % (ALPHA, bonf_t))
    print("BH-FDR  q=%.2f    → 已记录里第 1 名需 p ≤ %.3e (|t| ≥ %.2f)" % (
        Q, bh_first_p, t_of_p(bh_first_p)))
    print("（未知项按 p=1 处理；m 是下限，真实门槛只会更高）")
    if rows:
        passed, detail = bh_verdict(rows, m)
        print("-- 已记录 %d 条，按当前 m 重算 --" % len(rows))
        for d in detail:
            print("  #%d %s p=%.3e 门槛=%.3e %s（原判 %s）" % (
                d["rank"], d["factor"], d["p"], d["bh_threshold"],
                "过" if d["pass"] else "不过", d["recorded"] or "-"))
        revoke = [d for d in detail if not d["pass"] and d["rank"] <= len(rows)]
        if revoke:
            print("→ 按当前 m 不过线的 %d 条：%s" % (
                len(revoke), ", ".join(d["factor"] for d in revoke)))
    else:
        print("-- 还没有已记录的单 --")
    return bonf_t, bh_first_p


def cmd_status(args):
    m, parts = count_m()
    report(m, parts, load_records())
    return 0


def cmd_record(args):
    m, parts = count_m()
    rows = load_records()
    entry = {
        "key": "%s|%s" % (args.factor, dt.date.today().isoformat()),
        "date": dt.date.today().isoformat(),
        "factor": args.factor,
        "t": args.t,
        "n": args.n,
        "p": p_of_t(args.t),
        "m": m,
        "verdict": args.verdict or "",
        "note": args.note or "",
    }
    trial = rows + [entry]
    passed, detail = bh_verdict(trial, m)
    mine = [d for d in detail if d["factor"] == entry["factor"] and abs(d["p"] - entry["p"]) < 1e-12]
    ok = bool(mine and mine[0]["pass"])
    if m <= 0:
        print('== 多重检验护栏 ==')
        print('m = 0：台账里还没有已判检验，先跑 gate/记录再来看。')
        return
    bonf_t = t_of_p(ALPHA / m)
    print("m = %d（台账节 %d + 队列已判 %d）" % (m, parts["ledger_sections"], parts["queue_judged"]))
    print("本单 %s: |t| = %.2f → p = %.3e；已记录里第 %d 名" % (
        entry["factor"], abs(args.t), entry["p"], mine[0]["rank"] if mine else -1))
    print("门槛：BH q=%.2f 需 p ≤ %.3e；Bonferroni α=%.2f 需 |t| ≥ %.2f" % (
        Q, mine[0]["bh_threshold"] if mine else float("nan"), ALPHA, bonf_t))
    print("结论：%s" % ("过（可作入池证据）" if ok else "不过（只能当组合原料/观察，不能当入池证据）"))
    if args.dry:
        print("（--dry，未写入）")
        return 0 if ok else 1
    with open(RECORD, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print("已记账 → %s" % os.path.relpath(RECORD, BASE).replace(os.sep, "/"))
    print("台账判决依据行请补：多重检验 m=%d | |t|=%.2f p=%.3e | BH q=%.2f %s | Bonferroni t*≥%.2f" % (
        m, abs(args.t), entry["p"], Q, "过" if ok else "不过", bonf_t))
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description="多重检验护栏（BH-FDR + Bonferroni）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="数 m、报门槛、按当前 m 重算已记录的单")
    p = sub.add_parser("record", help="记一单并判它过不过多重检验")
    p.add_argument("--factor", required=True)
    p.add_argument("--t", type=float, required=True, help="主判 t 统计量（带符号或绝对值都行）")
    p.add_argument("--n", type=int, default=0, help="截面/样本数（仅供留痕）")
    p.add_argument("--verdict", default="", help="本单判决：原料/入池/否（留痕用，不参与计算）")
    p.add_argument("--note", default="")
    p.add_argument("--dry", action="store_true", help="只算不写")
    args = ap.parse_args(argv)
    return {"status": cmd_status, "record": cmd_record}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
