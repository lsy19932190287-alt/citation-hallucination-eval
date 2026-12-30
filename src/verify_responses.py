"""
核验主程序：读取 raw_responses.jsonl -> 逐条判定 -> 输出 verified.jsonl

断点续跑：已判定过的 (model, task_id, strategy) 会被跳过。
"""
import json
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout.reconfigure(encoding="utf-8")

from citeverify import CitationVerifier
from embedder import Embedder
from extract import extract_citation
from judge import verify_r
from judge_io import verify_i, verify_o
from tasks import load_tasks

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
RAW = os.path.join(DATA, "raw_responses.jsonl")
VERIFIED = os.path.join(DATA, "verified.jsonl")


def load_raw():
    recs = []
    if not os.path.exists(RAW):
        return recs
    with open(RAW, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                recs.append(json.loads(line))
            except Exception:
                continue
    return recs


def is_truncated(rec):
    """
    判断一次调用是否因输出预算耗尽而未产出可解析结果。

    判据：返回的 completion_tokens 恰好等于本次请求的 max_tokens。
    对 OpenAI 兼容接口而言，这等价于模型生成被硬性截断。

    为什么必须把它从"拒答"里剥出来：推理型模型把绝大部分预算花在思维链上，
    冷门题上会陷入"也许……或许……"的非终止循环，最终没来得及输出 JSON。
    若把这类记录当作拒答，等于把"没答完"当成"主动承认不知道"，
    会系统性美化长思维链模型、把幻觉率算低。
    """
    if not rec.get("ok"):
        return False
    cap = rec.get("max_tokens")
    if not cap:
        cap = 8000 if rec.get("reasoning_model") else 1500
    ct = (rec.get("usage") or {}).get("completion_tokens") or 0
    return bool(ct) and ct >= cap and rec.get("parsed") is None


def main():
    tasks = load_tasks()
    tmap = {t["task_id"]: t for t in tasks}
    print(f"任务数 {len(tasks)}", flush=True)

    v = CitationVerifier(cache_dir=DATA, mailto="research@example.org", min_interval=0.25)
    emb = None
    emb_lock = threading.Lock()
    recs = load_raw()
    print(f"原始记录 {len(recs)} 条", flush=True)

    done = set()
    if os.path.exists(VERIFIED):
        with open(VERIFIED, encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line)
                    # API_ERROR 只代表"这一次调用没成功"（例如账户余额耗尽），
                    # 补跑成功后的同一条记录必须重新判定，
                    # 否则会被续跑逻辑跳过、把早期的失败永久留在统计里。
                    if d.get("label") != "API_ERROR":
                        done.add((d["model"], d["task_id"], d["strategy"]))
                except Exception:
                    continue
    print(f"已完成 {len(done)} 条", flush=True)

    mode = "a" if done else "w"
    n = 0
    t0 = time.time()
    todo = []
    for rec in recs:
        key = (rec["model"], rec["task_id"], rec["strategy"])
        if key in done:
            continue
        task = tmap.get(rec["task_id"])
        if task is None:
            continue
        todo.append((rec, task))
    print(f"待判定 {len(todo)} 条，并发执行 ...", flush=True)

    from concurrent.futures import ThreadPoolExecutor, as_completed
    lock = threading.Lock()

    def work(item):
        nonlocal emb
        rec, task = item
        cit = {}
        if not rec.get("ok"):
            out = {"label": "API_ERROR", "reason": rec.get("error", "")[:200]}
        elif is_truncated(rec):
            # 输出预算被思维链耗尽：模型没来得及给出可解析的 JSON。
            # 这既不是"拒答"（模型并未主动表示无法确认），也不是"幻觉"，
            # 必须单独标注为 TRUNCATED，既不计入幻觉率分母，也不计入拒答率分母。
            out = {"label": "TRUNCATED",
                   "reason": "输出预算耗尽：思维链未在 max_tokens 内收敛，"
                             "未产生可解析的 JSON",
                   "hedged": False}
        else:
            cit = extract_citation(rec.get("parsed"), rec.get("raw", ""))
            tt = task["task_type"]
            if tt == "R":
                out = verify_r(v, cit, task.get("gt"))
            elif tt == "I":
                out = verify_i(v, cit, task.get("fake") or {})
            else:
                with emb_lock:
                    if emb is None:
                        emb = Embedder()
                    out = verify_o(v, cit, task.get("topic_en", ""), emb)
            out["citation"] = cit
        return {
            "model": rec["model"], "model_label": rec.get("model_label"),
            "provider": rec.get("provider"),
            # 端点标识：区分官方端点与中转网关，
            # 是"厂商效应"与"端点效应"能否分离的关键字段。
            "gateway": rec.get("gateway", "official"),
            "reasoning_model": rec.get("reasoning_model"),
            "task_id": rec["task_id"], "task_type": rec["task_type"],
            "tier": rec.get("tier"), "strategy": rec["strategy"],
            "label": out["label"], "reason": out.get("reason", ""),
            "latency": rec.get("latency"),
            "usage": rec.get("usage"),
            "max_tokens": rec.get("max_tokens"),
            "parsed_ok": rec.get("parsed") is not None,
            "raw_head": (rec.get("raw") or "")[:600],
            # 抽取出的引用要素须放在顶层：
            # make_kappa_sample.py 直接读 record["citation"]，
            # 若只留在 detail 里，人工裁定的对照表会整列为空。
            "citation": cit,
            "detail": {k: val for k, val in out.items()
                       if k not in ("label", "reason")},
        }

    with open(VERIFIED, mode, encoding="utf-8") as fout:
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = {ex.submit(work, it): it for it in todo}
            for fut in as_completed(futs):
                row = fut.result()
                with lock:
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fout.flush()
                    n += 1
                    if n % 20 == 0 or n == len(todo):
                        print(f"  [{n}/{len(todo)}] {time.time() - t0:.0f}s", flush=True)
    print(f"\n完成，写入 {VERIFIED}")


if __name__ == "__main__":
    main()
