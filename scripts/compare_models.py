#!/usr/bin/env python3
"""Ask the local AiiStream (MLX) model and an Ollama server the same prompts and compare answers.

    python scripts/compare_models.py --ollama-model qwen4:35b
    python scripts/compare_models.py --ollama-url http://192.168.1.10:11434 --ollama-model qwen4:35b
    python scripts/compare_models.py --prompts my_prompts.json   # [{"id","prompt","expect"?}]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as common
from aiistream_q4_engine import Engine
from aiistream_q4_model import build_streaming_model
from mlx_lm import stream_generate
from mlx_lm.sample_utils import make_sampler
from mlx_lm.utils import load_tokenizer

DEFAULT_PROMPTS = [
    {"id": "math_add", "prompt": "123 + 456 等于多少？只回答数字。", "expect": "579"},
    {"id": "math_mul", "prompt": "17 × 23 等于多少？只回答数字。", "expect": "391"},
    {"id": "math_pct", "prompt": "80 的 25% 是多少？只回答数字。", "expect": "20"},
    {"id": "cap_frac", "prompt": "中国国土面积最大的省级行政区是哪个？只回答名称。", "expect": "新疆"},
    {"id": "lang", "prompt": "Python 中用来定义函数的关键字是什么？只回答该单词。", "expect": "def"},
    {"id": "lang2", "prompt": "C 语言中 sizeof(int) 在常见 64 位 Linux 上是多少？只回答数字。", "expect": "4"},
    {"id": "date_week", "prompt": "2026 年 1 月 1 日是星期几？只回答：星期一/星期二/...", "expect": "四"},
    {"id": "zh_write", "prompt": "用一句话解释什么是混合专家模型（MoE）。"},
    {"id": "zh_sum", "prompt": "用 3 条要点说明早上锻炼的好处。"},
    {"id": "code", "prompt": "写一个 Python 函数 add(a, b) 返回两数之和，只输出代码。"},
    {"id": "logic", "prompt": "一个笼子里有鸡和兔共 10 只，脚共 28 只，兔子有几只？只回答数字。",
     "expect": "4"},
    {"id": "zh_reason", "prompt": "为什么天空是蓝色的？用两三句话解释。"},
]


def norm(text):
    text = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"[\s\W_]+", "", text)


def expect_ok(expect, text):
    return norm(expect) in norm(text)


def ask_ollama(url, model, prompt, max_tokens):
    payload = {"model": model, "prompt": prompt, "stream": False,
               "options": {"temperature": 0, "seed": 42, "num_predict": max_tokens}}
    req = urllib.request.Request(url.rstrip("/") + "/api/generate",
                                 data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        data = json.loads(r.read())
    tokens = data.get("eval_count") or 0
    seconds = (data.get("eval_duration") or 0) / 1e9
    return data.get("response", ""), tokens, (tokens / seconds if seconds else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    ap.add_argument("--ollama-model", required=True)
    ap.add_argument("--prompts", default=None, help="JSON list of {id, prompt, expect?}")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--slots", type=int, default=32)
    ap.add_argument("--out", default=str(common.RESULTS / "compare.json"))
    args = ap.parse_args()

    common.check_checkpoint()
    prompts = (json.loads(Path(args.prompts).read_text()) if args.prompts
               else DEFAULT_PROMPTS)

    model, reader = build_streaming_model(common.CHECKPOINT)
    engine = Engine(model, reader, slots=args.slots)
    engine.use("aiistream")
    tok = load_tokenizer(common.CHECKPOINT)

    rows = []
    for p in prompts:
        messages = [{"role": "user", "content": p["prompt"]}]
        ids = tok.apply_chat_template(messages, tokenize=True,
                                      add_generation_prompt=True, enable_thinking=False)
        parts, ntok = [], 0
        t0 = time.monotonic()
        for r in stream_generate(model, tok, ids, max_tokens=args.max_tokens,
                                 sampler=make_sampler(temp=0.0)):
            parts.append(r.text)
            ntok += 1
        mac_sec = max(time.monotonic() - t0, 1e-6)
        mac_text = "".join(parts)
        mac_tps = ntok / mac_sec

        try:
            ollama_text, ollama_tokens, ollama_tps = ask_ollama(
                args.ollama_url, args.ollama_model, p["prompt"], args.max_tokens)
        except Exception as e:
            print(f"Ollama 调用失败 ({p['id']}): {e}", file=sys.stderr)
            return 1

        row = {"id": p["id"], "prompt": p["prompt"],
               "mac": {"text": mac_text, "tokens": ntok,
                       "tok_per_s": round(mac_tps, 1)},
               "ollama": {"text": ollama_text, "tokens": ollama_tokens,
                          "tok_per_s": round(ollama_tps, 1)},
               "same_normalized": norm(mac_text) == norm(ollama_text)}
        if "expect" in p:
            row["expect"] = p["expect"]
            row["mac_ok"] = expect_ok(p["expect"], mac_text)
            row["ollama_ok"] = expect_ok(p["expect"], ollama_text)
        rows.append(row)
        acc = ""
        if "expect" in p:
            acc = f" expect mac={'✓' if row['mac_ok'] else '✗'} ollama={'✓' if row['ollama_ok'] else '✗'}"
        print(f"[{p['id']}] same={row['same_normalized']}{acc}", flush=True)

    graded = [r for r in rows if "expect" in r]
    summary = {
        "prompts": len(rows),
        "same_normalized": sum(r["same_normalized"] for r in rows),
        "graded": len(graded),
        "mac_ok": sum(r["mac_ok"] for r in graded),
        "ollama_ok": sum(r["ollama_ok"] for r in graded),
        "mac_avg_tok_per_s": round(sum(r["mac"]["tok_per_s"] for r in rows) / len(rows), 1),
        "ollama_avg_tok_per_s": round(sum(r["ollama"]["tok_per_s"] for r in rows) / len(rows), 1),
    }
    report = {"ollama_url": args.ollama_url, "ollama_model": args.ollama_model,
              "max_tokens": args.max_tokens, "summary": summary, "rows": rows}
    common.RESULTS.mkdir(exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")

    print("\n=== 汇总 ===")
    print(f"题目数: {summary['prompts']}  (有标准答案: {summary['graded']})")
    print(f"两边答案一致(规范化后): {summary['same_normalized']}/{summary['prompts']}")
    if graded:
        print(f"答对: Mac {summary['mac_ok']}/{summary['graded']}  "
              f"Ollama {summary['ollama_ok']}/{summary['graded']}")
    print(f"平均速度: Mac {summary['mac_avg_tok_per_s']} tok/s  "
          f"Ollama {summary['ollama_avg_tok_per_s']} tok/s")
    print("详细结果:", args.out)
    engine.close()
    reader.close()


if __name__ == "__main__":
    main()
