#!/usr/bin/env python3
"""Interactive multi-turn chat with the streaming Qwen4 35B model."""
from __future__ import annotations

import argparse
import html
import re
import sys
import urllib.parse
import urllib.request
try:
    import readline  # arrow-key line editing + in-session up/down history
except ImportError:
    pass
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine"))

from aiistream_q4_engine import Engine
from aiistream_q4_model import build_streaming_model
from mlx_lm import stream_generate
from mlx_lm.sample_utils import make_logits_processors, make_sampler
from mlx_lm.utils import load_tokenizer

UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/126 Safari/537.36")
TOOLS = [{
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Search the web for current information. Returns titles, URLs and snippets.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Search query"}},
            "required": ["query"],
        },
    },
}]
FILE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List files and subdirectories in a directory inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string",
                                        "description": "Directory path, relative to workspace"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file inside the workspace, returning numbered lines.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path inside workspace"},
                    "start_line": {"type": "integer",
                                   "description": "1-based first line to read, default 1"},
                    "max_lines": {"type": "integer",
                                  "description": "Maximum lines to read, default 200"},
                },
                "required": ["path"],
            },
        },
    },
]

TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*<function=([^>\s]+)>\s*(.*?)</function>\s*</tool_call>", re.S)
PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.S)


def web_search(query, n=5):
    url = "https://www.bing.com/search?q=" + urllib.parse.quote(query) + "&setlang=zh-CN"
    req = urllib.request.Request(url, headers={"User-Agent": UA,
                                               "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8"})
    with urllib.request.urlopen(req, timeout=15) as r:
        body = r.read().decode("utf-8", "ignore")
    results = []
    for block in re.findall(r'<li class="b_algo".*?</li>', body, flags=re.S):
        m = re.search(r'<h2[^>]*>\s*<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', block, flags=re.S)
        if not m:
            continue
        s = re.search(r'<p[^>]*>(.*?)</p>', block, flags=re.S)
        strip = lambda x: html.unescape(re.sub(r"<[^>]+>", "", x)).strip()
        results.append({"title": strip(m.group(2)), "url": html.unescape(m.group(1)),
                        "snippet": strip(s.group(1)) if s else ""})
        if len(results) >= n:
            break
    return results


def format_results(results):
    if not results:
        return "（无搜索结果）"
    return "\n\n".join(f"[{i}] {r['title']}\n{r['url']}\n{r['snippet']}"
                       for i, r in enumerate(results, 1))


def rag_note(query, n):
    results = web_search(query, n)
    return (
        f"当前日期: {date.today().isoformat()}。\n"
        f"以下是针对用户问题的网络搜索结果：\n{format_results(results)}\n\n"
        "请优先依据这些搜索结果回答，引用时附上来源链接；"
        "如果结果与问题无关，请说明并基于自身知识回答。"
    )


def resolve_in_workspace(root, p):
    root = Path(root).resolve()
    p = (p or "").strip() or "."
    path = Path(p).expanduser()
    path = path.resolve() if path.is_absolute() else (root / path).resolve()
    if path != root and root not in path.parents:
        raise ValueError(f"路径不在允许的工作区 {root} 内: {p}")
    return path


def list_dir_tool(root, p=""):
    path = resolve_in_workspace(root, p)
    if not path.is_dir():
        raise ValueError(f"不是目录: {path}")
    entries = sorted(path.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))
    lines = [e.name + ("/" if e.is_dir() else "") for e in entries[:200]]
    more = f"\n... 共 {len(entries)} 项，只显示前 200 项" if len(entries) > 200 else ""
    return ("\n".join(lines) + more) or "（空目录）"


def read_file_tool(root, p, start_line=1, max_lines=200):
    path = resolve_in_workspace(root, p)
    if not path.is_file():
        raise ValueError(f"不是文件: {path}")
    try:
        start = max(1, int(start_line))
        limit = max(1, min(int(max_lines), 500))
    except (TypeError, ValueError):
        start, limit = 1, 200
    out, truncated = [], False
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f, 1):
            if i < start:
                continue
            if len(out) >= limit:
                truncated = True
                break
            out.append(f"{i}: {line.rstrip()[:2000]}")
    text = "\n".join(out) or "（空文件）"
    if truncated:
        text += f"\n...（已截断，继续读取请用 start_line={start + limit}）"
    return text


def execute_tool(name, params, available, workspace, search_results):
    if name not in available:
        return f"工具不可用: {name}"
    try:
        if name == "web_search":
            query = params.get("query", "").strip()
            return format_results(web_search(query, search_results))
        if name == "read_file":
            return read_file_tool(workspace, params.get("path", ""),
                                  params.get("start_line", 1), params.get("max_lines", 200))
        if name == "list_dir":
            return list_dir_tool(workspace, params.get("path", ""))
    except Exception as e:
        return f"工具执行失败: {e}"
    return f"未知工具: {name}"


def run_tool_turn(model, tok, history, args, sampler, logits_processors, tools,
                  workspace, note=None):
    names = {t["function"]["name"] for t in tools}
    notes = [f"当前日期: {date.today().isoformat()}。"]
    if "web_search" in names:
        notes.append("需要最新信息时可以调用 web_search 工具，但只允许调用一次；"
                     "收到工具结果后必须立即用中文直接回答用户，绝对不要再调用工具。")
    if "read_file" in names:
        notes.append(f"你可以用 list_dir 和 read_file 读取工作区 {workspace} 内的文件；"
                     "按需调用工具，收到结果后直接回答用户，不要重复读取同一文件。")
    sys_msgs = [{"role": "system", "content": "".join(notes)}]
    if note:
        sys_msgs.append({"role": "system", "content": note})
    msgs = history[:-1] + sys_msgs + [history[-1]]
    final = ""
    for step in range(4):
        last = step == 3
        kwargs = {} if last else {"tools": tools}
        step_msgs = msgs if not last else msgs + [
            {"role": "system", "content": "工具调用次数已用完，不要再调用工具，请直接基于以上工具结果回答用户。"}]
        ids = tok.apply_chat_template(step_msgs, tokenize=True, add_generation_prompt=True,
                                      enable_thinking=args.think, **kwargs)
        parts, shown = [], 0
        for r in stream_generate(model, tok, ids, max_tokens=args.max_tokens, sampler=sampler,
                                 logits_processors=logits_processors):
            parts.append(r.text)
            text = "".join(parts)
            if "<tool_call>" in text:
                continue
            safe = max(0, len(text) - 12)
            if safe > shown:
                print(text[shown:safe], end="", flush=True)
                shown = safe
        text = "".join(parts)
        m = TOOL_CALL_RE.search(text)
        if not m or last:
            end = m.start() if m else len(text)
            if end > shown:
                print(text[shown:end], end="", flush=True)
            return text[:end]
        before = text[:m.start()]
        if len(before) > shown:
            print(before[shown:], end="", flush=True)
        name = m.group(1)
        params = dict(PARAM_RE.findall(m.group(2)))
        brief = params.get("query") or params.get("path") or ""
        print(f"\n[调用 {name}: {brief}]", flush=True)
        result = execute_tool(name, params, names, workspace, args.search_results)
        call_id = f"call_{step + 1}"
        msgs.append({"role": "assistant", "content": before.strip(),
                     "tool_calls": [{"type": "function", "id": call_id,
                                     "function": {"name": name, "arguments": params}}]})
        msgs.append({"role": "tool",
                     "content": "工具调用完成，请立即直接回答用户，不要再调用工具。\n" + result,
                     "tool_call_id": call_id})
        final = before
    return final or "（工具调用次数已达上限）"


ROUTER_PROMPT = (
    "你是搜索路由器，判断回答用户问题是否需要联网搜索最新信息。"
    "只输出以下三种格式之一，不要输出任何其他内容：\n"
    "NONE\n"
    "RAG: <提炼后的搜索关键词>\n"
    "TOOL\n"
    "规则：闲聊、问候、常识、数学、写作、普通编程不需要最新信息，输出 NONE；"
    "新闻、时事、价格、天气、版本发布、实时数据等查一次即可的，输出 RAG: 加关键词；"
    "需要多步查证、对比多个来源或复杂调研的，输出 TOOL。"
)
SEARCH_HINTS = re.compile(r"最新|今天|今日|现在|目前|新闻|消息|价格|天气|版本|发布|股价|比分|赛程|热搜")


def decide_route(model, tok, user):
    msgs = [{"role": "system",
             "content": ROUTER_PROMPT + f"\n当前日期: {date.today().isoformat()}"},
            {"role": "user", "content": user}]
    ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                  enable_thinking=False)
    text = "".join(r.text for r in stream_generate(model, tok, ids, max_tokens=40,
                                                   sampler=make_sampler(temp=0.0)))
    line = next((ln.strip() for ln in text.strip().splitlines() if ln.strip()), "")
    up = line.upper()
    if up.startswith("NONE"):
        return "off", user
    if up.startswith("RAG"):
        parts = re.split(r"[:：]", line, 1)
        return "rag", (parts[1].strip() if len(parts) == 2 else "") or user
    if up.startswith("TOOL"):
        return "tool", user
    if SEARCH_HINTS.search(user):
        return "rag", user
    return "off", user


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(ROOT / "model" / "checkpoint"))
    ap.add_argument("--slots", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--mode", choices=["aiistream", "direct"], default="aiistream")
    think = ap.add_mutually_exclusive_group()
    think.add_argument("--think", dest="think", action="store_true", help="enable reasoning (<think>)")
    think.add_argument("--nothink", dest="think", action="store_false", help="disable reasoning (default)")
    ap.set_defaults(think=False)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--repetition-penalty", type=float, default=1.1)
    ap.add_argument("--repetition-context-size", type=int, default=64)
    ap.add_argument("--search", choices=["auto", "rag", "tool", "off"], default="auto",
                    help="web search: auto = model decides; rag/tool = forced; off = disabled")
    ap.add_argument("--search-results", type=int, default=5)
    ap.add_argument("--files", action="store_true",
                    help="enable list_dir/read_file tools for reading files")
    ap.add_argument("--workspace", default=str(Path.cwd()),
                    help="directory the file tools may access (default: cwd)")
    args = ap.parse_args()
    workspace = Path(args.workspace).expanduser().resolve()

    print("loading model ...", flush=True)
    model, reader = build_streaming_model(args.checkpoint)
    engine = Engine(model, reader, slots=args.slots)
    engine.use(args.mode)
    tok = load_tokenizer(args.checkpoint)
    sampler = make_sampler(temp=args.temp, top_p=args.top_p)
    logits_processors = make_logits_processors(
        repetition_penalty=args.repetition_penalty,
        repetition_context_size=args.repetition_context_size,
    )
    print("ready. /reset clears context, /exit quits.\n")

    history = []
    while True:
        try:
            user = input("你> ").strip()
        except EOFError:
            break
        except KeyboardInterrupt:
            print()
            break
        if not user:
            continue
        if user in ("/exit", "/quit"):
            break
        if user == "/reset":
            history.clear()
            print("(上下文已清空)\n")
            continue

        history.append({"role": "user", "content": user})
        note = None
        if args.search == "auto":
            print("判断中...", flush=True)
            try:
                mode, query = decide_route(model, tok, user)
            except Exception as e:
                mode, query = ("rag", user) if SEARCH_HINTS.search(user) else ("off", user)
                print(f"(路由判断失败: {e}，按规则处理)", flush=True)
            label = {"off": "不需要搜索", "rag": f"RAG 搜索: {query}", "tool": "工具调用"}[mode]
            print(f"[判断] {label}", flush=True)
        else:
            mode, query = args.search, user
        if mode == "rag":
            print("搜索中...", flush=True)
            try:
                note = rag_note(query, args.search_results)
            except Exception as e:
                print(f"(搜索失败: {e}，改为直接回答)", flush=True)

        tools = []
        if mode == "tool":
            tools.extend(TOOLS)
        if args.files:
            tools.extend(FILE_TOOLS)
        print("模型> ", end="", flush=True)
        if tools:
            reply = run_tool_turn(model, tok, history, args, sampler, logits_processors,
                                  tools=tools, workspace=workspace, note=note)
        else:
            msgs = history
            if note:
                msgs = history[:-1] + [{"role": "system", "content": note}, history[-1]]
            ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                          enable_thinking=args.think)
            out = []
            for r in stream_generate(model, tok, ids, max_tokens=args.max_tokens, sampler=sampler,
                                     logits_processors=logits_processors):
                print(r.text, end="", flush=True)
                out.append(r.text)
            reply = "".join(out)
        print("\n")
        history.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
