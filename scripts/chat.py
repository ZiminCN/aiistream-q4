#!/usr/bin/env python3
"""Interactive multi-turn chat with the streaming Qwen4 35B model."""
from __future__ import annotations

import argparse
import concurrent.futures
import html
import http.cookiejar
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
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
from mlx_lm.models.cache import make_prompt_cache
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
    {
        "type": "function",
        "function": {
            "name": "view_image",
            "description": "Extract the text of an image or one page of a PDF (schematics, "
                           "designators, net labels, screenshots) via text layer or OCR.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Image or PDF path inside workspace"},
                    "page": {"type": "integer",
                             "description": "PDF page number (1-based); omit to read all pages"},
                },
                "required": ["path"],
            },
        },
    },
]

SKILL_TOOL = {
    "type": "function",
    "function": {
        "name": "load_skill",
        "description": "Load a skill's full SKILL.md instructions by name from the configured skills directory.",
        "parameters": {
            "type": "object",
            "properties": {"name": {"type": "string",
                                    "description": "Skill folder name from the available skills list"}},
            "required": ["name"],
        },
    },
}

TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*<function=([^>\s]+)>\s*(.*?)</function>\s*</tool_call>", re.S)
PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.S)


def _strip_tags(x):
    return html.unescape(re.sub(r"<[^>]+>", "", x)).strip()


def _google_search(query, n):
    url = ("https://www.google.com/search?hl=zh-CN&num=%d&q=%s"
           % (n, urllib.parse.quote(query)))
    req = urllib.request.Request(url, headers={"User-Agent": UA,
                                               "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8"})
    with urllib.request.urlopen(req, timeout=8) as r:
        body = r.read().decode("utf-8", "ignore")
    results = []
    for m in re.finditer(r'<a[^>]+href="([^"]+)"[^>]*>(?:(?!</a>).)*?<h3[^>]*>(.*?)</h3>',
                         body, flags=re.S):
        link = html.unescape(m.group(1))
        if link.startswith("/url?q="):
            link = urllib.parse.unquote(link[len("/url?q="):].split("&")[0])
        if not link.startswith(("http://", "https://")) or "google." in urllib.parse.urlparse(link).netloc:
            continue
        title = _strip_tags(m.group(2))
        if not title:
            continue
        s = re.search(r'class="[^"]*VwiC3b[^"]*"[^>]*>(.*?)</div>',
                      body[m.end():m.end() + 2500], flags=re.S)
        results.append({"title": title, "url": link,
                        "snippet": _strip_tags(s.group(1)) if s else ""})
        if len(results) >= n:
            break
    return results


def _baidu_search(query, n):
    hdr = {"User-Agent": UA,
           "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
           "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
           "Sec-Fetch-Dest": "document", "Sec-Fetch-Mode": "navigate",
           "Sec-Fetch-Site": "same-origin", "Sec-Fetch-User": "?1",
           "Upgrade-Insecure-Requests": "1"}
    opener = urllib.request.build_opener(
        urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
    # Baidu captchas searches without the homepage cookies (BAIDUID & co.).
    opener.open(urllib.request.Request("https://www.baidu.com/", headers=hdr), timeout=8).read()
    url = "https://www.baidu.com/s?ie=utf-8&wd=" + urllib.parse.quote(query)
    with opener.open(urllib.request.Request(url, headers={**hdr,
                                                        "Referer": "https://www.baidu.com/"}),
                     timeout=10) as r:
        body = r.read().decode("utf-8", "ignore")
    heads = list(re.finditer(r'<h3[^>]*>\s*<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
                             body, flags=re.S))
    results = []
    for i, m in enumerate(heads):
        link = html.unescape(m.group(1))
        if "baidu.com/link" not in link:
            continue
        title = _strip_tags(m.group(2))
        if not title:
            continue
        end = heads[i + 1].start() if i + 1 < len(heads) else len(body)
        sn = re.search(r'"text":"((?:[^"\\]|\\.)*)"', body[m.end():end])
        snippet = ""
        if sn:
            try:
                snippet = _strip_tags(json.loads('"' + sn.group(1) + '"'))
            except Exception:
                pass
        results.append({"title": title, "url": link, "snippet": snippet})
        if len(results) >= n:
            break
    if results:
        try:
            with opener.open(urllib.request.Request(results[0]["url"],
                                                    headers={**hdr,
                                                             "Referer": "https://www.baidu.com/"}),
                             timeout=10) as r:
                results[0]["url"] = r.url
        except Exception:
            pass
    return results


def web_search(query, n=5):
    for fn in (_google_search, _baidu_search):
        try:
            results = fn(query, n)
        except Exception:
            results = []
        if results:
            return results
    return []


def format_results(results):
    if not results:
        return "（无搜索结果）"
    return "\n\n".join(f"[{i}] {r['title']}\n{r['url']}\n{r['snippet']}"
                       for i, r in enumerate(results, 1))


def _fetch_text(url, limit=1200):
    if not url.startswith(("http://", "https://")):
        raise ValueError("不是网页链接")
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=15) as r:
        ctype = r.headers.get_content_type()
        if "html" not in ctype and "text" not in ctype:
            raise ValueError(f"不是文本页面: {ctype}")
        charset = r.headers.get_content_charset() or "utf-8"
        body = r.read(300_000).decode(charset, "ignore")
    body = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", body, flags=re.S | re.I)
    body = html.unescape(re.sub(r"<[^>]+>", " ", body))
    text = re.sub(r"\s+", " ", body).strip()
    return text[:limit] + ("…" if len(text) > limit else "")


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


def scan_skills(root):
    if not root or not Path(root).is_dir():
        return []
    out = []
    for f in sorted(Path(root).glob("*/SKILL.md")):
        try:
            text = f.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        meta = {}
        m = re.match(r"^---\s*\n(.*?)\n---\s*\n", text, re.S)
        if m:
            fm = m.group(1).splitlines()
            for i, line in enumerate(fm):
                if ":" in line and not line[:1].isspace():
                    k, v = line.split(":", 1)
                    v = v.strip().strip("'\"")
                    if v in (">", "|", ">-", "|-"):
                        parts = []
                        for nxt in fm[i + 1:]:
                            if nxt[:1].isspace():
                                parts.append(nxt.strip())
                            else:
                                break
                        v = " ".join(p for p in parts if p)
                    meta[k.strip()] = v
        out.append((f.parent.name, meta.get("description", "")))
    return out


def skills_note(root):
    skills = scan_skills(root)
    if not skills:
        return f"技能目录 {root} 下没有可用技能。"
    lines = [f"可用技能（目录 {root}），需要时调用 load_skill(name) 读取完整 SKILL.md 再按说明执行："]
    for folder, desc in skills[:50]:
        lines.append(f"- {folder}" + (f": {desc}" if desc else ""))
    return "\n".join(lines)


def load_skill_tool(root, name):
    if not root:
        raise ValueError("未设置技能目录，请用 /skills <dir> 指定")
    p = resolve_in_workspace(root, name)
    if p.is_dir():
        p = p / "SKILL.md"
    if not p.is_file():
        avail = ", ".join(folder for folder, _ in scan_skills(root))
        raise ValueError(f"技能不存在: {name}（可用: {avail or '无'}）")
    text = p.read_text(encoding="utf-8", errors="replace")
    return f"# Skill {p.parent.name}\n技能目录: {p.parent}\n\n{text}"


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


def _clip(text, limit=24000):
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...（已截断，原文共 {len(text)} 字符）"


def _dedupe_lines(text):
    # Long prefill costs ~18 GB of SSD reads per 2048-token chunk, so cut repeated
    # schematic labels (GND/+3V3/pin numbers) before they reach the prompt.
    seen, out = set(), []
    for line in text.splitlines():
        key = line.strip()
        if key and key not in seen:
            seen.add(key)
            out.append(key)
    return "\n".join(out)


def _ocr(img):
    if not shutil.which("tesseract"):
        raise ValueError("OCR 需要 tesseract，先安装: brew install tesseract")
    r = subprocess.run(["tesseract", str(img), "-", "-l", "eng"],
                       capture_output=True)
    text = r.stdout.decode("utf-8", "replace").strip()
    if not text:
        raise ValueError(f"OCR 没有识别到文字: {img.name}")
    return text


def view_image_tool(root, p, page=None):
    path = resolve_in_workspace(root, p)
    if not path.is_file():
        raise ValueError(f"不是文件: {path}")
    if page is not None:
        try:
            page = max(1, int(page))
        except (TypeError, ValueError):
            page = None
    if path.suffix.lower() == ".pdf":
        if not shutil.which("pdftotext"):
            raise ValueError("读取 PDF 需要 pdftotext，先安装: brew install poppler")
        cmd = ["pdftotext"]
        if page is not None:
            cmd += ["-f", str(page), "-l", str(page)]
        r = subprocess.run(cmd + [str(path), "-"], capture_output=True, text=True)
        text = r.stdout.strip()
        if len(re.sub(r"\s", "", text)) >= 40:
            return _clip(_dedupe_lines(text))
        if not shutil.which("pdftoppm"):
            raise ValueError("该 PDF 没有文字层，OCR 需要 pdftoppm，先安装: brew install poppler")
        with tempfile.TemporaryDirectory() as tmp:
            cmd = ["pdftoppm"]
            if page is not None:
                cmd += ["-f", str(page), "-l", str(page)]
            subprocess.run(cmd + ["-png", "-r", "200", str(path), str(Path(tmp) / "page")],
                           check=True, capture_output=True)
            pages = sorted(Path(tmp).glob("page-*.png"),
                           key=lambda f: int(f.stem.rsplit("-", 1)[1]))
            with concurrent.futures.ThreadPoolExecutor(
                    max_workers=min(8, os.cpu_count() or 4)) as pool:
                texts = list(pool.map(_ocr, pages))
            return _clip("\n\n".join(f"--- 第 {f.stem.rsplit('-', 1)[1]} 页 ---\n"
                                     f"{_dedupe_lines(t)}"
                                     for f, t in zip(pages, texts)))
    if path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"):
        raise ValueError(f"不支持的图片格式: {path.suffix}")
    return _clip(_dedupe_lines(_ocr(path)))


class Progress:
    def __init__(self, label="生成中..."):
        self.label = label
        self.t0 = time.monotonic()
        self.t_first = None
        self.last = 0.0
        self.tokens = 0

    def _speed(self, tokens, now):
        if self.t_first is None or tokens < 2 or now <= self.t_first:
            return 0.0
        return (tokens - 1) / (now - self.t_first)

    def update(self, chars, tokens):
        self.tokens = tokens
        now = time.monotonic()
        if self.t_first is None:
            self.t_first = now
        if now - self.last >= 0.25:
            self.last = now
            elapsed = max(now - self.t0, 1e-6)
            sys.stdout.write(
                f"\r{self.label} {chars} 字 {tokens} tok {self._speed(tokens, now):.1f} tok/s"
                f"（{elapsed:.0f}s，首字 {self.t_first - self.t0:.1f}s）\x1b[K")
            sys.stdout.flush()

    def clear(self):
        sys.stdout.write("\r\x1b[K")
        sys.stdout.flush()

    def done(self, msg, tokens=None):
        tokens = self.tokens if tokens is None else tokens
        now = time.monotonic()
        elapsed = max(now - self.t0, 1e-6)
        ttft = (self.t_first - self.t0) if self.t_first else elapsed
        sys.stdout.write(
            f"\r\x1b[K{msg} · {tokens} tok · {self._speed(tokens, now):.1f} tok/s"
            f"（总 {elapsed:.0f}s，首字 {ttft:.1f}s）\n")
        sys.stdout.flush()


def _disp_width(text):
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)


def read_question():
    line = input("你> ")
    parts = []
    while True:
        stripped = line.rstrip()
        if stripped.endswith("\\"):
            parts.append(stripped[:-1])
            line = input("…> ")
            continue
        parts.append(line)
        return "\n".join(parts).strip()


def make_prompt_session():
    from prompt_toolkit import PromptSession
    from prompt_toolkit.input.ansi_escape_sequences import ANSI_SEQUENCES
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.keys import Keys

    # Kitty-protocol / modifyOtherKeys encodings of modified Enter -> newline.
    for seq in ("\x1b[13;2u", "\x1b[13;3u", "\x1b[13;5u", "\x1b[13;6u",
                "\x1b[27;2;13~", "\x1b[27;5;13~", "\x1b[27;6;13~"):
        ANSI_SEQUENCES[seq] = Keys.ControlJ
    ANSI_SEQUENCES["\x1b[27u"] = Keys.Escape
    ANSI_SEQUENCES["\x1b[91;5u"] = Keys.Escape
    for c in "abcdefghijklmnopqrstuvwxyz":
        ANSI_SEQUENCES[f"\x1b[{ord(c)};5u"] = getattr(Keys, f"Control{c.upper()}")
    kb = KeyBindings()

    @kb.add(Keys.ControlM)
    def _(event):
        event.current_buffer.validate_and_handle()

    @kb.add(Keys.ControlJ)
    def _(event):
        event.current_buffer.insert_text("\n")

    return PromptSession(
        multiline=True, key_bindings=kb,
        prompt_continuation=lambda width, line_number, is_soft_wrap: "…> ")


def highlight_question(text):
    if not sys.stdout.isatty():
        return
    width = shutil.get_terminal_size((80, 24)).columns
    lines = text.split("\n")
    prompts = ["你> "] + ["…> "] * (len(lines) - 1)
    if all(_disp_width(p) + _disp_width(l) <= width for p, l in zip(prompts, lines)):
        sys.stdout.write("\x1b[1A\r\x1b[2K" * len(lines))
    body = "".join(f"{p}{l}\n" for p, l in zip(prompts, lines)).rstrip("\n")
    sys.stdout.write(f"\x1b]1337;SetMark\x07\x1b[1;36m{body}\x1b[0m\n")
    sys.stdout.flush()


def emit_markdown(text):
    try:
        from pygments.style import Style as PygmentsStyle
        from pygments.token import Comment, Keyword, Name, Number, Operator, String, Token
        from rich.console import Console
        from rich.markdown import Markdown
        from rich.theme import Theme

        class BrightCode(PygmentsStyle):
            background_color = "#000000"
            default_style = "#ffffff"
            styles = {
                Token: "#ffffff",
                Comment: "#b0b0b0 italic",
                Keyword: "#00ffff bold",
                Operator: "#ffffff bold",
                String: "#00ff00",
                Number: "#ffd700",
                Name.Builtin: "#00ffff",
                Name.Function: "#ffff00",
                Name.Class: "#ffff00",
                Name.Decorator: "#ffff00",
            }

        theme = Theme({
            **{f"markdown.h{i}": "bold bright_yellow" for i in range(1, 7)},
            "markdown.h1.border": "bright_yellow",
            "markdown.block_quote": "bright_yellow",
            "markdown.em": "italic bright_cyan",
            "markdown.strong": "bold bright_white",
            "markdown.code": "bold bright_cyan on black",
            "markdown.code_block": "bright_white on black",
            "markdown.list": "bright_cyan",
            "markdown.item.bullet": "bold bright_yellow",
            "markdown.item.number": "bright_cyan",
            "markdown.hr": "bright_white",
            "markdown.link": "underline bright_cyan",
            "markdown.link_url": "underline bright_cyan",
            "markdown.table.border": "bright_cyan",
            "markdown.table.header": "bold bright_yellow",
            "markdown.s": "strike bright_white",
        })
        Console(theme=theme).print(Markdown(text, code_theme=BrightCode))
    except Exception:
        print(text)


def execute_tool(name, params, available, workspace, search_results,
                 skills_root=None):
    if name not in available:
        return f"工具不可用: {name}"
    try:
        if name == "web_search":
            query = params.get("query", "").strip()
            results = web_search(query, search_results)
            out = format_results(results)
            if results:
                try:
                    out += (f"\n\n[网页正文] {results[0]['url']}\n"
                            f"{_fetch_text(results[0]['url'])}")
                except Exception:
                    pass
            return out
        if name == "read_file":
            return read_file_tool(workspace, params.get("path", ""),
                                  params.get("start_line", 1), params.get("max_lines", 200))
        if name == "list_dir":
            return list_dir_tool(workspace, params.get("path", ""))
        if name == "view_image":
            return view_image_tool(workspace, params.get("path", ""), params.get("page"))
        if name == "load_skill":
            return load_skill_tool(skills_root, params.get("name", ""))
    except Exception as e:
        return f"工具执行失败: {e}"
    return f"未知工具: {name}"


def run_tool_turn(model, tok, history, args, sampler, logits_processors, tools,
                  workspace, note=None, render=True, skills_root=None, preload=""):
    names = {t["function"]["name"] for t in tools}
    notes = [f"当前日期: {date.today().isoformat()}。"]
    if preload:
        notes.append("已默认加载技能，回答必须遵守以下说明：\n" + preload)
    if "read_file" in names:
        notes.append(f"你可以用 list_dir 和 read_file 读取工作区 {workspace} 内的文件；"
                     "按需调用工具，不要重复读取同一文件。")
    if "web_search" in names:
        notes.append("需要最新信息时可以调用 web_search 工具（最多一次）；"
                     "query 用简短关键词（如“东莞天气”），不要追加日期。"
                     "如果问题涉及本地文件，先用文件工具读完内容，再判断是否需要联网搜索；"
                     "不需要就基于已有信息直接回答。")
    if "view_image" in names:
        notes.append("用户让你看图纸、原理图、截图或 PDF 时用 view_image；"
                     "PDF 默认读取全部页，只有明确只要某一页时才传 page 参数。")
    if "load_skill" in names:
        notes.append(skills_note(skills_root))
    sys_msgs = [{"role": "system", "content": "".join(notes)}]
    if note:
        sys_msgs.append({"role": "system", "content": note})
    msgs = history[:-1] + sys_msgs + [history[-1]]
    final = ""
    prompt_cache, cached_ids = None, None
    for step in range(4):
        last = step == 3
        kwargs = {} if last else {"tools": tools}
        step_msgs = msgs if not last else msgs + [
            {"role": "system", "content": "工具调用次数已用完，不要再调用工具，请直接基于以上工具结果回答用户。"}]
        ids = tok.apply_chat_template(step_msgs, tokenize=True, add_generation_prompt=True,
                                      enable_thinking=args.think, **kwargs)
        # Reuse the KV cache only when the new prompt extends it token-for-token:
        # the linear-attention caches cannot be trimmed, so a diverged prefix means a
        # fresh cache. This skips re-prefilling the document on later tool steps.
        reuse = 0
        if (prompt_cache is not None and cached_ids is not None
                and len(ids) >= len(cached_ids)
                and ids[:len(cached_ids)] == cached_ids):
            reuse = len(cached_ids)
        else:
            prompt_cache = make_prompt_cache(model)
        seen = {}

        def _record(tokens, logits):
            seen["tokens"] = tokens
            return logits

        parts, shown, nchars, ntok = [], 0, 0, 0
        progress = Progress() if render else None
        for r in stream_generate(model, tok, ids[reuse:], max_tokens=args.max_tokens,
                                 sampler=sampler,
                                 logits_processors=[_record] + list(logits_processors or []),
                                 prompt_cache=prompt_cache,
                                 prefill_step_size=args.prefill_step_size):
            parts.append(r.text)
            nchars += len(r.text)
            ntok += 1
            if render:
                progress.update(nchars, ntok)
                continue
            text = "".join(parts)
            if "<tool_call>" in text:
                continue
            safe = max(0, len(text) - 12)
            if safe > shown:
                print(text[shown:safe], end="", flush=True)
                shown = safe
        if "tokens" in seen:
            cached_ids = ids[:reuse] + [int(t) for t in seen["tokens"].tolist()]
        else:
            prompt_cache = None
        text = "".join(parts)
        m = TOOL_CALL_RE.search(text)
        if not m or last:
            end = m.start() if m else len(text)
            if render:
                msg = f"生成完成，共 {end} 字"
                if ntok >= args.max_tokens:
                    msg += f"（已达上限 {args.max_tokens}，输入\"继续\"可接续）"
                progress.done(msg, ntok)
                emit_markdown(text[:end])
            elif end > shown:
                print(text[shown:end], end="", flush=True)
            return text[:end]
        before = text[:m.start()]
        if render:
            progress.clear()
            if before.strip():
                emit_markdown(before)
        elif len(before) > shown:
            print(before[shown:], end="", flush=True)
        name = m.group(1)
        params = dict(PARAM_RE.findall(m.group(2)))
        brief = params.get("query") or params.get("path") or params.get("name") or ""
        print(f"\n[调用 {name}: {brief}]", flush=True)
        result = execute_tool(name, params, names, workspace, args.search_results,
                              skills_root)
        call_id = f"call_{step + 1}"
        msgs.append({"role": "assistant", "content": before.strip(),
                     "tool_calls": [{"type": "function", "id": call_id,
                                     "function": {"name": name, "arguments": params}}]})
        # 不要改回"立即回答、不要再调用工具"：读完文件后还要能接着调 web_search
        suffix = ("已加载技能，请按技能说明继续处理；需要时可用工具读取文件。"
                  if name == "load_skill" else
                  "工具调用完成。如还需要读取文件或查最新信息可以继续调用工具，否则直接回答用户。")
        msgs.append({"role": "tool",
                     "content": suffix + "\n" + result,
                     "tool_call_id": call_id})
        final = before
    return final or "（工具调用次数已达上限）"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(ROOT / "model" / "checkpoint"))
    ap.add_argument("--slots", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=4096,
                    help="safety cap on generated tokens; the model stops by itself at EOS")
    ap.add_argument("--mode", choices=["aiistream", "direct"], default="aiistream")
    think = ap.add_mutually_exclusive_group()
    think.add_argument("--think", dest="think", action="store_true", help="enable reasoning (<think>)")
    think.add_argument("--nothink", dest="think", action="store_false", help="disable reasoning (default)")
    ap.set_defaults(think=False)
    ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--repetition-penalty", type=float, default=1.1)
    ap.add_argument("--repetition-context-size", type=int, default=64)
    ap.add_argument("--search", choices=["auto", "rag", "off"], default="auto",
                    help="web search: auto = model decides via web_search tool after reading files; "
                         "rag = pre-search once; off = disabled")
    ap.add_argument("--search-results", type=int, default=5)
    ap.add_argument("--prefill-step-size", type=int, default=8192,
                    help="tokens per prefill chunk; each long chunk reads all experts from "
                         "SSD (~18 GB), so bigger chunks mean fewer reads (default: 8192)")
    ap.add_argument("--files", action=argparse.BooleanOptionalAction, default=True,
                    help="enable list_dir/read_file/view_image tools (default: on; --no-files to disable)")
    ap.add_argument("--workspace", default=str(Path.cwd()),
                    help="directory the file tools may access (default: cwd)")
    ap.add_argument("--skills-dir", default=None,
                    help="folder with <skill>/SKILL.md files (default: .agents/skills or "
                         ".claude/skills under workspace, then ~/claude_ws/.agents/skills)")
    ap.add_argument("--preload-skill", default="caveman",
                    help="skill folder always injected into the system prompt "
                         "(default: caveman; pass empty string to disable)")
    ap.add_argument("--render", action=argparse.BooleanOptionalAction, default=True,
                    help="render markdown output in terminal (use --no-render for raw streaming)")
    args = ap.parse_args()
    workspace = Path(args.workspace).expanduser().resolve()
    skills_root = None
    if args.skills_dir:
        skills_root = Path(args.skills_dir).expanduser().resolve()
    else:
        for cand in (workspace / ".agents" / "skills", workspace / ".claude" / "skills",
                     Path.home() / "claude_ws" / ".agents" / "skills"):
            if scan_skills(cand):
                skills_root = cand.resolve()
                break
    preload = ""
    if args.preload_skill and skills_root:
        try:
            preload = load_skill_tool(skills_root, args.preload_skill)
        except Exception as e:
            print(f"(默认技能加载失败: {e})")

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
    session = None
    if sys.stdin.isatty() and sys.stdout.isatty():
        try:
            session = make_prompt_session()
        except ImportError:
            session = None
    print("ready. Ctrl+Enter 换行，Enter 提交；/clear or /reset clears context, /exit quits, "
          "/workspace <dir> sets file workspace, /skills <dir> sets skills folder"
          + (f" (current: {skills_root})" if skills_root else "") + ".\n")

    history = []
    files_enabled = args.files
    while True:
        try:
            if session is not None:
                sys.stdout.write("\x1b[>1u")
                sys.stdout.flush()
                try:
                    user = session.prompt("你> ").strip()
                finally:
                    sys.stdout.write("\x1b[<u")
                    sys.stdout.flush()
            else:
                user = read_question()
        except EOFError:
            break
        except KeyboardInterrupt:
            print()
            break
        if not user:
            continue
        if user in ("/exit", "/quit"):
            break
        if user in ("/reset", "/clear"):
            history.clear()
            print("(上下文已清空)\n")
            continue
        if user == "/workspace" or user.startswith("/workspace "):
            val = user[len("/workspace"):].strip()
            if not val:
                print(f"(当前工作区: {workspace}，文件工具: {'开' if files_enabled else '关'})\n")
                continue
            p = Path(val).expanduser()
            if not p.is_dir():
                print(f"(目录不存在: {p})\n")
                continue
            workspace = p.resolve()
            files_enabled = True
            print(f"(工作区已设为 {workspace}，文件工具已开启)\n")
            continue
        if user == "/skills" or user.startswith("/skills "):
            val = user[len("/skills"):].strip()
            if not val:
                if skills_root:
                    names = [folder for folder, _ in scan_skills(skills_root)]
                    print(f"(技能目录: {skills_root}，{len(names)} 个技能: "
                          f"{', '.join(names) or '无'})\n")
                else:
                    print("(未设置技能目录，用 /skills <dir> 指定)\n")
                continue
            p = Path(val).expanduser()
            if not p.is_dir():
                print(f"(目录不存在: {p})\n")
                continue
            skills_root = p.resolve()
            print(f"(技能目录已设为 {skills_root}，{len(scan_skills(skills_root))} 个技能)\n")
            continue

        highlight_question(user)
        history.append({"role": "user", "content": user})
        note = None
        if args.search == "rag":
            print("搜索中...", flush=True)
            try:
                note = rag_note(user, args.search_results)
            except Exception as e:
                print(f"(搜索失败: {e}，改为直接回答)", flush=True)

        tools = []
        if files_enabled:
            tools.extend(FILE_TOOLS)
            if skills_root and skills_root.is_dir():
                tools.append(SKILL_TOOL)
        # 不变量：是否联网必须在读完文件的同一工具循环里由模型最后决定，
        # 不要再加"读文件之前先路由判断要不要搜索"的前置步骤。
        if args.search == "auto":
            tools.extend(TOOLS)
        print("模型> ", end="", flush=True)
        if tools:
            reply = run_tool_turn(model, tok, history, args, sampler, logits_processors,
                                  tools=tools, workspace=workspace, note=note,
                                  render=args.render, skills_root=skills_root,
                                  preload=preload)
        else:
            sys_note = "\n\n".join(x for x in (
                "已默认加载技能，回答必须遵守以下说明：\n" + preload if preload else "",
                note or "") if x)
            msgs = history
            if sys_note:
                msgs = history[:-1] + [{"role": "system", "content": sys_note}, history[-1]]
            ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                          enable_thinking=args.think)
            out, nchars, ntok = [], 0, 0
            progress = Progress() if args.render else None
            for r in stream_generate(model, tok, ids, max_tokens=args.max_tokens, sampler=sampler,
                                     logits_processors=logits_processors,
                                     prefill_step_size=args.prefill_step_size):
                if not args.render:
                    print(r.text, end="", flush=True)
                out.append(r.text)
                nchars += len(r.text)
                ntok += 1
                if progress:
                    progress.update(nchars, ntok)
            reply = "".join(out)
            if args.render:
                msg = f"生成完成，共 {nchars} 字"
                if ntok >= args.max_tokens:
                    msg += f"（已达上限 {args.max_tokens}，输入\"继续\"可接续）"
                progress.done(msg, ntok)
                emit_markdown(reply)
        print("\n")
        history.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
