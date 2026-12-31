from __future__ import annotations

import json
import random
import re
import unicodedata
from collections.abc import Callable, Iterator
from itertools import pairwise
from typing import Any

from markdown_it import MarkdownIt

from .bounds import (
    DEFAULT_HEAD_CLEAN_MARKS,
    DEFAULT_TAIL_CLEAN_MARKS,
    DELAY_JITTER_SECONDS,
    MAX_SEGMENT_CHARS,
)
from .settings import Marks

# 属性必须是 name=value 的语法：<think about this> 是普通英文句子，不能吞掉后文。
_THINK_ATTR_NAME = r"[A-Za-z_:][A-Za-z0-9_.:-]*"
_THINK_ATTR_VALUE = r'"[^"]*"|\'[^\']*\'|(?:[^\s"\'=<>/`]|/(?!>))++'
_THINK_ATTRS = rf"(?:\s+{_THINK_ATTR_NAME}\s*=\s*(?:{_THINK_ATTR_VALUE}))*"
_THINK_TAG_TAIL_RE = re.compile(
    r"""</?think(?:ing)?(?=[\s/])(?:[^<>"']++|"[^"]*"|'[^']*')*(?:"[^"]*|'[^']*)?\Z""",
    re.IGNORECASE,
)
_THINK_TAG_PREFIXES = ("<thinking", "</thinking")
_THINK_PREFIX_LIMIT = max(map(len, _THINK_TAG_PREFIXES)) + 1
# 跨帧前缀和完整标签共用 IGNORECASE 的大小写规则，保留原文偏移。
_THINK_PREFIX_RE = re.compile(
    "|".join(name[:i] for name in _THINK_TAG_PREFIXES for i in range(1, len(name) + 1)),
    re.IGNORECASE,
)
_THINKING_TAG_RE = re.compile(
    r"<(?P<close>/)?(?P<name>think(?:ing)?)"
    rf"{_THINK_ATTRS}\s*(?P<selfclose>/)?>",
    flags=re.IGNORECASE,
)
_BLOCK_END_RE = re.compile(
    r" {0,3}(?:#{1,6}(?:[ \t]+[^\r\n]*)?|(?:\*[ \t]*){3,}|"
    r"(?:_[ \t]*){3,}|(?:-[ \t]*){3,})[ \t]*\r?"
)
_SETEXT_UNDERLINE_RE = re.compile(r" {0,3}(?:=+|-+)[ \t]*\r?")
_CONTAINER_START_RE = re.compile(
    r" {0,3}(?:>|[-+*](?:[ \t]+|$)|(?P<number>[0-9]{1,9})[.)](?:[ \t]+|$))"
)
_CODE_INDENT = 4
# 单引号可以跟在字符串前缀后，普通单词中的撇号不引入字符串。
_STRING_PREFIX_RE = re.compile(r"(?<!\w)[bfrtu]{0,2}\Z", re.IGNORECASE)
# 只筛选可能的代码缩进。容器标记后有空格时至少消耗一列，实际块归属由 Markdown-it 判定。
_CODE_INDENT_HINT_RE = re.compile(r" {4}|[\W\d]*?(?: {5}|\t)")
_LINE_ENDING = r"(?:\r\n?|\n)"
_LINE_BREAK_RE = re.compile(_LINE_ENDING)
# 帧首和反斜杠后的首个反引号单独判断转义，其余连续标记整段计数。
_PLAIN_PART_RE = re.compile(
    r"""[ \t]+|[^ \t\r\n'"`~\\]+|~+|(?<=[^\\])`+|.""", re.DOTALL
)
_TICK_RUN_RE = re.compile(r"(?<!\\)(\\*)(`+)")
_MARKDOWN_BLOCKS = MarkdownIt("commonmark").disable("inline")


def _markdown_blocks(text: str) -> list[tuple[str, int, int, int]]:
    """文本块的类型、字符区间，以及其最外层块的起点。"""
    offsets = [0, *(match.end() for match in _LINE_BREAK_RE.finditer(text)), len(text)]
    blocks = []
    root_start = 0
    for token in _MARKDOWN_BLOCKS.parse(text):
        if token.map is None:
            continue
        first, last = token.map
        # 顶层列表项可以独立解析；前面的同级项无需保留在后续上下文中。
        if token.level == 0 or (token.type == "list_item_open" and token.level == 1):
            root_start = offsets[first]
        if token.type not in {"inline", "fence", "code_block", "html_block"}:
            continue
        start, end = offsets[first], offsets[last]
        if token.type == "fence":
            if last - first > token.content.count("\n") + 1:
                end = start + len(text[start:end].rstrip("\r\n"))
            elif not text[end:].strip(" \t\r\n>"):
                # 流式中的容器前缀可能尚未到齐，先留在未闭合围栏内。
                end = len(text)
        blocks.append((token.type, start, end, root_start))
    return blocks


def _root_line_state(line: str, paragraph: bool | None) -> tuple[bool, bool | None]:
    # None 表示块边界，False 保留列表/引用的懒续行，True 才能接 Setext 下划线。
    if not line.strip():
        return False, None
    if _BLOCK_END_RE.fullmatch(line) or (
        paragraph is True and _SETEXT_UNDERLINE_RE.fullmatch(line)
    ):
        return True, None
    container = _CONTAINER_START_RE.match(line)
    if container and not (
        paragraph is True
        and container.group("number") is not None
        and int(container.group("number")) != 1
    ):
        return False, False
    return False, paragraph is not False


def _after_containers(text: str) -> str:
    pos = 0
    while prefix := _CONTAINER_START_RE.match(text, pos):
        pos = prefix.end()
    return text[pos:]


class SegmentationParseError(ValueError):
    """Raised when model output cannot be parsed into usable segments."""


class _ThinkingFilter:
    def __init__(self, *, mask: str = "", outer_tag: str = "") -> None:
        self.mask = mask
        self.outer_tag = outer_tag
        self.open_indents: list[int] = [0] if outer_tag else []
        self.indented_example_tail = ""
        self.thought: _ThinkingFilter | None = None
        self.after_thought: str | None = None
        self.indented_close = False
        self.pending_answer: list[str] | None = None
        self.tag: list[str] = []
        self._reset_markdown()

    def _reset_markdown(self) -> None:
        # 行首、行内代码和待定标签都指向同一份原文，保留跨帧的 CRLF。
        self.markdown: list[str] = []
        self.inline_start = 0
        self.inline_pending: int | None = None
        self.inline_ticks = 0
        self.fence: tuple[str, int] | None = None
        self.fence_header = False
        self.container_fence = ""
        self.marker = ""
        self.marker_length = 0
        self.marker_at_line_start = False
        self.escaped = False
        self.paragraph: bool | None = None
        self.needs_block_check = False
        self._start_line()

    def _start_line(self) -> None:
        self.line_start = len(self.markdown)
        # 裁剪已解析的块后，后续行的起点也可能回到 0。
        self.first_line = self.line_start == 0
        self.line_indent = 0
        self.at_line_start = True
        self.indented_line = False
        self.closing_fence = False
        self.code_quote = ""
        self.quoted_opens = 0
        # None 待判定，False 为已识别的正文，True 为代码行。
        self.code_line: bool | None = None

    def _emit(self, text: str, output: list[str]) -> None:
        if self.inline_pending is None and not self.open_indents:
            target = self.pending_answer if self.pending_answer is not None else output
            target.append(text)

    def _hide(self, length: int, output: list[str]) -> None:
        if self.mask:
            self._emit(self.mask * length, output)

    def _keep_block(self, source: str, start: int, root: int) -> None:
        # 保留容器前缀和末行，中间已确认的代码无需重扫。
        if start < self.line_start:
            first_end = _LINE_BREAK_RE.search(source, start).end()
            del self.markdown[first_end : self.line_start]
            self.line_start = first_end
        del self.markdown[:root]
        self.line_start -= root

    def _release_inline(self, output: list[str], *, literal: bool) -> None:
        start = self.inline_pending
        if start is None:
            return
        self.inline_pending = None
        pending = "".join(self.markdown[start:])
        if literal and self.fence is None and self.inline_start < self.line_start:
            source = "".join(self.markdown)
            # 反引号不能跨越列表、引用或标题的块边界。
            for kind, begin, end, root in _markdown_blocks(source):
                if (
                    kind == "inline"
                    and begin <= self.inline_start
                    and end == len(source)
                ):
                    self._keep_block(source, begin, root)
                    break
            else:
                literal = False
        if literal:
            self._emit(pending, output)
            return

        # 未配对的反引号按正文回放，尾文只识别确实闭合的行内代码。
        del self.markdown[start:]
        if self.line_start > start:
            prefix = "".join(self.markdown)
            self.line_start = max(prefix.rfind("\n"), prefix.rfind("\r")) + 1
        self.code_line = False
        output.append(self.feed(pending, complete_inline=True))

    def _finish_marker(self, output: list[str]) -> None:
        if not self.marker:
            return
        marker, length = self.marker, self.marker_length
        self.marker = ""
        if length >= 3:
            self.needs_block_check = True
        if self.fence is not None:
            char, width = self.fence
            if not self.fence_header:
                self.closing_fence = (
                    self.marker_at_line_start and marker == char and length >= width
                )
                return
            if char != "`" or marker != "`":
                return
            # 开围栏的说明里出现反引号时，按行内代码处理。
            self.fence = None
            self.fence_header = False
            self.inline_ticks = self.inline_ticks or width
        elif self.marker_at_line_start and length >= 3:
            self.fence = marker, length
            self.fence_header = True
        elif marker != "`":
            return

        if self.fence_header or not self.inline_ticks:
            self.inline_start = len(self.markdown) - length
            if not self.fence_header:
                self.inline_ticks = length
        elif length == self.inline_ticks:
            self.inline_ticks = 0
            self._release_inline(output, literal=True)
            self.marker = ""

    def _check_container_fence(self, line: str, paragraph: bool | None) -> None:
        # 容器前缀遮住了开围栏，缩进闭围栏不能再开一个代码块。
        if self.container_fence:
            marker = line.lstrip(" \t>").rstrip(" \t")
            if marker.startswith(self.container_fence) and not marker.strip(marker[0]):
                self.container_fence = ""
                self.closing_fence = True
        elif self.fence is None and paragraph is False:
            tail = _after_containers(line)
            if tail != line and (opening := _FENCE_RE.match(tail)):
                self.container_fence = opening["fence"]

    def _newline(self, raw: str, output: list[str]) -> None:
        line = "".join(self.markdown[self.line_start :])
        block_end, paragraph = _root_line_state(line, self.paragraph)
        # 回放删去标签后，已确认的正文续行仍属于原段落。
        if self.code_line is False and not self.at_line_start and paragraph is None:
            block_end, paragraph = False, self.paragraph is not False
        if self.open_indents and self.needs_block_check:
            self._check_container_fence(line, paragraph)
        if self.fence_header:
            self.inline_ticks = 0
            # 围栏会中断上一段行内代码，只把开围栏之后的标签当作示例。
            if (
                self.inline_pending is not None
                and self.inline_pending < self.inline_start
            ):
                self.fence = None
                self.fence_header = False
                self._release_inline(output, literal=False)
                self._finish_marker(output)
            else:
                self._release_inline(output, literal=True)
            self.fence_header = False
        if self.closing_fence or (not self.fence and (self.at_line_start or block_end)):
            self.fence = None
            self.inline_ticks = 0
            self._release_inline(output, literal=False)
        if self.thought is not None:
            return

        self._emit(raw, output)
        self.markdown.append(raw)
        if (
            self.inline_ticks
            or (self.indented_line and not self.at_line_start)
            or (self.code_line and not self.fence)
        ):
            self.needs_block_check = True
        self.paragraph = (
            None
            if self.at_line_start
            or self.indented_line
            or self.closing_fence
            or self.fence
            else paragraph
        )
        # 行尾未配对引号中的开标签按本行缩进参与嵌套。
        if self.quoted_opens:
            self.open_indents.extend([self.line_indent] * self.quoted_opens)
        self._start_line()

    def _write_plain(self, text: str, output: list[str]) -> None:
        if self.thought is not None:
            self.thought._write_plain(text, [])
            self._hide(len(text), output)
            return
        if self.indented_close and not text.isspace():
            self.indented_close = False
        if self.after_thought is not None:
            rest = text if _FENCE_RE.match(text) else text.lstrip(" \t")
            self._hide(len(text) - len(rest), output)
            if not rest:
                return
            self.after_thought = None
            text = rest

        for part in _PLAIN_PART_RE.finditer(text):
            raw = part[0]
            char = raw[0]
            if self.marker and self.marker != char:
                self._finish_marker(output)
            if self.marker:
                self.marker_length += len(raw)
            elif (
                char in "`~"
                and (not self.indented_line or self.open_indents)
                and (not self.escaped or char == "~" or self.inline_ticks or self.fence)
            ):
                self.marker = char
                self.marker_length = len(raw)
                self.marker_at_line_start = self.at_line_start and (
                    self.line_indent < _CODE_INDENT or bool(self.open_indents)
                )
            elif not raw.isspace():
                self.closing_fence = False
            if char in "\r\n" and self.thought is None:
                self.escaped = False
                if char == "\n" and self.markdown and self.markdown[-1] == "\r":
                    self._emit(raw, output)
                    self.markdown.append(raw)
                    self.line_start += 1
                else:
                    self._newline(raw, output)
                if self.thought is None:
                    continue
            if self.thought is not None:
                self._write_plain(text[part.start() :], output)
                return
            if self.at_line_start and char in " \t":
                offset = self.line_indent % _CODE_INDENT
                self.line_indent += (
                    len((" " * offset + raw).expandtabs(_CODE_INDENT)) - offset
                )
                self.indented_line = (
                    self.paragraph is None
                    and self.line_indent >= _CODE_INDENT
                    and not self.fence
                    and not self.inline_ticks
                )
            else:
                self.at_line_start = False
            if self.open_indents and char in "\"'" and not self.escaped:
                if char == self.code_quote:
                    self.code_quote = ""
                    self.quoted_opens = 0
                elif not self.code_quote and (
                    char == '"' or _STRING_PREFIX_RE.search("".join(self.markdown[-3:]))
                ):
                    self.code_quote = char
            self.escaped = char == "\\" and not self.escaped
            self._emit(raw, output)
            self.markdown.extend(raw)

    def _handle_tag(
        self, tag: re.Match[str], output: list[str], complete_inline: bool
    ) -> None:
        candidate = tag[0]
        closing = bool(tag["close"])
        scanner = self.thought or self
        if self.thought:
            scanner._finish_marker([])
        elif not closing and self.needs_block_check and not self.code_line:
            line = "".join(self.markdown[self.line_start :])
            if line.rstrip(" \t").endswith(("```", "~~~")):
                # 闭围栏紧邻思考标签时，较短的内层围栏仍属于代码。
                prefix = "".join(self.markdown)
                if any(
                    kind == "fence" and end == len(prefix)
                    for kind, _, end, _ in _markdown_blocks(prefix + "\n")
                ):
                    output.append(self.end_block())

        if scanner._tag_in_code(tag, complete_inline):
            self._write_plain(candidate, output)
            return
        if self.indented_close and not closing:
            self.pending_answer = []
            self.indented_close = False
        self._hide(len(candidate), output)
        if tag["selfclose"]:
            return
        if not self.thought:
            if not closing:
                # 连续思考块中的缩进由新块按原文解析。
                self.after_thought = None
                self.thought = _ThinkingFilter(outer_tag=tag["name"])
            elif self.pending_answer is not None:
                if self.mask:
                    output.append(self.mask * sum(map(len, self.pending_answer)))
                self.pending_answer = None
            return

        if not closing:
            scanner.open_indents.append(scanner.line_indent)
        else:
            scanner.open_indents.pop()
            if (
                scanner.indented_example_tail
                and len(scanner.open_indents) == 1
                and re.fullmatch(scanner.outer_tag, tag["name"], re.IGNORECASE)
                and scanner.line_start == len(scanner.markdown)
                and re.match(
                    scanner.indented_example_tail,
                    _LINE_BREAK_RE.sub("\n", "".join(scanner.markdown)),
                )
            ):
                # 等后续外层闭标签确认缩进块里的开标签是否为示例。
                scanner.open_indents.pop()
                self.pending_answer = []
            scanner.indented_example_tail = ""
        if scanner.open_indents:
            scanner._reset_markdown()
        else:
            self.thought = None
            self.after_thought = "" if self.at_line_start else None
            self.indented_close = (
                scanner.first_line
                and scanner.indented_line
                and self.pending_answer is None
            )

    def _code_literal(self, tag: re.Match[str]) -> bool:
        if not (self.open_indents and self.indented_line):
            if self.inline_pending is None:
                self.inline_ticks = 0
            return True
        if self.inline_ticks or self.fence or self.container_fence:
            return True
        if self.code_quote:
            if not tag["close"]:
                self.quoted_opens += 1
            elif self.quoted_opens:
                self.quoted_opens -= 1
            return True
        # 缩进区也允许嵌套，更深处的闭标签仍是代码示例。
        return (
            not self.first_line
            and bool(tag["close"])
            and self.line_indent > self.open_indents[-1]
        )

    def _tag_in_code(self, tag: re.Match[str], complete_inline: bool) -> bool:
        if self.open_indents and tag["selfclose"]:
            return False
        candidate = tag[0]
        if self.code_line and not _LINE_BREAK_RE.search(candidate):
            return self._code_literal(tag)
        # 已确认的顶层围栏只需等闭围栏，容器里的围栏仍逐行检查边界。
        if self.fence and not self.fence_header and not self.needs_block_check:
            return True

        defer = not self.open_indents and not complete_inline
        if (
            self.code_line is None
            and not self.needs_block_check
            and (self.paragraph is not True or self.line_indent < _CODE_INDENT)
        ):
            line = "".join(self.markdown[self.line_start :])
            self.needs_block_check = bool(_CODE_INDENT_HINT_RE.match(line))
            if line[:1].isalpha():
                self.code_line = False
        if self.needs_block_check or self.fence or self.indented_line:
            position = len(self.markdown)
            source = "".join(self.markdown) + candidate
            for kind, start, end, root in _markdown_blocks(source):
                if start <= position < end and (end == len(source) or tag["close"]):
                    break
            else:
                kind, start, root = None, 0, 0
            # 只有顶层缩进参与思考嵌套，引用和列表内的缩进按整块示例保留。
            self.indented_line = kind == "code_block" and bool(
                _INDENTED_LINE_RE.match(source, root)
            )
            self.code_line = kind == "code_block" or (
                kind == "fence" and start < self.line_start
            )
            if self.code_line or (kind == "fence" and self.open_indents):
                literal = self._code_literal(tag)
                if (
                    not literal
                    and len(self.open_indents) == 1
                    and not tag["close"]
                    and not self.at_line_start
                    and 0 < start == self.line_start
                ):
                    # 仅行内示例可紧接顶格闭标签，独占一行的开标签按嵌套处理。
                    blank_before = re.search(
                        r"\n[ \t]*\n\Z", _LINE_BREAK_RE.sub("\n", source[:start])
                    )
                    tail = r"(?:[ \t][^\n]*)?" if blank_before else r"[ \t]*"
                    gap = r"\n(?:[ \t]*\n)+ {0,3}(?:\S|\Z)"
                    self.indented_example_tail = r"[ \t]*\n\Z|" + tail + gap
                if self.inline_pending is None:
                    self._keep_block(source, start, root)
                if self.code_line and kind == "fence" and start == root and self.fence:
                    self.needs_block_check = False
                return literal

            self.needs_block_check = kind == "fence" and self.fence is not None
            if kind != "fence":
                self.fence = None
                self.fence_header = False
            if kind == "inline" and (
                self.open_indents or (defer and self.inline_pending is None)
            ):
                # 仅重建当前段落的反引号，排除已结束的块和容器缩进。
                content = source[start:position]
                self.inline_ticks = 0
                if "`" in content:
                    for run in _TICK_RUN_RE.finditer(content):
                        width = len(run[2])
                        if not self.inline_ticks:
                            self.inline_ticks = width - len(run[1]) % 2
                            self.inline_start = (
                                start - root + run.end() - self.inline_ticks
                            )
                        elif width == self.inline_ticks:
                            self.inline_ticks = 0
                    del self.markdown[:root]
                    self.line_start -= root
                else:
                    self._keep_block(source, start, root)
            elif kind == "inline" and complete_inline:
                self._keep_block(source, start, root)
            elif self.inline_start < start and not defer:
                self.inline_ticks = 0

        if not self.inline_ticks and not self.fence_header:
            return False
        if not self.fence_header and self.inline_start >= self.line_start:
            self.code_line = False
        if defer and self.inline_pending is None:
            self.inline_pending = len(self.markdown)
        return True

    def _closed_inline(self, text: str) -> Iterator[re.Match[str]]:
        if "`" not in text:
            return
        # 首个待定标签之前可能已有开反引号。只在同一 Markdown 块内配对。
        offset = len(self.markdown)
        source = "".join(self.markdown) + text
        for kind, start, end, _ in _markdown_blocks(source):
            if kind == "inline" and end > offset:
                yield from _INLINE_CODE_RE.finditer(source, start, end)

    def feed(self, text: str, *, complete_inline: bool = False) -> str:
        output: list[str] = []
        if self.after_thought:
            text = self.after_thought + text
            self.after_thought = ""
        if self.tag:
            self.tag.append(text)
            # 名称已确定后，等遇到标签边界再拼接跨帧属性。
            if (
                not complete_inline
                and len(self.tag[0]) >= _THINK_PREFIX_LIMIT
                and "<" not in text
                and ">" not in text
            ):
                return ""
            text, self.tag = "".join(self.tag), []
        if complete_inline:
            offset = len(self.markdown)
            spans = self._closed_inline(text)
            span = next(spans, None)
        pos = 0
        while (start := text.find("<", pos)) >= 0:
            if start > pos:
                self._write_plain(text[pos:start], output)
            if self.marker:
                self._finish_marker(output)
            self.escaped = False
            self.closing_fence = False
            tag = _THINKING_TAG_RE.match(text, start)
            if tag is None:
                # 未完成的标签留到下一帧。尾文中的残缺属性按正文处理，从下一个 < 继续。
                if not complete_inline and (
                    _THINK_TAG_TAIL_RE.match(text, start)
                    or _THINK_PREFIX_RE.fullmatch(text, start)
                ):
                    self.tag = [text[start:]]
                    break
                self._write_plain("<", output)
                pos = start + 1
                continue

            if complete_inline:
                position = offset + start
                while span is not None and position >= span.end():
                    span = next(spans, None)
                self.inline_ticks = (
                    len(span["fence"]) if span and position >= span.start("code") else 0
                )
            self._handle_tag(tag, output, complete_inline)
            pos = tag.end()
        else:
            tail = text[pos:]
            # 围栏可能逐字到达，四列缩进已足以排除开围栏。
            if (
                self.after_thought is not None
                and not complete_inline
                and re.fullmatch(r"[ \t]+| {1,3}(?:`{1,2}|~{1,2})", tail)
            ):
                self.after_thought = tail[:_CODE_INDENT] if tail.isspace() else tail
                self._hide(len(tail) - len(self.after_thought), output)
            elif tail:
                self._write_plain(tail, output)
        return "".join(output)

    def flush_pending(self) -> str:
        output = []
        if self.tag or self.after_thought:
            output.append(self.feed("", complete_inline=True))
        self._finish_marker(output)
        if self.fence_header:
            self.fence = None
            self.fence_header = False
        self.inline_ticks = 0
        self._release_inline(output, literal=False)
        return "".join(output)

    def end_block(self) -> str:
        # 思考和半个标签可跨帧，正文的 Markdown 到此结束。
        tag, self.tag = self.tag, []
        output = self.flush_pending()
        self.tag = tag
        self._reset_markdown()
        return output

    def finish(self) -> str:
        output = self.flush_pending()
        self.thought = None
        if self.pending_answer is not None:
            output += "".join(self.pending_answer)
            self.pending_answer = None
        return output


BRACKET_PAIRS: tuple[tuple[str, str], ...] = (
    ("（", "）"),
    ("(", ")"),
    ("【", "】"),
    ("[", "]"),
)
_CLOSING_BRACKETS = dict(BRACKET_PAIRS)
_OPEN_BRACKET_RE = re.compile("[" + re.escape("".join(_CLOSING_BRACKETS)) + "]")
STRONG_BOUNDARY_MARKS = "。？！~…!?"
WEAK_BOUNDARY_MARKS = "，,；;、 "
_CLOSING_BOUNDARY_MARKS = "”’」』）】》〉〕］｝)]}"
_BOUNDARY_PERIODS_RE = re.compile(r"(?<=\S)。+")
# 只从数字串起点扫描，避免纯数字长串在每个位置重复回溯。
_NUMBER_RE = re.compile(r"(?<!\d)(?:\d+(?:[.,:：]\d+)*|\.\d+)")
_DRIVE_LETTER = r"(?<![A-Za-z0-9_])[A-Za-z]"
_FILE_EXTENSION = r"\.[\w-]+"
# 扩展名只取 ASCII，避免吞掉后续中文。报告(1).pdf 中的括号也属于文件名。
_ASCII_EXTENSION_RE = re.compile(rf"(?a:{_FILE_EXTENSION})")
# 正文紧贴文件名时一起核对，边界不明时回退到本地分段。
_FILENAME_STEM_RE = re.compile(r"(?<![\w-])[\w-]++(?:\.[0-9]++)?(?=\.[0-9]*[A-Za-z])")
_FILENAME_NOTE = r"[ \u3000]*+[\w-][\w. \u3000-]*+"
_PAREN_FILENAME_RE = re.compile(
    rf"(?<![\w-])[\w-]++(?:[ \u3000]*+(?:\({_FILENAME_NOTE}\)|（{_FILENAME_NOTE}）))++"
    rf"{_ASCII_EXTENSION_RE.pattern}"
)
_FILENAME_BOUNDARY_RE = re.compile(
    rf"(?<=[\w-])(?={_FILE_EXTENSION})|(?<=[\w-]\.)(?=[\w-])"
    r"|(?<=[/\\])(?=\.\w)|(?<=[/\\]\.)(?=\w)"
    r"|(?<=\.)(?=\.?[/\\])"
    rf"|(?<={_DRIVE_LETTER})(?=:[/\\])|(?<={_DRIVE_LETTER}:)(?=[/\\])"
    # 单个点可能是 .5 或 .flower 的开头，连续句点仍按段尾标点清理。
    r"|(?<=\.)(?<!\.\.)(?=\w)"
)
# 硬切还要保留词内冒号和段尾逗号，模型可在这些标点处分段。
_HARD_CUT_BOUNDARY_RE = re.compile(
    _FILENAME_BOUNDARY_RE.pattern
    + r"|(?<=[\w-])(?=[:：][\w-])|(?<=[\w-][,:：])(?=[\w-])"
)
SENTENCE_BOUNDARY_RE = re.compile(
    rf"[^{re.escape(STRONG_BOUNDARY_MARKS)}\n]+[{re.escape(STRONG_BOUNDARY_MARKS)}]*",
)


_VARIATION_SELECTORS = "\ufe0e\ufe0f"
# 聊天中常用作空格的韩文填充符和空白盲文，Unicode 将它们归为字母或符号。
_BLANK_FILLERS = "\u3164\uffa0\u2800"
# 图片、相对路径、小数和 dotfile 的前缀属于正文。
_HEAD_CONTENT_RE = re.compile(r"!\[|\.{1,2}[/\\]|\.\w|" + _NUMBER_RE.pattern)


def _clean_transparent(char: str) -> bool:
    """Whitespace and non-printing marks that may sit between removable marks."""
    return (
        char.isspace()
        or char in _BLANK_FILLERS
        or unicodedata.category(char) in {"Cf", "Mn", "Me"}
    )


def _mark_entries(marks: Marks) -> tuple[str, ...]:
    return tuple(sorted(dict.fromkeys(filter(None, marks)), key=len, reverse=True))


def _crossing_mark(
    text: str, start: int, cut: int, marks: tuple[str, ...]
) -> tuple[int, str] | None:
    """只匹配切点两侧都有字符的完整清理项。"""
    for mark in marks:
        reach = len(mark) - 1
        pos = text.find(mark, max(start, cut - reach), cut + reach)
        if pos >= 0:
            return pos, mark
    return None


def _tail_entry_start(
    text: str, end: int, entries: tuple[str, ...], limit: int
) -> int | None:
    for entry in entries:
        if text.endswith(entry, limit, end):
            return end - len(entry)
    return None


def _scan_tail(
    text: str, entries: tuple[str, ...], protected_prefix: int = 0
) -> tuple[int, str]:
    """从右端最长匹配，返回清理区间的起点和其中应保留的间隔。"""
    entries = tuple(entry for entry in entries if not _clean_transparent(entry[0]))
    kept: list[str] = []
    start = last_match = len(text)
    while start > protected_prefix:
        mark_start = _tail_entry_start(text, start, entries, protected_prefix)
        # 先匹配含变体选择符的完整条目，一串选择符只整体跳过一次。
        if mark_start is None and (
            start == last_match or text[start] not in _VARIATION_SELECTORS
        ):
            end = start
            while end > protected_prefix and text[end - 1] in _VARIATION_SELECTORS:
                end -= 1
            if end < start:
                mark_start = _tail_entry_start(text, end, entries, protected_prefix)
        if mark_start is not None:
            if start < last_match:
                kept.append(text[start:last_match].lstrip(_VARIATION_SELECTORS))
            start = last_match = mark_start
            continue
        if _clean_transparent(text[start - 1]):
            start -= 1
            continue
        break
    if last_match == len(text):
        return last_match, ""
    return start, text[start:last_match] + "".join(reversed(kept))


def _protected_tail_prefix(
    text: str,
    spans: list[tuple[int, int]],
    marks: Marks,
) -> int:
    """Last protected offset, allowing sentence punctuation after a table or URL."""
    if not spans:
        return 0
    start, end = spans[-1]
    atom = text[start:end]
    trimmed, _ = _scan_tail(atom, _mark_entries(marks))
    if trimmed == len(atom):
        return end
    if re.match(r" {0,3}\|", atom):
        rows = atom[:trimmed].rstrip().split("\n")
        # 流式帧可能停在单元格开头，末行竖线未齐时标点仍在表内。
        if rows[-1].endswith("|") and rows[-1].count("|") >= rows[0].count("|"):
            return start + trimmed
        return end
    if _url_spans(atom) != [(0, len(atom))]:
        return end
    if not atom[trimmed:].strip("."):
        return start + trimmed
    # 只放开填充空白后的句末逗号和句点，链接内部的填充字符仍属于路径。
    protected_end = end
    for index in reversed(range(start + trimmed, end)):
        char = text[index]
        if char in _BLANK_FILLERS:
            protected_end = index + 1
        elif char not in ".," and not _clean_transparent(char):
            break
    return protected_end


def has_visible_text(text: str) -> bool:
    """Combining marks and format characters alone do not make a visible message."""
    return any(char.isprintable() and not _clean_transparent(char) for char in text)


def clean_segment_head(
    text: str,
    marks: Marks = DEFAULT_HEAD_CLEAN_MARKS,
    *,
    protected_start: int | None = None,
    keep_spaces: bool = False,
) -> str:
    entries = _mark_entries(marks)
    start = 0
    while start < len(text) and _clean_transparent(text[start]):
        start += 1
    if protected_start is None:
        if not text.startswith(entries, start):
            return text
        spans = mask_uncuttable_spans(text, open_tails=True)
        protected_start = spans[0][0] if spans else len(text)
    limit = min(protected_start, len(text))
    end = start
    while end < limit:
        if _clean_transparent(text[end]):
            end += 1
            continue
        mark = next((m for m in entries if text.startswith(m, end, limit)), None)
        if not mark or _HEAD_CONTENT_RE.match(text, end):
            break
        end += len(mark)
    if end == start:
        return text
    # 流式续段保留词间空白，换行后的缩进始终保留。
    formatting = []
    for char in text[start:end]:
        if char in "\r\n":
            keep_spaces = True
        if unicodedata.category(char) == "Cf" or (keep_spaces and char.isspace()):
            formatting.append(char)
    return text[:start] + "".join(formatting) + text[end:]


def clean_segment_tail(
    text: str,
    marks: Marks = DEFAULT_TAIL_CLEAN_MARKS,
    *,
    protected_prefix: int | None = None,
) -> str:
    entries = _mark_entries(marks)
    start, kept = _scan_tail(text, entries, protected_prefix or 0)
    if protected_prefix is None and start < len(text):
        spans = mask_uncuttable_spans(text, open_tails=True)
        if spans and spans[-1][1] > start:
            # 仅当匹配跨进代码或链接，才在保护区外重选完整条目。
            limit = _protected_tail_prefix(text, spans, marks)
            if start < limit:
                start, kept = _scan_tail(text, entries, limit)
    # 流式平台会拼接各段，换行和缩进仍须保留。
    return text[:start] + kept


def _strip_single_trailing_period(
    text: str, start: int = 0, end: int | None = None
) -> str:
    """按原文判断段尾，硬切可能把连续句号拆到不同段。"""
    if end is None:
        end = len(text)
    if (
        text.endswith("。", 0, end)
        and not text.endswith("。。", 0, end)
        and not text.startswith("。", end)
    ):
        end -= 1
    return text[start:end]


# 尾部不能用 \S+：中文不加空格，URL 后面的句读符和整段正文会被当成 URL 一起
# 遮掉，那一行就再也切不动。中文若紧贴 URL（无句读/空白）则一起被遮，不切也不丢字。
_URL_SCHEME_MAX_CHARS = 32
_URL_SCHEME_EXTRA = r"0-9+.\-"
_URL_SCHEME_CHAR = rf"[A-Za-z{_URL_SCHEME_EXTRA}]"
_URL_SCHEME = rf"[A-Za-z]{_URL_SCHEME_CHAR}{{0,{_URL_SCHEME_MAX_CHARS - 1}}}"
# 流式预判从连续串的首个字母开始，避免把长英文串的末尾反复当成新协议。
_URL_SCHEME_PREFIX_RE = re.compile(
    rf"(?<!{_URL_SCHEME_CHAR})[{_URL_SCHEME_EXTRA}]*"
    rf"(?P<name>{_URL_SCHEME})(?P<delimiter>://|(?::/?)?\Z)"
)
# 右括号由 _url_spans 按路径内的左括号配平，外层括号留给分段。
_URL_TAIL_RE = re.compile(r"[^\s<>\"'\u3000-\u303f\uff00-\uffef\ue000-\ue001)]+")
_URL_RE = re.compile(_URL_SCHEME + "://" + _URL_TAIL_RE.pattern)
_URL_MASK_RE = re.compile("\ue000(\\d+)\ue001")
# 围栏代码块整块不可切：行 stage 会逐行拆开并 strip 掉缩进，括号 stage 会把代码里的
# () 当成结构拆开。未闭合的围栏按「到文本末尾」处理。
# 闭围栏长度不得短于开围栏：否则 ```` 块里的内层 ``` 会被当成闭合，整块仍被拆碎。
_FENCE_RE = re.compile(
    r"^[ ]{0,3}(?P<fence>(?P<ticks>`{3,})|~{3,})"
    r"(?(ticks)(?!`)(?![^\n]*`)|(?!~))"
    r".*?(?:^[ ]{0,3}(?P=fence)(?(ticks)`*|~*)[ \t]*(?=\r?$)|\Z)",
    flags=re.DOTALL | re.MULTILINE,
)
_INDENTED_LINE_RE = re.compile(
    r"(?: {4}| {0,3}\t)(?![ \t\r]*(?:\n|\Z))[^\n\ue000-\ue001]*"
)


# markdown 表格：连续的「行首到行尾都是一个竖线对」的行算一张表。逐行拆开会把
# 一张表拆成 N 条消息，行内的「。」还会把它切成两半、留下一条只有 `|` 的碎片。
# 只认首尾都有竖线的形态：省掉尾竖线的写法与正文里的 `a | b` 无法区分。
# 尾部那一支吃「缓冲区最后一行还没收到行尾竖线」的形态——流式下 chunk 边界必然
# 产生它，不并进同一张表的话那行的句号就是切点。`\r` 要单独放进字符类：MULTILINE
# 的 `$` 停在 `\n` 之前，CRLF 文本的行尾是 `\r`，不认就整张表漏遮。
_TABLE_RE = re.compile(
    r"(?:(?:^[ \t]*\|[^\n\ue000-\ue001]*\|[ \t\r]*$\n)+"
    r"(?:^[ \t]*\|[^\n\ue000-\ue001]*\Z)?"
    r"|^[ \t]*\|[^\n\ue000-\ue001]*\Z)",
    flags=re.MULTILINE,
)

# 行内代码以相同长度的反引号包裹，可跨段内换行；空行结束当前段落。
# 转义只影响开标记的首个反引号；代码内的反斜杠不能转义闭标记。
_INLINE_CODE_END = r"(?<!`)(?P=fence)(?!`)"
_INLINE_CODE = (
    r"(?<![\\`])(?:\\\\)*(?:\\`)?(?P<code>(?P<fence>`+)(?!`)"
    rf"(?:(?!{_INLINE_CODE_END}|\n[ \t\r]*\n)[^\ue000-\ue001])"
)
_INLINE_CODE_RE = re.compile(_INLINE_CODE + "+?" + _INLINE_CODE_END + ")")
_INLINE_CODE_OPEN_TAIL_RE = re.compile(_INLINE_CODE + r"*\Z)")
_INLINE_CODE_STREAM_RE = re.compile(_INLINE_CODE + rf"*(?:{_INLINE_CODE_END}|\Z))")

# 平铺链接保留宽松匹配，含嵌套标签时以配平的真实右括号为准。
_MD_LABEL = r"\[[^\]\n]{0,200}"
_MD_LINK_RE = re.compile(_MD_LABEL + r"\]\([^)\s]{0,2048}(?:\s+[^)\n]{0,200})?\)")
_MD_LINK_OPEN_TAIL_RE = re.compile(_MD_LABEL + r"(?:\]\([^)\n]{0,300})?\Z")
_FOOTNOTE_RE = re.compile(r"\[\^\d+\]")
# 图片从未转义的 ! 开始，成对的反斜杠仍属于前文。
_LINK_BRACKET_RE = re.compile(r"(?<!\\)(?:\\\\)*(?P<image>!\[)|[\[\]\n]")
# 标题两端的空白不计入长度，超限时在本地停止，避免反复搜到末行的右括号。
_LINK_TITLE_RE = re.compile(r"[^\S\r\n]++[^)\r\n]{0,200}+[^\S\r\n]*+\)")


def _markdown_link_end(
    text: str, start: int, ends: dict[int, int | None]
) -> int | None:
    """一次扫描记录各层链接的结束位置，未闭合的内层也只扫描一次。"""
    if start in ends:
        return ends[start]
    max_chars = 20_000
    index = start
    depth = 0
    limit = min(len(text), start + max_chars)
    pending = {0: start}
    end = None
    while index < limit:
        char = text[index]
        if char in "\r\n":
            break
        if char == "\\":
            index += 2
            continue
        if char == "(":
            depth += 1
            if text[index - 1] == "]":
                # 外层失败后还会尝试内层，每个候选从自己的起点计算长度上限。
                pending[depth] = index + 1
                limit = min(len(text), index + 1 + max_chars)
        elif char == ")":
            if depth == 0:
                end = index + 1
                break
            if depth in pending:
                inner = pending.pop(depth)
                ends[inner] = index + 1 if index - inner < max_chars else None
            depth -= 1
        elif char.isspace():
            if title := _LINK_TITLE_RE.match(text, index):
                end = title.end()
            break
        index += 1

    # 标题或非法字符会同时结束所有尚未闭合的候选。
    for inner in pending.values():
        ends[inner] = end if index - inner < max_chars else None
    return ends[start]


def _markdown_link_spans(text: str, open_tails: bool) -> list[tuple[int, int]]:
    if not open_tails and "](" not in text and "[^" not in text:
        return []

    # 标签不能跨行。按起点从外向内检查，外层未闭合时仍可保护内层链接。
    spans: list[tuple[int, int]] = []
    stack: list[int] = []
    candidates: list[tuple[int, int]] = []
    nested_labels = False
    for match in _LINK_BRACKET_RE.finditer(text):
        if match[0].endswith("["):
            if stack:
                nested_labels = True
            stack.append(match.start("image") if match["image"] else match.start())
        elif match[0] == "\n":
            stack.clear()
        elif stack:
            # 帧尾的 ] 后面可能紧跟 (，先保留完整标签的起点。
            if open_tails and match.end() == len(text):
                break
            start = stack.pop()
            if text.startswith("(", match.end()):
                candidates.append((start, match.end() + 1))
            elif _FOOTNOTE_RE.fullmatch(text, start, match.end()):
                spans.append((start, match.end()))

    if not nested_labels:
        spans.extend(m.span() for m in _MD_LINK_RE.finditer(text))
        if open_tails:
            spans.extend(m.span() for m in _MD_LINK_OPEN_TAIL_RE.finditer(text))

    ends: dict[int, int | None] = {}
    last_close = text.rfind(")")
    skip_until = 0
    for start, dest in sorted(candidates):
        if start < skip_until or dest > last_close:
            continue
        if end := _markdown_link_end(text, dest, ends):
            spans.append((start, end))
            skip_until = end
    if open_tails:
        if stack:
            spans.append((stack[0], len(text)))
        if candidates:
            start, dest = candidates[-1]
            if dest > text.rfind("\n") and _markdown_link_end(text, dest, ends) is None:
                spans.append((start, len(text)))
    return spans


def _url_spans(text: str) -> list[tuple[int, int]]:
    """URL spans with balanced closing parentheses, as in Markdown link paths."""
    spans: list[tuple[int, int]] = []
    for match in _URL_RE.finditer(text):
        start, end = match.span()
        balance = text.count("(", start, end)
        while balance and text.startswith(")", end):
            balance -= 1
            end += 1
            if tail := _URL_TAIL_RE.match(text, end):
                balance += text.count("(", end, tail.end())
                end = tail.end()
        spans.append((start, end))
    return spans


def _merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def mask_uncuttable_spans(
    text: str, *, open_tails: bool = False
) -> list[tuple[int, int]]:
    """扫描代码、表格与链接，返回原文中的不可切区间。

    ``open_tails`` 供流式路径使用：缓冲区末尾未闭合的行内代码与 Markdown 链接
    也按整块处理，否则分块到达时切点会落进链接或反引号内部。本地原子替换、
    内容校验与流式边界共用此扫描。
    """
    # 引用和列表内部也可能出现缩进代码，缩进标记要查全文。
    code = any(mark in text for mark in ("`", "~~~", "    ", "\t"))
    spans: list[tuple[int, int]] = []
    if ")." in text or "）." in text:
        spans = [m.span() for m in _PAREN_FILENAME_RE.finditer(text)]
    if not code and "|" not in text and "[" not in text and "://" not in text:
        return spans

    blocks = _markdown_blocks(text) if code else []
    # 等长替换原文私用区字符，扫描时只有遮罩会用到这些码位。
    text = text.replace("\ue000", "x").replace("\ue001", "x")
    marks = list(text)

    def quote(start: int, end: int) -> None:
        if end < len(text):
            # 尾随换行留着当切点：遮进来会把表格/围栏后面的正文黏成同一段。
            # 原子一直延伸到文本末尾时不修剪——那个换行还在块内，是代码/表格的
            # 一部分（未闭合围栏尤其如此），剪掉会让流式在块中间切一刀。
            body = text[start:end].rstrip("\r\n")
            end = start + len(body)
        spans.append((start, end))
        marks[start:end] = "\ue000" * (end - start)

    for kind, start, end, _ in blocks:
        if kind in {"fence", "code_block"}:
            # 下一行只收到缩进时，换行仍可能在代码块内。
            if open_tails and kind == "code_block" and text[end:].isspace():
                end = len(text)
            quote(start, end)
    if "|" in text:
        for match in _TABLE_RE.finditer("".join(marks)):
            quote(*match.span())
    if "`" in text:
        masked = "".join(marks)
        tail = len(text) if open_tails else None
        # 末行还没收齐时，后续反引号可能让开围栏变回上一行的行内代码。
        if open_tails and blocks and blocks[-1][0] == "fence":
            start = blocks[-1][1]
            line = text[start:]
            if "\n" not in line and line.lstrip().startswith("```"):
                tail = start
        for kind, start, end, _ in blocks:
            if kind != "inline":
                continue
            # 从最早的开标记匹配，避免内层不同长度的反引号先配对。
            pattern = _INLINE_CODE_STREAM_RE if end == tail else _INLINE_CODE_RE
            for match in pattern.finditer(masked, start, end):
                stop = len(text) if match.end() == tail else match.end()
                quote(match.start("code"), stop)
    if "[" in text:
        # 链接标签可包含行内代码，遮住其中的括号并保留换行。
        link_scan = text
        if spans:
            link_scan = "".join(
                ("\n" if char in "\r\n" else "x") if mark == "\ue000" else char
                for char, mark in zip(text, marks)
            )
        for start, end in _markdown_link_spans(link_scan, open_tails):
            quote(start, end)
    if "://" in text:
        spans.extend(_url_spans("".join(marks) if spans else text))
    return _merge_spans(spans)


_MASK_ESCAPES = "\x00\ue002\ue003\ue004"


def _mask_atoms(text: str, atoms: list[str], escape: str) -> str:
    """先转义正文中的定界符，再用索引替换代码、表格和链接。"""
    text = text.replace("\ue000", escape + "0").replace("\ue001", escape + "1")
    parts: list[str] = []
    cursor = 0
    for start, end in mask_uncuttable_spans(text):
        # 换行留在原子外，让后续正文仍能独立分段。
        body = text[start:end].rstrip("\r\n")
        atoms.append(body)
        parts.append(text[cursor:start])
        parts.append(f"\ue000{len(atoms) - 1}\ue001")
        cursor = start + len(body)
    parts.append(text[cursor:])
    return "".join(parts)


def _unmask_atoms(text: str, atoms: list[str], escape: str) -> str:
    def restore(match: re.Match[str]) -> str:
        return atoms[int(match[1])]

    if atoms:
        text = _URL_MASK_RE.sub(restore, text)
    return text.replace(escape + "0", "\ue000").replace(escape + "1", "\ue001")


def _join_model_segments(segments: list[str], marker: str) -> str:
    """Join model array elements while preserving meaningful block boundaries."""
    pieces = [segments[0]]
    scanner = _ThinkingFilter()
    for previous, current in pairwise(segments):
        scanner._write_plain(pieces[-1], [])
        scanner._finish_marker([])
        previous_is_table = previous.lstrip().startswith("|")
        link_boundary = previous.rstrip().endswith("]") and current.lstrip().startswith(
            "("
        )
        if scanner.fence is not None or previous_is_table:
            separator = "\n"
        elif scanner.inline_ticks or has_unbalanced_brackets(previous) or link_boundary:
            separator = ""
        else:
            separator = f"{marker}\n"
        pieces.append(separator + current)
    return "".join(pieces)


STYLE_GUIDES = {
    "natural": "像和朋友微信聊天一样自然地分条发送。有的消息短有的长，节奏随意。",
    "conservative": "偏沉稳的发消息风格，一条消息说比较完整的内容，不会频繁发短消息。",
    "active": "活泼的发消息风格，喜欢发短消息连击，反应词和正文分开发。",
}


def cap_segments(
    segments: list[str],
    *,
    max_segments: int | None,
    joiner: str,
) -> list[str]:
    """按上游分隔符合并尾段，达到单段长度上限时另起一段。"""
    if max_segments is None or len(segments) <= max_segments or not segments:
        return segments
    capped = segments[: max_segments - 1]
    tail = iter(segments[max_segments - 1 :])
    group = next(tail)
    for segment in tail:
        # 装不下时把分隔符带到下一段，逐段拼接仍可还原原文。
        extra = joiner + segment
        if len(group) + len(extra) > MAX_SEGMENT_CHARS:
            capped.append(group)
            group = extra
        else:
            group += extra
    capped.append(group)
    return capped


def _placeholder_start_containing(text: str, boundary: int) -> int | None:
    """Return the start of a masked ``\\ue000N\\ue001`` atom containing boundary."""
    index = boundary
    while index > 0 and text[index - 1].isdigit():
        index -= 1
    if index and _URL_MASK_RE.match(text, index - 1):
        return index - 1
    return None


def _shift_boundary_off_grapheme(
    text: str, boundary: int, *, masked: bool = False
) -> int:
    """将切点移到组合字符或 emoji 之前；没有可用切点时返回 0。"""
    while 0 < boundary < len(text):
        previous, following = text[boundary - 1], text[boundary]
        if masked:
            if previous in _MASK_ESCAPES and following in "01":
                return boundary - 1
            if previous.isdigit() or following.isdigit():
                placeholder_start = _placeholder_start_containing(text, boundary)
                if placeholder_start is not None:
                    return placeholder_start
        if (
            unicodedata.category(following).startswith("M")
            or following == "\u200d"
            or previous == "\u200d"
            or "\U0001f3fb" <= following <= "\U0001f3ff"
            or "\U000e0020" <= following <= "\U000e007f"
        ):
            boundary -= 1
        elif (
            "\U0001f1e6" <= previous <= "\U0001f1ff"
            and "\U0001f1e6" <= following <= "\U0001f1ff"
        ):
            start = boundary - 1
            while start > 0 and "\U0001f1e6" <= text[start - 1] <= "\U0001f1ff":
                start -= 1
            return boundary - (boundary - start) % 2
        else:
            break
    return boundary


def split_and_clean_segments(
    segments: list[str],
    *,
    first_limit: int = MAX_SEGMENT_CHARS,
    head_clean_marks: Marks = "",
    tail_clean_marks: Marks = "",
    strip_trailing_period: bool = False,
) -> list[str]:
    """硬切超长消息，只清理新切点两侧的符号。"""
    result: list[str] = []
    limit = first_limit

    def append(part: str) -> None:
        nonlocal limit
        result.append(part)
        # 纯不可见片段会被跳过，首段额度留给清理后的第一段可见正文。
        if limit < MAX_SEGMENT_CHARS and has_visible_text(part):
            limit = MAX_SEGMENT_CHARS

    for segment in segments:
        if len(segment) <= limit:
            append(segment)
            continue

        clean = None
        if (
            head_clean_marks
            or tail_clean_marks
            or (strip_trailing_period and "。" in segment)
        ):
            clean = _part_cleaner(
                segment,
                head_clean_marks=head_clean_marks,
                tail_clean_marks=tail_clean_marks,
                strip_trailing_period=strip_trailing_period,
            )
        spans = iter(mask_uncuttable_spans(segment))
        span = next(spans, None)
        start = 0
        while len(segment) - start > limit:
            window = segment[start : start + limit + 1]
            length = _shift_boundary_off_grapheme(window, limit)
            # 单个字形簇超过平台上限时仍需按上限发送。
            end = start + (length or limit)
            while span and span[1] <= end:
                span = next(spans, None)
            if (
                span
                and start < span[0] < end
                and span[1] - span[0] <= MAX_SEGMENT_CHARS
            ):
                end = span[0]
            append(clean(start, end) if clean else segment[start:end])
            start = end
        append(clean(start, len(segment)) if clean else segment[start:])
    return result


def _part_cleaner(
    full: str,
    *,
    head_clean_marks: Marks,
    tail_clean_marks: Marks,
    strip_trailing_period: bool,
) -> Callable[[int, int], str]:
    """按原文顺序清理硬切产生的边界。"""
    spans = mask_uncuttable_spans(full, open_tails=True)
    numbers = _NUMBER_RE.finditer(full)
    number = next(numbers, None)
    marks = _mark_entries((*head_clean_marks, *tail_clean_marks))
    multi_marks = tuple(mark for mark in marks if len(mark) > 1)
    cursor = 0
    head_start: int | None = None

    def clean(start: int, end: int) -> str:
        nonlocal cursor, number, head_start
        # 原文区间有序。跨段的区间留到它结束的那一段，切点两侧共用一次判定。
        first = cursor
        while cursor < len(spans) and spans[cursor][1] <= end:
            cursor += 1
        while number and number.end() <= end:
            number = next(numbers, None)
        clean_tail = (
            end < len(full)
            and (cursor == len(spans) or spans[cursor][0] >= end)
            and (number is None or number.start() >= end)
            and not _HARD_CUT_BOUNDARY_RE.match(full, end)
        )
        if head_start is not None:
            start = head_start
        next_head = end if clean_tail else None
        if clean_tail and (hit := _crossing_mark(full, start, end, multi_marks)):
            end, mark = hit
            next_head = end + len(mark)
        part = full[start:end]
        if (
            clean_tail
            and strip_trailing_period
            and (not cursor or spans[cursor - 1][1] < end)
        ):
            part = _strip_single_trailing_period(full, start, end)
        if head_start is not None and head_clean_marks:
            limit = spans[first][0] - start if first < len(spans) else len(part)
            part = clean_segment_head(part, head_clean_marks, protected_start=limit)
        if clean_tail and tail_clean_marks:
            protected_end = _protected_tail_prefix(
                full, spans[first:cursor], tail_clean_marks
            )
            # 段首清理可能缩短正文，按未变的右端点换算保护范围。
            part = clean_segment_tail(
                part,
                tail_clean_marks,
                protected_prefix=max(0, protected_end - (end - len(part))),
            )
        head_start = next_head
        return part

    return clean


def strip_thinking_content(text: str) -> str:
    if "<" in text:
        thinking_filter = _ThinkingFilter()
        text = thinking_filter.feed(text) + thinking_filter.finish()
    visible = re.sub(rf"\A(?:[ \t]*{_LINE_ENDING})+", "", text)
    # 开围栏的缩进决定 Markdown 从每行代码中移除多少空格。
    if visible.startswith((" ", "\t")):
        first = _LINE_BREAK_RE.split(visible, 1)[0]
        if any(kind in {"code_block", "fence"} for kind, *_ in _markdown_blocks(first)):
            return visible.rstrip()
    return visible.strip()


_ARRAY_DECODER = json.JSONDecoder()
_ARRAY_FENCE_RE = re.compile(r"```(.*?)```", flags=re.DOTALL)
# [1] 一类引用不占用候选次数。
_ARRAY_OPEN_RE = re.compile(r"\[(?!\s*\d+\s*\])")


def _decode_model_array(raw_text: str) -> list[str]:
    text = raw_text.strip()
    # 解码失败会回扫前文计算行号，围栏和数组候选分别限次。
    max_attempts = 32

    def array_at(start: int) -> tuple[list[str], int]:
        # 候选始于左方括号。语法错误只跳过该字符，解码成功则跳过整个数组。
        items: list[Any]
        try:
            items, stop = _ARRAY_DECODER.raw_decode(text, start)
        except (ValueError, RecursionError):
            return [], start + 1
        # 逐行返回的代码在跨段遮罩前还需保留缩进。
        parts = [
            part for item in items if isinstance(item, str) and (part := item.rstrip())
        ]
        return parts, stop

    # 完整数组中的围栏和方括号属于消息正文。
    if text.startswith("[") and text.endswith("]"):
        items, stop = array_at(0)
        if stop == len(text):
            return items

    def array_in(begin: int, end: int) -> list[str]:
        # 前文可能有示例数组，末个候选必须覆盖最后的右括号。
        last = text.rfind("[", begin, end)
        if last != text.find("[", begin, end):
            items, stop = array_at(last)
            if items and stop == text.rfind("]", begin, end) + 1:
                return items
        for _ in range(max_attempts):
            match = _ARRAY_OPEN_RE.search(text, begin, end)
            if not match:
                break
            items, begin = array_at(match.start())
            if items:
                return items
        return []

    # 跳过数组正文中的反引号，优先选带 json 标记的围栏。
    cursor = attempts = 0
    fenced: list[str] = []
    for _ in range(max_attempts):
        match = _ARRAY_FENCE_RE.search(text, cursor)
        if not match:
            break
        while attempts < max_attempts:
            opening = _ARRAY_OPEN_RE.search(text, cursor, match.start())
            if not opening:
                break
            _, cursor = array_at(opening.start())
            attempts += 1
        if cursor > match.start():
            continue
        cursor = match.end()
        body = match[1].lstrip()
        if body[:4].lower() == "json":
            if result := array_in(*match.span(1)):
                return result
        elif not fenced and body.startswith("["):
            fenced = array_in(*match.span(1))
    return fenced or array_in(0, len(text))


def _bracket_end(text: str, start: int) -> int | None:
    """从左括号开始，只匹配同类括号的嵌套。"""
    opening = text[start]
    closing = _CLOSING_BRACKETS[opening]
    depth = 1
    for index in range(start + 1, len(text)):
        if text[index] == opening:
            depth += 1
        elif text[index] == closing:
            depth -= 1
            if depth == 0:
                return index + 1
    return None


def is_action_only_text(text: str) -> bool:
    text = text.strip()
    return text[:1] in _CLOSING_BRACKETS and _bracket_end(text, 0) == len(text)


def has_unbalanced_brackets(text: str) -> bool:
    """只配平多出的左括号，避免把 :) 后面的正文粘在一起。"""
    return any(text.count(left) > text.count(right) for left, right in BRACKET_PAIRS)


def merge_segments_balancing_brackets(segments: list[str]) -> list[str]:
    if len(segments) < 2:
        return segments.copy()

    merged: list[str] = []
    buffer = ""
    for segment in segments:
        buffer += segment
        if not has_unbalanced_brackets(buffer):
            merged.append(buffer)
            buffer = ""
    if buffer:
        merged.append(buffer)
    return merged


def split_text_at_brackets(text: str) -> list[str]:
    parts: list[str] = []
    start = 0
    while match := _OPEN_BRACKET_RE.search(text, start):
        opening = match.start()
        end = _bracket_end(text, opening)
        if end is None:
            break
        while _shift_boundary_off_grapheme(text, end, masked=True) != end:
            end += 1
        if start < opening:
            parts.append(text[start:opening])
        parts.append(text[opening:end])
        start = end
    if start < len(text):
        parts.append(text[start:])
    return parts


def _split_lines(segments: list[str], split_sentences: bool) -> list[str]:
    """括号内的动作独立成段，保留其中的换行。"""
    bracket_marks = DEFAULT_TAIL_CLEAN_MARKS + STRONG_BOUNDARY_MARKS
    lines: list[str] = []
    for segment in segments:
        for part in split_text_at_brackets(segment):
            if is_action_only_text(part):
                lines.append(part.strip())
                continue
            for line in _LINE_BREAK_RE.split(part):
                line = line.strip()
                # 标点随括号段保留，让清理和工具去重沿用原文段界。
                if (
                    line
                    and line[0] in bracket_marks
                    and lines
                    and is_action_only_text(lines[-1].rstrip(bracket_marks))
                ):
                    end = 0
                    while end < len(line) and line[end] in bracket_marks:
                        # 连续句点的末尾不作为小数或文件名的开头。
                        if not line.endswith(".", 0, end) and _HEAD_CONTENT_RE.match(
                            line, end
                        ):
                            break
                        end += 1
                        while _shift_boundary_off_grapheme(line, end) != end:
                            end += 1
                    lines[-1] += line[:end]
                    line = line[end:].lstrip()
                if not line:
                    continue
                if split_sentences:
                    lines.extend(_split_sentences(line))
                else:
                    lines.append(line)
    return lines


_STRAIGHT_QUOTES = "\"'"
_PAIRED_MARKS = ("**", "__", *_STRAIGHT_QUOTES)
_APOSTROPHE_RE = re.compile(
    r"(?<=[a-z])'(?=[a-z])|(?<=s)'(?=\s+[a-z])", re.IGNORECASE | re.ASCII
)


def _odd_mark_count(text: str, mark: str) -> bool:
    count = text.count(mark)
    if mark == "'" and count:
        # don't 和 students' books 里的撇号不参与引号配对。
        count -= len(_APOSTROPHE_RE.findall(text))
    return count % 2 == 1


def _track_marks(opened: set[str], text: str) -> None:
    for mark in _PAIRED_MARKS:
        if mark in text and _odd_mark_count(text, mark):
            opened ^= {mark}


def _extend_sentence_end(
    text: str,
    end: int,
    *,
    start: int = 0,
    open_marks: set[str] | frozenset[str] = frozenset(),
    mark_pairs: frozenset[str] = frozenset(),
    next_char: str = "",
) -> int:
    while end < len(text):
        mark = text[end] if text[end] in _STRAIGHT_QUOTES else text[end : end + 2]
        if (
            text[end] in _CLOSING_BOUNDARY_MARKS
            or text[end - 1 : end + 1] in mark_pairs
        ):
            end += 1
        elif mark in _PAIRED_MARKS and (
            _odd_mark_count(text[start:end], mark) != (mark in open_marks)
            or (len(mark) == 2 and not (text[end + 2 : end + 3] or next_char).strip())
        ):
            end += len(mark)
        else:
            break
    return end


def _split_sentences(line: str) -> list[str]:
    # 匹配从正文开始，段首的句读符随首句保留。
    rest = line.lstrip(STRONG_BOUNDARY_MARKS)
    if not rest or is_action_only_text(line):
        return [line]

    prefix = line[: len(line) - len(rest)]
    sentences: list[str] = []
    open_marks: set[str] = set()
    start = 0
    for match in SENTENCE_BOUNDARY_RE.finditer(rest):
        end = _extend_sentence_end(
            rest, match.end(), start=start, open_marks=open_marks
        )
        end = _shift_boundary_off_grapheme(rest, end, masked=True)
        if end <= start:
            continue
        sentence = rest[start:end].strip()
        if sentence:
            sentences.append(prefix + sentence)
            _track_marks(open_marks, sentence)
            prefix = ""
        start = end
    return sentences


def _split_segments(
    segments: list[str], *, split_sentences: bool, max_segments: int | None
) -> list[str]:
    text = "".join(segments)
    escape = next((char for char in _MASK_ESCAPES if char not in text), None)
    if escape is None:
        return segments

    atoms: list[str] = []
    marker = next((char for char in "\ufdd0\ufdd1\x01\x02" if char not in text), None)
    if len(segments) > 1 and marker:
        # 逐行返回的围栏和表格需整体遮罩。还原时保留换行，去掉人工段界。
        combined = _join_model_segments(segments, marker)
        masked = _mask_atoms(combined, atoms, escape).split(marker + "\n")
        atoms = [atom.replace(marker, "") for atom in atoms]
    else:
        masked = [_mask_atoms(segment, atoms, escape) for segment in segments]

    lines = _split_lines(merge_segments_balancing_brackets(masked), split_sentences)
    capped = cap_segments(lines, max_segments=max_segments, joiner="\n")
    return [_unmask_atoms(segment, atoms, escape) for segment in capped]


def split_text_locally(text: str, *, max_segments: int | None = None) -> list[str]:
    cleaned = strip_thinking_content(text)
    if not cleaned:
        return []
    return _split_segments([cleaned], split_sentences=True, max_segments=max_segments)


def same_content(
    segments: list[str],
    text: str,
    *,
    tail_clean_enabled: bool = False,
    tail_clean_marks: Marks = DEFAULT_TAIL_CLEAN_MARKS,
    head_clean_marks: Marks = "",
    source_segments: list[str] | None = None,
) -> bool:
    """只允许在分段边界省略配置准许清理的标点。

    段界处允许空白增删，段内只允许归一化已有的空白。代码、链接和表格的
    内容与空白必须完全一致。校验通过时可同时取回含原始句读和空白的各段。
    """

    def atoms(parts: list[str]) -> list[str]:
        return [
            part[start:end].rstrip("\r\n")
            for part in parts
            for start, end in mask_uncuttable_spans(part)
        ]

    if atoms(segments) != atoms([text]):
        return False
    for pattern in (_NUMBER_RE, _ASCII_EXTENSION_RE, _FILENAME_STEM_RE):
        matches = [item for part in segments for item in pattern.findall(part)]
        if matches != pattern.findall(text):
            return False

    tail_entries = _mark_entries(tail_clean_marks) if tail_clean_enabled else ()
    clean_marks = _mark_entries((*head_clean_marks, *tail_entries))
    multi_marks = tuple(mark for mark in clean_marks if len(mark) > 1)
    originals = []
    # end 是正文结束处，cursor 越过其后空白，指向下一个待比对的字符。
    spaces = re.compile(r"\s*")
    cursor = spaces.match(text).end()
    for index, segment in enumerate(segments):
        start = end = cursor
        previous_end = 0
        for match in re.finditer(r"\S+", segment):
            word = match[0]
            if not text.startswith(word, cursor):
                return False
            # 段内只能归一化已有的空白。换行可来自合并前的段界。
            if (
                previous_end
                and end == cursor
                and "\n" not in segment[previous_end : match.start()]
            ):
                return False
            end = cursor + len(word)
            cursor = spaces.match(text, end).end()
            previous_end = match.end()

        next_char = (
            segments[index + 1].lstrip()[:1] if index + 1 < len(segments) else ""
        )
        if tail_clean_enabled:
            # 先留出下段首字符，再从右核对省略的完整条目。空白只可夹在条目之间。
            limit = cursor
            while cursor < len(text) and text[cursor] != next_char:
                if not text[cursor].isspace():
                    end = cursor + 1
                cursor += 1
            right = end
            while right > limit:
                if text[right - 1].isspace():
                    right -= 1
                    continue
                left = _tail_entry_start(text, right, tail_entries, limit)
                if left is None:
                    return False
                right = left
        elif next_char != "。" and text.startswith("。", cursor):
            end = cursor + 1
            cursor = spaces.match(text, end).end()

        if start == end:
            continue
        # 模型可能省略段末符号，按原文判断文件名和路径切点。
        if _FILENAME_BOUNDARY_RE.match(text, end):
            return False
        if source_segments is not None:
            # 代码缩进已随受保护区间校验，段间其余空白沿用分段规则。
            indent = segment.removesuffix(segment.lstrip())
            # 原文中跨段的清理项归到启用的一端，两端都启用时随前段。
            if (
                originals
                and multi_marks
                and not originals[-1].endswith(multi_marks)
                and not text.startswith(multi_marks, start, end)
            ):
                begin = start - len(originals[-1])
                if hit := _crossing_mark(text, begin, start, multi_marks):
                    pos, mark = hit
                    # 逐字拆开的符号先收齐，等最后一段再决定归属。
                    if mark in tail_entries or pos + len(mark) > end:
                        cut = min(end, pos + len(mark))
                        originals[-1] += text[start:cut]
                        start = cut
                    else:
                        originals[-1] = originals[-1][: pos - start]
                        start = pos
            # 模型可能把同一串句号拆进后续段，先按原文归回上段再判断段尾。
            if (
                not tail_clean_enabled
                and originals
                and (text[start - 1] == "。" or text.startswith("。。", start))
                and (periods := _BOUNDARY_PERIODS_RE.match(text, start, end))
            ):
                cut = periods.end()
                # 只向右补齐末个句号的字素，逐对检查避免反复回扫附加符号。
                while cut < end and not _shift_boundary_off_grapheme(
                    text[cut - 1 : cut + 1], 1
                ):
                    cut += 1
                originals[-1] += text[start:cut]
                start = cut
            if start < end:
                originals.append(indent + text[start:end])
    if cursor != len(text):
        return False
    # 段界不能落在组合 emoji、国旗或附加符号的字素簇内部。
    nonempty = filter(None, map(str.strip, segments))
    for left, right in pairwise(nonempty):
        if _shift_boundary_off_grapheme(left + right, len(left)) != len(left):
            return False
    if source_segments is not None:
        source_segments.extend(originals)
    return True


def build_segmentation_prompt(
    text: str,
    style: str,
    max_segments: int,
    *,
    tail_clean_enabled: bool = False,
    tail_clean_marks: Marks = DEFAULT_TAIL_CLEAN_MARKS,
) -> str:
    style_guide = STYLE_GUIDES[style]
    if tail_clean_enabled:
        punctuation_rule = (
            f"只可以省略每条消息末尾的这些符号「{''.join(tail_clean_marks)}」；其他标点必须保留；"
            if tail_clean_marks
            else "所有标点必须原样保留；"
        ) + "句中的标点、数字、代码和链接必须原样保留"
    else:
        punctuation_rule = "只去掉每条消息末尾的句号「。」；原文中的逗号、分号、感叹号、问号、省略号、波浪号等标点必须保留"
    return f"""你正在模拟一个人用手机聊天。下面是 ta 想说的内容，请把它分成几条消息，就像真人会怎么一条一条发出来那样。

{style_guide}

规则：
- 不要改写原意，不要补充新信息
- {punctuation_rule}
- 分段时把句读标点留在上一条末尾，下一条从正文开始
- 不要每个逗号都拆开，相关的内容放在一条里
- 消息长短可以不均匀
- 不要在单个数组元素内部使用换行；如果你想换行，就拆成数组中的下一项
- 括号（中文「（）」「【】」或英文「()」「[]」）内的内容（动作、神态、旁白等描述）必须作为独立的一条消息单独发送，不要和括号外的正文合在同一条
- 括号内的内容本身不能再拆开，需保持完整
- 如果整段内容就是被括号包裹的动作/神态描述，直接整段返回不再切分
- 最多分成 {max_segments} 条
- 如果不适合切分，就返回只包含原文的一项数组

原文：{text}

只返回 JSON 数组，如 ["消息1", "消息2"]"""


def parse_segments_from_model_output(
    raw_text: str, *, max_segments: int | None = None
) -> list[str]:
    segments = _decode_model_array(raw_text)
    if not segments:
        raise SegmentationParseError("模型返回的分段结果无法解析")
    return _split_segments(segments, split_sentences=False, max_segments=max_segments)


def calculate_send_delay(
    segment: str,
    delay_base: float,
    delay_per_char: float,
    delay_max: float,
) -> float:
    """基础延迟 + 字数权重 + 0~DELAY_JITTER_SECONDS 抖动，夹在 [0, delay_max]。"""
    normalized_delay = delay_base + len(segment) * delay_per_char
    normalized_delay += random.uniform(0.0, DELAY_JITTER_SECONDS)
    return max(0.0, min(delay_max, normalized_delay))
