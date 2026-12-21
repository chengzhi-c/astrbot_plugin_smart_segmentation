from __future__ import annotations

import json

import pytest
from astrbot_plugin_smart_segmentation.bounds import (
    DELAY_JITTER_SECONDS,
)
from astrbot_plugin_smart_segmentation.segmentation import (
    SegmentationParseError,
    _ThinkingFilter,
    build_segmentation_prompt,
    calculate_send_delay,
    cap_segments,
    clean_segment_head,
    clean_segment_tail,
    extract_json_array_text,
    mask_uncuttable_spans,
    merge_segments_balancing_brackets,
    parse_segments_from_model_output,
    same_content,
    split_oversized_segments,
    split_text_at_brackets,
    split_text_locally,
    strip_thinking_content,
)


@pytest.mark.parametrize("cluster", ["👩‍💻", "🇺🇸"])
def test_oversized_split_preserves_graphemes(cluster: str) -> None:
    prefix = "a" * 1499
    assert split_oversized_segments([prefix + cluster + "z"]) == [prefix, cluster + "z"]


@pytest.mark.parametrize(
    "original, changed",
    [
        ("[doc](<foo bar>) next。", ["[doc](<foobar>)", "next"]),
        ('[doc](page "two words") next。', ['[doc](page "twowords")', "next"]),
        ("[two words](page) next。", ["[twowords](page)", "next"]),
        ("`a\ue000 b` next。", ["`a\ue000b`", "next"]),
    ],
)
def test_same_content_rejects_markdown_link_changes(original, changed) -> None:
    assert not same_content(changed, original)


@pytest.mark.parametrize("code", ["`a``!b`", "``a```!b``"])
def test_inline_code_closes_only_at_equal_tick_run(code: str) -> None:
    assert split_text_locally(code + "。后文。", max_segments=5) == [code, "后文"]


def test_thinking_filter_preserves_other_tag_names() -> None:
    text = "prefix <thinking-mode> enabled."
    assert strip_thinking_content(text) == text


@pytest.mark.parametrize(
    "text,expected",
    [
        (r"\`<think>hidden</think>`Answer", r"\``Answer"),
        (
            r"\\`<think>visible</think>`Answer",
            r"\\`<think>visible</think>`Answer",
        ),
        (
            r"\``<think>visible</think>`Answer",
            r"\``<think>visible</think>`Answer",
        ),
        (
            r"`<think>visible</think>\`<think>hidden</think>Answer",
            r"`<think>visible</think>\`Answer",
        ),
        (
            r"``<think>hidden</think> \`<think>private</think>` tail",
            r"`` \`` tail",
        ),
    ],
)
def test_thinking_filter_respects_backtick_escapes(text: str, expected: str) -> None:
    assert strip_thinking_content(text) == expected


@pytest.mark.parametrize(
    "text,codes",
    [
        (r"\`hidden` tail", []),
        (r"\\`visible` tail", ["`visible`"]),
        (r"\``visible` tail", ["`visible`"]),
        (r"`visible\` tail", [r"`visible\`"]),
    ],
)
def test_inline_mask_respects_backtick_escapes(text: str, codes: list[str]) -> None:
    assert [text[start:end] for start, end in mask_uncuttable_spans(text)] == codes


@pytest.mark.parametrize(
    "text",
    [
        "Use `<think>\nvisible\n</think>` tags.",
        "- Use `<think>visible\n  </think>`",
        "> Use `<think>visible\n> </think>`",
        "Use `<think>visible\n2. item\n</think>`",
    ],
)
def test_multiline_inline_code_preserves_thinking_examples(text: str) -> None:
    assert strip_thinking_content(text) == text


@pytest.mark.parametrize(
    "code",
    [
        "> ```html\n> <think>visible。code。</think>\n> ```",
        "- ```html\n  <think>visible。code。</think>\n  ```",
    ],
)
def test_container_code_is_preserved(code: str) -> None:
    text = code + "\n\n<think>hidden</think>Answer."
    assert strip_thinking_content(text) == code + "\n\nAnswer."
    assert split_text_locally(text, max_segments=5) == [code, "Answer."]


def test_list_paragraph_indentation_does_not_expose_thinking() -> None:
    text = "- item\n\n    <think>hidden</think>Answer."
    assert strip_thinking_content(text) == "- item\n\n    Answer."


@pytest.mark.parametrize(
    "example,separator",
    [
        ("Use `<think>visible\n</think>`", "\n"),
        ("Use `<think>visible</think>`", "\n"),
        ("- ```html\n  <think>visible</think>\n  ```", "\n\n"),
    ],
)
def test_repeated_code_examples_do_not_rescan_all_history(
    monkeypatch, example, separator
) -> None:
    from astrbot_plugin_smart_segmentation import segmentation

    scanned = 0
    original = segmentation._markdown_blocks

    def count_scan(text):
        nonlocal scanned
        scanned += len(text)
        return original(text)

    monkeypatch.setattr(segmentation, "_markdown_blocks", count_scan)
    text = (example + separator) * 100
    scanner = _ThinkingFilter()
    assert "".join(scanner.feed(char) for char in text) + scanner.finish() == text
    assert scanned < len(text) * 8


@pytest.mark.parametrize(
    "text,expected",
    [
        ("prefix `\n\n<think>SECRET</think>answer`", "prefix `\n\nanswer`"),
        (
            "prefix `<think>SECRET</think>\n```text\n<think>VISIBLE</think>\n```\n<think>PRIVATE</think>answer",
            "prefix `\n```text\n<think>VISIBLE</think>\n```\nanswer",
        ),
        ("Use `<think>SECRET\n- item` tail\n</think>answer", "Use `answer"),
        ("Use `<think>SECRET\n<div>tail`\n</think>answer", "Use `answer"),
    ],
)
def test_unmatched_inline_code_stops_at_block_boundary(
    text: str, expected: str
) -> None:
    assert strip_thinking_content(text) == expected


def test_inline_mask_does_not_cross_fenced_block() -> None:
    text = "prefix `\n```python\nx = 1\n```\n` suffix"
    segments = split_text_locally(text, max_segments=5)
    assert same_content(segments, text)


def test_inline_mask_stops_at_markdown_block() -> None:
    text = "Use `text\n- item`"
    assert mask_uncuttable_spans(text) == []
    assert all(
        start >= text.rfind("`")
        for start, _ in mask_uncuttable_spans(text, open_tails=True)
    )


@pytest.mark.parametrize(
    "text,expected",
    [
        (".,，。;；:：、 正文，句中", "正文，句中"),
        ("，！？正文", "！？正文"),
        ("  ，  正文！", "  正文！"),
        ("\ufeff 。\u200b。正文", "\ufeff \u200b正文"),
        ("，。", ""),
        ("，.5", ".5"),
        ("../file", "../file"),
        (r"，..\file", r"..\file"),
        ("，![图](https://example.com/a)", "![图](https://example.com/a)"),
    ],
)
def test_clean_segment_head(text: str, expected: str) -> None:
    assert clean_segment_head(text) == expected


@pytest.mark.parametrize(
    "text,marks,expected",
    [
        ("```py\nx = 1\n```", "`", "```py\nx = 1\n```"),
        ("。`code`", "。`", "`code`"),
        ("。[链接](page)", "。[", "[链接](page)"),
    ],
)
def test_custom_head_clean_preserves_atoms(text, marks, expected) -> None:
    assert clean_segment_head(text, marks) == expected


@pytest.mark.parametrize(
    "text,expected",
    [
        ("第一句，第二句，。", "第一句，第二句"),
        ("收尾.,，。;；:：、", "收尾"),
        ("正文。 。", "正文 "),
        ("👩‍💻。\ufeff", "👩‍💻\ufeff"),
        ("  缩进保留，\r\n", "  缩进保留\r\n"),
        ("真的？！?!~", "真的？！?!~"),
        ("数值为 3.14。", "数值为 3.14"),
        ("`print('hello');`，", "`print('hello');`"),
        ("```python\nx = 1;\n", "```python\nx = 1;\n"),
        ("`unfinished;", "`unfinished;"),
        ("https://example.com/path;，", "https://example.com/path;"),
        ("[链接](https://example.com/)，", "[链接](https://example.com/)"),
        ("，。\n", "\n"),
    ],
)
def test_clean_segment_tail(text: str, expected: str) -> None:
    assert clean_segment_tail(text) == expected


class TestStripThinking:
    @pytest.mark.parametrize("heading", ["Title\n=", "Title `\n==="])
    def test_setext_heading_preserves_following_indented_code(
        self, heading: str
    ) -> None:
        code = "    <think>visible</think>"
        text = (heading + "\n" + code + "\n<think>hidden</think>Answer.").replace(
            "\n", "\r\n"
        )
        expected = (heading + "\n" + code + "\nAnswer.").replace("\n", "\r\n")
        assert strip_thinking_content(text) == expected
        assert strip_thinking_content(expected) == expected
        scanner = _ThinkingFilter()
        assert (
            "".join(scanner.feed(char) for char in text) + scanner.finish() == expected
        )
        assert code in split_text_locally(text, max_segments=10)

    @pytest.mark.parametrize("prefix", ["", "- item\ncontinued\n", "> quote\n"])
    def test_setext_marker_requires_a_root_paragraph(self, prefix: str) -> None:
        text = prefix + "-" + "\n    <think>hidden</think>Answer."
        assert strip_thinking_content(text) == prefix + "-" + "\n    Answer."

    def test_crlf_fence_preserves_following_code_indentation(self) -> None:
        text = "```\r\nx\r\n```\r\n    <think>visible</think>\r\n\r\nAnswer."
        assert "    <think>visible</think>" in split_text_locally(text, max_segments=5)

    @pytest.mark.parametrize("indent", ["    ", "\t"])
    def test_indented_code_is_literal_until_dedent(self, indent: str) -> None:
        code = f"Example:\n\n{indent}<think>visible</think>\n{indent}```"
        assert strip_thinking_content(code + "\n<think>hidden</think>Answer.") == (
            code + "\nAnswer."
        )
        standalone = f"{indent}<think>visible</think>"
        assert strip_thinking_content(strip_thinking_content(standalone)) == standalone

    def test_indentation_inside_paragraph_or_thinking_is_not_code(self) -> None:
        assert strip_thinking_content("Text\n    <think>hidden</think>Answer.") == (
            "Text\n    Answer."
        )
        assert (
            strip_thinking_content("<think>\n\n    hidden\n</think>Answer.")
            == "Answer."
        )

    def test_heading_ends_unmatched_inline_code_before_indented_code(self) -> None:
        text = "# Example `\n    <think>visible</think>\n<think>hidden</think>Answer."
        assert strip_thinking_content(text) == (
            "# Example `\n    <think>visible</think>\nAnswer."
        )

    def test_thinking_tag_case_insensitive(self) -> None:
        text = "<THINKING>x</THINKING>正文"
        assert strip_thinking_content(text) == "正文"

    def test_unclosed_think_after_visible_prefix_discards_only_the_tail(self) -> None:
        assert strip_thinking_content("前文<think>内部推理") == "前文"

    def test_think_lookalike_in_body_is_kept(self) -> None:
        """正文里出现「<think 然后写推理 >」这种写法时不能把中间内容当标签删掉。"""
        text = "格式是 <think 然后写推理 > 结束"
        assert strip_thinking_content(text) == text

    def test_boundary_tags_removed(self) -> None:
        assert strip_thinking_content("前</think>后") == "前后"

    def test_code_inside_thought_does_not_hide_the_closing_tag(self) -> None:
        assert (
            strip_thinking_content("<think>```text\nprivate</think>visible")
            == "visible"
        )

    def test_nested_thinking_example_stays_hidden(self) -> None:
        text = "<think>reasoning `<think>example</think>` SECRET</think>answer"
        assert strip_thinking_content(text) == "answer"

    def test_longer_closing_fence_does_not_hide_later_thinking(self) -> None:
        text = "~~~text\nvisible\n~~~~\n<think>SECRET</think>answer"
        assert strip_thinking_content(text) == "~~~text\nvisible\n~~~~\nanswer"

    def test_marker_inside_code_line_does_not_close_fence(self) -> None:
        text = "```text\nthis ``` is literal\n<think>VISIBLE</think>\n```\nanswer"
        assert strip_thinking_content(text) == text

    def test_inline_code_at_line_start_does_not_hide_later_thinking(self) -> None:
        assert (
            strip_thinking_content("```foo``` <think>SECRET</think>answer")
            == "```foo``` answer"
        )

    def test_closed_thinking_keeps_answer_before_later_unclosed_block(self) -> None:
        assert (
            strip_thinking_content(
                "<think>SECRET1</think>answer<think>SECRET2\n\nSECRET3"
            )
            == "answer"
        )

    def test_unmatched_inline_recovery_keeps_answer_after_later_marker(self) -> None:
        text = "`<think>SECRET</think> xx `` <think>PRIVATE</think>end"
        assert strip_thinking_content(text) == "` xx `` end"

    def test_multiline_tag_candidate_preserves_character_order(self) -> None:
        text = "`<think\n>SECRET</think>answer"
        assert strip_thinking_content(text) == "`<think\n>SECRETanswer"

    def test_partial_tag_after_pending_inline_is_not_duplicated(self) -> None:
        text = "`<think>SECRET</think>answer ``<think>LITERAL</think>`` <thi\nnext"
        assert (
            strip_thinking_content(text)
            == "`answer ``<think>LITERAL</think>`` <thi\nnext"
        )


class TestJsonExtractAndParse:
    def test_fenced_array_with_trailing_array(self) -> None:
        raw = '```\n["一", "二"]\n```\n["三", "四"]'
        assert json.loads(extract_json_array_text(raw)) == ["一", "二"]

    def test_code_fence_with_outside_array(self) -> None:
        raw = '```\nprint("hi")\n```\n结果: ["甲", "乙"]'
        assert json.loads(extract_json_array_text(raw)) == ["甲", "乙"]

    def test_parse_invalid_raises(self) -> None:
        with pytest.raises(SegmentationParseError):
            parse_segments_from_model_output("not-json", max_segments=5)

    def test_parse_scalar_json_raises(self) -> None:
        with pytest.raises(SegmentationParseError):
            parse_segments_from_model_output('"hello"', max_segments=5)

    def test_parse_blank_segments_raise(self) -> None:
        with pytest.raises(SegmentationParseError):
            parse_segments_from_model_output('["", " "]', max_segments=5)

    def test_parse_balances_brackets_across_segments(self) -> None:
        """跨段括号配平：模型把一对括号拆到两个数组元素里时要合并。"""
        assert parse_segments_from_model_output('["（前", "后）"]', max_segments=5) == [
            "（前后）"
        ]

    def test_parse_keeps_newline_inside_bracket_part(self) -> None:
        raw = '["（哈\\n哈）", "继续"]'
        assert parse_segments_from_model_output(raw, max_segments=1) == [
            "（哈\n哈）\n继续"
        ]

    def test_parse_code_fence_spanning_model_segments(self) -> None:
        """模型按行返回围栏时，代码块仍须保持完整并保留缩进。"""
        raw = json.dumps(
            [
                "说明。",
                "```python",
                "for i in range(3):",
                "    print(i)",
                "```",
                "后续内容。",
            ],
            ensure_ascii=False,
        )
        assert parse_segments_from_model_output(raw, max_segments=20) == [
            "说明",
            "```python\nfor i in range(3):\n    print(i)\n```",
            "后续内容",
        ]

    def test_parse_table_spanning_model_segments(self) -> None:
        raw = json.dumps(
            ["说明。", "| 城市 | 数量 |", "| --- | --- |", "| 上海 | 98。 |", "后续。"],
            ensure_ascii=False,
        )
        result = parse_segments_from_model_output(raw, max_segments=20)
        assert any(
            "| 城市 | 数量 |\n| --- | --- |\n| 上海 | 98。 |" in item for item in result
        )

    def test_parse_nested_short_fence_inside_long_fence(self) -> None:
        raw = json.dumps(
            [
                "intro",
                "````md",
                "```python",
                "x = (",
                "    1,",
                ")",
                "```",
                "````",
                "outro",
            ],
            ensure_ascii=False,
        )
        result = parse_segments_from_model_output(raw, max_segments=20)
        assert "````md\n```python\nx = (\n    1,\n)\n```\n````" in result[1]

    def test_parse_inline_code_spanning_model_segments(self) -> None:
        raw = json.dumps(["run ``foo", "()", "`` then continue"], ensure_ascii=False)
        assert parse_segments_from_model_output(raw, max_segments=20) == [
            "run ``foo()`` then continue",
        ]

    def test_parse_markdown_link_spanning_model_segments(self) -> None:
        raw = json.dumps(
            ["look [doc]", "(https://example.com)", " after"],
            ensure_ascii=False,
        )
        result = parse_segments_from_model_output(raw, max_segments=20)
        assert any("[doc](https://example.com)" in item for item in result)

    def test_extract_array_after_earlier_bracket(self) -> None:
        assert json.loads(extract_json_array_text('Step [1]: ["甲", "乙"]')) == [
            "甲",
            "乙",
        ]


class TestTrailingPeriodAndLocalSplit:
    def test_local_splits_on_tilde(self) -> None:
        assert split_text_locally("真的吗~好吧。", max_segments=5) == [
            "真的吗~",
            "好吧",
        ]

    def test_local_keeps_leading_marks(self) -> None:
        """段首句读符曾因正则匹配规则被静默丢弃（内容丢失），现拼回首句。

        其余三种形状由金样 leading_marks_attached / leading_marks_after_bracket 覆盖。
        """
        assert split_text_locally("。你好。世界。", max_segments=5) == [
            "。你好",
            "世界",
        ]

    def test_local_keeps_url_whole(self) -> None:
        """半角 ? 是强句读符：不保护 URL 会把链接拆到两条消息里。"""
        assert split_text_locally(
            "https://example.com/a?b=1 看看这个。",
            max_segments=5,
        ) == ["https://example.com/a?b=1 看看这个"]
        # 中文不加空格：URL 匹配不能吃掉后面的句读和正文，否则整行再也切不动
        assert split_text_locally(
            "详情见https://a.com/x。希望对你有帮助！",
            max_segments=5,
        ) == ["详情见https://a.com/x", "希望对你有帮助！"]
        # 反过来，URL 路径里的中文不能被切断（切在中间等于把链接发坏）
        assert split_text_locally(
            "https://zh.wikipedia.org/wiki/中文 看看。",
            max_segments=5,
        ) == ["https://zh.wikipedia.org/wiki/中文 看看"]
        # 括号型 URL（维基常见）：括号 stage 不能把它拆开
        assert split_text_locally(
            "看 https://en.wikipedia.org/wiki/Foo_(bar) 谢谢。",
            max_segments=5,
        ) == ["看 https://en.wikipedia.org/wiki/Foo_(bar) 谢谢"]

    def test_same_content_only_tolerates_whitespace_and_periods(self) -> None:
        """模型 segmentation 允许去掉每条消息末尾的「。」、允许重排空白。

        这两条容差是 LLM 路径的命门：去掉任何一条，带句号或换行的回复都会静默
        永久退回本地兜底。
        """
        assert same_content(["你好", "世界"], "你好。世界。")
        assert same_content(["第一行", "第二行"], "第一行\n第二行")
        assert not same_content(["你好", "世界"], "你好。世界。还有一句。")
        assert not same_content(["你好", "世界"], "你好。世界！")
        assert not same_content(["第一第二"], "第一。第二。")
        assert same_content(["[50]", "。)"], "[50]。)")

    def test_same_content_preserves_code_fence_whitespace(self) -> None:
        source = "```py\nif x:\n    return 1\n```"
        changed = "```py\nif x:\nreturn 1\n```"
        assert same_content([source], source)
        assert not same_content([changed], source)

    def test_same_content_preserves_inline_code_whitespace(self) -> None:
        source = '运行 ``print("a b")`` 然后继续'
        changed = ['运行 ``print("ab")``', "然后继续"]
        assert same_content([source], source)
        assert not same_content(changed, source)

    def test_pua_placeholder_lookalike_does_not_raise(self) -> None:
        """正文里恰好出现同形的私用区字符时不能炸：越界的占位符原样保留。"""
        text = "看这个 https://example.com/a?b=1 然后9 结束。"
        segments = split_text_locally(text, max_segments=5)
        assert "9" in "".join(segments)
        assert "https://example.com/a?b=1" in "".join(segments)

    def test_local_no_empty_segment(self) -> None:
        """段本身就是「。」时去掉句末句号会得到空串，补发会为它单发一条空消息。"""
        assert split_text_locally("他笑了（笑）。", max_segments=5) == [
            "他笑了",
            "（笑）",
        ]
        assert split_text_locally("（笑）。", max_segments=5) == ["（笑）"]

    def test_local_action_only_with_newline_kept_whole(self) -> None:
        assert split_text_locally("（哈\n哈）", max_segments=5) == ["（哈\n哈）"]

    def test_code_fence_kept_whole(self) -> None:
        """围栏被行/括号 stage 拆开会丢缩进，把 def main(): 拆成「def main」「()」「:」。"""
        text = (
            "给你个脚本，记得改路径\n"
            "```python\ndef main():\n    for i in range(3):\n        print(i)\n\nmain()\n```\n"
            "跑完把输出贴我"
        )
        segments = split_text_locally(text, max_segments=20)
        assert len(segments) <= 3, segments
        assert "()" not in segments and ":" not in segments, segments
        assert same_content(segments, text), segments
        code = [segment for segment in segments if "```python" in segment]
        assert len(code) == 1, segments
        assert "    for i in range(3):" in code[0] and "print(i)" in code[0], code

    def test_code_marker_inside_string_does_not_split_block(self) -> None:
        text = '```python\nx = "```"\n    print(1)\n```'
        assert split_text_locally(text, max_segments=10) == [text]
        assert parse_segments_from_model_output(
            json.dumps([text]), max_segments=10
        ) == [text]

    def test_capped_tail_stays_under_platform_limit(self) -> None:
        """尾部合并必须受单段长度约束。全部并进一段会产出一条超过平台上限的消息，
        宿主侧（如 Discord 2000 字）直接静默截断——那正是分段要避免的。"""
        text = "这是一句完整的话。" * 900  # 8100 字，可切
        segments = split_text_locally(text, max_segments=5)
        assert max(len(seg) for seg in segments) <= 1500, [len(s) for s in segments]
        assert len(segments) > 5, "内容装不进 5 段时必须多分几条而不是超长一段"

    def test_unpunctuated_long_segment_stays_under_platform_limit(self) -> None:
        text = "A" * 5000
        segments = split_text_locally(text, max_segments=5)
        assert max(map(len, segments)) <= 1500, [len(segment) for segment in segments]
        assert "".join(segments) == text

    def test_long_segment_split_keeps_placeholder_lookalikes(self) -> None:
        text = "a" * 1499 + "\ue0000" + "b" * 1500 + "\ue001"
        assert "".join(split_oversized_segments([text])) == text

    def test_single_row_table_at_buffer_end_kept(self) -> None:
        """只有一行的表、又恰好处在缓冲区末尾（还没有行尾换行）时，整条正则必须
        还能命中：主体那一支要求至少一条以换行收尾的完整行，单行表只有尾部一支。"""
        assert split_text_locally("| a。 | b |", max_segments=5) == ["| a。 | b |"]

    def test_table_kept_whole(self) -> None:
        table = "| 项目 | 状态 |\n| --- | --- |\n| 备份 | 完成。 |\n| 升级 | 进行中 |"
        assert split_text_locally(table, max_segments=10) == [table]

    def test_table_tail_row_without_closing_pipe_kept(self) -> None:
        """流式缓冲区末尾那行常还没收到行尾竖线。它必须并进同一张表：否则行内的
        句号就是切点，切开后两条消息都不是完整表格行。"""
        table = "| 城市 | 数量 |\n| --- | --- |\n| 上海 | 98。"
        assert split_text_locally(table, max_segments=10) == [table]

    def test_table_with_crlf_endings_kept(self) -> None:
        """保留表格内部行尾，表格与正文分开时去掉边界处的完整 CRLF。"""
        segments = split_text_locally(
            "前一句。\r\n| a | b |\r\n| c | d |\r\n结尾。", max_segments=10
        )
        assert segments == ["前一句", "| a | b |\r\n| c | d |", "结尾"]

    @pytest.mark.parametrize(
        "text",
        ["用 `foo()` 和 `bar?` 两个函数就够了。", "这条 `a[0](b)` 会踩到括号 stage"],
        ids=["paren-question", "brackets"],
    )
    def test_inline_code_kept_whole(self, text: str) -> None:
        """行内代码里的 ! ? () 是代码字符:不遮罩就会被标点与括号 stage 拦腰切开,
        两条消息的反引号都不配对,用户看到的是坏掉的 markdown。
        句末句号会被剥掉,这是产品规则,比对时排除。"""
        out = split_text_locally(text, max_segments=5)
        assert len(out) == 1, out
        assert out[0].replace("。", "") == text.replace("。", "")

    @pytest.mark.parametrize(
        "text",
        [
            "```html\n<think>visible</think>\n```",
            "`<think>visible</think>`",
        ],
        ids=["fenced-code", "inline-code"],
    )
    def test_thinking_tags_inside_markdown_code_are_visible(self, text: str) -> None:
        assert split_text_locally(text, max_segments=5) == [text]

    def test_long_inline_code_kept_whole(self) -> None:
        code = "`" + "a" * 220 + "!" + "b" * 20 + "`"
        segments = split_text_locally(f"前文 {code} 后文。", max_segments=10)
        assert sum(code in segment for segment in segments) == 1, segments

    def test_overlong_markdown_atoms_still_respect_message_limit(self) -> None:
        segments = split_oversized_segments(["```text\n" + "x" * 1600 + "\n```"])
        assert all(len(segment) <= 1500 for segment in segments)
        assert "".join(segments) == "```text\n" + "x" * 1600 + "\n```"

    def test_multiple_short_markdown_atoms_still_respect_message_limit(self) -> None:
        segments = split_oversized_segments(
            [
                "https://example.com/"
                + "a" * 780
                + " "
                + "https://example.com/"
                + "b" * 780
            ]
        )
        assert all(len(item) <= 1500 for item in segments)
        assert (
            "".join(segments)
            == "https://example.com/"
            + "a" * 780
            + " "
            + "https://example.com/"
            + "b" * 780
        )

    def test_unclosed_backtick_is_not_masked(self) -> None:
        """未闭合的反引号不能被当行内代码:否则整段正文会被吞进一个原子、
        该切的地方全不切。"""
        text = "他说 `这里没闭合。第二句在这里。"
        out = split_text_locally(text, max_segments=5)
        assert "".join(out).replace(" ", "").count("第二句") == 1
        assert len(out) > 1

    def test_url_atom_stops_at_ascii_close_paren(self) -> None:
        """URL 原子尾部不排除 ")" 时会吞掉闭括号与紧邻中文，括号 stage 就看不到那对括号。"""
        assert split_text_locally("看 https://a.com/x)(笑)", max_segments=5) == [
            "看 https://a.com/x)",
            "(笑)",
        ]

    def test_oversized_link_kept_whole_next_to_fence(self) -> None:
        """降级链接扫描与围栏遮罩串行：链接紧贴围栏时两边都整块保留，占位符不嵌套。"""
        link = "[" + "文" * 201 + "](https://example.com/a)"
        fence = "```py\nprint(1)\n```"
        text = f"看{link}然后\n{fence}\n结束"
        segments = split_text_locally(text, max_segments=5)
        joined = "".join(segments)
        assert "\ue000" not in joined and "\ue001" not in joined, segments
        assert any(link in segment for segment in segments), segments
        assert any(fence in segment for segment in segments), segments
        assert same_content(segments, text), segments

    def test_link_inside_fence_not_rescanned(self) -> None:
        """围栏先遮罩：围栏里的 ]( 不会被降级链接扫描当成新链接再切一遍。"""
        text = "```md\n[a](https://e.test/x)\n```"
        assert split_text_locally(text, max_segments=5) == [text]

    def test_malformed_nested_link_keeps_prefix(self) -> None:
        text = "[[[a]( )END"
        segments = split_text_locally(text, max_segments=20)
        assert "".join(segments) == text

    def test_nested_link_text_kept_whole(self) -> None:
        """链接文本里再套链接时外层要整块保留。

        _MD_LINK_RE 在第一个 "](...)" 处收口，外层链接只剩裸 "]" 与 "(地址)"，
        括号 stage 会把一条链接拆成「正文 + 裸括号 + 地址」——内容还在，语义已坏。
        """
        text = "x [text [nested](https://x.test/a) tail](https://y.test/b) z"
        assert split_text_locally(text, max_segments=5) == [text]

    def test_adjacent_links_kept_whole(self) -> None:
        text = "看[a](https://a.test/1)和[b](https://b.test/2)结束"
        assert split_text_locally(text, max_segments=5) == [text]

    def test_link_url_with_parens_kept_whole(self) -> None:
        """URL 带配平括号（维基常见）时既有行为不能退化。"""
        text = "看[文档](https://en.wikipedia.org/wiki/Foo_(bar))结束"
        assert split_text_locally(text, max_segments=5) == [text]

    def test_fence_inside_fence_kept_whole(self) -> None:
        """```` 块里的内层 ``` 不能被当成闭合：否则整块仍被拆碎。

        文档里用四个反引号包住含围栏的示例是常见写法，模型也会这么给。
        """
        text = "````md\n```py\nx=1\n```\n````"
        segments = split_text_locally(text, max_segments=5)
        assert segments == [text], segments

    def test_atom_placeholders_do_not_nest(self) -> None:
        text = "？[文档](https://e.test/a?b=1)。。https://example.com/a?b=1&c=2````md\n```\ninner\n```\n````。"
        segments = split_text_locally(text, max_segments=1)
        joined = "".join(segments)
        assert "\ue000" not in joined and "\ue001" not in joined
        assert same_content(segments, text)

    @pytest.mark.parametrize(
        "text",
        ["`x```x```!`", "| ```x``` |"],
        ids=["inline-code", "table"],
    )
    def test_fence_placeholder_is_not_swallowed_by_other_masks(self, text: str) -> None:
        segments = split_text_locally(text, max_segments=10)
        assert "".join(segments) == text
        assert "\ue000" not in "".join(segments)


class TestActionAndBrackets:
    def test_merge_brackets_nested(self) -> None:
        assert merge_segments_balancing_brackets(["（外（内）外）", "后"]) == [
            "（外（内）外）",
            "后",
        ]

    def test_merge_flushes_trailing_unbalanced_buffer(self) -> None:
        """末段左括号未闭合时，buffer 必须作为最后一段发出（不能丢内容）。"""
        assert merge_segments_balancing_brackets(["（a", "b"]) == ["（ab"]
        assert merge_segments_balancing_brackets(["完", "（未闭合"]) == [
            "完",
            "（未闭合",
        ]

    def test_split_text_at_brackets_all_pairs(self) -> None:
        """四对括号都要能在拆分阶段独立成段，不能只识别第一对。"""
        for open_b, close_b in (("（", "）"), ("【", "】"), ("[", "]"), ("(", ")")):
            assert split_text_at_brackets(f"正文{open_b}动作{close_b}继续") == [
                "正文",
                f"{open_b}动作{close_b}",
                "继续",
            ]


class TestCapSegments:
    def test_joiner_survives_when_capped_groups_split(self) -> None:
        segments = cap_segments(["a" * 800, "b" * 800], max_segments=1, joiner="\n")
        assert max(map(len, segments)) <= 1500
        assert "".join(segments) == "a" * 800 + "\n" + "b" * 800


class TestPromptAndDelay:
    def test_prompt_contains_text_and_style(self) -> None:
        prompt = build_segmentation_prompt("原文内容", "active", 4)
        assert "原文内容" in prompt
        assert "最多分成 4 条" in prompt
        assert "活泼" in prompt

    def test_delay_clamped_when_max_below_base(self) -> None:
        delay = calculate_send_delay("abc", 5.0, 0.0, 1.0)
        assert delay <= 1.0

    def test_delay_jitter_is_applied(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """抖动必须真的加到延迟上（去掉 uniform 调用后本测试变红）。"""
        monkeypatch.setattr(
            "astrbot_plugin_smart_segmentation.segmentation.random.uniform",
            lambda _a, b: b,
        )
        assert calculate_send_delay("abcd", 1.0, 0.1, 9.0) == pytest.approx(
            1.4 + DELAY_JITTER_SECONDS
        )
        monkeypatch.setattr(
            "astrbot_plugin_smart_segmentation.segmentation.random.uniform",
            lambda a, _b: a,
        )
        assert calculate_send_delay("abcd", 1.0, 0.1, 9.0) == pytest.approx(1.4)


class TestPlaceholderEscape:
    def test_local_placeholder_lookalike_kept(self) -> None:
        """正文自带「U+E000 数字 U+E001」时，编号落在 atoms 下标内就被当成占位符。

        还原阶段分不清哪段是遮罩函数写入的，正文片段被原子内容顶替、原子再出现一次。
        """
        text = "看\ue0000\ue001然后 http://x.com/a"
        segments = split_text_locally(text, max_segments=5)
        joined = "".join(segments)
        assert joined == text, segments
        assert joined.count("http://x.com/a") == 1, segments

    def test_model_output_placeholder_lookalike_kept(self) -> None:
        """模型路径共用同一套遮罩，同形字符在那里同样是内容损坏。"""
        text = "看\ue0000\ue001然后 http://x.com/a"
        raw = json.dumps([text], ensure_ascii=False)
        segments = parse_segments_from_model_output(raw, max_segments=5)
        joined = "".join(segments)
        assert joined == text, segments
        assert joined.count("http://x.com/a") == 1, segments


def test_table_does_not_swallow_the_paragraph_after_it() -> None:
    """表格是原子，但表格后面的换行不是。

    此前表格正则把行尾换行一起吞进原子，紧跟其后的正文被黏成同一段，
    一条消息里塞进表格与正文两段无关内容。
    """
    text = "| 项 | 值 |\n| a | 1 |\n紧跟表格后面的正文。另一个句子。"
    segments = split_text_locally(text, max_segments=10)
    assert segments[0].strip() == "| 项 | 值 |\n| a | 1 |", segments
    assert any("紧跟表格" in seg for seg in segments[1:]), segments


def test_markdown_title_link_stays_whole() -> None:
    """`[文档](url "标题")` 是合法的 CommonMark 链接，整块保留。

    URL 后的空白让它命中不了普通链接正则，漏遮之后括号 stage 会把链接
    拆成「文档」和「(url "标题")」两条，用户收到的是坏掉的链接。
    """
    text = '点这个 [文档](https://example.com/a "标题") 看看。然后还有一句。'
    segments = split_text_locally(text, max_segments=10)
    # 链接必须整块落在某一段里：拼接后再查会掩盖被切开的事实。
    assert any('[文档](https://example.com/a "标题")' in seg for seg in segments), (
        segments
    )


def test_nested_link_stays_whole_and_long_title_link_is_bounded() -> None:
    """嵌套短链接保持完整；超长标题链接保住内容和平台长度上限。

    `_bracket_link_spans`（嵌套方括号）与 `_long_link_spans`（超长 URL）都靠
    「URL 到第一个空白为止」判终点，标题链接在 URL 后有空白，于是它们把链接
    判成不合法、漏遮，括号 stage 随后把整条链接拆成两条消息。
    """
    nested = '看[外[内]层](https://a.com/x "T")文字结束'
    segments = split_text_locally(nested, max_segments=10)
    assert any('[外[内]层](https://a.com/x "T")' in seg for seg in segments), segments

    long_url = "看[文档](https://a.com/" + "x" * 3000 + ' "T")之后结束'
    segments = split_text_locally(long_url, max_segments=10)
    assert all(len(segment) <= 1500 for segment in segments)
    assert "".join(segments) == long_url


@pytest.mark.parametrize(
    "source,parts",
    [
        ("你好，朋友。再见", ["你好朋友", "再见"]),
        ("数值3.14。再见", ["数值3.", "14。再见"]),
        ("Order 123456; thank you.", ["Order 123", "456; thank you."]),
        ("约.5元", ["约", "5元"]),
        ("明天12:30开会", ["明天12", ":30开会"]),
        ("看https://example.com/a;b。再见", ["看https://example.com/a", "b。再见"]),
    ],
    ids=[
        "internal-comma",
        "decimal-boundary",
        "integer-boundary",
        "leading-decimal",
        "time-boundary",
        "url-boundary",
    ],
)
def test_same_content_rejects_changed_punctuation_numbers_and_urls(source, parts):
    assert not same_content(parts, source, tail_clean_enabled=True)
