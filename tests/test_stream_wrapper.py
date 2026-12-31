from contextlib import aclosing

import pytest
from astrbot.api.event import MessageChain
from astrbot.api.message_components import Plain
from astrbot_plugin_smart_segmentation.settings import SegmentationSettings
from astrbot_plugin_smart_segmentation.streaming.wrapper import stream_realtime_segments

pytestmark = pytest.mark.asyncio


async def test_stream_sends_first_sentence_before_reading_next_chunk():
    async def chunks():
        yield MessageChain([Plain("第一")])
        yield MessageChain([Plain("句。第二")])
        pytest.fail("段末后已有正文时，首句应立即发出")

    settings = SegmentationSettings(streaming_min_chars=2)
    async with aclosing(stream_realtime_segments(chunks(), settings)) as stream:
        assert (await anext(stream)).get_plain_text() == "第一句。"


async def test_stream_hides_split_thinking_tag_and_keeps_code_example():
    async def chunks():
        yield MessageChain([Plain("<thi")])
        yield MessageChain([Plain("nk>内部内容</th")])
        yield MessageChain([Plain("ink>用 `<think>` 举例。")])

    settings = SegmentationSettings(streaming_min_chars=2)
    stream = stream_realtime_segments(chunks(), settings)
    assert [part.get_plain_text() async for part in stream] == ["用 `<think>` 举例。"]


async def test_stream_flushes_partial_reply_on_source_error():
    async def chunks():
        yield MessageChain([Plain("未发完的正文")])
        raise RuntimeError("provider disconnected")

    async with aclosing(
        stream_realtime_segments(chunks(), SegmentationSettings())
    ) as stream:
        assert (await anext(stream)).get_plain_text() == "未发完的正文"
        with pytest.raises(RuntimeError, match="provider disconnected"):
            await anext(stream)
