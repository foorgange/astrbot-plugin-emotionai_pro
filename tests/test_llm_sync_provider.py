import asyncio
import os
import sys
import threading
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import tests.astrbot_stub  # noqa: E401,F401
import tests.bootstrap  # noqa: E401,F401

from emotionai_pro.emotion_expert import EmotionAnalysisExpert  # noqa: E402


class _Meta:
    id = "vendor/sync"
    model = "sync-model"
    type = "openai_chat_completion"


class SyncProvider:
    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()
        self.thread_id = None
        self.model = None
        self.prompt = None

    def meta(self):
        return _Meta()

    def text_chat(self, prompt=None, model=None):
        self.thread_id = threading.get_ident()
        self.model = model
        self.prompt = prompt
        self.started.set()
        self.release.wait(1)
        return "情感分析结果-" + "x" * 40


class TestSyncProviderRunsInThread(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.provider = SyncProvider()
        self.expert = EmotionAnalysisExpert(
            cache=None,
            secondary_llm_provider="vendor/sync",
            secondary_llm_model="sync-model",
        )

    async def test_sync_text_chat_does_not_block_event_loop(self):
        loop_thread_id = threading.get_ident()
        task = asyncio.create_task(
            self.expert._execute_llm_call(self.provider, "分析这段对话")
        )
        try:
            await asyncio.wait_for(
                asyncio.to_thread(self.provider.started.wait, 1), timeout=1
            )
            await asyncio.wait_for(asyncio.sleep(0), timeout=0.2)
            self.provider.release.set()
            result = await asyncio.wait_for(task, timeout=1)
        finally:
            self.provider.release.set()
            await asyncio.gather(task, return_exceptions=True)

        self.assertNotEqual(self.provider.thread_id, loop_thread_id)
        self.assertEqual(self.provider.prompt, "分析这段对话")
        self.assertEqual(self.provider.model, "sync-model")
        self.assertTrue(result.startswith("情感分析结果-"))

    async def test_sync_text_chat_timeout_still_applies(self):
        task = asyncio.create_task(
            self.expert._execute_llm_call(self.provider, "分析这段对话", timeout=0.01)
        )
        try:
            result = await asyncio.wait_for(task, timeout=0.5)
            self.assertIsNone(result)
        finally:
            self.provider.release.set()
            await asyncio.gather(task, return_exceptions=True)


if __name__ == "__main__":
    unittest.main()
