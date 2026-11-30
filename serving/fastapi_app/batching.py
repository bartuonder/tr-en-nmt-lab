"""Queue translation requests and run them in batches, one batch at a time."""

import asyncio
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass


@dataclass
class _Request:
    sentences: list[str]
    translations: asyncio.Future[list[str]]
    arrived: float


class MicroBatcher:
    """With ``merge``, a batch collects whole requests: up to ``max_batch`` sentences, until the
    oldest has waited ``max_wait_ms``. Without it, every request is a batch of its own.
    """

    def __init__(
        self,
        translate: Callable[[list[str]], list[str]],
        *,
        max_batch: int = 32,
        max_wait_ms: float = 5.0,
        merge: bool = True,
        on_batch: Callable[[int], None] = lambda sentences: None,
    ) -> None:
        if max_batch < 1 or max_wait_ms < 0:
            raise ValueError("need max_batch >= 1 and max_wait_ms >= 0")
        self.translate, self.on_batch = translate, on_batch
        self.max_batch, self.max_wait = max_batch, max_wait_ms / 1000
        self.merge = merge
        self._queue: asyncio.Queue[_Request] = asyncio.Queue()
        self._worker: asyncio.Task[None] | None = None
        # One thread: the translator handles one batch at a time.
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="translate")

    def start(self) -> None:
        self._worker = asyncio.get_running_loop().create_task(self._run())

    async def stop(self) -> None:
        """Stop the worker and fail every request that has no translation yet."""
        worker, self._worker = self._worker, None
        if worker is not None:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
        while not self._queue.empty():
            _fail([self._queue.get_nowait()], RuntimeError("the server is shutting down"))
        # A batch may still be running; waiting for it must not block the event loop.
        await asyncio.to_thread(self._executor.shutdown)

    async def submit(self, sentences: Sequence[str]) -> list[str]:
        if self._worker is None:
            raise RuntimeError("the batcher is not running")
        loop = asyncio.get_running_loop()
        request = _Request(list(sentences), loop.create_future(), loop.time())
        self._queue.put_nowait(request)
        return await request.translations

    async def _run(self) -> None:
        held: _Request | None = None
        batch: list[_Request] = []
        try:
            while True:
                batch = [held or await self._queue.get()]
                held = await self._fill(batch) if self.merge else None
                await self._process(batch)
        finally:
            unfinished = batch + ([held] if held else [])
            _fail(unfinished, RuntimeError("the server is shutting down"))

    async def _fill(self, batch: list[_Request]) -> _Request | None:
        """Add requests to ``batch``; return one that was taken but does not fit."""
        size = len(batch[0].sentences)
        deadline = batch[0].arrived + self.max_wait
        while size < self.max_batch:
            if not self._queue.empty():
                request = self._queue.get_nowait()
            else:
                try:
                    async with asyncio.timeout_at(deadline):
                        request = await self._queue.get()
                except TimeoutError:
                    break
            if size + len(request.sentences) > self.max_batch:
                return request
            batch.append(request)
            size += len(request.sentences)
        return None

    async def _process(self, batch: list[_Request]) -> None:
        sentences = [sentence for request in batch for sentence in request.sentences]
        self.on_batch(len(sentences))
        loop = asyncio.get_running_loop()
        try:
            translations = await loop.run_in_executor(self._executor, self.translate, sentences)
            if len(translations) != len(sentences):
                raise RuntimeError(f"{len(translations)} translations for {len(sentences)}")
        except Exception as error:
            _fail(batch, error)
            return
        start = 0
        for request in batch:
            end = start + len(request.sentences)
            # A request whose client has gone away is already cancelled.
            if not request.translations.done():
                request.translations.set_result(translations[start:end])
            start = end


def _fail(requests: Sequence[_Request], error: Exception) -> None:
    for request in requests:
        if not request.translations.done():
            request.translations.set_exception(error)
