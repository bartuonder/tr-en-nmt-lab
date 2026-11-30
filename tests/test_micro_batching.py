import asyncio
import threading
from collections.abc import Callable, Coroutine

import pytest

from fastapi_app.batching import MicroBatcher


class Recorder:
    """A translator that records its batches and can be held closed."""

    def __init__(self, held: bool = False) -> None:
        self.batches: list[list[str]] = []
        self.release = threading.Event()
        self.entered = threading.Event()
        if not held:
            self.release.set()

    def __call__(self, sentences: list[str]) -> list[str]:
        self.batches.append(sentences)
        self.entered.set()
        assert self.release.wait(10)
        return [sentence.upper() for sentence in sentences]


def run(scenario: Callable[[], Coroutine]) -> object:
    return asyncio.run(asyncio.wait_for(scenario(), 20))


async def behind_a_busy_translator(
    translator: Recorder, batcher: MicroBatcher, requests: list[list[str]]
) -> list[list[str]]:
    """Queue the requests while a first one is being translated."""
    batcher.start()
    first = asyncio.create_task(batcher.submit(["first"]))
    await asyncio.to_thread(translator.entered.wait, 10)
    others = [asyncio.create_task(batcher.submit(request)) for request in requests]
    await asyncio.sleep(0.05)
    translator.release.set()
    results = await asyncio.gather(first, *others)
    await batcher.stop()
    return results


def test_waiting_requests_are_translated_together_and_answered_separately() -> None:
    translator = Recorder(held=True)
    batcher = MicroBatcher(translator, max_batch=8, max_wait_ms=1)

    results = run(lambda: behind_a_busy_translator(translator, batcher, [["a"], ["b", "c"]]))

    assert translator.batches == [["first"], ["a", "b", "c"]]
    assert results == [["FIRST"], ["A"], ["B", "C"]]


def test_a_batch_holds_whole_requests_up_to_the_limit() -> None:
    translator = Recorder(held=True)
    batcher = MicroBatcher(translator, max_batch=3, max_wait_ms=1)
    requests = [["a", "b"], ["c", "d"], ["e"], ["f", "g", "h", "i"]]

    results = run(lambda: behind_a_busy_translator(translator, batcher, requests))

    # "c d" does not fit after "a b"; the oversized last request is not split.
    assert translator.batches == [
        ["first"],
        ["a", "b"],
        ["c", "d", "e"],
        ["f", "g", "h", "i"],
    ]
    assert results[1:] == [["A", "B"], ["C", "D"], ["E"], ["F", "G", "H", "I"]]


def test_without_merging_every_request_is_its_own_batch() -> None:
    translator = Recorder(held=True)
    batcher = MicroBatcher(translator, max_batch=8, max_wait_ms=1, merge=False)

    run(lambda: behind_a_busy_translator(translator, batcher, [["a"], ["b", "c"], ["d"]]))

    assert translator.batches == [["first"], ["a"], ["b", "c"], ["d"]]


def test_a_batch_waits_for_later_requests() -> None:
    translator = Recorder()
    batcher = MicroBatcher(translator, max_batch=2, max_wait_ms=2000)

    async def scenario() -> float:
        batcher.start()
        loop = asyncio.get_running_loop()
        start = loop.time()
        first = asyncio.create_task(batcher.submit(["a"]))
        await asyncio.sleep(0.05)
        await asyncio.gather(first, batcher.submit(["b"]))
        await batcher.stop()
        return loop.time() - start

    elapsed = run(scenario)

    # Full after the second request, long before the wait is over.
    assert translator.batches == [["a", "b"]]
    assert elapsed < 1


def test_a_lone_request_leaves_after_the_wait() -> None:
    translator = Recorder()
    batcher = MicroBatcher(translator, max_batch=32, max_wait_ms=100)

    async def scenario() -> float:
        batcher.start()
        loop = asyncio.get_running_loop()
        start = loop.time()
        assert await batcher.submit(["a"]) == ["A"]
        await batcher.stop()
        return loop.time() - start

    assert 0.095 <= run(scenario) < 1


def test_sizes_are_reported() -> None:
    translator, sizes = Recorder(held=True), []
    batcher = MicroBatcher(translator, max_batch=8, max_wait_ms=1, on_batch=sizes.append)

    run(lambda: behind_a_busy_translator(translator, batcher, [["a"], ["b"]]))

    assert sizes == [1, 2]


@pytest.mark.parametrize("answer", ["raise", "short"])
def test_a_failing_batch_fails_its_requests_and_the_next_one_works(answer: str) -> None:
    def translate(sentences: list[str]) -> list[str]:
        if "bad" not in sentences:
            return sentences
        if answer == "short":
            return []
        raise ValueError("boom")

    batcher = MicroBatcher(translate, max_wait_ms=1)

    async def scenario() -> None:
        batcher.start()
        with pytest.raises((ValueError, RuntimeError)):
            await batcher.submit(["bad"])
        assert await batcher.submit(["good"]) == ["good"]
        await batcher.stop()

    run(scenario)


def test_a_cancelled_request_does_not_disturb_the_others() -> None:
    translator = Recorder(held=True)
    batcher = MicroBatcher(translator, max_batch=8, max_wait_ms=1)

    async def scenario() -> list[str]:
        batcher.start()
        first = asyncio.create_task(batcher.submit(["first"]))
        await asyncio.to_thread(translator.entered.wait, 10)
        gone = asyncio.create_task(batcher.submit(["gone"]))
        kept = asyncio.create_task(batcher.submit(["kept"]))
        await asyncio.sleep(0.01)
        gone.cancel()
        translator.release.set()
        await first
        result = await kept
        await batcher.stop()
        return result

    assert run(scenario) == ["KEPT"]


def test_stopping_fails_unanswered_requests() -> None:
    translator = Recorder(held=True)
    batcher = MicroBatcher(translator, max_batch=1)

    async def scenario() -> list:
        batcher.start()
        running = asyncio.create_task(batcher.submit(["running"]))
        await asyncio.to_thread(translator.entered.wait, 10)
        queued = asyncio.create_task(batcher.submit(["queued"]))
        await asyncio.sleep(0.01)
        loop = asyncio.get_running_loop()
        start = loop.time()
        loop.call_later(0.05, translator.release.set)
        await batcher.stop()
        # The event loop kept running, so the translator was released at once.
        assert loop.time() - start < 5
        return await asyncio.gather(running, queued, return_exceptions=True)

    errors = run(scenario)

    assert all(isinstance(error, RuntimeError) for error in errors)


def test_submitting_to_a_stopped_batcher_is_an_error() -> None:
    async def scenario() -> None:
        with pytest.raises(RuntimeError, match="not running"):
            await MicroBatcher(Recorder()).submit(["a"])

    run(scenario)


@pytest.mark.parametrize("settings", [{"max_batch": 0}, {"max_wait_ms": -1}])
def test_impossible_limits_are_refused(settings: dict) -> None:
    with pytest.raises(ValueError, match="max_batch"):
        MicroBatcher(Recorder(), **settings)
