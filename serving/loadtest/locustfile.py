"""Closed-loop clients that send one validation sentence per request; run by ``loadtest.run``."""

import itertools
import json
import os
import random
import time
from pathlib import Path

from locust import FastHttpUser, constant, events, task

from loadtest.targets import MODES, request_body, translations
from nmt.files import read_lines

MODE = MODES[os.environ["NMT_MODE"]]
SENTENCES = read_lines(Path(os.environ["NMT_SENTENCES"]))
SEED = int(os.environ["NMT_SEED"])
records: list[tuple[float, float, bool]] = []
users = itertools.count()
started = [0.0]


@events.test_start.add_listener
def begin(**kwargs: object) -> None:
    started[0] = time.perf_counter()


@events.quitting.add_listener
def write(**kwargs: object) -> None:
    Path(os.environ["NMT_RECORDS"]).write_text(json.dumps(records), encoding="utf-8")


class Client(FastHttpUser):
    wait_time = constant(0)

    def on_start(self) -> None:
        self.random = random.Random(f"{SEED}-{next(users)}")

    @task
    def translate(self) -> None:
        body = request_body(MODE.service, [self.random.choice(SENTENCES)])
        sent = time.perf_counter()
        with self.client.post(MODE.path, json=body, catch_response=True) as response:
            try:
                answered = translations(MODE.service, response.json())
                ok = response.status_code == 200 and len(answered) == 1
            except (KeyError, TypeError, ValueError):
                ok = False
            if ok:
                response.success()
            else:
                response.failure(f"status {response.status_code}")
        done = time.perf_counter()
        # Completion time since the start, latency in milliseconds, success.
        records.append((done - started[0], (done - sent) * 1000, ok))
