"""Triton Python backend: tokenize, translate with CTranslate2 and detokenize a batch."""

import os
from pathlib import Path

import numpy as np
import triton_python_backend_utils as pb_utils

from nmt.serving import Translator


class TritonPythonModel:
    def initialize(self, args: dict) -> None:
        bundle = Path(os.environ.get("NMT_BUNDLE", "/models/student"))
        self.translator = Translator(bundle, os.environ.get("NMT_DEVICE", "auto"))
        # The first call allocates memory on the device; no client should wait for it.
        self.translator.translate(["Merhaba."])
        pb_utils.Logger.log_info(
            f"serving {self.translator.info.model} on {self.translator.device} "
            f"({self.translator.compute_type})"
        )

    def execute(self, requests: list) -> list:
        """Translate the sentences of all requests as one batch and answer each request."""
        parsed = [self._read(request) for request in requests]
        batch = [line for lines, problem in parsed if problem is None for line in lines]
        translations = self.translator.translate(batch) if batch else []
        responses, start = [], 0
        for lines, problem in parsed:
            if problem is not None:
                # Reported to HTTP clients as a bad request.
                error = pb_utils.TritonError(problem, code=pb_utils.TritonError.INVALID_ARG)
                responses.append(pb_utils.InferenceResponse(output_tensors=[], error=error))
                continue
            rows = [[text.encode("utf-8")] for text in translations[start : start + len(lines)]]
            start += len(lines)
            output = pb_utils.Tensor("translation", np.array(rows, dtype=np.object_))
            responses.append(pb_utils.InferenceResponse(output_tensors=[output]))
        return responses

    def _read(self, request: object) -> tuple[list[str], str | None]:
        """The sentences of a request, or why it cannot be translated."""
        tensor = pb_utils.get_input_tensor_by_name(request, "text").as_numpy()
        try:
            lines = [row[0].decode("utf-8") for row in tensor]
        except UnicodeDecodeError:
            return [], "input is not valid UTF-8"
        for number, line in enumerate(lines):
            if problem := self.translator.problem(line):
                return lines, f"sentence {number}: {problem}"
        return lines, None
