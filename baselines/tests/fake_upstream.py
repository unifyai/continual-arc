"""A minimal OpenAI-compatible upstream for tests: records what it was sent."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeUpstream:
    def __init__(self, reply: str = "OK", cost: float = 0.00025, status: int | list[int] = 200,
                 error: dict | None = None, reasoning: str | None = None, replies: list[str] | None = None,
                 broken: bool = False, window: int | None = None):
        self.reply, self.cost, self.error = reply, cost, error  # error: the JSON body of a non-streamed 4xx or 5xx
        # a bring-your-own-key call: what the model's provider billed the key's owner, where ``cost`` is OpenRouter's fee
        self.byok: float | None = None
        self.key_usage = 0.0  # what GET /key says the key has spent of OpenRouter's credit
        self.key_byok_usage = 0.0  # and what providers billed the key's owner directly, on its bring-your-own-key calls
        # a vLLM server's max_model_len: a prompt (a token per character of its messages' text) and the reply budget a
        # call asks that together pass it are refused as vLLM refuses them, a 400 before any stream; a call that asks
        # no budget is refused only for a prompt that passes it alone
        self.window = window
        self.broken = broken  # a streamed reply stops after its first chunk and the connection closes, as a dying upstream's
        self.replies = list(replies) if replies else None  # a scripted sequence of replies; its last value repeats
        self.reasoning = reasoning  # sent as the reply's reasoning_content (a delta of its own when streamed)
        self._statuses = list(status) if isinstance(status, (list, tuple)) else [status]
        self.requests: list[dict] = []
        self._server: ThreadingHTTPServer | None = None

    @property
    def status(self) -> int:
        """The status of the next response: a scripted sequence is consumed, its last value repeats."""
        return self._statuses.pop(0) if len(self._statuses) > 1 else self._statuses[0]

    @status.setter
    def status(self, value: int | list[int]) -> None:
        self._statuses = list(value) if isinstance(value, (list, tuple)) else [value]

    def start(self) -> FakeUpstream:
        upstream = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_):
                pass

            def do_GET(self):
                # a model list as OpenRouter serves it, with the provider's advertised window
                upstream.requests.append({"path": self.path, "body": None,
                                          "authorization": self.headers.get("Authorization")})
                data = json.dumps({"data": {"usage": upstream.key_usage, "byok_usage": upstream.key_byok_usage}}
                                  if self.path.endswith("/key") else
                                  {"data": [{"id": "vendor/model", "context_length": 1_050_000,
                                             "top_provider": {"context_length": 1_050_000}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length) or b"{}")
                upstream.requests.append({"path": self.path, "body": body,
                                          "authorization": self.headers.get("Authorization"),
                                          "rank": self.headers.get("X-data-parallel-rank"),
                                          "headers": dict(self.headers.items())})
                if upstream.window is not None and self.refuse_overrun(body):
                    return
                gen = f"gen-{len(upstream.requests)}"
                if upstream.replies:
                    upstream.reply = upstream.replies.pop(0) if len(upstream.replies) > 1 else upstream.replies[0]
                # the provider's charge as OpenRouter reports it: on a call it served itself, the same as its own cost
                usage = {"prompt_tokens": 12, "completion_tokens": 3,
                         "completion_tokens_details": {"reasoning_tokens": 2}, "cost": upstream.cost,
                         "is_byok": upstream.byok is not None,
                         "cost_details": {"upstream_inference_cost": upstream.cost if upstream.byok is None else upstream.byok}}
                # a vLLM server asked for return_token_ids: the prompt's ids (here: one per message,
                # then 1, 2) and the reply's (7, 8)
                ids = bool(body.get("return_token_ids"))
                prompt_ids = [len(body.get("messages") or []), 1, 2]
                if body.get("stream"):
                    self.send_response(upstream.status)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    chunks = [
                        {"id": gen, "model": "vendor/model", "choices": [{"delta": {"content": upstream.reply}, "finish_reason": None}]},
                        {"id": gen, "model": "vendor/model", "choices": [{"delta": {}, "finish_reason": "stop"}]},
                        {"id": gen, "model": "vendor/model", "choices": [], "usage": usage},
                    ]
                    if ids:
                        chunks[0]["prompt_token_ids"] = prompt_ids
                        chunks[0]["choices"][0]["token_ids"] = [7]
                        chunks[1]["choices"][0]["token_ids"] = [8]
                    if upstream.reasoning is not None:
                        chunks.insert(0, {"id": gen, "model": "vendor/model", "choices": [
                            {"delta": {"reasoning_content": upstream.reasoning}, "finish_reason": None}]})
                    for chunk in chunks:
                        data = b"data: " + json.dumps(chunk).encode() + b"\n\n"
                        self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                        if upstream.broken:
                            self.wfile.flush()
                            self.close_connection = True
                            return
                    done = b"data: [DONE]\n\n"
                    self.wfile.write(b"%x\r\n%s\r\n0\r\n\r\n" % (len(done), done))
                    self.wfile.flush()
                    return
                payload = {"id": gen, "model": "vendor/model",
                           "choices": [{"message": {"role": "assistant", "content": upstream.reply},
                                        "finish_reason": "stop"}],
                           "usage": usage}
                if upstream.reasoning is not None:
                    payload["choices"][0]["message"]["reasoning_content"] = upstream.reasoning
                if ids:
                    payload["prompt_token_ids"] = prompt_ids
                    payload["choices"][0]["token_ids"] = [7, 8]
                status = upstream.status
                data = json.dumps(upstream.error if status >= 400 and upstream.error else payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("X-Request-Id", "req-1")
                self.end_headers()
                self.wfile.write(data)

            def refuse_overrun(self, body: dict) -> bool:
                prompt = sum(len(m["content"]) for m in body.get("messages") or [] if isinstance(m.get("content"), str))
                budget = body.get("max_completion_tokens") or body.get("max_tokens") or 0
                if prompt + budget <= upstream.window:
                    return False
                message = (f"This model's maximum context length is {upstream.window} tokens. However, you requested "
                           f"{budget} output tokens and your prompt contains {prompt} input tokens, for a total of "
                           f"{prompt + budget} tokens. Please reduce the length of the input prompt or the number of "
                           "requested output tokens.")
                data = json.dumps({"error": {"message": message, "type": "BadRequestError", "param": "input_tokens",
                                             "code": 400}}).encode()
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return True

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()

    @property
    def base_url(self) -> str:
        assert self._server is not None
        return f"http://127.0.0.1:{self._server.server_address[1]}/v1"
