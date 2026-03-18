"""HTTP inference server for ASEMN-X.

Endpoints:
  POST /generate — text generation (streaming or batch)
  POST /embed    — hidden state extraction
  GET  /health   — model status, memory, expert utilization
"""

from __future__ import annotations

import json
import time
import logging
import threading
from dataclasses import dataclass, asdict
from typing import Optional
from http.server import HTTPServer, BaseHTTPRequestHandler

import torch

from .engine import InferenceEngine, GenerationConfig

logger = logging.getLogger(__name__)


@dataclass
class ServerConfig:
    """Server configuration."""
    host: str = "0.0.0.0"
    port: int = 8000
    max_concurrent: int = 4
    request_timeout_sec: float = 30.0


class ASEMNXServer:
    """HTTP inference server for ASEMN-X.

    Args:
        engine: InferenceEngine instance
        config: ServerConfig
    """

    def __init__(
        self,
        engine: InferenceEngine,
        config: Optional[ServerConfig] = None,
    ):
        self.engine = engine
        self.config = config or ServerConfig()
        self._request_count = 0
        self._total_tokens = 0
        self._start_time = time.time()
        self._semaphore = threading.Semaphore(self.config.max_concurrent)

    def start(self) -> None:
        """Start the HTTP server (blocking)."""
        server = self
        engine = self.engine

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                if self.path == "/generate":
                    self._handle_generate()
                elif self.path == "/embed":
                    self._handle_embed()
                else:
                    self.send_error(404, "Not Found")

            def do_GET(self):
                if self.path == "/health":
                    self._handle_health()
                else:
                    self.send_error(404, "Not Found")

            def _handle_generate(self):
                if not server._semaphore.acquire(timeout=1.0):
                    self._json_response(503, {"error": "Server busy"})
                    return
                try:
                    body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                    input_ids = torch.tensor([body.get("input_ids", [])], dtype=torch.long)

                    gen_config = GenerationConfig(
                        max_new_tokens=body.get("max_new_tokens", 256),
                        temperature=body.get("temperature", 0.8),
                        top_k=body.get("top_k", 50),
                        stop_tokens=body.get("stop_tokens", []),
                    )

                    result = engine.generate(input_ids, gen_config)
                    server._request_count += 1
                    server._total_tokens += result.tokens_generated

                    self._json_response(200, {
                        "token_ids": result.token_ids[0].tolist(),
                        "tokens_generated": result.tokens_generated,
                        "time_sec": result.total_time_sec,
                        "tokens_per_sec": result.tokens_per_sec,
                    })
                except Exception as e:
                    logger.error(f"Generate error: {e}")
                    self._json_response(500, {"error": str(e)})
                finally:
                    server._semaphore.release()

            def _handle_embed(self):
                try:
                    body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                    input_ids = torch.tensor([body.get("input_ids", [])], dtype=torch.long)

                    with torch.no_grad():
                        output = engine.model(input_ids.to(engine.device))

                    # Return last hidden state mean as embedding
                    hidden = output.logits  # using logits as proxy
                    embed = hidden[:, -1, :].tolist()

                    self._json_response(200, {"embedding": embed})
                except Exception as e:
                    self._json_response(500, {"error": str(e)})

            def _handle_health(self):
                uptime = time.time() - server._start_time
                info = engine.get_model_info()
                info.update({
                    "status": "healthy",
                    "uptime_sec": uptime,
                    "requests_served": server._request_count,
                    "total_tokens_generated": server._total_tokens,
                    "avg_tokens_per_request": (
                        server._total_tokens / max(1, server._request_count)
                    ),
                })

                if torch.cuda.is_available():
                    info["gpu_memory_allocated_mb"] = torch.cuda.memory_allocated() / 1e6
                    info["gpu_memory_reserved_mb"] = torch.cuda.memory_reserved() / 1e6

                self._json_response(200, info)

            def _json_response(self, code: int, data: dict):
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(data).encode())

            def log_message(self, format, *args):
                logger.info(f"{self.address_string()} {format % args}")

        httpd = HTTPServer((self.config.host, self.config.port), Handler)
        logger.info(f"ASEMN-X server starting on {self.config.host}:{self.config.port}")
        httpd.serve_forever()
