"""本地 Web 界面：贴文字 → 语法问题原文高亮标注，逐条接受/忽略。

    python3 -m zhfix.web            # http://127.0.0.1:8765
    python3 -m zhfix.web --port 9000
"""

import argparse
import json
import os
import pathlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .core import check_text, get_csc

STATIC = pathlib.Path(__file__).parent / "static" / "index.html"
MAX_CHARS = 200_000
_infer_lock = threading.Lock()  # torch 推理不并发


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, STATIC.read_bytes(), "text/html; charset=utf-8")
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/api/check":
            self.send_error(404)
            return
        try:
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n))
            text = req.get("text", "")
            if len(text) > MAX_CHARS:
                raise ValueError(f"文本超过 {MAX_CHARS} 字上限")
            with _infer_lock:
                edits = check_text(
                    text,
                    csc=bool(req.get("csc", True)),
                    style=bool(req.get("style", True)),
                    threshold=float(req.get("threshold", 0.90)),
                )
            from .edits import merge_edits

            cgec_error = llm_error = None
            if req.get("cgec"):
                from .extract import build_mask
                from . import cgec

                try:
                    with _infer_lock:
                        edits = merge_edits(edits + cgec.check(text, build_mask(text)))
                except Exception as exc:
                    cgec_error = str(exc)
            if req.get("llm"):
                from . import llm

                try:
                    edits = merge_edits(edits + llm.review(text))
                except Exception as exc:
                    llm_error = str(exc)
            payload = {"edits": [e.to_dict() for e in edits]}
            if cgec_error:
                payload["cgec_error"] = cgec_error
            if llm_error:
                payload["llm_error"] = llm_error
            body = json.dumps(payload, ensure_ascii=False).encode()
            self._send(200, body, "application/json; charset=utf-8")
        except Exception as exc:  # 返回给页面显示，不让服务挂掉
            body = json.dumps({"error": str(exc)}, ensure_ascii=False).encode()
            self._send(500, body, "application/json; charset=utf-8")

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        pass


def main():
    ap = argparse.ArgumentParser(prog="zhfix.web")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8765)))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-csc", action="store_true", help="不预载拼写模型")
    args = ap.parse_args()

    if not args.no_csc:
        print("加载拼写模型（首次约数秒）…", flush=True)
        get_csc()
        print("模型就绪。", flush=True)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"zhfix web: http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
