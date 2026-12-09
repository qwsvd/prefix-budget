import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from cachelab.session_serving import Job, plan, run_job, summarize_jobs


class SessionServing(unittest.TestCase):
    def test_deterministic_append_only_prompts(self):
        tokens = list(range(40))
        short, jobs = plan(tokens, 21)
        self.assertEqual((short, jobs), plan(tokens, 21))
        self.assertEqual(len(jobs), 8)
        self.assertEqual([len(q) for q in jobs[0].prompts], [4096, 5632, 7168])
        for job in jobs:
            for a, b in zip(job.prompts, job.prompts[1:]):
                self.assertEqual(a, b[: len(a)])

    def test_local_stream_orders_turns_and_stops_after_error(self):
        seen = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                prompt = body["prompt"]
                seen.append((prompt, time.perf_counter()))
                if prompt == [7, 8]:
                    self.send_error(503)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                event = {
                    "choices": [{"text": "abc", "finish_reason": "length"}],
                    "usage": {"prompt_tokens": len(prompt), "completion_tokens": 64},
                }
                self.wfile.write(
                    f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n".encode()
                )

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            thread = threading.Thread(
                target=lambda: server.serve_forever(poll_interval=0.01)
            )
            thread.start()
            url = f"http://127.0.0.1:{server.server_port}"
            try:
                ok = run_job(
                    url,
                    "test",
                    time.perf_counter(),
                    Job(0, 0, ((1,), (1, 2), (1, 2, 3)), (0.02, 0.04)),
                )
                fail = run_job(
                    url,
                    "test",
                    time.perf_counter(),
                    Job(1, 0, ((7,), (7, 8), (7, 8, 9)), (0.02, 0.04)),
                )
            finally:
                server.shutdown()
                thread.join()
        self.assertEqual(
            [prompt for prompt, _ in seen], [[1], [1, 2], [1, 2, 3], [7], [7, 8]]
        )
        self.assertEqual(ok["status"], "completed")
        self.assertEqual(fail["turns"][1]["http_status"], 503)
        self.assertGreaterEqual(ok["elapsed_ms"], 60)
        self.assertGreaterEqual(ok["turns"][1]["due_ms"] - ok["turns"][0]["due_ms"], 20)
        self.assertGreaterEqual(ok["turns"][2]["due_ms"] - ok["turns"][1]["due_ms"], 40)
        self.assertEqual(summarize_jobs([ok, fail], 10000)["met_deadline"], 1)
        self.assertEqual(summarize_jobs([ok, fail], 50)["met_deadline"], 0)
