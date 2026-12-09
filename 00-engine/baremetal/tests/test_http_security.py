"""Exercise the firmware handler in a Linux process with an in-memory TCP slot."""
import json
from pathlib import Path
import random
import subprocess
import sys
import unittest

BIN = Path(sys.argv.pop(1) if len(sys.argv) > 1 else "build/native_http_sec").resolve()
HOST = b"Host: 10.0.0.1:8080"
TOKEN = b"0123456789abcdef0123456789abcdef"
AUTH = b"Authorization: Bearer " + TOKEN
CT = b"Content-Type: application/json"
MESSAGES = b'{"messages":[{"role":"user","content":"hi"}]}'
CHAT = b"POST /v1/chat/completions HTTP/1.1"


def request(line, *fields, body=b""):
    return b"\r\n".join((line, *fields, b"", body))


class HttpSecurity(unittest.TestCase):
    def exchange(self, wire, status, *args):
        out = subprocess.run([BIN, *args], input=wire, stdout=subprocess.PIPE,
                             check=True, timeout=2).stdout
        if status is None:
            self.assertEqual(out, b"")
            return
        headers, body = out.split(b"\r\n\r\n", 1)
        self.assertEqual(int(headers.split()[1]), status, out[:200])
        self.assertNotIn(b"access-control-allow-origin", headers.lower())
        return headers, body

    def test_local_tool_policy(self):
        subprocess.run([BIN, "tools"], check=True, timeout=2)

    def test_boot_token(self):
        result = subprocess.run([BIN, "entropy"], timeout=2)
        if result.returncode == 77:
            self.skipTest("RDRAND unavailable")
        self.assertEqual(result.returncode, 0)

    def test_minimal_health(self):
        _, body = self.exchange(request(b"GET /health HTTP/1.1", HOST), 200)
        self.assertEqual(json.loads(body), {"status": "ok"})

    def test_authentication(self):
        for route in (b"GET /v1/models", b"GET /apps/demo", b"GET /preview",
                      b"POST /v1/chat/completions"):
            for fields in ([], [b"Authorization: Bearer short"],
                           [AUTH[:-1] + b"0"], [b"X-Authorization: Bearer " + TOKEN]):
                headers, _ = self.exchange(request(route + b" HTTP/1.1", HOST, *fields), 401)
                self.assertIn(b"WWW-Authenticate: Bearer", headers)
        self.exchange(request(b"GET /v1/models HTTP/1.1", HOST, AUTH), 200)
        self.exchange(request(b"GET /v1/models HTTP/1.1", HOST, AUTH), 401, "no-token")
        self.exchange(request(CHAT, HOST, AUTH, CT, b"Content-Length: 0"), 400)
        self.exchange(request(b"OPTIONS * HTTP/1.1", HOST), 204)

    def test_content_type(self):
        field = b"Content-Length: " + str(len(MESSAGES)).encode()
        # Auth is checked before Content-Type.
        self.exchange(request(CHAT, HOST, b"Content-Type: text/plain", field, body=MESSAGES), 401)
        for bad_ct in ([], [b"Content-Type: text/plain"],
                       [b"Content-Type: application/x-www-form-urlencoded"],
                       [b"Content-Type: application/json-seq"]):
            self.exchange(request(CHAT, HOST, AUTH, *bad_ct, field, body=MESSAGES), 415)
        self.exchange(request(CHAT, HOST, AUTH, CT, CT, field, body=MESSAGES), 400)
        for ok_ct in (CT, b"Content-Type: APPLICATION/JSON; charset=utf-8",
                      b"content-type: application/json \t; charset=utf-8"):
            self.exchange(request(CHAT, HOST, AUTH, ok_ct, field, body=MESSAGES), 200)

    def test_completions(self):
        for streaming in (False, True):
            body = MESSAGES
            if streaming:
                body = body[:-1] + b',"stream":true}'
            field = b"content-LENGTH: " + str(len(body)).encode()
            headers, reply = self.exchange(request(CHAT, HOST, AUTH, CT, field, body=body), 200)
            if streaming:
                self.assertIn(b"text/event-stream", headers)
                self.assertIn(b"data: [DONE]", reply)
            else:
                self.assertIn("choices", json.loads(reply))

    def test_sandbox(self):
        for route in (b"/apps/demo", b"/preview"):
            headers, _ = self.exchange(request(b"GET " + route + b" HTTP/1.1", HOST, AUTH), 200)
            csp = next(line for line in headers.splitlines()
                       if line.startswith(b"Content-Security-Policy:"))
            self.assertIn(b"sandbox;", csp)
            self.assertIn(b"default-src 'none'", csp)
            self.assertIn(b"form-action 'none'", csp)

    def test_header_syntax(self):
        for fields in ([], [HOST, HOST], [b"Host: unknown.test:8080"],
                       [HOST, AUTH, AUTH], [HOST, b" folded"],
                       [HOST, b"Transfer-Encoding: chunked"],
                       [HOST, b"Content-Length : 0"],
                       [HOST, b"Content-Length: 0", b"content-length: 0"]):
            self.exchange(request(CHAT, *fields), 400)
        for value in (b"", b"-1", b"+1", b"3x", b"1 2", b"0,0"):
            self.exchange(request(CHAT, HOST, AUTH, b"Content-Length: " + value), 400)

    def test_decimal_bounds(self):
        for n in (2**32, 2**63, 2**64 - 1, 2**64, 2**128):
            self.exchange(request(CHAT, HOST, AUTH, b"Content-Length: " + str(n).encode()), 413)
        rng = random.Random(8080)
        for digits in (5, 10, 20, 40, 128):
            for _ in range(4):
                length = str(rng.randrange(10**digits, 10**(digits + 1))).encode()
                self.exchange(request(CHAT, HOST, AUTH, b"Content-Length: " + length), 413)
        # With a fixed-width field, changing the value preserves the header size.
        head = request(CHAT, HOST, AUTH, CT, b"Content-Length: 00000")
        room = 24576 - len(head)
        for delta, status in ((-1, 200), (0, 200), (1, 413)):
            n = room + delta
            wire = head.replace(b"00000", str(n).encode())
            self.exchange(wire + MESSAGES.ljust(min(n, room)), status)

    def test_partial_requests(self):
        self.exchange(request(CHAT, HOST, AUTH, CT, b"Content-Length: 3", body=b"ab"), None)
        self.exchange(request(CHAT, HOST, AUTH, CT, b"Expect: 100-continue", b"Content-Length: 3"), 100)
        self.exchange(request(CHAT, HOST, b"Expect: 100-continue", b"Content-Length: 3"), 401)
        self.exchange(request(CHAT, HOST, AUTH, CT, b"Content-Length: 3")[:-1], None)


if __name__ == "__main__":
    unittest.main()
