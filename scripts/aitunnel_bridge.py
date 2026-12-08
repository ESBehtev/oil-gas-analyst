"""Local AITunnel adapter for clients that interpret OpenAI usage.cost as USD."""
import argparse
from decimal import Decimal, InvalidOperation
from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener


UPSTREAM = "https://api.aitunnel.ru"
ROUTES = {("GET", "/v1/models"), ("POST", "/v1/chat/completions"), ("POST", "/v1/responses")}
MAX_REQUEST = 32 * 1024 * 1024


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


open_upstream = build_opener(NoRedirect()).open


def convert_usage(document, rub_per_usd):
    if not isinstance(document, dict):
        return document
    # Responses streaming puts usage on the nested terminal response.
    if isinstance(document.get("response"), dict):
        convert_usage(document["response"], rub_per_usd)
    usage = document.get("usage")
    if not isinstance(usage, dict):
        return document
    amount = usage.get("cost_rub", usage.get("cost"))
    if amount is None:
        return document
    try:
        rubles = Decimal(str(amount))
    except InvalidOperation:
        return document
    if rubles.is_finite() and rubles >= 0:
        usage["cost_rub"] = float(rubles)
        usage["cost"] = float(rubles / rub_per_usd)
    return document


def convert_event(line, rub_per_usd):
    if not line.startswith(b"data:"):
        return line
    try:
        document = json.loads(line[5:])
    except ValueError:
        return line
    return b"data: " + json.dumps(convert_usage(document, rub_per_usd), ensure_ascii=False).encode() + b"\n"


def make_handler(token, rub_per_usd):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def send_json(self, status, document):
            payload = json.dumps(document, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def forward(self):
            if (self.command, self.path) not in ROUTES:
                self.send_json(404, {"error": {"message": "Unsupported route."}})
                return
            auth = self.headers.get("Authorization", "")
            if not compare_digest(auth.encode(), ("Bearer " + token).encode()):
                self.send_json(401, {"error": {"message": "Invalid credentials."}})
                return
            body = None
            if self.command == "POST":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    length = 0
                if not 0 < length <= MAX_REQUEST:
                    self.send_json(400, {"error": {"message": "Invalid request size."}})
                    return
                body = self.rfile.read(length)
            request = Request(UPSTREAM + self.path, data=body, method=self.command, headers={
                "Authorization": auth, "Content-Type": "application/json", "Accept-Encoding": "identity",
            })
            try:
                response = open_upstream(request, timeout=100)
            except HTTPError as error:
                self.send_json(error.code, {"error": {"message": f"AITunnel returned HTTP {error.code}."}})
                return
            except (URLError, OSError):
                self.send_json(502, {"error": {"message": "AITunnel unavailable."}})
                return

            with response:
                if response.headers.get_content_type() == "text/event-stream":
                    self.send_response(response.status)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    try:
                        for line in response:
                            self.wfile.write(convert_event(line, rub_per_usd))
                            self.wfile.flush()
                    except OSError:
                        self.close_connection = True
                    return
                try:
                    document = json.load(response)
                except (ValueError, OSError):
                    self.send_json(502, {"error": {"message": "Unreadable AITunnel response."}})
                    return
                self.send_json(response.status, convert_usage(document, rub_per_usd))

        do_GET = forward
        do_POST = forward

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8781)
    args = parser.parse_args()
    token = os.environ.get("LLM_API_KEY", "")
    try:
        rate = Decimal(os.environ.get("AITUNNEL_RUB_PER_USD", ""))
    except InvalidOperation:
        parser.error("Set AITUNNEL_RUB_PER_USD to a positive exchange rate.")
    if not token or not rate.is_finite() or rate <= 0:
        parser.error("Set LLM_API_KEY and a positive AITUNNEL_RUB_PER_USD.")
    with ThreadingHTTPServer((args.bind, args.port), make_handler(token, rate)) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
