"""Manual desktop acceptance: isolated DEMO preview and Chrome CDP, no WebDriver download.

Run from the worktree: python tests/inspect_monitoring_ui.py
Requires installed Chrome and websocket-client (available with Selenium).
Writes two screenshots and an ignored JSON evidence file, then stops Chrome and the preview.
"""
import base64
import builtins
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Thread
import time
from urllib.request import urlopen

import websocket
from werkzeug.serving import make_server

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
real_import = builtins.__import__


def isolated_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level == 0 and name.split(".")[0] in {"app", "rag_engine", "ai_service", "api_usage", "openai",
                                "sentence_transformers", "faiss", "PyPDF2"}:
        raise AssertionError("Forbidden preview import: " + name)
    return real_import(name, globals, locals, fromlist, level)


builtins.__import__ = isolated_import
from preview_ui import create_preview_app


def main():
    assert ROOT.name == "RAG_Programing_Learning-stage3a-api-monitoring"
    run_root = ROOT / ".test-runs"
    run_root.mkdir(exist_ok=True)
    profile = Path(tempfile.mkdtemp(prefix="browser-monitoring-", dir=run_root))
    server = make_server("127.0.0.1", 0, create_preview_app())
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    chrome = Path("C:/Program Files/Google/Chrome/Application/chrome.exe")
    process = subprocess.Popen([
        str(chrome), "--headless=new", "--no-first-run", "--no-default-browser-check",
        "--disable-background-networking", "--disable-component-update", "--disable-sync",
        "--disable-default-apps", "--metrics-recording-only", "--disable-extensions",
        "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1",
        "--remote-debugging-address=127.0.0.1", "--remote-debugging-port=0",
        f"--user-data-dir={profile}", "about:blank"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ws = None
    requests, errors = [], []
    try:
        deadline = time.monotonic() + 30
        active = profile / "DevToolsActivePort"
        while not active.exists():
            if time.monotonic() > deadline or process.poll() is not None:
                raise RuntimeError("Chrome did not start")
            time.sleep(0.1)
        port = active.read_text().splitlines()[0]
        with urlopen(f"http://127.0.0.1:{port}/json/list", timeout=10) as response:
            target = next(item for item in json.load(response) if item["type"] == "page")
        ws = websocket.create_connection(target["webSocketDebuggerUrl"], timeout=15, suppress_origin=True)
        serial = 0

        def cdp(method, params=None):
            nonlocal serial
            serial += 1
            ws.send(json.dumps(dict(id=serial, method=method, params=params or {})))
            while True:
                event = json.loads(ws.recv())
                if event.get("method") == "Network.requestWillBeSent":
                    requests.append(event["params"]["request"]["url"])
                if event.get("method") == "Runtime.exceptionThrown":
                    errors.append(event["params"])
                if event.get("id") == serial:
                    if "error" in event:
                        raise RuntimeError(event["error"])
                    return event.get("result", {})

        def evaluate(expression):
            value = cdp("Runtime.evaluate", {"expression": expression, "returnByValue": True})
            assert "exceptionDetails" not in value, value
            return value.get("result", {}).get("value")

        def visit(suffix):
            cdp("Page.navigate", {"url": base + suffix})
            until = time.monotonic() + 15
            while not evaluate("document.readyState === 'complete' && document.getElementById('usage-status')?.textContent.includes('DEMO')"):
                assert time.monotonic() < until, "UI initialization timed out"
                time.sleep(0.1)

        def screenshot(filename):
            # Scroll the existing sidebar so the whole monitoring panel is visible.
            evaluate("""(() => {
                const panel = document.getElementById('info-panel');
                const heading = document.querySelector('.cost-heading');
                panel.scrollTop += heading.getBoundingClientRect().top - panel.getBoundingClientRect().top - 30;
            })()""")
            image = cdp("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": False})
            path = ROOT / "Screenshots" / filename
            path.write_bytes(base64.b64decode(image["data"]))
            return str(path.relative_to(ROOT))

        cdp("Page.enable")
        cdp("Runtime.enable")
        cdp("Network.enable")
        cdp("Network.setBlockedURLs", {"urls": ["*api.openai.com*", "*openai.com*"]})
        cdp("Emulation.setDeviceMetricsOverride", {
            "width": 1600, "height": 1200, "deviceScaleFactor": 1, "mobile": False})
        visit("/?view=conversation")
        assert evaluate("!document.getElementById('preview-banner').hidden")
        assert evaluate("document.getElementById('usage-last').textContent.includes('1520 razem')")
        assert evaluate("document.getElementById('usage-month').textContent.includes('0.028800 USD')")
        assert evaluate("!document.getElementById('usage-warning').hidden")
        assert evaluate("document.getElementById('usage-limits').textContent.includes('193000')")
        assert evaluate("getComputedStyle(document.getElementById('info-panel')).display !== 'none'")
        assert evaluate("document.documentElement.scrollWidth <= innerWidth")
        before = len(requests)
        evaluate("document.getElementById('usage-refresh').click()")
        assert len(requests) == before, "DEMO refresh must remain local"
        screenshots = [screenshot("api-monitoring-desktop-demo.png")]
        visit("/?view=conversation&usage=missing")
        for period in ("day", "month"):
            text = evaluate(f"document.getElementById('usage-{period}').textContent")
            assert "brak danych usage" in text and "brak wyceny" in text
            assert "0.000000 USD" not in text and "0 razem" not in text
        assert evaluate("document.getElementById('usage-limits').textContent.includes('—')")
        screenshots.append(screenshot("api-monitoring-missing-demo.png"))
        visit("/?usage=empty")
        assert evaluate("document.getElementById('usage-day').textContent.includes('brak wyceny')")
        assert not errors, errors
        assert all(url.startswith(base + "/") for url in requests), requests
        evidence = dict(browser=cdp("Browser.getVersion"), viewport="1600x1200", screenshots=screenshots,
                        scenarios=["measured-partial-warning", "missing-usage", "empty-period"],
                        external_requests=0, javascript_errors=0, result="PASS")
        (run_root / "api-monitoring-browser-review.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
        print(json.dumps(evidence, indent=2))
        cdp("Browser.close")
    finally:
        if ws is not None:
            ws.close()
        if process.poll() is None:
            process.terminate()
        process.wait(timeout=15)
        server.shutdown()
        thread.join(timeout=5)


if __name__ == "__main__":
    main()
