"""
Main Application Entrypoint for EmitenLab Platform.
Mounts API routes, serves interactive frontend UI, and supports:
1. Direct Python execution (`python backend/main.py`) -> starts Uvicorn/FastAPI server
2. Uvicorn ASGI (`uvicorn backend.main:app`) -> exposes FastAPI `app`
3. Streamlit / Streamlit Cloud (`streamlit run backend/main.py`) -> starts FastAPI
   in a background thread, proxies `/api/*` and `/static/*` through Streamlit's
   Tornado server, and embeds the UI.
"""

import asyncio
import base64
import gc
import json
import os
import socket
import sys
import threading
import time

# Ensure repository root is on sys.path before importing `backend.*`
# (fixes ModuleNotFoundError when Streamlit runs `backend/main.py` directly).
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from backend.api.routes import app

# Ensure Windows uses ProactorEventLoop so Playwright subprocesses can spawn cleanly
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

# Mount static web UI assets
static_dir = os.path.join(PROJECT_ROOT, "frontend", "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/")
async def serve_index():
    index_path = os.path.join(static_dir, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "EmitenLab API is running. UI index not found."}


BACKEND_HOST = "127.0.0.1"
BACKEND_PORT = int(os.environ.get("EMITENLAB_BACKEND_PORT", "8000"))
_server_lock = threading.Lock()
_server_started = False


def _is_port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


def ensure_backend_server_running(host: str = BACKEND_HOST, port: int = BACKEND_PORT) -> None:
    """Start the FastAPI/Uvicorn server once in a background daemon thread."""
    global _server_started
    with _server_lock:
        if _server_started or _is_port_open(host, port):
            _server_started = True
            return

        os.chdir(PROJECT_ROOT)
        import uvicorn

        config = uvicorn.Config(
            app,
            host=host,
            port=port,
            log_level="warning",
            access_log=False,
        )
        server = uvicorn.Server(config)
        # Signal handlers can only be registered on the main thread
        server.install_signal_handlers = lambda: None

        thread = threading.Thread(target=server.run, name="emitenlab-uvicorn", daemon=True)
        thread.start()
        _server_started = True

    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        if _is_port_open(host, port):
            return
        time.sleep(0.1)


def _install_tornado_proxy(backend_port: int = BACKEND_PORT) -> bool:
    """
    Proxy `/emitenlab`, `/api/*`, and `/static/*` on Streamlit's Tornado server
    to the local FastAPI backend so relative API calls work on Streamlit Cloud.
    """
    try:
        import tornado.httpclient
        import tornado.httpserver
        import tornado.web
        from tornado.routing import PathMatches, Rule
    except Exception:
        return False

    tornado_app = None
    for obj in gc.get_objects():
        try:
            if isinstance(obj, tornado.web.Application):
                tornado_app = obj
                break
            if isinstance(obj, tornado.httpserver.HTTPServer) and isinstance(
                getattr(obj, "request_callback", None), tornado.web.Application
            ):
                tornado_app = obj.request_callback
                break
        except Exception:
            continue

    if tornado_app is None:
        return False

    if getattr(tornado_app, "_emitenlab_proxy_installed", False):
        return True

    backend_base = f"http://{BACKEND_HOST}:{backend_port}"

    class _FastAPIProxyHandler(tornado.web.RequestHandler):
        SUPPORTED_METHODS = ("GET", "HEAD", "POST", "PUT", "DELETE", "PATCH", "OPTIONS")

        async def _forward(self):
            uri = self.request.uri or "/"
            if uri == "/emitenlab" or uri.startswith("/emitenlab?"):
                uri = "/" + uri[len("/emitenlab"):]
            elif uri.startswith("/emitenlab/"):
                uri = uri[len("/emitenlab"):]

            target_url = f"{backend_base}{uri}"
            headers = {
                k: v
                for k, v in self.request.headers.get_all()
                if k.lower() not in {"host", "content-length", "connection", "accept-encoding"}
            }
            body = self.request.body if self.request.method in {"POST", "PUT", "PATCH"} else None

            client = tornado.httpclient.AsyncHTTPClient()
            req = tornado.httpclient.HTTPRequest(
                url=target_url,
                method=self.request.method,
                headers=headers,
                body=body,
                allow_nonstandard_methods=True,
                request_timeout=120.0,
            )
            try:
                resp = await client.fetch(req, raise_error=False)
            except Exception as exc:
                self.set_status(502)
                self.finish(f"Backend proxy error: {exc}")
                return

            self.set_status(resp.code)
            for k, v in resp.headers.get_all():
                if k.lower() in {"transfer-encoding", "content-encoding", "content-length", "connection"}:
                    continue
                self.add_header(k, v)
            if resp.body:
                self.write(resp.body)
            self.finish()

        async def get(self, *args, **kwargs):
            await self._forward()

        async def head(self, *args, **kwargs):
            await self._forward()

        async def post(self, *args, **kwargs):
            await self._forward()

        async def put(self, *args, **kwargs):
            await self._forward()

        async def delete(self, *args, **kwargs):
            await self._forward()

        async def patch(self, *args, **kwargs):
            await self._forward()

        async def options(self, *args, **kwargs):
            await self._forward()

    proxy_rules = [
        Rule(PathMatches(r"/emitenlab(?:/.*)?"), _FastAPIProxyHandler),
        Rule(PathMatches(r"/api/.*"), _FastAPIProxyHandler),
        Rule(PathMatches(r"/static/.*"), _FastAPIProxyHandler),
    ]
    tornado_app.wildcard_router.rules[:0] = proxy_rules
    tornado_app._emitenlab_proxy_installed = True
    return True


def is_running_in_streamlit() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        if get_script_run_ctx() is not None:
            return True
    except Exception:
        pass
    try:
        import streamlit.runtime as rt
        return rt.exists()
    except Exception:
        return False


def _build_embedded_html() -> str:
    """
    Build a self-contained HTML version of index.html for Streamlit Cloud when
    the Tornado reverse proxy is unavailable. Inlines the logo and preloads
    FastAPI responses in-process via TestClient so no localhost/127.0.0.1
    browser requests are made.
    """
    from fastapi.testclient import TestClient

    index_path = os.path.join(static_dir, "index.html")
    with open(index_path, "r", encoding="utf-8") as f:
        html_content = f.read()

    # Inline logo as base64 data URI
    logo_path = os.path.join(static_dir, "emitenlab-logo.png")
    if os.path.exists(logo_path):
        with open(logo_path, "rb") as lf:
            b64_logo = base64.b64encode(lf.read()).decode("ascii")
        html_content = html_content.replace(
            "/static/emitenlab-logo.png",
            f"data:image/png;base64,{b64_logo}",
        )

    cache: dict = {}
    with TestClient(app) as client:
        for method, path, payload in [
            ("POST", "/api/spk/topsis", {}),
            ("GET", "/api/stocks", None),
            ("GET", "/api/mining/elbow", None),
            ("GET", "/api/mining/evaluation", None),
            ("GET", "/api/spk/criteria", None),
            ("GET", "/api/stocks/raw", None),
            *((("GET", f"/api/mining/clusters?k={k}", None)) for k in range(2, 7)),
        ]:
            try:
                resp = client.post(path, json=payload) if method == "POST" else client.get(path)
                if resp.status_code == 200:
                    cache[f"{method} {path}"] = resp.json()
            except Exception:
                pass

    cache_json = json.dumps(cache).replace("</", "<\\/")
    shim_script = f"""<script>
(function() {{
  const __CACHE__ = {cache_json};
  const __origFetch = window.fetch.bind(window);
  window.fetch = async function(input, init) {{
    const url = typeof input === 'string' ? input : (input && input.url) || '';
    const method = ((init && init.method) || 'GET').toUpperCase();
    if (url.startsWith('/api/')) {{
      const key = method + ' ' + url;
      if (Object.prototype.hasOwnProperty.call(__CACHE__, key)) {{
        return new Response(JSON.stringify(__CACHE__[key]), {{
          status: 200,
          headers: {{ 'Content-Type': 'application/json' }}
        }});
      }}
      if (method === 'GET' && url.startsWith('/api/stocks/raw?ticker=')) {{
        const allRaw = __CACHE__['GET /api/stocks/raw'];
        if (allRaw && Array.isArray(allRaw.data)) {{
          const t = decodeURIComponent(url.split('ticker=')[1].split('&')[0]).toUpperCase();
          const filtered = allRaw.data.filter(r => String(r.ticker || '').toUpperCase() === t);
          return new Response(JSON.stringify({{ count: filtered.length, ticker: t, data: filtered }}), {{
            status: 200,
            headers: {{ 'Content-Type': 'application/json' }}
          }});
        }}
      }}
      if (method === 'POST' && url === '/api/mining/cluster') {{
        try {{
          const body = JSON.parse((init && init.body) || '{{}}');
          const k = body.n_clusters || 3;
          const cached = __CACHE__['GET /api/mining/clusters?k=' + k];
          if (cached) {{
            return new Response(JSON.stringify(cached), {{
              status: 200,
              headers: {{ 'Content-Type': 'application/json' }}
            }});
          }}
        }} catch (_) {{}}
      }}
      return new Response(JSON.stringify({{ detail: 'Live endpoint unavailable in static Streamlit embed mode.' }}), {{
        status: 501,
        headers: {{ 'Content-Type': 'application/json' }}
      }});
    }}
    return __origFetch(input, init);
  }};
}})();
</script>"""

    return html_content.replace("<head>", "<head>\n" + shim_script, 1)


def run_streamlit_app() -> None:
    import streamlit as st
    import streamlit.components.v1 as components

    st.set_page_config(
        page_title="emitenLab | IDX Equity Cockpit",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    ensure_backend_server_running()
    proxy_ready = _install_tornado_proxy()

    st.markdown(
        """
        <style>
            #MainMenu, header, footer {visibility: hidden;}
            .block-container {
                padding: 0 !important;
                max-width: 100% !important;
            }
            iframe {
                border: none !important;
                width: 100% !important;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )

    if proxy_ready:
        components.iframe("/emitenlab", height=960, scrolling=True)
    else:
        components.html(_build_embedded_html(), height=960, scrolling=True)


def run_standalone_server() -> None:
    os.chdir(PROJECT_ROOT)
    import uvicorn
    port = int(os.environ.get("PORT", str(BACKEND_PORT)))
    reload_enabled = os.environ.get("EMITENLAB_RELOAD", "0") == "1"
    uvicorn.run("backend.main:app", host="0.0.0.0", port=port, reload=reload_enabled)


if __name__ == "__main__":
    if is_running_in_streamlit():
        run_streamlit_app()
    else:
        run_standalone_server()
