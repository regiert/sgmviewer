"""The absorption-spectrum favicon: the static assets are served with
revalidate headers, the root /favicon.ico fallback answers address-bar
requests, and every page links the icon so browser tabs show the badge."""
import os

from fastapi.testclient import TestClient

from sgmviewer import web

PAGES = ("index.html", "dataset.html", "project.html", "settings.html",
         "standards.html", "fitconfig.html", "normalization.html")


def test_favicon_assets_served():
    client = TestClient(web.app)
    for name in ("favicon.svg", "favicon.ico", "apple-touch-icon.png"):
        r = client.get(f"/static/{name}")
        assert r.status_code == 200, name
        assert r.headers["cache-control"] == "no-cache"
    assert (client.get("/static/favicon.svg").headers["content-type"]
            .startswith("image/svg+xml"))
    r = client.get("/favicon.ico")
    assert r.status_code == 200
    assert r.content[:4] == b"\x00\x00\x01\x00"      # ICO magic


def test_every_page_links_the_favicon():
    for name in PAGES:
        with open(os.path.join(web.STATIC_DIR, name)) as f:
            html = f.read()
        assert 'href="/static/favicon.svg"' in html, name
        assert 'href="/static/favicon.ico"' in html, name
        assert 'href="/static/apple-touch-icon.png"' in html, name