"""Screenshot the running web app for docs and visual checks.

Runs inside the official Playwright image so nothing has to be installed:

  docker run --rm -v "$PWD/docs/screenshots:/out" -v "$PWD/tools:/tools:ro" \
    mcr.microsoft.com/playwright/python:v1.63.0-noble \
    python /tools/screenshot.py --base http://host.docker.internal:3000 --out /out

Writes <route>-<viewport>-<theme>.png and prints any browser console errors.
"""

from __future__ import annotations

import argparse
import sys
import time

from playwright.sync_api import sync_playwright

ROUTES = {
    "library": "#/",
    "search": "#/search?q=snowy%20mountains%20in%20Iceland",
    "collections": "#/collections",
    "duplicates": "#/duplicates",
    "insights": "#/insights",
    "ask": "#/ask",
    "upload": "#/upload",
    "how": "#/how",
}
VIEWPORTS = {"desktop": (1440, 900), "phone": (390, 844)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:3000")
    ap.add_argument("--out", default="docs/screenshots")
    ap.add_argument("--routes", default=",".join(ROUTES))
    ap.add_argument("--viewports", default="desktop,phone")
    ap.add_argument("--themes", default="light,dark")
    ap.add_argument("--full", action="store_true", help="full-page screenshots")
    ap.add_argument("--open-photo", action="store_true", help="also capture the photo viewer")
    args = ap.parse_args()
    errors: list[str] = []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        for vp in args.viewports.split(","):
            w, h = VIEWPORTS[vp]
            for theme in args.themes.split(","):
                ctx = browser.new_context(viewport={"width": w, "height": h}, color_scheme=theme, device_scale_factor=1)
                page = ctx.new_page()
                page.on("console", lambda m: errors.append(f"[{m.type}] {m.text}") if m.type in ("error", "warning") else None)
                page.on("pageerror", lambda e: errors.append(f"[pageerror] {e}"))
                for name in args.routes.split(","):
                    page.goto(f"{args.base}/{ROUTES[name]}", wait_until="networkidle")
                    page.wait_for_timeout(1200)
                    if name in ("search", "duplicates", "collections", "library"):
                        try:
                            page.wait_for_selector(".card, .empty, .dgroup, .ccard", timeout=15000)
                            page.wait_for_timeout(900)   # let thumbnails fade in
                        except Exception:
                            pass
                    page.screenshot(path=f"{args.out}/{name}-{vp}-{theme}.png", full_page=args.full)
                    print("saved", f"{name}-{vp}-{theme}.png")
                    if name == "library" and args.open_photo:
                        page.locator(".ph").first.click()
                        page.wait_for_timeout(1500)
                        page.screenshot(path=f"{args.out}/viewer-{vp}-{theme}.png")
                        print("saved", f"viewer-{vp}-{theme}.png")
                        page.keyboard.press("Escape")
                ctx.close()
        browser.close()
    if errors:
        print("\nbrowser console:", file=sys.stderr)
        for e in errors[:40]:
            print("  " + e, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
