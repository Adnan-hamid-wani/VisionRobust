"""Exercise the built application with Playwright, locally or at a deployed URL."""

import argparse
import json
import mimetypes
from pathlib import Path
from urllib.parse import unquote, urlsplit

from playwright.sync_api import expect, sync_playwright


def check(page, url, examples):
    response = page.goto(url, wait_until="domcontentloaded")
    assert response is not None and response.ok
    expect(page.get_by_role("heading", name="Robustness and Interpretability in Image Classification")).to_be_visible()
    expect(page.get_by_text("Preliminary CPU pilot", exact=True)).to_be_visible()
    expect(page.get_by_text("Adnan Hamid Wani", exact=True)).to_be_visible()
    expect(page.get_by_role("heading", name="Pilot results")).to_be_visible()
    expect(page.locator(".summary-table")).to_contain_text("57.38%")
    expect(page.locator(".summary-table")).to_contain_text("47.59%")
    expect(page.locator('meta[name="author"]')).to_have_attribute("content", "Adnan Hamid Wani")
    assert page.evaluate("fetch('favicon.png').then(r => r.ok)")
    assert page.evaluate("fetch('social-preview.png').then(r => r.ok)")
    page.get_by_role("link", name="Interactive Vision Lab").click()
    status = page.locator("#inference-status")
    expect(status).to_contain_text("Inference complete", timeout=30_000)
    parity = page.evaluate("fetch('data/export_parity.json').then(r => r.json())")
    clean_logits = []
    for seed in (42, 43):
        if seed != 42:
            page.get_by_label("Training seed").select_option(str(seed))
            page.get_by_role("button", name="Run both models").click()
        expect(status).to_contain_text(f"Inference complete · seed {seed}", timeout=30_000)
        for variant in ("baseline", "augmented"):
            node = page.locator(f'[data-variant="{variant}"][data-view="clean"]')
            reference = parity["models"][f"{variant}-{seed}"]
            expect(node).to_have_attribute("data-class", reference["class"])
            values = json.loads(node.get_attribute("data-logits"))
            assert max(abs(a - b) for a, b in zip(values, reference["logits"], strict=True)) < 0.0001
            clean_logits.append(values)
    clean_input = page.locator('#clean-image')
    changed_input = page.locator('#changed-image')
    image_data = "c => JSON.stringify([...c.getContext('2d').getImageData(0, 0, 32, 32).data])"
    page.get_by_label("Image condition").select_option("clean")
    expect(page.locator("#severity")).to_be_hidden()
    page.get_by_role("button", name="Run both models").click()
    expect(status).to_contain_text("Inference complete", timeout=30_000)
    assert clean_input.evaluate(image_data) == changed_input.evaluate(image_data)
    for corruption in ("blur", "motion", "rotation", "brightness", "contrast", "jpeg", "noise"):
        page.get_by_label("Image condition").select_option(corruption)
        page.get_by_role("button", name="Run both models").click()
        expect(status).to_contain_text("Inference complete", timeout=30_000)
        curr = page.locator('[data-variant="augmented"][data-view="corrupted"]')
        assert json.loads(curr.get_attribute("data-logits")) != clean_logits[-1]
    first_noise = changed_input.evaluate(image_data)
    page.get_by_label("Corruption seed").fill("22")
    page.get_by_role("button", name="Run both models").click()
    expect(status).to_contain_text("Inference complete", timeout=30_000)
    assert changed_input.evaluate(image_data) != first_noise
    page.locator("#severity").fill("5")
    expect(page.locator("#severity-value")).to_have_text("5")
    page.get_by_role("button", name="Run both models").click()
    expect(status).to_contain_text("Inference complete", timeout=30_000)
    page.get_by_label("Image source").select_option("upload")
    path = next(p for p in examples.glob("*.png") if p.stem.isdigit()
                and int(p.stem) != parity["test_id"])
    page.get_by_label("JPEG, PNG, or WebP").set_input_files(path)
    expect(status).to_contain_text("Inference complete", timeout=30_000)
    assert "ground truth" not in status.inner_text()
    new_logits = page.locator('[data-variant="augmented"][data-view="clean"]').get_attribute("data-logits")
    assert json.loads(new_logits) != clean_logits[-1]
    page.get_by_role("link", name="Explainability Lab").click()
    expect(status).to_contain_text("Inference complete", timeout=30_000)
    expect(page.get_by_role("heading", name="Grad-CAM overlays")).to_be_visible()
    assert page.locator('canvas[id*="-cam-"]').count() == 4
    for image in page.locator('canvas[id*="-cam-"]').all():
        assert image.evaluate("c => c.getContext('2d').getImageData(0,0,1,1).data[3]") == 255
    page.get_by_role("link", name="Robustness Benchmark").click()
    expect(page.get_by_role("heading", name="Per-class performance", exact=False)).to_be_visible()
    page.get_by_label("Corruption", exact=True).select_option("blur")
    page.get_by_label("Training run").select_option("43")
    expect(page.locator("#metrics-table tbody tr")).to_have_count(12)
    page.get_by_text("View exact chart values").click()
    expect(page.locator("#chart-data tbody tr")).to_have_count(6)
    page.get_by_label("Model", exact=True).select_option("augmented")
    page.get_by_label("Training seed").select_option("43")
    page.get_by_label("Condition", exact=True).select_option("jpeg:5")
    expect(page.locator(".matrix tbody tr")).to_have_count(10)
    expect(page.locator("#classes tbody tr")).to_have_count(10)
    expect(page.get_by_role("heading", name="CPU inference latency")).to_be_visible()
    assert page.evaluate("fetch('data/metrics.csv').then(r => r.ok)")
    assert page.evaluate("fetch('data/paired_deltas.csv').then(r => r.ok)")
    page.get_by_role("link", name="Failure Analysis").click()
    for outcome in ("augmentation helps", "augmentation hurts", "both degrade", "other prediction flip"):
        page.get_by_label("Outcome").select_option(outcome)
        expect(page.get_by_role("heading", name="Ground truth", exact=False)).to_be_visible()
    page.get_by_role("link", name="Research Report").click()
    expect(page.get_by_role("heading", name="Results", exact=True)).to_be_visible()
    expect(page.get_by_role("heading", name="Methodology and limitations")).to_be_visible()
    assert page.evaluate("fetch('data/experimental-report.md').then(r => r.ok)")
    page.get_by_role("link", name="Reproducibility").click()
    expect(page.get_by_role("link", name="Source and checkpoints")).to_be_visible()
    for artifact in ("VisionRobust-source.zip", "VisionRobust_Colab.ipynb", "summary.json",
                     "deployment.md", "dataset-attribution.md"):
        assert page.evaluate("path => fetch('data/' + path, {method: 'HEAD'}).then(r => r.ok)", artifact)
    page.set_viewport_size({"width": 390, "height": 844})
    page.get_by_role("link", name="Overview").click()
    expect(page.get_by_role("heading", name="Robustness and Interpretability in Image Classification")).to_be_visible()
    assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
    for section in ("Interactive Vision Lab", "Robustness Benchmark", "Explainability Lab",
                    "Failure Analysis", "Research Report", "Reproducibility"):
        page.get_by_role("link", name=section, exact=True).click()
        expect(page.get_by_role("heading", name=section, exact=True)).to_be_visible()
        assert page.evaluate("document.documentElement.scrollWidth === innerWidth"), section


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, default=Path("dist"))
    parser.add_argument("--url", help="Check a deployed app rather than package routes")
    parser.add_argument("--browser", default="/usr/bin/chromium")
    args = parser.parse_args()
    url = args.url.rstrip("/") + "/" if args.url else "http://visionrobust.test/"
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=args.browser)
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        if not args.url:
            def serve(route):
                resource = unquote(urlsplit(route.request.url).path).lstrip("/") or "index.html"
                asset = args.dist / resource
                if not asset.is_file():
                    route.fulfill(status=404)
                else:
                    mime = mimetypes.guess_type(asset)[0] or "application/octet-stream"
                    route.fulfill(path=asset, content_type=mime)
            page.route(url + "**", serve)
        check(page, url, args.dist / "data" / "examples")
        browser.close()
    print("Browser smoke passed: ONNX parity, seven corruptions, upload, four attribution maps, "
          "benchmark, failure cases, research report and mobile layout.")


if __name__ == "__main__":
    main()
