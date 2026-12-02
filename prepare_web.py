"""Apply the public interface to a static export without rebuilding model artifacts."""

import argparse
from html import escape
from pathlib import Path
from shutil import copyfile, copytree
from urllib.parse import urljoin, urlsplit


def prepare_web(output, site_url=None):
    root = Path(__file__).resolve().parent
    output.mkdir(parents=True, exist_ok=True)
    data = output / "data"
    data.mkdir(exist_ok=True)
    for asset in ("style.css", "app.js", "corruptions.js", "favicon.png", "social-preview.png"):
        copyfile(root / "web" / asset, output / asset)
    copytree(root / "web" / "fonts", output / "fonts", dirs_exist_ok=True)
    copyfile(root / "LICENSE", data / "LICENSE.txt")
    copyfile(root / "docs" / "dataset-attribution.md", data / "dataset-attribution.md")
    copyfile(root / "docs" / "deployment.md", data / "deployment.md")
    (output / ".nojekyll").touch()

    html = (root / "web" / "index.html").read_text()
    if site_url:
        parsed = urlsplit(site_url)
        if parsed.scheme != "https" or not parsed.netloc or parsed.query or parsed.fragment:
            raise ValueError("--site-url must be a public HTTPS base URL without a query or fragment")
        base = site_url.rstrip("/") + "/"
        image = escape(urljoin(base, "social-preview.png"), quote=True)
        html = html.replace('content="social-preview.png"', f'content="{image}"')
        canonical = escape(base, quote=True)
        html = html.replace("</head>", f'  <link rel="canonical" href="{canonical}">\n'
                            f'  <meta property="og:url" content="{canonical}">\n</head>')
    (output / "index.html").write_text(html)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("dist"))
    parser.add_argument("--site-url", help="Production base URL for canonical and social-sharing tags")
    args = parser.parse_args()
    prepare_web(args.out, args.site_url)
