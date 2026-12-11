#!/usr/bin/env python3
"""Assemble the Jekyll source for the project site.

Usage: python3 kvstream/site/assemble.py OUT_DIR   (run from the repository root)

Copies kvstream/site/ (layout, styles, home page) into OUT_DIR, then brings in the
repository's own markdown pages so the site never holds a second copy of them.
Links inside those pages are rewritten: to the site's page when the target is on
the site, otherwise to the file on GitHub. Also writes llms.txt.
"""

import os
import posixpath
import re
import shutil
import sys

REPO_URL = "https://github.com/katalystnord/llama.cpp-kvstream"
BRANCH = "main"
BASEURL = "/llama.cpp-kvstream"
SITE_URL = "https://katalystnord.github.io" + BASEURL

# repository path -> site path (without the .html ending)
PAGES = {
    "kvstream/README.md": "ideas",
    "kvstream/systems.md": "systems",
    "kvstream/run.md": "run",
    "kvstream/ideas/kv-streaming.md": "ideas/kv-streaming",
    "kvstream/ideas/q8-v-cache.md": "ideas/q8-v-cache",
    "kvstream/ideas/gpu-pool.md": "ideas/gpu-pool",
    "kvstream/ideas/split-attention.md": "ideas/split-attention",
    "kvstream/ideas/cpu-attention.md": "ideas/cpu-attention",
    "kvstream/ideas/read-once.md": "ideas/read-once",
    "kvstream/ideas/copy-stall.md": "ideas/copy-stall",
}
# descriptions for pages whose first paragraph does not summarise them
DESCRIPTIONS = {
    "kvstream/README.md": "Each idea of llama.cpp-kvstream with its headline result on each tested system.",
    "kvstream/systems.md": "The systems the ideas were measured on, the models used on each, and where their logs are.",
    "kvstream/run.md": "Build and run the long-context server on ROCm, the CUDA patches, the probe and the bench scripts.",
}
# targets that already have a hand-written page
ALIASES = {"README.md": ""}

FIGURES_SRC = "kvstream/docs/figures"
FIGURES_DST = "assets/figures"

MD_LINK = re.compile(r"(!?\[[^\]]*\]\()([^)\s]+)(\))")
HTML_ATTR = re.compile(r'((?:src|srcset|href)=")([^"]+)(")')
SKIP = re.compile(r"^(?:[a-z][a-z0-9+.-]*:|#|/|mailto:)", re.I)


def site_url(path):
    return f"{BASEURL}/{path}.html" if path else f"{BASEURL}/"


def rewrite_target(target, src_path):
    if SKIP.match(target):
        return target
    path, _, anchor = target.partition("#")
    anchor = "#" + anchor if anchor else ""
    if not path:
        return target
    resolved = posixpath.normpath(posixpath.join(posixpath.dirname(src_path), path))
    if resolved in PAGES:
        return site_url(PAGES[resolved]) + anchor
    if resolved in ALIASES:
        return site_url(ALIASES[resolved]) + anchor
    if resolved.startswith(FIGURES_SRC + "/"):
        name = resolved[len(FIGURES_SRC) + 1:]
        return f"{BASEURL}/{FIGURES_DST}/{name}"
    kind = "tree" if os.path.isdir(resolved) else "blob"
    return f"{REPO_URL}/{kind}/{BRANCH}/{resolved}{anchor}"


def rewrite_links(text, src_path):
    def md(m):
        return m.group(1) + rewrite_target(m.group(2), src_path) + m.group(3)

    def attr(m):
        return m.group(1) + rewrite_target(m.group(2), src_path) + m.group(3)

    out = []
    in_code = False
    for line in text.splitlines(keepends=True):
        if line.lstrip().startswith("```"):
            in_code = not in_code
            out.append(line)
            continue
        if in_code:
            out.append(line)
            continue
        out.append(HTML_ATTR.sub(attr, MD_LINK.sub(md, line)))
    return "".join(out)


def prefer_dark_figures(text):
    """GitHub shows light or dark by <picture>; the site is dark only."""
    return re.sub(r"(/assets/figures/[\w.-]+)-light\.svg", r"\1-dark.svg", text)


def title_and_description(text):
    title = None
    desc = None
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if title is None and line.startswith("# "):
            title = line[2:].strip()
            continue
        if title is not None and desc is None:
            s = line.strip()
            if s and not s.startswith(("#", "|", "<", "!", ">", "-", "`")):
                para = [s]
                for nxt in lines[i + 1:]:
                    if not nxt.strip():
                        break
                    para.append(nxt.strip())
                desc = " ".join(para)
                break
    desc = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", desc or "")
    desc = desc.replace("`", "")
    if len(desc) > 300:
        desc = desc[:297].rsplit(" ", 1)[0] + "..."
    return title or "llama.cpp-kvstream", desc


def yaml_str(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = sys.argv[1]
    here = os.path.dirname(os.path.abspath(__file__))
    if os.path.exists(out):
        shutil.rmtree(out)
    shutil.copytree(here, out, ignore=shutil.ignore_patterns("assemble.py", "NOTICE", "__pycache__"))

    shutil.copyfile(os.path.join(here, "NOTICE"), os.path.join(out, "NOTICE.txt"))
    shutil.copytree(FIGURES_SRC, os.path.join(out, FIGURES_DST),
                    ignore=shutil.ignore_patterns("*.json"))

    llms = [
        "# llama.cpp-kvstream",
        "",
        "> A llama.cpp fork that runs a 27B model at up to 250K tokens of context on a 16 GB AMD Radeon RX 9070 "
        "by streaming the KV cache from host RAM, with split CPU/GPU attention. Tested systems include an AMD RX 9070 "
        "desktop and an NVIDIA GTX 1650 laptop GPU; every number has a log in kvstream/results/ and a script in "
        "kvstream/bench/.",
        "",
        f"- Repository: {REPO_URL}",
        f"- Home: {SITE_URL}/",
        "",
        "## Pages",
        "",
    ]

    # the home page shows the idea-by-system matrix from kvstream/README.md (one source)
    readme = open("kvstream/README.md", encoding="utf-8").read()
    start = readme.index("| idea |")
    end = readme.index("\n\n", start)
    matrix = rewrite_links(readme[start:end], "kvstream/README.md")
    index = os.path.join(out, "index.md")
    with open(index, encoding="utf-8") as f:
        home = f.read()
    if "@@MATRIX@@" not in home:
        sys.exit("index.md: no @@MATRIX@@ placeholder")
    with open(index, "w", encoding="utf-8") as f:
        f.write(home.replace("@@MATRIX@@", matrix))

    for src, dst in PAGES.items():
        with open(src, encoding="utf-8") as f:
            text = f.read()
        title, desc = title_and_description(text)
        desc = DESCRIPTIONS.get(src, desc)
        body = prefer_dark_figures(rewrite_links(text, src))
        if "{% endraw %}" in body:
            sys.exit(f"{src}: contains an endraw tag, cannot wrap it")
        front = ["---", f"title: {yaml_str(title)}"]
        if desc:
            front.append(f"description: {yaml_str(desc)}")
        front += [f"source: {src}"]
        if dst.startswith("ideas/"):
            front.append("idea: true")
        front += ["---", ""]
        dst_file = os.path.join(out, dst + ".md")
        os.makedirs(os.path.dirname(dst_file), exist_ok=True)
        with open(dst_file, "w", encoding="utf-8") as f:
            f.write("\n".join(front))
            f.write("{% raw %}\n")
            f.write(body)
            f.write("\n{% endraw %}\n")
            f.write(f'\n<p class="source-note">Source: <a href="{REPO_URL}/blob/{BRANCH}/{src}">'
                    f"{src}</a></p>\n")
        llms.append(f"- [{title}]({SITE_URL}/{dst}.html): {desc}" if desc else f"- [{title}]({SITE_URL}/{dst}.html)")

    llms += [
        "",
        "## Source",
        "",
        f"- Root README with the summary tables: {REPO_URL}/blob/{BRANCH}/README.md",
        f"- Raw logs: {REPO_URL}/tree/{BRANCH}/kvstream/results",
        f"- Run scripts: {REPO_URL}/tree/{BRANCH}/kvstream/bench",
        "",
    ]
    with open(os.path.join(out, "llms.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(llms))


if __name__ == "__main__":
    main()
