# The Doc of Huawei Ascend Supported Open Source project

This repository is a collection of documentation for Huawei Ascend supported open source projects.

# Structure

## New Doc

- `index.rst` or `index.md`: the index of the open source project documentation.
- `quick_start.md` or `quick_start.rst`: **5 minutes** or **600 words**, quickstarts enable people to quickly complete a discrete, focused task by illustrating a workflow with **only essential steps**. See also in [Github quickstart guide](https://docs.github.com/en/contributing/style-guide-and-content-model/quickstart-content-type).
- `install.rst`: installation guide, including common installation (such as binary, pypi, conda) for developers and a quick installation verification
- `tutorial.rst`: more complex than quickstart, help people learn about **products** and solve **real world problems** by guiding them through **the entire workflow to complete a task**. See also in [Github tutorial guide](https://docs.github.com/en/contributing/style-guide-and-content-model/tutorial-content-type).
- `faq.rst`: A frequently asked questions (FAQ) list.

## Documentation from Official Project Sites

Some communities already maintain Ascend/NPU documentation on their own sites. The homepage cards in `index.rst` link directly to the official guides for projects such as verl, LLaMA-Factory, ms-swift, VeOmni, vllm-ascend, Triton-Ascend, SGLang, LMDeploy, Twinkle, and cache-dit.

To add such a project, create a lightweight `sources/<project>/index.rst` with links to the official docs, and add it to the hidden toctree in `index.rst` so it appears in the sidebar.

## Local Build Prerequisites

`make html` first fetches `ascend_config.json` via `scripts/fetch_ascend_data.py` (see `fetch-config` in `./Makefile`). No git submodules or document copying is involved.

# Contributing

If you are interested in the project, please feel free to contribute it.

We use Sphinx to build documentation from reStructuredText (`.rst`) and Markdown (`.md`) files. MyST parses Markdown.

1. Create a page under `sources/<project>/`.
2. Include the page in the project's `index.rst` or `index.md`, or link to it from the project's table of contents.
3. For a new project, add its index to the appropriate `toctree` in the root `index.rst`.

## PR preview

Pull requests targeting `main` that match the [GitHub Pages workflow](.github/workflows/gh-pages.yml) path filters trigger a preview build of the whole site. After deployment, a bot posts the preview link on the PR.

If the PR changes documentation under exactly one `sources/<project>/` directory,
the link opens that project's page if it is included in the build.

```
https://ascend.github.io/docs/pr-preview/pr-<PR number>/sources/<project>/
```

Otherwise, the link opens the site homepage.

```
https://ascend.github.io/docs/pr-preview/pr-<PR number>/
```

The preview updates after each successful deployment and is deleted when the PR is closed. If a build fails, check the Actions tab for details.

# Building locally

When the development is ready, you can check and test it locally by following the directives below:

1. Install the required dependencies:  

```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple --extra-index-url https://download.pytorch.org/whl/cpu
```

2. Building:  

```bash
make html
```

3. Server on localhost:  

```bash
python -m http.server -d _build/html 4000
```

Then open [localhost:4000](http://localhost:4000) in your browser.
