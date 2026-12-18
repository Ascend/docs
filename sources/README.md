# Quick Start 文档编写与看护

Quick Start 文档位于 `sources/<project>/quick_start.md`，描述在昇腾 NPU 上完成一项具体任务的操作步骤和预期结果。看护工作流从同一份 Markdown 中提取带标记的代码块，按顺序执行命令并核对输出。

## 1. 文档结构与编写要求

每篇文档围绕一项任务，按实际执行顺序组织内容。推理任务可验证输出形状和预测类别，训练任务可验证训练步数和损失值是否符合预期。

| 文档内容 | 编写要求 |
| --- | --- |
| 标题与简介 | 概述任务、输入和预期结果。 |
| 前置条件 | 列明硬件型号、卡数、显存、磁盘空间和预装软件。区分最低要求与实际验证环境。 |
| 环境与安装 | 给出系统架构、Python、CANN、框架及关键依赖版本，按顺序列出安装命令。使用容器时提供完整镜像地址和标签。通用环境准备见[快速安装昇腾环境](ascend/quick_install.rst)。 |
| 准备输入 | 说明模型和数据集的来源、版本、访问权限及保存位置。在首次使用前说明需要替换的路径和参数。 |
| 执行任务 | 指定工作目录，给出可直接复制的命令和完整代码。涉及切换目录、另开终端或等待服务就绪时，注明操作顺序和就绪条件。 |
| 验证结果 | 给出关键输出和通过条件，说明允许变化的字段。对于常驻服务，补充停止命令。 |

正文优先提供一套完整的操作流程。若 A2 和 A3 所需的安装包、镜像或启动参数不同，在对应步骤分别列出。多种安装方式互斥时，注明适用条件，并标明 CI 实际验证的方式。

## 2. Quick Start 文档示例

以下示例展示单卡向量计算的输入准备、执行和结果验证。运行前需加载 CANN 环境，并在当前 Python 环境中安装版本匹配的 `torch` 和 `torch_npu`。

````markdown
# 在单张昇腾 NPU 上查找最相似的向量

给定一个查询向量和两个候选向量，在 NPU 上计算点积，输出得分最高的候选向量下标。下标从 0 开始。

## 准备输入

在空目录中创建 `vectors.json`。后续命令都在同一目录执行。

```shell #test-setup id="prepare-vectors"
cat > vectors.json <<'JSON'
{"query": [1, 0], "candidates": [[0, 1], [1, 0]]}
JSON
```

## 计算相似度

将查询向量和候选向量放到第一张可见的 NPU 上，计算每个候选向量的得分。

```python #test id="rank-vectors"
import json
from pathlib import Path

import torch
import torch_npu

data = json.loads(Path("vectors.json").read_text(encoding="utf-8"))
query = torch.tensor(data["query"], dtype=torch.float32, device="npu:0")
candidates = torch.tensor(data["candidates"], dtype=torch.float32, device="npu:0")
scores = candidates @ query
print("device:", scores.device.type)
print("best index:", scores.argmax().item())
```

## 验证结果

两个候选向量的得分分别为 0 和 1。输出中的 `npu` 表示结果张量位于 NPU 上，`1` 表示第二个候选向量得分最高。

```text #test-result id="rank-vectors"
device: npu
best index: 1
```
````

项目文档应包含项目本身的安装和使用步骤。安装、导入和设备可见性检查通过后，还需调用项目的核心功能并验证运行结果。

## 3. 代码块标记与执行规则

使用 [`MarkdownDocTestBase`](../tests/doc_test/base.py) 的项目会按文档顺序执行带标签的命令。标签写在代码块起始行的语言名称之后。公共解析器只遍历顶层节点，带标记的代码块应独立放在正文中，避免嵌入列表、引用或其他指令块。

| 标记 | 用途 | 通过条件 |
| --- | --- | --- |
| `#test-setup` | 安装依赖、下载文件、准备输入。可选填 `id`。 | 命令退出码为 0。 |
| `#test id="..."` | 执行需要核对输出的操作。 | 退出码为 0，且标准输出与同名结果块匹配。 |
| `#test-result id="..."` | 声明对应命令的预期输出，推荐使用 `text`。 | 作为比对依据，不执行。 |
| 无标签 | 展示可选命令、配置片段或补充日志。 | 公共解析器跳过该块。 |

### 3.1 命令块的执行环境

- 命令块仅支持 `shell` 和 `python` 两种语言标记。Shell 命令使用 `shell`，Python 代码直接写入 `python` 代码块。
- 每个 `#test` 配一个同名的 `#test-result`，建议紧跟在命令后。用 `verify-install`、`run-inference` 等稳定的名称表示步骤。同类标签中的 `id` 不能重复。参数值用单引号或双引号包围，等号两侧不留空格。
- 默认情况下，每个命令块都会启动独立进程。上一个块的 `cd`、`export`、`source` 和 Python 变量不会自动传到下一块。将依赖同一进程状态的命令放在同一块中，或在项目测试中为所有步骤准备共同环境。
- 同一块包含多条 Shell 命令时，可在块首使用 `set -e`，避免后续命令的成功掩盖前面的失败。通过管道记录日志时，可加 `set -o pipefail`。

### 3.2 预期输出与匹配规则

公共测试基类将命令的**完整标准输出**与结果块比对，允许末尾多出换行。普通日志中的空格、大小写和行序都会影响匹配。标准错误用于诊断，默认不参与输出比对。

尽量在代码中检查关键条件，只打印少量稳定的结果。对耗时、临时目录等不固定的内容，可在结果块中用 `...` 匹配任意长度的文本，包括空串和换行。以下结果块固定匹配训练步数，允许耗时变化。

````markdown
```text #test-result id="train"
steps: 2
elapsed: ... s
```
````

- `fuzzy="xxx"` 将占位符改为 `xxx`。要同时保留默认的 `...`，写成 `fuzzy="xxx" fuzzy="..."`。
- 输出确实包含字面量 `...` 时，在结果块起始行添加 `disable_fuzzy`。这个开关不带值，不能与 `fuzzy` 同用。
- 避免将整段预期输出写成 `...`。通配符也能匹配错误信息或空输出。对于浮点误差、随机生成文本等情况，在代码里校验范围、形状或必要字段，失败时抛出异常。

### 3.3 代码块之间的动态值传递

安装目录或检出版本由运行环境决定时，可以用 `store` 保存准备步骤的标准输出，再用 `load="变量名>>占位符"` 替换当前块里的 `<占位符>`。以下示例检查 Python 进程的工作目录是否与 Shell 一致。

````markdown
<!--
```shell #test-setup store="workdir"
pwd -P
```
-->

```python #test id="check-directory"
from pathlib import Path

print(Path.cwd().resolve())
```

```text #test-result id="check-directory" load="workdir>>dir"
<dir>
```
````

`store` 只能写在 `#test-setup` 上，捕获该块的标准输出并去掉末尾空白。先保存再引用，捕获时避免向标准输出混入日志。`load` 做直接文本替换，不会为 Shell 或 Python 自动转义。

HTML 注释中的带标签代码块仍会被解析。注释仅用于采集路径等看护辅助操作。安装、配置和运行所需的步骤应在页面上可见。

## 4. 文档发布与看护配置

页面构建和看护测试应使用同一份 Markdown 源文件。配置路径时，分别核对文档目录名、测试模块名和工作流文件名，注意大小写。

| 文件 | 需要核对的内容 |
| --- | --- |
| `sources/<project>/quick_start.md` | 操作步骤、可执行代码和预期输出。 |
| `sources/<project>/index.rst` | 项目页面入口。直接嵌入 Markdown 时使用下方的 MyST 写法。 |
| `tests/<module>/test_quick_start_ascend.py` | 准备测试环境，调用 `run_template()` 或项目的测试入口，必要时检查实际安装版本或运行产物。 |
| `.github/workflows/<project>-quick-start.yml` | 指定文档地址、测试命令、镜像和硬件。核对 PR 的 `paths` 能匹配本次修改。 |

项目首页直接展示快速入门时，在同目录的 `index.rst` 中使用 MyST 解析器引入 Markdown。

```rst
.. include:: quick_start.md
   :parser: myst_parser.sphinx_
```

新增页面时，检查仓库根目录 [`index.rst`](../index.rst) 的导航是否包含项目入口。若 Markdown 只通过 `include` 展示，在 [`conf.py`](../conf.py) 的 `exclude_patterns` 中加入对应的 `sources/<project>/quick_start.md`，避免同一份内容又被单独构建。

### 文档与 CI 的一致性检查

- **文档版本与项目版本。** [公共工作流](../.github/workflows/quick-start-template.yml) 通过 `MONITORED_DOC_URL` 传递文档地址，通过 `UPSTREAM_REF` 传递上游版本。检查 `doc_url` 能读取本次变更的 Markdown 原文，`doc_path` 指向对应页面。核对实际安装的包版本或检出的提交是否与文档标注一致。
- **运行环境。** 正文列出复现任务所需的依赖、下载方式和启动参数。项目测试负责 CI 专用的缓存、临时目录和超时设置。
- **文档默认规模与实测规模。** 如果 CI 为节省资源而减少训练步数或样本数，保留正文中的默认配置，在项目测试中明确调整并记录实际值。验证结论只覆盖实际执行的规模和硬件。

## 5. 提交前检查

### 本地检查标记

在仓库根目录安装与 CI 相同的解析依赖，将 `<project>` 替换为实际目录名。检查脚本只解析 Markdown，列出看护会执行的步骤，不下载模型或执行文档中的命令。

```shell
python -m pip install 'mistune>=3,<4'
python - 'sources/<project>/quick_start.md' <<'PY'
import sys
from pathlib import Path

sys.path.insert(0, "tests")
from doc_test.base import MarkdownDocTestBase, TestCommand

doc = Path(sys.argv[1]).read_text(encoding="utf-8")
commands, results = MarkdownDocTestBase().parse(doc)
for step, command in enumerate(commands, 1):
    print(step, command.language, getattr(command, "id", "setup"))
ids = {cmd.id for cmd in commands if isinstance(cmd, TestCommand)}
if not ids:
    raise SystemExit("No #test blocks found")
if set(results) - ids:
    raise SystemExit(f"Unpaired results: {sorted(set(results) - ids)}")
PY
```

对照正文检查列出的步骤，尤其确认实际训练、推理或服务请求已被识别。标签拼错或代码块嵌套过深可能导致解析器跳过整个步骤。项目测试如果重写了解析或执行逻辑，还需检查对应测试入口。

### 检查渲染和实际运行

- 按[本地构建说明](../README.md#building-locally)运行 `make html`，或查看 PR 的页面预览。确认代码能直接复制，安装命令、占位符说明和预期输出显示完整。
- 从声明的前置环境开始，按页面顺序执行一次，检查是否依赖了未写出的文件、环境变量或当前目录。
- 在 PR 的 Checks 中打开对应硬件任务，查看 `Run quick start test` 的日志。确认测试未被跳过，目标代码块实际执行，输出与预期一致。项目测试要求 `NPU_READY=true` 但条件未满足时，单元测试可能显示 `OK (skipped=...)`。
- 遇到 `LabelSpecError`，先检查语言、标签、`id` 和参数。遇到 `MISMATCH`，比较日志中的 `expected` 与 `actual`，确认是环境变化、命令行为变化还是预期输出过期。
