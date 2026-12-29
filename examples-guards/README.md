# Example 看护

## 背景

Example 看护用于验证上游示例在昇腾平台上的可用性，及时发现版本升级带来的回归。

本仓库的两条独立工作流共用项目清单 `examples-guards/<project>/examples_manifest.yaml`。

- [Example 看护](#1-example-看护与项目接入) 在昇腾 NPU 上验证已接入示例与被测版本的兼容性。
- [examples-check](#2-examples-check-与清单编写) 定期核对上游仓库中的示例与本地看护清单，及时发现上游新增、移动或重命名的示例，避免因清单未同步更新而遗漏看护用例。

## 1. Example 看护与项目接入

项目看护工作流直接从清单的 `supported` 条目生成运行任务，不依赖 `examples-check` 的执行结果。每条用例生成一个 A2 任务，配置了 A3 的用例额外生成一个 A3 任务。

### 1.1 目录结构与运行流程

项目接入涉及项目工作流、清单、环境准备脚本和运行脚本。文件路径中的 `<project>` 统一使用项目目录名。

```text
.github/workflows/
└── <project>-examples.yml         # 指定仓库、触发条件和并行度
examples-guards/<project>/
├── examples_manifest.yaml         # 声明扫描范围、用例分类和运行资源
└── scripts/
    ├── setup_example.sh           # 安装依赖，准备模型和数据集
    └── run_example.sh             # 启动示例，检查运行结果
```

公共模板 [`examples-template.yml`](../.github/workflows/examples-template.yml) 负责选择被测版本、校验清单、调度任务和汇总结果。需要运行时，模板按用例和硬件配置生成运行矩阵。

```mermaid
flowchart TD
    start["monitor 确定被测版本"] --> decision{"运行条件判定"}
    decision -->|需要运行| check["manifest-check 校验 supported"]
    decision -->|复用上次成功结果| cached["读取 A2 和 A3 历史统计"]
    decision -->|定时看护无法确定版本| summary["summarize-results 汇总结果"]
    check -->|通过| matrix["生成运行矩阵和发布矩阵"]
    check -->|失败| summary
    matrix --> a2["run-example 运行 A2 任务"]
    matrix -->|已配置 A3| a3["run-example-a3 运行 A3 任务"]
    a2 --> publish["publish-results 发布逐条结果"]
    a3 --> publish
    cached --> summary
    publish --> summary
```

`manifest-check` 调用 [`check_supported_entries.py`](../scripts/check_supported_entries.py) 检查 `supported` 的路径和调度字段。任一条目校验失败，工作流将停止调度本轮任务。上游新增文件的覆盖情况由 `examples-check` 独立检查。

### 1.2 项目工作流配置

项目工作流 `.github/workflows/<project>-examples.yml` 调用公共模板。配置中的 `<project>` 为项目目录名，`<owner>/<repo>` 为上游仓库标识。`contents: read` 用于检出代码，`actions: read` 用于查询任务状态和下载结果。

```yaml
permissions:
  actions: read
  contents: read

jobs:
  run-examples:
    uses: ./.github/workflows/examples-template.yml
    with:
      project: <project>
      upstream_repo: <owner>/<repo>
      target_ref: ${{ inputs.target_ref }}
      max_parallel: 2
```

- `project` 与 `examples-guards/` 下的目录名保持一致。`examples-check` 从调用公共模板的工作流中读取该字段并定位清单。
- `upstream_repo` 指定提供被测源码的主仓库。示例单独成仓时，`examples_repo` 指定示例仓库的 `<owner>/<repo>`。
- `target_ref` 转发手动运行时指定的分支、标签或提交 SHA。该参数只影响被测源码的选择，不改变独立示例仓库的分支或 `examples-check` 的扫描版本。
- `max_parallel` 分别限制 A2、A3 两个矩阵的并行任务数。单个任务失败时，其余任务继续执行。

项目工作流的 `on` 字段声明触发方式。PR 和手动运行执行全量矩阵，定时运行根据版本、文件摘要和历史结果决定是否重新验证。

| 触发方式 | 触发条件 | 被测版本与运行范围 |
| --- | --- | --- |
| `pull_request` | 面向 `main` 的 PR 修改项目目录或项目工作流 | 取最新 release，查询不到标签时回退到配置的默认分支。运行全量矩阵。 |
| `workflow_dispatch` | 手动运行 | 优先使用指定的 `target_ref`，留空时与 PR 相同。运行全量矩阵。 |
| `schedule` | 按项目设置的时间轮询 | 检查最新 release，查询返回 404 时取默认分支最新提交。按[定时看护规则](#15-定时看护与重试)决定是否运行。 |

PR 的 `paths` 包括 `examples-guards/<project>/**` 和 `.github/workflows/<project>-examples.yml`。并发组由项目名和 PR 号组成且仅对 PR 启用 `cancel-in-progress` 时，新提交只会取消同一项目、同一 PR 的旧任务。只修改公共模板、共享脚本或本 README 不会自动启动项目的 PR 矩阵。

### 1.3 环境准备与示例运行

公共模板在选定的机器上启动容器，将本项目目录、被测源码目录和示例源码目录分别传入 `PROJECT_ROOT`、`TARGET_ROOT` 和 `EXAMPLES_ROOT`。源码与示例同仓时，后两个变量指向同一目录。分仓时，模板将主仓库的被测版本检出到 `TARGET_ROOT`，将示例仓库的默认分支检出到 `EXAMPLES_ROOT`。

每个任务在同一容器中依次调用两个脚本。环境准备脚本接收配置名 `profile`，运行脚本接收用例路径 `path`。

| 阶段 | 模板调用方式 |
| --- | --- |
| 准备环境 | `bash "$PROJECT_ROOT/scripts/setup_example.sh" "$PROFILE"` |
| 运行示例 | `bash "$PROJECT_ROOT/scripts/run_example.sh" "$EXAMPLE_PATH"` |

`path` 标识用例，实际启动命令以上游说明为准。每个用例独立管理所需的依赖、模型、数据集、环境变量和启动参数，相同的操作可以复用。

两个步骤在独立的 Shell 中执行，都可读取 `PROFILE` 和 `EXAMPLE_PATH`。准备阶段可将模型和数据集的本地路径写入 `$GITHUB_ENV` 指向的文件，供运行阶段读取。运行脚本可将结果写入 `CI_OUTPUT_DIR`，验证失败时应返回非零退出码。

#### 环境适配与验证规模

看护使用上游原版入口，保留核心执行流程。可通过安装依赖、设置环境变量、配置资源路径或选择上游支持的 NPU 后端适配昇腾。打补丁、替换核心组件、跳过关键阶段或掩盖错误均超出环境适配范围。

验证时优先采用上游提供的小规模配置，默认保持所选配置的模型、精度、卡数、并行策略、batch size 和序列长度。可减少训练总步数或总轮数，也可在不改变验证目标的前提下裁剪上游指定的真实数据集。缩减后仍需完成示例要求的评测、保存等阶段。

#### 模型与数据集缓存

公共模板不额外挂载模型盘，也不统一指定下载源。`HF_METRICS_CACHE` 只指定评估指标的临时目录。不同集群的缓存内容可能不同，即使路径相同，A2 上命中的模型在 A3 上仍可能需要下载。

常见缓存根目录为 `$HOME/.cache/huggingface/hub` 和 `$HOME/.cache/modelscope/hub`，以实际挂载和 SDK 配置为准。共享缓存仅供只读复用。准备脚本需校验版本和文件完整性，确认下载量后仅在当前任务的独立目录中补齐缺失或损坏的文件，避免重复下载整套资源或并发写入冲突。下载的文件不写回共享缓存。

较大的模型和数据集可通过 [sync-tools](https://github.com/ascend-gha-runners/sync-tools) 申请集群预置，避免每次 CI 运行时重复下载。

### 1.4 接入验证与结果检查

**本地检查**

本地检查依赖 PyYAML。[清单覆盖检查](#24-清单覆盖检查与结果判定)完成后，以下命令在仓库根目录校验运行配置。`PROJECT` 为项目目录名，`EXAMPLES_ROOT` 为本地检出的示例仓库根目录。分仓时，`EXAMPLES_ROOT` 指向 `examples_repo` 的检出目录。

```bash
python3 scripts/check_supported_entries.py \
  --target-root "$EXAMPLES_ROOT" \
  --manifest "examples-guards/$PROJECT/examples_manifest.yaml"
```

**实机验收**

实机验收按配置的机型分别进行，要求原版示例在昇腾 NPU 上完整执行核心流程，运行结果符合上游要求。

工作流运行页的 Artifacts 提供 `<project>-examples-result-<timestamp>` 下载，其中的 `result.json` 记录各机型的结果。失败用例的运行日志可在 Checks 中查看。

### 1.5 定时看护与重试

定时看护通过 GitHub Actions Cache 按项目保存 `.monitor-state`，记录上次运行的目标版本、看护文件摘要、运行结论以及成功时的分硬件统计。

项目汇总中的 `reason` 记录本轮执行、重试、复用结果或跳过执行的原因。

| 条件 | `reason` | 处理方式 |
| --- | --- | --- |
| 首次运行或目标版本变化 | `release`、`head` | 运行全量矩阵 |
| 版本未变，上次定时看护记录为失败 | `release-retry`、`head-retry` | 本轮定时看护重试全量矩阵 |
| 看护文件摘要变化 | `workflow-files` | 运行全量矩阵 |
| 缺少有效的成功统计 | `cache-miss` | 运行全量矩阵 |
| 版本和文件未变，上次成功且统计有效 | `cached` | 沿用上次统计，本轮未运行示例 |
| 无法确定被测版本 | `monitor-error` | 报告异常，保留原状态 |

看护文件摘要涵盖项目目录、项目工作流、公共模板、矩阵校验脚本、单条结果生成脚本和结果 schema。

示例单独成仓时，`examples-check` 能发现示例仓库中符合扫描规则的新增入口。若主仓库的被测版本和看护文件均未变化且上次成功统计仍有效，定时看护会复用历史统计。

## 2. examples-check 与清单编写

### 2.1 上游示例覆盖检查机制

[`examples-check.yml`](../.github/workflows/examples-check.yml) 每天运行一次。工作流调用 [`examples_check.py`](../scripts/examples_check.py)，从使用公共模板的项目工作流中读取项目名和仓库地址，再逐个比对上游文件和本地清单。整个过程无需 NPU。

示例的存放位置决定扫描仓库和版本。

- **示例与源码同仓**时，扫描 `upstream_repo` 的最新 release。查询返回 404 时，扫描工作流配置的 `default_branch`，默认为 `main`。
- **示例单独成仓**时，扫描器读取工作流中 `examples_repo` 指定仓库的默认分支。

扫描器根据清单的 `scan` 规则得到待检查的文件，再与 `supported` 和 `unsupported` 中登记的上游路径双向比对。文件按相对于示例仓库根目录的完整路径匹配，区分大小写。目录条目覆盖其全部子路径。`source: project` 的自写用例不参与上游对账。

```mermaid
flowchart TD
    tree["上游文件列表"] --> filter["在 root 下按 include_extensions 递归筛选"]
    filter --> union["合并去重"]
    paths["scan.paths 指定的文件"] --> union
    union --> scan["排除 scan.exclude 中的文件和目录"]
    scan --> compare["比对路径覆盖关系"]
    supported["supported 中的上游路径"] --> compare
    unsupported["unsupported 中的路径"] --> compare
    compare --> missing["扫描到但未登记的文件 missing_paths"]
    compare --> unmatched["已登记但未匹配的路径 unmatched_paths"]
```

上游新增的文件符合扫描规则且未被清单覆盖时，扫描器将其路径写入 `missing_paths`。文件分类依据上游使用说明和脚本用途。扫描结果不会自动加入运行矩阵。

### 2.2 扫描范围配置

扫描范围应覆盖所有独立的示例入口。例如，`examples/train.py` 用于单卡训练，`examples/run_distributed.sh` 通过分布式启动器调用同一个训练程序。两种运行方式对应独立用例，扫描后缀应同时包含 `.py` 和 `.sh`。

`scan.exclude` 仅排除辅助模块等非独立文件，以及与已登记入口等价的重复入口。验证目标和执行流程均相同的入口视为等价。

```yaml
version: v1.0.0

scan:
  root: examples
  include_extensions: ['.py', '.sh']
  exclude:
    # 供训练脚本引用的辅助模块。
    - examples/utils.py
```

清单中的 `version` 不参与扫描或运行版本的选择。以下路径均相对于**存放示例的仓库根目录**填写。

| 字段 | 填写方式 |
| --- | --- |
| `scan.root` | 一个目录或目录列表，如 `[examples, tutorials]`。用 `''` 表示仓库根目录。 |
| `scan.include_extensions` | 配置 `root` 时必填。后缀列表应覆盖上游所有实际入口，匹配时区分大小写。 |
| `scan.paths` | 补充未被上述规则覆盖的具体文件，如 `[scripts/run_demo.sh]`。仅填写 `paths` 时，检查范围限于列出的文件。 |
| `scan.exclude` | 排除非独立文件或等价的重复入口。可填写文件或目录，不支持通配符。 |

按文件登记独立入口有助于发现同目录下新增的示例。整目录登记或排除后，扫描器可能无法发现该目录下新增的独立入口。

### 2.3 示例登记与运行配置

扫描范围内的每个示例都要在清单中登记。

- `supported` 用于登记有明确昇腾运行方式的示例。每个示例的运行配置需配套[环境准备和运行脚本](#13-环境准备与示例运行)。
- `unsupported` 记录已确认无法在当前昇腾环境下按原有流程运行的示例路径。注释应根据上游文档、源码或实测结果说明具体限制。

同一上游路径只能归入 `scan.exclude`、`supported` 或 `unsupported` 中的一类。仅 `supported` 允许同一路径按不同运行配置多次登记。

发生回归的用例应保留在 `supported` 中继续跟踪。镜像拉取失败、下载限流或机器资源不足时，用例应保留原分类，优先排查运行环境。

每个 `path` 上方的注释可说明用例用途。runner 标签和镜像按实际环境选择。

```yaml
supported:
  # 单卡训练。
  - path: examples/train.py
    profile: train_single
    runner: linux-aarch64-a2-1
    image: swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.1.0-910b-ubuntu22.04-py3.12
    timeout_minutes: 60

  # 双卡分布式训练。
  - path: examples/run_distributed.sh
    profile: train_distributed
    runner: linux-aarch64-a2-2
    image: swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.1.0-910b-ubuntu22.04-py3.12
    a3_runner: linux-aarch64-a3-800i-ascend-docs-fed-2
    a3_image: swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.1.0-a3-ubuntu22.04-py3.12
    timeout_minutes: 180
```

每条 `supported` 记录需指定用例路径、配置名、runner、镜像和超时时间，其余字段按需填写。

| 字段 | 要求 | 作用 |
| --- | --- | --- |
| `path` | 必填 | 标识示例并用于路径校验。默认相对于示例仓库根目录。 |
| `profile` | 必填 | 项目脚本识别的配置名，用来选择环境准备和运行逻辑。 |
| `runner` | 必填 | 指定执行任务的 A2 机器标签，根据需要的卡数选择。 |
| `image` | 必填 | 指定 A2 任务的容器镜像。 |
| `timeout_minutes` | 必填 | 限制单个任务的总时长，包含环境准备和示例运行。 |
| `a3_runner`、`a3_image` | 可选，成对填写 | 保留 A2 任务，同时增加 A3 验证。 |
| `source` | 可选 | 默认 `upstream`。设为 `project` 时，路径相对于 `examples-guards/<project>/`，该条目参与运行，但不计入上游路径覆盖。 |
| `exec`、`launcher`、`overlay_args` | 可选 | 分别传递执行入口、启动方式和参数列表，由项目脚本解释。`overlay_args` 中的每一项都应为非空字符串。 |
| `npu_devices` | 可选 | 设置 `ASCEND_RT_VISIBLE_DEVICES`，指定任务可见的 NPU 设备。 |

A3 验证需在原条目中同时配置 `a3_runner` 和 `a3_image`，无需重复登记或新建工作流。只填写其中一个字段或填写空值都会导致校验失败。A3 沿用同一条目的 `path`、`profile` 和超时时间等配置，任务名带有 `[a3]` 标记。

A2 和 A3 可以申请不同卡数。项目脚本应按用例配置设置启动进程数，并检查可见设备是否满足要求。

### 2.4 清单覆盖检查与结果判定

GitHub Actions 的 `examples-check` 运行摘要列出各项目的检查结果。具体路径记录在 `examples-check-<run_id>` 产物的 `result.json` 中，`projects` 数组中的记录可按项目名查找。

- `upstream_examples` 统计按扫描规则筛选、去重并扣除 `scan.exclude` 后的上游文件数。
- `supported` 统计去重后的运行配置数，其中 `source: project` 的自写用例数单列为 `self_examples`。同一路径的不同配置分别计数，同一配置派生的 A2、A3 任务只计一次。
- `unsupported` 统计清单中 `unsupported` 的路径条目数。

仓库中有对应的[项目工作流](#12-项目工作流配置)时，扫描器才能发现该项目。以下本地检查命令依赖 PyYAML，在本仓库根目录执行。

```bash
python3 scripts/examples_check.py --output /tmp/examples-check.json
```

同一上游路径只对账一次。`missing_paths` 或 `unmatched_paths` 任一非空，项目状态即为 `failed`。

| 检查结果 | 含义与处理方式 |
| --- | --- |
| `missing_paths` 非空 | 存在扫描到但未被清单覆盖的文件。 |
| `unmatched_paths` 非空 | 已登记的上游路径未匹配到扫描文件。可能原因包括文件移动、改名、删除或扫描规则遗漏该路径。 |
| `status` 为 `error` | `detail` 提供清单配置、仓库访问或路径错误的排查线索。 |

对账通过仅表示扫描结果与清单登记的上游路径相互匹配，无法保证扫描范围覆盖所有独立入口。例如，`include_extensions` 缺少 `.sh` 时，目录扫描无法发现新增的 Shell 入口。
