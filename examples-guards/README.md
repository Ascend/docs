# Example 看护

## 背景

本仓库通过两条独立的工作流跟踪上游示例的变化。两条工作流共用项目清单 `examples-guards/<project>/examples_manifest.yaml`。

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

在 `.github/workflows/<project>-examples.yml` 中调用公共模板。配置中的 `<project>` 为项目目录名，`<owner>/<repo>` 为上游仓库标识。`contents: read` 用于检出代码，`actions: read` 用于查询任务状态和下载结果。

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
- `upstream_repo` 指定提供被测源码的主仓库。示例单独成仓时，另填 `examples_repo`，其值为示例仓库的 `<owner>/<repo>`。
- `target_ref` 转发手动运行时指定的分支、标签或提交 SHA。该参数只影响被测源码的选择，不改变独立示例仓库的分支或 `examples-check` 的扫描版本。
- `max_parallel` 分别限制 A2、A3 两个矩阵的并行任务数。单个任务失败时，其余任务继续执行。

在项目工作流的 `on` 中声明触发方式。PR 和手动运行执行全量矩阵，定时运行根据版本、文件摘要和历史结果决定是否重新验证。

| 触发方式 | 触发条件 | 被测版本与运行范围 |
| --- | --- | --- |
| `pull_request` | 面向 `main` 的 PR 修改项目目录或项目工作流 | 取最新 release，查询不到标签时回退到配置的默认分支。运行全量矩阵。 |
| `workflow_dispatch` | 手动运行 | 优先使用指定的 `target_ref`，留空时与 PR 相同。运行全量矩阵。 |
| `schedule` | 按项目设置的时间轮询 | 检查最新 release，查询返回 404 时取默认分支最新提交。按[定时看护规则](#15-定时看护与重试)决定是否运行。 |

PR 的 `paths` 填写 `examples-guards/<project>/**` 和 `.github/workflows/<project>-examples.yml`。建议用项目名和 PR 号组成并发组，仅对 PR 启用 `cancel-in-progress`，使新提交只取消同一项目、同一 PR 的旧任务。只修改公共模板、共享脚本或本 README 不会自动启动项目的 PR 矩阵。

### 1.3 环境准备与示例运行

公共模板在选定的机器上启动容器，将本项目目录、被测源码目录和示例源码目录分别传入 `PROJECT_ROOT`、`TARGET_ROOT` 和 `EXAMPLES_ROOT`。源码与示例同仓时，后两个变量指向同一目录。分仓时，从 `TARGET_ROOT` 安装被测项目，从 `EXAMPLES_ROOT` 启动上游示例。

每个任务在同一容器中依次调用两个脚本。环境准备脚本接收配置名 `profile`，运行脚本接收用例路径 `path`。下表列出[双卡训练条目](#23-运行条目配置)对应的调用方式。

| 阶段 | 模板调用方式 | 双卡训练示例 |
| --- | --- | --- |
| 准备环境 | `bash "$PROJECT_ROOT/scripts/setup_example.sh" "$PROFILE"` | 根据 `train_distributed` 检查双卡环境，安装依赖，准备模型和数据集。 |
| 运行示例 | `bash "$PROJECT_ROOT/scripts/run_example.sh" "$EXAMPLE_PATH"` | 根据 `examples/run_distributed.sh` 对应的配置，通过分布式启动器执行 `train.py`，检查训练步数和损失。 |

`path` 用于标识用例，实际启动命令由项目脚本根据上游配置确定。两个步骤在独立的 Shell 中执行。准备阶段可将模型和数据集的本地路径写入 `$GITHUB_ENV` 指向的文件，供运行阶段读取。运行脚本可将结果写入 `CI_OUTPUT_DIR`，验证失败时应返回非零退出码。

#### 验证规模

优先通过依赖、环境变量和启动参数适配昇腾，保持上游源码不变。可按需减小 batch size、减少训练步数或裁剪数据集，同时保留示例要验证的关键操作。双卡训练缩减步数后，仍需检查两个进程的训练日志、实际完成的步数和损失值。

#### 模型与数据集缓存

公共模板不额外挂载模型盘，也不统一指定下载源。`HF_METRICS_CACHE` 只指定评估指标的临时目录。不同机器的缓存内容可能不同，即使路径相同，A2 上命中的模型在 A3 上仍可能需要下载。

准备脚本应优先校验并复用集群已有文件，例如 `/root/.cache/modelscope/hub/models` 和 `/root/.cache/huggingface/hub` 下的模型。文件缺失或校验失败时，建议使用 `mktemp -d /tmp/example-XXXXXXXX` 为当前任务创建独立下载目录，避免并发写入同一份权重。临时下载不写回集群缓存。任务摘要中可记录模型和数据集的实际来源。

### 1.4 接入验证与结果检查

安装 PyYAML 后，分别进行[清单覆盖检查](#25-清单覆盖检查与结果判定)和运行配置校验。运行配置校验在仓库根目录执行。`PROJECT` 为项目目录名，`EXAMPLES_ROOT` 为本地检出的示例仓库根目录。分仓时，该路径指向 `examples_repo` 的检出目录。

```bash
python3 scripts/check_supported_entries.py \
  --target-root "$EXAMPLES_ROOT" \
  --manifest "examples-guards/$PROJECT/examples_manifest.yaml"
```

提交 PR 后，在 Checks 中核对任务数量和实际运行日志，再从 Artifacts 下载对应的 `result.json`。按[第 2.3 节的配置](#23-运行条目配置)，单卡训练只在 A2 上运行，双卡训练在 A2 和 A3 上各运行一次。

| 产物名称 | 用途 |
| --- | --- |
| `<project>-examples-<run_id>-<job-index>` | 单条任务明细。通过 `path` 和 `machine_type` 定位用例与硬件，查看 `job_status`。 |
| `<project>-examples-result-<timestamp>` | 项目汇总。查看 `reason`、`workflow_status` 和 `machines` 下 A2、A3 各自的任务数、成功数和失败数。 |

GitHub 托管的发布任务通过 [`write_example_result.py`](../scripts/write_example_result.py) 查询各运行任务的结论，并按 [结果 schema](../.github/workflows/schemas/result.schema.json) 校验明细。公共模板将预期收到的明细按先 A2、后 A3 的顺序组成发布矩阵，汇总时按索引逐份核对。

只有字段匹配且任务成功才计入成功数。明细缺失、字段不符也会计入失败数，因此运行日志显示成功但汇总失败时，还需检查结果发布和下载步骤。

<details>
<summary>单条结果字段与项目汇总示例</summary>

单条结果必填 `trigger`、`target_repo`、`target_ref`、`path`、`image` 和 `job_status`。当前模板还写入 `machine_type`，显式配置来源时会记录 `source`。`job_status` 取值为 `success`、`failure` 或 `cancelled`。

以下为模拟的项目汇总。两个 A2 任务均通过，双卡训练的 A3 任务未通过。可在 A3 明细中确认用例路径，再查看对应任务的日志。

```json
{
  "project": "<project>",
  "trigger": "pull_request",
  "target_repo": "<owner>/<repo>",
  "target_ref": "v1.0.0",
  "reason": "pr",
  "machines": {
    "a2": { "total": 2, "success": 2, "failed": 0 },
    "a3": { "total": 1, "success": 0, "failed": 1 }
  },
  "workflow_status": "failure"
}
```

</details>

新增或调整用例时，在 PR 中说明实际验证的模型、数据规模、步数和卡数。若运行未达到预期，先确认失败发生在环境准备、示例执行还是结果收集阶段，再判断是否存在兼容性问题。

### 1.5 定时看护与重试

定时看护通过 GitHub Actions Cache 按项目保存 `.monitor-state`，记录上次运行的目标版本、看护文件摘要、运行结论以及成功时的分硬件统计。PR 和手动运行不读写这份状态，仍可使用集群已有的模型和数据集。

项目汇总中的 `reason` 记录本轮执行、重试、复用结果或跳过执行的原因。

| 条件 | `reason` | 处理方式 |
| --- | --- | --- |
| 首次运行或目标版本变化 | `release`、`head` | 运行全量矩阵 |
| 版本未变，上次运行失败 | `release-retry`、`head-retry` | 重试全量矩阵 |
| 看护文件摘要变化 | `workflow-files` | 运行全量矩阵 |
| 缺少有效的成功统计 | `cache-miss` | 运行全量矩阵 |
| 版本和文件未变，上次成功且统计有效 | `cached` | 沿用上次统计，本轮未运行示例 |
| 无法确定被测版本 | `monitor-error` | 报告异常，保留原状态 |

看护文件摘要涵盖项目目录、项目工作流、公共模板、矩阵校验脚本、单条结果生成脚本和结果 schema。定时看护决定重新验证时，公共模板在汇总后更新状态。

示例单独成仓时，`examples-check` 能发现示例仓库中符合扫描规则的新增入口。若主仓库没有发布新版本，看护文件未变化且上次成功统计仍有效，定时看护会复用历史统计。此时可手动运行项目，验证最新的示例源码。

## 2. examples-check 与清单编写

### 2.1 上游示例覆盖检查机制

[`examples-check.yml`](../.github/workflows/examples-check.yml) 每天运行一次，也支持手动触发。工作流调用 [`examples_check.py`](../scripts/examples_check.py)，从使用公共模板的项目工作流中读取项目名和仓库地址，再逐个比对上游文件和本地清单。整个过程无需 NPU。

示例的存放位置决定扫描仓库和版本。

- **示例与源码同仓**时，扫描 `upstream_repo` 的最新 release。查询返回 404 时，扫描工作流配置的 `default_branch`，默认为 `main`。
- **示例单独成仓**时，在工作流中配置 `examples_repo`，扫描器会读取该仓库的默认分支。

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

上游新增的文件符合扫描规则且未被清单覆盖时，扫描器将其路径写入 `missing_paths`。根据上游使用说明和脚本用途对文件进行分类。扫描结果不会自动加入运行矩阵。

### 2.2 扫描范围配置

扫描范围应覆盖所有独立的示例入口。例如，`examples/train.py` 用于单卡训练，`examples/run_distributed.sh` 通过分布式启动器调用同一个训练程序。两种运行方式对应独立用例，扫描后缀应同时包含 `.py` 和 `.sh`。

确定扫描范围后，逐个检查候选文件的用途，将辅助模块和受硬性限制无法在昇腾上运行的入口列入 `scan.exclude`。

```yaml
version: v1.0.0

scan:
  root: examples
  include_extensions: ['.py', '.sh']
  exclude:
    # 启动器只能在指定的 GPU 硬件上运行。
    - examples/run_gpu_only.sh
    # 供训练脚本引用的辅助模块。
    - examples/utils.py
```

清单中的 `version` 记录整理清单时的上游版本，不会锁定扫描或运行版本。以下路径均相对于**存放示例的仓库根目录**填写。

| 字段 | 填写方式 |
| --- | --- |
| `scan.root` | 一个目录或目录列表，如 `[examples, tutorials]`。用 `''` 表示仓库根目录。 |
| `scan.include_extensions` | 配置 `root` 时必填。根据上游的实际入口列全文件后缀，匹配时区分大小写。 |
| `scan.paths` | 补充未被上述规则覆盖的具体文件，如 `[scripts/run_demo.sh]`。仅填写 `paths` 时，检查范围限于列出的文件。 |
| `scan.exclude` | 排除辅助模块、非独立入口或受硬性限制无法执行的示例。可填写文件或目录，不支持通配符。 |

优先按文件登记独立入口。整目录登记或排除后，扫描器可能无法发现该目录下新增的独立入口。

### 2.3 运行条目配置

扫描范围内的每个示例都需要在 `supported` 或 `unsupported` 中登记。新接入的示例先放入 `supported`，配套编写[环境准备和运行脚本](#13-环境准备与示例运行)，再根据实测结果调整分类。

单卡训练和双卡训练分别登记，双卡训练额外配置 A3 验证。建议在每个 `path` 上方简述用例用途。runner 标签和镜像按实际环境选择。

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

增加 A3 验证时，在原条目中同时配置 `a3_runner` 和 `a3_image`，无需重复登记或新建工作流。只填写其中一个字段或填写空值都会导致校验失败。A3 沿用同一条目的 `path`、`profile` 和超时时间等配置，任务名带有 `[a3]` 标记。

A2 和 A3 可以申请不同卡数。项目脚本需要按实际资源设置启动进程数，并检查可见设备是否满足要求。

### 2.4 实测未通过的示例登记

对于理论上可以在昇腾上运行、经过适配和实测仍未跑通的示例，在 `unsupported` 中填写路径，并用注释简述原因。

```yaml
unsupported:
  # 评估阶段的算子在当前 NPU 环境中报错。
  - examples/evaluate.py
```

同一上游路径只归入 `scan.exclude`、`supported`、`unsupported` 中的一类。`supported` 允许同一路径使用不同运行配置，`unsupported` 和 `scan.exclude` 各自不能重复登记路径。

已通过的用例发生回归时，保留在 `supported` 中继续跟踪。 镜像拉取失败、下载限流或机器资源不足时，先排查运行环境，保留原分类。

### 2.5 清单覆盖检查与结果判定

GitHub Actions 的 `examples-check` 运行摘要列出各项目的检查结果。具体路径记录在 `examples-check-<run_id>` 产物的 `result.json` 中，按项目名查找 `projects` 数组内的对应记录。

- `upstream_examples` 统计按扫描规则筛选、去重并扣除 `scan.exclude` 后的上游文件数。
- `supported` 统计去重后的运行配置数，其中 `source: project` 的自写用例数单列为 `self_examples`。同一路径的不同配置分别计数，同一配置派生的 A2、A3 任务只计一次。
- `unsupported` 统计清单中暂不支持的上游示例路径数。

本地检查时，先确认仓库中已有对应的[项目工作流](#12-项目工作流配置)，否则扫描器无法发现该项目。安装 PyYAML 后，在本仓库根目录运行以下命令。脚本会联网检查所有已接入项目，可通过环境变量 `GH_TOKEN` 提供 GitHub API 访问令牌。

```bash
python3 scripts/examples_check.py --output /tmp/examples-check.json
```

同一上游路径只对账一次。`missing_paths` 或 `unmatched_paths` 任一非空，项目状态即为 `failed`。遇到差异时，先核对扫描仓库和版本，再查看对应字段。

| 检查结果 | 含义与处理方式 |
| --- | --- |
| `missing_paths` 非空 | 扫描到的文件尚未被清单覆盖。逐项确认用途并补充分类。 |
| `unmatched_paths` 非空 | 已登记的上游路径未匹配到扫描文件。检查文件是否被移动、改名或删除，以及扫描规则是否遗漏了该路径。 |
| `status` 为 `error` | 根据 `detail` 排查清单配置、仓库访问或路径错误。 |

`missing_paths` 为空仅表示扫描范围内没有遗漏，仍需对照上游目录核实扫描规则。例如，`include_extensions` 缺少 `.sh` 时，目录扫描无法发现新增的 Shell 入口。
