# Data Agent 图形演示 Demo

这是一个本地浏览器演示界面，用于展示 DataAgent-Bench 任务的导入、解析、执行和结果查看流程。Demo 不改动原有算法逻辑，后端直接复用仓库中的 `profile_context()` 和 `run_single_task()`。

## 1. 环境准备

在仓库根目录执行：

```bash
uv sync
```

如果本机还没有安装 `uv`，可以参考官方安装文档：

```text
https://docs.astral.sh/uv/getting-started/installation/
```

## 2. 准备 public 数据集

比赛官方 Phase 1 Demo Dataset 下载入口：

```text
https://drive.google.com/file/d/1c6u5WlFw4KV7CBRyXh5BvFYbKqxhBSbL/view
```

下载并解压后，把 input 数据放到：

```text
data/public/input/task_<id>/task.json
data/public/input/task_<id>/context/
```

如果压缩包里包含公开答案，可以把 gold 文件放到：

```text
data/public/output/task_<id>/gold.csv
```

任务目录应符合比赛格式：

```text
data/public/input/
├── task_1/
│   ├── task.json
│   └── context/
├── task_2/
│   ├── task.json
│   └── context/
└── ...
```

`task.json` 至少包含：

- `task_id`
- `difficulty`
- `question`

`context/` 中的数据源不固定，可能包含 CSV、JSON、SQLite/DB、文本文件、`knowledge.md` 等。

## 3. 启动图形界面

```bash
uv run python demo/demo_server.py --host 127.0.0.1 --port 7860
```

然后在浏览器打开：

```text
http://127.0.0.1:7860
```

## 4. 使用方式

### 方式 A：加载本地 public 数据集

如果你已经把数据放到 `data/public/input`，点击页面左侧的 `加载本地 public`。

### 方式 B：上传目录

点击上传区域，选择一个目录：

- 可以选择完整的 `public/input` 目录
- 也可以选择单个 `task_<id>` 目录

目录必须包含：

```text
task_<id>/task.json
task_<id>/context/
```

浏览器会把目录中的文件上传到本地 demo 工作区，并归一化为比赛使用的 `/input/task_<id>/...` 结构。

## 5. 运行任务

1. 在左侧任务列表选择一个任务。
2. 右侧会展示任务解析结果，包括问题、难度、文件类型统计、推荐处理路线和 context profile。
3. 填写模型配置：
   - `Model`
   - `API Base`
   - `API Key`
   - `Max Steps`
   - `Timeout`
4. 点击 `执行任务`。
5. 执行结束后查看：
   - `Prediction CSV`
   - `Trace`

也可以不在页面填写 `API Key`，改用环境变量：

```bash
export OPENAI_API_KEY=...
export MODEL_API_URL=https://api.openai.com/v1
export MODEL_NAME=gpt-4.1-mini
uv run python demo/demo_server.py --host 127.0.0.1 --port 7860
```

## 6. 输出位置

上传后的归一化数据位于：

```text
artifacts/demo/uploads/<upload_id>/input/
```

任务运行结果位于：

```text
artifacts/demo/runs/
```

每次运行会生成类似：

```text
artifacts/demo/runs/demo_task_1_<timestamp>_<suffix>/task_1/
├── trace.json
└── prediction.csv
```

## 7. 常见问题

如果点击 `加载本地 public` 失败，通常是还没有把数据解压到 `data/public/input`。

如果任务执行失败但解析成功，优先检查模型配置和 API Key。解析阶段不需要调用模型，执行阶段会调用原 ReAct agent。

如果浏览器无法打开页面，检查终端里 demo server 是否仍在运行，以及端口 `7860` 是否被其他程序占用。
