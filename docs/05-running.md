# 一键跑通（Docker）

无本地 Python 环境时用这个。镜像里包含全部依赖，数据在构建时拉取并校验。

```bash
docker build -t incrementality-engine .
docker run --rm -v "$PWD/reports:/app/reports" incrementality-engine
```

生成物写入 `reports/report.html`。

固定种子下复现增量模型的指标表（不需要先跑完整报告）：

```bash
make uplift          # 打印 S/T/X/DR learner 与三个基线的 AUUC、uplift@10/20/30%
```

种子固定在 `src/uplift.py` 的 `SEED = 20260922`；改种子会得到不同的 60/40 切分。

## 为什么不用 slim 镜像

`pandas` 与 `duckdb` 都有 C 扩展，slim 镜像需要编译工具链或预编译 wheel 匹配，
在不同架构（x86 / arm64）上表现不一致。`python:3.11-slim` 配合 pip 的预编译 wheel
在两种架构上都可用，因此保留 slim 但显式安装，不引入 build-essential。

## 交互面板

面板需要浏览器，不适合放进同一个镜像。在本地用：

```bash
pip install -e ".[app]"
make app
```