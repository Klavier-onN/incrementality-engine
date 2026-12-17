# 打包与交付

一件命令把一个自包含的项目压缩包放到 `dist/`：

```bash
make dist                              # dist/incrementality-engine-0.1.0.zip
python scripts/package.py --no-data    # 不带 data/raw，收包的人自己 make data
```

## 包里有什么

- `README.md`、`docs/`（含方法学与 5 张 ADR）
- `src/` 全部分析代码、`sql/` 三层口径、`scripts/`（取数与打包）
- `tests/` 五个测试文件
- `Makefile`、`Dockerfile`、`pyproject.toml`、`.github/workflows/ci.yml`
- `reports/report.html` 与 `reports/results.json`（已生成的话）
- `data/raw/hillstrom.csv.gz`（磁盘上有的话；`--no-data` 可排除）
- `MANIFEST.txt`：每个文件的字节数与 sha256，外加跑法

## 包里没有什么

`.git`、`__pycache__`、`.pytest_cache`、`.ruff_cache`、`.venv`、`build/`、
`dist/`、`*.pyc`、`.DS_Store` —— 这些克隆或本机可以重建，打包时排除。

## 收到包的人怎么跑

```bash
unzip incrementality-engine-0.1.0.zip && cd incrementality-engine-0.1.0
pip install -e ".[dev]"
make report        # reports/report.html
make test
make uplift        # 固定种子打印 Qini 指标表
make dist          # 再打一个包
```

若包里没有 `data/raw/hillstrom.csv.gz`：先 `make data`（多镜像取数并校验 64,000 行）。

## 校验

```bash
unzip -p incrementality-engine-0.1.0.zip incrementality-engine-0.1.0/MANIFEST.txt | head
sha256sum data/raw/hillstrom.csv.gz   # 对照 MANIFEST.txt 里的那一行
```

## 在 GitHub 上拿到包

推送到 GitHub 后，CI 的 `ci` 工作流在跑完测试与导出之后会执行
`python scripts/package.py`，并把 `dist/*.zip` 作为 artifact 上传：
在该次运行页面的 Artifacts 里下载 `incrementality-engine-zip`。
