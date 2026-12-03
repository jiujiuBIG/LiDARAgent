# LiDARAgent 阶段二交付与复测

2026-12-03 · 阶段二封板。真实 Web HTTP 验收 A–E 全部通过。后端全量离线回归 **226 通过、0 失败、1 条低对比度影像警告**。[开发任务规划](LiDARAgent_开发任务规划_20261202.json) · [架构图](LiDARAgent_MindMap.md) · [离线回归日志](../experiments/.demo_data/phase2_acceptance/pytest_m5_t2.log)

## M5-T1 真实 Web 验收

Windows Python 3.12.4 隔离环境中启动 Uvicorn 和 Vite。`/health` 返回 `deepseek-flash`，Vite 代理的文件列表返回 HTTP 200，后端实测挂载 31 个 MCP 工具。真实请求通过 `https://api.deepseek.com` 使用原生工具调用，验收配置为 `LLM_TOOL_CALL_MODE=deepseek`。初轮 HTTP 401 经本机更新凭证后解决。以下结果来自 `run_25f493b481`，通过实际上传、聊天和下载接口运行。模型配置、脱敏记录、输入和下载包的 SHA-256 及逐项检查均在机器可读报告中。[验收报告](../experiments/.demo_data/phase2_acceptance/report.json)

| 场景 | 输入与通过证据 | 耗时 |
|---|---|---:|
| A | `c03` 原始样地 2,222,820 点。分水岭得到 21 棵树，树高、冠幅、胸径各 21 条记录 | 53.24 秒 |
| B | 补充 TLS 单木生成 LeWoS 分类 LAS，在同一会话续算 QSM。QSM 源哈希与分类 LAS 一致，生成 264 个圆柱和可读 PLY 网格 | 49.60 秒 |
| C | AcePse T049 纯木质单木直接进入 QSM，生成 707 个圆柱和可读 PLY 网格 | 26.82 秒 |
| D | `c03` 复用已有 `lidaragent_hag` 和配准 CHM，21 棵树与已配准样地对照一致 | 75.70 秒 |
| E | `c03` 实际经过 4 块分割和合并，得到 22 棵树及三张逐树参数表 | 74.67 秒 |

六份下载 ZIP 均通过 CRC 及 SHA-256 校验。A、D、E 验证了原始点数、点序、全部原记录、CRS 和 XYZ scales/offsets。B 验证了枝叶字段、汇总 CSV 和建模输入追溯。B、C 均验证了 QSM 圆柱、汇总 CSV 和 PLY 可读性。[本机下载产物与运行记录](../experiments/.demo_data/phase2_acceptance/run_25f493b481)

验收修正了两处集成问题。点云检查只使用 LAS/LAZ，样地工作流仍可同时使用配准 CHM。QSM 子进程使用独立的标准输入，避免经 MCP 调用时阻塞。浏览器界面上的连续点击流程保留为独立的交互检查。

## 复测入口

从仓库根目录运行。真实 Web 复测需要已准备的验收环境、点云样本、独立 LeWoS 和 QSM 解释器，以及本机 `.env` 或进程环境中的有效 `LLM_API_KEY`。E 场景的分块宽度为 18 米，重叠为 3 米。离线回归由 `conftest.py` 隔离真实模型配置。封板测试使用 Python 3.13.9 的 `.venv-lidar`。[Windows 与 Linux 启动说明](../README.md#使用-deepseek-api-启动) · [算法环境](LiDARAgent_LeWoS_QSM_选型记录.md) · [M5 验收程序](../experiments/.demo_data/phase2_acceptance/run_m5.py)

```powershell
.\experiments\.demo_data\phase2_acceptance\venv\Scripts\python.exe -u experiments/.demo_data/phase2_acceptance/run_m5.py
.\.venv-lidar\Scripts\python.exe -m pytest -q mcp_llm_web/backend/tests
```

## M5-T2 源码归档

`LiDARAgent_M5_20261203.zip` 收录阶段二 Web 源码、测试、配置样例、项目文档、复测脚本和验收记录。归档根目录的 `M5_ARCHIVE_MANIFEST.json` 记录源码提交和每个成员的字节数及 SHA-256，同目录 `.zip.sha256` 文件用于校验整个 ZIP。原始样本、六份 Web 下载包和独立运行环境保存在本机，复跑真实 Web 验收时按报告中的输入名和 SHA-256 复用。3C 全阶段自动续跑、亿点连续压测和现场冠宽真值评估按原计划单独排期。[源码归档](../experiments/.demo_data/phase2_acceptance/LiDARAgent_M5_20261203.zip) · [归档校验值](../experiments/.demo_data/phase2_acceptance/LiDARAgent_M5_20261203.zip.sha256)

```powershell
Get-FileHash -Algorithm SHA256 .\experiments\.demo_data\phase2_acceptance\LiDARAgent_M5_20261203.zip
```
