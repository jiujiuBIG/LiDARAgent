# LiDARAgent 本阶段交付与复测

2026-12-02 · 范围为 DeepSeek 接入、单木分析流程、统一 LAS 与 3B/3C 大点云处理。

**阶段结论**　3C 大点云功能验收通过，采用人工接续的方式完成。真实点云上传、分割、合并、参数提取、最终打包和 Web 下载均有实测记录。连续单次运行及打包阶段的自动恢复是独立的验收场景。[会议纪要](LiDARAgent_会议纪要_20261201.md)

## 完成了什么，如何实现

| 交付 | 实现方式 |
| --- | --- |
| DeepSeek 调用本地工具 | 后端通过 DeepSeek 工具调用理解请求并路由到本地 MCP。部署时通过环境变量选择服务地址、模型和凭证。真实大样本测试中，模型识别了分水岭分割与三项参数提取的请求，返回了分块确认。配置缺省时当前仍指向本地 `forestmind`。 |
| 主从 Agent 和工作流 Skill | 后端主 Agent 按预处理、分割、参数提取调度三个模块。预处理读取已有离地高度，验证适用的已配准 CHM。参数模块读取同一份实例 LAS，按请求调用对应工具。 |
| 统一单木 LAS 和树号 | SegmentAnyTree、TreeLearn、分水岭的点云实例输出使用 `int32` 的 `lidaragent_tree_id`，保留 `Classification` 和原始字段。新增专用高度字段 `lidaragent_hag`，在输入已有有效同名字段时沿用。树号 `0` 表示未赋树号。 |
| 3B 大点云分块与合并 | 上传按块读取。分割使用带缓冲的 XY 分块，在重叠区匹配实例并分配全局树号，再按原始点序写回。超过 1 亿点须在同一会话确认。相同任务重试时可复用已完成的分块检查点。 |
| 3C 大点云逐树参数与交付 | 合并后按完整树号分批，默认每批最多 300 万点，树木不会跨批拆开。批次分别调用现有树高、冠幅和胸径工具，再按全局树号汇总 CSV，随实例 LAS 一并打包下载。 |

[DeepSeek 工作流](../mcp_llm_web/backend/app/services/deepseek_workflow.py) · [Agent 模块](../mcp_llm_web/backend/app/services/forest_agents.py) · [工作流 Skill](../mcp_llm_web/backend/app/skills/forest-workflow/SKILL.md) · [分块实现](../mcp_llm_web/backend/tools/Segmentation/tiled_segmentation.py) · [参数分批实现](../mcp_llm_web/backend/app/services/forest_parameter_batches.py)

## 实测结果

主样本由 18 个实测样地拼接而成，包含 107,376,980 个点，坐标系为 EPSG:25832。拼接保留了源样地的重叠区域。测试使用 CPU 分水岭、17 m 分块宽度、4 m 缓冲、单块上限 800 万点和参数批次上限 300 万点。[输入清单](../experiments/.demo_data/stage-3c/input_manifest.json)

| 验收项 | 结果 |
| --- | --- |
| 大文件确认 | 从 Web 后端上传真实 LAZ，收到分块确认提示。确认后执行确定的处理流程，该续跑路径记录到的 DeepSeek 调用数为 0。 |
| 分块与合并 | 65/65 块成功并复用。点数、点序、原始点记录字段和坐标系通过校验，全局树号连续，汇总表与 LAS 一致，共 1,002 棵树。 |
| 参数批次 | 树高、冠幅、胸径各完成 30/30 批，共 90 次成功工具调用。另用 C03 比较整份提取与 5 批提取，三张表各 21 行，结果一致。 |
| 参数覆盖 | 树高 1,002 棵，冠幅 1,001 棵。胸径表含 1,002 棵，其中 810 棵测得有效胸径，131 棵没有胸高点，48 棵胸高点不足，13 棵拟合失败。 |
| 最终下载 | 通过 Web 接口实际下载 `forest_analysis_download.zip`，共 1,595,692,180 字节。ZIP 包含实例 LAS、树木汇总和三张参数表，CRC 校验通过，下载副本与服务端文件 SHA-256 一致。 |
| 资源 | 合并和参数提取所在续跑的后端进程树 RSS 峰值为 5.77 GiB，所在卷占用峰值增量为 16.21 GiB。最后一轮接续的打包耗时约 13 分 18 秒，HTTP 下载约 25 秒。 |

首次运行完成 65 块后在合并写出时退出。随后使用原分块检查点完成合并和全部参数计算，该次进程在最终 ZIP 写入期间退出。最后从已落盘且校验过的 LAS 和参数表接续，通过实际 Web 确认、打包、下载和产物校验收尾。进程退出的具体原因仍未确认。[最终验收报告](../experiments/.demo_data/stage-3c/http_watershed_107m_finish_03/report.json) · [合并逐点校验](../experiments/.demo_data/stage-3c/http_watershed_107m_resume_02/merged_las_check.json) · [C03 分批一致性](../experiments/.demo_data/stage-3c/c03_parameter_equivalence/equivalence.json)

## 如何复测

### 1. 后端回归

在独立 PowerShell 中进入仓库根目录，用下面的离线配置启动测试。全量套件中的旧路由用例按本地模型分支编写，并模拟响应。DeepSeek 专项用例会自行切换配置并模拟工具调用。快速验证时可以只运行最后一条命令。

```powershell
$env:LLM_BASE_URL = 'http://127.0.0.1:8000/v1'
$env:LLM_MODEL = 'forestmind'
$env:LLM_API_KEY = 'offline-regression'
.venv-lidar/Scripts/python.exe -m pytest -q mcp_llm_web/backend/tests
.venv-lidar/Scripts/python.exe -m pytest -q mcp_llm_web/backend/tests/test_deepseek_forest_workflow.py mcp_llm_web/backend/tests/test_tiled_segmentation.py
```

本次离线全量回归为 **176 通过，0 失败**，有 1 条低对比度影像警告。初次沿用工作区的 DeepSeek 配置时有 15 个旧路由用例失败。复测全量套件应显式使用上面的配置，真实 DeepSeek 调用走下一节的 Web 流程。

### 2. 用新会话复测 Web 全流程

1. 依照项目启动说明启动前后端。将 `LLM_BASE_URL` 和 `LLM_MODEL` 按 DeepSeek 配置样例设置，由后端进程环境提供 `LLM_API_KEY`。如需复现本次参数，在启动后端的同一个 PowerShell 中设置以下变量。

   ```powershell
   $env:LIDAR_MAX_UPLOAD_BYTES = '1073741824'
   $env:LIDAR_TILING_TILE_WIDTH_M = '17'
   $env:LIDAR_TILING_OVERLAP_M = '4'
   $env:LIDAR_TILING_TILE_POINT_LIMIT = '8000000'
   $env:LIDAR_FOREST_PARAMETER_BATCH_POINTS = '3000000'
   $env:OPENBLAS_NUM_THREADS = '6'
   $env:OMP_NUM_THREADS = '6'
   ```

2. 先用一个小样本检查工具可用和下载。大样本复测用 `experiments/.demo_data/stage-3c/nibio_18_plots_107m.laz`，按输入清单核对哈希，再上传并发送「请用分水岭将这份点云分块做单木分割，合并后提取树高、冠幅和胸径，生成可下载成果」。确认系统要求审批后，在同一会话回复「确认分块」。从零复测时使用新的上传记录和独立的输出目录，并为 LAS、临时分块和压缩包预留磁盘空间。
3. 下载结果并核对 ZIP 是否包含 `tree_instances.las`、`tree_summary.csv`、`tree_height.csv`、`tree_crown.csv` 和 `tree_dbh.csv`。验证 LAS 点数、点序、原始字段和 CRS，检查树号与汇总表一致，核对三项批次和覆盖率，最后对下载文件做 CRC 校验。复用同一输入和配置时，可用上表数字作对照。若要补测一次连续运行，保留整次的日志和退出状态，将整轮放在同一后端运行实例中。

[启动说明](../README.md#启动服务) · [DeepSeek 配置样例](../mcp_llm_web/.env.api.example)

### 3. 使用本机落盘结果复测接续

两个脚本均从仓库根目录运行，使用已有测试目录和新的输出目录。分块接续脚本读取第一次上传及确认记录，并复制 65 个检查点，重新执行合并、参数和后续步骤。最终交付脚本直接读取第二次运行落盘的 LAS 和参数表，只执行正常的 Web 确认、打包、下载和校验。按要复测的范围运行其一。

```powershell
$stage3c = (Resolve-Path 'experiments/.demo_data/stage-3c').Path
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'

# 从 65 个检查点接续，使用本机端口 8018
$retest = Join-Path $stage3c "retest_resume_$stamp"
New-Item -ItemType Directory -Path $retest -ErrorAction Stop | Out-Null
.venv-lidar/Scripts/python.exe "$stage3c/resume_acceptance.py" run $retest

# 或仅验证最终交付，使用本机端口 8019
$retest = Join-Path $stage3c "retest_finish_$stamp"
New-Item -ItemType Directory -Path $retest -ErrorAction Stop | Out-Null
.venv-lidar/Scripts/python.exe "$stage3c/finish_acceptance.py" run $retest
```

分块接续依赖 `http_watershed_107m` 中的原始上传路径、SQLite 确认记录和分块缓存。最终交付接续还依赖 `http_watershed_107m_resume_02` 中的分块 ZIP、合并 LAS、参数表、MCP 事件与合并校验。脚本、测试样本和大成果位于 Git 忽略的本地目录。其他机器需要取得这些资产才能使用接续脚本，也可用同一数据与参数重新执行 Web 流程。

以新目录的 `report.json` 为复测结论，检查 `status`、三项 `stages`、`contract.zip_crc_verified` 和所需点数。运行中可查看 `telemetry.csv`、`server.log`，有推理或参数工具调用时可查看 `mcp_events.jsonl`。应用的「重试分块」可恢复分割块，进程退出后对参数提取或最终打包的自动恢复仍待开发。

[下一阶段交接](LiDARAgent_下一阶段交接_20261202.md)
