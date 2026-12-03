# LiDAR Agent : 面向生态遥感领域的激光雷达点云智能体。

![LiDAR Agent](LiDARAgent.png)

　　LiDAR Agent 是一种面向生态遥感领域的点云智能体框架，旨在解决传统大语言模型在专业领域知识理解、多模态数据处理以及复杂点云分析任务中的应用局限。该智能体以领域适配后的大语言模型作为核心推理引擎，通过模型微调增强其对 LiDAR 生态遥感知识的理解能力，并结合模型上下文协议（Model Context Protocol, MCP）实现大语言模型与外部专业工具的高效连接。

　　在功能设计上，LiDARAgent 构建了“知识理解—任务规划—工具调用—结果反馈”的智能化处理流程，使大语言模型能够根据用户需求自主识别任务类型、选择合适的点云分析工具，并完成森林点云数据的自动化处理与分析。通过集成包括多种点云处理算法，LiDARAgent 能够支持结构参数提取、生态指标计算以及专业知识问答等多类任务，有效提升了大语言模型在 LiDAR 生态遥感场景中的适用性。

　　与传统基于固定流程的遥感数据处理方法相比，LiDARAgent 不仅突破了大语言模型缺乏领域知识和工具操作能力的限制，还增强了人工智能系统对复杂三维空间数据的理解与分析能力。该框架将大语言模型的自然语言交互能力与 LiDAR 专业算法能力相结合，实现了从自然语言指令到点云智能分析任务执行的自动化转换，为森林资源监测、生态参数反演以及智能化遥感分析提供了一种新的技术范式。

## 通用点云工具

上传或选择一份 LAS/LAZ 后，可在对话中调用下列工具。表中的英文名称也是 MCP 直调入口。

| 工具 | 示例 | 产物 |
| --- | --- | --- |
| `inspect_point_cloud` | 查看点数、范围、分类、回波和 GPS 时间 | JSON 概要，含 CRS、点格式、额外维度和数值统计 |
| `grid_point_cloud_statistics` | 以 2 米网格计算点密度 | 单波段 GeoTIFF。支持点数、点密度，以及 Z 的最小值、最大值、均值、极差和总体标准差 |
| `extract_point_cloud_by_attribute` | 提取类别 2 的点，或提取末回波 | 同格式 LAS/LAZ。支持分类、绝对 Z、强度、回波、原始 GPS 时间及标量数值型 LAS 字段 |

网格默认 1 米，密度单位为点/平方米，空格为 NoData。网格西北角使用源点云的最小 X、最大 Y。栅格要求米制投影 CRS，缺少 CRS 时可显式指定已知的源坐标系。过细分辨率导致网格超过 1,000 万像元时，请提高像元大小。属性区间包含端点，提取保留所选点的记录、顺序及 CRS，匹配为空时返回提示。波形点格式的属性提取暂未支持。

功能对照见 [LiDAR360 点云概要](https://www.greenvalleyintl.com/docs/lidar360/ToolReference/ProjectManagementWindow/LayerManagement_PointCloud.html)、[网格统计](https://www.greenvalleyintl.com/docs/lidar360/ToolReference/Statistics/GridStatistics.html)和[属性提取](https://www.greenvalleyintl.com/docs/lidar360/ToolReference/DataManagement/Extract/ExtractIndex.html)。

## 使用 DeepSeek API 启动

准备 Python 3.12、Node.js 22 或更新版本，以及 npm。标准 Web 部署只需提供 `LLM_API_KEY`，默认使用 DeepSeek 官方地址 `https://api.deepseek.com` 和模型 `deepseek-flash`。进程环境变量优先于 `mcp_llm_web/.env`，也可以复制 [API 配置样例](mcp_llm_web/.env.api.example) 到 `mcp_llm_web/.env` 并填写密钥。 [DeepSeek 官方模型与工具调用说明](https://api-docs.deepseek.com/quick_start/pricing/)

### Windows PowerShell

确认 `python --version` 显示 Python 3.12，然后从仓库根目录安装依赖并启动后端。

```powershell
python -m venv .venv-lidar
.\.venv-lidar\Scripts\python.exe -m pip install -r mcp_llm_web/backend/requirements.txt
$env:LLM_API_KEY = '<在此填入 DeepSeek API 密钥>'
.\.venv-lidar\Scripts\python.exe -X utf8 -m uvicorn main:app --app-dir mcp_llm_web/backend --host 127.0.0.1 --port 8001
```

在另一个 PowerShell 终端从仓库根目录启动前端。

```powershell
Set-Location mcp_llm_web/frontend
npm.cmd ci
npm.cmd run dev -- --strictPort
```

### Linux

精简的 Ubuntu 或 Debian 环境可先安装 Open3D 使用的系统库 `libegl1`、`libgl1` 和 `libgomp1`，并确保 Python 3.12 已安装 venv 模块。 [Open3D Linux 系统依赖](https://open3d.org/html/docker.html)

从仓库根目录安装依赖并启动前后端。

```bash
python3.12 -m venv .venv-lidar
source .venv-lidar/bin/activate
python -m pip install -r mcp_llm_web/backend/requirements.txt
npm --prefix mcp_llm_web/frontend ci
export LLM_API_KEY='<在此填入 DeepSeek API 密钥>'
bash mcp_llm_web/start_all.sh
```

前端地址为 [localhost:5173](http://localhost:5173)，后端 API 文档为 [127.0.0.1:8001/docs](http://127.0.0.1:8001/docs)。启动后可访问 [127.0.0.1:8001/health](http://127.0.0.1:8001/health) 检查运行状态和当前模型。按 Ctrl+C 停止服务。

上传一份 LAS/LAZ 后，可以在同一条消息中要求单木分割并提取树高、冠幅、胸径，完成后下载包含单木 LAS 和逐树 CSV 的成果包。分块单木分割接受一份有米制投影坐标的 LAS/LAZ。可以在请求中指定分块，默认超过 800 万点时由后端触发，超过 1 亿点时须在同一会话回复「确认分块」。默认分块宽度上限为 40 米，缓冲区为 12 米。推理前会按实际每块点数缩小宽度。单块推理失败时可在同一会话回复「重试分块」，已完成的块会复用。下载包中的 `tree_instances.las` 使用全局树号和原始点序。默认 Web 上传上限为 1 GiB，部署时可通过 `LIDAR_MAX_UPLOAD_BYTES` 配置。

Web 依赖覆盖服务启动和通用点云工具。GPU 分割、LeWoS、TreeQSM 和部分传统林业指标工具还需要各自的运行环境。传统编译扩展的安装位置和依赖见 [根目录 requirements.txt](requirements.txt)。

### 兼容网关与本地 forestmind

通过兼容 Chat Completions 工具调用的网关部署时，将 `LLM_BASE_URL`、`LLM_MODEL` 和 `LLM_API_KEY` 改为网关配置，并显式设置 `LLM_TOOL_CALL_MODE=deepseek`。`auto` 模式对 DeepSeek 官方地址启用工具调用，`forestmind` 模式保留本地模型的文本工具协议。

使用本地 forestmind 时，依据 [本地模型配置样例](mcp_llm_web/.env.remote.example) 设置模型地址和工具调用模式。在安装了 vLLM 和 CUDA 的推理服务器上准备模型文件，并通过 `bash start_vllm_server.sh` 启动模型服务。脚本默认使用 4 张 GPU，可用 `CUDA_VISIBLE_DEVICES` 和 `TENSOR_PARALLEL_SIZE` 按实际部署调整。模型文件可从 [北大网盘](https://disk.pku.edu.cn/link/AAE23D1568CCE046F6913892F60A14F69E)（提取码 `CkJx`）或 [百度网盘](https://pan.baidu.com/s/1Sp7WqmvgY_RCsDmTFVLong)（提取码 `7trw`）下载。
