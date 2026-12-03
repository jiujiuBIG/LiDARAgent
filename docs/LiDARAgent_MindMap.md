# LiDAR Agent 全景思维导图（审计校准版）

> **版本与图例口径**：
> - **工具注册统计**：初始提交 `6638706` 为 19 脚本 / 20 工具，`58567e0` 为 25 / 26，接入通用点云三件套后的阶段统计为 26 / 29。阶段二源码配置 **28 个注册脚本**，M5 真实 Web 启动日志确认 **31 个 MCP 工具**已挂载。
> - **图例约定**：**深蓝实线（`★ 新增`）**表示 11 个新增 MCP 工具及工程能力。**青蓝实线（`▲ 提升`）**表示 6 个重点提升 MCP 工具及工程加固。**浅绿实线（`原有`）**表示 14 个沿用基线工具，部分已有工程增强。**琥珀虚线（`-.->`）**表示 6 项论文待扩展内容及早期留档中的 3 项验收缺口。

---

## 第一部分：点云工具集与调度逻辑（31 个已注册 MCP 工具 + 6 项待扩展）

```mermaid
flowchart LR
    ROOT["LiDAR Agent 点云工具集\n31 已注册 MCP（★11 新增 · ▲6 提升 · 14 原有）+ 6 待扩展"]

    %% ==================== 一、探查、预处理与几何特征 ====================
    C1["一、探查、预处理与几何特征\n11 MCP（★4 新增 · 7 原有）+ 4 待扩展"]
    ROOT --> C1

    C1A["1. 数据探查与属性筛选（★3 新增 MCP）"]
    C1B["2. 数据清洗与归一化（7 原有 MCP + 4 待扩展）"]
    C1N["3. 局部几何特征（★1 新增 MCP）"]
    C1 --> C1A
    C1 --> C1B
    C1 --> C1N

    C1A --> T_INS["★ [MCP] 点云概要查看\ninspect_point_cloud"]
    C1A --> T_EXT["★ [MCP] 按属性提取点云\nextract_point_cloud_by_attribute"]
    C1A --> T_GRD["★ [MCP] 网格点云统计\ngrid_point_cloud_statistics"]

    C1B --> T_CVT["[MCP] 格式转换（内部配 read.py）\nconvert_point_cloud_format"]
    C1B --> T_CLP["[MCP] 边界裁剪\nclip_by_bounds"]
    C1B --> T_DWN["[MCP] 体素下采样\nvoxel_downsample"]
    C1B --> T_SOR["[MCP] 统计滤波去噪\nstatistical_filter"]
    C1B --> T_RAD["[MCP] 半径滤波去噪\nradius_filter"]
    C1B --> T_GND["[MCP] CSF 地面点分离\nextract_ground_points\n输出标为 LAS 第 2 类的地面点"]
    C1B --> T_NRM["[MCP] 高度归一化\nnormalize_point_cloud\n可保留原始 Z 并写入或复用 lidaragent_hag"]
    C1B -.-> T_MRG["点云合并\n（已有 merge.py · 未挂载 MCP）"]
    C1B -.-> T_UPS["点云上采样\n（已有 upsample.py · 未挂载 MCP）"]
    C1B -.-> T_PCA["主成分分析 PCA 变换\n（已有 PCA.py · 未挂载 MCP）"]
    C1B -.-> T_DNR["点云反归一化\n（论文图 4.3 · 待扩展）"]

    C1N --> T_NOR["★ [MCP] 点云法向量估计\nestimate_point_cloud_normals\n局部 PCA + 分块处理"]

    %% ==================== 二、单木分割（总控路由 -> 4 执行引擎） ====================
    C2["二、单木分割与精细建模\n★7 新增 MCP（1 路由、4 引擎、2 精细建模工具）+ 1 待扩展"]
    ROOT --> C2

    C2 --> T_AUTO["★ [MCP] 自动单木分割路由（总控）\nauto_segment_trees\n轻量预检 <0.2s(实测~6.3ms) + >1亿点确认门禁"]

    T_AUTO -->|"默认 ≥15点/m²"| T_SAT["★ [MCP] SegmentAnyTree 3D\nsegment_trees_segmentanytree"]
    T_AUTO -->|"显式 treelearn / high_purity"| T_TL["★ [MCP] TreeLearn 3D\nsegment_trees_treelearn"]
    T_AUTO -->|"默认 <15点/m² 或 CHM"| T_PYC["★ [MCP] PyCrown（工程新增）\nsegment_trees_pycrown"]
    T_AUTO -->|"显式 fast / watershed"| T_WS["★ [MCP] 分水岭分割\nsegment_trees_watershed"]

    C2 -.-> T_TSG["TreeSeg 跨平台分割\n（论文第 3 章 · 待挂载）"]
    C2 --> T_LEW["★ [MCP] 枝叶分离（LeWoS）\nclassify_leaf_wood_lewos\n分类 LAS 与摘要可下载"]
    C2 --> T_QSM["★ [MCP] 枝干三维建模（QSM）\nbuild_tree_qsm\n纯木质直通或复用 LeWoS 分类 LAS"]
    T_LEW -->|"同一会话复用分类 LAS"| T_QSM

    %% ==================== 三、地形与冠层栅格产品 ====================
    C3["三、地形与冠层栅格产品\n▲3 提升 MCP（北向米制 GeoTIFF 逐像元对齐）"]
    ROOT --> C3

    C3 --> T_DSM["▲ [MCP] 数字表面模型 DSM\ngenerate_dsm"]
    C3 --> T_DTM["▲ [MCP] 数字地形/高程模型 DTM/DEM\ngenerate_dtm"]
    C3 --> T_CHM["▲ [MCP] 冠层高度模型 CHM\ngenerate_chm"]

    %% ==================== 四、森林 3D 结构参数提取 ====================
    C4["四、森林 3D 结构参数提取\n10 MCP（▲3 单木提升 · 7 林分原有）+ 1 待扩展"]
    ROOT --> C4

    C4A["基础结构参数（4 MCP）"]
    C4B["冠层外部复杂度（2 MCP · 林分级）"]
    C4C["冠层内部复杂度（4 MCP · 林分级）"]
    C4 --> C4A
    C4 --> C4B
    C4 --> C4C
    C4 -.-> T_STAT["跨样地结构参数统计分析\n（论文图 4.3 · 待扩展独立 MCP）"]

    C4A -->|"承接实例号 + hag"| T_H["▲ [MCP] 树高提取\nextract_tree_height"]
    C4A -->|"承接实例号"| T_CR["▲ [MCP] 冠幅提取\nextract_tree_crown"]
    C4A -->|"承接实例号 + hag"| T_DBH["▲ [MCP] 胸径 DBH 提取\nextract_forest_dbh\n多切片稳健圆拟合 (58567e0)"]
    C4A --> T_GAP["[MCP] 冠层孔隙率\nextract_gap_fraction"]

    C4B --> T_RUG["[MCP] 冠层表面粗糙度\nextract_top_rugosity\n基于点云估计的冠层表面高度标准差"]
    C4B --> T_RMP["[MCP] 冠层褶皱度 / 凹凸指数\nextract_rumple_index"]

    C4C --> T_GIN["[MCP] 基尼系数\nextract_gini_coeff"]
    C4C --> T_LAI["[MCP] 叶面积指数 LAI\nextract_lai"]
    C4C --> T_FHD["[MCP] 叶层高度多样性 FHD\nextract_fhd"]
    C4C --> T_FIL["[MCP] 三维空间填充度\ncompute_3d_fill_index"]

    classDef root fill:#1e3a8a,stroke:#172554,color:#ffffff,stroke-width:2.2px
    classDef cat fill:#eff6ff,stroke:#2563eb,color:#1e3a8a,stroke-width:1.6px
    classDef ours fill:#dbeafe,stroke:#1d4ed8,color:#1e3a8a,stroke-width:2.2px
    classDef upgraded fill:#ecfeff,stroke:#0891b2,color:#164e63,stroke-width:1.8px
    classDef base fill:#f0fdf4,stroke:#16a34a,color:#14532d,stroke-width:1.3px
    classDef planned fill:#fffbeb,stroke:#d97706,color:#92400e,stroke-width:1.5px,stroke-dasharray: 6 4

    class ROOT root
    class C1,C2,C3,C4,C1A,C1B,C1N,C4A,C4B,C4C cat
    class T_INS,T_EXT,T_GRD,T_NOR,T_AUTO,T_SAT,T_TL,T_PYC,T_WS,T_LEW,T_QSM ours
    class T_DSM,T_DTM,T_CHM,T_H,T_CR,T_DBH upgraded
    class T_CVT,T_CLP,T_DWN,T_SOR,T_RAD,T_GND,T_NRM,T_GAP,T_RUG,T_RMP,T_GIN,T_LAI,T_FHD,T_FIL base
    class T_MRG,T_UPS,T_PCA,T_DNR,T_TSG,T_STAT planned
```

---

## 第二部分：LiDAR Agent 系统全景架构与验收留档进度

标准 Web API 配置默认连接 `https://api.deepseek.com`，模型为 `deepseek-flash`。官方地址在 `auto` 模式启用原生函数调用，兼容网关可显式选择 `deepseek`，远端 vLLM 配置保留 `forestmind` 路由。`analyze_forest` 是应用层工作流，可调度分割、逐树参数以及按指定树号执行枝叶分类和建模。31 个工具按 MCP 服务注册统计。

地形栅格和分割可复用 LAS 第 2 类地面点。高度归一化和分割可复用已有 `lidaragent_hag`。样地工作流可将通过空间校验的 CHM 与源 LAS/LAZ 一起交给 PyCrown 或分水岭。M5-D 实测复用已有 HAG 和配准 CHM。M5-B 实测同会话从 LeWoS 分类续算 QSM，M5-C 实测纯木质输入直通 QSM。[阶段二交付与复测](LiDARAgent_阶段二交付与复测_20261203.md)

```mermaid
flowchart LR
    ROOT["LiDAR Agent 点云智能体系统\nWeb 交互 → 领域大脑 → MCP 编排（31 工具）→ 质量验收"]

    WEB["一、Web 可视化交互平台"]
    WEB1["React 18 + FastAPI 基础界面\n文件上传管理 + 三栏对话布局"]
    WEB2["▲ 分割成果卡片续算与下载白名单\n实例点云输出路径直接续算单木参数"]
    WEB3["浏览器界面连续续算 QA\n早期隔离 QA 留档 · 三参数连续操作待验"]
    WEB4["M5 真实 Web HTTP 验收\n上传、聊天、复用与下载 A–E 全部通过"]

    ROOT --> WEB
    WEB --> WEB1
    WEB --> WEB2
    WEB -.-> WEB3
    WEB --> WEB4

    LLM["二、领域知识大脑（LLM 核心）"]
    LLM1["DeepSeek-R1-Distill-Qwen 32B + LoRA\n2.4 万条语料 · 论文问答 BERTScore F1 70.73%"]
    LLM2["▲ M4 DeepSeek 原生函数调用\n默认 deepseek-flash · 远端 vLLM 保留 ForestMind 路由"]

    ROOT --> LLM
    LLM --> LLM1
    LLM --> LLM2

    MCP["三、MCP 协议与智能编排层"]
    MCP1["▲ 28 个注册脚本 / M5 实测挂载 31 工具\n受控并发挂载 · Windows 跨平台适配"]
    MCP2["★ 跨入口 >1 亿点确认门禁\n自动三维用 0.05m 去重 · 二维先分块"]
    MCP3[">1 亿点压测本机 RAM 采样补齐\n早期留档：100.05M 分割（3070 Ti 2.374 GiB）"]
    MCP4["▲ 预处理产物复用\n第 2 类地面点 · M5-D 实测复用 HAG 与配准 CHM"]

    ROOT --> MCP
    MCP --> MCP1
    MCP --> MCP2
    MCP -.-> MCP3
    MCP --> MCP4

    EVAL["四、算法验收与质量保障"]
    EV1["★ 早期阶段留档：161 项离线回归与双口径漏斗评估\nP19 分水岭 MAE 5.328 → 4.886 cm"]
    EV2["单木现场实测冠宽真值表接入\n已有几何可测率 · 待按 reference_id 接入真值"]
    EV3["M5 封板验证\n全量后端离线回归与六份 Web 下载包校验"]

    ROOT --> EVAL
    EVAL --> EV1
    EVAL -.-> EV2
    EVAL --> EV3

    classDef root fill:#1e3a8a,stroke:#172554,color:#ffffff,stroke-width:2.2px
    classDef branch fill:#eff6ff,stroke:#2563eb,color:#1e3a8a,stroke-width:1.6px
    classDef ours fill:#dbeafe,stroke:#1d4ed8,color:#1e3a8a,stroke-width:2.2px
    classDef upgraded fill:#ecfeff,stroke:#0891b2,color:#164e63,stroke-width:1.8px
    classDef base fill:#f0fdf4,stroke:#16a34a,color:#14532d,stroke-width:1.3px
    classDef planned fill:#fffbeb,stroke:#d97706,color:#92400e,stroke-width:1.5px,stroke-dasharray: 6 4

    class ROOT root
    class WEB,LLM,MCP,EVAL branch
    class MCP2,EV1,EV3 ours
    class WEB2,WEB4,LLM2,MCP1,MCP4 upgraded
    class WEB1,LLM1 base
    class WEB3,MCP3,EV2 planned
```
