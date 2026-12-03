# LiDARAgent 预处理复用矩阵

本表冻结第二阶段 M3-T1 的改造前工具约定。米制点云的原始 `Z` 表示源高程，`lidaragent_hag` 表示逐点离地高度。PyCrown 和 Watershed 的公共写出器要求 `lidaragent_hag` 为 float64，实例标签 `lidaragent_tree_id` 为 int32，其中 0 表示背景或未分配点。LAS 场景保留源坐标、坐标参考系（CRS）、分类与其他维度，源 `treeID` 可以是真值，应原样保留。

## 六类工具

| 工具及当前入口 | 来源、字段、坐标系与单位 | 地面、HAG 与 CHM | 默认参数与专用假设 |
| --- | --- | --- | --- |
| SegmentAnyTree · `segment_trees_segmentanytree` | 林分 LAS/LAZ，暂存时将米制 XYZ 平移到局部坐标。推理结果经逆索引/近邻回填原始点序与坐标。建议中高密度 UAV、MLS、TLS 或 ALS（约 ≥15 点/m²）。 | 推理暂存使用原始 XYZ，HAG 和 CHM 均不进入推理。输出阶段优先现有 HAG，其次分类 2 的 IDW，最后 2 m 粗地形估计。源分类 2 与 HAG 非有限点的标签归零。 | 去重 `voxel_dedup_m=0`，精确去重后超 2²⁴ 点才启用 0.05 m；`min_instance_points=0`。暂存、模型内部体素处理和回填属于该模型。 |
| TreeLearn · `segment_trees_treelearn` | 林分 LAS/LAZ，使用米制 XYZ 平移到局部坐标。推理后回填原点序并保留源 CRS 和源 `treeID`。适合树干清楚的高密度温带林分。 | 推理暂存使用原始 XYZ。推理后按与 SegmentAnyTree 相同的 HAG 优先级回填，源分类 2 与 HAG 非有限点的标签归零。CHM 不参与。 | 权重 `default`，`tau_min=75`，`min_instance_points=0`，`voxel_dedup_m=0`；超 2²⁴ 点自动试 0.05 m 去重。保留 TreeLearn 模型体素和密度聚类参数。 |
| PyCrown · `segment_trees_pycrown` | 林分 LAS/LAZ，或米制投影北向方格 CHM GeoTIFF。可提供同网格 DTM、DSM 和同 CRS、重叠范围的 LAS/LAZ。CHM、HAG、DTM、DSM 均以米计。 | LAS 直入以 DSM 单元最大值、分类 2 单元最小值 DTM 构建 CHM，DTM 最近邻填补后作 3×3 中值滤波。DSM 空洞离覆盖超过 1 m 时回落 DTM。分类 2 优先于 HAG，分类缺失时显式 HAG 可支持 3D，但内部 CHM 仍按 DSM−DTM 构建。外部 DTM 路径用于点高和斜坡树顶校正。仅有 CHM 时亦可运行 2D；可靠 3D 搜索依赖外部 DTM、直入分类 2 或显式 HAG。 | `chm_resolution_m=0.5`，`sigma_m=0.35`，`min_distance_m=0.75`，`min_height_m=4`，`min_canopy_height_m=2`，`crown_radius_m=6`，默认开启 3D 补充、LAS 导出和遮挡冠恢复。保留 Dalponte 区域生长、斜坡校正、首回波冠形平滑和树干约束。 |
| Watershed · `segment_trees_watershed` | 林分 LAS/LAZ 或米制投影北向 CHM GeoTIFF，外部 CHM 可附同 CRS、重叠范围点云。栅格和点高均以米计。 | 分类 2 存在时复用同类 DSM−DTM 逻辑；无分类 2 且具有有限显式 HAG 时，可直接按 HAG 单元最大值生成 CHM，同时向点级分支传入 HAG。外部 CHM 用作 2D 标记，点云另进内部点高计算，附带的外部 DTM/DSM 没有工具参数入口。无可靠高程参考时只做 2D。 | `chm_resolution_m=0.5`，`sigma_m=0.35`，`min_distance_m=0.75`，`min_canopy_height_m=2`；默认开启 3D 补充、LAS 导出和遮挡冠恢复。保留标记分水岭和平滑、紧实度 0.5、0.25 m 水平 / 0.5 m 垂直体素、1.5–6.5 m 树干证据。 |
| LeWoS · Python 上游试跑，M1 接入 | 上游接收一棵预先分出的单木完整密度 `N×3 XYZ`，来自 TLS，使用米制局部笛卡尔坐标。输出逐点木质/叶片标签，适配层应保留源点序和维度。 | 直接使用三维邻域形状，无地面滤波、HAG 或 CHM 依赖。可接收已分割单木，需检查切分质量和点序。 | 上游 `dwang520/LeWoS-py@62adda953123ba34269f3407d87c2a9c2b74b701` 使用 `ft_threshold=0.125`、`paral=1`，本地上游样例烟测使用 `paral=0`。保留邻域、多尺度曲率和图割逻辑，不提前体素化并丢失点级映射。 |
| QSM · M2 试跑 PyTLidar 1.1.2 | 一棵已分割米制单木的木质 XYZ，优先完整树干和树枝结构的 TLS 或相当质量点云。保留局部坐标原点、单位及点云质控记录。 | 无需 CHM、逐点 HAG 或林分地面分类。木质输入可直接建模，含叶单木可由 LeWoS 产生候选木质点并质检。人工筛出的木质样本 t049 完成模型生成，89,445 个唯一点、Z 跨度 6.940 m，最近邻距离中位/P90 为 3.134/6.050 mm。 | 计划采用隔离的 Python 3.10 无界面运行环境；Windows Python 3.13 为已试跑的实验路径。候选质控为至少 10,000 个唯一点和 30 个基部树干点，报告 DBH 另要求胸高截面至少 30 点；最近邻距离中位/P90 暂用 20/50 mm。运行参数与这些候选门槛由 M2 接入确认。 |

## 共享边界

- **地面证据可共享。** 对同一份输入以非破坏方式记录 `classification==2` 或生成的地面索引、来源及参数。 `ground.py`、`normalization.py` 和 `Product/chm.py` 的 CSF 子进程参数默认都是布料格距 0.1 m、分类阈值 0.3 m、500 次、刚性 3、斜坡平滑关闭。前两处在无 CSF 或子进程失败时使用同一 SciPy 形态学回退（最小格宽 1 m）。归一化会重新分类；产品 CHM 优先已有分类 2，缺失时其旧实现调用 CSF 且没有回退。统一执行层须保留各入口的参数和已有分类优先级。
- **HAG 格式可共享，估计方法须保留来源。** 别名按 `lidaragent_hag`、`height_above_ground`、`heightaboveground` 顺序、不区分大小写识别。验收需检查与源记录逐点对齐、单位、有效性覆盖率。点级 IDW 使用最多 8 个分类地面近邻、距离下限 `1e-4` m，地面不足时采用 2 m 格的 Z 第 5 百分位、最多四邻点 IDW。归一化工具的回退 IDW 也采用最多 8 邻点，但距离下限为 `1e-6` m，距地面点 ≤ `1e-9` m 时直接取该点高程；当前公开工具覆写 Z 后重建 LAS，有可用原生库时还可走原生校正。要求保持原始 Z 的实例流程应写附加维度。PyCrown 和 Watershed 的实例写出器单独保留输入已有的 float64 `lidaragent_hag`，因此分类 2 路径用于分割的 DTM 高度，可能与实例文件中用于度量的显式 HAG 不同。
- **网格构建机制可共享，数值约定需显式传参。** `Product/chm.py` 用单元最大值 DSM、分类 2 地面点在网格中心的线性插值 DTM，保留凸包外及空 DSM 像元的 NoData；行列数取 `floor(span/res)+1`。PyCrown 和 Watershed 的内部分类地面路径使用 `ceil(span/res)+1`、最近邻/中值规则和不同的有效覆盖掩码。Watershed 的无分类显式 HAG 路径另有单元最大值规则。使用给定 CHM 时应保留仿射、CRS、分辨率、NoData、编码 scale/offset 和来源，必要时同时校验配套 DTM/DSM 的网格；不同规则产出的同名 CHM 不能视为同一输入。
- **配准和透传可共享。** `PreprocessingAgent` 目前会按文件名识别 CHM/DSM/DTM 角色，检查所选 CHM 与点云 CRS 相同且范围覆盖点云（容差一个像元），记录现存 HAG 字段名和是否选用 CHM。字段是否具备有效逐点值、选用哪路地面分类和 HAG 来源仍需从生产工具结果确认。外部 DSM/DTM 只作为支持这些参数的工具输入，深度学习暂存及单木下游不消费 CHM。

## c03 改造前样地

`experiments/.demo_data/phase2_preprocessing/` 内保存复跑脚本以及各路径的参数、源代码与样本 SHA-256、实例 LAS 契约和逐树度量。对照采用 M0 冻结的 FOR-instance CULS plot 3 全样地 LAZ，EPSG:25833，2,222,820 点，其中分类 2 地面点 1,177,324 个，源 `treeID` 正号有 21 个。显式 HAG 使用改造前的分类 2 IDW 并保留 Z。合格输入为 `hag_f64`；附加的 `hag_only_f64` 把分类 2 改为 1，以触发无分类的 HAG 分支。`hag` 和 `hag_only` 记录同一字段为 float32 时的拒绝路径。已配准的三份 0.50 m 栅格从同源项目回归目录复制并哈希，PyCrown 接收 CHM、DSM 和 DTM，Watershed 接收 CHM 和同源点云。

本机 `.venv-lidar` 未安装 CSF。Product CHM 使用原始分类地面时成功，0.5 m 网格为 71 行 × 70 列，4,867 个有限像元，最大冠高 26.6413 m。无分类 2 的全样地会进入旧 CSF 子进程并返回 `ModuleNotFoundError: No module named 'CSF'`，供回退修复后作对照。

SegmentAnyTree 和 TreeLearn 分别用原始 LAZ 和带显式 HAG 的 LAZ 运行了本地暂存验证。两对暂存 LAS 的 SHA-256 和逆索引各自完全一致，均从 2,222,820 点精确去重至 2,222,805 点；输出阶段共用 HAG 逻辑按预期分别选择 `ground_class_idw` 和 `existing_field`，float32 差异最大为 0.000000954 m。该检查覆盖本地暂存与 HAG 计算，GPU 推理和模型结果不在此次本地基线的测量范围内。

从仓库根目录用 `.venv-lidar/Scripts/python.exe -B experiments/.demo_data/phase2_preprocessing/run_c03.py` 启动。首次生成改造前输入分别用 `prepare` 和 `prepare_compatible`。随后用 `pycrown` 或 `watershed` 并指定 `--variant raw|hag_f64|hag_only_f64|registered`。产品 CHM 入口用 `product`。M3-T3 直接沿用冻结输入，加 `--run-name after` 写到独立目录，并用同目录 `summarize_c03.py --run-name after` 核查。float32 拒绝路径可用 `--variant hag|hag_only` 重跑。

## 改造后对照

同一 `c03` 样地的 PyCrown 和 Watershed 各复测四条路径，覆盖原始点云、配准 CHM、标准 float64 HAG 和仅有显式 HAG 的输入。八条路径的实例标签和 HAG 逐点一致，源 LAS 字段完好。树高、冠幅和胸径逐树对照通过绝对容差 `1e-6 m`。原分类地面生成的 CHM 与改造前逐像元一致，无 CSF 且缺少分类地面点时的 CHM 回退也生成了有效栅格。SegmentAnyTree 和 TreeLearn 比对了本机暂存数据的 SHA-256 和逆索引。[c03 改造前后对照](../experiments/.demo_data/phase2_samples/preprocessing_reuse_compare.json)
