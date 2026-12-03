---
name: forest-workflow
description: 当用户需要选择单木分割方法，提取树高、冠幅或胸径，执行枝叶分类或建立树木三维结构模型时使用。
---

# 点云单木分析

## 选择数据与方法

- 选用当前会话中的 LAS/LAZ 或明确选择的上次成果。用户尚未选择数据，或用途只是询问概念时，先说明所需输入。
- 稀疏 ALS 且已有可靠冠层高度模型（CHM）时，可选 PyCrown 或分水岭。较高密度的 ULS、TLS 或移动扫描可按树干可见性和点云覆盖选择目录中可用的三维分割方法。只是预览或缺少 GPU 执行环境时，可明确指定分水岭或 PyCrown。枝叶分类和 QSM 要求能区分单木并保留细枝结构的米制点云，优先使用覆盖充分的 TLS。
- 保留源坐标、CRS、`Classification` 和已有字段。实例编号使用 `lidaragent_tree_id`，离地高度使用 `lidaragent_hag`。优先复用有效 HAG 或已标注地面点。PyCrown 和分水岭可以复用已配准的 CHM，要求栅格与点云采用同一 CRS 并覆盖样地。处理单木局部坐标时，只有用户或已知数据说明确认单位为米，才传 `coordinate_unit=m`。

## 按任务执行

- 用户同时要求样地分割和逐树测量或结构模型时，调用 `analyze_forest`。用 `metrics` 指定 `height`、`crown`、`dbh` 中所需指标。只要求枝叶分类时传 `structure=leaf_wood`。要求建模时传 `structure=qsm` 和指定的正 `tree_ids`，由后端先做 LeWoS，再对木质点做 QSM。没有树号时，可先给出分割结果，供用户选树。只有用户提出逐树参数时，才在结构分析请求中加 `metrics`。
- 指定分割方法时传 `segmentation_tool`。对于 PyCrown 或分水岭，按用户要求传 `chm_resolution_m`、`min_distance_m` 等米制参数。枝叶分类按需传 `ft_threshold`，默认 0.125。通用参数以选定工具的输入约定为准。
- 对已选单木或已有树号的点云，可直接调用 `classify_leaf_wood_lewos`。如果还要求建模，随后调用 `build_tree_qsm`，使用同一请求的分类结果，或在下一次请求选中枝叶 LAS 续算。`lidaragent_wood_leaf` 的 0 表示未分类、地面或无效点，1 为木质，2 为叶片。QSM 使用标签 1。只有已确认输入为纯木质的单木才传 `wood_only=true` 直接调用 `build_tree_qsm`。实例 LAS 建模需要显式树号。
- LeWoS 入口最多 100 万点、32 棵树，每棵至少 100 个有效非地面点。样地工作流超过点数上限时先按指定树号裁剪，再调用分类。QSM 至少需要 1 万个去重木质点，并检查下部树干覆盖、点间距和几何有效性。树冠误分类可能影响材积，枝叶分离明显失效时先核查分类结果。

## 分块、失败与下载

- 分块使用一份独立 LAS/LAZ 源点云。后端在用户明确要求或达到分块条件时切块，默认自动分块点数阈值为 800 万。超过 1 亿点且后端提示时，在同一会话回复「确认分块」。分块失败且后端提供重试入口时，回复「重试分块」，沿用原文件、算法参数和已完成分块。
- 分割成功后才使用实例 LAS 续算。若 CRS、单位、树号或点数不满足要求，说明工具返回的原因并请用户补充对应信息。某一步未完成时，逐项报告可用结果和失败原因。
- 样地工作流成果包可含实例 LAS、逐树 CSV、`leaf_wood.zip` 和 `qsm_results.zip`，实际内容以已完成步骤为准。LeWoS 成果含 `leaf_wood.las` 和 `leaf_wood_summary.csv`。QSM 成果含圆柱与汇总 CSV、`run.json` 和模型网格。胸径缺失或覆盖不足时按工具状态报告。
- 点云属性检查可单独调用 `inspect_point_cloud`。其余单工具操作沿用 `route_existing_tool`，普通对话直接回答。
