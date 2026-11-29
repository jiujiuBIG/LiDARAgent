# LiDARAgent 本轮实测与验收规则（冻结版）

> 制定日期：2026-11-28  
> 候选版本：`HEAD` = `d522330`（分支 `feat/tree-segmentation`）  
> 配套规范：[DEVELOPMENT_STANDARDS.md](./DEVELOPMENT_STANDARDS.md)、[REMOTE_CONNECTION.md](./REMOTE_CONNECTION.md)

---

## 1. 执行顺序与四层门禁（Fail-Fast）

执行严格遵循 **本地预检 → L1 离线测试 → L2 真实 MCP 直调与逐树漏斗 → L3 启动 vLLM 后做 Web 全链路实测**。前一层未通过门禁时，不得进入下一层。

### 1.1 资源调度与收尾纪律
- **vLLM 延后至 L3 启动**：L1、L2 阶段不启动 `pku-gpu` 的 4 卡 vLLM 服务，避免排障期间占用 4 张 RTX 3090。
- **启动前重查远端**：L2 前仅核查 3070 Ti（`100.67.193.74`）推理依赖与空闲状态；L3 启动前重新核查 `pku-gpu`（`162.105.149.243`）GPU 空闲状态与端口。
- **强制收尾**：验收结束或提前中止后，按 [REMOTE_CONNECTION.md](./REMOTE_CONNECTION.md) 终止本次启动的 `cjn` 用户 vLLM 进程组与本机端口转发，并核验远端 `8000` 端口关闭及 4 张 3090 显存完全释放。

### 1.2 四层门禁定义

| 层级 | 测试范围 | 门禁要求 |
| :--- | :--- | :--- |
| **本地预检** | 记录候选提交号、工作区状态、导出脱敏后的 `mcp_llm_web/.env` 实际生效配置；检查测试样地文件完整；核查 3070 Ti 推理依赖 | 配置快照已留痕，样地与依赖就绪 |
| **L1 离线单测与契约** | 运行 `mcp_llm_web/backend/tests` 全量 `pytest` 回归，核验上下游接口契约、参数校验、复用逻辑与路由单测 | **100% 通过**（零失败） |
| **L2 真实 MCP 直调与逐树漏斗** | 1. 先在 3070 Ti 跑一个小样地确认真实推理、回传与下游可读；<br>2. 通过真实 MCP 客户端调用 `auto_segment_trees`、`segment_trees_segmentanytree`、`segment_trees_treelearn`、`segment_trees_pycrown`、`segment_trees_watershed`，并将本次导出的实例 LAS 真实接入树高/冠幅/胸径工具；<br>3. 结合 `run_e2e_funnel_acceptance.py` 完成逐树漏斗评分与基线对照；<br>4. 解压含 `tree_summary.csv` 的下载 zip，核对树号与实例点云一致；<br>5. 纯 CHM 模式按栅格/树顶/树冠矢量及编号对应关系验收 | 硬契约零违背，且满足第 3 节逐样地业务通过线 |
| **L3 Web + `forestmind` 全链路** | 1. 核查 `pku-gpu` 空闲并拉起 4 卡 vLLM + 本机隧道；<br>2. 从 Web 后端实际配置地址核对模型 ID；<br>3. 按第 4 节固定用例执行路由、参数透传、超大点云确认、多轮 `result_message_id` 续算、下载打开与异常容错测试 | 所有必验用例断言通过，无静默失败与幻觉编造 |

---

## 2. 候选版本、冻结对照与配置留痕

- **候选版本**：`d522330`（含工作区当前生效的 `.env` 配置）。
- **冻结对照基线**：
  - **算法与漏斗基线**：`8d6d498`（用于评估 `bc2f357` + `d522330` 在 2D→3D 拆冠、树干归属、稀疏 ALS 冠幅与全链路漏斗上的综合变化）。
  - **Web 路由 / 透传 / 复用基线**：`bc2f357`（用于隔离核验 `d522330` 在 Web 透传、`tree_summary.csv` 保留与 deep/auto 路由接线上的改动）。
  - **`recover_occluded_crowns` 开关对照**：在候选版本 `d522330` 内，使用同一样地、其余参数一致，仅切换 `true` / `false` 做配对验证。
- **控制变量与留痕**：同一组对照固定输入文件、真值表、模型权重与生效参数；运行记录必须保存脱敏后的实际生效配置（不含密钥/Token）。

---

## 3. L2 样地矩阵、契约校验与业务通过线

### 3.1 硬性产物契约（一票否决）
1. **LAS/LAZ 实例点云**：原始点数 100% 守恒、点序与 XYZ 坐标对齐、CRS 保留、原始标注 `treeID` 不被破坏；统一写入 `lidaragent_tree_id`（`int32`，`0` 为非树，`1..N` 连续）与 `lidaragent_hag`（`float64`，单位米）；`classification == 2`（地面点）或 `lidaragent_hag` 非有限值强制置 `0`。
2. **压缩包与汇总表**：应包含 `tree_summary.csv` 的下载 zip 必须实际解压并解析，核对树号集合与实例点云一致。
3. **纯 CHM 栅格模式**：核验输出栅格、树顶、树冠矢量的 CRS、像元对齐、无效区及树顶与树冠编号一一对应。

### 3.2 逐树漏斗统计口径
- **单树匹配判据**：点级 `IoU >= 0.50` 一对一匹配。
- **三条独立支路**：树高、冠幅、胸径分别报告。
  - **覆盖率 / 可测率分母**：全部参考真值树数。
  - **误差分母**：有对应真值且成功测量的树数（注明有效样本数 `n`）。
  - **流失明细**：逐树记录 `unmatched_instance`、`missing_height_above_ground`、`no_breast_height_points`、`insufficient_breast_height_points`、`fit_failed`，并单列工具调用失败与缺输出行。
- **真值边界声明**：
  - 仅在标注范围和背景定义已核验时报告 FP、Precision、F1；
  - 树高参考来自点云几何；冠幅在缺少按单木编号对应的独立现场实测真值时，现场精度明确列为「待验证」。

### 3.3 逐样地业务通过线

| 样地 / 场景 | 数据路径 | 判定方式 | 必保 / 主指标通过线 | 资源上限 |
| :--- | :--- | :--- | :--- | :--- |
| **`C03`（干净基线）** | `D:\code\testdata_chm_seg\c03_forinst_culs_p3\cloud.laz` | **逐样地必保** | 原先正确归属的胸高点 **0 新增丢失**；参考树匹配率、胸径可测率 **0 退化**；硬契约 100% 通过 | 3070 Ti 峰值显存 `< 7.5 GiB`，无 OOM/超时 |
| **`P13`、`P19`（遮挡/倾斜难例）** | `D:\code\testdata_chm_seg\batch\fi_nibio_p13\cloud.laz`、`fi_nibio_p19\cloud.laz` | **逐样地主指标** | 相对 `8d6d498` 基线：参考树匹配率与胸径可测率 **不低于基线**（单样地最多允许 1 棵边界波动，且两样地合计净不降）；胸径 MAE 恶化 `<= 0.5 cm` | 同上 |
| **`recover_occluded_crowns` 配对** | `C03` + `P13`/`P19`（显式 PyCrown / Watershed） | **同版 `true/false` 配对** | 开启后难例被遮挡下层冠可检出或胸径可测率不劣于关闭，且 `C03` 无新增误拆与胸高点丢失 | — |
| **`c06_pycrown_example`（低密度 ALS + 纯 CHM）** | `D:\code\testdata_chm_seg\c06_pycrown_example\` | **路由与契约必保** | 预检确认点云密度 `< 15 pts/m²` 时 `auto_segment_trees` 正确路由至 PyCrown；稀疏冠幅正常提取；纯 CHM 模式产物契约通过（无参考树表，精度记为待验证） | — |

---

## 4. L3 Web + `forestmind` 可断言用例规则

### 4.1 路由与参数透传用例
固定覆盖 5 类对话场景，分别断言 **Agent 选中工具** 与 **Auto 最终分派算法**：
1. **明确指定算法**（SegmentAnyTree / TreeLearn / PyCrown / Watershed）→ 命中对应显式工具；
2. **普通单木分割**（未指定算法）→ 命中 `auto_segment_trees`，高密点云分派 SAT、低密 ALS / CHM 分派 PyCrown；
3. **快速预览** → `auto_segment_trees(preference="fast")` → 分派 Watershed；
4. **高纯度偏好** → `auto_segment_trees(preference="high_purity")` → 分派 TreeLearn；
5. **概念问答**（如 CHM 与 DSM 区别）→ `tool_name = null`，零工具调用；
6. **参数透传**：`recover_occluded_crowns=false` 走显式 PyCrown 或 Watershed 入口，核对实际执行参数生效（注：当前 Auto 的 Web 参数解析不含该字段，已登记为已知边界）。

### 4.2 超大点云（`> 100M`）确认门禁（本轮采用方案 A）
本轮验收 **Auto 路由的对话确认行为**（先用受控用例验证逻辑，真实超大点云资源压力单列）：
1. 未确认时返回 `needs_confirmation` 且 **零推理分派**；
2. 用户在同一会话针对同一输入明确确认 `0.05 m` 体素去重后，触发带 `voxel_dedup_m=0.05` 的三维分割；
3. 用户拒绝或更换输入文件后，**不得沿用**先前确认。
4. **已知边界登记**：当前 `allow_large_cloud` 确认由路由提示词约束、且 `> 100M` 拦截仅在 Auto 路由内；“跨入口统一拦截”与“后端状态机强制确认”登记为本轮已知边界及后续改进项，不作为本轮阻断项。

### 4.3 多轮复用、下载与诚实回复
1. 从真实 Web 界面选中分割成果，分别续算 **树高、冠幅、胸径**；
2. 断言请求带入同一会话的 `result_message_id`，后端实际读取该成果的实例 LAS，而非重新分割或读错文件；
3. 验证下载产物（zip / CSV / LAS / TIF）可正常下载与打开；
4. 失败、待确认或未调用工具的回复，均不得声称任务已完成或编造数值。

---

## 5. 交付汇报与准出判定

测试完成后必须按 [DEVELOPMENT_STANDARDS.md](./DEVELOPMENT_STANDARDS.md) 输出：
1. **三栏真相**：① 已验证通过项（含命令、样地、漏斗数据与文件链接）；② 失败与流失明细（逐类数量、代表性树号与根因）；③ 未验证范围与数据缺口。
2. **本轮结论与提交评估**：逐项对照通过线给出明确结论——「具备提交条件」/「有条件可提交（附明确交付范围与前提）」/「暂不具备提交条件，需继续改进」。
3. **硬性准出规则**：硬契约失败或必验项缺证据时，对应默认路由不得验收通过；“有条件可提交”必须写明保留原默认、仅交付已验证显式能力的具体边界。
