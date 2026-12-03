# LiDARAgent LeWoS 与 QSM 选型记录

## LeWoS

优先验证作者的 Python 实现 `LeWoS-py` 0.1.0，固定提交 `62adda953123ba34269f3407d87c2a9c2b74b701`，上游代码为 MIT 许可。其运行依赖为 NumPy、SciPy、Open3D、PyMaxflow 和 joblib。Open3D 0.20.0 与 PyMaxflow 1.3.2 有 Windows x64 CPython 3.13 轮子。PyMaxflow 的依赖许可单独核对，交付前按实际分发方式处理。[固定版本源码与许可证](https://github.com/dwang520/LeWoS-py/tree/62adda953123ba34269f3407d87c2a9c2b74b701) · [Open3D 0.20.0](https://pypi.org/project/open3d/0.20.0/#files) · [PyMaxflow 1.3.2](https://pypi.org/project/PyMaxflow/1.3.2/)

上游输入为有限的 `N×3` XYZ 米制坐标，Z 为竖直方向，建议使用高密度、已提取的单木。整场点云先做单木分割。已有实例 LAS 按树号筛选，保留原始坐标和字段。局部 TLS 可以没有 EPSG，坐标单位须由数据说明或显式参数确认。上游输出 `1` 为木质、`0` 为叶片，接入 LiDARAgent 时映射为 `1` 和 `2`，保留 LiDARAgent 的 `0` 给未分类、地面和无效点。上游文档没有给出适用于所有样本的最小点数，其 `10` 点近邻和递归分组条件属于实现参数。[上游核心实现](https://github.com/dwang520/LeWoS-py/blob/62adda953123ba34269f3407d87c2a9c2b74b701/lewos/core.py)

在 Windows x64、Python 3.13.9 的独立试验 venv 中，固定提交已构建成 0.1.0 wheel、安装并导入 `lewos.core`。本轮样本结果使用 NumPy 2.5.4、SciPy 1.18.1、Open3D 0.20.0、PyMaxflow 1.3.2、joblib 1.6.0，`paral=0`、OpenMP 线程数为 4。原 `.venv-lidar` 用于现有后端回归。上游 `sample_tree4.xyz` 的 22,868 点全部获得标签，其中木质 8,533 点、叶片 14,335 点。独立验证脚本和参数记录位于 `experiments/.demo_data/phase2_lewos/`。[上游样本试跑](../experiments/.demo_data/phase2_lewos/upstream_smoke.json)

### 真实样本试跑

M0 冻结的香樟样本共 644,736 点，保留为压力回归。默认阈值 0.125 两次输出均为 197,915 个预测木质点与 446,821 个预测叶片点。人工标签对照显示，低于树高 30% 区域的木质召回率为 98.06%，整棵树的木质精确率为 22.21%、召回率为 56.31%，树高 50% 以上的木质精确率为 7.58%。阈值 0.15 把全树木质召回率提升至 66.24%，精确率为 21.85%。两组结果的预测木质点交集精确率也只有 24.27%。这棵香樟提供了明确的树冠误分类反例，相关预测木质点缺少用作 QSM 联动输入的质量依据。[默认阈值](../experiments/.demo_data/phase2_lewos/camphor_system_smoke.json) · [阈值 0.15](../experiments/.demo_data/phase2_lewos/camphor_threshold_015.json)

补测更严格的阈值 0.075，木质精确率为 27.44%，召回率降至 37.64%，仍存在大量叶片被判为木质。[阈值 0.075](../experiments/.demo_data/phase2_lewos/camphor_threshold_0075.json)

另取同一发布数据集中独立的 `1_avec_feuilles` TLS 单木做补充诊断。其两份人工标注源 PCD 均与发布 MD5 一致，用与 M0 一样的点序打乱方式重组为 148,560 点 LAS，人工标签单独保留。默认阈值的木质精确率为 91.18%、召回率为 79.22%，叶片精确率为 94.86%、召回率为 98.04%。结果表明该实现的表现依赖样本，应把有人工标签的高质量样本用于联动验证，同时保留香樟对照及其限制。[补充样本试跑](../experiments/.demo_data/phase2_lewos/tropical_alternative_smoke.json) · [数据发布](https://zenodo.org/records/6831378)

香樟与补充单木的默认参数各重复运行一次，分类数组逐字节一致。参数、样本和标签文件 SHA-256、耗时、进程工作集峰值与分高度带的误分类数集中记录在试跑报告。[LeWoS 试跑报告](../experiments/.demo_data/phase2_samples/lewos_smoke_report.json)

## QSM

选用 `PyTLidar` 1.1.2 的无图形界面方式，作为 M2 的 TreeQSM 后端。该版本采用 GPL-3.0-only，声明 Python `>=3.8,<3.13`，GUI 和 Open3D 为可选依赖，计算主要使用 NumPy、SciPy、Numba 与 llvmlite。固定发布 wheel 的 SHA-256 为 `c0c77aabf6907e981abb8513bd576ba5d45f4cdfef96802412f081d22f5d3f92`。接入应使用上游支持的独立解释器，经文件交换和进程边界返回模型，发布时按实际分发方式处理依赖许可证。[PyTLidar 1.1.2](https://pypi.org/project/PyTLidar/1.1.2/) · [源码](https://github.com/Landscape-CV/PyTLidar)

本机 Windows Python 3.13.9 兼容性实验显式覆盖了发布包的 Python 版本上限。用 M0 的 89,445 点纯木质 AcePse T049 运行成功，得到 722 个圆柱和一棵无环连通的父子树。圆柱复算总材积约 0.01721 m³，上游 QSM 胸径约 0.0373 m，最大分枝级数为 3。首次运行含冷编译约 10 分 29 秒。已读取并校验原生圆柱表和结果归档，报告另外标注了 3.13 环境的版本覆盖。[最小模型验证](../experiments/.demo_data/phase2_qsm/acepse_t049_313/smoke.json)

备选 `pyQSM` 0.1.0 alpha 采用 MPL-2.0，相关依赖有 Windows CPython 3.13 wheel。实测发布包和依赖可安装，但建模入口导入时因包内绝对导入触发 `ModuleNotFoundError: geometry`，公开命令入口也指向该模块未提供的 `main`。当前优先验证 PyTLidar 的圆柱拓扑、单位换算与结构表。[pyQSM 0.1.0](https://pypi.org/project/pyqsm/0.1.0/) · [固定源码快照](https://github.com/wischmcj/pyQSM/tree/243eb15f228ba5cbb97b9fca957b37867196cb88)

QSM 入口需要米制单木木质 XYZ、可用的下部树干点、枝条覆盖和有限非退化坐标。输入门禁根据点数、采样间距、低处及胸高覆盖与模型返回几何判定，当前样本的点间距中位数为 3.134 mm，第 90 百分位为 6.050 mm。工具必须区分人工提取或已知木质点的直通路径与 LeWoS 联动路径。圆柱父节点、分枝级数、轴线、半径和长度可从上游结构导出，完整树体网格需要从有效圆柱生成。报告中的试验阈值须由 M2 真实样本继续验证。[原始 TreeQSM 方法](https://doi.org/10.3390/rs5020491) · [选型与复现细节](../experiments/.demo_data/phase2_qsm/README.md)

## 工具接入与复测

`LIDARAGENT_LEWOS_PYTHON` 指向已安装固定版本 LeWoS-py 的解释器，`LIDARAGENT_QSM_PYTHON` 指向已安装 PyTLidar 1.1.2 的解释器。QSM 的真实样本复测使用 Python 3.10.20。设置环境变量后启动后端，两个 MCP 工具即可使用独立的算法环境。对无 CRS 的米制局部坐标明确传入 `coordinate_unit=m`。纯木质直通要明确输入已确认纯木质，含 `lidaragent_wood_leaf` 的结果按木质标签筛点。实例 LAS 的 QSM 输入要指定正树号。[LeWoS 固定版本](https://github.com/dwang520/LeWoS-py/tree/62adda953123ba34269f3407d87c2a9c2b74b701) · [QSM 独立环境复现](../experiments/.demo_data/phase2_qsm/README.md)

更新导出字段后重新运行两条 QSM 路径。T049 纯木质直通生成 742 个圆柱，模型总材积 0.01698 m³。补充 TLS 单木从 148,560 点中筛出 26,287 个 LeWoS 木质点，生成 266 个圆柱，模型总材积 0.97754 m³。两份归档均验证了圆柱 CSV、汇总表、PLY 和 ZIP 完整性。材积为模型估计值。[QSM 真实样本复测](../experiments/.demo_data/phase2_samples/qsm_smoke_report.json)

离线 Web 测试使用实际 LeWoS 与 QSM 成果包和替身对话模型。三个下载请求均返回 HTTP 200，下载字节与落盘归档一致。选中上一条 LeWoS 成果后，接口把旁路分类 LAS 交给后续 QSM 请求。已逐点核对该 LAS 的坐标、标签与真实联动试跑输入相同。[下载校验报告](../experiments/.demo_data/phase2_lewos/integration/web_download_acceptance.json)
