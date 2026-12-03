import asyncio
import json
import os
import re
from contextlib import AsyncExitStack
from pathlib import Path
from sys import executable, float_info
from typing import Optional, Dict, Any, List
from uuid import uuid4
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from app.core.config import settings

NORMALS_TOOL = "estimate_point_cloud_normals"
NORMALIZE_TOOL = "normalize_point_cloud"
WATERSHED_TOOL = "segment_trees_watershed"
PYCROWN_TOOL = "segment_trees_pycrown"
SEGMENTANYTREE_TOOL = "segment_trees_segmentanytree"
TREELEARN_TOOL = "segment_trees_treelearn"
AUTO_SEGMENTATION_TOOL = "auto_segment_trees"
DEEP_SEGMENTATION_TOOLS = frozenset({SEGMENTANYTREE_TOOL, TREELEARN_TOOL})
SEGMENTATION_TOOLS = DEEP_SEGMENTATION_TOOLS | {WATERSHED_TOOL, PYCROWN_TOOL, AUTO_SEGMENTATION_TOOL}
FOREST_PARAMETER_TOOLS = frozenset(
    {"extract_tree_height", "extract_tree_crown", "extract_forest_dbh"}
)
FOREST_STRUCTURE_TOOLS = frozenset({
    "extract_gap_fraction",
    "extract_top_rugosity",
    "extract_rumple_index",
    "extract_gini_coeff",
    "extract_lai",
    "extract_fhd",
    "compute_3d_fill_index",
})
PREPROCESSING_TOOLS = frozenset({
    "normalize_point_cloud",
    "extract_ground_points",
    "statistical_filter",
    "radius_filter",
    "clip_by_bounds",
    "convert_point_cloud_format",
    "voxel_downsample",
})
RASTER_PRODUCT_TOOLS = frozenset({"generate_dsm", "generate_dtm", "generate_chm"})
ATTRIBUTE_EXTRACTION_TOOL = "extract_point_cloud_by_attribute"
LEWOS_TOOL = "classify_leaf_wood_lewos"
QSM_TOOL = "build_tree_qsm"
SINGLE_TREE_TOOLS = frozenset({LEWOS_TOOL, QSM_TOOL})
POINT_CLOUD_TOOL_OUTPUTS = {
    "inspect_point_cloud": (".json",),
    "grid_point_cloud_statistics": (".tif",),
    ATTRIBUTE_EXTRACTION_TOOL: (".las", ".laz"),
    LEWOS_TOOL: (".zip",),
    QSM_TOOL: (".zip",),
}
POINT_CLOUD_TOOLS = frozenset(POINT_CLOUD_TOOL_OUTPUTS)

# TOOL_TRIGGERS = {
#     "read_point_cloud": ["读取点云", "加载点云", "打开点云", "read point cloud", "load point cloud", "open point cloud"],
#     "normalize_point_cloud": ["归一化", "归一", "normalization"],
#     "extract_ground_points": ["地面点", "ground", "地面点滤波"],
#     "statistical_filter": ["统计滤波", "statistical filter"],
#     "radius_filter": ["半径滤波", "半径过滤"],
#     "clip_by_bounds": ["裁剪", "clip"],
#     "convert_point_cloud_format": ["转换", "convert", "格式转换"],
#     "voxel_downsample": ["下采样", "降采样", "downsample"],
#     "generate_dsm": ["DSM", "数字表面模型"],
#     "generate_dtm": ["DTM", "数字地形模型"],
#     "generate_chm": ["CHM", "冠层高度模型"],
#     "extract_forest_dbh": ["胸径", "DBH", "树干直径", "提取胸径", "继续提取胸径"],
#     "extract_tree_height": ["树高", "提取树高", "继续提取树高", "继续提取高度"],
#     "extract_tree_crown": ["冠幅","树冠","提取树冠","继续提取冠幅","继续提取树冠",],
#     "extract_gap_fraction": ["冠层间隙分数", "GapFraction", "gap fraction", "继续提取冠层间隙分数","冠层孔隙率",'冠层孔隙度'],
#     "extract_top_rugosity": ["表面粗糙度","TopRugosity","粗糙度","冠层粗糙度","继续提取粗糙度","冠层表面粗糙度","冠层表面粗糙度"],
#     "extract_rumple_index": ["凹凸指数", "RumpleIndex", "rumple", "继续提取凹凸指数","冠层褶皱度"],
#     "extract_gini_coeff": ["Gini系数", "GiniCoefficient", "gini", "继续提取Gini系数","冠层高度Gini系数","Gini指数"],
#     # "extract_individual_trees": ["单木分割", "树木分割", "individual tree", "树分割"],
#     # "compute_3d_fill_index": ["填充指数", "Filling", "填充", "继续提取填充指数",'空间填充','空间填充度','空间填充指数'],
#     "extract_lai": ["叶面积指数", "LAI", "叶面积", "继续提取叶面积"],
#     "extract_top_rugosity": [
#         "表面粗糙度",
#         "TopRugosity",
#         "粗糙度",
#         "冠层粗糙度",
#         "继续提取粗糙度",
#         "冠层表面粗糙度",
#     ],
#     "extract_rumple_index": ["凹凸指数", "RumpleIndex", "rumple", "继续提取凹凸指数","冠层表面褶皱度","冠层褶皱度"],
#     "extract_fhd": ["FHD", "叶面积高度分布", "叶层高度多样性", "继续提取FHD"],
#     "compute_3d_fill_index": ["填充指数", "Filling", "填充", "继续提取填充指数",'空间填充','空间填充度','空间填充指数'],
# }


class MCPService:
    def __init__(self):
        self.sessions: List[ClientSession] = []
        self.exit_stack = AsyncExitStack()
        self._server_tasks: List[tuple[asyncio.Event, asyncio.Task]] = []
        self.all_tools: Dict[str, Dict[str, Any]] = {}

    async def connect_to_server(self, server_script_path: str):
        is_python = server_script_path.endswith(".py")
        if not is_python:
            raise ValueError("服务器脚本必须是 Python (.py) 文件")

        server_params = StdioServerParameters(
            command=executable,
            args=[server_script_path],
            env={
                **{key: value for key, value in os.environ.items()
                   if key.upper() not in {"LLM_API_KEY", "DEEPSEEK_API_KEY"}},
                "PYTHONPATH": os.pathsep.join(
                    filter(None, (str(settings.BASE_DIR), os.environ.get("PYTHONPATH")))
                ),
            },
        )

        ready = asyncio.Event()
        stop = asyncio.Event()
        holder: Dict[str, Any] = {}

        async def _server_runner():
            try:
                async with stdio_client(server_params) as (stdio, write):
                    async with ClientSession(stdio, write) as session:
                        await session.initialize()
                        response = await session.list_tools()
                        holder["session"] = session
                        holder["tools"] = response.tools
                        ready.set()
                        await stop.wait()
            except BaseException as exc:
                holder["error"] = exc
                ready.set()

        task = asyncio.create_task(_server_runner())
        await ready.wait()
        if "error" in holder:
            stop.set()
            await asyncio.gather(task, return_exceptions=True)
            raise holder["error"]

        session = holder["session"]
        self._server_tasks.append((stop, task))
        for tool in holder["tools"]:
            self.all_tools[tool.name] = {
                "session": session,
                "description": tool.description,
                "inputSchema": tool.inputSchema,
            }
            print(f"✅ 已加载工具: {tool.name}")

        self.sessions.append(session)

    async def connect_all_tools(self, max_concurrency: int = 4):
        scripts = (
            "ForestParams/1.TreeHight.py", "ForestParams/2.TreeCrown.py", "ForestParams/3.DHB.py",
            "ForestParams/4.GapFraction.py", "ForestParams/5.TopRugosity.py",
            "ForestParams/6.RumpleIndex.py", "ForestParams/7.GiniCoeff.py", "ForestParams/8.LAI.py",
            "ForestParams/9.FHD.py", "ForestParams/10.Filling.py",
            "Preprocessing/normalization.py", "Preprocessing/ground.py",
            "Preprocessing/filter.py", "Preprocessing/clip.py", "Preprocessing/convert.py",
            "Preprocessing/point_cloud_tools.py",
            "Preprocessing/downsample.py", "Product/dsm.py", "Product/dtm.py", "Product/chm.py",
            "Preprocessing/estimate_normals.py", "Segmentation/watershed_segmentation.py",
            "Segmentation/pycrown_segmentation.py", "Segmentation/segmentanytree_segmentation.py",
            "Segmentation/treelearn_segmentation.py", "Segmentation/auto_segmentation.py",
            "Segmentation/lewos_classification.py", "Segmentation/qsm_modeling.py",
        )
        sem = asyncio.Semaphore(max(1, int(max_concurrency)))

        async def _mount_one(script: str):
            async with sem:
                try:
                    await self.connect_to_server(str(settings.MCP_TOOLS_DIR / script))
                except Exception as exc:
                    print(f"⚠️ MCP 工具未加载 {script}: {exc}")

        await asyncio.gather(*(_mount_one(script) for script in scripts))
        print(f"📦 共加载 {len(self.all_tools)} 个工具")

    def detect_tool_call(self, text: str) -> Optional[Dict[str, Any]]:
        text_lower = text.lower()
        for tool_name, triggers in TOOL_TRIGGERS.items():
            for trigger in triggers:
                if trigger.lower() in text_lower:
                    return {"tool_name": tool_name, "trigger": trigger}
        return None

    def get_tool_catalog(self) -> List[Dict[str, Any]]:
        """Return MCP tool metadata for LLM-based tool selection."""
        tools = []
        for name, info in self.all_tools.items():
            tools.append(
                {
                    "name": name,
                    "description": info.get("description") or "",
                    "inputSchema": info.get("inputSchema") or {},
                }
            )
        return tools

    async def call_tool(
        self,
        tool_name: str,
        query: str,
        file_context: list = None,
        arguments: Optional[Dict[str, Any]] = None,
        *,
        large_cloud_confirmed: bool = False,
        force_tiling: bool = False,
        skip_tiled_archive: bool = False,
    ) -> dict:
        print()
        if tool_name not in self.all_tools:
            return {
                "status": "error",
                "output_path": None,
                "message": f"未知工具: {tool_name}",
                "data": None,
            }

        tool_info = self.all_tools[tool_name]
        input_schema = tool_info.get("inputSchema", {})

        try:
            if tool_name == NORMALS_TOOL:
                args = self.parse_normal_args(file_context, arguments)
            elif tool_name == WATERSHED_TOOL:
                args = self.parse_watershed_args(file_context, arguments)
            elif tool_name == PYCROWN_TOOL:
                args = self.parse_pycrown_args(file_context, arguments)
            elif tool_name == SEGMENTANYTREE_TOOL:
                args = self.parse_segmentanytree_args(file_context, arguments)
            elif tool_name == TREELEARN_TOOL:
                args = self.parse_treelearn_args(file_context, arguments)
            elif tool_name == AUTO_SEGMENTATION_TOOL:
                args = self.parse_auto_segmentation_args(file_context, arguments)
            elif tool_name in RASTER_PRODUCT_TOOLS:
                args = self.parse_raster_product_args(tool_name, file_context, arguments)
            elif tool_name == NORMALIZE_TOOL:
                args = self.parse_normalize_args(query, input_schema, file_context, arguments)
            elif tool_name in POINT_CLOUD_TOOLS:
                args = self.parse_point_cloud_tool_args(file_context, arguments, input_schema)
            else:
                args = self.parse_tool_args(tool_name, query, input_schema, file_context)

            if tool_name in SEGMENTATION_TOOLS:
                from app.services.tiled_workflow import maybe_run_tiled

                tiled = await maybe_run_tiled(
                    self, tool_name, query, args, confirmed=large_cloud_confirmed,
                    force_tiling=force_tiling, skip_archive=skip_tiled_archive,
                )
                if tiled is not None:
                    return tiled
                gate_response = self._enforce_large_cloud_gate(
                    tool_name, args, large_cloud_confirmed=large_cloud_confirmed
                )
                if gate_response is not None:
                    return gate_response
        except ValueError as exc:
            return {"status": "error", "output_path": None, "message": str(exc), "data": None}

        return await self._invoke_registered_tool(tool_name, args)

    async def _invoke_registered_tool(self, tool_name, args):
        try:
            session = self.all_tools[tool_name]["session"]
            result = await session.call_tool(tool_name, args)
            raw_result = result.content[0].text if result.content else "{}"

            if getattr(result, "isError", False):
                raise ValueError(raw_result)

            if tool_name in POINT_CLOUD_TOOLS or tool_name in (
                NORMALS_TOOL,
                WATERSHED_TOOL,
                PYCROWN_TOOL,
                SEGMENTANYTREE_TOOL,
                TREELEARN_TOOL,
                AUTO_SEGMENTATION_TOOL,
            ):
                parsed = json.loads(raw_result)
                allowed_statuses = (
                    ("success", "error", "needs_confirmation")
                    if tool_name == AUTO_SEGMENTATION_TOOL
                    else ("success", "error")
                )
                if not isinstance(parsed, dict) or parsed.get("status") not in allowed_statuses:
                    raise ValueError("工具返回了无法解析的结果。")
                return parsed

            try:
                parsed = json.loads(raw_result)
            except json.JSONDecodeError:
                parsed = raw_result
            if isinstance(parsed, dict):
                return parsed
            return {
                "status": "success",
                "output_path": None,
                "message": parsed if isinstance(parsed, str) else raw_result,
                "data": None,
            }
        except Exception as e:
            return {
                "status": "error",
                "output_path": None,
                "message": f"工具调用失败: {str(e)}",
                "data": None,
            }

    def extract_output_path(self, result: dict) -> Optional[str]:
        return result.get("output_path") if isinstance(result, dict) else None

    def extract_message(self, result: dict) -> str:
        if isinstance(result, dict):
            return result.get("message", "") or ""
        return str(result) if result else ""

    def parse_normal_args(self, file_context: Optional[list], arguments: Optional[dict]) -> dict:
        if len(file_context or []) != 1:
            raise ValueError("请为法向量估计选择一份 LAS 或 LAZ 文件。")
        file_path = file_context[0].get("file_path") or ""
        if Path(file_path).suffix.lower() not in (".las", ".laz") or not os.path.isfile(file_path):
            raise ValueError("选中的 LAS 或 LAZ 文件不可用，请重新上传或选择。")

        arguments = arguments if isinstance(arguments, dict) else {}
        radius = arguments.get("radius")
        if radius is None:
            raise ValueError(
                "请确认搜索半径，使用点云 XYZ 的坐标单位。"
                "如果坐标单位是米，可以从 0.25 米试起。"
                "邻居上限可参考混合点云 32、平整地面 128、移动扫描树干 64、细枝与树冠试跑 16。"
                "请回复所选半径和邻居数，例如「确认坐标单位是米，用 0.25 米半径、"
                "最多 32 个邻居计算法向量」。所选参数用于整份点云。"
            )
        if type(radius) not in (int, float) or not 0 < radius <= float_info.max:
            raise ValueError("请提供大于 0 的搜索半径，并使用点云坐标的单位。")
        max_nn = arguments.get("max_nn", 32)
        if type(max_nn) is not int or max_nn < 12:
            raise ValueError("最大邻居数必须是不小于 12 的整数。")
        orientation = arguments.get("orientation", "none")
        if orientation not in ("none", "up", "stem_outward"):
            raise ValueError("请选择基础法向量、朝上（+Z）或树干朝外。")
        tool_arguments = {
            "file_path": file_path,
            "radius": radius,
            "max_nn": max_nn,
            "orientation": orientation,
            "output_path": str(settings.RESULTS_DIR / uuid4().hex),
        }
        tile_size = arguments.get("tile_size")
        if tile_size is not None:
            if type(tile_size) not in (int, float) or not 0 < tile_size <= float_info.max:
                raise ValueError("分块宽度 tile_size 必须为有限的正数，并使用点云坐标的单位。")
            tool_arguments["tile_size"] = float(tile_size)
        if orientation == "stem_outward":
            label_schema = arguments.get("label_schema")
            if label_schema not in ("forinstance", "nibio_mls"):
                raise ValueError("树干朝外需要标签约定。请说明使用 FORinstance 还是 NIBIO_MLS 的标签。")
            tool_arguments["label_schema"] = label_schema
        return tool_arguments

    def select_segmentation_inputs(self, file_context: Optional[list]) -> dict[str, str]:
        inputs = {}
        for file in file_context or []:
            path = Path(file.get("file_path") or "")
            suffix = path.suffix.lower()
            if suffix not in (".las", ".laz", ".tif", ".tiff"):
                continue
            filename = Path(file.get("filename") or path.name)
            if not path.is_file():
                raise ValueError(f"所选文件不可用：{filename.name}")
            if suffix in (".las", ".laz"):
                role = "point_cloud"
            else:
                roles = set(re.findall(r"(?<![a-z])(chm|dsm|dtm)(?![a-z])", filename.stem.lower()))
                if len(roles) != 1:
                    raise ValueError(f"无法确认 {filename.name} 的栅格角色。请在文件名中标明 CHM、DSM 或 DTM。")
                role = roles.pop()
            if role in inputs:
                label = "LAS/LAZ" if role == "point_cloud" else role.upper()
                raise ValueError(f"选中了多份 {label}，请为当前任务只保留一份。")
            inputs[role] = str(path)
        if not inputs or ("chm" not in inputs and ("dsm" in inputs or "dtm" in inputs)):
            raise ValueError("请选择带 CHM 标识的冠层高度 GeoTIFF，或只选择一份 LAS/LAZ 点云。")
        return inputs

    def parse_watershed_args(self, file_context: Optional[list], arguments: Optional[dict]) -> dict:
        inputs = self.select_segmentation_inputs(file_context)
        chm_file = inputs.get("chm")
        primary_file = chm_file or inputs["point_cloud"]
        point_cloud_path = inputs.get("point_cloud") if chm_file else None

        arguments = arguments if isinstance(arguments, dict) else {}
        sigma_m = arguments.get("sigma_m", 0.35)
        min_distance_m = arguments.get("min_distance_m", 0.75)
        min_canopy_height_m = arguments.get("min_canopy_height_m", 2.0)
        chm_resolution_m = arguments.get("chm_resolution_m", 0.5)
        use_pointcloud_supplement = arguments.get("use_pointcloud_supplement", True)

        if type(sigma_m) not in (int, float) or not 0 <= sigma_m <= float_info.max:
            raise ValueError("平滑半径 sigma_m 必须是不小于 0 的数字（米）。")
        if type(min_distance_m) not in (int, float) or not 0 < min_distance_m <= float_info.max:
            raise ValueError("最小树顶间距 min_distance_m 必须是大于 0 的数字（米）。")
        if type(min_canopy_height_m) not in (int, float) or not 0 <= min_canopy_height_m <= float_info.max:
            raise ValueError("最小冠层高度 min_canopy_height_m 必须是不小于 0 的数字（米）。")
        if type(chm_resolution_m) not in (int, float) or not 0 < chm_resolution_m <= float_info.max:
            raise ValueError("CHM 分辨率 chm_resolution_m 必须是大于 0 的数字（米）。")
        if not isinstance(use_pointcloud_supplement, bool):
            raise ValueError("use_pointcloud_supplement 必须为布尔值。")

        tool_arguments = {
            "file_path": primary_file,
            "sigma_m": float(sigma_m),
            "min_distance_m": float(min_distance_m),
            "min_canopy_height_m": float(min_canopy_height_m),
            "chm_resolution_m": float(chm_resolution_m),
            "use_pointcloud_supplement": use_pointcloud_supplement,
            "output_path": str(settings.RESULTS_DIR / uuid4().hex),
        }
        if "recover_occluded_crowns" in arguments:
            recover_occluded_crowns = arguments["recover_occluded_crowns"]
            if not isinstance(recover_occluded_crowns, bool):
                raise ValueError("recover_occluded_crowns 必须为布尔值。")
            tool_arguments["recover_occluded_crowns"] = recover_occluded_crowns
        if point_cloud_path:
            tool_arguments["point_cloud_path"] = point_cloud_path
        return tool_arguments

    def parse_pycrown_args(self, file_context: Optional[list], arguments: Optional[dict]) -> dict:
        inputs = self.select_segmentation_inputs(file_context)
        chm_file = inputs.get("chm")
        dsm_file = inputs.get("dsm")
        dtm_file = inputs.get("dtm")
        if dsm_file is not None and dtm_file is None:
            raise ValueError("为 PyCrown 提供 DSM 时，请同时选择同一网格的 DTM。")
        primary_file = chm_file or inputs["point_cloud"]
        point_cloud_path = inputs.get("point_cloud") if chm_file else None

        arguments = arguments if isinstance(arguments, dict) else {}
        sigma_m = arguments.get("sigma_m", 0.35)
        min_distance_m = arguments.get("min_distance_m", 0.75)
        min_height_m = arguments.get("min_height_m", 4.0)
        min_canopy_height_m = arguments.get("min_canopy_height_m", 2.0)
        crown_radius_m = arguments.get("crown_radius_m", 6.0)
        chm_resolution_m = arguments.get("chm_resolution_m", 0.5)
        use_pointcloud_supplement = arguments.get("use_pointcloud_supplement", True)
        export_las = arguments.get("export_las", True)

        if type(sigma_m) not in (int, float) or not 0 <= sigma_m <= float_info.max:
            raise ValueError("平滑半径 sigma_m 必须是不小于 0 的数字（米）。")
        if type(min_distance_m) not in (int, float) or not 0 < min_distance_m <= float_info.max:
            raise ValueError("最小树顶间距 min_distance_m 必须是大于 0 的数字（米）。")
        if type(min_height_m) not in (int, float) or not 0 <= min_height_m <= float_info.max:
            raise ValueError("最小树顶高度 min_height_m 必须是不小于 0 的数字（米）。")
        if type(min_canopy_height_m) not in (int, float) or not 0 <= min_canopy_height_m <= float_info.max:
            raise ValueError("最小冠层高度 min_canopy_height_m 必须是不小于 0 的数字（米）。")
        if min_height_m < min_canopy_height_m:
            raise ValueError("最小树顶高度 min_height_m 不能小于最小冠层高度 min_canopy_height_m。")
        if type(crown_radius_m) not in (int, float) or not 0 < crown_radius_m <= float_info.max:
            raise ValueError("最大树冠半径 crown_radius_m 必须是大于 0 的数字（米）。")
        if type(chm_resolution_m) not in (int, float) or not 0 < chm_resolution_m <= float_info.max:
            raise ValueError("CHM 分辨率 chm_resolution_m 必须是大于 0 的数字（米）。")
        if not isinstance(use_pointcloud_supplement, bool):
            raise ValueError("use_pointcloud_supplement 必须为布尔值。")
        if not isinstance(export_las, bool):
            raise ValueError("export_las 必须为布尔值。")

        tool_arguments = {
            "file_path": primary_file,
            "sigma_m": float(sigma_m),
            "min_distance_m": float(min_distance_m),
            "min_height_m": float(min_height_m),
            "min_canopy_height_m": float(min_canopy_height_m),
            "crown_radius_m": float(crown_radius_m),
            "chm_resolution_m": float(chm_resolution_m),
            "use_pointcloud_supplement": use_pointcloud_supplement,
            "export_las": export_las,
            "output_path": str(settings.RESULTS_DIR / uuid4().hex),
        }
        if "recover_occluded_crowns" in arguments:
            recover_occluded_crowns = arguments["recover_occluded_crowns"]
            if not isinstance(recover_occluded_crowns, bool):
                raise ValueError("recover_occluded_crowns 必须为布尔值。")
            tool_arguments["recover_occluded_crowns"] = recover_occluded_crowns
        if dsm_file:
            tool_arguments["dsm_path"] = dsm_file
        if dtm_file:
            tool_arguments["dtm_path"] = dtm_file
        if point_cloud_path:
            tool_arguments["point_cloud_path"] = point_cloud_path
        return tool_arguments

    def parse_segmentanytree_args(self, file_context: Optional[list], arguments: Optional[dict]) -> dict:
        if len(file_context or []) != 1:
            raise ValueError("请为 SegmentAnyTree 单木分割选择一份 LAS 或 LAZ 点云文件。")
        file_path = file_context[0].get("file_path") or ""
        if Path(file_path).suffix.lower() not in (".las", ".laz") or not os.path.isfile(file_path):
            raise ValueError("选中的 LAS 或 LAZ 文件不可用，请重新上传或选择。")

        arguments = arguments if isinstance(arguments, dict) else {}
        min_instance_points = arguments.get("min_instance_points", 0)
        voxel_dedup_m = arguments.get("voxel_dedup_m", 0.0)
        if type(min_instance_points) is not int or min_instance_points < 0:
            raise ValueError("min_instance_points 必须是不小于 0 的整数。")
        if type(voxel_dedup_m) not in (int, float) or not 0 <= voxel_dedup_m <= float_info.max:
            raise ValueError("voxel_dedup_m 必须是不小于 0 的有限数字（米）。")

        return {
            "file_path": file_path,
            "min_instance_points": int(min_instance_points),
            "voxel_dedup_m": float(voxel_dedup_m),
            "output_path": str(settings.RESULTS_DIR / uuid4().hex),
        }

    def parse_treelearn_args(self, file_context: Optional[list], arguments: Optional[dict]) -> dict:
        if len(file_context or []) != 1:
            raise ValueError("请为 TreeLearn 单木分割选择一份 LAS 或 LAZ 点云文件。")
        file_path = file_context[0].get("file_path") or ""
        if Path(file_path).suffix.lower() not in (".las", ".laz") or not os.path.isfile(file_path):
            raise ValueError("选中的 LAS 或 LAZ 点云文件不可用，请重新上传或选择。")

        arguments = arguments if isinstance(arguments, dict) else {}
        weight_variant = arguments.get("weight_variant", "default")
        tau_min = arguments.get("tau_min", 75)
        min_instance_points = arguments.get("min_instance_points", 0)
        voxel_dedup_m = arguments.get("voxel_dedup_m", 0.0)

        if weight_variant not in ("default", "small"):
            raise ValueError("weight_variant 必须为 'default' 或 'small'。")
        if type(tau_min) is not int or tau_min < 2:
            raise ValueError("tau_min 必须是不小于 2 的整数。")
        if type(min_instance_points) is not int or min_instance_points < 0:
            raise ValueError("min_instance_points 必须是不小于 0 的整数。")
        if type(voxel_dedup_m) not in (int, float) or not 0 <= voxel_dedup_m <= float_info.max:
            raise ValueError("voxel_dedup_m 必须是不小于 0 的有限数字（米）。")

        return {
            "file_path": file_path,
            "weight_variant": weight_variant,
            "tau_min": int(tau_min),
            "min_instance_points": int(min_instance_points),
            "voxel_dedup_m": float(voxel_dedup_m),
            "output_path": str(settings.RESULTS_DIR / uuid4().hex),
        }

    def _enforce_large_cloud_gate(
        self,
        tool_name: str,
        args: Dict[str, Any],
        *,
        large_cloud_confirmed: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Backend-enforced >100M point cloud confirmation gate across all segmentation tools."""
        cloud_path_str = args.get("point_cloud_path") or args.get("file_path")
        if not cloud_path_str or Path(cloud_path_str).suffix.lower() not in (".las", ".laz"):
            return None

        from tools.Segmentation.auto_segmentation import (
            LARGE_CLOUD_CONFIRM_POINTS,
            inspect_input_file,
        )

        resolved = Path(cloud_path_str).resolve()
        try:
            profile = inspect_input_file(resolved)
        except Exception:
            return None
        point_count = int(profile.get("point_count") or 0)
        if point_count <= LARGE_CLOUD_CONFIRM_POINTS:
            return None

        density = float(profile.get("bbox_density_pts_m2") or 0.0)
        if not large_cloud_confirmed:
            reason = (
                f"检测到超大规模点云（{point_count:,} 点，密度 {density:.1f} 点/m²），"
                "直接分割可能触及内存上限。"
                "请确认使用 0.05 m 体素去重进行三维分割，或先分块再提交。"
            )
            return {
                "status": "needs_confirmation",
                "output_path": None,
                "message": reason,
                "data": {
                    "profile": profile,
                    "routing": {
                        "action": "needs_confirmation",
                        "selected_tool": None,
                        "reason": reason,
                        "tool_kwargs": {"voxel_dedup_m": 0.05},
                    },
                    "pending_confirmation": {
                        "file_path": str(resolved),
                        "point_count": point_count,
                        "requested_tool": tool_name,
                    },
                },
            }

        if tool_name == AUTO_SEGMENTATION_TOOL:
            args["allow_large_cloud"] = True
            return None
        if tool_name in DEEP_SEGMENTATION_TOOLS:
            args["voxel_dedup_m"] = max(float(args.get("voxel_dedup_m") or 0.0), 0.05)
            return None
        raise ValueError(
            "此算法不支持超大点云体素去重。请先分块，或选择支持去重的三维算法（SegmentAnyTree / TreeLearn / Auto）。"
        )

    def parse_auto_segmentation_args(
        self, file_context: Optional[list], arguments: Optional[dict]
    ) -> dict:
        inputs = self.select_segmentation_inputs(file_context)
        primary_file = inputs.get("point_cloud") or inputs.get("chm")
        if not primary_file or not os.path.isfile(primary_file):
            raise ValueError("请为单木分割选择一份可用的 LAS/LAZ 点云或 CHM 栅格文件。")

        arguments = arguments if isinstance(arguments, dict) else {}
        preference = arguments.get("preference", "auto")
        include_small_trees = arguments.get("include_small_trees", False)
        allow_large_cloud = arguments.get("allow_large_cloud", False)
        recover_occluded_crowns = arguments.get("recover_occluded_crowns", True)

        valid_prefs = ("auto", "segmentanytree", "treelearn", "high_purity", "pycrown", "fast", "watershed")
        if not isinstance(preference, str) or preference.strip().lower() not in valid_prefs:
            raise ValueError(f"preference 必须为以下之一: {', '.join(valid_prefs)}。")
        if type(include_small_trees) is not bool:
            raise ValueError("include_small_trees 必须是布尔值。")
        if type(allow_large_cloud) is not bool:
            raise ValueError("allow_large_cloud 必须是布尔值。")
        if type(recover_occluded_crowns) is not bool:
            raise ValueError("recover_occluded_crowns 必须是布尔值。")

        return {
            "file_path": primary_file,
            "preference": preference.strip().lower(),
            "include_small_trees": include_small_trees,
            "allow_large_cloud": allow_large_cloud,
            "recover_occluded_crowns": recover_occluded_crowns,
            "output_path": str(settings.RESULTS_DIR / uuid4().hex),
        }

    def parse_raster_product_args(
        self, tool_name: str, file_context: Optional[list], arguments: Optional[dict]
    ) -> dict:
        if len(file_context or []) != 1:
            raise ValueError("请为栅格产品生成选择一份点云文件。")
        file_path = file_context[0].get("file_path") or ""
        if Path(file_path).suffix.lower() not in (".las", ".laz", ".ply", ".txt", ".bin") or not os.path.isfile(file_path):
            raise ValueError("选中的点云文件不可用，请重新上传或选择。")

        arguments = arguments if isinstance(arguments, dict) else {}
        tool_arguments: Dict[str, Any] = {
            "file_path": file_path,
            "output_path": str(settings.RESULTS_DIR / uuid4().hex),
        }
        resolution = arguments.get("resolution")
        if resolution is not None:
            if type(resolution) not in (int, float) or not 0 < resolution <= float_info.max:
                raise ValueError("网格分辨率 resolution 必须为有限的正数（米）。")
            tool_arguments["resolution"] = float(resolution)

        input_crs = arguments.get("input_crs")
        if input_crs is not None:
            if not isinstance(input_crs, str) or not input_crs.strip():
                raise ValueError("坐标系 input_crs 必须是非空字符串，例如 EPSG:32650。")
            tool_arguments["input_crs"] = input_crs.strip()

        if tool_name in ("generate_dtm", "generate_chm"):
            cloth_resolution = arguments.get("cloth_resolution")
            if cloth_resolution is not None:
                if type(cloth_resolution) not in (int, float) or not 0 < cloth_resolution <= float_info.max:
                    raise ValueError("布料分辨率 cloth_resolution 必须为有限的正数（米）。")
                tool_arguments["cloth_resolution"] = float(cloth_resolution)

        return tool_arguments

    def parse_normalize_args(
        self,
        query: str,
        input_schema: Dict,
        file_context: Optional[list],
        arguments: Optional[dict],
    ) -> dict:
        tool_arguments = self.parse_tool_args(NORMALIZE_TOOL, query, input_schema, file_context)
        arguments = arguments if isinstance(arguments, dict) else {}
        preserve_z = arguments.get("preserve_z")
        if preserve_z is not None:
            if not isinstance(preserve_z, bool):
                raise ValueError("preserve_z 必须为布尔值。")
            tool_arguments["preserve_z"] = preserve_z
        cloth_resolution = arguments.get("cloth_resolution")
        if cloth_resolution is not None:
            if type(cloth_resolution) not in (int, float) or not 0 < cloth_resolution <= float_info.max:
                raise ValueError("布料分辨率 cloth_resolution 必须为有限的正数（米）。")
            tool_arguments["cloth_resolution"] = float(cloth_resolution)
        return tool_arguments

    def parse_point_cloud_tool_args(
        self, file_context: Optional[list], arguments: Optional[dict], input_schema: dict
    ) -> dict:
        if len(file_context or []) != 1:
            raise ValueError("请上传或选择一份 LAS/LAZ 点云。")
        path = Path(file_context[0].get("file_path") or "")
        if path.suffix.lower() not in (".las", ".laz") or not path.is_file():
            raise ValueError("所选 LAS/LAZ 不可用，请重新上传或选择。")

        parameters = input_schema.get("properties", {}).keys() - {"file_path", "output_path"}
        args = {key: value for key, value in (arguments or {}).items() if key in parameters}
        if "coordinate_unit" in parameters and file_context[0].get("forest_input_kind") == "leaf_wood":
            args.setdefault("coordinate_unit", "m")
        return {**args, "file_path": str(path), "output_path": str(settings.RESULTS_DIR / uuid4().hex)}

    def parse_tool_args(
        self, tool_name: str, query: str, input_schema: Dict, file_context: list = None
    ) -> Dict:
        if tool_name in FOREST_PARAMETER_TOOLS:
            if len(file_context or []) != 1:
                raise ValueError("请为森林参数提取选择一份已分割的 LAS 或 LAZ。")
            if tool_name == "extract_forest_dbh" and file_context[0].get("forest_input_kind") == "crown_points":
                raise ValueError("该成果只包含用于树冠提取的点。胸径需要保留树干点、已按地面归一化的单木点云。")
            file_path = file_context[0].get("file_path") or ""
            if Path(file_path).suffix.lower() not in (".las", ".laz") or not os.path.isfile(file_path):
                raise ValueError("所选 LAS 或 LAZ 不可用，请重新上传或选择。")
            forest_arguments = {
                "file_path": file_path,
                "output_path": str(settings.RESULTS_DIR / uuid4().hex),
            }
            if tool_name == "extract_forest_dbh" and re.match(
                r"^(?:我)?确认\s*Z\s*(?:值\s*)?已\s*按地面\s*归一化(?=$|[\s，。；,.])",
                query.strip(), flags=re.IGNORECASE,
            ):
                forest_arguments["z_is_normalized"] = True
            return forest_arguments

        args = {}

        if file_context:
            for f in file_context:
                if f.get("file_path") and os.path.exists(f["file_path"]):
                    args["file_path"] = f["file_path"]
                    break

        if not args.get("file_path"):
            file_patterns = [
                r"([^\s]+\.(ply|las|laz|tif))",
                r"文件[^\s]*([^\s]+)",
                r"路径[^\s]*([^\s]+)",
            ]

            for pattern in file_patterns:
                match = re.search(pattern, query)
                if match:
                    file_path = match.group(1) if "(" in pattern else match.group(1)
                    if file_path and os.path.exists(file_path):
                        args["file_path"] = file_path
                        break

        # elif tool_name == "compute_diversity_index" and "file_path" in args:
        #     args.setdefault("output_path", "./")

        if tool_name in (FOREST_STRUCTURE_TOOLS | PREPROCESSING_TOOLS | RASTER_PRODUCT_TOOLS) and "file_path" in args:
            args["output_path"] = str(settings.RESULTS_DIR / uuid4().hex)
            if tool_name == "convert_point_cloud_format":
                args["input_path"] = args.pop("file_path")

        elif tool_name == "extract_individual_trees" and "file_path" in args:
            args["output_path"] = str(settings.RESULTS_DIR / uuid4().hex)

        return args

    async def cleanup(self):
        for stop, _ in self._server_tasks:
            stop.set()
        if self._server_tasks:
            await asyncio.gather(*(task for _, task in self._server_tasks), return_exceptions=True)
            self._server_tasks.clear()
        await self.exit_stack.aclose()


mcp_service = MCPService()
