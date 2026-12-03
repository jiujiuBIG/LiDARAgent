import json
import re
from pathlib import Path
from typing import Dict, Any, Optional, List, AsyncIterator
from app.services.deepseek_workflow import analyze_forest, run_deepseek_workflow
from app.services.llm_service import llm_service, split_thinking_content, uses_deepseek_api
from pydantic import BaseModel
from app.services.mcp_service import (
    AUTO_SEGMENTATION_TOOL,
    NORMALIZE_TOOL,
    NORMALS_TOOL,
    POINT_CLOUD_TOOLS,
    PYCROWN_TOOL,
    RASTER_PRODUCT_TOOLS,
    SEGMENTATION_TOOLS,
    WATERSHED_TOOL,
    mcp_service,
)


_LARGE_CLOUD_REJECT_RE = re.compile(
    r"(取消|不要|算了|放弃|停止|拒绝|暂不|先不|别做|不用了|不继续|\bcancel\b|\babort\b|\bstop\b|\bno\b)",
    flags=re.I,
)
_LARGE_CLOUD_CONFIRM_RE = re.compile(
    r"(确认|同意|继续|执行|好的|可以|体素去重|0\.05|\bconfirm\b|\bproceed\b|\byes\b)",
    flags=re.I,
)


def is_explicit_large_cloud_confirmation(message: str, llm_allow_flag: bool = False) -> bool:
    """Return True only when the user's latest message confirms (and does not cancel) large-cloud dedup."""
    text = (message or "").strip()
    if not text or _LARGE_CLOUD_REJECT_RE.search(text):
        return False
    return bool(llm_allow_flag or _LARGE_CLOUD_CONFIRM_RE.search(text))


def confirms_tiled_segmentation(message: str) -> bool:
    return is_explicit_large_cloud_confirmation(message) and bool(
        re.fullmatch(r"\s*(?:我\s*)?(?:确认|同意)\s*(?:(?:继续|使用|自动)\s*)*"
                     r"(?:分块|切块)(?:\s*(?:并|后)?\s*(?:继续|执行|处理))?\s*[。.!！]?\s*", message)
    )


def resumes_tiled_segmentation(message: str, pending: dict) -> bool:
    if pending.get("processing_mode") != "tiled":
        return False
    if pending.get("action") == "retry":
        return bool(re.fullmatch(r"\s*(?:请\s*)?重试\s*(?:分块|切块)?\s*[。.!！]?\s*", message))
    return confirms_tiled_segmentation(message)


def _matching_pending_file(file_context, pending_path):
    if not pending_path:
        return None
    try:
        cloud = mcp_service.select_segmentation_inputs(file_context).get("point_cloud")
        if cloud and Path(pending_path).resolve() == Path(cloud).resolve():
            return cloud
    except (ValueError, OSError):
        pass
    return None


def _compact_history(history: Optional[List[Dict[str, str]]], limit: int = 4) -> List[Dict[str, str]]:
    """Keep a short window of history with any internal <think> blocks stripped."""
    compact: List[Dict[str, str]] = []
    for item in (history or [])[-limit:]:
        role = item.get("role")
        if role not in ("user", "assistant"):
            continue
        clean_text, _ = split_thinking_content(item.get("content", ""))
        if clean_text:
            compact.append({"role": role, "content": clean_text})
    return compact


class AgentThought(BaseModel):
    step: str
    thought: str
    tool_calls: List[str] = []
    progress: int


class VisualizationData(BaseModel):
    type: str
    title: str
    data: Dict[str, Any]


SYSTEM_PROMPT = """你是一个专业的林业生态分析助手，专注于森林参数计算、点云数据处理和生态分析。

## 重要提示
- 每个森林参数工具（胸径、树高、冠幅、多样性）是**独立的**，不会相互影响
- 用户问"继续提取冠幅"时，应该直接调用 **extract_tree_crown** 工具，不是其他工具
- 用户问"继续提取胸径"时，应该直接调用 **extract_forest_dbh** 工具
- 不要混淆不同工具的结果，每个工具返回什么就分析什么

## 可用MCP工具
当用户需要使用工具时，系统会自动调用以下MCP工具，请根据返回结果进行分析：

### 数据预处理工具
- **normalize_point_cloud** - 点云归一化，将点云高程转换为相对于地面的高度
- **extract_ground_points** - 地面点提取，从点云中分离地面点和非地面点
- **statistical_filter** - 统计滤波，基于点邻域统计特征去除噪声点
- **radius_filter** - 半径滤波，基于点的近邻数量去除稀疏点
- **voxel_downsample** - 体素下采样，降低点云密度以提高处理效率
- **clip_by_bounds** - 边界裁剪，根据指定范围裁剪点云数据
- **convert_point_cloud_format** - 格式转换，支持多种点云格式转换
- **inspect_point_cloud** - 查看点数、坐标范围、分类和回波等点云概要，输出 JSON
- **grid_point_cloud_statistics** - 生成点数、密度或 Z 值统计 GeoTIFF
- **extract_point_cloud_by_attribute** - 按已有分类、绝对高程、强度、回波、GPS 时间或数值字段筛选点云
- **classify_leaf_wood_lewos** - 对米制单木或指定树号分类枝叶，返回可下载且可续算的扩展 LAS
- **build_tree_qsm** - 从已有枝叶结果自动筛选木质点，或对确认的纯木质单木直接拟合圆柱模型

### 森林参数提取工具（每个工具独立运行）
- **extract_forest_dbh** - 需使用保留树干且带米制离地高度字段的单木点云，测量离地 1.2–1.4 米截面的胸径
- **extract_tree_height** - 提取单木 Z 值统计和 P95−P05 垂直跨度。仅在结果提供离地树高指标时汇报树高
- **extract_tree_crown** - 冠幅提取，计算树冠投影面积和尺寸（长轴和短轴），单位：米
- **compute_diversity_index** - 多样性指数计算，分析森林物种多样性
- **extract_filling_index** - 填充指数，计算林冠填充度（canopy filling index）
- **extract_lai** - 叶面积指数（LAI），计算单位地面面积上的叶面积
- **extract_gap_fraction** - 林冠空隙率，计算冠层空隙比例
- **extract_gini_coeff** - 基尼系数，衡量冠层内点的空间分布均匀程度

### 遥感产品生成与单木分割工具
- **generate_dsm** - 数字表面模型（DSM），包含所有地物顶面的高程模型
- **generate_dtm** - 数字地形模型（DTM），仅包含地形表面的高程模型
- **generate_chm** - 冠层高度模型（CHM），树冠顶部相对于地面的高度
- **segment_trees_watershed** - 分水岭单木树冠分割，支持 CHM 与三维点云树干-冠顶追踪补检，输出单木树冠栅格、矢量及树顶表
- **segment_trees_pycrown** - PyCrown 单木树冠分割（Dalponte 圆形区域生长 + 3D 树干回溯补点 + 陡坡地形树顶校正 + 首回波点云凸包平滑与分类导出）

## 回复要求
请用简洁专业的中文直接输出最终结论，不要输出内部思考过程，也不要复述上一轮任务，内容包括：
1. 数据概况
2. 参数统计（注意单位：树高、冠幅、胸径都是米）
3. 专业建议

重要：回复中提及工具时，请直接使用上述MCP工具名称（如 extract_ground_points），不要提及 LASTools、lasground 等外部工具名称。
"""


def parse_tool_result_for_visualization(
    tool_name: str, result: dict
) -> List[Dict[str, Any]]:
    visualizations = []

    if not isinstance(result, dict):
        result = {"message": str(result), "data": None}

    output_path = result.get("output_path")
    tool_data = result.get("data") or {}
    message = result.get("message", "")

    if tool_name in ["extract_forest_dbh", "extract_tree_height", "extract_tree_crown"]:
        visualizations.append(
            {
                "type": "statistic",
                "title": "🌲 森林参数统计",
                "data": {
                    **tool_data,
                    "output_file": output_path,
                    "description": message[:200],
                },
            }
        )

    elif tool_name == "compute_diversity_index":
        visualizations.append(
            {
                "type": "table",
                "title": "📊 多样性指数",
                "data": {
                    **tool_data,
                    "output_file": output_path,
                    "description": message[:200],
                },
            }
        )

    elif tool_name in ["generate_dsm", "generate_dtm", "generate_chm"]:
        visualizations.append(
            {
                "type": "image",
                "title": "🏔️ 生成结果",
                "data": {
                    "description": message[:300],
                    "output_file": output_path,
                    **tool_data,
                },
            }
        )

    elif tool_name == "normalize_point_cloud":
        visualizations.append(
            {
                "type": "result",
                "title": "📁 归一化结果",
                "data": {
                    "description": message[:300],
                    "output_file": output_path,
                    **tool_data,
                },
            }
        )

    elif tool_name == "extract_ground_points":
        visualizations.append(
            {
                "type": "result",
                "title": "📁 地面点提取结果",
                "data": {
                    "description": message[:300],
                    "output_file": output_path,
                    **tool_data,
                },
            }
        )

    elif tool_name == WATERSHED_TOOL:
        visualizations.append(
            {
                "type": "statistic",
                "title": "🌲 分水岭单木分割结果",
                "data": {
                    **tool_data,
                    "output_file": output_path,
                    "description": message[:300],
                },
            }
        )

    elif tool_name == PYCROWN_TOOL:
        visualizations.append(
            {
                "type": "statistic",
                "title": "🌲 PyCrown 单木分割结果",
                "data": {
                    **tool_data,
                    "output_file": output_path,
                    "description": message[:300],
                },
            }
        )

    return visualizations


class AgentService:
    async def _segment(
        self, tool_name, message, file_context, arguments, pending_confirmation, *, skip_tiled_archive: bool = False
    ):
        tool_args = dict(arguments or {})
        pending_confirmation = pending_confirmation or {}
        matched = _matching_pending_file(file_context, pending_confirmation.get("file_path"))
        tiled = pending_confirmation.get("processing_mode") == "tiled"
        tiled_resume = bool(matched) and resumes_tiled_segmentation(message, pending_confirmation)
        if tiled:
            confirmed = tiled_resume and (
                pending_confirmation.get("action") != "retry" or pending_confirmation.get("approved") is True
            )
        else:
            confirmed = bool(matched) and is_explicit_large_cloud_confirmation(message, bool(tool_args.get("allow_large_cloud", False)))
        if tool_name == AUTO_SEGMENTATION_TOOL and (confirmed or "allow_large_cloud" in tool_args):
            tool_args["allow_large_cloud"] = confirmed
        kwargs = {"arguments": tool_args}
        if confirmed:
            kwargs["large_cloud_confirmed"] = True
        if tiled_resume:
            kwargs["force_tiling"] = True
        if skip_tiled_archive:
            kwargs["skip_tiled_archive"] = True
        result = await mcp_service.call_tool(tool_name, message, file_context, **kwargs)
        pending = (result.get("data") or {}).get("pending_confirmation")
        if pending and pending.get("processing_mode") == "tiled":
            pending["segment_arguments"] = tool_args
            for file in file_context or []:
                if file.get("file_path") and Path(file["file_path"]).resolve() == Path(pending["file_path"]):
                    pending["file_id"] = file.get("id")
                    break
        return result

    async def process_message(
        self,
        message: str,
        history: List[Dict[str, str]],
        file_context: Optional[List[Dict[str, Any]]] = None,
        pending_large_cloud_confirmation: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        thoughts = []
        visualizations = []
        used_files = []
        tool_results = []

        if file_context:
            used_files = [f.get("id", "") for f in file_context]
        async def segment(tool_name, query, files, args, *, skip_tiled_archive: bool = False):
            return await self._segment(
                tool_name, query, files, args, pending_large_cloud_confirmation,
                skip_tiled_archive=skip_tiled_archive,
            )

        pending = pending_large_cloud_confirmation or {}
        native = None
        if resumes_tiled_segmentation(message, pending):
            if not _matching_pending_file(file_context, pending.get("file_path")):
                primary = {
                    "status": "error" if pending.get("action") == "retry" else "needs_confirmation",
                    "message": "请重新选择原点云，再确认或重试分块。",
                    "data": {"pending_confirmation": pending},
                }
                entries = [{"tool": pending["requested_tool"], "arguments": {}, "result": primary}]
            elif pending.get("forest_arguments"):
                engines = sorted({tool["name"] for tool in mcp_service.get_tool_catalog()} & SEGMENTATION_TOOLS)
                entries, primary = await analyze_forest(message, file_context, pending["forest_arguments"], segment, engines)
            else:
                selected = pending["requested_tool"]
                primary = await segment(selected, message, file_context, pending.get("segment_arguments"))
                entries = [{"tool": selected, "arguments": {}, "result": primary}]
            native = primary["message"], entries, primary
        elif uses_deepseek_api():
            native = await run_deepseek_workflow(message, _compact_history(history), file_context or [], segment)
        if native is not None:
            content, entries, primary = native
            return {
                "content": content,
                "thoughts": [{"step": "completed", "thought": primary.get("message") or "已生成回答",
                              "tool_calls": [entry["tool"] for entry in entries], "progress": 100}],
                "visualizations": [
                    visualization for entry in entries
                    for visualization in parse_tool_result_for_visualization(entry["tool"], entry["result"])
                ],
                "used_files": used_files,
                "tool_results": entries,
                "output_path": primary.get("output_path"),
                "tool_data": primary.get("data"),
            }
        tool_call_info = await llm_service.select_tool(
            message=message,
            history=history,
            file_context=file_context,
            tools=mcp_service.get_tool_catalog(),
        )

        if tool_call_info.get("tool_name"):
            tool_name = tool_call_info["tool_name"]
            trigger = tool_call_info.get("reason", "LLM selected this MCP tool")

            thoughts.append(
                {
                    "step": "detecting",
                    "thought": f"🔧 检测到工具调用意图: {tool_name} (触发词: {trigger})",
                    "tool_calls": [tool_name],
                    "progress": 20,
                }
            )

            if tool_name in SEGMENTATION_TOOLS:
                tool_result = await self._segment(
                    tool_name, message, file_context, tool_call_info.get("arguments"),
                    pending_large_cloud_confirmation,
                )
            elif tool_name in {NORMALS_TOOL, NORMALIZE_TOOL} or tool_name in RASTER_PRODUCT_TOOLS | POINT_CLOUD_TOOLS:
                tool_result = await mcp_service.call_tool(
                    tool_name, message, file_context, arguments=tool_call_info.get("arguments")
                )
            else:
                tool_result = await mcp_service.call_tool(tool_name, message, file_context)
            normal_error = tool_name == NORMALS_TOOL and tool_result.get("status") == "error"
            watershed_error = tool_name == WATERSHED_TOOL and tool_result.get("status") == "error"
            pycrown_error = tool_name == PYCROWN_TOOL and tool_result.get("status") == "error"
            tool_pending = tool_result.get("status") in {"error", "needs_confirmation"}
            actual_arguments = {}
            if tool_name == NORMALS_TOOL and not normal_error:
                normal_data = tool_result["data"]
                actual_arguments = {
                    key: normal_data[key]
                    for key in ("radius", "max_nn", "orientation", "label_schema", "tile_size")
                    if key in normal_data
                }
            elif tool_name == WATERSHED_TOOL and not watershed_error:
                ws_data = tool_result.get("data") or {}
                actual_arguments = {
                    key: ws_data[key]
                    for key in ("sigma_m", "min_distance_m", "min_canopy_height_m", "chm_resolution_m", "pointcloud_supplement_used")
                    if key in ws_data
                }
            elif tool_name == PYCROWN_TOOL and not pycrown_error:
                pc_data = tool_result.get("data") or {}
                actual_arguments = {
                    key: pc_data[key]
                    for key in ("sigma_m", "min_distance_m", "min_height_m", "min_canopy_height_m", "crown_radius_m", "chm_resolution_m", "pointcloud_supplement_used")
                    if key in pc_data
                }
            tool_results.append(
                {
                    "tool": tool_name,
                    "arguments": actual_arguments,
                    "result": tool_result,
                }
            )

            thoughts.append(
                {
                    "step": "executing",
                    "thought": (
                        "法向量估计未完成" if normal_error
                        else ("分水岭分割未完成" if watershed_error
                              else ("PyCrown 分割未完成" if pycrown_error
                                    else (f"工具 {tool_name} 未完成" if tool_pending else f"✅ 工具 {tool_name} 执行完成")))
                    ),
                    "tool_calls": [tool_name],
                    "progress": 60,
                }
            )

            visualizations = parse_tool_result_for_visualization(tool_name, tool_result)

            message_for_llm = mcp_service.extract_message(tool_result)
            tool_data = (
                tool_result.get("data", {}) if isinstance(tool_result, dict) else {}
            )

            compact_hist = _compact_history(history, limit=4)
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                *compact_hist,
                {
                    "role": "user",
                    "content": (
                        f"当前用户请求: {message}\n\n"
                        f"已执行工具 ({tool_name}) 返回结果:\n{message_for_llm}\n\n"
                        f"统计数据:\n{json.dumps(tool_data, ensure_ascii=False)}\n\n"
                        "请仅针对本次工具执行结果给出简洁专业的中文总结，直接输出最终结论与关键指标，"
                        "不要输出思考过程，也不要复述上一轮任务。"
                    ),
                },
            ]

            if tool_pending:
                response = {"content": message_for_llm}
            else:
                response = await llm_service.chat_complete(messages=messages)
                clean_content, _ = split_thinking_content(response.get("content", ""))
                response = {**response, "content": clean_content}

            thoughts.append(
                {
                    "step": "completed",
                    "thought": message_for_llm if tool_pending else "分析完成",
                    "tool_calls": [tool_name],
                    "progress": 100,
                }
            )

        else:
            thoughts.append(
                {
                    "step": "understanding",
                    "thought": "正在理解用户需求...",
                    "progress": 30,
                }
            )

            compact_hist = _compact_history(history, limit=6)
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                *compact_hist,
                {"role": "user", "content": message},
            ]

            response = await llm_service.chat_complete(messages=messages)
            clean_content, _ = split_thinking_content(response.get("content", ""))
            response = {**response, "content": clean_content}

            thoughts.append(
                {
                    "step": "completed",
                    "thought": "已生成回答",
                    "progress": 100,
                }
            )

        output_path = (
            mcp_service.extract_output_path(tool_results[0]["result"])
            if tool_results
            else None
        )
        tool_data = (
            tool_results[0]["result"].get("data", {})
            if (tool_results and isinstance(tool_results[0]["result"], dict))
            else None
        )

        return {
            "content": response["content"],
            "thoughts": thoughts,
            "visualizations": visualizations,
            "used_files": used_files,
            "tool_results": tool_results,
            "output_path": output_path,
            "tool_data": tool_data,
        }


agent_service = AgentService()
