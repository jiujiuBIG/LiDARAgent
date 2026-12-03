import sys
from pathlib import Path

import numpy as np
from mcp.server.fastmcp import FastMCP

if not __package__:
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from tools.Preprocessing.ground import filter_ground_indices
from tools.Product.raster_grid import load_raster_source, save_raster_product, terrain_grid

mcp = FastMCP("DTMGenerator")


def _run_csf_in_subprocess(xyz, cloth_resolution):
    return filter_ground_indices(xyz, cloth_resolution)[0]


@mcp.tool(
    name="generate_dtm",
    description=(
        "Generate Digital Terrain Model (DTM) from point cloud. "
        "DTM represents bare earth surface after removing vegetation and objects using ground filtering. "
        "GeoTIFF output uses a metre-based projected CRS from LAS/LAZ or a known input_crs. "
        "If user does not specify output_path, results will be saved in current directory."
    ),
)
async def generate_dtm(
    file_path: str,
    output_path: str = "./",
    resolution: float = 0.5,
    cloth_resolution: float = 0.1,
    input_crs: str | None = None,
) -> dict:
    """Generate a north-up DTM GeoTIFF from a metre-based point cloud."""
    try:
        source = load_raster_source(file_path, resolution, input_crs)
        ground = source.points[source.ground_mask]
        if not len(ground):
            ground_indices = np.asarray(_run_csf_in_subprocess(source.points, cloth_resolution), dtype=np.intp)
            ground = source.points[ground_indices]
        terrain = terrain_grid(source, ground)
        result = save_raster_product(source, terrain, output_path, "DTM")
        result["data"]["ground_points"] = len(ground)
        return result
    except Exception as exc:
        return {"status": "error", "output_path": None, "message": f"生成 DTM 失败：{exc}", "data": None}


if __name__ == "__main__":
    mcp.run(transport="stdio")
