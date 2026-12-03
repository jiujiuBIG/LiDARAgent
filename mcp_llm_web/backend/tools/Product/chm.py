import sys
from pathlib import Path

import numpy as np
from mcp.server.fastmcp import FastMCP

if not __package__:
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from tools.Preprocessing.ground import filter_ground_indices as _run_csf_in_subprocess
from tools.Product.raster_grid import load_raster_source, save_raster_product, surface_grid, terrain_grid

mcp = FastMCP("CHMGenerator")


@mcp.tool(
    name="generate_chm",
    description=(
        "Generate Canopy Height Model (CHM) from point cloud. "
        "CHM represents vegetation height above ground, calculated as CHM = DSM - DTM. "
        "GeoTIFF output uses a metre-based projected CRS from LAS/LAZ or a known input_crs. "
        "If user does not specify output_path, results will be saved in current directory."
    ),
)
async def generate_chm(
    file_path: str,
    output_path: str = "./",
    resolution: float = 0.5,
    cloth_resolution: float = 0.1,
    input_crs: str | None = None,
) -> dict:
    """Generate a north-up CHM GeoTIFF from a metre-based point cloud."""
    try:
        source = load_raster_source(file_path, resolution, input_crs)
        ground = source.points[source.ground_mask]
        if not len(ground):
            ground_indices = np.asarray(_run_csf_in_subprocess(source.points, cloth_resolution)[0], dtype=np.intp)
            ground = source.points[ground_indices]
        terrain = terrain_grid(source, ground)
        canopy = np.maximum(surface_grid(source) - terrain, 0.0)
        return save_raster_product(source, canopy, output_path, "CHM")
    except Exception as exc:
        return {"status": "error", "output_path": None, "message": f"生成 CHM 失败：{exc}", "data": None}


if __name__ == "__main__":
    mcp.run(transport="stdio")
