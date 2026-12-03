import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent.parent
load_dotenv(BASE_DIR.parent / ".env")

DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
RESULTS_DIR = DATA_DIR / "results"
CACHE_DIR = DATA_DIR / "cache"

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

MCP_TOOLS_DIR = BASE_DIR / "tools"

DATABASE_URL = f"sqlite+aiosqlite:///{DATA_DIR}/forestmind.db"


class Settings:
    PROJECT_NAME: str = "LiDAR Agent - 点云智能分析系统"
    VERSION: str = "1.0.0"
    API_V1_PREFIX: str = "/api/v1"

    BASE_DIR: Path = BASE_DIR
    DATA_DIR: Path = DATA_DIR
    UPLOADS_DIR: Path = UPLOADS_DIR
    RESULTS_DIR: Path = RESULTS_DIR
    CACHE_DIR: Path = CACHE_DIR
    MCP_TOOLS_DIR: Path = MCP_TOOLS_DIR
    DATABASE_URL: str = DATABASE_URL

    LLM_BASE_URL: str = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "deepseek-flash")
    LLM_API_KEY: str = os.getenv("LLM_API_KEY", "")
    LLM_TOOL_CALL_MODE: str = os.getenv("LLM_TOOL_CALL_MODE", "auto").strip().lower()

    MAX_CONCURRENT_TASKS: int = 5
    TASK_TIMEOUT: int = 300

    MAX_UPLOAD_SIZE: int = int(os.getenv("LIDAR_MAX_UPLOAD_BYTES", str(1024 * 1024 * 1024)))
    TILED_SEGMENTATION_TRIGGER_POINTS: int = int(os.getenv("LIDAR_TILING_TRIGGER_POINTS", "8000000"))
    TILED_SEGMENTATION_MAX_POINTS: int = int(os.getenv("LIDAR_TILING_TILE_POINT_LIMIT", "8000000"))
    TILED_SEGMENTATION_WIDTH_M: float = float(os.getenv("LIDAR_TILING_TILE_WIDTH_M", "40"))
    TILED_SEGMENTATION_OVERLAP_M: float = float(os.getenv("LIDAR_TILING_OVERLAP_M", "12"))
    FOREST_PARAMETER_BATCH_POINTS: int = int(os.getenv("LIDAR_FOREST_PARAMETER_BATCH_POINTS", "3000000"))
    ALLOWED_EXTENSIONS = {".ply", ".las", ".laz", ".tif", ".tiff", ".shp", ".geojson"}


settings = Settings()
