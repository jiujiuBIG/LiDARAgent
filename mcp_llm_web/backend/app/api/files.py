import uuid
from pathlib import Path
from typing import List
import anyio
from fastapi import APIRouter, UploadFile, File, HTTPException, Request
from fastapi.routing import APIRoute
from starlette.formparsers import MultiPartException
from app.core.config import settings
from app.models.database import db_service

UPLOAD_CHUNK_BYTES = 1024 * 1024
MULTIPART_OVERHEAD_BYTES = 1024 * 1024


def _upload_limit_message():
    return f"文件大小超过限制: {settings.MAX_UPLOAD_SIZE / 1024 / 1024}MB"


class UploadBodyLimitRoute(APIRoute):
    def get_route_handler(self):
        handle = super().get_route_handler()
        if not self.path.endswith("/upload") or "POST" not in self.methods:
            return handle

        async def bounded(request: Request):
            budget = settings.MAX_UPLOAD_SIZE + MULTIPART_OVERHEAD_BYTES
            declared = request.headers.get("content-length", "")
            if declared.isdecimal() and int(declared) > budget:
                raise HTTPException(status_code=400, detail=_upload_limit_message())
            size = 0

            async def receive():
                nonlocal size
                message = await request.receive()
                size += len(message.get("body", b""))
                if size > budget:
                    # The multipart parser closes any spool files already opened on this exception.
                    raise MultiPartException(_upload_limit_message())
                return message

            return await handle(Request(request.scope, receive=receive))

        return bounded


files_router = APIRouter(prefix="/files", tags=["files"], route_class=UploadBodyLimitRoute)


def get_file_type(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    type_map = {
        ".ply": "ply",
        ".las": "las",
        ".laz": "laz",
        ".tif": "tif",
        ".tiff": "tiff",
        ".shp": "shp",
        ".geojson": "geojson",
    }
    return type_map.get(ext, "unknown")


@files_router.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    filename = Path((file.filename or "").replace("\\", "/")).name
    ext = Path(filename).suffix.lower()

    if ext not in settings.ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"不支持的文件格式: {ext}")

    file_type = get_file_type(filename)
    file_id = str(uuid.uuid4())
    file_path = settings.UPLOADS_DIR / f"{file_id}_{filename}"
    partial = settings.UPLOADS_DIR / f".{file_id}.upload"
    size = 0
    try:
        async with await anyio.open_file(partial, "xb") as target:
            while chunk := await file.read(UPLOAD_CHUNK_BYTES):
                size += len(chunk)
                if size > settings.MAX_UPLOAD_SIZE:
                    raise HTTPException(
                        status_code=400,
                        detail=_upload_limit_message(),
                    )
                await target.write(chunk)
        partial.replace(file_path)
        try:
            file_db = await db_service.add_file(
                file_id=file_id, filename=filename, file_type=file_type,
                file_size=size, file_path=str(file_path),
            )
        except BaseException:
            file_path.unlink(missing_ok=True)
            raise
    finally:
        partial.unlink(missing_ok=True)

    return {
        "file_id": file_db.id,
        "filename": file_db.filename,
        "file_type": file_db.file_type,
        "file_size": file_db.file_size,
    }


@files_router.get("/list")
async def list_files():
    files = await db_service.list_files()
    return {
        "files": [
            {
                "id": f.id,
                "filename": f.filename,
                "file_type": f.file_type,
                "file_size": f.file_size,
                "uploaded_at": f.uploaded_at.isoformat(),
            }
            for f in files
        ]
    }


@files_router.get("/{file_id}")
async def get_file_info(file_id: str):
    file_info = await db_service.get_file(file_id)
    if not file_info:
        raise HTTPException(status_code=404, detail="文件不存在")
    return {
        "id": file_info.id,
        "filename": file_info.filename,
        "file_type": file_info.file_type,
        "file_size": file_info.file_size,
        "file_path": file_info.file_path,
        "uploaded_at": file_info.uploaded_at.isoformat(),
    }


@files_router.delete("/{file_id}")
async def delete_file(file_id: str):
    file_info = await db_service.get_file(file_id)
    if not file_info:
        raise HTTPException(status_code=404, detail="文件不存在")

    file_path = Path(file_info.file_path)
    if file_path.exists():
        file_path.unlink()

    await db_service.delete_file(file_id)
    return {"success": True}
