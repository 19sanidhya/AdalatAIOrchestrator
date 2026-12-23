import asyncio
import hashlib
import io
from dataclasses import dataclass

from fastapi import HTTPException, Request
from pypdf import PdfReader
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

MAX_SIZE = 20 * 1024**2


class TooLarge(MultiPartException):
    pass


class OnePDFParser(MultiPartParser):
    received = 0

    def on_part_data(self, data: bytes, start: int, end: int):
        self.received += end - start
        if self.received > MAX_SIZE:
            raise TooLarge("File exceeds 20 MiB")
        super().on_part_data(data, start, end)


@dataclass(frozen=True)
class PDF:
    filename: str
    data: bytes
    pages: int
    digest: str


def validate(filename: str, data: bytes) -> PDF:
    if not data.startswith(b"%PDF-") or "\x00" in filename:
        raise HTTPException(400, "Expected a PDF")
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise ValueError
        pages = len(reader.pages)
        if not pages:
            raise ValueError
    except Exception as exc:
        # Malformed object trees can also raise built-in decoding and indexing errors.
        raise HTTPException(400, "Unreadable or encrypted PDF") from exc
    if pages > 100:
        raise HTTPException(422, "PDF exceeds 100 pages")
    return PDF(filename, data, pages, hashlib.sha256(data).hexdigest())


async def parse_upload(request: Request) -> PDF:
    if (
        request.headers.get("content-type", "").split(";")[0].lower()
        != "multipart/form-data"
    ):
        raise HTTPException(400, "Expected a multipart PDF")
    try:
        form = await OnePDFParser(
            request.headers, request.stream(), max_files=1, max_fields=0
        ).parse()
    except TooLarge as exc:
        raise HTTPException(413, exc.message) from exc
    except (MultiPartException, ValueError) as exc:
        raise HTTPException(400, "Invalid multipart upload") from exc
    try:
        file = form.get("file")
        if not isinstance(file, UploadFile) or not file.filename:
            raise HTTPException(400, "Missing file")
        return await asyncio.to_thread(validate, file.filename, await file.read())
    finally:
        await form.close()
