from dataclasses import dataclass
from io import BytesIO

import pypdfium2 as pdfium
from PIL import Image, ImageOps, UnidentifiedImageError


IMAGE_FORMATS = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".png": "PNG",
}
PDF_RENDER_SCALE = 2


@dataclass
class PrescriptionPage:
    page_number: int
    image: Image.Image | None
    error: str | None = None


class UploadValidationError(ValueError):
    pass


def load_prescription_pages(filename: str, content: bytes) -> list[PrescriptionPage]:
    suffix = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    suffix = f".{suffix}"

    if not content:
        raise UploadValidationError("The uploaded file is empty.")

    if suffix in IMAGE_FORMATS:
        return [_load_image_page(content, suffix)]

    if suffix == ".pdf":
        return _load_pdf_pages(content)

    raise UploadValidationError(
        "Unsupported file type. Upload a JPG, JPEG, PNG, or PDF file."
    )


def _load_image_page(content: bytes, suffix: str) -> PrescriptionPage:
    try:
        with Image.open(BytesIO(content)) as source:
            detected_format = source.format
            source.verify()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise UploadValidationError(f"Could not read the uploaded image: {exc}") from exc

    if detected_format != IMAGE_FORMATS[suffix]:
        raise UploadValidationError(
            f"The file contents do not match the .{suffix[1:]} extension."
        )

    try:
        with Image.open(BytesIO(content)) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
            image.load()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise UploadValidationError(f"Could not read the uploaded image: {exc}") from exc

    return PrescriptionPage(page_number=1, image=image.copy())


def _load_pdf_pages(content: bytes) -> list[PrescriptionPage]:
    if b"%PDF-" not in content[:1024]:
        raise UploadValidationError("The uploaded file is not a valid PDF.")

    try:
        document = pdfium.PdfDocument(content)
    except (OSError, RuntimeError, ValueError) as exc:
        raise UploadValidationError(f"Could not open the uploaded PDF: {exc}") from exc

    try:
        try:
            page_count = len(document)
        except (OSError, RuntimeError, ValueError) as exc:
            raise UploadValidationError(
                f"Could not read the uploaded PDF pages: {exc}"
            ) from exc

        if page_count == 0:
            raise UploadValidationError("The uploaded PDF contains no pages.")

        pages = []
        for index in range(page_count):
            pdf_page = None
            bitmap = None
            try:
                pdf_page = document[index]
                bitmap = pdf_page.render(scale=PDF_RENDER_SCALE)
                image = bitmap.to_pil().convert("RGB").copy()
                pages.append(PrescriptionPage(page_number=index + 1, image=image))
            except (OSError, RuntimeError, ValueError, IndexError) as exc:
                pages.append(
                    PrescriptionPage(
                        page_number=index + 1,
                        image=None,
                        error=f"Could not read this PDF page: {exc}",
                    )
                )
            finally:
                if bitmap is not None:
                    bitmap.close()
                if pdf_page is not None:
                    pdf_page.close()

        return pages
    finally:
        document.close()
