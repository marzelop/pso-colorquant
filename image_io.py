"""Leitura e gravação de imagens com OpenCV e canais na ordem RGB/RGBA."""

from pathlib import Path
from struct import unpack_from
from typing import Optional

import cv2
import numpy as np


PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
TIFF_SIGNATURES = (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")


def _exif_orientation(data: bytes) -> int:
    """Lê a tag Orientation no primeiro diretório TIFF do bloco EXIF."""
    if data.startswith(b"Exif\x00\x00"):
        data = data[6:]
    byte_order = {b"II": "<", b"MM": ">"}.get(data[:2])
    if byte_order is None or len(data) < 8:
        return 1
    magic, directory = unpack_from(f"{byte_order}HI", data, 2)
    if magic != 42 or not 8 <= directory <= len(data) - 2:
        return 1

    (entries,) = unpack_from(f"{byte_order}H", data, directory)
    start = directory + 2
    end = start + entries * 12
    if end > len(data):
        return 1
    for offset in range(start, end, 12):
        tag, kind, count = unpack_from(f"{byte_order}HHI", data, offset)
        if (tag, kind, count) == (0x0112, 3, 1):
            return unpack_from(f"{byte_order}H", data, offset + 8)[0]
    return 1


def _orient_image(image: np.ndarray, orientation: int) -> np.ndarray:
    if orientation in (5, 6, 7, 8):
        image = image.swapaxes(0, 1)
    if orientation in (3, 4, 7, 8):
        image = image[::-1]
    if orientation in (2, 3, 6, 7):
        image = image[:, ::-1]
    return image


def _gray_png_alpha(data: bytes, gray: np.ndarray) -> Optional[np.ndarray]:
    # O OpenCV decodifica PNG cinza com tRNS como um único canal.
    if not data.startswith(PNG_SIGNATURE) or len(data) < 33 or data[25] != 0:
        return None
    depth = data[24]
    offset = 33  # Primeiro chunk após IHDR.
    while offset + 12 <= len(data):
        length, kind = unpack_from(">I4s", data, offset)
        if kind == b"IDAT":
            break
        if kind == b"tRNS" and length == 2 and offset + 14 <= len(data):
            (transparent,) = unpack_from(">H", data, offset + 8)
            max_sample = (1 << depth) - 1
            transparent &= max_sample
            if depth < 8:
                transparent *= 255 // max_sample
            return np.where(gray == transparent, 0, 255).astype(np.uint8)
        offset += length + 12
    return None


def read_image(path) -> np.ndarray:
    """Carrega o primeiro quadro como um array RGB ou RGBA uint8."""
    contents = Path(path).read_bytes()
    encoded = np.frombuffer(contents, dtype=np.uint8)
    if not encoded.size:
        raise OSError("Arquivo de imagem vazio.")
    try:
        image, metadata_types, metadata = cv2.imdecodeWithMetadata(
            encoded, flags=cv2.IMREAD_UNCHANGED
        )
    except cv2.error as error:
        raise OSError("O OpenCV não conseguiu decodificar a imagem.") from error
    if image is None:
        raise OSError("O OpenCV não conseguiu decodificar a imagem.")

    # IMREAD_UNCHANGED retém o alfa. A orientação EXIF é aplicada aos quatro canais.
    for kind, data in zip(metadata_types, metadata):
        if kind == cv2.IMAGE_METADATA_EXIF:
            image = _orient_image(image, _exif_orientation(data.tobytes()))
            break

    if image.ndim == 2:
        alpha = _gray_png_alpha(contents, image)
        if image.dtype == np.uint16:
            gray = (image >> 8).astype(np.uint8)
        else:
            gray = image.clip(0, 255).astype(np.uint8) if image.dtype != np.uint8 else image
        if alpha is None:
            return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        rgba = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGBA)
        rgba[..., 3] = alpha
        return rgba

    premultiplied_tiff = (
        contents.startswith(TIFF_SIGNATURES) and image.dtype == np.uint8 and image.shape[2] == 4
    )
    if image.dtype == np.uint16:
        image = (image >> 8).astype(np.uint8)
    elif image.dtype != np.uint8:
        image = image.clip(0, 255).astype(np.uint8)

    if image.shape[2] == 2:
        return np.ascontiguousarray(image[..., [0, 0, 0, 1]])
    if image.shape[2] == 4:
        rgba = cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)
        if premultiplied_tiff:
            # O decodificador TIFF de 8 bits entrega cores pré-multiplicadas pelo alfa.
            rgba = cv2.cvtColor(rgba, cv2.COLOR_mRGBA2RGBA)
        return rgba
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def write_png(path: Path, rgb: np.ndarray, alpha: Optional[np.ndarray]) -> None:
    if alpha is None:
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    else:
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGRA)
        image[..., 3] = alpha
    ok, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise OSError(f"O OpenCV não conseguiu codificar o PNG em {path}.")
    path.write_bytes(encoded.tobytes())