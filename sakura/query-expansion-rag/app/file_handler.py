"""
file_handler.py
添付ファイルの検証と OpenAI 互換 API 形式への変換を担当

Bedrock Converse API 版からの変更点:
- テキスト系ドキュメント（txt, md, csv, html）は本文テキストとして展開する
- 画像は data URL（image_url ブロック）に変換する（マルチモーダル対応モデルのみ有効）
- pdf / doc / docx / xls / xlsx は本文抽出に対応していないためスキップする（劣化点）
"""

import base64
import copy
import logging
from typing import Any

# サポートされる形式の定義
SUPPORTED_TEXT_FORMATS = ["csv", "html", "txt", "md"]
SUPPORTED_IMAGE_FORMATS = ["png", "jpeg", "jpg", "webp", "gif"]
UNSUPPORTED_DOCUMENT_FORMATS = ["pdf", "doc", "docx", "xls", "xlsx"]

# 制限値
MAX_IMAGES = 20
MAX_DOCUMENTS = 5
MAX_IMAGE_SIZE_BYTES = int(3.75 * 1024 * 1024)  # 3.75MB
MAX_DOCUMENT_SIZE_BYTES = int(4.5 * 1024 * 1024)  # 4.5MB

logger = logging.getLogger(__name__)


class FileValidationError(ValueError):
    """ファイルバリデーションエラー"""

    pass


def get_file_extension(filename: str) -> str:
    """ファイルの拡張子を取得（小文字・ドットなし）"""
    parts = filename.rsplit(".", 1)
    if len(parts) > 1:
        return parts[1].lower()
    return ""


def _decode_text(file_bytes: bytes) -> str:
    """テキストファイルのバイト列をデコードする。"""
    try:
        return file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return file_bytes.decode("shift_jis", errors="replace")


def process_files(files_input: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    添付ファイルを処理して llm_client.invoke_chat 用のコンテンツブロックに変換

    入力形式（源内Webからのリクエスト形式、元実装と同一）:
        [
            {
                "key": "group_id",
                "files": [
                    {"filename": "doc.txt", "content": "base64..."}
                ]
            }
        ]

    出力形式:
        [
            {"text": "【添付ファイル: doc.txt】\\n..."},
            {"image_url": {"url": "data:image/png;base64,..."}}
        ]

    Raises:
        FileValidationError: バリデーションエラー
    """
    content_blocks = []
    image_count = 0
    document_count = 0

    if not files_input or not isinstance(files_input, list):
        return content_blocks

    for group in files_input:
        if not isinstance(group, dict) or "files" not in group:
            logger.warning(f"Invalid file group format: {group}")
            continue

        files = group.get("files", [])
        if not isinstance(files, list):
            continue

        for file_item in files:
            if not isinstance(file_item, dict):
                continue

            filename = file_item.get("filename", "")
            content_base64 = file_item.get("content", "")

            if not filename or not content_base64:
                logger.warning("File missing filename or content, skipping")
                continue

            ext = get_file_extension(filename)

            try:
                file_bytes = base64.b64decode(content_base64)
            except Exception as e:
                raise FileValidationError(f"Failed to decode file '{filename}': {str(e)}") from e

            file_size = len(file_bytes)

            # テキスト系ドキュメントの処理
            if ext in SUPPORTED_TEXT_FORMATS:
                if file_size > MAX_DOCUMENT_SIZE_BYTES:
                    raise FileValidationError(
                        f"Document '{filename}' exceeds the size limit of "
                        f"{MAX_DOCUMENT_SIZE_BYTES / 1024 / 1024:.2f} MB"
                    )

                document_count += 1
                if document_count > MAX_DOCUMENTS:
                    raise FileValidationError(f"Number of documents exceeds the limit of {MAX_DOCUMENTS}")

                text = _decode_text(file_bytes)
                content_blocks.append({"text": f"【添付ファイル: {filename}】\n{text}"})
                logger.debug(f"Processed document: {filename} ({file_size} bytes)")

            # 画像形式の処理
            elif ext in SUPPORTED_IMAGE_FORMATS:
                if file_size > MAX_IMAGE_SIZE_BYTES:
                    raise FileValidationError(
                        f"Image '{filename}' exceeds the size limit of {MAX_IMAGE_SIZE_BYTES / 1024 / 1024:.2f} MB"
                    )

                image_count += 1
                if image_count > MAX_IMAGES:
                    raise FileValidationError(f"Number of images exceeds the limit of {MAX_IMAGES}")

                mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"
                content_blocks.append(
                    {"image_url": {"url": f"data:{mime};base64,{content_base64}"}}
                )
                logger.debug(f"Processed image: {filename} ({file_size} bytes)")

            elif ext in UNSUPPORTED_DOCUMENT_FORMATS:
                logger.warning(
                    f"File type '{ext}' is not supported in this deployment "
                    f"(text extraction not implemented). Skipping {filename}."
                )

            else:
                logger.warning(f"Unsupported file type '{ext}' for file {filename}. Skipping.")

    logger.info(f"Processed {document_count} documents and {image_count} images")
    return content_blocks


def truncate_files_for_logging(inputs: dict[str, Any], max_length: int = 2048) -> dict[str, Any]:
    """ログ出力用にファイル内容をトランケートする（元実装と同一）。"""
    if "files" not in inputs or not isinstance(inputs["files"], list):
        return inputs

    truncated_inputs = copy.deepcopy(inputs)

    for group in truncated_inputs.get("files", []):
        if not isinstance(group, dict) or "files" not in group:
            continue

        for file_item in group.get("files", []):
            if not isinstance(file_item, dict):
                continue

            content = file_item.get("content", "")
            if isinstance(content, str) and len(content) > max_length:
                file_item["content"] = content[:max_length] + "...[TRUNCATED]"

    return truncated_inputs
