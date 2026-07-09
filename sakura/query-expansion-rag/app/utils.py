import logging
import re
import sys
import traceback


def convertToArray(array_string: str) -> list[str]:  # noqa: N802
    """
    文字列の入力から角括弧[]で囲まれた項目をリストに変換する関数。
    ネストされた括弧は考慮されず、最も外側の括弧のみが処理される。
    各項目内の改行で区切られた要素は別々の項目として扱われる。

    :param array_string: リストを表現した文字列
    :raises Exception: 予期しないエラーが発生した場合
    """

    def clean_string(item):
        # 除去したい文字のマッピングを作成
        remove_chars = "\"',"
        trans_table = str.maketrans("", "", remove_chars)
        return item.translate(trans_table).strip()

    try:
        # 正規表現パターン
        pattern = r"\[([^\]]+)\]"

        # 正規表現で一致する部分を抽出
        matches = re.findall(pattern, array_string)
        if not matches:
            raise ValueError("No matches found in the input")

        # 各マッチを改行で分割し、フラットなリストに変換
        return [clean_string(item) for match in matches for item in match.split("\n") if item.strip()]

    except Exception as e:
        error_message = f"An unexpected error occurred in convertToArray: {str(e)}\n"
        error_message += "Stack trace:\n"
        error_message += "".join(traceback.format_tb(sys.exc_info()[2]))
        raise Exception(error_message) from e


def replacePlaceholders(text: str, mapping: dict) -> str:  # noqa: N802
    """
    文字列中の {{key}} プレースホルダを、mapping に含まれる値に置換する関数。

    Args:
        text (str): 元の文字列。例: "Hello, {{ name }}!"
        mapping (dict): プレースホルダのキーと置換する値の辞書。例: {"name": "World"}

    Returns:
        str: プレースホルダが置換された文字列。
    """
    # 正規表現パターン。余分な空白を考慮して \s* を追加。
    pattern = re.compile(r"{{\s*(.*?)\s*}}")

    # 置換時のコールバック関数
    def repl(match: re.Match) -> str:
        key = match.group(1)
        # mappingにキーが存在すればその値で置換、無ければプレースホルダ自体をそのまま返す
        return str(mapping.get(key, match.group(0)))

    return pattern.sub(repl, text)


def handleException(e: Exception, logger: logging.Logger = None) -> None:  # noqa: N802
    """
    例外発生時に詳細な情報を出力するための汎用関数。
    """
    exc_type, exc_value, exc_tb = sys.exc_info()
    stack_trace = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
    message = (
        f"--- Exception Occurred ---\nType      : {exc_type.__name__}\nMessage   : {str(e)}\nStackTrace:\n{stack_trace}"
    )
    if logger is not None:
        logger.error(message)
    else:
        print(message, file=sys.stderr)
