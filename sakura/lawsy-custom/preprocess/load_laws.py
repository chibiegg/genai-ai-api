"""e-Gov 法令標準 XML を解析して PostgreSQL に投入するスクリプト。

BigQuery 版の load_to_bq.py + 01_update_dwh.sql + 02_rebuild_app_layer.sql（ステップ1,2）に相当。
XML 解析ロジックは BigQuery 版と同一。投入先が PostgreSQL の
laws_articles / laws_master テーブルに変わり、最新版判定は upsert で行う。

Usage:
    DATABASE_URL=postgresql://... python3 load_laws.py <source_directory>

投入後、法令名の埋め込みは build_embeddings.py で計算する。
"""

import os
import sys
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, as_completed

import psycopg
from tqdm import tqdm

PROCESSED_FILES_LOG = ".processed_files.log"


def get_raw_text(element):
    if element is None:
        return ""
    return "".join(element.itertext()).strip()


def format_article_text(article_element):
    if article_element is None:
        return ""

    lines = []

    def get_full_text(element):
        if element is None:
            return ""
        return "".join(element.itertext()).strip()

    indent_map = {
        "Article": 0,  # Base level
        "Paragraph": 1,
        "Item": 2,
        "Subitem1": 3,
        "Subitem2": 4,
        "Subitem3": 5,
        "Subitem4": 6,
        "Subitem5": 7,
        "Subitem6": 8,
        "Subitem7": 9,
        "Subitem8": 10,
        "Subitem9": 11,
        "Subitem10": 12,
        "List": 2,
        "Table": 2,
    }

    title_tags = [f"Subitem{i}Title" for i in range(1, 11)] + [
        "ArticleCaption",
        "ArticleTitle",
        "ParagraphNum",
        "ItemTitle",
    ]
    sentence_tags = [f"Subitem{i}Sentence" for i in range(1, 11)] + [
        "ParagraphSentence",
        "ItemSentence",
    ]

    def recursive_format(element, level):
        is_structural_node = element.tag in indent_map
        if is_structural_node:
            parts = []
            title_elements = [el for el in element if el.tag in title_tags]
            sentence_elements = [el for el in element if el.tag in sentence_tags]

            parts.extend(get_full_text(el) for el in title_elements)
            parts.extend(get_full_text(el) for el in sentence_elements)

            if parts:
                lines.append("　" * level + "　".join(parts))

        child_level = level + 1 if is_structural_node else level

        for child in element:
            if child.tag in title_tags or child.tag in sentence_tags:
                continue

            if child.tag not in indent_map:
                child_text = get_full_text(child)
                if child_text:
                    lines.append("　" * child_level + child_text)
            else:
                recursive_format(child, child_level)

    recursive_format(article_element, 0)
    return "\n".join(lines)


def parse_law_xml(xml_file):
    tree = ET.parse(xml_file)
    root = tree.getroot()

    law_title = get_raw_text(root.find(".//LawTitle"))
    law_num = get_raw_text(root.find(".//LawNum"))

    chunks = []

    def process_article(article, provision_prefix):
        if article.get("Delete") == "true":
            return

        article_num = article.get("Num")
        unique_anchor = f"{provision_prefix}_Article_{article_num}"

        egov_anchor = None
        if provision_prefix == "Main":
            egov_anchor = f"Mp-At_{article_num.replace('_', '_')}"

        content = format_article_text(article)
        article_caption = get_raw_text(article.find("ArticleCaption"))
        first_paragraph = article.find(".//Paragraph")
        first_paragraph_text = (
            get_raw_text(first_paragraph.find(".//ParagraphSentence"))
            if first_paragraph is not None
            else ""
        )
        article_summary = article_caption or first_paragraph_text

        chunks.append(
            {
                "law_num": law_num,
                "law_title": law_title,
                "unique_anchor": unique_anchor,
                "anchor": egov_anchor,
                "content": content,
                "article_summary": article_summary,
            }
        )

    # 1. Process Main Provision Articles
    for article in root.findall(".//MainProvision//Article"):
        process_article(article, "Main")

    # 2. Process Original Supplementary Provision Articles
    for suppl_provision in root.findall(".//SupplProvision"):
        if "AmendLawNum" in suppl_provision.attrib:
            continue
        for article in suppl_provision.findall(".//Article"):
            process_article(article, "Suppl")

    return chunks


def process_file(file_path):
    try:
        law_id = os.path.splitext(os.path.basename(file_path))[0]
        tree = ET.parse(file_path)
        xml_root = tree.getroot()

        era = xml_root.get("Era")
        year_str = xml_root.get("Year")
        year = int(year_str) if year_str and year_str.isdigit() else 0

        law_type = xml_root.get("LawType")
        promulgate_month_str = xml_root.get("PromulgateMonth")
        promulgate_day_str = xml_root.get("PromulgateDay")
        promulgate_month = (
            int(promulgate_month_str)
            if promulgate_month_str and promulgate_month_str.isdigit()
            else 1
        )
        promulgate_day = (
            int(promulgate_day_str) if promulgate_day_str and promulgate_day_str.isdigit() else 1
        )

        if era == "Meiji":
            gregorian_year = 1867 + year
        elif era == "Taisho":
            gregorian_year = 1911 + year
        elif era == "Showa":
            gregorian_year = 1925 + year
        elif era == "Heisei":
            gregorian_year = 1988 + year
        elif era == "Reiwa":
            gregorian_year = 2018 + year
        else:
            gregorian_year = year

        promulgate_date = f"{gregorian_year:04d}-{promulgate_month:02d}-{promulgate_day:02d}"

        article_chunks = parse_law_xml(file_path)

        rows = [
            (
                law_id,
                chunk["law_num"],
                chunk["law_title"],
                chunk["unique_anchor"],
                chunk["anchor"],
                chunk["content"],
                chunk["article_summary"],
                era,
                year,
                law_type,
                promulgate_date,
            )
            for chunk in article_chunks
        ]
        return rows, file_path
    except Exception as e:
        print(f"ERROR: Error processing file {file_path}: {e}", file=sys.stderr)
        return [], file_path


UPSERT_ARTICLE_SQL = """
INSERT INTO laws_articles (
    law_id, law_num, law_title, unique_anchor, anchor,
    content, article_summary, era, year, law_type, promulgate_date
) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (law_num, unique_anchor) DO UPDATE SET
    law_id = EXCLUDED.law_id,
    law_title = EXCLUDED.law_title,
    anchor = EXCLUDED.anchor,
    content = EXCLUDED.content,
    article_summary = EXCLUDED.article_summary,
    era = EXCLUDED.era,
    year = EXCLUDED.year,
    law_type = EXCLUDED.law_type,
    promulgate_date = EXCLUDED.promulgate_date,
    load_timestamp = now()
WHERE EXCLUDED.promulgate_date >= laws_articles.promulgate_date
"""

# 法令マスタ: 最新の公布日の law_title を保持する。
# タイトルが変わった場合は埋め込みを NULL にして build_embeddings.py で再計算させる。
UPSERT_MASTER_SQL = """
INSERT INTO laws_master (law_num, law_title, promulgate_date)
VALUES (%s, %s, %s)
ON CONFLICT (law_num) DO UPDATE SET
    law_title = EXCLUDED.law_title,
    promulgate_date = EXCLUDED.promulgate_date,
    law_title_embedding = CASE
        WHEN laws_master.law_title IS DISTINCT FROM EXCLUDED.law_title THEN NULL
        ELSE laws_master.law_title_embedding
    END
WHERE EXCLUDED.promulgate_date >= laws_master.promulgate_date
   OR laws_master.promulgate_date IS NULL
"""


def apply_schema(conn):
    """schema.sql を適用してテーブルを作成する（存在すれば何もしない）。"""
    schema_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "schema.sql")
    with open(schema_path, encoding="utf-8") as f:
        conn.execute(f.read())
    conn.commit()


def load_laws(database_url, source_directory):
    processed_files = set()
    if os.path.exists(PROCESSED_FILES_LOG):
        with open(PROCESSED_FILES_LOG) as f:
            processed_files = set(f.read().splitlines())

    files_to_process = []
    for root_dir, _, files in os.walk(source_directory):
        for file in files:
            if file.endswith(".xml"):
                file_path = os.path.join(root_dir, file)
                if file_path not in processed_files:
                    files_to_process.append(file_path)

    if not files_to_process:
        print("INFO: No new files to process.", file=sys.stderr)
        return

    with psycopg.connect(database_url) as conn:
        apply_schema(conn)

        total_rows = 0
        with ProcessPoolExecutor() as executor:
            future_to_file = {
                executor.submit(process_file, file_path): file_path
                for file_path in files_to_process
            }

            with conn.cursor() as cur:
                for future in tqdm(
                    as_completed(future_to_file),
                    total=len(files_to_process),
                    desc="Processing files",
                ):
                    rows, _ = future.result()
                    if not rows:
                        continue
                    cur.executemany(UPSERT_ARTICLE_SQL, rows)

                    # 法令マスタは law_num 単位で1回のみ upsert
                    first = rows[0]
                    law_num, law_title, promulgate_date = first[1], first[2], first[10]
                    cur.execute(UPSERT_MASTER_SQL, (law_num, law_title, promulgate_date))
                    total_rows += len(rows)

        conn.commit()

    print(f"INFO: Loaded {total_rows} article rows into laws_articles.", file=sys.stderr)

    with open(PROCESSED_FILES_LOG, "a") as log_file:
        for file_path in files_to_process:
            log_file.write(f"{file_path}\n")

    print(
        "INFO: Done. Next, run build_embeddings.py to compute law title embeddings.",
        file=sys.stderr,
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: DATABASE_URL=postgresql://... python3 load_laws.py <source_directory>", file=sys.stderr)
        sys.exit(1)

    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        print("ERROR: DATABASE_URL environment variable must be set.", file=sys.stderr)
        sys.exit(1)

    load_laws(database_url, sys.argv[1])
