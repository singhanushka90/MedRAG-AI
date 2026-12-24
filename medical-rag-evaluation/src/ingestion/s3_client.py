import boto3
import os
from pathlib import Path

AWS_REGION="ap-southeast-2"
BUCKET_NAME="cloudrag-rag-docs-2026-4827"
S3_PREFIX="documents/"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOWNLOAD_DIRECTORY = PROJECT_ROOT / "data" / "temp"


def get_s3_client():
    return boto3.client(
        "s3",
        region_name=AWS_REGION
    )

def test_s3_connection():
    try:
        s3=get_s3_client()
        response=s3.list_objects_v2(
            Bucket=BUCKET_NAME,
            Prefix=S3_PREFIX,
            MaxKeys=5
        )
        print("S3 Connection Successful !")
        for obj in response.get("Contents",[]):
            print(obj["Key"])
    except Exception as e:
        print(f"S3 Connection Failed {e}")


def download_pdf_from_s3(object_key: str):
    s3 = get_s3_client()

    DOWNLOAD_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True
    )

    filename = Path(object_key).name
    local_path = DOWNLOAD_DIRECTORY / filename
    etag_path = local_path.with_suffix(".pdf.etag")

    metadata = get_s3_object_metadata(object_key)
    current_etag = metadata["etag"]

    if local_path.exists() and etag_path.exists():
        saved_etag = etag_path.read_text().strip()

        if saved_etag == current_etag:
            print(f"Using existing file: {filename}")
            return local_path

    s3.download_file(
        BUCKET_NAME,
        object_key,
        str(local_path)
    )

    etag_path.write_text(current_etag)

    print(f"Downloaded latest file: {filename}")

    return local_path


def get_s3_object_metadata(object_key: str):
    s3 = get_s3_client()

    response = s3.head_object(
        Bucket=BUCKET_NAME,
        Key=object_key
    )

    return {
        "last_modified": response["LastModified"],
        "content_length": response["ContentLength"],
        "etag": response["ETag"]
    }

if __name__=="__main__":
    downloaded_path=download_pdf_from_s3("documents/A_Brief_Introduction_To_AI.pdf")
    print("Local file Path:", downloaded_path)