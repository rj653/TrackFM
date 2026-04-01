# -*- coding: utf-8 -*-
import base64
import logging
import os
from datetime import datetime
from itertools import islice

import oss2
import requests
from dotenv import load_dotenv

# Load .env from current working directory if present.
load_dotenv()


def upload_image_to_github(token, repo_owner, repo_name, image_path, branch="main"):
    with open(image_path, "rb") as file:
        image_data = file.read()

    encoded_image = base64.b64encode(image_data).decode("utf-8")

    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    filename = f"image_{timestamp}.{image_path.split('.')[-1]}"
    url = f"https://api.github.com/repos/{repo_owner}/{repo_name}/contents/{filename}"
    headers = {
        "Authorization": f"token {token}",
        "Accept": "application/vnd.github.v3+json",
    }
    data = {
        "message": f"Upload image {filename}",
        "content": encoded_image,
        "branch": branch,
    }
    response = requests.put(url, json=data, headers=headers)
    if response.status_code == 201:
        raw_url = f"https://raw.githubusercontent.com/{repo_owner}/{repo_name}/{branch}/{filename}"
        return raw_url
    else:
        raise Exception(f"Failed to upload image: {response.text}")


class OssManager:
    def __init__(self):
        # Load GitHub configuration from environment variables
        self.github_token = os.getenv("GITHUB_TOKEN")
        self.owner = os.getenv("GITHUB_OWNER")
        self.repo = os.getenv("GITHUB_REPO")

        if not self.github_token:
            raise ValueError(
                "GITHUB_TOKEN environment variable is not set. "
                "Please set it via environment or .env file."
            )
        if not self.owner or not self.repo:
            raise ValueError(
                "GITHUB_OWNER and GITHUB_REPO must be set via environment or .env file."
            )

        self.endpoint = "https://oss-cn-hangzhou.aliyuncs.com"
        self.region = "cn-hangzhou"
        # Default Bucket name
        self.bucket_name = "ant-aie"
        # self.bucket = oss2.Bucket(self.auth,
        #                           self.endpoint,
        #                           self.bucket_name,
        #                           region=self.region)

    def upload_file(self, object_name, data):
        del object_name  # kept for backward-compatible call sites
        try:
            raw_url = upload_image_to_github(
                self.github_token, self.owner, self.repo, data
            )
            return raw_url
        except oss2.exceptions.OssError as e:
            logging.error(f"Failed to upload file: {e}")
            raise e

    def download_file(self, object_name):
        try:
            file_obj = self.bucket.get_object(object_name)
            content = file_obj.read().decode("utf-8")
            logging.info("File content:")
            logging.info(content)
            return content
        except oss2.exceptions.OssError as e:
            logging.error(f"Failed to download file: {e}")
            raise e

    def list_objects(self):
        try:
            objects = list(islice(oss2.ObjectIterator(self.bucket), 10))
            for obj in objects:
                logging.info(obj.key)
            return [obj.key for obj in objects]
        except oss2.exceptions.OssError as e:
            logging.error(f"Failed to list objects: {e}")
            raise e

    def delete_objects(self):
        try:
            objects = list(islice(oss2.ObjectIterator(self.bucket), 100))
            if objects:
                for obj in objects:
                    self.bucket.delete_object(obj.key)
                    logging.info(f"Deleted object: {obj.key}")
            else:
                logging.info("No objects to delete")
        except oss2.exceptions.OssError as e:
            logging.error(f"Failed to delete objects: {e}")
            raise e

    def delete_bucket(self):
        try:
            self.bucket.delete_bucket()
            logging.info("Bucket deleted successfully")
        except oss2.exceptions.OssError as e:
            logging.error(f"Failed to delete bucket: {e}")
            raise e


