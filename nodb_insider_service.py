import os
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import requests
from loguru import logger

from config import INSIDER_API_KEY, INSIDER_API_URL, BATCH_SIZE


class InsiderClient:
    """HTTP client for the Insider API without any database dependencies."""

    def __init__(self) -> None:
        self.base_url = INSIDER_API_URL
        self.api_key = INSIDER_API_KEY

    def _make_request(self, endpoint: str, params: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        if params is None:
            params = {}
        params["key"] = self.api_key
        try:
            if endpoint == "/api/activities/find":
                response = requests.post(f"{self.base_url}{endpoint}", params=params)
            else:
                response = requests.get(f"{self.base_url}{endpoint}", params=params)
            response.raise_for_status()
            payload = response.json()
            logger.debug(f"API response for {endpoint}: {payload}")
            return payload
        except requests.exceptions.RequestException as exc:
            logger.error(f"API request error for {endpoint}: {exc}")
            return None

    def get_employees(self) -> List[Dict[str, Any]]:
        """Return a lightweight list of employees as dictionaries."""
        resp = self._make_request("/api/users/find")
        if not resp or "data" not in resp:
            return []
        return resp["data"]

    def get_screenshots(
        self,
        user_id: str,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        if not start_date:
            start_date = datetime.now() - timedelta(days=1)
        if not end_date:
            end_date = datetime.now()
        params: Dict[str, Any] = {
            "usersId": user_id,
            "startDate": start_date.strftime("%Y-%m-%d %H:%M:%S"),
            "endDate": end_date.strftime("%Y-%m-%d %H:%M:%S"),
            "type": "screen",
            "limit": limit or BATCH_SIZE,
        }
        logger.info(f"Requesting screenshots for user {user_id} with {params}")
        resp = self._make_request("/api/activities/find", params)
        if not resp or "data" not in resp:
            logger.error("Empty or malformed API response for screenshots")
            return []
        screenshots = resp["data"]
        logger.info(f"Fetched {len(screenshots)} screenshots for user {user_id}")
        return screenshots

    def download_screenshot(self, file_id: str, save_path: str) -> bool:
        """Download screenshot binary to the given file path."""
        try:
            response = requests.get(
                f"{self.base_url}/api/resources/get",
                params={"id": file_id, "key": self.api_key},
                stream=True,
            )
            response.raise_for_status()
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
            return True
        except Exception as exc:
            logger.error(f"Failed to download screenshot {file_id}: {exc}")
            return False



