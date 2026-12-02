"""NAVER API HUB 뉴스 검색에서 제목·요약·원문 링크·게시 시각을 받는다(#209).

기사 원문은 요청하지 않는다. 요약은 API가 준 description(검색 발췌)을 300자 이내로 정제한 것이다.
원문 URL은 언론사 원문(originallink)을 우선하고 없으면 네이버 뉴스 링크를 쓴다.
"""

from email.utils import parsedate_to_datetime
import json

from pydantic import ValidationError

from robo_advisor.config import get_settings
from robo_advisor.research.documents import RawDocument, SourceKind
from robo_advisor.research.sources.http import (
    NAVER_API_HUB_HOST,
    CollectionResult,
    NaverNewsQuery,
    PoliteClient,
    SkippedItem,
    SourceError,
    clean_text,
)

NEWS_URL = f"https://{NAVER_API_HUB_HOST}/search/v1/news"


class NaverNewsAdapter:
    def __init__(self, client: PoliteClient):
        self.client = client

    def fetch(self, search: NaverNewsQuery) -> CollectionResult:
        settings = get_settings()
        keys = (settings.naver_api_hub_client_id, settings.naver_api_hub_client_secret)
        if any(key is None or not key.get_secret_value().strip() for key in keys):
            raise SourceError("NAVER API HUB keys are not configured")
        client_id, secret = (key.get_secret_value() for key in keys)
        for value in (client_id, secret):
            self.client.register_secret(value)
        first_log = len(self.client.request_logs)
        response = self.client.get(
            NEWS_URL,
            params={"query": search.query, "display": search.display, "sort": "date"},
            headers={"X-NCP-APIGW-API-KEY-ID": client_id, "X-NCP-APIGW-API-KEY": secret},
        )
        try:
            items = json.loads(response.content)["items"]
            if not isinstance(items, list):
                raise ValueError
        except (ValueError, KeyError, TypeError):
            raise SourceError("invalid NAVER news response", self.client.request_logs) from None
        documents, skipped = [], []
        for item in items:
            link = (
                str(item.get("originallink") or item.get("link") or "")
                if isinstance(item, dict)
                else ""
            )
            if not link:
                skipped.append(SkippedItem(None, "missing_link"))
                continue
            try:
                published = parsedate_to_datetime(str(item.get("pubDate", "")))
            except (TypeError, ValueError, OverflowError):
                skipped.append(SkippedItem(None, "invalid_pubdate"))
                continue
            if published.tzinfo is None or published.utcoffset() is None:
                skipped.append(SkippedItem(None, "pubdate_timezone_missing"))
                continue
            try:
                documents.append(
                    RawDocument(
                        source=SourceKind.NAVER_NEWS,
                        source_name="naver_news",
                        source_id=None,
                        title=self.client.redact(clean_text(str(item.get("title", "")))),
                        summary=self.client.safe_summary(str(item.get("description", ""))),
                        url=self.client.public_url(link),
                        published_at=published,
                        fetched_at=response.received_at,
                        related_assets=tuple(
                            self.client.redact(asset) for asset in search.related_assets
                        ),
                    )
                )
            except (ValidationError, ValueError, SourceError):
                skipped.append(SkippedItem(None, "invalid_document"))
        return CollectionResult(
            tuple(documents), self.client.request_logs[first_log:], tuple(skipped)
        )
