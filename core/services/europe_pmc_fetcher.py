import gzip
import json
import re
import time
import urllib.parse
import urllib.request


class EuropePMCFetcher:
    """Consulta a API REST do Europe PMC em JSON (com gzip e cache em memória)."""

    BASE_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
    HTML_TAG_RE = re.compile(r"<[^>]+>")
    _CACHE: dict[str, tuple[float, list[dict]]] = {}
    _TTL_SECONDS = 1800
    _MAX_CACHE = 80

    def search(self, query: str, limit: int = 40, timeout: int = 10) -> tuple[list[dict], bool]:
        clean_query = (query or "").strip()
        if not clean_query:
            return [], True

        page_size = min(max(int(limit), 10), 40)
        cache_key = f"{clean_query.lower()}::{page_size}"
        now = time.time()

        entry = self._CACHE.get(cache_key)
        if entry and (now - entry[0]) <= self._TTL_SECONDS:
            return [dict(item) for item in entry[1]], True

        epmc_query = f"TITLE_ABS:({clean_query}) AND HAS_ABSTRACT:y"
        params = urllib.parse.urlencode(
            {
                "query": epmc_query,
                "format": "json",
                "resultType": "core",
                "pageSize": page_size,
            }
        )
        url = f"{self.BASE_URL}?{params}"
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "PortfolioResearchAnalyzer/3.3",
                "Accept-Encoding": "gzip",
            },
        )

        with urllib.request.urlopen(req, timeout=timeout) as response:
            raw_bytes = response.read()
            if response.headers.get("Content-Encoding", "").lower() == "gzip":
                raw_bytes = gzip.decompress(raw_bytes)
            payload = json.loads(raw_bytes.decode("utf-8"))

        results = payload.get("resultList", {}).get("result", [])
        articles = []

        for item in results:
            raw_abstract = item.get("abstractText") or ""
            clean_abstract = re.sub(
                r"\s+", " ", self.HTML_TAG_RE.sub(" ", raw_abstract)
            ).strip()
            if not clean_abstract:
                continue

            pmid = str(item.get("pmid") or "").strip()
            pmcid = str(item.get("pmcid") or "").strip()
            ext_id = str(item.get("id") or pmid or pmcid).strip()
            source = str(item.get("source") or "MED").strip()
            doi = str(item.get("doi") or "").strip()
            year_str = str(item.get("pubYear") or "2025").strip()
            is_oa = str(item.get("isOpenAccess") or "").upper() == "Y"

            if pmcid:
                article_url = f"https://europepmc.org/article/PMC/{pmcid}"
            else:
                article_url = f"https://europepmc.org/article/{source}/{ext_id}"

            articles.append(
                {
                    "pmid": pmid or ext_id,
                    "pmcid": pmcid,
                    "doi": doi,
                    "source": source,
                    "provider": "Europe PMC",
                    "title": (item.get("title") or "").strip(),
                    "abstract": clean_abstract,
                    "year": int(year_str) if year_str.isdigit() else 2025,
                    "cited_by": int(item.get("citedByCount") or 0),
                    "is_open_access": is_oa or bool(pmcid) or source == "PPR",
                    "url": article_url,
                }
            )

        if len(self._CACHE) >= self._MAX_CACHE:
            self._CACHE.clear()
        self._CACHE[cache_key] = (now, articles)

        return [dict(item) for item in articles], False


class ArticleDeduplicator:
    """
    Remove duplicatas entre PubMed e Europe PMC (por PMID, DOI ou título normalizado)
    e mantém sempre o registro de acesso mais simples (Acesso Aberto / PMC / Europe PMC).
    """

    NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")

    def deduplicate(self, articles: list[dict]) -> tuple[list[dict], dict]:
        kept: list[dict] = []
        index_by_key: dict[str, int] = {}
        duplicates_removed = 0

        for raw in articles:
            art = dict(raw)
            art.setdefault("provider", "PubMed")
            art.setdefault("is_open_access", False)
            art.setdefault("cited_by", 0)
            if not art.get("url") and art.get("pmid"):
                art["url"] = f"https://pubmed.ncbi.nlm.nih.gov/{art['pmid']}/"

            keys = self._build_keys(art)
            existing_pos = None
            for k in keys:
                if k in index_by_key:
                    existing_pos = index_by_key[k]
                    break

            if existing_pos is None:
                pos = len(kept)
                kept.append(art)
                for k in keys:
                    index_by_key[k] = pos
            else:
                duplicates_removed += 1
                current = kept[existing_pos]
                winner = self._choose_simpler_access(current, art)
                kept[existing_pos] = winner
                for k in self._build_keys(winner):
                    index_by_key[k] = existing_pos

        open_access_count = sum(1 for a in kept if a.get("is_open_access"))
        pubmed_kept = sum(1 for a in kept if a.get("provider") == "PubMed")
        epmc_kept = sum(1 for a in kept if a.get("provider") == "Europe PMC")

        stats = {
            "total_input": len(articles),
            "duplicates_removed": duplicates_removed,
            "final_count": len(kept),
            "open_access_count": open_access_count,
            "pubmed_kept": pubmed_kept,
            "epmc_kept": epmc_kept,
        }
        return kept, stats

    def _build_keys(self, art: dict) -> list[str]:
        keys = []
        pmid = str(art.get("pmid") or "").strip()
        if pmid.isdigit():
            keys.append(f"pmid:{pmid}")

        doi = str(art.get("doi") or "").strip().lower()
        if doi:
            keys.append(f"doi:{doi}")

        title = (art.get("title") or "").strip().lower()
        norm_title = self.NON_ALNUM_RE.sub("", title)[:100]
        if len(norm_title) >= 20:
            keys.append(f"title:{norm_title}")

        return keys

    def _choose_simpler_access(self, art_a: dict, art_b: dict) -> dict:
        score_a = self._access_score(art_a)
        score_b = self._access_score(art_b)
        winner, loser = (art_a, art_b) if score_a >= score_b else (art_b, art_a)

        merged = dict(winner)
        for field in ("pmid", "pmcid", "doi"):
            if not merged.get(field) and loser.get(field):
                merged[field] = loser[field]
        if len(loser.get("abstract", "")) > len(merged.get("abstract", "")) + 80:
            merged["abstract"] = loser["abstract"]
        return merged

    @staticmethod
    def _access_score(art: dict) -> float:
        score = 0.0
        if art.get("is_open_access"):
            score += 4.0
        if art.get("pmcid"):
            score += 3.0
        if art.get("source") == "PPR":
            score += 2.5
        if art.get("provider") == "Europe PMC":
            score += 1.0
        if len(art.get("abstract") or "") > 100:
            score += 1.0
        if int(art.get("cited_by") or 0) > 0:
            score += 0.5
        return score
