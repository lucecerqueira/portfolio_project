import json
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from sklearn.decomposition import NMF, PCA, TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer


ACADEMIC_STOPWORDS = sorted(
    set(ENGLISH_STOP_WORDS).union(
        {
            "abstract", "aim", "aimed", "aims", "also", "although", "among", "analyses",
            "analysis", "analyze", "analyzed", "approach", "approaches", "associated",
            "association", "background", "based", "between", "case", "cases", "clinical",
            "compared", "comparison", "conclusion", "conclusions", "context", "control",
            "controls", "current", "data", "demonstrated", "determined", "developed",
            "different", "discussion", "effect", "effects", "evaluated", "evaluation",
            "evidence", "examined", "findings", "found", "group", "groups", "high",
            "higher", "however", "identified", "important", "include", "included",
            "including", "increase", "increased", "index", "individual", "individuals",
            "investigate", "investigated", "level", "levels", "low", "lower", "main",
            "may", "mean", "measure", "measured", "measurements", "method", "methods",
            "model", "models", "months", "new", "number", "objective", "objectives",
            "observed", "obtained", "paper", "parameter", "parameters", "participant",
            "participants", "patient", "patients", "performed", "population", "potential",
            "present", "presented", "previous", "proposed", "provide", "provided",
            "purpose", "rate", "rates", "ratio", "related", "relationship", "report",
            "reported", "respectively", "result", "results", "sample", "samples",
            "score", "scores", "show", "showed", "shown", "significant", "significantly",
            "similar", "standard", "statistical", "studies", "study", "subject",
            "subjects", "suggest", "suggested", "table", "test", "tests", "time",
            "total", "two", "use", "used", "useful", "using", "value", "values",
            "variable", "variables", "versus", "vs", "well", "within", "work", "year",
            "years",
        }
    )
)


METHOD_DIMENSIONS = [
    (
        "prospectivo",
        "Ensaio / Prospectivo",
        re.compile(
            r"\b(randomi[sz]ed|clinical trial|rct|prospective|longitudinal|cohort|follow-?up)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "validacao",
        "Validação Externa",
        re.compile(
            r"\b(external validation|multicent(?:er|re)|multi-cent(?:er|re)|independent cohort|real-world|generali[sz]ability)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "ia_preditiva",
        "IA / Preditivo",
        re.compile(
            r"\b(machine learning|deep learning|neural network|convolutional|random forest|xgboost|artificial intelligence|classifier|predictive model|support vector)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "revisao",
        "Revisão / Meta",
        re.compile(
            r"\b(systematic review|meta-?analysis|scoping review|umbrella review)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "desfecho",
        "Desfecho / Prognóstico",
        re.compile(
            r"\b(mortality|survival|prognos(?:is|tic)|clinical outcome|outcomes|readmission|adverse event|risk stratification)\b",
            re.IGNORECASE,
        ),
    ),
]


GAP_SENTENCE_REGEX = re.compile(
    r"\b("
    r"further (?:studies|research|investigation|work|validation)"
    r"|remains? (?:unclear|unknown|elusive|controversial|to be|poorly understood|limited)"
    r"|limited (?:data|evidence|studies|information|knowledge)"
    r"|lack of (?:data|evidence|studies|consensus|validation)"
    r"|not (?:yet )?(?:well |fully )?understood"
    r"|future (?:studies|research|work|investigations)"
    r"|warrants? further"
    r"|little is known"
    r"|scarce|unexplored|knowledge gap|research gap"
    r")\b",
    re.IGNORECASE,
)


class LocalEnvConfig:
    """Lê variáveis opcionais de .env.local (ignorado no Git) sem afetar produção."""

    _loaded = False

    @classmethod
    def get(cls, key: str, default: str = "") -> str:
        if not cls._loaded:
            cls._load_file()
            cls._loaded = True
        return os.environ.get(key, default)

    @classmethod
    def _load_file(cls) -> None:
        base_dir = Path(__file__).resolve().parents[2]
        env_path = base_dir / ".env.local"
        if not env_path.exists():
            return
        try:
            for raw_line in env_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
        except OSError:
            pass


class LocalEmbeddingEngine:
    """
    Encoder Transformer opcional com cache por (modelo, PMID).
    Usa lazy import para não exigir torch/sentence-transformers na Railway.
    """

    _MODEL_CACHE = {}
    _VECTOR_CACHE = {}
    _MAX_VECTOR_CACHE = 800

    def encode(self, articles: list[dict], texts: list[str]) -> tuple[np.ndarray | None, str, bool]:
        if LocalEnvConfig.get("USE_LOCAL_TRANSFORMER", "0") != "1":
            return None, "TF-IDF / NMF / SVD", False

        model_name = LocalEnvConfig.get("LOCAL_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        device = LocalEnvConfig.get("LOCAL_EMBEDDING_DEVICE", "cpu")

        try:
            keys = [f"{model_name}:{a.get('pmid') or hash(t)}" for a, t in zip(articles, texts)]
            missing_indices = [i for i, k in enumerate(keys) if k not in self._VECTOR_CACHE]
            cache_hit_all = len(missing_indices) == 0

            if missing_indices:
                if model_name not in self._MODEL_CACHE:
                    from sentence_transformers import SentenceTransformer

                    self._MODEL_CACHE[model_name] = SentenceTransformer(model_name, device=device)

                model = self._MODEL_CACHE[model_name]
                missing_texts = [texts[i] for i in missing_indices]
                new_vecs = model.encode(
                    missing_texts,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                )

                if len(self._VECTOR_CACHE) + len(missing_indices) > self._MAX_VECTOR_CACHE:
                    self._VECTOR_CACHE.clear()

                for idx, vec in zip(missing_indices, new_vecs):
                    self._VECTOR_CACHE[keys[idx]] = np.asarray(vec, dtype=float)

            stacked = np.vstack([self._VECTOR_CACHE[k] for k in keys])
            return stacked, f"Transformer Local ({model_name})", cache_hit_all
        except Exception:
            return None, "TF-IDF / NMF / SVD (fallback)", False


class LocalOllamaSynthesizer:
    """
    Etapa 2 (assíncrona): refina a síntese executiva via Ollama local.
    Usa keep_alive para evitar recarga do modelo e sem duplo timeout encadeado.
    """

    @staticmethod
    def is_enabled() -> bool:
        return LocalEnvConfig.get("USE_LOCAL_OLLAMA", "0") == "1"

    def synthesize(self, summary_payload: dict) -> tuple[dict | None, str, float]:
        t0 = time.perf_counter()
        if not self.is_enabled():
            return None, "Síntese Estruturada", 0.0

        url = LocalEnvConfig.get("OLLAMA_URL", "http://127.0.0.1:11434/api/generate")
        model_name = LocalEnvConfig.get("OLLAMA_MODEL", "llama3.2:3b")
        prompt = self._build_prompt(summary_payload)

        try:
            body = json.dumps(
                {
                    "model": model_name,
                    "prompt": prompt,
                    "stream": False,
                    "format": "json",
                    "keep_alive": "10m",
                    "options": {
                        "temperature": 0.2,
                        "num_predict": 320,
                    },
                }
            ).encode("utf-8")

            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                raw = json.loads(resp.read().decode("utf-8"))

            parsed = self._parse_json_response(raw.get("response", ""))
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
            if parsed:
                return parsed, f"Ollama Local ({model_name})", elapsed_ms
            return None, "Síntese Estruturada (resposta inválida)", elapsed_ms
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
            return None, "Síntese Estruturada (Ollama indisponível)", elapsed_ms

    @staticmethod
    def _build_prompt(data: dict) -> str:
        compact = json.dumps(data, ensure_ascii=False)
        return (
            "Você é um pesquisador especialista em bibliometria e síntese de evidências científicas. "
            "Analise o resumo JSON abaixo de uma busca no PubMed e responda ESTRITAMENTE em JSON válido "
            "em português brasileiro formal, sem emojis e sem inventar dados fora do JSON.\n"
            "Chaves obrigatórias:\n"
            '{"overview": "2 frases com o panorama geral da literatura", '
            '"spatial_reading": "2 frases explicando a geometria espacial e deslocamento dos vetores", '
            '"priority_gaps": ["Lacuna 1 clara", "Lacuna 2 clara", "Lacuna 3 clara"], '
            '"study_proposal": "2 frases propondo um desenho de estudo concreto para a principal lacuna"}\n'
            f"Dados:\n{compact}"
        )

    @staticmethod
    def _parse_json_response(text: str) -> dict | None:
        cleaned = text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
        try:
            obj = json.loads(cleaned)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
            if not match:
                return None
            try:
                obj = json.loads(match.group(0))
            except json.JSONDecodeError:
                return None

        if not isinstance(obj, dict):
            return None

        overview = str(obj.get("overview", "")).strip()
        spatial = str(obj.get("spatial_reading", "")).strip()
        gaps = obj.get("priority_gaps", [])
        proposal = str(obj.get("study_proposal", "")).strip()

        if not overview or not isinstance(gaps, list):
            return None

        return {
            "overview": overview,
            "spatial_reading": spatial,
            "priority_gaps": [str(g).strip() for g in gaps if str(g).strip()][:4],
            "study_proposal": proposal,
        }


class PubMedAbstractFetcher:
    """Recupera títulos, resumos completos e anos via NCBI E-utilities com cache por PMID."""

    BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    _CACHE: dict[str, tuple[float, dict]] = {}
    _TTL_SECONDS = 1800
    _MAX_CACHE = 600

    def fetch_by_pmids(self, pmids: list[str]) -> tuple[list[dict], bool]:
        clean_pmids = list(
            dict.fromkeys(str(p).strip() for p in pmids if str(p).strip().isdigit())
        )[:150]
        if not clean_pmids:
            return [], True

        now = time.time()
        missing = []
        for pmid in clean_pmids:
            entry = self._CACHE.get(pmid)
            if not entry or (now - entry[0]) > self._TTL_SECONDS:
                missing.append(pmid)

        cache_hit_all = len(missing) == 0

        if missing:
            params = urllib.parse.urlencode(
                {
                    "db": "pubmed",
                    "id": ",".join(missing),
                    "retmode": "xml",
                }
            )
            url = f"{self.BASE_URL}?{params}"
            req = urllib.request.Request(
                url, headers={"User-Agent": "PortfolioResearchAnalyzer/3.1"}
            )
            with urllib.request.urlopen(req, timeout=20) as response:
                xml_data = response.read()

            root = ET.fromstring(xml_data)
            if len(self._CACHE) + len(missing) > self._MAX_CACHE:
                self._CACHE.clear()

            for article_node in root.findall(".//PubmedArticle"):
                pmid_el = article_node.find(".//MedlineCitation/PMID")
                title_el = article_node.find(".//Article/ArticleTitle")
                abstract_nodes = article_node.findall(".//Article/Abstract/AbstractText")

                pmid = pmid_el.text.strip() if pmid_el is not None and pmid_el.text else ""
                title = "".join(title_el.itertext()).strip() if title_el is not None else ""
                abstract = " ".join("".join(n.itertext()).strip() for n in abstract_nodes)
                year = self._extract_year(article_node)

                if pmid:
                    self._CACHE[pmid] = (
                        now,
                        {
                            "pmid": pmid,
                            "title": title,
                            "abstract": abstract,
                            "year": year,
                        },
                    )

        articles = [self._CACHE[p][1] for p in clean_pmids if p in self._CACHE]
        return articles, cache_hit_all

    @staticmethod
    def _extract_year(article_node) -> int:
        year_el = article_node.find(".//Article/Journal/JournalIssue/PubDate/Year")
        if year_el is not None and year_el.text and year_el.text.isdigit():
            return int(year_el.text)
        medline_el = article_node.find(
            ".//Article/Journal/JournalIssue/PubDate/MedlineDate"
        )
        if medline_el is not None and medline_el.text:
            match = re.search(r"(19|20)\d{2}", medline_el.text)
            if match:
                return int(match.group(0))
        return 2025


class PubMedTopicGapAnalyzer:
    """
    Etapa 1 rápida: NMF + geometria 2D/3D + matriz metodológica + pontes +
    lacunas declaradas + interpretação estruturada imediata + payload para Etapa 2.
    """

    def __init__(self, n_topics: int = 5, max_features: int = 1200):
        self.n_topics = n_topics
        self.max_features = max_features
        self.embedding_engine = LocalEmbeddingEngine()

    def analyze(self, articles: list[dict], query: str = "", fetch_ms: float = 0.0, fetch_cached: bool = False) -> dict:
        t_start = time.perf_counter()

        valid_articles = [
            a
            for a in articles
            if f"{a.get('title', '')} {a.get('abstract', '')}".strip()
        ]
        texts = [
            f"{a.get('title', '')} {a.get('abstract', '')}".strip()
            for a in valid_articles
        ]

        if len(texts) < 4:
            return {
                "error": "São necessários pelo menos 4 artigos com texto para análise vetorial e de lacunas."
            }

        # 1. TF-IDF + NMF
        t_nmf0 = time.perf_counter()
        effective_topics = min(self.n_topics, 10, max(2, len(texts) // 2))
        min_df = 2 if len(texts) >= 10 else 1

        vectorizer = TfidfVectorizer(
            max_df=0.80,
            min_df=min_df,
            stop_words=ACADEMIC_STOPWORDS,
            ngram_range=(1, 2),
            max_features=self.max_features,
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9\-]{2,}\b",
        )

        tfidf_matrix = vectorizer.fit_transform(texts)
        feature_names = vectorizer.get_feature_names_out()

        if tfidf_matrix.shape[1] < 3:
            return {
                "error": "Vocabulário insuficiente após filtragem para modelar tópicos."
            }

        nmf = NMF(
            n_components=effective_topics,
            random_state=42,
            init="nndsvda",
            max_iter=300,
        )
        W = nmf.fit_transform(tfidf_matrix)
        H = nmf.components_
        dominant_topics = np.argmax(W, axis=1)
        nmf_ms = round((time.perf_counter() - t_nmf0) * 1000, 1)

        # 2. Geometria 2D/3D (Transformer local com cache ou SVD)
        t_geo0 = time.perf_counter()
        embeddings, embedding_engine_label, emb_cached = self.embedding_engine.encode(valid_articles, texts)
        coords_3d = self._project_3d(
            embeddings if embeddings is not None else tfidf_matrix,
            use_pca=embeddings is not None,
        )
        geometry_ms = round((time.perf_counter() - t_geo0) * 1000, 1)

        # 3. Vetores, Pontes, Matriz Metodológica e Lacunas Declaradas
        t_gap0 = time.perf_counter()
        topics_summary, topic_vectors = self._build_topics_and_vectors(
            W, H, tfidf_matrix, coords_3d, feature_names, valid_articles, dominant_topics, effective_topics
        )
        structural_gaps = self._compute_structural_gaps(
            W, tfidf_matrix, embeddings, feature_names, dominant_topics, topics_summary, topic_vectors, effective_topics
        )
        method_matrix, method_critical_gaps = self._compute_methodological_gaps(
            valid_articles, dominant_topics, topics_summary, effective_topics
        )
        explicit_gaps = self._mine_explicit_gaps(
            valid_articles, dominant_topics, topics_summary
        )

        years = [int(a.get("year", 2025)) for a in valid_articles]
        year_range = {"min": min(years), "max": max(years)}

        synthesis_payload = self._build_synthesis_payload(
            query=query,
            total_docs=len(valid_articles),
            year_range=year_range,
            topics_summary=topics_summary,
            structural_gaps=structural_gaps,
            method_critical_gaps=method_critical_gaps,
            explicit_gaps=explicit_gaps,
        )

        general_interpretation = self._build_deterministic_interpretation(
            query=query,
            total_docs=len(valid_articles),
            year_range=year_range,
            topics_summary=topics_summary,
            topic_vectors=topic_vectors,
            structural_gaps=structural_gaps,
            method_matrix=method_matrix,
            method_critical_gaps=method_critical_gaps,
            explicit_gaps=explicit_gaps,
        )
        gaps_ms = round((time.perf_counter() - t_gap0) * 1000, 1)

        article_points = []
        for idx, art in enumerate(valid_articles):
            t_id = int(dominant_topics[idx])
            article_points.append(
                {
                    "pmid": art.get("pmid", ""),
                    "title": art.get("title", "")[:115],
                    "year": int(art.get("year", 2025)),
                    "topic_idx": t_id,
                    "topic_short": f"T{t_id + 1}",
                    "x": round(float(coords_3d[idx, 0]), 4),
                    "y": round(float(coords_3d[idx, 1]), 4),
                    "z": round(float(coords_3d[idx, 2]), 4),
                }
            )

        compute_ms = round((time.perf_counter() - t_start) * 1000, 1)
        total_stage1_ms = round(fetch_ms + compute_ms, 1)

        return {
            "query_label": query or "Consulta PubMed atual",
            "engine_info": {
                "geometry": embedding_engine_label,
                "synthesis": "Síntese Estruturada (imediata)",
                "hybrid_active": embeddings is not None,
                "ollama_available": LocalOllamaSynthesizer.is_enabled(),
                "fetch_cached": fetch_cached,
                "embeddings_cached": emb_cached,
            },
            "timings_ms": {
                "fetch_ms": round(fetch_ms, 1),
                "nmf_ms": nmf_ms,
                "geometry_ms": geometry_ms,
                "gaps_ms": gaps_ms,
                "total_stage1_ms": total_stage1_ms,
            },
            "total_analyzed": len(valid_articles),
            "year_range": year_range,
            "general_interpretation": general_interpretation,
            "synthesis_payload": synthesis_payload,
            "topics": topics_summary,
            "topic_vectors": topic_vectors,
            "article_points": article_points,
            "structural_gaps": structural_gaps,
            "method_dimensions": [
                {"key": key, "label": label} for key, label, _ in METHOD_DIMENSIONS
            ],
            "method_matrix": method_matrix,
            "method_critical_gaps": method_critical_gaps,
            "explicit_gaps": explicit_gaps,
        }

    @staticmethod
    def _project_3d(matrix, use_pca: bool = False) -> np.ndarray:
        n_samples, n_features = matrix.shape
        n_comp = min(3, n_samples - 1, n_features)
        if n_comp < 1:
            return np.zeros((n_samples, 3), dtype=float)

        reducer = PCA(n_components=n_comp, random_state=42) if use_pca else TruncatedSVD(n_components=n_comp, random_state=42)
        coords = reducer.fit_transform(matrix)

        if coords.shape[1] < 3:
            pad = np.zeros((n_samples, 3 - coords.shape[1]), dtype=float)
            coords = np.hstack([coords, pad])

        for col in range(3):
            max_abs = np.max(np.abs(coords[:, col]))
            if max_abs > 0:
                coords[:, col] = coords[:, col] / max_abs
        return coords

    def _build_topics_and_vectors(
        self, W, H, tfidf_matrix, coords_3d, feature_names, articles, dominant_topics, n_topics: int
    ):
        topics = []
        vectors = []
        years = np.array([int(a.get("year", 2025)) for a in articles])
        global_mean_year = float(np.mean(years)) if len(years) else 2025.0

        centroids = []
        for idx in range(n_topics):
            doc_idx = np.where(dominant_topics == idx)[0]
            if len(doc_idx) == 0:
                doc_idx = np.argsort(W[:, idx])[-3:]
            centroids.append(coords_3d[doc_idx].mean(axis=0))
        centroids = np.array(centroids)

        tfidf_dense = tfidf_matrix.toarray()

        for idx in range(n_topics):
            topic_weights = H[idx]
            top_indices = topic_weights.argsort()[-5:][::-1]
            keywords = [feature_names[i] for i in top_indices]

            doc_idx = np.where(dominant_topics == idx)[0]
            doc_count = int(len(doc_idx))
            effective_idx = doc_idx if doc_count >= 2 else np.argsort(W[:, idx])[-4:]

            sorted_idx = sorted(
                effective_idx.tolist(),
                key=lambda i: (
                    int(articles[i].get("year", 2025)),
                    int(articles[i]["pmid"]) if str(articles[i].get("pmid", "")).isdigit() else i,
                ),
            )

            mid = max(1, len(sorted_idx) // 2)
            old_idx = sorted_idx[:mid]
            new_idx = sorted_idx[mid:] if len(sorted_idx) > 1 else sorted_idx

            old_xyz = coords_3d[old_idx].mean(axis=0)
            new_xyz = coords_3d[new_idx].mean(axis=0)
            dx = float(new_xyz[0] - old_xyz[0])
            dy = float(new_xyz[1] - old_xyz[1])
            dz = float(new_xyz[2] - old_xyz[2])
            magnitude_2d = math.hypot(dx, dy)
            magnitude_3d = math.sqrt(dx * dx + dy * dy + dz * dz)

            old_year_avg = float(np.mean([articles[i]["year"] for i in old_idx]))
            new_year_avg = float(np.mean([articles[i]["year"] for i in new_idx]))

            diff_tfidf = tfidf_dense[new_idx].mean(axis=0) - tfidf_dense[old_idx].mean(axis=0)
            emerging_ids = np.argsort(diff_tfidf)[-3:][::-1]
            receding_ids = np.argsort(diff_tfidf)[:3]
            emerging_terms = [feature_names[i] for i in emerging_ids if diff_tfidf[i] > 0.005]
            receding_terms = [feature_names[i] for i in receding_ids if diff_tfidf[i] < -0.005]

            direction_text = "Frente estável no espaço temático"
            target_topic_idx = None
            if magnitude_3d > 0.05:
                best_cos = -1.0
                best_target = None
                for j in range(n_topics):
                    if j == idx:
                        continue
                    vx = float(centroids[j, 0] - old_xyz[0])
                    vy = float(centroids[j, 1] - old_xyz[1])
                    vz = float(centroids[j, 2] - old_xyz[2])
                    v_norm = math.sqrt(vx * vx + vy * vy + vz * vz)
                    if v_norm > 0:
                        cos_sim = (dx * vx + dy * vy + dz * vz) / (magnitude_3d * v_norm)
                        if cos_sim > best_cos:
                            best_cos = cos_sim
                            best_target = j

                if best_target is not None and best_cos >= 0.48:
                    target_topic_idx = best_target
                    direction_text = f"Convergindo para T{best_target + 1}"
                else:
                    direction_text = "Expandindo para fronteira independente"

            avg_year = float(np.mean(years[doc_idx])) if doc_count > 0 else global_mean_year
            share = doc_count / len(articles)

            if share >= 0.25:
                status = "Consolidado"
            elif avg_year >= global_mean_year and magnitude_3d > 0.10:
                status = "Fronteira em Expansão"
            elif avg_year >= global_mean_year:
                status = "Emergente"
            else:
                status = "Estagnado / Lacuna"

            topics.append(
                {
                    "id": idx + 1,
                    "short_label": f"T{idx + 1}",
                    "label": f"T{idx + 1}: {', '.join(keywords[:3])}",
                    "keywords": keywords,
                    "doc_count": doc_count,
                    "share_pct": round(share * 100, 1),
                    "avg_year": round(avg_year, 1),
                    "status": status,
                    "direction_text": direction_text,
                    "magnitude_3d": round(magnitude_3d, 3),
                    "emerging_terms": emerging_terms[:3],
                    "receding_terms": receding_terms[:3],
                }
            )

            vectors.append(
                {
                    "topic_idx": idx,
                    "short_label": f"T{idx + 1}",
                    "label": f"T{idx + 1}: {', '.join(keywords[:3])}",
                    "old_x": round(float(old_xyz[0]), 4),
                    "old_y": round(float(old_xyz[1]), 4),
                    "old_z": round(float(old_xyz[2]), 4),
                    "new_x": round(float(new_xyz[0]), 4),
                    "new_y": round(float(new_xyz[1]), 4),
                    "new_z": round(float(new_xyz[2]), 4),
                    "centroid_x": round(float(centroids[idx, 0]), 4),
                    "centroid_y": round(float(centroids[idx, 1]), 4),
                    "centroid_z": round(float(centroids[idx, 2]), 4),
                    "magnitude": round(magnitude_2d, 3),
                    "magnitude_3d": round(magnitude_3d, 3),
                    "old_year_avg": round(old_year_avg, 1),
                    "new_year_avg": round(new_year_avg, 1),
                    "direction_text": direction_text,
                    "target_topic_idx": target_topic_idx,
                    "emerging_terms": emerging_terms[:3],
                    "receding_terms": receding_terms[:3],
                    "doc_count": doc_count,
                }
            )

        return topics, vectors

    def _compute_structural_gaps(
        self, W, tfidf_matrix, embeddings, feature_names, dominant_topics, topics_summary, topic_vectors, n_topics: int
    ) -> list[dict]:
        row_max = np.max(W, axis=1, keepdims=True)
        row_max[row_max == 0] = 1.0
        W_bin = ((W / row_max) >= 0.25).astype(float)
        cooccurrence = W_bin.T @ W_bin
        diag = np.diag(cooccurrence)

        tfidf_dense = tfidf_matrix.toarray()
        tfidf_profiles = []
        semantic_profiles = []

        for idx in range(n_topics):
            doc_idx = np.where(dominant_topics == idx)[0]
            if len(doc_idx) == 0:
                doc_idx = np.argsort(W[:, idx])[-3:]

            t_prof = tfidf_dense[doc_idx].mean(axis=0)
            t_norm = np.linalg.norm(t_prof)
            tfidf_profiles.append(t_prof / t_norm if t_norm > 0 else t_prof)

            if embeddings is not None:
                e_prof = embeddings[doc_idx].mean(axis=0)
                e_norm = np.linalg.norm(e_prof)
                semantic_profiles.append(e_prof / e_norm if e_norm > 0 else e_prof)
            else:
                semantic_profiles.append(tfidf_profiles[-1])

        bridges = []
        for i in range(n_topics):
            for j in range(i + 1, n_topics):
                raw_affinity = float(np.dot(semantic_profiles[i], semantic_profiles[j]))
                affinity = max(0.0, min(1.0, raw_affinity))
                denom = math.sqrt(float(diag[i] * diag[j])) if diag[i] > 0 and diag[j] > 0 else 0.0
                cooc_norm = (float(cooccurrence[i, j]) / denom) if denom > 0 else 0.0

                opportunity = affinity * (1.0 - cooc_norm)

                shared_vec = np.minimum(tfidf_profiles[i], tfidf_profiles[j])
                bridge_ids = np.argsort(shared_vec)[-3:][::-1]
                bridge_terms = [feature_names[k] for k in bridge_ids if shared_vec[k] > 0.02]

                diff_ab = tfidf_profiles[i] - tfidf_profiles[j]
                excl_a = [feature_names[k] for k in np.argsort(diff_ab)[-2:][::-1]]
                excl_b = [feature_names[k] for k in np.argsort(-diff_ab)[-2:][::-1]]

                cooc_docs = int(cooccurrence[i, j])
                base_str = ", ".join(bridge_terms) if bridge_terms else "contexto clínico compartilhado"
                hypothesis = (
                    f"Integrar {', '.join(excl_a)} ({topics_summary[i]['short_label']}) com "
                    f"{', '.join(excl_b)} ({topics_summary[j]['short_label']}), aproveitando a base comum em {base_str}."
                )

                bridges.append(
                    {
                        "topic_a_idx": i,
                        "topic_b_idx": j,
                        "topic_a_short": topics_summary[i]["short_label"],
                        "topic_b_short": topics_summary[j]["short_label"],
                        "topic_a": topics_summary[i]["label"],
                        "topic_b": topics_summary[j]["label"],
                        "affinity_pct": round(affinity * 100, 1),
                        "cooccurrence_docs": cooc_docs,
                        "opportunity_score": round(opportunity * 100, 1),
                        "bridge_terms": bridge_terms,
                        "hypothesis": hypothesis,
                        "x0": topic_vectors[i]["new_x"],
                        "y0": topic_vectors[i]["new_y"],
                        "z0": topic_vectors[i]["new_z"],
                        "yr0": topic_vectors[i]["new_year_avg"],
                        "x1": topic_vectors[j]["new_x"],
                        "y1": topic_vectors[j]["new_y"],
                        "z1": topic_vectors[j]["new_z"],
                        "yr1": topic_vectors[j]["new_year_avg"],
                    }
                )

        return sorted(bridges, key=lambda item: item["opportunity_score"], reverse=True)[:4]

    def _compute_methodological_gaps(
        self, articles, dominant_topics, topics_summary, n_topics: int
    ):
        matrix = []
        critical_gaps = []

        for idx in range(n_topics):
            doc_idx = np.where(dominant_topics == idx)[0]
            topic_docs = [articles[i] for i in doc_idx]
            total = len(topic_docs)

            counts = {}
            missing_labels = []
            for key, label, pattern in METHOD_DIMENSIONS:
                hit_count = sum(
                    1
                    for art in topic_docs
                    if pattern.search(f"{art.get('title', '')} {art.get('abstract', '')}")
                )
                counts[key] = hit_count
                if total > 0 and hit_count == 0:
                    missing_labels.append(label)

            matrix.append(
                {
                    "topic_short": topics_summary[idx]["short_label"],
                    "topic_label": topics_summary[idx]["label"],
                    "total_docs": total,
                    "counts": counts,
                }
            )

            if missing_labels:
                critical_gaps.append(
                    {
                        "topic_short": topics_summary[idx]["short_label"],
                        "topic_label": topics_summary[idx]["label"],
                        "missing": missing_labels,
                    }
                )

        return matrix, critical_gaps

    def _mine_explicit_gaps(self, articles, dominant_topics, topics_summary) -> list[dict]:
        candidates_by_topic = {}

        for idx, art in enumerate(articles):
            abstract = art.get("abstract", "").strip()
            if not abstract:
                continue

            sentences = re.split(r"(?<=[.!?])\s+", abstract)
            t_idx = int(dominant_topics[idx])
            t_short = topics_summary[t_idx]["short_label"]

            for sent in sentences:
                clean = sent.strip()
                if 45 <= len(clean) <= 320 and GAP_SENTENCE_REGEX.search(clean):
                    candidates_by_topic.setdefault(t_short, []).append(
                        {
                            "pmid": art.get("pmid", ""),
                            "year": int(art.get("year", 2025)),
                            "topic_short": t_short,
                            "title": art.get("title", "")[:100],
                            "sentence": clean,
                            "url": art.get("url") or f"https://pubmed.ncbi.nlm.nih.gov/{art.get('pmid', '')}/",
                        }
                    )
                    break

        selected = []
        keys = sorted(candidates_by_topic.keys())
        while keys and len(selected) < 6:
            next_keys = []
            for k in keys:
                if candidates_by_topic[k] and len(selected) < 6:
                    selected.append(candidates_by_topic[k].pop(0))
                if candidates_by_topic[k]:
                    next_keys.append(k)
            keys = next_keys

        return selected

    @staticmethod
    def _build_synthesis_payload(
        query: str,
        total_docs: int,
        year_range: dict,
        topics_summary: list[dict],
        structural_gaps: list[dict],
        method_critical_gaps: list[dict],
        explicit_gaps: list[dict],
    ) -> dict:
        return {
            "consulta": query or "busca PubMed atual",
            "total_resumos": total_docs,
            "periodo_anos": year_range,
            "topicos": [
                {
                    "id": t["short_label"],
                    "termos": t["keywords"][:4],
                    "artigos": t["doc_count"],
                    "share_pct": t["share_pct"],
                    "ano_medio": t["avg_year"],
                    "status": t["status"],
                    "direcao": t["direction_text"],
                    "em_ascensao": t["emerging_terms"],
                }
                for t in topics_summary
            ],
            "lacunas_metodologicas_ausentes": method_critical_gaps[:4],
            "principais_pontes": [
                {
                    "par": f"{g['topic_a_short']} x {g['topic_b_short']}",
                    "afinidade_pct": g["affinity_pct"],
                    "coocorrencia": g["cooccurrence_docs"],
                    "hipotese": g["hypothesis"],
                }
                for g in structural_gaps[:2]
            ],
            "lacunas_declaradas_amostra": [
                {"topico": q["topic_short"], "ano": q["year"], "trecho": q["sentence"]}
                for q in explicit_gaps[:3]
            ],
        }

    @staticmethod
    def _build_deterministic_interpretation(
        query: str,
        total_docs: int,
        year_range: dict,
        topics_summary: list[dict],
        topic_vectors: list[dict],
        structural_gaps: list[dict],
        method_matrix: list[dict],
        method_critical_gaps: list[dict],
        explicit_gaps: list[dict],
    ) -> dict:
        sorted_by_vol = sorted(topics_summary, key=lambda x: x["doc_count"], reverse=True)
        dominant = sorted_by_vol[0]
        smallest = sorted_by_vol[-1]
        fastest = max(topic_vectors, key=lambda v: v["magnitude_3d"])

        query_ref = f'para a busca "{query}"' if query else "para o conjunto de artigos retornado"
        span_text = (
            f"{year_range['min']} a {year_range['max']}"
            if year_range["min"] != year_range["max"]
            else f"{year_range['max']}"
        )

        dom_pct = str(dominant["share_pct"]).replace(".", ",")
        overview = (
            f"A amostra de {total_docs} resumos ({span_text}) {query_ref} organiza-se em {len(topics_summary)} frentes temáticas. "
            f"O núcleo predominante é {dominant['label']} ({dominant['doc_count']} artigos; {dom_pct}% da amostra), "
            f"enquanto {smallest['label']} concentra o menor volume ({smallest['doc_count']} artigos), sinalizando espaço aberto para aprofundamento."
        )

        em_str = ", ".join(fastest["emerging_terms"]) if fastest["emerging_terms"] else "consolidação de vocabulário recente"
        converging = [v["short_label"] for v in topic_vectors if v["target_topic_idx"] is not None]
        conv_text = (
            f"Os vetores {', '.join(converging)} exibem convergência espacial em direção a frentes vizinhas."
            if converging
            else "Os vetores apontam para expansão em direções distintas, indicando especialização paralela das subáreas."
        )
        spatial_reading = (
            f"Na projeção espacial 2D/3D, o maior deslocamento vetorial ocorre em {fastest['label']} "
            f"({fastest['direction_text'].lower()}), puxado pelos termos emergentes: {em_str}. {conv_text}"
        )

        priority_gaps = []
        dim_totals = {}
        for key, label, _ in METHOD_DIMENSIONS:
            dim_totals[label] = sum(row["counts"].get(key, 0) for row in method_matrix)
        rarest_dim, rarest_count = min(dim_totals.items(), key=lambda item: item[1])
        priority_gaps.append(
            f"Lacuna metodológica transversal: a dimensão '{rarest_dim}' aparece em apenas {rarest_count} de {total_docs} resumos, "
            f"sendo o principal gargalo de evidência nesta busca."
        )

        if structural_gaps:
            top_b = structural_gaps[0]
            aff_br = str(top_b["affinity_pct"]).replace(".", ",")
            priority_gaps.append(
                f"Lacuna de integração temática: {top_b['topic_a']} e {top_b['topic_b']} possuem {aff_br}% de afinidade semântica, "
                f"mas apenas {top_b['cooccurrence_docs']} artigo(s) integram ambas as frentes."
            )

        if explicit_gaps:
            q0 = explicit_gaps[0]
            priority_gaps.append(
                f"Lacuna reconhecida pelos autores ({q0['topic_short']}, PMID {q0['pmid']}): há menção explícita à necessidade de novos estudos ou evidências limitadas nos resumos."
            )
        elif method_critical_gaps:
            mc = method_critical_gaps[0]
            priority_gaps.append(
                f"Déficit metodológico em {mc['topic_label']}: ausência de registros para {', '.join(mc['missing'][:3])}."
            )

        if structural_gaps:
            top_b = structural_gaps[0]
            study_proposal = (
                f"Desenho sugerido: conduzir um estudo com foco em '{rarest_dim}' que conecte "
                f"{top_b['topic_a']} e {top_b['topic_b']}. {top_b['hypothesis']}"
            )
        else:
            study_proposal = (
                f"Desenho sugerido: estruturar uma investigação voltada a '{rarest_dim}' dentro de "
                f"{smallest['label']}, fortalecendo a base metodológica da frente menos consolidada."
            )

        return {
            "overview": overview,
            "spatial_reading": spatial_reading,
            "priority_gaps": priority_gaps,
            "study_proposal": study_proposal,
        }
