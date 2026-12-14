from collections import Counter, defaultdict, deque
from datetime import datetime
import math
import re
import requests


class GeneNetworkService:
    OPENTARGETS_URL = "https://api.platform.opentargets.org/api/v4/graphql"
    STRING_NETWORK_URL = "https://string-db.org/api/json/network"
    STRING_ENRICHMENT_URL = "https://string-db.org/api/json/enrichment"
    EUROPE_PMC_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"

    STOPWORDS = {
        "protein", "factor", "receptor", "family", "member", "containing", "domain",
        "subunit", "type", "like", "alpha", "beta", "gamma", "delta", "gene",
        "associated", "related", "with", "and", "the", "for", "from", "that", "this",
        "human", "homo", "sapiens", "chain", "binding", "group", "class",
    }

    def __init__(self, max_genes_per_term: int = 150, string_score: int = 700, min_cosine: float = 0.35):
        self.max_genes_per_term = max(20, min(max_genes_per_term, 200))
        self.string_score = max(150, min(string_score, 990))
        self.min_cosine = max(0.15, min(min_cosine, 0.95))

    def _search_disease(self, keyword: str):
        query = """
        query SearchDisease($q: String!) {
          search(queryString: $q, entityNames: ["disease"], page: {index: 0, size: 1}) {
            hits { id name }
          }
        }
        """
        resp = requests.post(
            self.OPENTARGETS_URL,
            json={"query": query, "variables": {"q": keyword}},
            timeout=15,
        )
        resp.raise_for_status()
        hits = resp.json().get("data", {}).get("search", {}).get("hits", [])
        return hits[0] if hits else None

    def _get_associated_genes(self, efo_id: str):
        query = """
        query DiseaseTargets($efoId: String!, $size: Int!) {
          disease(efoId: $efoId) {
            associatedTargets(page: {index: 0, size: $size}) {
              rows {
                score
                target { id approvedSymbol approvedName }
              }
            }
          }
        }
        """
        resp = requests.post(
            self.OPENTARGETS_URL,
            json={"query": query, "variables": {"efoId": efo_id, "size": self.max_genes_per_term}},
            timeout=20,
        )
        resp.raise_for_status()
        disease = resp.json().get("data", {}).get("disease") or {}
        return disease.get("associatedTargets", {}).get("rows", [])

    def _get_ppi_interactions(self, gene_symbols: list):
        if len(gene_symbols) < 2:
            return []
        # Usa POST para suportar centenas de genes sem estourar limite de URL
        data = {
            "identifiers": "\r".join(gene_symbols),
            "species": 9606,
            "required_score": self.string_score,
            "caller_identity": "portfolio_gene_3d_map",
        }
        try:
            resp = requests.post(self.STRING_NETWORK_URL, data=data, timeout=25)
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException:
            return []

    def _get_functional_enrichment(self, gene_symbols: list):
        if len(gene_symbols) < 3:
            return []
        data = {
            "identifiers": "\r".join(gene_symbols[:200]),
            "species": 9606,
            "caller_identity": "portfolio_gene_3d_map",
        }
        try:
            resp = requests.post(self.STRING_ENRICHMENT_URL, data=data, timeout=25)
            resp.raise_for_status()
            raw = resp.json()
        except requests.RequestException:
            return []

        allowed = {
            "Process": "GO Processo Biológico",
            "KEGG": "Via KEGG",
            "RCTM": "Via Reactome",
        }
        results = []
        for item in raw:
            cat = item.get("category")
            fdr = float(item.get("fdr", 1.0))
            if cat in allowed and fdr < 0.05:
                results.append({
                    "category": allowed[cat],
                    "term": item.get("term", ""),
                    "description": item.get("description", ""),
                    "gene_count": int(item.get("number_of_genes", 0)),
                    "fdr": fdr,
                    "genes": item.get("inputGenes", []),
                })
        results.sort(key=lambda x: x["fdr"])
        return results[:15]

    def _get_realtime_literature(self, keywords: list):
        if not keywords:
            return []
        q_expr = " OR ".join(f'"{k}"' for k in keywords[:3])
        params = {
            "query": f"({q_expr}) AND (gene OR genetic OR transcriptomic OR biomarker)",
            "format": "json",
            "pageSize": 6,
            "sort": "P_PDATE_D desc",
        }
        try:
            resp = requests.get(self.EUROPE_PMC_URL, params=params, timeout=15)
            resp.raise_for_status()
            items = resp.json().get("resultList", {}).get("result", [])
            return [
                {
                    "title": it.get("title", "Sem título"),
                    "year": it.get("pubYear", ""),
                    "journal": it.get("journalTitle", "Periódico não informado"),
                    "authors": it.get("authorString", ""),
                    "pmid": it.get("pmid", ""),
                    "doi": it.get("doi", ""),
                }
                for it in items
            ]
        except requests.RequestException:
            return []

    def _tokenize(self, text: str) -> list:
        tokens = re.findall(r"[a-zA-Z]{4,}", (text or "").lower())
        return [t for t in tokens if t not in self.STOPWORDS]

    def _compute_cosine_and_ontology(self, gene_meta: dict):
        docs = {}
        df = Counter()
        all_tokens = Counter()

        for sym, meta in gene_meta.items():
            raw_text = f"{meta['name']} {' '.join(meta['diseases'])}"
            tokens = self._tokenize(raw_text)
            all_tokens.update(tokens)
            tf = Counter(tokens)
            docs[sym] = tf
            for term in tf.keys():
                df[term] += 1

        n_docs = max(len(docs), 1)
        vectors = {}
        norms = {}
        for sym, tf in docs.items():
            vec = {t: freq * (math.log((n_docs + 1) / (df[t] + 1)) + 1.0) for t, freq in tf.items()}
            norm = math.sqrt(sum(v * v for v in vec.values()))
            vectors[sym] = vec
            norms[sym] = norm

        # Calcula pares com maior similaridade de cosseno (top 2 por gene para manter o grafo limpo)
        cosine_edges = []
        symbols = list(docs.keys())
        for i, s1 in enumerate(symbols):
            if norms[s1] == 0:
                continue
            candidates = []
            v1 = vectors[s1]
            for j in range(i + 1, len(symbols)):
                s2 = symbols[j]
                if norms[s2] == 0:
                    continue
                v2 = vectors[s2]
                common = set(v1.keys()) & set(v2.keys())
                if not common:
                    continue
                dot = sum(v1[k] * v2[k] for k in common)
                sim = dot / (norms[s1] * norms[s2])
                if sim >= self.min_cosine:
                    candidates.append((sim, s2))
            candidates.sort(reverse=True)
            for sim, s2 in candidates[:2]:
                cosine_edges.append((s1, s2, round(sim, 4)))

        ontology_terms = [{"term": t, "count": c} for t, c in all_tokens.most_common(18)]
        return cosine_edges, ontology_terms

    @staticmethod
    def _compute_betweenness_and_communities(gene_symbols: list, adj: dict):
        # 1. Betweenness Centrality (Brandes)
        betweenness = {v: 0.0 for v in gene_symbols}
        for s in gene_symbols:
            stack = []
            pred = {w: [] for w in gene_symbols}
            sigma = dict.fromkeys(gene_symbols, 0.0)
            sigma[s] = 1.0
            dist = dict.fromkeys(gene_symbols, -1)
            dist[s] = 0
            queue = deque([s])
            while queue:
                v = queue.popleft()
                stack.append(v)
                for w in adj[v]:
                    if dist[w] < 0:
                        queue.append(w)
                        dist[w] = dist[v] + 1
                    if dist[w] == dist[v] + 1:
                        sigma[w] += sigma[v]
                        pred[w].append(v)
            delta = dict.fromkeys(gene_symbols, 0.0)
            while stack:
                w = stack.pop()
                for v in pred[w]:
                    if sigma[w] > 0:
                        delta[v] += (sigma[v] / sigma[w]) * (1.0 + delta[w])
                if w != s:
                    betweenness[w] += delta[w]

        n = len(gene_symbols)
        norm_factor = ((n - 1) * (n - 2)) if n > 2 else 1.0
        for v in betweenness:
            betweenness[v] = round(betweenness[v] / norm_factor, 4)

        # 2. Detecção de Comunidades (Label Propagation determinístico)
        labels = {v: idx for idx, v in enumerate(gene_symbols)}
        for _ in range(8):
            changed = False
            for v in gene_symbols:
                if not adj[v]:
                    continue
                neigh_labels = Counter(labels[u] for u in adj[v])
                best_label = neigh_labels.most_common(1)[0][0]
                if labels[v] != best_label:
                    labels[v] = best_label
                    changed = True
            if not changed:
                break

        # Reindexa comunidades como 1, 2, 3...
        unique_comms = {}
        communities = {}
        for v in gene_symbols:
            lbl = labels[v]
            if lbl not in unique_comms:
                unique_comms[lbl] = len(unique_comms) + 1
            communities[v] = unique_comms[lbl]

        return betweenness, communities

    @staticmethod
    def _classify_tier(score: float) -> str:
        if score >= 0.50:
            return "Alta Evidência"
        if score >= 0.25:
            return "Evidência Moderada"
        return "Evidência Exploratória"

    def build_graph(self, keywords: list) -> dict:
        nodes_map = {}
        links = []
        gene_meta = {}
        diseases_found = []

        for kw in keywords:
            term = kw.strip()
            if not term:
                continue
            disease = self._search_disease(term)
            if not disease:
                continue

            d_id = disease["id"]
            d_name = disease["name"]
            if d_id not in nodes_map:
                diseases_found.append({"id": d_id, "name": d_name, "term": term})
                nodes_map[d_id] = {
                    "id": d_id,
                    "label": d_name,
                    "type": "disease",
                    "val": 22,
                    "color": "#e11d48",
                    "score": 1.0,
                    "is_pleiotropic": False,
                    "community": 0,
                    "info": f"Condição pesquisada: {term} ({d_id})",
                }

            for row in self._get_associated_genes(d_id):
                target = row["target"]
                symbol = target["approvedSymbol"]
                score = round(float(row["score"]), 4)

                if symbol not in gene_meta:
                    gene_meta[symbol] = {
                        "symbol": symbol,
                        "ensembl_id": target.get("id", ""),
                        "name": target["approvedName"],
                        "diseases": [],
                        "scores": [],
                        "ppi_degree": 0,
                    }

                if d_name not in gene_meta[symbol]["diseases"]:
                    gene_meta[symbol]["diseases"].append(d_name)
                    gene_meta[symbol]["scores"].append(score)

                links.append({
                    "source": d_id,
                    "target": symbol,
                    "type": "association",
                    "relation": "directed",
                    "score": score,
                    "color": "rgba(225, 29, 72, 0.28)",
                })

        gene_symbols = list(gene_meta.keys())
        adj = defaultdict(set)
        ppi_seen = set()

        # Interações PPI (bidirecionais / mútuas ou direcionadas por hierarquia de evidência)
        for edge in self._get_ppi_interactions(gene_symbols):
            g1 = edge.get("preferredName_A")
            g2 = edge.get("preferredName_B")
            if g1 in gene_meta and g2 in gene_meta and g1 != g2:
                pair = tuple(sorted((g1, g2)))
                if pair not in ppi_seen:
                    ppi_seen.add(pair)
                    adj[g1].add(g2)
                    adj[g2].add(g1)
                    gene_meta[g1]["ppi_degree"] += 1
                    gene_meta[g2]["ppi_degree"] += 1

                    s1 = sum(gene_meta[g1]["scores"]) / len(gene_meta[g1]["scores"])
                    s2 = sum(gene_meta[g2]["scores"]) / len(gene_meta[g2]["scores"])
                    diff = abs(s1 - s2)

                    if diff < 0.08:
                        # Interação mútua / bidirecional equilibrada
                        links.append({
                            "source": g1,
                            "target": g2,
                            "type": "ppi_mutual",
                            "relation": "mutual",
                            "score": edge.get("score", 0),
                            "color": "rgba(22, 163, 74, 0.55)",
                        })
                    else:
                        # Influência direcionada (do gene de maior evidência para o dependente)
                        src, tgt = (g1, g2) if s1 >= s2 else (g2, g1)
                        links.append({
                            "source": src,
                            "target": tgt,
                            "type": "ppi_directed",
                            "relation": "directed",
                            "score": edge.get("score", 0),
                            "color": "rgba(220, 38, 38, 0.55)",
                        })

        # Similaridade de Cossenos + Ontologia de Palavras
        cosine_edges, ontology_terms = self._compute_cosine_and_ontology(gene_meta)
        for g1, g2, sim in cosine_edges:
            if tuple(sorted((g1, g2))) not in ppi_seen:
                adj[g1].add(g2)
                adj[g2].add(g1)
                links.append({
                    "source": g1,
                    "target": g2,
                    "type": "cosine",
                    "relation": "mutual",
                    "score": sim,
                    "color": "rgba(37, 99, 235, 0.35)",
                })

        betweenness, communities = self._compute_betweenness_and_communities(gene_symbols, adj)
        max_degree = max((g["ppi_degree"] for g in gene_meta.values()), default=1) or 1

        genes_table = []
        pleiotropic_genes = []
        for symbol, meta in gene_meta.items():
            mean_score = round(sum(meta["scores"]) / len(meta["scores"]), 4)
            is_pleiotropic = len(meta["diseases"]) > 1
            tier = self._classify_tier(mean_score)
            btw = betweenness.get(symbol, 0.0)
            comm = communities.get(symbol, 1)

            norm_degree = meta["ppi_degree"] / max_degree
            pleio_bonus = 0.15 if is_pleiotropic else 0.0
            priority_index = round(min(1.0, (0.55 * mean_score) + (0.25 * norm_degree) + (0.05 * min(1.0, btw * 5)) + pleio_bonus), 4)

            if is_pleiotropic:
                pleiotropic_genes.append(symbol)

            node_color = "#d97706" if is_pleiotropic else "#0284c7"
            nodes_map[symbol] = {
                "id": symbol,
                "label": symbol,
                "type": "gene",
                "val": 5 + (priority_index * 13),
                "color": node_color,
                "score": mean_score,
                "is_pleiotropic": is_pleiotropic,
                "community": comm,
                "info": (
                    f"{meta['name']} | Score: {mean_score:.4f} | PPI: {meta['ppi_degree']} | "
                    f"Gargalo (Btw): {btw:.4f} | Módulo #{comm}"
                ),
            }

            genes_table.append({
                "symbol": symbol,
                "ensembl_id": meta["ensembl_id"],
                "name": meta["name"],
                "diseases": meta["diseases"],
                "mean_score": mean_score,
                "ppi_degree": meta["ppi_degree"],
                "betweenness": btw,
                "community": comm,
                "priority_index": priority_index,
                "tier": tier,
                "is_pleiotropic": is_pleiotropic,
            })

        genes_table.sort(key=lambda x: (x["priority_index"], x["mean_score"]), reverse=True)

        enrichment = self._get_functional_enrichment(gene_symbols)
        literature = self._get_realtime_literature(keywords)

        n_genes = len(gene_symbols)
        possible_ppi = (n_genes * (n_genes - 1)) / 2 if n_genes > 1 else 0
        ppi_density = round((len(ppi_seen) / possible_ppi) * 100, 2) if possible_ppi > 0 else 0.0
        top_hub = max(genes_table, key=lambda x: x["ppi_degree"]) if genes_table else None
        top_bottleneck = max(genes_table, key=lambda x: x["betweenness"]) if genes_table else None
        disease_names = [d["name"] for d in diseases_found]

        if not genes_table:
            summary_text = "Nenhum gene candidato encontrado. Utilize termos clínicos em inglês (ex.: endometriosis, heart failure)."
        else:
            summary_text = (
                f"A varredura ampla recuperou {n_genes} genes candidatos para {', '.join(disease_names)}, "
                f"com {len(ppi_seen)} interações proteicas (densidade de {ppi_density:.2f}%), {len(cosine_edges)} conexões "
                f"por similaridade de cossenos e {len(set(communities.values()))} módulos biológicos detectados. "
                f"O principal hub é {top_hub['symbol']} ({top_hub['ppi_degree']} conexões) e o principal gene-gargalo "
                f"(intermediação) é {top_bottleneck['symbol']}."
            )

        today_str = datetime.now().strftime("%d/%m/%Y")
        efo_list = ", ".join(f"{d['name']} ({d['id']})" for d in diseases_found) or "nenhuma"
        methodology_text = (
            f"Revisão em tempo real executada em {today_str}. Recuperação ampla via Open Targets API v4 "
            f"(ontologias: {efo_list}; até {self.max_genes_per_term} alvos/condição). A topologia integra interações "
            f"proteína-proteína bidirecionais e direcionadas via STRING DB (Homo sapiens, confiança >= {self.string_score / 1000:.3f}), "
            f"arestas semânticas por Similaridade de Cossenos TF-IDF (>= {self.min_cosine:.2f}), detecção de comunidades "
            f"(Label Propagation), centralidade de intermediação (Brandes), enriquecimento funcional (FDR < 0,05) e "
            f"monitoramento bibliográfico em tempo real via Europe PMC API."
        )

        return {
            "nodes": list(nodes_map.values()),
            "links": links,
            "stats": {
                "total_genes": n_genes,
                "total_ppi": len(ppi_seen),
                "total_cosine": len(cosine_edges),
                "ppi_density": ppi_density,
                "pleiotropic_count": len(pleiotropic_genes),
                "communities_count": len(set(communities.values())) if communities else 0,
                "top_hub": top_hub["symbol"] if top_hub and top_hub["ppi_degree"] > 0 else "Nenhum",
                "top_bottleneck": top_bottleneck["symbol"] if top_bottleneck and top_bottleneck["betweenness"] > 0 else "Nenhum",
                "enrichment_count": len(enrichment),
            },
            "interpretation": summary_text,
            "methodology": methodology_text,
            "ontology_terms": ontology_terms,
            "enrichment": enrichment,
            "literature": literature,
            "genes_table": genes_table,
        }
