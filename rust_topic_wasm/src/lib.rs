use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use wasm_bindgen::prelude::*;

const STOPWORDS: &[&str] = &[
    "about", "abstract", "after", "aim", "aimed", "also", "although", "among", "analysis",
    "and", "are", "associated", "background", "based", "been", "between", "both", "but",
    "can", "case", "cases", "clinical", "compared", "conclusion", "conclusions", "control",
    "data", "different", "during", "effect", "effects", "evaluated", "evidence", "findings",
    "for", "found", "from", "group", "groups", "had", "has", "have", "high", "higher",
    "however", "identified", "important", "include", "included", "including", "increase",
    "increased", "into", "level", "levels", "low", "lower", "may", "mean", "method",
    "methods", "model", "models", "more", "most", "new", "not", "number", "objective",
    "observed", "our", "paper", "patient", "patients", "performed", "population", "potential",
    "present", "previous", "proposed", "provide", "rate", "rates", "related", "report",
    "reported", "result", "results", "sample", "samples", "score", "show", "showed",
    "significant", "significantly", "similar", "some", "studies", "study", "subject",
    "subjects", "suggest", "test", "than", "that", "the", "their", "these", "this",
    "those", "time", "total", "two", "use", "used", "using", "value", "values", "versus",
    "was", "were", "which", "with", "within", "year", "years",
];

#[derive(Deserialize)]
pub struct ArticleInput {
    #[serde(default)]
    pub pmid: String,
    #[serde(default)]
    pub title: String,
    #[serde(default, rename = "abstract")]
    pub abstract_text: String,
    #[serde(default = "default_year")]
    pub year: i32,
}

fn default_year() -> i32 {
    2025
}

#[derive(Serialize)]
pub struct TopicOut {
    pub id: usize,
    pub short_label: String,
    pub label: String,
    pub keywords: Vec<String>,
    pub doc_count: usize,
    pub share_pct: f64,
    pub avg_year: f64,
}

#[derive(Serialize)]
pub struct VectorOut {
    pub topic_idx: usize,
    pub short_label: String,
    pub label: String,
    pub old_x: f64,
    pub old_y: f64,
    pub old_z: f64,
    pub new_x: f64,
    pub new_y: f64,
    pub new_z: f64,
    pub old_year_avg: f64,
    pub new_year_avg: f64,
    pub magnitude_3d: f64,
    pub doc_count: usize,
}

#[derive(Serialize)]
pub struct BridgeOut {
    pub topic_a_short: String,
    pub topic_b_short: String,
    pub topic_a: String,
    pub topic_b: String,
    pub affinity_pct: f64,
    pub cooccurrence_docs: usize,
    pub opportunity_score: f64,
}

#[derive(Serialize)]
pub struct PointOut {
    pub pmid: String,
    pub title: String,
    pub year: i32,
    pub topic_idx: usize,
    pub topic_short: String,
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

#[derive(Serialize)]
pub struct WasmAnalysisResult {
    pub engine: String,
    pub total_analyzed: usize,
    pub topics: Vec<TopicOut>,
    pub topic_vectors: Vec<VectorOut>,
    pub article_points: Vec<PointOut>,
    pub structural_gaps: Vec<BridgeOut>,
}

#[wasm_bindgen]
pub fn analyze_articles_wasm(articles_js: JsValue, n_topics: usize) -> Result<JsValue, JsValue> {
    let articles: Vec<ArticleInput> = serde_wasm_bindgen::from_value(articles_js)
        .map_err(|e| JsValue::from_str(&format!("Erro ao ler artigos no WASM: {e}")))?;

    let n_docs = articles.len();
    if n_docs < 4 {
        return Err(JsValue::from_str("São necessários pelo menos 4 artigos."));
    }

    let k = n_topics.clamp(2, (n_docs / 2).max(2)).min(10);
    let stop_set: HashSet<&str> = STOPWORDS.iter().copied().collect();

    // 1. Tokenização e contagem de frequência documental
    let mut doc_tokens: Vec<Vec<String>> = Vec::with_capacity(n_docs);
    let mut df: HashMap<String, usize> = HashMap::new();

    for art in &articles {
        let combined = format!("{} {}", art.title, art.abstract_text);
        let tokens = tokenize(&combined, &stop_set);
        let unique: HashSet<&String> = tokens.iter().collect();
        for tok in unique {
            *df.entry(tok.clone()).or_insert(0) += 1;
        }
        doc_tokens.push(tokens);
    }

    let min_df = if n_docs >= 10 { 2 } else { 1 };
    let max_df = ((n_docs as f64) * 0.80).ceil() as usize;

    let mut vocab_pairs: Vec<(String, usize)> = df
        .into_iter()
        .filter(|(_, count)| *count >= min_df && *count <= max_df)
        .collect();
    vocab_pairs.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    vocab_pairs.truncate(400);

    let n_terms = vocab_pairs.len();
    if n_terms < 3 {
        return Err(JsValue::from_str("Vocabulário insuficiente para modelagem."));
    }

    let mut term_to_idx: HashMap<String, usize> = HashMap::with_capacity(n_terms);
    let mut idf = vec![0.0_f64; n_terms];
    let vocab: Vec<String> = vocab_pairs
        .iter()
        .enumerate()
        .map(|(idx, (term, count))| {
            term_to_idx.insert(term.clone(), idx);
            idf[idx] = ((n_docs as f64 + 1.0) / (*count as f64 + 1.0)).ln() + 1.0;
            term.clone()
        })
        .collect();

    // 2. Matriz TF-IDF normalizada por linha (L2)
    let mut x = vec![0.0_f64; n_docs * n_terms];
    for (d, tokens) in doc_tokens.iter().enumerate() {
        let mut norm_sq = 0.0;
        for tok in tokens {
            if let Some(&t_idx) = term_to_idx.get(tok) {
                x[d * n_terms + t_idx] += 1.0;
            }
        }
        for t in 0..n_terms {
            let v = x[d * n_terms + t] * idf[t];
            x[d * n_terms + t] = v;
            norm_sq += v * v;
        }
        let norm = norm_sq.sqrt();
        if norm > 0.0 {
            for t in 0..n_terms {
                x[d * n_terms + t] /= norm;
            }
        }
    }

    // 3. NMF leve (atualização multiplicativa determinística)
    let (w, h) = run_nmf(&x, n_docs, n_terms, k, 70);

    let mut dominant = vec![0_usize; n_docs];
    for d in 0..n_docs {
        let mut best_t = 0;
        let mut best_v = -1.0;
        for t in 0..k {
            let val = w[d * k + t];
            if val > best_v {
                best_v = val;
                best_t = t;
            }
        }
        dominant[d] = best_t;
    }

    // 4. Projeção 3D via decomposição espectral da matriz de Gram (X * X^T)
    let coords = project_3d_gram(&x, n_docs, n_terms);

    // 5. Resumo de tópicos e vetores temporais 3D
    let mut topics = Vec::with_capacity(k);
    let mut topic_vectors = Vec::with_capacity(k);

    for t in 0..k {
        let mut term_scores: Vec<(usize, f64)> = (0..n_terms)
            .map(|j| (j, h[t * n_terms + j]))
            .collect();
        term_scores.sort_by(|a, b| b.1.total_cmp(&a.1));
        let keywords: Vec<String> = term_scores
            .iter()
            .take(5)
            .map(|(j, _)| vocab[*j].clone())
            .collect();

        let mut doc_indices: Vec<usize> = (0..n_docs).filter(|&d| dominant[d] == t).collect();
        let doc_count = doc_indices.len();
        if doc_indices.len() < 2 {
            let mut ranked: Vec<(usize, f64)> = (0..n_docs).map(|d| (d, w[d * k + t])).collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
            doc_indices = ranked.into_iter().take(4.min(n_docs)).map(|(d, _)| d).collect();
        }
        doc_indices.sort_by_key(|&d| (articles[d].year, articles[d].pmid.clone()));

        let mid = (doc_indices.len() / 2).max(1);
        let old_slice = &doc_indices[..mid];
        let new_slice = if doc_indices.len() > 1 { &doc_indices[mid..] } else { old_slice };

        let (ox, oy, oz, oyr) = mean_point(old_slice, &coords, &articles);
        let (nx, ny, nz, nyr) = mean_point(new_slice, &coords, &articles);
        let mag3 = ((nx - ox).powi(2) + (ny - oy).powi(2) + (nz - oz).powi(2)).sqrt();

        let avg_year = if doc_count > 0 {
            doc_indices.iter().map(|&d| articles[d].year as f64).sum::<f64>() / doc_indices.len() as f64
        } else {
            2025.0
        };

        let short_label = format!("T{}", t + 1);
        let label = format!("{}: {}", short_label, keywords.iter().take(3).cloned().collect::<Vec<_>>().join(", "));

        topics.push(TopicOut {
            id: t + 1,
            short_label: short_label.clone(),
            label: label.clone(),
            keywords,
            doc_count,
            share_pct: ((doc_count as f64 / n_docs as f64) * 1000.0).round() / 10.0,
            avg_year: (avg_year * 10.0).round() / 10.0,
        });

        topic_vectors.push(VectorOut {
            topic_idx: t,
            short_label,
            label,
            old_x: round4(ox),
            old_y: round4(oy),
            old_z: round4(oz),
            new_x: round4(nx),
            new_y: round4(ny),
            new_z: round4(nz),
            old_year_avg: (oyr * 10.0).round() / 10.0,
            new_year_avg: (nyr * 10.0).round() / 10.0,
            magnitude_3d: (mag3 * 1000.0).round() / 1000.0,
            doc_count,
        });
    }

    // 6. Pontes estruturais (afinidade semântica * baixa coocorrência)
    let structural_gaps = compute_bridges(&x, &w, n_docs, n_terms, k, &dominant, &topics);

    let article_points: Vec<PointOut> = (0..n_docs)
        .map(|d| PointOut {
            pmid: articles[d].pmid.clone(),
            title: articles[d].title.chars().take(115).collect(),
            year: articles[d].year,
            topic_idx: dominant[d],
            topic_short: format!("T{}", dominant[d] + 1),
            x: round4(coords[d][0]),
            y: round4(coords[d][1]),
            z: round4(coords[d][2]),
        })
        .collect();

    let result = WasmAnalysisResult {
        engine: "Rust/WASM (client-side)".to_string(),
        total_analyzed: n_docs,
        topics,
        topic_vectors,
        article_points,
        structural_gaps,
    };

    serde_wasm_bindgen::to_value(&result)
        .map_err(|e| JsValue::from_str(&format!("Erro ao serializar resultado WASM: {e}")))
}

fn tokenize(text: &str, stopwords: &HashSet<&str>) -> Vec<String> {
    text.split(|c: char| !c.is_ascii_alphanumeric() && c != '-')
        .map(|w| w.trim_matches('-').to_ascii_lowercase())
        .filter(|w| w.len() >= 3 && w.chars().next().map(|c| c.is_ascii_alphabetic()).unwrap_or(false))
        .filter(|w| !stopwords.contains(w.as_str()))
        .collect()
}

fn run_nmf(x: &[f64], n_docs: usize, n_terms: usize, k: usize, iters: usize) -> (Vec<f64>, Vec<f64>) {
    let eps = 1e-9;
    let mut seed: u64 = 42;
    let mut next_val = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        0.1 + ((seed >> 33) as f64 / (u32::MAX as f64)) * 0.9
    };

    let mut w = vec![0.0; n_docs * k];
    let mut h = vec![0.0; k * n_terms];
    for v in &mut w { *v = next_val(); }
    for v in &mut h { *v = next_val(); }

    for _ in 0..iters {
        // Atualiza H: H *= (W^T X) / (W^T W H)
        let mut wt_w = vec![0.0; k * k];
        for i in 0..k {
            for j in 0..k {
                let mut sum = 0.0;
                for d in 0..n_docs {
                    sum += w[d * k + i] * w[d * k + j];
                }
                wt_w[i * k + j] = sum;
            }
        }
        for i in 0..k {
            for t in 0..n_terms {
                let mut num = 0.0;
                for d in 0..n_docs {
                    num += w[d * k + i] * x[d * n_terms + t];
                }
                let mut den = eps;
                for j in 0..k {
                    den += wt_w[i * k + j] * h[j * n_terms + t];
                }
                h[i * n_terms + t] *= num / den;
            }
        }

        // Atualiza W: W *= (X H^T) / (W H H^T)
        let mut h_ht = vec![0.0; k * k];
        for i in 0..k {
            for j in 0..k {
                let mut sum = 0.0;
                for t in 0..n_terms {
                    sum += h[i * n_terms + t] * h[j * n_terms + t];
                }
                h_ht[i * k + j] = sum;
            }
        }
        for d in 0..n_docs {
            for i in 0..k {
                let mut num = 0.0;
                for t in 0..n_terms {
                    num += x[d * n_terms + t] * h[i * n_terms + t];
                }
                let mut den = eps;
                for j in 0..k {
                    den += w[d * k + j] * h_ht[j * k + i];
                }
                w[d * k + i] *= num / den;
            }
        }
    }
    (w, h)
}

fn project_3d_gram(x: &[f64], n_docs: usize, n_terms: usize) -> Vec<[f64; 3]> {
    let mut gram = vec![0.0_f64; n_docs * n_docs];
    for i in 0..n_docs {
        for j in i..n_docs {
            let mut dot = 0.0;
            for t in 0..n_terms {
                dot += x[i * n_terms + t] * x[j * n_terms + t];
            }
            gram[i * n_docs + j] = dot;
            gram[j * n_docs + i] = dot;
        }
    }

    let mut coords = vec![[0.0_f64; 3]; n_docs];
    for comp in 0..3 {
        let mut v: Vec<f64> = (0..n_docs).map(|i| ((i + 1 + comp * 7) as f64).sin() + 1.1).collect();
        normalize_vec(&mut v);

        for _ in 0..40 {
            let mut next = vec![0.0; n_docs];
            for i in 0..n_docs {
                let mut s = 0.0;
                for j in 0..n_docs {
                    s += gram[i * n_docs + j] * v[j];
                }
                next[i] = s;
            }
            if !normalize_vec(&mut next) {
                break;
            }
            v = next;
        }

        // Autovalor aproximado (quociente de Rayleigh)
        let mut lambda = 0.0;
        for i in 0..n_docs {
            let mut gv = 0.0;
            for j in 0..n_docs {
                gv += gram[i * n_docs + j] * v[j];
            }
            lambda += v[i] * gv;
        }
        let scale = lambda.max(0.0).sqrt();

        let mut max_abs = 0.0_f64;
        for i in 0..n_docs {
            let val = v[i] * scale;
            coords[i][comp] = val;
            max_abs = max_abs.max(val.abs());
        }
        if max_abs > 0.0 {
            for i in 0..n_docs {
                coords[i][comp] /= max_abs;
            }
        }

        // Deflação de Hotelling
        if lambda > 0.0 {
            for i in 0..n_docs {
                for j in 0..n_docs {
                    gram[i * n_docs + j] -= lambda * v[i] * v[j];
                }
            }
        }
    }
    coords
}

fn compute_bridges(
    x: &[f64],
    w: &[f64],
    n_docs: usize,
    n_terms: usize,
    k: usize,
    dominant: &[usize],
    topics: &[TopicOut],
) -> Vec<BridgeOut> {
    let mut w_bin = vec![0.0_f64; n_docs * k];
    for d in 0..n_docs {
        let mut row_max = 0.0_f64;
        for t in 0..k {
            row_max = row_max.max(w[d * k + t]);
        }
        if row_max > 0.0 {
            for t in 0..k {
                if w[d * k + t] / row_max >= 0.25 {
                    w_bin[d * k + t] = 1.0;
                }
            }
        }
    }

    let mut profiles = vec![vec![0.0_f64; n_terms]; k];
    for t in 0..k {
        let mut count = 0.0;
        for d in 0..n_docs {
            if dominant[d] == t {
                for j in 0..n_terms {
                    profiles[t][j] += x[d * n_terms + j];
                }
                count += 1.0;
            }
        }
        if count > 0.0 {
            for j in 0..n_terms {
                profiles[t][j] /= count;
            }
            normalize_vec(&mut profiles[t]);
        }
    }

    let mut diag = vec![0.0_f64; k];
    for t in 0..k {
        for d in 0..n_docs {
            diag[t] += w_bin[d * k + t];
        }
    }

    let mut bridges = Vec::new();
    for i in 0..k {
        for j in (i + 1)..k {
            let mut cooc = 0.0;
            for d in 0..n_docs {
                cooc += w_bin[d * k + i] * w_bin[d * k + j];
            }
            let affinity: f64 = profiles[i]
                .iter()
                .zip(profiles[j].iter())
                .map(|(a, b)| a * b)
                .sum::<f64>()
                .clamp(0.0, 1.0);
            let denom = (diag[i] * diag[j]).sqrt();
            let cooc_norm = if denom > 0.0 { cooc / denom } else { 0.0 };
            let opportunity = affinity * (1.0 - cooc_norm);

            bridges.push(BridgeOut {
                topic_a_short: topics[i].short_label.clone(),
                topic_b_short: topics[j].short_label.clone(),
                topic_a: topics[i].label.clone(),
                topic_b: topics[j].label.clone(),
                affinity_pct: (affinity * 1000.0).round() / 10.0,
                cooccurrence_docs: cooc as usize,
                opportunity_score: (opportunity * 1000.0).round() / 10.0,
            });
        }
    }

    bridges.sort_by(|a, b| b.opportunity_score.total_cmp(&a.opportunity_score));
    bridges.truncate(4);
    bridges
}

fn normalize_vec(v: &mut [f64]) -> bool {
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm <= 1e-12 {
        return false;
    }
    for x in v.iter_mut() {
        *x /= norm;
    }
    true
}

fn mean_point(indices: &[usize], coords: &[[f64; 3]], articles: &[ArticleInput]) -> (f64, f64, f64, f64) {
    let n = indices.len().max(1) as f64;
    let (mut sx, mut sy, mut sz, mut syr) = (0.0, 0.0, 0.0, 0.0);
    for &i in indices {
        sx += coords[i][0];
        sy += coords[i][1];
        sz += coords[i][2];
        syr += articles[i].year as f64;
    }
    (sx / n, sy / n, sz / n, syr / n)
}

fn round4(v: f64) -> f64 {
    (v * 10000.0).round() / 10000.0
}
